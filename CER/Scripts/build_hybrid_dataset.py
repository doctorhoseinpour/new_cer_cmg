#!/usr/bin/env python3
"""Hybrid MCMD dataset builder.

This pipeline keeps commit-level samples, stores the raw diff for every selected
commit, and extracts CER only for supported source files (.cpp and .java).

The output layout mirrors the existing MCMD dataset structure so this experiment
can be evaluated without replacing the current scripts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

MIN_MSG_WORDS = 5
MAX_MSG_WORDS = 20
MAX_XML_LINES = 200
CHECKPOINT_EVERY = 10
DEFAULT_COMMIT_DEPTH = 500
DEFAULT_TARGET = 15

SUPPORTED_SOURCE_SUFFIXES = {".cpp", ".java"}


@dataclass
class CommitMeta:
    commit_id: str
    parent_id: str
    message: str
    changed_files: List[str]
    repo: str


def _run_cmd(
    cmd: Sequence[str],
    cwd: Optional[Path] = None,
    check: bool = True,
    timeout: int = 300,
) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=check,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Command timed out after {timeout}s: {' '.join(cmd)}")
    except subprocess.CalledProcessError as exc:
        if check:
            raise RuntimeError(f"Command failed with exit code {exc.returncode}: {' '.join(cmd)}")
        return exc
    except Exception as exc:
        raise RuntimeError(f"Command error: {str(exc)}")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", errors="replace")


def _append_line(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", errors="replace") as handle:
        handle.write(line.rstrip("\n") + "\n")


def _sanitize_path_for_filename(rel_path: str) -> str:
    digest = hashlib.md5(rel_path.encode()).hexdigest()[:8]
    stem = Path(rel_path).stem[:20]
    return f"{stem}_{digest}"


def _is_supported_source_file(path: str) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_SOURCE_SUFFIXES


def _source_language_for_path(path: str) -> Optional[str]:
    suffix = Path(path).suffix.lower()
    if suffix == ".cpp":
        return "C++"
    if suffix == ".java":
        return "Java"
    return None


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text.strip()))


def load_unique_repos(repo_list_path: Path) -> List[str]:
    lines = repo_list_path.read_text(encoding="utf-8", errors="replace").splitlines()
    repos = [line.strip() for line in lines if line.strip()]
    return sorted(set(repos))


def _read_commit_meta(repo_path: Path, commit_id: str, repo_name: str) -> Optional[CommitMeta]:
    try:
        parents = _run_cmd(
            ["git", "rev-list", "--parents", "-n", "1", commit_id],
            cwd=repo_path,
            timeout=30,
        ).stdout.strip().split()
    except RuntimeError:
        return None

    if len(parents) < 2:
        return None

    parent_id = parents[1]

    try:
        message = _run_cmd(
            ["git", "show", "-s", "--format=%s", commit_id],
            cwd=repo_path,
            timeout=30,
        ).stdout.strip()
    except RuntimeError:
        return None

    try:
        files_raw = _run_cmd(
            ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", commit_id],
            cwd=repo_path,
            timeout=30,
        ).stdout
    except RuntimeError:
        return None

    changed_files = [line.strip() for line in files_raw.splitlines() if line.strip()]

    return CommitMeta(
        commit_id=commit_id,
        parent_id=parent_id,
        message=message,
        changed_files=changed_files,
        repo=repo_name,
    )


def _validate_commit(commit: CommitMeta) -> Optional[str]:
    if not commit.changed_files:
        return "no_changed_files"

    if not any(_is_supported_source_file(path) for path in commit.changed_files):
        return "no_supported_cpp_or_java_files"

    msg_words = _word_count(commit.message)
    if msg_words < MIN_MSG_WORDS or msg_words > MAX_MSG_WORDS:
        return f"msg_word_count_out_of_range_{msg_words}"

    return None


def extract_commit_diff(repo_path: Path, commit: CommitMeta) -> str:
    try:
        return _run_cmd(
            ["git", "diff", commit.parent_id, commit.commit_id],
            cwd=repo_path,
            timeout=60,
        ).stdout
    except RuntimeError:
        return ""


def _git_show_blob(repo_path: Path, rev: str, rel_path: str) -> Optional[str]:
    try:
        result = _run_cmd(
            ["git", "show", f"{rev}:{rel_path}"],
            cwd=repo_path,
            check=False,
            timeout=30,
        )
        return result.stdout if result.returncode == 0 else None
    except RuntimeError:
        return None


def _resolve_srcdiff(workspace_root: Path) -> Path:
    candidates = [
        workspace_root / "srcDiff" / "build" / "bin" / "Release" / "srcdiff.exe",
        workspace_root / "srcDiff" / "build" / "bin" / "Debug" / "srcdiff.exe",
        workspace_root / "srcDiff" / "build" / "bin" / "srcdiff",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("SourceDiff not found in expected paths")


def _run_sourcediff(
    srcdiff_exe: Path,
    old_file: Path,
    new_file: Path,
    xml_path: Path,
    language: str,
) -> bool:
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = _run_cmd(
            [
                str(srcdiff_exe),
                str(old_file),
                str(new_file),
                "-l",
                language,
                "-o",
                str(xml_path),
            ],
            check=False,
            timeout=60,
        )
        return result.returncode == 0 and xml_path.is_file()
    except RuntimeError:
        return False


def run_sourcediff_for_commit(
    repo_path: Path,
    srcdiff_exe: Path,
    commit: CommitMeta,
    commit_xml_dir: Path,
    temp_root: Path,
) -> List[Path]:
    xml_paths: List[Path] = []

    supported_files = [path for path in commit.changed_files if _is_supported_source_file(path)]
    for rel_path in supported_files:
        language = _source_language_for_path(rel_path)
        if language is None:
            continue

        old_content = _git_show_blob(repo_path, commit.parent_id, rel_path)
        new_content = _git_show_blob(repo_path, commit.commit_id, rel_path)
        if old_content is None or new_content is None:
            continue

        safe_name = _sanitize_path_for_filename(rel_path)
        work_dir = temp_root / commit.commit_id / safe_name
        work_dir.mkdir(parents=True, exist_ok=True)

        old_file = work_dir / f"{safe_name}.old"
        new_file = work_dir / f"{safe_name}.new"
        xml_path = commit_xml_dir / f"{safe_name}.xml"

        _write_text(old_file, old_content)
        _write_text(new_file, new_content)

        if _run_sourcediff(srcdiff_exe, old_file, new_file, xml_path, language):
            xml_paths.append(xml_path)

    return xml_paths


def _is_valid_xml(path: Path) -> bool:
    try:
        ET.parse(path)
        return True
    except (ET.ParseError, OSError):
        return False


def filter_valid_xml_files(xml_paths: List[Path], max_lines: int = MAX_XML_LINES) -> List[Path]:
    valid: List[Path] = []
    for xml_path in xml_paths:
        try:
            line_count = sum(1 for _ in xml_path.open("r", encoding="utf-8", errors="replace"))
        except OSError:
            continue

        if line_count > max_lines:
            continue
        if not _is_valid_xml(xml_path):
            continue
        valid.append(xml_path)
    return valid


def convert_xml_to_cer(
    python_exe: Path,
    cer_generator: Path,
    xml_src: Path,
    cer_dst: Path,
) -> int:
    cer_dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        _run_cmd([str(python_exe), str(cer_generator), str(xml_src), str(cer_dst)], timeout=60)
    except RuntimeError:
        return -1

    if not cer_dst.is_file():
        return -1

    try:
        cer_obj = json.loads(cer_dst.read_text(encoding="utf-8"))
        file_block = cer_obj.get("file")
        if isinstance(file_block, dict):
            path_old = (file_block.get("path_old") or "").strip()
            path_new = (file_block.get("path_new") or "").strip()
            if path_old == "" and path_new == "":
                cer_obj.pop("file", None)
                cer_dst.write_text(json.dumps(cer_obj, indent=2, ensure_ascii=False), encoding="utf-8")

        events = cer_obj.get("events", [])
        return len(events) if isinstance(events, list) else 0
    except (json.JSONDecodeError, OSError):
        return -1


def build_commit_record(
    commit: CommitMeta,
    diff_text: str,
    cer_files: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "commit_id": commit.commit_id,
        "repo": commit.repo,
        "diff": diff_text,
        "commit_message": commit.message,
        "cer_files": cer_files,
        "cer_file_count": len(cer_files),
    }


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    for attempt in range(8):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.2 * (attempt + 1))
        except OSError as exc:
            if getattr(exc, "winerror", None) == 5 and attempt < 7:
                time.sleep(0.2 * (attempt + 1))
                continue
            raise
