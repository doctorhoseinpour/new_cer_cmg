#!/usr/bin/env python3
"""
MCMD C++ CER Dataset Builder

Builds a 100-sample CER dataset from MCMD's C++ repo corpus using shallow clones.
Each repo is cloned, sampled (max 10 commits), processed, then deleted.
Follows catch2_69 format exactly.
"""

from __future__ import annotations

import argparse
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
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

MIN_MSG_WORDS = 5
MAX_MSG_WORDS = 20
MAX_XML_LINES = 200
CHECKPOINT_EVERY = 10
DEFAULT_COMMIT_DEPTH = 500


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
    except subprocess.CalledProcessError as e:
        if check:
            raise RuntimeError(f"Command failed with exit code {e.returncode}: {' '.join(cmd)}")
        return e
    except Exception as e:
        raise RuntimeError(f"Command error: {str(e)}")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", errors="replace")


def _append_line(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", errors="replace") as fh:
        fh.write(line.rstrip("\n") + "\n")


def _sanitize_path_for_filename(rel_path: str) -> str:
    """Create a short hash-based filename to avoid Windows path length limits."""
    hash_val = hashlib.md5(rel_path.encode()).hexdigest()[:8]
    # Keep first part of filename for readability
    base_name = Path(rel_path).stem[:20]
    return f"{base_name}_{hash_val}"


def _is_cpp_file(path: str) -> bool:
    return Path(path).suffix.lower() == ".cpp"


def _count_cpp_files(files: List[str]) -> int:
    return sum(1 for path in files if _is_cpp_file(path))


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text.strip()))


def load_unique_repos(repo_list_path: Path) -> List[str]:
    """Load unique repos from MCMD repo list."""
    lines = repo_list_path.read_text(encoding="utf-8", errors="replace").splitlines()
    repos = [line.strip() for line in lines if line.strip()]
    unique = sorted(set(repos))
    return unique


def _read_commit_meta(repo_path: Path, commit_id: str, repo_name: str) -> Optional[CommitMeta]:
    """Read commit metadata from git."""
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
    """Validate commit against filter rules."""
    if not commit.changed_files:
        return "no_changed_files"

    if any(not _is_cpp_file(path) for path in commit.changed_files):
        return "has_non_cpp_changed_files"

    msg_words = _word_count(commit.message)
    if msg_words < MIN_MSG_WORDS or msg_words > MAX_MSG_WORDS:
        return f"msg_word_count_out_of_range_{msg_words}"

    return None


def extract_commit_diff(repo_path: Path, commit: CommitMeta) -> str:
    """Extract full diff for commit."""
    try:
        return _run_cmd(
            ["git", "diff", commit.parent_id, commit.commit_id],
            cwd=repo_path,
            timeout=60,
        ).stdout
    except RuntimeError:
        return ""


def _git_show_blob(repo_path: Path, rev: str, rel_path: str) -> Optional[str]:
    """Fetch file content at a git revision."""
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
    """Find SourceDiff executable."""
    candidates = [
        workspace_root / "srcDiff" / "build" / "bin" / "Release" / "srcdiff.exe",
        workspace_root / "srcDiff" / "build" / "bin" / "Debug" / "srcdiff.exe",
        workspace_root / "srcDiff" / "build" / "bin" / "srcdiff",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"SourceDiff not found in expected paths")


def _run_sourcediff(
    srcdiff_exe: Path,
    old_file: Path,
    new_file: Path,
    xml_path: Path,
) -> bool:
    """Run SourceDiff on file pair."""
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = _run_cmd(
            [
                str(srcdiff_exe),
                str(old_file),
                str(new_file),
                "-l", "C++",
                "-o", str(xml_path),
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
    """Run SourceDiff for all changed .cpp files."""
    xml_paths: List[Path] = []

    cpp_files = [path for path in commit.changed_files if _is_cpp_file(path)]
    for rel_path in cpp_files:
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

        if _run_sourcediff(srcdiff_exe, old_file, new_file, xml_path):
            xml_paths.append(xml_path)

    return xml_paths


def _is_valid_xml(path: Path) -> bool:
    """Check if XML is parseable."""
    try:
        ET.parse(path)
        return True
    except (ET.ParseError, OSError):
        return False


def filter_valid_xml_files(xml_paths: List[Path], max_lines: int = MAX_XML_LINES) -> List[Path]:
    """Filter XML files by validity and line count."""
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
    """Convert XML to CER JSON."""
    cer_dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = _run_cmd(
            [str(python_exe), str(cer_generator), str(xml_src), str(cer_dst)],
            timeout=60,
        )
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
    """Build final commit record."""
    return {
        "commit_id": commit.commit_id,
        "repo": commit.repo,
        "diff": diff_text,
        "commit_message": commit.message,
        "cer_files": cer_files,
        "cer_file_count": len(cer_files),
    }


def save_json(path: Path, payload: Any) -> None:
    """Save JSON with atomic write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    # Windows can briefly lock files (indexer/AV/parallel readers), so retry replace.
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


def _prepare_dirs(out_root: Path) -> Dict[str, Path]:
    """Create output directories."""
    paths = {
        "cer_outputs": out_root / "cer_outputs",
        "raw_commits": out_root / "raw_commits",
        "logs": out_root / "logs",
        "checkpoints": out_root / "checkpoints",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def _save_raw_commit_artifacts(raw_root: Path, commit: CommitMeta, diff_text: str) -> None:
    """Save raw commit diff and metadata."""
    commit_raw_dir = raw_root / commit.commit_id
    commit_raw_dir.mkdir(parents=True, exist_ok=True)

    _write_text(commit_raw_dir / "commit.diff", diff_text)

    meta = {
        "commit_id": commit.commit_id,
        "repo": commit.repo,
        "parent_id": commit.parent_id,
        "message": commit.message,
        "changed_files": commit.changed_files,
    }
    _write_text(commit_raw_dir / "meta.json", json.dumps(meta, indent=2, ensure_ascii=False))


def _save_checkpoint(checkpoint_path: Path, state: Dict[str, Any]) -> None:
    """Save resumable checkpoint."""
    save_json(checkpoint_path, state)
