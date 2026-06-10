#!/usr/bin/env python3
"""Build a Java CER dataset from omg_data_preprocessed.xlsx.

The output follows the same MCMD/Catch2-style schema as the existing
dataset builders:

- processed_dataset.json
- raw_commits/
- cer_outputs/
- logs/
- checkpoints/

Unlike the C++ builder, this script reads the exact commit list from the
spreadsheet and processes Java commits only. It also does not apply any XML
line-count filter; XML files are accepted as long as they parse correctly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

try:
    from openpyxl import load_workbook
except ImportError as exc:
    print(f"Error: openpyxl is required: {exc}")
    sys.exit(1)


CHECKPOINT_EVERY = 10
DEFAULT_CLONE_DEPTH = 0


@dataclass
class TargetCommit:
    row_number: int
    repo: str
    commit_id: str
    commit_url: str
    target_hm: str
    target_omg: str


@dataclass
class CommitMeta:
    commit_id: str
    parent_id: str
    message: str
    changed_files: List[str]
    repo: str
    commit_url: str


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
        raise RuntimeError(f"Command error: {exc}")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", errors="replace")


def _append_line(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", errors="replace") as handle:
        handle.write(line.rstrip("\n") + "\n")


def _sanitize_path_for_filename(rel_path: str) -> str:
    hash_val = hashlib.md5(rel_path.encode("utf-8")).hexdigest()[:8]
    base_name = Path(rel_path).stem[:20]
    return f"{base_name}_{hash_val}"


def _is_java_file(path: str) -> bool:
    return Path(path).suffix.lower() == ".java"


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


def _load_targets(source_xlsx: Path) -> List[TargetCommit]:
    workbook = load_workbook(source_xlsx, read_only=True, data_only=True)
    sheet = workbook.active
    headers = [sheet.cell(1, column).value for column in range(1, sheet.max_column + 1)]
    header_index = {str(name): index + 1 for index, name in enumerate(headers) if name is not None}

    required = ["commit_url", "commit", "project", "HM", "OMG"]
    missing = [name for name in required if name not in header_index]
    if missing:
        raise ValueError(f"Missing required columns in {source_xlsx}: {missing}")

    targets: List[TargetCommit] = []
    for row_number in range(2, sheet.max_row + 1):
        commit_id = str(sheet.cell(row_number, header_index["commit"]).value or "").strip()
        repo = str(sheet.cell(row_number, header_index["project"]).value or "").strip()
        commit_url = str(sheet.cell(row_number, header_index["commit_url"]).value or "").strip()
        target_hm = str(sheet.cell(row_number, header_index["HM"]).value or "").strip()
        target_omg = str(sheet.cell(row_number, header_index["OMG"]).value or "").strip()

        if not commit_id or not repo:
            continue

        targets.append(
            TargetCommit(
                row_number=row_number,
                repo=repo,
                commit_id=commit_id,
                commit_url=commit_url,
                target_hm=target_hm,
                target_omg=target_omg,
            )
        )

    return targets


def _group_targets_by_repo(targets: List[TargetCommit]) -> List[tuple[str, List[TargetCommit]]]:
    grouped: "OrderedDict[str, List[TargetCommit]]" = OrderedDict()
    for target in targets:
        grouped.setdefault(target.repo, []).append(target)
    return list(grouped.items())


def _prepare_repo_workspace(repo_name: str, temp_root: Path) -> Path:
    repo_path = temp_root / repo_name.replace("/", "_")
    repo_path.mkdir(parents=True, exist_ok=True)

    git_dir = repo_path / ".git"
    if not git_dir.exists():
        _run_cmd(["git", "init"], cwd=repo_path, timeout=30)
        _run_cmd(["git", "remote", "add", "origin", f"https://github.com/{repo_name}.git"], cwd=repo_path, timeout=30)

    return repo_path


def _fetch_commit_revision(repo_path: Path, commit_id: str, depth: int) -> bool:
    try:
        _run_cmd(["git", "fetch", "--depth", str(depth), "origin", commit_id], cwd=repo_path, timeout=120)
        return True
    except RuntimeError:
        return False


def _read_commit_meta(repo_path: Path, commit_id: str, repo_name: str, commit_url: str) -> Optional[CommitMeta]:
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
            ["git", "diff-tree", "--first-parent", "--no-commit-id", "--name-only", "-r", commit_id],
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
        commit_url=commit_url,
    )


def _validate_commit(commit: CommitMeta) -> Optional[str]:
    if not commit.changed_files:
        return "no_changed_files"

    if any(not _is_java_file(path) for path in commit.changed_files):
        return "has_non_java_changed_files"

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


def _run_sourcediff(
    srcdiff_exe: Path,
    old_file: Path,
    new_file: Path,
    xml_path: Path,
) -> bool:
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = _run_cmd(
            [
                str(srcdiff_exe),
                str(old_file),
                str(new_file),
                "-l",
                "Java",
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
    java_files = [path for path in commit.changed_files if _is_java_file(path)]

    for rel_path in java_files:
        old_content = _git_show_blob(repo_path, commit.parent_id, rel_path)
        new_content = _git_show_blob(repo_path, commit.commit_id, rel_path)

        # Support added/deleted Java files by diffing against an empty side.
        if old_content is None and new_content is None:
            continue
        if old_content is None:
            old_content = ""
        if new_content is None:
            new_content = ""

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
    try:
        import xml.etree.ElementTree as ET

        ET.parse(path)
        return True
    except (ET.ParseError, OSError):
        return False


def filter_valid_xml_files(xml_paths: List[Path]) -> List[Path]:
    valid: List[Path] = []
    for xml_path in xml_paths:
        if _is_valid_xml(xml_path):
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
    target: TargetCommit,
) -> Dict[str, Any]:
    return {
        "commit_id": commit.commit_id,
        "repo": commit.repo,
        "diff": diff_text,
        # Backward-compatible field used by existing scripts.
        "target": target.target_hm,
        "target_hm": target.target_hm,
        "target_omg": target.target_omg,
        "commit_message": commit.message,
        "cer_files": cer_files,
        "cer_file_count": len(cer_files),
    }
