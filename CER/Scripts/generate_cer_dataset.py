#!/usr/bin/env python3
"""Extract commits from the catch2 repository. Generate CER datasets from git commits using srcDiff and CER_generator."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List


def run(cmd: List[str], cwd: Path, check: bool = True) -> str:
    result = subprocess.run(
        cmd,
        cwd=str(cwd),
        check=check,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.stdout.strip()


def run_result(cmd: List[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def git_show_blob(repo: Path, rev: str, rel_path: str) -> str | None:
    try:
        return run(["git", "show", f"{rev}:{rel_path}"], cwd=repo, check=True)
    except subprocess.CalledProcessError:
        return None


def git_file_list(repo: Path, commit: str, globs: List[str]) -> List[str]:
    cmd = ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", commit, "--"] + globs
    output = run(cmd, cwd=repo, check=True)
    return [line for line in output.splitlines() if line.strip()]


def detect_language(rel_path: str) -> str:
    ext = Path(rel_path).suffix.lower()
    if ext == ".c":
        return "C"
    return "C++"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def sanitize_rel_path(rel_path: str) -> str:
    return rel_path.replace("/", "_").replace("\\", "_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate CER dataset from git commits.")
    parser.add_argument("--repo", required=True, help="Path to git repo")
    parser.add_argument("--out", required=True, help="Output dataset root")
    parser.add_argument("--count", type=int, default=100, help="Number of commits from HEAD")
    parser.add_argument("--srcdiff", required=True, help="Path to srcdiff executable")
    parser.add_argument("--cer", required=True, help="Path to CER_generator.py")
    parser.add_argument(
        "--globs",
        nargs="+",
        default=["*.c", "*.cpp", "*.h", "*.hpp"],
        help="File globs to include",
    )
    parser.add_argument(
        "--skip-errors",
        action="store_true",
        default=True,
        help="Skip creating error logs on failures (default: True)",
    )
    parser.add_argument(
        "--skip-tmp",
        action="store_true",
        default=True,
        help="Skip creating tmp folder with source files (default: True)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo = Path(args.repo)
    out_root = Path(args.out)
    srcdiff = Path(args.srcdiff)
    cer = Path(args.cer)
    
    # Create a persistent temp directory for all processing
    with tempfile.TemporaryDirectory() as global_tmpdir:
        global_tmpdir = Path(global_tmpdir)

        commits = run(["git", "rev-list", f"--max-count={args.count}", "HEAD"], cwd=repo).splitlines()

        for commit in commits:
            parents = run(["git", "rev-list", "--parents", "-n", "1", commit], cwd=repo).split()
            if len(parents) < 2:
                continue
            parent = parents[1]

            meta = {
                "commit": commit,
                "parent": parent,
                "message": run(["git", "show", "-s", "--format=%B", commit], cwd=repo),
                "author": run(["git", "show", "-s", "--format=%an", commit], cwd=repo),
                "date": run(["git", "show", "-s", "--format=%ad", commit], cwd=repo),
            }

            commit_dir = out_root / commit
            write_text(commit_dir / "meta.json", json.dumps(meta, indent=2))

            rel_files = git_file_list(repo, commit, args.globs)
            if not rel_files:
                continue

            for rel_path in rel_files:
                old_text = git_show_blob(repo, parent, rel_path)
                new_text = git_show_blob(repo, commit, rel_path)
                if old_text is None or new_text is None:
                    continue

                safe_name = sanitize_rel_path(rel_path)
                
                # Use global temp directory for processing
                tmp_subdir = global_tmpdir / commit / safe_name
                tmp_subdir.mkdir(parents=True, exist_ok=True)
                old_path = tmp_subdir / f"{safe_name}.old"
                new_path = tmp_subdir / f"{safe_name}.new"
                write_text(old_path, old_text)
                write_text(new_path, new_text)
                
                # Store tmp locally only if not skipping
                if not args.skip_tmp:
                    local_tmp_dir = commit_dir / "tmp"
                    local_tmp_dir.mkdir(parents=True, exist_ok=True)
                    write_text(local_tmp_dir / f"{safe_name}.old", old_text)
                    write_text(local_tmp_dir / f"{safe_name}.new", new_text)

                xml_path = commit_dir / "xml" / f"{safe_name}_diff.xml"
                lang = detect_language(rel_path)

                xml_path.parent.mkdir(parents=True, exist_ok=True)

                srcdiff_result = run_result([
                    str(srcdiff),
                    str(old_path),
                    str(new_path),
                    "-l",
                    lang,
                    "-o",
                    str(xml_path),
                ], cwd=repo)
                if srcdiff_result.returncode != 0:
                    if not args.skip_errors:
                        write_text(
                            commit_dir / "errors" / f"{safe_name}.srcdiff.log",
                            srcdiff_result.stderr or srcdiff_result.stdout,
                        )
                    continue

                cer_path = commit_dir / "cer" / f"{safe_name}_CER.json"
                cer_path.parent.mkdir(parents=True, exist_ok=True)
                cer_result = run_result([
                    sys.executable,
                    str(cer),
                    str(xml_path),
                    str(cer_path),
                    "--path-old",
                    rel_path,
                    "--path-new",
                    rel_path,
                    "--commit-old",
                    parent,
                    "--commit-new",
                    commit,
                ], cwd=repo)
                if cer_result.returncode != 0:
                    if not args.skip_errors:
                        write_text(
                            commit_dir / "errors" / f"{safe_name}.cer.log",
                            cer_result.stderr or cer_result.stdout,
                        )
                    continue

                raw_diff = run(["git", "show", commit, "--", rel_path], cwd=repo)
                write_text(commit_dir / "diffs" / f"{safe_name}.diff", raw_diff)


if __name__ == "__main__":
    main()
