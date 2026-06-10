#!/usr/bin/env python3
"""Generate srcdiff XML outputs for omega dataset commits and save them.

Writes XML files to <dataset_root>/xml_outputs/<repo_name>/<commit_id>/<file>.xml
Uses functions from Scripts/build_java_dataset.py for git access and srcdiff resolution.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate XMLs for omega commits using srcdiff")
    parser.add_argument("--dataset-root", type=Path, default=Path("DATASETS/omega_java_381_v2"))
    parser.add_argument("--processed-json", type=Path, default=None)
    parser.add_argument("--max-commits", type=int, default=0)
    parser.add_argument("--depth", type=int, default=2, help="git fetch depth per commit")
    return parser.parse_args()


def _load_build_java_module(workspace_root: Path):
    module_path = workspace_root / "Scripts" / "build_java_dataset.py"
    spec = importlib.util.spec_from_file_location("build_java_dataset", str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_entries(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected top-level array in {path}")
    return [x for x in payload if isinstance(x, dict)]


def main() -> int:
    args = parse_args()
    workspace_root = Path(__file__).resolve().parent.parent
    dataset_root = args.dataset_root.resolve()
    processed_json = (args.processed_json or (dataset_root / "processed_dataset.json")).resolve()

    if not processed_json.is_file():
        print(f"[error] processed dataset not found: {processed_json}", file=sys.stderr)
        return 2

    bjd = _load_build_java_module(workspace_root)

    srcdiff_exe = bjd._resolve_srcdiff(workspace_root)

    entries = _load_entries(processed_json)

    # Group by repo -> list of commit ids
    by_repo: Dict[str, List[str]] = defaultdict(list)
    for entry in entries:
        repo = str(entry.get("repo", "")).strip()
        commit_id = str(entry.get("commit_id", "")).strip()
        if not repo or not commit_id:
            continue
        by_repo[repo].append(commit_id)

    repo_items: List[Tuple[str, List[str]]] = list(by_repo.items())
    if args.max_commits > 0:
        # truncate across repos conservatively
        total = 0
        new_items: List[Tuple[str, List[str]]] = []
        for repo, commits in repo_items:
            sel = []
            for c in commits:
                if total >= args.max_commits:
                    break
                sel.append(c)
                total += 1
            if sel:
                new_items.append((repo, sel))
            if total >= args.max_commits:
                break
        repo_items = new_items

    total_commits = sum(len(v) for _, v in repo_items)
    print(f"[scan] repos={len(repo_items)} commits={total_commits}")

    with tempfile.TemporaryDirectory(prefix="gen_omega_xml_") as temp_dir_str:
        temp_root = Path(temp_dir_str)

        for repo_name, commit_list in repo_items:
            print(f"[repo] {repo_name} commits={len(commit_list)}")
            repo_path = bjd._prepare_repo_workspace(repo_name, temp_root)

            for commit_id in commit_list:
                if not bjd._fetch_commit_revision(repo_path, commit_id, depth=args.depth):
                    print(f"  [skip] {commit_id}: fetch_failed")
                    continue

                commit_meta = bjd._read_commit_meta(repo_path, commit_id, repo_name, "")
                if commit_meta is None:
                    print(f"  [skip] {commit_id}: commit_meta_unavailable")
                    continue

                commit_xml_dir = dataset_root / "xml_outputs" / repo_name.replace("/", "_") / commit_id
                commit_xml_dir.mkdir(parents=True, exist_ok=True)

                # We'll replicate the run_sourcediff_for_commit logic but write XMLs into commit_xml_dir
                java_files = [path for path in commit_meta.changed_files if bjd._is_java_file(path)]
                xml_paths = []

                for rel_path in java_files:
                    old_content = bjd._git_show_blob(repo_path, commit_meta.parent_id, rel_path)
                    new_content = bjd._git_show_blob(repo_path, commit_meta.commit_id, rel_path)

                    if old_content is None and new_content is None:
                        continue
                    if old_content is None:
                        old_content = ""
                    if new_content is None:
                        new_content = ""

                    safe_name = bjd._sanitize_path_for_filename(rel_path)
                    work_dir = temp_root / commit_meta.commit_id / safe_name
                    work_dir.mkdir(parents=True, exist_ok=True)

                    old_file = work_dir / f"{safe_name}.old"
                    new_file = work_dir / f"{safe_name}.new"
                    xml_path = commit_xml_dir / f"{safe_name}.xml"

                    # Strip UTF-8 BOM if present
                    if old_content.startswith("\ufeff"):
                        old_content = old_content.lstrip("\ufeff")
                    if new_content.startswith("\ufeff"):
                        new_content = new_content.lstrip("\ufeff")

                    bjd._write_text(old_file, old_content)
                    bjd._write_text(new_file, new_content)

                    if bjd._run_sourcediff(srcdiff_exe, old_file, new_file, xml_path):
                        xml_paths.append(xml_path)

                valid_xml_paths = bjd.filter_valid_xml_files(xml_paths)
                print(f"  [commit] {commit_id}: xmls_generated={len(valid_xml_paths)}")

    print("[done] All requested commits processed (see xml_outputs folder)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())