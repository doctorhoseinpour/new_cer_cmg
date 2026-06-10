#!/usr/bin/env python3
"""Generate ablation dataset variants from CER, raw diffs, and commit messages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def load_cer(path: Path) -> Optional[Dict[str, object]]:
    try:
        return json.loads(read_text(path))
    except json.JSONDecodeError:
        return None


def list_commit_dirs(dataset_root: Path) -> List[Path]:
    return [p for p in dataset_root.iterdir() if p.is_dir() and len(p.name) == 40]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate ablation dataset variants.")
    parser.add_argument("--dataset", required=True, help="Dataset root (e.g., .../datasets/catch2)")
    return parser.parse_args()


def build_payload(
    commit: str,
    file_path: str,
    message: str,
    cer_text: Optional[str],
    diff_text: Optional[str],
) -> Dict[str, object]:
    payload: Dict[str, object] = {
        "commit": commit,
        "file": file_path,
        "target": message.strip(),
    }
    if cer_text is not None:
        payload["cer"] = cer_text
    if diff_text is not None:
        payload["diff"] = diff_text
    return payload


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset)

    variants_root = dataset_root / "variants"
    v1_root = variants_root / "v1_cer_msg"
    v2_root = variants_root / "v2_diff_msg"
    v3_root = variants_root / "v3_rawdiff_cer_msg"

    for commit_dir in list_commit_dirs(dataset_root):
        meta_path = commit_dir / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(read_text(meta_path))
        message = str(meta.get("message", "")).strip()
        if not message:
            continue

        cer_dir = commit_dir / "cer"
        diff_dir = commit_dir / "diffs"
        if not cer_dir.exists() or not diff_dir.exists():
            continue

        for cer_path in cer_dir.glob("*_CER.json"):
            cer_obj = load_cer(cer_path)
            if not cer_obj:
                continue
            file_path = ""
            file_block = cer_obj.get("file")
            if isinstance(file_block, dict):
                file_path = str(file_block.get("path_new", "")) or str(file_block.get("path_old", ""))

            base_name = cer_path.name.replace("_CER.json", "")
            diff_path = diff_dir / f"{base_name}.diff"
            if not diff_path.exists():
                continue

            cer_text = json.dumps(cer_obj, ensure_ascii=True)
            diff_text = read_text(diff_path)

            v1_payload = build_payload(commit_dir.name, file_path, message, cer_text, None)
            v2_payload = build_payload(commit_dir.name, file_path, message, None, diff_text)
            v3_payload = build_payload(commit_dir.name, file_path, message, cer_text, diff_text)

            out_name = f"{base_name}.json"
            write_json(v1_root / commit_dir.name / out_name, v1_payload)
            write_json(v2_root / commit_dir.name / out_name, v2_payload)
            write_json(v3_root / commit_dir.name / out_name, v3_payload)


if __name__ == "__main__":
    main()
