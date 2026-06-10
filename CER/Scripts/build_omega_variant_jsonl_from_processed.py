#!/usr/bin/env python3
"""Build v1/v2/v3 commit-level JSONL variant files from omega processed dataset.

Input: processed_dataset*.json (list of commit records)
Output: variants/jsonl/{v1_cer_msg,v2_diff_msg,v3_rawdiff_cer_msg}.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build variant JSONL files from omega processed dataset")
    parser.add_argument("--input", required=True, help="Path to processed_dataset*.json")
    parser.add_argument("--out-root", required=True, help="Root output directory containing variants/jsonl")
    return parser.parse_args()


def read_json(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if not isinstance(data, list):
        raise ValueError("Expected top-level JSON array")
    return data


def normalize_cer_entries(cer_files: Any) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    if not isinstance(cer_files, list):
        return entries

    for item in cer_files:
        if not isinstance(item, dict):
            continue

        file_path = str(item.get("file") or "")
        events = item.get("events", [])

        if not file_path and isinstance(item.get("file"), dict):
            file_path = str(item["file"].get("path_new") or item["file"].get("path_old") or "")

        if not isinstance(events, list):
            events = []

        entries.append({"file": file_path, "events": events})

    return entries


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True))
            f.write("\n")


def build_rows(records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    v1_rows: List[Dict[str, Any]] = []
    v2_rows: List[Dict[str, Any]] = []
    v3_rows: List[Dict[str, Any]] = []

    for record in records:
        commit_new = str(record.get("commit_id", "") or "")
        if not commit_new:
            continue

        commit_old = ""
        target = str(record.get("target", "") or "")
        target_hm = str(record.get("target_hm", "") or "")
        target_omg = str(record.get("target_omg", "") or "")

        diff_text = str(record.get("diff", "") or "")
        cer_entries = normalize_cer_entries(record.get("cer_files"))
        context_text = str(record.get("context_text_first3", "") or "")

        base = {
            "commit_new": commit_new,
            "commit_old": commit_old,
            "target": target,
            "target_hm": target_hm,
            "target_omg": target_omg,
        }
        if context_text:
            base["context_text_first3"] = context_text

        if cer_entries:
            v1_row = dict(base)
            v1_row["input"] = {"cer": cer_entries}
            v1_rows.append(v1_row)

        if diff_text:
            v2_row = dict(base)
            v2_row["input"] = {"diff": diff_text}
            v2_rows.append(v2_row)

        if cer_entries and diff_text:
            v3_row = dict(base)
            v3_row["input"] = {"diff": diff_text, "cer": cer_entries}
            v3_rows.append(v3_row)

    return {
        "v1_cer_msg": v1_rows,
        "v2_diff_msg": v2_rows,
        "v3_rawdiff_cer_msg": v3_rows,
    }


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    out_root = Path(args.out_root)

    records = read_json(in_path)
    by_variant = build_rows(records)

    jsonl_root = out_root / "variants" / "jsonl"
    write_jsonl(jsonl_root / "v1_cer_msg.jsonl", by_variant["v1_cer_msg"])
    write_jsonl(jsonl_root / "v2_diff_msg.jsonl", by_variant["v2_diff_msg"])
    write_jsonl(jsonl_root / "v3_rawdiff_cer_msg.jsonl", by_variant["v3_rawdiff_cer_msg"])

    print("Built omega variant JSONL files")
    for variant, rows in by_variant.items():
        print(f"  {variant}: {len(rows)}")
    print(f"Output root: {out_root}")


if __name__ == "__main__":
    main()