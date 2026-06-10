#!/usr/bin/env python3
"""Prepare omega commit-message samples with CER payloads for inference."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a sampled JSONL file from omega_java_381 processed dataset"
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("../datasets/omega_java_381"),
        help="Path to omega_java_381 directory",
    )
    parser.add_argument(
        "--processed-dataset-file",
        type=Path,
        default=None,
        help="Optional explicit processed dataset JSON file. Defaults to dataset-root/processed_dataset.json.",
    )
    parser.add_argument(
        "--out-file",
        type=Path,
        default=Path("data/omega_15_eval.jsonl"),
        help="Output JSONL path",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=15,
        help="Number of commits to sample",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic sampling",
    )
    parser.add_argument(
        "--human-target-field",
        type=str,
        default="target_hm",
        help="Field to expose as ref_human_with_context",
    )
    parser.add_argument(
        "--omg-target-field",
        type=str,
        default="target_omg",
        help="Field to expose as ref_omg_with_context",
    )
    parser.add_argument(
        "--include-diff",
        action="store_true",
        help="Include raw diff in the input payload (default: CER only)",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    # Use utf-8-sig to transparently handle BOM-prefixed JSON files.
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def load_cer_events(dataset_root: Path, cer_files: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cer_payload: List[Dict[str, Any]] = []

    for cer_file in cer_files:
        rel_path = cer_file.get("cer_path", "")
        if not rel_path:
            continue

        cer_path = dataset_root / rel_path
        if not cer_path.exists():
            continue

        data = load_json(cer_path)
        cer_payload.append(
            {
                "file_name": cer_file.get("file_name", ""),
                "cer_path": rel_path,
                "events": data.get("events", []),
            }
        )

    return cer_payload


def main() -> None:
    args = parse_args()

    processed_path = args.processed_dataset_file or (args.dataset_root / "processed_dataset.json")
    if not processed_path.exists():
        raise FileNotFoundError(f"Missing dataset file: {processed_path}")

    records = load_json(processed_path)
    if not isinstance(records, list):
        raise ValueError("processed_dataset.json must be a list of commit entries")

    if args.sample_count <= 0:
        raise ValueError("--sample-count must be > 0")

    count = min(args.sample_count, len(records))
    rng = random.Random(args.seed)
    sampled = rng.sample(records, k=count)

    args.out_file.parent.mkdir(parents=True, exist_ok=True)

    with args.out_file.open("w", encoding="utf-8") as f:
        for item in sampled:
            cer_payload = load_cer_events(args.dataset_root, item.get("cer_files", []))

            model_input: Dict[str, Any] = {"cer": cer_payload}
            if isinstance(item.get("context"), dict):
                model_input["context"] = item.get("context", {})
            if isinstance(item.get("context_file_importance"), dict):
                model_input["context_file_importance"] = item.get("context_file_importance", {})
            if args.include_diff:
                model_input["diff"] = item.get("diff", "")

            row = {
                "commit_id": item.get("commit_id", ""),
                "repo": item.get("repo", ""),
                "input": model_input,
                "target": item.get(args.human_target_field, item.get("commit_message", "")),
                "ref_human_with_context": item.get(args.human_target_field, item.get("commit_message", "")),
                "ref_omg_with_context": item.get(args.omg_target_field, ""),
            }
            f.write(json.dumps(row, ensure_ascii=True))
            f.write("\n")

    print("Prepared omega sample file")
    print(f"  Dataset root: {args.dataset_root}")
    print(f"  Total source entries: {len(records)}")
    print(f"  Sample count: {count}")
    print(f"  Output: {args.out_file}")


if __name__ == "__main__":
    main()
