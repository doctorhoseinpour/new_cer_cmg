#!/usr/bin/env python3
"""Prepare commit-level prompt datasets with few-shot splits."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare prompt datasets from JSONL variants.")
    parser.add_argument("--jsonl-root", required=True, help="Path to variants/jsonl directory")
    parser.add_argument("--out-root", required=True, help="Output root for commit_message_generation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for few-shot selection")
    parser.add_argument("--few-shot", type=int, default=5, help="Number of few-shot commits")
    return parser.parse_args()


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True))
            f.write("\n")


def strip_target(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    stripped: List[Dict[str, object]] = []
    for row in rows:
        new_row = dict(row)
        new_row.pop("target", None)
        new_row.pop("target_hm", None)
        new_row.pop("target_omg", None)
        stripped.append(new_row)
    return stripped


def with_reference_key(rows: List[Dict[str, object]], key: str) -> List[Dict[str, object]]:
    """Create rows where `target` is bound to a specific reference key."""
    mapped: List[Dict[str, object]] = []
    for row in rows:
        new_row = dict(row)
        preferred = str(new_row.get(key, "") or "").strip()
        fallback = str(new_row.get("target", "") or "").strip()
        new_row["target"] = preferred or fallback
        mapped.append(new_row)
    return mapped


def main() -> None:
    args = parse_args()
    jsonl_root = Path(args.jsonl_root)
    out_root = Path(args.out_root)

    variants = [
        "v1_cer_msg",
        "v2_diff_msg",
        "v3_rawdiff_cer_msg",
    ]

    # Use v3 as source of truth for commit list
    v3_path = jsonl_root / "v3_rawdiff_cer_msg.jsonl"
    v3_rows = read_jsonl(v3_path)
    commit_ids = [row.get("commit_new", "") for row in v3_rows if row.get("commit_new")]

    rng = random.Random(args.seed)
    few_shot_ids = set(rng.sample(commit_ids, k=min(args.few_shot, len(commit_ids))))
    eval_ids = [cid for cid in commit_ids if cid not in few_shot_ids]

    # Save split ids
    splits_dir = out_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    (splits_dir / "few_shot_ids.txt").write_text("\n".join(sorted(few_shot_ids)), encoding="utf-8")
    (splits_dir / "eval_ids.txt").write_text("\n".join(eval_ids), encoding="utf-8")

    for variant in variants:
        src_path = jsonl_root / f"{variant}.jsonl"
        rows = read_jsonl(src_path)

        few_shot_rows = [row for row in rows if row.get("commit_new") in few_shot_ids]
        eval_rows = [row for row in rows if row.get("commit_new") not in few_shot_ids]

        # Write few-shot examples (with targets)
        few_shot_out = out_root / "prompts" / "few-shot" / variant / "examples.jsonl"
        write_jsonl(few_shot_out, few_shot_rows)

        # Write evaluation inputs (targets removed)
        eval_inputs = strip_target(eval_rows)
        zero_shot_out = out_root / "prompts" / "zero-shot" / variant / "eval_inputs.jsonl"
        few_shot_eval_out = out_root / "prompts" / "few-shot" / variant / "eval_inputs.jsonl"
        write_jsonl(zero_shot_out, eval_inputs)
        write_jsonl(few_shot_eval_out, eval_inputs)

        # Write evaluation targets (with targets)
        eval_targets_out = out_root / "evaluation" / variant / "eval_targets.jsonl"
        write_jsonl(eval_targets_out, eval_rows)

        # Write explicit dual-reference target files when available.
        eval_targets_hm_out = out_root / "evaluation" / variant / "eval_targets_hm.jsonl"
        eval_targets_omg_out = out_root / "evaluation" / variant / "eval_targets_omg.jsonl"
        write_jsonl(eval_targets_hm_out, with_reference_key(eval_rows, "target_hm"))
        write_jsonl(eval_targets_omg_out, with_reference_key(eval_rows, "target_omg"))

    print("Prepared prompt datasets:")
    print(f"  Few-shot commits: {len(few_shot_ids)}")
    print(f"  Eval commits: {len(eval_ids)}")
