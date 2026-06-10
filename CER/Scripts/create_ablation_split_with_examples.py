#!/usr/bin/env python3
"""
Create leak-free ablation datasets from an oversampled multi-repo pool.

Given an input processed_dataset.json (N > final_size), this script:
1) Reserves one-shot and few-shot example commits.
2) Builds a final evaluation set with exactly final_size commits, disjoint from examples.
3) Writes catch2_69-style example artifacts for cer_only, diff_only, and full variants.
4) Writes final dataset + variants + split manifest.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create leak-free final 150 + examples split")
    parser.add_argument("--input", type=Path, required=True, help="Path to oversampled processed_dataset.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for final split artifacts")
    parser.add_argument("--final-size", type=int, default=150, help="Final evaluation dataset size")
    parser.add_argument("--one-shot-size", type=int, default=1, help="Number of one-shot example commits")
    parser.add_argument("--few-shot-size", type=int, default=3, help="Number of few-shot example commits")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic split")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def normalize_entries(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        cid = str(entry.get("commit_id", "")).strip()
        msg = str(entry.get("commit_message", "")).strip()
        diff = str(entry.get("diff", ""))
        if not cid or not msg or not diff:
            continue
        normalized.append(entry)
    return normalized


def select_examples_and_final(
    entries: List[Dict[str, Any]],
    final_size: int,
    one_shot_size: int,
    few_shot_size: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)

    # Keep only entries that can support all variants.
    candidate_examples = [
        e
        for e in entries
        if isinstance(e.get("cer_files"), list) and len(e.get("cer_files", [])) > 0
    ]

    reserve_count = one_shot_size + few_shot_size
    if len(entries) < final_size + reserve_count:
        raise ValueError(
            f"Not enough entries: have {len(entries)}, need at least {final_size + reserve_count} "
            f"(final={final_size}, reserved_examples={reserve_count})."
        )
    if len(candidate_examples) < reserve_count:
        raise ValueError(
            f"Not enough example-capable entries with CER files: have {len(candidate_examples)}, "
            f"need {reserve_count}."
        )

    shuffled_candidates = candidate_examples[:]
    rng.shuffle(shuffled_candidates)

    one_shot_entries = shuffled_candidates[:one_shot_size]
    few_shot_entries = shuffled_candidates[one_shot_size : one_shot_size + few_shot_size]

    reserved_ids = {e["commit_id"] for e in (one_shot_entries + few_shot_entries)}
    remaining = [e for e in entries if e["commit_id"] not in reserved_ids]

    rng.shuffle(remaining)
    final_entries = remaining[:final_size]

    return one_shot_entries, few_shot_entries, final_entries


def load_cer_events_for_entry(entry: Dict[str, Any], dataset_root: Path) -> Dict[str, Any]:
    cer_files = entry.get("cer_files", [])
    if not isinstance(cer_files, list) or not cer_files:
        return {"events": []}

    # Use first CER file for compact one/few-shot example payloads.
    cer_rel = str(cer_files[0].get("cer_path", "")).strip()
    if not cer_rel:
        return {"events": []}

    cer_path = dataset_root / cer_rel
    if not cer_path.is_file():
        return {"events": []}

    payload = load_json(cer_path)
    if isinstance(payload, dict) and isinstance(payload.get("events"), list):
        return {"events": payload.get("events", [])}
    return {"events": []}


def make_type_label(entry: Dict[str, Any], cer_event_count: int) -> str:
    repo = str(entry.get("repo", "unknown/repo"))
    return f"{repo} change ({cer_event_count} CER events)"


def one_shot_payload(
    variant: str,
    entry: Dict[str, Any],
    cer: Dict[str, Any],
    dataset_label: str,
) -> Dict[str, Any]:
    base = {
        "description": "",
        "source_commit_id": entry["commit_id"],
        "variant": variant,
        "example": {
            "commit_message": entry.get("commit_message", ""),
        },
    }

    if variant == "cer_only":
        base["description"] = f"One-shot example: CER (Code Event Records) only - from {dataset_label}"
        base["example"]["cer"] = cer
    elif variant == "diff_only":
        base["description"] = f"One-shot example: raw diff only - from {dataset_label}"
        base["example"]["diff"] = entry.get("diff", "")
    else:
        base["description"] = f"One-shot example: Raw diff + CER combined - from {dataset_label}"
        base["example"]["diff"] = entry.get("diff", "")
        base["example"]["cer"] = cer

    return base


def few_shot_payload(
    variant: str,
    entries: List[Dict[str, Any]],
    cer_by_id: Dict[str, Dict[str, Any]],
    dataset_label: str,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "description": "",
        "variant": variant,
        "source_commit_ids": [e["commit_id"] for e in entries],
        "examples": [],
    }

    if variant == "cer_only":
        payload["description"] = f"Few-shot examples: CER-only variant - from {dataset_label}"
    elif variant == "diff_only":
        payload["description"] = f"Few-shot examples: diff-only variant - from {dataset_label}"
    else:
        payload["description"] = f"Few-shot examples: full variant (diff + CER) - from {dataset_label}"

    for idx, entry in enumerate(entries, start=1):
        cid = entry["commit_id"]
        cer = cer_by_id.get(cid, {"events": []})
        event_count = len(cer.get("events", []))

        ex: Dict[str, Any] = {
            "example_num": idx,
            "source_commit_id": cid,
            "type": make_type_label(entry, event_count),
            "commit_message": entry.get("commit_message", ""),
        }

        if variant in ("diff_only", "full"):
            ex["diff"] = entry.get("diff", "")
        if variant in ("cer_only", "full"):
            ex["cer"] = cer

        payload["examples"].append(ex)

    return payload


def generate_final_variants(final_entries: List[Dict[str, Any]], output_dir: Path) -> None:
    variants_dir = output_dir / "variants"
    variants_dir.mkdir(parents=True, exist_ok=True)

    with_pr_titles: List[Dict[str, Any]] = []
    with_issue_references: List[Dict[str, Any]] = []
    combined_full: List[Dict[str, Any]] = []

    for e in final_entries:
        with_pr_titles.append(
            {
                "commit_id": e.get("commit_id"),
                "repo": e.get("repo"),
                "commit_message": e.get("commit_message"),
                "pr_title": e.get("pr_title"),
                "cer_files": e.get("cer_files", []),
            }
        )

        with_issue_references.append(
            {
                "commit_id": e.get("commit_id"),
                "repo": e.get("repo"),
                "diff": e.get("diff"),
                "issue_references": e.get("issue_references"),
                "issue_title": e.get("issue_title"),
                "cer_files": e.get("cer_files", []),
            }
        )

        combined_full.append(
            {
                "commit_id": e.get("commit_id"),
                "repo": e.get("repo"),
                "commit_message": e.get("commit_message"),
                "pr_title": e.get("pr_title"),
                "issue_references": e.get("issue_references"),
                "issue_title": e.get("issue_title"),
                "diff": e.get("diff"),
                "cer_files": e.get("cer_files", []),
            }
        )

    save_json(variants_dir / "with_pr_titles.json", with_pr_titles)
    save_json(variants_dir / "with_issue_references.json", with_issue_references)
    save_json(variants_dir / "combined_full.json", combined_full)


def main() -> int:
    args = parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Input dataset not found: {args.input}")

    dataset_root = args.input.parent
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = load_json(args.input)
    if not isinstance(payload, list):
        raise ValueError("Input processed_dataset.json must be a top-level JSON array.")

    entries = normalize_entries(payload)
    if len(entries) != len(payload):
        print(f"[warn] Filtered out {len(payload) - len(entries)} malformed entries")

    one_shot_entries, few_shot_entries, final_entries = select_examples_and_final(
        entries=entries,
        final_size=args.final_size,
        one_shot_size=args.one_shot_size,
        few_shot_size=args.few_shot_size,
        seed=args.seed,
    )

    reserved_ids = {e["commit_id"] for e in (one_shot_entries + few_shot_entries)}
    final_ids = {e["commit_id"] for e in final_entries}
    overlap = reserved_ids.intersection(final_ids)
    if overlap:
        raise RuntimeError(f"Leakage detected: reserved IDs overlap final set ({len(overlap)} IDs).")

    # Persist final dataset first.
    save_json(output_dir / "processed_dataset.json", final_entries)
    generate_final_variants(final_entries, output_dir)

    # Build CER maps for examples.
    cer_by_id: Dict[str, Dict[str, Any]] = {}
    for e in (one_shot_entries + few_shot_entries):
        cer_by_id[e["commit_id"]] = load_cer_events_for_entry(e, dataset_root)

    dataset_label = f"{args.input.parent.name} oversampled pool"

    one_entry = one_shot_entries[0]
    one_cer = cer_by_id[one_entry["commit_id"]]

    save_json(
        output_dir / "examples_one_shot_cer_only.json",
        one_shot_payload("cer_only", one_entry, one_cer, dataset_label),
    )
    save_json(
        output_dir / "examples_one_shot_diff_only.json",
        one_shot_payload("diff_only", one_entry, one_cer, dataset_label),
    )
    save_json(
        output_dir / "examples_one_shot_full.json",
        one_shot_payload("full", one_entry, one_cer, dataset_label),
    )

    save_json(
        output_dir / "examples_few_shot_cer_only.json",
        few_shot_payload("cer_only", few_shot_entries, cer_by_id, dataset_label),
    )
    save_json(
        output_dir / "examples_few_shot_diff_only.json",
        few_shot_payload("diff_only", few_shot_entries, cer_by_id, dataset_label),
    )
    save_json(
        output_dir / "examples_few_shot_full.json",
        few_shot_payload("full", few_shot_entries, cer_by_id, dataset_label),
    )

    manifest = {
        "input_dataset": str(args.input).replace("\\", "/"),
        "seed": args.seed,
        "final_size": args.final_size,
        "one_shot_size": args.one_shot_size,
        "few_shot_size": args.few_shot_size,
        "reserved_example_commit_ids": sorted(list(reserved_ids)),
        "one_shot_commit_ids": [e["commit_id"] for e in one_shot_entries],
        "few_shot_commit_ids": [e["commit_id"] for e in few_shot_entries],
        "final_commit_ids_count": len(final_ids),
        "leakage_overlap_count": len(overlap),
    }
    save_json(output_dir / "split_manifest.json", manifest)

    print("[done] Created leak-free split artifacts")
    print(f"  output_dir: {str(output_dir).replace('\\', '/')}")
    print(f"  final_entries: {len(final_entries)}")
    print(f"  one_shot_examples: {len(one_shot_entries)}")
    print(f"  few_shot_examples: {len(few_shot_entries)}")
    print(f"  leakage_overlap: {len(overlap)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
