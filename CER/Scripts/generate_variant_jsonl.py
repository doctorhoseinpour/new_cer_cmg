#!/usr/bin/env python3
"""
Consolidate ablation variants into commit-level JSONL files.

Transforms from file-level structure (208 lines, 1 per file) to 
commit-level structure (80 lines, 1 per commit with aggregated files).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List, Dict, Any, Optional

from strip_diff_headers import strip_diff_headers


def list_commit_dirs(variant_root: Path) -> List[Path]:
    """List all valid commit directories (40-char hex names)."""
    return sorted([p for p in variant_root.iterdir() if p.is_dir() and len(p.name) == 40])


def list_json_files(commit_dir: Path) -> Iterable[Path]:
    """List all JSON files in a commit directory."""
    return sorted(commit_dir.glob("*.json"))


def read_text(path: Path) -> str:
    """Read text file safely."""
    return path.read_text(encoding="utf-8", errors="replace")


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    """Load JSON file safely."""
    try:
        return json.loads(read_text(path))
    except json.JSONDecodeError:
        return None


def get_file_path_from_cer(cer_obj: Dict[str, Any]) -> str:
    """Extract file path from CER object."""
    file_block = cer_obj.get("file")
    if isinstance(file_block, dict):
        return str(file_block.get("path_new", "")) or str(file_block.get("path_old", ""))
    return ""


def get_base_name(cer_path: Path) -> str:
    """Get base name from CER file (remove _CER.json suffix)."""
    return cer_path.name.replace("_CER.json", "")


def build_cer_entry(file_path: str, cer_obj: Dict[str, Any]) -> Dict[str, Any]:
    """Build a single CER array entry."""
    return {
        "file": file_path,
        "events": cer_obj.get("events", [])  # Use 'events' from CER JSON
    }


def build_v1_payload(
    commit_new: str,
    commit_old: str,
    target: str,
    target_hm: str,
    target_omg: str,
    cer_entries: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build v1 payload (CER only, no diff)."""
    return {
        "commit_new": commit_new,
        "commit_old": commit_old,
        "target": target,
        "target_hm": target_hm,
        "target_omg": target_omg,
        "input": {
            "cer": cer_entries
        }
    }


def build_v2_payload(
    commit_new: str,
    commit_old: str,
    target: str,
    target_hm: str,
    target_omg: str,
    combined_diff: str,
) -> Dict[str, Any]:
    """Build v2 payload (diff only, no CER)."""
    return {
        "commit_new": commit_new,
        "commit_old": commit_old,
        "target": target,
        "target_hm": target_hm,
        "target_omg": target_omg,
        "input": {
            "diff": combined_diff
        }
    }


def build_v3_payload(
    commit_new: str,
    commit_old: str,
    target: str,
    target_hm: str,
    target_omg: str,
    combined_diff: str,
    cer_entries: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build v3 payload (both diff and CER)."""
    return {
        "commit_new": commit_new,
        "commit_old": commit_old,
        "target": target,
        "target_hm": target_hm,
        "target_omg": target_omg,
        "input": {
            "diff": combined_diff,
            "cer": cer_entries
        }
    }


def resolve_targets(meta: Dict[str, Any]) -> tuple[str, str, str]:
    """Resolve primary and dual references from meta.json.

    Primary target preference: HM -> legacy message -> OMG.
    """
    target_hm = str(meta.get("target_hm", meta.get("HM", "")) or "").strip()
    target_omg = str(meta.get("target_omg", meta.get("OMG", "")) or "").strip()
    legacy = str(meta.get("target", meta.get("message", "")) or "").strip()

    primary = target_hm or legacy or target_omg
    if not target_hm:
        target_hm = primary
    if not target_omg:
        target_omg = ""

    return primary, target_hm, target_omg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create commit-level JSONL files for ablation variants."
    )
    parser.add_argument("--dataset", required=True, help="Dataset root (e.g., .../datasets/catch2)")
    parser.add_argument("--commit-limit", type=int, default=0, help="Max commits (0=all)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset)
    variants_root = dataset_root / "variants"

    variant_names = [
        "v1_cer_msg",
        "v2_diff_msg",
        "v3_rawdiff_cer_msg",
    ]

    # Get list of commit directories from v1 (same for all variants)
    v1_root = variants_root / variant_names[0]
    commit_dirs = list_commit_dirs(v1_root)
    
    if args.commit_limit > 0:
        commit_dirs = commit_dirs[: args.commit_limit]

    commit_set = {p.name for p in commit_dirs}

    # Create output directory
    jsonl_root = variants_root / "jsonl"
    jsonl_root.mkdir(parents=True, exist_ok=True)

    # Track output stats
    stats = {name: 0 for name in variant_names}

    # Process each variant
    for variant in variant_names:
        variant_root = variants_root / variant
        output_path = jsonl_root / f"{variant}.jsonl"
        
        with output_path.open("w", encoding="utf-8") as out_file:
            # Process each commit
            for commit_dir in commit_dirs:
                commit_hash = commit_dir.name
                variant_commit_dir = variant_root / commit_hash
                
                if not variant_commit_dir.exists():
                    continue
                
                # Read meta.json for commit info
                meta_path = dataset_root / commit_hash / "meta.json"
                if not meta_path.exists():
                    continue
                
                meta = load_json(meta_path)
                if not meta:
                    continue
                
                commit_new = str(meta.get("commit", meta.get("commit_id", "")))
                commit_old = str(meta.get("parent", meta.get("parent_id", "")))
                target, target_hm, target_omg = resolve_targets(meta)
                
                if not target:
                    continue
                
                # Collect all CER files and diffs for this commit
                cer_entries = []
                diffs = []
                
                for json_path in list_json_files(variant_commit_dir):
                    json_obj = load_json(json_path)
                    if not json_obj:
                        continue
                    
                    # Get file path
                    file_path = json_obj.get("file", "")
                    
                    # Add to CER entries for v1 and v3
                    if variant in ["v1_cer_msg", "v3_rawdiff_cer_msg"]:
                        cer_text = json_obj.get("cer")
                        if cer_text:
                            # Parse CER string back to object
                            try:
                                cer_obj = json.loads(cer_text) if isinstance(cer_text, str) else cer_text
                                cer_entries.append(build_cer_entry(file_path, cer_obj))
                            except json.JSONDecodeError:
                                pass  # Skip malformed CER
                    
                    # Add to diffs for v2 and v3
                    if variant in ["v2_diff_msg", "v3_rawdiff_cer_msg"]:
                        diff_text = json_obj.get("diff")
                        if diff_text:
                            stripped_diff = strip_diff_headers(diff_text)
                            if stripped_diff:  # Only add non-empty diffs
                                diffs.append(stripped_diff)
                
                # Skip if no data collected
                if variant == "v1_cer_msg" and not cer_entries:
                    continue
                if variant == "v2_diff_msg" and not diffs:
                    continue
                if variant == "v3_rawdiff_cer_msg" and not (diffs and cer_entries):
                    continue
                
                # Build payload based on variant
                if variant == "v1_cer_msg":
                    payload = build_v1_payload(commit_new, commit_old, target, target_hm, target_omg, cer_entries)
                elif variant == "v2_diff_msg":
                    combined_diff = "\n".join(diffs)
                    payload = build_v2_payload(commit_new, commit_old, target, target_hm, target_omg, combined_diff)
                else:  # v3_rawdiff_cer_msg
                    combined_diff = "\n".join(diffs)
                    payload = build_v3_payload(commit_new, commit_old, target, target_hm, target_omg, combined_diff, cer_entries)
                
                # Write to JSONL
                out_file.write(json.dumps(payload, ensure_ascii=True))
                out_file.write("\n")
                
                stats[variant] += 1
    
    # Print summary
    print("Commit-level JSONL generation complete!")
    print(f"Output location: {jsonl_root}")
    print("\nCommit counts per variant:")
    for variant, count in stats.items():
        print(f"  {variant}: {count} commits")
    
    total_commits = stats[variant_names[0]]
    file_level_equivalent = total_commits * 2.6  # Rough average of ~2.6 files per commit
    print(f"\nTransformation: ~{int(file_level_equivalent)} file-level -> {total_commits} commit-level samples")


if __name__ == "__main__":
    main()
