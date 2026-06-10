#!/usr/bin/env python3
"""
Evaluate predictions using the EXACT methodology from the baseline paper.
Matches: omega/evaluation/evaluate_cm.py approach
- Lowercase texts
- Strip characters outside a-z0-9_ .
- Compute corpus-level BLEU (sacrebleu)
- Use evaluate.load("rouge") and evaluate.load("meteor")
- Multiply ROUGE-L and METEOR by 100
- Round to 2 decimals
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List

try:
    import evaluate
except ImportError:
    raise ImportError("Please install: pip install evaluate sacrebleu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate predictions using paper's exact methodology"
    )
    parser.add_argument(
        "--predictions-file",
        type=Path,
        required=True,
        help="Existing predictions JSONL with commit_id and predicted fields",
    )
    parser.add_argument(
        "--dataset-file",
        type=Path,
        required=True,
        help="Dataset JSON with commit_id and target reference fields",
    )
    parser.add_argument(
        "--target-field",
        type=str,
        default="target_hm",
        help="Reference field in dataset (e.g., target_hm, target_omg, target, commit_message)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for metrics (paper-style)",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_text(text: str) -> str:
    """
    Apply paper's normalization:
    - Lowercase
    - Strip characters outside a-z0-9_ .
    """
    text = text.lower()
    # Keep only a-z, 0-9, underscore, and space
    text = re.sub(r"[^a-z0-9_ .]", "", text)
    # Clean up extra spaces
    text = " ".join(text.split())
    return text


def main() -> None:
    args = parse_args()

    if not args.predictions_file.exists():
        raise FileNotFoundError(f"Missing predictions file: {args.predictions_file}")
    if not args.dataset_file.exists():
        raise FileNotFoundError(f"Missing dataset file: {args.dataset_file}")

    # Load predictions and dataset
    predictions = load_jsonl(args.predictions_file)
    dataset = json.loads(args.dataset_file.read_text(encoding="utf-8-sig"))
    if not isinstance(dataset, list):
        raise ValueError("Dataset JSON must be a list of commit rows")

    ref_by_commit: Dict[str, str] = {}
    for row in dataset:
        if not isinstance(row, dict):
            continue
        cid = row.get("commit_id", "")
        ref = row.get(args.target_field, "")
        if cid and isinstance(ref, str):
            ref_by_commit[cid] = ref

    # Collect all references and predictions for corpus-level metrics
    all_references: List[str] = []
    all_predictions: List[str] = []
    per_sample_rows: List[Dict[str, Any]] = []

    for row in predictions:
        cid = row.get("commit_id", "")
        prediction = row.get("predicted", "")
        reference = ref_by_commit.get(cid, "")

        # Normalize both
        norm_ref = normalize_text(reference)
        norm_pred = normalize_text(prediction)

        all_references.append(norm_ref)
        all_predictions.append(norm_pred)

        per_sample_rows.append({
            "commit_id": cid,
            "repo": row.get("repo", ""),
            "target": reference,
            "predicted": prediction,
            "target_normalized": norm_ref,
            "predicted_normalized": norm_pred,
        })

    if not all_references:
        raise ValueError("No rows to evaluate")

    print(f"Loading evaluate libraries...")
    # Load metrics using paper's exact approach
    bleu_metric = evaluate.load("sacrebleu")
    rouge_metric = evaluate.load("rouge")
    meteor_metric = evaluate.load("meteor")

    print(f"Computing corpus-level metrics over {len(all_references)} samples...")

    # Compute corpus-level BLEU (sacrebleu)
    bleu_result = bleu_metric.compute(
        predictions=all_predictions,
        references=[[ref] for ref in all_references]  # sacrebleu expects list of reference lists
    )
    bleu_score = bleu_result["score"]  # keep sacrebleu percentage-style score

    # Compute ROUGE-L
    rouge_result = rouge_metric.compute(
        predictions=all_predictions,
        references=all_references,
        rouge_types=["rougeL"]
    )
    rouge_l_score = rouge_result["rougeL"] * 100  # Multiply by 100 as paper does

    # Compute METEOR
    meteor_result = meteor_metric.compute(
        predictions=all_predictions,
        references=all_references
    )
    meteor_score_val = meteor_result["meteor"] * 100  # Multiply by 100 as paper does

    # Format results (2 decimals as paper does)
    metrics = {
        "bleu": round(bleu_score, 2),
        "rouge_l": round(rouge_l_score, 2),
        "meteor": round(meteor_score_val, 2),
        "sample_count": len(all_references),
        "target_field": args.target_field,
        "note": "Paper-style evaluation: corpus-level BLEU (sacrebleu), normalized text (a-z0-9_ . only), ROUGE-L and METEOR multiplied by 100"
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Write metrics CSV
    metrics_csv = args.out_dir / "metrics_paper_style.csv"
    with metrics_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["bleu", metrics["bleu"]])
        writer.writerow(["rouge_l", metrics["rouge_l"]])
        writer.writerow(["meteor", metrics["meteor"]])
        writer.writerow(["sample_count", metrics["sample_count"]])
        writer.writerow(["target_field", metrics["target_field"]])

    # Write detailed metrics JSON
    metrics_json = args.out_dir / "metrics_paper_style.json"
    with metrics_json.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Print results
    print("\n" + "="*60)
    print("PAPER-STYLE EVALUATION RESULTS")
    print("="*60)
    print(f"Target field: {args.target_field}")
    print(f"Sample count: {metrics['sample_count']}")
    print(f"BLEU (corpus-level, sacrebleu percentage-style): {metrics['bleu']}")
    print(f"ROUGE-L (×100): {metrics['rouge_l']}")
    print(f"METEOR (×100): {metrics['meteor']}")
    print("="*60)
    print(f"CSV output: {metrics_csv}")
    print(f"JSON output: {metrics_json}")


if __name__ == "__main__":
    main()
