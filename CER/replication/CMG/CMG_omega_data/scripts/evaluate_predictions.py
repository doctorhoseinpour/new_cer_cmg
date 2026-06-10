#!/usr/bin/env python3
"""Evaluate existing prediction files against a selected target reference field."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.translate import meteor_score
from rouge_score import rouge_scorer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate predictions JSONL against dataset targets without re-running inference"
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
        help="Reference field in dataset (e.g., target_hm, target_omg, target)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for evaluated predictions and metrics",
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


def compute_metrics(reference: str, prediction: str) -> Dict[str, float]:
    ref_tokens = reference.lower().split()
    pred_tokens = prediction.lower().split()

    if not ref_tokens or not pred_tokens:
        return {"bleu": 0.0, "rouge_l": 0.0, "meteor": 0.0}

    smooth = SmoothingFunction().method1
    bleu = sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smooth)

    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_l = rouge.score(reference, prediction)["rougeL"].fmeasure

    meteor = meteor_score.meteor_score([ref_tokens], pred_tokens)

    return {
        "bleu": round(float(bleu), 4),
        "rouge_l": round(float(rouge_l), 4),
        "meteor": round(float(meteor), 4),
    }


def main() -> None:
    args = parse_args()

    if not args.predictions_file.exists():
        raise FileNotFoundError(f"Missing predictions file: {args.predictions_file}")
    if not args.dataset_file.exists():
        raise FileNotFoundError(f"Missing dataset file: {args.dataset_file}")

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

    evaluated_predictions: List[Dict[str, Any]] = []
    per_sample: List[Dict[str, Any]] = []

    for row in predictions:
        cid = row.get("commit_id", "")
        prediction = row.get("predicted", "")
        reference = ref_by_commit.get(cid, "")

        evaluated_row = {
            "commit_id": cid,
            "repo": row.get("repo", ""),
            "target": reference,
            "predicted": prediction,
        }
        if "ref_human_with_context" in row:
            evaluated_row["ref_human_with_context"] = row.get("ref_human_with_context", "")
        if "ref_omg_with_context" in row:
            evaluated_row["ref_omg_with_context"] = row.get("ref_omg_with_context", "")
        evaluated_predictions.append(evaluated_row)

        metrics = compute_metrics(reference, prediction)
        per_sample.append({**evaluated_row, **metrics})

    if not per_sample:
        raise ValueError("No rows to evaluate")

    average = {
        "bleu": round(sum(r["bleu"] for r in per_sample) / len(per_sample), 4),
        "rouge_l": round(sum(r["rouge_l"] for r in per_sample) / len(per_sample), 4),
        "meteor": round(sum(r["meteor"] for r in per_sample) / len(per_sample), 4),
        "sample_count": len(per_sample),
        "target_field": args.target_field,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)

    predictions_out = args.out_dir / "predictions.jsonl"
    with predictions_out.open("w", encoding="utf-8") as f:
        for row in evaluated_predictions:
            f.write(json.dumps(row, ensure_ascii=True))
            f.write("\n")

    metrics_json = args.out_dir / "metrics.json"
    with metrics_json.open("w", encoding="utf-8") as f:
        json.dump({"average": average, "per_sample": per_sample}, f, indent=2)

    metrics_csv = args.out_dir / "metrics.csv"
    with metrics_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["bleu", average["bleu"]])
        writer.writerow(["rouge_l", average["rouge_l"]])
        writer.writerow(["meteor", average["meteor"]])
        writer.writerow(["sample_count", average["sample_count"]])
        writer.writerow(["target_field", average["target_field"]])

    print("Evaluation complete")
    print(f"  target_field: {args.target_field}")
    print(f"  BLEU: {average['bleu']}")
    print(f"  ROUGE-L: {average['rouge_l']}")
    print(f"  METEOR: {average['meteor']}")
    print(f"  Output dir: {args.out_dir}")


if __name__ == "__main__":
    main()
