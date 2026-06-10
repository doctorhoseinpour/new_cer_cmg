#!/usr/bin/env python3
"""Run local AWQ Llama3 inference for omega commit message generation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

try:
    from vllm import LLM, SamplingParams
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "vLLM is required for AWQ inference. Install dependencies from requirements_awq.txt"
    ) from exc

try:
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    from nltk.translate import meteor_score
    from rouge_score import rouge_scorer
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "nltk and rouge-score are required for evaluation. Install requirements_awq.txt"
    ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AWQ Llama3 on omega CER samples")
    parser.add_argument(
        "--input-file",
        type=Path,
        default=Path("data/omega_15_eval.jsonl"),
        help="JSONL prepared by prepare_omega_samples.py",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=Path("prompts/cer_prompt_template.txt"),
        help="Prompt template file containing {input} placeholder",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path("outputs/predictions_omega15_awq.jsonl"),
        help="Where to save predictions",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
        help="HF model id for instruction-tuned AWQ Llama3 8B",
    )
    parser.add_argument("--max-samples", type=int, default=15, help="Max rows to run")
    parser.add_argument("--max-new-tokens", type=int, default=60, help="Generation length")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling")
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="vLLM GPU memory utilization",
    )
    parser.add_argument(
        "--dataset-file",
        type=Path,
        default=Path("../datasets/omega_java_381/processed_dataset.json"),
        help="Ground-truth omega processed dataset with commit_message",
    )
    parser.add_argument(
        "--reference-field",
        type=str,
        default="commit_message",
        help="Field to use as the evaluation reference in the dataset file",
    )
    parser.add_argument(
        "--metrics-file",
        type=Path,
        default=Path("outputs/metrics_omega15_awq.json"),
        help="Where to save aggregate and per-sample metrics",
    )
    parser.add_argument(
        "--metrics-csv",
        type=Path,
        default=Path("outputs/metrics_omega15_awq.csv"),
        help="Where to save aggregate metrics CSV",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip BLEU/ROUGE/METEOR evaluation",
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


def load_ground_truth(path: Path) -> Dict[str, str]:
    with path.open("r", encoding="utf-8-sig") as f:
        rows = json.load(f)

    if not isinstance(rows, list):
        raise ValueError("processed_dataset.json must be a list")

    ground_truth: Dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        commit_id = row.get("commit_id", "")
        message = row.get("commit_message", "")
        if commit_id and message:
            ground_truth[commit_id] = message
    return ground_truth


def clean_prediction(text: str) -> str:
    text = (text or "").strip()

    for stop in ["\n", "Human:", "Input:", "###", "```", "<|"]:
        if stop in text:
            text = text.split(stop)[0].strip()

    if text.startswith('"') and text.endswith('"') and len(text) > 1:
        text = text[1:-1].strip()

    return text.rstrip(".").strip()


def format_input_payload(input_payload: Dict[str, Any]) -> str:
    return json.dumps(input_payload, indent=2, ensure_ascii=True)


def render_prompt(template: str, sample: Dict[str, Any]) -> str:
    input_payload = sample.get("input", {})
    rendered_input = format_input_payload(input_payload)
    prompt = template.replace("{input}", rendered_input)
    prompt = prompt.replace("{cer}", rendered_input)
    return prompt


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


def evaluate_and_save(
    predictions: List[Dict[str, Any]],
    ground_truth: Dict[str, str],
    metrics_file: Path,
    metrics_csv: Path,
) -> None:
    per_sample: List[Dict[str, Any]] = []

    for row in predictions:
        commit_id = row.get("commit_id", "")
        reference = ground_truth.get(commit_id, "")
        prediction = row.get("predicted", "")

        row["target"] = reference
        metrics = compute_metrics(reference, prediction)
        per_sample.append(
            {
                "commit_id": commit_id,
                "repo": row.get("repo", ""),
                "target": reference,
                "predicted": prediction,
                **metrics,
            }
        )

    if not per_sample:
        raise ValueError("No predictions available for evaluation")

    aggregate = {
        "bleu": round(sum(r["bleu"] for r in per_sample) / len(per_sample), 4),
        "rouge_l": round(sum(r["rouge_l"] for r in per_sample) / len(per_sample), 4),
        "meteor": round(sum(r["meteor"] for r in per_sample) / len(per_sample), 4),
        "sample_count": len(per_sample),
    }

    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with metrics_file.open("w", encoding="utf-8") as f:
        json.dump({"average": aggregate, "per_sample": per_sample}, f, indent=2)

    metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    with metrics_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["bleu", aggregate["bleu"]])
        writer.writerow(["rouge_l", aggregate["rouge_l"]])
        writer.writerow(["meteor", aggregate["meteor"]])
        writer.writerow(["sample_count", aggregate["sample_count"]])

    print("Evaluation complete")
    print(f"  BLEU: {aggregate['bleu']}")
    print(f"  ROUGE-L: {aggregate['rouge_l']}")
    print(f"  METEOR: {aggregate['meteor']}")
    print(f"  Metrics JSON: {metrics_file}")
    print(f"  Metrics CSV: {metrics_csv}")


def main() -> None:
    args = parse_args()

    if not args.input_file.exists():
        raise FileNotFoundError(f"Missing input file: {args.input_file}")
    if not args.prompt_file.exists():
        raise FileNotFoundError(f"Missing prompt file: {args.prompt_file}")

    template = args.prompt_file.read_text(encoding="utf-8")
    samples = load_jsonl(args.input_file)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]

    if not samples:
        raise ValueError("No samples found in input file")

    print(f"Loading model: {args.model_id}")
    llm = LLM(
        model=args.model_id,
        quantization="awq",
        dtype="half",
        trust_remote_code=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        stop=["\n", "Human:", "Input:", "###"],
    )

    predictions: List[Dict[str, Any]] = []

    ground_truth: Dict[str, str] = {}
    if not args.skip_eval:
        if not args.dataset_file.exists():
            raise FileNotFoundError(f"Missing dataset file: {args.dataset_file}")
        if args.reference_field != "commit_message":
            with args.dataset_file.open("r", encoding="utf-8-sig") as f:
                rows = json.load(f)

            if not isinstance(rows, list):
                raise ValueError("processed dataset must be a list")

            for row in rows:
                if not isinstance(row, dict):
                    continue
                commit_id = row.get("commit_id", "")
                message = row.get(args.reference_field, "")
                if commit_id and isinstance(message, str):
                    ground_truth[commit_id] = message
        else:
            ground_truth = load_ground_truth(args.dataset_file)

    for idx, sample in enumerate(samples, start=1):
        user_prompt = render_prompt(template, sample)
        messages = [
            {
                "role": "system",
                "content": "You generate concise, one-line git commit subjects from CER.",
            },
            {"role": "user", "content": user_prompt},
        ]

        if hasattr(tokenizer, "apply_chat_template"):
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt_text = user_prompt

        outputs = llm.generate([prompt_text], sampling_params)
        raw_text = outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""
        predicted = clean_prediction(raw_text)

        result = {
            "commit_id": sample.get("commit_id", ""),
            "repo": sample.get("repo", ""),
            "target": ground_truth.get(sample.get("commit_id", ""), sample.get("target", "")),
            "predicted": predicted,
        }
        if "ref_human_with_context" in sample:
            result["ref_human_with_context"] = sample.get("ref_human_with_context", "")
        if "ref_omg_with_context" in sample:
            result["ref_omg_with_context"] = sample.get("ref_omg_with_context", "")
        predictions.append(result)
        print(f"[{idx}/{len(samples)}] {result['commit_id'][:12]} -> {predicted}")

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with args.output_file.open("w", encoding="utf-8") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=True))
            f.write("\n")

    print("Inference complete")
    print(f"  Samples: {len(predictions)}")
    print(f"  Output: {args.output_file}")

    if not args.skip_eval:
        evaluate_and_save(
            predictions=predictions,
            ground_truth=ground_truth,
            metrics_file=args.metrics_file,
            metrics_csv=args.metrics_csv,
        )


if __name__ == "__main__":
    main()
