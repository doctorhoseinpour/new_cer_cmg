#!/usr/bin/env python3
"""Stage 1: Generate structured CER explanations using AWQ Llama3 8B."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

try:
    from vllm import LLM, SamplingParams
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "vLLM is required. Install dependencies from CMG/CMG_omega_data/requirements_awq.txt"
    ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate CER explanations")
    parser.add_argument(
        "--input-file",
        type=Path,
        default=Path("../CMG_omega_data/data/omega_379_eval_context12_no_file_importance.jsonl"),
        help="Input JSONL with CER + PR/issues context",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=Path("prompts_zeroshot/stage1_cer_explainer_zero_shot_v3.txt"),
        help="Stage-1 explanation prompt template",
    )
    parser.add_argument(
        "--few-shot-examples-file",
        type=Path,
        default=None,
        help="Optional JSON/JSONL file with Stage-1 few-shot examples",
    )
    parser.add_argument(
        "--few-shot-max-examples",
        type=int,
        default=3,
        help="Maximum Stage-1 few-shot examples to include (0 disables)",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path("outputs/stage1_explanations_379.jsonl"),
        help="Where to write explanations JSONL",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
        help="HF model id",
    )
    parser.add_argument("--max-samples", type=int, default=379)
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Run vLLM without torch.compile and CUDA graph capture",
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


def load_few_shot_examples(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Few-shot file must contain a JSON array: {path}")
        cleaned: List[Dict[str, Any]] = []
        for row in data:
            if not isinstance(row, dict):
                continue
            # Remove `_meta` so examples won't leak metadata into prompts.
            row.pop("_meta", None)
            cleaned.append(row)
        return cleaned

    rows: List[Dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if isinstance(obj, dict):
            obj.pop("_meta", None)
            rows.append(obj)
    return rows


def load_few_shot_examples_with_commit_ids(path: Path) -> tuple[list[Dict[str, Any]], set[str]]:
    """Load few-shot examples and return (examples, set_of_commit_ids).

    This function extracts commit ids from `_meta.commit_id` or a top-level
    `commit_id` field, then returns examples with `_meta` removed so they
    are safe to render.
    """
    examples: List[Dict[str, Any]] = []
    commit_ids: set[str] = set()
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return examples, commit_ids

    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Few-shot file must contain a JSON array: {path}")
        for row in data:
            if not isinstance(row, dict):
                continue
            meta = row.get("_meta")
            if isinstance(meta, dict):
                cid = meta.get("commit_id")
                if cid:
                    commit_ids.add(str(cid))
            top_cid = row.get("commit_id")
            if top_cid:
                commit_ids.add(str(top_cid))
            row.pop("_meta", None)
            examples.append(row)
        return examples, commit_ids

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            continue
        meta = obj.get("_meta")
        if isinstance(meta, dict):
            cid = meta.get("commit_id")
            if cid:
                commit_ids.add(str(cid))
        top_cid = obj.get("commit_id")
        if top_cid:
            commit_ids.add(str(top_cid))
        obj.pop("_meta", None)
        examples.append(obj)
    return examples, commit_ids

def count_tokens(tokenizer: Any, text: str) -> int:
    encoded = tokenizer(text, add_special_tokens=False)
    return len(encoded["input_ids"])


def clean_text(text: str) -> str:
    text = (text or "").strip()
    for stop in ["<|", "\n\n\n", "Human:", "Input:"]:
        if stop in text:
            text = text.split(stop)[0].strip()
    return text


def format_stage1_input(sample: Dict[str, Any]) -> Dict[str, Any]:
    input_payload = sample.get("input", {})
    if not isinstance(input_payload, dict):
        input_payload = {}

    # Stage 1 uses CER only by design; PR/issues are reserved for Stage 2.
    return {
        "cer": input_payload.get("cer", []),
    }


def format_few_shot_examples(examples: List[Dict[str, Any]]) -> str:
    blocks: List[str] = []
    for idx, example in enumerate(examples, start=1):
        ex_input = example.get("input", {})
        if not isinstance(ex_input, dict):
            ex_input = {}
        ex_output = str(example.get("output", "")).strip()
        if not ex_output:
            continue
        payload_text = json.dumps(ex_input, indent=2, ensure_ascii=True)
        block = (
            f"Example {idx}\n"
            f"CER input:\n{payload_text}\n\n"
            f"Explanation output:\n{ex_output}"
        )
        blocks.append(block)
    return "\n\n".join(blocks)


def render_prompt(template: str, stage1_input: Dict[str, Any], few_shot_examples_text: str = "") -> str:
    payload = json.dumps(stage1_input, indent=2, ensure_ascii=True)
    prompt = template.replace("{input}", payload)
    prompt = prompt.replace("{cer}", payload)
    prompt = prompt.replace("{few_shot_examples}", few_shot_examples_text)
    prompt = prompt.replace("{examples}", few_shot_examples_text)
    return prompt


def main() -> None:
    args = parse_args()

    if not args.input_file.exists():
        raise FileNotFoundError(f"Missing input file: {args.input_file}")
    if not args.prompt_file.exists():
        raise FileNotFoundError(f"Missing prompt file: {args.prompt_file}")

    samples = load_jsonl(args.input_file)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    if not samples:
        raise ValueError("No samples loaded")

    template = args.prompt_file.read_text(encoding="utf-8")
    few_shot_examples_text = ""
    few_shot_commit_ids: set[str] = set()
    if args.few_shot_examples_file and args.few_shot_max_examples > 0:
        if not args.few_shot_examples_file.exists():
            raise FileNotFoundError(
                f"Missing few-shot examples file: {args.few_shot_examples_file}"
            )
        all_examples, few_shot_commit_ids = load_few_shot_examples_with_commit_ids(
            args.few_shot_examples_file
        )
        selected_examples = all_examples[: args.few_shot_max_examples]
        few_shot_examples_text = format_few_shot_examples(selected_examples)
        print(
            f"Using Stage-1 few-shot examples: {len(selected_examples)} from {args.few_shot_examples_file}"
        )

    print(f"Loading model: {args.model_id}")
    llm = LLM(
        model=args.model_id,
        quantization="awq",
        dtype="half",
        trust_remote_code=True,
        enforce_eager=args.enforce_eager,
        gpu_memory_utilization=args.gpu_memory_utilization,
        disable_log_stats=True,
    )

    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        stop=["<|", "\n\n\n", "Human:", "Input:"],
    )

    results: List[Dict[str, Any]] = []
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    out_f = args.output_file.open("w", encoding="utf-8")

    if few_shot_commit_ids:
        orig_len = len(samples)
        samples = [s for s in samples if s.get("commit_id", "") not in few_shot_commit_ids]
        excluded = orig_len - len(samples)
        print(f"Excluded {excluded} base samples that match few-shot commit_ids")

    for idx, sample in enumerate(samples, start=1):
        stage1_input = format_stage1_input(sample)
        user_prompt = render_prompt(template, stage1_input, few_shot_examples_text)

        messages = [
            {
                "role": "system",
                "content": "You write short, structured code-change explanations from CER.",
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

        stage1_input_tokens = count_tokens(tokenizer, prompt_text)

        start_t = time.perf_counter()
        outputs = llm.generate([prompt_text], sampling_params)
        latency_s = time.perf_counter() - start_t

        raw_text = outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""
        explanation = clean_text(raw_text)
        stage1_output_tokens = count_tokens(tokenizer, explanation)

        row = {
            "commit_id": sample.get("commit_id", ""),
            "repo": sample.get("repo", ""),
            "explanation": explanation,
            "stage1_input_tokens": stage1_input_tokens,
            "stage1_output_tokens": stage1_output_tokens,
            "stage1_latency_s": round(latency_s, 4),
        }
        results.append(row)
        out_f.write(json.dumps(row, ensure_ascii=True))
        out_f.write("\n")
        out_f.flush()
        print(f"[{idx}/{len(samples)}] {row['commit_id'][:12]} -> {explanation[:80]}", flush=True)
    out_f.close()

    print("Stage 1 complete")
    print(f"  Samples: {len(results)}")
    print(f"  Output: {args.output_file}")


if __name__ == "__main__":
    main()
