#!/usr/bin/env python3
"""Stage 2: Generate commit messages from explanations (and optionally CER)."""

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
    parser = argparse.ArgumentParser(description="Generate commit messages from explanations")
    parser.add_argument(
        "--base-input-file",
        type=Path,
        default=Path("../CMG_omega_data/data/omega_379_eval_context12_no_file_importance.jsonl"),
        help="Base JSONL with CER and PR/issues",
    )
    parser.add_argument(
        "--explanations-file",
        type=Path,
        default=Path("outputs/stage1_explanations_379.jsonl"),
        help="Stage-1 explanations JSONL",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=Path("prompts_zeroshot/stage2_commit_generation_zero_shot_v3.txt"),
        help="Stage-2 prompt template",
    )
    parser.add_argument(
        "--few-shot-examples-file",
        type=Path,
        default=None,
        help="Optional JSON/JSONL file with Stage-2 few-shot examples",
    )
    parser.add_argument(
        "--few-shot-max-examples",
        type=int,
        default=3,
        help="Maximum few-shot examples to include (0 disables)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["explanation_only", "cer_plus_explanation"],
        default="explanation_only",
        help="Whether stage 2 sees only explanation or CER+explanation",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        required=True,
        help="Predictions JSONL output",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
        help="HF model id",
    )
    parser.add_argument("--max-samples", type=int, default=379)
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--allow-multiline",
        action="store_true",
        help="Allow multi-line commit messages (keeps newline characters)",
    )
    parser.add_argument(
        "--collapse-newlines-to-sentences",
        action="store_true",
        help="Convert newline-separated output into a single line using sentence separators",
    )
    parser.add_argument(
        "--sentence-separator",
        type=str,
        default=". ",
        help="Separator used when collapsing newlines to a single-line sentence chain",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Run vLLM without torch.compile and CUDA graph capture",
    )
    parser.add_argument("--max-model-len", type=int, default=None)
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

    Extracts commit ids from `_meta.commit_id` or a top-level `commit_id` field,
    then returns examples with `_meta` removed so they are safe to render.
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


def load_existing_commit_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    existing_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = row.get("commit_id", "")
            if cid:
                existing_ids.add(cid)
    return existing_ids


def clean_prediction(
    text: str,
    allow_multiline: bool = False,
    collapse_newlines_to_sentences: bool = False,
    sentence_separator: str = ". ",
) -> str:
    text = (text or "").strip()
    stop_markers = ["Human:", "Input:", "###", "```", "<|"]
    if not allow_multiline:
        stop_markers = ["\n"] + stop_markers

    for stop in stop_markers:
        if stop in text:
            text = text.split(stop)[0].strip()

    if text.startswith('"') and text.endswith('"') and len(text) > 1:
        text = text[1:-1].strip()

    if collapse_newlines_to_sentences:
        lines = [ln.strip().rstrip(".") for ln in text.splitlines() if ln.strip()]
        if lines:
            text = sentence_separator.join(lines)
        text = " ".join(text.split())
        if text and not text.endswith((".", "!", "?")):
            text += "."
        return text.strip()

    if allow_multiline:
        return text.strip()
    return text.rstrip(".").strip()


def count_tokens(tokenizer: Any, text: str) -> int:
    encoded = tokenizer(text, add_special_tokens=False)
    return len(encoded["input_ids"])


def build_explanation_map(explanations: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {row.get("commit_id", ""): row for row in explanations if row.get("commit_id", "")}


def build_stage2_payload(mode: str, base_sample: Dict[str, Any], explanation_text: str) -> Dict[str, Any]:
    input_payload = base_sample.get("input", {})
    if not isinstance(input_payload, dict):
        input_payload = {}

    context = input_payload.get("context", {})
    if not isinstance(context, dict):
        context = {}

    payload: Dict[str, Any] = {
        "explanation": explanation_text,
        "context": {
            "issue_titles": context.get("issue_titles", ""),
            "pr_titles": context.get("pr_titles", ""),
        },
    }

    if mode == "cer_plus_explanation":
        payload["cer"] = input_payload.get("cer", [])

    return payload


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
            f"Input:\n{payload_text}\n\n"
            f"Output:\n{ex_output}"
        )
        blocks.append(block)
    return "\n\n".join(blocks)


def render_prompt(template: str, payload: Dict[str, Any], few_shot_examples_text: str = "") -> str:
    payload_text = json.dumps(payload, indent=2, ensure_ascii=True)
    prompt = template.replace("{input}", payload_text)
    prompt = prompt.replace("{payload}", payload_text)
    prompt = prompt.replace("{few_shot_examples}", few_shot_examples_text)
    prompt = prompt.replace("{examples}", few_shot_examples_text)
    return prompt


def main() -> None:
    args = parse_args()

    if not args.base_input_file.exists():
        raise FileNotFoundError(f"Missing base input file: {args.base_input_file}")
    if not args.explanations_file.exists():
        raise FileNotFoundError(f"Missing explanations file: {args.explanations_file}")
    if not args.prompt_file.exists():
        raise FileNotFoundError(f"Missing prompt file: {args.prompt_file}")

    base_samples = load_jsonl(args.base_input_file)
    explanations = load_jsonl(args.explanations_file)
    exp_map = build_explanation_map(explanations)

    if args.max_samples > 0:
        base_samples = base_samples[: args.max_samples]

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
            f"Using Stage-2 few-shot examples: {len(selected_examples)} from {args.few_shot_examples_file}"
        )

    if few_shot_commit_ids:
        orig_len = len(base_samples)
        base_samples = [s for s in base_samples if s.get("commit_id", "") not in few_shot_commit_ids]
        excluded = orig_len - len(base_samples)
        print(f"Excluded {excluded} base samples that match few-shot commit_ids")

    print(f"Loading model: {args.model_id}")
    llm = LLM(
        model=args.model_id,
        quantization="awq",
        dtype="half",
        trust_remote_code=True,
        enforce_eager=args.enforce_eager,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        disable_log_stats=True,
    )

    tokenizer = llm.get_tokenizer()
    stop_tokens = ["Human:", "Input:", "###", "<|eot_id|>"]
    if not args.allow_multiline:
        stop_tokens = ["\n"] + stop_tokens

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        stop=stop_tokens,
    )

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    completed_ids = load_existing_commit_ids(args.output_file)
    out_mode = "a" if completed_ids else "w"
    generated = 0
    skipped = 0
    out_f = args.output_file.open(out_mode, encoding="utf-8")

    for idx, sample in enumerate(base_samples, start=1):
        cid = sample.get("commit_id", "")
        if cid and cid in completed_ids:
            skipped += 1
            print(f"[{idx}/{len(base_samples)}] {cid[:12]} -> skipped (already present)")
            continue

        exp_row = exp_map.get(cid, {})
        explanation_text = exp_row.get("explanation", "")

        stage2_payload = build_stage2_payload(args.mode, sample, explanation_text)
        user_prompt = render_prompt(template, stage2_payload, few_shot_examples_text)

        system_content = "You generate concise, one-line git commit subjects."
        if args.allow_multiline:
            system_content = (
                "You generate informative, multi-line git commit messages with clear what-and-why details."
            )

        messages = [
            {
                "role": "system",
                "content": system_content,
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

        stage2_input_tokens = count_tokens(tokenizer, prompt_text)

        start_t = time.perf_counter()
        outputs = llm.generate([prompt_text], sampling_params)
        stage2_latency_s = time.perf_counter() - start_t

        raw_text = outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""
        predicted = clean_prediction(
            raw_text,
            allow_multiline=args.allow_multiline,
            collapse_newlines_to_sentences=args.collapse_newlines_to_sentences,
            sentence_separator=args.sentence_separator,
        )
        stage2_output_tokens = count_tokens(tokenizer, predicted)

        row = {
            "commit_id": cid,
            "repo": sample.get("repo", ""),
            "target": sample.get("target", ""),
            "predicted": predicted,
            "mode": args.mode,
            "explanation": explanation_text,
            "stage1_input_tokens": exp_row.get("stage1_input_tokens", 0),
            "stage1_output_tokens": exp_row.get("stage1_output_tokens", 0),
            "stage1_latency_s": exp_row.get("stage1_latency_s", 0.0),
            "stage2_input_tokens": stage2_input_tokens,
            "stage2_output_tokens": stage2_output_tokens,
            "stage2_latency_s": round(stage2_latency_s, 4),
            "total_tokens": (
                int(exp_row.get("stage1_input_tokens", 0))
                + int(exp_row.get("stage1_output_tokens", 0))
                + stage2_input_tokens
                + stage2_output_tokens
            ),
        }
        out_f.write(json.dumps(row, ensure_ascii=True))
        out_f.write("\n")
        out_f.flush()
        generated += 1
        print(f"[{idx}/{len(base_samples)}] {cid[:12]} -> {predicted}")
    out_f.close()

    print("Stage 2 complete")
    print(f"  Generated: {generated}")
    print(f"  Skipped(existing): {skipped}")
    print(f"  Total output rows: {generated + skipped}")
    print(f"  Output: {args.output_file}")


if __name__ == "__main__":
    main()
