# cer-fidex

Does a **richer, context-heavy CER** (Change Event Representation) beat the **raw git diff** inside the
**FIDEX** commit-message-generation pipeline, on a small LLM? This repo is the experiment harness:
the reproduced FIDEX baseline, the CER-in-FIDEX comparison scaffold, the data, and the judge — ready to
extend the CER and run **A1 (FIDEX-diff) vs A2 (FIDEX-CER)** side by side.

> Using Claude Code? `CLAUDE.md` (auto-loaded) has the operational cheat-sheet and **`docs/HANDOFF.md`**
> has the full state, history, and next steps. Start there.

## What's inside
| Path | What |
|---|---|
| `analysis/fidex/fidex_runner.py` | FIDEX baseline (vendors OMEGA's prompts; no `omega/` needed) |
| `analysis/fidex/cer_adapter.py` | **CER → prompt** integration — *plug-in point #2 (rendering)* |
| `analysis/fidex/generate_omega381.py` | the 2×2 driver that produces arms **A1–A4** |
| `analysis/fidex/omega381_build_cer.py` | tokenless CER builder (srcDiff → JSON) for OMEGA-381 |
| `analysis/judge/run_judge_penalty.py` | self-contained 4-axis penalty judge (OpenAI/Anthropic) |
| `CER/` | the **CER tool** (vendored, editable) — *plug-in point #1 (events)*: `CER/Scripts/CER_generator.py` |
| `tools/` | `build_cer_aidev.py`, `aidev_prep.py`, `compare_arms.py` (AIDev path + side-by-side) |
| `analysis/fidex/out/omega381/` | **prebuilt**: context/bench/cer + arms a1–a4 + judge pilot (ready to run) |
| `data/aidev/build/` , `analysis/context/out/summaries_*` | the AIDev-366 benchmark + precomputed summaries |
| `docs/findings/` | research background (10 = the CER experiment; start there) |

## Where to plug in a richer CER
```
srcDiff ─▶ CER/Scripts/CER_generator.py     ◀── #1 emit richer CHANGE EVENTS (keep old→new lexical detail)
        ─▶ cer.jsonl
        ─▶ analysis/fidex/cer_adapter.py     ◀── #2 richer RENDERING into the prompt
        ─▶ generate_omega381.py  →  A2 (FIDEX-CER)  vs  A1 (FIDEX-diff)
        ─▶ run_judge_penalty.py  →  4-axis judge  →  omega381_metrics.py + tools/compare_arms.py
```

## Setup
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
# vLLM is installed/served separately on a GPU:
SLM_MODEL=hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 analysis/fidex/serve_slm.sh   # serves :8001
# CER building (only for new/AIDev CER) needs Docker + the srcdiff/ubuntu image.
# Judging needs an API key: OPENAI_API_KEY or ANTHROPIC_API_KEY.
```

## Quickstart — OMEGA-381 (prebuilt CER; no Docker needed)
```bash
python analysis/fidex/generate_omega381.py --max-commits 3 --out-prefix smoke_   # smoke; drop flags for full
ANTHROPIC_API_KEY=... python analysis/judge/run_judge_penalty.py \
  --candidates analysis/fidex/out/omega381/a1_fidex_diff.jsonl \
  --candidates-c analysis/fidex/out/omega381/a2_fidex_cer.jsonl \
  --provider anthropic --model claude-sonnet-4-6 --workers 2 \
  --bench analysis/fidex/out/omega381/bench.jsonl --out penalty_a1_vs_a2.jsonl --yes --yes-full
python analysis/fidex/omega381_metrics.py --penalty12 analysis/judge/out/penalty_a1_vs_a2.jsonl
python tools/compare_arms.py --a analysis/fidex/out/omega381/a1_fidex_diff.jsonl \
                             --b analysis/fidex/out/omega381/a2_fidex_cer.jsonl
```

## AIDev-366 (harder benchmark; build CER first)
```bash
python tools/build_cer_aidev.py --all --workers 6     # Docker + GitHub fetch
python tools/aidev_prep.py                            # FIDEX-format context.jsonl + bench.jsonl
python analysis/fidex/generate_omega381.py \
  --context analysis/fidex/out/aidev/context.jsonl \
  --cer analysis/fidex/out/aidev/cer_aidev.jsonl --out-dir analysis/fidex/out/aidev
# then judge / metrics / compare pointed at analysis/fidex/out/aidev/*
```

## The bar (be honest)
Our OMEGA-381 pilot found **CER ≈ diff (not significant)** on easy commits. A richer CER must **beat A1 on
the 4 axes** to matter — and per the code-vs-AST evidence it should add *real semantic context*, not just
re-encode the diff as JSON. BLEU/ROUGE are noisy here; trust the judge. See `docs/HANDOFF.md`.

Attribution & provenance: `ATTRIBUTION.md`.
