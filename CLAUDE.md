# CLAUDE.md — project memory for `cer-fidex`

## What this project is
Research harness to test whether a **more context-heavy CER** (Change Event Representation — a
srcDiff→JSON of atomic code-change events) beats the **raw git diff** inside the **FIDEX** commit-message
pipeline, on a small LLM (Llama-3.1-8B). The head-to-head is **A1 (FIDEX-diff) vs A2 (FIDEX-CER)**, scored
on 4 axes by an LLM penalty judge. FIDEX is already faithfully reproduced here — **do not re-reproduce it.**

The job now: make CER richer, regenerate the CER arm, and see if it beats the diff. **Read
`docs/HANDOFF.md` first** for state, history, next steps, and the bar.

## The 2×2 (what the arms mean)
Two binary knobs — the final-prompt change slot {diff|CER} × the explanation grounding {from diff|from CER}:
- **A1 FIDEX-diff** (diff, diff) = baseline. **A2 FIDEX-CER** (CER, CER) = full CER treatment.
- A3 CER-ctx (CER, diff), A4 CER-expl (diff, CER) = the off-diagonal ablations.

## Architecture & the TWO plug-in points for richer CER
```
srcDiff ─▶ CER/Scripts/CER_generator.py      ◀── PLUG-IN #1: emit richer CHANGE EVENTS
        ─▶ cer.jsonl  ({sha, files:[{path, events:[...]}]})
        ─▶ analysis/fidex/cer_adapter.py     ◀── PLUG-IN #2: richer RENDERING into the prompt
        │     render_cer() / cer_narrator() / explain_from_cer()
        ─▶ analysis/fidex/generate_omega381.py   A2 (FIDEX-CER) vs A1 (FIDEX-diff)
        ─▶ analysis/judge/run_judge_penalty.py   judge A1 vs A2 (4 FIDEX axes)
        ─▶ analysis/fidex/omega381_metrics.py + tools/compare_arms.py
```
Keep CER events lexical (`old`→`new` snippets); the experiment's only fair variable is the change
representation — everything else in the final prompt is held identical across arms.

## How to run — OMEGA-381 (ready now; CER prebuilt, no Docker needed)
```bash
# 0. serve the SLM on :8001 (GPU). The --model passed downstream must match this.
SLM_MODEL=hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 analysis/fidex/serve_slm.sh
# 1. generate the 4 arms (uses the shipped out/omega381/context.jsonl + cer.jsonl)
python analysis/fidex/generate_omega381.py --max-commits 3 --out-prefix smoke_   # smoke; drop flags for full 381
# 2. judge A1 (FIDEX-diff) vs A2 (FIDEX-CER)
ANTHROPIC_API_KEY=... python analysis/judge/run_judge_penalty.py \
  --candidates analysis/fidex/out/omega381/a1_fidex_diff.jsonl \
  --candidates-c analysis/fidex/out/omega381/a2_fidex_cer.jsonl \
  --provider anthropic --model claude-sonnet-4-6 --workers 2 \
  --bench analysis/fidex/out/omega381/bench.jsonl --out penalty_a1_vs_a2.jsonl --yes --yes-full
# 3. metrics 2×2 + qualitative side-by-side
python analysis/fidex/omega381_metrics.py --penalty12 analysis/judge/out/penalty_a1_vs_a2.jsonl
python tools/compare_arms.py --a analysis/fidex/out/omega381/a1_fidex_diff.jsonl \
                             --b analysis/fidex/out/omega381/a2_fidex_cer.jsonl \
                             --out-dir analysis/fidex/out/omega381/compare
```
The FIDEX baseline alone on AIDev-366: `python analysis/fidex/fidex_runner.py --mode bench --shas <sha,..>`.

## How to run — AIDev-366 (the harder benchmark; build CER first)
```bash
python tools/build_cer_aidev.py --all --workers 6      # Docker srcdiff/ubuntu + GitHub fetch -> out/aidev/cer_aidev.jsonl
python tools/aidev_prep.py                              # -> out/aidev/{context,bench}.jsonl (FIDEX format)
python analysis/fidex/generate_omega381.py \
  --context analysis/fidex/out/aidev/context.jsonl \
  --cer analysis/fidex/out/aidev/cer_aidev.jsonl \
  --out-dir analysis/fidex/out/aidev                    # then judge/metrics/compare pointed at out/aidev/*
```

## Conventions
- **SLM**: vLLM OpenAI-compatible at `:8001`, dummy key `lm-studio`; select model via `SLM_MODEL`.
- **Judge keys**: `OPENAI_API_KEY` (gpt-* judges) or `ANTHROPIC_API_KEY` (claude-* judges).
- **CER build**: needs Docker + the `srcdiff/ubuntu` image and outbound `raw.githubusercontent.com`.
- Paths are `ROOT = Path(__file__).resolve().parents[2]`-relative — **keep the directory layout**.
- Prebuilt data ships under `analysis/fidex/out/omega381/`, `analysis/context/out/summaries_*`,
  `data/aidev/build/`. Per-run outputs land in `analysis/judge/out/` and `analysis/fidex/out/aidev/`.

## Gotchas
- `omega/` is NOT needed (its prompts are vendored verbatim into `fidex_runner.py`); it isn't shipped.
- `judge/cmeval` is NOT needed — `run_judge_penalty.py` is self-contained.
- **Automated BLEU/ROUGE/METEOR are noisy here** (our messages are full `{type,subject,body}`, refs are
  terse) → trust the **penalty judge**, not BLEU.
- **The bar**: our OMEGA-381 pilot found **CER ≈ diff (not significant)**. A richer CER must *beat A1 on
  the 4 axes* to be worth shipping. Caveat (code-vs-AST): serialized representations don't beat raw code
  on *quality*, only token efficiency — so richer CER must add real semantic context, not just restructure.
- Do NOT resurrect the map-reduce "drop-the-diff" approach — the team chose not to continue it.
