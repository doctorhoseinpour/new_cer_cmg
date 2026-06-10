# CER vs FIDEX on OMEGA-381 — current state

**Date:** 2026-06-03. **START HERE for the CER experiment.** Single source of truth; supersedes the
scattered chat context. (The *new* direction that grew out of this — a map-reduce change-explanation
that replaces the diff — is in `11-mapreduce-explanation-design.md`.) (Earlier project state: `08-handoff.md` (366/AIDev study), `09-judge-canon.md`
(penalty judge). This doc is the new CER strand.)

## The question
Does replacing the raw **git diff** with **CER** (Change Event Representation — the colleagues'
srcDiff-XML→JSON of atomic change events, tool at repo-root `CER/`) help OMEGA's small-LLM FIDEX
pipeline? Tested as a controlled **2×2 factorial** over two knobs, on the **original OMEGA-381** dataset
(easy, small commits → ~no truncation confound), same model **Llama-3.1-8B-AWQ**, judged by our
**penalty judge** (4 FIDEX axes, 0–4, scored vs the diff) + automated BLEU/ROUGE-L/METEOR.

| variant | final-prompt slot | FIDEX explanation | meaning |
|---|---|---|---|
| **A1 FIDEX-diff** | diff | from diff | control (current FIDEX) |
| **A2 FIDEX-CER** | CER | from CER | full treatment |
| **A3 CER-ctx** | CER | from diff | CER as context only |
| **A4 CER-expl** | diff | from CER | CER as explanation only |

Single-variable discipline: persona, the neutral "explain the per-file differences" question, the
comprehensive-JSON objective, the method/class summaries + issues/PRs + file importance, and decoding
are **identical** across variants; only the representation slot changes (header relabel
"The Git diff:"→"The code changes (CER):" for CER slots). We did **not** adopt the colleagues' prompts.

## What's built (all additive; 366 pipeline untouched)
- `analysis/fidex/omega381_prep.py` — FIDEX.csv → `out/omega381/context.jsonl` + `bench.jsonl`.
- `analysis/fidex/cer_adapter.py` — `CER_READING_INSTRUCTION`, deterministic `cer_narrator` (DiffNarrator
  analog), `explain_from_cer`, `render_cer`.
- `analysis/fidex/omega381_build_cer.py` — **tokenless** CER build: fetch after-file (raw, unauth) +
  reverse-apply the diff → before-file → srcDiff (Docker `srcdiff/ubuntu`) → `CER_generator.py`. Optional
  GH-token fallback. Crash-proof per file. `--resume` via re-run.
- `analysis/fidex/generate_omega381.py` — 4-variant generation; 2 explanations computed once & reused;
  token logging per step/variant; `--resume`/`--overwrite`.
- `analysis/fidex/omega381_metrics.py` — BLEU/ROUGE-L/METEOR + 2×2 main-effects + paired Wilcoxon.
- `analysis/judge/run_judge_penalty.py` — added one additive `--bench` arg (default = 366 set, untouched).

## Data status (on disk, `analysis/fidex/out/omega381/`)
- **Context** comes from `omega/cmg_results/llama-3-8b-instruct-awq/FIDEX.csv` (OMEGA's published
  Llama-3-8B run): per commit it has the raw diff, method/class summaries, issues/PRs, file importance,
  and HM (human reference). Summaries verified: 280/381 real method, 346/381 non-fallback class.
- **CER built for 381/381 commits**, fully tokenless, 420/421 Java files OK (1 rename skipped),
  **0 `block_content` fallbacks** (clean Java extraction).
- **All 4 variants generated** (`a1_fidex_diff.jsonl` … `a4_cer_expl.jsonl`, 381 rows each, 0 errors).

## Results so far
**Automated metrics, full 381 (NOT trustworthy here):** BLEU ~0.6–0.7, near-floored because our messages
are full `{type,subject,body}` but OMEGA refs are terse one-liners. Nominal best = A4, worst = A2 — within
noise; do not rely on these. (`out/omega381/metrics_nojudge.json`)

**Penalty judge — Claude (claude-sonnet-4-6), 20-commit pilot, A1 vs A4** (`analysis/judge/out/penalty_omega381_j20_claude.jsonl`, 18/20 scored):
- A1 FIDEX-diff overall **1.944** vs A4 CER-expl **1.806** (Δ −0.139). Wins: A1 8 / A4 5 / tie 5.
  Per-axis ~tied (A4 +0.06 conciseness, −0.14 rationality). Paired Wilcoxon **p = 0.31 (n.s.)**.
- **Read: CER-expl does NOT beat FIDEX-diff — tied-to-slightly-worse.** The automated "A4 best" was noise.

## Pending / next
- **Full-381 judge A1 vs A4.** Claude command ready (see below). gpt-5.4-mini attempted but **blocked on
  the OpenAI key** (first 429 `insufficient_quota` = no prepaid credits; then 401 `invalid_api_key` = key
  disabled). gpt-5.4-mini is cheaper+stronger than gpt-4o and is in the judge PRICING; use once funded.
- **To complete the 2×2:** also judge A2 (full-CER) and A3 (CER-ctx). Judge scores are pointwise, so 2
  judge runs cover all 4 (pair A1|A2 and A3|A4), or run each pair as needed.
- Then `omega381_metrics.py --penalty12 … --penalty34 …` for the full 2×2 table.

## How to run (from repo root, venv active)
```bash
# generation (server: serve_slm.sh at :8001, Llama-3.1-8B-AWQ)
.venv/bin/python analysis/fidex/generate_omega381.py            # full 381, 4 variants
# judge A1 vs A4, full 381 (Claude)
ANTHROPIC_API_KEY=… .venv/bin/python analysis/judge/run_judge_penalty.py \
  --candidates analysis/fidex/out/omega381/a1_fidex_diff.jsonl \
  --candidates-c analysis/fidex/out/omega381/a4_cer_expl.jsonl \
  --provider anthropic --model claude-sonnet-4-6 --workers 2 \
  --bench analysis/fidex/out/omega381/bench.jsonl \
  --out penalty_omega381_a1_vs_a4_claude.jsonl --yes --yes-full --resume
# gpt-5.4-mini: same but --provider openai --model gpt-5.4-mini --workers 4  (needs a funded OpenAI key)
```

## Honest takeaway
The pipeline is validated end-to-end. On the first real judge read, **CER is not improving FIDEX** (its
best-looking variant is tied/slightly-worse), consistent with the survey's caution that representation
engineering rarely helps small models. Need the full-381 judge to confirm significance.
