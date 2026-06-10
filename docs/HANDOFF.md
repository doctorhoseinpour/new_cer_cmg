# Session handoff — CER-vs-FIDEX

Read this first (then `CLAUDE.md` for commands). This is where the project stands and what to do next.

## The research question
Small LLMs generate commit messages from a diff + context (the **FIDEX** pipeline). On large commits the
diff gets **truncated** and quality drops. Hypothesis: a **richer, context-heavy CER** (a compact JSON of
atomic change events) can replace/augment the raw diff in the prompt and produce **better** messages —
especially where the diff would truncate. We test it head-to-head: **A1 (FIDEX-diff) vs A2 (FIDEX-CER)**,
scored by a 4-axis LLM penalty judge (the OMG/FIDEX axes: comprehensiveness, conciseness, rationality,
expressiveness).

## What is already DONE (don't redo)
- **FIDEX faithfully reproduced** — `analysis/fidex/fidex_runner.py` vendors OMEGA's prompts/narrator
  verbatim; runs on AIDev-366 via `--mode bench`. (Repro fidelity notes: `docs/findings/05`.)
- **CER-in-FIDEX 2×2 scaffold built** — `generate_omega381.py` + `cer_adapter.py` produce arms A1–A4;
  `run_judge_penalty.py` judges them.
- **CER built 381/381 on OMEGA-381** (tokenless: fetch after-file → reverse-patch → Docker srcdiff →
  CER_generator), 0 fallbacks. Shipped at `analysis/fidex/out/omega381/cer.jsonl`.
- **Pilot judged (A1 vs A4, 20 commits, Claude):** **A1 1.94 vs A4 1.81, Wilcoxon p≈0.31 (n.s.)** →
  **CER does NOT beat the diff** on OMEGA-381's easy/small commits. (Full state: `docs/findings/10`.)
- **AIDev-366 curated** (`data/aidev/build/curated_benchmark.jsonl`) — the harder benchmark with large,
  multi-file commits where truncation actually bites. (Provenance: `docs/findings/03`.)
- **Per-commit summaries precomputed** (Llama-3.1-8B): method (`summaries_cmms.jsonl`) + class
  (`summaries_class_omega.jsonl`), keyed by sha, used by the FIDEX context.
- **Judge canon**: model-driven penalty judge, 0–4 per axis (`docs/findings/09`).

## What was DROPPED (do not resurrect unasked)
A map-reduce "decompose the commit → explain each unit → drop the diff entirely" detour was prototyped and
**the team decided not to continue it**. It is not in this repo. If diff-truncation comes up, the chosen
direction is **richer CER**, not dropping the diff.

## The GOAL now
Make CER **richer** (the two plug-in points in `CLAUDE.md`) and **beat A1** on the 4 axes.

## NEXT STEPS (prioritized)
1. **Enrich the CER.** Two levers: (#1) extract richer **events** in `CER/Scripts/CER_generator.py`
   (e.g. enclosing-scope, signature deltas, call/def context — keep the `old→new` lexical detail); (#2)
   render more **context** in `cer_adapter.py` (`render_cer` / `cer_narrator` / `explain_from_cer`).
2. **Regenerate A2** (and A3/A4) with the richer CER: `generate_omega381.py` (OMEGA-381 is prebuilt and
   ready to re-run).
3. **Judge A1 vs A2 at full size** (not just the 20-pilot) and read the 4-axis deltas + the qualitative
   `tools/compare_arms.py` side-by-side.
4. **If it clears the bar on OMEGA-381, graduate to AIDev-366**: `tools/build_cer_aidev.py` →
   `tools/aidev_prep.py` → `generate_omega381.py --context … --cer … --out-dir …` → judge → compare. This
   is where richer CER has the most room to help (truncation regime).

## THE BAR & cautions
- **Beat A1 on the 4 axes** (human-calibrated penalty judge). The pilot says CER ties the diff on easy
  commits — so a richer CER must clearly win, not tie.
- **Code-vs-AST caveat:** under LLMs, serialized AST/structured representations do **not** beat raw code
  on *quality* — only on *token efficiency*. So richer CER should add **real semantic context** (intent,
  scope, signature/def-use relationships), not just re-encode the same lines as JSON.
- **BLEU/ROUGE/METEOR are noise here** (full `{type,subject,body}` vs terse refs) — use the judge.
- Llama-3.1-8B is capability-bound; if prompting plateaus, distillation/fine-tuning is the higher-ceiling
  lever (out of scope for now).

## Where to read more
- `docs/findings/10-cer-omega381-state.md` — **the CER experiment** (primary; the 2×2, what's built, the pilot).
- `docs/findings/09-judge-canon.md` — the penalty judge.
- `docs/findings/05-repro-fidelity.md` — how faithful the FIDEX repro is.
- `docs/findings/03-aidev-analysis.md` — the AIDev-366 benchmark.
- `docs/findings/01-omega-audit-findings.md`, `07-cost-and-budgeting.md` — background + cost.
