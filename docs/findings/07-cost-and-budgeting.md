# Cost & context-budgeting on complex commits (RQ2 + RQ3 backbone)

**Date:** 2026-05-30. Companion to `08-handoff.md` (resume point) and `05-repro-fidelity.md`.
Numbers here are recomputed from disk with the **verified** per-method call counts (see §1), not the
mid-session estimates. Reproduce with `analysis/context/cost_table.py` →
`analysis/out/cost_table.json`. Counts from `code_context_366.jsonl`; modified-fraction from the
pilot-24 full before/after file; tier/churn joined from `curated_benchmark.jsonl` (N=366).

---

## 0. The thesis in one paragraph
OMEGA names OMG's per-commit LLM-call count as a *sustainability concern* — and then evaluates on a
benchmark of ~4-line commits where that cost is at its floor. The cost is not paid per commit; it is
paid **per changed method**, via multi-intent method summarization (5 aspects × a 10-shot call each).
On commits with real churn the bill scales with the number of changed methods, so OMEGA's own concern
gets **catastrophically worse exactly in the regime they never tested**. We quantify it (RQ2) and show
the dual consequence at generation time: under any servable context window the method summaries crowd
out the diff, forcing a **context-budgeting** decision nobody has had to make before (RQ3).

---

## 1. The cost model (verified against OMEGA's code + the source papers)
Multi-intent comment/method summarization issues **5 separate LLM calls per method**, one per aspect
(What / Why / How-to-use / How-it-is-done / Property), **each 10-shot**. Confirmed in
`omega/CMG/code_summarizer.py` (one `model.invoke` per `comment_category`) +
`multi_intent_method_summarization.py`. Ref: **Geng et al. 2024, "LLMs are Few-Shot Summarizers…"**
(OMG [34] / OMEGA [32]).

| unit | MMS (OMG / candidate **C**, GPT-4) | CMMS (OMEGA / candidate **B**, SLM) |
|---|---|---|
| **modified** method (before+after) | **10** calls (5 before + 5 after) | **6** calls (5 before + 1 change-step) |
| **added-** or **deleted-only** method | 5 calls | 5 calls |
| changed class (functionality summary) | ~1 call | ~1 call |

Per-commit total = `10·n_mod + 5·n_oth + n_class` (MMS) / `6·n_mod + 5·n_oth + n_class` (CMMS).
CMMS is tightly bounded at **5–6× the method count**; MMS ranges **5–10×** depending on the
modified-vs-added split — so the *direction and order of magnitude are robust to the mix*.

**Modified fraction** measured from the pilot-24 full before/after data: of 795 changed methods,
422 modified / 238 added / 135 deleted → **p_mod = 0.53**. Applied to the 366 counts below. (The 366
counts come from estimate-mode extraction, after-side only, so they *miss delete-only methods* — the
cost figures are therefore mildly **conservative**.)

---

## 2. RQ2 — summary-generation call cost on 366 complex commits
Changed methods per commit: **median 5, p75 10, p90 25, p95 34, max 352**. Classes: median 2, max 186.
Totals across the benchmark: **4,525 changed methods, 1,546 changed classes.**

### Calls per commit (realistic mix, p_mod = 0.53)

| pipeline | median | p75 | p90 | p95 | p99 | max | mean |
|---|---|---|---|---|---|---|---|
| **B — CMMS (OMEGA / SLM)** | **30** | 62 | 141 | 201 | 781 | **2,116** | 73 |
| **C — MMS (OMG / GPT-4)** | **40** | 85 | 194 | 270 | 1,067 | **2,857** | 99 |

Bounds (sensitivity to the modified/added split): all-methods-modified pushes the **C** median to 52
and max to 3,676; all-single-sided floors both at 5×methods (C median 40→27). The headline survives
either way.

### By difficulty tier (realistic mix)

| tier | n | median methods | **C (MMS)** med / p95 / max | **B (CMMS)** med / p95 / max |
|---|---|---|---|---|
| T1 | 78 | 3 | 24 / 80 / 198 | 18 / 58 / 145 |
| T2 | 138 | 4 | 32 / 108 / 209 | 24 / 79 / 151 |
| T3 | 94 | 8 | 67 / 198 / 317 | 50 / 144 / 230 |
| **T4** | 56 | **24** | **190 / 1,205 / 2,857** | **138 / 888 / 2,116** |

The cost climbs monotonically with difficulty; the T4 tail (a handful of high-churn commits) dominates
the total.

### Anchored to OMEGA's own number
OMEGA states OMG makes *"12 LLM requests … 12 million calls annually … a sustainability concern."*
That "12" counts ReAct **top-level** steps and is measured on ~1-method commits. Under the real
per-method model, a **1-method modified commit costs ~11–12 MMS calls** — i.e. OMEGA's headline figure
*is exactly the floor of our model*. On our commits the average is **99 calls (C) / 73 (B)** per commit
= **8.2× / 6.1×** OMEGA's stated number; the T4 tail is **~240×**. Over the 366-commit benchmark:
**36,181 MMS calls / 26,573 CMMS calls** just for summaries, before a single commit message is written.

### Time (not money — the SLM summaries are local/free)
The constraint is wall-clock, not API spend. At a stated **2.5 s/call** sequential for a 10-shot
8B summary on the 4090, the 36k MMS calls take **~25 h sequential**; batched at ~64× concurrency
against the vLLM server, **~24 min**. ⇒ **batching is mandatory**, and capping methods to the
window budget (§3) cuts both calls and time.

---

## 3. RQ3 — context budgeting under a servable window
**Window = 32K** (locked: 128K is infeasible to *serve* an 8B locally — KV cache ~16 GB at 128K on a
24 GB card; 32K fits ~98% of commits with full summaries on AWQ + fp8 KV). Prompt-size facts (grounded
at 250 tok/method summary, 20 tok/class, measured from OMEGA's released FIDEX.csv):

- Full-summary prompt size (N=366): **C median 4,131 / p95 16,287 / max 202K tok**; B ≈ +1,000.
- Fit without truncation: **16K → 95%, 32K → 98%, 128K → 99.7%.** One pathological commit overflows
  *any* window.
- **Summary share of the prompt rises with difficulty:** T1 29% → T2 33% → T3 40% → **T4 50%**.
- **60% of commits: the method summaries are larger than the diff itself.**

So on complex commits you cannot fit diff + all method summaries + class summaries + PR/issue context
into a servable window — you must **choose** what to include. This budgeting problem did not exist on
the prior 4-line benchmarks (everything fit trivially), which is why no prior work addresses it. The
"fill-the-glass" remainder budget (next-steps §2 in the handoff) operationalizes the choice: reserve
the fixed non-diff context + generation headroom, give the diff the remainder, and (for B) honor the
FIDEX-explain constraint that diff + narrative ≤ window.

---

## 4. What this buys the paper
- **RQ2 lands independently of the head-to-head:** even before judging message quality, the pipeline's
  *cost* is shown to scale with churn and blow past OMEGA's own sustainability line by ~6–8× on
  average and ~240× on the tail — measured, from their code, on commits they never tested.
- **RQ3 is the constructive half:** because summaries dominate the prompt, *which* context to spend the
  budget on becomes a real research question — set up the **killer ablation** (full ~40-call pipeline
  vs diff-only one-shot, judged): if the expensive context doesn't help on complex commits, RQ2 lands
  hard and RQ3 has its headline.

## 5. Reproduce
```
.venv/bin/python analysis/context/cost_table.py     # -> stdout table + analysis/out/cost_table.json
```
Inputs: `analysis/context/out/code_context_366.jsonl` (counts), `…/code_context.jsonl` (pilot-24
modified fraction), `data/aidev/build/curated_benchmark.jsonl` (tier/churn). Verified call counts and
the OMEGA quote are documented in `08-handoff.md` §4.

---

## 6. MEASURED on the full 366 (supersedes the §2–§3 *estimates*)
The summaries were actually generated (local Llama-3.1-8B-AWQ) and the prompts assembled — real, not modelled:

**Summary call cost (real):** **MMS 38,500 calls / 64.3M tokens (~87 min)**; **CMMS 28,984 / 45.2M**;
class summaries ~1,607 calls each. (vs §2's 36,181 / 26,573 estimate — the model was accurate.) The 10-shot
prompt is ~99% of the tokens (63.6M prompt vs 0.6M completion, MMS) — a clean efficiency lever (drop/cache
the few-shot). At `gpt-4-0613` prices: **≈$1,946 (MMS) / $1,392 (CMMS)** for the 366 ≈ $5.3 / $3.8 per commit.

**Window is 16K, not 32K** (revised — 16K is comfortably servable and, with bundled truncation, fits
everything). Real assembled-prompt sizes (full context: CMMS/MMS + class summaries + PR/issues +, for B,
the inline FIDEX explanation), via `analysis/fidex/build_prompts.py`:

| pipeline | median | p95 | max | **truncated @16K** | tiers |
|---|--:|--:|--:|--:|---|
| **B (OMEGA)** | 4,333 | 15,238 | 15,806 | **34/366 (9.3%)** | T4:24, T3:8, T1:1, T2:1 |
| **C (OMG)** | 3,163 | 14,043 | 15,814 | **16/366 (4.4%)** | T4:16 (all) |

Both fit 16K with **0 overflow**. Truncation is a complex-tail event (B: T3+T4 = 32/34; C: all T4).

**Truncation = bundled per file (final design — supersedes "fill-the-glass / diff-first / summary-first"):**
each changed file's *(diff hunks + its method summaries + its class summary)* is one unit; rank files by
change size; keep the biggest until the budget fills; drop the rest — diff **and** summaries together —
with an omission marker. Keeps diff/summary consistent (no orphan summaries). For B a second constraint
binds: the FIDEX-explain call sees `diff + a ~equal-size narrative`, so the kept diff ≤ ~(W−1700)/2.
