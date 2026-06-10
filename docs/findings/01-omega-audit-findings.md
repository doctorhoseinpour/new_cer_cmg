# OMEGA / "Context Conquers Parameters" (ICSE'25) — Audit Findings

**Date:** 2026-05-29 · **Scope:** retrospective audit of the authors' released data (no models run).
**Papers:** `docs/fidix.pdf` (OMEGA), `docs/omg.pdf` (OMG, the prior work it builds on).
**Code/data for everything below:** `analysis/` (scripts) + `omega/` (cloned repo `aaron-imani/omega`).

> **Naming:** OMG = the prior GPT-4 pipeline (Li et al., FSE'24). OMEGA = "ours" in the paper, a 4-bit
> 8B Llama-3 pipeline with FIDEX. In the released CSVs: `OMG` = GPT-4's message, `AMG` = OMEGA's message,
> `HM` = human-written message.

## The claim under scrutiny
The paper headlines that a **4-bit 8B open-source model (OMEGA) beats GPT-4 (OMG)** at commit-message
generation in practitioner preference. We suspected the result is an artifact of an **easy, curated
benchmark** rather than evidence a small model rivals GPT-4.

## Method & fidelity gate (we measure exactly as they do)
`analysis/metrics.py` re-implements their pipeline (lowercase + strip all punct except `_ .`; HF
`sacrebleu`/`rouge`/`meteor`; their "valid CM = contains a colon" filter). **It reproduces paper Table III
exactly:** OMEGA-8B-FIDEX vs OMG = **BLEU 13.01 / METEOR 33.13 / ROUGE-L 30.85**. Their stored per-commit
`AMG_BLEU` matches our recompute against **OMG** on every row → their scores are measured vs **GPT-4's
output, not humans**.

---

## Finding 1 — The benchmark is trivially small commits. **(strong, verified)**
381 commits, 32 Apache-Java projects (`analysis/difficulty.py`, fig `figures/h1_distributions.png`):

| signal | median | max (whole set) | concentration |
|---|--:|--:|---|
| lines changed (churn) | **4** | **30** | 61% ≤5 · 82% ≤10 · **98% ≤20** |
| files changed | **1** | **3** | **91% single-file** |
| human message length | **6 words** | 46 | 39% ≤5 words · 74% ≤10 |
| context fed to model | 2600 chars | 8262 | large & ~symmetric |

The context (issues/PRs/summaries) **dwarfs** the change: ~2600 chars of scaffolding for a median 4-line
edit. On commits this trivial, generation ≈ "rephrase the context," the regime where a small model keeps up.

**Verified against ground truth (`analysis/verify_diffs.py`):** the stored `git_diff` is the **full real
commit**, not a reduced subset. For 12 commits (incl. the 8 largest), stored churn == live GitHub total
churn (11/12 within ±2 lines) and **0/12 touch any non-Java file**. Our parser also agrees **100%** with
their own `Multi-files?` flag across all 381. The 30-line ceiling is real curation, not a storage artifact.

## Finding 2 — Resemblance to GPT-4 fades with difficulty, but weakly. **(directional)**
`analysis/stratified.py`, fig `figures/h2_stratified.png`. AMG↔OMG declines monotonically across composite
difficulty quartiles (METEOR 34.5→31.2, ROUGE-L 32.6→28.1; context-size vs ROUGE-L ρ=−0.26, p<0.01), but the
per-commit easy-vs-hard test is only a trend (Mann-Whitney p=0.091). It's weak **because there is no hard
tail to test on** — the "hardest" quartile is still a median of 8 lines.

## Finding 3 — On the hardest commits, metrics can't tell who's better. **(important caveat)**
`analysis/hardest.py`, fig `figures/h3_hardest_vs_human.png`. Against the human yardstick, OMEGA is **not**
worse than GPT-4 on the hardest commits (it's even/ahead by lexical overlap; "more human-like" in 55–64%).
**But that's a metric artifact:** human refs are ~3-word stubs and METEOR/ROUGE reward surface overlap, not
correctness. The concrete hardest examples show GPT-4 more faithful while OMEGA errs — e.g. on log4j2,
OMEGA's message says "Clear method now sets all properties to null," the **opposite** of the human's bugfix
("do *not* set to null"). METEOR scores it 18 anyway. **Conclusion: automated metrics cannot adjudicate
quality here; a correctness judge is required.**

## Finding 4 — Provenance: complexity was filtered out at the source. **(verified)**
The 381 are **not** constructed in OMEGA; it inherits them from OMG §4.2 (`docs/omg.pdf`):
- Base = **Mannan et al. 2020 (ESEC/FSE)** 32 Apache-Java projects → collected **520,306** commits →
  kept only commits **FIRA** can process (Dong et al. 2022, lineage Jiang 2017 / Xu 2019): **removed any
  commit touching a non-Java file**, rollback/merge commits, diffs >1 MB, duplicates → **35,431** → stratified
  random sample → **381** (95% CI, 5% margin).
- The dominant skew-cause is the **whole-commit Java-only filter** (real substantial commits almost always
  touch a test/config/resource → filtered out). The "1 MB" cap is a red herring (removes ~nothing).
- (Other datasets: 1,151 maintenance-activity commits = Levin & Yehudai; class-summary = Li et al.;
  method-summary = TL-CodeSum.)

## Finding 5 — The headline is an uncontrolled model-vs-pipeline comparison. **(framing/confound)**
OMG and OMEGA differ on ~6 axes at once — model (GPT-4 → 8B), prompting (ReAct → zero-shot), diff (raw →
FIDEX-explained), method summaries (MMS → CMMS), class summaries (retrieval → zero-shot), preprocessing
(none → doc removal). **Only OMEGA got the improved pipeline; GPT-4 was never run inside it.** So the win
cannot be attributed to the model. OMEGA is also a heavy multi-call pipeline (FIDEX; CMMS = 2 calls/method;
per-class/method summaries; classifier; final gen — easily 5–15+ calls/commit), so "fewer parameters" ≠
"simpler/cheaper-orchestration." The title *"Context Conquers Parameters"* is literally a **system /
engineering** claim; the misread it invites ("8B model rivals GPT-4 in capability") is what the design does
not support.

---

## Verdict
The "easy benchmark" critique is **airtight and verified**: the dataset cannot speak to commit complexity
because complex commits were filtered out at the source, and "quality" is defined circularly as
similarity-to-GPT-4. Whether an 8B model **actually** rivals GPT-4 on real, complex commits is **unresolved**
— it needs (a) a genuinely hard benchmark, (b) correctness judged by humans/an LLM, and (c) a same-pipeline
model swap (GPT-4 inside the OMEGA pipeline), none of which the paper provides. That is the next phase.

## Reproduce
```
.venv/bin/python analysis/fidelity_check.py   # reproduces paper Table III (gate)
.venv/bin/python analysis/difficulty.py       # difficulty signals  -> analysis/out/difficulty_8b.csv
.venv/bin/python analysis/distributions.py    # Finding 1 + figure
.venv/bin/python analysis/stratified.py        # Finding 2 + figure
.venv/bin/python analysis/hardest.py           # Finding 3 + figure
.venv/bin/python analysis/verify_diffs.py      # Finding 1/4 ground-truth verification (hits GitHub API)
```
