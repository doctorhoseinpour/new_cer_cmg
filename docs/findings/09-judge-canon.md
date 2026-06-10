# LLM-as-Judge — canonical protocol (model-driven penalty, FIDEX criteria)

**Date:** 2026-06-01. **Supersedes the judge design in `08-handoff.md` §3/§5.** The canonical judge is
the **model-driven penalty judge** (`analysis/judge/run_judge_penalty.py`), scoring **0–4** on the four
FIDEX human-evaluation criteria. This is the locked design; the rest of this file is the *why* and the
*pilot evidence*, plus a short record of the dead-ends we ruled out (so they aren't re-tried).

---

## 1. Why this judge (what we ruled out)
The study question (RQ1) is **does OMG/GPT-4 (candidate C) beat OMEGA/SLM (candidate B)** on complex
commits. We need a judge that (a) **discriminates** B from C, (b) is **not biased** toward either, and
(c) is fine-grained enough to register future OMEGA improvements. We arrived at the canonical design by
elimination — each ruled-out approach and the reason:

- **cmeval pointwise 0–4 What/Why (Zeng):** SATURATES — pilot rated B≈3.9 and C=4.0, Δ +0.09, "tie" 21/24.
  A known LLM-judge limitation. Kept only as a baseline + for its **fidelity `gate`** (cmeval-validity).
- **Pairwise (B+C in one prompt):** de-saturated (C 17/7) but **maximizes self-preference bias** when the
  judge shares C's family. Kept as `run_judge_pairwise.py`, exploratory only.
- **Our-derived penalty (count cited issues ourselves):** reproducible, but (i) **averaging** the 4 axes
  re-saturated (Δ +0.10); (ii) **summing** worked (Δ +0.62) but a per-axis **cap** discarded signal (2 vs
  7 issues scored identically) and our linear count **diverged from the model's holistic judgment** (only
  ~32% per-axis agreement when we captured the model's own scores). We chose the model's judgment.

## 2. The canonical judge — `run_judge_penalty.py` (MODEL-DRIVEN, 0–4)
**Method (faithful to the team's ICSME paper** `docs/Pull_Request_Research.pdf`, Miriyala/Goodman/Vasu/
Heydarnoori, *"Diff-Grounded PR Description Generation"*): the **MODEL** assigns a penalty per criterion;
**we just sum them**. We do NOT count issues or recompute — all judging is the model's.

- **Axes = the 4 FIDEX human-eval criteria (Li et al.):** rationality, comprehensiveness, conciseness,
  expressiveness. (No "Correctness" axis — strictly FIDEX, by decision.)
- **The model is told the rubric and applies it itself:** start each criterion at penalty 0.0; +0.5 per
  SPECIFIC, EVIDENCED fault; **cap each criterion at 1.0** (≥2 faults ⇒ 1.0). Content faults cite a
  filename/symbol from the diff; style faults cite a direct quote from the message. "Use only the diff;
  do not infer."
- **The model returns** the four `*_penalty` numbers + a supporting `issues` list (evidence, for audit).
- **We compute** `overall = START − Σ(4 penalties)`, where **START = 4.0** and each penalty is clamped to
  `[0, 1.0]`. 4 axes × cap 1.0 = 4.0 max penalty ⇒ score range **exactly [0, 4]** (floor lands on 0, no
  clamp artifact; also matches the cmeval 0–4 scale for comparability). Scorer = `score_from_model_penalties`.
- **Robustness:** a negative/garbage/over-cap penalty from the model is clamped into `[0, 1.0]` (a
  *negative* clamps to 0 — unlike the PR paper's `abs()`, which would flip it to a deduction).

**Pointwise** (each message judged alone vs the diff; B and C in separate calls) → low self-preference
bias. **Provider-agnostic:** `--provider {openai,anthropic}` + required `--model`; each output row is
stamped with `judge_provider`/`judge_model`. Shares the **same smart diff truncation** as generation
(`fidex_runner.truncate_diff`) and the **same cost guardrails** (estimate+confirm, `--resume` [self-heals
partial/failed rows], overwrite-protection, full-run-lock >60, `--max-budget` default None). Concurrency
via `--workers` (default 4; **use 2 for Anthropic** — the 30K input-TPM new-tier limit 429s at 4).

**Run (both judges, same 24-commit pilot):**
```
# Claude (neutral judge) — workers 2 to respect the Anthropic rate limit
ANTHROPIC_API_KEY=... .venv/bin/python analysis/judge/run_judge_penalty.py \
  --provider anthropic --model claude-sonnet-4-6 --workers 2 \
  --candidates analysis/fidex/out/pilot_candidate_B.jsonl \
  --candidates-c analysis/fidex/out/pilot_candidate_C.jsonl \
  --out penalty_pilot_claude_modeldriven.jsonl
# gpt-4o (higher TPM, workers 4 fine)
OPENAI_API_KEY=... .venv/bin/python analysis/judge/run_judge_penalty.py \
  --provider openai --model gpt-4o \
  --candidates ... --candidates-c ... --out penalty_pilot_gpt4o_modeldriven.jsonl
```
Each output row: `B_<axis>`/`C_<axis>` (= 4.0 − that axis penalty, diagnostic), `B_overall`/`C_overall`
(the headline 0–4 score), `B_penalties`/`C_penalties` (model-reported), `B_issues`/`C_issues` (evidence).

## 3. Pilot result (24 commits, 2026-06-01) — the canonical numbers
Files: `penalty_pilot_claude_modeldriven.jsonl`, `penalty_pilot_gpt4o_modeldriven.jsonl`.

| Judge | B | C | Δ(C−B) | wins C/B/tie | paired Wilcoxon C>B |
|---|--:|--:|--:|:--:|--:|
| **Claude (neutral)** | 1.75 | 2.85 | **+1.10** | **21 / 0 / 3** | p = 0.00002 |
| **gpt-4o** | 2.40 | 3.56 | **+1.17** | **23 / 1 / 0** | p < 0.00001 |

**Reading — C (OMG) beats B (OMEGA), decisively and robustly:**
- Both judges p < 0.0001; **B essentially never wins** (0 / 1 B-wins). De-saturated (gpt-4o B spans
  1.0–4.0, std 0.80).
- **Two judge families AGREE** — both prefer C on 21/24, disagree on only 2; per-commit Δ correlates
  r = 0.52. The result is **not** judge self-bias.
- **Per-axis, both judges penalize B more on every criterion.** Biggest C advantages: conciseness (B
  verbose), expressiveness (C cleaner prose), comprehensiveness (C covers more changes). So C wins on
  **substance and polish** by both judges' own reckoning.
- **Self-bias signature, contained:** gpt-4o barely penalizes C (C near-ceiling, std 0.22) → gpt-4o's
  larger gap is partly self-love on the C side. **Claude's +1.10 is the more trustworthy number** — and
  it's still large (~28% of the 0–4 range).

## 4. Caveats / open
- **n = 24, reps = 1** — direction + significance are solid; treat exact magnitudes (±0.1) as approximate.
  Scale to the full 366 (and consider reps>1) for the paper.
- **Truncation blindness on the complex tail:** on huge diffs (e.g. the 127-file T4) the judge sees only
  part, so it cannot cite the omitted files → those comprehensiveness penalties are optimistic. The PR
  paper's **chunk + max-pool** is the fix; deferred (we truncate for now).
- **No human-correlation gate for this rubric:** the cmeval gate validates What/Why, not the 4 FIDEX axes.
  Provenance is borrowed (PR-paper method × FIDEX-validated criteria); the FIDEX human study is the
  closest ground truth. A direct gate would need axis↔What/Why mapping.
- **Anthropic rate limit:** new-tier key = 30K input-TPM; run Claude at `--workers 2`. `--resume` refills
  any 429-failed rows cleanly.

## 5. The other judges (kept, not canon)
- `run_judge.py` — cmeval pointwise What/Why; baseline/contrast (shows saturation) + hosts the fidelity
  `gate` mode (Zeng human-correlation on the 400-commit set).
- `run_judge_pairwise.py` — exploratory; demonstrated the pairwise self-preference inflation. Zero-shot.
