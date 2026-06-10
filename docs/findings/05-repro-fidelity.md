# Reproduction Fidelity Ledger — FIDEX/OMEGA generator + Zeng LLM-judge

**Date:** 2026-05-30. Companion to `08-handoff.md` (resume point) and `07-cost-and-budgeting.md`.
Every place our reproduction departs from the published pipelines is logged here with the reason and
the recovery path that would retire it. Code: `analysis/fidex/`, `analysis/judge/`. Sources of truth:
the cloned `omega/` repo and the recovered `judge/` package (`cmeval`).

## Pipelines reproduced
- **Candidate B = FIDEX/OMEGA in-context generation** (`analysis/fidex/fidex_runner.py`). Model:
  `casperhansen/llama-3-8b-instruct-awq` (paper RQ3 SLM), vLLM, **temp 0**, FIDEX explanation
  `max_tokens=1000`, final generation `max_tokens=500`, the post-survey "Modified" answering
  instructions. The Diff Narrator, FIDEX `explain_diff` message list, the in-context system/user
  prompt, `format_output`, and the PR/issue formatting are reproduced **verbatim** (vendored with
  source pointers in the runner header).
- **LLM-judge = Zeng et al. ICSE'26** via the official **`cmeval`** package (`pip install -e judge/`),
  called unchanged (`analysis/judge/run_judge.py`). Config = the paper's validated optimum:
  `dimension=unified`, `prompt_strategy=few-shot-cot`, `top_p=0.5`, `max_tokens=8192`, **3 reps
  averaged**, temp **0.25 (GPT-4) / 0.0 (open)**.

## Deviations (and their recovery path)

**#1 — FIDEX langchain plumbing replaced by a thin OpenAI-endpoint runner.**
*What:* OMEGA's original orchestration uses a pydantic-v1-era langchain stack (`ChatPromptTemplate`,
custom `Tool`/`BaseTool`) that no longer installs cleanly. We reuse the exact **prompt strings** and
the **Diff Narrator algorithm** (the only things that determine model output) and POST to vLLM with a
plain OpenAI client. *Impact:* output-immaterial (same inputs → same model call). *Retire:* none
needed; verified by the FIDEX wiring gate (our 8B output vs OMEGA's stored `AMG` on their own commits).

**#2 — Three FIDEX context fields use the pipeline's documented no-op fallback strings.**
*What:* `changed_method_summaries` (CMMS), `changed_class_functionality_summary`, and
`changed_files_importance` require assets that are unavailable: the OMEGA figshare bundles are dead
(403) — `java-jars.zip` (JavaParser method/class-range jars), `training_data_semantic_embedding.pt`
(CMMS few-shot retrieval), `MMS.zip` — and SciTools **Understand** (`und`, class + importance) is a
licensed binary not installed here. For the pilot these fields carry the **verbatim no-op strings the
original tools emit** when changes aren't inside a method/class body or only one file changed, so the
prompt shape stays valid. *Impact:* candidate B sees the diff + FIDEX explanation + PR/issue context
but not the auxiliary summaries — a weaker-than-paper context (documented, not silent). *Retire:*
(a) rebuild the JavaParser jars from the open-source JavaParser lib + Java 21; (b) recompute the `.pt`
by re-embedding the public TLCodeSum train split with `flax-sentence-embeddings/st-codesearch-distilroberta-base`;
(c) obtain a free academic/trial Understand license (scitools.com) or substitute an open dependency
analyzer (a further, larger deviation). Leads tracked in the approved plan's recovery section.

**#3 — PR/issue context sourced from our stored records, not a live GitHub/Jira crawl.**
*What:* OMEGA's `crawl_pr_issue` hits the GitHub/Jira API at run time. We feed the **same source data**
already captured in each benchmark record (`pr_title`, `pr_body`, `linked_issues`), formatted through
the original tool's exact string layout (`Title:`/`Body:`, `_get_content_before_hr`, the verbatim
"no issue/PR" sentinels). *Impact:* none on content; strictly **more reproducible** (no network, no
post-hoc edits to upstream PRs/issues). *Retire:* not required.

**#4 — Open judge = Qwen/QwQ-32B-AWQ on one GPU, not full-precision QwQ-32B on 8×A100.**
*What:* The paper served full-precision `Qwen/QwQ-32B` (~65 GB bf16 weights) across 8×A100. That
**cannot** fit a single 24 GB RTX 4090 (weights alone exceed VRAM, independent of context length), so
the open judge that fits is the official 4-bit **AWQ** quant (~19 GB). The validated proprietary judge
`gpt-4-0613` is retired by OpenAI; a current GPT-4 (gpt-4o/turbo) via API is the documented fallback.
*Impact:* AWQ quantization may perturb scores slightly vs bf16 (and any GPT-4 swap is a model-version
drift). *Retire / control:* the **judge fidelity gate** re-runs `cmeval` on the package's own 400
human-rated commits and checks we reproduce the paper's RQ1 correlations (QwQ ≈ What .60 / Why .74;
GPT-4 ≈ .65 / .78). Which engine actually ran is recorded in `analysis/judge/out/gate_result.json`.

**#5 — Judge diff width: full unified diff vs the paper's `git_diff_u3` (3 lines of context).**
*What:* Zeng scored against `git_diff_u3` (unified diff, 3 context lines). Our benchmark records carry
the full reconstructed unified diff, which we pass to the judge. *Impact:* minor — more surrounding
context for the judge; identical changed lines. *Retire / control:* could regenerate 3-context diffs
if a sensitivity check warrants; the gate (which uses `git_diff_u3`) isolates this from judge fidelity.

**#6 — Bundled context truncation at a 16K window (changes the outcome on the complex tail; it IS RQ3).**
*What:* On our hard benchmark the full context (diff + method summaries + class summaries + PR/issues +,
for B, the FIDEX explanation) exceeds a **16K** servable window on the complex tail. OMEGA never faced
this (4-line commits), so it has no faithful behavior here — truncation is *our* method and the subject
of RQ3 (see `07`). **Final design (bundled per file):** each changed file's *(diff hunks + its method
summaries + its class summary)* is one unit; rank files by change size; keep the biggest until the budget
fills; drop the rest — diff **and** summaries together — with an omission marker. This keeps diff/summary
consistent (no orphan summaries for dropped files) and spends the budget on the most-significant changes.
For B a second constraint binds: the FIDEX-explain call sees `diff + a ~equal-size narrative`, so the kept
diff ≤ ~(W−1700)/2. Implemented in `analysis/fidex/build_prompts.py`. *Measured:* truncation fires on
**34/366 (B) / 16/366 (C)** commits — almost entirely T3+T4 — and **everything fits 16K, 0 overflow**.
*Impact:* on those ~34/16 commits the model sees only the most-changed files (e.g. 3 of 127), described
fully (diff + summaries), with the rest marked omitted. *Retire / control:* it's a *first-class result*
(RQ3), not a flaw to hide — report the truncation rate, and that it's confined to the complex tail; the
~34/16 truncated commits are few enough to inspect by hand.

**#7 — STRICT PR temporal gate: drop the PR when the commit predates it.**
*What:* OMG/OMEGA feed the PR title/body unconditionally. We **drop the PR** (use the "no PR" fallback)
whenever the commit was authored *before* its PR was opened — the PR body is then post-hoc and didn't
exist when the message was written (temporal leakage). Decided per-commit from `analysis/out/pr_commit_timing.csv`
(`commit_committer_date < pr_created_at`); **issues are NOT gated** (they predate the commit). *Impact:*
PR dropped on **287/366 (78%)** of commits (most PRs postdate their commit, often ~0h — agent
co-generation); 79 keep it. Applied **uniformly to both B and C** (`build_pr_text_gated` in `fidex_runner.py`),
so it does not bias the B-vs-C comparison — it removes leaked context from both equally. A deviation from
faithful OMG/OMEGA, but a *fairer* test (the SLM-vs-GPT-4 comparison runs on legitimately-available context).
Truncation counts are unchanged (PR is small vs the prompt). *Retire / control:* report the gate + the 78%;
optionally a tolerance variant (keep PRs opened within X hours) as a robustness check.

**RETIRED — "reconstructed judge prompt."** The original concern (the prompt/exemplars lived only in a
403'd appendix) is gone: the full official `cmeval` package was recovered to `judge/`, so the prompt,
the 4 few-shot exemplars, the CoT steps, the `{Reason,What,Why}` contract, and all params are used
**byte-for-byte**.

## Gates that bound the deviations
- **Judge fidelity gate** (`run_judge.py --mode gate`): reproduce paper RQ1 human-correlation on
  `judge/datasets/commits.csv` before scoring our data. Bounds #4, isolates #5.
- **FIDEX wiring gate** (`fidex_runner.py --mode omega381`): feed OMEGA's OWN stored context columns
  (including their real CMMS/class/importance) into our final-generation call and compare to their
  stored `AMG`. Bounds #1 and confirms the generation prompt+model are faithful on inputs we know.
