# AIDev Dataset Analysis — toward a harder-than-OMG commit benchmark

**Date:** 2026-05-29 · **Stage 1** of the next phase (see `08-handoff.md` for current state).
**Scope:** characterize AIDev, verify it can supply *verifiably more complex* Java commits than the 381
OMG/FIDEX baseline, and lock the inputs for the curation recipe (`04-curation-plan.md`). **No model
pipelines or judge runs.** All numbers below are reproduced from the local AIDev mirror (`data/aidev/raw/`,
downloaded once via `aidev_download.py`), not assumed.

**Code:** `analysis/aidev_load.py` · `aidev_difficulty.py` → `out/difficulty_aidev.csv` ·
`aidev_pool.py` (funnel) · `aidev_overlay.py` → `out/aidev_vs_381.png` (copied to `figures/aidev_vs_381.png`).

---

## 1. What AIDev is, and which part we use
AIDev ("Studying AI Coding Agents on GitHub," Hao Li, Haoxiang Zhang, Ahmed E. Hassan) catalogs PRs opened
by five autonomous coding agents (**OpenAI Codex, Devin, GitHub Copilot, Cursor, Claude Code**) on GitHub,
cutoff 2025-08-01. HF: **`hao-li/AIDev`**. Companion paper "The Rise of AI Teammates in SE 3.0" (arXiv 2507.15003).

- **Full census = `all_*` configs: 932,791 PRs / 116,211 repos — metadata only (title/body/agent/state). NO
  diffs, commits, or issues.** Unusable for commit-message generation by itself.
- **Curated subset "AIDev-pop" = the non-`all_` configs: 33,596 PRs from repos with >100★.** This is the
  *only* part enriched with **commit-level diffs, the agent's own commit messages, linked issues, reviews,
  and timelines.** **We work entirely from this subset.** (If we ever need more Java than it holds, the
  fallback is re-fetching diffs for `all_*` PRs from the GitHub API — rate-limited; not needed, see §4.)

**License:** dataset **CC-BY-4.0**; **each source repo's original license governs its patches/code** —
must be checked per repo before redistributing diffs or cloning for FIDEX extraction (Stage 2).

## 2. Schema & how everything links (verified via the HF datasets-server API)
Per-commit is our unit of analysis. The links we rely on:

| config | rows | key fields | role |
|---|--:|---|---|
| `pull_request` | 33,596 | `id, number, title, body, agent, repo_id, state, merged_at, html_url` | the PR; **agent author**, merge state |
| `repository` | 2,807 | `id, full_name, language, license, stars, forks` | repo **primary language**, license |
| `pr_commits` | 88,576 | `sha, pr_id, author, committer, message` | **`message` = the agent's own commit message (candidate A)** |
| `pr_commit_details` | 711,923 | `sha, pr_id, filename, status, additions, deletions, changes, patch`, `commit_stats_*` | **one row per (commit, file)** — the diff |
| `related_issue` | 4,923 | `pr_id, issue_id, source` | PR→issue link |
| `issue` | 4,614 | `id, number, title, body, html_url` | linked issue text (the "Why") |
| `pr_task_type` | 33,596 | `id, type, confidence` | Conventional-Commit category per PR |

**Link path:** `pull_request.id → pr_commits.pr_id → sha → pr_commit_details.sha` (diff);
`pull_request.id → related_issue.pr_id → issue.id` (issue); `pull_request.repo_id → repository.id` (language/license).

**Load recipe:** `pd.read_parquet("hf://datasets/hao-li/AIDev/<config>.parquet", columns=[...])`. Parquet is
columnar, so projecting columns keeps the 485 MB `pr_commit_details` read cheap; `aidev_load.py` caches a lean
per-file table (no patch text) under `out/aidev_cache/` so it downloads once.

**Two data-quality caveats baked into the recipe:**
1. **`patch` is missing for large patches** (GitHub API omits them). We therefore compute *complexity from the
   structured columns* (`additions/deletions/changes`), which are always present, and track `patch_present`
   so we know which commits need repo@SHA cloning to recover the diff text. (In our core pool, ~93–96% already
   have full patches.)
2. **`patch` is per-file** (`@@` hunks, no `diff --git`/`+++` headers). We count files by distinct `filename`
   and, where a unified-diff string is needed, reconstruct a synthetic `diff --git` header. The baseline parser
   `analysis/difficulty.py::_diff_stats` is kept only as a cross-check.

## 3. Language distribution — Java is rare at the repo level, but present at the file level
Of the 33,596 curated PRs, **only 1,278 (3.8%) sit in Java-primary repos** (86 repos). By commit
(86,315 total), repo-primary languages: TypeScript 28%, Python 19%, Go 15%, C# 9%, … **Java 3.0% (2,626 commits)**;
**2,321 commits (2.7%) touch ≥1 `.java` file** in any repo. Inside Java-repo PRs, **49.5% of changed files are
`.java`** but only **28% of changed lines** — i.e. real complex commits also touch tests/config/other-lang
files (exactly the content OMG's *whole-commit Java-only* filter discarded, which is why the 381 are so small).

**Consequence:** the FIDEX/OMG Java-only pipeline restricts us to a few-thousand-commit Java universe — small,
but, as §4 shows, more than enough complex commits for a ~300–400-item benchmark. The Java pool spans relatively
few repos (~86 with agent PRs), but **that is not a confound for our research question** — see §5.

## 4. The harder-benchmark evidence — AIDev easily clears the 381 envelope
The 381 baseline (`out/difficulty_8b.csv`): **median churn 4, max 30, 91% single-file.** AIDev Java commits
are an order of magnitude larger. Curation funnel (`aidev_pool.py`), two Java lenses:

| Filter (cumulative) | repo-primary Java | file-level Java (any repo) |
|---|--:|--:|
| Java present | 2,626 | 2,321 |
| + `java_churn > 30` (> the 381 *whole-set* max) | 914 | 1,289 |
| + multi-file | 688 | 1,003 |
| + ≥2 Java files | 565 | 801 |
| + merged | **456** | **696** |
| + full diff already present | 423 | 649 |

**How much harder** (`aidev_overlay.py`, figure `figures/aidev_vs_381.png`; churn = total changed lines — the 381
are Java-only so their churn already equals Java churn):

| cohort | n | median | p90 | max | multi-file |
|---|--:|--:|--:|--:|--:|
| 381 baseline | 381 | **4** | 13 | 30 | 9% |
| AIDev Java-touching | 2,321 | 54 | 660 | 134,625 | — |
| **AIDev curated CORE (the recipe)** | 366 | **81** | 255 | 4,808 | **80%** |

- **62%** of the unfiltered Java-touching pool already exceeds the 381's *entire-benchmark max* (30 lines).
- The curated CORE's median churn (**81**) is **20× the 381 median (4)**; **100% of it is above the 381's max**;
  it is **80% multi-file** (vs 9%) and **median 100% Java**.
- 381-vs-CORE Mann-Whitney (churn): **U=1.39e5, p≈2.8e-124, rank-biserial = +1.00** — near-complete separation
  (essentially every core commit is larger than essentially the whole 381 distribution). The figure's ECDF shows
  the 381 sitting entirely left of churn=30 and the core entirely right of it.

**CORE = the locked recipe** (`aidev_pool.curated_core()`): file-level Java, `churn>30`, **Java ≥90% of churn**,
merged, full diff present, not Javadoc-only (`task_type≠docs`), informative message → **366 commits, 28 repos.**
Full rationale, tiers, sub-cohorts, and the repo-concentration treatment (limitation, not confound) are in `04-curation-plan.md`.

## 5. Coverage of the curated core (N=366) & why repo concentration is not a confound
**The research question is about the *complexity axis*, not repo-representativeness:** *do open/small-model (SLM/OLLM)
pipelines that claim parity with proprietary models hold up as code changes get more complex (more churn, more files)?*
The benchmark only needs to span complexity, judged within each commit.

- **Agent mix:** Codex 298, Copilot 51, Cursor 8, Claude_Code 6, Devin 3 → **candidate-A messages are
  overwhelmingly Codex** (matters for judge bias §7, and for message provenance §6).
- **Repo concentration exists but does not threaten the RQ.** The 366 span **28 repos**, top `jdereg/java-util`
  ≈**29%**, top-3 ≈**67%** (the 381 is more even — 32 repos, top ≈11%, top-3 ≈26% — but within one Apache
  server-side-Java monoculture, and only because it discarded every complex commit). Three reasons this is a named
  *limitation*, not a *confound*:
  1. **Within-commit paired design.** Each commit's three messages (agent / OMEGA / OMG) are judged on the *same*
     diff, so repo is held constant inside every comparison — it cancels out of the A-vs-B-vs-C difference.
  2. **Complexity is not monopolized by the dominant repos.** Each churn tier draws from 16–18 distinct repos, and
     the *hardest* tier (churn>200) is the **most** diverse — 58% from the 24 long-tail repos, while `jdereg`
     (the biggest repo) falls from 37% of T1 to 9% of T4. So "SLM degrades on complex commits" cannot collapse
     into "SLM degrades on one repo's style."
  3. **The residual correlation is handled at analysis time.** Repo explains ~48% of churn variance (η²=0.48), so
     Stage 4 reports the complexity trend with **repo as a random effect** (mixed model) and re-confirms it on the
     per-repo-capped **156** (≤15/repo, no repo >~10%). Curation optimizes for complexity, not repo balance.
- **Linked issue:** only **~16%** have one → treat as *bonus* "Why" context, not a filter (PR `body` is the
  practical "Why" source).
- **Commit-message body:** ~17% are multi-line; many are one-liners — itself part of the research question (do
  terse agent messages lose to a pipeline on complex diffs?).
- **Task types** (core): feat 133, test 117, fix 68, refactor 40, chore 6, perf 2 (Javadoc-only `docs` excluded).
- **Diff recoverability:** the recipe requires full patches in-hand (100%); separately, ~7% of the broader Java
  pool needs `git clone` + `git show <sha>` and is excluded here to keep the core usable as-is.

## 6. Provenance of the "agent" messages — READ before trusting candidate A
**How AIDev labels a PR's `agent`** (verbatim mechanism, AIDev paper arXiv 2507.15003 + GitHub
`SAILResearch/AI_Teammates_in_SE3`): agent-specific GitHub **search signals**, *not* message analysis —
OpenAI Codex = branch prefix `head:codex/`; GitHub Copilot = `head:copilot/` (+username check); Cursor =
`head:cursor/`; Devin = bot author `devin-ai-integration[bot]`; Claude Code = commit footer `Co-Authored-By: Claude`.
So **`agent` certifies the PR was produced via that tool, NOT that the commit message text is model-authored.**

**Three facts the paper states (or pointedly does not):**
1. **Autonomy is not claimed to be 100%.** They frame these as *human-initiated, agent-produced, human-reviewed-
   and-merged* contributions ("AI teammates") and give **no statistics on human edit rates**. Treat each item as
   **human-in-the-loop**, not pure model output.
2. **The underlying MODEL is never recorded** — only the agent *brand* (`OpenAI_Codex`, …). There is no `codex-1`/
   `o3`/GPT/Claude-snapshot field anywhere. We can only bound it by the collection window (PRs ≤ 2025-08-01).
3. **Commit-message authorship is explicitly inconsistent across agents.** Quote: *"OpenAI Codex and Claude Code
   attribute their contributions to human developers. While Claude Code includes a default 'Co-Authored-By: Claude'
   message (which can be disabled), OpenAI Codex provides no attribution at all."*

**What that means in OUR 366 core** (measured; tags `has_ai_footer`, `committer_is_bot` now in `difficulty_aidev.csv`):
**only 11% (40/366) carry a machine-verifiable AI marker** — 36 are bot-committed (Copilot/Devin), 4 have a Claude
footer. **The other 89% (326, overwhelmingly Codex + Cursor) are committed under the human's own account with no
marker** → for them we *cannot verify* the message is unedited model output; it may be agent-drafted, human-edited,
or human-written-for-an-agent-PR.

**Consequence for the study (important, and arguably a feature):** candidate A is most accurately described as
**"the human-merged commit message that shipped with an agent-driven PR"** — a real, modern, human-in-the-loop
baseline — *not* "pure agent output." We will (a) keep that wording in the paper, (b) **report results split by
`has_ai_footer`/`committer_is_bot`** so the provably-AI subset can be compared to the unverified majority, and
(c) cite the AIDev paper for the detection mechanism + the no-model-recorded + Codex-no-attribution facts above.

## 7. Evaluation protocol — adopted basis (judge design left OPEN, pending peer review)
**Validated basis (Zeng et al., ICSE'26, arXiv 2507.10906):** **reference-free**, score each message **against
the git diff** on two dimensions — **What** (summary) and **Why** (rationale) — **5-point Likert**, **CoT +
few-shot**, **temperature 0.25**. GPT-4 (`gpt-4-0613`) under this setup reaches human-level (Spearman 0.65/0.78).
This avoids the circular "similarity-to-GPT-4" metric we dismantled in the audit.

**Three sources scored per commit:** (A) the agent's own commit message, (B) OMEGA/FIDEX (8B), (C) OMG/GPT-4.

**Agreed principle (locked):** **one consistent, blinded judge (or panel) scores all three sources for every
commit — never route the judge by candidate.** Routing the judge by source (e.g. "OpenAI judges non-Codex,
Claude judges Codex") *confounds judge identity with candidate identity* and breaks the within-commit
comparison — it was rejected for that reason. Self-/family-bias is **measured as a diagnostic**, not engineered
around. The only family overlap in our lineup is **GPT-4-judge ↔ OMG (GPT-4)** (plus the handful of Claude_Code
messages), so bias can be neutralized *for that pairing specifically* without fragmenting the design.

**OPEN (pending peers) — two costed options at N≈500, ~$0.08/example:**
- **(a) Full blinded panel:** GPT-4 `gpt-4-0613` + Claude + optional free open judge (Qwen2.5-72B / QwQ-32B,
  also Zeng-validated) score all three sources; mean across panel; report per-judge breakdown. ≈ **$220**.
- **(b) Budget:** one blinded GPT-4 on all three sources + a 100-item Claude bias-audit re-score. ≈ **$135**.
- Either way: **blind** (strip agent identity, present "Message 1/2/3" in randomized order) and **pilot ~150 first**.

**Not decided this session** — the user is consulting peers. Stage 4 will finalize and run it.

## Reproduce
The dataset is downloaded ONCE to `data/aidev/raw/` (~600 MB, gitignored); everything else is local/offline.
```
cd analysis
../.venv/bin/python aidev_download.py     # ONE-TIME online: curated parquet -> data/aidev/raw/
../.venv/bin/python aidev_difficulty.py   # -> out/difficulty_aidev.csv (per-commit table)
../.venv/bin/python aidev_pool.py         # curation funnel + LOCKED RECIPE summary (N=366)
../.venv/bin/python aidev_overlay.py      # -> out/aidev_vs_381.png + how-much-harder table
../.venv/bin/python aidev_build.py        # -> data/aidev/build/curated_benchmark.jsonl (+ index, + full table)
```
**The benchmark artifact** = `data/aidev/build/curated_benchmark.jsonl`: one self-contained record per commit
(full reconstructed diff, commit message + provenance tags, PR title/body, linked issue(s), per-file patches,
complexity + tier). `curated_index.csv` is the flat summary.
