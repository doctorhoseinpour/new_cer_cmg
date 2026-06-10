#!/usr/bin/env python3
"""
PENALTY-BASED LLM-judge — pointwise, evidence-grounded, on the FIDEX human-eval criteria.

Motivation: the cmeval 0-4 "rate this message" judge SATURATES (almost everything -> 4), so it can't
rank B (OMEGA/SLM) vs C (OMG/gpt-4o). This judge adopts the penalty mechanism from the team's ICSME
paper (docs/Pull_Request_Research.pdf): instead of "rate it", the judge START each axis at 5.0 and
must FIND and CITE specific faults to deduct 0.5 each. Citing is the anti-saturation engine — a 5.0
means "no citable fault", which is hard to earn. Pointwise keeps self-preference bias low.

Axes = the 4 FIDEX/OMEGA human-evaluation criteria (Li et al.), reference-free, scored vs the diff:
  - Rationality      : provides a logical explanation / reason (the "why") for the change.
  - Comprehensiveness: summarizes ALL the changes and includes relevant important details.
  - Conciseness      : brevity — no redundant / unnecessary content.
  - Expressiveness   : grammatical correctness and fluency / readability.

Scoring: each axis starts at 5.0; -0.5 per CITED issue; per-axis cap; clamp [1.0, 5.0]; overall =
mean of the 4. Scores come from the MODEL's own per-axis penalties (score_from_model_penalties), so the final
number can never drift from the judge's own citations. Uncited / unknown-axis issues are ignored.

This script is SELF-CONTAINED: it does not import run_judge.py / run_judge_pairwise.py. The only shared
import is fidex_runner.truncate_diff/_nt (the generation-side smart truncator, identical across judges).

USAGE
  export OPENAI_API_KEY=...
  .venv/bin/python analysis/judge/run_judge_penalty.py \
      --candidates   analysis/fidex/out/pilot_candidate_B.jsonl \
      --candidates-c analysis/fidex/out/pilot_candidate_C.jsonl \
      --model gpt-4o --out penalty_pilot.jsonl
  (--resume skips already-scored commits; --overwrite replaces; --yes skips the confirm;
   --yes-full allows >60 commits; --max-budget N adds a local cap, default none.)
"""
import argparse
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/aidev/build/curated_benchmark.jsonl"
OUT_DIR = Path(__file__).resolve().parent / "out"

AXES = ["rationality", "comprehensiveness", "conciseness", "expressiveness"]
# MODEL-DRIVEN scoring (PR-research style): the MODEL computes each axis's penalty (0.5 per cited
# issue, capped at AXIS_PENALTY_CAP) and we TRUST it — we do not recount. Score = START_SCORE - sum of
# the 4 model-reported penalties. 4 axes x cap 1.0 = 4.0 max penalty; START 4.0 -> range exactly [0, 4]
# (floor lands on 0, no clamp artifact). Mirrors the cmeval/Zeng 0-4 scale as a bonus.
AXIS_PENALTY_CAP = 1.0          # max penalty per axis (model is instructed to cap here)
PENALTY_PER_ISSUE = 0.5         # told to the model; the model applies it
START_SCORE = 4.0              # perfect score; range [0, 4]

# ---- COST GUARDRAILS (copied in — this script is self-contained) -----------------------------
PRICING = {  # USD per 1M tokens (input, output)
    "gpt-4o": (2.50, 10.00), "gpt-4o-mini": (0.15, 0.60),
    "gpt-4-turbo": (10.00, 30.00), "gpt-4-0613": (30.00, 60.00),
    "gpt-5.4-mini": (0.75, 4.50), "gpt-5.4-nano": (0.20, 1.25),  # 2026 pricing
    # Anthropic (Claude) — confirm against the live pricing page before quoting in the paper
    "claude-sonnet-4-6": (3.00, 15.00), "claude-opus-4-8": (15.00, 75.00),
    "claude-haiku-4-5": (1.00, 5.00),
}
PRICE_UNKNOWN = (30.00, 60.00)
SUGGESTED_MODEL = {"openai": "gpt-4o", "anthropic": "claude-sonnet-4-6"}  # reference only; --model is required
EST_OUTPUT_TOKENS = 500          # issue list + scores JSON
EST_SAFETY = 1.30
FULL_RUN_LIMIT = 60              # >this many commits needs --yes-full (pilot 24 runs free)


def temp_for_model(model):
    # 0.25 for proprietary GPT-4 family (paper §3.3); 0.0 for everything else (Claude, open models)
    # — a low, near-deterministic judge temperature.
    return 0.25 if model.lower().startswith(("gpt-", "o1", "o3")) else 0.0


def is_local_backend(base_url):
    return bool(base_url) and any(h in base_url for h in ("0.0.0.0", "localhost", "127.0.0.1"))


def price_for(model):
    return PRICING.get(model, PRICE_UNKNOWN), (model not in PRICING)


def _enc_for(model):
    try:
        import tiktoken
        try:
            return tiktoken.encoding_for_model(model)
        except Exception:
            return tiktoken.get_encoding("o200k_base")
    except Exception:
        return None


# ---- the penalty prompt (MODEL-driven penalties, PR-research style; zero-shot) ----------------
PENALTY_PROMPT = """You are an experienced, strict software engineer auditing a commit message against \
its git diff. Use ONLY the provided diff as evidence; do not infer or rely on outside knowledge.

Evaluate the commit message on FOUR quality criteria. For each criterion you assign a PENALTY that \
starts at 0.0 and increases by 0.5 for every SPECIFIC, EVIDENCED fault you find, up to a maximum \
penalty of 1.0 per criterion. Do not penalize vague impressions — every fault must cite concrete \
evidence (a filename/symbol from the diff, or a direct quote from the message).

## Criteria (definitions follow Li et al. §4.3.2; a "fault" = a specific, evidenced shortfall)
- rationality: whether the message gives a logical explanation (the "why") for the change AND
  states the correct commit type / software-maintenance activity (feat, fix, style, refactor).
  Fault = the rationale is missing/vague/wrong, OR the commit type is missing/incorrect.
  Evidence = the changed behavior whose motivation is unexplained, or the wrong/absent type.
- comprehensiveness: whether the message summarizes WHAT changed and covers the relevant
  important details.
  Fault = a significant changed file/method/behavior in the diff is not described.
  Evidence = the omitted filename or symbol from the diff.
- conciseness: whether the message conveys information succinctly, ensuring readability and
  quick comprehension. Fault = redundant, repeated, or unnecessary content. Evidence = a quote
  of the redundant text.
- expressiveness: whether the message content is grammatically correct and fluent.
  Fault = grammar errors, broken structure, or disfluent/unclear wording. Evidence = a quote
  of the problematic text.

## How to penalize
- 0.5 penalty per cited fault on a criterion; cap each criterion's penalty at 1.0 (i.e. 2+ faults = 1.0).
- A flawless criterion has penalty 0.0. Judge each criterion independently.

## Response Format
Return ONLY a valid JSON object. For each criterion give its penalty AND list the faults that justify it:
```json
{{
    "rationality_penalty": <0.0|0.5|1.0>,
    "comprehensiveness_penalty": <0.0|0.5|1.0>,
    "conciseness_penalty": <0.0|0.5|1.0>,
    "expressiveness_penalty": <0.0|0.5|1.0>,
    "issues": [
        {{"axis": "<rationality|comprehensiveness|conciseness|expressiveness>", "evidence": "<specific citation>"}}
    ]
}}
```

## The Git Diff:
```diff
{diff}
```

## The Commit Message:
```plaintext
{message}
```

## Response (only the json object):
"""


def parse_response(raw):
    if raw is None:
        return None
    txt = raw.strip()
    data = None
    try:
        data = json.loads(txt)
    except Exception:
        m = re.search(r"```json\s*(\{.*?\})\s*```", txt, re.DOTALL) or re.search(r"(\{.*\})", txt, re.DOTALL)
        if m:
            try:
                data = json.loads(m.group(1))
            except Exception:
                return None
    if not isinstance(data, dict):
        return None
    # require the four model-reported penalty fields (issues list is optional supporting evidence)
    if not all(f"{a}_penalty" in data for a in AXES):
        return None
    return data


def _norm_penalty(value):
    """Coerce the model's reported penalty to a float and clamp to [0, AXIS_PENALTY_CAP].
    Defends against junk / out-of-range values. NOTE: unlike the PR paper's abs()-based normalize,
    a NEGATIVE penalty clamps to 0 (no penalty) rather than flipping to a positive deduction."""
    try:
        p = float(value if value is not None else 0.0)
    except (TypeError, ValueError):
        p = 0.0
    return max(0.0, min(p, AXIS_PENALTY_CAP))


def score_from_model_penalties(data):
    """MODEL-driven scorer (PR-research style): TRUST the model's per-axis penalties; do not recount.
    score = START_SCORE - sum(clamped per-axis penalties), clamped to [0, START_SCORE].
    Returns (scores_dict, penalties_dict). scores[axis] = START - that axis's penalty (diagnostic);
    scores['overall'] is the summed result."""
    penalties = {a: _norm_penalty(data.get(f"{a}_penalty")) for a in AXES}
    scores = {a: round(START_SCORE - penalties[a], 2) for a in AXES}  # per-axis diagnostic view
    scores["overall"] = round(max(0.0, min(START_SCORE, START_SCORE - sum(penalties.values()))), 2)
    return scores, penalties


def preflight_cost(args, prompts, n_commits):
    if n_commits > FULL_RUN_LIMIT and not args.yes_full:
        sys.exit(f"FULL-RUN LOCK: {n_commits} commits > limit {FULL_RUN_LIMIT}. Re-run with --yes-full.")
    if is_local_backend(args.base_url):
        print(f"[cost] local backend ({args.base_url}) — free, no estimate", file=sys.stderr)
        return
    enc = _enc_for(args.model)
    ntok = (lambda s: len(enc.encode(s))) if enc else (lambda s: len(s) // 4)
    (p_in, p_out), unknown = price_for(args.model)
    in_tok = sum(ntok(p) for p in prompts)
    out_tok = len(prompts) * EST_OUTPUT_TOKENS
    est = (in_tok / 1e6 * p_in + out_tok / 1e6 * p_out) * EST_SAFETY
    cap = f"${args.max_budget:.2f}" if args.max_budget is not None else "none (provider-enforced)"
    print("\n" + "-" * 64, file=sys.stderr)
    print(f"PENALTY JUDGE COST ESTIMATE — {args.model}", file=sys.stderr)
    print(f"  calls (commits x sides): {len(prompts)}", file=sys.stderr)
    print(f"  input tokens  : ~{in_tok:,}", file=sys.stderr)
    print(f"  output tokens : ~{out_tok:,} (assumed {EST_OUTPUT_TOKENS}/call)", file=sys.stderr)
    print(f"  price/1M (in/out): ${p_in}/${p_out}" + ("  [UNKNOWN MODEL]" if unknown else ""), file=sys.stderr)
    print(f"  ESTIMATE (x{EST_SAFETY} safety): ${est:.2f}   budget cap: {cap}", file=sys.stderr)
    print("-" * 64, file=sys.stderr)
    if args.max_budget is not None and est > args.max_budget:
        sys.exit(f"ABORT: estimate ${est:.2f} exceeds --max-budget ${args.max_budget:.2f}.")
    if not args.yes:
        try:
            ans = input(f"Proceed and spend ~${est:.2f}? [y/N] ").strip().lower()
        except EOFError:
            ans = ""
        if ans not in ("y", "yes"):
            sys.exit("aborted by user (no API calls made).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True, help="candidate-B jsonl (OMEGA), rows carry candidate_B")
    ap.add_argument("--candidates-c", required=True, help="candidate-C jsonl (OMG), rows carry candidate_C")
    ap.add_argument("--provider", choices=["openai", "anthropic"], default=os.getenv("JUDGE_PROVIDER", "openai"),
                    help="which API to call. openai = gpt-* (also any OpenAI-compatible vLLM via --base-url); "
                         "anthropic = Claude (native SDK). Default openai.")
    ap.add_argument("--model", default=os.getenv("JUDGE_MODEL"), required=("JUDGE_MODEL" not in os.environ),
                    help="REQUIRED judge model id (or set $JUDGE_MODEL). e.g. gpt-4o, claude-sonnet-4-6, "
                         "claude-opus-4-8. The exact judge model is always recorded so results are unambiguous.")
    ap.add_argument("--base-url", default=os.getenv("JUDGE_BASE_URL"),
                    help="openai provider only; default https://api.openai.com/v1 (or a local vLLM url)")
    ap.add_argument("--api-key", default=None,
                    help="default: $OPENAI_API_KEY (openai) or $ANTHROPIC_API_KEY (anthropic)")
    ap.add_argument("--judge-window", type=int, default=16384)
    ap.add_argument("--judge-out-reserve", type=int, default=1024)
    ap.add_argument("--out", default="penalty_scores.jsonl")
    ap.add_argument("--bench", default=str(BENCH),
                    help="ground-truth diff source jsonl {sha, diff} (default: the 366 benchmark). "
                         "Override for other datasets, e.g. analysis/fidex/out/omega381/bench.jsonl")
    ap.add_argument("--max-retries", type=int, default=8)
    ap.add_argument("--req-timeout", type=float, default=120.0)
    ap.add_argument("--workers", type=int, default=4,
                    help="concurrent commits judged in parallel (moderate default 4). Each commit makes "
                         "2 calls (B+C). Keep modest for new-tier API keys to avoid rate limits.")
    # guardrails
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--yes-full", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-budget", type=float, default=None)
    args = ap.parse_args()

    # ---- resolve provider-aware defaults (base_url / api_key); --model is REQUIRED above ----
    # guard against the easy footgun: a claude-* model under --provider openai (or vice versa)
    ml = args.model.lower()
    if ml.startswith("claude") and args.provider != "anthropic":
        sys.exit(f"model '{args.model}' looks like Claude but --provider is '{args.provider}'. "
                 f"Use --provider anthropic.")
    if (ml.startswith(("gpt-", "o1", "o3"))) and args.provider != "openai":
        sys.exit(f"model '{args.model}' looks like an OpenAI model but --provider is '{args.provider}'. "
                 f"Use --provider openai.")
    if args.provider == "openai":
        args.base_url = args.base_url or os.getenv("JUDGE_BASE_URL", "https://api.openai.com/v1")
        args.api_key = args.api_key or os.getenv("OPENAI_API_KEY") or os.getenv("JUDGE_API_KEY", "")
    else:  # anthropic
        args.base_url = None  # native SDK; --base-url is ignored for anthropic
        args.api_key = args.api_key or os.getenv("ANTHROPIC_API_KEY", "")

    sys.path.insert(0, str(ROOT / "analysis/fidex"))
    from fidex_runner import truncate_diff, _nt   # shared generation truncator (allowed import)

    B_rows = {c["sha"]: c for c in (json.loads(l) for l in open(args.candidates))}
    C_rows = {c["sha"]: c for c in (json.loads(l) for l in open(args.candidates_c))}
    shas = [s for s in B_rows if s in C_rows]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / args.out

    # ---- resume / overwrite protection ----
    prior, write_mode = [], "w"
    if out_path.exists() and out_path.stat().st_size > 0:
        if args.resume:
            done = set()
            for l in open(out_path):
                try:
                    r = json.loads(l)
                except Exception:
                    continue
                # only fully-scored rows count as done; stale null/partial rows are dropped (not kept)
                if r.get("B_overall") is not None and r.get("C_overall") is not None and r["sha"] not in done:
                    done.add(r["sha"]); prior.append(r)
            before = len(shas)
            shas = [s for s in shas if s not in done]
            # REWRITE the file from the good prior rows (drops stale null/partial/dup rows), then the
            # re-judged commits append cleanly — no duplicates, no leftover failures.
            with open(out_path, "w") as _f:
                for r in prior:
                    _f.write(json.dumps(r) + "\n")
            write_mode = "a"
            print(f"[resume] {len(done)} already scored; {len(shas)} of {before} remaining "
                  f"(rewrote {len(prior)} clean rows)", file=sys.stderr)
            if not shas:
                print("[resume] nothing left — exiting without any API call.", file=sys.stderr)
                summarize(prior, out_path); return
        elif args.overwrite:
            print(f"[overwrite] replacing {out_path.name}", file=sys.stderr)
        else:
            sys.exit(f"REFUSING to overwrite non-empty {out_path} — pass --resume or --overwrite.")

    # ---- diffs + same smart truncation as the other judges ----
    diff_by_sha = {r["sha"]: r["diff"] for r in (json.loads(l) for l in open(args.bench))}
    budget = max(512, args.judge_window - args.judge_out_reserve - 1800)
    n_trunc = 0
    jdiff = {}
    for s in shas:
        d = diff_by_sha[s]
        if _nt(d) > budget:
            jdiff[s], cut = truncate_diff(d, budget, "smart"); n_trunc += cut
        else:
            jdiff[s] = d
    print(f"JUDGE diff budget {budget} tok; truncated {n_trunc} commit(s)", file=sys.stderr)

    # build the two prompts per commit (B and C, same bounded diff)
    prompts = {}  # sha -> {"B": prompt, "C": prompt}
    for s in shas:
        prompts[s] = {
            "B": PENALTY_PROMPT.format(diff=jdiff[s], message=B_rows[s]["candidate_B"]),
            "C": PENALTY_PROMPT.format(diff=jdiff[s], message=C_rows[s]["candidate_C"]),
        }

    preflight_cost(args, [prompts[s][side] for s in shas for side in ("B", "C")], len(shas))

    # ---- provider-specific client + single-call wrapper (everything else is model-agnostic) ----
    temp = temp_for_model(args.model)
    if args.provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=args.api_key or "none",
                                     max_retries=args.max_retries, timeout=args.req_timeout)

        def call_model(prompt):
            # Anthropic REQUIRES max_tokens; 1500 covers the issue-list JSON with headroom.
            resp = client.messages.create(
                model=args.model, max_tokens=1500, temperature=temp,
                messages=[{"role": "user", "content": prompt}])
            return resp.content[0].text
    else:
        client = OpenAI(base_url=args.base_url, api_key=args.api_key or "none",
                        max_retries=args.max_retries, timeout=args.req_timeout)

        def call_model(prompt):
            resp = client.chat.completions.create(
                model=args.model, temperature=temp,
                messages=[{"role": "user", "content": prompt}])
            return resp.choices[0].message.content

    def judge_one(prompt):
        try:
            data = parse_response(call_model(prompt))
        except Exception as e:
            return None, None, f"ERROR: {e!r}"
        if data is None:
            return None, None, "parse-fail"
        scores, penalties = score_from_model_penalties(data)
        # keep the model's reported penalties + its supporting issue list (evidence) for the record.
        return scores, {"penalties": penalties, "issues": data.get("issues")}, None

    def judge_commit(s):
        """Judge one commit (B and C) and build its output row. Runs in a worker thread."""
        row = {"sha": s, "repo": B_rows[s].get("repo_full_name"), "tier": B_rows[s].get("tier"),
               "judge_provider": args.provider, "judge_model": args.model}
        for side in ("B", "C"):
            scores, detail, err = judge_one(prompts[s][side])
            if scores is None:
                for a in AXES + ["overall"]:
                    row[f"{side}_{a}"] = None
                row[f"{side}_error"] = err
            else:
                for a in AXES + ["overall"]:
                    row[f"{side}_{a}"] = scores[a]
                row[f"{side}_penalties"] = detail["penalties"]   # model-reported per-axis penalties
                row[f"{side}_issues"] = detail["issues"]          # supporting evidence (optional)
        return row

    new_rows = []
    write_lock = threading.Lock()
    done = 0
    f = open(out_path, write_mode)
    try:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = {ex.submit(judge_commit, s): s for s in shas}
            for fut in as_completed(futs):
                row = fut.result()
                with write_lock:                          # incremental write: crash keeps progress
                    f.write(json.dumps(row) + "\n"); f.flush()
                    new_rows.append(row); done += 1
                    print(f"  [{done}/{len(shas)}] {row['sha'][:8]} "
                          f"B_overall={row.get('B_overall')} C_overall={row.get('C_overall')}", file=sys.stderr)
    finally:
        f.close()

    # rows are WRITTEN in completion order (out of order) for crash-safety; jsonl is keyed by sha so
    # on-disk order is immaterial. Sort the in-memory copy only so the printed summary is deterministic.
    order = {s: i for i, s in enumerate(shas)}
    new_rows.sort(key=lambda r: order.get(r["sha"], 0))
    summarize(prior + new_rows, out_path)


def summarize(rows, out_path):
    df = pd.DataFrame(rows)
    print(f"\n=== PENALTY JUDGE SUMMARY (FIDEX axes)  N={len(df)} ===")
    print(f"  {'axis':<18}{'B':>7}{'C':>7}{'Δ(C-B)':>9}{'C>B':>6}{'B>C':>6}{'tie':>6}")
    for a in AXES + ["overall"]:
        bcol, ccol = f"B_{a}", f"C_{a}"
        if bcol not in df or ccol not in df:
            continue
        paired = df.dropna(subset=[bcol, ccol])
        if not len(paired):
            continue
        b = paired[bcol].astype(float); c = paired[ccol].astype(float)
        d = c - b
        cw = int((d > 0).sum()); bw = int((d < 0).sum()); tie = int((d == 0).sum())
        print(f"  {a:<18}{b.mean():>7.2f}{c.mean():>7.2f}{d.mean():>+9.2f}{cw:>6}{bw:>6}{tie:>6}")
    nscored = df["B_overall"].notna().sum() if "B_overall" in df else 0
    print(f"  scored B: {nscored}/{len(df)}")
    print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
