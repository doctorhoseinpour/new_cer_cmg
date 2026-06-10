#!/usr/bin/env python3
"""
OMEGA-381 data prep for the FIDEX-vs-FIDEX-CER 2x2 factorial (additive; does not touch the 366 pipeline).

Reads OMEGA's published Llama-3-8B FIDEX results CSV (which already carries, per commit, the full
FIDEX context: raw diff + method/class summaries + issues/PRs + file importance + the human
reference message HM) and emits two JSONL files keyed by sha:

  out/omega381/context.jsonl  -- one row per commit with every FIDEX context field (used to build
                                 the final prompt; identical across all four arms)
  out/omega381/bench.jsonl    -- {sha, diff} ground truth for the penalty judge (--bench), so both
                                 arms are judged against the identical raw diff

USAGE
  .venv/bin/python analysis/fidex/omega381_prep.py
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIDEX_CSV = ROOT / "omega/cmg_results/llama-3-8b-instruct-awq/FIDEX.csv"
OUT_DIR = HERE / "out" / "omega381"

# the FIDEX context fields we carry through verbatim (held constant across all arms)
CTX_FIELDS = [
    "changed_method_summaries",
    "changed_class_functionality_summary",
    "associated_issues",
    "associated_pull_requests",
    "changed_files_importance",
]
FB_METHOD = "not located within any method body"
FB_CLASS = "not located within any class body"


def main():
    df = pd.read_csv(FIDEX_CSV, engine="python")
    assert df["commit"].is_unique, "expected unique commit shas"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ctx_path = OUT_DIR / "context.jsonl"
    bench_path = OUT_DIR / "bench.jsonl"
    n = 0
    real_m = real_c = 0
    with open(ctx_path, "w") as cf, open(bench_path, "w") as bf:
        for _, r in df.iterrows():
            sha = str(r["commit"]).strip()
            diff = "" if pd.isna(r["git_diff"]) else str(r["git_diff"])
            row = {
                "sha": sha,
                "commit_url": str(r["commit_url"]),
                "repo": str(r["project"]),          # owner/repo
                "project": str(r["project"]),
                "reference": "" if pd.isna(r["HM"]) else str(r["HM"]),
                "git_diff": diff,
            }
            for k in CTX_FIELDS:
                row[k] = "" if pd.isna(r[k]) else str(r[k])
            cf.write(json.dumps(row) + "\n")
            bf.write(json.dumps({"sha": sha, "diff": diff}) + "\n")
            n += 1
            if FB_METHOD not in row["changed_method_summaries"]:
                real_m += 1
            if FB_CLASS not in row["changed_class_functionality_summary"]:
                real_c += 1

    print(f"wrote {n} commits")
    print(f"  -> {ctx_path}")
    print(f"  -> {bench_path}")
    print(f"  real method summaries: {real_m}/{n}   non-fallback class summaries: {real_c}/{n}")


if __name__ == "__main__":
    main()
