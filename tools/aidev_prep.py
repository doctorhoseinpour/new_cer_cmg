#!/usr/bin/env python3
"""Prep an AIDev-366 context.jsonl + bench.jsonl in the OMEGA-381 FIDEX format, so the SAME 2x2 driver
(generate_omega381.py) can run on AIDev. Reuses fidex_runner's context helpers over curated_benchmark.

context.jsonl rows match what generate_omega381 expects:
  {sha, reference, git_diff, changed_method_summaries, changed_class_functionality_summary,
   associated_issues, associated_pull_requests, changed_files_importance}

USAGE
  python tools/aidev_prep.py                  # -> analysis/fidex/out/aidev/{context,bench}.jsonl
  python tools/aidev_prep.py --shas <a,b>     # subset
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data/aidev/build/curated_benchmark.jsonl"
OUT_DIR = ROOT / "analysis/fidex/out/aidev"

sys.path.insert(0, str(ROOT / "analysis/fidex"))
import fidex_runner as F  # noqa: E402  reuse cmms_for / class_summary_for / build_issue_text / etc.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--shas", default="")
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(BENCH)]
    if args.shas:
        want = set(args.shas.split(","))
        recs = [r for r in recs if r["sha"] in want or r["sha"][:12] in want]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cpath, bpath = out_dir / "context.jsonl", out_dir / "bench.jsonl"
    with open(cpath, "w") as cf, open(bpath, "w") as bf:
        for r in recs:
            sha = r["sha"]
            cf.write(json.dumps({
                "sha": sha,
                "reference": r.get("commit_message", ""),
                "git_diff": r.get("diff", ""),
                "changed_method_summaries": F.cmms_for(sha),
                "changed_class_functionality_summary": F.class_summary_for(sha),
                "associated_issues": F.build_issue_text(r),
                "associated_pull_requests": F.build_pr_text_gated(r),
                "changed_files_importance": F.build_importance(r),
            }) + "\n")
            bf.write(json.dumps({"sha": sha, "diff": r.get("diff", "")}) + "\n")
    print(f"wrote {len(recs)} rows -> {cpath}\n                  {bpath}", file=sys.stderr)


if __name__ == "__main__":
    main()
