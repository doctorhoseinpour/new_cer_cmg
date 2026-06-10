#!/usr/bin/env python3
"""Build CER for AIDev-366 commits by reusing the OMEGA-381 tokenless srcDiff->CER builder.

The OMEGA-381 builder (analysis/fidex/omega381_build_cer.py) targets that dataset's context.jsonl;
this thin wrapper points the SAME machinery (split diff -> reverse-patch -> Docker srcdiff/ubuntu ->
CER_generator) at AIDev's curated_benchmark.jsonl records, writing the CER in the identical schema.

Requires: Docker with the `srcdiff/ubuntu` image, and outbound access to raw.githubusercontent.com.

USAGE
  python tools/build_cer_aidev.py --shas <sha1,sha2>     # specific commits (smoke)
  python tools/build_cer_aidev.py --all --workers 6      # all 366
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data/aidev/build/curated_benchmark.jsonl"
OUT_DIR = ROOT / "analysis/fidex/out/aidev"
FILECACHE = OUT_DIR / "filecache"

sys.path.insert(0, str(ROOT / "analysis/fidex"))
import omega381_build_cer as B  # noqa: E402  reuse build_commit_cer + the srcDiff/CER helpers


def _aidev_rec(r: dict) -> dict:
    """Remap AIDev curated_benchmark keys to what B.build_commit_cer expects."""
    return {"repo": r["repo_full_name"], "sha": r["sha"], "git_diff": r["diff"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shas", default="", help="comma-separated sha/prefix subset")
    ap.add_argument("--all", action="store_true", help="build all commits in curated_benchmark")
    ap.add_argument("--max-commits", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(OUT_DIR / "cer_aidev.jsonl"))
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(BENCH)]
    if args.shas:
        want = set(args.shas.split(","))
        recs = [r for r in recs if r["sha"] in want or r["sha"][:12] in want]
    elif not args.all:
        ap.error("pass --shas <...> or --all")
    if args.max_commits:
        recs = recs[: args.max_commits]

    FILECACHE.mkdir(parents=True, exist_ok=True)
    B.FILECACHE = FILECACHE  # redirect the reused builder's GitHub cache under this repo
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    qual_path = out_path.with_name(out_path.stem + "_quality.jsonl")

    print(f"building CER for {len(recs)} AIDev commits "
          f"(token: {'yes' if B.TOKEN else 'no, reverse-patch only'}, workers {args.workers})", file=sys.stderr)
    lock = threading.Lock()
    done = 0
    with open(out_path, "w") as cf, open(qual_path, "w") as qf, \
            ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(B.build_commit_cer, _aidev_rec(r)): r["sha"] for r in recs}
        for fut in as_completed(futs):
            sha = futs[fut]
            try:
                cer, qual = fut.result()
            except Exception as e:
                cer = {"sha": sha, "files": [], "n_events": 0, "n_files_ok": 0, "n_files_failed": 0}
                qual = {"sha": sha, "n_files_ok": 0, "n_files_failed": 0, "error": repr(e)[:160], "files": []}
            with lock:
                cf.write(json.dumps(cer) + "\n"); cf.flush()
                qf.write(json.dumps(qual) + "\n"); qf.flush()
                done += 1
                if done % 10 == 0 or done == len(recs):
                    print(f"  {done}/{len(recs)}", file=sys.stderr)

    cers = [json.loads(l) for l in open(out_path)]
    ok = sum(1 for c in cers if c["n_files_ok"] > 0)
    print(f"\nCER built: {ok}/{len(cers)} commits with >=1 file -> {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
