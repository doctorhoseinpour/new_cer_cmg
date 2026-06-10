#!/usr/bin/env python3
"""
Build CER for the OMEGA-381 commits (additive; nothing here touches the 366 pipeline).

Tokenless single-source-of-truth approach:
  after-file  = fetched unauthenticated from raw.githubusercontent at the commit sha
  before-file = the after-file with the commit's unified diff REVERSE-applied (`patch -R`)
  => before/after derive from the exact same diff the control arm uses.

  before/after -> srcDiff (Docker `srcdiff/ubuntu`, -l Java) -> XML -> CER_generator.py -> events.

A GitHub token is OPTIONAL: if `analysis/context/.ghtoken` (or $GH_TOKEN) is present, it is used
only as a FALLBACK to fetch the before-file directly (parent sha) when reverse-patch fails.

Outputs (keyed by sha):
  out/omega381/cer.jsonl          {sha, files:[{path, events}], n_events, n_files_ok, n_files_failed}
  out/omega381/cer_quality.jsonl  per-commit + per-file extraction quality (for the D6 report)

USAGE
  .venv/bin/python analysis/fidex/omega381_build_cer.py --max-commits 10   # smoke
  .venv/bin/python analysis/fidex/omega381_build_cer.py                     # full 381
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT_DIR = HERE / "out" / "omega381"
FILECACHE = OUT_DIR / "filecache"
CONTEXT = OUT_DIR / "context.jsonl"
CER_GEN = ROOT / "CER/Scripts/CER_generator.py"
SRCDIFF_IMG = "srcdiff/ubuntu"
PY = sys.executable

_SESS = requests.Session()
_MISSING = "\0MISSING\0"


def load_token():
    import os
    t = os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN")
    if t:
        return t.strip()
    f = ROOT / "analysis/context/.ghtoken"
    return f.read_text().strip() if f.exists() else None


TOKEN = load_token()


def _cpath(repo, sha, path):
    safe = f"{repo}@{sha}@{path}".replace("/", "__")
    return FILECACHE / safe


def fetch_raw(repo, ref, path):
    """Fetch a file at a ref via raw.githubusercontent (unauthenticated), cached."""
    if not ref:
        return None
    cp = _cpath(repo, ref, path)
    if cp.exists():
        t = cp.read_text(errors="replace")
        return None if t == _MISSING else t
    r = _SESS.get(f"https://raw.githubusercontent.com/{repo}/{ref}/{path}", timeout=30)
    cp.parent.mkdir(parents=True, exist_ok=True)
    if r.status_code == 200:
        cp.write_text(r.text)
        return r.text
    cp.write_text(_MISSING)
    return None


_parent_cache = {}
_parent_lock = threading.Lock()


def parent_sha(repo, sha):
    """Fallback only: parent sha via GitHub API (needs token to avoid the 60/hr limit)."""
    key = f"{repo}@{sha}"
    with _parent_lock:
        if key in _parent_cache:
            return _parent_cache[key]
    h = {"Accept": "application/vnd.github+json"}
    if TOKEN:
        h["Authorization"] = f"Bearer {TOKEN}"
    r = _SESS.get(f"https://api.github.com/repos/{repo}/commits/{sha}", headers=h, timeout=30)
    v = None
    if r.status_code == 200:
        ps = r.json().get("parents") or []
        v = ps[0]["sha"] if ps else None
    with _parent_lock:
        _parent_cache[key] = v
    return v


def split_diff_per_file(diff):
    """Yield (a_path, b_path, chunk_text, status) per file in a unified git diff.
    status in {modified, new, deleted}."""
    chunks = re.split(r"(?m)^(?=diff --git )", diff)
    for ch in chunks:
        if not ch.strip().startswith("diff --git"):
            continue
        a = re.search(r"(?m)^--- (?:a/(.+)|/dev/null)\s*$", ch)
        b = re.search(r"(?m)^\+\+\+ (?:b/(.+)|/dev/null)\s*$", ch)
        if not a or not b:
            continue
        a_path = a.group(1)
        b_path = b.group(1)
        if a_path is None:
            status = "new"
        elif b_path is None:
            status = "deleted"
        else:
            status = "modified"
        path = b_path or a_path
        yield a_path, b_path, ch, status, path


def reverse_to_before(chunk, after_text, b_path):
    """Reconstruct the before-file by reverse-applying a single file's diff chunk to its after text."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fp = td / b_path
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(after_text)
        (td / "f.diff").write_text(chunk)
        r = subprocess.run(
            ["patch", "-R", "-p1", "-i", "f.diff", "--no-backup-if-mismatch", "-f", "-s"],
            cwd=td, capture_output=True, text=True,
        )
        if r.returncode != 0 or not fp.exists():   # rc!=0 or rename moved the file away
            return None
        return fp.read_text(errors="replace")


def run_srcdiff(before_text, after_text):
    """before/after -> srcDiff XML (Docker, Java). Returns xml string or None."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "before.java").write_text(before_text)
        (td / "after.java").write_text(after_text)
        r = subprocess.run(
            ["docker", "run", "--rm", "-v", f"{td}:/w", "-w", "/w", SRCDIFF_IMG,
             "srcdiff", "-l", "Java", "before.java", "after.java"],
            capture_output=True, text=True,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return None
        return r.stdout


def xml_to_events(xml):
    """srcDiff XML -> CER events via CER_generator.py."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "d.xml").write_text(xml)
        r = subprocess.run([PY, str(CER_GEN), str(td / "d.xml"), str(td / "c.json")],
                           capture_output=True, text=True)
        if r.returncode != 0 or not (td / "c.json").exists():
            return None
        return json.loads((td / "c.json").read_text()).get("events", [])


def file_quality(events):
    n = len(events)
    bc = sum(1 for e in events if e.get("node") == "block_content")
    ops = {}
    for e in events:
        ops[e.get("op")] = ops.get(e.get("op"), 0) + 1
    return {"n_events": n, "block_content": bc,
            "block_content_ratio": round(bc / n, 3) if n else 0.0, "ops": ops}


def build_commit_cer(rec):
    repo, sha, diff = rec["repo"], rec["sha"], rec["git_diff"]
    files_out, qual_files = [], []
    par = None
    for a_path, b_path, chunk, status, path in split_diff_per_file(diff):
        if not path.endswith(".java"):
            continue
        if status == "deleted":
            qual_files.append({"path": path, "status": "deleted", "method": "skip", "ok": False})
            continue
        if a_path and b_path and a_path != b_path:   # rename: reverse-patch moves the file -> skip cleanly
            qual_files.append({"path": path, "status": "rename", "method": "skip_rename", "ok": False})
            continue
        try:
            after = fetch_raw(repo, sha, path)
            if after is None:
                qual_files.append({"path": path, "status": status, "method": "after_404", "ok": False})
                continue
            # reconstruct before
            if status == "new":
                before, method = "", "new_empty"
            else:
                before = reverse_to_before(chunk, after, path)
                method = "reverse_patch"
                if before is None and TOKEN:
                    par = par or parent_sha(repo, sha)
                    before = fetch_raw(repo, par, path) if par else None
                    method = "token_fetch" if before is not None else "reverse_patch_FAILED"
                if before is None:
                    qual_files.append({"path": path, "status": status, "method": "reverse_patch_FAILED", "ok": False})
                    continue
            xml = run_srcdiff(before, after)
            if xml is None:
                qual_files.append({"path": path, "status": status, "method": method, "ok": False, "fail": "srcdiff"})
                continue
            events = xml_to_events(xml)
            if events is None:
                qual_files.append({"path": path, "status": status, "method": method, "ok": False, "fail": "cer_gen"})
                continue
            files_out.append({"path": path, "events": events})
            q = file_quality(events); q.update({"path": path, "status": status, "method": method, "ok": True})
            qual_files.append(q)
        except Exception as e:
            qual_files.append({"path": path, "status": status, "method": "exception", "ok": False, "fail": repr(e)[:120]})
            continue

    n_ok = sum(1 for f in qual_files if f.get("ok"))
    n_fail = sum(1 for f in qual_files if not f.get("ok"))
    n_events = sum(len(f["events"]) for f in files_out)
    cer = {"sha": sha, "files": files_out, "n_events": n_events,
           "n_files_ok": n_ok, "n_files_failed": n_fail}
    qual = {"sha": sha, "repo": repo, "n_files_ok": n_ok, "n_files_failed": n_fail,
            "n_events": n_events, "files": qual_files}
    return cer, qual


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-commits", type=int, default=0, help="0 = all; else first N (smoke)")
    ap.add_argument("--shas", default="", help="comma-separated sha (or prefix) subset")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="cer.jsonl")
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(CONTEXT)]
    if args.shas:
        want = set(args.shas.split(","))
        recs = [r for r in recs if r["sha"] in want or r["sha"][:8] in want]
    if args.max_commits:
        recs = recs[: args.max_commits]

    FILECACHE.mkdir(parents=True, exist_ok=True)
    cer_path = OUT_DIR / args.out
    qual_path = OUT_DIR / "cer_quality.jsonl"
    print(f"building CER for {len(recs)} commits (token: {'yes' if TOKEN else 'no, reverse-patch only'}, "
          f"workers {args.workers})", file=sys.stderr)

    lock = threading.Lock()
    done = 0
    with open(cer_path, "w") as cf, open(qual_path, "w") as qf, \
            ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(build_commit_cer, r): r["sha"] for r in recs}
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

    # summary
    cers = [json.loads(l) for l in open(cer_path)]
    commits_with_cer = sum(1 for c in cers if c["n_files_ok"] > 0)
    files_ok = sum(c["n_files_ok"] for c in cers)
    files_fail = sum(c["n_files_failed"] for c in cers)
    print(f"\n=== CER BUILD SUMMARY (N={len(cers)}) ===")
    print(f"  commits with >=1 CER file: {commits_with_cer}/{len(cers)}")
    print(f"  java files: ok {files_ok}  failed {files_fail}")
    print(f"  -> {cer_path}\n  -> {qual_path}")


if __name__ == "__main__":
    main()
