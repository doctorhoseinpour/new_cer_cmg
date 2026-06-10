#!/usr/bin/env python3
"""Qualitative side-by-side of two generation arms vs the human reference.

Each arm jsonl (from generate_omega381.py) carries: sha, message (generated), reference (human),
explanation, slot, expl_from. So this needs only the two arm files.

USAGE  (A1 FIDEX-diff vs A2 FIDEX-CER):
  python tools/compare_arms.py \
    --a analysis/fidex/out/omega381/a1_fidex_diff.jsonl \
    --b analysis/fidex/out/omega381/a2_fidex_cer.jsonl \
    --out-dir analysis/fidex/out/omega381/compare
"""
import argparse
import json
from pathlib import Path


def _load(p):
    return {json.loads(l)["sha"]: json.loads(l) for l in open(p)}


def _first(s):
    s = (s or "").strip()
    return s.splitlines()[0] if s else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="arm A jsonl (e.g. a1_fidex_diff.jsonl)")
    ap.add_argument("--b", required=True, help="arm B jsonl (e.g. a2_fidex_cer.jsonl)")
    ap.add_argument("--out-dir", default="compare")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    A, B = _load(args.a), _load(args.b)
    nameA, nameB = Path(args.a).stem, Path(args.b).stem
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    shas = list(A.keys())
    if args.limit:
        shas = shas[: args.limit]
    rows = []
    for sha in shas:
        a, b = A.get(sha, {}), B.get(sha, {})
        human = a.get("reference") or b.get("reference") or ""
        doc = [
            f"# Compare `{sha[:12]}`\n",
            "## Human (reference)\n```\n" + human.strip() + "\n```\n",
            f"## {nameA}  _(slot={a.get('slot')}, expl_from={a.get('expl_from')})_\n```\n"
            + (a.get("message") or "").strip() + "\n```\n",
            f"## {nameB}  _(slot={b.get('slot')}, expl_from={b.get('expl_from')})_\n```\n"
            + (b.get("message") or "").strip() + "\n```\n",
        ]
        if a.get("explanation"):
            doc.append(f"<details><summary>{nameA} explanation</summary>\n\n```\n"
                       + a["explanation"][:4000] + "\n```\n</details>\n")
        if b.get("explanation"):
            doc.append(f"<details><summary>{nameB} explanation</summary>\n\n```\n"
                       + b["explanation"][:4000] + "\n```\n</details>\n")
        (out / f"compare_{sha[:12]}.md").write_text("\n".join(doc))
        rows.append((sha[:12], _first(human), _first(a.get("message")), _first(b.get("message"))))

    md = [f"# Side-by-side: Human | {nameA} | {nameB}\n",
          f"| sha | human | {nameA} | {nameB} |", "|---|---|---|---|"]
    for sha, h, ma, mb in rows:
        md.append(f"| `{sha}` | {h[:42]} | {ma[:42]} | {mb[:42]} |")
    (out / "compare_index.md").write_text("\n".join(md))
    print(f"wrote {len(rows)} comparisons -> {out}/compare_index.md")


if __name__ == "__main__":
    main()
