#!/usr/bin/env python3
"""
4-arm 2x2 factorial generation for the FIDEX vs FIDEX-CER experiment on OMEGA-381 (additive;
does not touch generate.py / build_prompts.py / fidex_runner.py — only imports them read-only).

Two binary knobs:
  final-prompt change-slot: diff | CER      explanation grounding: from diff | from CER
  A1 FIDEX-diff (diff, diff)   A2 FIDEX-CER (CER, CER)   A3 CER-ctx (CER, diff)   A4 CER-expl (diff, CER)

Everything else identical across arms: FIDEX SYSTEM_MSG + USER_PROMPT_TMPL (the only edit is a
runtime header relabel "The Git diff:" -> "The code changes (CER):" for CER-slot arms), the
method/class summaries + issues/PRs + file importance (from FIDEX.csv via context.jsonl), the
model (Llama-3.1-8B-AWQ), and decoding (explanation temp0/max1000; final temp0/max500).
Two explanations are computed ONCE per commit (from diff, from CER) and reused across arms.

USAGE
  # SLM server must be up (analysis/fidex/serve_slm.sh) at :8001
  .venv/bin/python analysis/fidex/generate_omega381.py --max-commits 3 --out-prefix smoke_   # smoke
  .venv/bin/python analysis/fidex/generate_omega381.py                                        # full
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fidex_runner as F
import cer_adapter as CA
from openai import OpenAI

OUT_DIR = HERE / "out" / "omega381"
CONTEXT = OUT_DIR / "context.jsonl"
CER = OUT_DIR / "cer.jsonl"
W, GEN = 16384, 500

# arm -> (slot_is_cer, expl_is_cer)
ARMS = {
    "a1_fidex_diff": (False, False),
    "a2_fidex_cer":  (True,  True),
    "a3_cer_ctx":    (True,  False),
    "a4_cer_expl":   (False, True),
}


def build_user(rec, slot_text, is_cer):
    tmpl = F.USER_PROMPT_TMPL
    if is_cer:                                # only edit: relabel the change-slot header
        tmpl = tmpl.replace("The Git diff:", "The code changes (CER):")
    return tmpl.format(
        git_diff="\n" + slot_text,
        changed_files_importance=rec["changed_files_importance"],
        changed_method_summaries=rec["changed_method_summaries"],
        changed_class_functionality_summary=rec["changed_class_functionality_summary"],
        associated_issues=rec["associated_issues"],
        associated_pull_requests=rec["associated_pull_requests"],
    )


def gen(client, model, system, user):
    resp = client.chat.completions.create(
        model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0, max_tokens=GEN,
    )
    raw = resp.choices[0].message.content
    u = getattr(resp, "usage", None)
    out_tok = getattr(u, "completion_tokens", 0) if u else 0
    return raw, F.format_output(raw), (out_tok or F._nt(raw))


def process_commit(client, model, rec, cerobj):
    sha = rec["sha"]
    diff = rec["git_diff"]
    cer_text = CA.render_cer(cerobj)
    # two explanations, computed once, reused
    expl_diff = F.explain_diff(client, model, diff)
    expl_cer = CA.explain_from_cer(client, model, cerobj)
    diff_tok, cer_tok = F._nt(diff), F._nt(cer_text)
    expl = {False: expl_diff, True: expl_cer}
    expl_out = {False: F._nt(expl_diff), True: F._nt(expl_cer)}
    rows = {}
    for arm, (slot_is_cer, expl_is_cer) in ARMS.items():
        body = (cer_text if slot_is_cer else diff)
        slot_text = body + "\n\n" + expl[expl_is_cer]
        user = build_user(rec, slot_text, slot_is_cer)
        raw, msg, fout = gen(client, model, F.SYSTEM_MSG, user)
        fin = F._nt(F.SYSTEM_MSG) + F._nt(user)
        rows[arm] = {
            "sha": sha, "arm": arm, "message": msg, "candidate_B": msg, "candidate_C": msg,
            "candidate_raw": raw, "reference": rec["reference"], "explanation": expl[expl_is_cer],
            "slot": ("cer" if slot_is_cer else "diff"), "expl_from": ("cer" if expl_is_cer else "diff"),
            "repr_tok": (cer_tok if slot_is_cer else diff_tok),
            "expl_output_tok": expl_out[expl_is_cer],
            "final_input_tok": fin, "final_output_tok": fout, "fits": fin + GEN <= W,
            "diff_tok": diff_tok, "cer_tok": cer_tok,
        }
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-commits", type=int, default=0)
    ap.add_argument("--shas", default="")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--model", default="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4")
    ap.add_argument("--base-url", default="http://0.0.0.0:8001/v1")
    ap.add_argument("--api-key", default="lm-studio")
    ap.add_argument("--out-prefix", default="")
    # Dataset is selectable: defaults = OMEGA-381 (prebuilt). For AIDev, pass the AIDev context/cer/out-dir
    # produced by tools/aidev_prep.py + tools/build_cer_aidev.py.
    ap.add_argument("--context", default=str(CONTEXT), help="context.jsonl (FIDEX fields); default OMEGA-381")
    ap.add_argument("--cer", default=str(CER), help="cer.jsonl matching the context")
    ap.add_argument("--out-dir", default=str(OUT_DIR), help="where arm files are written")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace existing arm files (fresh run)")
    ap.add_argument("--resume", action="store_true",
                    help="skip commits already complete in ALL 4 arm files and APPEND (no re-gen)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ctx = {json.loads(l)["sha"]: json.loads(l) for l in open(args.context)}
    cers = {json.loads(l)["sha"]: json.loads(l) for l in open(args.cer)}
    # eligible = has diff + a CER with >=1 ok file (so all 4 arms are valid on the same commit set)
    shas = [s for s, r in ctx.items()
            if r.get("git_diff") and cers.get(s, {}).get("n_files_ok", 0) > 0]
    if args.shas:
        want = set(args.shas.split(",")); shas = [s for s in shas if s in want or s[:8] in want]
    if args.max_commits:
        shas = shas[: args.max_commits]
    print(f"eligible commits (diff + CER): {len(shas)}", file=sys.stderr)

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {arm: out_dir / f"{args.out_prefix}{arm}.jsonl" for arm in ARMS}
    write_mode = "w"
    if args.resume:
        # a commit is "done" only if it has a non-empty message in ALL 4 arm files
        def done_in(p):
            if not p.exists():
                return set()
            return {r["sha"] for r in (json.loads(l) for l in open(p)) if (r.get("message") or "").strip()}
        done = set.intersection(*[done_in(p) for p in paths.values()]) if all(p.exists() for p in paths.values()) else set()
        before = len(shas)
        shas = [s for s in shas if s not in done]
        write_mode = "a"
        print(f"[resume] {len(done)} already done; {len(shas)} of {before} remaining", file=sys.stderr)
        if not shas:
            print("[resume] nothing left — exiting.", file=sys.stderr); return
    else:
        for p in paths.values():
            if p.exists() and p.stat().st_size > 0 and not args.overwrite:
                sys.exit(f"REFUSING to overwrite {p} — pass --overwrite (fresh) or --resume (skip done, append).")
    fhs = {arm: open(paths[arm], write_mode) for arm in ARMS}

    client = OpenAI(base_url=args.base_url, api_key=args.api_key, max_retries=6, timeout=180)
    lock = threading.Lock()
    done = errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_commit, client, args.model, ctx[s], cers[s]): s for s in shas}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                rows = fut.result()
            except Exception as e:
                errors += 1
                print(f"  ERR {s[:8]}: {repr(e)[:100]}", file=sys.stderr); continue
            with lock:
                for arm, row in rows.items():
                    fhs[arm].write(json.dumps(row) + "\n"); fhs[arm].flush()
                done += 1
                if done % 25 == 0 or done == len(shas):
                    print(f"  {done}/{len(shas)}", file=sys.stderr)
    for fh in fhs.values():
        fh.close()

    print(f"\n=== GENERATION DONE  commits={done} errors={errors} ===")
    for arm in ARMS:
        print(f"  -> {paths[arm]}")


if __name__ == "__main__":
    main()
