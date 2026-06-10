#!/usr/bin/env python3
"""
Metrics + 2x2 factorial analysis for the FIDEX vs FIDEX-CER OMEGA-381 experiment (read-only,
self-contained; uses sacrebleu/rouge_score/nltk directly so numbers are comparable to OMEGA's
without importing its module).

Inputs:
  - the 4 arm files: out/omega381/{prefix}{a1_fidex_diff,a2_fidex_cer,a3_cer_ctx,a4_cer_expl}.jsonl
    (each row: sha, message, reference, repr_tok, expl_output_tok, final_input_tok, final_output_tok)
  - optional penalty-judge outputs (2 runs cover 4 arms):
      --penalty12  B=a1_fidex_diff, C=a2_fidex_cer
      --penalty34  B=a3_cer_ctx,    C=a4_cer_expl
    rows carry B_overall/C_overall (+ B_<axis>/C_<axis>) from run_judge_penalty.py

Outputs: a printed 2x2 table (automated metrics + judge axes + token stats), main effects +
interaction, paired Wilcoxon contrasts (A2/A3/A4 vs A1), and a JSON summary.

USAGE
  .venv/bin/python analysis/fidex/omega381_metrics.py \
     --penalty12 penalty_omega381_a1a2.jsonl --penalty34 penalty_omega381_a3a4.jsonl
"""
import argparse
import json
import statistics as st
from pathlib import Path

import sacrebleu
from rouge_score import rouge_scorer

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out" / "omega381"
ARMS = ["a1_fidex_diff", "a2_fidex_cer", "a3_cer_ctx", "a4_cer_expl"]
LABEL = {"a1_fidex_diff": "A1 FIDEX-diff", "a2_fidex_cer": "A2 FIDEX-CER",
         "a3_cer_ctx": "A3 CER-ctx", "a4_cer_expl": "A4 CER-expl"}

_rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def _meteor():
    try:
        import nltk
        from nltk.translate.meteor_score import meteor_score
        for d in ["wordnet", "omw-1.4"]:
            try:
                nltk.data.find("corpora/" + d)
            except LookupError:
                nltk.download(d, quiet=True)
        from nltk.tokenize import word_tokenize
        return meteor_score, word_tokenize
    except Exception:
        return None, None


def load_arm(prefix, arm):
    p = OUT_DIR / f"{prefix}{arm}.jsonl"
    return {r["sha"]: r for r in (json.loads(l) for l in open(p))} if p.exists() else {}


def load_penalty(path, b_arm, c_arm):
    """Return {sha: {arm: {overall, axes{...}}}} from one penalty-judge output file."""
    out = {}
    p = Path(path)
    if not p.is_absolute():
        p = HERE.parent / "judge" / "out" / path
    if not p.exists():
        p = Path(path)
    if not p.exists():
        return out
    for l in open(p):
        r = json.loads(l)
        if r.get("B_overall") is None or r.get("C_overall") is None:
            continue
        sha = r["sha"]
        out.setdefault(sha, {})
        out[sha][b_arm] = {"overall": r["B_overall"],
                           "axes": {k[2:]: v for k, v in r.items() if k.startswith("B_") and k != "B_overall"}}
        out[sha][c_arm] = {"overall": r["C_overall"],
                           "axes": {k[2:]: v for k, v in r.items() if k.startswith("C_") and k != "C_overall"}}
    return out


def main():
    global OUT_DIR                              # reassigned from --arm-dir below; load_arm() reads it
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="")
    ap.add_argument("--arm-dir", default=str(OUT_DIR), help="dir holding the arm files; default OMEGA-381")
    ap.add_argument("--penalty12", default="")
    ap.add_argument("--penalty34", default="")
    ap.add_argument("--out", default=str(OUT_DIR / "metrics_summary.json"))
    args = ap.parse_args()

    OUT_DIR = Path(args.arm_dir)               # load_arm() reads arm files from OUT_DIR
    arm_rows = {a: load_arm(args.prefix, a) for a in ARMS}
    # common sha set across all arms with a non-empty message + reference
    shas = set.intersection(*[set(d) for d in arm_rows.values()]) if all(arm_rows.values()) else set()
    shas = sorted(s for s in shas
                  if all((arm_rows[a][s].get("message") or "").strip() for a in ARMS)
                  and (next(iter(arm_rows.values()))[s].get("reference") or "").strip())
    print(f"commits with all 4 arms + reference: {len(shas)}")

    meteor_fn, wt = _meteor()
    pen = {}
    if args.penalty12:
        for k, v in load_penalty(args.penalty12, "a1_fidex_diff", "a2_fidex_cer").items():
            pen.setdefault(k, {}).update(v)
    if args.penalty34:
        for k, v in load_penalty(args.penalty34, "a3_cer_ctx", "a4_cer_expl").items():
            pen.setdefault(k, {}).update(v)

    # ---- per-arm aggregates ----
    summary = {}
    per_commit_overall = {a: {} for a in ARMS}   # arm -> sha -> judge overall
    for a in ARMS:
        preds = [arm_rows[a][s]["message"] for s in shas]
        refs = [arm_rows[a][s]["reference"] for s in shas]
        bleu = sacrebleu.corpus_bleu(preds, [refs]).score
        rl = 100 * st.mean(_rouge.score(r, p)["rougeL"].fmeasure for r, p in zip(refs, preds)) if shas else 0
        met = None
        if meteor_fn and shas:
            try:
                met = 100 * st.mean(meteor_fn([wt(r)], wt(p)) for r, p in zip(refs, preds))
            except Exception:
                met = None
        # token stats
        def mean(field):
            xs = [arm_rows[a][s].get(field) for s in shas if isinstance(arm_rows[a][s].get(field), (int, float))]
            return round(st.mean(xs), 1) if xs else None
        # judge
        jvals = [pen[s][a]["overall"] for s in shas if s in pen and a in pen[s]]
        for s in shas:
            if s in pen and a in pen[s]:
                per_commit_overall[a][s] = pen[s][a]["overall"]
        axes = {}
        if jvals:
            axkeys = set()
            for s in shas:
                if s in pen and a in pen[s]:
                    axkeys |= set(pen[s][a]["axes"])
            for ax in sorted(axkeys):
                vs = [pen[s][a]["axes"].get(ax) for s in shas if s in pen and a in pen[s]]
                vs = [v for v in vs if isinstance(v, (int, float))]
                if vs:
                    axes[ax] = round(st.mean(vs), 3)
        summary[a] = {
            "n": len(shas), "BLEU": round(bleu, 2), "ROUGE_L": round(rl, 2),
            "METEOR": (round(met, 2) if met is not None else None),
            "judge_overall": (round(st.mean(jvals), 3) if jvals else None),
            "judge_axes": axes,
            "repr_tok": mean("repr_tok"), "expl_output_tok": mean("expl_output_tok"),
            "final_input_tok": mean("final_input_tok"), "final_output_tok": mean("final_output_tok"),
        }

    # ---- print table ----
    cols = ["BLEU", "ROUGE_L", "METEOR", "judge_overall", "repr_tok", "final_input_tok", "final_output_tok"]
    print("\n" + "=" * 100)
    print(f"{'arm':<16}" + "".join(f"{c:>15}" for c in cols))
    for a in ARMS:
        s = summary[a]
        print(f"{LABEL[a]:<16}" + "".join(f"{str(s.get(c)):>15}" for c in cols))
    # judge axes
    if any(summary[a]["judge_axes"] for a in ARMS):
        axkeys = sorted(set().union(*[set(summary[a]["judge_axes"]) for a in ARMS]))
        print("\njudge per-axis (4.0 = no fault):")
        print(f"{'arm':<16}" + "".join(f"{ax[:13]:>15}" for ax in axkeys))
        for a in ARMS:
            print(f"{LABEL[a]:<16}" + "".join(f"{str(summary[a]['judge_axes'].get(ax)):>15}" for ax in axkeys))

    # ---- 2x2 main effects + interaction (on judge overall if present, else BLEU) ----
    def arm_mean(a, metric):
        return summary[a].get(metric)
    metric = "judge_overall" if summary["a1_fidex_diff"]["judge_overall"] is not None else "BLEU"
    m = {a: arm_mean(a, metric) for a in ARMS}
    if all(v is not None for v in m.values()):
        slot_eff = (m["a2_fidex_cer"] + m["a3_cer_ctx"]) / 2 - (m["a1_fidex_diff"] + m["a4_cer_expl"]) / 2
        expl_eff = (m["a2_fidex_cer"] + m["a4_cer_expl"]) / 2 - (m["a1_fidex_diff"] + m["a3_cer_ctx"]) / 2
        inter = (m["a2_fidex_cer"] + m["a1_fidex_diff"]) - (m["a3_cer_ctx"] + m["a4_cer_expl"])
        print(f"\n2x2 main effects on {metric}:")
        print(f"  change-slot (CER - diff): {slot_eff:+.3f}")
        print(f"  explanation (CER - diff): {expl_eff:+.3f}")
        print(f"  interaction:              {inter:+.3f}")

    # ---- paired Wilcoxon contrasts on judge overall ----
    if any(per_commit_overall[a] for a in ARMS):
        import scipy.stats as ss
        print("\npaired Wilcoxon (judge overall) vs A1 FIDEX-diff:")
        base = per_commit_overall["a1_fidex_diff"]
        for a in ["a2_fidex_cer", "a3_cer_ctx", "a4_cer_expl"]:
            common = [s for s in shas if s in base and s in per_commit_overall[a]]
            x = [per_commit_overall[a][s] for s in common]
            y = [base[s] for s in common]
            d = st.mean(xi - yi for xi, yi in zip(x, y)) if common else 0
            try:
                p = ss.wilcoxon(x, y).pvalue if len(common) > 5 and any(xi != yi for xi, yi in zip(x, y)) else float("nan")
            except Exception:
                p = float("nan")
            print(f"  {LABEL[a]:<14} n={len(common)}  mean delta {d:+.3f}  p={p:.5f}")

    Path(args.out).write_text(json.dumps({"n": len(shas), "arms": summary}, indent=2))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
