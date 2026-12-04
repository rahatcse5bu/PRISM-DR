"""Sensitivity check: two-level bootstrap with training runs resampled as matched seed pairs.

The main seed-level analysis (seed_level_analysis.py) draws runs independently within each variant. In Experiment 3
and in the single-experiment comparisons both variants were trained with the same seeds, so runs can instead be drawn
as seed pairs (the same seed indices for A and B in each resample). This script repeats those comparisons that way.
Test images are resampled exactly as in the main analysis (same seed, shared by all runs).

usage:
  python analysis/scripts/paired_seed_sensitivity.py --exp1 results/experiment1 --exp2 results/experiment2 \
      --exp3 results/experiment3 --out analysis/data/paired_seed_sensitivity.json
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seed_level_analysis import B, K, SINGLE, load, labels_preds, qwk_counts, holm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp1", required=True); ap.add_argument("--exp2", required=True); ap.add_argument("--exp3", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    runs = load({"exp1": a.exp1, "exp2": a.exp2, "exp3": a.exp3})
    rng = np.random.default_rng(a.seed)            # identical image resamples to the main analysis
    rng_pair = np.random.default_rng(a.seed + 4)    # seed-pair draws
    qb, qp = {}, {}
    for st in ("messidor2", "ddr", "eyepacs"):
        have = [(k, z) for k, z in runs.items() if st + "_y" in z]
        n = len(have[0][1][st + "_y"])
        W = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(np.float32)
        for k, z in have:
            y, p = labels_preds(z, st)
            oh = np.zeros((n, K * K), np.float32); oh[np.arange(n), y * K + p] = 1
            qb[k + (st,)] = qwk_counts(W @ oh)
            qp[k + (st,)] = float(qwk_counts(np.bincount(y * K + p, minlength=K * K)))
        del W

    def paired(va, vb, st, exp):
        seeds = sorted(set(s for (e, v, s) in runs if e == exp and v == va) & set(s for (e, v, s) in runs if e == exp and v == vb))
        A = np.stack([qb[(exp, va, s, st)] for s in seeds]); Bm = np.stack([qb[(exp, vb, s, st)] for s in seeds])
        idx = rng_pair.integers(0, len(seeds), (B, len(seeds))); cols = np.arange(B)[:, None]
        d = A[idx, cols].mean(1) - Bm[idx, cols].mean(1)
        est = np.mean([qp[(exp, va, s, st)] - qp[(exp, vb, s, st)] for s in seeds])
        p = max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / B)
        return dict(a=va, b=vb, set=st, family=exp, seeds=seeds, delta=float(est),
                    ci_paired=[float(x) for x in np.percentile(d, [2.5, 97.5])], p=float(p))

    exp3 = [paired("P2b", "E1L", st, "exp3") for st in ("ddr", "messidor2", "eyepacs")]
    single = [paired(x, y, st, exp) for x, y, st, exp in SINGLE]
    for fam in (exp3, single):
        for r, h in zip(fam, holm([r["p"] for r in fam])):
            r["p_holm"] = float(h)
    json.dump(dict(exp3=exp3, single=single), open(a.out, "w"), indent=1)
    for r in exp3 + single:
        print(f"{r['a']:>7} - {r['b']:<7} {r['set']:<10} {r['family']:<5} n={len(r['seeds'])}  {r['delta']:+.3f}  "
              f"[{r['ci_paired'][0]:+.3f}, {r['ci_paired'][1]:+.3f}]  p={r['p']:.4f}  holm={r['p_holm']:.3f}")


if __name__ == "__main__":
    main()
