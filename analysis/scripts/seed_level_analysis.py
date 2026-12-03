"""Seed-level (two-level bootstrap) re-analysis of the PRISM-DR experiments.

Resamples test images AND training runs, so the confidence intervals include run-to-run training variance,
which the image-only bootstrap in compute_statistics.py leaves out.

usage:
  python analysis/scripts/seed_level_analysis.py --exp1 results/experiment1 --exp2 results/experiment2 \
      --exp3 results/experiment3 --out analysis/data/seed_level.json

Method
  * per run: predicted grade = expected grade cut at the run's frozen APTOS-validation thresholds
  * runs whose predictions are bit-identical in both experiments are counted once (the CNNs are deterministic)
  * B = 3,000 resamples; each resample draws test images with replacement (shared by every run and variant)
    and, independently for each variant, draws runs with replacement from that variant's pool
  * dQWK = mean QWK over drawn runs of A - mean QWK over drawn runs of B; 95% percentile interval;
    two-sided p = 2 * min(P(d <= 0), P(d >= 0)), floored at 1/B
  * family "pooled": the four variants trained in both experiments, 6 pairs x {Messidor-2, DDR}, Holm over 12
  * random streams: seed for image resamples, seed+1 and seed+2 for run draws in the two families
  * family "exp3": the planned test of P2b - E1L on the five new seeds of Experiment 3 (DDR primary;
    Messidor-2 and EyePACS secondary), Holm over 3; Experiment 3 runs also join the pooled family
  * family "single": 12 comparisons only one experiment can test (that experiment's 3 runs per variant), Holm over 12
"""
import argparse, glob, itertools, json, os
import numpy as np

K = 5
WQ = (np.subtract.outer(np.arange(K), np.arange(K)) ** 2) / (K - 1) ** 2
B = 3000
POOLED = [("P3", "E1"), ("P3", "E1L"), ("P2b", "E1L"), ("P3", "P2b"), ("E1L", "E1"), ("P2b", "E1")]
SINGLE = [("P1", "P3", "messidor2", "exp1"), ("P1", "P3", "ddr", "exp1"), ("P10", "P1", "messidor2", "exp1"),
          ("P10", "P1", "ddr", "exp1"), ("P10", "E1", "messidor2", "exp1"), ("E1Lraw", "E1L", "messidor2", "exp2"),
          ("E1Lraw", "E1L", "ddr", "exp2"), ("P3", "E1Lraw", "ddr", "exp2"), ("P2b", "E1Lraw", "ddr", "exp2"),
          ("P2b", "E1L", "eyepacs", "exp2"), ("P3", "E1L", "eyepacs", "exp2"), ("P3", "P2b", "eyepacs", "exp2")]


def qwk_counts(C):
    C = C.reshape(*C.shape[:-1], K, K).astype(float)
    n = C.sum((-2, -1), keepdims=True)
    E = C.sum(-1, keepdims=True) * C.sum(-2, keepdims=True) / n
    return 1 - (WQ * C).sum((-2, -1)) / np.maximum((WQ * E).sum((-2, -1)), 1e-12)


def load(dirs):
    runs = {}
    for exp, d in dirs.items():
        for f in sorted(glob.glob(os.path.join(d, "*_preds.npz"))):
            v, s = os.path.basename(f)[:-10].rsplit("_s", 1)
            runs[(exp, v.split("_")[0], int(s))] = dict(np.load(f, allow_pickle=True))
    return runs


def labels_preds(z, st):
    o = np.argsort(z[st + "_stem"])
    y = z[st + "_y"][o].astype(int)
    cum = np.nan_to_num(z[st + "_cum"][o].astype(float))
    return y, np.digitize(cum.sum(1), np.sort(z["thr"]))


def holm(ps):
    ps = np.asarray(ps); order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j]); adj[j] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp1", required=True); ap.add_argument("--exp2", required=True); ap.add_argument("--exp3")
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    runs = load({"exp1": a.exp1, "exp2": a.exp2, **({"exp3": a.exp3} if a.exp3 else {})})
    rng = np.random.default_rng(a.seed)          # image resamples
    rng_pooled = np.random.default_rng(a.seed + 1)  # run draws, pooled family
    rng_single = np.random.default_rng(a.seed + 2)  # run draws, single-experiment family

    # distinct-run pool: drop an Experiment 2 run identical to its Experiment 1 counterpart
    pool = {}
    for (exp, v, s), z in runs.items():
        if exp == "exp2" and ("exp1", v, s) in runs:
            o = runs[("exp1", v, s)]
            if all(np.array_equal(z[st + "_cum"][np.argsort(z[st + "_stem"])], o[st + "_cum"][np.argsort(o[st + "_stem"])])
                   for st in ("messidor2", "ddr")):
                continue
        pool.setdefault(v, []).append((exp, s))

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

    def compare(va, vb, st, members_a, members_b, rng):
        A = np.stack([qb[(e, va, s, st)] for e, s in members_a]); Bm = np.stack([qb[(e, vb, s, st)] for e, s in members_b])
        ia = rng.integers(0, len(members_a), (B, len(members_a))); ib = rng.integers(0, len(members_b), (B, len(members_b)))
        cols = np.arange(B)[:, None]
        d = A[ia, cols].mean(1) - Bm[ib, cols].mean(1)
        d_img = A.mean(0) - Bm.mean(0)
        est = np.mean([qp[(e, va, s, st)] for e, s in members_a]) - np.mean([qp[(e, vb, s, st)] for e, s in members_b])
        p = max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / B)
        return dict(a=va, b=vb, set=st, runs=f"{len(members_a)}/{len(members_b)}", delta=est,
                    ci_images=list(np.percentile(d_img, [2.5, 97.5])), ci_images_runs=list(np.percentile(d, [2.5, 97.5])), p=p)

    pooled = [dict(compare(x, y, st, pool[x], pool[y], rng_pooled), family="pooled") for x, y in POOLED for st in ("messidor2", "ddr")]
    single = []
    for x, y, st, exp in SINGLE:
        ma = [(exp, s) for (e, v, s) in runs if e == exp and v == x]; mb = [(exp, s) for (e, v, s) in runs if e == exp and v == y]
        single.append(dict(compare(x, y, st, ma, mb, rng_single), family=exp))
    exp3 = []
    if a.exp3:
        rng_exp3 = np.random.default_rng(a.seed + 3)
        new = {v: [(e, s) for (e, vv, s) in runs if e == "exp3" and vv == v] for v in ("P2b", "E1L")}
        exp3 = [dict(compare("P2b", "E1L", st, new["P2b"], new["E1L"], rng_exp3), family="exp3")
                for st in ("ddr", "messidor2", "eyepacs")]
    for fam in (pooled, single, exp3):
        for r, h in zip(fam, holm([r["p"] for r in fam])):
            r["p_holm"] = float(h)

    spread = {f"{v}/{st}": dict(runs=len(pool[v]), run_sd=float(np.std([qp[(e, v, s, st)] for e, s in pool[v]], ddof=1)),
                                image_sd=float(np.mean([qb[(e, v, s, st)].std() for e, s in pool[v]])))
              for v in ("E1", "E1L", "P3", "P2b") for st in ("messidor2", "ddr")}
    from scipy import stats
    for st in ("messidor2", "ddr", "eyepacs"):   # Brown-Forsythe test: is P2b's run-to-run spread different from E1L's?
        qa = [qp[(e, "P2b", s, st)] for e, s in pool["P2b"] if (e, "P2b", s, st) in qp]
        qb_ = [qp[(e, "E1L", s, st)] for e, s in pool["E1L"] if (e, "E1L", s, st) in qp]
        spread[f"P2b_vs_E1L/{st}"] = dict(sd_P2b=float(np.std(qa, ddof=1)), sd_E1L=float(np.std(qb_, ddof=1)),
                                         brown_forsythe_p=float(stats.levene(qa, qb_, center="median").pvalue))
    json.dump(dict(pooled=pooled, single=single, exp3=exp3, spread=spread), open(a.out, "w"), indent=1, default=float)
    for r in pooled + single + exp3:
        print(f"{r['a']:>7} - {r['b']:<7} {r['set']:<10} {r['family']:<7} {r['runs']:>4}  {r['delta']:+.3f}  "
              f"[{r['ci_images_runs'][0]:+.3f}, {r['ci_images_runs'][1]:+.3f}]  p={r['p']:.4f}  holm={r['p_holm']:.3f}")


if __name__ == "__main__":
    main()
