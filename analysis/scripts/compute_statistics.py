"""Paired-bootstrap statistics with Holm correction for the PRISM-DR study.

Reads the per-image prediction files written by drnovel.engine (<variant>_s<seed>_preds.npz) from one
session's runs/ folder and writes data/tests_<session>.json and data/metrics_<session>.json.

usage:
  python analysis/scripts/compute_statistics.py --runs results/experiment2 --session s4 --sets messidor2 ddr eyepacs --out analysis/data
  python analysis/scripts/compute_statistics.py --runs results/experiment1 --session s3 --sets messidor2 ddr --out analysis/data

Method
  * thresholds: the 4 cut-points stored in each run (fitted on APTOS validation only), frozen for every test set
  * QWK difference A - B: mean over the seeds both variants share; paired over test images
  * 95% CI: percentile bootstrap over test images (same resampled images for both variants and all seeds)
  * p: two-sided bootstrap p-value, floored at 1/B; Holm correction across all comparisons of the session
"""
import argparse, glob, json, os
import numpy as np
from sklearn.metrics import roc_auc_score

K = 5
WQ = (np.subtract.outer(np.arange(K), np.arange(K)) ** 2) / (K - 1) ** 2

PAIRS = {
    "s4": [("P3", "E1L"), ("P2b", "E1L"), ("P3", "E1Lraw"), ("P2b", "E1Lraw"), ("E1Lraw", "E1L"), ("E1L", "E1"),
           ("P3", "E1"), ("P3", "P2b")],
    "s3": [("P1", "P3"), ("P1", "P10"), ("P3", "P10"), ("P3", "E1"), ("P1", "E1"), ("P10", "E1"), ("P3", "E1L"),
           ("P3", "P2b"), ("E1L", "E1"), ("P2b", "E1"), ("P2b", "E1L")],
}


def qwk_conf(C):
    C = C.reshape(*C.shape[:-1], K, K).astype(float)
    n = C.sum((-2, -1), keepdims=True)
    E = C.sum(-1, keepdims=True) * C.sum(-2, keepdims=True) / n
    return 1 - (WQ * C).sum((-2, -1)) / np.maximum((WQ * E).sum((-2, -1)), 1e-12)


def qwk(y, p):
    return float(qwk_conf(np.bincount(y * K + p, minlength=K * K)))


def pred(cum, thr):
    return np.digitize(cum.sum(1), np.sort(thr))


def short(v):
    return v.split("_")[0]


def load(runs):
    R = {}
    for f in glob.glob(os.path.join(runs, "*_preds.npz")):
        v, s = os.path.basename(f)[:-10].rsplit("_s", 1)
        R.setdefault(short(v), {})[int(s)] = dict(np.load(f, allow_pickle=True))
    return R


def boot(R, a, b, st, rng, B):
    seeds = sorted(set(R[a]) & set(R[b]))
    y = R[a][seeds[0]][st + "_y"].astype(int); n = len(y)
    bn = lambda arr: np.array([os.path.basename(str(x)) for x in arr])
    for s in seeds:
        assert (bn(R[a][s][st + "_stem"]) == bn(R[b][s][st + "_stem"])).all(), "test images differ"
    idx = rng.integers(0, n, (B, n)); off = np.arange(B)[:, None] * K * K
    d0, ds = [], np.zeros(B)
    for s in seeds:
        pa, pb = pred(R[a][s][st + "_cum"], R[a][s]["thr"]), pred(R[b][s][st + "_cum"], R[b][s]["thr"])
        d0.append(qwk(y, pa) - qwk(y, pb))
        Ca = np.bincount((y[idx] * K + pa[idx] + off).ravel(), minlength=B * K * K).reshape(B, K * K)
        Cb = np.bincount((y[idx] * K + pb[idx] + off).ravel(), minlength=B * K * K).reshape(B, K * K)
        ds += (qwk_conf(Ca) - qwk_conf(Cb)) / len(seeds)
    p = min(1.0, 2 * min((ds <= 0).mean(), (ds >= 0).mean()))
    return [a, b, st, round(float(np.mean(d0)), 4), round(float(np.percentile(ds, 2.5)), 4),
            round(float(np.percentile(ds, 97.5)), 4), round(max(p, 1 / B), 4)]


def holm(rows):
    order = np.argsort([r[6] for r in rows]); m = len(rows); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * rows[i][6])); rows[i].append(round(run, 4))
    return rows


def metrics(R, sets):
    out = {}
    for v in sorted(R):
        out[v] = {}
        for st in ["val"] + sets:
            vals = []
            for s in sorted(R[v]):
                z = R[v][s]; y = z[st + "_y"].astype(int); cum = z[st + "_cum"]; p = pred(cum, z["thr"])
                ref = (y >= 2).astype(int); rp = (p >= 2).astype(int)
                vals.append([qwk(y, p), (p == y).mean(), roc_auc_score(ref, cum[:, 1]), roc_auc_score((y >= 1).astype(int), cum[:, 0]),
                             (rp[ref == 1] == 1).mean(), (rp[ref == 0] == 0).mean()])
            a = np.array(vals)
            out[v][st] = {k: [round(float(a[:, i].mean()), 3), round(float(a[:, i].std(ddof=1)), 3)]
                          for i, k in enumerate(["qwk", "acc", "auc_ref", "auc_any", "sens_ref", "spec_ref"])}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--session", required=True, choices=list(PAIRS))
    ap.add_argument("--sets", nargs="+", required=True); ap.add_argument("--B", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=2026); ap.add_argument("--out", default="data")
    a = ap.parse_args()
    R = load(a.runs); rng = np.random.default_rng(a.seed)
    rows = holm([boot(R, x, y, st, rng, a.B) for x, y in PAIRS[a.session] for st in a.sets])
    os.makedirs(a.out, exist_ok=True)
    json.dump(rows, open(os.path.join(a.out, f"tests_{a.session}.json"), "w"), indent=1)
    json.dump(metrics(R, a.sets), open(os.path.join(a.out, f"metrics_{a.session}.json"), "w"), indent=1)
    for r in rows:
        print(f"{r[0]:>7} - {r[1]:<7} {r[2]:<10} dQWK {r[3]:+.4f} [{r[4]:+.4f}, {r[5]:+.4f}]  p={r[6]:.4f}  p_holm={r[7]:.4f}")
