"""Results analysis for the PRISM-DR experiments: tables, paired bootstrap, decision rule,
abstention / PC-TTA / lesion-faithfulness summaries, figures and RESULTS.md."""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .engine import apply_thr, cum_to_probs

KEY_METRICS = ["qwk", "auc_referable", "acc", "ece", "rule_only_qwk", "qwk_oracle_thr",
               "sel_conf_aurc", "sel_resid_aurc", "sel_comb_aurc", "pctta_qwk",
               "pctta_resid_before", "pctta_resid_after"]
LESION_METRICS = ["les_MA_spearman", "les_HE_spearman", "les_EX_spearman", "les_SE_spearman",
                  "les_MA_mae", "les_HE_mae", "les_EX_mae", "disc_center_err", "disc_radius_err"]


def _md(df: pd.DataFrame, index=True) -> str:
    try:
        return df.to_markdown(index=index)
    except ImportError:  # 'tabulate' missing
        return "```\n" + df.to_string(index=index) + "\n```"


def load_results(runs: str) -> pd.DataFrame:
    rows = []
    for js in sorted(glob.glob(os.path.join(runs, "*_s*.json"))):
        r = json.load(open(js))["result"]
        rows.append(r)
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame, sets=("val", "messidor2", "ddr")) -> pd.DataFrame:
    """mean ± std over seeds for every variant and key metric."""
    cols = [f"{s}_{m}" for s in sets for m in KEY_METRICS if f"{s}_{m}" in df.columns]
    cols += [c for c in LESION_METRICS + ["final_res_alpha"] if c in df.columns]
    g = df.groupby("variant")[cols]
    mean, std, n = g.mean(), g.std(), g.size()
    out = mean.round(3).astype(str) + " ± " + std.fillna(0).round(3).astype(str)
    out.insert(0, "seeds", n)
    return out


def _load_preds(runs, variant):
    out = {}
    for f in sorted(glob.glob(os.path.join(runs, f"{variant}_s*_preds.npz"))):
        seed = int(f.split("_s")[-1].split("_")[0])
        out[seed] = dict(np.load(f, allow_pickle=True))
    return out


def paired_bootstrap(runs, a, b, set_name="messidor2", n_boot=2000, seed=0):
    """Difference in seed-averaged QWK, variant a minus variant b, on the same images.
    Resamples images (identical indices for both variants and every seed).  Returns
    (delta, ci_low, ci_high, p_one_sided[a <= b], n_seeds_used)."""
    pa, pb = _load_preds(runs, a), _load_preds(runs, b)
    seeds = sorted(set(pa) & set(pb))
    if not seeds or f"{set_name}_cum" not in pa[seeds[0]]:
        return None
    y = pa[seeds[0]][f"{set_name}_y"]
    for s in seeds:  # same images in the same order
        assert np.array_equal(pa[s][f"{set_name}_stem"], pb[s][f"{set_name}_stem"]), "test sets differ"
    pred = lambda P, s: apply_thr(P[s][f"{set_name}_cum"].sum(1), P[s]["thr"])
    A = np.stack([pred(pa, s) for s in seeds]); B = np.stack([pred(pb, s) for s in seeds])
    q = lambda Pr, idx: np.mean([cohen_kappa_score(y[idx], p[idx], weights="quadratic") for p in Pr])
    full = np.arange(len(y))
    delta = q(A, full) - q(B, full)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        d.append(q(A, idx) - q(B, idx))
    d = np.array(d)
    return dict(a=a, b=b, set=set_name, delta_qwk=delta, ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5),
                p_a_not_better=float((d <= 0).mean()), n_seeds=len(seeds), n_images=len(y))


def decision(runs, set_name="messidor2"):
    """The pre-registered decision rule of the deciding experiment."""
    rows = [r for r in (paired_bootstrap(runs, "P1_prism_full", b, set_name)
                        for b in ["P3_prism_norender", "E1_ben_coral", "P10_prism_nomask"]) if r]
    tab = pd.DataFrame(rows)
    verdict = "INCOMPLETE: P1 and P3 results are both needed"
    p3 = tab[tab.b == "P3_prism_norender"] if len(tab) else tab
    if len(p3):
        r = p3.iloc[0]
        if r.ci_low > 0:
            verdict = (f"SUPPORTED on {set_name}: P1 beats P3 (ΔQWK {r.delta_qwk:+.3f}, 95% CI "
                       f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]) -> the physics decoder contributes; proceed to GDRBench.")
        elif r.delta_qwk > 0:
            verdict = (f"NOT ESTABLISHED on {set_name}: P1 > P3 by {r.delta_qwk:+.3f} but the 95% CI "
                       f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}] includes 0 -> more seeds / data before any claim.")
        else:
            verdict = (f"NOT SUPPORTED on {set_name}: P1 does not beat P3 (ΔQWK {r.delta_qwk:+.3f}, CI "
                       f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]) -> the physics decoder is not the source of any gain; "
                       f"pivot the thesis to PC-TTA (C3) and physics-residual abstention (C5).")
    return tab, verdict


def risk_coverage(runs, variant, set_name="messidor2", score="ood", seed=None):
    P = _load_preds(runs, variant)
    if not P:
        return None
    s = seed if seed is not None else sorted(P)[0]
    p = P[s]
    if f"{set_name}_cum" not in p:
        return None
    y = p[f"{set_name}_y"]; cum = p[f"{set_name}_cum"]
    pred = apply_thr(cum.sum(1), p["thr"])
    err = (pred != y).astype(float)
    sc = p[f"{set_name}_ood"] if score == "ood" else 1 - cum_to_probs(cum).max(1)
    if not np.isfinite(sc).all():
        return None
    order = np.argsort(sc, kind="stable")
    cov = np.arange(1, len(y) + 1) / len(y)
    return cov, np.cumsum(err[order]) / np.arange(1, len(y) + 1)


def figures(runs, out_dir, set_name="messidor2"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    df = load_results(runs)
    paths = []
    col = f"{set_name}_qwk"
    if col in df.columns:
        g = df.groupby("variant")[col]
        m, s = g.mean().sort_values(), g.std().fillna(0)
        fig, ax = plt.subplots(figsize=(8, 0.45 * len(m) + 1.5))
        ax.barh(m.index, m.values, xerr=s[m.index].values, color=["#2b6cb0" if v.startswith("P1") else "#a0aec0" for v in m.index])
        ax.set_xlabel(f"{set_name} QWK (frozen source thresholds), mean ± std over seeds")
        ax.set_title("Unseen-domain grading")
        fig.tight_layout(); p = os.path.join(out_dir, f"qwk_{set_name}.png"); fig.savefig(p, dpi=110); plt.close(fig); paths.append(p)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for v, sc, lab, st in [("P1_prism_full", "ood", "P1 physics residual", "-"), ("P1_prism_full", "conf", "P1 confidence", "--"),
                           ("E1_ben_coral", "conf", "E1 confidence", ":")]:
        rc = risk_coverage(runs, v, set_name, sc)
        if rc is not None:
            ax.plot(rc[0], rc[1], st, label=lab)
    ax.set_xlabel("coverage (fraction of images graded)"); ax.set_ylabel("error rate among graded")
    ax.set_title(f"Risk–coverage on {set_name}"); ax.legend()
    fig.tight_layout(); p = os.path.join(out_dir, f"risk_coverage_{set_name}.png"); fig.savefig(p, dpi=110); plt.close(fig); paths.append(p)
    return paths


def write_report(runs, out_path, sets=("messidor2", "ddr")):
    df = load_results(runs)
    lines = ["# PRISM-DR results", "",
             f"Generated from `{runs}` ({len(df)} finished jobs: "
             + ", ".join(f"{v} x{n}" for v, n in df.variant.value_counts().sort_index().items()) + ").", "",
             "Thresholds are fitted on the APTOS validation split and frozen for every external set. "
             "Mean ± std over seeds.", ""]
    if len(df):
        lines += ["## Summary", "", _md(summary(df, ("val",) + tuple(sets))), ""]
    for s in sets:
        tab, verdict = decision(runs, s)
        if len(tab):
            lines += [f"## Deciding experiment on {s} (paired bootstrap over images, seed-averaged QWK)", "",
                      _md(tab.round(4), index=False), "", f"**Decision rule:** {verdict}", ""]
    lines += ["## How to read this", "",
              "- `rule_only_qwk` close to `qwk` and a small `final_res_alpha` mean the rule path, not the residual, decides.",
              "- `sel_resid_aurc` < `sel_conf_aurc` means physics-residual abstention beats confidence-based abstention.",
              "- `pctta_resid_after` < `pctta_resid_before` shows PC-TTA changed the acquisition explanation; compare `pctta_qwk` with `qwk` for its effect on grading.",
              "- Lesion metrics (`les_*`, `disc_*`) are on held-out IDRiD masks and are only meaningful for variants trained with masks (not P10).", ""]
    open(out_path, "w").write("\n".join(lines))
    return out_path