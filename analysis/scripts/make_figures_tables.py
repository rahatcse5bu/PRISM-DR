"""Build all paper figures and tables from data/metrics.json, data/tests.json (and data/compute.json if present).

usage: python analysis/scripts/make_figures_tables.py   (reads analysis/data, writes analysis/tables and analysis/figures)
"""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = lambda *p: os.path.join(ROOT, *p)
M = json.load(open(D("data", "metrics.json")))
T = json.load(open(D("data", "tests.json")))
COMP = json.load(open(D("data", "compute.json"))) if os.path.exists(D("data", "compute.json")) else {}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 300})
SETS = ["messidor2", "ddr", "eyepacs"]
SET_NAME = {"messidor2": "Messidor-2", "ddr": "DDR", "eyepacs": "EyePACS", "val": "APTOS val"}
NAME = {"E1": "E1  CNN (Ben Graham)", "E1L": "E1L  CNN + lesion head", "E1Lraw": "E1Lraw  CNN + lesion head, raw RGB",
        "P3": "P3  PRISM encoder, ICDR rule head", "P2b": "P2b  PRISM encoder, learned head",
        "P1": "P1  full PRISM (renderer)", "P10": "P10  PRISM, no lesion masks"}
COL = {"E1": "#7f7f7f", "E1L": "#1f77b4", "E1Lraw": "#17becf", "P3": "#d62728", "P2b": "#ff7f0e", "P1": "#9467bd", "P10": "#8c564b"}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(D("figures", f"{name}.{ext}"))
    plt.close(fig)


# ---------------------------------------------------------------- Fig 1: study design
def fig_design():
    fig, ax = plt.subplots(figsize=(8.6, 4.2)); ax.set_xlim(0, 130); ax.set_ylim(0, 52); ax.axis("off")
    def box(x, y, w, h, txt, fc, fs=6.3, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec="#444", lw=0.7))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")
    def arr(x0, y0, x1, y1, ls="-"):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=0.8, color="#333", ls=ls))
    box(1, 36, 16, 11, "Fundus\nphotograph", "#f2f2f2", fs=8, bold=True)
    box(21, 36, 22, 11, "CameraNet\n25 acquisition\nparameters, inverted\nanalytically", "#e8e0f3")
    box(47, 36, 24, 11, "Retina encoder\nEfficientNet-B3 + FPN\n\u2192 structured scene", "#fde3d3")
    box(75, 42, 24, 8, "Typed lesion maps\nMA HE EX SE VB IRMA NV", "#fde3d3")
    box(75, 31, 24, 8, "Vessels, optic disc,\nfovea, background", "#fde3d3")
    box(103, 42, 26, 8, "ICDR / 4-2-1 rule head (P3)\nor learned head (P2b)", "#fff2cc")
    box(103, 31, 26, 8, "Ordinal grade\nP(grade \u2265 j)", "#d9ead3")
    box(45, 16, 28, 11, "Beer\u2013Lambert renderer\n+ camera forward model\n(reconstruction loss; P1 only)", "#e8e0f3")
    arr(17, 41.5, 21, 41.5); arr(43, 41.5, 47, 41.5); arr(71, 44, 75, 46); arr(71, 39, 75, 35)
    arr(99, 46, 103, 46); arr(116, 42, 116, 39); arr(87, 31, 66, 27, ls="--"); arr(47, 22, 32, 36, ls="--")
    ax.text(1, 26, "Controls", fontsize=8, weight="bold")
    box(1, 13, 36, 10, "E1: EfficientNet-B3 CNN + ordinal head\n(Ben Graham input)", "#dbe7f5")
    box(1, 1, 36, 10, "E1L / E1Lraw: E1 + auxiliary lesion head\ntrained on the same lesion masks", "#dbe7f5")
    box(77, 1, 52, 23, "Protocol\ntrain: APTOS-2019 (near-duplicate-aware split)\nthresholds fitted on APTOS validation, then frozen\n"
        "unseen test: Messidor-2, DDR, EyePACS-2015\nlesion masks: IDRiD (54 train / 27 held-out)\n"
        "3 seeds, paired image bootstrap, Holm correction", "#f2f2f2", fs=6.8)
    save(fig, "fig1_study_design")


# ---------------------------------------------------------------- Fig 2: forest plot (session 4)
def fig_forest():
    rows = T["T4"]
    pairs = []
    for a, b, *_ in rows:
        if (a, b) not in pairs:
            pairs.append((a, b))
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.6), sharey=True)
    for k, st in enumerate(SETS):
        ax = axs[k]
        for i, (a, b) in enumerate(pairs):
            r = [x for x in rows if x[0] == a and x[1] == b and x[2] == st][0]
            d, lo, hi, p, ph = r[3:8]
            y = len(pairs) - 1 - i
            sig = ph < 0.05
            ax.plot([lo, hi], [y, y], color="#333", lw=1)
            ax.plot(d, y, "o", ms=5, mfc="#333" if sig else "white", mec="#333")
        ax.axvline(0, color="#999", lw=0.8, ls="--")
        ax.set_title(SET_NAME[st], fontsize=9); ax.set_xlabel("ΔQWK (95% CI)")
        ax.set_xlim(-0.06, 0.1)
    axs[0].set_yticks(range(len(pairs))); axs[0].set_yticklabels([f"{a} − {b}" for a, b in pairs][::-1])
    plt.tight_layout(); save(fig, "fig2_forest_session4")


# ---------------------------------------------------------------- Fig 3: replication (session 3 vs 4)
def fig_replication():
    shared = [("P3", "E1"), ("P3", "E1L"), ("P2b", "E1L"), ("P3", "P2b"), ("E1L", "E1")]
    def get(tab, a, b, st):
        r = [x for x in T[tab] if x[0] == a and x[1] == b and x[2] == st]
        return r[0] if r else None
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for k, st in enumerate(["messidor2", "ddr"]):
        ax = axs[k]
        for i, (a, b) in enumerate(shared):
            y = len(shared) - 1 - i
            for off, tab, c in ((0.15, "T3", "#1f77b4"), (-0.15, "T4", "#d62728")):
                r = get(tab, a, b, st)
                if r is None:
                    continue
                ax.plot([r[4], r[5]], [y + off] * 2, color=c, lw=1)
                ax.plot(r[3], y + off, "o", ms=4.5, color=c, mfc=c if r[7] < 0.05 else "white")
        ax.axvline(0, color="#999", lw=0.8, ls="--"); ax.set_title(SET_NAME[st], fontsize=9); ax.set_xlabel("ΔQWK (95% CI)")
    axs[0].set_yticks(range(len(shared))); axs[0].set_yticklabels([f"{a} − {b}" for a, b in shared][::-1])
    axs[1].plot([], [], "o-", color="#1f77b4", label="Experiment 1"); axs[1].plot([], [], "o-", color="#d62728", label="Experiment 2 (re-run)")
    fig.legend(fontsize=7, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
    plt.tight_layout(); save(fig, "fig3_replication")


# ---------------------------------------------------------------- Fig 4: risk-coverage
def fig_rc():
    covs = M["covs"]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=False)
    for k, st in enumerate(SETS):
        ax = axs[k]
        for v in ["E1", "E1L", "E1Lraw", "P3", "P2b"]:
            ax.plot(covs, M["RC"][st][v], color=COL[v], lw=1.2, label=v)
        if "P1_physresid_s3" in M["RC"][st]:
            ax.plot(covs, M["RC"][st]["P1_conf_s3"], color=COL["P1"], lw=1, ls="-", label="P1 confidence")
            ax.plot(covs, M["RC"][st]["P1_physresid_s3"], color=COL["P1"], lw=1, ls="--", label="P1 physics residual")
        ax.set_title(SET_NAME[st], fontsize=9); ax.set_xlabel("coverage"); ax.invert_xaxis()
    axs[0].set_ylabel("error rate on retained images")
    axs[0].legend(fontsize=6, frameon=False)
    plt.tight_layout(); save(fig, "fig4_risk_coverage")


# ---------------------------------------------------------------- tables
def fmt(ms, nd=3):
    return f"{ms[0]:.{nd}f} ± {ms[1]:.{nd}f}"


def write(name, header, rows, caption):
    with open(D("tables", f"{name}.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    esc = lambda s: str(s).replace("±", r"$\pm$").replace("−", "$-$").replace("_", r"\_").replace("%", r"\%")
    with open(D("tables", f"{name}.tex"), "w") as f:
        f.write("\\begin{table}[t]\n\\centering\\small\n\\caption{" + caption + "}\n\\begin{tabular}{" + "l" * len(header) + "}\n\\toprule\n")
        f.write(" & ".join(esc(h) for h in header) + " \\\\\n\\midrule\n")
        for r in rows:
            f.write(" & ".join(esc(c) for c in r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def tables():
    dist = M["dist"]
    write("table1_datasets", ["Set", "Role", "Images", "Grade 0", "1", "2", "3", "4"], [
        ["APTOS-2019 train", "training", 2931, "", "", "", "", ""],
        ["APTOS-2019 val", "model selection, thresholds", sum(dist["val"]), *dist["val"]],
        ["IDRiD segmentation", "lesion masks (54 train / 27 held-out)", 81, "", "", "", "", ""],
        ["Messidor-2", "unseen test", sum(dist["messidor2"]), *dist["messidor2"]],
        ["DDR (stratified sample)", "unseen test", sum(dist["ddr"]), *dist["ddr"]],
        ["EyePACS-2015 (stratified sample)", "unseen test", sum(dist["eyepacs"]), *dist["eyepacs"]],
    ], "Datasets. APTOS-2019 (3,662 images) was split with near-duplicate grouping (139 images merged into groups).")
    th = M["train_hours"]
    comp = lambda v, k: COMP.get({"E1": "E1_ben_coral", "E1L": "E1L_ben_coral_lesaux", "E1Lraw": "E1L_ben_coral_lesaux",
                                  "P3": "P3_prism_norender", "P2b": "P2b_prism_cbm_norender", "P1": "P1_prism_full",
                                  "P10": "P1_prism_full"}[v], {}).get(k, "n/a")
    design = {"E1": ("Ben Graham", "no", "no", "—"), "E1L": ("Ben Graham", "no", "yes", "aux. head"),
              "E1Lraw": ("raw RGB", "no", "yes", "aux. head"), "P3": ("raw RGB", "no", "yes", "ICDR rule"),
              "P2b": ("raw RGB", "no", "yes", "learned"), "P1": ("raw RGB", "yes", "yes", "ICDR rule"),
              "P10": ("raw RGB", "yes", "no", "ICDR rule")}
    write("table2_variants", ["Variant", "Input", "Renderer", "Lesion masks", "Grade head / lesion use", "Params (M)",
                              "Inference (ms/img)", "Train time (h/run)"],
          [[v, *design[v], comp(v, "params_M"), comp(v, "infer_ms_per_image"), f"{np.mean(th[v]):.2f}"] for v in
           ["E1", "E1L", "E1Lraw", "P3", "P2b", "P1", "P10"]],
          "Compared variants. Training time per run on one T4 (12 epochs, 512 px, includes final evaluation; two runs shared the machine).")
    rows = []
    for v in ["E1", "E1L", "E1Lraw", "P3", "P2b"]:
        r = [NAME[v].split("  ")[0], fmt(M["M4"][v]["val"]["qwk"])]
        for st in SETS:
            m = M["M4"][v][st]
            r += [fmt(m["qwk"]), f"{m['auc_ref'][0]:.3f}", f"{m['sens_ref'][0]:.2f}/{m['spec_ref'][0]:.2f}", f"{m['ece'][0]:.3f}"]
        rows.append(r)
    hdr = ["Variant", "APTOS val QWK"]
    for st in SETS:
        n = SET_NAME[st]; hdr += [f"{n} QWK", f"{n} AUC-ref", f"{n} Sens/Spec-ref", f"{n} ECE"]
    write("table3_main_results_session4", hdr, rows,
          "Session 4 results (mean ± s.d. over 3 seeds). Thresholds fitted on APTOS validation and frozen. "
          "AUC-ref / Sens/Spec-ref: referable DR (grade ≥ 2).")
    def tests(tab):
        return [[f"{a} − {b}", SET_NAME[st], f"{d:+.3f}", f"[{lo:+.3f}, {hi:+.3f}]", f"{p:.4f}", f"{ph:.4f}",
                 "yes" if ph < 0.05 else "no"] for a, b, st, d, lo, hi, p, ph in T[tab]]
    hdr = ["Comparison", "Test set", "ΔQWK", "95% CI", "p", "p (Holm)", "Significant"]
    write("table4_comparisons_session4", hdr, tests("T4"),
          "Paired comparisons, session 4 (3 seeds, 3,000 bootstrap resamples of test images; Holm correction over 24 tests).")
    write("tableS1_comparisons_session3", hdr, tests("T3"),
          "Paired comparisons, sessions 1-3 (3 seeds; Holm correction over 22 tests).")
    rows = []
    for v in ["E1", "E1L", "P1", "P3", "P2b", "P10"]:
        r = [NAME[v].split("  ")[0], fmt(M["M3"][v]["val"]["qwk"])]
        for st in ["messidor2", "ddr"]:
            m = M["M3"][v][st]; r += [fmt(m["qwk"]), f"{m['auc_ref'][0]:.3f}", f"{m['ece'][0]:.3f}"]
        rows.append(r)
    write("tableS2_results_session3", ["Variant", "APTOS val QWK", "Messidor-2 QWK", "Messidor-2 AUC-ref", "Messidor-2 ECE",
                                       "DDR QWK", "DDR AUC-ref", "DDR ECE"], rows,
          "Sessions 1-3 results (mean ± s.d. over 3 seeds).")


if __name__ == "__main__":
    os.makedirs(D("figures"), exist_ok=True); os.makedirs(D("tables"), exist_ok=True)
    fig_design(); fig_forest(); fig_replication(); fig_rc(); tables()
    print("figures:", sorted(os.listdir(D("figures")))); print("tables:", sorted(os.listdir(D("tables"))))
