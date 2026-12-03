"""Write Table S5 (all seed-level comparisons) from seed_level.json.

Usage: python analysis/scripts/seed_level_table.py analysis/data/seed_level.json analysis/tables/tableS5_seed_level.csv
"""
import csv, json, sys

SETS = {"messidor2": "Messidor-2", "ddr": "DDR", "eyepacs": "EyePACS"}
FAM = {"pooled": "pooled", "exp1": "Exp. 1", "exp2": "Exp. 2", "exp3": "Exp. 3"}

def f(x):
    return f"{x:.3f}".replace("-", "-")

def main(src, dst):
    d = json.load(open(src))
    rows = d["pooled"] + d["single"] + d["exp3"]
    with open(dst, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Comparison", "Test set", "Family", "Runs (A/B)", "dQWK",
                    "95% CI images", "95% CI images + runs", "p", "p (Holm)"])
        for r in rows:
            w.writerow([f"{r['a']} - {r['b']}", SETS.get(r["set"], r["set"]),
                        FAM.get(r["family"], r["family"]), r["runs"], f"{r['delta']:+.3f}",
                        f"{r['ci_images'][0]:.3f} to {r['ci_images'][1]:.3f}",
                        f"{r['ci_images_runs'][0]:.3f} to {r['ci_images_runs'][1]:.3f}",
                        f"{r['p']:.4f}", f"{r['p_holm']:.3f}"])
        w.writerow([])
        w.writerow(["Run-level spread", "runs", "SD of run QWK", "SD from image resampling"])
        for k, v in d["spread"].items():
            if "run_sd" in v:
                w.writerow([k, v["runs"], f"{v['run_sd']:.4f}", f"{v['image_sd']:.4f}"])
        for k, v in d["spread"].items():
            if "brown_forsythe_p" in v:
                w.writerow([f"Brown-Forsythe {k}", "", f"SD P2b {v['sd_P2b']:.4f}; SD E1L {v['sd_E1L']:.4f}", f"p = {v['brown_forsythe_p']:.4f}"])

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
