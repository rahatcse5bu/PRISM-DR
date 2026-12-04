# PRISM-DR

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24789739.svg)](https://doi.org/10.5281/zenodo.24789739)

Code, notebooks, per-image predictions and analysis scripts for the paper

> Md. Rahat, Rahat Hossain Faisal, Khondoker Razinul Karim, Md Mahbub E Noor.
> *PRISM-DR* (manuscript submitted to Computers in Biology and Medicine).
> Department of Computer Science and Engineering, University of Barishal.

Every number in the paper's tables can be recomputed from the files in this repository without retraining.

## Layout

| Path | Contents |
|---|---|
| `drnovel/` | Model, data and training code (extracted from the notebooks' `%%writefile` cells) |
| `notebooks/prism-dr-s2 … s5.ipynb` | The Kaggle notebooks that trained every run (outputs cleared), with their kernel metadata |
| `results/experiment1/` | Experiment 1 (notebook s3): 18 runs, Messidor-2 and DDR |
| `results/experiment2/` | Experiment 2 (notebook s4): 15 runs, Messidor-2, DDR and EyePACS |
| `results/experiment3/` | Experiment 3 (notebook s5): P2b and E1L, seeds 3–7, 10 runs |
| `analysis/scripts/` | Statistics and table/figure scripts |
| `analysis/data/` | JSON outputs of the scripts |
| `analysis/tables/` | CSV versions of every table in the paper and supplement |

Each run folder holds `<variant>_s<seed>_preds.npz` (per-image expected grade, predicted grade, label and the run's frozen
APTOS-validation thresholds), a per-run `*.json` with its metrics, `RESULTS.md` and `summary.csv`.

## Variants

P1 (full PRISM), P3 (PRISM without rendering), P2b (PRISM concept bottleneck without rendering), P10, E1 (Ben-Graham
preprocessing + CORAL ordinal head), E1L (E1 + lesion auxiliary loss), E1Lraw (E1L without Ben-Graham preprocessing).
See Table 2 of the paper.

## Reproducing the tables

```bash
pip install -r requirements.txt

# Tables 3, 4, S1, S2: paired image bootstrap with Holm correction (B = 3000, seed 2026)
python analysis/scripts/compute_statistics.py --runs results/experiment1 --session s3 --sets messidor2 ddr --out analysis/data
python analysis/scripts/compute_statistics.py --runs results/experiment2 --session s4 --sets messidor2 ddr eyepacs --out analysis/data

# Table 6 and Table S5: two-level (images + training runs) bootstrap, Holm within each family, Brown–Forsythe test
python analysis/scripts/seed_level_analysis.py --exp1 results/experiment1 --exp2 results/experiment2 \
    --exp3 results/experiment3 --out analysis/data/seed_level.json
python analysis/scripts/seed_level_table.py analysis/data/seed_level.json analysis/tables/tableS5_seed_level.csv

# Table S6: sensitivity check with training runs resampled as matched seed pairs
python analysis/scripts/paired_seed_sensitivity.py --exp1 results/experiment1 --exp2 results/experiment2 \
    --exp3 results/experiment3 --out analysis/data/paired_seed_sensitivity.json

# Tables 1–5, S1, S2 (CSV) and the figures
python analysis/scripts/make_figures_tables.py
```

`compute_statistics.py` writes `tests_<session>.json` and `metrics_<session>.json`. `analysis/data/tests.json` and
`metrics.json` are those outputs assembled under the keys `T3`/`T4` and `M3`/`M4`, together with the per-run training times
and lesion-count summaries read from the run JSON files; `make_figures_tables.py` reads the assembled files.

| Paper table | File | Produced by |
|---|---|---|
| Table 1 | `analysis/tables/table1_datasets.csv` | `make_figures_tables.py` |
| Table 2 | `analysis/tables/table2_variants.csv` | `make_figures_tables.py` |
| Table 3 | `analysis/tables/table3_main_results_session4.csv` | `compute_statistics.py` (s4) → `make_figures_tables.py` |
| Table 4 | `analysis/tables/table4_comparisons_session4.csv` | `compute_statistics.py` (s4) → `make_figures_tables.py` |
| Table 5 | `analysis/tables/table5_lesion_count_faithfulness.csv` | `make_figures_tables.py` |
| Table 6 | selected rows of `analysis/tables/tableS5_seed_level.csv` | `seed_level_analysis.py` → `seed_level_table.py` |
| Table S1, S2 | `analysis/tables/tableS1_comparisons_session3.csv`, `tableS2_results_session3.csv` | `compute_statistics.py` (s3) → `make_figures_tables.py` |
| Table S5 | `analysis/tables/tableS5_seed_level.csv` | `seed_level_analysis.py` → `seed_level_table.py` |
| Table S6 | `analysis/tables/tableS6_paired_seed_sensitivity.csv` | `paired_seed_sensitivity.py` (runs drawn as matched seed pairs) |

The bootstraps are deterministic: run files are read in sorted order and every resample uses a fixed seed
(2026 for the image draw; 2027, 2028 and 2029 for the run draws of the pooled, single-experiment and Experiment 3 families).

## Retraining

The notebooks ran on Kaggle with two NVIDIA T4 GPUs per session; PRISM training is not bit-deterministic on GPU, so retrained PRISM runs will differ slightly from the released predictions. Attach the datasets listed in each `*-kernel-metadata.json` and run all cells;
the outputs land in `runs/` in the same format as `results/`. Datasets are not redistributed here:

- APTOS 2019 Blindness Detection (training and validation): https://www.kaggle.com/c/aptos2019-blindness-detection
- Messidor-2: https://www.adcis.net/en/third-party/messidor2/ (adjudicated grades of Krause et al., 2018)
- DDR: https://github.com/nkicsl/DDR-dataset
- EyePACS (Kaggle Diabetic Retinopathy Detection): https://www.kaggle.com/c/diabetic-retinopathy-detection
- IDRiD (lesion masks): https://idrid.grand-challenge.org/

## Citation

Archived release: https://doi.org/10.5281/zenodo.24789739. See `CITATION.cff`.

## Licence

MIT, see `LICENSE`. The datasets keep their own licences.
