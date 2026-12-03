# PRISM-DR results

Generated from `/kaggle/working/runs` (10 finished jobs: E1L_ben_coral_lesaux x5, P2b_prism_cbm_norender x5).

Thresholds are fitted on the APTOS validation split and frozen for every external set. Mean ± std over seeds.

## Summary

| variant                |   seeds | val_qwk       | val_auc_referable   | val_acc       | val_ece       | val_sel_conf_aurc   | messidor2_qwk   | messidor2_auc_referable   | messidor2_acc   | messidor2_ece   | messidor2_qwk_oracle_thr   | messidor2_sel_conf_aurc   | ddr_qwk       | ddr_auc_referable   | ddr_acc       | ddr_ece       | ddr_qwk_oracle_thr   | ddr_sel_conf_aurc   | eyepacs_qwk   | eyepacs_auc_referable   | eyepacs_acc   | eyepacs_ece   | eyepacs_qwk_oracle_thr   | eyepacs_sel_conf_aurc   | les_MA_spearman   | les_HE_spearman   | les_EX_spearman   | les_SE_spearman   | les_MA_mae     | les_HE_mae    | les_EX_mae      | disc_center_err   | disc_radius_err   |
|:-----------------------|--------:|:--------------|:--------------------|:--------------|:--------------|:--------------------|:----------------|:--------------------------|:----------------|:----------------|:---------------------------|:--------------------------|:--------------|:--------------------|:--------------|:--------------|:---------------------|:--------------------|:--------------|:------------------------|:--------------|:--------------|:-------------------------|:------------------------|:------------------|:------------------|:------------------|:------------------|:---------------|:--------------|:----------------|:------------------|:------------------|
| E1L_ben_coral_lesaux   |       5 | 0.935 ± 0.003 | 0.985 ± 0.003       | 0.848 ± 0.015 | 0.074 ± 0.013 | 0.039 ± 0.009       | 0.708 ± 0.024   | 0.913 ± 0.014             | 0.656 ± 0.024   | 0.217 ± 0.022   | 0.768 ± 0.022              | 0.184 ± 0.008             | 0.633 ± 0.065 | 0.91 ± 0.013        | 0.613 ± 0.019 | 0.237 ± 0.036 | 0.725 ± 0.027        | 0.191 ± 0.019       | 0.499 ± 0.01  | 0.821 ± 0.009           | 0.627 ± 0.052 | 0.21 ± 0.019  | 0.531 ± 0.006            | 0.167 ± 0.022           | 0.709 ± 0.059     | 0.823 ± 0.037     | 0.924 ± 0.023     | 0.672 ± 0.011     | 15.959 ± 0.871 | 8.838 ± 1.966 | 45.895 ± 7.594  | nan ± 0.0         | nan ± 0.0         |
| P2b_prism_cbm_norender |       5 | 0.937 ± 0.006 | 0.987 ± 0.002       | 0.839 ± 0.021 | 0.061 ± 0.008 | 0.038 ± 0.006       | 0.696 ± 0.014   | 0.945 ± 0.007             | 0.646 ± 0.013   | 0.191 ± 0.012   | 0.802 ± 0.018              | 0.182 ± 0.012             | 0.669 ± 0.018 | 0.899 ± 0.015       | 0.622 ± 0.014 | 0.189 ± 0.015 | 0.778 ± 0.011        | 0.217 ± 0.015       | 0.533 ± 0.014 | 0.836 ± 0.007           | 0.664 ± 0.02  | 0.151 ± 0.024 | 0.575 ± 0.019            | 0.153 ± 0.007           | 0.608 ± 0.121     | 0.767 ± 0.057     | 0.583 ± 0.071     | 0.666 ± 0.102     | 16.028 ± 1.479 | 9.669 ± 2.117 | 118.753 ± 9.778 | 0.009 ± 0.001     | 0.019 ± 0.004     |

## How to read this

- `rule_only_qwk` close to `qwk` and a small `final_res_alpha` mean the rule path, not the residual, decides.
- `sel_resid_aurc` < `sel_conf_aurc` means physics-residual abstention beats confidence-based abstention.
- `pctta_resid_after` < `pctta_resid_before` shows PC-TTA changed the acquisition explanation; compare `pctta_qwk` with `qwk` for its effect on grading.
- Lesion metrics (`les_*`, `disc_*`) are on held-out IDRiD masks and are only meaningful for variants trained with masks (not P10).
