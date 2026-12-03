# Perovskite v2 — Stage 9b-strict MEGNet re-pool report

Pretrained MEGNet (Eform_MP_2019) with target-domain affine calibration. NO re-inference, NO retraining: the raw MEGNet predictions are the ones Stage 9b saved; this cell only refits the per-family affine map y_castelli = a * y_megnet + b on a different calibration pool. Leaky pool: 2,000 seed-0 rows with B != family (the exact Stage 9b rule). Strict pool: the same 2,000 rows with B != family AND A != family.

## Pooled headline — pretrained MEGNet, calibrated

- Leaky (Stage 9b, saved predictions): R2=0.561, RMSE=0.098, MAE=0.077
- Leaky (recomputed in this cell): R2=0.561, RMSE=0.098, MAE=0.077
- Strict (this cell): R2=0.559, RMSE=0.099, MAE=0.077
- Delta (strict - leaky): -0.002
- Spearman (rank, raw predictions): 0.752
- Raw R2 (MP scale, uncalibrated): -77.753 — scale offset, never quoted alone

## Comparison — pooled calibrated R2

                version       model  n_test  r2_pooled  rmse_pooled
leaky (Stage 9b, saved) MEGNet cal.   18928   0.560738     0.098419
leaky (recomputed here) MEGNet cal.   18928   0.560738     0.098419
     strict (this cell) MEGNet cal.   18928   0.558569     0.098661

Context (strict pooled XGBoost, Stage 3d): Magpie-only 0.438, site-aware 0.728, no-B 0.732. Context (leaky pooled XGBoost): Magpie-only 0.086, site-aware 0.733, no-B 0.683.

## GATE strict-MEGNet

  [PASS] results_megnet_strict_v2.csv: 52 rows (expected 52)
  [PASS] predictions_megnet_strict_v2.parquet: 18928 predictions (expected 18928)
  [PASS] verification: leaky refit reproduces saved pooled R2 0.561 (diff 0.0000)
  [PASS] strict pooled calibrated R2=0.559, Spearman=0.752 (raw R2=-77.753 reported separately, never alone)

## Notes

- experiment: same raw predictions and same test rows in both versions; only the calibration mask changes.
- 'Zero-shot' is the wrong label for the calibrated number: the affine map is fitted on 2,000 Castelli rows. The honest label is 'pretrained MEGNet with target-domain affine calibration'.
- Contamination (Stage 9b): about 6.2% of Castelli rows share a reduced formula with the MP-2018 snapshot, concentrated in the oxides, so these numbers are an UPPER BOUND for a clean pretrained model. The strict re-pool does not change that.

