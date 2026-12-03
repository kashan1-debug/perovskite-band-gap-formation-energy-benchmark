# Perovskite v2 — Stage 3d-seeds multi-seed strict holdout report

Strict split: test = B_site == family (364 rows); train = A_site != family AND B_site != family (18,207 rows). Tuned XGBoost only — same config as Stage 3d, only random_state changes (seeds 1 and 2 here; seed 0 is Stage 3d, read from its files on disk). Three feature sets on identical strict splits: Magpie-only (132), site-aware (232), no-B-site-specific (163).

## Pooled — STRICT holdout, per seed

 seed feature_set   model  n_test  r2_pooled  rmse_pooled  mae_pooled
    0      magpie XGBoost   18928   0.437528     0.111370    0.085400
    1      magpie XGBoost   18928   0.431245     0.111990    0.085924
    2      magpie XGBoost   18928   0.438931     0.111231    0.085323
    0         nob XGBoost   18928   0.731577     0.076935    0.060136
    1         nob XGBoost   18928   0.729532     0.077228    0.060512
    2         nob XGBoost   18928   0.730802     0.077046    0.060240
    0   siteaware XGBoost   18928   0.727764     0.077480    0.060910
    1   siteaware XGBoost   18928   0.726725     0.077628    0.060765
    2   siteaware XGBoost   18928   0.729348     0.077254    0.060673

## Mean +/- sd across seeds 0-2 (the numbers the paper quotes)

feature_set   model  n_test  r2_seed0  r2_seed1  r2_seed2  r2_mean    r2_sd  rmse_mean  rmse_sd
     magpie XGBoost   18928  0.437528  0.431245  0.438931 0.435901 0.004093   0.111530 0.000404
        nob XGBoost   18928  0.731577  0.729532  0.730802 0.730637 0.001033   0.077070 0.000148
  siteaware XGBoost   18928  0.727764  0.726725  0.729348 0.727946 0.001321   0.077454 0.000188

- magpie: pooled R2 = 0.436 +/- 0.004 (seeds: 0.438, 0.431, 0.439); RMSE = 0.112 +/- 0.000
- nob: pooled R2 = 0.731 +/- 0.001 (seeds: 0.732, 0.730, 0.731); RMSE = 0.077 +/- 0.000
- siteaware: pooled R2 = 0.728 +/- 0.001 (seeds: 0.728, 0.727, 0.729); RMSE = 0.077 +/- 0.000

## Per-family seed sensitivity (secondary)

feature_set  mean_per_family_sd  max_per_family_sd worst_family
     magpie            0.024163           0.098087           Be
        nob            0.018305           0.079911           Mn
  siteaware            0.020357           0.175056           Li

## GATE strict-seeds

  [PASS] results_strict_seeds_v2.csv: 312 rows (expected 312)
  [PASS] predictions_strict_seeds_v2.parquet: 113568 predictions (expected 113568)
  [PASS] mean +/- sd across seeds 0-2 present for magpie, site-aware and no-B
  [PASS] strict checks held for every family and seed: held-out element 0x in training (A and B), 0 shared composition groups (no twins crossed the split)

## Notes

- experiment column: 'strict_seeds' for the full run, 'smoke' for test runs.
- Pooled R2 is computed once on all pooled test predictions of one (seed, feature set); it is not the mean of per-family R2s.
- Mean +/- sd use the sample sd (ddof=1) of the three pooled R2 values (seeds 0, 1, 2).
- Stage 3d single-seed headline (seed 0): Magpie 0.438, site-aware 0.728, no-B 0.732. Quote the mean +/- sd above instead of the seed-0 number alone.

