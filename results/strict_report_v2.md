# Perovskite v2 — Stage 3d strict unseen-element holdout report

Strict split: test = B_site == family (364 rows); train = A_site != family AND B_site != family (18,207 rows). Tuned XGBoost only, seed 0 — same config as Stages 3b/3c/4, so strict-vs-original is apples to apples. Three feature sets on identical strict splits: Magpie-only (132), site-aware (232), no-B-site-specific (163).

Why: the old B-out split kept the held-out element in training on the A site (357 rows per family) and 98.1% of test rows had their A/B-swapped twin in training. The old numbers (Magpie 0.086, site-aware 0.733, no-B 0.683) measure transfer to a new B-site role, not to a completely unseen element. This stage is the number the paper must quote.

## Pooled headline — STRICT holdout

feature_set   model  n_test  r2_pooled  rmse_pooled  mae_pooled
     magpie XGBoost   18928   0.437528     0.111370    0.085400
        nob XGBoost   18928   0.731577     0.076935    0.060136
  siteaware XGBoost   18928   0.727764     0.077480    0.060910

## Per-family R2 summary (secondary — context only)

feature_set   model   mean_r2  median_r2    min_r2   max_r2 worst_family best_family
     magpie XGBoost -0.266668  -0.253776 -2.246871 0.577277           Ta          Li
        nob XGBoost  0.393353   0.494206 -0.604787 0.747982           Ag          Ni
  siteaware XGBoost  0.370525   0.490681 -1.916776 0.747723           Cr          Ni

## Comparison — strict vs original B-out (pooled XGBoost R2)

feature_set   model  n_test  r2_strict  r2_original     delta  rmse_strict
     magpie XGBoost   18928   0.437528     0.085721  0.351807     0.111370
        nob XGBoost   18928   0.731577     0.682593  0.048984     0.076935
  siteaware XGBoost   18928   0.727764     0.732794 -0.005029     0.077480

- source (magpie original): read from predictions_siteaware_v2.parquet
- source (siteaware original): read from predictions_siteaware_v2.parquet
- source (nob original): read from predictions_siteaware_nob_v2.parquet

## GATE strict

  [PASS] results_strict_v2.csv: 156 rows (expected 156)
  [PASS] predictions_strict_v2.parquet: 56784 predictions (expected 56784)
  [PASS] comparison table present: strict vs original pooled R2 for magpie, site-aware and no-B
  [PASS] strict checks held for every family: held-out element 0x in training (A and B), 0 shared composition groups (no twins crossed the split)

## Notes

- experiment column: 'strict_b_out' for the full run, 'smoke' for test runs.
- Pooled R2 is computed once on all pooled test predictions; it is not the mean of per-family R2s.
- The 8-family diagnostic (Mg/Te/W/Cr/Ni/Al/B/Re, workflow Stage 3b) gave strict 0.413 vs original 0.484 on those 8 families only. Do NOT quote the diagnostic as the Stage 3d result.
- If strict site-aware lands near 0.4, the paper's claim is site resolution helps under a strict unseen-element test. If it collapses near the Magpie-only number, the paper becomes a limits paper — the strict numbers decide, not the old ones.

