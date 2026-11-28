# Perovskite v2 — Stage 6b conformal uncertainty report (six more metals)

Exact split conformal, 90% nominal, tuned XGBoost, Magpie only.
Same procedure as Stage 6; six additional held-out B metals
spanning the Stage 4 difficulty range (Re -4.64, Ta -2.95,
Co -0.60, Mn -0.81, Zn +0.35, Ga +0.34).

## Results

         test   model  n_train  n_cal  n_test        q  coverage  mean_width   r2_test  rmse_test  mae_test  metal_in_train  metal_in_cal experiment
family-out Re XGBoost    11138   3712     364 0.179899  0.631868    0.359799 -4.712944   0.181297  0.150117               0             0    stage6b
family-out Ta XGBoost    11138   3712     364 0.184468  0.744505    0.368936 -3.004099   0.165796  0.142806               0             0    stage6b
family-out Co XGBoost    11138   3712     364 0.187227  0.953297    0.374455 -0.558994   0.087409  0.070187               0             0    stage6b
family-out Mn XGBoost    11138   3712     364 0.185953  0.890110    0.371905 -0.720668   0.108584  0.087695               0             0    stage6b
family-out Zn XGBoost    11138   3712     364 0.186862  0.983516    0.373723  0.346998   0.078185  0.062330               0             0    stage6b
family-out Ga XGBoost    11138   3712     364 0.189922  0.975275    0.379844  0.363055   0.082203  0.063015               0             0    stage6b

## Framing

Family-out coverage is an empirical observation under domain
shift, where the conformal guarantee does not apply. Coverage
is NOT accuracy: a wide interval can cover while point
predictions are worse than the mean. Always report coverage
AND width AND point R2 together — that is the point of this
stage: with nine metals, the paper can show how coverage,
width and error move together as the held-out metal gets harder.

## GATE 6b

  [PASS] family-out Re: metal-in-train=0, metal-in-cal=0 (both must be 0)
  [PASS] family-out Re: n_test=364 (expected 364)
  [PASS] family-out Ta: metal-in-train=0, metal-in-cal=0 (both must be 0)
  [PASS] family-out Ta: n_test=364 (expected 364)
  [PASS] family-out Co: metal-in-train=0, metal-in-cal=0 (both must be 0)
  [PASS] family-out Co: n_test=364 (expected 364)
  [PASS] family-out Mn: metal-in-train=0, metal-in-cal=0 (both must be 0)
  [PASS] family-out Mn: n_test=364 (expected 364)
  [PASS] family-out Zn: metal-in-train=0, metal-in-cal=0 (both must be 0)
  [PASS] family-out Zn: n_test=364 (expected 364)
  [PASS] family-out Ga: metal-in-train=0, metal-in-cal=0 (both must be 0)
  [PASS] family-out Ga: n_test=364 (expected 364)
  [PASS] columns unified (one fixed column set, same as Stage 6)

## Notes

- experiment column: 'stage6b' for these rows.
- metal_in_train / metal_in_cal are 0 for every row
  (asserted in code).
- Combine with Stage 6's results_conformal_v2.csv for the
  paper table: 9 family-out metals + 1 random row.

