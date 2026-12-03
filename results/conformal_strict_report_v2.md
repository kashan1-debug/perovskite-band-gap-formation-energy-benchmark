# Perovskite v2 — Stage 6-strict conformal uncertainty report

Exact split conformal, 90% nominal, tuned XGBoost, Magpie only.
STRICT split: for each held-out metal, train + calibrate use
ONLY rows with A != metal AND B != metal (18,207 rows); the
held-out element is 0x in training and calibration at BOTH
sites, with 0 shared composition groups. Stages 6/6b used
B != metal only, so the held-out metal leaked in at the A
site (357 rows) and through A/B-swapped twins.

## Results

         test   model  n_train  n_cal  n_test        q  coverage  mean_width   r2_test  rmse_test  mae_test  metal_in_train  metal_in_cal  metal_in_train_A  metal_in_cal_A  shared_groups   experiment
       random XGBoost    11356   3785    3787 0.184789  0.898600    0.369579  0.423064   0.111660  0.085078              -1            -1                -1              -1             -1 reproduction
family-out Te XGBoost    10924   3641     364 0.183845  0.936813    0.367690 -0.038411   0.096692  0.076437               0             0                 0               0              0       strict
 family-out W XGBoost    10924   3641     364 0.184653  0.873626    0.369305 -1.552727   0.125439  0.101286               0             0                 0               0              0       strict
family-out Mg XGBoost    10924   3641     364 0.187564  0.953297    0.375128  0.488524   0.093412  0.074134               0             0                 0               0              0       strict
family-out Re XGBoost    10924   3641     364 0.181033  0.903846    0.362066 -1.005203   0.107408  0.084120               0             0                 0               0              0       strict
family-out Ta XGBoost    10924   3641     364 0.184149  0.807692    0.368299 -2.122448   0.146409  0.125542               0             0                 0               0              0       strict
family-out Co XGBoost    10924   3641     364 0.185795  0.953297    0.371590 -0.433574   0.083819  0.065956               0             0                 0               0              0       strict
family-out Mn XGBoost    10924   3641     364 0.182772  0.912088    0.365545 -0.631510   0.105734  0.085644               0             0                 0               0              0       strict
family-out Zn XGBoost    10924   3641     364 0.190247  0.991758    0.380494  0.380917   0.076128  0.060643               0             0                 0               0              0       strict
family-out Ga XGBoost    10924   3641     364 0.185067  0.989011    0.370135  0.395553   0.080079  0.062932               0             0                 0               0              0       strict

## Leaky vs strict — family-out coverage

metal  coverage_leaky  mean_width_leaky  r2_test_leaky  coverage_strict  mean_width_strict  r2_test_strict  d_coverage     d_r2
   Te        0.923077          0.374081      -0.142449         0.936813           0.367690       -0.038411    0.013736 0.104038
    W        0.689560          0.373525      -4.210520         0.873626           0.369305       -1.552727    0.184066 2.657794
   Mg        0.945055          0.380592       0.423077         0.953297           0.375128        0.488524    0.008242 0.065447
   Re        0.631868          0.359799      -4.712944         0.903846           0.362066       -1.005203    0.271978 3.707741
   Ta        0.744505          0.368936      -3.004099         0.807692           0.368299       -2.122448    0.063187 0.881651
   Co        0.953297          0.374455      -0.558994         0.953297           0.371590       -0.433574    0.000000 0.125420
   Mn        0.890110          0.371905      -0.720668         0.912088           0.365545       -0.631510    0.021978 0.089158
   Zn        0.983516          0.373723       0.346998         0.991758           0.380494        0.380917    0.008242 0.033919
   Ga        0.975275          0.379844       0.363055         0.989011           0.370135        0.395553    0.013736 0.032498

d_coverage = strict - leaky. The strict column is the honest one.

## Framing

Random coverage is an empirical check of a 90% promise under
exchangeability. Family-out coverage is an empirical observation
under domain shift, where the guarantee does not apply. Coverage
is NOT accuracy: a wide interval can cover while point
predictions are worse than the mean. Always report coverage AND
width AND point R2 together.

## GATE 6-strict

  [PASS] random coverage 0.899 in [0.88, 0.92] (Stage 6: 0.899)
  [PASS] random mean width 0.370 in [0.25, 0.50] (Stage 6: 0.370)
  [PASS] family-out Te: metal-in-train B=0 A=0, metal-in-cal B=0 A=0, shared groups=0 (all must be 0)
  [PASS] family-out Te: n_test=364 (expected 364)
  [PASS] family-out W: metal-in-train B=0 A=0, metal-in-cal B=0 A=0, shared groups=0 (all must be 0)
  [PASS] family-out W: n_test=364 (expected 364)
  [PASS] family-out Mg: metal-in-train B=0 A=0, metal-in-cal B=0 A=0, shared groups=0 (all must be 0)
  [PASS] family-out Mg: n_test=364 (expected 364)
  [PASS] family-out Re: metal-in-train B=0 A=0, metal-in-cal B=0 A=0, shared groups=0 (all must be 0)
  [PASS] family-out Re: n_test=364 (expected 364)
  [PASS] family-out Ta: metal-in-train B=0 A=0, metal-in-cal B=0 A=0, shared groups=0 (all must be 0)
  [PASS] family-out Ta: n_test=364 (expected 364)
  [PASS] family-out Co: metal-in-train B=0 A=0, metal-in-cal B=0 A=0, shared groups=0 (all must be 0)
  [PASS] family-out Co: n_test=364 (expected 364)
  [PASS] family-out Mn: metal-in-train B=0 A=0, metal-in-cal B=0 A=0, shared groups=0 (all must be 0)
  [PASS] family-out Mn: n_test=364 (expected 364)
  [PASS] family-out Zn: metal-in-train B=0 A=0, metal-in-cal B=0 A=0, shared groups=0 (all must be 0)
  [PASS] family-out Zn: n_test=364 (expected 364)
  [PASS] family-out Ga: metal-in-train B=0 A=0, metal-in-cal B=0 A=0, shared groups=0 (all must be 0)
  [PASS] family-out Ga: n_test=364 (expected 364)
  [PASS] columns unified (one fixed column set)

## Notes

- experiment column: 'reproduction' for the random row,
  'strict' for the family-out rows.
- metal_in_train / metal_in_cal are the B-site counts (as in
  Stages 6/6b); metal_in_train_A / metal_in_cal_A are the
  A-site counts (new here); shared_groups counts composition
  groups shared between test and train+calibration.
- If GATE 6-strict failed on random coverage, the quantile code
  is wrong — stop. Family-out coverages are reported, not gated.

