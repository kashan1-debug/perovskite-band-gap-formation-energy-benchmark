# Perovskite v2 — Stage 5-nested nested threshold selection report

Pure arithmetic on the saved Stage 5 out-of-fold predictions
(predictions_bandgap_v2.parquet, C1 task, mean OOF probability
across seeds). No model retraining, no split change. Stage 5
used grouped 5-fold CV on composition_group, so A/B-swapped
twins were never split across train and test — the band-gap
split was never the leaky B-out split. This cell fixes only
threshold selection.

## Naive threshold table (Table 3 — best F1 picked on the same data)

 threshold  precision   recall       f1  n_pred_nonmetal
       0.1   0.336818 0.789116 0.472120             1722
       0.2   0.461774 0.616327 0.527972              981
       0.3   0.524096 0.355102 0.423358              498
       0.5   0.694118 0.080272 0.143902               85
       0.7   0.000000 0.000000 0.000000                0
       0.9   0.000000 0.000000 0.000000                0

Naive best: threshold 0.2, F1 0.528, precision 0.462, recall 0.616.

## Nested threshold selection (5 outer folds by composition group)

 fold  threshold_chosen  n_test  n_nonmetal  precision   recall       f1
    0               0.2    3786         149   0.475936 0.597315 0.529762
    1               0.2    3786         153   0.465686 0.620915 0.532213
    2               0.2    3786         150   0.432558 0.620000 0.509589
    3               0.2    3785         136   0.438144 0.625000 0.515152
    4               0.2    3785         147   0.502762 0.619048 0.554878

Pooled across outer folds (each fold at its own chosen threshold): F1 0.528, precision 0.462, recall 0.616.
Per-fold F1 mean 0.528 +/- 0.018; chosen thresholds: [0.2, 0.2, 0.2, 0.2, 0.2].

Selection optimism (naive best F1 - nested pooled F1): 0.000.
The nested pooled F1 is the honest number to quote for
'pick a threshold, then use it'.

## GATE 5-nested

  [PASS] nested selection completed on 5 outer folds, every fold has non-metals in test
  [PASS] naive best reproduces Table 3: F1 0.528 at 0.2
  [PASS] nested pooled F1 0.528 (optimism +0.000 vs naive)

## Notes

- experiment column: 'nested' for the full run, 'smoke' for test runs.
- Ties in the inner-fold F1 are broken by taking the smallest
  threshold (it finds more non-metals).
- If the optimism is small (a few hundredths), the manuscript's
  Table 3 conclusion stands with the nested number beside it.

