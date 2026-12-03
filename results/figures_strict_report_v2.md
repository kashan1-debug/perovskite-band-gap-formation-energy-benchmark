# Perovskite v2 — Figures 2, 3, 5(b) (strict) + Table 9 Spearman

Full run — every number below comes from a saved v2 file read in this cell, never typed by hand.

## Table 9 — Pooled Spearman, strict leave-one-element-out

| Model | Pooled Spearman (seed 0) | Pooled Spearman (mean +- sd, seeds 0-2) |
|---|---|---|
| Magpie XGBoost | 0.634 | 0.632 +- 0.003 |
| Site-aware XGBoost | 0.834 | 0.834 +- 0.001 |
| No-B XGBoost | 0.847 | 0.848 +- 0.001 |

Pooled over all 18,928 held-out predictions per seed. For Table 9, use the mean +- sd column (it matches the R2 column's style).

Per-family Spearman (seed 0), reported beside the pooled value so a strong pooled score cannot hide a failure to rank inside a new family:

- Magpie: per-family Spearman range -0.034 to 0.824, positive in 50/52 families.
- Site-aware: per-family Spearman range 0.539 to 0.880, positive in 52/52 families.
- No-B: per-family Spearman range 0.581 to 0.890, positive in 52/52 families.

## Figure 2 — Pooled family-out R2 (Magpie only)

- Strict leave-one-element-out, XGBoost: 0.436 +- 0.004 (mean +- sd over seeds 0-2, n = 18,928 per seed).
- Leave-one-B-site-element-out: Ridge 0.206, XGBoost 0.086.
- Leave-one-X-out: XGBoost 0.375; Ridge -9.958 (drawn truncated, annotated as off scale).

## Figure 3 — Parity, strict leave-one-element-out (seed 0)

- Magpie: pooled R2 0.438, RMSE 0.111, MAE 0.085 (n = 18,928).
- Site-aware: pooled R2 0.728, RMSE 0.077, MAE 0.061 (n = 18,928).
- No-B: pooled R2 0.732, RMSE 0.077, MAE 0.060 (n = 18,928).

## Figure 5(b) — Strict conformal coverage (90% nominal)

- Random: coverage 0.899.
- Te: coverage 0.937.
- W: coverage 0.874.
- Mg: coverage 0.953.

Panel (a) is unchanged from Stage 7 (the band-gap section was never on the leaky split).

