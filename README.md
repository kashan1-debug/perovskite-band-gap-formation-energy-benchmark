# Benchmarking the Generalisation and Extrapolation Limits of Composition-Based Machine Learning Models for Perovskite Formation Energy and Band-Gap Prediction

> How far can a model trained only on chemical composition go — and where does it break when it meets a metal it has never seen?

This repository contains the complete, reproducible workflow behind a benchmark study of machine-learning models for perovskite formation energy and band-gap prediction on the Castelli grid of **18,928 ABX₃ perovskites** (52 A × 52 B × 7 X). Every experiment was run in Google Colab from the cells in [`code/`](code/), with stop gates at each stage; the full plan is in [`docs/workflow.md`](docs/workflow.md).

**Status:** manuscript in preparation (see [`paper/manuscript.md`](paper/manuscript.md)). Not yet submitted.

## Key findings

All formation-energy numbers below are **pooled R² on the strict leave-one-element-out split** — the model is trained without one element at *both* sites and tested on all 364 compounds containing it, pooled over all 52 elements. This is the hard test: generalisation to a completely unseen element, not interpolation between familiar crystals. The original split, leave-one-B-site-element-out, kept the held-out element in training on the A site; its numbers are kept in the repository and labelled as such (see the manuscript).

| Model | Pooled strict leave-one-element-out R² |
|---|---|
| Magpie-only XGBoost | 0.436 ± 0.004 |
| **Site-aware XGBoost** | **0.728 ± 0.001** |
| No-B-site-specific-feature XGBoost (ablation) | 0.731 ± 0.001 |
| Pretrained MEGNet, calibrated | 0.559 |

The original B-site-out numbers, for comparison: Magpie-only XGBoost 0.086, Ridge 0.206, site-aware XGBoost 0.733, no-B XGBoost 0.683, calibrated MEGNet 0.561.

Three more facts frame the result:

- **There is a ceiling.** Compounds with the same composition but swapped A/B sites share identical Magpie features yet differ in formation energy. The pooled R² ceiling from this composition degeneracy alone is **0.543** — so a composition-only model can never reach 1.0 on this grid.
- **Site resolution carries the gain; B-site physics adds nothing pooled.** Giving the model the A, B and X sites explicitly (site-aware features) lifts pooled R² from 0.436 to 0.728. Removing all B-site-specific features leaves it at 0.731 — B-site physics adds **−0.003** pooled, and helps some metals (W, Ta, Mn) while hurting others (Cr, Li, Re).
- **The graph model does not win.** A pretrained MEGNet (trained on 133,420 Materials Project structures), with target-domain affine calibration, reaches 0.559 — below site-aware XGBoost at 0.728. Its raw predictions are off by a constant scale offset (raw R² −77.8), because the two datasets reference oxygen differently; calibration fixes the scale, not the ranking (Spearman 0.752). The 0.559 is an upper bound: ~6.2% of Castelli formulas also appear in Materials Project.

Uncertainty under element shift is metal-dependent. Split-conformal intervals (nominal 90%) hold on a random split (coverage **0.899**) and range from **0.808 (Ta)** to **0.992 (Zn)** across nine held-out metals under the strict split — Te 0.937, Mg 0.953, W 0.874 — coverage is not a property of the method; it is a property of the metal. The intervals do not widen where the model is worse (widths 0.362–0.380 eV/atom throughout), so on the hard metals the model is confidently wrong.

Band-gap screening on the same grid is a cautionary tale: only 735 of 18,928 compounds have a non-zero DFT gap. A classifier reaches ROC-AUC 0.919 and PR-AUC 0.457, but at the usual 0.5 threshold it finds only ~8% of the non-metals. Lowering the threshold to ~0.2 gives the best F1 (0.528). Nested threshold selection (5 outer folds) confirms 0.2 independently in every fold, with selection optimism 0.000. Grouped regression on the 735 non-zero-gap compounds gives R² 0.558.

## Figures

**Figure 1 — Random vs grouped cross-validation (Magpie only).** The ceiling (dashed line, R² = 0.543) is the composition-degeneracy limit; no composition-only model can beat it on this grid.

![Figure 1: random vs grouped CV](paper/figures/fig1_cv_r2.png)

**Figure 2 — Leave-one-family-out R² by model.** Strict leave-one-element-out: Magpie-only XGBoost 0.436 ± 0.004. The original B-site-out split gave 0.086 for the same model — the leak made it look like a collapse; the strict number shows Magpie predicts family mean levels but cannot rank within a family.

![Figure 2: leave-one-family-out R²](paper/figures/fig2_familyout_r2.png)

**Figure 3 — Parity plots, strict leave-one-element-out.** Magpie (R² 0.438), site-aware (0.728) and no-B (0.732), tuned XGBoost, seed 0. The Magpie panel's flat cloud is the level-predictor story: it gets the family level right and the within-family order wrong.

![Figure 3: parity plot](paper/figures/fig3_parity_xgb.png)

**Figure 4 — Distributions.** Formation energy and band gap across the 18,928-compound grid.

![Figure 4: distributions](paper/figures/fig4_distributions.png)

**Figure 5 — Band-gap screening and conformal coverage.** The classifier's trade-off and the metal-dependent strict conformal coverage (Ta 0.808 is the only clear failure; W 0.874 sits just below the 0.90 line).

![Figure 5: band-gap and conformal](paper/figures/fig5_bandgap_conformal.png)

**Figure 6 — SHAP feature importance (random split).** Site-aware features dominate the top 10; the tolerance factor and octahedral factor are both in the top 20.

![Figure 6: SHAP importance](paper/figures/shap_importance.png)

**Figure 7 — SHAP under family shift.** Held-out Te, W and Mg: what the model leans on changes with the metal — B-site physics leads only for W.

![Figure 7: SHAP under family shift](paper/figures/shap_familyout.png)

## Dataset

- **Source:** Castelli perovskites via [matminer](https://hackingmaterials.lbl.gov/matminer/) (`matminer.datasets.load_dataset("castelli_perovskites")`), 18,928 rows. The dataset is a complete factorial grid: every B metal appears in exactly 364 compounds, every X anion in exactly 2,704.
- **Target:** formation energy per atom, `e_form / 5` (the stored `e_form` is for the whole 5-atom cell). Mean 0.294 eV/atom; only 74 rows are negative, so **no stability claim is made** — stability needs energy above the convex hull, which this dataset does not contain.
- **Band gap:** the DFT (GLLBSC) gap, not an experimental gap. Zero for 18,193 compounds (96.1%); non-zero for 735.
- **Features:** composition only — Magpie elemental descriptors (132), plus site-resolved per-site physics and derived textbook quantities (tolerance factor *t*, octahedral factor *μ*) in the site-aware experiment. No DFT-derived quantities are ever used as features.

## Repository layout

```
├── code/           # One pasteable Google Colab cell per file, run in order (00 → 18)
│   ├── 00_setup_colab.txt      # Colab setup: install (A), imports (B), Drive mount (C)
│   ├── 01_…_18_*.py            # Stages 1–7, 3b, 3c, 3d, 3d-seeds, 5-nested, 6b, 6-strict, 7-strict, 9a, 9a2, 9b, 9b-strict
│   └── benchmark_v2.py         # Standalone local script (Stages 1–7 only; see code/README.md)
├── data/           # Dataset provenance and how to fetch it (no data files in the repo)
├── docs/
│   ├── workflow.md             # Full pre-registered workflow: decisions, stages, stop gates
│   ├── literature_check.md     # Novelty assessment of the five claims (2 NEW, 3 PARTIAL)
│   └── understanding_the_paper.md  # Plain-language guide to the six key numbers
├── paper/
│   ├── manuscript.md           # Full manuscript draft (v3)
│   └── figures/                # Figures 1–7 (PNG, 300 dpi)
└── results/        # Result tables and reports produced by the cells
```

## Reproducing the results

1. Open Google Colab (you need a Google account, Drive access, and internet in Colab), create a blank notebook.
2. Paste `code/00_setup_colab.txt` — Setup A (install, once per runtime), restart the runtime, then Setup B and C. See [`code/README.md`](code/README.md) for the exact order.
3. Paste and run the stage cells in order, `00` → `18`. Each cell is safe to re-run and saves its outputs to `MyDrive/perovskite/results_v2/`. Stage 3b (`08`) runs after Stage 3 and before Stage 4 in logical order, even though its file number is 08; Stage 9b (`12`) runs after Stages 1–7 + 3b/3c. The strict stages (`13`–`18`) run after the stages they re-test; Stage 3d (`13`) is the number the manuscript quotes.
4. Expected runtimes are noted in `docs/workflow.md` (Stage 3 ≈ 1+ hour; Stage 9b ≈ 6–10 min). Total end to end is ≈ 2–3 hours.

Environment: Python 3, scikit-learn 1.6.1, XGBoost 3.4.1, matminer 0.10.1, pymatgen 2026.10.24, SHAP, MEGNet 1.3.2 / TensorFlow 2.21.0 (Stage 9b only).

## What is new here

Per the literature check in [`docs/literature_check.md`](docs/literature_check.md), no prior study combined these five elements on the Castelli grid: the composition-degeneracy ceiling, pooled strict leave-one-element-out reporting, site-resolved features tested under element hold-out, the no-B-site-specific-feature ablation, and split-conformal uncertainty under element shift. The last two are new; the first three are partial — closely related work exists and is cited in the manuscript.

## Citation

```bibtex
@misc{ali2026perovskite,
  author       = {Muhammad Kashan Ali},
  title        = {Benchmarking the Generalisation and Extrapolation Limits of
                  Composition-Based Machine Learning Models for Perovskite
                  Formation Energy and Band-Gap Prediction},
  year         = {2026},
  publisher    = {GitHub},
  url          = {https://github.com/kashan1-debug/perovskite-band-gap-formation-energy-benchmark}
}
```

Also see [`CITATION.cff`](CITATION.cff).

## Author

**Muhammad Kashan Ali** — Department of Chemistry, Bahauddin Zakariya University, Multan, Pakistan.

## Acknowledgements

The author designed the study, ran all experiments in Google Colab, and verified all numbers. Muse (Meta's AI assistant) helped build and audit the code, run diagnostics, and draft the manuscript under the author's direction; this assistance is disclosed in the manuscript. The author takes full responsibility for the work.

## License

Code in this repository is released under the MIT License (see [`LICENSE`](LICENSE)). The manuscript text and the results data are shared under the Creative Commons Attribution 4.0 International licence (CC BY 4.0; see [`LICENSE-CC-BY-4.0.txt`](LICENSE-CC-BY-4.0.txt)).
