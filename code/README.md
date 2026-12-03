# Code — one pasteable Google Colab cell per file

Each file is **one Colab cell**: paste its whole contents into a single code
cell and run it. Run them in order, `00` → `18`. Every cell defines its own
output folder and fails loudly if Google Drive is not mounted; every cell is
safe to run twice (existing outputs are backed up, not overwritten silently).

`benchmark_v2.py` is a standalone local re-implementation covering Stages 1–7 only
(data, features, CV, family-out, conformal, figures) — no band-gap, site-aware,
no-B, SHAP or MEGNet stages, and it writes non-`_v2` output names; the numbered
cells are the authoritative, actually-run version.

## Setup — run first, in every fresh Colab session

| File | What it does |
|---|---|
| `00_setup_colab.txt` | **Setup A** — install the libraries (once per runtime, then restart). **Setup B** — imports and version checks. **Setup C** — mount Google Drive and set `OUT_DIR` to `MyDrive/perovskite/results_v2/`. |

Rules that cost you a lost run if ignored: after a restart, run Setup B then
Setup C again — never Setup A. Installed packages survive a restart; the
Drive mount and `OUT_DIR` do not. A `requests` version warning
(google-colab wants 2.32.4, pymatgen-core wants ≥2.32.5) is harmless — keep
the 2.32.4 pin.

## Stages

| File | Stage | What it does | Main outputs |
|---|---|---|---|
| `01_dataset_audit.py` | 1 | Loads Castelli perovskites, checks shape, sites, A/B/X parsing, target definition, composition-degeneracy ceiling | `audited.parquet`, `audit_report.md`, `column_list.txt` |
| `02_magpie_features.py` | 2 | Magpie featurisation (132 features) | `features.parquet` (18,928 × 150), `column_list_features.txt`, `features_report.md` |
| `03_random_grouped_cv.py` | 3 | Random + grouped-by-formula 5-fold CV, seeds 0–2 (Mean / Ridge / RF / tuned XGB) | `results_cv_v2.csv`, `cv_report_v2.md` |
| `04_leave_one_family_out.py` | 4 | Leave-one-B-site-element-out (52) and leave-one-X-out (7), Ridge + tuned XGB — the original split, not the strict one | `results_family_v2.csv`, `predictions_family_v2.parquet`, `family_report_v2.md` |
| `05_band_gap.py` | 5 | Band-gap classification (grouped), threshold analysis, non-zero-gap regression (grouped) | `results_bandgap_v2.csv`, `predictions_bandgap_v2.parquet`, `bandgap_report_v2.md` |
| `06_conformal.py` | 6 | Exact split-conformal intervals: random split + held-out Te, W, Mg | `results_conformal_v2.csv`, `conformal_report_v2.md` |
| `06b_conformal.py` | 6b | Exact split-conformal intervals on six more held-out B metals (Re, Ta, Co, Mn, Zn, Ga) | `results_conformal_6b_v2.csv`, `conformal_report_6b_v2.md` |
| `07_figures_tables.py` | 7 | Figures 1–5 and the results table, read from saved CSVs and prediction parquets | `figures/fig1–fig5`, `results_table_v2.md` |
| `08_site_aware.py` | 3b | Site-aware features (Magpie + site physics + t/μ + one-hots), leave-one-B-site-element-out | `results_siteaware_v2.csv`, `features_siteaware.parquet`, `predictions_siteaware_v2.parquet`, `siteaware_report_v2.md` |
| `09_no_b_ablation.py` | 3c | No-B-site-specific-feature ablation (drops all 69 B-site columns), leave-one-B-site-element-out | `results_siteaware_nob_v2.csv`, `predictions_siteaware_nob_v2.parquet`, `siteaware_nob_report_v2.md` |
| `10_shap.py` | 9a | SHAP on a random 80/20 split, site-aware vs Magpie-only | `results_shap_v2.csv`, `results_shap_groups_v2.csv`, `shap_report_v2.md`, `figures/shap_importance.png` |
| `11_shap_family_out.py` | 9a2 | SHAP on held-out Te, W, Mg (trained without that metal) | `results_shap_familyout_v2.csv`, `results_shap_familyout_groups_v2.csv`, `shap_familyout_report_v2.md`, `figures/shap_familyout.png` |
| `12_megnet.py` | 9b | Pretrained MEGNet with target-domain affine calibration, leave-one-B-site-element-out, per-family calibration | `results_megnet_v2.csv`, `predictions_megnet_v2.parquet`, `predictions_megnet_calib.parquet` |
| `13_strict_holdout.py` | 3d | Strict unseen-element holdout (A≠b AND B≠b), Magpie / site-aware / no-B, seed 0 — the numbers the manuscript quotes | `results_strict_v2.csv`, `predictions_strict_v2.parquet`, `strict_report_v2.md` |
| `14_strict_seeds.py` | 3d-seeds | Multi-seed strict holdout, seeds 1–2 (seed 0 from Stage 3d) | `results_strict_seeds_v2.csv`, `predictions_strict_seeds_v2.parquet`, `strict_seeds_report_v2.md` |
| `15_megnet_strict.py` | 9b-strict | MEGNet strict re-pool: pure arithmetic on the saved Stage 9b predictions, no re-inference | `results_megnet_strict_v2.csv`, `predictions_megnet_strict_v2.parquet`, `megnet_strict_report_v2.md` |
| `16_bandgap_nested.py` | 5-nested | Nested threshold selection for the band-gap classifier (pure arithmetic on saved Stage 5 OOF predictions) | `bandgap_nested_v2.csv`, `bandgap_nested_report_v2.md` |
| `17_conformal_strict.py` | 6-strict | Strict split-conformal on all nine held-out metals (held-out element absent from train + calibration at both sites) | `results_conformal_strict_v2.csv`, `conformal_strict_report_v2.md` |
| `18_figures_strict.py` | 7-strict | Figures 2, 3, 5(b) from the strict results + strict Spearman for Table 9 | `figures/fig2, fig3, fig5`, `results_spearman_strict_v2.csv`, `figures_strict_report_v2.md` |
| `benchmark_v2.py` | — | Standalone local run, Stages 1–7 only (no band-gap / site-aware / SHAP / MEGNet); writes non-`_v2` names | `results_cv_e_form_per_atom.csv`, `results_cv_is_metal.csv`, `results_conformal.csv`, `feature_names.csv` |

`12_megnet.py` needs one extra install first: `!pip install -q megnet`
(TensorFlow is already in Colab), then the requests pin, restart, Setup B,
Setup C, then the cell. It works around two MEGNet 1.3.2 issues in-cell: the
renamed `BrunnerNN_real` import in pymatgen 2026, and the Keras-2 optimizer
that Keras 3 refuses (loads with `compile=False`).

## Environment

Python 3 · scikit-learn 1.6.1 · XGBoost 3.4.1 · matminer 0.10.1 ·
pymatgen 2026.10.24 · SHAP · MEGNet 1.3.2 / TensorFlow 2.21.0 (Stage 9b only).

## Rules (from `docs/workflow.md`)

- **Composition/structure only.** Never use DFT columns (`vbm`, `cbm`,
  `fermi level`, `mu_b`, `e_form`) as features.
- **Never merge on reduced formula.** A/B-swapped structures share a reduced
  formula but are different rows with different energies.
- **Report pooled R²** for family-out, not the mean of per-family R².
- **Never quote the random-split site-aware figure** (R² 0.90 with default
  XGBoost, 0.82 Ridge) as the result — the result is the family-out number.
