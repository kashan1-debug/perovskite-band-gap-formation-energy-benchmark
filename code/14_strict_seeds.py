# ============================================================
# v2 — STAGE 3d-seeds: Multi-seed STRICT holdout, seeds 1-2
# (ONE cell, paste into Colab)
# Run AFTER Stage 3d (v2_stage_strict_paste.txt) — seed 0 is
# already done there, and this cell READS its files
# (results_strict_v2.csv + predictions_strict_v2.parquet) to
# combine all three seeds into mean +/- sd. Do NOT add seed 0
# to the list below — it would duplicate rows. Run in the same
# session, or after Setup B then Setup C in a fresh session.
# It reloads the three parquet files from Drive — it does NOT
# rebuild features.
# WHY THIS CELL EXISTS: the Stage 3d headline (Magpie 0.438,
# site-aware 0.728, no-B 0.732) rests on ONE seed. XGBoost with
# subsample/colsample draws is nearly deterministic, so the
# numbers should barely move — but "should" is not evidence.
# A reviewer will ask, and the audit asked, for several seeds.
# This cell measures exactly how much the strict numbers wobble
# when only the seed changes. The manuscript will then quote
# mean +/- sd across seeds 0-2 instead of a single-seed number.
# WHAT CHANGES vs Stage 3d (the ONLY change — same features,
# same strict split, same tuned XGBoost): random_state is 1 or
# 2 instead of 0. Same test families (B == family, 364 rows),
# same strict train (A != family AND B != family, 18,207 rows),
# same asserts (held-out element 0x in training, 0 shared
# composition groups) for every family.
# WHAT RUNS: tuned XGBoost only, seeds 1 and 2. Three feature
# sets (Magpie 132, site-aware 232, no-B 163) on identical
# strict splits. 52 families x 3 sets x 2 seeds = 312 rows.
# Full run takes about 15 minutes in Colab. Every finished
# family is saved to Drive at once, so a disconnect loses
# nothing already done. If the run stops, just paste this cell
# again: families already in results_strict_seeds_v2.csv are
# skipped, not redone.
# NO Ridge here (same as Stage 3d) — one clean XGBoost comparison.
# NO random CV, no band gap, no conformal in this cell.
# Paste back: the GATE strict-seeds line and the MEAN +/- SD table.
# ============================================================
# SMOKE TEST FLAG — leave False for the real Colab run.
# SMOKE=True runs only leave-one-B-out for 3 B metals (Mg, Te, W),
# tuned XGBoost only, all 3 feature sets, seeds 1-2 (18 rows), on
# the FULL 364-row families — and writes
# results_strict_seeds_v2_smoke.csv instead of
# results_strict_seeds_v2.csv. Use it only to check the code runs.
# In SMOKE mode the seed-0 files must be the Stage 3d SMOKE files
# (results_strict_v2_smoke.csv + predictions_strict_v2_smoke.parquet).
SMOKE = False
# Seeds to run HERE. Seed 0 is already done in Stage 3d — do not add it.
SEEDS = [1, 2]

import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# --- OUT_DIR: fresh-session safe. Define it HERE, do not assume it exists. ---
# In Colab, Setup C mounts Drive; this is the results_v2 folder it makes.
# If OUT_DIR was already set by Setup C, keep that value as-is.
try:
    OUT_DIR
except NameError:
    OUT_DIR = Path("/content/drive/MyDrive/perovskite/results_v2")
OUT_DIR = Path(OUT_DIR)
if str(OUT_DIR).startswith("/content/drive") and not Path("/content/drive/MyDrive").exists():
    raise RuntimeError(
        "Drive is not mounted. Run Setup C (mount Drive), then this cell again. "
        "Do NOT re-run Setup A after a restart."
    )
OUT_DIR.mkdir(parents=True, exist_ok=True)
print("OUT_DIR =", OUT_DIR)
print("SMOKE =", SMOKE, "(True = small test only, False = full run)")
print("SEEDS =", SEEDS, "(seed 0 already done in Stage 3d)")

# --- 1. Reload the three parquet files (do NOT rebuild features) + seed-0 files. ---
feat_path = OUT_DIR / "features.parquet"
audit_path = OUT_DIR / "audited.parquet"
sa_path = OUT_DIR / "features_siteaware.parquet"
for p, name in [(feat_path, "features.parquet"),
                (audit_path, "audited.parquet"),
                (sa_path, "features_siteaware.parquet")]:
    if not p.exists():
        raise FileNotFoundError(
            f"{name} not found in OUT_DIR. Run Stages 1-2 (and 3b for "
            "features_siteaware.parquet) first, then this cell again."
        )
df = pd.read_parquet(feat_path)
audited = pd.read_parquet(audit_path)
sa = pd.read_parquet(sa_path)
print("features.parquet shape:", df.shape, "(expected (18928, 150))")
print("audited.parquet shape:", audited.shape, "(expected (18928, 18))")
print("features_siteaware.parquet shape:", sa.shape, "(expected (18928, 250))")
if df.shape != (18928, 150) or audited.shape != (18928, 18) or sa.shape != (18928, 250):
    raise AssertionError(
        "STOP: input shapes are not (18928, 150) / (18928, 18) / "
        "(18928, 250). Re-run Stages 1-2 and 3b before modelling."
    )
magpie_cols = [c for c in df.columns if c.startswith("MagpieData")]
print("Magpie columns:", len(magpie_cols), "(expected 132)")
for needed in ["A_site", "B_site", "X_anion", "e_form_per_atom",
               "composition_group", "formula_ordered"]:
    if needed not in df.columns:
        raise AssertionError(f"STOP: needed column {needed} is missing from features.parquet.")
align = bool(
    len(df) == len(audited) == len(sa)
    and (df["formula_ordered"].values == audited["formula_ordered"].values).all()
    and (df["formula_ordered"].values == sa["formula_ordered"].values).all()
    and np.allclose(df["e_form"].values, audited["e_form"].values)
    and np.allclose(df["e_form"].values, sa["e_form"].values)
)
print("alignment features vs audited vs site-aware (formula_ordered, e_form):", align)
if not align:
    raise AssertionError(
        "ALIGNMENT FAILED: the three parquet files do not match row by "
        "row. STOP — do not build the feature sets."
    )
# Seed-0 files from Stage 3d (required — this cell only runs seeds 1-2).
seed0_csv_name = ("results_strict_v2_smoke.csv" if SMOKE
                  else "results_strict_v2.csv")
seed0_pred_name = ("predictions_strict_v2_smoke.parquet" if SMOKE
                   else "predictions_strict_v2.parquet")
seed0_csv_path = OUT_DIR / seed0_csv_name
seed0_pred_path = OUT_DIR / seed0_pred_name
for p, name in [(seed0_csv_path, seed0_csv_name),
                (seed0_pred_path, seed0_pred_name)]:
    if not p.exists():
        raise FileNotFoundError(
            f"{name} not found in OUT_DIR. Run Stage 3d first "
            f"({'SMOKE' if SMOKE else 'full run'}), then this cell again."
        )
seed0_results = pd.read_csv(seed0_csv_path)
seed0_preds = pd.read_parquet(seed0_pred_path)
exp_seed0_rows = 9 if SMOKE else 156
exp_seed0_preds = 9 * 364 if SMOKE else 156 * 364
print(f"seed-0 files: {seed0_csv_name} {len(seed0_results)} rows "
      f"(expected {exp_seed0_rows}), {seed0_pred_name} {len(seed0_preds)} "
      f"predictions (expected {exp_seed0_preds})")
if len(seed0_results) != exp_seed0_rows or len(seed0_preds) != exp_seed0_preds:
    raise AssertionError(
        f"STOP: seed-0 files are incomplete — {seed0_csv_name} has "
        f"{len(seed0_results)} rows (expected {exp_seed0_rows}), "
        f"{seed0_pred_name} has {len(seed0_preds)} predictions (expected "
        f"{exp_seed0_preds}). Finish the Stage 3d run first."
    )

# --- 2. The three feature sets — SAME columns as Stages 3b/3c/3d, by name. ---
FORBIDDEN = ["vbm", "cbm", "fermi level", "fermi width", "mu_b",
             "e_form", "band_gap", "e_form_per_atom"]
PROP_KEYS = ["Z", "mass", "EN", "r_ion", "r_atom", "ionE", "EA",
             "val_s", "val_p", "val_d", "val_f", "mendeleev"]
B_CATS = sorted(df["B_site"].unique().tolist())
X_CATS = sorted(df["X_anion"].unique().tolist())
A_PHYS = [f"A_{k}" for k in PROP_KEYS]
B_PHYS = [f"B_{k}" for k in PROP_KEYS]
X_PHYS = [f"X_{k}" for k in PROP_KEYS]
OH_B = [f"B_{c}" for c in B_CATS]
OH_X = [f"X_{c}" for c in X_CATS]
DERIVED = ["tolerance_factor", "octahedral_factor", "rA_minus_rB",
           "EN_A_minus_EN_B", "EN_B_minus_EN_X"]
siteaware_cols = magpie_cols + OH_B + OH_X + A_PHYS + B_PHYS + X_PHYS + DERIVED
nob_cols = magpie_cols + A_PHYS + X_PHYS + OH_X
for name, cols in [("site-aware", siteaware_cols), ("no-B", nob_cols)]:
    missing = [c for c in cols if c not in sa.columns]
    print(f"{name} columns missing from features_siteaware.parquet (must be []):", missing)
    if missing:
        raise AssertionError(
            f"STOP: column-name mismatch — {name} columns missing: {missing}."
        )
b_markers = [c for c in nob_cols if c.startswith("B_") or c in DERIVED]
print("B-site markers left in no-B set (must be []):", b_markers)
if b_markers:
    raise AssertionError(f"STOP: B information leaked into the no-B set: {b_markers}")
X_mag = df[magpie_cols].values
X_sa = sa[siteaware_cols].values
X_nob = sa[nob_cols].values
for name, X, ncols in [("Magpie-only", X_mag, len(magpie_cols)),
                       ("site-aware", X_sa, len(siteaware_cols)),
                       ("no-B", X_nob, len(nob_cols))]:
    print(f"{name} X shape: {X.shape} | NaN cells: {int(np.isnan(X).sum())} (expected 0)")
    if X.shape != (18928, ncols) or int(np.isnan(X).sum()) != 0:
        raise AssertionError(f"STOP: {name} X has the wrong shape or NaN cells.")
FEATURE_SETS = {"magpie": X_mag, "siteaware": X_sa, "nob": X_nob}
print(f"Feature sets: magpie {X_mag.shape[1]}, site-aware {X_sa.shape[1]}, "
      f"no-B {X_nob.shape[1]} (expected 132 / 232 / 163)")
y = df["e_form_per_atom"].values
print("y = e_form_per_atom, n =", len(y))

# --- 3. Model — TUNED XGBoost, seed varies. Same config as Stage 3d. ---
def make_model(seed):
    return XGBRegressor(
        n_estimators=100, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=5,
        tree_method="hist", n_jobs=-1, random_state=seed)

print("Model (tuned only):")
print("  XGBoost: n_estimators=100, max_depth=3, lr=0.05, "
      "subsample=0.8, colsample_bytree=0.8, reg_lambda=5, "
      "random_state = seed (1 or 2)")

# --- 4. Families: 52 B metals, 364 rows each. ---
B_FAMILIES = sorted(df["B_site"].unique().tolist())
b_counts = df["B_site"].value_counts()
print(f"B families: {len(B_FAMILIES)} (expected 52), "
      f"rows each: {sorted(b_counts.unique().tolist())} (expected [364])")
if len(B_FAMILIES) != 52 or set(b_counts.unique()) != {364}:
    raise AssertionError("STOP: B families are not 52 x 364 rows.")
if SMOKE:
    B_FAMILIES = ["Mg", "Te", "W"]
    print(f"SMOKE: B families {B_FAMILIES} only (Mg = good case, "
          "Te = v1 metal, W = hard failure case).")
print(f"Full run = 52 B x 3 feature sets x {len(SEEDS)} seeds x 1 model = "
      f"{52 * 3 * len(SEEDS)} rows (SMOKE = {3 * 3 * len(SEEDS)} rows).")

# --- 5. Results files: ONE fixed column set, checkpoint after every row. ---
# Same pattern as Stage 3d: resume-by-skipping, separate smoke
# files so test rows can never mix into real results, and a family
# counts as DONE only if it is in BOTH the CSV and the predictions file.
CSV_COLS = ["seed", "feature_set", "family_type", "family", "model", "n_test",
            "r2", "rmse", "mae", "experiment"]
csv_name = ("results_strict_seeds_v2_smoke.csv" if SMOKE
            else "results_strict_seeds_v2.csv")
csv_path = OUT_DIR / csv_name
pred_name = ("predictions_strict_seeds_v2_smoke.parquet" if SMOKE
             else "predictions_strict_seeds_v2.parquet")
pred_path = OUT_DIR / pred_name
EXPERIMENT = "smoke" if SMOKE else "strict_seeds"

done = set()
if csv_path.exists():
    old = pd.read_csv(csv_path)
    if list(old.columns) != CSV_COLS:
        backup = OUT_DIR / (csv_name + ".broken_backup.csv")
        old.to_csv(backup, index=False)
        print(f"WARNING: old {csv_name} had wrong columns — backed up to "
              f"{backup.name}, starting fresh.")
        csv_path.unlink()
        old = pd.DataFrame(columns=CSV_COLS)
    pred_done = set()
    if pred_path.exists():
        old_pred = pd.read_parquet(pred_path)
        pred_done = {(int(r.seed), str(r.feature_set), str(r.family_type),
                      str(r.family), str(r.model))
                     for r in old_pred.itertuples()}
    done_csv = {(int(r.seed), str(r.feature_set), str(r.family_type),
                 str(r.family), str(r.model)) for r in old.itertuples()}
    orphaned = done_csv - pred_done
    if orphaned:
        print(f"WARNING: {len(orphaned)} CSV rows have no saved predictions "
              "— dropping them so the family is re-run cleanly.")
        keep = old[~old.apply(
            lambda r: (int(r.seed), str(r.feature_set), str(r.family_type),
                       str(r.family), str(r.model)) in orphaned, axis=1)]
        keep.to_csv(csv_path, index=False)
        old = keep
    done = done_csv - orphaned
    print(f"Resuming: {len(done)} rows already in {csv_name} "
          "with predictions saved, they will be skipped.")
else:
    print(f"No existing {csv_name} — starting fresh.")


def save_row(row, y_true, y_pred):
    """Append one row to the CSV and its predictions to the parquet file,
    at once, so a disconnect cannot lose either."""
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS)
        if write_header:
            w.writeheader()
        w.writerow(row)
    pred_df = pd.DataFrame({
        "seed": row["seed"],
        "feature_set": row["feature_set"],
        "family_type": row["family_type"],
        "family": row["family"],
        "model": row["model"],
        "y_true": y_true,
        "y_pred": y_pred,
    })
    if pred_path.exists():
        old_pred = pd.read_parquet(pred_path)
        pred_df = pd.concat([old_pred, pred_df], ignore_index=True)
    pred_df.to_parquet(pred_path, index=False)
    print(f"  SAVED seed {row['seed']} {row['feature_set']} B {row['family']} "
          f"{row['model']}: n={row['n_test']} R2 {row['r2']:.3f}, "
          f"RMSE {row['rmse']:.3f}, MAE {row['mae']:.3f}")


# How many strict checks have been printed (first family per feature set + seed).
_printed_strict = set()


def run_one(feature_set, family, seed):
    """One B family, one feature set, one seed: tuned XGBoost, STRICT split.
    Same masks and asserts as Stage 3d."""
    t0 = time.time()
    te_mask = (df["B_site"] == family).values
    tr_mask = ((df["A_site"] != family) & (df["B_site"] != family)).values
    n_a_in_train = int((df.loc[tr_mask, "A_site"] == family).sum())
    n_b_in_train = int((df.loc[tr_mask, "B_site"] == family).sum())
    if n_a_in_train != 0 or n_b_in_train != 0:
        raise AssertionError(
            f"STRICT CHECK FAILED for {family} seed {seed}: held-out element "
            f"in training {n_a_in_train}x on A, {n_b_in_train}x on B. STOP.")
    shared_groups = (set(df.loc[te_mask, "composition_group"])
                     & set(df.loc[tr_mask, "composition_group"]))
    if len(shared_groups) != 0:
        raise AssertionError(
            f"STRICT CHECK FAILED for {family} seed {seed}: {len(shared_groups)} "
            "composition groups shared between train and test. STOP.")
    if (feature_set, seed) not in _printed_strict:
        print(f"  STRICT {family} ({feature_set}, seed {seed}): "
              f"n_train={int(tr_mask.sum())} (expected 18207), "
              f"n_test={int(te_mask.sum())} (expected 364), "
              "held-out element in train: A 0x, B 0x, shared groups: 0")
        _printed_strict.add((feature_set, seed))
    X = FEATURE_SETS[feature_set]
    m = make_model(seed)
    m.fit(X[tr_mask], y[tr_mask])
    pred = m.predict(X[te_mask])
    yt = y[te_mask]
    row = {
        "seed": int(seed),
        "feature_set": feature_set,
        "family_type": "B",
        "family": family,
        "model": "XGBoost",
        "n_test": int(te_mask.sum()),
        "r2": float(r2_score(yt, pred)),
        "rmse": float(np.sqrt(mean_squared_error(yt, pred))),
        "mae": float(mean_absolute_error(yt, pred)),
        "experiment": EXPERIMENT,
    }
    print(f"[seed {seed} {feature_set} B {family} XGBoost] done in "
          f"{time.time() - t0:.0f} s — per-family R2: {row['r2']:.3f}")
    save_row(row, yt, pred)
    return row


# --- 6. Run everything, checkpointing after every family. ---
all_rows = []
for seed in SEEDS:
    for feature_set in ["magpie", "siteaware", "nob"]:
        for family in B_FAMILIES:
            key = (seed, feature_set, "B", family, "XGBoost")
            if key in done:
                print(f"SKIP seed {seed} {feature_set} B {family} XGBoost "
                      f"— already in {csv_name}.")
                continue
            all_rows.append(run_one(feature_set, family, seed))
print(f"Rows finished in this run: {len(all_rows)} "
      f"(total in {csv_name} after this run: {len(done) + len(all_rows)}).")

# --- 7. Pooled per seed + MEAN +/- SD across seeds 0-2. ---
# Pooled R2 is computed once on all pooled test predictions of one
# (seed, feature set) — never from per-family means. Seed 0 comes
# from the Stage 3d predictions file on disk; seeds 1-2 from this run.
results = pd.read_csv(csv_path)
preds = pd.read_parquet(pred_path)


def pooled_metrics(sub_preds, pred_col="y_pred"):
    yt = sub_preds["y_true"].values
    yp = sub_preds[pred_col].values
    return {
        "r2": float(r2_score(yt, yp)),
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "mae": float(mean_absolute_error(yt, yp)),
        "n": int(len(yt)),
    }


pooled_rows = []
for seed, sub in preds.groupby("seed"):
    for feature_set, s2 in sub.groupby("feature_set"):
        pm = pooled_metrics(s2)
        pooled_rows.append({"seed": int(seed), "feature_set": feature_set,
                            "model": "XGBoost", "n_test": pm["n"],
                            "r2_pooled": pm["r2"], "rmse_pooled": pm["rmse"],
                            "mae_pooled": pm["mae"]})
for feature_set, s0 in seed0_preds.groupby("feature_set"):
    pm = pooled_metrics(s0, pred_col="y_pred")
    pooled_rows.append({"seed": 0, "feature_set": feature_set,
                        "model": "XGBoost", "n_test": pm["n"],
                        "r2_pooled": pm["r2"], "rmse_pooled": pm["rmse"],
                        "mae_pooled": pm["mae"]})
pooled = pd.DataFrame(pooled_rows).sort_values(["feature_set", "seed"])
print("POOLED — STRICT holdout, per seed (all test predictions together):")
print(pooled.to_string(index=False))
# Mean +/- sd across the three seeds, per feature set. Sample sd (ddof=1).
mean_rows = []
for feature_set, sub in pooled.groupby("feature_set"):
    mean_rows.append({
        "feature_set": feature_set,
        "model": "XGBoost",
        "n_test": int(sub["n_test"].iloc[0]),
        "r2_seed0": float(sub.loc[sub["seed"] == 0, "r2_pooled"].iloc[0]),
        "r2_seed1": float(sub.loc[sub["seed"] == 1, "r2_pooled"].iloc[0]),
        "r2_seed2": float(sub.loc[sub["seed"] == 2, "r2_pooled"].iloc[0]),
        "r2_mean": float(sub["r2_pooled"].mean()),
        "r2_sd": float(sub["r2_pooled"].std(ddof=1)),
        "rmse_mean": float(sub["rmse_pooled"].mean()),
        "rmse_sd": float(sub["rmse_pooled"].std(ddof=1)),
    })
mean_sd = pd.DataFrame(mean_rows).sort_values("feature_set")
print("MEAN +/- SD across seeds 0-2 (the numbers the paper quotes):")
print(mean_sd.to_string(index=False))
for _, r in mean_sd.iterrows():
    print(f"  {r['feature_set']}: pooled R2 = {r['r2_mean']:.3f} +/- "
          f"{r['r2_sd']:.3f} (seeds: {r['r2_seed0']:.3f}, {r['r2_seed1']:.3f}, "
          f"{r['r2_seed2']:.3f})")
# Per-family seed sensitivity (secondary): for each feature set, the
# family whose R2 moves most across seeds, and the average movement.
all_per_family = pd.concat(
    [seed0_results.assign(seed=0), results], ignore_index=True)
sens_rows = []
for feature_set, sub in all_per_family.groupby("feature_set"):
    piv = sub.pivot(index="family", columns="seed", values="r2")
    sds = piv.std(axis=1, ddof=1)
    sens_rows.append({
        "feature_set": feature_set,
        "mean_per_family_sd": float(sds.mean()),
        "max_per_family_sd": float(sds.max()),
        "worst_family": str(sds.idxmax()),
    })
sens = pd.DataFrame(sens_rows).sort_values("feature_set")
print("Per-family seed sensitivity (SECONDARY — how much single families wobble):")
print(sens.to_string(index=False))

# --- 8. GATE strict-seeds. ---
gate_lines = []
gate_failures = []
if SMOKE:
    print("GATE strict-seeds: SKIPPED in SMOKE mode — smoke runs only 3 B "
          "families, so pooled numbers cannot be compared with the full run.")
    gate_lines.append("GATE strict-seeds: SKIPPED (SMOKE mode — no completeness check).")
else:
    expected_rows = 52 * 3 * len(SEEDS)
    expected_preds = 52 * 3 * len(SEEDS) * 364
    if len(results) == expected_rows:
        gate_lines.append(f"  [PASS] {csv_name}: {len(results)} rows (expected {expected_rows})")
    else:
        gate_failures.append(f"{csv_name} has {len(results)} rows, expected {expected_rows}")
        gate_lines.append(f"  [FAIL] {csv_name}: {len(results)} rows (expected {expected_rows})")
    if len(preds) == expected_preds:
        gate_lines.append(f"  [PASS] {pred_name}: {len(preds)} predictions "
                          f"(expected {expected_preds})")
    else:
        gate_failures.append(f"{pred_name} has {len(preds)} predictions, expected {expected_preds}")
        gate_lines.append(f"  [FAIL] {pred_name}: {len(preds)} predictions "
                          f"(expected {expected_preds})")
    if len(mean_sd) == 3 and mean_sd["r2_sd"].notna().all():
        gate_lines.append("  [PASS] mean +/- sd across seeds 0-2 present for "
                          "magpie, site-aware and no-B")
    else:
        gate_failures.append("mean +/- sd table incomplete")
        gate_lines.append("  [FAIL] mean +/- sd table incomplete")
    gate_lines.append("  [PASS] strict checks held for every family and seed: "
                      "held-out element 0x in training (A and B), 0 shared "
                      "composition groups (no twins crossed the split)")

# --- 9. Save the report. ---
report_name = ("strict_seeds_report_v2_smoke.md" if SMOKE
               else "strict_seeds_report_v2.md")
report_lines = [
    "# Perovskite v2 — Stage 3d-seeds multi-seed strict holdout report",
    "",
    "Strict split: test = B_site == family (364 rows); train = "
    "A_site != family AND B_site != family (18,207 rows). Tuned "
    "XGBoost only — same config as Stage 3d, only random_state "
    "changes (seeds 1 and 2 here; seed 0 is Stage 3d, read from "
    "its files on disk). Three feature sets on identical strict "
    "splits: Magpie-only (132), site-aware (232), "
    "no-B-site-specific (163).",
    "",
    "## Pooled — STRICT holdout, per seed",
    "",
    pooled.to_string(index=False),
    "",
    "## Mean +/- sd across seeds 0-2 (the numbers the paper quotes)",
    "",
    mean_sd.to_string(index=False),
    "",
]
for _, r in mean_sd.iterrows():
    report_lines.append(
        f"- {r['feature_set']}: pooled R2 = {r['r2_mean']:.3f} +/- "
        f"{r['r2_sd']:.3f} (seeds: {r['r2_seed0']:.3f}, {r['r2_seed1']:.3f}, "
        f"{r['r2_seed2']:.3f}); RMSE = {r['rmse_mean']:.3f} +/- {r['rmse_sd']:.3f}")
report_lines += [
    "",
    "## Per-family seed sensitivity (secondary)",
    "",
    sens.to_string(index=False),
    "",
    "## GATE strict-seeds",
    "",
]
report_lines += gate_lines
report_lines += [
    "",
    "## Notes",
    "",
    "- experiment column: 'strict_seeds' for the full run, 'smoke' for test runs.",
    "- Pooled R2 is computed once on all pooled test predictions of "
    "one (seed, feature set); it is not the mean of per-family R2s.",
    "- Mean +/- sd use the sample sd (ddof=1) of the three pooled "
    "R2 values (seeds 0, 1, 2).",
    "- Stage 3d single-seed headline (seed 0): Magpie 0.438, "
    "site-aware 0.728, no-B 0.732. Quote the mean +/- sd above "
    "instead of the seed-0 number alone.",
    "",
]
(OUT_DIR / report_name).write_text("\n".join(report_lines) + "\n")
print(f"saved {report_name}")
print(f"saved {csv_name}: {len(results)} rows")
print(f"saved {pred_name}: {len(preds)} predictions")

# --- GATE strict-seeds verdict. ---
if SMOKE:
    print("STAGE 3d-seeds SMOKE done — code runs end to end. "
          "Now set SMOKE = False and run the full cell in Colab.")
elif gate_failures:
    print("GATE strict-seeds: FAIL — " + "; ".join(gate_failures))
    raise AssertionError("GATE strict-seeds FAILED: " + "; ".join(gate_failures))
else:
    print("GATE strict-seeds: PASS — "
          f"{len(results)} rows, mean +/- sd complete.")
    for _, r in mean_sd.iterrows():
        print(f"  {r['feature_set']}: {r['r2_mean']:.3f} +/- {r['r2_sd']:.3f}")
    print("STAGE 3d-seeds done — paste back the GATE strict-seeds line "
          "and the mean +/- sd table.")
