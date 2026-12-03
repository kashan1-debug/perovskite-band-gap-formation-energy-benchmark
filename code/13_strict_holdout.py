# ============================================================
# v2 — STAGE 3d: STRICT unseen-element holdout (ONE cell, paste into Colab)
# Run AFTER Stages 3b and 3c (site-aware 0.733 and no-B 0.683 are
# the numbers this cell re-tests). It does NOT need Stages 4-8,
# only features.parquet + audited.parquet +
# features_siteaware.parquet from Stages 1-2 and 3b. Run in the
# same session, or after Setup B then Setup C in a fresh session.
# It reloads the three parquet files from Drive — it does NOT
# rebuild features.
# WHY THIS CELL EXISTS: an external audit found that the
# leave-one-B-out split in Stages 3b/3c/4 is NOT a true
# unseen-element test. The split holds out B == family but keeps
# the held-out element in training on the A site (357 rows per
# family), and 98.1% of test rows (18,564 of 18,928) have their
# A/B-swapped twin in training — same reduced formula, identical
# Magpie features. The 0.733 / 0.683 / 0.086 numbers therefore
# measure transfer to a new B-site ROLE, not to a completely
# unseen element. The 8-family diagnostic (workflow Stage 3b)
# said the gain mostly survives the strict split (0.484 -> 0.413
# on Mg/Te/W/Cr/Ni/Al/B/Re) — this cell settles it on ALL 52
# families, which is the result the paper must quote.
# WHAT CHANGES vs Stage 3b/3c (the ONLY change — same features,
# same tuned XGBoost, same seed 0, same 364-row test families):
#   test  = rows with B_site == family            (364 rows)
#   train = rows with A_site != family AND B_site != family
#           (18,207 rows: 18,928 - 364 B-rows - 357 A-rows)
# The cell ASSERTS, for every family, that the held-out element
# appears zero times in training (A or B) AND that no
# reduced-formula group (composition_group) is shared between
# train and test — the twin check. If either assert fails, the
# cell stops. That is the whole point of this stage.
# WHAT RUNS: tuned XGBoost only, seed 0 (same config as Stages
# 3b/3c/4, so strict numbers compare directly with the original
# 0.086 / 0.733 / 0.683). Three feature sets on identical strict
# splits: Magpie-only (132), site-aware (232), no-B-site-specific
# (163). 52 families x 3 sets = 156 rows. Full run takes about
# 30-45 minutes in Colab. Every finished family is saved to
# Drive at once, so a disconnect loses nothing already done. If
# the run stops, just paste this cell again: families already in
# results_strict_v2.csv are skipped, not redone.
# SEEDS: seed 0 only, on purpose — the original numbers are seed
# 0, and this cell answers "what does the strict split do to the
# headline". The multi-seed repeat (seeds 1-2) is a separate
# follow-up; it needs different output filenames so it cannot
# overwrite these files. Do NOT change random_state here.
# NO Ridge here (Ridge already failed on site-aware, -0.193) —
# one clean XGBoost comparison, same as Stage 3c.
# NO random CV, no band gap, no conformal in this cell.
# Paste back: the GATE strict line and the COMPARISON table
# (strict vs original pooled R2 per feature set).
# ============================================================
# SMOKE TEST FLAG — leave False for the real Colab run.
# SMOKE=True runs only leave-one-B-out for 3 B metals (Mg, Te, W),
# tuned XGBoost only, all 3 feature sets (9 rows), on the FULL
# 364-row families — and writes results_strict_v2_smoke.csv
# instead of results_strict_v2.csv. Use it only to check the
# code runs.
SMOKE = False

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

# --- 1. Reload the three parquet files (do NOT rebuild features). ---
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
# Row-by-row alignment between all three files.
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

# --- 2. The three feature sets — SAME columns as Stages 3b/3c, by name. ---
# No DFT columns in X, ever: vbm/cbm define the band gap directly,
# fermi level / fermi width / mu_b are DFT outputs, e_form /
# band_gap / e_form_per_atom are targets. Including any is cheating.
FORBIDDEN = ["vbm", "cbm", "fermi level", "fermi width", "mu_b",
             "e_form", "band_gap", "e_form_per_atom"]
# The 12 per-site property keys, EXACTLY as Stage 3b defined them
# (same names, same order) — so the site-aware columns are the same
# numbers Stage 3b used, taken from the saved site-aware frame.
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
# Site-aware (232): Magpie + B one-hot + X one-hot + A/B/X physics + derived.
siteaware_cols = magpie_cols + OH_B + OH_X + A_PHYS + B_PHYS + X_PHYS + DERIVED
# No-B-site-specific (163): Magpie + A physics + X physics + X one-hot.
# Everything B-related is dropped (B one-hot, B physics, all 5
# derived — every derived column is built from a B-site number).
nob_cols = magpie_cols + A_PHYS + X_PHYS + OH_X
for name, cols in [("site-aware", siteaware_cols), ("no-B", nob_cols)]:
    missing = [c for c in cols if c not in sa.columns]
    print(f"{name} columns missing from features_siteaware.parquet (must be []):", missing)
    if missing:
        raise AssertionError(
            f"STOP: column-name mismatch — {name} columns missing: {missing}. "
            "The Stage 3b column names changed; do not guess, find why."
        )
# The no-B set must contain NO B-site marker at all: any column
# starting with "B_" (B one-hot, B physics, the B_site ID itself)
# and any of the 5 derived columns (built from B-site numbers even
# though their names do not start with B_).
b_markers = [c for c in nob_cols if c.startswith("B_") or c in DERIVED]
print("B-site markers left in no-B set (must be []):", b_markers)
if b_markers:
    raise AssertionError(f"STOP: B information leaked into the no-B set: {b_markers}")
X_mag = df[magpie_cols].values
X_sa = sa[siteaware_cols].values
X_nob = sa[nob_cols].values
for name, X in [("Magpie-only", X_mag), ("site-aware", X_sa), ("no-B", X_nob)]:
    leak = [c for c in
            (magpie_cols if name == "Magpie-only" else
             siteaware_cols if name == "site-aware" else nob_cols)
            if c in FORBIDDEN]
    print(f"{name} X shape: {X.shape} | NaN cells: {int(np.isnan(X).sum())} "
          f"(expected 0) | forbidden columns: {leak} (must be [])")
    if X.shape != (18928, len(magpie_cols) if name == "Magpie-only" else
                   len(siteaware_cols) if name == "site-aware" else len(nob_cols)) \
            or int(np.isnan(X).sum()) != 0 or leak:
        raise AssertionError(f"STOP: {name} X has the wrong shape, NaN cells, or a leak.")
FEATURE_SETS = {"magpie": X_mag, "siteaware": X_sa, "nob": X_nob}
print(f"Feature sets: magpie {X_mag.shape[1]}, site-aware {X_sa.shape[1]}, "
      f"no-B {X_nob.shape[1]} (expected 132 / 232 / 163)")
y = df["e_form_per_atom"].values
print("y = e_form_per_atom, n =", len(y))

# --- 3. Model — TUNED XGBoost only, seed 0. Same config as Stages 3b/3c/4. ---
# No Ridge (it already failed on site-aware, -0.193) — one clean
# XGBoost comparison. Seed 0 on purpose: the original numbers are
# seed 0, so strict-vs-original is apples to apples.
def make_model():
    return XGBRegressor(
        n_estimators=100, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=5,
        tree_method="hist", n_jobs=-1, random_state=0)

print("Model (tuned only, seed 0):")
print("  XGBoost: n_estimators=100, max_depth=3, lr=0.05, "
      "subsample=0.8, colsample_bytree=0.8, reg_lambda=5")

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
print(f"Full run = 52 B x 3 feature sets x 1 model = 156 rows (SMOKE = 9 rows).")

# --- 5. Results files: ONE fixed column set, checkpoint after every row. ---
# Same pattern as Stages 3b/3c/4: resume-by-skipping, separate smoke
# files so test rows can never mix into real results, and a family
# counts as DONE only if it is in BOTH the CSV and the predictions file.
CSV_COLS = ["feature_set", "family_type", "family", "model", "n_test",
            "r2", "rmse", "mae", "experiment"]
csv_name = ("results_strict_v2_smoke.csv" if SMOKE
            else "results_strict_v2.csv")
csv_path = OUT_DIR / csv_name
pred_name = ("predictions_strict_v2_smoke.parquet" if SMOKE
             else "predictions_strict_v2.parquet")
pred_path = OUT_DIR / pred_name
EXPERIMENT = "smoke" if SMOKE else "strict_b_out"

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
        pred_done = {(str(r.feature_set), str(r.family_type), str(r.family), str(r.model))
                     for r in old_pred.itertuples()}
    done_csv = {(str(r.feature_set), str(r.family_type), str(r.family), str(r.model))
                for r in old.itertuples()}
    orphaned = done_csv - pred_done
    if orphaned:
        print(f"WARNING: {len(orphaned)} CSV rows have no saved predictions "
              "— dropping them so the family is re-run cleanly.")
        keep = old[~old.apply(
            lambda r: (str(r.feature_set), str(r.family_type), str(r.family), str(r.model))
            in orphaned, axis=1)]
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
    print(f"  SAVED {row['feature_set']} B {row['family']} {row['model']}: "
          f"n={row['n_test']} R2 {row['r2']:.3f}, "
          f"RMSE {row['rmse']:.3f}, MAE {row['mae']:.3f}")


# How many strict checks have been printed (first family per feature set only).
_printed_strict = set()


def run_one(feature_set, family):
    """One B family, one feature set, tuned XGBoost, STRICT split:
    test = B_site == family (364 rows); train = A_site != family AND
    B_site != family (18,207 rows). Asserts, for every family, that
    the held-out element appears zero times in training and that no
    reduced-formula group is shared between train and test."""
    t0 = time.time()
    te_mask = (df["B_site"] == family).values
    tr_mask = ((df["A_site"] != family) & (df["B_site"] != family)).values
    # STRICT CHECK 1: the held-out element must be absent from training
    # on BOTH sites. Under the old split it appeared 357 times on A.
    n_a_in_train = int((df.loc[tr_mask, "A_site"] == family).sum())
    n_b_in_train = int((df.loc[tr_mask, "B_site"] == family).sum())
    if n_a_in_train != 0 or n_b_in_train != 0:
        raise AssertionError(
            f"STRICT CHECK FAILED for {family}: held-out element in "
            f"training {n_a_in_train}x on A, {n_b_in_train}x on B. STOP.")
    # STRICT CHECK 2: no reduced-formula group shared between train
    # and test. A shared group would be an A/B-swapped twin (or the
    # same composition) crossing the split. Under the old split,
    # 357 of 364 test rows per family had their twin in training.
    shared_groups = (set(df.loc[te_mask, "composition_group"])
                     & set(df.loc[tr_mask, "composition_group"]))
    if len(shared_groups) != 0:
        raise AssertionError(
            f"STRICT CHECK FAILED for {family}: {len(shared_groups)} "
            f"composition groups shared between train and test. STOP.")
    if feature_set not in _printed_strict:
        print(f"  STRICT {family} ({feature_set}): n_train={int(tr_mask.sum())} "
              f"(expected 18207), n_test={int(te_mask.sum())} (expected 364), "
              f"held-out element in train: A 0x, B 0x, shared groups: 0")
        _printed_strict.add(feature_set)
    X = FEATURE_SETS[feature_set]
    m = make_model()
    m.fit(X[tr_mask], y[tr_mask])
    pred = m.predict(X[te_mask])
    yt = y[te_mask]
    row = {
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
    print(f"[{feature_set} B {family} XGBoost] done in {time.time() - t0:.0f} s — "
          f"per-family R2: {row['r2']:.3f}")
    save_row(row, yt, pred)
    return row


# --- 6. Run everything, checkpointing after every family. ---
all_rows = []
for feature_set in ["magpie", "siteaware", "nob"]:
    for family in B_FAMILIES:
        key = (feature_set, "B", family, "XGBoost")
        if key in done:
            print(f"SKIP {feature_set} B {family} XGBoost — already in {csv_name}.")
            continue
        all_rows.append(run_one(feature_set, family))
print(f"Rows finished in this run: {len(all_rows)} "
      f"(total in {csv_name} after this run: {len(done) + len(all_rows)}).")

# --- 7. Pooled headline per feature set + per-family summaries. ---
# POOLED is the headline: concatenate ALL test predictions for one
# feature set and compute R2 / RMSE / MAE once on the pooled
# predictions. It is NOT the mean of the per-family R2s.
results = pd.read_csv(csv_path)
preds = pd.read_parquet(pred_path)


def pooled_metrics(sub_preds):
    """R2 / RMSE / MAE computed once on pooled predictions."""
    yt = sub_preds["y_true"].values
    yp = sub_preds["y_pred"].values
    return {
        "r2": float(r2_score(yt, yp)),
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "mae": float(mean_absolute_error(yt, yp)),
        "n": int(len(yt)),
    }


pooled_rows = []
for feature_set, sub in preds.groupby("feature_set"):
    pm = pooled_metrics(sub)
    pooled_rows.append({
        "feature_set": feature_set,
        "model": "XGBoost",
        "n_test": pm["n"],
        "r2_pooled": pm["r2"],
        "rmse_pooled": pm["rmse"],
        "mae_pooled": pm["mae"],
    })
pooled = pd.DataFrame(pooled_rows).sort_values("feature_set")
print("POOLED headline — STRICT holdout (all test predictions together, per feature set):")
print(pooled.to_string(index=False))
summary_rows = []
for feature_set, sub in results.groupby("feature_set"):
    summary_rows.append({
        "feature_set": feature_set,
        "model": "XGBoost",
        "mean_r2": float(sub["r2"].mean()),
        "median_r2": float(sub["r2"].median()),
        "min_r2": float(sub["r2"].min()),
        "max_r2": float(sub["r2"].max()),
        "worst_family": str(sub.loc[sub["r2"].idxmin(), "family"]),
        "best_family": str(sub.loc[sub["r2"].idxmax(), "family"]),
    })
summary = pd.DataFrame(summary_rows).sort_values("feature_set")
print("Per-family R2 summary (SECONDARY — context only, never the headline):")
print(summary.to_string(index=False))

# --- 8. COMPARISON — strict vs ORIGINAL B-out, every number read from disk. ---
# Original pooled XGBoost values come from the Stage 3b/3c/4
# predictions files on disk (same families, same model, old split).
# If a file is missing (e.g. smoke mode), fall back to the typed
# reference values from the Stage 3b/3c reports — clearly labelled
# as typed, never silently mixed with read values.
TYPED_REF = {"magpie": 0.086, "siteaware": 0.733, "nob": 0.683}


def _pooled_from_pred_file(path, feature_set, model="XGBoost"):
    """Pooled R2/RMSE/MAE for one feature_set in a predictions file."""
    if not path.exists():
        return None, f"{path.name} not found"
    p = pd.read_parquet(path)
    sub = p[(p["feature_set"] == feature_set) & (p["model"] == model)]
    if len(sub) == 0:
        return None, f"no {feature_set}/{model} rows in {path.name}"
    return pooled_metrics(sub), f"{path.name}"


sa_pred_name = ("predictions_siteaware_v2_smoke.parquet" if SMOKE
                else "predictions_siteaware_v2.parquet")
sa_pred_path = OUT_DIR / sa_pred_name
nob_pred_name = ("predictions_siteaware_nob_v2_smoke.parquet" if SMOKE
                 else "predictions_siteaware_nob_v2.parquet")
nob_pred_path = OUT_DIR / nob_pred_name
f4_pred_name = ("predictions_family_v2_smoke.parquet" if SMOKE
                else "predictions_family_v2.parquet")
f4_pred_path = OUT_DIR / f4_pred_name

orig = {}
orig_src = {}
for fs, path in [("magpie", sa_pred_path), ("siteaware", sa_pred_path),
                 ("nob", nob_pred_path)]:
    pm, src = _pooled_from_pred_file(path, fs)
    if pm is None and fs == "magpie":
        # Fall back to the Stage 4 predictions file for Magpie-only.
        if f4_pred_path.exists():
            p4 = pd.read_parquet(f4_pred_path)
            sub4 = p4[(p4["family_type"] == "B") & (p4["model"] == "XGBoost")]
            if len(sub4) > 0:
                pm = pooled_metrics(sub4)
                src = f4_pred_path.name + " (Stage 4, B-out XGBoost)"
    if pm is not None:
        orig[fs] = pm["r2"]
        orig_src[fs] = f"read from {src}"
    else:
        orig[fs] = TYPED_REF[fs]
        orig_src[fs] = (f"TYPED reference {TYPED_REF[fs]:.3f} "
                        f"(Stages 3b/3c reports — {src})")
comp_rows = []
for _, r in pooled.iterrows():
    fs = r["feature_set"]
    comp_rows.append({
        "feature_set": fs,
        "model": "XGBoost",
        "n_test": int(r["n_test"]),
        "r2_strict": float(r["r2_pooled"]),
        "r2_original": float(orig[fs]),
        "delta": float(r["r2_pooled"] - orig[fs]),
        "rmse_strict": float(r["rmse_pooled"]),
    })
comparison = pd.DataFrame(comp_rows).sort_values("feature_set")
print("COMPARISON — pooled B-out XGBoost R2, strict vs original (same model, same seed):")
print(comparison.to_string(index=False))
for fs in ["magpie", "siteaware", "nob"]:
    print(f"  source ({fs} original): {orig_src[fs]}")
# Which strict result is best, and what the strict split cost each set.
best_row = comparison.loc[comparison["r2_strict"].idxmax()]
print(f"Best STRICT pooled B-out XGBoost: {best_row['feature_set']} "
      f"R2={best_row['r2_strict']:.3f} (RMSE={best_row['rmse_strict']:.3f})")
for _, r in comparison.iterrows():
    print(f"  {r['feature_set']}: strict {r['r2_strict']:.3f} vs original "
          f"{r['r2_original']:.3f} (delta {r['delta']:+.3f})")

# --- 9. GATE strict — files complete + comparison table present. ---
# This gate does NOT judge pass/fail on the score itself — the score
# decides the paper's claim (see the comparison table), so the gate
# only checks the run is complete, the strict checks held for every
# family, and the comparison is real.
gate_lines = []
gate_failures = []
if SMOKE:
    print("GATE strict: SKIPPED in SMOKE mode — smoke runs only 3 B "
          "families, so pooled numbers cannot be compared with the full run.")
    gate_lines.append("GATE strict: SKIPPED (SMOKE mode — no completeness check).")
else:
    expected_rows = 52 * 3
    expected_preds = 52 * 3 * 364
    if len(results) == expected_rows:
        gate_lines.append(f"  [PASS] {csv_name}: {len(results)} rows (expected {expected_rows})")
    else:
        gate_failures.append(f"{csv_name} has {len(results)} rows, expected {expected_rows}")
        gate_lines.append(f"  [FAIL] {csv_name}: {len(results)} rows (expected {expected_rows})")
    if len(preds) == expected_preds:
        gate_lines.append(f"  [PASS] {pred_name}: {len(preds)} predictions (expected {expected_preds})")
    else:
        gate_failures.append(f"{pred_name} has {len(preds)} predictions, expected {expected_preds}")
        gate_lines.append(f"  [FAIL] {pred_name}: {len(preds)} predictions (expected {expected_preds})")
    if len(comparison) == 3:
        gate_lines.append("  [PASS] comparison table present: strict vs original "
                          "pooled R2 for magpie, site-aware and no-B")
    else:
        gate_failures.append("comparison table incomplete")
        gate_lines.append("  [FAIL] comparison table incomplete")
    gate_lines.append("  [PASS] strict checks held for every family: held-out "
                      "element 0x in training (A and B), 0 shared "
                      "composition groups (no twins crossed the split)")

# --- 10. Save the Stage 3d report. ---
report_name = ("strict_report_v2_smoke.md" if SMOKE
               else "strict_report_v2.md")
report_lines = [
    "# Perovskite v2 — Stage 3d strict unseen-element holdout report",
    "",
    "Strict split: test = B_site == family (364 rows); train = "
    "A_site != family AND B_site != family (18,207 rows). Tuned "
    "XGBoost only, seed 0 — same config as Stages 3b/3c/4, so "
    "strict-vs-original is apples to apples. Three feature sets on "
    "identical strict splits: Magpie-only (132), site-aware (232), "
    "no-B-site-specific (163).",
    "",
    "Why: the old B-out split kept the held-out element in training "
    "on the A site (357 rows per family) and 98.1% of test rows had "
    "their A/B-swapped twin in training. The old numbers (Magpie "
    "0.086, site-aware 0.733, no-B 0.683) measure transfer to a new "
    "B-site role, not to a completely unseen element. This stage is "
    "the number the paper must quote.",
    "",
    "## Pooled headline — STRICT holdout",
    "",
    pooled.to_string(index=False),
    "",
    "## Per-family R2 summary (secondary — context only)",
    "",
    summary.to_string(index=False),
    "",
    "## Comparison — strict vs original B-out (pooled XGBoost R2)",
    "",
    comparison.to_string(index=False),
    "",
]
for fs in ["magpie", "siteaware", "nob"]:
    report_lines.append(f"- source ({fs} original): {orig_src[fs]}")
report_lines += [
    "",
    "## GATE strict",
    "",
]
report_lines += gate_lines
report_lines += [
    "",
    "## Notes",
    "",
    "- experiment column: 'strict_b_out' for the full run, 'smoke' for test runs.",
    "- Pooled R2 is computed once on all pooled test predictions; "
    "it is not the mean of per-family R2s.",
    "- The 8-family diagnostic (Mg/Te/W/Cr/Ni/Al/B/Re, workflow "
    "Stage 3b) gave strict 0.413 vs original 0.484 on those 8 "
    "families only. Do NOT quote the diagnostic as the Stage 3d result.",
    "- If strict site-aware lands near 0.4, the paper's claim is "
    "site resolution helps under a strict unseen-element test. If "
    "it collapses near the Magpie-only number, the paper becomes a "
    "limits paper — the strict numbers decide, not the old ones.",
    "",
]
(OUT_DIR / report_name).write_text("\n".join(report_lines) + "\n")
print(f"saved {report_name}")
print(f"saved {csv_name}: {len(results)} rows")
print(f"saved {pred_name}: {len(preds)} predictions")

# --- GATE strict verdict. ---
if SMOKE:
    print("STAGE 3d SMOKE done — code runs end to end. "
          "Now set SMOKE = False and run the full cell in Colab.")
elif gate_failures:
    print("GATE strict: FAIL — " + "; ".join(gate_failures))
    raise AssertionError("GATE strict FAILED: " + "; ".join(gate_failures))
else:
    print(f"GATE strict: PASS — 156 rows, comparison complete. "
          f"Best strict: {best_row['feature_set']} R2={best_row['r2_strict']:.3f}.")
    print("STAGE 3d done — paste back the GATE strict line and the comparison table.")
