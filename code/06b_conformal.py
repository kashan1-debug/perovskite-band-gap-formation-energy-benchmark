# ============================================================
# v2 — STAGE 6b: Conformal uncertainty on SIX MORE held-out B metals
# (ONE cell, paste into Colab)
# Answers the reviewer: Stage 6 tested conformal coverage on only
# three held-out metals (Te, W, Mg). This stage adds six more,
# spanning the full range of Magpie leave-one-B-out difficulty
# (Stage 4 family table, XGBoost, pooled per-family R2):
#   Re -4.64, Ta -2.95  (hardest — point predictions collapse)
#   Co -0.60, Mn -0.81  (middle — negative but not catastrophic)
#   Zn +0.35, Ga +0.34  (best — the only clearly positive ones besides Mg)
# Same exact split-conformal procedure as Stage 6, same model
# (tuned XGBoost, Magpie only, seed 0), same 60/20 train/cal split
# on rows with B != the held-out metal, same leak asserts
# (metal-in-train and metal-in-cal must both be 0).
# Writes NEW files — it does NOT touch Stage 6's files:
#   results_conformal_6b_v2.csv, conformal_report_6b_v2.md
# Together with Stage 6, the paper then has 9 family-out metals
# + the random row, each with coverage AND mean width AND point
# R2/RMSE/MAE. Run AFTER Stage 6 (or after Setup B then Setup C
# in a fresh session). About 5 minutes in Colab.
# Paste back: the GATE 6b line and the 6-row table.
# ============================================================
# SMOKE TEST FLAG — leave False for the real Colab run.
# SMOKE=True runs the family-out test for Re only (its 364 rows),
# seed 0, and writes results_conformal_6b_v2_smoke.csv instead.
SMOKE = False

import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# --- OUT_DIR: fresh-session safe. Define it HERE, do not assume it exists. ---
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
print("SMOKE =", SMOKE, "(True = Re only, False = all six metals)")

# --- 1. Reload features.parquet from Stage 2 (do NOT redo Stages 1-5) ---
feat_path = OUT_DIR / "features.parquet"
if not feat_path.exists():
    raise FileNotFoundError(
        "features.parquet not found in OUT_DIR. Run Stage 2 first, "
        "then this cell again."
    )
df = pd.read_parquet(feat_path)
print("features.parquet shape:", df.shape, "(expected (18928, 150))")
magpie_cols = [c for c in df.columns if c.startswith("MagpieData")]
print("Magpie columns:", len(magpie_cols), "(expected 132)")
for needed in ["B_site", "e_form_per_atom"]:
    if needed not in df.columns:
        raise AssertionError(f"STOP: needed column {needed} is missing from features.parquet.")
if df.shape != (18928, 150) or len(magpie_cols) != 132:
    raise AssertionError(
        "STOP: features.parquet is not (18928, 150) with 132 Magpie columns. "
        "Re-run Stage 2 before modelling."
    )

# --- 2. X and y. Magpie ONLY. Never vbm/cbm/fermi/mu_b/e_form/band_gap. ---
X_all = df[magpie_cols].values
y_all = df["e_form_per_atom"].values
B_all = df["B_site"].values
print("X shape:", X_all.shape, "| y shape:", y_all.shape)
print("X is Magpie only. Forbidden columns are NOT in X by construction.")

# --- 3. Model — tuned XGBoost regressor only, seed 0 (same as Stage 6). ---
def make_reg():
    return XGBRegressor(
        n_estimators=100, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=5,
        tree_method="hist", n_jobs=-1, random_state=0)

print("Model (tuned only): XGBoost n_estimators=100, max_depth=3, lr=0.05, "
      "subsample=0.8, colsample_bytree=0.8, reg_lambda=5, seed 0")

# --- 4. Exact split conformal — the quantile, done by hand (same as Stage 6). ---
def exact_quantile(resid, level=0.90):
    """Exact conformal quantile. Returns (q, k, n_cal)."""
    r = np.sort(np.abs(np.asarray(resid, dtype=float)))
    n = len(r)
    k = int(math.ceil((n + 1) * level))
    q = float(r[k - 1]) if k <= n else float(r[n - 1])
    return q, k, n


def conformal_metrics(y_true, y_pred, q):
    """Coverage, width, R2, RMSE, MAE for one test set, given q."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    covered = np.abs(yt - yp) <= q
    return {
        "coverage": float(covered.mean()),
        "mean_width": float(2 * q),
        "r2_test": float(r2_score(yt, yp)),
        "rmse_test": float(np.sqrt(mean_squared_error(yt, yp))),
        "mae_test": float(mean_absolute_error(yt, yp)),
    }


def run_conformal(X_tr, y_tr, X_cal, y_cal, X_te, y_te, label):
    """Fit on train, calibrate q on calibration, score on test."""
    m = make_reg()
    m.fit(X_tr, y_tr)
    q, k, n_cal = exact_quantile(y_cal - m.predict(X_cal), level=0.90)
    metrics = conformal_metrics(y_te, m.predict(X_te), q)
    print(f"[{label}] n_cal={n_cal}, k={k}, q={q:.4f} eV/atom, "
          f"coverage={metrics['coverage']:.3f}, "
          f"mean width={metrics['mean_width']:.3f} eV/atom, "
          f"R2 on test={metrics['r2_test']:.3f}, "
          f"RMSE={metrics['rmse_test']:.3f}, MAE={metrics['mae_test']:.3f}")
    return q, k, n_cal, metrics


# --- 5. The tests: six new held-out B metals. ---
# For each metal: train + calibrate use ONLY rows with B != that metal
# (same 60/20 int split on the shuffled non-metal rows, seed 0);
# test = all 364 rows of that metal. metal-in-train and
# metal-in-cal are asserted to be 0 — the Stage 6 Te leak must
# never return.
if SMOKE:
    SHIFT_METALS = ["Re"]
    print("SMOKE: family-out Re only (all 364 Re rows); seed 0.")
else:
    SHIFT_METALS = ["Re", "Ta", "Co", "Mn", "Zn", "Ga"]
    print("SHIFT metals: Re (-4.64), Ta (-2.95) hardest; Co (-0.60), "
          "Mn (-0.81) middle; Zn (+0.35), Ga (+0.34) best "
          "(Magpie B-out R2, Stage 4).")

CSV_COLS = ["test", "model", "n_train", "n_cal", "n_test", "q",
            "coverage", "mean_width", "r2_test", "rmse_test", "mae_test",
            "metal_in_train", "metal_in_cal", "experiment"]
rows = []

for metal in SHIFT_METALS:
    te_mask = (B_all == metal)
    rest_idx = np.where(~te_mask)[0]
    rng_m = np.random.RandomState(0)
    rest_perm = rng_m.permutation(rest_idx)
    n_tr_m = int(0.6 * len(rest_perm))
    n_cal_m = int(0.2 * len(rest_perm))
    tr_m = rest_perm[:n_tr_m]
    cal_m = rest_perm[n_tr_m:n_tr_m + n_cal_m]
    unused_m = len(rest_perm) - n_tr_m - n_cal_m
    te_m = np.where(te_mask)[0]
    metal_in_train = int((B_all[tr_m] == metal).sum())
    metal_in_cal = int((B_all[cal_m] == metal).sum())
    print(f"Shift {metal}: test rows={len(te_m)} (expected 364), "
          f"train={len(tr_m)}, cal={len(cal_m)}, "
          f"unused non-{metal} rows={unused_m}, "
          f"{metal}-in-train={metal_in_train}, {metal}-in-cal={metal_in_cal}")
    if metal_in_train != 0 or metal_in_cal != 0:
        raise AssertionError(
            f"LEAK: {metal} appears in train ({metal_in_train}) or "
            f"calibration ({metal_in_cal}). STOP — the old Te leak "
            "has returned. Do not test on a metal that was trained on."
        )
    q_m, k_m, n_cal_m_out, metrics_m = run_conformal(
        X_all[tr_m], y_all[tr_m], X_all[cal_m], y_all[cal_m],
        X_all[te_m], y_all[te_m], f"family-out {metal}")
    rows.append({
        "test": f"family-out {metal}", "model": "XGBoost",
        "n_train": int(len(tr_m)), "n_cal": int(n_cal_m_out),
        "n_test": int(len(te_m)), "q": q_m,
        "coverage": metrics_m["coverage"],
        "mean_width": metrics_m["mean_width"],
        "r2_test": metrics_m["r2_test"],
        "rmse_test": metrics_m["rmse_test"],
        "mae_test": metrics_m["mae_test"],
        "metal_in_train": metal_in_train,
        "metal_in_cal": metal_in_cal,
        "experiment": "stage6b",
    })

results = pd.DataFrame(rows, columns=CSV_COLS)
print("Conformal 6b results (6 rows in the full run, 1 in SMOKE):")
print(results.to_string(index=False))

# --- 6. Combined view with Stage 6 (Te, W, Mg + random), if present. ---
old_path = OUT_DIR / "results_conformal_v2.csv"
if old_path.exists():
    old = pd.read_csv(old_path)
    combined = pd.concat([old, results], ignore_index=True)
    fam = combined[combined["test"].str.startswith("family-out")]
    print("\nCombined family-out metals (Stage 6 + 6b): "
          f"{len(fam)} metals, coverage range "
          f"{fam['coverage'].min():.3f}–{fam['coverage'].max():.3f}, "
          f"mean-width range {fam['mean_width'].min():.3f}–"
          f"{fam['mean_width'].max():.3f} eV/atom.")
    print(fam[["test", "coverage", "mean_width", "r2_test"]].to_string(index=False))
else:
    print("\nStage 6 file not found — run Stage 6 as well so the paper "
          "has all 9 family-out metals + random in one table.")

# --- 7. GATE 6b — leak asserts and shape only; coverages are reported, NOT gated. ---
def gate6b_check(results_df):
    lines, failures = [], []

    def _check(ok, text):
        status = "PASS" if ok else "FAIL"
        lines.append(f"  [{status}] {text}")
        if not ok:
            failures.append(text)
        return ok

    for _, s in results_df.iterrows():
        _check(int(s["metal_in_train"]) == 0 and int(s["metal_in_cal"]) == 0,
               f"{s['test']}: metal-in-train={int(s['metal_in_train'])}, "
               f"metal-in-cal={int(s['metal_in_cal'])} (both must be 0)")
        _check(int(s["n_test"]) == 364,
               f"{s['test']}: n_test={int(s['n_test'])} (expected 364)")
    _check(list(results_df.columns) == CSV_COLS,
           "columns unified (one fixed column set, same as Stage 6)")
    return lines, failures


if SMOKE:
    print("GATE 6b: SKIPPED in SMOKE mode — smoke runs Re only.")
    gate_lines = ["GATE 6b: SKIPPED (SMOKE mode)."]
    gate_failures = []
else:
    print("GATE 6b — leak asserts 0, n_test 364, columns unified "
          "(coverages NOT gated — they are observations under shift):")
    gate_lines, gate_failures = gate6b_check(results)
    for line in gate_lines:
        print(line)

# --- 8. Save: ONE DataFrame, ONE write, unified columns. ---
csv_name = ("results_conformal_6b_v2_smoke.csv" if SMOKE
            else "results_conformal_6b_v2.csv")
csv_path = OUT_DIR / csv_name
if csv_path.exists():
    shutil.copy2(csv_path, OUT_DIR / (csv_name + ".backup.csv"))
    print(f"backup saved: {csv_name}.backup.csv")
results.to_csv(csv_path, index=False)
print(f"saved {csv_name}: {len(results)} rows")

# --- 9. Save the Stage 6b report. ---
report_name = "conformal_report_6b_v2_smoke.md" if SMOKE else "conformal_report_6b_v2.md"
report_lines = [
    "# Perovskite v2 — Stage 6b conformal uncertainty report (six more metals)",
    "",
    "Exact split conformal, 90% nominal, tuned XGBoost, Magpie only.",
    "Same procedure as Stage 6; six additional held-out B metals",
    "spanning the Stage 4 difficulty range (Re -4.64, Ta -2.95,",
    "Co -0.60, Mn -0.81, Zn +0.35, Ga +0.34).",
    "",
    "## Results",
    "",
    results.to_string(index=False),
    "",
    "## Framing",
    "",
    "Family-out coverage is an empirical observation under domain",
    "shift, where the conformal guarantee does not apply. Coverage",
    "is NOT accuracy: a wide interval can cover while point",
    "predictions are worse than the mean. Always report coverage",
    "AND width AND point R2 together — that is the point of this",
    "stage: with nine metals, the paper can show how coverage,",
    "width and error move together as the held-out metal gets harder.",
    "",
    "## GATE 6b",
    "",
]
report_lines += gate_lines
report_lines += [
    "",
    "## Notes",
    "",
    "- experiment column: 'stage6b' for these rows.",
    "- metal_in_train / metal_in_cal are 0 for every row",
    "  (asserted in code).",
    "- Combine with Stage 6's results_conformal_v2.csv for the",
    "  paper table: 9 family-out metals + 1 random row.",
    "",
]
(OUT_DIR / report_name).write_text("\n".join(report_lines) + "\n")
print(f"saved {report_name}")

# --- GATE 6b verdict. ---
if SMOKE:
    print("STAGE 6b SMOKE done — code runs end to end. "
          "Now set SMOKE = False and run the full cell in Colab.")
elif gate_failures:
    print("GATE 6b: FAIL — " + "; ".join(gate_failures))
    raise AssertionError("GATE 6b FAILED: " + "; ".join(gate_failures))
else:
    print("GATE 6b: PASS — leak asserts are 0, all six metals tested. "
          "Next: add the 6 rows to the paper's conformal table.")
    print("STAGE 6b done — paste back the GATE 6b line and the 6-row table.")
