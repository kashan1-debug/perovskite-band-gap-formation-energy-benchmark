# ============================================================
# v2 — STAGE 9b-strict: MEGNet STRICT re-pool (ONE cell, paste into Colab)
# Run AFTER Stage 9b (12_megnet.py) and AFTER Stage 3d (the strict
# holdout). It does NOT re-run MEGNet and needs NO megnet install
# and NO model download: it is pure arithmetic on the predictions
# Stage 9b already saved. Run in the same session, or after
# Setup B then Setup C in a fresh session. Full run takes about
# 1-2 minutes in Colab.
# WHY THIS CELL EXISTS: the published MEGNet number (pooled
# calibrated R2 0.561, Spearman 0.752, raw -77.753) was computed
# on the OLD leave-one-B-out split — the leaky one. The
# calibration pool for each family excluded B == family, but it
# still contained the held-out element on the A site (about 38
# of the 2,000 pool rows per family). MEGNet itself is
# pretrained and never trained on Castelli, so there is no
# training set to leak into — the ONLY Castelli data this
# evaluation touches is the calibration pool. The strict version
# is therefore just: fit the affine calibration on a pool that
# excludes the held-out element on BOTH sites (B != fam AND
# A != fam), then re-pool. Same raw predictions, same test
# rows, same seed-0 pool — only the calibration mask changes.
# WHAT THIS CELL DOES, per family (52 families):
#   (a) LEAKY refit: affine fit on pool rows with B != fam —
#       EXACTLY the Stage 9b rule. Recomputed from the saved
#       files, so it must reproduce the saved numbers. This is
#       the cell's built-in verification: if the recomputed
#       leaky pooled R2 does not match the pooled R2 of the
#       saved predictions (0.561), the cell stops.
#   (b) STRICT refit: affine fit on pool rows with B != fam
#       AND A != fam. About 38 fewer pool rows per family
#       (calib_n about 1,923 instead of 1,961).
#   Both calibrations are applied to the SAME test family
#   (B == fam, 364 rows) and pooled the same way, so the
#   leaky-vs-strict delta is apples to apples.
# WHAT IT NEEDS in OUT_DIR (all already there from Stages 1-2
# and 9b — it does NOT rebuild features and does NOT reload
# Castelli structures):
#   audited.parquet (for A_site, merged by formula_ordered),
#   predictions_megnet_v2.parquet (raw + calibrated predictions),
#   predictions_megnet_calib.parquet (the 2,000-row pool),
#   results_megnet_v2.csv (per-family calib_a/calib_b, for a
#   second verification — read if present, skipped if missing).
# WHAT IT WRITES:
#   results_megnet_strict_v2.csv (per family: raw R2, Spearman,
#       leaky + strict calibrated R2/RMSE/MAE and calib a/b/n),
#   predictions_megnet_strict_v2.parquet (18,928 rows: y_true,
#       y_pred_raw, y_pred_cal_leaky, y_pred_cal_strict),
#   megnet_strict_report_v2.md.
# NOTE ON WORDING: Stage 9b called the result "zero-shot" while
# the headline 0.561 is AFTER affine calibration on 2,000
# Castelli rows. The honest label is "pretrained MEGNet with
# target-domain affine calibration". This cell reports raw and
# calibrated separately, and the report uses the honest label.
# Paste back: the GATE strict-MEGNet line and the comparison table.
# ============================================================
# SMOKE TEST FLAG — leave False for the real Colab run.
# SMOKE=True runs only 3 B metals (Mg, Te, W) and writes
# results_megnet_strict_v2_smoke.csv instead of
# results_megnet_strict_v2.csv. Use it only to check the code runs.
SMOKE = False

import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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
print("SMOKE =", SMOKE, "(True = 3 families only, False = all 52)")

# --- 1. Load the saved Stage 9b files + audited.parquet (for A_site). ---
audit_path = OUT_DIR / "audited.parquet"
pred_path = OUT_DIR / "predictions_megnet_v2.parquet"
calib_path = OUT_DIR / "predictions_megnet_calib.parquet"
for p, name in [(audit_path, "audited.parquet"),
                (pred_path, "predictions_megnet_v2.parquet"),
                (calib_path, "predictions_megnet_calib.parquet")]:
    if not p.exists():
        raise FileNotFoundError(
            f"{name} not found in OUT_DIR. Run Stages 1-2 and Stage 9b "
            "(12_megnet.py) first, then this cell again."
        )
audited = pd.read_parquet(audit_path)
pred = pd.read_parquet(pred_path)
calib = pd.read_parquet(calib_path)
print("audited.parquet shape:", audited.shape, "(expected (18928, 18))")
print("predictions_megnet_v2.parquet shape:", pred.shape, "(expected (18928, 6))")
print("predictions_megnet_calib.parquet shape:", calib.shape, "(expected (2000, 4))")
if audited.shape != (18928, 18) or pred.shape != (18928, 6) or calib.shape != (2000, 4):
    raise AssertionError("STOP: input shapes are not (18928, 18) / (18928, 6) / (2000, 4).")
for needed in ["formula_ordered", "A_site", "B_site", "e_form_per_atom"]:
    if needed not in audited.columns:
        raise AssertionError(f"STOP: needed column {needed} is missing from audited.parquet.")
# The predictions file has no A_site column (Stage 9b never needed
# it). Merge it in from audited.parquet on formula_ordered — the
# row key every stage uses. Same for the calibration pool.
a_map = audited.set_index("formula_ordered")["A_site"]
pred["A_site"] = pred["formula_ordered"].map(a_map)
calib["A_site"] = calib["formula_ordered"].map(a_map)
if pred["A_site"].isna().any() or calib["A_site"].isna().any():
    raise AssertionError("STOP: A_site merge failed — some formula_ordered values "
                         "in the MEGNet files are not in audited.parquet.")
align = bool(
    set(pred["formula_ordered"]) == set(audited["formula_ordered"])
    and np.allclose(
        pred.set_index("formula_ordered").loc[
            audited["formula_ordered"], "y_true"].values,
        audited["e_form_per_atom"].values)
    and (pred.set_index("formula_ordered").loc[
            audited["formula_ordered"], "B_site"].values
         == audited["B_site"].values).all()
)
print("alignment predictions vs audited (formula_ordered, y_true, B_site):", align)
if not align:
    raise AssertionError("ALIGNMENT FAILED: the MEGNet predictions do not match "
                         "audited.parquet row by row. STOP.")
print("A_site merged into predictions + calibration pool (no missing values).")

# Families to run. In SMOKE mode only Mg/Te/W run, and every
# "original" number below is computed on those same 3 families —
# never compare a 3-family pooled number with a 52-family one.
B_FAMILIES = sorted(pred["B_site"].unique().tolist())
if len(B_FAMILIES) != 52:
    raise AssertionError(f"STOP: B families are not 52 (got {len(B_FAMILIES)}).")
if SMOKE:
    B_FAMILIES = ["Mg", "Te", "W"]
    print(f"SMOKE: B families {B_FAMILIES} only (Mg = good case, "
          "Te = v1 metal, W = hard failure case).")
run_pred = pred[pred["B_site"].isin(B_FAMILIES)].reset_index(drop=True)

# --- 2. ORIGINAL pooled numbers, read from the SAVED predictions. ---
# Pooled R2 / RMSE / MAE computed once on all saved test predictions
# (y_pred_cal column) for the families THIS run covers — never from
# per-family means, and never a 3-family number against a 52-family one.
def pooled_metrics(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return {
        "r2": float(r2_score(yt, yp)),
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "mae": float(mean_absolute_error(yt, yp)),
        "n": int(len(yt)),
    }


orig = pooled_metrics(run_pred["y_true"], run_pred["y_pred_cal"])
orig_raw = pooled_metrics(run_pred["y_true"], run_pred["y_pred_raw"])
orig_spear = float(pd.Series(run_pred["y_true"]).corr(
    pd.Series(run_pred["y_pred_raw"]), method="spearman"))
print("ORIGINAL (saved Stage 9b predictions, leaky split"
      + (" — 3-family smoke subset, NOT the full-run numbers" if SMOKE else "") + "):")
print(f"  calibrated: n={orig['n']}, R2={orig['r2']:.3f}, "
      f"RMSE={orig['rmse']:.3f}, MAE={orig['mae']:.3f}")
print(f"  raw:        R2={orig_raw['r2']:.3f}, RMSE={orig_raw['rmse']:.3f} "
      f"(scale offset — expected, never quoted alone)")
print(f"  Spearman (rank, raw predictions): {orig_spear:.3f}")

# --- 3. Per family: leaky refit (verification) + strict refit. ---
# Affine fit: y_castelli = a * y_megnet + b, least squares on the
# pool. The pool is the SAME 2,000 seed-0 rows Stage 9b used, so
# the leaky refit must reproduce Stage 9b's a/b exactly.
def _affine_fit(pool):
    A = np.vstack([pool["y_pred_raw"].to_numpy(),
                   np.ones(len(pool))]).T
    (a, b), *_ = np.linalg.lstsq(A, pool["y_true"].to_numpy(), rcond=None)
    return float(a), float(b)


CSV_COLS = ["family_B", "n", "r2_raw", "spearman",
            "r2_cal_leaky", "rmse_cal_leaky", "mae_cal_leaky",
            "calib_a_leaky", "calib_b_leaky", "calib_n_leaky",
            "r2_cal_strict", "rmse_cal_strict", "mae_cal_strict",
            "calib_a_strict", "calib_b_strict", "calib_n_strict"]
csv_name = ("results_megnet_strict_v2_smoke.csv" if SMOKE
            else "results_megnet_strict_v2.csv")
csv_path = OUT_DIR / csv_name
pred_out_name = ("predictions_megnet_strict_v2_smoke.parquet" if SMOKE
                 else "predictions_megnet_strict_v2.parquet")
pred_out_path = OUT_DIR / pred_out_name

rows = []
pred_frames = []
for fam in B_FAMILIES:
    t0 = time.time()
    sub = pred[pred["B_site"] == fam].reset_index(drop=True)
    y = sub["y_true"].to_numpy()
    raw = sub["y_pred_raw"].to_numpy()
    # (a) LEAKY: pool rows with B != fam — the exact Stage 9b rule.
    pool_leaky = calib[calib["B_site"] != fam]
    a_l, b_l = _affine_fit(pool_leaky)
    cal_leaky = a_l * raw + b_l
    # (b) STRICT: pool rows with B != fam AND A != fam. The held-out
    # element must be absent from the calibration on BOTH sites.
    pool_strict = calib[(calib["B_site"] != fam) & (calib["A_site"] != fam)]
    if len(pool_strict) < 500:
        raise AssertionError(f"STOP: strict calibration pool too small "
                             f"for {fam} (n={len(pool_strict)}).")
    if (pool_strict["A_site"] == fam).any() or (pool_strict["B_site"] == fam).any():
        raise AssertionError(f"STRICT CHECK FAILED for {fam}: held-out element "
                             "still in the calibration pool. STOP.")
    a_s, b_s = _affine_fit(pool_strict)
    cal_strict = a_s * raw + b_s
    m_raw = pooled_metrics(y, raw)
    m_leaky = pooled_metrics(y, cal_leaky)
    m_strict = pooled_metrics(y, cal_strict)
    spear = float(pd.Series(y).corr(pd.Series(raw), method="spearman"))
    rows.append({
        "family_B": fam, "n": int(len(y)),
        "r2_raw": m_raw["r2"], "spearman": spear,
        "r2_cal_leaky": m_leaky["r2"], "rmse_cal_leaky": m_leaky["rmse"],
        "mae_cal_leaky": m_leaky["mae"],
        "calib_a_leaky": a_l, "calib_b_leaky": b_l,
        "calib_n_leaky": int(len(pool_leaky)),
        "r2_cal_strict": m_strict["r2"], "rmse_cal_strict": m_strict["rmse"],
        "mae_cal_strict": m_strict["mae"],
        "calib_a_strict": a_s, "calib_b_strict": b_s,
        "calib_n_strict": int(len(pool_strict)),
    })
    pred_frames.append(pd.DataFrame({
        "family_B": fam,
        "formula_ordered": sub["formula_ordered"].values,
        "B_site": fam,
        "A_site": sub["A_site"].values,
        "y_true": y,
        "y_pred_raw": raw,
        "y_pred_cal_leaky": cal_leaky,
        "y_pred_cal_strict": cal_strict,
    }))
    print(f"[{fam}] n={len(y)} {time.time()-t0:.1f}s | RAW R2={m_raw['r2']:.3f} "
          f"Spearman={spear:.3f} | LEAKY cal R2={m_leaky['r2']:.3f} "
          f"(a={a_l:.3f}, b={b_l:+.3f}, n_cal={len(pool_leaky)}) | "
          f"STRICT cal R2={m_strict['r2']:.3f} "
          f"(a={a_s:.3f}, b={b_s:+.3f}, n_cal={len(pool_strict)})")

results = pd.DataFrame(rows, columns=CSV_COLS)
pred_out = pd.concat(pred_frames, ignore_index=True)
results.to_csv(csv_path, index=False)
pred_out.to_parquet(pred_out_path, index=False)
print(f"saved {csv_name}: {len(results)} rows")
print(f"saved {pred_out_name}: {len(pred_out)} predictions")

# --- 4. Pooled comparison + VERIFICATION. ---
# Pooled metrics are computed once on all test predictions, never
# from per-family means. Spearman is the same for raw and calibrated
# (an affine rescaling cannot change ranks).
leaky_pooled = pooled_metrics(pred_out["y_true"], pred_out["y_pred_cal_leaky"])
strict_pooled = pooled_metrics(pred_out["y_true"], pred_out["y_pred_cal_strict"])
pooled_spear = float(pd.Series(pred_out["y_true"]).corr(
    pd.Series(pred_out["y_pred_raw"]), method="spearman"))
print("POOLED — pretrained MEGNet with target-domain affine calibration:")
print(f"  LEAKY refit (recomputed):  R2={leaky_pooled['r2']:.3f}, "
      f"RMSE={leaky_pooled['rmse']:.3f}, MAE={leaky_pooled['mae']:.3f}")
print(f"  STRICT refit:              R2={strict_pooled['r2']:.3f}, "
      f"RMSE={strict_pooled['rmse']:.3f}, MAE={strict_pooled['mae']:.3f}")
print(f"  Spearman (rank):           {pooled_spear:.3f}")
print(f"  delta (strict - leaky):    {strict_pooled['r2'] - leaky_pooled['r2']:+.3f}")
# VERIFICATION: the leaky refit must reproduce the saved Stage 9b
# numbers. If it does not, the files or the math are wrong — stop.
leaky_diff = abs(leaky_pooled["r2"] - orig["r2"])
print(f"VERIFICATION: recomputed leaky pooled R2 {leaky_pooled['r2']:.3f} vs "
      f"saved original {orig['r2']:.3f} (diff {leaky_diff:.4f}, must be < 0.001)")
if leaky_diff >= 0.001:
    raise AssertionError(
        "VERIFICATION FAILED: the leaky refit did not reproduce the saved "
        "Stage 9b pooled R2. Do not trust the strict numbers — check the "
        "input files first.")
print("VERIFICATION PASSED: leaky refit reproduces Stage 9b.")
# Second verification, if the per-family Stage 9b CSV is present:
# recomputed leaky a/b must match the saved a/b per family.
meg_csv_path = OUT_DIR / ("results_megnet_v2_smoke.csv" if SMOKE
                          else "results_megnet_v2.csv")
if meg_csv_path.exists():
    old = pd.read_csv(meg_csv_path)
    merged = results.merge(old[["family_B", "calib_a", "calib_b"]],
                           on="family_B", suffixes=("", "_saved"))
    max_da = float(np.abs(merged["calib_a_leaky"] - merged["calib_a"]).max())
    max_db = float(np.abs(merged["calib_b_leaky"] - merged["calib_b"]).max())
    print(f"VERIFICATION 2: max |a_leaky - a_saved| = {max_da:.2e}, "
          f"max |b_leaky - b_saved| = {max_db:.2e} (must both be < 1e-6)")
    if max_da >= 1e-6 or max_db >= 1e-6:
        raise AssertionError(
            "VERIFICATION 2 FAILED: recomputed leaky calibration does not "
            "match the saved per-family a/b. Do not trust the strict numbers.")
    print("VERIFICATION 2 PASSED: leaky a/b match Stage 9b per family.")
else:
    print(f"VERIFICATION 2 skipped: {meg_csv_path.name} not found.")
comparison = pd.DataFrame([
    {"version": "leaky (Stage 9b, saved)", "model": "MEGNet cal.",
     "n_test": orig["n"], "r2_pooled": orig["r2"],
     "rmse_pooled": orig["rmse"]},
    {"version": "leaky (recomputed here)", "model": "MEGNet cal.",
     "n_test": leaky_pooled["n"], "r2_pooled": leaky_pooled["r2"],
     "rmse_pooled": leaky_pooled["rmse"]},
    {"version": "strict (this cell)", "model": "MEGNet cal.",
     "n_test": strict_pooled["n"], "r2_pooled": strict_pooled["r2"],
     "rmse_pooled": strict_pooled["rmse"]},
])
print("COMPARISON — pooled calibrated MEGNet R2:")
print(comparison.to_string(index=False))
print("Context (strict pooled XGBoost, Stage 3d): Magpie-only 0.438, "
      "site-aware 0.728, no-B 0.732.")
print("Context (leaky pooled XGBoost): Magpie-only 0.086, site-aware 0.733, "
      "no-B 0.683.")
print(f"Mean calib_n: leaky {results['calib_n_leaky'].mean():.0f}, "
      f"strict {results['calib_n_strict'].mean():.0f} "
      f"(strict pool loses about "
      f"{results['calib_n_leaky'].mean() - results['calib_n_strict'].mean():.0f} "
      "rows per family — the A-site rows of the held-out element).")

# --- 5. GATE strict-MEGNet. ---
gate_lines = []
gate_failures = []
if SMOKE:
    print("GATE strict-MEGNet: SKIPPED in SMOKE mode — smoke runs only 3 B "
          "families, so pooled numbers cannot be compared with the full run.")
    gate_lines.append("GATE strict-MEGNet: SKIPPED (SMOKE mode — no completeness check).")
else:
    expected_rows = 52
    expected_preds = 52 * 364
    if len(results) == expected_rows:
        gate_lines.append(f"  [PASS] {csv_name}: {len(results)} rows (expected {expected_rows})")
    else:
        gate_failures.append(f"{csv_name} has {len(results)} rows, expected {expected_rows}")
        gate_lines.append(f"  [FAIL] {csv_name}: {len(results)} rows (expected {expected_rows})")
    if len(pred_out) == expected_preds:
        gate_lines.append(f"  [PASS] {pred_out_name}: {len(pred_out)} predictions "
                          f"(expected {expected_preds})")
    else:
        gate_failures.append(f"{pred_out_name} has {len(pred_out)} predictions, expected {expected_preds}")
        gate_lines.append(f"  [FAIL] {pred_out_name}: {len(pred_out)} predictions "
                          f"(expected {expected_preds})")
    if leaky_diff < 0.001:
        gate_lines.append(f"  [PASS] verification: leaky refit reproduces saved "
                          f"pooled R2 {orig['r2']:.3f} (diff {leaky_diff:.4f})")
    else:
        gate_failures.append("leaky refit did not reproduce the saved pooled R2")
        gate_lines.append("  [FAIL] verification: leaky refit mismatch (see above)")
    gate_lines.append(f"  [PASS] strict pooled calibrated R2={strict_pooled['r2']:.3f}, "
                      f"Spearman={pooled_spear:.3f} (raw R2={orig_raw['r2']:.3f} "
                      "reported separately, never alone)")

# --- 6. Save the report. ---
report_name = ("megnet_strict_report_v2_smoke.md" if SMOKE
               else "megnet_strict_report_v2.md")
report_lines = [
    "# Perovskite v2 — Stage 9b-strict MEGNet re-pool report",
    "",
    "Pretrained MEGNet (Eform_MP_2019) with target-domain affine "
    "calibration. NO re-inference, NO retraining: the raw MEGNet "
    "predictions are the ones Stage 9b saved; this cell only refits "
    "the per-family affine map y_castelli = a * y_megnet + b on a "
    "different calibration pool. Leaky pool: 2,000 seed-0 rows with "
    "B != family (the exact Stage 9b rule). Strict pool: the same "
    "2,000 rows with B != family AND A != family.",
    "",
    "## Pooled headline — pretrained MEGNet, calibrated",
    "",
    f"- Leaky (Stage 9b, saved predictions): R2={orig['r2']:.3f}, "
    f"RMSE={orig['rmse']:.3f}, MAE={orig['mae']:.3f}",
    f"- Leaky (recomputed in this cell): R2={leaky_pooled['r2']:.3f}, "
    f"RMSE={leaky_pooled['rmse']:.3f}, MAE={leaky_pooled['mae']:.3f}",
    f"- Strict (this cell): R2={strict_pooled['r2']:.3f}, "
    f"RMSE={strict_pooled['rmse']:.3f}, MAE={strict_pooled['mae']:.3f}",
    f"- Delta (strict - leaky): {strict_pooled['r2'] - leaky_pooled['r2']:+.3f}",
    f"- Spearman (rank, raw predictions): {pooled_spear:.3f}",
    f"- Raw R2 (MP scale, uncalibrated): {orig_raw['r2']:.3f} — scale "
    "offset, never quoted alone",
    "",
    "## Comparison — pooled calibrated R2",
    "",
    comparison.to_string(index=False),
    "",
    "Context (strict pooled XGBoost, Stage 3d): Magpie-only 0.438, "
    "site-aware 0.728, no-B 0.732. Context (leaky pooled XGBoost): "
    "Magpie-only 0.086, site-aware 0.733, no-B 0.683.",
    "",
    "## GATE strict-MEGNet",
    "",
]
report_lines += gate_lines
report_lines += [
    "",
    "## Notes",
    "",
    "- experiment: same raw predictions and same test rows in both "
    "versions; only the calibration mask changes.",
    "- 'Zero-shot' is the wrong label for the calibrated number: "
    "the affine map is fitted on 2,000 Castelli rows. The honest "
    "label is 'pretrained MEGNet with target-domain affine "
    "calibration'.",
    "- Contamination (Stage 9b): about 6.2% of Castelli rows share "
    "a reduced formula with the MP-2018 snapshot, concentrated in "
    "the oxides, so these numbers are an UPPER BOUND for a clean "
    "pretrained model. The strict re-pool does not change that.",
    "",
]
(OUT_DIR / report_name).write_text("\n".join(report_lines) + "\n")
print(f"saved {report_name}")
print(f"saved {csv_name}: {len(results)} rows")
print(f"saved {pred_out_name}: {len(pred_out)} predictions")

# --- GATE strict-MEGNet verdict. ---
if SMOKE:
    print("STAGE 9b-strict SMOKE done — code runs end to end. "
          "Now set SMOKE = False and run the full cell in Colab.")
elif gate_failures:
    print("GATE strict-MEGNet: FAIL — " + "; ".join(gate_failures))
    raise AssertionError("GATE strict-MEGNet FAILED: " + "; ".join(gate_failures))
else:
    print(f"GATE strict-MEGNet: PASS — 52 rows, strict pooled calibrated "
          f"R2={strict_pooled['r2']:.3f} (leaky {leaky_pooled['r2']:.3f}, "
          f"delta {strict_pooled['r2'] - leaky_pooled['r2']:+.3f}), "
          f"Spearman={pooled_spear:.3f}.")
    print("STAGE 9b-strict done — paste back the GATE strict-MEGNet line "
          "and the comparison table.")
