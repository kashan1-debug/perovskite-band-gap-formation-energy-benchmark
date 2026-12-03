# ============================================================
# v2 — STAGE 6-strict: Strict split-conformal uncertainty on all
# NINE held-out B metals (ONE cell, paste into Colab)
# Run AFTER Stage 6b (or after Setup B then Setup C in a fresh
# session). It reloads features.parquet from Drive — it does NOT
# redo Stages 1-5. About 5 minutes in Colab. It is ONE write:
# all 10 rows are saved to results_conformal_strict_v2.csv at the
# end. It does NOT touch Stage 6's or 6b's files.
# WHY THIS CELL EXISTS: Stages 6 and 6b trained and calibrated
# on rows with B != the held-out metal only. The held-out metal
# still appears at the A site (357 rows per metal) in training
# and calibration, and the A/B-swapped twins of the test rows
# sit in training too — the same leak the audit found in the
# formation-energy experiment. The conformal coverages in the
# manuscript (Te 0.923, W 0.690, Mg 0.945, Re 0.632, Ta 0.745,
# Co 0.953, Mn 0.890, Zn 0.984, Ga 0.975) were measured on that
# leaky split. This cell redoes all nine metals with STRICT
# masks: train + calibrate use ONLY rows with A != metal AND
# B != metal, and it asserts the held-out element is 0x in
# training and calibration at BOTH sites, with 0 shared
# composition groups between test and train+calibration.
# Model: tuned XGBoost regressor ONLY, Magpie only (132 columns),
# seed 0 — same as Stages 6/6b. Same exact split-conformal
# quantile (k = ceil((n_cal + 1) * 0.90), q = r[k-1]).
# Same 60/20 train/cal split on the shuffled strict rows, seed 0.
# The random test is re-run exactly as in Stage 6 (same seed,
# same split) as a reproduction check: it is unaffected by the
# leak, so it must still give coverage ~0.899.
# Framing, read this before quoting coverage: random coverage is
# an empirical check of a 90% promise under exchangeability.
# Family-out coverage is an empirical OBSERVATION under domain
# shift, where the guarantee does not apply. Coverage is NOT
# accuracy — a wide interval can cover while the point
# predictions are worse than the mean.
# Paste back: the GATE 6-strict line and the leaky-vs-strict table.
# ============================================================
# SMOKE TEST FLAG — leave False for the real Colab run.
# SMOKE=True runs the random test on the first 4,000 rows only
# and the family-out test for Te only (its 364 rows), seed 0,
# and writes results_conformal_strict_v2_smoke.csv instead of
# results_conformal_strict_v2.csv. Use it only to check the code runs.
SMOKE = False

import math
import shutil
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
for needed in ["A_site", "B_site", "composition_group", "e_form_per_atom"]:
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
A_all = df["A_site"].values
B_all = df["B_site"].values
G_all = df["composition_group"].values
print("X shape:", X_all.shape, "| y shape:", y_all.shape)
print("X is Magpie only. Forbidden columns are NOT in X by construction.")

# --- 3. Model — tuned XGBoost regressor only, seed 0 (same as Stages 6/6b). ---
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


# --- 5. The tests. ---
# Random split: shuffle all rows with seed 0, then take
# train = first int(0.6 * N), cal = next int(0.2 * N),
# test = the rest. This is the Stage 6 random split, so the random
# row is a REPRODUCTION: Stage 6 had coverage 0.899, mean width
# 0.370, R2 on test 0.423. Same int() truncation, same seed.
# Family-out (STRICT): for each held-out metal, train + calibrate
# use ONLY rows with A != that metal AND B != that metal (same
# 60/20 int split on the shuffled strict rows, seed 0); test =
# all 364 rows of that metal. metal-in-train and metal-in-cal are
# asserted to be 0 at BOTH sites, and 0 composition groups may
# be shared between test and train+calibration.
if SMOKE:
    X_rand, y_rand = X_all[:4000], y_all[:4000]
    SHIFT_METALS = ["Te"]
    print("SMOKE: random test on the first 4,000 rows only; "
          "family-out Te only (all 364 Te rows); seed 0.")
else:
    X_rand, y_rand = X_all, y_all
    SHIFT_METALS = ["Te", "W", "Mg", "Re", "Ta", "Co", "Mn", "Zn", "Ga"]
    print("SHIFT metals (all nine): Te, W, Mg (Stage 6) + Re, Ta, Co, "
          "Mn, Zn, Ga (Stage 6b).")

CSV_COLS = ["test", "model", "n_train", "n_cal", "n_test", "q",
            "coverage", "mean_width", "r2_test", "rmse_test", "mae_test",
            "metal_in_train", "metal_in_cal",
            "metal_in_train_A", "metal_in_cal_A", "shared_groups",
            "experiment"]
rows = []

# --- 5a. Random test (reproduction of Stage 6). ---
rng = np.random.RandomState(0)
perm = rng.permutation(len(y_rand))
n_tr = int(0.6 * len(y_rand))
n_cal = int(0.2 * len(y_rand))
tr_idx, cal_idx, te_idx = perm[:n_tr], perm[n_tr:n_tr + n_cal], perm[n_tr + n_cal:]
print(f"Random split: N={len(y_rand)}, train={len(tr_idx)}, "
      f"cal={len(cal_idx)}, test={len(te_idx)} "
      "(Stage 6 full run: 11356 / 3785 / 3787)")
q, k, n_cal_out, metrics = run_conformal(
    X_rand[tr_idx], y_rand[tr_idx], X_rand[cal_idx], y_rand[cal_idx],
    X_rand[te_idx], y_rand[te_idx], "random")
rows.append({
    "test": "random", "model": "XGBoost",
    "n_train": int(len(tr_idx)), "n_cal": int(n_cal_out),
    "n_test": int(len(te_idx)), "q": q,
    "coverage": metrics["coverage"], "mean_width": metrics["mean_width"],
    "r2_test": metrics["r2_test"], "rmse_test": metrics["rmse_test"],
    "mae_test": metrics["mae_test"],
    # No metal is held out in the random test: -1 = not applicable.
    "metal_in_train": -1, "metal_in_cal": -1,
    "metal_in_train_A": -1, "metal_in_cal_A": -1, "shared_groups": -1,
    "experiment": "reproduction",
})

# --- 5b. Family-out shift tests (STRICT — A and B both excluded). ---
for metal in SHIFT_METALS:
    te_mask = (B_all == metal)
    # STRICT rest: the held-out element appears at NEITHER site.
    rest_idx = np.where((A_all != metal) & (B_all != metal))[0]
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
    metal_in_train_A = int((A_all[tr_m] == metal).sum())
    metal_in_cal_A = int((A_all[cal_m] == metal).sum())
    shared = set(G_all[te_m]) & set(G_all[np.concatenate([tr_m, cal_m])])
    print(f"Shift {metal}: test rows={len(te_m)} (expected 364), "
          f"train={len(tr_m)}, cal={len(cal_m)}, "
          f"unused strict rows={unused_m}, "
          f"{metal}-in-train B={metal_in_train} A={metal_in_train_A}, "
          f"{metal}-in-cal B={metal_in_cal} A={metal_in_cal_A}, "
          f"shared groups={len(shared)}")
    if (metal_in_train != 0 or metal_in_cal != 0
            or metal_in_train_A != 0 or metal_in_cal_A != 0):
        raise AssertionError(
            f"STRICT CHECK FAILED for {metal}: held-out element in "
            f"train (B {metal_in_train}, A {metal_in_train_A}) or "
            f"calibration (B {metal_in_cal}, A {metal_in_cal_A}). STOP.")
    if len(shared) != 0:
        raise AssertionError(
            f"STRICT CHECK FAILED for {metal}: {len(shared)} composition "
            "groups shared between test and train+calibration. STOP.")
    q_m, k_m, n_cal_m_out, metrics_m = run_conformal(
        X_all[tr_m], y_all[tr_m], X_all[cal_m], y_all[cal_m],
        X_all[te_m], y_all[te_m], f"family-out {metal} (strict)")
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
        "metal_in_train_A": metal_in_train_A,
        "metal_in_cal_A": metal_in_cal_A,
        "shared_groups": int(len(shared)),
        "experiment": "strict",
    })

results = pd.DataFrame(rows, columns=CSV_COLS)
print("Conformal STRICT results "
      f"({len(results)} rows in the full run, 2 in SMOKE):")
print(results.to_string(index=False))

# --- 6. Comparison with the leaky Stages 6/6b (same metals, old split). ---
# The leaky files are read only for the comparison table — the
# strict numbers above do not depend on them. If a file is missing,
# the comparison is skipped with a warning (the strict run itself
# still counts); it is NOT a failure.
comparison = None
leaky_frames = []
for fname in ["results_conformal_v2.csv", "results_conformal_6b_v2.csv"]:
    p = OUT_DIR / fname
    if p.exists():
        leaky_frames.append(pd.read_csv(p))
    else:
        print(f"WARNING: {fname} not found — leaky-vs-strict comparison "
              "will be incomplete. Run Stages 6 and 6b first if you want "
              "the full comparison table.")
if leaky_frames:
    leaky = pd.concat(leaky_frames, ignore_index=True)
    leaky_fam = leaky[leaky["test"].str.startswith("family-out")].copy()
    leaky_fam["metal"] = leaky_fam["test"].str.replace("family-out ", "", regex=False)
    strict_fam = results[results["test"].str.startswith("family-out")].copy()
    strict_fam["metal"] = strict_fam["test"].str.replace("family-out ", "", regex=False)
    comparison = leaky_fam[["metal", "coverage", "mean_width", "r2_test"]].merge(
        strict_fam[["metal", "coverage", "mean_width", "r2_test"]],
        on="metal", suffixes=("_leaky", "_strict"))
    comparison["d_coverage"] = (comparison["coverage_strict"]
                                - comparison["coverage_leaky"])
    comparison["d_r2"] = comparison["r2_test_strict"] - comparison["r2_test_leaky"]
    print("LEAKY vs STRICT — family-out coverage (same metals, same model):")
    print(comparison.to_string(index=False))
    print("  d_coverage = strict - leaky. Negative means the strict split "
          "covers less — the leaky numbers were flattered by the twins "
          "and the A-site rows. Positive means the strict split covers "
          "more. Either way, the strict column is the honest one.")

# --- 7. Framing — print it, and save it in the report. ---
print("FRAMING: random coverage checks a 90% promise (exchangeable "
      "test rows). Family-out coverage is only an observation under "
      "shift — no guarantee applies. Coverage is NOT accuracy: wide "
      "intervals can cover while point R2 is negative.")


def gate_strict_check(results_df):
    """GATE 6-strict — random row is gated; family-out rows are
    reported, NOT gated (observations under shift, not promises).
    Returns (gate_lines, gate_failures)."""
    lines, failures = [], []

    def _check(ok, text):
        status = "PASS" if ok else "FAIL"
        lines.append(f"  [{status}] {text}")
        if not ok:
            failures.append(text)
        return ok

    rand = results_df[results_df["test"] == "random"]
    if len(rand) != 1:
        _check(False, "random row: exactly 1 row expected")
    else:
        r = rand.iloc[0]
        _check(0.88 <= r["coverage"] <= 0.92,
               f"random coverage {r['coverage']:.3f} in [0.88, 0.92] "
               f"(Stage 6: 0.899)")
        _check(0.25 <= r["mean_width"] <= 0.50,
               f"random mean width {r['mean_width']:.3f} in [0.25, 0.50] "
               f"(Stage 6: 0.370)")
    shift = results_df[results_df["test"].str.startswith("family-out")]
    for _, s in shift.iterrows():
        _check(int(s["metal_in_train"]) == 0
               and int(s["metal_in_cal"]) == 0
               and int(s["metal_in_train_A"]) == 0
               and int(s["metal_in_cal_A"]) == 0
               and int(s["shared_groups"]) == 0,
               f"{s['test']}: metal-in-train B={int(s['metal_in_train'])} "
               f"A={int(s['metal_in_train_A'])}, metal-in-cal B="
               f"{int(s['metal_in_cal'])} A={int(s['metal_in_cal_A'])}, "
               f"shared groups={int(s['shared_groups'])} (all must be 0)")
        _check(int(s["n_test"]) == 364,
               f"{s['test']}: n_test={int(s['n_test'])} (expected 364)")
    _check(list(results_df.columns) == CSV_COLS,
           "columns unified (one fixed column set)")
    return lines, failures


# --- 8. GATE 6-strict — random row is gated, family-out is reported. ---
gate_lines = []
gate_failures = []
if SMOKE:
    print("GATE 6-strict: SKIPPED in SMOKE mode — smoke runs the random "
          "test on 4,000 rows and Te only, so coverage cannot be "
          "compared with Stage 6. SMOKE-INFO checks instead:")
    smoke_lines, _ = gate_strict_check(results)
    for line in smoke_lines:
        print("  SMOKE-INFO " + line)
    gate_lines.append("GATE 6-strict: SKIPPED (SMOKE mode — no Stage 6 comparison).")
else:
    print("GATE 6-strict — random coverage in [0.88, 0.92], strict asserts "
          "0 at both sites, n_test 364 (family-out coverages NOT gated):")
    gate_lines, gate_failures = gate_strict_check(results)
    for line in gate_lines:
        print(line)

# --- 9. Save: ONE DataFrame, ONE write, unified columns. ---
csv_name = ("results_conformal_strict_v2_smoke.csv" if SMOKE
            else "results_conformal_strict_v2.csv")
csv_path = OUT_DIR / csv_name
if csv_path.exists():
    shutil.copy2(csv_path, OUT_DIR / (csv_name + ".backup.csv"))
    print(f"backup saved: {csv_name}.backup.csv")
results.to_csv(csv_path, index=False)
print(f"saved {csv_name}: {len(results)} rows")

# --- 10. Save the Stage 6-strict report. ---
report_name = ("conformal_strict_report_v2_smoke.md" if SMOKE
               else "conformal_strict_report_v2.md")
report_lines = [
    "# Perovskite v2 — Stage 6-strict conformal uncertainty report",
    "",
    "Exact split conformal, 90% nominal, tuned XGBoost, Magpie only.",
    "STRICT split: for each held-out metal, train + calibrate use",
    "ONLY rows with A != metal AND B != metal (18,207 rows); the",
    "held-out element is 0x in training and calibration at BOTH",
    "sites, with 0 shared composition groups. Stages 6/6b used",
    "B != metal only, so the held-out metal leaked in at the A",
    "site (357 rows) and through A/B-swapped twins.",
    "",
    "## Results",
    "",
    results.to_string(index=False),
    "",
]
if comparison is not None:
    report_lines += [
        "## Leaky vs strict — family-out coverage",
        "",
        comparison.to_string(index=False),
        "",
        "d_coverage = strict - leaky. The strict column is the honest one.",
        "",
    ]
report_lines += [
    "## Framing",
    "",
    "Random coverage is an empirical check of a 90% promise under",
    "exchangeability. Family-out coverage is an empirical observation",
    "under domain shift, where the guarantee does not apply. Coverage",
    "is NOT accuracy: a wide interval can cover while point",
    "predictions are worse than the mean. Always report coverage AND",
    "width AND point R2 together.",
    "",
    "## GATE 6-strict",
    "",
]
report_lines += gate_lines
report_lines += [
    "",
    "## Notes",
    "",
    "- experiment column: 'reproduction' for the random row,",
    "  'strict' for the family-out rows.",
    "- metal_in_train / metal_in_cal are the B-site counts (as in",
    "  Stages 6/6b); metal_in_train_A / metal_in_cal_A are the",
    "  A-site counts (new here); shared_groups counts composition",
    "  groups shared between test and train+calibration.",
    "- If GATE 6-strict failed on random coverage, the quantile code",
    "  is wrong — stop. Family-out coverages are reported, not gated.",
    "",
]
(OUT_DIR / report_name).write_text("\n".join(report_lines) + "\n")
print(f"saved {report_name}")

# --- GATE 6-strict verdict. ---
if SMOKE:
    print("STAGE 6-strict SMOKE done — code runs end to end. "
          "Now set SMOKE = False and run the full cell in Colab.")
elif gate_failures:
    print("GATE 6-strict: FAIL — " + "; ".join(gate_failures))
    raise AssertionError("GATE 6-strict FAILED: " + "; ".join(gate_failures))
else:
    print("GATE 6-strict: PASS — random coverage is ~0.90, strict asserts "
          "are 0 at both sites for all nine metals. "
          "Next: the manuscript rewrite.")
    print("STAGE 6-strict done — paste back the GATE 6-strict line and "
          "the leaky-vs-strict table.")
