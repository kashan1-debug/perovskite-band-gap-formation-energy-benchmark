# ============================================================
# v2 — STAGE 5-nested: Nested threshold selection for the
# band-gap classifier (ONE cell, paste into Colab)
# Run AFTER Stage 5 (GATE 5 PASS) in the same session, or after
# Setup B then Setup C in a fresh session. It does NO model
# retraining — it is pure arithmetic on the saved Stage 5
# out-of-fold predictions (predictions_bandgap_v2.parquet).
# Runs in seconds.
# WHY THIS CELL EXISTS: the manuscript's Table 3 reports the
# best F1 (0.528 at threshold 0.2) picked from the SAME pooled
# out-of-fold predictions it reports on. Picking the best of six
# thresholds on the same data you report on is selection: the
# reported F1 is optimistic by however much the best threshold
# beats the honest one. The thresholds were fixed in advance
# (0.1 ... 0.9), so the optimism is small — but it is still
# selection, and the audit asked for nested selection as the fix.
# This cell does it: split the pooled predictions into 5 outer
# folds by composition group; in each outer fold, pick the
# threshold that gives the best F1 on the OTHER four folds, then
# measure F1 on the held-out fold. The pooled outer-fold F1 is
# the honest estimate of "pick a threshold, then use it".
# WHAT IT DOES NOT DO: it does NOT re-run the classifier, and
# it does NOT change the split. Stage 5 used grouped 5-fold CV
# on composition_group — A/B-swapped twins share a composition
# group, so they can never be split across train and test, and
# the band-gap split was never the leaky B-out split. The only
# thing being fixed here is threshold selection.
# Paste back: the GATE 5-nested line and the nested-vs-naive table.
# ============================================================
# SMOKE TEST FLAG — leave False for the real Colab run.
# SMOKE=True uses the Stage 5 SMOKE files (4,000-row subsample,
# seed 0 only) and writes bandgap_nested_v2_smoke.csv instead.
# Use it only to check the code runs. The Table 3 reproduction
# check is skipped in SMOKE (the subsample has different numbers).
SMOKE = False

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold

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
print("SMOKE =", SMOKE, "(True = small test only, False = full run)")

THRESHOLDS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]

# --- 1. Load the saved Stage 5 OOF predictions + features (for groups). ---
pred_name = ("predictions_bandgap_v2_smoke.parquet" if SMOKE
             else "predictions_bandgap_v2.parquet")
pred_path = OUT_DIR / pred_name
feat_path = OUT_DIR / "features.parquet"
for p, name in [(pred_path, pred_name), (feat_path, "features.parquet")]:
    if not p.exists():
        raise FileNotFoundError(
            f"{name} not found in OUT_DIR. Run Stage 5 first "
            f"({'SMOKE' if SMOKE else 'full run'}), then this cell again."
        )
preds = pd.read_parquet(pred_path)
df = pd.read_parquet(feat_path)
print(f"{pred_name} shape:", preds.shape)
print("features.parquet shape:", df.shape, "(expected (18928, 150))")
c1 = preds[preds["task"] == "classification_metal_vs_nonmetal"].copy()
print("C1 rows:", len(c1), "(full run: 3 seeds x 18928 = 56784; SMOKE: 4000)")
if df.shape != (18928, 150):
    raise AssertionError("STOP: features.parquet is not (18928, 150).")

# --- 2. Pooled predictions: mean OOF probability per row across seeds. ---
# Same pooling as Stage 5's threshold table (mean OOF prob per row).
# row_idx is the row position in features.parquet.
piv = c1.pivot(index="row_idx", columns="seed", values="y_prob")
y_true_piv = c1.pivot(index="row_idx", columns="seed", values="y_true")
if not (y_true_piv.nunique(axis=1) == 1).all():
    raise AssertionError(
        "STOP: y_true disagrees across seeds for the same row — "
        "the predictions file is inconsistent.")
y_true = y_true_piv.iloc[:, 0].values.astype(int)
mean_prob = piv.mean(axis=1).values
row_idx = piv.index.values.astype(int)
groups = df["composition_group"].values[row_idx]
print(f"Pooled predictions: {len(row_idx)} rows, {int(y_true.sum())} non-metals "
      f"(expected 735 in the full run), {len(np.unique(groups))} composition groups")
if not SMOKE and (len(row_idx) != 18928 or int(y_true.sum()) != 735):
    raise AssertionError(
        f"STOP: pooled C1 predictions cover {len(row_idx)} rows with "
        f"{int(y_true.sum())} non-metals — expected 18928 rows / 735 "
        "non-metals. The Stage 5 file is not the full run.")
# Alignment check: y_true must match the band gap in features.
gap = df["band_gap"].values[row_idx]
if not ((gap > 0).astype(int) == y_true).all():
    raise AssertionError(
        "ALIGNMENT FAILED: y_true in the predictions file does not match "
        "band_gap in features.parquet. STOP.")
print("alignment predictions vs features (band_gap, row_idx): True")


def thr_metrics(y_t, y_p, thr):
    """Precision / recall / F1 at one threshold."""
    pred = (y_p >= thr).astype(int)
    return {
        "precision": float(precision_score(y_t, pred, zero_division=0)),
        "recall": float(recall_score(y_t, pred, zero_division=0)),
        "f1": float(f1_score(y_t, pred, zero_division=0)),
        "n_pred_nonmetal": int(pred.sum()),
    }


# --- 3. NAIVE (current manuscript): best F1 over the six thresholds, same data. ---
naive = []
for thr in THRESHOLDS:
    m = thr_metrics(y_true, mean_prob, thr)
    naive.append({"threshold": thr, **m})
naive_df = pd.DataFrame(naive)
best_naive = naive_df.loc[naive_df["f1"].idxmax()]
print("NAIVE threshold table — pooled OOF, all rows (this is Table 3):")
print(naive_df.to_string(index=False))
print(f"NAIVE best: threshold {best_naive['threshold']:.1f}, "
      f"F1 {best_naive['f1']:.3f}, precision {best_naive['precision']:.3f}, "
      f"recall {best_naive['recall']:.3f}")
if not SMOKE:
    # Hard verification: the naive table must reproduce the manuscript's
    # Table 3 (F1 0.528 at 0.2, precision 0.462, recall 0.616).
    # Tolerance is 0.01, not 0.001: the same code on a different
    # machine (Colab vs this VM) flips a handful of borderline rows
    # across a threshold, so a few thousandths of drift is expected
    # and is NOT a wrong file. A wrong file would be off by far more.
    ok = (abs(best_naive["threshold"] - 0.2) < 1e-9
          and abs(best_naive["f1"] - 0.528) < 0.01
          and abs(best_naive["precision"] - 0.462) < 0.01
          and abs(best_naive["recall"] - 0.616) < 0.01)
    print("VERIFICATION: naive best reproduces Table 3 "
          "(F1 0.528 at 0.2, P 0.462, R 0.616):", "PASS" if ok else "FAIL")
    if not ok:
        raise AssertionError(
            "STOP: the naive threshold table does NOT reproduce Table 3. "
            "The predictions file is not the one the manuscript used — "
            "do not run the nested selection on the wrong inputs.")

# --- 4. NESTED: pick the threshold on inner folds, score on the outer fold. ---
# GroupKFold on composition_group, 5 outer folds. In each outer fold,
# the threshold is chosen to maximise F1 on the other four folds
# (ties: the smallest threshold wins — it finds more non-metals).
# The outer fold is then scored at that fold's chosen threshold.
# The pooled nested F1 concatenates all outer folds at their own
# chosen thresholds: the honest "pick a threshold, then use it" number.
cv = GroupKFold(n_splits=5)
fold_rows = []
outer_pred = np.zeros(len(y_true), dtype=int)
outer_thr = np.zeros(len(y_true))
for fold, (inner_idx, outer_idx) in enumerate(cv.split(mean_prob, y_true, groups)):
    inner_f1 = []
    for thr in THRESHOLDS:
        inner_f1.append(thr_metrics(y_true[inner_idx], mean_prob[inner_idx], thr)["f1"])
    chosen = THRESHOLDS[int(np.argmax(inner_f1))]
    m = thr_metrics(y_true[outer_idx], mean_prob[outer_idx], chosen)
    outer_pred[outer_idx] = (mean_prob[outer_idx] >= chosen).astype(int)
    outer_thr[outer_idx] = chosen
    fold_rows.append({
        "fold": fold,
        "threshold_chosen": chosen,
        "n_test": int(len(outer_idx)),
        "n_nonmetal": int(y_true[outer_idx].sum()),
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
    })
    print(f"[outer fold {fold}] threshold chosen on inner folds: {chosen:.1f} "
          f"(inner F1s: {[round(v, 3) for v in inner_f1]}) -> outer F1 "
          f"{m['f1']:.3f}, P {m['precision']:.3f}, R {m['recall']:.3f}, "
          f"n_nonmetal {int(y_true[outer_idx].sum())}")
fold_df = pd.DataFrame(fold_rows)
nested_pooled = {
    "precision": float(precision_score(y_true, outer_pred, zero_division=0)),
    "recall": float(recall_score(y_true, outer_pred, zero_division=0)),
    "f1": float(f1_score(y_true, outer_pred, zero_division=0)),
}
print("NESTED — pooled across outer folds (each fold at its own chosen threshold):")
print(f"  pooled F1 {nested_pooled['f1']:.3f}, precision "
      f"{nested_pooled['precision']:.3f}, recall {nested_pooled['recall']:.3f}")
print(f"  per-fold F1 mean {fold_df['f1'].mean():.3f} +/- "
      f"{fold_df['f1'].std(ddof=1):.3f}; chosen thresholds: "
      f"{fold_df['threshold_chosen'].tolist()}")
optimism = float(best_naive["f1"] - nested_pooled["f1"])
print(f"  SELECTION OPTIMISM (naive best F1 - nested pooled F1): {optimism:.3f}")
print("  (Positive means the manuscript's Table 3 best-F1 was optimistic "
      "by this much; the nested number is the honest one to quote.)")

# --- 5. GATE 5-nested. ---
gate_lines = []
gate_failures = []
if SMOKE:
    print("GATE 5-nested: SKIPPED in SMOKE mode — smoke uses a 4,000-row "
          "subsample, so Table 3 cannot be reproduced.")
    gate_lines.append("GATE 5-nested: SKIPPED (SMOKE mode — no Table 3 check).")
else:
    if len(fold_df) == 5 and (fold_df["n_nonmetal"] > 0).all():
        gate_lines.append("  [PASS] nested selection completed on 5 outer folds, "
                          "every fold has non-metals in test")
    else:
        gate_failures.append("nested selection did not complete on 5 folds")
        gate_lines.append("  [FAIL] nested selection incomplete")
    gate_lines.append(f"  [PASS] naive best reproduces Table 3: F1 "
                      f"{best_naive['f1']:.3f} at {best_naive['threshold']:.1f}")
    gate_lines.append(f"  [PASS] nested pooled F1 {nested_pooled['f1']:.3f} "
                      f"(optimism {optimism:+.3f} vs naive)")

# --- 6. Save the results. ---
csv_name = "bandgap_nested_v2_smoke.csv" if SMOKE else "bandgap_nested_v2.csv"
out_rows = fold_df.copy()
out_rows["experiment"] = "smoke" if SMOKE else "nested"
pooled_row = pd.DataFrame([{
    "fold": "pooled", "threshold_chosen": "per-fold",
    "n_test": int(len(y_true)), "n_nonmetal": int(y_true.sum()),
    "precision": nested_pooled["precision"], "recall": nested_pooled["recall"],
    "f1": nested_pooled["f1"], "experiment": "smoke" if SMOKE else "nested",
}])
pd.concat([out_rows, pooled_row], ignore_index=True).to_csv(
    OUT_DIR / csv_name, index=False)
print(f"saved {csv_name}: {len(fold_df) + 1} rows (5 folds + pooled)")
report_name = ("bandgap_nested_report_v2_smoke.md" if SMOKE
               else "bandgap_nested_report_v2.md")
report_lines = [
    "# Perovskite v2 — Stage 5-nested nested threshold selection report",
    "",
    "Pure arithmetic on the saved Stage 5 out-of-fold predictions",
    "(predictions_bandgap_v2.parquet, C1 task, mean OOF probability",
    "across seeds). No model retraining, no split change. Stage 5",
    "used grouped 5-fold CV on composition_group, so A/B-swapped",
    "twins were never split across train and test — the band-gap",
    "split was never the leaky B-out split. This cell fixes only",
    "threshold selection.",
    "",
    "## Naive threshold table (Table 3 — best F1 picked on the same data)",
    "",
    naive_df.to_string(index=False),
    "",
    f"Naive best: threshold {best_naive['threshold']:.1f}, "
    f"F1 {best_naive['f1']:.3f}, precision {best_naive['precision']:.3f}, "
    f"recall {best_naive['recall']:.3f}.",
    "",
    "## Nested threshold selection (5 outer folds by composition group)",
    "",
    fold_df.to_string(index=False),
    "",
    f"Pooled across outer folds (each fold at its own chosen threshold): "
    f"F1 {nested_pooled['f1']:.3f}, precision {nested_pooled['precision']:.3f}, "
    f"recall {nested_pooled['recall']:.3f}.",
    f"Per-fold F1 mean {fold_df['f1'].mean():.3f} +/- "
    f"{fold_df['f1'].std(ddof=1):.3f}; chosen thresholds: "
    f"{fold_df['threshold_chosen'].tolist()}.",
    "",
    f"Selection optimism (naive best F1 - nested pooled F1): {optimism:.3f}.",
    "The nested pooled F1 is the honest number to quote for",
    "'pick a threshold, then use it'.",
    "",
    "## GATE 5-nested",
    "",
]
report_lines += gate_lines
report_lines += [
    "",
    "## Notes",
    "",
    "- experiment column: 'nested' for the full run, 'smoke' for test runs.",
    "- Ties in the inner-fold F1 are broken by taking the smallest",
    "  threshold (it finds more non-metals).",
    "- If the optimism is small (a few hundredths), the manuscript's",
    "  Table 3 conclusion stands with the nested number beside it.",
    "",
]
(OUT_DIR / report_name).write_text("\n".join(report_lines) + "\n")
print(f"saved {report_name}")

# --- GATE 5-nested verdict. ---
if SMOKE:
    print("STAGE 5-nested SMOKE done — code runs end to end. "
          "Now set SMOKE = False and run the full cell in Colab.")
elif gate_failures:
    print("GATE 5-nested: FAIL — " + "; ".join(gate_failures))
    raise AssertionError("GATE 5-nested FAILED: " + "; ".join(gate_failures))
else:
    print(f"GATE 5-nested: PASS — naive reproduces Table 3, nested pooled "
          f"F1 {nested_pooled['f1']:.3f} (optimism {optimism:+.3f}).")
    print("STAGE 5-nested done — paste back the GATE 5-nested line and "
          "the nested-vs-naive table.")
