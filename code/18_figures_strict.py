# ============================================================
# v2 — STAGE 7-strict: Figures 2, 3, 5(b) from the STRICT results
# + strict Spearman for Table 9 (ONE cell, paste into Colab)
# Run AFTER the strict cells (Stages 3d, 3d-seeds, 6-strict) in the
# same session, or after Setup B then Setup C in a fresh session.
# It reads ONLY the saved v2 CSVs/parquets from Drive — it does NO
# modelling, NO retraining, NO new numbers. Every number in a figure
# or in Table 9 comes from a file read in this cell, never typed by hand.
# It saves 3 figures at 300 dpi to OUT_DIR / figures/ (OVERWRITING the
# old leaky fig2, fig3 and fig5 files — the old versions stay in the
# GitHub repo until the repo sync) and writes the strict Spearman values
# to results_spearman_strict_v2.csv + figures_strict_report_v2.md.
# Full run takes about 2 minutes. If any input file is missing, it
# lists which one and STOPS.
# Paste back: the GATE 7-strict line and the three Spearman values.
# ============================================================
# SMOKE TEST FLAG — leave False for the real Colab run.
# SMOKE=True uses only the 3 smoke families (Mg, Te, W) for the
# strict figures and Spearman, and writes figures_smoke/ and
# *_smoke files instead. The smoke values are NOT the manuscript
# numbers — use it only to check the code runs. (The B-out/X-out,
# band-gap and conformal files are small and already complete, so
# they are used in full even in SMOKE mode.)
SMOKE = False

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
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
print("SMOKE =", SMOKE, "(True = 3 families only, False = full run)")

checks = []  # (check, PASS/FAIL) — printed at the end, saved in the report.


def _check(name, ok):
    status = "PASS" if ok else "FAIL"
    checks.append((name, status))
    print(f"  [{status}] {name}")
    return ok


SMOKE_FAMILIES = ["Mg", "Te", "W"]

# --- 1. Inputs: 8 files, all read-only. ---
# No modelling here — if a file is missing, list it and STOP.
# Do not plot with a missing file; a half-made figure is worse
# than no figure, because it looks finished.
INPUTS = {
    "strict_pred": OUT_DIR / "predictions_strict_v2.parquet",
    "strict_seeds_pred": OUT_DIR / "predictions_strict_seeds_v2.parquet",
    "strict_csv": OUT_DIR / "results_strict_v2.csv",
    "strict_seeds_csv": OUT_DIR / "results_strict_seeds_v2.csv",
    "family_pred": OUT_DIR / "predictions_family_v2.parquet",
    "family_csv": OUT_DIR / "results_family_v2.csv",
    "bandgap": OUT_DIR / "results_bandgap_v2.csv",
    "conformal_strict": OUT_DIR / "results_conformal_strict_v2.csv",
}
missing = [k for k, p in INPUTS.items() if not p.exists()]
if missing:
    print("MISSING input files — STOP. Run the stage that makes each one:")
    for k in missing:
        print(f"  {k}: {INPUTS[k].name} (expected in OUT_DIR)")
    raise FileNotFoundError("Stage 7-strict inputs missing: " + ", ".join(missing))
for k, p in INPUTS.items():
    print(f"found {k}: {p.name}")

sp0 = pd.read_parquet(INPUTS["strict_pred"])
sps = pd.read_parquet(INPUTS["strict_seeds_pred"])
sc0 = pd.read_csv(INPUTS["strict_csv"])
scs = pd.read_csv(INPUTS["strict_seeds_csv"])
fp = pd.read_parquet(INPUTS["family_pred"])
fam_csv = pd.read_csv(INPUTS["family_csv"])
bg = pd.read_csv(INPUTS["bandgap"])
cs = pd.read_csv(INPUTS["conformal_strict"])
print(f"strict pred (seed 0): {len(sp0)} | strict seeds pred: {len(sps)} | "
      f"strict csv: {len(sc0)} | strict seeds csv: {len(scs)} | "
      f"family pred: {len(fp)} | family csv: {len(fam_csv)} | "
      f"bandgap: {len(bg)} | conformal strict: {len(cs)}")

# Row counts: the verified counts from the real Colab runs.
if not SMOKE:
    _check("strict pred rows == 56784 (52 x 3 x 364)", len(sp0) == 56784)
    _check("strict seeds pred rows == 113568 (2 seeds x 52 x 3 x 364)",
           len(sps) == 113568)
    _check("strict csv rows == 156", len(sc0) == 156)
    _check("strict seeds csv rows == 312", len(scs) == 312)
    _check("family csv rows == 118", len(fam_csv) == 118)
    _check("bandgap csv rows == 22", len(bg) == 22)
    _check("conformal strict csv rows == 10", len(cs) == 10)
_check("family pred has B and X rows",
       set(fp["family_type"].unique().tolist()) == {"B", "X"})
_check("family pred has Ridge and XGBoost",
       set(fp["model"].unique().tolist()) == {"Ridge", "XGBoost"})
_check("strict pred feature sets are magpie/siteaware/nob",
       set(sp0["feature_set"].unique().tolist()) == {"magpie", "siteaware", "nob"})
_check("strict seeds pred seeds are 1 and 2",
       sorted(sps["seed"].unique().tolist()) == [1, 2])
_check("conformal strict has random + 9 family-out rows",
       len(cs) == 10 and (cs["test"] == "random").sum() == 1
       and cs["test"].str.startswith("family-out").sum() == 9)

# SMOKE: keep only the 3 smoke families in the STRICT predictions/CSVs.
if SMOKE:
    sp0 = sp0[sp0["family"].isin(SMOKE_FAMILIES)].copy()
    sps = sps[sps["family"].isin(SMOKE_FAMILIES)].copy()
    sc0 = sc0[sc0["family"].isin(SMOKE_FAMILIES)].copy()
    scs = scs[scs["family"].isin(SMOKE_FAMILIES)].copy()
    print(f"SMOKE: strict rows kept: seed 0 {len(sp0)}, seeds 1-2 {len(sps)}")

FIG_DIR = OUT_DIR / ("figures_smoke" if SMOKE else "figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
print("figures go to:", FIG_DIR)

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12,
                     "axes.labelsize": 11, "xtick.labelsize": 10,
                     "ytick.labelsize": 10, "legend.fontsize": 10})


def save_fig(fig, name):
    """Save one figure at 300 dpi and check the file landed."""
    path = FIG_DIR / name
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    ok = path.exists() and path.stat().st_size > 0
    print(f"saved {name} ({path.stat().st_size // 1024} KB, 300 dpi)")
    return ok


# --- 2. Pooled scores, computed twice (r2_score and sums of squares). ---
def pooled_from_preds(sub):
    yt = sub["y_true"].values
    yp = sub["y_pred"].values
    return {"r2": float(r2_score(yt, yp)),
            "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
            "mae": float(mean_absolute_error(yt, yp)),
            "n": int(len(yt))}


def pooled_manual(sub):
    yt = sub["y_true"].values
    yp = sub["y_pred"].values
    ss_res = float(((yt - yp) ** 2).sum())
    ss_tot = float(((yt - yt.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot


def pooled_spearman(sub):
    # Spearman = Pearson on ranks. [0] is the correlation (works on
    # every scipy version); the p-value is not needed here.
    return float(spearmanr(sub["y_true"].values, sub["y_pred"].values)[0])


# --- 3. Cross-check: per-family R2 from the prediction files must match
# the CSVs. If a CSV row disagrees with its own predictions, STOP — the
# figure would be built on a file that does not match its own numbers.
def check_family_r2(pred_df, csv_df, label, seed_col=False):
    bad = 0
    for r in csv_df.itertuples():
        if seed_col:
            sub = pred_df[(pred_df["seed"] == r.seed)
                          & (pred_df["feature_set"] == r.feature_set)
                          & (pred_df["family"] == r.family)]
        else:
            sub = pred_df[(pred_df["feature_set"] == r.feature_set)
                          & (pred_df["family"] == r.family)]
        if len(sub) != int(r.n_test):
            bad += 1
            continue
        got = float(r2_score(sub["y_true"], sub["y_pred"]))
        if abs(got - float(r.r2)) > 0.001:
            bad += 1
    _check(f"per-family R2 predictions vs CSV ({label}): "
           f"{len(csv_df) - bad}/{len(csv_df)} rows agree", bad == 0)


check_family_r2(sp0, sc0, "strict seed 0")
check_family_r2(sps, scs, "strict seeds 1-2", seed_col=True)

bad = 0
for r in fam_csv.itertuples():
    sub = fp[(fp["family_type"] == r.family_type)
             & (fp["family"] == r.family)
             & (fp["model"] == r.model)]
    if len(sub) != int(r.n_test):
        bad += 1
        continue
    got = float(r2_score(sub["y_true"], sub["y_pred"]))
    if abs(got - float(r.r2)) > 0.001:
        bad += 1
_check(f"per-family R2 family predictions vs CSV: "
       f"{len(fam_csv) - bad}/{len(fam_csv)} rows agree", bad == 0)

# --- 4. Strict pooled R2 per seed + pooled Spearman per seed. ---
# Spearman is pooled over ALL held-out predictions of that seed
# (18,928 rows), the same pooling as R2 — never the mean of
# per-family Spearman values.
FEATURE_SETS = ["magpie", "siteaware", "nob"]
LABELS = {"magpie": "Magpie", "siteaware": "Site-aware", "nob": "No-B"}

strict_pooled = {}   # (seed, feature_set) -> pooled dict
strict_spear = {}    # (seed, feature_set) -> pooled Spearman
for seed, pdf in [(0, sp0), (1, sps[sps["seed"] == 1]),
                  (2, sps[sps["seed"] == 2])]:
    for fs in FEATURE_SETS:
        sub = pdf[pdf["feature_set"] == fs]
        pm = pooled_from_preds(sub)
        pm2 = pooled_manual(sub)
        _check(f"pooled strict seed {seed} {fs} R2: two methods agree "
               f"({pm['r2']:.3f} vs {pm2:.3f})", abs(pm["r2"] - pm2) < 1e-9)
        strict_pooled[(seed, fs)] = pm
        strict_spear[(seed, fs)] = pooled_spearman(sub)

# Mean +- sd across seeds, per feature set (the Table 9 style:
# the R2 column already reports mean +- sd, so Spearman does too).
spear_rows = []
for fs in FEATURE_SETS:
    vals = [strict_spear[(s, fs)] for s in (0, 1, 2)]
    r2vals = [strict_pooled[(s, fs)]["r2"] for s in (0, 1, 2)]
    spear_rows.append({
        "feature_set": fs, "model": "XGBoost",
        "n": int(strict_pooled[(0, fs)]["n"]),
        "spearman_seed0": vals[0],
        "spearman_seed1": vals[1],
        "spearman_seed2": vals[2],
        "spearman_mean": float(np.mean(vals)),
        "spearman_sd": float(np.std(vals, ddof=1)),
        "r2_mean": float(np.mean(r2vals)),
        "r2_sd": float(np.std(r2vals, ddof=1)),
    })
    print(f"  {LABELS[fs]}: Spearman seed 0 {vals[0]:.3f}, "
          f"mean +- sd {np.mean(vals):.3f} +- {np.std(vals, ddof=1):.3f} | "
          f"R2 mean +- sd {np.mean(r2vals):.3f} +- {np.std(r2vals, ddof=1):.3f}")

# Per-family Spearman (seed 0): the pooled number must not hide a
# failure to rank inside a new family — report the range beside it.
fam_spear = {}
for fs in FEATURE_SETS:
    vals = [pooled_spearman(sub)
            for _, sub in sp0[sp0["feature_set"] == fs].groupby("family")]
    fam_spear[fs] = vals
    print(f"  {LABELS[fs]} per-family Spearman (seed 0): "
          f"min {min(vals):.3f}, max {max(vals):.3f}, "
          f"positive {sum(v > 0 for v in vals)}/{len(vals)}")

# --- 5. Fig 2 numbers: B-out and X-out pooled, from Stage 4 predictions. ---
fam_pooled = {}
for (ft, model), sub in fp.groupby(["family_type", "model"]):
    pm = pooled_from_preds(sub)
    pm2 = pooled_manual(sub)
    _check(f"pooled {ft}-out {model} R2: two methods agree "
           f"({pm['r2']:.3f} vs {pm2:.3f})", abs(pm["r2"] - pm2) < 1e-9)
    fam_pooled[(ft, model)] = pm
b_ridge = fam_pooled[("B", "Ridge")]["r2"]
b_xgb = fam_pooled[("B", "XGBoost")]["r2"]
x_ridge = fam_pooled[("X", "Ridge")]["r2"]
x_xgb = fam_pooled[("X", "XGBoost")]["r2"]
strict_r2s = [strict_pooled[(s, "magpie")]["r2"] for s in (0, 1, 2)]
strict_mean = float(np.mean(strict_r2s))
strict_sd = float(np.std(strict_r2s, ddof=1))
strict_n = strict_pooled[(0, "magpie")]["n"]
print(f"  Fig 2 strict bar: {strict_mean:.3f} +- {strict_sd:.3f} "
      f"(Magpie, mean +- sd over seeds 0-2)")
print(f"  Fig 2 B-out: Ridge {b_ridge:.3f}, XGBoost {b_xgb:.3f} | "
      f"X-out: XGBoost {x_xgb:.3f}, Ridge {x_ridge:.3f}")

# --- 6. Fig 2 — Family-out pooled R2: three panels, honest scale. ---
# X-out Ridge is about -9.96. Plotting it on the same linear scale as
# the others (0.09-0.44) would crush the chart to a flat line, so
# the Ridge bar is drawn to the axis floor (-1) with hatching and
# labelled with its TRUE value — the bar is a marker, not the value.
fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharey=False)
axes[0].bar(["XGBoost"], [strict_mean], yerr=[strict_sd], capsize=5,
            color="#DD8452")
axes[0].axhline(0, color="grey", linewidth=0.8)
axes[0].set_title(f"Strict leave-one-element-out\n(pooled, n = {strict_n:,},\n"
                  f"mean +- sd over seeds 0-2)")
axes[0].set_ylabel("Pooled R²")
axes[0].set_ylim(-0.2, 0.6)
axes[0].text(0, strict_mean + strict_sd + 0.03,
             f"{strict_mean:.3f} +- {strict_sd:.3f}", ha="center")
axes[1].bar(["Ridge", "XGBoost"], [b_ridge, b_xgb],
            color=["#4C72B0", "#DD8452"])
axes[1].axhline(0, color="grey", linewidth=0.8)
axes[1].set_title(f"Leave-one-B-site-element-out\n"
                  f"(pooled, n = {fam_pooled[('B', 'Ridge')]['n']:,})")
axes[1].set_ylim(-0.2, 0.45)
for i, v in enumerate([b_ridge, b_xgb]):
    axes[1].text(i, v + 0.02, f"{v:.3f}", ha="center")
axes[2].bar(["XGBoost"], [x_xgb], color="#DD8452")
axes[2].bar(["Ridge"], [-1.0], color="#4C72B0", hatch="///",
            edgecolor="#4C72B0")
axes[2].axhline(0, color="grey", linewidth=0.8)
axes[2].set_title(f"Leave-one-X-out\n"
                  f"(pooled, n = {fam_pooled[('X', 'Ridge')]['n']:,})")
axes[2].set_ylim(-1.2, 0.6)
axes[2].text(0, x_xgb + 0.03, f"{x_xgb:.3f}", ha="center")
# Annotation INSIDE the hatched Ridge bar (white text), in
# SHORT lines so it fits inside the bar and can never overlap
# the x-tick labels below the axis.
axes[2].text(1, -0.5, f"Ridge R² =\n{x_ridge:.2f}\n(off scale)",
             ha="center", va="center", fontsize=9, color="white",
             fontweight="bold")
fig.suptitle("Fig 2 — Family-out pooled R² (Magpie only)")
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig2_ok = save_fig(fig, "fig2_familyout_r2.png")

# --- 7. Fig 3 — Parity: strict leave-one-element-out, seed 0. ---
# One panel per feature set, y = x line, pooled R2/RMSE on each panel.
# Points are subsampled to 5,000 per panel for speed.
fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharex=True, sharey=True)
rng = np.random.RandomState(0)
for ax, fs in zip(axes, FEATURE_SETS):
    sub = sp0[sp0["feature_set"] == fs]
    pm = strict_pooled[(0, fs)]
    idx = rng.choice(len(sub), size=min(5000, len(sub)), replace=False)
    s = sub.iloc[idx]
    ax.scatter(s["y_true"], s["y_pred"], s=6, alpha=0.35)
    lo = min(s["y_true"].min(), s["y_pred"].min())
    hi = max(s["y_true"].max(), s["y_pred"].max())
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.2, label="y = x")
    ax.set_title(f"{LABELS[fs]}\npooled R² = {pm['r2']:.3f}, "
                 f"RMSE = {pm['rmse']:.3f}")
    ax.set_xlabel("True e_form per atom (eV/atom)")
    ax.legend(loc="upper left")
axes[0].set_ylabel("Predicted e_form per atom (eV/atom)")
fig.suptitle("Fig 3 — Parity, strict leave-one-element-out predictions "
             "(tuned XGBoost, seed 0)")
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig3_ok = save_fig(fig, "fig3_parity_xgb.png")

# --- 8. Fig 5 — Band-gap threshold (unchanged) + strict conformal (new). ---
# (a) is reproduced exactly as in Stage 7 (per-seed means from the
# Stage 5 threshold rows): the band-gap section was never on the leaky
# split, so panel (a) does not change. Only panel (b) is new.
c1_thr = bg[bg["task"] == "classification_threshold"]
thr_sum = (c1_thr.groupby("threshold")[["precision", "recall", "f1"]]
           .mean().reset_index())
strict_rows = cs[cs["test"].str.startswith("family-out")]
_check("strict conformal: held-out metal absent from train and cal, "
       "both sites, all 9 metals",
       bool((strict_rows["metal_in_train"] == 0).all()
            and (strict_rows["metal_in_cal"] == 0).all()
            and (strict_rows["metal_in_train_A"] == 0).all()
            and (strict_rows["metal_in_cal_A"] == 0).all()
            and (strict_rows["shared_groups"] == 0).all()))
conf_labels = {"random": "Random", "family-out Te": "Te",
               "family-out W": "W", "family-out Mg": "Mg"}
_check("strict conformal panel (b) has random + Te + W + Mg",
       set(conf_labels) <= set(cs["test"].tolist()))
conf_plot = cs[cs["test"].isin(conf_labels)].copy()
conf_plot["label"] = conf_plot["test"].map(conf_labels)
conf_plot["order"] = conf_plot["label"].map(
    {"Random": 0, "Te": 1, "W": 2, "Mg": 3})
conf_plot = conf_plot.sort_values("order")
fig, axes = plt.subplots(1, 2, figsize=(9, 5))
axes[0].plot(thr_sum["threshold"], thr_sum["precision"], "o-",
             label="Precision")
axes[0].plot(thr_sum["threshold"], thr_sum["recall"], "s-",
             label="Recall")
axes[0].plot(thr_sum["threshold"], thr_sum["f1"], "^-", label="F1")
axes[0].set_xlabel("Threshold (non-metal probability)")
axes[0].set_ylabel("Score")
axes[0].set_title("(a) Band-gap screening vs threshold\n"
                  "(grouped CV, pooled across seeds)")
axes[0].set_ylim(-0.05, 1.05)
axes[0].legend(loc="center right")
axes[1].bar(conf_plot["label"], conf_plot["coverage"],
            color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
axes[1].axhline(0.90, color="red", linestyle="--", linewidth=1.2,
                label="Nominal 0.90")
axes[1].set_ylabel("Coverage")
axes[1].set_title("(b) Conformal coverage (90% nominal)\n"
                  "strict leave-one-element-out")
axes[1].set_ylim(0.5, 1.0)
axes[1].legend(loc="lower left")
fig.suptitle("Fig 5 — Band-gap threshold and conformal coverage")
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig5_ok = save_fig(fig, "fig5_bandgap_conformal.png")

# --- 9. Save the Spearman table + the report. ---
spear_name = ("results_spearman_strict_v2_smoke.csv" if SMOKE
              else "results_spearman_strict_v2.csv")
pd.DataFrame(spear_rows).to_csv(OUT_DIR / spear_name, index=False)
print(f"saved {spear_name}: {len(spear_rows)} rows "
      f"(one per feature set, pooled over {spear_rows[0]['n']:,} "
      f"held-out rows per seed)")


def f3(v):
    return f"{v:.3f}"


report_lines = [
    "# Perovskite v2 — Figures 2, 3, 5(b) (strict) + Table 9 Spearman",
    "",
    ("SMOKE run — strict values from 3 families only (Mg, Te, W), "
     "NOT the manuscript numbers." if SMOKE else
     "Full run — every number below comes from a saved v2 file read in "
     "this cell, never typed by hand."),
    "",
    "## Table 9 — Pooled Spearman, strict leave-one-element-out",
    "",
    "| Model | Pooled Spearman (seed 0) | Pooled Spearman (mean +- sd, seeds 0-2) |",
    "|---|---|---|",
]
for row in spear_rows:
    report_lines.append(
        f"| {LABELS[row['feature_set']]} XGBoost | {f3(row['spearman_seed0'])} | "
        f"{f3(row['spearman_mean'])} +- {f3(row['spearman_sd'])} |")
report_lines += [
    "",
    "Pooled over all 18,928 held-out predictions per seed. "
    "For Table 9, use the mean +- sd column (it matches the R2 column's style).",
    "",
    "Per-family Spearman (seed 0), reported beside the pooled value so a "
    "strong pooled score cannot hide a failure to rank inside a new family:",
    "",
]
for fs in FEATURE_SETS:
    vals = fam_spear[fs]
    report_lines.append(
        f"- {LABELS[fs]}: per-family Spearman range "
        f"{min(vals):.3f} to {max(vals):.3f}, "
        f"positive in {sum(v > 0 for v in vals)}/{len(vals)} families.")
report_lines += [
    "",
    "## Figure 2 — Pooled family-out R2 (Magpie only)",
    "",
    f"- Strict leave-one-element-out, XGBoost: {strict_mean:.3f} +- {strict_sd:.3f} "
    f"(mean +- sd over seeds 0-2, n = {strict_n:,} per seed).",
    f"- Leave-one-B-site-element-out: Ridge {b_ridge:.3f}, XGBoost {b_xgb:.3f}.",
    f"- Leave-one-X-out: XGBoost {x_xgb:.3f}; Ridge {x_ridge:.3f} "
    f"(drawn truncated, annotated as off scale).",
    "",
    "## Figure 3 — Parity, strict leave-one-element-out (seed 0)",
    "",
]
for fs in FEATURE_SETS:
    pm = strict_pooled[(0, fs)]
    report_lines.append(
        f"- {LABELS[fs]}: pooled R2 {pm['r2']:.3f}, RMSE {pm['rmse']:.3f}, "
        f"MAE {pm['mae']:.3f} (n = {pm['n']:,}).")
report_lines += [
    "",
    "## Figure 5(b) — Strict conformal coverage (90% nominal)",
    "",
]
for r in conf_plot.itertuples():
    report_lines.append(f"- {r.label}: coverage {r.coverage:.3f}.")
report_lines += [
    "",
    "Panel (a) is unchanged from Stage 7 (the band-gap section was never "
    "on the leaky split).",
    "",
]
report_name = ("figures_strict_report_v2_smoke.md" if SMOKE
               else "figures_strict_report_v2.md")
(OUT_DIR / report_name).write_text("\n".join(report_lines) + "\n")
print(f"saved {report_name}")

# --- 10. GATE 7-strict — figures exist at 300 dpi, report exists. ---
fig_checks = {"fig2_familyout_r2.png": fig2_ok,
              "fig3_parity_xgb.png": fig3_ok,
              "fig5_bandgap_conformal.png": fig5_ok}
for name, ok in fig_checks.items():
    p = FIG_DIR / name
    dpi_ok = False
    if p.exists():
        with Image.open(p) as im:
            dpi = im.info.get("dpi", (0, 0))
            dpi_ok = abs(dpi[0] - 300) < 1 and abs(dpi[1] - 300) < 1
    _check(f"figure {name} exists at 300 dpi", bool(ok) and dpi_ok)
_check(f"report {report_name} exists",
       (OUT_DIR / report_name).exists()
       and (OUT_DIR / report_name).stat().st_size > 0)
_check(f"Spearman table {spear_name} exists",
       (OUT_DIR / spear_name).exists()
       and (OUT_DIR / spear_name).stat().st_size > 0)
failed = [n for n, s in checks if s == "FAIL"]
if failed:
    print("GATE 7-strict: FAIL — " + "; ".join(failed))
    raise AssertionError("GATE 7-strict FAILED: " + "; ".join(failed))
print("GATE 7-strict: PASS — Figures 2, 3 and 5(b) regenerated from the "
      "strict results at 300 dpi; strict Spearman computed for Table 9; "
      "every figure value matches its source file.")
print("STAGE 7-strict done — paste back the GATE 7-strict line and the "
      "three Spearman (mean +- sd) values.")
for row in spear_rows:
    print(f"  Table 9 Spearman {LABELS[row['feature_set']]}: "
          f"{row['spearman_mean']:.3f} +- {row['spearman_sd']:.3f}")
