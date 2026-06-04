"""
scripts/make_plots.py — Presentation figure generator.

Outputs to results/figures/:
  01_auroc_per_fold.png          — per-fold AUROC bars: Glaucoma, OIMHS 10/90, OIMHS 80/20
  02_per_class_auroc.png         — per-class OvR AUROC breakdown: Glaucoma + OIMHS
  03_training_curves.png         — training AUC curves across all epochs, best fold highlighted
  04_oimhs_data_scaling.png      — OIMHS 10/90 vs 80/20 side-by-side + data size annotation
  05_summary_comparison.png      — headline mean AUROC ± std bar chart

Usage:
  python scripts/make_plots.py
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT    = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── palette ───────────────────────────────────────────────────────────────────
C_GLAU   = "#4C72B0"   # blue
C_OIMHS  = "#DD8452"   # orange
C_OIMHS2 = "#C44E52"   # red  (80/20)
GREY     = "#888888"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

# ── load ──────────────────────────────────────────────────────────────────────
glau     = pd.read_csv(ROOT / "results/glaucoma/eval_metrics.csv")
oimhs    = pd.read_csv(ROOT / "results/oimhs/eval_metrics.csv")
glau_s   = pd.read_csv(ROOT / "results/glaucoma/summary.csv")
oimhs_s  = pd.read_csv(ROOT / "results/oimhs/summary.csv")
oimhs80  = pd.read_csv(ROOT / "results/oimhs_ratio80/summary.csv")
oimhs80h = pd.read_csv(ROOT / "results/oimhs_ratio80/fold_history.csv")
glau_h   = pd.read_csv(ROOT / "results/glaucoma/fold_history.csv")
oimhs_h  = pd.read_csv(ROOT / "results/oimhs/fold_history.csv")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 — Per-fold AUROC: Glaucoma | OIMHS 10/90 | OIMHS 80/20
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
fig.suptitle("Per-Fold Best AUROC", fontsize=14, fontweight="bold", y=1.02)

panels = [
    (axes[0], glau_s["best_auc"],  C_GLAU,   "Glaucoma\n(10-fold, ~10% train\n~110 vols/fold)"),
    (axes[1], oimhs_s["best_auc"], C_OIMHS,  "OIMHS\n(10-fold, ~10% train\n~12 vols/fold)"),
    (axes[2], oimhs80["best_auc"], C_OIMHS2, "OIMHS\n(80/20 split, 80% train\n~98 vols/split)"),
]

for ax, aucs, colour, title in panels:
    x    = np.arange(len(aucs))
    bars = ax.bar(x, aucs, color=colour, alpha=0.82, width=0.6, zorder=3)
    mean = aucs.mean()
    ax.axhline(mean, color=colour, lw=2, ls="--",
               label=f"Mean = {mean:.3f} ± {aucs.std():.3f}")
    ax.axhline(0.5, color=GREY, lw=1, ls=":", alpha=0.7, label="Chance (0.5)")
    for bar, v in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.006,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_title(title, fontsize=10.5)
    ax.set_xlabel("Fold / Split")
    ax.set_ylabel("AUROC")
    ax.set_xticks(x)
    ax.set_ylim(0.3, 0.92)
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(axis="y", alpha=0.3, zorder=0)

plt.tight_layout()
plt.savefig(OUT_DIR / "01_auroc_per_fold.png", bbox_inches="tight")
plt.close()
print("Saved 01_auroc_per_fold.png")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 — Per-class OvR AUROC breakdown
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
fig.suptitle("Per-Class OvR AUROC — Mean ± Std across Folds",
             fontsize=13, fontweight="bold", y=1.02)

panels = [
    (axes[0], glau,  "Glaucoma",
     ["Normal", "POAG"],           ["#6BAED6", "#2171B5"],    C_GLAU),
    (axes[1], oimhs, "OIMHS (10-fold)",
     ["Stage 2", "Stage 3", "Stage 4"], ["#FDAE6B", "#E6550D", "#7F2704"], C_OIMHS),
]

for ax, df, title, cls_names, colours, base_c in panels:
    n   = len(cls_names)
    x   = np.arange(n)
    m   = [df[f"class{c}_auroc"].mean() for c in range(n)]
    s   = [df[f"class{c}_auroc"].std()  for c in range(n)]
    bars = ax.bar(x, m, yerr=s, color=colours, alpha=0.88, width=0.45,
                  capsize=6, zorder=3,
                  error_kw={"elinewidth": 2, "ecolor": "#333333"})
    ax.axhline(0.5, color=GREY, lw=1.1, ls=":", alpha=0.7, label="Chance")
    ax.set_title(title, fontsize=12)
    ax.set_ylabel("AUROC (one-vs-rest)")
    ax.set_xticks(x)
    ax.set_xticklabels(cls_names, fontsize=11)
    ax.set_ylim(0.0, 1.08)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    for bar, mv, sv in zip(bars, m, s):
        ax.text(bar.get_x() + bar.get_width()/2, mv + sv + 0.028,
                f"{mv:.3f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold")

plt.tight_layout()
plt.savefig(OUT_DIR / "02_per_class_auroc.png", bbox_inches="tight")
plt.close()
print("Saved 02_per_class_auroc.png")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 — Training AUC curves (all folds, best highlighted)
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
fig.suptitle("Training Eval-AUC Curves (best fold highlighted)",
             fontsize=13, fontweight="bold", y=1.02)

panels = [
    (axes[0], glau_h,   glau_s,   10, C_GLAU,   "Glaucoma (10-fold)"),
    (axes[1], oimhs_h,  oimhs_s,  10, C_OIMHS,  "OIMHS — 10-fold (~10% train)"),
    (axes[2], oimhs80h, oimhs80,   5, C_OIMHS2, "OIMHS — 80/20 split"),
]

for ax, hist, summ, n_folds, colour, title in panels:
    fold_col = summ.columns[0]
    best_f   = int(summ.loc[summ["best_auc"].idxmax(), fold_col])
    best_auc = summ["best_auc"].max()
    auc_col  = "eval_auc" if "eval_auc" in hist.columns else "eval_auc"

    for fold in range(n_folds):
        fd   = hist[hist["fold"] == fold].sort_values("epoch")
        eps  = fd["epoch"].tolist()
        aucs = fd[auc_col].tolist()
        if fold == best_f:
            ax.plot(eps, aucs, color=colour, lw=2.4, zorder=5,
                    label=f"Fold {fold} (best, {best_auc:.3f})")
        else:
            ax.plot(eps, aucs, color=colour, lw=0.9, alpha=0.3, zorder=2)

    ax.axhline(0.5, color=GREY, lw=1, ls=":", alpha=0.7)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Eval AUROC")
    ax.set_xlim(1, 100)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(OUT_DIR / "03_training_curves.png", bbox_inches="tight")
plt.close()
print("Saved 03_training_curves.png")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 4 — OIMHS data-scaling: 10/90 vs 80/20
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 5))

ten = oimhs_s["best_auc"].values
eighty = oimhs80["best_auc"].values
n_ten, n_eighty = len(ten), len(eighty)

x_ten    = np.arange(n_ten)
x_eighty = np.arange(n_eighty)
w = 0.35

b1 = ax.bar(x_ten    - w/2, ten,    w, color=C_OIMHS,  alpha=0.85, zorder=3,
            label=f"~10% train (~12 vols)  mean={ten.mean():.3f} ± {ten.std():.3f}")
b2 = ax.bar(x_eighty + w/2, eighty, w, color=C_OIMHS2, alpha=0.85, zorder=3,
            label=f"80% train  (~98 vols)  mean={eighty.mean():.3f} ± {eighty.std():.3f}")

ax.axhline(ten.mean(),    color=C_OIMHS,  ls="--", lw=1.8, zorder=4)
ax.axhline(eighty.mean(), color=C_OIMHS2, ls="--", lw=1.8, zorder=4)
ax.axhline(0.5, color=GREY, ls=":", lw=1.2, alpha=0.7)

# Annotate the mean gap
gap = eighty.mean() - ten.mean()
ax.annotate("", xy=(n_eighty - 0.5, eighty.mean()),
            xytext=(n_eighty - 0.5, ten.mean()),
            arrowprops=dict(arrowstyle="<->", color="black", lw=1.5))
ax.text(n_eighty - 0.35, (eighty.mean() + ten.mean()) / 2,
        f"+{gap:.3f}", va="center", fontsize=10, fontweight="bold")

ax.set_title("OIMHS: Effect of Training Data Size on AUROC", fontsize=12, fontweight="bold")
ax.set_xlabel("Split / Fold index")
ax.set_ylabel("Best AUROC")
ax.set_xticks(x_ten)
ax.set_ylim(0.4, 0.82)
ax.legend(fontsize=9, loc="upper left")
ax.grid(axis="y", alpha=0.3, zorder=0)

plt.tight_layout()
plt.savefig(OUT_DIR / "04_oimhs_data_scaling.png", bbox_inches="tight")
plt.close()
print("Saved 04_oimhs_data_scaling.png")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 5 — Headline summary bar chart
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 5))

conditions = [
    ("Glaucoma\n10-fold\n(~10% train)",   glau["auroc"].mean(),    glau["auroc"].std(),    C_GLAU),
    ("OIMHS\n10-fold\n(~10% train)",      oimhs["auroc"].mean(),   oimhs["auroc"].std(),   C_OIMHS),
    ("OIMHS\n80/20\n(80% train)",         oimhs80["best_auc"].mean(), oimhs80["best_auc"].std(), C_OIMHS2),
]

labels, means, stds, colours = zip(*conditions)
x    = np.arange(len(labels))
bars = ax.bar(x, means, yerr=stds, color=colours, alpha=0.85, width=0.45,
              capsize=7, zorder=3,
              error_kw={"elinewidth": 2.2, "ecolor": "#222222"})

ax.axhline(0.5, color=GREY, lw=1.3, ls=":", alpha=0.8, label="Chance (0.5)")

for bar, m, s in zip(bars, means, stds):
    ax.text(bar.get_x() + bar.get_width()/2, m + s + 0.022,
            f"{m:.3f}\n±{s:.3f}", ha="center", va="bottom",
            fontsize=10.5, fontweight="bold")

ax.set_title("OCTCube Fine-Tuning — Mean AUROC Summary",
             fontsize=13, fontweight="bold")
ax.set_ylabel("Mean AUROC ± Std (across folds)", fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=11)
ax.set_ylim(0.3, 0.88)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3, zorder=0)

plt.tight_layout()
plt.savefig(OUT_DIR / "05_summary_comparison.png", bbox_inches="tight")
plt.close()
print("Saved 05_summary_comparison.png")


# ── console summary ───────────────────────────────────────────────────────────
print("\n" + "="*62)
print("RESULTS SUMMARY")
print("="*62)
print(f"{'Condition':28s} {'AUROC':>16s} {'AUPRC':>16s}")
print("-"*62)
rows = [
    ("Glaucoma 10-fold ~10%",   glau["auroc"],    glau["auprc"]),
    ("OIMHS    10-fold ~10%",   oimhs["auroc"],   oimhs["auprc"]),
    ("OIMHS    80/20  80%",     oimhs80["best_auc"], None),
]
for name, auroc, auprc in rows:
    auprc_str = f"{auprc.mean():.4f} ± {auprc.std():.4f}" if auprc is not None else "N/A"
    print(f"{name:28s}  {auroc.mean():.4f} ± {auroc.std():.4f}  {auprc_str}")
print("="*62)
print(f"\nAll figures → {OUT_DIR}/")
