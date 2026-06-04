"""
scripts/make_duke14_plots.py — Duke14 dedicated figure.

Outputs to results/figures/:
  06_duke14_results.png — 3-panel figure:
    (A) per-fold best AUROC bars
    (B) per-class OvR AUROC breakdown (AMD / DME / Normal)
    (C) training AUC curves, best fold highlighted

Usage:
  python scripts/make_duke14_plots.py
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

eval_df = pd.read_csv(ROOT / "results/duke14/eval_metrics.csv")
summ_df = pd.read_csv(ROOT / "results/duke14/summary.csv")
hist_df = pd.read_csv(ROOT / "results/duke14/fold_history.csv")

CLASS_NAMES   = ["AMD", "DME", "Normal"]
CLASS_COLOURS = ["#E07B54", "#7B9EC9", "#74B571"]

C_DUKE = "#9B59B6"   # purple
GREY   = "#888888"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("OCTCube Fine-Tuning on Duke14 (AMD / DME / Normal)",
             fontsize=14, fontweight="bold", y=1.03)

# ── Panel A: per-fold best AUROC ──────────────────────────────────────────────
ax = axes[0]
aucs = summ_df["best_auc"].values
x    = np.arange(len(aucs))
bars = ax.bar(x, aucs, color=C_DUKE, alpha=0.82, width=0.55, zorder=3)
mean, std = aucs.mean(), aucs.std()
ax.axhline(mean, color=C_DUKE, lw=2, ls="--",
           label=f"Mean = {mean:.3f} ± {std:.3f}")
ax.axhline(0.5, color=GREY, lw=1, ls=":", alpha=0.7, label="Chance (0.5)")
for bar, v in zip(bars, aucs):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.006,
            f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
ax.set_title("(A) Per-Fold Best AUROC\n(5-fold, ~10% train, ~36 vols/fold)",
             fontsize=10.5)
ax.set_xlabel("Fold")
ax.set_ylabel("AUROC")
ax.set_xticks(x)
ax.set_ylim(0.5, 1.0)
ax.legend(fontsize=8.5, loc="lower right")
ax.grid(axis="y", alpha=0.3, zorder=0)

# ── Panel B: per-class OvR AUROC ─────────────────────────────────────────────
ax = axes[1]
n  = len(CLASS_NAMES)
xc = np.arange(n)
m  = [eval_df[f"class{c}_auroc"].mean() for c in range(n)]
s  = [eval_df[f"class{c}_auroc"].std()  for c in range(n)]
bars = ax.bar(xc, m, yerr=s, color=CLASS_COLOURS, alpha=0.88, width=0.45,
              capsize=6, zorder=3,
              error_kw={"elinewidth": 2, "ecolor": "#333333"})
ax.axhline(0.5, color=GREY, lw=1.1, ls=":", alpha=0.7, label="Chance (0.5)")
ax.set_title("(B) Per-Class OvR AUROC\nMean ± Std across 5 folds", fontsize=10.5)
ax.set_ylabel("AUROC (one-vs-rest)")
ax.set_xticks(xc)
ax.set_xticklabels(CLASS_NAMES, fontsize=11)
ax.set_ylim(0.0, 1.12)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3, zorder=0)
for bar, mv, sv in zip(bars, m, s):
    ax.text(bar.get_x() + bar.get_width()/2, mv + sv + 0.03,
            f"{mv:.3f}", ha="center", va="bottom",
            fontsize=10, fontweight="bold")

# ── Panel C: training AUC curves ─────────────────────────────────────────────
ax = axes[2]
best_fold = int(summ_df.loc[summ_df["best_auc"].idxmax(), "split"])
best_auc  = summ_df["best_auc"].max()

for fold in range(5):
    fd   = hist_df[hist_df["fold"] == fold].sort_values("epoch")
    eps  = fd["epoch"].tolist()
    aucs = fd["eval_auc"].tolist()
    if fold == best_fold:
        ax.plot(eps, aucs, color=C_DUKE, lw=2.4, zorder=5,
                label=f"Fold {fold} (best, {best_auc:.3f})")
    else:
        ax.plot(eps, aucs, color=C_DUKE, lw=0.9, alpha=0.3, zorder=2)

ax.axhline(0.5, color=GREY, lw=1, ls=":", alpha=0.7, label="Chance (0.5)")
ax.set_title("(C) Training Eval-AUROC Curves\n(best fold highlighted)",
             fontsize=10.5)
ax.set_xlabel("Epoch")
ax.set_ylabel("Eval AUROC")
ax.set_xlim(1, 100)
ax.set_ylim(0.3, 1.05)
ax.legend(fontsize=8.5)
ax.grid(alpha=0.25)

plt.tight_layout()
out_path = OUT_DIR / "06_duke14_results.png"
plt.savefig(out_path, bbox_inches="tight")
plt.close()
print(f"Saved {out_path}")

# ── console summary ───────────────────────────────────────────────────────────
print()
print("Duke14 Results Summary")
print("=" * 48)
print(f"  Macro AUROC : {eval_df['auroc'].mean():.4f} ± {eval_df['auroc'].std():.4f}")
print(f"  Macro AUPRC : {eval_df['auprc'].mean():.4f} ± {eval_df['auprc'].std():.4f}")
print()
for i, cls in enumerate(CLASS_NAMES):
    auroc_vals = eval_df[f"class{i}_auroc"]
    auprc_vals = eval_df[f"class{i}_auprc"]
    print(f"  {cls:8s}: AUROC={auroc_vals.mean():.4f} ± {auroc_vals.std():.4f}"
          f"   AUPRC={auprc_vals.mean():.4f} ± {auprc_vals.std():.4f}")
print("=" * 48)
