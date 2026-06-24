"""
Plot Hyperparameter Selection Figures: One-Hidden-Layer Model
==============================================================

Generates two PDF figures for Appendix A (subfigures a and b):
  (a) Partial correlation heatmap across hidden dimensions and epochs
  (b) Per-seed dot plot at the optimal configuration

Input:
    - wang_1400_entropy_with_covariates.csv (from analysis pipeline)

Outputs:
    - manuscript/figures/heatmap_partial_corr_latency_wang1400_averaged_onelayer.pdf
    - manuscript/figures/dotplot_partial_corr_optimal_seeds_onelayer.pdf
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression

# ============================================================
# CONFIGURATION
# ============================================================
DATA_CSV   = "analysis/sensitivity_onelayer_random10/output/wang_1400_entropy_with_covariates.csv"
OUTPUT_DIR = "manuscript/figures"
SEEDS      = [7, 42, 88, 123, 200, 314, 456, 555, 789, 999]
COVARIATES = ["FreqCount", "AoA", "zwFamiliarity", "SRO", "zRegularity", "nStroke"]

# Figure dimensions (set to approximate final rendering size in PDF)
# JML single-column text width ≈ 6.5 in
# Heatmap at 0.52\textwidth ≈ 3.4 in; Dotplot at 0.44\textwidth ≈ 2.9 in
HEATMAP_WIDTH  = 3.6    # slightly wider to accommodate colorbar
HEATMAP_HEIGHT = 3.0
DOTPLOT_WIDTH  = 2.9
DOTPLOT_HEIGHT = 3.0    # match heatmap height for visual consistency

# Font sizes (will appear at approximately this size in final PDF)
FONT_AXIS_LABEL = 8
FONT_TICK_LABEL = 7
FONT_LEGEND     = 7
FONT_STATS_BOX  = 6.5
FONT_CBAR_LABEL = 7

# Y-axis: subset of hidden dimensions to label (full set in caption)
# Full set: 4, 8, 10, 12, 14, 16, 20, 22, 24, 26, 28, 32, 64, 128, 256
# Show ~every other in the dense region, always include optimal (26)
Y_LABELS_SHOW = [128, 32, 26, 22, 16, 12, 8]

# X-axis: subset of epochs to label
X_LABELS_SHOW = [1, 5, 10, 15, 20, 25]

# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

matplotlib.rcParams.update({
    "font.size":         FONT_TICK_LABEL,
    "axes.labelsize":    FONT_AXIS_LABEL,
    "xtick.labelsize":   FONT_TICK_LABEL,
    "ytick.labelsize":   FONT_TICK_LABEL,
    "legend.fontsize":   FONT_LEGEND,
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

# ============================================================
# 1. Load data
# ============================================================
print("Loading data...")
df_all = pd.read_csv(DATA_CSV)
df_all = df_all.dropna(subset=COVARIATES + ["Entropy", "TOP", "Log_Latency"])
n_chars = df_all[["Character", "Word"]].drop_duplicates().shape[0]
print(f"  {len(df_all)} rows, {n_chars} unique characters")


# ============================================================
# 2. Compute partial correlations per seed
# ============================================================
def partial_corr(df_group, x_col, y_col, covar_cols):
    X_c = df_group[covar_cols].values
    reg_x = LinearRegression().fit(X_c, df_group[x_col].values)
    reg_y = LinearRegression().fit(X_c, df_group[y_col].values)
    resid_x = df_group[x_col].values - reg_x.predict(X_c)
    resid_y = df_group[y_col].values - reg_y.predict(X_c)
    return pearsonr(resid_x, resid_y)


print("Computing partial correlations per seed...")
seed_grids = []
for seed in SEEDS:
    df_seed = df_all[df_all["Seed"] == seed]
    records = []
    for (h, ep), grp in df_seed.groupby(["hidden_dim", "Epoch"]):
        r, p = partial_corr(grp, "Entropy", "Log_Latency", COVARIATES)
        records.append({"hidden_dim": h, "Epoch": ep, "r": r, "p": p, "Seed": seed})
    seed_grids.append(pd.DataFrame(records))

df_all_grids = pd.concat(seed_grids, ignore_index=True)

# Average across seeds
df_avg = (
    df_all_grids
    .groupby(["hidden_dim", "Epoch"])
    .agg(r_mean=("r", "mean"), r_std=("r", "std"))
    .reset_index()
)

# Find optimal cell
best_idx = df_avg["r_mean"].idxmax()
best = df_avg.loc[best_idx]
best_h = int(best["hidden_dim"])
best_ep = int(best["Epoch"])
best_r = best["r_mean"]
best_std = best["r_std"]
print(f"  Optimal: hidden_dim={best_h}, epoch={best_ep}, "
      f"r={best_r:.4f} (SD={best_std:.4f})")


# ============================================================
# 3. Plot: Heatmap
# ============================================================
print("\nGenerating heatmap...")

hidden_dims = sorted(df_avg["hidden_dim"].unique(), reverse=True)
epochs = sorted(df_avg["Epoch"].unique())

pivot_r = df_avg.pivot(index="hidden_dim", columns="Epoch", values="r_mean")
pivot_r = pivot_r.reindex(index=hidden_dims, columns=epochs)

vmin = max(-0.05, pivot_r.min().min() - 0.02)
vmax = min(0.25, pivot_r.max().max() + 0.02)

fig, ax = plt.subplots(figsize=(HEATMAP_WIDTH, HEATMAP_HEIGHT))

# Restore all spines for heatmap (override rcParams default)
for spine in ax.spines.values():
    spine.set_visible(True)

sns.heatmap(
    pivot_r.astype(float),
    annot=False,
    cmap="YlOrRd",
    vmin=vmin, vmax=vmax,
    linewidths=0.3,
    linecolor="white",
    cbar_kws={"shrink": 0.8, "aspect": 20},
    ax=ax,
)

# Adjust colorbar label
cbar = ax.collections[0].colorbar
cbar.set_label("Partial r", fontsize=FONT_CBAR_LABEL)
cbar.ax.tick_params(labelsize=FONT_TICK_LABEL)

# Highlight optimal cell with black rectangle
row_idx = hidden_dims.index(best_h)
col_idx = epochs.index(best_ep)
ax.add_patch(plt.Rectangle((col_idx, row_idx), 1, 1,
             fill=False, edgecolor="black", linewidth=1.5, zorder=5))

# Y-axis: show only subset of labels
y_show_positions = [i + 0.5 for i, d in enumerate(hidden_dims) if d in Y_LABELS_SHOW]
y_show_labels = [str(d) for d in hidden_dims if d in Y_LABELS_SHOW]
ax.set_yticks(y_show_positions)
ax.set_yticklabels(y_show_labels, rotation=0)

# X-axis: show only subset of labels
x_show_positions = [i + 0.5 for i, e in enumerate(epochs) if e in X_LABELS_SHOW]
x_show_labels = [str(e) for e in epochs if e in X_LABELS_SHOW]
ax.set_xticks(x_show_positions)
ax.set_xticklabels(x_show_labels, rotation=0)

ax.set_xlabel("Epoch")
ax.set_ylabel("Hidden dimension")

ax.tick_params(axis='y', rotation=0)
ax.tick_params(axis='x', rotation=0)

plt.tight_layout()
out_path = os.path.join(OUTPUT_DIR,
                        "heatmap_partial_corr_latency_wang1400_averaged_onelayer.pdf")
plt.savefig(out_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"  → Saved {out_path}")


# ============================================================
# 4. Plot: Box plot of per-seed partial correlations at optimal cell
# ============================================================
print("\nGenerating boxplot...")

records = []
for seed in SEEDS:
    grp = df_all[(df_all["Seed"] == seed) &
                 (df_all["hidden_dim"] == best_h) &
                 (df_all["Epoch"] == best_ep)]
    r, p = partial_corr(grp, "Entropy", "Log_Latency", COVARIATES)
    records.append({"Seed": seed, "r": r, "p": p})

df_seeds = pd.DataFrame(records).sort_values("Seed").reset_index(drop=True)
mean_r = df_seeds["r"].mean()
sd_r = df_seeds["r"].std(ddof=1)
min_r, max_r = df_seeds["r"].min(), df_seeds["r"].max()

fig, ax = plt.subplots(figsize=(DOTPLOT_WIDTH, DOTPLOT_HEIGHT))

# Mean ± 1 SD band (draw first so it's behind everything)
ax.axhspan(mean_r - sd_r, mean_r + sd_r, color="#4a90d9", alpha=0.08,
           zorder=0, label="mean ± 1 SD")

# Box plot
bp = ax.boxplot(df_seeds["r"], vert=True, widths=0.35, patch_artist=True,
                boxprops=dict(facecolor="#4a90d9", alpha=0.15, edgecolor="#4a90d9"),
                medianprops=dict(color="#4a90d9", linewidth=1.0),
                whiskerprops=dict(color="#4a90d9", linewidth=0.8),
                capprops=dict(color="#4a90d9", linewidth=0.8),
                flierprops=dict(marker="none"))

# Overlay individual seed points with jitter
np.random.seed(42)
jitter = np.random.uniform(-0.06, 0.06, size=len(df_seeds))
ax.scatter(np.ones(len(df_seeds)) + jitter, df_seeds["r"],
           s=35, color="#4a90d9", edgecolor="white", linewidth=0.8, zorder=3)

# Mean line
ax.axhline(mean_r, color="#e74c3c", linestyle="--", linewidth=1.0,
           zorder=1, label=f"mean = {mean_r:.3f}")

# Expand Y range to reduce visual exaggeration of spread
span = max_r - min_r
pad = span * 0.6 + 0.01
ax.set_ylim(min_r - pad, max_r + pad)

ax.set_xlim(0.4, 1.6)
ax.set_xticklabels([])
ax.set_xlabel("")
ax.set_ylabel("Partial r (Entropy, Log Latency | covariates)")

# Summary stats box (bottom right, away from data)
ax.text(0.97, 0.03,
        f"mean = {mean_r:.4f}\nSD = {sd_r:.4f}\n"
        f"range = [{min_r:.4f}, {max_r:.4f}]",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=FONT_STATS_BOX,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor="#cccccc", alpha=0.9))

# Legend (upper right, away from data points)
ax.legend(loc="upper right", frameon=True)

plt.tight_layout()
out_path = os.path.join(OUTPUT_DIR,
                        "boxplot_partial_corr_optimal_seeds_onelayer.pdf")
plt.savefig(out_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"  → Saved {out_path}")

print("\n✅ Done!")