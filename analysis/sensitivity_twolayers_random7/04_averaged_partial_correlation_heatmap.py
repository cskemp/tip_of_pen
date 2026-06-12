"""
Step 4: Averaged Partial Correlation Heatmap Across 7 Seeds
=============================================================

Computes partial correlation (entropy vs log latency | covariates) for
each seed separately, then averages the r values across seeds to produce
a single heatmap for optimal parameter selection.

Input:
    - wang_1400_entropy_with_covariates.csv   : from Step 2b
    - delta_acc_all.csv                       : from Step 2a

Output:
    - heatmap_partial_corr_latency_wang1400_averaged.pdf
    - optimal_parameters.csv   (for downstream analysis)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression

# ============================================================
# 0. Paths
# ============================================================
DATA_CSV = "analysis/sensitivity_twolayers_random7/output/wang_1400_entropy_with_covariates.csv"
ACC_CSV = "analysis/sensitivity_twolayers_random7/output/delta_acc_all.csv"
OUTPUT_DIR = "analysis/sensitivity_twolayers_random7/output"
SEEDS = [7, 88, 200, 314, 555, 789, 999]
ACC_THRESHOLD = 0.1

COVARIATES = ["FreqCount", "AoA", "zwFamiliarity", "SRO", "zRegularity", "nStroke"]

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 1. Load data
# ============================================================
print("=" * 60)
print("Loading data...")
print("=" * 60)

df_all = pd.read_csv(DATA_CSV)
n_chars = df_all[["Character", "Word"]].drop_duplicates().shape[0]
print(f"  {len(df_all)} rows, {n_chars} chars x "
      f"{df_all['Seed'].nunique()} seeds x "
      f"{df_all['hidden_dim'].nunique()} dims x "
      f"{df_all['Epoch'].nunique()} epochs")

df_all = df_all.dropna(subset=COVARIATES + ["Entropy", "TOP", "Log_Latency"])
n_chars_clean = df_all[["Character", "Word"]].drop_duplicates().shape[0]
if n_chars_clean < n_chars:
    print(f"  Dropped {n_chars - n_chars_clean} chars with missing data, remaining: {n_chars_clean}")
n_chars = n_chars_clean

df_acc_all = pd.read_csv(ACC_CSV)
print(f"  ΔAcc loaded: {len(df_acc_all)} rows")

# ============================================================
# 2. Helper functions
# ============================================================
def partial_corr(df_group, x_col, y_col, covar_cols):
    X_c = df_group[covar_cols].values
    reg_x = LinearRegression().fit(X_c, df_group[x_col].values)
    reg_y = LinearRegression().fit(X_c, df_group[y_col].values)
    resid_x = df_group[x_col].values - reg_x.predict(X_c)
    resid_y = df_group[y_col].values - reg_y.predict(X_c)
    return pearsonr(resid_x, resid_y)


def compute_correlation_grid(df, y_col, covar_cols):
    records = []
    for (h, ep), grp in df.groupby(["hidden_dim", "Epoch"]):
        r, p = partial_corr(grp, "Entropy", y_col, covar_cols)
        records.append({"hidden_dim": h, "Epoch": ep, "r": r, "p": p})
    return pd.DataFrame(records)


# ============================================================
# 3. Compute per-seed correlation grids and average
# ============================================================
print(f"\nComputing partial correlations per seed...")

seed_grids = []
for seed in SEEDS:
    df_seed = df_all[df_all["Seed"] == seed]
    grid = compute_correlation_grid(df_seed, "Log_Latency", COVARIATES)
    grid["Seed"] = seed
    seed_grids.append(grid)
    print(f"  Seed {seed}: r range [{grid['r'].min():.4f}, {grid['r'].max():.4f}]")

df_all_grids = pd.concat(seed_grids, ignore_index=True)

# Average r values across seeds
df_avg = (
    df_all_grids
    .groupby(["hidden_dim", "Epoch"])
    .agg(r_mean=("r", "mean"), r_std=("r", "std"))
    .reset_index()
)
print(f"\n  Averaged r range: [{df_avg['r_mean'].min():.4f}, {df_avg['r_mean'].max():.4f}]")

# Average ΔAcc across seeds
df_delta_avg = (
    df_acc_all
    .groupby("hidden_dim")
    .agg(delta_acc=("delta_acc", "mean"))
    .reset_index()
)
excluded_dims = set(df_delta_avg.loc[df_delta_avg["delta_acc"] < ACC_THRESHOLD, "hidden_dim"])
print(f"  Excluded (avg ΔAcc < {ACC_THRESHOLD}): {sorted(excluded_dims) or 'none'}")
print(f"  Surviving: {sorted(set(df_delta_avg['hidden_dim']) - excluded_dims)}")

# ============================================================
# 4. Find optimal parameters
# ============================================================
df_surviving = df_avg[~df_avg["hidden_dim"].isin(excluded_dims)]
best_idx = df_surviving["r_mean"].idxmax()
best = df_surviving.loc[best_idx]
best_h = int(best["hidden_dim"])
best_ep = int(best["Epoch"])
best_r = best["r_mean"]
best_std = best["r_std"]

print(f"\n  Optimal parameters: hidden_dim={best_h}, epoch={best_ep}")
print(f"  Averaged partial r = {best_r:.4f} (SD = {best_std:.4f})")

# Save optimal parameters
df_optimal = pd.DataFrame([{
    "hidden_dim": best_h,
    "epoch": best_ep,
    "r_mean": best_r,
    "r_std": best_std,
}])
opt_csv = os.path.join(OUTPUT_DIR, "optimal_parameters.csv")
df_optimal.to_csv(opt_csv, index=False)
print(f"  Saved: {opt_csv}")

# ============================================================
# 5. Plot averaged heatmap
# ============================================================
print(f"\nPlotting averaged heatmap...")

hidden_dims = sorted(df_avg["hidden_dim"].unique(), reverse=True)
epochs = sorted(df_avg["Epoch"].unique())

# Create annotation labels (r value + significance markers from individual seeds)
# Count how many seeds were significant at p < .05
df_sig_count = (
    df_all_grids
    .assign(sig=lambda x: x["p"] < .05)
    .groupby(["hidden_dim", "Epoch"])
    .agg(sig_count=("sig", "sum"))
    .reset_index()
)
df_avg = df_avg.merge(df_sig_count, on=["hidden_dim", "Epoch"], how="left")

# Label: show averaged r, with marker for consistency across seeds
df_avg["label"] = df_avg.apply(
    lambda row: f"{row['r_mean']:.2f}" + (
        "***" if row["sig_count"] == 3 else
        "**" if row["sig_count"] == 2 else
        "*" if row["sig_count"] == 1 else ""
    ), axis=1
)

pivot_r = df_avg.pivot(index="hidden_dim", columns="Epoch", values="r_mean")
pivot_r = pivot_r.reindex(index=hidden_dims, columns=epochs)

pivot_label = df_avg.pivot(index="hidden_dim", columns="Epoch", values="label")
pivot_label = pivot_label.reindex(index=hidden_dims, columns=epochs).fillna("—")

vmin = max(-0.15, pivot_r.min().min() - 0.05)
vmax = min(1, pivot_r.max().max() + 0.05)

fig = plt.figure(figsize=(16, 7))
gs = gridspec.GridSpec(1, 3, width_ratios=[1.2, 14, 0.6], wspace=0.05)
ax_acc = fig.add_subplot(gs[0, 0])
ax_heat = fig.add_subplot(gs[0, 1])
ax_cbar = fig.add_subplot(gs[0, 2])

# ACC bars (averaged)
delta_map = df_delta_avg.set_index("hidden_dim")["delta_acc"]
y_positions = np.arange(len(hidden_dims))
bar_colors = ["#bdbdbd" if h in excluded_dims else "#4a90d9" for h in hidden_dims]
ax_acc.barh(y_positions, [delta_map.get(h, 0) for h in hidden_dims],
            color=bar_colors, edgecolor="white", linewidth=0.5, height=0.8)
ax_acc.axvline(ACC_THRESHOLD, color="#e74c3c", linewidth=1.2, linestyle="--", zorder=5)
ax_acc.set_yticks(y_positions)
ax_acc.set_yticklabels([str(h) for h in hidden_dims], fontsize=9)
ax_acc.set_xlabel("ΔAcc", fontsize=10)
ax_acc.set_ylabel("Hidden Dimension", fontsize=11)
ax_acc.set_ylim(-0.5, len(hidden_dims) - 0.5)
ax_acc.invert_yaxis()
ax_acc.invert_xaxis()
ax_acc.tick_params(axis="x", labelsize=8)
ax_acc.set_title("Stage 1", fontsize=10, fontweight="bold")

# Heatmap
sns.heatmap(pivot_r.astype(float), annot=pivot_label.values, fmt="",
            cmap="YlOrRd", vmin=vmin, vmax=vmax,
            linewidths=0.5, linecolor="white",
            cbar=False, ax=ax_heat, annot_kws={"fontsize": 8})

# Grey out excluded dims
for idx, h in enumerate(hidden_dims):
    if h in excluded_dims:
        ax_heat.add_patch(plt.Rectangle((0, idx), len(epochs), 1,
                          facecolor="white", alpha=0.65, zorder=3))
        for j, ep in enumerate(epochs):
            ax_heat.text(j + 0.5, idx + 0.5, pivot_label.loc[h, ep],
                         ha="center", va="center", fontsize=8, color="#999999", zorder=4)

# Highlight best parameter
row_idx = hidden_dims.index(best_h)
col_idx = epochs.index(best_ep)
ax_heat.add_patch(plt.Rectangle((col_idx, row_idx), 1, 1,
                  fill=False, edgecolor="black", linewidth=2.5, zorder=5))

ax_heat.set_xlabel("Epoch", fontsize=11)
ax_heat.set_ylabel("")
ax_heat.set_yticklabels([])
ax_heat.tick_params(axis="x", rotation=0, labelsize=9)
ax_heat.set_title(
    f"Averaged Partial r(Entropy, Log Latency | covariates): Wang 1400 (n={n_chars})",
    fontsize=13, fontweight="bold", pad=10
)

# Colorbar
sm = plt.cm.ScalarMappable(cmap="YlOrRd", norm=plt.Normalize(vmin=vmin, vmax=vmax))
sm.set_array([])
cb = fig.colorbar(sm, cax=ax_cbar)
cb.set_label("Averaged Partial r", fontsize=10)

# Annotation
fig.text(0.5, -0.02,
         f"Optimal: hidden_dim = {best_h}, epoch = {best_ep}, "
         f"averaged partial r = {best_r:.4f} (SD = {best_std:.4f})  |  "
         f"* = significant in 1/3 seeds, ** = 2/3, *** = 3/3",
         ha="center", fontsize=10, style="italic")

plt.savefig(os.path.join(OUTPUT_DIR, "heatmap_partial_corr_latency_wang1400_averaged.pdf"),
            bbox_inches="tight")
plt.savefig(os.path.join(OUTPUT_DIR, "heatmap_partial_corr_latency_wang1400_averaged.png"),
            dpi=200, bbox_inches="tight")
plt.close()
print(f"  Saved heatmap (PDF + PNG)")

# ============================================================
# 6. Summary
# ============================================================
print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
print(f"  Characters:          {n_chars}")
print(f"  Seeds averaged:      {SEEDS}")
print(f"  Excluded dims:       {sorted(excluded_dims) or 'none'}")
print(f"  Optimal parameters:  hidden_dim={best_h}, epoch={best_ep}")
print(f"  Averaged partial r:  {best_r:.4f} (SD={best_std:.4f})")
print(f"\n  Per-seed r at optimal parameters:")
for seed in SEEDS:
    seed_grid = seed_grids[SEEDS.index(seed)]
    row = seed_grid[(seed_grid["hidden_dim"] == best_h) & (seed_grid["Epoch"] == best_ep)]
    if len(row) > 0:
        print(f"    Seed {seed}: r = {row['r'].values[0]:.4f}, p = {row['p'].values[0]:.4f}")
print(f"{'='*60}")
print("✅ Done!")