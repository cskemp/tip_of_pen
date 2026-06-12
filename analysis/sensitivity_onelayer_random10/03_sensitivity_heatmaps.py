"""
Step 3: Sensitivity Analysis Heatmaps (10 Random Seeds)
========================================================

For each seed, produces 4 correlation heatmaps from Wang 1400:
    1. Simple  r(Entropy, TOP rate)
    2. Simple  r(Entropy, Log Latency)
    3. Partial r(Entropy, TOP rate     | covariates)
    4. Partial r(Entropy, Log Latency  | covariates)

Each heatmap uses the two-stage approach:
    Stage 1 — Exclude hidden_dims with ΔAcc < threshold
    Stage 2 — Select best surviving (hidden_dim, epoch)

Input:
    - wang_1400_entropy_with_covariates.csv   : from Step 2b
    - delta_acc_all.csv                       : from Step 2a

Output:
    - 40 PDF files (10 seeds × 4 heatmap types)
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
DATA_CSV = "analysis/sensitivity_onelayer_random10/output/wang_1400_entropy_with_covariates.csv"
ACC_CSV = "analysis/sensitivity_onelayer_random10/output/delta_acc_all.csv"
FIGURE_DIR = "analysis/sensitivity_onelayer_random10/heatmap"
SEEDS = [7, 42, 88, 123, 200, 314, 456, 555, 789, 999]
ACC_THRESHOLD = 0.1

COVARIATES = ["FreqCount", "AoA", "zwFamiliarity", "SRO", "zRegularity", "nStroke"]

os.makedirs(FIGURE_DIR, exist_ok=True)

# ============================================================
# 1. Load data
# ============================================================
print("=" * 60)
print("Loading data...")
print("=" * 60)

df_all = pd.read_csv(DATA_CSV)
n_chars = df_all[["Character", "Word"]].drop_duplicates().shape[0]
print(f"  {len(df_all)} rows, {n_chars} chars × "
      f"{df_all['Seed'].nunique()} seeds × "
      f"{df_all['hidden_dim'].nunique()} dims × "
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
    """Partial correlation via residualization."""
    X_c = df_group[covar_cols].values
    reg_x = LinearRegression().fit(X_c, df_group[x_col].values)
    reg_y = LinearRegression().fit(X_c, df_group[y_col].values)
    resid_x = df_group[x_col].values - reg_x.predict(X_c)
    resid_y = df_group[y_col].values - reg_y.predict(X_c)
    return pearsonr(resid_x, resid_y)


def compute_correlation_grid(df, y_col, use_partial=False):
    """Compute correlation grid across all (hidden_dim, Epoch)."""
    records = []
    for (h, ep), grp in df.groupby(["hidden_dim", "Epoch"]):
        if use_partial:
            r, p = partial_corr(grp, "Entropy", y_col, COVARIATES)
        else:
            r, p = pearsonr(grp["Entropy"], grp[y_col])
        records.append({
            "hidden_dim": h, "Epoch": ep, "r": r, "p": p,
            "sig": "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "",
        })
    return pd.DataFrame(records)


def plot_heatmap(df_cor, df_delta, excluded_dims, title, filename, n_chars, r_label="Pearson r"):
    """Plot heatmap with ACC bar, save as PDF."""
    hidden_dims = sorted(df_cor["hidden_dim"].unique(), reverse=True)
    epochs = sorted(df_cor["Epoch"].unique())

    pivot = df_cor.pivot(index="hidden_dim", columns="Epoch", values="r")
    pivot = pivot.loc[hidden_dims, epochs]

    annot_df = df_cor.copy()
    annot_df["label"] = annot_df.apply(lambda r: f"{r['r']:.2f}{r['sig']}", axis=1)
    annot_pivot = annot_df.pivot(index="hidden_dim", columns="Epoch", values="label")
    annot_pivot = annot_pivot.loc[hidden_dims, epochs]

    vmin = max(-0.15, pivot.min().min() - 0.05)
    vmax = min(1, pivot.max().max() + 0.05)

    df_surviving = df_cor[~df_cor["hidden_dim"].isin(excluded_dims)]
    best = df_surviving.loc[df_surviving["r"].idxmax()] if len(df_surviving) > 0 else None
    best_h = int(best["hidden_dim"]) if best is not None else None
    best_ep = int(best["Epoch"]) if best is not None else None

    fig = plt.figure(figsize=(16, 7))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.2, 14, 0.6], wspace=0.05)
    ax_acc = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[0, 1])
    ax_cbar = fig.add_subplot(gs[0, 2])

    # ACC bars
    delta_map = df_delta.set_index("hidden_dim")["delta_acc"]
    y_positions = np.arange(len(hidden_dims))
    bar_colors = ["#bdbdbd" if h in excluded_dims else "#4a90d9" for h in hidden_dims]
    ax_acc.barh(y_positions, [delta_map[h] for h in hidden_dims],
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
    sns.heatmap(pivot.astype(float), annot=annot_pivot.values, fmt="",
                cmap="YlOrRd", vmin=vmin, vmax=vmax,
                linewidths=0.5, linecolor="white",
                cbar=False, ax=ax_heat, annot_kws={"fontsize": 8})

    for idx, h in enumerate(hidden_dims):
        if h in excluded_dims:
            ax_heat.add_patch(plt.Rectangle((0, idx), len(epochs), 1,
                              facecolor="white", alpha=0.65, zorder=3))
            for j, ep in enumerate(epochs):
                ax_heat.text(j + 0.5, idx + 0.5, annot_pivot.loc[h, ep],
                             ha="center", va="center", fontsize=8, color="#999999", zorder=4)

    if best_h is not None:
        row_idx = hidden_dims.index(best_h)
        col_idx = epochs.index(best_ep)
        ax_heat.add_patch(plt.Rectangle((col_idx, row_idx), 1, 1,
                          fill=False, edgecolor="black", linewidth=2.5, zorder=5))

    ax_heat.set_xlabel("Epoch", fontsize=11)
    ax_heat.set_ylabel("")
    ax_heat.set_yticklabels([])
    ax_heat.tick_params(axis="x", rotation=0, labelsize=9)
    ax_heat.set_title(title, fontsize=13, fontweight="bold", pad=10)

    sm = plt.cm.ScalarMappable(cmap="YlOrRd", norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=ax_cbar)
    cb.set_label(r_label, fontsize=10)

    if best_h is not None:
        fig.text(0.5, -0.02,
                 f"Stage 2 — Best surviving: hidden_dim = {best_h}, "
                 f"epoch = {best_ep}, {r_label.lower()} = {best['r']:.4f}",
                 ha="center", fontsize=10, style="italic")

    plt.savefig(os.path.join(FIGURE_DIR, f"{filename}.pdf"), bbox_inches="tight")
    plt.close()
    print(f"  → Saved {filename}.pdf")
    return best


# ============================================================
# 3. Heatmap configs
# ============================================================
HEATMAP_CONFIGS = [
    ("TOP", "Simple", False,
     "Simple r(Entropy, TOP Rate): Wang 1400 (n={n}), seed={seed}",
     "heatmap_simple_corr_top_wang1400", "Pearson r"),
    ("Log_Latency", "Simple", False,
     "Simple r(Entropy, Log Latency): Wang 1400 (n={n}), seed={seed}",
     "heatmap_simple_corr_latency_wang1400", "Pearson r"),
    ("TOP", "Partial", True,
     "Partial r(Entropy, TOP | covariates): Wang 1400 (n={n}), seed={seed}",
     "heatmap_partial_corr_top_wang1400", "Partial r"),
    ("Log_Latency", "Partial", True,
     "Partial r(Entropy, Log Latency | covariates): Wang 1400 (n={n}), seed={seed}",
     "heatmap_partial_corr_latency_wang1400", "Partial r"),
]

# ============================================================
# 4. Main loop: per seed
# ============================================================
all_results = {}

for seed in SEEDS:
    print(f"\n{'=' * 60}")
    print(f"SEED = {seed}")
    print(f"{'=' * 60}")

    # Filter data for this seed
    df_seed = df_all[df_all["Seed"] == seed].copy()
    print(f"  {len(df_seed)} rows for seed {seed}")

    # Get ΔAcc for this seed
    df_delta = df_acc_all[df_acc_all["Seed"] == seed].copy()
    excluded_dims = set(df_delta.loc[df_delta["delta_acc"] < ACC_THRESHOLD, "hidden_dim"])
    print(f"  Excluded: {sorted(excluded_dims) or 'none'}")
    print(f"  Surviving: {sorted(set(df_delta['hidden_dim']) - excluded_dims)}")

    # Generate 4 heatmaps for this seed
    for y_col, corr_type, use_partial, title_template, filename_base, r_label in HEATMAP_CONFIGS:
        title = title_template.format(n=n_chars, seed=seed)
        filename = f"{filename_base}_seed{seed}"

        print(f"\n  {corr_type} r(Entropy, {y_col})...")

        df_cor = compute_correlation_grid(df_seed, y_col, use_partial=use_partial)
        print(f"  r range: [{df_cor['r'].min():.4f}, {df_cor['r'].max():.4f}]")

        best = plot_heatmap(df_cor, df_delta, excluded_dims, title, filename, n_chars, r_label)
        all_results[(seed, filename)] = best

# ============================================================
# 5. Summary
# ============================================================
print(f"\n{'=' * 60}")
print("SUMMARY: Best Surviving Parameters (per seed)")
print("=" * 60)
for (seed, name), best in all_results.items():
    if best is not None:
        label = name.replace("heatmap_", "").replace("_wang1400", "")
        print(f"  seed={seed}, {label:45s}: hidden_dim={int(best['hidden_dim']):3d}, "
              f"epoch={int(best['Epoch']):2d}, r={best['r']:.4f}")
print("=" * 60)
print("✅ Done! 12 PDF heatmaps saved.")