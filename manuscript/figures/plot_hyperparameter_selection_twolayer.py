"""
Plot Sensitivity Heatmaps: One-Hidden-Layer Model
===================================================

Generates 4 PDF figures for Appendix A:
  - Entropy coefficient on TOP rate (Huang / Wang Small)
  - Entropy coefficient on writing latency (Huang / Wang Small)

Each heatmap shows the entropy beta coefficient across the hyperparameter
grid. Colored cells indicate configurations where the 95% confidence
interval excludes zero; grey cells indicate configurations where it
includes zero.

Input:
    - sensitivity_glmer_results_averaged.csv (from analysis pipeline)

Outputs:
    - manuscript/figures/heatmap_glmer_beta_top_huang_averaged_onelayer.pdf
    - manuscript/figures/heatmap_glmer_beta_top_wang_small_averaged_onelayer.pdf
    - manuscript/figures/heatmap_glmer_beta_latency_huang_averaged_onelayer.pdf
    - manuscript/figures/heatmap_glmer_beta_latency_wang_small_averaged_onelayer.pdf
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# CONFIGURATION
# ============================================================
RESULTS_CSV = "analysis/glmer_sensitivity_onelayer_averaged10seeds/output/sensitivity_glmer_results_averaged.csv"
OUTPUT_DIR  = "manuscript/figures"
ARCH_SUFFIX = "onelayer"

# Figure dimensions (each panel at 0.48\textwidth ≈ 3.1 in)
FIG_WIDTH  = 3.3
FIG_HEIGHT = 2.8

# Font sizes
FONT_AXIS_LABEL = 8
FONT_TICK_LABEL = 7
FONT_CBAR_LABEL = 7

# Axis label subsets
Y_LABELS_SHOW = [32, 26, 22, 16, 12, 8]
X_LABELS_SHOW = [1, 5, 10, 15, 20, 25]

# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

matplotlib.rcParams.update({
    "font.size":         FONT_TICK_LABEL,
    "axes.labelsize":    FONT_AXIS_LABEL,
    "xtick.labelsize":   FONT_TICK_LABEL,
    "ytick.labelsize":   FONT_TICK_LABEL,
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
})


# ============================================================
# 1. Load results
# ============================================================
print("Loading averaged glmer results...")
df_results = pd.read_csv(RESULTS_CSV)
print(f"  {len(df_results)} rows")


# ============================================================
# 2. Plot function
# ============================================================
def plot_sensitivity_heatmap(df_sub, filename):
    """Plot a single sensitivity heatmap and save as PDF."""
    hidden_dims = sorted(df_sub["hidden_dim"].unique(), reverse=True)
    epochs = sorted(df_sub["epoch"].unique())

    pivot_beta = df_sub.pivot(index="hidden_dim", columns="epoch", values="beta")
    pivot_beta = pivot_beta.reindex(index=hidden_dims, columns=epochs)

    pivot_ci = df_sub.pivot(index="hidden_dim", columns="epoch", values="ci_excludes_zero")
    pivot_ci = pivot_ci.reindex(index=hidden_dims, columns=epochs).fillna(False)

    vmin = min(0, pivot_beta.min().min() - 0.02)
    vmax = pivot_beta.max().max() + 0.02

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))

    # Restore all spines for heatmap
    for spine in ax.spines.values():
        spine.set_visible(True)

    # Plot heatmap without annotations
    sns.heatmap(
        pivot_beta.astype(float),
        annot=False,
        cmap="YlOrRd",
        vmin=vmin, vmax=vmax,
        linewidths=0.3,
        linecolor="white",
        cbar_kws={"shrink": 0.8, "aspect": 20},
        ax=ax,
    )

    # Adjust colorbar
    cbar = ax.collections[0].colorbar
    cbar.set_label("Entropy β", fontsize=FONT_CBAR_LABEL)
    cbar.ax.tick_params(labelsize=FONT_TICK_LABEL)

    # Grey out cells where CI includes zero; add black border to significant cells
    for idx, h in enumerate(hidden_dims):
        for j, ep in enumerate(epochs):
            ci_excl = pivot_ci.loc[h, ep] if h in pivot_ci.index and ep in pivot_ci.columns else False
            if not ci_excl:
                # Non-significant: opaque grey overlay
                ax.add_patch(plt.Rectangle(
                    (j, idx), 1, 1,
                    facecolor="white", alpha=0.75, zorder=3
                ))
            else:
                # Significant: black border
                ax.add_patch(plt.Rectangle(
                    (j, idx), 1, 1,
                    facecolor="none", edgecolor="black",
                    linewidth=0.8, zorder=4
                ))

    # Y-axis: subset of labels
    y_show_positions = [i + 0.5 for i, d in enumerate(hidden_dims) if d in Y_LABELS_SHOW]
    y_show_labels = [str(d) for d in hidden_dims if d in Y_LABELS_SHOW]
    ax.set_yticks(y_show_positions)
    ax.set_yticklabels(y_show_labels)

    # X-axis: subset of labels
    x_show_positions = [i + 0.5 for i, e in enumerate(epochs) if e in X_LABELS_SHOW]
    x_show_labels = [str(e) for e in epochs if e in X_LABELS_SHOW]
    ax.set_xticks(x_show_positions)
    ax.set_xticklabels(x_show_labels)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Hidden dimension")

    # Force horizontal tick labels
    plt.setp(ax.get_yticklabels(), rotation=0)
    plt.setp(ax.get_xticklabels(), rotation=0)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved {out_path}")

    # Return summary for console output
    n_total = pivot_ci.size
    n_sig = int(pivot_ci.sum().sum())
    return n_sig, n_total


# ============================================================
# 3. Generate all 4 heatmaps
# ============================================================
datasets = sorted(df_results["dataset"].unique())
dvs = sorted(df_results["dv"].unique())

summary = []

for dv in dvs:
    for dataset in datasets:
        df_sub = df_results[(df_results["dv"] == dv) & (df_results["dataset"] == dataset)]
        if len(df_sub) == 0:
            continue

        # Build filename
        dv_tag = dv.lower().replace(" ", "_")
        ds_tag = dataset.lower().replace(" ", "_")
        filename = f"heatmap_glmer_beta_{dv_tag}_{ds_tag}_averaged_{ARCH_SUFFIX}.pdf"

        print(f"\n  Plotting {dataset} | {dv}...")
        n_sig, n_total = plot_sensitivity_heatmap(df_sub, filename)
        summary.append((dataset, dv, n_sig, n_total))

# ============================================================
# 4. Summary
# ============================================================
print(f"\n{'='*60}")
print("  SUMMARY")
print(f"{'='*60}")
for ds, dv, n_sig, n_total in summary:
    print(f"  {ds} | {dv}: CI excludes zero in {n_sig}/{n_total} ({100*n_sig/n_total:.0f}%)")
print(f"\n✅ Done!")