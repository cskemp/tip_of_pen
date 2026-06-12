"""
Step 3: Sensitivity Heatmap — Averaged Entropy glmer/lmer Results
==================================================================
Reads the averaged entropy glmer results and plots heatmaps showing
entropy beta coefficients across the parameter grid.

Input:
    - sensitivity_glmer_results_averaged.csv

Output:
    - 4 PDF files (2 DVs × 2 datasets)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ── Configuration ────────────────────────────────────────────────────
RESULTS_CSV = "analysis/glmer_sensitivity_twolayers_averaged10seeds/output/sensitivity_glmer_results_averaged.csv"
FIGURE_DIR = "analysis/glmer_sensitivity_twolayers_averaged10seeds/heatmap"

os.makedirs(FIGURE_DIR, exist_ok=True)

# ── 1. Load results ─────────────────────────────────────────────────
def load_results(filepath):
    df = pd.read_csv(filepath)
    df["sig_label"] = df["p"].apply(
        lambda p: "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
    )
    df["cell_label"] = df.apply(
        lambda r: f"{r['beta']:.2f}{r['sig_label']}" if pd.notna(r['beta']) else "—",
        axis=1
    )
    return df


# ── 2. Plot heatmap ─────────────────────────────────────────────────
def plot_sensitivity_heatmap(df_sub, title, filename):
    hidden_dims = sorted(df_sub["hidden_dim"].unique(), reverse=True)
    epochs = sorted(df_sub["epoch"].unique())

    pivot_beta = df_sub.pivot(index="hidden_dim", columns="epoch", values="beta")
    pivot_beta = pivot_beta.reindex(index=hidden_dims, columns=epochs)

    pivot_label = df_sub.pivot(index="hidden_dim", columns="epoch", values="cell_label")
    pivot_label = pivot_label.reindex(index=hidden_dims, columns=epochs).fillna("—")

    pivot_ci = df_sub.pivot(index="hidden_dim", columns="epoch", values="ci_excludes_zero")
    pivot_ci = pivot_ci.reindex(index=hidden_dims, columns=epochs).fillna(False)

    vmin = min(0, pivot_beta.min().min() - 0.02)
    vmax = pivot_beta.max().max() + 0.02

    fig = plt.figure(figsize=(16, 6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[14, 0.6], wspace=0.03)
    ax_heat = fig.add_subplot(gs[0, 0])
    ax_cbar = fig.add_subplot(gs[0, 1])

    # Heatmap
    sns.heatmap(pivot_beta.astype(float), annot=pivot_label.values, fmt="",
                cmap="YlOrRd", vmin=vmin, vmax=vmax,
                linewidths=0.5, linecolor="white",
                cbar=False, ax=ax_heat, annot_kws={"fontsize": 8})

    # Grey out cells where CI includes zero
    for idx, h in enumerate(hidden_dims):
        for j, ep in enumerate(epochs):
            ci_excl = pivot_ci.loc[h, ep] if h in pivot_ci.index and ep in pivot_ci.columns else False
            if not ci_excl:
                ax_heat.add_patch(plt.Rectangle(
                    (j, idx), 1, 1,
                    facecolor="white", alpha=0.6, zorder=3
                ))
                label = pivot_label.loc[h, ep] if h in pivot_label.index and ep in pivot_label.columns else "—"
                ax_heat.text(j + 0.5, idx + 0.5, label,
                             ha="center", va="center",
                             fontsize=8, color="#999999", zorder=4)

    ax_heat.set_xlabel("Epoch", fontsize=11)
    ax_heat.set_ylabel("Hidden Dimension", fontsize=11)
    ax_heat.tick_params(axis="x", rotation=0, labelsize=9)
    ax_heat.tick_params(axis="y", labelsize=9)
    ax_heat.set_title(title, fontsize=13, fontweight="bold", pad=10)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap="YlOrRd", norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=ax_cbar)
    cb.set_label("Entropy β", fontsize=10)

    # Summary text
    n_total = pivot_ci.size
    n_sig = int(pivot_ci.sum().sum())
    fig.text(0.5, -0.02,
             f"CI excludes zero: {n_sig}/{n_total} ({100*n_sig/n_total:.0f}%)  |  "
             f"Grey = CI includes zero, Colored = CI excludes zero",
             ha="center", fontsize=10, style="italic", color="#555555")

    plt.savefig(os.path.join(FIGURE_DIR, f"{filename}.pdf"), bbox_inches="tight")
    plt.close()
    print(f"  → Saved {filename}.pdf")


# ── MAIN ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    print("Loading averaged glmer results...")
    df_results = load_results(RESULTS_CSV)
    print(f"  {len(df_results)} rows")

    datasets = sorted(df_results["dataset"].unique())
    dvs = sorted(df_results["dv"].unique())

    for dv in dvs:
        dv_label = "TOP Rate" if dv == "TOP" else "Writing Latency (log RT)"

        for dataset in datasets:
            df_sub = df_results[(df_results["dv"] == dv) & (df_results["dataset"] == dataset)]
            if len(df_sub) == 0:
                continue

            title = f"Entropy β → {dv_label}: {dataset} (averaged entropy)"
            filename = f"heatmap_glmer_beta_{dv.lower()}_{dataset.lower()}_averaged"

            print(f"\n  Plotting {dataset} | {dv}...")
            plot_sensitivity_heatmap(df_sub, title, filename)

    # Summary
    print(f"\n{'='*60}")
    print("  SUMMARY (Averaged Entropy)")
    print(f"{'='*60}")
    for dv in dvs:
        for ds in datasets:
            sub = df_results[(df_results["dv"] == dv) & (df_results["dataset"] == ds)]
            if len(sub) == 0:
                continue
            n_sig = sub["ci_excludes_zero"].sum()
            n_total = len(sub)
            print(f"  {ds} | {dv}: CI excludes zero in {n_sig}/{n_total} ({100*n_sig/n_total:.0f}%), "
                  f"beta range [{sub['beta'].min():.3f}, {sub['beta'].max():.3f}]")

    print(f"\n✅ Done!")