"""
Sensitivity Analysis Heatmap — One-Hidden-Layer Model (TOP Rate only)
======================================================================
Two-stage parameter selection procedure:
  Stage 1 — Exclude hidden_dims where ΔAcc < threshold.
  Stage 2 — Pick the (hidden_dim, epoch) with highest correlation.

Produces 3 figures: Huang, Wang Small, Averaged.
"""

import os, re, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy.stats import pearsonr
from pyprojroot.here import here

# ── Paths ────────────────────────────────────────────────────────────
MODEL_DIR      = here("models/checkpoint_onehidden")
HUANG_REF      = here("data/processed/onehidden/huang_trials.csv")
WANG_SMALL_REF = here("data/processed/onehidden/wang_small_trials.csv")
FIGURE_DIR     = here("manuscript/figures")

ACC_THRESHOLD  = 0.1

# ── 1. Human data: item-level TOP rate ───────────────────────────────
def compute_top_rate(filepath):
    df = pd.read_csv(filepath)
    return (
        df[df["top_eligible"] == True]
        .groupby(["Character", "Word"])
        .agg(TOP_Y=("top_binary", "sum"), TOP_Total=("top_binary", "count"))
        .assign(TOP_Rate=lambda d: d["TOP_Y"] / d["TOP_Total"])
        .reset_index()
    )

df_top_huang  = compute_top_rate(HUANG_REF)
df_top_wang_s = compute_top_rate(WANG_SMALL_REF)

# ── 2. Load all model checkpoint CSVs ────────────────────────────────
model_files = sorted(glob.glob(os.path.join(MODEL_DIR, "*.csv")))
frames = []
for f in model_files:
    m = re.search(r"hidden(\d+)", os.path.basename(f))
    if not m:
        continue
    df_tmp = pd.read_csv(f, usecols=[
        "Epoch", "Target Char", "Context Word", "Entropy", "Is Correct"
    ])
    df_tmp["hidden_dim"] = int(m.group(1))
    frames.append(df_tmp)

df_model = pd.concat(frames, ignore_index=True)

# ── 3. Learning curves → ΔAcc per hidden_dim ────────────────────────
df_learning = (
    df_model.groupby(["hidden_dim", "Epoch"])
    .agg(Accuracy=("Is Correct", "mean"))
    .reset_index()
)

def compute_delta_acc(df_learning):
    records = []
    for h, grp in df_learning.groupby("hidden_dim"):
        grp_sorted = grp.sort_values("Epoch")
        acc_first = grp_sorted["Accuracy"].iloc[0]
        acc_last  = grp_sorted["Accuracy"].iloc[-1]
        records.append({
            "hidden_dim": h,
            "acc_first": acc_first,
            "acc_last": acc_last,
            "delta_acc": acc_last - acc_first,
        })
    return pd.DataFrame(records)

df_delta = compute_delta_acc(df_learning)
excluded_dims = set(df_delta.loc[df_delta["delta_acc"] < ACC_THRESHOLD, "hidden_dim"])

print("\nΔAcc per hidden_dim:")
for _, row in df_delta.sort_values("hidden_dim").iterrows():
    marker = "  ✗" if row["hidden_dim"] in excluded_dims else "  ✓"
    print(f"{marker} H={int(row['hidden_dim']):>4d}:  "
          f"Acc_first={row['acc_first']:.4f}  "
          f"Acc_last={row['acc_last']:.4f}  "
          f"ΔAcc={row['delta_acc']:.4f}")

print(f"\nStage 1 — ACC threshold = {ACC_THRESHOLD}")
print(f"  Excluded: {sorted(excluded_dims) or 'none'}")
print(f"  Surviving: {sorted(set(df_delta['hidden_dim']) - excluded_dims)}")

# ── 4. Correlation grids (TOP rate only) ─────────────────────────────
def merge_and_correlate(df_model, df_human, human_col):
    df_m = df_model.merge(
        df_human[["Character", "Word", human_col]],
        left_on=["Target Char", "Context Word"],
        right_on=["Character", "Word"],
        how="inner"
    ).drop(columns=["Character", "Word"])

    records = []
    for (h, ep), grp in df_m.groupby(["hidden_dim", "Epoch"]):
        r, p = pearsonr(grp["Entropy"], grp[human_col])
        records.append({"hidden_dim": h, "Epoch": ep, "r": r, "p": p,
                        "sig": "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""})
    return pd.DataFrame(records)

df_cor_huang  = merge_and_correlate(df_model, df_top_huang,  "TOP_Rate")
df_cor_wang_s = merge_and_correlate(df_model, df_top_wang_s, "TOP_Rate")

# Averaged
def average_correlations(df1, df2):
    df_avg = df1.merge(df2, on=["hidden_dim", "Epoch"], suffixes=("_1", "_2"))
    df_avg["r"] = (df_avg["r_1"] + df_avg["r_2"]) / 2
    df_avg["sig"] = ""
    df_avg["p"]   = np.nan
    return df_avg[["hidden_dim", "Epoch", "r", "p", "sig"]]

df_cor_top_avg = average_correlations(df_cor_huang, df_cor_wang_s)


# ── 5. Plotting function ────────────────────────────────────────────
def plot_heatmap_with_acc(df_cor, df_delta, excluded_dims,
                          title, filename, acc_threshold=ACC_THRESHOLD,
                          vmin=None, vmax=None):
    hidden_dims = sorted(df_cor["hidden_dim"].unique(), reverse=True)
    epochs      = sorted(df_cor["Epoch"].unique())

    pivot = df_cor.pivot(index="hidden_dim", columns="Epoch", values="r")
    pivot = pivot.loc[hidden_dims, epochs]

    annot_df = df_cor.copy()
    annot_df["label"] = annot_df.apply(lambda r: f"{r['r']:.2f}{r['sig']}", axis=1)
    annot_pivot = annot_df.pivot(index="hidden_dim", columns="Epoch", values="label")
    annot_pivot = annot_pivot.loc[hidden_dims, epochs]

    if vmin is None:
        vmin = max(0, pivot.min().min() - 0.05)
    if vmax is None:
        vmax = min(1, pivot.max().max() + 0.05)

    # Best cell (Stage 2)
    surviving = df_cor[~df_cor["hidden_dim"].isin(excluded_dims)]
    if len(surviving) > 0:
        best = surviving.loc[surviving["r"].idxmax()]
        best_h, best_ep = int(best["hidden_dim"]), int(best["Epoch"])
    else:
        best_h, best_ep = None, None

    # Figure
    fig = plt.figure(figsize=(16, 7))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.2, 14, 0.6], wspace=0.05)

    ax_acc  = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[0, 1])
    ax_cbar = fig.add_subplot(gs[0, 2])

    # LEFT PANEL: ΔAcc bars
    delta_map = df_delta.set_index("hidden_dim")["delta_acc"]
    y_positions = np.arange(len(hidden_dims))

    bar_colors = ["#bdbdbd" if h in excluded_dims else "#4a90d9"
                  for h in hidden_dims]

    ax_acc.barh(y_positions, [delta_map[h] for h in hidden_dims],
                color=bar_colors, edgecolor="white", linewidth=0.5, height=0.8)
    ax_acc.axvline(acc_threshold, color="#e74c3c", linewidth=1.2,
                   linestyle="--", zorder=5)
    ax_acc.set_yticks(y_positions)
    ax_acc.set_yticklabels([str(h) for h in hidden_dims], fontsize=9)
    ax_acc.set_xlabel("ΔAcc", fontsize=10)
    ax_acc.set_ylabel("Hidden Dimension", fontsize=11)
    ax_acc.set_ylim(-0.5, len(hidden_dims) - 0.5)
    ax_acc.invert_yaxis()
    ax_acc.invert_xaxis()
    ax_acc.tick_params(axis="x", labelsize=8)
    ax_acc.set_title("Stage 1", fontsize=10, fontweight="bold")

    # MAIN PANEL: Heatmap
    pivot_float = pivot.astype(float)
    sns.heatmap(
        pivot_float, annot=annot_pivot.values, fmt="",
        cmap="YlOrRd", vmin=vmin, vmax=vmax,
        linewidths=0.5, linecolor="white",
        cbar=False, ax=ax_heat,
        annot_kws={"fontsize": 8}
    )

    # Grey-out excluded rows
    for idx, h in enumerate(hidden_dims):
        if h in excluded_dims:
            ax_heat.add_patch(plt.Rectangle(
                (0, idx), len(epochs), 1,
                facecolor="white", alpha=0.65, zorder=3
            ))
            for j, ep in enumerate(epochs):
                val = annot_pivot.loc[h, ep]
                ax_heat.text(j + 0.5, idx + 0.5, val,
                             ha="center", va="center",
                             fontsize=8, color="#999999", zorder=4)

    # Highlight best cell
    if best_h is not None:
        row_idx = hidden_dims.index(best_h)
        col_idx = epochs.index(best_ep)
        ax_heat.add_patch(plt.Rectangle(
            (col_idx, row_idx), 1, 1,
            fill=False, edgecolor="black", linewidth=2.5, zorder=5
        ))

    ax_heat.set_xlabel("Epoch", fontsize=11)
    ax_heat.set_ylabel("")
    ax_heat.set_yticklabels([])
    ax_heat.tick_params(axis="x", rotation=0, labelsize=9)
    ax_heat.set_title(title, fontsize=13, fontweight="bold", pad=10)

    # COLORBAR
    sm = plt.cm.ScalarMappable(cmap="YlOrRd",
                               norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=ax_cbar)
    cb.set_label("Pearson r", fontsize=10)

    # Legend annotation
    if best_h is not None:
        fig.text(0.5, -0.02,
                 f"Stage 2 — Best surviving config: hidden_dim = {best_h}, "
                 f"epoch = {best_ep}, r = {best['r']:.4f}",
                 ha="center", fontsize=10, style="italic")

    plt.savefig(os.path.join(FIGURE_DIR, f"{filename}.png"),
                dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(FIGURE_DIR, f"{filename}.pdf"),
                bbox_inches="tight")
    plt.show()
    print(f"  → Saved {filename}.png / .pdf")


# ── 6. Generate figures ──────────────────────────────────────────────
if __name__ == "__main__":

    configs = [
        (df_cor_huang,   "Entropy ~ TOP Rate: Huang (200 chars)",
                         "heatmap_entropy_top_huang_onehidden"),
        (df_cor_wang_s,  "Entropy ~ TOP Rate: Wang Small (200 chars)",
                         "heatmap_entropy_top_wang_small_onehidden"),
        (df_cor_top_avg, "Entropy ~ TOP Rate: Averaged (Huang + Wang Small)",
                         "heatmap_entropy_top_averaged_onehidden"),
    ]

    for df_cor, title, fname in configs:
        print(f"\n{'='*60}")
        print(f"  {title}")
        print(f"{'='*60}")
        plot_heatmap_with_acc(df_cor, df_delta, excluded_dims,
                              title=title, filename=fname)
