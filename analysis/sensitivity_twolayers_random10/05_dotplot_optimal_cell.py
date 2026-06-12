"""
Step 5: Optimal-Cell Per-Seed Dot Plot
======================================

For the optimal (hidden_dim, epoch) cell selected in Step 4, recompute the
partial correlation (entropy vs log latency | covariates) for EACH seed
separately, and show the per-seed values as a dot plot.

Rationale: the averaged heatmap shows WHERE the signal is, but collapses the
seed dimension into a single number. SD alone can't tell "10 points clustered"
apart from "9 clustered + 1 outlier". This plot puts the actual numbers behind
the reported cell on display, so a reader can see the result is a tight cluster
rather than one lucky seed. It also makes any remaining outlier seed obvious.

Input:
    - wang_1400_entropy_with_covariates.csv   : from Step 2b (same as Step 4)
    - optimal_parameters.csv                  : from Step 4

Output:
    - dotplot_partial_corr_optimal_seeds.pdf / .png
    - dotplot_partial_corr_optimal_seeds.csv  (the per-seed values behind the figure)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression

# ============================================================
# 0. Paths / config  (change these per architecture)
# ============================================================
DATA_CSV    = "analysis/sensitivity_twolayers_random10/output/wang_1400_entropy_with_covariates.csv"
OPTIMAL_CSV = "analysis/sensitivity_twolayers_random10/output/optimal_parameters.csv"
OUTPUT_DIR  = "analysis/sensitivity_twolayers_random10/output"
ARCH_LABEL  = "TWO-hidden-layer"          # used in the title only

SEEDS = [7, 42, 88, 123, 200, 314, 456, 555, 789, 999]
COVARIATES = ["FreqCount", "AoA", "zwFamiliarity", "SRO", "zRegularity", "nStroke"]

# Optional manual override of the optimal cell. Leave as None to read the
# cell from OPTIMAL_CSV (keeps this plot consistent with the heatmap).
OVERRIDE_HIDDEN_DIM = None
OVERRIDE_EPOCH = None

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 1. Helper (identical to Step 4)
# ============================================================
def partial_corr(df_group, x_col, y_col, covar_cols):
    X_c = df_group[covar_cols].values
    reg_x = LinearRegression().fit(X_c, df_group[x_col].values)
    reg_y = LinearRegression().fit(X_c, df_group[y_col].values)
    resid_x = df_group[x_col].values - reg_x.predict(X_c)
    resid_y = df_group[y_col].values - reg_y.predict(X_c)
    return pearsonr(resid_x, resid_y)

# ============================================================
# 2. Load data + resolve the optimal cell
# ============================================================
df_all = pd.read_csv(DATA_CSV)
df_all = df_all.dropna(subset=COVARIATES + ["Entropy", "TOP", "Log_Latency"])

if OVERRIDE_HIDDEN_DIM is not None and OVERRIDE_EPOCH is not None:
    best_h, best_ep = int(OVERRIDE_HIDDEN_DIM), int(OVERRIDE_EPOCH)
    print(f"Using manual optimal cell: hidden_dim={best_h}, epoch={best_ep}")
else:
    df_opt = pd.read_csv(OPTIMAL_CSV)
    best_h = int(df_opt["hidden_dim"].iloc[0])
    best_ep = int(df_opt["epoch"].iloc[0])
    print(f"Optimal cell from {os.path.basename(OPTIMAL_CSV)}: "
          f"hidden_dim={best_h}, epoch={best_ep}")

# ============================================================
# 3. Per-seed partial r at the optimal cell
# ============================================================
records = []
for seed in SEEDS:
    grp = df_all[(df_all["Seed"] == seed) &
                 (df_all["hidden_dim"] == best_h) &
                 (df_all["Epoch"] == best_ep)]
    if len(grp) == 0:
        print(f"  WARNING: no rows for seed {seed} at the optimal cell -- skipped")
        continue
    r, p = partial_corr(grp, "Entropy", "Log_Latency", COVARIATES)
    records.append({"Seed": seed, "n": len(grp), "r": r, "p": p})

df_seed = pd.DataFrame(records).sort_values("Seed").reset_index(drop=True)

mean_r = df_seed["r"].mean()
sd_r   = df_seed["r"].std(ddof=1)        # matches pandas default used in Step 4
min_r, max_r = df_seed["r"].min(), df_seed["r"].max()

print(f"\nPer-seed partial r at (hidden_dim={best_h}, epoch={best_ep}):")
for _, row in df_seed.iterrows():
    print(f"  Seed {int(row['Seed']):>4}: r = {row['r']:.4f}  (p = {row['p']:.4g})")
print(f"\n  mean = {mean_r:.4f}, SD = {sd_r:.4f}, "
      f"range = [{min_r:.4f}, {max_r:.4f}]")

# Save the underlying numbers (so the figure is fully reproducible / auditable)
csv_out = os.path.join(OUTPUT_DIR, "dotplot_partial_corr_optimal_seeds.csv")
df_seed.to_csv(csv_out, index=False)
print(f"  Saved per-seed values: {csv_out}")

# ============================================================
# 4. Dot plot (one x-tick per seed -> collision-proof even when
#    the 10 points sit almost on top of each other)
# ============================================================
x = np.arange(len(df_seed))

fig, ax = plt.subplots(figsize=(7.2, 5.2))

# mean line + +/-1 SD band (the band being narrow = seeds agree)
ax.axhspan(mean_r - sd_r, mean_r + sd_r, color="#4a90d9", alpha=0.10, zorder=0,
           label="mean ± 1 SD")
ax.axhline(mean_r, color="#e74c3c", linestyle="--", linewidth=1.3, zorder=1,
           label=f"mean = {mean_r:.3f}")

# the per-seed points
ax.scatter(x, df_seed["r"], s=90, color="#4a90d9",
           edgecolor="white", linewidth=1.0, zorder=3)

# y range: zoom on the data with padding
span = max(max_r - min_r, 1e-3)
pad = span * 0.6 + 0.005
ax.set_ylim(min_r - pad, max_r + pad)
# faint zero reference only if it falls inside the view
ylo, yhi = ax.get_ylim()
if ylo <= 0 <= yhi:
    ax.axhline(0, color="#999999", linewidth=0.8, alpha=0.6, zorder=0)

ax.set_xlim(-0.6, len(df_seed) - 0.4)
ax.set_xticks(x)
ax.set_xticklabels([str(int(s)) for s in df_seed["Seed"]], fontsize=9)
ax.set_xlabel("Random seed", fontsize=11)
ax.set_ylabel("Partial r (Entropy, Log Latency | covariates)", fontsize=11)
ax.set_title(f"{ARCH_LABEL}: per-seed partial r at optimal cell\n"
             f"(hidden_dim = {best_h}, epoch = {best_ep}; {len(df_seed)} seeds)",
             fontsize=12, fontweight="bold")

# summary stats box
ax.text(0.97, 0.03,
        f"mean = {mean_r:.4f}\nSD = {sd_r:.4f}\n"
        f"range = [{min_r:.4f}, {max_r:.4f}]",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cccccc"))

ax.legend(loc="upper right", fontsize=9, frameon=True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "dotplot_partial_corr_optimal_seeds.pdf"),
            bbox_inches="tight")
plt.savefig(os.path.join(OUTPUT_DIR, "dotplot_partial_corr_optimal_seeds.png"),
            dpi=200, bbox_inches="tight")
plt.close()
print(f"\n  Saved dot plot (PDF + PNG) to {OUTPUT_DIR}")
print("Done!")