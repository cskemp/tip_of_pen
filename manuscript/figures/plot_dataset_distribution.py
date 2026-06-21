"""
Plot Dataset Distributions for Manuscript
==========================================

Purpose:
    Generate two PDF figures showing the ranked distribution of TOP rate
    and writing latency across the ~1,600 characters in Wang et al. (2020),
    with test characters (n = 200) and validation characters (n ≈ 1,400)
    highlighted in different colors.

    These figures are designed to be placed side by side as subfigures
    in Overleaf (each at 0.48\textwidth), so figsize is set to the
    approximate final rendering width (~3.1 inches) to avoid font scaling.

Outputs:
    - manuscript/figures/dataset_distribution_top.pdf
    - manuscript/figures/dataset_distribution_latency.pdf
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import os

# ============================================================
# CONFIGURATION
# ============================================================
WANG_PATH   = "data/raw/wang2020/Database.xlsx"
HUANG_PATH  = "data/raw/huang2021/huang_tip_of_pen_character-id.xlsx"
TOKENS_PATH = "data/processed/tokens_CLD_clean.csv"
OUTPUT_DIR  = "manuscript/figures"

# Figure dimensions: set to approximate final size in PDF
# JML single-column text width ≈ 6.5 in; each subfigure at 0.48\textwidth ≈ 3.1 in
FIG_WIDTH  = 3.3   # inches (slightly wider than final to allow tight_layout margins)
FIG_HEIGHT = 2.6   # inches

# Font sizes (will appear at approximately this size in final PDF)
FONT_AXIS_LABEL = 9
FONT_TICK_LABEL = 8
FONT_LEGEND     = 7.5

# Point sizes (adjusted for small figure)
SIZE_TEST       = 6
SIZE_VALIDATION = 2

# Colors
COLOR_TEST       = "#E63946"
COLOR_VALIDATION = "#457B9D"

# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Set matplotlib defaults for consistent styling
matplotlib.rcParams.update({
    "font.size":        FONT_TICK_LABEL,
    "axes.labelsize":   FONT_AXIS_LABEL,
    "xtick.labelsize":  FONT_TICK_LABEL,
    "ytick.labelsize":  FONT_TICK_LABEL,
    "legend.fontsize":  FONT_LEGEND,
    "pdf.fonttype":     42,      # TrueType fonts in PDF (editable in Illustrator)
    "ps.fonttype":      42,
    "axes.spines.top":  False,
    "axes.spines.right": False,
})

# ============================================================
# 1. Load data
# ============================================================
df_wang   = pd.read_excel(WANG_PATH, sheet_name="Data")
df_huang  = pd.read_excel(HUANG_PATH)
df_tokens = pd.read_csv(TOKENS_PATH)

huang_chars = set(df_huang["Character"].values)

# ============================================================
# 2. Build valid (char, word) set from training corpus
# ============================================================
token_keys = set(zip(df_tokens["char"], df_tokens["word"]))

# ============================================================
# 3. Assign groups: test (Huang 200) vs validation (remaining)
# ============================================================
df_wang = df_wang.copy()
df_wang["group"] = "validation"
df_wang.loc[df_wang["Character"].isin(huang_chars), "group"] = "test"

# Exclude characters not in training corpus
df_remaining = df_wang[df_wang["group"] == "validation"].copy()
df_remaining["in_corpus"] = df_remaining.apply(
    lambda row: (row["Character"], row["Word"]) in token_keys, axis=1
)
excluded_chars = set(df_remaining[~df_remaining["in_corpus"]]["Character"].values)
df_wang.loc[df_wang["Character"].isin(excluded_chars), "group"] = "excluded"

# Keep only test + validation
df_plot = df_wang[df_wang["group"].isin(["test", "validation"])].copy()

counts = df_plot["group"].value_counts()
print(f"Test characters: {counts['test']}, Validation characters: {counts['validation']}")

# ============================================================
# 4. Plot settings
# ============================================================
plot_cfg = {
    "validation": {
        "color": COLOR_VALIDATION,
        "s": SIZE_VALIDATION,
        "alpha": 0.6,
        "zorder": 1,
        "label": "Validation characters (n ≈ 1,400)",
    },
    "test": {
        "color": COLOR_TEST,
        "s": SIZE_TEST,
        "alpha": 0.85,
        "zorder": 2,
        "label": "Test characters (n = 200)",
    },
}

# ============================================================
# 5a. Plot: TOP rate distribution
# ============================================================
df_top = (
    df_plot[["Character", "Word", "TOP", "group"]]
    .sort_values("TOP", ascending=False)
    .reset_index(drop=True)
)
df_top["rank"] = range(1, len(df_top) + 1)

fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))
for grp in ["validation", "test"]:
    cfg = plot_cfg[grp]
    mask = df_top["group"] == grp
    ax.scatter(
        df_top.loc[mask, "rank"], df_top.loc[mask, "TOP"],
        c=cfg["color"], s=cfg["s"], alpha=cfg["alpha"],
        label=cfg["label"], zorder=cfg["zorder"], edgecolors="none",
    )
ax.set_xlabel("Character rank")
ax.set_ylabel("TOP rate")
ax.legend(loc="upper right", frameon=False)
ax.set_xlim(0, len(df_top) + 20)
ax.set_ylim(-0.02, 1.05)

plt.tight_layout()
out_path = os.path.join(OUTPUT_DIR, "dataset_distribution_top.pdf")
plt.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"→ Saved {out_path}")
plt.close()

# ============================================================
# 5b. Plot: Writing latency distribution
# ============================================================
df_lat = (
    df_plot.dropna(subset=["Latency_Correct"])
    [["Character", "Word", "Latency_Correct", "group"]]
    .sort_values("Latency_Correct", ascending=False)
    .reset_index(drop=True)
)
df_lat["rank"] = range(1, len(df_lat) + 1)

fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))
for grp in ["validation", "test"]:
    cfg = plot_cfg[grp]
    mask = df_lat["group"] == grp
    ax.scatter(
        df_lat.loc[mask, "rank"], df_lat.loc[mask, "Latency_Correct"],
        c=cfg["color"], s=cfg["s"], alpha=cfg["alpha"],
        label=cfg["label"], zorder=cfg["zorder"], edgecolors="none",
    )
ax.set_xlabel("Character rank")
ax.set_ylabel("Writing latency (ms)")
ax.legend(loc="upper right", frameon=False)
ax.set_xlim(0, len(df_lat) + 20)

plt.tight_layout()
out_path = os.path.join(OUTPUT_DIR, "dataset_distribution_latency.pdf")
plt.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"→ Saved {out_path}")
plt.close()

print("\n✅ Done!")
