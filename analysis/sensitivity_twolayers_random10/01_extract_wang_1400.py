"""
Step 1: Extract Wang 1400 Validation Set
=========================================

Purpose:
    From Wang et al. (2020)'s 1,600 characters, remove the 200 characters
    used in Huang et al. (2021). Use ALL remaining characters as an
    independent validation set for hyperparameter selection.

Outputs:
    - wang_1400_characters.csv             : Character list
    - wang_1400_top_distribution.png       : TOP rate distribution plot
    - wang_1400_latency_distribution.png   : Writing latency distribution plot
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ============================================================
# 0. Paths
# ============================================================
WANG_PATH   = "data/raw/wang2020/Database.xlsx"
HUANG_PATH  = "data/raw/huang2021/huang_tip_of_pen_character-id.xlsx"
TOKENS_PATH = "data/processed/tokens_CLD_clean.csv"
OUTPUT_DIR  = "analysis/sensitivity_twolayers_random10/output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 1. Load data
# ============================================================
df_wang   = pd.read_excel(WANG_PATH, sheet_name="Data")
df_huang  = pd.read_excel(HUANG_PATH)
df_tokens = pd.read_csv(TOKENS_PATH)

huang_chars = set(df_huang["Character"].values)
print(f"Wang total: {len(df_wang)}, Huang chars: {len(huang_chars)}")
assert len(huang_chars) == 200
assert huang_chars.issubset(set(df_wang["Character"]))

# ============================================================
# 2. Build valid (char, word) set from training corpus
# ============================================================
token_keys = set(zip(df_tokens["char"], df_tokens["word"]))
print(f"Tokens CLD: {len(token_keys)} unique (char, word) pairs")

# ============================================================
# 3. Separate Huang vs remaining, filter by corpus
# ============================================================
df_wang = df_wang.copy()
df_wang["group"] = "wang_1400"
df_wang.loc[df_wang["Character"].isin(huang_chars), "group"] = "huang"

df_remaining = df_wang[df_wang["group"] == "wang_1400"].copy()
df_remaining["in_corpus"] = df_remaining.apply(
    lambda row: (row["Character"], row["Word"]) in token_keys, axis=1
)

n_in  = df_remaining["in_corpus"].sum()
n_out = (~df_remaining["in_corpus"]).sum()
print(f"\nRemaining characters (Wang - Huang):")
print(f"  Total:                  {len(df_remaining)}")
print(f"  In training corpus:     {n_in}")
print(f"  NOT in training corpus: {n_out}")

if n_out > 0:
    excluded = df_remaining[~df_remaining["in_corpus"]][["Character", "Word", "TOP"]]
    excluded = excluded.sort_values("TOP", ascending=False)
    print(f"  Excluded from analysis:")
    for _, row in excluded.iterrows():
        print(f"    {row['Character']} ({row['Word']}) TOP={row['TOP']:.4f}")

excluded_chars = set(df_remaining[~df_remaining["in_corpus"]]["Character"].values)
df_wang.loc[df_wang["Character"].isin(excluded_chars), "group"] = "excluded"

counts = df_wang["group"].value_counts()
print(f"\nFinal group counts:\n{counts}")
assert counts["huang"] == 200
n_wang1400 = counts["wang_1400"]

# ============================================================
# 4. Summary statistics
# ============================================================
print("\n" + "=" * 55)
for grp in ["huang", "wang_1400"]:
    sub = df_wang[df_wang["group"] == grp]
    print(f"\n  {grp.upper()} (n={len(sub)})")
    print(f"  TOP rate:  mean={sub['TOP'].mean():.4f}, median={sub['TOP'].median():.4f}, "
          f"range=[{sub['TOP'].min():.4f}, {sub['TOP'].max():.4f}]")
    lat = sub["Latency_Correct"].dropna()
    print(f"  Latency:   mean={lat.mean():.1f}ms, median={lat.median():.1f}ms, "
          f"range=[{lat.min():.1f}, {lat.max():.1f}]")
print("=" * 55)

# ============================================================
# 5. Save Wang 1400 character list
# ============================================================
df_out = (
    df_wang[df_wang["group"] == "wang_1400"]
    [["Item", "Character", "Word", "TOP", "Latency_Correct", "nOccurrence", "nTOP"]]
    .sort_values("TOP", ascending=False)
    .reset_index(drop=True)
)

out_csv = os.path.join(OUTPUT_DIR, "wang_1400_characters.csv")
df_out.to_csv(out_csv, index=False)
print(f"\n→ Saved {out_csv} ({len(df_out)} characters)")

# ============================================================
# 6. Plot settings (shared)
# ============================================================
colors  = {"huang": "#E63946",  "wang_1400": "#457B9D"}
labels  = {"huang": "Huang 200", "wang_1400": f"Wang 1400 (n={n_wang1400})"}
sizes   = {"huang": 12,         "wang_1400": 8}
alphas  = {"huang": 0.85,       "wang_1400": 0.6}
zorders = {"huang": 2,          "wang_1400": 1}

# ============================================================
# 7a. Plot: TOP rate distribution
# ============================================================
df_plot_top = (
    df_wang[df_wang["group"].isin(["huang", "wang_1400"])]
    [["Character", "Word", "TOP", "group"]]
    .sort_values("TOP", ascending=False)
    .reset_index(drop=True)
)
df_plot_top["rank"] = range(1, len(df_plot_top) + 1)

fig, ax = plt.subplots(figsize=(14, 5))
for grp in ["wang_1400", "huang"]:
    mask = df_plot_top["group"] == grp
    ax.scatter(df_plot_top.loc[mask, "rank"], df_plot_top.loc[mask, "TOP"],
               c=colors[grp], s=sizes[grp], alpha=alphas[grp],
               label=labels[grp], zorder=zorders[grp], edgecolors="none")
ax.set_xlabel("Character Rank (by TOP rate, high → low)", fontsize=12)
ax.set_ylabel("TOP Rate", fontsize=12)
ax.set_title("TOP Rate Distribution: Huang 200 vs Wang 1400", fontsize=13, fontweight="bold")
ax.legend(fontsize=11, loc="upper right")
ax.set_xlim(0, len(df_plot_top) + 20)
ax.set_ylim(-0.02, 1.05)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "wang_1400_top_distribution.png"), dpi=200, bbox_inches="tight")
print("→ Saved wang_1400_top_distribution.png")
plt.show()

# ============================================================
# 7b. Plot: Writing latency distribution
# ============================================================
df_plot_lat = (
    df_wang[df_wang["group"].isin(["huang", "wang_1400"])]
    .dropna(subset=["Latency_Correct"])
    [["Character", "Word", "Latency_Correct", "group"]]
    .sort_values("Latency_Correct", ascending=False)
    .reset_index(drop=True)
)
df_plot_lat["rank"] = range(1, len(df_plot_lat) + 1)

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

for grp in ["wang_1400", "huang"]:
    mask = df_plot_lat["group"] == grp
    axes[0].scatter(df_plot_lat.loc[mask, "rank"], df_plot_lat.loc[mask, "Latency_Correct"],
                    c=colors[grp], s=sizes[grp], alpha=alphas[grp],
                    label=labels[grp], zorder=zorders[grp], edgecolors="none")
axes[0].set_xlabel("Character Rank (by latency, high → low)", fontsize=12)
axes[0].set_ylabel("Writing Latency (ms)", fontsize=12)
axes[0].set_title("Ranked Latency Distribution", fontsize=13, fontweight="bold")
axes[0].legend(fontsize=10, loc="upper right")
axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)

for grp, color in [("wang_1400", "#457B9D"), ("huang", "#E63946")]:
    sub = df_plot_lat[df_plot_lat["group"] == grp]["Latency_Correct"]
    axes[1].hist(sub, bins=40, alpha=0.5, color=color, label=labels[grp], edgecolor="white")
axes[1].set_xlabel("Writing Latency (ms)", fontsize=12)
axes[1].set_ylabel("Count", fontsize=12)
axes[1].set_title("Latency Histogram: Huang vs Wang 1400", fontsize=13, fontweight="bold")
axes[1].legend(fontsize=10)
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "wang_1400_latency_distribution.png"), dpi=200, bbox_inches="tight")
print("→ Saved wang_1400_latency_distribution.png")
plt.show()

# ============================================================
# 8. Rank distribution check
# ============================================================
print("\n=== Rank distribution (TOP rate) ===")
for grp in ["huang", "wang_1400"]:
    ranks = df_plot_top[df_plot_top["group"] == grp]["rank"]
    print(f"  {grp:12s}: rank [{ranks.min():4d}, {ranks.max():4d}], mean={ranks.mean():.0f}")

print("\n✅ Done!")
