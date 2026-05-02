"""
02_sanity_check_glyph_embeddings.py
====================================
Validate that raw 1728-dim glyph embeddings from ChineseBERT capture
meaningful visual similarity before computing glyph crowdedness.

Run this AFTER  01_get_glyph_embeddings.py     (extraction)
     and BEFORE 03_compute_glyph_crowdedness.py (crowdedness)

Three checks:
  1. Nearest-neighbor probe: do characters sharing radicals cluster?
  2. Within-family vs between-family cosine distance (Cohen's d)
  3. Distance distribution statistics (compare with 768-dim baseline)

Input:
    word_glyph_embeddings.pt  (from 01, word-centric format)

Output:
    prints to console + saves a distance histogram figure
"""

import torch
import numpy as np
from collections import defaultdict
from itertools import combinations

# ==========================================
# CONFIGURATION
# ==========================================
GLYPH_EMB_FILE = "analysis/glyph_embedding_chinesebert/word_glyph_embeddings_chinesebert.pt"
FIG_OUTPUT = "analysis/glyph_crowdedness/glyph_distance_distribution.png"

# ==========================================
# Radical families for validation
# ==========================================
# Hand-picked families: each group shares a common radical/component.
# You can expand or modify these based on which characters are in your
# embedding file. Characters not found in the embeddings will be skipped.

RADICAL_FAMILIES = {
    "氵(water)":   list("江河湖海洋洗泪浪波流溪漂潮沙泥池泡沉淹渡浅深清温液汗汁沿洒油洞活济浮泊泄润渐淡混渠渴湿漫澄滤滴"),
    "木(wood)":    list("林森松柏杨柳桥梯棉棋楼概模横樱桃核根株格枝杆板材杯析枕架枪柜桂椅植检棍棒椒棠槐榆楷榜"),
    "犭(animal)":  list("猫猪狗猎猛狂独狭狮猜猴狐狼猿獾狈"),
    "口(mouth)":   list("吃吹呼吸咬喝叫叹哭喊喘嘴咳唇啄嚼呢吗呀哦哈唤唱嗓嚏咽呕哑叨吵哲品喻嘱咒咨嘲啸"),
    "女(woman)":   list("妈姐妹姑娘婆媳嫁娶妆妇妖妒姿婴姓委妨姻媒嫩婶妙姥娱妄妥婉"),
    "金钅(metal)": list("铁铜钢银钱针铃钻镜链锁锅锤铺铸镇锻铭锐钩铲钮钉镶锈锚"),
    "火灬(fire)":  list("烧灿烟灯炮灰烤烂灵炒炸炉煮煎熬煤熄燃烈焰煌焦烘炫煲"),
    "艹(grass)":   list("花草苗菜药茶芽荷莲蘑菇芹蒜葱荣莫蔬蓝萝藏薄蕉蓄苍芒茂荒蔓莽葬蔑蒸藤蕴"),
    "言讠(speech)": list("说话语读认识记论议让评讲许诉诗词证设访试诚误谈谊谋谜谣谦谨谱"),
    "心忄(heart)": list("想思怕急惊悲愁憾恨怒恐惧愤慌惭悔忆忍怀悄惩恳惰懒慈慧懂忧憎惫懊"),
    "手扌(hand)":  list("打找把拉抓抢抱拍挂指挑挡抹拔捡接推掉掌排探描提握揭搬搜摸摇撞撑操擦抛拦拖拧拨择挤"),
    "土(earth)":   list("地场坊坐坑坚坝坛坡坦垂埋城域培基堆堂堡堤塌塑塔塘墙壁壳壤"),
}

# ==========================================
# 1. Load embeddings (word-centric → char-level)
# ==========================================
print("=" * 60)
print("GLYPH EMBEDDING SANITY CHECK")
print("=" * 60)

print("\n[1/4] Loading glyph embeddings...")
word_data = torch.load(GLYPH_EMB_FILE, map_location="cpu")

# Extract unique char-level embeddings from word-centric format
char_embeddings = {}
for word, data in word_data.items():
    for char_info in data["characters"]:
        char = char_info["char"]
        if "glyph_embedding" in char_info and char not in char_embeddings:
            char_embeddings[char] = char_info["glyph_embedding"]

all_chars = sorted(char_embeddings.keys())
emb_dim = char_embeddings[all_chars[0]].shape[0]
print(f"  Loaded {len(all_chars)} characters, {emb_dim}-dim")
print(f"  (extracted from {len(word_data)} words)")

# Build matrix
emb_matrix = torch.stack([char_embeddings[c] for c in all_chars]).numpy()
char_to_idx = {c: i for i, c in enumerate(all_chars)}

# Normalize for cosine
norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
norms = np.maximum(norms, 1e-8)
emb_normed = emb_matrix / norms

# ==========================================
# 2. Distance distribution (Check 3)
# ==========================================
print("\n[2/4] Computing pairwise cosine distances...")
cos_sim = emb_normed @ emb_normed.T
cos_dist = 1.0 - cos_sim
np.fill_diagonal(cos_dist, 0.0)
cos_dist = np.clip(cos_dist, 0.0, 2.0)

# Upper triangle only (unique pairs)
triu_idx = np.triu_indices_from(cos_dist, k=1)
all_distances = cos_dist[triu_idx]

print(f"\n  Distance distribution ({len(all_distances):,} pairs):")
print(f"    Mean:   {all_distances.mean():.4f}")
print(f"    SD:     {all_distances.std():.4f}")
print(f"    Min:    {all_distances.min():.4f}")
print(f"    Max:    {all_distances.max():.4f}")
print(f"    Q25:    {np.percentile(all_distances, 25):.4f}")
print(f"    Median: {np.percentile(all_distances, 50):.4f}")
print(f"    Q75:    {np.percentile(all_distances, 75):.4f}")

cv = all_distances.std() / all_distances.mean() * 100
print(f"    CV:     {cv:.2f}%")

if cv < 5:
    print("  ⚠️  WARNING: Very low CV — distances are nearly uniform!")
    print("     This suggests the embeddings may not differentiate characters well.")
    print("     (This was the problem with the 768-dim projected version.)")
else:
    print("  ✅ Distance distribution has reasonable spread.")

# Save histogram
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.hist(all_distances, bins=100, density=True, alpha=0.7, color="steelblue",
            edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Cosine distance", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(f"Raw glyph embedding pairwise distances ({emb_dim}-dim)\n"
                 f"Mean={all_distances.mean():.3f}, SD={all_distances.std():.3f}, "
                 f"CV={cv:.1f}%",
                 fontsize=11)
    ax.axvline(all_distances.mean(), color="red", linestyle="--", alpha=0.7,
               label=f"Mean = {all_distances.mean():.3f}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_OUTPUT, dpi=150)
    print(f"  Saved histogram → {FIG_OUTPUT}")
except ImportError:
    print("  (matplotlib not available — skipping histogram)")

# ==========================================
# 3. Nearest-neighbor probe (Check 1)
# ==========================================
print("\n[3/4] Nearest-neighbor probe...")
print("  For selected characters, showing top-10 nearest neighbors.\n")

K = 10  # number of neighbors to show

# Pick a few representative characters from different families
probe_chars = {
    "猫 (cat, 犭radical)":       "猫",
    "江 (river, 氵radical)":     "江",
    "松 (pine, 木radical)":      "松",
    "铁 (iron, 钅radical)":      "铁",
    "花 (flower, 艹radical)":    "花",
    "说 (speak, 讠radical)":     "说",
    "想 (think, 心radical)":     "想",
    "打 (hit, 扌radical)":       "打",
    "烧 (burn, 火radical)":      "烧",
    "地 (ground, 土radical)":    "地",
    "吃 (eat, 口radical)":       "吃",
    "妈 (mom, 女radical)":       "妈",
}

for label, char in probe_chars.items():
    if char not in char_to_idx:
        print(f"  {label}: not in embeddings, skipping")
        continue
    idx = char_to_idx[char]
    distances = cos_dist[idx, :]
    # Sort and get top K+1 (excluding self)
    sorted_idx = np.argsort(distances)
    neighbors = []
    for j in sorted_idx:
        if all_chars[j] == char:
            continue
        neighbors.append((all_chars[j], distances[j]))
        if len(neighbors) >= K:
            break
    neighbor_str = "  ".join([f"{c}({d:.3f})" for c, d in neighbors])
    print(f"  {label}")
    print(f"    → {neighbor_str}")
    print()

# ==========================================
# 4. Within-family vs between-family (Check 2)
# ==========================================
print("[4/4] Within-family vs between-family distances...\n")

results = []

for family_name, family_chars in RADICAL_FAMILIES.items():
    # Filter to chars that exist in embeddings
    present = [c for c in family_chars if c in char_to_idx]
    if len(present) < 3:
        print(f"  {family_name}: only {len(present)} chars found, skipping")
        continue

    family_indices = [char_to_idx[c] for c in present]
    non_family_indices = [i for i in range(len(all_chars)) if i not in set(family_indices)]

    # Within-family distances
    within_dists = []
    for i, j in combinations(family_indices, 2):
        within_dists.append(cos_dist[i, j])
    within_dists = np.array(within_dists)

    # Between-family distances (each family member to a random sample of non-family)
    # Sample to keep computation manageable
    np.random.seed(42)
    sample_size = min(500, len(non_family_indices))
    sampled_non_family = np.random.choice(non_family_indices, size=sample_size, replace=False)

    between_dists = []
    for i in family_indices:
        for j in sampled_non_family:
            between_dists.append(cos_dist[i, j])
    between_dists = np.array(between_dists)

    # Cohen's d
    pooled_sd = np.sqrt((within_dists.std()**2 + between_dists.std()**2) / 2)
    if pooled_sd > 0:
        cohens_d = (between_dists.mean() - within_dists.mean()) / pooled_sd
    else:
        cohens_d = 0.0

    results.append({
        "family": family_name,
        "n_chars": len(present),
        "n_within_pairs": len(within_dists),
        "within_mean": within_dists.mean(),
        "between_mean": between_dists.mean(),
        "cohens_d": cohens_d,
    })

    print(f"  {family_name} ({len(present)} chars)")
    print(f"    Within-family mean dist:  {within_dists.mean():.4f} (SD={within_dists.std():.4f})")
    print(f"    Between-family mean dist: {between_dists.mean():.4f} (SD={between_dists.std():.4f})")
    print(f"    Cohen's d: {cohens_d:.3f}", end="")
    if cohens_d > 0.8:
        print("  ✅ large effect")
    elif cohens_d > 0.5:
        print("  ✅ medium effect")
    elif cohens_d > 0.2:
        print("  ⚠️  small effect")
    else:
        print("  ❌ negligible effect")
    print()

# Summary
if results:
    ds = [r["cohens_d"] for r in results]
    mean_d = np.mean(ds)
    print(f"  ─────────────────────────────────")
    print(f"  Overall mean Cohen's d: {mean_d:.3f}")
    n_large = sum(1 for d in ds if d > 0.8)
    n_medium = sum(1 for d in ds if 0.5 < d <= 0.8)
    n_small = sum(1 for d in ds if 0.2 < d <= 0.5)
    n_negligible = sum(1 for d in ds if d <= 0.2)
    print(f"  Large (>0.8):     {n_large}/{len(ds)}")
    print(f"  Medium (0.5-0.8): {n_medium}/{len(ds)}")
    print(f"  Small (0.2-0.5):  {n_small}/{len(ds)}")
    print(f"  Negligible:       {n_negligible}/{len(ds)}")

    print()
    if mean_d > 0.5:
        print("  ✅ PASS: Glyph embeddings capture radical-level visual similarity.")
        print("     Safe to proceed with glyph crowdedness computation.")
    elif mean_d > 0.2:
        print("  ⚠️  MARGINAL: Some visual structure captured, but effect is weak.")
        print("     Proceed with caution; glyph crowdedness may have limited utility.")
    else:
        print("  ❌ FAIL: Glyph embeddings do not clearly separate radical families.")
        print("     Consider alternative representations before computing crowdedness.")

print("\n✅ Sanity check complete.")