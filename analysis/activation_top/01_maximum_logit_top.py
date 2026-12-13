"""Describe character-average maximum output logits against human TOP rate.

Run from repository root: python analysis/activation_top/01_maximum_logit_top.py
Reads existing hidden22 evaluation CSVs and canonical processed human trials.
Writes descriptive CSVs, a three-panel PDF and metadata in activation_top/output.
Requires pandas, NumPy and Matplotlib; never installs dependencies.
No training, neural inference, behavioral model fitting or manuscript edits.
"""

import json
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as error:
    raise SystemExit(f"Missing dependency: {error.name}. Install it manually.")

# ---- Configuration ---------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = ROOT / "models/twolayers_10-random-seeds/checkpoint"
OUTPUT_DIR = ROOT / "analysis/activation_top/output"
HIDDEN_DIM = 22
EPOCH = 11
SEEDS = [7, 42, 88, 123, 200, 314, 456, 555, 789, 999]
CHUNK_ROWS = 200_000
DATASETS = {"Huang": "huang", "Wang Small": "wang_small", "Wang Full": "wang_full"}
KEYS = ["Character", "Word"]
READ_COLUMNS = ["Epoch", "Target Char", "Context Word", "Top1 Logit", "Is Correct"]
FIGURE_SIZE = (12, 4.3)
POINT_SIZE = 16
POINT_ALPHA = 0.55
COLORS = ["#3B6D99", "#A35736", "#4D8063"]
FONT_SIZE = 10
PDF_NAME = "maximum_logit_top_by_character.pdf"

# ---- Validation helpers ----------------------------------------------------
def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_boolean(values, description, allow_missing=False):
    text = values.astype("string").str.lower().str.strip()
    valid = text.isin(["true", "false", "1", "0"])
    if allow_missing:
        valid = valid | values.isna()
    require(valid.all(), f"Unrecognized boolean values: {description}")
    return text.isin(["true", "1"]).fillna(False)


# ---- Existing output extraction; all CLD contexts are equally weighted ------
def read_seed(seed):
    path = EVALUATION_DIR / f"evaluation_CLD_twolayers_hidden{HIDDEN_DIM}_seed{seed}.csv"
    require(path.exists(), f"Missing evaluation: {path}")
    selected = []
    for chunk in pd.read_csv(path, usecols=READ_COLUMNS, chunksize=CHUNK_ROWS):
        chunk = chunk.loc[chunk["Epoch"].eq(EPOCH)].copy()
        if not chunk.empty:
            selected.append(chunk)
    require(bool(selected), f"No epoch {EPOCH} rows: {path}")
    frame = pd.concat(selected, ignore_index=True).rename(columns={
        "Target Char": "Character", "Context Word": "Word", "Top1 Logit": "maximum_logit"})
    require(frame[KEYS].notna().all().all(), f"Missing item keys: seed {seed}")
    require(np.isfinite(frame.maximum_logit).all(), f"Nonfinite logits: seed {seed}")
    frame["correct"] = parse_boolean(frame["Is Correct"], f"seed {seed} correctness").astype(int)
    # Repeated positions of the same target within a word are averaged first.
    contexts = frame.groupby(KEYS, sort=True).agg(
        maximum_logit=("maximum_logit", "mean"),
        correct_fraction=("correct", "mean"), position_count=("maximum_logit", "size"))
    characters = contexts.groupby("Character").agg(
        maximum_logit=("maximum_logit", "mean"),
        correct_fraction=("correct_fraction", "mean"),
        context_count=("maximum_logit", "size"), position_count=("position_count", "sum"))
    characters["seed"] = seed
    print(f"seed {seed}: {len(frame)} positions, {len(contexts)} contexts, {len(characters)} characters", flush=True)
    return characters.reset_index(), contexts


def extract_model():
    character_frames = []
    reference_counts = None
    paths = []
    for seed in SEEDS:
        characters, contexts = read_seed(seed)
        if reference_counts is None:
            reference_counts = contexts.position_count.copy()
        else:
            require(reference_counts.equals(contexts.position_count),
                    f"Context keys or position counts differ: seed {seed}")
        character_frames.append(characters)
        path = EVALUATION_DIR / f"evaluation_CLD_twolayers_hidden{HIDDEN_DIM}_seed{seed}.csv"
        paths.append({"path": str(path), "bytes": path.stat().st_size,
                      "modified_ns": path.stat().st_mtime_ns})
    seed_values = pd.concat(character_frames, ignore_index=True)
    summary = seed_values.groupby("Character").agg(
        mean_maximum_logit=("maximum_logit", "mean"),
        seed_sd_maximum_logit=("maximum_logit", "std"),
        seed_min_maximum_logit=("maximum_logit", "min"),
        seed_max_maximum_logit=("maximum_logit", "max"),
        mean_correct_fraction=("correct_fraction", "mean"),
        n_seeds=("seed", "size"), n_contexts=("context_count", "first"),
        n_positions=("position_count", "first"))
    require(summary.n_seeds.eq(len(SEEDS)).all(), "Incomplete seed coverage")
    return summary.reset_index(), seed_values, paths


# ---- Human TOP denominators; aggregate trials separately for each dataset ---
def aggregate_behavior(dataset, prefix):
    path = ROOT / "data/processed" / f"{prefix}_trials.csv"
    frame = pd.read_csv(path, usecols=KEYS + ["top_binary", "top_eligible"])
    require(frame[KEYS].notna().all().all(), f"Missing behavior keys: {dataset}")
    eligible = parse_boolean(frame.top_eligible, f"{dataset} TOP eligibility", allow_missing=True)
    retained = frame.loc[eligible]
    require(retained.top_binary.isin([0, 1]).all(), f"Invalid eligible TOP outcome: {dataset}")
    counts = retained.groupby("Character").agg(
        n_top_trials=("top_binary", "size"), n_top_events=("top_binary", "sum"))
    inventory = frame.groupby("Character").agg(n_behavior_contexts=("Word", "nunique"))
    result = inventory.join(counts).reset_index()
    result["top_rate"] = result.n_top_events / result.n_top_trials
    result["dataset"] = dataset
    return result


# ---- Descriptive association, without significance tests or fitted models ---
def correlations(x, y):
    require(len(x) >= 3 and x.nunique() > 1 and y.nunique() > 1,
            "Insufficient variation for correlation")
    # Pearson correlation of average ranks is Spearman rho, including ties.
    return float(x.corr(y)), float(x.rank().corr(y.rank()))


def compare_behavior(model, seed_values):
    paired_frames, summaries, seed_correlations = [], [], []
    for dataset, prefix in DATASETS.items():
        behavior = aggregate_behavior(dataset, prefix)
        paired = behavior.merge(model, on="Character", how="left", validate="one_to_one")
        paired["model_available"] = paired.mean_maximum_logit.notna()
        paired["included"] = paired.model_available & paired.top_rate.notna()
        used = paired.loc[paired.included]
        r, rho = correlations(used.mean_maximum_logit, used.top_rate)
        summaries.append({"dataset": dataset, "n_behavior_characters": len(paired),
                          "n_paired": len(used), "n_missing_model": int((~paired.model_available).sum()),
                          "n_no_eligible_trials": int(paired.top_rate.isna().sum()),
                          "n_top_trials": int(used.n_top_trials.sum()),
                          "pearson_r": r, "spearman_rho": rho,
                          "minimum_contexts": int(used.n_contexts.min()),
                          "median_contexts": float(used.n_contexts.median()),
                          "maximum_contexts": int(used.n_contexts.max()),
                          "minimum_top_trials": int(used.n_top_trials.min()),
                          "maximum_top_trials": int(used.n_top_trials.max())})
        for seed in SEEDS:
            seed_frame = seed_values.loc[seed_values.seed.eq(seed)]
            seed_pair = used[["Character", "top_rate"]].merge(seed_frame, on="Character", validate="one_to_one")
            seed_r, seed_rho = correlations(seed_pair.maximum_logit, seed_pair.top_rate)
            seed_correlations.append({"dataset": dataset, "seed": seed,
                                      "pearson_r": seed_r, "spearman_rho": seed_rho})
        paired_frames.append(paired)
    return pd.concat(paired_frames, ignore_index=True), pd.DataFrame(summaries), pd.DataFrame(seed_correlations)


# ---- Initial three-panel scatterplot ----------------------------------------
def plot_results(paired, summaries):
    plt.rcParams.update({"font.size": FONT_SIZE, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, len(DATASETS), figsize=FIGURE_SIZE, sharex=True, sharey=True)
    for ax, dataset, color in zip(axes, DATASETS, COLORS):
        data = paired.loc[paired.dataset.eq(dataset) & paired.included]
        stats = summaries.loc[summaries.dataset.eq(dataset)].iloc[0]
        ax.scatter(data.mean_maximum_logit, data.top_rate, s=POINT_SIZE,
                   alpha=POINT_ALPHA, color=color, edgecolors="none")
        ax.set_title(f"{dataset} (n = {len(data)})")
        ax.text(0.04, 0.96, f"Pearson r = {stats.pearson_r:.3f}\nSpearman rho = {stats.spearman_rho:.3f}",
                transform=ax.transAxes, va="top")
        ax.set_xlabel("Mean maximum output logit")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Human TOP rate")
    axes[0].set_ylim(-0.025, min(1.025, paired.top_rate.max() + 0.10))
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / PDF_NAME, bbox_inches="tight")
    plt.close(fig)


# ---- Execution and reproducible outputs ------------------------------------
def main():
    model, seed_values, inputs = extract_model()
    paired, summaries, seed_correlations = compare_behavior(model, seed_values)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.to_csv(OUTPUT_DIR / "character_maximum_logit.csv", index=False)
    seed_values.to_csv(OUTPUT_DIR / "character_maximum_logit_by_seed.csv", index=False)
    paired.to_csv(OUTPUT_DIR / "character_top_pairing_audit.csv", index=False)
    summaries.to_csv(OUTPUT_DIR / "descriptive_correlations.csv", index=False)
    seed_correlations.to_csv(OUTPUT_DIR / "descriptive_correlations_by_seed.csv", index=False)
    plot_results(paired, summaries)
    metadata = {"hidden_dim": HIDDEN_DIM, "epoch": EPOCH, "seeds": SEEDS,
                "aggregation": "Within seed: repeated positions within Character-Word, then equal-weight mean across ALL CLD words for each character; finally equal-weight mean across 10 seeds.",
                "top_denominator": "Only top_eligible canonical trials; pool events and denominators within each character separately for each dataset.",
                "candidate": "Maximum over all output characters, including incorrect predictions; not target logit.",
                "model_contexts": "All evaluated CLD contexts, not only experimental cue words; no frequency weighting.",
                "inference": "Descriptive associations only; datasets overlap and Wang Full includes model-selection data. Raw logit height is parameterization dependent.",
                "inputs": inputs, "n_model_characters": len(model),
                "versions": {"pandas": pd.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__}}
    (OUTPUT_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(summaries.to_string(index=False), flush=True)
    print(f"Saved {OUTPUT_DIR / PDF_NAME}", flush=True)


if __name__ == "__main__":
    main()
