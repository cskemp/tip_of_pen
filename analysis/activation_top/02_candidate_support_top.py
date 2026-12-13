"""Describe second-candidate support, leading gap and probability shape vs TOP.

Run: python -X utf8 analysis/activation_top/02_candidate_support_top.py
Reads existing hidden22/epoch11 model evaluations and canonical human trials.
Writes CSV audits, descriptive associations and PDF figures in output/candidate_support.
Requires NumPy, pandas and Matplotlib; reports missing packages without installing.
No training, inference, fitted behavioral models or manuscript changes.
"""

import argparse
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
OUTPUT_DIR = ROOT / "analysis/activation_top/output/candidate_support"
HIDDEN_DIM = 22
EPOCH = 11
SEEDS = [7, 42, 88, 123, 200, 314, 456, 555, 789, 999]
CHUNK_ROWS = 200_000
VOCABULARY_SIZE = 4677
ROUNDING_TOLERANCE = 0.0002
REFERENCE_TOLERANCE = 1e-10
DATASETS = {"Huang": "huang", "Wang Small": "wang_small", "Wang Full": "wang_full"}
KEYS = ["Character", "Word"]
MODEL_COLUMNS = {"Target Char": "Character", "Context Word": "Word",
                 "Top1 Logit": "top_one_logit", "Top2 Logit": "top_two_logit",
                 "Logit Gap": "gap", "Entropy": "entropy",
                 "Top1 Prob": "top_one_probability", "Top2 Prob": "top_two_probability"}
METRICS = ["top_one_logit", "top_two_logit", "gap", "entropy",
           "top_one_probability", "top_two_probability", "top_two_mass", "tail_mass",
           "correct_fraction"]
PLOT_GROUPS = {
    "second_logit_top_by_character": [("top_two_logit", "Mean second-largest output logit")],
    "leading_gap_top_by_character": [("gap", "Mean top-one minus top-two logit")],
    "probability_shape_top_by_character": [("entropy", "Mean entropy (nats)"),
                                          ("top_two_mass", "Mean probability mass in top two candidates")],
}
COLORS = ["#3B6D99", "#A35736", "#4D8063"]
FIGURE_WIDTH = 12
ROW_HEIGHT = 4.1
FONT_SIZE = 10
POINT_SIZE = 16
POINT_ALPHA = 0.55
RIGHT_ALIGNED_ANNOTATIONS = {"gap"}
PREVIOUS_CHARACTER_OUTPUT = ROOT / "analysis/activation_top/output/character_maximum_logit.csv"

# ---- Validation and eligibility --------------------------------------------
def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_boolean(values, description, allow_missing=False):
    text = values.astype("string").str.lower().str.strip()
    valid = text.isin(["true", "false", "1", "0"])
    if allow_missing:
        valid = valid | values.isna()
    require(valid.all(), f"Invalid boolean: {description}")
    return text.isin(["true", "1"]).fillna(False)


# ---- Derive metrics within the same model context/position before averaging --
def read_seed(seed):
    path = EVALUATION_DIR / f"evaluation_CLD_twolayers_hidden{HIDDEN_DIM}_seed{seed}.csv"
    usecols = ["Epoch", "Is Correct", "Top1 Char"] + list(MODEL_COLUMNS)
    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=CHUNK_ROWS):
        selected = chunk.loc[chunk.Epoch.eq(EPOCH)]
        if not selected.empty:
            parts.append(selected)
    require(bool(parts), f"No selected-epoch rows: {path}")
    frame = pd.concat(parts, ignore_index=True).rename(columns=MODEL_COLUMNS)
    require(frame[KEYS].notna().all().all(), f"Missing context keys: seed {seed}")
    numeric = list(MODEL_COLUMNS.values())[2:]
    require(np.isfinite(frame[numeric]).all().all(), f"Nonfinite metrics: seed {seed}")
    require(frame.top_one_logit.ge(frame.top_two_logit).all(), "Top logit ordering error")
    require(np.allclose(frame.gap, frame.top_one_logit - frame.top_two_logit,
                        atol=ROUNDING_TOLERANCE, rtol=0), "Stored gap mismatch")
    require(frame.entropy.between(0, np.log(VOCABULARY_SIZE) + ROUNDING_TOLERANCE).all(),
            "Entropy outside permitted range")
    for metric in ["top_one_probability", "top_two_probability"]:
        require(frame[metric].between(0, 1).all(), f"Invalid {metric}")
    require(frame.top_one_probability.ge(frame.top_two_probability).all(), "Top probability ordering error")
    # Two probabilities and their gap refer to the same evaluated input row.
    mass = frame.top_one_probability + frame.top_two_probability
    require(mass.le(1 + ROUNDING_TOLERANCE).all(), "Top-two mass exceeds rounding allowance")
    frame["top_two_mass"] = mass.clip(0, 1)
    frame["tail_mass"] = 1 - frame.top_two_mass
    correct = parse_boolean(frame["Is Correct"], f"seed {seed} correctness")
    require(correct.eq(frame["Top1 Char"].eq(frame.Character)).all(), "Correctness/candidate identity mismatch")
    frame["correct_fraction"] = correct.astype(int)
    contexts = frame.groupby(KEYS, sort=True)[METRICS].mean()
    contexts["n_positions"] = frame.groupby(KEYS, sort=True).size()
    characters = contexts.groupby("Character")[METRICS].mean()
    characters["n_contexts"] = contexts.groupby("Character").size()
    characters["n_positions"] = contexts.groupby("Character").n_positions.sum()
    characters["seed"] = seed
    print(f"seed {seed}: validated {len(frame)} positions, {len(contexts)} contexts", flush=True)
    return characters.reset_index(), contexts


def extract_model():
    seed_frames = []
    context_sum, reference_counts = None, None
    for seed in SEEDS:
        characters, contexts = read_seed(seed)
        if reference_counts is None:
            reference_counts = contexts.n_positions.copy()
            context_sum = contexts[METRICS].copy()
        else:
            require(reference_counts.equals(contexts.n_positions), f"Context coverage mismatch: seed {seed}")
            context_sum += contexts[METRICS]
        seed_frames.append(characters)
    seed_values = pd.concat(seed_frames, ignore_index=True)
    grouped = seed_values.groupby("Character")
    model = grouped[METRICS].mean()
    model = model.join(grouped[METRICS].std().add_suffix("_seed_sd"))
    model["n_contexts"] = grouped.n_contexts.first()
    model["n_positions"] = grouped.n_positions.first()
    model["n_seeds"] = grouped.seed.size()
    require(model.n_seeds.eq(len(SEEDS)).all(), "Incomplete seed coverage")
    context_means = context_sum / len(SEEDS)
    context_means["n_positions"] = reference_counts
    context_means["n_seeds"] = len(SEEDS)
    # The context means preserve each Character-Word; character plots collapse Word.
    require(np.allclose(context_means.groupby("Character")[METRICS].mean(), model[METRICS],
                        atol=REFERENCE_TOLERANCE, rtol=0), "Aggregation order mismatch")
    previous = pd.read_csv(PREVIOUS_CHARACTER_OUTPUT).set_index("Character").sort_index()
    require(model.index.equals(previous.index), "Initial character inventory changed")
    require(np.allclose(model.top_one_logit, previous.mean_maximum_logit,
                        atol=REFERENCE_TOLERANCE, rtol=0), "Initial maximum-logit means changed")
    return model.reset_index(), seed_values, context_means.reset_index()


# ---- Canonical behavior: retain character and Character-Word denominators ---
def read_behavior(dataset, prefix):
    path = ROOT / "data/processed" / f"{prefix}_trials.csv"
    frame = pd.read_csv(path, usecols=KEYS + ["top_binary", "top_eligible"])
    require(frame[KEYS].notna().all().all(), f"Missing behavior keys: {dataset}")
    retained = frame.loc[parse_boolean(frame.top_eligible, dataset, allow_missing=True)]
    require(retained.top_binary.isin([0, 1]).all(), f"Invalid eligible TOP outcome: {dataset}")
    tables = []
    for keys in [["Character"], KEYS]:
        inventory = frame[keys].drop_duplicates().set_index(keys)
        counts = retained.groupby(keys).agg(n_top_trials=("top_binary", "size"),
                                           n_top_events=("top_binary", "sum"))
        result = inventory.join(counts).reset_index()
        result["top_rate"] = result.n_top_events / result.n_top_trials
        result["dataset"] = dataset
        tables.append(result)
    return tables


# ---- Descriptive correlations; no fitted line, p values or mechanism labels --
def association(x, y):
    require(x.nunique() > 1 and y.nunique() > 1, "Insufficient variation for correlation")
    return float(x.corr(y)), float(x.rank().corr(y.rank()))


def pair_behavior(model, seed_values, contexts):
    paired_frames, context_frames, statistics, seed_statistics = [], [], [], []
    for dataset, prefix in DATASETS.items():
        characters, behavior_contexts = read_behavior(dataset, prefix)
        paired = characters.merge(model, on="Character", how="left", validate="one_to_one")
        paired["included"] = paired.top_rate.notna() & paired.top_one_logit.notna()
        context_pair = behavior_contexts.merge(contexts, on=KEYS, how="left", validate="one_to_one")
        context_pair["included"] = context_pair.top_rate.notna() & context_pair.top_one_logit.notna()
        paired_frames.append(paired)
        context_frames.append(context_pair)
        used = paired.loc[paired.included]
        for metric in METRICS:
            r, rho = association(used[metric], used.top_rate)
            statistics.append({"dataset": dataset, "metric": metric, "n_paired": len(used),
                               "pearson_r": r, "spearman_rho": rho})
            for seed in SEEDS:
                individual = seed_values.loc[seed_values.seed.eq(seed), ["Character", metric]]
                individual = individual.merge(used[["Character", "top_rate"]], on="Character", validate="one_to_one")
                seed_r, seed_rho = association(individual[metric], individual.top_rate)
                seed_statistics.append({"dataset": dataset, "metric": metric, "seed": seed,
                                        "pearson_r": seed_r, "spearman_rho": seed_rho})
    return (pd.concat(paired_frames, ignore_index=True), pd.concat(context_frames, ignore_index=True),
            pd.DataFrame(statistics), pd.DataFrame(seed_statistics))


# ---- Three observation groups, each preserving the initial plot's unit ------
def plot_groups(paired, stats):
    plt.rcParams.update({"font.size": FONT_SIZE, "pdf.fonttype": 42})
    for name, rows in PLOT_GROUPS.items():
        fig, axes = plt.subplots(len(rows), len(DATASETS), squeeze=False,
                                 figsize=(FIGURE_WIDTH, ROW_HEIGHT * len(rows)), sharey=True)
        for row, (metric, label) in enumerate(rows):
            full = paired.loc[paired.included, metric]
            lower, upper = full.min(), full.max()
            padding = max((upper - lower) * 0.05, 0.01)
            for column, (dataset, color) in enumerate(zip(DATASETS, COLORS)):
                ax = axes[row, column]
                data = paired.loc[paired.dataset.eq(dataset) & paired.included]
                result = stats.loc[stats.dataset.eq(dataset) & stats.metric.eq(metric)].iloc[0]
                ax.scatter(data[metric], data.top_rate, s=POINT_SIZE, alpha=POINT_ALPHA,
                           color=color, edgecolors="none")
                ax.set_title(f"{dataset} (n = {len(data)})")
                on_right = metric in RIGHT_ALIGNED_ANNOTATIONS
                ax.text(0.96 if on_right else 0.04, 0.96,
                        f"Pearson r = {result.pearson_r:.3f}\nSpearman rho = {result.spearman_rho:.3f}",
                        transform=ax.transAxes, va="top", ha="right" if on_right else "left")
                ax.set_xlabel(label)
                ax.set_xlim(lower - padding, upper + padding)
                ax.set_ylim(-0.025, 1.025)
                ax.spines[["top", "right"]].set_visible(False)
                if column == 0:
                    ax.set_ylabel("Human TOP rate")
        fig.suptitle("Each point: one character, averaged across all CLD contexts and 10 seeds", fontsize=FONT_SIZE)
        fig.tight_layout(rect=(0, 0, 1, 0.95 if len(rows) == 1 else 0.97))
        fig.savefig(OUTPUT_DIR / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)


# ---- Run and save audit records --------------------------------------------
def main(plot_only=False):
    if plot_only:
        paired = pd.read_csv(OUTPUT_DIR / "character_top_pairing.csv")
        stats = pd.read_csv(OUTPUT_DIR / "descriptive_correlations.csv")
        plot_groups(paired, stats)
        print(f"Regenerated plots in {OUTPUT_DIR}", flush=True)
        return
    model, seed_values, contexts = extract_model()
    paired, context_pair, stats, seed_stats = pair_behavior(model, seed_values, contexts)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in {"character_metrics": model, "character_metrics_by_seed": seed_values,
                        "context_metrics": contexts, "character_top_pairing": paired,
                        "experimental_context_pairing_audit": context_pair,
                        "descriptive_correlations": stats,
                        "descriptive_correlations_by_seed": seed_stats}.items():
        frame.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
    plot_groups(paired, stats)
    metadata = {"hidden_dim": HIDDEN_DIM, "epoch": EPOCH, "seeds": SEEDS,
                "metrics": METRICS, "rounding_tolerance": ROUNDING_TOLERANCE,
                "aggregation": "Derive gap/mass within each input row; average repeated positions within Character-Word, equally across all context words, then equally across seeds.",
                "plot_unit": "Character averaged across all CLD contexts, not Character-Word",
                "context_audit": "Context-level outputs and experimental context pairing retained separately; no new context-level plot or correlation here.",
                "probability_rounding": "Stored probabilities have four decimal places; clip top-two mass to [0,1] only within allowed rounding tolerance.",
                "eligibility": "Canonical top_eligible trials only; preserve missing context outputs rather than impute.",
                "limitations": "Overlapping datasets; raw logits shift-dependent; averaging hides context/seed heterogeneity; no human mechanism identified.",
                "n_characters": len(model), "n_contexts": len(contexts)}
    (OUTPUT_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(stats.loc[stats.metric.isin(["top_two_logit", "gap", "entropy", "top_two_mass"])].to_string(index=False), flush=True)
    print(f"Saved {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figures from saved outputs without rereading model evaluations.")
    main(plot_only=parser.parse_args().plot_only)
