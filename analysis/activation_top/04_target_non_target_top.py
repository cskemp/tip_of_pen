"""Plot target support and strongest non-target support against human TOP.

Run: python -X utf8 analysis/activation_top/04_target_non_target_top.py
Reads audited hidden22/epoch11 evaluations and canonical processed human trials.
Produces three PDF figures for each of two explicit aggregation units, plus CSV
pairing/coverage audits, seed summaries, descriptive correlations and metadata.
No training, inference or fitted behavioral models. Requires NumPy/pandas/Matplotlib.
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
AUDIT_DIR = ROOT / "analysis/activation_top/output/evaluation_audit_20261013"
OUTPUT_DIR = ROOT / "analysis/activation_top/output/target_non_target"
HIDDEN_DIM = 22
EPOCH = 11
SEEDS = [7, 42, 88, 123, 200, 314, 456, 555, 789, 999]
CHUNK_ROWS = 200_000
DATASETS = {"Huang": "huang", "Wang Small": "wang_small", "Wang Full": "wang_full"}
KEYS = ["Character", "Word"]
METRICS = ["target_logit", "max_non_target_logit", "target_margin", "correct_fraction"]
PLOT_METRICS = {"target_logit": "Mean target logit",
                "max_non_target_logit": "Mean strongest non-target logit",
                "target_margin": "Mean target minus strongest non-target logit"}
UNITS = {"character_word": "One point: experimental Character-Word; averaged over 10 seeds",
         "character_all_contexts": "One point: character; averaged over all CLD contexts and 10 seeds"}
EXPECTED_CONTEXT_COUNTS = {"Huang": 200, "Wang Small": 200, "Wang Full": 1592}
EXPECTED_CHARACTER_COUNTS = {"Huang": 200, "Wang Small": 200, "Wang Full": 1600}
FIGURE_SIZE = (12, 4.3)
COLORS = ["#3B6D99", "#A35736", "#4D8063"]
POINT_SIZE = 16
POINT_ALPHA = 0.55
FONT_SIZE = 10
RIGHT_ALIGNED_ANNOTATIONS = {"target_margin"}
VALIDATION_TOLERANCE = 1e-10

# ---- Input validation -------------------------------------------------------
def require(condition, message):
    if not condition:
        raise ValueError(message)


def eligible(values, description):
    text = values.astype("string").str.lower().str.strip()
    require((text.isin(["true", "false", "1", "0"]) | values.isna()).all(),
            f"Invalid TOP eligibility: {description}")
    return text.isin(["true", "1"]).fillna(False)


def require_completed_audit():
    path = AUDIT_DIR / "summary.json"
    require(path.is_file(), "Complete the full evaluation audit before new analyses.")
    summary = json.loads(path.read_text(encoding="utf-8"))
    require(summary["all_passed"] and summary["files"] == 150, "Evaluation audit did not pass completely.")
    return summary


# ---- Define target/competitor within each evaluated position -----------------
def extract_model():
    usecols = ["Epoch", "Context Word", "Target Char", "Top1 Char", "Target Logit", "Top1 Logit", "Top2 Logit"]
    context_frames, character_frames = [], []
    reference_counts = None
    for seed in SEEDS:
        path = EVALUATION_DIR / f"evaluation_CLD_twolayers_hidden{HIDDEN_DIM}_seed{seed}.csv"
        parts = [chunk.loc[chunk.Epoch.eq(EPOCH)] for chunk in pd.read_csv(path, usecols=usecols, chunksize=CHUNK_ROWS)]
        frame = pd.concat(parts, ignore_index=True).rename(columns={"Context Word": "Word", "Target Char": "Character"})
        require(not frame.empty and frame[KEYS].notna().all().all(), f"Missing data: seed {seed}")
        correct = frame.Character.eq(frame["Top1 Char"])
        frame["target_logit"] = frame["Target Logit"]
        # Candidate identity handles ties consistently with the actual top prediction.
        frame["max_non_target_logit"] = np.where(correct, frame["Top2 Logit"], frame["Top1 Logit"])
        frame["target_margin"] = frame.target_logit - frame.max_non_target_logit
        frame["correct_fraction"] = correct.astype(int)
        require(np.isfinite(frame[METRICS]).all().all(), f"Nonfinite metrics: seed {seed}")
        contexts = frame.groupby(KEYS, sort=True)[METRICS].mean()
        contexts["n_positions"] = frame.groupby(KEYS, sort=True).size()
        if reference_counts is None:
            reference_counts = contexts.n_positions.copy()
        else:
            require(reference_counts.equals(contexts.n_positions), f"Context coverage changed: seed {seed}")
        characters = contexts.groupby("Character")[METRICS].mean()
        characters["n_contexts"] = contexts.groupby("Character").size()
        characters["n_positions"] = contexts.groupby("Character").n_positions.sum()
        contexts["seed"], characters["seed"] = seed, seed
        context_frames.append(contexts.reset_index())
        character_frames.append(characters.reset_index())
        print(f"seed {seed}: {len(frame)} positions, {len(contexts)} contexts", flush=True)
    per_seed = {"character_word": pd.concat(context_frames, ignore_index=True),
                "character_all_contexts": pd.concat(character_frames, ignore_index=True)}
    summaries = {}
    for unit, seed_values in per_seed.items():
        keys = KEYS if unit == "character_word" else ["Character"]
        grouped = seed_values.groupby(keys)
        values = grouped[METRICS].mean()
        values = values.join(grouped[METRICS].std().add_suffix("_seed_sd"))
        values["n_seeds"] = grouped.seed.size()
        values["n_positions"] = grouped.n_positions.first()
        if unit == "character_all_contexts":
            values["n_contexts"] = grouped.n_contexts.first()
        require(values.n_seeds.eq(len(SEEDS)).all(), f"Missing seeds: {unit}")
        require(np.allclose(values.target_logit - values.max_non_target_logit, values.target_margin,
                            atol=VALIDATION_TOLERANCE, rtol=0), f"Margin averaging mismatch: {unit}")
        summaries[unit] = values.reset_index()
    return summaries, per_seed


# ---- Canonical human trials: matching keys and explicit TOP denominators -----
def read_behavior(dataset, prefix, keys):
    frame = pd.read_csv(ROOT / "data/processed" / f"{prefix}_trials.csv",
                        usecols=KEYS + ["top_eligible", "top_binary"])
    require(frame[KEYS].notna().all().all(), f"Missing behavior keys: {dataset}")
    retained = frame.loc[eligible(frame.top_eligible, dataset)]
    require(retained.top_binary.isin([0, 1]).all(), f"Invalid TOP outcomes: {dataset}")
    inventory = frame[keys].drop_duplicates().set_index(keys)
    counts = retained.groupby(keys).agg(n_top_trials=("top_binary", "size"), n_top_events=("top_binary", "sum"))
    paired = inventory.join(counts).reset_index()
    paired["top_rate"] = paired.n_top_events / paired.n_top_trials
    paired["dataset"] = dataset
    return paired


def association(x, y):
    require(x.nunique() > 1 and y.nunique() > 1, "Insufficient variation for correlation")
    return float(x.corr(y)), float(x.rank().corr(y.rank()))


def pair_and_describe(summaries, per_seed):
    pairs, correlations, seed_correlations, coverage = [], [], [], []
    for unit in UNITS:
        keys = KEYS if unit == "character_word" else ["Character"]
        for dataset, prefix in DATASETS.items():
            behavior = read_behavior(dataset, prefix, keys)
            paired = behavior.merge(summaries[unit], on=keys, how="left", validate="one_to_one")
            paired["unit"] = unit
            paired["included"] = paired.target_logit.notna() & paired.top_rate.notna()
            used = paired.loc[paired.included]
            expected = EXPECTED_CONTEXT_COUNTS if unit == "character_word" else EXPECTED_CHARACTER_COUNTS
            require(len(used) == expected[dataset], f"Unexpected pairing count: {unit}, {dataset}, {len(used)}")
            coverage.append({"unit": unit, "dataset": dataset, "n_behavior_items": len(paired),
                             "n_paired": len(used), "n_missing_model": int(paired.target_logit.isna().sum()),
                             "n_no_eligible_trials": int(paired.top_rate.isna().sum()),
                             "n_top_trials": int(used.n_top_trials.sum())})
            pairs.append(paired)
            for metric in PLOT_METRICS:
                r, rho = association(used[metric], used.top_rate)
                correlations.append({"unit": unit, "dataset": dataset, "metric": metric,
                                     "n_paired": len(used), "pearson_r": r, "spearman_rho": rho})
                for seed in SEEDS:
                    individual = per_seed[unit].loc[per_seed[unit].seed.eq(seed), keys + [metric]]
                    matched = used[keys + ["top_rate"]].merge(individual, on=keys, validate="one_to_one")
                    seed_r, seed_rho = association(matched[metric], matched.top_rate)
                    seed_correlations.append({"unit": unit, "dataset": dataset, "metric": metric,
                                              "seed": seed, "pearson_r": seed_r, "spearman_rho": seed_rho})
    return pd.concat(pairs, ignore_index=True), pd.DataFrame(correlations), pd.DataFrame(seed_correlations), pd.DataFrame(coverage)


# ---- Six explicitly labeled PDFs; no fitted trend lines ----------------------
def plot_results(paired, stats):
    plt.rcParams.update({"font.size": FONT_SIZE, "pdf.fonttype": 42})
    for unit, title in UNITS.items():
        for metric, label in PLOT_METRICS.items():
            fig, axes = plt.subplots(1, len(DATASETS), figsize=FIGURE_SIZE, sharex=True, sharey=True)
            for ax, dataset, color in zip(axes, DATASETS, COLORS):
                data = paired.loc[paired.unit.eq(unit) & paired.dataset.eq(dataset) & paired.included]
                result = stats.loc[stats.unit.eq(unit) & stats.dataset.eq(dataset) & stats.metric.eq(metric)].iloc[0]
                if metric == "target_margin":
                    ax.axvline(0, color="0.5", linestyle="--", linewidth=1, zorder=0)
                ax.scatter(data[metric], data.top_rate, s=POINT_SIZE, alpha=POINT_ALPHA, color=color, edgecolors="none")
                ax.set_title(f"{dataset} (n = {len(data)})")
                on_right = metric in RIGHT_ALIGNED_ANNOTATIONS
                ax.text(0.96 if on_right else 0.04, 0.96,
                        f"Pearson r = {result.pearson_r:.3f}\nSpearman rho = {result.spearman_rho:.3f}",
                        transform=ax.transAxes, va="top", ha="right" if on_right else "left")
                ax.set_xlabel(label)
                ax.set_ylim(-0.025, 1.025)
                ax.spines[["top", "right"]].set_visible(False)
            axes[0].set_ylabel("Human TOP rate")
            fig.suptitle(title, fontsize=FONT_SIZE)
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            fig.savefig(OUTPUT_DIR / f"{metric}_top_{unit}.pdf", bbox_inches="tight")
            plt.close(fig)


# ---- Run analysis only after the data audit has completed --------------------
def main(plot_only=False):
    if plot_only:
        plot_results(pd.read_csv(OUTPUT_DIR / "pairing_audit.csv"), pd.read_csv(OUTPUT_DIR / "descriptive_correlations.csv"))
        return
    audit = require_completed_audit()
    summaries, per_seed = extract_model()
    paired, stats, seed_stats, coverage = pair_and_describe(summaries, per_seed)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for unit in UNITS:
        summaries[unit].to_csv(OUTPUT_DIR / f"metrics_{unit}.csv", index=False)
        per_seed[unit].to_csv(OUTPUT_DIR / f"metrics_by_seed_{unit}.csv", index=False)
    for name, frame in {"pairing_audit": paired, "descriptive_correlations": stats,
                        "descriptive_correlations_by_seed": seed_stats, "coverage": coverage}.items():
        frame.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
    plot_results(paired, stats)
    metadata = {"date": "2026-10-13", "hidden_dim": HIDDEN_DIM, "epoch": EPOCH, "seeds": SEEDS,
                "units": UNITS, "metrics": PLOT_METRICS, "audit": audit,
                "averaging": "Derive within input row; average repeated Character-Word positions, then equally over seeds. Character means also average equally over all CLD words.",
                "eligibility": "Only canonical top_eligible trials; TOP events and denominators are pooled at each displayed unit.",
                "limitations": "No significance tests or fitted behavioral models; overlapping datasets; raw logits shift-dependent; margin does not identify target weakness vs competitor strengthening.",
                "versions": {"pandas": pd.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__}}
    (OUTPUT_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(coverage.to_string(index=False), flush=True)
    print(stats.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Regenerate saved figures without extracting again.")
    main(plot_only=parser.parse_args().plot_only)
