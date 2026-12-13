"""Plot relative target support and human TOP for Wang Full experimental contexts.

Run from the repository root:
    python -X utf8 analysis/logit_measures/plot_logit_measures.py
Reads the canonical Wang Full trials and the prepared Character-Word measures.
Writes three TOP scatterplots, a three-group dot distribution PDF and a matching CSV.
Adds seed-standardized target logits from the position CSV; preserves the two
prepared relative measures. No inference, cross-context averaging or regression.
Requires NumPy, pandas and Matplotlib; missing dependencies are not installed.
"""

import argparse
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
MODEL_CSV = ROOT / "data/logit_measures/character_word_measures.csv"
POSITION_CSV = ROOT / "data/logit_measures/position_metrics_by_seed.csv"
HUMAN_CSV = ROOT / "data/processed/wang_full_trials.csv"
OUTPUT_DIR = ROOT / "analysis/logit_measures/output"
KEYS = ["Character", "Word"]
SOURCE_MEASURES = ["deficit_measure", "blocking_measure"]
MEASURES = [*SOURCE_MEASURES, "target_logit_measure"]
SEEDS = (7, 42, 88, 123, 200, 314, 456, 555, 789, 999)
STANDARD_DEVIATION_DDOF = 1
NORMALIZATION_TOLERANCE = 1e-10
EXPECTED_CONTEXTS = 105_617
EXPECTED_CHARACTERS = 4_677
EXPECTED_WANG_ITEMS = 1_600
EXPECTED_MATCHED = 1_592
EXPECTED_SEEDS = 10
EXPECTED_POSITIONS = 106_844
CSV_ENCODING = "utf-8-sig"
CSV_FLOAT_FORMAT = "%.17g"
FIGURE_SIZE = (6.2, 4.8)
DISTRIBUTION_FIGURE_SIZE = (11.2, 5.6)
DISTRIBUTION_PANEL_WIDTHS = (3.2, 1.2)
DISTRIBUTION_LAYOUT_RECT = (0, 0.10, 1, 0.90)
DISTRIBUTION_CENTRAL_LIMITS = (-3, 4)
DISTRIBUTION_OVERVIEW_MARGIN = 0.05
DISTRIBUTION_RED_COLOR = "#AC3333"
FONT_SIZE = 10
TITLE_SIZE = 11
EXPERIMENT_COLOR = "#B94343"
BACKGROUND_COLOR = "#B8B8B8"
TOP_POINT_SIZE = 9
TOP_POINT_ALPHA = 0.38
DISTRIBUTION_POINT_SIZE = 3
DISTRIBUTION_POINT_ALPHA = 0.62
DISTRIBUTION_BIN_WIDTH = 0.05
DISTRIBUTION_SMOOTHING_KERNEL = (0.25, 0.5, 0.25)
DISTRIBUTION_HALF_WIDTH = 0.34
DISTRIBUTION_MIN_WIDTH = 0.006
DISTRIBUTION_RANDOM_SEED = 42
DISTRIBUTION_X_PADDING = 0.55
DISTRIBUTION_FORMULA_LABELS = [
    r"$\ell_t-\mathrm{mean}_{c\ne t}(\ell_c)$",
    r"$\ell_t-\max_{c\ne t}(\ell_c)$",
    r"$\ell_t$",
]
DISTRIBUTION_X_LABEL = "Raw-logit formula (t: target; c: candidate)"
DISTRIBUTION_Y_LABEL = "Mean within-seed z-score"
DISTRIBUTION_FILENAME = "deficit_blocking.pdf"
BACKGROUND_POINT_SIZE = 2
BACKGROUND_POINT_ALPHA = 0.22
OVERVIEW_POINT_SIZE = 1.2
OVERVIEW_RED_POINT_SIZE = 2
OVERVIEW_POINT_ALPHA = 0.50
OVERVIEW_TICK_SIZE = 8
OVERVIEW_BAND_COLOR = "#DCE6EF"
OVERVIEW_BAND_ALPHA = 0.70
LEGEND_FONT_SIZE = 8
LEGEND_POINT_SIZE = 20
PDF_DPI = 300
TOP_LIMITS = (0, 1)
AXIS_MARGIN = 0.04
STATISTICS_LOCATION = (0.97, 0.97)
STATISTICS_OVERRIDES = {"target_logit_measure": ((0.03, 0.97), "left")}
STATISTICS_BOX = {"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 4}
AXIS_LABELS = {
    "deficit_measure": "Target logit - mean(non-target logits)\n"
                       "(z-scored within seed, then averaged over 10 seeds)",
    "blocking_measure": "Target logit - max(non-target logits)\n"
                        "(z-scored within seed, then averaged over 10 seeds)",
    "target_logit_measure": "Target logit (z-scored within seed)",
}
PLOT_SPECS = (
    ("deficit_measure", "top_rate", "deficit_top.pdf"),
    ("blocking_measure", "top_rate", "blocking_top.pdf"),
    ("target_logit_measure", "top_rate", "target_logit_top.pdf"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


# ---- Canonical input checks; retain the prepared measure scale ---------------
def read_model_measures():
    frame = pd.read_csv(MODEL_CSV, encoding=CSV_ENCODING, float_precision="round_trip",
                        keep_default_na=False, dtype={key: str for key in KEYS})
    needed = [*KEYS, *SOURCE_MEASURES, "n_positions", "n_seeds"]
    require(set(needed).issubset(frame.columns), "Model CSV is missing required columns.")
    require(frame[KEYS].ne("").all().all() and not frame.duplicated(KEYS).any(),
            "Missing or duplicate model Character-Word keys.")
    require(len(frame) == EXPECTED_CONTEXTS and frame.Character.nunique() == EXPECTED_CHARACTERS,
            "Unexpected model context/character inventory.")
    require(np.isfinite(frame[SOURCE_MEASURES].to_numpy(dtype=float)).all(), "Nonfinite model measures.")
    require(frame.n_seeds.eq(EXPECTED_SEEDS).all(), "Every context must contain ten seeds.")
    require(np.isfinite(frame.n_positions).all() and frame.n_positions.ge(1).all() and
            frame.n_positions.mod(1).eq(0).all() and frame.n_positions.sum() == EXPECTED_POSITIONS,
            "Invalid original-position counts.")
    return frame[needed].copy()


# ---- Target-only comparison: normalize positions before any aggregation ------
def add_standardized_target_logits(model):
    columns = ["seed", *KEYS, "Position", "target_logit"]
    frame = pd.read_csv(POSITION_CSV, usecols=columns, encoding=CSV_ENCODING,
                        float_precision="round_trip", keep_default_na=False,
                        dtype={"seed": "int64", "Character": str, "Word": str,
                               "Position": "int64", "target_logit": "float64"})
    require(len(frame) == EXPECTED_POSITIONS * len(SEEDS) and
            set(frame.seed.unique()) == set(SEEDS), "Target position/seed inventory differs.")
    require(not frame.duplicated(["seed", "Word", "Position"]).any() and
            frame.Position.ge(0).all() and frame[KEYS].ne("").all().all(), "Invalid target position identities.")
    require(np.isfinite(frame.target_logit).all(), "Nonfinite raw target logits.")
    reference = None
    per_seed = []
    for seed in SEEDS:
        part = frame.loc[frame.seed.eq(seed)].copy()
        identities = part[[*KEYS, "Position"]].reset_index(drop=True)
        require(len(part) == EXPECTED_POSITIONS, f"Target row count differs: seed {seed}.")
        if reference is None:
            reference = identities
        else:
            pd.testing.assert_frame_equal(identities, reference, check_exact=True)
        mean = part.target_logit.mean()
        sd = part.target_logit.std(ddof=STANDARD_DEVIATION_DDOF)
        require(np.isfinite(sd) and sd > 0, f"Zero/invalid target-logit SD: seed {seed}.")
        part["target_logit_measure"] = (part.target_logit - mean) / sd
        require(abs(part.target_logit_measure.mean()) < NORMALIZATION_TOLERANCE and
                abs(part.target_logit_measure.std(ddof=STANDARD_DEVIATION_DDOF) - 1) < NORMALIZATION_TOLERANCE,
                f"Target-logit z-score validation failed: seed {seed}.")
        print(f"Target logit seed {seed}: n={len(part)}, mean={mean:.12g}, "
              f"sd={sd:.12g}, ddof={STANDARD_DEVIATION_DDOF}")
        # Match the relative measures' order: repeat positions first, then seeds.
        grouped = part.groupby(KEYS, sort=True).agg(
            target_logit_measure=("target_logit_measure", "mean"), n_positions=("Position", "size"),
        ).reset_index()
        require(len(grouped) == EXPECTED_CONTEXTS, "Target Character-Word inventory differs.")
        grouped["seed"] = seed
        per_seed.append(grouped)
    contexts = pd.concat(per_seed, ignore_index=True).groupby(KEYS, sort=True)
    require(contexts.n_positions.nunique().eq(1).all(), "Target position counts differ across seeds.")
    target = contexts.agg(target_logit_measure=("target_logit_measure", "mean"),
                          n_positions=("n_positions", "first"), n_seeds=("seed", "nunique")).reset_index()
    pd.testing.assert_frame_equal(target.set_index(KEYS)[["n_positions", "n_seeds"]].sort_index(),
                                  model.set_index(KEYS)[["n_positions", "n_seeds"]].sort_index(), check_exact=True)
    extended = model.merge(target[[*KEYS, "target_logit_measure"]], on=KEYS,
                            how="left", validate="one_to_one")
    require(np.isfinite(extended.target_logit_measure).all(), "Missing standardized target values.")
    return extended


def read_human_top():
    frame = pd.read_csv(HUMAN_CSV, usecols=[*KEYS, "top_eligible", "top_binary"],
                        encoding=CSV_ENCODING, dtype={key: str for key in KEYS})
    require(frame[KEYS].notna().all().all() and frame[KEYS].ne("").all().all(),
            "Human trials contain missing Character-Word identities.")
    eligibility = frame.top_eligible.astype("string").str.lower().str.strip()
    require(eligibility.isin(["true", "false", "1", "0"]).all(), "Invalid TOP eligibility values.")
    eligible = frame.loc[eligibility.isin(["true", "1"])]
    require(eligible.top_binary.isin([0, 1]).all(), "Eligible TOP trials must have binary outcomes.")
    inventory = frame[KEYS].drop_duplicates()
    require(len(inventory) == EXPECTED_WANG_ITEMS, "Unexpected Wang Full item count.")
    counts = eligible.groupby(KEYS, sort=True).agg(
        n_top_trials=("top_binary", "size"), n_top_events=("top_binary", "sum"),
    ).reset_index()
    human = inventory.merge(counts, on=KEYS, how="left", validate="one_to_one")
    require(human.n_top_trials.notna().all() and human.n_top_trials.gt(0).all(),
            "An experimental item has no eligible TOP trials.")
    human[["n_top_trials", "n_top_events"]] = human[["n_top_trials", "n_top_events"]].astype("int64")
    human["top_rate"] = human.n_top_events / human.n_top_trials
    require(human.top_rate.between(0, 1).all(), "TOP rate outside [0, 1].")
    require(human.n_top_trials.sum() == len(eligible) and
            human.n_top_events.sum() == eligible.top_binary.sum(), "TOP count totals differ.")
    return human


# ---- Exact context matching defines the common red-point population ----------
def key_set(frame):
    return set(frame[KEYS].itertuples(index=False, name=None))


def match_experimental_contexts(model, human):
    paired = human.merge(model, on=KEYS, how="left", validate="one_to_one", indicator=True)
    paired["match_status"] = np.where(paired._merge.eq("both"), "matched", "missing_model_context")
    paired["included"] = paired._merge.eq("both")
    paired = paired.drop(columns="_merge")
    selected = paired.loc[paired.included].copy()
    require(len(selected) == EXPECTED_MATCHED, "Unexpected number of matched experimental contexts.")
    require(np.isfinite(selected[["top_rate", *MEASURES]].to_numpy()).all(), "Nonfinite paired values.")

    # Both keys are essential: another word containing the same target stays gray.
    matched_index = pd.MultiIndex.from_frame(selected[KEYS])
    red_mask = pd.MultiIndex.from_frame(model[KEYS]).isin(matched_index)
    red = model.loc[red_mask].copy()
    gray = model.loc[~red_mask].copy()
    require(len(red) == EXPECTED_MATCHED and key_set(red) == key_set(selected),
            "The distribution plot must highlight exactly the same experimental contexts as the TOP plots.")
    require(len(red) + len(gray) == EXPECTED_CONTEXTS and not (key_set(red) & key_set(gray)),
            "Red/background populations do not partition the model inventory.")
    pd.testing.assert_frame_equal(red.set_index(KEYS)[MEASURES].sort_index(),
                                  selected.set_index(KEYS)[MEASURES].sort_index(), check_exact=True)
    return paired, selected, red, gray


# ---- Descriptive correlations only: no independent-sample inference ---------
def correlations(frame, x, y):
    require(frame[x].nunique() > 1 and frame[y].nunique() > 1, "Insufficient variation for correlation.")
    pearson = float(frame[x].corr(frame[y]))
    spearman = float(frame[x].rank(method="average").corr(frame[y].rank(method="average")))
    require(np.isfinite([pearson, spearman]).all(), "Nonfinite correlation.")
    return pearson, spearman


def statistics_text(frame, x, y):
    pearson, spearman = correlations(frame, x, y)
    print(f"Wang Full n={len(frame)}; {x} vs {y}: Pearson r={pearson:.9f}; Spearman rho={spearman:.9f}")
    return f"Wang Full (n = {len(frame):,})\nPearson r = {pearson:.3f}\nSpearman rho = {spearman:.3f}"


# ---- Density-shaped horizontal spread; original y values are never moved -----
def distribution_bin_edges(values):
    first = int(np.floor(np.min(values) / DISTRIBUTION_BIN_WIDTH))
    last = int(np.floor(np.max(values) / DISTRIBUTION_BIN_WIDTH))
    return np.arange(first, last + 2) * DISTRIBUTION_BIN_WIDTH


def distribution_offsets(values, generator, edges=None):
    if edges is None:
        edges = distribution_bin_edges(values)
    counts, edges = np.histogram(values, bins=edges)
    require(counts.sum() == len(values), "Histogram edges must cover every measure value.")
    # Histogram-based widths shape the point cloud without an expensive swarm
    # layout for 105,617 observations. Widths are display positions, not scores.
    smoothed = np.convolve(counts.astype(float), DISTRIBUTION_SMOOTHING_KERNEL, mode="same")
    bin_index = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(counts) - 1)
    widths = np.maximum(DISTRIBUTION_MIN_WIDTH,
                        DISTRIBUTION_HALF_WIDTH * smoothed[bin_index] / smoothed.max())
    return generator.uniform(-1, 1, len(values)) * widths


def plot_measure_distributions(red, gray):
    contexts = pd.concat([gray, red], ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    mask = pd.MultiIndex.from_frame(contexts[KEYS]).isin(pd.MultiIndex.from_frame(red[KEYS]))
    require(mask.sum() == EXPECTED_MATCHED and key_set(contexts.loc[mask]) == key_set(red),
            "Distribution foreground keys differ from experimental keys.")
    generator = np.random.default_rng(DISTRIBUTION_RANDOM_SEED)
    all_values = contexts[MEASURES].to_numpy()
    edges = distribution_bin_edges(all_values)
    fig, (ax, overview) = plt.subplots(
        1, 2, figsize=DISTRIBUTION_FIGURE_SIZE, layout="constrained",
        gridspec_kw={"width_ratios": DISTRIBUTION_PANEL_WIDTHS},
    )
    fig.get_layout_engine().set(rect=DISTRIBUTION_LAYOUT_RECT)
    lower, upper = DISTRIBUTION_CENTRAL_LIMITS
    overview.axhspan(lower, upper, color=OVERVIEW_BAND_COLOR,
                    alpha=OVERVIEW_BAND_ALPHA, zorder=0)
    for center, measure in enumerate(MEASURES):
        values = contexts[measure].to_numpy()
        horizontal = center + distribution_offsets(values, generator, edges)
        # Every observation is drawn on both axes. Limits zoom the main panel;
        # the full-range overview retains all tails using the SAME x/y values.
        for panel in (ax, overview):
            main_panel = panel is ax
            background = panel.scatter(
                horizontal[~mask], values[~mask],
                s=BACKGROUND_POINT_SIZE if main_panel else OVERVIEW_POINT_SIZE,
                alpha=BACKGROUND_POINT_ALPHA if main_panel else OVERVIEW_POINT_ALPHA,
                color=BACKGROUND_COLOR, edgecolors="none", rasterized=True, zorder=1,
                label="Other Character-Word contexts" if center == 0 else None,
            )
            foreground = panel.scatter(
                horizontal[mask], values[mask],
                s=DISTRIBUTION_POINT_SIZE if main_panel else OVERVIEW_RED_POINT_SIZE,
                alpha=DISTRIBUTION_POINT_ALPHA, color=DISTRIBUTION_RED_COLOR,
                edgecolors="none", rasterized=True, zorder=2,
                label="Wang Full experimental items" if center == 0 else None,
            )
            require(len(background.get_offsets()) == EXPECTED_CONTEXTS - EXPECTED_MATCHED and
                    len(foreground.get_offsets()) == EXPECTED_MATCHED,
                    "Distribution point counts differ.")
            require(np.array_equal(foreground.get_offsets()[:, 1], values[mask]) and
                    np.array_equal(background.get_offsets()[:, 1], values[~mask]),
                    "Distribution y values must remain identical to the input measures.")
        visible = (values >= lower) & (values <= upper)
        require(visible[mask].all(), f"Central limits exclude a Wang experimental item: {measure}.")
        print(f"Central panel {measure}: {visible.sum()}/{len(values)} contexts; "
              f"all {mask.sum()} Wang items retained; {(~visible).sum()} tails in overview.")
    for panel in (ax, overview):
        panel.set_xticks(range(len(MEASURES)), DISTRIBUTION_FORMULA_LABELS)
        panel.set_xlim(-DISTRIBUTION_X_PADDING, len(MEASURES) - 1 + DISTRIBUTION_X_PADDING)
        panel.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(*DISTRIBUTION_CENTRAL_LIMITS)
    ax.set_xlabel(DISTRIBUTION_X_LABEL)
    ax.set_ylabel(DISTRIBUTION_Y_LABEL)
    ax.set_title(f"Central range: {lower} to {upper}")
    span = np.ptp(all_values)
    overview.set_ylim(all_values.min() - DISTRIBUTION_OVERVIEW_MARGIN * span,
                      all_values.max() + DISTRIBUTION_OVERVIEW_MARGIN * span)
    overview.set_title("Full range\n(shading: central range)", fontsize=LEGEND_FONT_SIZE)
    overview.tick_params(labelsize=OVERVIEW_TICK_SIZE)
    fig.suptitle(f"Character-Word distributions (n = {EXPECTED_CONTEXTS:,} per column)", fontsize=TITLE_SIZE)
    handles, labels = ax.get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="lower center", ncol=2,
                        frameon=False, fontsize=LEGEND_FONT_SIZE)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
        handle.set_sizes([LEGEND_POINT_SIZE])
    fig.savefig(OUTPUT_DIR / DISTRIBUTION_FILENAME, dpi=PDF_DPI)
    plt.close(fig)


# ---- Three TOP scatterplots and the common-axis distribution ----------------
def plot_top_scatter(selected, x, y, filename):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FONT_SIZE,
                         "axes.titlesize": TITLE_SIZE, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout="constrained")
    foreground = ax.scatter(selected[x], selected[y], s=TOP_POINT_SIZE, alpha=TOP_POINT_ALPHA,
                            color=EXPERIMENT_COLOR, edgecolors="none", rasterized=True)
    require(len(foreground.get_offsets()) == EXPECTED_MATCHED, "TOP scatter count differs.")
    ax.set_ylim(*TOP_LIMITS)
    location, alignment = STATISTICS_OVERRIDES.get(x, (STATISTICS_LOCATION, "right"))
    ax.text(*location, statistics_text(selected, x, y), transform=ax.transAxes,
            va="top", ha=alignment, bbox=STATISTICS_BOX, zorder=3)
    ax.set_xlabel(AXIS_LABELS[x])
    ax.set_ylabel("Human TOP rate")
    ax.margins(x=AXIS_MARGIN)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUTPUT_DIR / filename, dpi=PDF_DPI)
    plt.close(fig)


def plot_figures(selected, red, gray):
    for x, y, filename in PLOT_SPECS:
        plot_top_scatter(selected, x, y, filename)
    plot_measure_distributions(red, gray)


# ---- Reproducible local entry point ----------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distribution-only", action="store_true",
                        help="Update only the distribution PDF, leaving TOP plots and pairing CSV untouched.")
    args = parser.parse_args()
    for path in (MODEL_CSV, POSITION_CSV, HUMAN_CSV):
        if not path.is_file():
            raise FileNotFoundError(f"Missing plotting input: {path}")
    model = add_standardized_target_logits(read_model_measures())
    human = read_human_top()
    paired, selected, red, gray = match_experimental_contexts(model, human)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.distribution_only:
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FONT_SIZE,
                             "axes.titlesize": TITLE_SIZE, "pdf.fonttype": 42})
        plot_measure_distributions(red, gray)
        print(f"Saved distribution PDF only: {OUTPUT_DIR / DISTRIBUTION_FILENAME}")
        return
    output_csv = OUTPUT_DIR / "wang_top_measures.csv"
    paired.to_csv(output_csv, index=False, encoding=CSV_ENCODING, float_format=CSV_FLOAT_FORMAT)
    print(f"Matched {len(selected)}/{len(paired)} Wang items; gray background={len(gray)}.")
    print("Missing model contexts:", paired.loc[~paired.included, KEYS].to_dict("records"))
    plot_figures(selected, red, gray)
    print(f"Saved four PDFs and the {len(paired)}-row matching CSV to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
