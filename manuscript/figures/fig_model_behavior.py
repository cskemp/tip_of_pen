"""Plot entropy learning and item entropy against log context-word frequency.

Run: python manuscript/figures/fig_model_behavior.py
Reads entropy summaries/audit, entropy_run_metadata.json, and the CLD word dictionary.
Writes one PDF. Existing median/IQR summaries can be reused; no evaluation is run.
"""
import hashlib
import json
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
except ImportError as error:
    raise SystemExit(f"Missing dependency: {error.name}. Install it manually.")

# ---- Configuration ---------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "analysis/model_behavior/output"
WORD_DICTIONARY_FILE = ROOT / "data/processed/word_centric_dict.json"
OUTPUT_FILE = ROOT / "manuscript/figures/fig_model_behavior.pdf"
FIGURE_SIZE = (7.0, 3.0)
FONT_SIZE = 9
LINE_WIDTH = 1.6
BAND_ALPHA = 0.20
SELECTED_LINE_WIDTH = 1.0
SELECTED_COLOR = "#666666"
SELECTED_LINE_TOP_ENTROPY = 2.6
CURVE_COLOR = "#377eb8"
SHARED_COLOR = "#E63946"
OTHER_COLOR = "#457B9D"
SHARED_POINT_SIZE = 6
OTHER_POINT_SIZE = 2
SHARED_ALPHA = 0.85
OTHER_ALPHA = 0.60
LEGEND_FONT_SIZE = 7
ITEM_LEGEND_MARKERSCALE = 3.0
ITEM_LEGEND_LOCATION = "lower right"
ITEM_LEGEND_ANCHOR = (1.0, 1.02)
LEARNING_LEGEND_LABEL = "Median (line) and interquartile range across items"
LOG_FREQUENCY_LABEL = "Log context word frequency"
LOG_FREQUENCY_MARGIN = 0.05
TICK_EPOCHS = [1, 5, 10, 15, 20, 25]
SD_LEVEL = "items_after_seed_averaging"
KEYS = ["Character", "Word"]
INPUT_FILES = ["learning_entropy_summary.csv", "dataset_entropy_item_audit.csv"]
CSV_FLOAT_PRECISION = "round_trip"

# ---- Use natural-log frequency while preserving actual frequency distances --
def add_log_word_frequency(items, word_dictionary):
    """Add ln(CLD context-word frequency); leave saved entropy ranks unchanged."""
    ranked = items.copy()
    frequencies = {word: entry.get("frequency") for word, entry in word_dictionary.items()}
    ranked["training_word_frequency"] = pd.to_numeric(
        ranked.Word.map(frequencies), errors="coerce")
    valid = (np.isfinite(ranked.training_word_frequency)
             & ranked.training_word_frequency.gt(0))
    if not valid.all():
        raise ValueError(
            f"CLD word frequency must be finite and positive for ln(frequency); "
            f"{int((~valid).sum())} invalid or missing items. No offset is added.")
    # Natural log compresses the scale without replacing values with ordinal ranks.
    ranked["log_context_word_frequency"] = np.log(ranked.training_word_frequency)
    ranked = ranked.sort_values(["training_word_frequency"] + KEYS,
                                ascending=True)
    return ranked

# ---- Validate saved summaries before plotting ------------------------------
def load_summary():
    metadata_path = INPUT_DIR / "entropy_run_metadata.json"
    if not metadata_path.is_file() or not all((INPUT_DIR / name).is_file() for name in INPUT_FILES):
        raise ValueError("Missing entropy extraction. Rerun 01_summarize_model_behavior.py; old seed SD outputs cannot be used.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("sd_level") != SD_LEVEL or metadata.get("sd_ddof") != 1:
        raise ValueError("Expected sample SD across seed-averaged items.")
    for name in INPUT_FILES:
        if hashlib.sha256((INPUT_DIR / name).read_bytes()).hexdigest() != metadata["summary_sha256"][name]:
            raise ValueError(f"{name} does not match the completed extraction.")
    summary = pd.read_csv(INPUT_DIR / INPUT_FILES[0],
                          float_precision=CSV_FLOAT_PRECISION).sort_values("epoch")
    if summary.epoch.tolist() != metadata["epochs"]:
        raise ValueError("Missing, duplicate, or unexpected epochs in learning summary.")
    if not summary.n_seeds.eq(len(metadata["seeds"])).all():
        raise ValueError("Inconsistent seed counts.")
    if summary.n_items.nunique() != 1 or not summary.n_items.gt(0).all():
        raise ValueError("Invalid item coverage in learning summary.")
    quantile_columns = ["entropy_q25", "entropy_median", "entropy_q75"]
    if not set(quantile_columns).issubset(summary.columns):
        raise ValueError("Missing item quantiles. Rerun 01_summarize_model_behavior.py, then this figure script.")
    values = summary[quantile_columns]
    if not np.isfinite(values).all().all() or not values.ge(0).all().all():
        raise ValueError("Invalid entropy summary.")
    if not (summary.entropy_q25.le(summary.entropy_median).all()
            and summary.entropy_median.le(summary.entropy_q75).all()):
        raise ValueError("Item quantiles must satisfy Q25 <= median <= Q75.")
    # Preserve stored float distinctions so nearly equal entropies do not become
    # artificial ties and trigger a different Character/Word ordering on reload.
    audit = pd.read_csv(INPUT_DIR / INPUT_FILES[1], float_precision=CSV_FLOAT_PRECISION)
    for column in ["available", "shared_item"]:
        text = audit[column].astype(str).str.lower()
        if not text.isin(["true", "false"]).all():
            raise ValueError(f"Invalid audit flag: {column}.")
        audit[column] = text.eq("true")
    ranked = audit.loc[audit.dataset.eq("Wang Full") & audit.available].sort_values(
        "wang_full_rank").copy()
    expected_full = metadata["expected_counts"]["Wang Full"][1]
    expected_shared = metadata["expected_counts"]["Huang"][1]
    if (len(ranked) != expected_full or ranked.shared_item.sum() != expected_shared
            or ranked.duplicated(KEYS).any()
            or not np.isfinite(ranked.entropy).all() or not ranked.entropy.ge(0).all()
            or ranked.wang_full_rank.tolist() != list(range(1, expected_full + 1))):
        raise ValueError("Invalid ranked distribution or shared subset counts.")
    ordered = ranked.sort_values(["entropy"] + KEYS, ascending=[False, True, True])
    if not ordered.index.equals(ranked.index):
        raise ValueError("Ranks do not follow entropy descending, then Character/Word.")
    if metadata["selected_epoch"] not in summary.epoch.to_list():
        raise ValueError("Selected epoch is absent from the learning curve.")
    # Validate saved entropy ordering before adding in-memory log-frequency values.
    if not WORD_DICTIONARY_FILE.is_file():
        raise ValueError(f"Missing CLD word dictionary: {WORD_DICTIONARY_FILE}")
    word_dictionary = json.loads(WORD_DICTIONARY_FILE.read_text(encoding="utf-8"))
    ranked = add_log_word_frequency(ranked, word_dictionary)
    return summary, ranked, metadata

# ---- Learning curve and log-frequency scatter have distinct x axes ---------
def build_figure(summary, ranked, selected_epoch):
    with plt.rc_context({"font.size": FONT_SIZE, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False}):
        figure, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE,
                                    layout="constrained")
        epochs = summary.epoch.to_numpy()
        median = summary.entropy_median.to_numpy()
        # Quantiles describe items after seed averaging, not quantiles across seeds.
        axes[0].fill_between(epochs, summary.entropy_q25.to_numpy(),
                             summary.entropy_q75.to_numpy(), color=CURVE_COLOR,
                             alpha=BAND_ALPHA, linewidth=0, label=LEARNING_LEGEND_LABEL)
        axes[0].plot(epochs, median, color=CURVE_COLOR, linewidth=LINE_WIDTH)
        # axvline uses an axes fraction; stop at the configured entropy below the legend.
        entropy_min, entropy_max = axes[0].get_ylim()
        selected_line_top = np.clip(
            (SELECTED_LINE_TOP_ENTROPY - entropy_min) / (entropy_max - entropy_min), 0, 1)
        axes[0].axvline(selected_epoch, ymax=selected_line_top,
                       color=SELECTED_COLOR, linestyle="--",
                       linewidth=SELECTED_LINE_WIDTH, label=f"Selected epoch ({selected_epoch})")
        axes[0].set(xlabel="Epoch", xlim=(epochs.min(), epochs.max()))
        axes[0].set_xticks(TICK_EPOCHS)

        # Draw the shared subset last so it remains visible among the full inventory.
        for shared, color, size, alpha, label in [
            (False, OTHER_COLOR, OTHER_POINT_SIZE, OTHER_ALPHA, "Other Wang Full items"),
            (True, SHARED_COLOR, SHARED_POINT_SIZE, SHARED_ALPHA, "Huang / Wang Small"),
        ]:
            subset = ranked.loc[ranked.shared_item.eq(shared)]
            axes[1].scatter(subset.log_context_word_frequency, subset.entropy, color=color, s=size,
                            alpha=alpha, edgecolors="none", zorder=2 if shared else 1,
                            label=f"{label} (n = {len(subset):,})")
        axes[1].set_xlabel(LOG_FREQUENCY_LABEL)
        axes[1].margins(x=LOG_FREQUENCY_MARGIN)
        for letter, axis in zip("AB", axes):
            axis.set_ylabel("Entropy (nats)")
            axis.set_title(letter, loc="left", fontweight="bold")
            # Keep the item legend above the scatter area so no observations are hidden.
            if letter == "B":
                axis.legend(frameon=False, fontsize=LEGEND_FONT_SIZE,
                            loc=ITEM_LEGEND_LOCATION, bbox_to_anchor=ITEM_LEGEND_ANCHOR,
                            markerscale=ITEM_LEGEND_MARKERSCALE)
            else:
                axis.legend(frameon=False, fontsize=LEGEND_FONT_SIZE, loc="upper right")
    return figure


def main():
    summary, ranked, metadata = load_summary()
    figure = build_figure(summary, ranked, metadata["selected_epoch"])
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_FILE, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
