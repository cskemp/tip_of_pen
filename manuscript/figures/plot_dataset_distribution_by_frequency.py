"""Plot human TOP rate and latency against log CLD context-word frequency.

Run from the repository root:
    python manuscript/figures/plot_dataset_distribution_by_frequency.py

Reads Wang Database.xlsx (Data sheet), Huang character IDs, tokens_CLD_clean.csv,
and word_centric_dict.json. Uses the same published item summaries and selection
as plot_dataset_distribution.py, without recomputing trial-level outcomes.
Writes only dataset_distribution_top_by_frequency.pdf and
dataset_distribution_latency_by_frequency.pdf under manuscript/figures.
Both plots use ln(frequency), increasing left to right, without an added constant.
Missing latency is omitted without changing any other item's x coordinate.
Requires pandas, NumPy, Matplotlib and openpyxl; never installs dependencies.
"""

import json
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import openpyxl  # Required by pandas for the original Excel inputs.
except ImportError as error:
    raise SystemExit(f"Missing dependency: {error.name}. Install it manually.")

# ---- Configuration ---------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
WANG_PATH = ROOT / "data/raw/wang2020/Database.xlsx"
HUANG_PATH = ROOT / "data/raw/huang2021/huang_tip_of_pen_character-id.xlsx"
TOKENS_PATH = ROOT / "data/processed/tokens_CLD_clean.csv"
WORD_DICTIONARY_PATH = ROOT / "data/processed/word_centric_dict.json"
OUTPUT_DIR = ROOT / "manuscript/figures"
WANG_SHEET = "Data"
KEYS = ["Character", "Word"]
EXPECTED_GROUP_COUNTS = {"test": 200, "validation": 1392}
FIGURE_SIZE = (3.3, 2.6)
FONT_AXIS_LABEL = 9
FONT_TICK_LABEL = 8
FONT_LEGEND = 7.5
LEGEND_LOCATION = "lower right"
LEGEND_ANCHOR = (1.0, 1.02)
PDF_FONT_TYPE = 42
SAVE_DPI = 300
LOG_FREQUENCY_MARGIN = 0.05
X_LABEL = "Log context frequency"
GROUP_STYLES = {
    "validation": dict(color="#457B9D", size=2, alpha=0.60, zorder=1,
                       label="Validation characters"),
    "test": dict(color="#E63946", size=6, alpha=0.85, zorder=2,
                 label="Test characters"),
}
OUTCOMES = {
    "TOP": dict(ylabel="TOP rate", ylim=(-0.02, 1.05),
                filename="dataset_distribution_top_by_frequency.pdf"),
    "Latency_Correct": dict(ylabel="Writing latency (ms)", ylim=None,
                            filename="dataset_distribution_latency_by_frequency.pdf"),
}


# ---- Retain the original item summaries and selection ----------------------
def load_items():
    for path in [WANG_PATH, HUANG_PATH, TOKENS_PATH]:
        if not path.is_file():
            raise ValueError(f"Missing input: {path}")
    wang = pd.read_excel(WANG_PATH, sheet_name=WANG_SHEET, engine="openpyxl")
    huang = pd.read_excel(HUANG_PATH, engine="openpyxl")
    tokens = pd.read_csv(TOKENS_PATH, usecols=["char", "word"])
    if wang[KEYS].isna().any().any() or wang.duplicated(KEYS).any():
        raise ValueError("Wang data must have unique, nonmissing Character–Word keys.")
    if huang.Character.isna().any() or tokens.isna().any().any():
        raise ValueError("Missing Huang character IDs or training-corpus keys.")

    wang = wang[KEYS + list(OUTCOMES)].copy()
    wang["group"] = np.where(wang.Character.isin(huang.Character), "test", "validation")
    token_keys = set(zip(tokens.char, tokens.word))
    # Preserve the original rule: corpus exclusions are derived from validation
    # items and then applied by character; do not redefine the behavioral sample.
    remaining = wang.loc[wang.group.eq("validation")]
    outside_corpus = [(char, word) not in token_keys
                      for char, word in zip(remaining.Character, remaining.Word)]
    excluded_chars = set(remaining.loc[outside_corpus, "Character"])
    items = wang.loc[~wang.Character.isin(excluded_chars)].copy()
    if items.group.value_counts().to_dict() != EXPECTED_GROUP_COUNTS:
        raise ValueError("Unexpected test/validation item coverage.")

    top = items.TOP
    latency = items.Latency_Correct.dropna()
    if not np.isfinite(top).all() or not top.between(0, 1).all():
        raise ValueError("TOP rates must be finite, nonmissing values between 0 and 1.")
    if latency.empty or not np.isfinite(latency).all() or not latency.gt(0).all():
        raise ValueError("Observed writing latencies must be finite and positive.")
    return items


# ---- Natural-log context-word frequency shared by both human outcomes ------
def add_log_word_frequency(items, word_dictionary):
    if items[KEYS].isna().any().any() or items.duplicated(KEYS).any():
        raise ValueError("Log-frequency plotting requires unique, nonmissing item keys.")
    ranked = items.copy()
    frequencies = {word: entry.get("frequency") for word, entry in word_dictionary.items()}
    ranked["training_word_frequency"] = pd.to_numeric(
        ranked.Word.map(frequencies), errors="coerce")
    valid = (np.isfinite(ranked.training_word_frequency)
             & ranked.training_word_frequency.gt(0))
    if not valid.all():
        raise ValueError(f"CLD word frequency must be finite and positive for ln(frequency); "
                         f"{int((~valid).sum())} invalid or missing items. No offset is added.")
    # Match Model Behavior Panel B; equal frequencies share an x coordinate.
    ranked["log_context_word_frequency"] = np.log(ranked.training_word_frequency)
    ranked = ranked.sort_values(["training_word_frequency"] + KEYS,
                                ascending=True).reset_index(drop=True)
    return ranked


# ---- Plot observed outcomes at their actual log-frequency coordinates -------
def build_figure(ranked, outcome):
    config = OUTCOMES[outcome]
    observed = ranked.dropna(subset=[outcome])
    style = {
        "font.size": FONT_TICK_LABEL, "axes.labelsize": FONT_AXIS_LABEL,
        "xtick.labelsize": FONT_TICK_LABEL, "ytick.labelsize": FONT_TICK_LABEL,
        "legend.fontsize": FONT_LEGEND, "pdf.fonttype": PDF_FONT_TYPE,
        "ps.fonttype": PDF_FONT_TYPE, "axes.spines.top": False,
        "axes.spines.right": False,
    }
    with plt.rc_context(style):
        figure, axis = plt.subplots(figsize=FIGURE_SIZE)
        for group, settings in GROUP_STYLES.items():
            subset = observed.loc[observed.group.eq(group)]
            axis.scatter(subset.log_context_word_frequency, subset[outcome],
                         c=settings["color"], s=settings["size"], alpha=settings["alpha"],
                         zorder=settings["zorder"], edgecolors="none",
                         label=f"{settings['label']} (n = {len(subset):,})")
        # Use the full item set for both limits, even if an outcome is missing.
        lower = ranked.log_context_word_frequency.min()
        upper = ranked.log_context_word_frequency.max()
        padding = (upper - lower) * LOG_FREQUENCY_MARGIN
        axis.set(xlabel=X_LABEL, ylabel=config["ylabel"],
                 xlim=(lower - padding, upper + padding))
        if config["ylim"] is not None:
            axis.set_ylim(*config["ylim"])
        # Reserve space above the axes rather than covering observed data points.
        axis.legend(loc=LEGEND_LOCATION, bbox_to_anchor=LEGEND_ANCHOR, frameon=False)
        figure.tight_layout()
    return figure


# ---- Save separate PDF files only when run as a script ----------------------
def main():
    items = load_items()
    if not WORD_DICTIONARY_PATH.is_file():
        raise ValueError(f"Missing CLD word dictionary: {WORD_DICTIONARY_PATH}")
    word_dictionary = json.loads(WORD_DICTIONARY_PATH.read_text(encoding="utf-8"))
    ranked = add_log_word_frequency(items, word_dictionary)
    print(f"Items with log context-word frequency: {len(ranked)}; "
          f"groups: {ranked.group.value_counts().to_dict()}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for outcome, config in OUTCOMES.items():
        figure = build_figure(ranked, outcome)
        output_path = OUTPUT_DIR / config["filename"]
        figure.savefig(output_path, dpi=SAVE_DPI, bbox_inches="tight")
        plt.close(figure)
        print(f"Saved {output_path}; {ranked[outcome].notna().sum()} points, "
              f"{ranked[outcome].isna().sum()} missing outcomes omitted.")


if __name__ == "__main__":
    main()
