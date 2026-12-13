"""Draw two schematic patterns of character retrieval uncertainty.

Run: python manuscript/figures/fig_retrieval_uncertainty.py
Reads no data or model outputs. Writes fig_retrieval_uncertainty.pdf beside this
script. Heights are illustrative layout choices, not estimated activations.
The patterns illustrate conceptual links to accounts, not causal mechanisms;
weak target support and strong competitor activation may occur together.
"""

from pathlib import Path

try:
    import matplotlib.pyplot as plt
except ImportError as error:
    raise SystemExit(f"Missing dependency: {error.name}. Install it manually.")


# ---- Configuration ---------------------------------------------------------
OUTPUT_FILE = Path(__file__).with_suffix(".pdf")
FIGURE_SIZE = (7.0, 3.0)
FONT_FAMILY = "DejaVu Sans"
FONT_SIZE = 9
TITLE_SIZE = 10
PANEL_LABEL_SIZE = 12
TEXT_COLOR = "#222222"
TARGET_COLOR = "#70AD47"
NON_TARGET_COLOR = "#A6A6A6"
BAR_EDGE_COLOR = "#555555"
BAR_EDGE_WIDTH = 0.45
BAR_WIDTH = 0.64
AXIS_WIDTH = 0.7
TARGET_INDEX = 3
COMPETITOR_INDEX = 5
ACTIVATION_LIMITS = (0, 1.0)
CANDIDATE_LIMITS = (-0.65, 6.65)
ANNOTATION_OFFSET = 0.035
TITLE_POSITION = 1.07
PANEL_LABEL_POSITION = (-0.13, 1.07)
MARGINS = dict(left=0.095, right=0.985, bottom=0.20, top=0.73, wspace=0.30)
PANELS = (
    dict(letter="A", title="Weak target support",
         heights=(0.17, 0.19, 0.18, 0.23, 0.19, 0.18, 0.20)),
    dict(letter="B", title="Strong competitor activation",
         heights=(0.16, 0.22, 0.18, 0.68, 0.20, 0.65, 0.17)),
)


# ---- Each panel uses the same arbitrary activation scale -------------------
def draw_panel(axis, panel, show_competitor):
    """Show relative candidate support without adding numerical measurements."""
    heights = panel["heights"]
    colors = [TARGET_COLOR if index == TARGET_INDEX else NON_TARGET_COLOR
              for index in range(len(heights))]
    axis.bar(range(len(heights)), heights, width=BAR_WIDTH, color=colors,
             edgecolor=BAR_EDGE_COLOR, linewidth=BAR_EDGE_WIDTH)
    axis.set(xlim=CANDIDATE_LIMITS, ylim=ACTIVATION_LIMITS,
             xlabel="Candidate characters", xticks=[], yticks=[])
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_linewidth(AXIS_WIDTH)
    axis.xaxis.labelpad = 9

    # Label the target at its illustrative height on the shared scale.
    axis.text(TARGET_INDEX, heights[TARGET_INDEX] + ANNOTATION_OFFSET,
              "Target", ha="center", va="bottom", color=TARGET_COLOR)
    if show_competitor:
        axis.text(COMPETITOR_INDEX,
                  heights[COMPETITOR_INDEX] + ANNOTATION_OFFSET,
                  "Competitor", ha="center", va="bottom", fontsize=8.0)

    # Keep panel headings descriptive; theoretical connections belong in prose.
    axis.text(0.5, TITLE_POSITION, panel["title"], transform=axis.transAxes,
              ha="center", va="bottom", fontsize=TITLE_SIZE)
    axis.text(*PANEL_LABEL_POSITION, panel["letter"], transform=axis.transAxes,
              ha="left", va="bottom", weight="bold", fontsize=PANEL_LABEL_SIZE)


# ---- Export an editable vector PDF; leave the caption to LaTeX -------------
def main():
    with plt.rc_context({"font.family": FONT_FAMILY, "font.size": FONT_SIZE,
                         "text.color": TEXT_COLOR, "axes.labelcolor": TEXT_COLOR,
                         "pdf.fonttype": 42}):
        figure, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, sharey=True)
        figure.subplots_adjust(**MARGINS)
        for index, (axis, panel) in enumerate(zip(axes, PANELS)):
            draw_panel(axis, panel, show_competitor=index == 1)
        axes[0].set_ylabel("Activation (schematic)", labelpad=9)
        figure.savefig(OUTPUT_FILE, metadata={
            "Title": "Schematic patterns of retrieval uncertainty",
            "Subject": "Illustrative candidate activations; no empirical data"})
        plt.close(figure)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
