#!/usr/bin/env Rscript
# Character-level agreement between model entropy and human TOP rate in Huang.
# Run from the repository root:
#   Rscript manuscript/figures/fig_error_analysis_distribution.R
# Reads canonical processed trials and checks them against the existing character
# classification. Produces one PDF only; captions belong in the manuscript.
# Required packages are checked below and are never installed automatically.

# -- Configuration -------------------------------------------------------------
REQUIRED_PACKAGES <- c("here", "dplyr", "ggplot2", "patchwork", "ggrepel", "systemfonts")
TRIAL_PATH <- "data/processed/huang_trials_with_entropy.csv"
CLASSIFIED_PATH <- "analysis/error_analysis/classified_huang.csv"
OUTPUT_PATH <- "manuscript/figures/fig_error_analysis_distribution.pdf"
NUMERIC_TOLERANCE <- 1e-8
LABELS_PER_TYPE <- 8L
EXPECTED_N <- 200L
EXPECTED_COUNTS <- c(Q1 = 63L, Q2 = 37L, Q3 = 38L, Q4 = 62L)
EXPECTED_MEDIANS <- c(entropy = 2.39767, top_rate = 0.173076923076923)
# These ordered exemplars match the eight characters per type in Figure 6.
EXPECTED_LABELS <- list(
  Q1 = c("题", "谜", "崇", "妨", "押", "涉", "贸", "赐"),
  Q2 = c("聘", "兜", "琐", "衍", "徽", "镖", "撰", "辖"),
  Q3 = c("臆", "俭", "脐", "芥", "锯", "驼", "赃", "泻"),
  Q4 = c("镯", "殃", "酌", "貂", "鼾", "颅", "晦", "秽")
)
FIG_WIDTH <- 8.5
FIG_HEIGHT <- 8
BASE_FONT <- "Arial"
CHARACTER_FONT <- "Microsoft YaHei"
BASE_SIZE <- 10
CHARACTER_SIZE <- 3.6
QUADRANT_SIZE <- 3.8
MEDIAN_KEY_SIZE <- 3.2
QUADRANT_TITLE_WEIGHT <- "bold"
QUADRANT_LINE_SPACING <- 0.048
POINT_SIZE <- 1.6
POINT_ALPHA <- 0.40
HIGHLIGHT_SIZE <- 2.4
COLORS <- c(Q1 = "#0072B2", Q2 = "#D55E00", Q3 = "#009E73", Q4 = "#CC79A7")
HIST_FILL <- "grey75"
MEDIAN_COLOR <- "grey30"
MEDIAN_LINEWIDTH <- 0.5
TOP_BIN_WIDTH <- 0.05
ENTROPY_BIN_WIDTH <- 0.25
AXIS_PADDING <- 0.07
VERTICAL_PADDING <- 0.16
LABEL_VERTICAL_PADDING <- 0.035
QUADRANT_INSET <- 0.025
MARGINAL_RATIO <- 0.25
LABEL_SEED <- 20260919L
LABEL_BOX_PADDING <- 0.35
LABEL_POINT_PADDING <- 0.20
LABEL_FORCE <- 1.5
LABEL_MAX_ITER <- 20000L
SEGMENT_WIDTH <- 0.3
MEDIAN_DIGITS <- 3L
PERCENT_DIGITS <- 2L

# -- Dependencies and input helpers --------------------------------------------
missing_packages <- REQUIRED_PACKAGES[!vapply(
  REQUIRED_PACKAGES, requireNamespace, logical(1), quietly = TRUE
)]
if (length(missing_packages)) {
  stop("Missing R packages: ", paste(missing_packages, collapse = ", "),
       ". Install these separately before running this script.", call. = FALSE)
}
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})

read_input <- function(relative_path, required_columns) {
  path <- here::here(relative_path)
  if (!file.exists(path)) stop("Missing input: ", path, call. = FALSE)
  data <- read.csv(path, fileEncoding = "UTF-8", stringsAsFactors = FALSE)
  missing <- setdiff(required_columns, names(data))
  if (length(missing)) stop(path, " is missing: ", paste(missing, collapse = ", "))
  if (anyNA(data[c("Character", "Word")])) stop("Missing character/word key in ", path)
  data
}

# -- Canonical aggregation and strict median split -----------------------------
aggregate_characters <- function() {
  trials <- read_input(TRIAL_PATH, c("Character", "Word", "top_eligible", "top_binary", "entropy"))
  trials$top_eligible <- as.logical(trials$top_eligible)
  # Match 01_classify_and_rank.R: mean without na.rm, then remove missing
  # character means; entropy is taken from the first row for each character-word.
  top <- trials %>%
    filter(top_eligible == TRUE) %>%
    group_by(Character, Word) %>%
    summarise(top_rate = mean(top_binary), .groups = "drop")
  properties <- trials %>%
    distinct(Character, Word, .keep_all = TRUE) %>%
    select(Character, Word, entropy)
  characters <- top %>%
    left_join(properties, by = c("Character", "Word")) %>%
    filter(!is.na(entropy), !is.na(top_rate))
  if (any(!is.finite(characters$entropy)) || any(!is.finite(characters$top_rate)) ||
      any(characters$top_rate < 0 | characters$top_rate > 1)) {
    stop("Non-finite difficulty values or TOP rates outside [0, 1].")
  }
  # Reproduce the original standardized split, including ties on the easy side.
  characters %>% mutate(
    model_hard = as.numeric(scale(entropy)) > median(as.numeric(scale(entropy))),
    human_hard = as.numeric(scale(top_rate)) > median(as.numeric(scale(top_rate))),
    type = case_when(
      !model_hard & !human_hard ~ "Q1",
      !model_hard & human_hard ~ "Q2",
      model_hard & !human_hard ~ "Q3",
      model_hard & human_hard ~ "Q4"
    )
  )
}

# -- Reconcile with the existing analysis before using its exemplar ranks ------
validate_and_attach_ranks <- function(characters) {
  reference <- read_input(CLASSIFIED_PATH,
                          c("Character", "Word", "entropy", "top_rate", "type", "rank_in_type"))
  keys <- c("Character", "Word")
  if (anyDuplicated(reference[keys]) || anyDuplicated(characters[keys])) {
    stop("Duplicate character-word keys; cannot reconcile the classification.")
  }
  if (nrow(anti_join(characters, reference, by = keys)) ||
      nrow(anti_join(reference, characters, by = keys))) {
    stop("Canonical and classified character sets differ. Review inputs before plotting.")
  }
  comparison <- inner_join(characters, reference, by = keys, suffix = c("", "_reference"))
  if (anyNA(comparison[c("entropy_reference", "top_rate_reference", "type_reference")])) {
    stop("Missing difficulty values or quadrant in the classification reference.")
  }
  bad <- with(comparison,
              !is.finite(entropy_reference) | !is.finite(top_rate_reference) |
              abs(entropy - entropy_reference) > NUMERIC_TOLERANCE |
              abs(top_rate - top_rate_reference) > NUMERIC_TOLERANCE |
              type != type_reference)
  if (any(bad)) {
    stop("Canonical values/quadrants disagree with classified_huang.csv for: ",
         paste(comparison$Character[bad], collapse = ", "),
         ". Resolve the input mismatch before plotting.")
  }
  counts <- table(factor(characters$type, levels = names(EXPECTED_COUNTS)))
  medians <- c(entropy = median(characters$entropy), top_rate = median(characters$top_rate))
  if (nrow(characters) != EXPECTED_N || any(as.integer(counts) != EXPECTED_COUNTS) ||
      any(abs(medians - EXPECTED_MEDIANS) > NUMERIC_TOLERANCE)) {
    stop("Huang N, quadrant counts or medians changed; review the configured reference values.")
  }
  for (quadrant in names(EXPECTED_COUNTS)) {
    members <- comparison %>% filter(type == quadrant) %>% arrange(rank_in_type)
    if (anyNA(members$rank_in_type) ||
        !identical(as.numeric(members$rank_in_type), as.numeric(seq_len(nrow(members))))) {
      stop("Ranks must be a complete, unique sequence within ", quadrant)
    }
    labels <- members$Character[members$rank_in_type <= LABELS_PER_TYPE]
    if (!identical(labels, EXPECTED_LABELS[[quadrant]])) {
      stop("Top-eight characters differ from Figure 6 in ", quadrant,
           ". Check ranks and the configured exemplar list.")
    }
  }
  message("Verified Huang: N = ", nrow(characters), "; Q1-Q4 = ",
          paste(counts, collapse = "/"), "; medians: entropy = ", medians[["entropy"]],
          ", TOP rate = ", medians[["top_rate"]], "; 32 Figure 6 labels matched.")
  comparison %>% select(all_of(names(characters)), rank_in_type) %>%
    mutate(label = if_else(rank_in_type <= LABELS_PER_TYPE, Character, ""))
}

# -- Shared axes and manuscript styling ----------------------------------------
percent_labels <- function(x) paste0(formatC(100 * x, format = "f", digits = 0), "%")
plot_theme <- function() {
  theme_classic(base_size = BASE_SIZE, base_family = BASE_FONT) +
    theme(legend.position = "none", plot.margin = margin(5, 5, 5, 5))
}

build_distribution <- function(data) {
  med_top <- median(data$top_rate)
  med_entropy <- median(data$entropy)
  # Separate top/bottom annotation bands from the data and character labels.
  # Padding changes the displayed range only, never the observed coordinates.
  x_span <- diff(range(data$top_rate))
  y_span <- diff(range(data$entropy))
  x_limits <- range(data$top_rate) + c(-1, 1) * AXIS_PADDING * x_span
  y_limits <- range(data$entropy) + c(-1, 1) * VERTICAL_PADDING * y_span
  label_y_limits <- range(data$entropy) + c(-1, 1) * LABEL_VERTICAL_PADDING * y_span
  counts <- as.integer(table(factor(data$type, levels = names(EXPECTED_COUNTS))))
  corners <- data.frame(
    type = names(EXPECTED_COUNTS),
    x = rep(c(x_limits[1], x_limits[2]), 2),
    y = rep(c(y_limits[1], y_limits[2]), each = 2),
    hjust = rep(c(0, 1), 2), vjust = rep(c(0, 1), each = 2),
    title = sprintf("Type %d", seq_along(counts)),
    label = sprintf("n = %d (%.1f%%)", counts, 100 * counts / nrow(data))
  )
  corners$x <- corners$x + ifelse(corners$hjust == 0, 1, -1) * QUADRANT_INSET * x_span
  corners$y <- corners$y + ifelse(corners$vjust == 0, 1, -1) * QUADRANT_INSET * y_span
  # Both lines use a top anchor; the lower band's count line stays above the axis.
  corners$y <- corners$y + ifelse(corners$vjust == 0, 2 * QUADRANT_LINE_SPACING * y_span, 0)
  corners$count_y <- corners$y - QUADRANT_LINE_SPACING * y_span
  scatter <- ggplot(data, aes(top_rate, entropy)) +
    geom_vline(xintercept = med_top, linetype = "dashed", color = MEDIAN_COLOR, linewidth = MEDIAN_LINEWIDTH) +
    geom_hline(yintercept = med_entropy, linetype = "dashed", color = MEDIAN_COLOR, linewidth = MEDIAN_LINEWIDTH) +
    geom_point(aes(color = type), size = POINT_SIZE, alpha = POINT_ALPHA) +
    geom_point(data = filter(data, label != ""), aes(color = type), size = HIGHLIGHT_SIZE) +
    geom_text(data = corners, aes(x = x, y = y, label = title, hjust = hjust),
               inherit.aes = FALSE, family = BASE_FONT, size = QUADRANT_SIZE,
               vjust = 1, fontface = QUADRANT_TITLE_WEIGHT) +
    geom_text(data = corners, aes(x = x, y = count_y, label = label, hjust = hjust),
              inherit.aes = FALSE, family = BASE_FONT, size = QUADRANT_SIZE, vjust = 1) +
    scale_color_manual(values = COLORS) + scale_x_continuous(labels = percent_labels) +
    coord_cartesian(xlim = x_limits, ylim = y_limits, expand = FALSE) +
    labs(x = "Human difficulty (TOP rate)", y = "Model difficulty (entropy)") + plot_theme()
  # Keep labels within their own quadrant. Empty labels still repel the text
  # from other points; only label positions move, never the observed coordinates.
  for (quadrant in names(EXPECTED_COUNTS)) {
    model_hard <- quadrant %in% c("Q3", "Q4")
    human_hard <- quadrant %in% c("Q2", "Q4")
    label_x <- if (human_hard) c(med_top, x_limits[2]) else c(x_limits[1], med_top)
    label_y <- if (model_hard) c(med_entropy, label_y_limits[2]) else c(label_y_limits[1], med_entropy)
    scatter <- scatter + ggrepel::geom_text_repel(
      data = filter(data, type == quadrant), aes(label = label, color = type),
      family = CHARACTER_FONT, size = CHARACTER_SIZE, seed = LABEL_SEED,
      box.padding = LABEL_BOX_PADDING, point.padding = LABEL_POINT_PADDING,
      force = LABEL_FORCE, max.overlaps = Inf, max.iter = LABEL_MAX_ITER, max.time = Inf,
      min.segment.length = 0, segment.size = SEGMENT_WIDTH,
      xlim = label_x, ylim = label_y
    )
  }
  # Raw-scale histograms make skew and the position of each median visible.
  top_hist <- ggplot(data, aes(top_rate)) +
    geom_histogram(binwidth = TOP_BIN_WIDTH, boundary = 0, fill = HIST_FILL, color = "white") +
    geom_vline(xintercept = med_top, linetype = "dashed", color = MEDIAN_COLOR, linewidth = MEDIAN_LINEWIDTH) +
    scale_x_continuous(labels = percent_labels) +
    coord_cartesian(xlim = x_limits, expand = FALSE) +
    labs(x = NULL, y = "Count") + plot_theme() +
    theme(axis.text.x = element_blank(), axis.ticks.x = element_blank())
  right_hist <- ggplot(data, aes(y = entropy)) +
    geom_histogram(binwidth = ENTROPY_BIN_WIDTH, boundary = 0, orientation = "y",
                   fill = HIST_FILL, color = "white") +
    geom_hline(yintercept = med_entropy, linetype = "dashed", color = MEDIAN_COLOR, linewidth = MEDIAN_LINEWIDTH) +
    coord_cartesian(ylim = y_limits, expand = FALSE) +
    labs(x = "Count", y = NULL) + plot_theme() +
    theme(axis.text.y = element_blank(), axis.ticks.y = element_blank())
  # The unused upper-right cell holds thresholds, not a manuscript caption.
  median_text <- paste0(
    "Huang (N = ", nrow(data), ")\n\nMedian TOP rate\n",
    formatC(100 * med_top, format = "f", digits = PERCENT_DIGITS), "%\n\nMedian entropy\n",
    formatC(med_entropy, format = "f", digits = MEDIAN_DIGITS)
  )
  median_key <- ggplot() + annotate("text", x = 0, y = 1, label = median_text,
                                    hjust = 0, vjust = 1, family = BASE_FONT, size = MEDIAN_KEY_SIZE) +
    xlim(0, 1) + ylim(0, 1) + theme_void()
  patchwork::wrap_plots(top_hist, median_key, scatter, right_hist, ncol = 2,
                       widths = c(1, MARGINAL_RATIO), heights = c(MARGINAL_RATIO, 1))
}

# -- Main: check fonts and data before opening the PDF device -------------------
main <- function() {
  if (!capabilities("cairo")) stop("This R installation needs Cairo support to write the PDF.")
  available_fonts <- systemfonts::system_fonts()$family
  missing_fonts <- setdiff(c(BASE_FONT, CHARACTER_FONT), available_fonts)
  if (length(missing_fonts)) {
    stop("Missing configured fonts: ", paste(missing_fonts, collapse = ", "),
         ". Set BASE_FONT/CHARACTER_FONT to installed fonts; the character font must support Chinese.")
  }
  data <- validate_and_attach_ranks(aggregate_characters())
  figure <- build_distribution(data)
  output <- here::here(OUTPUT_PATH)
  ggsave(output, figure, device = grDevices::cairo_pdf,
         width = FIG_WIDTH, height = FIG_HEIGHT, units = "in", bg = "white")
  message("Written: ", output)
}

if (sys.nframe() == 0L) main()
