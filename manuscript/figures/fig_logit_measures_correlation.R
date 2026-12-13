#!/usr/bin/env Rscript
# Plot relative model support against human TOP and writing latency by context.
# Run from the repository root: Rscript manuscript/figures/fig_logit_measures_correlation.R
# Reads canonical *_trials_with_logit_measures.csv; writes two six-panel PDFs.
# Requires here, dplyr, ggplot2 and patchwork; never fits mixed-effects models.

# ---- Configuration ----------------------------------------------------------
REQUIRED_PACKAGES <- c("here", "dplyr", "ggplot2", "patchwork")
missing_packages <- REQUIRED_PACKAGES[!vapply(REQUIRED_PACKAGES,
  requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_packages)) stop("Missing R packages: ",
  paste(missing_packages, collapse = ", "), ". Install before running; nothing was installed.")
suppressPackageStartupMessages(library(dplyr))
suppressPackageStartupMessages(library(ggplot2))
suppressPackageStartupMessages(library(patchwork))

DATA_FILES <- c(
  Huang = here::here("data", "processed", "huang_trials_with_logit_measures.csv"),
  `Wang Small` = here::here("data", "processed", "wang_small_trials_with_logit_measures.csv"),
  `Wang Full` = here::here("data", "processed", "wang_full_trials_with_logit_measures.csv"))
EXPECTED_CONTEXTS <- c(Huang = 200L, `Wang Small` = 200L, `Wang Full` = 1600L)
EXPECTED_MATCHED <- c(Huang = 200L, `Wang Small` = 200L, `Wang Full` = 1592L)
MEASURES <- c("deficit_measure", "blocking_measure")
AXIS_LABELS <- c(
  deficit_measure = "Target - mean(non-target logits)\nMean within-seed z-score across 10 seeds",
  blocking_measure = "Target - max(non-target logits)\nMean within-seed z-score across 10 seeds")
OUTPUT_FILES <- c(
  deficit_measure = here::here("manuscript", "figures", "fig_mean_logit_correlation.pdf"),
  blocking_measure = here::here("manuscript", "figures", "fig_max_logit_correlation.pdf"))
RT_CUTOFF_MS <- 10000
POINT_COLOR <- "#34495e"
POINT_ALPHA <- .35
POINT_SIZE <- 1.3
LINE_COLOR <- "#c0392b"
LINE_ALPHA <- .12
LINE_WIDTH <- .7
CONFIDENCE_LEVEL <- .95
BASE_FONT_SIZE <- 10
FONT_FAMILY <- "sans"
STRIP_FONT_SIZE <- 10
TITLE_FONT_SIZE <- 11
AXIS_TITLE_SIZE <- 9
LABEL_SIZE <- 3
LABEL_COLOR <- "#222222"
LABEL_X_FRACTION <- .03
# Place annotations above the observed data so extreme points remain visible.
LABEL_Y_FRACTION <- .08
CORRELATION_DIGITS <- 2
P_DIGITS <- 3
P_THRESHOLD <- .001
FIGURE_WIDTH <- 7
FIGURE_HEIGHT <- 7.5
FIGURE_DPI <- 300

# ---- Input checks: one unchanged model score per Character-Word --------------
read_trials <- function(path, dataset_name) {
  if (!file.exists(path)) stop("Missing prepared trials: ", path)
  trials <- read.csv(path, stringsAsFactors = FALSE, fileEncoding = "UTF-8",
                     check.names = FALSE)
  required <- c("Character", "Word", "top_binary", "top_eligible", "rt",
                "log_rt", "rt_eligible", MEASURES)
  absent <- setdiff(required, names(trials))
  if (length(absent)) stop(dataset_name, ": missing columns: ", paste(absent, collapse = ", "))
  if (anyNA(trials[c("Character", "Word")]) ||
      any(!nzchar(trials$Character) | !nzchar(trials$Word))) stop("Missing context keys")
  for (flag in c("top_eligible", "rt_eligible")) {
    trials[[flag]] <- as.logical(trials[[flag]])
    if (anyNA(trials[[flag]])) stop(dataset_name, ": invalid eligibility flag: ", flag)
  }
  if (!identical(is.na(trials[[MEASURES[1]]]), is.na(trials[[MEASURES[2]]]))) {
    stop(dataset_name, ": measures have different missing contexts")
  }
  for (measure in MEASURES) {
    values <- trials[[measure]]
    if (!is.numeric(values) || any(!is.finite(values[!is.na(values)]))) {
      stop(dataset_name, ": invalid model values: ", measure)
    }
  }
  contexts <- trials %>% group_by(Character, Word) %>%
    summarise(across(all_of(MEASURES), ~ n_distinct(.x, na.rm = FALSE)), .groups = "drop")
  if (any(as.matrix(contexts[MEASURES]) != 1L)) {
    stop(dataset_name, ": model scores vary within a Character-Word")
  }
  matched <- trials %>% distinct(Character, Word, across(all_of(MEASURES))) %>%
    filter(!is.na(.data[[MEASURES[1]]]))
  if (nrow(contexts) != EXPECTED_CONTEXTS[[dataset_name]] ||
      nrow(matched) != EXPECTED_MATCHED[[dataset_name]]) stop(dataset_name, ": unexpected coverage")
  top <- trials[trials$top_eligible, ]
  if (anyNA(top$top_binary) || any(!top$top_binary %in% c(0, 1))) {
    stop(dataset_name, ": eligible TOP outcomes must be binary and observed")
  }
  rt <- trials[trials$rt_eligible, ]
  if (any(!is.finite(rt$rt)) || any(rt$rt <= 0) || any(!is.finite(rt$log_rt)) ||
      any(abs(log(rt$rt) - rt$log_rt) > 1e-10)) stop(dataset_name, ": invalid eligible latency")
  message(dataset_name, ": matched contexts ", nrow(matched), "/", nrow(contexts))
  trials
}

# ---- Aggregate behavioral trials within their designated word context --------
aggregate_contexts <- function(trials, dataset_name) {
  top <- trials %>% filter(top_eligible) %>% group_by(Character, Word) %>%
    summarise(n_top = sum(top_binary), n_eligible = n(),
              top_rate = mean(top_binary), across(all_of(MEASURES), first), .groups = "drop")
  if (any(top$n_top < 0 | top$n_top > top$n_eligible) ||
      any(top$top_rate != top$n_top / top$n_eligible)) stop("Invalid TOP aggregation")
  rt <- trials %>% filter(rt_eligible, rt <= RT_CUTOFF_MS) %>%
    group_by(Character, Word) %>%
    summarise(mean_log_rt = mean(log_rt), n_rt = n(), .groups = "drop")
  # Match the entropy workflow: the TOP-eligible context table anchors both panels.
  top %>% left_join(rt, by = c("Character", "Word")) %>%
    filter(!is.na(.data[[MEASURES[1]]])) %>%
    mutate(dataset = factor(dataset_name, levels = names(DATA_FILES)))
}

# ---- Match the entropy figure's dataset-specific endpoint adjustment ---------
logit_transform_vec <- function(p) {
  finite <- p[is.finite(p)]
  if (!length(finite) || any(finite < 0 | finite > 1) ||
      !any(finite > 0) || !any(finite < 1)) {
    stop("TOP rates do not permit the entropy figure's endpoint adjustment")
  }
  floor_value <- min(finite[finite > 0]) / 2
  ceiling_value <- (max(finite[finite < 1]) + 1) / 2
  adjusted <- ifelse(p == 0, floor_value, ifelse(p == 1, ceiling_value, p))
  log(adjusted / (1 - adjusted))
}

# ---- Pearson correlation on exactly the points shown in each panel -----------
correlation_labels <- function(data, measure, outcome) {
  rows <- lapply(names(DATA_FILES), function(dataset_name) {
    panel <- data %>% filter(dataset == dataset_name,
      is.finite(.data[[measure]]), is.finite(.data[[outcome]]))
    x <- panel[[measure]]
    y <- panel[[outcome]]
    if (length(x) < 3 || sd(x) == 0 || sd(y) == 0) stop("Insufficient variation for Pearson r")
    test <- cor.test(x, y, method = "pearson")
    p_text <- if (test$p.value < P_THRESHOLD) paste0("p < ",
      sub("^0", "", formatC(P_THRESHOLD, format = "f", digits = P_DIGITS))) else
      paste0("p = ", sub("^0", "", formatC(test$p.value, format = "f", digits = P_DIGITS)))
    message(dataset_name, " / ", measure, " / ", outcome, ": n=", length(x),
            ", r=", signif(unname(test$estimate), 8), ", p=", signif(test$p.value, 8))
    data.frame(dataset = factor(dataset_name, levels = names(DATA_FILES)),
      n = length(x), r = unname(test$estimate), p = test$p.value,
      x = min(x) + LABEL_X_FRACTION * diff(range(x)),
      y = max(y) + LABEL_Y_FRACTION * diff(range(y)),
      label = paste0("r = ", formatC(test$estimate, format = "f", digits = CORRELATION_DIGITS),
                     ", ", p_text))
  })
  bind_rows(rows)
}

# ---- Shared plotting style, following the existing entropy figure ------------
theme_scatter <- function() {
  theme_minimal(base_size = BASE_FONT_SIZE, base_family = FONT_FAMILY) + theme(
    panel.grid.minor = element_blank(), panel.grid.major = element_line(color = "grey92"),
    panel.border = element_rect(color = "grey70", fill = NA, linewidth = .4),
    strip.text = element_text(face = "bold", size = STRIP_FONT_SIZE),
    plot.title = element_text(face = "bold", size = TITLE_FONT_SIZE, hjust = .5),
    axis.title = element_text(size = AXIS_TITLE_SIZE), plot.margin = margin(5, 8, 5, 5))
}

make_column <- function(data, measure, outcome, title, y_label) {
  panel_data <- data %>% filter(is.finite(.data[[measure]]), is.finite(.data[[outcome]]))
  labels <- correlation_labels(panel_data, measure, outcome)
  ggplot(panel_data, aes(x = .data[[measure]], y = .data[[outcome]])) +
    geom_point(alpha = POINT_ALPHA, size = POINT_SIZE, color = POINT_COLOR) +
    geom_smooth(method = "lm", formula = y ~ x, level = CONFIDENCE_LEVEL,
      color = LINE_COLOR, fill = LINE_COLOR, alpha = LINE_ALPHA, linewidth = LINE_WIDTH) +
    geom_text(data = labels, aes(x = x, y = y, label = label), inherit.aes = FALSE,
      hjust = 0, size = LABEL_SIZE, color = LABEL_COLOR, fontface = "italic", family = FONT_FAMILY) +
    facet_wrap(~ dataset, ncol = 1, scales = "free") +
    labs(title = title, x = AXIS_LABELS[[measure]], y = y_label) + theme_scatter()
}

# ---- Prepare once, then use identical context sets for the two measures ------
main <- function() {
  data <- bind_rows(lapply(names(DATA_FILES), function(dataset_name)
    aggregate_contexts(read_trials(DATA_FILES[[dataset_name]], dataset_name), dataset_name))) %>%
    group_by(dataset) %>% mutate(logit_top = logit_transform_vec(top_rate)) %>% ungroup()
  for (outcome in c("logit_top", "mean_log_rt")) {
    keys <- lapply(MEASURES, function(measure) data %>%
      filter(is.finite(.data[[measure]]), is.finite(.data[[outcome]])) %>%
      select(dataset, Character, Word))
    if (!identical(keys[[1]], keys[[2]])) stop("Measures use different plotting contexts")
  }
  for (measure in MEASURES) {
    top <- make_column(data, measure, "logit_top", "TOP rate", "Logit TOP rate")
    rt <- make_column(data, measure, "mean_log_rt", "Writing latency", "Mean log writing latency")
    combined <- top | rt
    dir.create(dirname(OUTPUT_FILES[[measure]]), recursive = TRUE, showWarnings = FALSE)
    ggsave(OUTPUT_FILES[[measure]], combined, width = FIGURE_WIDTH, height = FIGURE_HEIGHT,
           dpi = FIGURE_DPI)
    message("Saved ", OUTPUT_FILES[[measure]])
  }
  invisible(data)
}

if (sys.nframe() == 0L) main()
