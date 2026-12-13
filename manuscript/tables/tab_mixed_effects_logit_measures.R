#!/usr/bin/env Rscript
# Report two seed-standardized relative-logit measures of retrieval difficulty.
# Run: Rscript manuscript/tables/tab_mixed_effects_logit_measures.R
# First run analysis/mixed_effects_logits/02_fit_standardized_measures.R.
# Reads its CSV summaries only; writes a tabular environment (requires booktabs).
# This script never reads trial data or fits models. Captions remain in LaTeX.

# ---- Configuration ----------------------------------------------------------
if (!requireNamespace("here", quietly = TRUE)) {
  stop("Missing R package: here. Install it before running; nothing was installed.")
}
INPUT_DIR <- here::here("analysis", "mixed_effects_logits", "output_standardized_measures")
OUTPUT_FILE <- here::here("manuscript", "tables", "tab_mixed_effects_logit_measures.tex")
DATASETS <- c("huang", "wang_small", "wang_full")
DATASET_LABELS <- c("Huang", "Wang Small", "Wang Full")
OUTCOMES <- c("top", "rt")
ADDED_TERMS <- c(target_logit_measure = "target_logit_measure_c",
                 deficit_measure = "deficit_measure_c",
                 blocking_measure = "blocking_measure_c")
MODELS <- c("base", names(ADDED_TERMS))
# Retain validation of the full fitted analysis, but display only relative measures.
DISPLAY_MODELS <- c("deficit_measure", "blocking_measure")
MEASURE_LABELS <- c(target_logit_measure = "Target logit",
                    deficit_measure = "Target $-$ mean(non-target logits)",
                    blocking_measure = "Target $-$ max(non-target logits)")
MODEL_LABELS <- setNames(paste0("Base + ", MEASURE_LABELS), names(MEASURE_LABELS))
VALIDATION_TOLERANCE <- 1e-12
COEFFICIENT_DIGITS <- 2
R2_DIGITS <- 3
P_DIGITS <- 3
P_THRESHOLD <- .001
SIGNIFICANCE_LEVEL <- .05
MISSING_VALUE <- "NA"
PREDICTOR_LABELS <- c(
  "(Intercept)" = "(Intercept)", "log_freq_c" = "Frequency",
  "aoa_c" = "Age of acquisition", "context_familiarity_c" = "Context familiarity",
  "radical_order_c" = "Phonetic radical order", "regularity_c" = "Spelling regularity",
  "n_stroke_c" = "No.\\ of strokes")
PREDICTOR_LABELS <- c(PREDICTOR_LABELS,
  setNames(unname(MEASURE_LABELS), unname(ADDED_TERMS)))
COLUMN_KEYS <- data.frame(dataset = rep(DATASETS, each = length(OUTCOMES)),
                          dv = rep(OUTCOMES, times = length(DATASETS)))

# ---- Read and validate saved results ----------------------------------------
read_results <- function(name, required) {
  path <- file.path(INPUT_DIR, paste0(name, ".csv"))
  if (!file.exists(path)) stop("Missing results: ", path,
    ". Run analysis/mixed_effects_logits/02_fit_standardized_measures.R first; no models were fitted.")
  x <- read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
  missing <- setdiff(c("run_id", "dataset", "dv", required), names(x))
  if (length(missing)) stop(name, " is missing columns: ", paste(missing, collapse = ", "))
  x
}

one_row <- function(x, dataset, dv, model_name = NULL, term = NULL) {
  keep <- x$dataset == dataset & x$dv == dv
  if (!is.null(model_name)) {
    model_column <- if ("model" %in% names(x)) "model" else "added_model"
    keep <- keep & x[[model_column]] == model_name
  }
  if (!is.null(term)) keep <- keep & x$term == term
  row <- x[which(keep), , drop = FALSE]
  if (nrow(row) != 1L) stop("Expected one result row for ",
    paste(c(dataset, dv, model_name, term), collapse = " / "), "; found ", nrow(row), ".")
  row
}

model_terms <- function(model_name) {
  base <- setdiff(names(PREDICTOR_LABELS), unname(ADDED_TERMS))
  c(base, if (model_name != "base") unname(ADDED_TERMS[[model_name]]))
}

validate_results <- function(coefs, summaries, comparisons) {
  runs <- unique(c(coefs$run_id, summaries$run_id, comparisons$run_id))
  if (length(runs) != 1L || anyNA(runs) || !nzchar(runs)) {
    stop("CSV files must come from one complete analysis run.")
  }
  marker <- file.path(INPUT_DIR, "completed_run.txt")
  if (!file.exists(marker) || !identical(readLines(marker, warn = FALSE), runs)) {
    stop("Analysis run is incomplete or completion marker does not match summaries.")
  }
  if (nrow(coefs) != 186L || nrow(summaries) != 24L || nrow(comparisons) != 18L) {
    stop("Expected 186 coefficient, 24 model, and 18 comparison rows.")
  }
  # Missing or non-finite coefficient values must not masquerade as results.
  for (column in c("beta", "se", "stat", "p")) {
    if (any(!is.finite(coefs[[column]]))) stop("Invalid coefficient column: ", column)
  }
  if (any(coefs$se < 0) || any(coefs$p < 0 | coefs$p > 1)) stop("Invalid SE or coefficient p-value")
  for (i in seq_len(nrow(COLUMN_KEYS))) {
    dataset <- COLUMN_KEYS$dataset[i]
    dv <- COLUMN_KEYS$dv[i]
    base <- one_row(summaries, dataset, dv, "base")
    for (model_name in MODELS) {
      one_row(summaries, dataset, dv, model_name)
      for (term in model_terms(model_name)) one_row(coefs, dataset, dv, model_name, term)
    }
    for (added in names(ADDED_TERMS)) {
      extended <- one_row(summaries, dataset, dv, added)
      comparison <- one_row(comparisons, dataset, dv, added)
      if (anyNA(c(base$n_obs, extended$n_obs, comparison$n_obs, comparison$df)) ||
          base$n_obs != extended$n_obs || base$n_obs != comparison$n_obs ||
          comparison$df != 1 || comparison$base_model != "base" ||
          base$n_subjects != extended$n_subjects || base$n_items != extended$n_items) {
        stop("Invalid sample counts or LRT degrees of freedom: ", dataset, " / ", dv)
      }
      expected_delta <- extended$r2_marginal - base$r2_marginal
      # CSV rounding is absolute: a near-zero delta must not amplify it into
      # a relative mismatch. scale=1 retains the configured absolute tolerance.
      if (!isTRUE(all.equal(comparison$delta_r2_marginal, expected_delta,
                            tolerance = VALIDATION_TOLERANCE, scale = 1))) {
        stop("Inconsistent marginal R2 difference: ", dataset, " / ", dv, " / ", added)
      }
      if (!is.finite(comparison$chisq) || comparison$chisq < 0 || !is.finite(comparison$p) ||
          comparison$p < 0 || comparison$p > 1) stop("Invalid LRT result")
    }
  }
  if (anyNA(summaries$r2_marginal)) {
    warning("Unavailable R2 values will be shown as NA; inspect model_summary.csv.")
  }
  if (any(summaries$singular %in% TRUE) || any(!summaries$converged, na.rm = TRUE) ||
      anyNA(summaries$converged) || anyNA(summaries$r2_status) ||
      any(summaries$r2_status != "ok", na.rm = TRUE) ||
      any(!is.na(summaries$fit_warnings) & nzchar(summaries$fit_warnings)) ||
      any(!is.na(summaries$r2_warnings) & nzchar(summaries$r2_warnings))) {
    warning("Model diagnostics require review; inspect model_summary.csv and diagnostics.log.")
  }
}

# ---- Display formatting: raw CSV values remain unchanged --------------------
fmt_num <- function(x, digits = COEFFICIENT_DIGITS) {
  ifelse(is.finite(x), formatC(x, format = "f", digits = digits), MISSING_VALUE)
}
fmt_p <- function(p) {
  if (!is.finite(p)) return(MISSING_VALUE)
  text <- if (p < P_THRESHOLD) paste0("$<$", sub("^0", "", formatC(
    P_THRESHOLD, format = "f", digits = P_DIGITS))) else
    sub("^0", "", formatC(p, format = "f", digits = P_DIGITS))
  if (p < SIGNIFICANCE_LEVEL) paste0("\\textbf{", text, "}") else text
}
latex_row <- function(cells) paste0(paste(cells, collapse = " & "), " \\\\")
merged_cell <- function(text) paste0("\\multicolumn{4}{c}{", text, "}")
section_title <- function(text) paste0("\\multicolumn{25}{l}{\\textit{", text, "}} \\\\[2pt]")

# ---- Assemble the selected model and comparison panels ----------------------
model_panel <- function(model_name, title, coefs, summaries) {
  lines <- section_title(title)
  terms <- model_terms(model_name)
  for (term in terms) {
    cells <- unname(PREDICTOR_LABELS[term])
    for (i in seq_len(nrow(COLUMN_KEYS))) {
      row <- one_row(coefs, COLUMN_KEYS$dataset[i], COLUMN_KEYS$dv[i], model_name, term)
      cells <- c(cells, fmt_num(row$beta), fmt_num(row$se), fmt_num(row$stat), fmt_p(row$p))
    }
    lines <- c(lines, latex_row(cells))
  }
  cells <- "Marginal $R^2$"
  for (i in seq_len(nrow(COLUMN_KEYS))) {
    row <- one_row(summaries, COLUMN_KEYS$dataset[i], COLUMN_KEYS$dv[i], model_name)
    cells <- c(cells, merged_cell(fmt_num(row$r2_marginal, R2_DIGITS)))
  }
  c(lines, latex_row(cells))
}

build_table <- function(coefs, summaries, comparisons) {
  header <- c("\\begin{tabular}{l rrrr rrrr rrrr rrrr rrrr rrrr}", "\\hline",
    latex_row(c("", paste0("\\multicolumn{8}{c}{", DATASET_LABELS, "}"))),
    "\\cmidrule(lr){2-9} \\cmidrule(lr){10-17} \\cmidrule(lr){18-25}",
    latex_row(c("", rep(c(merged_cell("TOP rate"), merged_cell("Latency")), length(DATASETS)))),
    "\\cmidrule(lr){2-5} \\cmidrule(lr){6-9} \\cmidrule(lr){10-13} \\cmidrule(lr){14-17} \\cmidrule(lr){18-21} \\cmidrule(lr){22-25}",
    latex_row(c("Predictor", rep(c("$\\beta$", "$SE$", "$z$", "$p$",
                                    "$\\beta$", "$SE$", "$t$", "$p$"), length(DATASETS)))), "\\hline")
  lines <- header
  for (added in DISPLAY_MODELS) {
    lines <- c(lines, model_panel(added, unname(MODEL_LABELS[[added]]), coefs, summaries),
               "\\hline")
  }
  for (added in DISPLAY_MODELS) {
    lines <- c(lines, section_title(paste0("Model comparison: Base vs.\\ ", MODEL_LABELS[[added]])))
    labels <- c(delta_r2_marginal = "$\\Delta R_m^2$", chisq = "LRT $\\chi^2(1)$", p = "$p$")
    for (metric in names(labels)) {
      cells <- unname(labels[metric])
      for (i in seq_len(nrow(COLUMN_KEYS))) {
        row <- one_row(comparisons, COLUMN_KEYS$dataset[i], COLUMN_KEYS$dv[i], added)
        text <- if (metric == "p") fmt_p(row[[metric]]) else fmt_num(
          row[[metric]], if (metric == "delta_r2_marginal") R2_DIGITS else COEFFICIENT_DIGITS)
        cells <- c(cells, merged_cell(text))
      }
      lines <- c(lines, latex_row(cells))
    }
    lines <- c(lines, "\\hline")
  }
  c(lines, "\\end{tabular}")
}

# ---- Main: validate before replacing the manuscript table --------------------
main <- function() {
  coefs <- read_results("coefficients", c("model", "term", "beta", "se", "stat", "p"))
  summaries <- read_results("model_summary", c("model", "r2_marginal",
                                               "n_obs", "n_subjects", "n_items", "converged", "singular", "r2_status", "fit_warnings", "r2_warnings"))
  comparisons <- read_results("model_comparisons", c("base_model", "added_model", "chisq", "df", "p", "n_obs", "delta_r2_marginal"))
  validate_results(coefs, summaries, comparisons)
  lines <- build_table(coefs, summaries, comparisons)
  dir.create(dirname(OUTPUT_FILE), recursive = TRUE, showWarnings = FALSE)
  writeLines(lines, OUTPUT_FILE)
  message("Table written to ", OUTPUT_FILE)
}

if (sys.nframe() == 0L) main()
