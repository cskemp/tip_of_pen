#!/usr/bin/env Rscript
# Report lexical and entropy mixed-effects models of human retrieval difficulty.
# Run from the repository root: Rscript manuscript/tables/tab_mixed_effect_entropy.R
# First run analysis/mixed_effects_entropy/01_fit_models.R.
# Reads its CSV summaries only; writes a tabular environment (requires booktabs).
# This script never reads trial data or fits models. Captions remain in LaTeX.

# ---- Configuration ----------------------------------------------------------
if (!requireNamespace("here", quietly = TRUE)) {
  stop("Missing R package: here. Install it before running; nothing was installed.")
}
INPUT_DIR <- here::here("analysis", "mixed_effects_entropy", "output")
OUTPUT_FILE <- here::here("manuscript", "tables", "tab_mixed_effects_entropy.tex")
DATASETS <- c("huang", "wang_small", "wang_full")
DATASET_LABELS <- c("Huang", "Wang Small", "Wang Full")
OUTCOMES <- c("top", "rt")
MODELS <- c("base", "entropy")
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
  "n_stroke_c" = "No.\\ of strokes", "entropy_c" = "Entropy")
COLUMN_KEYS <- data.frame(dataset = rep(DATASETS, each = length(OUTCOMES)),
                          dv = rep(OUTCOMES, times = length(DATASETS)))

# ---- Read and validate saved results ----------------------------------------
read_results <- function(name, required) {
  path <- file.path(INPUT_DIR, paste0(name, ".csv"))
  if (!file.exists(path)) stop("Missing results: ", path,
    ". Run analysis/mixed_effects_entropy/01_fit_models.R first; no models were fitted.")
  x <- read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
  missing <- setdiff(c("run_id", "dataset", "dv", required), names(x))
  if (length(missing)) stop(name, " is missing columns: ", paste(missing, collapse = ", "))
  x
}

one_row <- function(x, dataset, dv, model_name = NULL, term = NULL) {
  keep <- x$dataset == dataset & x$dv == dv
  if (!is.null(model_name)) keep <- keep & x$model == model_name
  if (!is.null(term)) keep <- keep & x$term == term
  row <- x[which(keep), , drop = FALSE]
  if (nrow(row) != 1L) stop("Expected one result row for ",
    paste(c(dataset, dv, model_name, term), collapse = " / "), "; found ", nrow(row), ".")
  row
}

validate_results <- function(coefs, summaries, comparisons) {
  runs <- unique(c(coefs$run_id, summaries$run_id, comparisons$run_id))
  if (length(runs) != 1L || anyNA(runs) || !nzchar(runs)) {
    stop("CSV files must come from one complete analysis run.")
  }
  if (nrow(coefs) != 90L || nrow(summaries) != 12L || nrow(comparisons) != 6L) {
    stop("Incomplete or unexpected results: expected 90 coefficient, 12 model, and 6 comparison rows.")
  }
  for (i in seq_len(nrow(COLUMN_KEYS))) {
    dataset <- COLUMN_KEYS$dataset[i]
    dv <- COLUMN_KEYS$dv[i]
    for (model_name in MODELS) {
      one_row(summaries, dataset, dv, model_name)
      terms <- names(PREDICTOR_LABELS)
      if (model_name == "base") terms <- setdiff(terms, "entropy_c")
      for (term in terms) one_row(coefs, dataset, dv, model_name, term)
    }
    base <- one_row(summaries, dataset, dv, "base")
    entropy <- one_row(summaries, dataset, dv, "entropy")
    comparison <- one_row(comparisons, dataset, dv)
    if (anyNA(c(base$n_obs, entropy$n_obs, comparison$n_obs, comparison$df)) ||
        base$n_obs != entropy$n_obs || base$n_obs != comparison$n_obs || comparison$df != 1) {
      stop("Invalid sample counts or LRT degrees of freedom for ", dataset, " / ", dv)
    }
    expected_delta <- entropy$r2_marginal - base$r2_marginal
    if (!isTRUE(all.equal(comparison$delta_r2_marginal, expected_delta, tolerance = 1e-12))) {
      stop("Inconsistent marginal R2 difference for ", dataset, " / ", dv)
    }
  }
  if (anyNA(summaries$r2_marginal)) {
    warning("Unavailable R2 values will be shown as NA. Inspect model_summary.csv before manuscript use.")
  }
  if (any(summaries$singular %in% TRUE) || any(!summaries$converged, na.rm = TRUE) ||
      anyNA(summaries$converged)) {
    warning("Model diagnostics require review; inspect model_summary.csv.")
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

# ---- Assemble the three table sections --------------------------------------
model_panel <- function(model_name, title, coefs, summaries) {
  lines <- section_title(title)
  terms <- names(PREDICTOR_LABELS)
  if (model_name == "base") terms <- setdiff(terms, "entropy_c")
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
  comparison_lines <- section_title("Model comparison: Base vs.\\ Base + entropy")
  labels <- c(delta_r2_marginal = "$\\Delta R_m^2$", chisq = "LRT $\\chi^2(1)$", p = "$p$")
  for (metric in names(labels)) {
    cells <- unname(labels[metric])
    for (i in seq_len(nrow(COLUMN_KEYS))) {
      row <- one_row(comparisons, COLUMN_KEYS$dataset[i], COLUMN_KEYS$dv[i])
      text <- if (metric == "p") fmt_p(row[[metric]]) else fmt_num(
        row[[metric]], if (metric == "delta_r2_marginal") R2_DIGITS else COEFFICIENT_DIGITS)
      cells <- c(cells, merged_cell(text))
    }
    comparison_lines <- c(comparison_lines, latex_row(cells))
  }
  c(header, model_panel("base", "Base model", coefs, summaries), "\\hline",
    model_panel("entropy", "Base + entropy model", coefs, summaries), "\\hline",
    comparison_lines, "\\hline", "\\end{tabular}")
}

# ---- Main: validate before replacing the manuscript table --------------------
main <- function() {
  coefs <- read_results("coefficients", c("model", "term", "beta", "se", "stat", "p"))
  summaries <- read_results("model_summary", c("model", "r2_marginal",
                                               "n_obs", "converged", "singular"))
  comparisons <- read_results("model_comparisons", c("chisq", "df", "p", "n_obs", "delta_r2_marginal"))
  validate_results(coefs, summaries, comparisons)
  lines <- build_table(coefs, summaries, comparisons)
  dir.create(dirname(OUTPUT_FILE), recursive = TRUE, showWarnings = FALSE)
  writeLines(lines, OUTPUT_FILE)
  message("Table written to ", OUTPUT_FILE)
}

main()
