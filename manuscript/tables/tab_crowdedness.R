#!/usr/bin/env Rscript
# Report complete lexical, crowdedness, and entropy models of retrieval difficulty.
# Run from the repository root: Rscript manuscript/tables/tab_crowdedness.R
# First run analysis/crowdedness_analysis/06_fit_models.R.
# Reads saved CSV summaries only; writes separate raw/freq tables (tabular, booktabs).
# This script never reads trial data or fits models. Captions remain in LaTeX.

# ---- Configuration ----------------------------------------------------------
if (!requireNamespace("here", quietly = TRUE)) {
  stop("Missing R package: here. Install it before running; nothing was installed.")
}
INPUT_DIR <- here::here("analysis", "crowdedness_analysis", "output")
OUTPUT_FILES <- c(
  raw = here::here("manuscript", "tables", "tab_crowdedness_raw.tex"),
  freq = here::here("manuscript", "tables", "tab_crowdedness_freq.tex"))
DATASETS <- c("huang", "wang_small", "wang_full")
DATASET_LABELS <- c("Huang", "Wang Small", "Wang Full")
OUTCOMES <- c("top", "rt")
MODELS <- c("base", "crowd", "crowd_ent")
MODEL_LABELS <- c(base = "Base model", crowd = "Crowdedness model",
                  crowd_ent = "Crowdedness + entropy model")
CROWD_TYPES <- c("raw", "freq")
CROWD_LABELS <- c(raw = "Raw crowdedness",
                  freq = "Frequency-weighted crowdedness")
COMPARISONS <- data.frame(base_model = c("base", "crowd"),
                          added_model = c("crowd", "crowd_ent"), df = c(3L, 1L))
DELTA_TOLERANCE <- 1e-12  # Absolute R2 units; CSV round trips lose tiny floating-point digits.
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
  "n_stroke_c" = "No.\\ of strokes", "log_type_frequency_z" = "Type frequency",
  "log_sem_crowdedness_z" = "Sem.\\ crowdedness",
  "log_sound_crowdedness_z" = "Sound crowdedness",
  "log_sem_crowdedness_z:log_sound_crowdedness_z" = "Sem.\\ $\\times$ Sound",
  "entropy_c" = "Entropy")
COLUMN_KEYS <- data.frame(dataset = rep(DATASETS, each = length(OUTCOMES)),
                          dv = rep(OUTCOMES, times = length(DATASETS)))

# ---- Read and validate a complete, consistent analysis run -------------------
read_results <- function(name, required) {
  path <- file.path(INPUT_DIR, paste0(name, ".csv"))
  if (!file.exists(path)) stop("Missing results: ", path,
    ". Run analysis/crowdedness_analysis/06_fit_models.R first; no models were fitted.")
  x <- read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
  missing <- setdiff(c("run_id", "dataset", "dv", "crowd_type", required), names(x))
  if (length(missing)) stop(name, " is missing columns: ", paste(missing, collapse = ", "))
  x
}

one_row <- function(x, dataset, dv, crowd_type, model_name = NULL,
                    term = NULL, base_model = NULL, added_model = NULL) {
  keep <- x$dataset == dataset & x$dv == dv & x$crowd_type == crowd_type
  if (!is.null(model_name)) keep <- keep & x$model == model_name
  if (!is.null(term)) keep <- keep & x$term == term
  if (!is.null(base_model)) keep <- keep & x$base_model == base_model
  if (!is.null(added_model)) keep <- keep & x$added_model == added_model
  row <- x[which(keep), , drop = FALSE]
  if (nrow(row) != 1L) stop("Expected one result row for ",
    paste(c(dataset, dv, crowd_type, model_name, term, base_model, added_model), collapse = " / "),
    "; found ", nrow(row), ".")
  row
}

model_terms <- function(model_name) {
  terms <- names(PREDICTOR_LABELS)
  if (model_name != "crowd_ent") terms <- setdiff(terms, "entropy_c")
  if (model_name == "base") terms <- terms[!grepl("crowdedness", terms)]
  terms
}

validate_results <- function(coefs, summaries, comparisons) {
  runs <- unique(c(coefs$run_id, summaries$run_id, comparisons$run_id))
  if (length(runs) != 1L || anyNA(runs) || !nzchar(runs)) {
    stop("CSV files must come from one complete analysis run.")
  }
  # Match the completion marker and latest input manifest, including after failed reruns.
  marker <- file.path(INPUT_DIR, "completed_run.txt")
  manifest_path <- file.path(INPUT_DIR, "input_manifest.csv")
  if (!file.exists(marker) || !file.exists(manifest_path)) stop("Missing completion marker or input manifest.")
  completed <- readLines(marker, warn = FALSE)
  manifest <- read.csv(manifest_path, stringsAsFactors = FALSE)
  if (!identical(completed, as.character(runs)) ||
      !all(c("run_id", "dataset") %in% names(manifest)) ||
      nrow(manifest) != length(DATASETS) || anyNA(manifest$run_id) ||
      any(manifest$run_id != runs) || !setequal(manifest$dataset, DATASETS)) {
    stop("Results do not match the latest complete analysis run. Inspect diagnostics.log.")
  }
  groups <- nrow(COLUMN_KEYS) * length(CROWD_TYPES)
  expected_coefs <- groups * sum(vapply(MODELS, function(m) length(model_terms(m)), integer(1)))
  if (nrow(coefs) != expected_coefs || nrow(summaries) != groups * length(MODELS) ||
      nrow(comparisons) != groups * nrow(COMPARISONS)) stop("Incomplete or unexpected result row counts.")
  for (crowd_type in CROWD_TYPES) {
    for (i in seq_len(nrow(COLUMN_KEYS))) {
      dataset <- COLUMN_KEYS$dataset[i]
      dv <- COLUMN_KEYS$dv[i]
      for (model_name in MODELS) {
        one_row(summaries, dataset, dv, crowd_type, model_name)
        for (term in model_terms(model_name)) one_row(coefs, dataset, dv, crowd_type, model_name, term)
      }
      for (j in seq_len(nrow(COMPARISONS))) {
        small <- COMPARISONS$base_model[j]
        large <- COMPARISONS$added_model[j]
        base <- one_row(summaries, dataset, dv, crowd_type, small)
        added <- one_row(summaries, dataset, dv, crowd_type, large)
        comparison <- one_row(comparisons, dataset, dv, crowd_type, base_model = small, added_model = large)
        if (anyNA(c(base$n_obs, added$n_obs, comparison$n_obs, comparison$df)) ||
            base$n_obs <= 0 || base$n_obs != added$n_obs || base$n_obs != comparison$n_obs ||
            comparison$df != COMPARISONS$df[j]) stop("Invalid sample counts or LRT degrees of freedom.")
        expected_delta <- added$r2_marginal - base$r2_marginal
        # Compare absolute error: relative error exaggerates rounding near zero.
        if (!isTRUE(all.equal(as.numeric(comparison$delta_r2_marginal),
                              as.numeric(expected_delta), tolerance = DELTA_TOLERANCE,
                              scale = 1))) {
          stop("Inconsistent marginal R2 difference: ", dataset, " / ", dv, " / ", crowd_type)
        }
      }
    }
  }
  if (any(!is.finite(summaries$r2_marginal))) {
    warning("Unavailable R2 values will be shown as NA. Inspect model_summary.csv before manuscript use.")
  }
  if (any(summaries$singular %in% TRUE) || any(!summaries$converged, na.rm = TRUE) ||
      anyNA(summaries$converged) || anyNA(summaries$r2_status) || any(summaries$r2_status != "ok")) {
    warning("Model diagnostics require review; inspect model_summary.csv.")
  }
}

# ---- Display formatting: raw CSV values remain unchanged --------------------
fmt_num <- function(x, digits = COEFFICIENT_DIGITS) {
  rounded <- round(x, digits)
  rounded[is.finite(rounded) & rounded == 0] <- 0
  ifelse(is.finite(rounded), formatC(rounded, format = "f", digits = digits), MISSING_VALUE)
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

# ---- Assemble model and comparison sections ---------------------------------
model_panel <- function(crowd_type, model_name, coefs, summaries) {
  lines <- section_title(MODEL_LABELS[[model_name]])
  terms <- model_terms(model_name)
  for (term in terms) {
    cells <- unname(PREDICTOR_LABELS[term])
    for (i in seq_len(nrow(COLUMN_KEYS))) {
      row <- one_row(coefs, COLUMN_KEYS$dataset[i], COLUMN_KEYS$dv[i], crowd_type, model_name, term)
      cells <- c(cells, fmt_num(row$beta), fmt_num(row$se), fmt_num(row$stat), fmt_p(row$p))
    }
    lines <- c(lines, latex_row(cells))
  }
  cells <- "Marginal $R^2$"
  for (i in seq_len(nrow(COLUMN_KEYS))) {
    row <- one_row(summaries, COLUMN_KEYS$dataset[i], COLUMN_KEYS$dv[i], crowd_type, model_name)
    cells <- c(cells, merged_cell(fmt_num(row$r2_marginal, R2_DIGITS)))
  }
  c(lines, latex_row(cells))
}

comparison_panel <- function(crowd_type, comparison_index, comparisons) {
  small <- COMPARISONS$base_model[comparison_index]
  large <- COMPARISONS$added_model[comparison_index]
  lines <- section_title(paste("Model comparison:", MODEL_LABELS[[small]], "vs.", MODEL_LABELS[[large]]))
  labels <- c(delta_r2_marginal = "$\\Delta R_m^2$",
    chisq = paste0("LRT $\\chi^2(", COMPARISONS$df[comparison_index], ")$"), p = "$p$")
  for (metric in names(labels)) {
    cells <- unname(labels[metric])
    for (i in seq_len(nrow(COLUMN_KEYS))) {
      row <- one_row(comparisons, COLUMN_KEYS$dataset[i], COLUMN_KEYS$dv[i], crowd_type,
                     base_model = small, added_model = large)
      text <- if (metric == "p") fmt_p(row[[metric]]) else fmt_num(row[[metric]],
        if (metric == "delta_r2_marginal") R2_DIGITS else COEFFICIENT_DIGITS)
      cells <- c(cells, merged_cell(text))
    }
    lines <- c(lines, latex_row(cells))
  }
  lines
}

build_table <- function(crowd_type, coefs, summaries, comparisons) {
  header <- c("\\begin{tabular}{l rrrr rrrr rrrr rrrr rrrr rrrr}", "\\hline",
    latex_row(c("", paste0("\\multicolumn{8}{c}{", DATASET_LABELS, "}"))),
    "\\cmidrule(lr){2-9} \\cmidrule(lr){10-17} \\cmidrule(lr){18-25}",
    latex_row(c("", rep(c(merged_cell("TOP rate"), merged_cell("Latency")), length(DATASETS)))),
    "\\cmidrule(lr){2-5} \\cmidrule(lr){6-9} \\cmidrule(lr){10-13} \\cmidrule(lr){14-17} \\cmidrule(lr){18-21} \\cmidrule(lr){22-25}",
    latex_row(c("Predictor", rep(c("$\\beta$", "$SE$", "$z$", "$p$",
                                    "$\\beta$", "$SE$", "$t$", "$p$"), length(DATASETS)))), "\\hline")
  lines <- c(header, section_title(CROWD_LABELS[[crowd_type]]))
  for (model_name in MODELS) {
    lines <- c(lines, model_panel(crowd_type, model_name, coefs, summaries), "\\hline")
  }
  for (j in seq_len(nrow(COMPARISONS))) {
    lines <- c(lines, comparison_panel(crowd_type, j, comparisons), "\\hline")
  }
  c(lines, "\\end{tabular}")
}

# ---- Main: validate all results before replacing the manuscript table --------
main <- function() {
  coefs <- read_results("coefficients", c("model", "term", "beta", "se", "stat", "p"))
  summaries <- read_results("model_summary", c("model", "r2_marginal", "r2_status",
                                               "n_obs", "converged", "singular"))
  comparisons <- read_results("model_comparisons", c("base_model", "added_model",
    "chisq", "df", "p", "n_obs", "delta_r2_marginal"))
  validate_results(coefs, summaries, comparisons)
  for (crowd_type in CROWD_TYPES) {
    lines <- build_table(crowd_type, coefs, summaries, comparisons)
    output_file <- OUTPUT_FILES[[crowd_type]]
    dir.create(dirname(output_file), recursive = TRUE, showWarnings = FALSE)
    writeLines(lines, output_file)
    message("Table written to ", output_file)
  }
}

main()
