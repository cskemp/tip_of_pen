#!/usr/bin/env Rscript
# Check saved-result validation and LaTeX formatting without fitting models.
# Run from the repository root with Rscript --vanilla.

# ---- Configuration ----------------------------------------------------------
source("manuscript/tables/tab_mixed_effects_logit_measures.R", encoding = "UTF-8")

# ---- Load completed summaries and validate their full model grid -------------
coefs <- read_results("coefficients", c("model", "term", "beta", "se", "stat", "p"))
summaries <- read_results("model_summary", c("model", "r2_marginal", "n_obs",
  "n_subjects", "n_items", "converged", "singular", "r2_status", "fit_warnings", "r2_warnings"))
comparisons <- read_results("model_comparisons", c("base_model", "added_model",
  "chisq", "df", "p", "n_obs", "delta_r2_marginal"))
validate_results(coefs, summaries, comparisons)

# ---- Reject incomplete, mixed, duplicated or inconsistent saved results ------
expect_error <- function(expression) {
  failed <- inherits(tryCatch({ force(expression); NULL }, error = identity), "error")
  if (!failed) stop("Invalid results were accepted")
}
expect_error(validate_results(coefs[-1, ], summaries, comparisons))
bad <- coefs
bad[1, ] <- bad[2, ]
expect_error(validate_results(bad, summaries, comparisons))
bad <- coefs
bad$run_id[1] <- "different-run"
expect_error(validate_results(bad, summaries, comparisons))
bad <- comparisons
bad$df[1] <- 2
expect_error(validate_results(coefs, summaries, bad))
bad <- comparisons
bad$n_obs[1] <- bad$n_obs[1] - 1
expect_error(validate_results(coefs, summaries, bad))
bad <- comparisons
bad$delta_r2_marginal[1] <- bad$delta_r2_marginal[1] + .01
expect_error(validate_results(coefs, summaries, bad))
bad <- coefs
bad$beta[1] <- Inf
expect_error(validate_results(bad, summaries, comparisons))

# ---- Check unrounded significance and signed, near-zero R2 differences -------
stopifnot(grepl("textbf", fmt_p(.0499)), !grepl("textbf", fmt_p(.0501)),
          grepl("<", fmt_p(.0009), fixed = TRUE),
          !grepl("<", fmt_p(.001), fixed = TRUE),
          startsWith(fmt_num(-.000006, R2_DIGITS), "-"))
near_zero <- comparisons
near_zero_summaries <- summaries
key <- near_zero[1, ]
base <- one_row(near_zero_summaries, key$dataset, key$dv, "base")
index <- with(near_zero_summaries,
  dataset == key$dataset & dv == key$dv & model == key$added_model)
near_zero_summaries$r2_marginal[index] <- base$r2_marginal - 1e-8
near_zero$delta_r2_marginal[1] <- -1e-8 + 1e-15
validate_results(coefs, near_zero_summaries, near_zero)

# ---- Verify all coefficient cells against their saved model rows -------------
for (model_name in names(ADDED_TERMS)) {
  panel <- model_panel(model_name, MODEL_LABELS[[model_name]], coefs, summaries)
  for (term_index in seq_along(model_terms(model_name))) {
    term <- model_terms(model_name)[term_index]
    expected <- unname(PREDICTOR_LABELS[term])
    for (column_index in seq_len(nrow(COLUMN_KEYS))) {
      row <- one_row(coefs, COLUMN_KEYS$dataset[column_index],
                     COLUMN_KEYS$dv[column_index], model_name, term)
      expected <- c(expected, fmt_num(row$beta), fmt_num(row$se),
                    fmt_num(row$stat), fmt_p(row$p))
    }
    stopifnot(identical(panel[term_index + 1L], latex_row(expected)))
  }
}
table <- build_table(coefs, summaries, comparisons)
stopifnot(sum(grepl("Model comparison:", table, fixed = TRUE)) == 2L,
          sum(grepl("Marginal $R^2$", table, fixed = TRUE)) == 2L,
          !any(grepl("Base + Target logit", table, fixed = TRUE)),
          !any(grepl("\\begin{table}", table, fixed = TRUE)),
          !any(grepl("\\caption", table, fixed = TRUE)),
          identical(unname(tail(table, 1)), "\\end{tabular}"))
message("Table validation, formatting, and saved coefficient checks passed.")
