# !/usr/bin/env Rscript
# ============================================================================
# table_mixed_effects.R
#
# Purpose: Generate LaTeX table of mixed-effects regression results
#          for the manuscript (TOP rate + writing latency × 3 datasets).
#
# Output:  results/tables/tab_mixed_effects.tex
#
# Usage:   Rscript table_mixed_effects.R
# ============================================================================

library(here)
library(lme4)
library(lmerTest)
library(dplyr)
library(xtable)

# ── Configuration ──────────────────────────────────────────────────────────────

DATA_FILES <- list(
  huang      = here("data", "processed", "huang_trials_with_entropy.csv"),
  wang_small = here("data", "processed", "wang_small_trials_with_entropy.csv"),
  wang_full  = here("data", "processed", "wang_full_trials_with_entropy.csv")
)

OUTPUT_FILE <- here("manuscript", "tables", "tab_mixed_effects_entropy.tex")
dir.create(dirname(OUTPUT_FILE), recursive = TRUE, showWarnings = FALSE)

GLMER_CONTROL <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
LMER_CONTROL  <- lmerControl(optimizer = "bobyqa",  optCtrl = list(maxfun = 2e5))

# Predictor display names (order matches table rows)
PREDICTOR_LABELS <- c(
  "(Intercept)"          = "(Intercept)",
  "log_freq_c"           = "Frequency",
  "aoa_c"                = "Age of acquisition",
  "context_familiarity_c"= "Context familiarity",
  "radical_order_c"      = "Phonetic radical order",
  "regularity_c"         = "Spelling regularity",
  "n_stroke_c"           = "No.\\ of strokes",
  "entropy_c"            = "Entropy"
)

# ── Data preparation ──────────────────────────────────────────────────────────

prepare_data <- function(df, dv = c("top", "rt")) {
  dv <- match.arg(dv)

  if (dv == "top") {
    df <- df %>% filter(as.logical(top_eligible))
  } else {
    df <- df %>% filter(as.logical(rt_eligible), rt <= 10000)
  }

  # Center numeric predictors
  for (v in c("log_freq", "aoa", "context_familiarity",
              "regularity", "n_stroke", "entropy")) {
    if (v %in% names(df))
      df[[paste0(v, "_c")]] <- df[[v]] - mean(df[[v]], na.rm = TRUE)
  }

  # Contrast-code phonetic radical order (±0.5)
  df$radical_order_c <- ifelse(df$phonetic_radical_order == 1, 0.5, -0.5)

  df$subject <- as.factor(df$subject)
  df$item    <- as.factor(df$item)

  # Drop rows with missing predictors
  required <- c("log_freq_c", "aoa_c", "context_familiarity_c",
                "radical_order_c", "regularity_c", "n_stroke_c", "entropy_c")
  if (dv == "rt") required <- c("log_rt", required)
  df <- df %>% filter(if_all(all_of(required), ~ !is.na(.)))

  return(df)
}

# ── Model fitting ─────────────────────────────────────────────────────────────

fit_models <- function(df, dv = c("top", "rt")) {
  dv <- match.arg(dv)

  base_formula <- if (dv == "top") {
    top_binary ~ log_freq_c + aoa_c + context_familiarity_c +
      radical_order_c + regularity_c + n_stroke_c +
      (1 | subject) + (1 | item)
  } else {
    log_rt ~ log_freq_c + aoa_c + context_familiarity_c +
      radical_order_c + regularity_c + n_stroke_c +
      (1 | subject) + (1 | item)
  }

  entropy_formula <- if (dv == "top") {
    top_binary ~ log_freq_c + aoa_c + context_familiarity_c +
      radical_order_c + regularity_c + n_stroke_c +
      entropy_c +
      (1 | subject) + (1 | item)
  } else {
    log_rt ~ log_freq_c + aoa_c + context_familiarity_c +
      radical_order_c + regularity_c + n_stroke_c +
      entropy_c +
      (1 | subject) + (1 | item)
  }

  if (dv == "top") {
    base    <- glmer(base_formula,    data = df, family = binomial, control = GLMER_CONTROL)
    entropy <- glmer(entropy_formula, data = df, family = binomial, control = GLMER_CONTROL)
  } else {
    base    <- lmer(base_formula,    data = df, REML = FALSE, control = LMER_CONTROL)
    entropy <- lmer(entropy_formula, data = df, REML = FALSE, control = LMER_CONTROL)
  }

  return(list(base = base, entropy = entropy))
}

# ── Extract coefficients ──────────────────────────────────────────────────────

extract_coefs <- function(model, dv = c("top", "rt")) {
  dv <- match.arg(dv)
  s <- summary(model)$coefficients

  # Column names differ: glmer has "z value", lmer has "t value"
  stat_col <- if (dv == "top") "z value" else "t value"
  p_col    <- if (dv == "top") "Pr(>|z|)" else "Pr(>|t|)"

  data.frame(
    term = rownames(s),
    beta = s[, "Estimate"],
    se   = s[, "Std. Error"],
    stat = s[, stat_col],
    p    = s[, p_col],
    stringsAsFactors = FALSE,
    row.names = NULL
  )
}

# ── Extract LRT ───────────────────────────────────────────────────────────────

extract_lrt <- function(models) {
  lrt <- anova(models$base, models$entropy)
  list(
    chisq = lrt$Chisq[2],
    p     = lrt$`Pr(>Chisq)`[2]
  )
}

# ── Format helpers ────────────────────────────────────────────────────────────

fmt_num <- function(x, digits = 2) {
  formatC(x, format = "f", digits = digits)
}

fmt_p <- function(p) {
  ifelse(p < .001, "$<$.001",
         paste0(sub("^0", "", formatC(p, format = "f", digits = 3))))
}

fmt_p_bold <- function(p) {
  # Wrap in \textbf{} if significant
  txt <- fmt_p(p)
  ifelse(p < .05, paste0("\\textbf{", txt, "}"), txt)
}

# ── Build the full LaTeX table ────────────────────────────────────────────────

build_latex_table <- function() {

  # ---- Fit all models ----
  cat("Fitting models...\n")
  all_coefs <- list()
  all_lrt   <- list()

  for (dataset in names(DATA_FILES)) {
    cat("  Dataset:", dataset, "\n")
    df <- read.csv(DATA_FILES[[dataset]])

    for (dv in c("top", "rt")) {
      key <- paste0(dataset, "_", dv)
      cat("    DV:", dv, "\n")
      df_prep  <- prepare_data(df, dv)
      models   <- fit_models(df_prep, dv)
      all_coefs[[key]] <- extract_coefs(models$entropy, dv)
      all_lrt[[key]]   <- extract_lrt(models)
    }
  }

  # ---- Define row order ----
  predictor_order <- names(PREDICTOR_LABELS)

  # ---- Build table body ----
  # Column order: Huang(TOP, RT), Wang Small(TOP, RT), Wang Full(TOP, RT)
  col_keys <- c("huang_top", "huang_rt",
                "wang_small_top", "wang_small_rt",
                "wang_full_top", "wang_full_rt")

  lines <- c()

  for (pred in predictor_order) {
    label <- PREDICTOR_LABELS[pred]
    cells <- c(label)

    for (key in col_keys) {
      coef_df <- all_coefs[[key]]
      row <- coef_df[coef_df$term == pred, ]

      if (nrow(row) == 1) {
        cells <- c(cells,
                   fmt_num(row$beta),
                   fmt_num(row$se),
                   fmt_num(row$stat),
                   fmt_p_bold(row$p))
      } else {
        cells <- c(cells, "--", "--", "--", "--")
      }
    }

    lines <- c(lines, paste(cells, collapse = " & ") %+% " \\\\")
  }

  # ---- Build LRT rows ----
  lrt_chisq_cells <- c("$\\Delta\\chi^2(1)$")
  lrt_p_cells     <- c("$p$")

  for (key in col_keys) {
    lrt <- all_lrt[[key]]
    lrt_chisq_cells <- c(lrt_chisq_cells,
                         paste0("\\multicolumn{4}{c}{", fmt_num(lrt$chisq), "}"))
    lrt_p_cells <- c(lrt_p_cells,
                     paste0("\\multicolumn{4}{c}{", fmt_p_bold(lrt$p), "}"))
  }

  lrt_line1 <- paste(lrt_chisq_cells, collapse = " & ") %+% " \\\\"
  lrt_line2 <- paste(lrt_p_cells, collapse = " & ") %+% " \\\\"

  # ---- Assemble full LaTeX ----
  # Determine stat label for each DV
  tex <- c(
    "\\begin{tabular}{l rrrr rrrr rrrr rrrr rrrr rrrr}",
    "\\hline",
    " & \\multicolumn{8}{c}{Huang} & \\multicolumn{8}{c}{Wang Small} & \\multicolumn{8}{c}{Wang Full} \\\\",
    "\\cmidrule(lr){2-9} \\cmidrule(lr){10-17} \\cmidrule(lr){18-25}",
    " & \\multicolumn{4}{c}{TOP rate} & \\multicolumn{4}{c}{Latency}",
    " & \\multicolumn{4}{c}{TOP rate} & \\multicolumn{4}{c}{Latency}",
    " & \\multicolumn{4}{c}{TOP rate} & \\multicolumn{4}{c}{Latency} \\\\",
    "\\cmidrule(lr){2-5}   \\cmidrule(lr){6-9}",
    "\\cmidrule(lr){10-13} \\cmidrule(lr){14-17}",
    "\\cmidrule(lr){18-21} \\cmidrule(lr){22-25}",
    "Predictor",
    "  & $\\beta$ & $SE$ & $z$ & $p$",
    "  & $\\beta$ & $SE$ & $t$ & $p$",
    "  & $\\beta$ & $SE$ & $z$ & $p$",
    "  & $\\beta$ & $SE$ & $t$ & $p$",
    "  & $\\beta$ & $SE$ & $z$ & $p$",
    "  & $\\beta$ & $SE$ & $t$ & $p$ \\\\",
    "\\hline",
    lines,
    "\\hline",
    "\\multicolumn{25}{l}{\\textit{Model comparison (LRT: Base vs.\\ Entropy model)}} \\\\[2pt]",
    lrt_line1,
    lrt_line2,
    "\\hline",
    "\\end{tabular}"
  )

  return(tex)
}

# Paste operator for convenience
`%+%` <- function(a, b) paste0(a, b)

# ── Main ──────────────────────────────────────────────────────────────────────

cat("=== Generating manuscript table: Mixed-effects results ===\n\n")
tex_lines <- build_latex_table()
writeLines(tex_lines, OUTPUT_FILE)
cat("\n✓ Table written to:", OUTPUT_FILE, "\n")
