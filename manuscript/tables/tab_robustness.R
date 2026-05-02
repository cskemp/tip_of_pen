#!/usr/bin/env Rscript
# ============================================================================
# table_robustness.R
#
# Purpose: Generate LaTeX table of robustness check results using the
#          RT-selected optimal model (hidden=24, epoch 17).
#          Same structure as table_mixed_effects.R but uses entropy_rt.
#
# Output:  results/tables/tab_robustness.tex  (tabular only)
#
# Usage:   Rscript table_robustness.R
# ============================================================================

library(here)
library(lme4)
library(lmerTest)
library(dplyr)

# ── Configuration ──────────────────────────────────────────────────────────────

DATA_FILES <- list(
  huang      = here("data", "processed", "huang_trials.csv"),
  wang_small = here("data", "processed", "wang_small_trials.csv"),
  wang_full  = here("data", "processed", "wang_full_trials.csv")
)

OUTPUT_FILE <- here("manuscript", "tables", "tab_robustness.tex")
dir.create(dirname(OUTPUT_FILE), recursive = TRUE, showWarnings = FALSE)

GLMER_CONTROL <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
LMER_CONTROL  <- lmerControl(optimizer = "bobyqa",  optCtrl = list(maxfun = 2e5))

# ── KEY DIFFERENCE from table_mixed_effects.R ──
# This uses entropy_rt (from the RT-selected optimal model)
# instead of entropy (from the TOP-selected optimal model).
ENTROPY_VAR <- "entropy_rt"

PREDICTOR_LABELS <- c(
  "(Intercept)"          = "(Intercept)",
  "log_freq_c"           = "Frequency",
  "aoa_c"                = "Age of acquisition",
  "context_familiarity_c"= "Context familiarity",
  "radical_order_c"      = "Phonetic radical order",
  "regularity_c"         = "Spelling regularity",
  "n_stroke_c"           = "No.\\ of strokes",
  "entropy_rt_c"         = "Entropy"
)

# ── Data preparation ──────────────────────────────────────────────────────────

prepare_data <- function(df, dv = c("top", "rt")) {
  dv <- match.arg(dv)

  if (dv == "top") {
    df <- df %>% filter(as.logical(top_eligible))
  } else {
    df <- df %>% filter(as.logical(rt_eligible), rt <= 10000)
  }

  # Center numeric predictors (using entropy_rt instead of entropy)
  for (v in c("log_freq", "aoa", "context_familiarity",
              "regularity", "n_stroke", ENTROPY_VAR)) {
    if (v %in% names(df))
      df[[paste0(v, "_c")]] <- df[[v]] - mean(df[[v]], na.rm = TRUE)
  }

  df$radical_order_c <- ifelse(df$phonetic_radical_order == 1, 0.5, -0.5)
  df$subject <- as.factor(df$subject)
  df$item    <- as.factor(df$item)

  entropy_c_var <- paste0(ENTROPY_VAR, "_c")
  required <- c("log_freq_c", "aoa_c", "context_familiarity_c",
                "radical_order_c", "regularity_c", "n_stroke_c", entropy_c_var)
  if (dv == "rt") required <- c("log_rt", required)
  df <- df %>% filter(if_all(all_of(required), ~ !is.na(.)))

  return(df)
}

# ── Model fitting ─────────────────────────────────────────────────────────────

fit_models <- function(df, dv = c("top", "rt")) {
  dv <- match.arg(dv)
  entropy_c_var <- as.name(paste0(ENTROPY_VAR, "_c"))

  if (dv == "top") {
    base <- glmer(
      top_binary ~ log_freq_c + aoa_c + context_familiarity_c +
        radical_order_c + regularity_c + n_stroke_c +
        (1 | subject) + (1 | item),
      data = df, family = binomial, control = GLMER_CONTROL)

    entropy_model <- glmer(
      substitute(
        top_binary ~ log_freq_c + aoa_c + context_familiarity_c +
          radical_order_c + regularity_c + n_stroke_c + EV +
          (1 | subject) + (1 | item),
        list(EV = entropy_c_var)),
      data = df, family = binomial, control = GLMER_CONTROL)
  } else {
    base <- lmer(
      log_rt ~ log_freq_c + aoa_c + context_familiarity_c +
        radical_order_c + regularity_c + n_stroke_c +
        (1 | subject) + (1 | item),
      data = df, REML = FALSE, control = LMER_CONTROL)

    entropy_model <- lmer(
      substitute(
        log_rt ~ log_freq_c + aoa_c + context_familiarity_c +
          radical_order_c + regularity_c + n_stroke_c + EV +
          (1 | subject) + (1 | item),
        list(EV = entropy_c_var)),
      data = df, REML = FALSE, control = LMER_CONTROL)
  }

  return(list(base = base, entropy = entropy_model))
}

# ── Extract coefficients ──────────────────────────────────────────────────────

extract_coefs <- function(model, dv = c("top", "rt")) {
  dv <- match.arg(dv)
  s <- summary(model)$coefficients
  stat_col <- if (dv == "top") "z value" else "t value"
  p_col    <- if (dv == "top") "Pr(>|z|)" else "Pr(>|t|)"

  data.frame(
    term = rownames(s),
    beta = s[, "Estimate"],
    se   = s[, "Std. Error"],
    stat = s[, stat_col],
    p    = s[, p_col],
    stringsAsFactors = FALSE, row.names = NULL
  )
}

extract_lrt <- function(models) {
  lrt <- anova(models$base, models$entropy)
  list(chisq = lrt$Chisq[2], p = lrt$`Pr(>Chisq)`[2])
}

# ── Format helpers ────────────────────────────────────────────────────────────

`%+%` <- function(a, b) paste0(a, b)
fmt_num <- function(x, digits = 2) formatC(x, format = "f", digits = digits)
fmt_p <- function(p) ifelse(p < .001, "$<$.001",
                            sub("^0", "", formatC(p, format = "f", digits = 3)))
fmt_p_bold <- function(p) {
  txt <- fmt_p(p)
  ifelse(p < .05, paste0("\\textbf{", txt, "}"), txt)
}

# ── Build LaTeX (tabular only) ────────────────────────────────────────────────

build_latex_table <- function() {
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

  predictor_order <- names(PREDICTOR_LABELS)
  col_keys <- c("huang_top", "huang_rt",
                "wang_small_top", "wang_small_rt",
                "wang_full_top", "wang_full_rt")

  # ---- Coefficient rows ----
  lines <- c()
  for (pred in predictor_order) {
    label <- PREDICTOR_LABELS[pred]
    cells <- c(label)
    for (key in col_keys) {
      row <- all_coefs[[key]][all_coefs[[key]]$term == pred, ]
      if (nrow(row) == 1) {
        cells <- c(cells, fmt_num(row$beta), fmt_num(row$se),
                   fmt_num(row$stat), fmt_p_bold(row$p))
      } else {
        cells <- c(cells, "--", "--", "--", "--")
      }
    }
    lines <- c(lines, paste(cells, collapse = " & ") %+% " \\\\")
  }

  # ---- LRT rows ----
  lrt_chisq_cells <- c("$\\Delta\\chi^2(1)$")
  lrt_p_cells     <- c("$p$")
  for (key in col_keys) {
    lrt <- all_lrt[[key]]
    lrt_chisq_cells <- c(lrt_chisq_cells,
                         paste0("\\multicolumn{4}{c}{", fmt_num(lrt$chisq), "}"))
    lrt_p_cells <- c(lrt_p_cells,
                     paste0("\\multicolumn{4}{c}{", fmt_p_bold(lrt$p), "}"))
  }

  # ---- Assemble ----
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
    paste(lrt_chisq_cells, collapse = " & ") %+% " \\\\",
    paste(lrt_p_cells, collapse = " & ") %+% " \\\\",
    "\\hline",
    "\\end{tabular}"
  )

  return(tex)
}

# ── Main ──────────────────────────────────────────────────────────────────────

cat("=== Generating manuscript table: Robustness check ===\n\n")
tex_lines <- build_latex_table()
writeLines(tex_lines, OUTPUT_FILE)
cat("\n✓ Table written to:", OUTPUT_FILE, "\n")
