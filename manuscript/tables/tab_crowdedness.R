#!/usr/bin/env Rscript
# ============================================================================
# table_crowdedness.R
#
# Purpose: Generate LaTeX table of crowdedness analysis results.
#          Two panels: raw crowdedness and frequency-weighted crowdedness.
#          For each: base model, crowdedness model, and crowdedness + entropy model,
#          showing type frequency in the base model and only crowdedness-related
#          predictors in the crowdedness models.
#
# Prerequisite: Run merge_crowdedness_freq.py first so that trial data
#               contains log_sem_crowdedness_freq etc.
#
# Output:  results/tables/tab_crowdedness.tex  (tabular only)
#
# Usage:   Rscript table_crowdedness.R
# ============================================================================

library(here)
library(lme4)
library(lmerTest)
library(dplyr)

# ── Configuration ──────────────────────────────────────────────────────────────

DATA_FILES <- list(
  huang      = here("data", "processed", "huang_trials_with_entropy_crowdedness.csv"),
  wang_small = here("data", "processed", "wang_small_trials_with_entropy_crowdedness.csv"),
  wang_full  = here("data", "processed", "wang_full_trials_with_entropy_crowdedness.csv")
)

OUTPUT_FILE <- here("manuscript", "tables", "tab_crowdedness.tex")
dir.create(dirname(OUTPUT_FILE), recursive = TRUE, showWarnings = FALSE)

GLMER_CONTROL <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
LMER_CONTROL  <- lmerControl(optimizer = "bobyqa",  optCtrl = list(maxfun = 2e5))

# ── Data preparation ──────────────────────────────────────────────────────────

prepare_data <- function(trial_file, dv = c("top", "rt"),
                         crowd_type = c("raw", "freq")) {
  dv <- match.arg(dv)
  crowd_type <- match.arg(crowd_type)

  df <- read.csv(trial_file)

  if (dv == "top") {
    df <- df %>% filter(as.logical(top_eligible))
  } else {
    df <- df %>% filter(as.logical(rt_eligible), rt <= 10000)
  }

  # For freq-weighted: overwrite standard crowdedness columns with _freq versions
  if (crowd_type == "freq") {
    df <- df %>%
      mutate(log_sem_crowdedness   = log_sem_crowdedness_freq,
             log_sound_crowdedness = log_sound_crowdedness_freq)
  }

  # Center numeric predictors
  for (v in c("log_freq", "aoa", "context_familiarity",
              "regularity", "n_stroke", "entropy")) {
    if (v %in% names(df))
      df[[paste0(v, "_c")]] <- df[[v]] - mean(df[[v]], na.rm = TRUE)
  }

  # Z-score crowdedness and type_frequency
  for (v in c("log_sem_crowdedness", "log_sound_crowdedness", "log_type_frequency")) {
    if (v %in% names(df))
      df[[paste0(v, "_z")]] <- as.numeric(scale(df[[v]]))
  }

  df$radical_order_c <- ifelse(df$phonetic_radical_order == 1, 0.5, -0.5)
  df$subject <- as.factor(df$subject)
  df$item    <- as.factor(df$item)

  # Complete cases
  required <- c("log_freq_c", "aoa_c", "context_familiarity_c",
                "radical_order_c", "regularity_c", "n_stroke_c",
                "entropy_c",
                "log_type_frequency_z", "log_sem_crowdedness_z",
                "log_sound_crowdedness_z")
  if (dv == "rt") required <- c("log_rt", required)
  df <- df %>% filter(if_all(all_of(required), ~ !is.na(.)))

  return(df)
}

# ── Model fitting ─────────────────────────────────────────────────────────────

fit_crowdedness_models <- function(df, dv = c("top", "rt")) {
  dv <- match.arg(dv)

  # Base model includes traditional lexical predictors plus type frequency.
  # The crowdedness model then adds only the three crowdedness-related terms:
  # semantic crowdedness, sound crowdedness, and their interaction.
  base_rhs <- "log_freq_c + aoa_c + context_familiarity_c +
    radical_order_c + regularity_c + n_stroke_c +
    log_type_frequency_z +
    (1 | subject) + (1 | item)"

  crowd_rhs <- paste(base_rhs, "+
    log_sem_crowdedness_z + log_sound_crowdedness_z +
    log_sem_crowdedness_z:log_sound_crowdedness_z")

  crowd_ent_rhs <- paste(crowd_rhs, "+ entropy_c")

  if (dv == "top") {
    dv_var <- "top_binary"
    fit_fn <- function(f, data) glmer(f, data = data, family = binomial,
                                       control = GLMER_CONTROL)
  } else {
    dv_var <- "log_rt"
    fit_fn <- function(f, data) lmer(f, data = data, REML = FALSE,
                                      control = LMER_CONTROL)
  }

  base      <- fit_fn(as.formula(paste(dv_var, "~", base_rhs)), df)
  crowd     <- fit_fn(as.formula(paste(dv_var, "~", crowd_rhs)), df)
  crowd_ent <- fit_fn(as.formula(paste(dv_var, "~", crowd_ent_rhs)), df)

  return(list(base = base, crowd = crowd, crowd_ent = crowd_ent))
}

# ── Extract results ───────────────────────────────────────────────────────────

CROWD_PREDICTORS <- c(
  "log_type_frequency_z"                               = "Type frequency",
  "log_sem_crowdedness_z"                              = "Sem.\\ crowdedness",
  "log_sound_crowdedness_z"                            = "Sound crowdedness",
  "log_sem_crowdedness_z:log_sound_crowdedness_z"      = "Sem.\\ $\\times$ Sound",
  "entropy_c"                                          = "Entropy"
)

extract_coefs <- function(model, dv = c("top", "rt"), predictors = names(CROWD_PREDICTORS)) {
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
  ) %>% filter(term %in% predictors)
}

extract_lrt <- function(m_small, m_large) {
  lrt <- anova(m_small, m_large)
  list(
    chisq = lrt$Chisq[2],
    df    = lrt$Df[2],
    p     = lrt$`Pr(>Chisq)`[2]
  )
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

# ── Build one panel (raw or freq) ─────────────────────────────────────────────

build_panel <- function(crowd_type, panel_label) {

  col_keys <- c("huang_top", "huang_rt",
                "wang_small_top", "wang_small_rt",
                "wang_full_top", "wang_full_rt")

  all_coefs_base      <- list()
  all_coefs_crowd     <- list()
  all_coefs_crowd_ent <- list()
  all_lrt_base_crowd  <- list()
  all_lrt_crowd_ent   <- list()

  for (dataset in names(DATA_FILES)) {
    cat("  Dataset:", dataset, " (", crowd_type, ")\n")
    for (dv in c("top", "rt")) {
      key <- paste0(dataset, "_", dv)
      cat("    DV:", dv, "\n")
      df_prep <- prepare_data(DATA_FILES[[dataset]], dv, crowd_type)
      models  <- fit_crowdedness_models(df_prep, dv)

      all_coefs_base[[key]] <- extract_coefs(
        models$base, dv,
        predictors = "log_type_frequency_z")

      all_coefs_crowd[[key]] <- extract_coefs(
        models$crowd, dv,
        predictors = c("log_sem_crowdedness_z",
                       "log_sound_crowdedness_z",
                       "log_sem_crowdedness_z:log_sound_crowdedness_z"))

      all_coefs_crowd_ent[[key]] <- extract_coefs(
        models$crowd_ent, dv,
        predictors = c("log_sem_crowdedness_z",
                       "log_sound_crowdedness_z",
                       "log_sem_crowdedness_z:log_sound_crowdedness_z",
                       "entropy_c"))

      all_lrt_base_crowd[[key]] <- extract_lrt(models$base, models$crowd)
      all_lrt_crowd_ent[[key]]  <- extract_lrt(models$crowd, models$crowd_ent)
    }
  }

  # ---- Build rows ----
  lines <- c()

  lines <- c(lines,
             paste0("\\multicolumn{25}{l}{\\textit{", panel_label, "}} \\\\[4pt]"))


  # -- Crowdedness model --
  lines <- c(lines,
             "[4pt]",
             "\\multicolumn{25}{l}{\\textit{Crowdedness model}} \\\\[2pt]")

  crowd_preds <- c("log_sem_crowdedness_z",
                   "log_sound_crowdedness_z",
                   "log_sem_crowdedness_z:log_sound_crowdedness_z")
  for (pred in crowd_preds) {
    cells <- c(CROWD_PREDICTORS[pred])
    for (key in col_keys) {
      row <- all_coefs_crowd[[key]][all_coefs_crowd[[key]]$term == pred, ]
      if (nrow(row) == 1) {
        cells <- c(cells, fmt_num(row$beta), fmt_num(row$se),
                   fmt_num(row$stat), fmt_p_bold(row$p))
      } else {
        cells <- c(cells, "--", "--", "--", "--")
      }
    }
    lines <- c(lines, paste(cells, collapse = " & ") %+% " \\\\")
  }

  # -- Crowdedness + entropy model --
  lines <- c(lines,
             "[4pt]",
             "\\multicolumn{25}{l}{\\textit{Crowdedness + entropy model}} \\\\[2pt]")

  crowd_ent_preds <- c("log_sem_crowdedness_z",
                       "log_sound_crowdedness_z",
                       "log_sem_crowdedness_z:log_sound_crowdedness_z",
                       "entropy_c")
  for (pred in crowd_ent_preds) {
    cells <- c(CROWD_PREDICTORS[pred])
    for (key in col_keys) {
      row <- all_coefs_crowd_ent[[key]][all_coefs_crowd_ent[[key]]$term == pred, ]
      if (nrow(row) == 1) {
        cells <- c(cells, fmt_num(row$beta), fmt_num(row$se),
                   fmt_num(row$stat), fmt_p_bold(row$p))
      } else {
        cells <- c(cells, "--", "--", "--", "--")
      }
    }
    lines <- c(lines, paste(cells, collapse = " & ") %+% " \\\\")
  }

  # -- LRT rows --
  lines <- c(lines,
             "[2pt]",
             "\\multicolumn{25}{l}{\\textit{Model comparison (LRT)}} \\\\[2pt]")

  lrt1_cells <- c("Base vs.\\ Crowdedness")
  for (key in col_keys) {
    lrt <- all_lrt_base_crowd[[key]]
    lrt1_cells <- c(lrt1_cells,
      paste0("\\multicolumn{4}{c}{$\\chi^2(", lrt$df, ")=",
             fmt_num(lrt$chisq), "$, ", fmt_p_bold(lrt$p), "}"))
  }
  lines <- c(lines, paste(lrt1_cells, collapse = " & ") %+% " \\\\")

  lrt2_cells <- c("Crowdedness vs.\\ Crowd.\\ + Entropy")
  for (key in col_keys) {
    lrt <- all_lrt_crowd_ent[[key]]
    lrt2_cells <- c(lrt2_cells,
      paste0("\\multicolumn{4}{c}{$\\chi^2(", lrt$df, ")=",
             fmt_num(lrt$chisq), "$, ", fmt_p_bold(lrt$p), "}"))
  }
  lines <- c(lines, paste(lrt2_cells, collapse = " & ") %+% " \\\\")

  return(lines)
}

# ── Build full LaTeX table ────────────────────────────────────────────────────

build_latex_table <- function() {

  cat("Fitting raw crowdedness models...\n")
  raw_lines <- build_panel("raw", "Raw crowdedness")

  cat("Fitting freq-weighted crowdedness models...\n")
  freq_lines <- build_panel("freq", "Frequency-weighted crowdedness")

  tex <- c(
    "\\begin{tabular}{l rrrr rrrr rrrr rrrr rrrr rrrr}",
    "\\hline",
    " & \\multicolumn{8}{c}{Huang} & \\multicolumn{8}{c}{Wang Small} & \\multicolumn{8}{c}{Wang Full} \\\\",
    "\\cmidrule(lr){2-9} \\cmidrule(lr){10-17} \\cmidrule(lr){18-25}",
    " & \\multicolumn{4}{c}{TOP rate} & \\multicolumn{4}{c}{Latency}",
    " & \\multicolumn{4}{c}{TOP rate} & \\multicolumn{4}{c}{Latency}",
    " & \\multicolumn{4}{c}{TOP rate} & \\multicolumn{4}{c}{Latency} \\\\",
    "\\cmidrule(lr){2-5} \\cmidrule(lr){6-9}",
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
    raw_lines,
    "\\hline",
    freq_lines,
    "\\hline",
    "\\end{tabular}"
  )

  return(tex)
}

# ── Main ──────────────────────────────────────────────────────────────────────

cat("=== Generating manuscript table: Crowdedness analysis ===\n\n")
tex_lines <- build_latex_table()
writeLines(tex_lines, OUTPUT_FILE)
cat("\n✓ Table written to:", OUTPUT_FILE, "\n")
