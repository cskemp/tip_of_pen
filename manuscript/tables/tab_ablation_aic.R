#!/usr/bin/env Rscript
# ============================================================================
# table_ablation.R
#
# Purpose: Generate LaTeX table of ablation LRT results
#          (Full / Meaning-only / Sound-only vs Base) × 3 datasets × 2 DVs.
#
# Output:  results/tables/tab_ablation.tex  (tabular only, no table env)
#
# Usage:   Rscript table_ablation.R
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

# Ablation entropy files
EVAL_FULL_FILE    <- here("data/ablation", "full_hidden22_ep11.csv")
EVAL_MEANING_FILE <- here("data/ablation", "meaning_hidden22_ep11.csv")
EVAL_SOUND_FILE   <- here("data/ablation", "sound_hidden22_ep11.csv")

OUTPUT_FILE <- here("manuscript", "tables", "tab_ablation_aic.tex")
dir.create(dirname(OUTPUT_FILE), recursive = TRUE, showWarnings = FALSE)

GLMER_CONTROL <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
LMER_CONTROL  <- lmerControl(optimizer = "bobyqa",  optCtrl = list(maxfun = 2e5))

# ── Data preparation ──────────────────────────────────────────────────────────

load_and_prepare <- function(trial_file, dv = c("top", "rt")) {
  dv <- match.arg(dv)
  df <- read.csv(trial_file)
  
  if (dv == "top") {
    df <- df %>% filter(as.logical(top_eligible))
  } else {
    df <- df %>% filter(as.logical(rt_eligible), rt <= 10000)
  }
  
  # Load and merge three entropy sources
  load_entropy <- function(eval_file, col_name) {
    ev <- read.csv(eval_file, check.names = FALSE)
    ev <- ev %>%
      select("Target Char", "Context Word", Entropy) %>%
      rename(Character = "Target Char", Word = "Context Word", !!col_name := Entropy) %>%
      distinct(Character, Word, .keep_all = TRUE)
    return(ev)
  }
  
  df <- df %>%
    left_join(load_entropy(EVAL_FULL_FILE,    "entropy_full"),    by = c("Character", "Word")) %>%
    left_join(load_entropy(EVAL_MEANING_FILE, "entropy_meaning"), by = c("Character", "Word")) %>%
    left_join(load_entropy(EVAL_SOUND_FILE,   "entropy_sound"),   by = c("Character", "Word"))
  
  # Center entropies
  for (v in c("entropy_full", "entropy_meaning", "entropy_sound")) {
    df[[paste0(v, "_c")]] <- df[[v]] - mean(df[[v]], na.rm = TRUE)
  }
  
  # Center covariates
  for (v in c("log_freq", "aoa", "context_familiarity", "regularity", "n_stroke")) {
    if (v %in% names(df))
      df[[paste0(v, "_c")]] <- df[[v]] - mean(df[[v]], na.rm = TRUE)
  }
  
  df$radical_order_c <- ifelse(df$phonetic_radical_order == 1, 0.5, -0.5)
  df$subject <- as.factor(df$subject)
  df$item    <- as.factor(df$item)
  
  # Complete cases across all three entropies
  df <- df %>% filter(!is.na(entropy_full_c) &
                        !is.na(entropy_meaning_c) &
                        !is.na(entropy_sound_c))
  return(df)
}

# ── Model fitting ─────────────────────────────────────────────────────────────

fit_ablation <- function(df, dv = c("top", "rt")) {
  dv <- match.arg(dv)
  
  if (dv == "top") {
    base_formula <- top_binary ~ log_freq_c + aoa_c + context_familiarity_c +
      radical_order_c + regularity_c + n_stroke_c +
      (1 | subject) + (1 | item)
    
    fit_fn <- function(formula, data) {
      glmer(formula, data = data, family = binomial, control = GLMER_CONTROL)
    }
  } else {
    base_formula <- log_rt ~ log_freq_c + aoa_c + context_familiarity_c +
      radical_order_c + regularity_c + n_stroke_c +
      (1 | subject) + (1 | item)
    
    fit_fn <- function(formula, data) {
      lmer(formula, data = data, REML = FALSE, control = LMER_CONTROL)
    }
  }
  
  base      <- fit_fn(base_formula, df)
  m_full    <- fit_fn(update(base_formula, . ~ . + entropy_full_c), df)
  m_meaning <- fit_fn(update(base_formula, . ~ . + entropy_meaning_c), df)
  m_sound   <- fit_fn(update(base_formula, . ~ . + entropy_sound_c), df)
  
  return(list(base = base, full = m_full, meaning = m_meaning, sound = m_sound))
}

# ── Extract LRT results ──────────────────────────────────────────────────────

extract_ablation_lrt <- function(models) {
  base_aic <- AIC(models$base)
  
  results <- lapply(list(full = models$full, meaning = models$meaning, sound = models$sound),
                    function(m) {
                      lrt <- anova(models$base, m)
                      list(
                        chisq = lrt$Chisq[2],
                        p     = lrt$`Pr(>Chisq)`[2],
                        aic   = AIC(m)
                      )
                    })
  results$base_aic <- base_aic
  return(results)
}

# ── Format helpers ────────────────────────────────────────────────────────────

fmt_num <- function(x, digits = 2) formatC(x, format = "f", digits = digits)

fmt_p <- function(p) {
  ifelse(p < .001, "$<$.001",
         sub("^0", "", formatC(p, format = "f", digits = 3)))
}

fmt_p_bold <- function(p) {
  txt <- fmt_p(p)
  ifelse(p < .05, paste0("\\textbf{", txt, "}"), txt)
}

# ── Build LaTeX (tabular only) ────────────────────────────────────────────────

build_latex_table <- function() {
  
  # ---- Fit all models ----
  cat("Fitting ablation models...\n")
  all_lrt <- list()
  
  for (dataset in names(DATA_FILES)) {
    cat("  Dataset:", dataset, "\n")
    for (dv in c("top", "rt")) {
      key <- paste0(dataset, "_", dv)
      cat("    DV:", dv, "\n")
      df_prep <- load_and_prepare(DATA_FILES[[dataset]], dv)
      models  <- fit_ablation(df_prep, dv)
      all_lrt[[key]] <- extract_ablation_lrt(models)
    }
  }
  
  # ---- Column order ----
  col_keys <- c("huang_top", "huang_rt",
                "wang_small_top", "wang_small_rt",
                "wang_full_top", "wang_full_rt")
  
  # ---- Build rows for Full, Meaning-only, Sound-only ----
  model_labels <- c(full = "Full (M+P)", meaning = "Meaning-only", sound = "Sound-only")
  
  body_lines <- c()
  for (mtype in names(model_labels)) {
    cells <- c(model_labels[mtype])
    for (key in col_keys) {
      lrt <- all_lrt[[key]][[mtype]]
      cells <- c(cells,
                 fmt_num(lrt$chisq),
                 fmt_p_bold(lrt$p),
                 fmt_num(lrt$aic, 1))
    }
    body_lines <- c(body_lines, paste(cells, collapse = " & ") %+% " \\\\")
  }
  
  # ---- Assemble tabular ----
  tex <- c(
    "\\begin{tabular}{l rrr rrr rrr rrr rrr rrr}",
    "\\hline",
    " & \\multicolumn{6}{c}{Huang} & \\multicolumn{6}{c}{Wang Small} & \\multicolumn{6}{c}{Wang Full} \\\\",
    "\\cmidrule(lr){2-7} \\cmidrule(lr){8-13} \\cmidrule(lr){14-19}",
    " & \\multicolumn{3}{c}{TOP rate} & \\multicolumn{3}{c}{Latency}",
    " & \\multicolumn{3}{c}{TOP rate} & \\multicolumn{3}{c}{Latency}",
    " & \\multicolumn{3}{c}{TOP rate} & \\multicolumn{3}{c}{Latency} \\\\",
    "\\cmidrule(lr){2-4}   \\cmidrule(lr){5-7}",
    "\\cmidrule(lr){8-10}  \\cmidrule(lr){11-13}",
    "\\cmidrule(lr){14-16} \\cmidrule(lr){17-19}",
    "Model",
    "  & $\\chi^2$ & $p$ & AIC",
    "  & $\\chi^2$ & $p$ & AIC",
    "  & $\\chi^2$ & $p$ & AIC",
    "  & $\\chi^2$ & $p$ & AIC",
    "  & $\\chi^2$ & $p$ & AIC",
    "  & $\\chi^2$ & $p$ & AIC \\\\",
    "\\hline",
    body_lines,
    "\\hline",
    "\\end{tabular}"
  )
  
  return(tex)
}

# Paste operator
`%+%` <- function(a, b) paste0(a, b)

# ── Main ──────────────────────────────────────────────────────────────────────

cat("=== Generating manuscript table: Ablation results ===\n\n")
tex_lines <- build_latex_table()
writeLines(tex_lines, OUTPUT_FILE)
cat("\n✓ Table written to:", OUTPUT_FILE, "\n")
