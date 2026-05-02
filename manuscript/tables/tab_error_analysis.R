#!/usr/bin/env Rscript
# ============================================================================
# table_error_analysis.R
#
# Purpose: Generate LaTeX table of error analysis results.
#          For each character type (Q1–Q4), one-sample t-tests compare
#          the top-50 characters against the overall mean (M_all).
#
# Output:  results/tables/tab_error_analysis.tex  (tabular only)
#
# Usage:   Rscript table_error_analysis.R
# ============================================================================

library(here)
library(dplyr)

# ── Configuration ──────────────────────────────────────────────────────────────

DATA_FILES <- list(
  huang      = here("data", "processed", "huang_trials.csv"),
  wang_small = here("data", "processed", "wang_small_trials.csv"),
  wang_full  = here("data", "processed", "wang_full_trials.csv")
)

EVAL_FULL_FILE <- here("data/processed", "model_hidden22_ep5.csv")

OUTPUT_FILE <- here("manuscript", "tables", "tab_error_analysis.tex")
dir.create(dirname(OUTPUT_FILE), recursive = TRUE, showWarnings = FALSE)

N_EXTRACT <- 50

# Variables to report (column in data → display label)
VARS <- c(
  "log_freq"             = "Frequency",
  "aoa"                  = "Age of acquisition",
  "context_familiarity"  = "Context familiarity",
  "phonetic_radical_order" = "Radical order",
  "regularity"           = "Regularity",
  "n_stroke"             = "No.\\ of strokes"
)

DATASET_LABELS <- c(
  huang      = "Huang (200 characters)",
  wang_small = "Wang Small (200 characters)",
  wang_full  = "Wang Full (1,600 characters)"
)

# ── Data preparation ──────────────────────────────────────────────────────────

aggregate_to_character <- function(trial_file) {
  df <- read.csv(trial_file)
  df$top_eligible <- as.logical(df$top_eligible)

  # TOP rate per character-word pair
  top_agg <- df %>%
    filter(top_eligible == TRUE) %>%
    group_by(Character, Word) %>%
    summarise(top_rate = mean(top_binary), .groups = "drop")

  # Character properties (one row per character-word)
  props <- df %>%
    distinct(Character, Word, .keep_all = TRUE) %>%
    select(Character, Word, entropy, log_freq, aoa, context_familiarity,
           phonetic_radical_order, regularity, n_stroke)

  top_agg %>% left_join(props, by = c("Character", "Word"))
}

merge_model_predictions <- function(char_df) {
  eval_df <- read.csv(EVAL_FULL_FILE, check.names = FALSE)
  preds <- eval_df %>%
    select("Target Char", "Context Word", Entropy) %>%
    rename(Character = "Target Char", Word = "Context Word",
           model_entropy = Entropy) %>%
    distinct(Character, Word, .keep_all = TRUE)
  char_df %>% left_join(preds, by = c("Character", "Word"))
}

classify_quadrants <- function(char_df, n_extract) {
  df <- char_df %>%
    filter(!is.na(entropy) & !is.na(top_rate)) %>%
    mutate(
      z_entropy  = as.numeric(scale(entropy)),
      z_top_rate = as.numeric(scale(top_rate)),
      mismatch   = z_entropy - z_top_rate,
      sum_score  = z_entropy + z_top_rate
    )

  q1 <- df %>% arrange(sum_score)         %>% slice_head(n = n_extract)
  q2 <- df %>% arrange(mismatch)          %>% slice_head(n = n_extract)
  q3 <- df %>% arrange(desc(mismatch))    %>% slice_head(n = n_extract)
  q4 <- df %>% arrange(desc(sum_score))   %>% slice_head(n = n_extract)

  list(full = df, q1 = q1, q2 = q2, q3 = q3, q4 = q4)
}

# ── Compute t-tests ───────────────────────────────────────────────────────────

compute_ttest_rows <- function(qq) {
  df_all <- qq$full %>% select(Character, all_of(names(VARS))) %>% tidyr::drop_na()

  results <- list()
  for (vname in names(VARS)) {
    mu_all <- mean(df_all[[vname]], na.rm = TRUE)

    row <- list(variable = vname, m_all = mu_all)

    for (qname in c("q1", "q2", "q3", "q4")) {
      q_chars <- qq[[qname]]$Character
      q_data  <- df_all %>% filter(Character %in% q_chars)
      q_vals  <- q_data[[vname]]

      m_type <- mean(q_vals, na.rm = TRUE)

      if (length(unique(q_vals)) >= 2) {
        tt <- t.test(q_vals, mu = mu_all)
        row[[paste0(qname, "_m")]] <- m_type
        row[[paste0(qname, "_t")]] <- tt$statistic
        row[[paste0(qname, "_p")]] <- tt$p.value
      } else {
        row[[paste0(qname, "_m")]] <- m_type
        row[[paste0(qname, "_t")]] <- NA
        row[[paste0(qname, "_p")]] <- NA
      }
    }
    results[[vname]] <- row
  }
  return(results)
}

# ── Format helpers ────────────────────────────────────────────────────────────

`%+%` <- function(a, b) paste0(a, b)
fmt_num <- function(x, digits = 2) formatC(x, format = "f", digits = digits)
fmt_p <- function(p) {
  if (is.na(p)) return("--")
  ifelse(p < .001, "$<$.001", sub("^0", "", formatC(p, format = "f", digits = 3)))
}
fmt_p_bold <- function(p) {
  if (is.na(p)) return("--")
  txt <- fmt_p(p)
  ifelse(p < .05, paste0("\\textbf{", txt, "}"), txt)
}
fmt_t <- function(t_val) {
  if (is.na(t_val)) return("--")
  fmt_num(t_val)
}

# ── Build LaTeX (tabular only) ────────────────────────────────────────────────

build_latex_table <- function() {

  cat("Processing datasets...\n")
  all_results <- list()

  for (dataset in names(DATA_FILES)) {
    cat("  Dataset:", dataset, "\n")
    char_df <- aggregate_to_character(DATA_FILES[[dataset]])
    char_df <- merge_model_predictions(char_df)
    qq <- classify_quadrants(char_df, N_EXTRACT)
    all_results[[dataset]] <- compute_ttest_rows(qq)
  }

  # ---- Build body lines per dataset ----
  body_lines <- c()

  for (i in seq_along(names(DATA_FILES))) {
    dataset <- names(DATA_FILES)[i]
    ds_label <- DATASET_LABELS[dataset]
    results  <- all_results[[dataset]]

    # Dataset header row
    body_lines <- c(body_lines,
                    paste0("\\multicolumn{14}{l}{\\textit{", ds_label, "}} \\\\[2pt]"))

    for (vname in names(VARS)) {
      row <- results[[vname]]
      label <- VARS[vname]

      cells <- c(label, fmt_num(row$m_all))

      for (qname in c("q1", "q2", "q3", "q4")) {
        cells <- c(cells,
                   fmt_num(row[[paste0(qname, "_m")]]),
                   fmt_t(row[[paste0(qname, "_t")]]),
                   fmt_p_bold(row[[paste0(qname, "_p")]]))
      }

      body_lines <- c(body_lines, paste(cells, collapse = " & ") %+% " \\\\")
    }

    # Add \hline between datasets
    body_lines <- c(body_lines, "\\hline")
  }

  # ---- Assemble tabular ----
  tex <- c(
    "\\begin{tabular}{l r rrr rrr rrr rrr}",
    "\\hline",
    " & & \\multicolumn{3}{c}{Type 1} & \\multicolumn{3}{c}{Type 2} & \\multicolumn{3}{c}{Type 3} & \\multicolumn{3}{c}{Type 4} \\\\",
    " & & \\multicolumn{3}{c}{(Easy--Easy)} & \\multicolumn{3}{c}{(M-Easy, H-Hard)} & \\multicolumn{3}{c}{(M-Hard, H-Easy)} & \\multicolumn{3}{c}{(Hard--Hard)} \\\\",
    "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8} \\cmidrule(lr){9-11} \\cmidrule(lr){12-14}",
    "Variable & $M_{\\text{all}}$ & $M$ & $t$ & $p$ & $M$ & $t$ & $p$ & $M$ & $t$ & $p$ & $M$ & $t$ & $p$ \\\\",
    "\\hline",
    body_lines,
    "\\end{tabular}"
  )

  return(tex)
}

# ── Main ──────────────────────────────────────────────────────────────────────

cat("=== Generating manuscript table: Error analysis ===\n\n")
tex_lines <- build_latex_table()
writeLines(tex_lines, OUTPUT_FILE)
cat("\n✓ Table written to:", OUTPUT_FILE, "\n")
