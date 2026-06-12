#!/usr/bin/env Rscript
# ============================================================================
# 02b_table_error_analysis_onesample.R
#
# Purpose: COMPARISON variant of 02_table_error_analysis.R. Same 30 selected
#          members per type (selected == TRUE from 01), same six variables, same
#          LaTeX layout, but the test is a ONE-SAMPLE t-test of each group
#          against the grand mean M_all (treated as a fixed mu), as in the
#          original approach. Use this only to eyeball how the numbers move
#          relative to the selected-vs-rest version; the reported table should
#          be the two-sample one unless you decide otherwise.
#
#          Caveats of this version: M_all is estimated from the same data and
#          includes the 30 selected characters, so the test treats an estimated,
#          group-inclusive quantity as a known constant. This is conservative in
#          the 200-character datasets (30 of 200) and negligible in Wang Full.
#
# Input:   analysis/error_analysis/classified_<dataset>.csv   (run script 01 first)
# Output:  manuscript/tables/tab_error_analysis_onesample.tex (tabular only)
# ============================================================================

library(here)
library(dplyr)

# ── Configuration ───────────────────────────────────────────────────────────
CLASSIFIED_FILES <- list(
  huang      = here("analysis", "error_analysis", "classified_huang.csv"),
  wang_small = here("analysis", "error_analysis", "classified_wang_small.csv"),
  wang_full  = here("analysis", "error_analysis", "classified_wang_full.csv")
)

OUTPUT_FILE <- here("manuscript", "tables", "tab_error_analysis_onesample.tex")
dir.create(dirname(OUTPUT_FILE), recursive = TRUE, showWarnings = FALSE)

VARS <- c(
  "log_freq"               = "Frequency",
  "aoa"                    = "Age of acquisition",
  "context_familiarity"    = "Context familiarity",
  "phonetic_radical_order" = "Radical order",
  "regularity"             = "Regularity",
  "n_stroke"               = "No.\\ of strokes"
)

DATASET_BASE <- c(
  huang      = "Huang",
  wang_small = "Wang Small",
  wang_full  = "Wang Full"
)

TOP_T <- 30   # fallback group size if a `selected` column is missing

# ── One-sample t-tests: each type's selected members vs. the grand mean ──────
compute_ttest_rows <- function(df) {
  if ("selected" %in% names(df)) {
    is_selected <- as.logical(df$selected)
  } else {
    is_selected <- df$rank_in_type <= TOP_T
  }

  results <- list()
  for (vname in names(VARS)) {
    mu_all <- mean(df[[vname]], na.rm = TRUE)   # reference and test mu
    row <- list(variable = vname, m_all = mu_all)

    for (qname in c("Q1", "Q2", "Q3", "Q4")) {
      in_group <- is_selected & df$type == qname
      grp <- df[[vname]][in_group]
      grp <- grp[!is.na(grp)]
      m_type <- if (length(grp) > 0) mean(grp) else NA

      if (length(unique(grp)) >= 2) {
        tt <- t.test(grp, mu = mu_all)         # one-sample against the grand mean
        row[[paste0(qname, "_m")]] <- m_type
        row[[paste0(qname, "_t")]] <- unname(tt$statistic)
        row[[paste0(qname, "_p")]] <- tt$p.value
      } else {
        row[[paste0(qname, "_m")]] <- m_type
        row[[paste0(qname, "_t")]] <- NA
        row[[paste0(qname, "_p")]] <- NA
      }
    }
    results[[vname]] <- row
  }
  results
}

# ── Format helpers ────────────────────────────────────────────────────────────
`%+%` <- function(a, b) paste0(a, b)
fmt_num <- function(x, digits = 2) ifelse(is.na(x), "--", formatC(x, format = "f", digits = digits))
fmt_p <- function(p) {
  if (is.na(p)) return("--")
  ifelse(p < .001, "$<$.001", sub("^0", "", formatC(p, format = "f", digits = 3)))
}
fmt_p_bold <- function(p) {
  if (is.na(p)) return("--")
  txt <- fmt_p(p)
  ifelse(p < .05, paste0("\\textbf{", txt, "}"), txt)
}
fmt_t <- function(t_val) if (is.na(t_val)) "--" else fmt_num(t_val)

# ── Build LaTeX (tabular only) ────────────────────────────────────────────────
build_latex_table <- function() {
  cat("Processing datasets...\n")
  all_results <- list(); n_total <- list()

  for (dataset in names(CLASSIFIED_FILES)) {
    f <- CLASSIFIED_FILES[[dataset]]
    if (!file.exists(f)) {
      stop("Missing ", f, " -- run 01_classify_and_rank.R first.")
    }
    cat("  Dataset:", dataset, "\n")
    df <- read.csv(f)
    n_total[[dataset]] <- nrow(df)
    all_results[[dataset]] <- compute_ttest_rows(df)
  }

  body_lines <- c()
  for (dataset in names(CLASSIFIED_FILES)) {
    ds_label <- paste0(DATASET_BASE[dataset], " (n = ", n_total[[dataset]], ")")
    results  <- all_results[[dataset]]

    body_lines <- c(body_lines,
                    paste0("\\multicolumn{14}{l}{\\textit{", ds_label, "}} \\\\[2pt]"))

    for (vname in names(VARS)) {
      row <- results[[vname]]
      cells <- c(VARS[vname], fmt_num(row$m_all))
      for (qname in c("Q1", "Q2", "Q3", "Q4")) {
        cells <- c(cells,
                   fmt_num(row[[paste0(qname, "_m")]]),
                   fmt_t(row[[paste0(qname, "_t")]]),
                   fmt_p_bold(row[[paste0(qname, "_p")]]))
      }
      body_lines <- c(body_lines, paste(cells, collapse = " & ") %+% " \\\\")
    }
    body_lines <- c(body_lines, "\\hline")
  }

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
  tex
}

# ── Main ──────────────────────────────────────────────────────────────────────
cat("=== Generating COMPARISON table: Error analysis (one-sample vs M_all) ===\n\n")
tex_lines <- build_latex_table()
writeLines(tex_lines, OUTPUT_FILE)
cat("\nTable written to:", OUTPUT_FILE, "\n")
