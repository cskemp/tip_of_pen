# ============================================================================
# 02_sensitivity_glmer_huang.R
#
# Sensitivity analysis: for a given seed, run glmer across all
# (hidden_dim, epoch) combinations on Huang and Wang Small datasets.
#
# Input:
#   - huang_trials_seed{S}.csv
#   - wang_small_trials_seed{S}.csv
#
# Output:
#   - sensitivity_glmer_results_twolayers_seed{S}.csv
#
# Usage:
#   Rscript 02_sensitivity_glmer.R --seed 42
# ============================================================================

library(lme4)
library(lmerTest)
library(dplyr)

# ── Parse command line argument ───────────────────────────────────────────────
args <- commandArgs(trailingOnly = TRUE)
seed_idx <- which(args == "--seed")
if (length(seed_idx) == 0 || seed_idx == length(args)) {
  stop("Usage: Rscript 02_sensitivity_glmer.R --seed 42")
}
SEED <- as.integer(args[seed_idx + 1])
cat(sprintf("=== Sensitivity Analysis: seed = %d ===\n\n", SEED))

# ── Configuration ──────────────────────────────────────────────────────────────

DATA_DIR   <- "/data/gpfs/projects/punim2845/glmer_sensitivity_twolayers"
OUTPUT_DIR <- "/data/gpfs/projects/punim2845/glmer_sensitivity_twolayers"

TRIAL_FILES <- list(
  Huang      = file.path(DATA_DIR, sprintf("huang_trials_seed%d.csv", SEED)),
  Wang_Small = file.path(DATA_DIR, sprintf("wang_small_trials_seed%d.csv", SEED))
)

DVS <- c("top")

GLMER_CONTROL <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

# ── Data preparation ──────────────────────────────────────────────────────────

prepare_data <- function(df, dv, entropy_col) {
  if (dv == "top") {
    df <- df[as.logical(df$top_eligible), ]
  } else {
    df <- df[as.logical(df$rt_eligible) & df$rt <= 10000, ]
  }

  for (v in c("log_freq", "aoa", "context_familiarity", "regularity", "n_stroke")) {
    if (v %in% names(df))
      df[[paste0(v, "_c")]] <- df[[v]] - mean(df[[v]], na.rm = TRUE)
  }

  df$entropy_c <- df[[entropy_col]] - mean(df[[entropy_col]], na.rm = TRUE)
  df$radical_order_c <- ifelse(df$phonetic_radical_order == 1, 0.5, -0.5)

  df$subject <- as.factor(df$subject)
  df$item    <- as.factor(df$item)

  required <- c("log_freq_c", "aoa_c", "context_familiarity_c",
                "radical_order_c", "regularity_c", "n_stroke_c", "entropy_c")
  df <- df[complete.cases(df[, required]), ]

  return(df)
}

# ── Model fitting ─────────────────────────────────────────────────────────────

fit_base_model <- function(df) {
  glmer(top_binary ~ log_freq_c + aoa_c + context_familiarity_c +
          radical_order_c + regularity_c + n_stroke_c +
          (1 | subject) + (1 | item),
        data = df, family = binomial, control = GLMER_CONTROL)
}

fit_entropy_model <- function(df) {
  glmer(top_binary ~ log_freq_c + aoa_c + context_familiarity_c +
          radical_order_c + regularity_c + n_stroke_c +
          entropy_c +
          (1 | subject) + (1 | item),
        data = df, family = binomial, control = GLMER_CONTROL)
}

# ── Extract results ───────────────────────────────────────────────────────────

extract_entropy_results <- function(entropy_model, base_model) {
  s <- summary(entropy_model)$coefficients
  ent_row <- s["entropy_c", ]
  beta <- ent_row["Estimate"]
  se   <- ent_row["Std. Error"]
  stat <- ent_row["z value"]
  p    <- ent_row["Pr(>|z|)"]

  ci <- confint(entropy_model, parm = "entropy_c", method = "Wald")
  ci_lower <- ci[1]
  ci_upper <- ci[2]

  lrt <- anova(base_model, entropy_model)
  lrt_chisq <- lrt$Chisq[2]
  lrt_p     <- lrt$`Pr(>Chisq)`[2]

  data.frame(
    beta = beta, se = se, stat = stat, p = p,
    ci_lower = ci_lower, ci_upper = ci_upper,
    lrt_chisq = lrt_chisq, lrt_p = lrt_p,
    stringsAsFactors = FALSE, row.names = NULL
  )
}

# ── Main ──────────────────────────────────────────────────────────────────────

all_results <- list()

for (dataset_name in names(TRIAL_FILES)) {

  cat(sprintf("\nLoading %s (seed %d)...\n", dataset_name, SEED))
  df_raw <- read.csv(TRIAL_FILES[[dataset_name]])

  entropy_cols <- grep("^entropy_h\\d+_ep\\d+$", names(df_raw), value = TRUE)
  cat(sprintf("  Found %d entropy columns\n", length(entropy_cols)))

  param_grid <- data.frame(
    col_name = entropy_cols,
    hidden_dim = as.integer(gsub(".*_h(\\d+)_ep.*", "\\1", entropy_cols)),
    epoch      = as.integer(gsub(".*_ep(\\d+)$", "\\1", entropy_cols)),
    stringsAsFactors = FALSE
  )
  param_grid <- param_grid[order(param_grid$hidden_dim, param_grid$epoch), ]

  for (dv in DVS) {

    cat(sprintf("\n  %s | seed=%d | DV: %s | %d combinations\n",
                dataset_name, SEED, toupper(dv), nrow(param_grid)))

    for (i in seq_len(nrow(param_grid))) {
      h   <- param_grid$hidden_dim[i]
      ep  <- param_grid$epoch[i]
      col <- param_grid$col_name[i]

      cat(sprintf("    [%3d/%d] h=%2d, ep=%2d ... ",
                  i, nrow(param_grid), h, ep))

      tryCatch({
        df_prep <- prepare_data(df_raw, dv, col)

        base_model    <- fit_base_model(df_prep)
        entropy_model <- fit_entropy_model(df_prep)

        res <- extract_entropy_results(entropy_model, base_model)

        sig <- if (res$p < .001) "***" else if (res$p < .01) " **" else if (res$p < .05) "  *" else "   "
        ci_includes_zero <- res$ci_lower <= 0 & res$ci_upper >= 0
        cat(sprintf("beta=%.3f [%.3f, %.3f]%s p=%.4f | LRT chi2=%.2f p=%.4f\n",
                    res$beta, res$ci_lower, res$ci_upper,
                    ifelse(ci_includes_zero, " (CI incl 0)", ""),
                    res$p, res$lrt_chisq, res$lrt_p))

        all_results[[length(all_results) + 1]] <- data.frame(
          seed = SEED, dataset = dataset_name, dv = toupper(dv),
          hidden_dim = h, epoch = ep,
          beta = res$beta, se = res$se,
          ci_lower = res$ci_lower, ci_upper = res$ci_upper,
          stat = res$stat, p = res$p,
          lrt_chisq = res$lrt_chisq, lrt_p = res$lrt_p,
          sig = res$p < .05,
          ci_excludes_zero = !(res$ci_lower <= 0 & res$ci_upper >= 0),
          lrt_sig = res$lrt_p < .05,
          stringsAsFactors = FALSE
        )

      }, error = function(e) {
        cat(sprintf("ERROR: %s\n", e$message))
        all_results[[length(all_results) + 1]] <<- data.frame(
          seed = SEED, dataset = dataset_name, dv = toupper(dv),
          hidden_dim = h, epoch = ep,
          beta = NA, se = NA,
          ci_lower = NA, ci_upper = NA,
          stat = NA, p = NA,
          lrt_chisq = NA, lrt_p = NA,
          sig = NA, ci_excludes_zero = NA, lrt_sig = NA,
          stringsAsFactors = FALSE
        )
      })
    }
  }
}

# ── Save results ──
df_results <- bind_rows(all_results)

out_csv <- file.path(OUTPUT_DIR, sprintf("sensitivity_glmer_results_twolayers_seed%d.csv", SEED))
write.csv(df_results, out_csv, row.names = FALSE)
cat(sprintf("\n✓ Results saved to %s\n", out_csv))

# ── Print summary ──
cat(sprintf("\n%s\n", strrep("=", 60)))
cat(sprintf("  SUMMARY (seed = %d)\n", SEED))
cat(sprintf("%s\n", strrep("=", 60)))

for (ds in unique(df_results$dataset)) {
  for (dv in unique(df_results$dv)) {
    sub <- df_results[df_results$dataset == ds & df_results$dv == dv, ]
    n_total <- nrow(sub)
    n_sig   <- sum(sub$sig, na.rm = TRUE)
    n_ci    <- sum(sub$ci_excludes_zero, na.rm = TRUE)
    n_pos   <- sum(sub$beta > 0, na.rm = TRUE)

    cat(sprintf("\n  %s | %s:\n", ds, dv))
    cat(sprintf("    Total combinations:        %d\n", n_total))
    cat(sprintf("    p < .05:                   %d / %d (%.0f%%)\n",
                n_sig, n_total, 100 * n_sig / n_total))
    cat(sprintf("    CI excludes zero:          %d / %d (%.0f%%)\n",
                n_ci, n_total, 100 * n_ci / n_total))
    cat(sprintf("    Positive beta:             %d / %d (%.0f%%)\n",
                n_pos, n_total, 100 * n_pos / n_total))
    cat(sprintf("    Beta range:                [%.3f, %.3f]\n",
                min(sub$beta, na.rm = TRUE), max(sub$beta, na.rm = TRUE)))
  }
}

cat("\nDone!\n")