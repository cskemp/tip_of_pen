#!/usr/bin/env Rscript
# Explain likelihood and marginal R-squared for saved Wang Full latency models.
# Run from the repository root: Rscript --vanilla analysis/ablation/02_audit_fit_metrics.R
# Reads existing RDS/CSV outputs; writes audit CSVs to output/fit_metrics_audit/.
# No neural network training, model fitting, or original-output replacement occurs.

# ---- Configuration ----------------------------------------------------------
INPUT_DIR <- file.path("analysis", "ablation", "output")
OUTPUT_DIR <- file.path(INPUT_DIR, "fit_metrics_audit")
DATASET <- "wang_full"
OUTCOME <- "rt"
MODEL_NAMES <- c("base", "full", "meaning")
NUMERICAL_TOLERANCE <- 1e-7
REQUIRED_PACKAGES <- c("lme4", "lmerTest", "performance")
missing_packages <- REQUIRED_PACKAGES[!vapply(REQUIRED_PACKAGES, requireNamespace,
                                             logical(1), quietly = TRUE)]
if (length(missing_packages)) stop("Missing R packages: ",
  paste(missing_packages, collapse = ", "), ". No packages were installed.")

# ---- Load saved evidence and check the shared observations -------------------
summary_csv <- read.csv(file.path(INPUT_DIR, "model_summary.csv"))
comparison_csv <- read.csv(file.path(INPUT_DIR, "model_comparisons.csv"))
models <- setNames(lapply(MODEL_NAMES, function(name) {
  readRDS(file.path(INPUT_DIR, paste0(DATASET, "_", OUTCOME, "_", name, ".rds")))
}), MODEL_NAMES)
base_frame <- model.frame(models$base)
for (model in models) {
  frame <- model.frame(model)
  stopifnot(!lme4::isREML(model), identical(rownames(base_frame), rownames(frame)))
  # Compare column values, excluding the intentionally different formula metadata.
  stopifnot(all(vapply(names(base_frame), function(column)
    identical(base_frame[[column]], frame[[column]]), logical(1))))
}
assert_close <- function(actual, expected) {
  stopifnot(length(actual) == length(expected), all(is.finite(actual)),
            all(abs(actual - expected) < NUMERICAL_TOLERANCE))
}

# ---- Reconstruct fit metrics and decompose the fixed linear predictor --------
audit_one <- function(name) {
  model <- models[[name]]
  design <- lme4::getME(model, "X")
  beta <- lme4::fixef(model)
  fixed_prediction <- drop(design %*% beta)
  entropy_index <- grep("^entropy_", names(beta))
  lexical_index <- setdiff(seq_along(beta), entropy_index)
  lexical_prediction <- drop(design[, lexical_index, drop = FALSE] %*% beta[lexical_index])
  entropy_prediction <- if (length(entropy_index))
    drop(design[, entropy_index, drop = FALSE] %*% beta[entropy_index]) else
    rep(0, nrow(design))
  random_variances <- as.data.frame(lme4::VarCorr(model))
  item_variance <- random_variances$vcov[random_variances$grp == "item"]
  subject_variance <- random_variances$vcov[random_variances$grp == "subject"]
  residual_variance <- sigma(model)^2
  fixed_variance <- var(fixed_prediction)
  total_variance <- fixed_variance + item_variance + subject_variance + residual_variance
  marginal_r2 <- fixed_variance / total_variance
  package_r2 <- performance::r2_nakagawa(model, ci = NULL)$R2_marginal
  likelihood <- logLik(model)
  n_parameters <- attr(likelihood, "df")
  n_observations <- nobs(model)
  aic_manual <- -2 * as.numeric(likelihood) + 2 * n_parameters
  bic_manual <- -2 * as.numeric(likelihood) + log(n_observations) * n_parameters
  saved <- subset(summary_csv, dataset == DATASET & dv == OUTCOME & model == name)
  stopifnot(nrow(saved) == 1L, isTRUE(saved$converged), !saved$singular)
  assert_close(c(marginal_r2, marginal_r2, aic_manual, bic_manual,
                 as.numeric(likelihood)),
               c(package_r2, saved$r2_marginal, saved$aic, saved$bic,
                 saved$log_likelihood))
  assert_close(fixed_variance, var(lexical_prediction) + var(entropy_prediction) +
                 2 * cov(lexical_prediction, entropy_prediction))
  # For this unweighted Gaussian ML fit, the profiled deviance separates into
  # a covariance log-determinant term and the residual-scale term below.
  components <- lme4::getME(model, "devcomp")$cmp
  scale_term <- n_observations * (1 + log(2 * pi * residual_variance))
  assert_close(components[["ldL2"]] + scale_term, -2 * as.numeric(likelihood))
  data.frame(model = name, n_obs = n_observations, n_parameters = n_parameters,
    log_likelihood = as.numeric(likelihood), aic = aic_manual, bic = bic_manual,
    fixed_variance = fixed_variance, item_variance = item_variance,
    subject_variance = subject_variance, residual_variance = residual_variance,
    total_variance = total_variance, r2_marginal = marginal_r2,
    lexical_prediction_variance = var(lexical_prediction),
    entropy_prediction_variance = var(entropy_prediction),
    twice_lexical_entropy_covariance = 2 * cov(lexical_prediction, entropy_prediction),
    entropy_sd = if (length(entropy_index)) sd(design[, entropy_index]) else NA_real_,
    entropy_beta = if (length(entropy_index)) beta[entropy_index] else NA_real_,
    entropy_beta_per_sd = if (length(entropy_index))
      beta[entropy_index] * sd(design[, entropy_index]) else NA_real_,
    covariance_log_determinant = components[["ldL2"]],
    likelihood_scale_term = scale_term, row.names = NULL)
}
metrics <- do.call(rbind, lapply(MODEL_NAMES, audit_one))
base_r2 <- metrics$r2_marginal[metrics$model == "base"]
metrics$delta_r2_marginal <- metrics$r2_marginal - base_r2
for (name in setdiff(MODEL_NAMES, "base")) {
  saved <- subset(comparison_csv, dataset == DATASET & dv == OUTCOME & added_model == name)
  row <- metrics[metrics$model == name, ]
  stopifnot(nrow(saved) == 1L)
  assert_close(row$delta_r2_marginal, saved$delta_r2_marginal)
  assert_close(2 * (row$log_likelihood - metrics$log_likelihood[metrics$model == "base"]),
               saved$chisq)
}

# ---- Check input provenance without regenerating entropy or trial data -------
manifest <- read.csv(file.path(INPUT_DIR, "input_manifest.csv"))
manifest$current_md5 <- unname(tools::md5sum(manifest$input))
manifest$matches_saved_input <- manifest$md5 == manifest$current_md5
if (anyNA(manifest$matches_saved_input) || !all(manifest$matches_saved_input))
  warning("Some current inputs differ or are missing; saved-model findings remain historical.")

# ---- Write audit-only outputs and concise console evidence -------------------
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)
write.csv(metrics, file.path(OUTPUT_DIR, "wang_full_latency_metrics.csv"), row.names = FALSE)
write.csv(manifest, file.path(OUTPUT_DIR, "input_provenance.csv"), row.names = FALSE)
writeLines(c("Audit of existing fitted models; no fitting performed.",
  paste("Time:", Sys.time()), capture.output(sessionInfo())),
  file.path(OUTPUT_DIR, "session_info.txt"))
print(metrics, digits = 10, row.names = FALSE)
cat("All saved-metric reconstruction and same-observation checks passed.\n")
cat("Current inputs match saved hashes:", all(manifest$matches_saved_input), "\n")
