#!/usr/bin/env Rscript
# Explain changes in TOP model fit and latent-scale explained variance.
# Run from the repository root:
# Rscript --vanilla analysis/crowdedness_analysis/07_audit_top_fit_metrics.R
# Reads saved Wang Full TOP RDS/CSV models and canonical processed trials.
# Writes a separate audit directory; never fits models or replaces source outputs.

# ---- Configuration ----------------------------------------------------------
INPUT_DIR <- file.path("analysis", "crowdedness_analysis", "output")
OUTPUT_DIR <- file.path(INPUT_DIR, "top_fit_metrics_audit")
DATASET <- "wang_full"
CROWD_TYPES <- c("raw", "freq")
MODEL_NAMES <- c("base", "crowd", "crowd_ent")
TRIAL_FILE <- file.path("data", "processed", paste0(DATASET, "_trials_with_entropy_crowdedness.csv"))
CANONICAL_FILE <- file.path("data", "processed", paste0(DATASET, "_trials_with_entropy.csv"))
TABLE_SCRIPT <- file.path("manuscript", "tables", "tab_crowdedness.R")
PROJECT_LIBRARY <- file.path("renv", "library", "windows", "R-4.4", "x86_64-w64-mingw32")
REQUIRED_PACKAGES <- c("lme4", "insight", "performance", "here")
NUMERICAL_TOLERANCE <- 1e-7
R2_TOLERANCE <- 1e-8
SINGULARITY_TOLERANCE <- 1e-4
CI_LEVEL <- .95
DISTRIBUTION_VARIANCE <- pi^2 / 3
CENTER_COLUMNS <- c("log_freq", "aoa", "context_familiarity", "regularity", "n_stroke", "entropy")
SCALE_COLUMNS <- c("log_sem_crowdedness", "log_sound_crowdedness", "log_type_frequency")

# ---- Dependencies: use installed project packages without renv activation ----
if (dir.exists(PROJECT_LIBRARY)) .libPaths(c(PROJECT_LIBRARY, .libPaths()))
if (.Platform$OS.type == "windows") Sys.setlocale("LC_CTYPE", "Chinese (Simplified)_China.utf8")
missing_packages <- REQUIRED_PACKAGES[!vapply(REQUIRED_PACKAGES, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_packages)) stop("Missing R packages: ", paste(missing_packages, collapse = ", "),
                                   ". No packages were installed.")
library(lme4)
# Any accidental attempt by a helper to fit a model must fail before fitting.
for (function_name in c("glmer", "lmer", "refit", "bootMer")) {
  trace(function_name, where = asNamespace("lme4"),
        tracer = quote(stop("Model fitting is disabled in this audit.")), print = FALSE)
}

# ---- Assertions and preservation of original files --------------------------
assert_close <- function(actual, expected) {
  stopifnot(length(actual) == length(expected), all(is.finite(actual)), all(is.finite(expected)),
            all(abs(actual - expected) < NUMERICAL_TOLERANCE))
}
source_paths <- c(list.files(INPUT_DIR, full.names = TRUE, recursive = FALSE),
                  TRIAL_FILE, CANONICAL_FILE, TABLE_SCRIPT,
                  file.path("manuscript", "tables", paste0("tab_crowdedness_", CROWD_TYPES, ".tex")))
source_paths <- source_paths[file.exists(source_paths) & !dir.exists(source_paths)]
source_hashes <- tools::md5sum(source_paths)
read_output <- function(name) read.csv(file.path(INPUT_DIR, paste0(name, ".csv")), check.names = FALSE)
summaries <- read_output("model_summary")
coefficients <- read_output("coefficients")
random_effects <- read_output("random_effects")
comparisons <- read_output("model_comparisons")
manifest <- read_output("input_manifest")
run_id <- readLines(file.path(INPUT_DIR, "completed_run.txt"))
stopifnot(length(run_id) == 1L)
for (table in list(summaries, coefficients, random_effects, comparisons, manifest)) {
  stopifnot(all(table$run_id == run_id))
}
manifest$current_md5 <- unname(tools::md5sum(manifest$input))
stopifnot(identical(manifest$md5, manifest$current_md5))

# ---- Independently reconstruct trial screening and shared covariates --------
trials <- read.csv(TRIAL_FILE)
canonical <- read.csv(CANONICAL_FILE)
stopifnot(nrow(trials) == nrow(canonical), all(names(canonical) %in% names(trials)))
stopifnot(all(vapply(names(canonical), function(column)
  isTRUE(all.equal(trials[[column]], canonical[[column]], tolerance = NUMERICAL_TOLERANCE,
                   scale = 1)), logical(1))))
prepare_trials <- function(crowd_type) {
  df <- trials
  df$.trial_row <- seq_len(nrow(df))
  df <- df[which(as.logical(df$top_eligible)), , drop = FALSE]
  if (crowd_type == "freq") {
    df$log_sem_crowdedness <- df$log_sem_crowdedness_freq
    df$log_sound_crowdedness <- df$log_sound_crowdedness_freq
  }
  for (column in CENTER_COLUMNS) df[[paste0(column, "_c")]] <- df[[column]] - mean(df[[column]], na.rm = TRUE)
  for (column in SCALE_COLUMNS) df[[paste0(column, "_z")]] <- as.numeric(scale(df[[column]]))
  df$radical_order_c <- ifelse(df$phonetic_radical_order == 1, .5, -.5)
  df$subject <- factor(df$subject)
  df$item <- factor(df$item)
  required <- c(paste0(CENTER_COLUMNS, "_c"), paste0(SCALE_COLUMNS, "_z"), "radical_order_c")
  df <- df[complete.cases(df[, required]), , drop = FALSE]
  rownames(df) <- as.character(df$.trial_row)
  df
}
select_saved <- function(table, crowd_type, model_name) {
  table[table$dataset == DATASET & table$dv == "top" & table$crowd_type == crowd_type &
          table$model == model_name, , drop = FALSE]
}

# ---- Reconstruct R2 and the Laplace likelihood for Bernoulli outcomes --------
audit_model <- function(model, crowd_type, model_name) {
  frame <- model.frame(model)
  design <- getME(model, "X")
  beta <- fixef(model)
  stopifnot(identical(family(model)$family, "binomial"), identical(family(model)$link, "logit"),
            !isREML(model), all(model.response(frame) %in% c(0, 1)),
            all(weights(model, type = "prior") == 1), is.null(model.offset(frame)),
            is.null(attr(design, "col.dropped")), getME(model, "devcomp")$dims[["nAGQ"]] == 1)
  vc <- as.data.frame(VarCorr(model))
  stopifnot(nrow(vc) == 2L, setequal(vc$grp, c("subject", "item")),
            all(vc$var1 == "(Intercept)"), all(is.na(vc$var2)))
  fixed_variance <- var(drop(design %*% beta))
  item_variance <- vc$vcov[vc$grp == "item"]
  subject_variance <- vc$vcov[vc$grp == "subject"]
  total_variance <- fixed_variance + item_variance + subject_variance + DISTRIBUTION_VARIANCE
  package_variance <- insight::get_variance(model, tolerance = R2_TOLERANCE)
  package_r2 <- performance::r2_nakagawa(model, tolerance = R2_TOLERANCE, ci = NULL)
  marginal <- fixed_variance / total_variance
  conditional <- (fixed_variance + item_variance + subject_variance) / total_variance
  assert_close(c(fixed_variance, item_variance + subject_variance, DISTRIBUTION_VARIANCE, 0,
                 marginal, conditional),
               c(package_variance$var.fixed, package_variance$var.random,
                 package_variance$var.distribution, package_variance$var.dispersion,
                 package_r2$R2_marginal, package_r2$R2_conditional))
  likelihood <- as.numeric(logLik(model))
  parameters <- attr(logLik(model), "df")
  saved <- select_saved(summaries, crowd_type, model_name)
  stopifnot(nrow(saved) == 1L, saved$n_obs == nrow(frame))
  assert_close(c(marginal, conditional, likelihood, AIC(model), BIC(model)),
               c(saved$r2_marginal, saved$r2_conditional, saved$log_likelihood, saved$aic, saved$bic))
  assert_close(c(AIC(model), BIC(model)), c(-2*likelihood + 2*parameters,
                                          -2*likelihood + log(nrow(frame))*parameters))
  saved_vc <- select_saved(random_effects, crowd_type, model_name)
  assert_close(vc$vcov, saved_vc$vcov[match(vc$grp, saved_vc$grp)])
  coef_matrix <- summary(model)$coefficients
  saved_coefs <- select_saved(coefficients, crowd_type, model_name)
  saved_coefs <- saved_coefs[match(rownames(coef_matrix), saved_coefs$term), ]
  assert_close(as.numeric(coef_matrix), as.numeric(as.matrix(saved_coefs[, c("beta", "se", "stat", "p")])))
  # For individual Bernoulli trials, the saturated conditional log likelihood is zero.
  # The marginal Laplace objective adds the spherical-mode penalty and curvature term.
  cmp <- getME(model, "devcomp")$cmp
  conditional_deviance <- -2 * sum(dbinom(model.response(frame), size = 1,
                                         prob = fitted(model), log = TRUE))
  spherical_penalty <- sum(getME(model, "u")^2)
  curvature <- as.numeric(determinant(getME(model, "L"), logarithm = TRUE, sqrt = FALSE)$modulus)
  assert_close(c(conditional_deviance, spherical_penalty, curvature),
               c(cmp[["drsum"]], cmp[["ussq"]], cmp[["ldL2"]]))
  assert_close(conditional_deviance + spherical_penalty + curvature, -2*likelihood)
  hessian <- model@optinfo$derivs$Hessian
  gradient <- model@optinfo$derivs$gradient
  derivatives_available <- !is.null(hessian) && !is.null(gradient)
  hessian_min <- max_scaled_gradient <- convergence_gradient <- NA_real_
  if (derivatives_available) {
    hessian_min <- min(eigen(hessian, symmetric = TRUE, only.values = TRUE)$values)
    if (hessian_min > 0) {
      scaled_gradient <- solve(chol(hessian), gradient)
      max_scaled_gradient <- max(abs(scaled_gradient))
      convergence_gradient <- max(pmin(abs(scaled_gradient), abs(gradient)))
    }
  }
  stopifnot(all(model@optinfo$conv$opt == 0), is.null(model@optinfo$conv$lme4$messages),
            !isSingular(model, tol = SINGULARITY_TOLERANCE),
            identical(model@optinfo$optimizer, "bobyqa"), model@optinfo$control$maxfun == 2e5,
            isTRUE(saved$converged), !saved$singular, saved$r2_status == "ok")
  data.frame(crowd_type, model = model_name, n_obs = nrow(frame),
    n_subjects = length(unique(frame$subject)), n_items = length(unique(frame$item)),
    top_trials = sum(model.response(frame)), n_parameters = parameters,
    log_likelihood = likelihood, aic = AIC(model), bic = BIC(model),
    fixed_variance, item_variance, subject_variance, distribution_variance = DISTRIBUTION_VARIANCE,
    total_variance, r2_marginal = marginal, r2_conditional = conditional,
    conditional_deviance, spherical_penalty, curvature,
    derivatives_available, hessian_min, max_scaled_gradient, convergence_gradient)
}

# ---- Decompose fixed predictions, including all covariance terms -------------
prediction_blocks <- function(model) {
  x <- getME(model, "X")
  beta <- fixef(model)
  groups <- list(lexical = setdiff(names(beta), c("log_type_frequency_z", "entropy_c",
                         grep("crowdedness", names(beta), value = TRUE))),
                 type_frequency = intersect(names(beta), "log_type_frequency_z"),
                 crowdedness = grep("crowdedness", names(beta), value = TRUE),
                 entropy = intersect(names(beta), "entropy_c"))
  sapply(groups, function(terms) if (length(terms)) drop(x[, terms, drop = FALSE] %*% beta[terms])
         else rep(0, nrow(x)))
}
decompose_blocks <- function(model, crowd_type, model_name) {
  covariance <- cov(prediction_blocks(model))
  indices <- which(upper.tri(covariance, diag = TRUE), arr.ind = TRUE)
  result <- data.frame(crowd_type, model = model_name,
    block1 = rownames(covariance)[indices[, 1]], block2 = colnames(covariance)[indices[, 2]],
    contribution = covariance[indices] * ifelse(indices[, 1] == indices[, 2], 1, 2))
  assert_close(sum(result$contribution), var(drop(getME(model, "X") %*% fixef(model))))
  result
}

# ---- Audit the six models and the two separate comparison steps -------------
metrics <- blocks <- changes <- coefficient_changes <- settings <- sample_checks <- list()
models <- list()
for (crowd_type in CROWD_TYPES) {
  expected <- prepare_trials(crowd_type)
  models[[crowd_type]] <- setNames(lapply(MODEL_NAMES, function(name)
    readRDS(file.path(INPUT_DIR, paste0(DATASET, "_top_", crowd_type, "_", name, ".rds")))), MODEL_NAMES)
  for (model_name in MODEL_NAMES) {
    model <- models[[crowd_type]][[model_name]]
    frame <- model.frame(model)
    stopifnot(identical(rownames(frame), rownames(expected)))
    for (column in names(frame)) {
      # Unused factor levels may be dropped when the model frame is created.
      if (is.factor(frame[[column]])) stopifnot(identical(as.character(frame[[column]]), as.character(expected[[column]])))
      else assert_close(frame[[column]], expected[[column]])
    }
    key <- paste(crowd_type, model_name)
    metrics[[key]] <- audit_model(model, crowd_type, model_name)
    blocks[[key]] <- decompose_blocks(model, crowd_type, model_name)
    settings[[key]] <- c(key, paste(deparse(formula(model)), collapse = " "),
                         capture.output(str(model@optinfo[c("optimizer", "control", "conv")])))
  }
  for (j in seq_len(length(MODEL_NAMES)-1L)) {
    small_name <- MODEL_NAMES[j]
    large_name <- MODEL_NAMES[j+1L]
    small <- models[[crowd_type]][[small_name]]
    large <- models[[crowd_type]][[large_name]]
    small_frame <- model.frame(small)
    large_frame <- model.frame(large)
    stopifnot(identical(rownames(small_frame), rownames(large_frame)),
              all(vapply(names(small_frame), function(column)
                identical(small_frame[[column]], large_frame[[column]]), logical(1))),
              identical(getME(small, "Zt"), getME(large, "Zt")),
              identical(small@optinfo$control, large@optinfo$control))
    sx <- getME(small, "X")
    lx <- getME(large, "X")
    shared_terms <- colnames(sx)
    assert_close(as.numeric(sx), as.numeric(lx[, shared_terms]))
    added_terms <- setdiff(colnames(lx), shared_terms)
    old_prediction <- drop(sx %*% fixef(small))
    reestimated_prediction <- drop(lx[, shared_terms] %*% fixef(large)[shared_terms])
    added_prediction <- drop(lx[, added_terms, drop = FALSE] %*% fixef(large)[added_terms])
    adjustment <- reestimated_prediction - old_prediction
    small_metrics <- metrics[[paste(crowd_type, small_name)]]
    large_metrics <- metrics[[paste(crowd_type, large_name)]]
    delta <- large_metrics$r2_marginal - small_metrics$r2_marginal
    likelihood_gain <- large_metrics$log_likelihood - small_metrics$log_likelihood
    df <- large_metrics$n_parameters - small_metrics$n_parameters
    saved <- comparisons[comparisons$dataset == DATASET & comparisons$dv == "top" &
      comparisons$crowd_type == crowd_type & comparisons$base_model == small_name &
      comparisons$added_model == large_name, ]
    assert_close(c(delta, 2*likelihood_gain, df, pchisq(2*likelihood_gain, df, lower.tail = FALSE)),
                 c(saved$delta_r2_marginal, saved$chisq, saved$df, saved$p))
    # This exact additive identity describes refitting; its terms are not causal effects.
    fixed_delta <- large_metrics$fixed_variance - small_metrics$fixed_variance
    assert_close(fixed_delta, var(adjustment) + 2*cov(old_prediction, adjustment) +
                   var(added_prediction) + 2*cov(reestimated_prediction, added_prediction))
    # Algebraic split: hold the old denominator for the numerator term, then update it.
    r2_numerator_term <- fixed_delta / small_metrics$total_variance
    r2_denominator_term <- large_metrics$fixed_variance *
      (1/large_metrics$total_variance - 1/small_metrics$total_variance)
    assert_close(delta, r2_numerator_term + r2_denominator_term)
    key <- paste(crowd_type, small_name, large_name)
    changes[[key]] <- data.frame(crowd_type, base_model = small_name, added_model = large_name,
      delta_r2_marginal = delta, likelihood_gain, chisq = 2*likelihood_gain, df, p = saved$p,
      delta_aic = large_metrics$aic-small_metrics$aic, delta_bic = large_metrics$bic-small_metrics$bic,
      fixed_delta, fixed_percent_change = 100*fixed_delta/small_metrics$fixed_variance,
      total_percent_change = 100*(large_metrics$total_variance/small_metrics$total_variance-1),
      old_terms_variance_before = var(old_prediction), old_terms_variance_after = var(reestimated_prediction),
      added_terms_variance = var(added_prediction), twice_cov_old_added = 2*cov(reestimated_prediction, added_prediction),
      adjustment_variance = var(adjustment), twice_cov_old_adjustment = 2*cov(old_prediction, adjustment),
      r2_numerator_term, r2_denominator_term,
      delta_conditional_deviance = large_metrics$conditional_deviance-small_metrics$conditional_deviance,
      delta_spherical_penalty = large_metrics$spherical_penalty-small_metrics$spherical_penalty,
      delta_curvature = large_metrics$curvature-small_metrics$curvature)
    coefficient_changes[[key]] <- data.frame(crowd_type, base_model = small_name, added_model = large_name,
      term = shared_terms, beta_before = fixef(small), beta_after = fixef(large)[shared_terms])
    sample_checks[[key]] <- data.frame(crowd_type, base_model = small_name, added_model = large_name,
      n_obs = nobs(small), trial_identity = TRUE, common_columns = TRUE, random_design = TRUE, settings = TRUE)
  }
}
stopifnot(identical(rownames(model.frame(models$raw$crowd_ent)), rownames(model.frame(models$freq$crowd_ent))))

# ---- Verify existing LaTeX against in-memory formatting, without writing it --
table_environment <- new.env()
table_expressions <- parse(TABLE_SCRIPT)
stopifnot(identical(table_expressions[[length(table_expressions)]], quote(main())))
for (expression in table_expressions[-length(table_expressions)]) eval(expression, table_environment)
table_environment$validate_results(coefficients, summaries, comparisons)
for (crowd_type in CROWD_TYPES) {
  expected_table <- table_environment$build_table(crowd_type, coefficients, summaries, comparisons)
  stopifnot(identical(expected_table, readLines(file.path("manuscript", "tables", paste0("tab_crowdedness_", crowd_type, ".tex")))))
}

# ---- Entropy effect size and descriptive predictor associations --------------
entropy_effects <- do.call(rbind, lapply(CROWD_TYPES, function(crowd_type) {
  model <- models[[crowd_type]]$crowd_ent
  frame <- model.frame(model)
  coef <- summary(model)$coefficients["entropy_c", ]
  critical <- qnorm(1-(1-CI_LEVEL)/2)
  data.frame(crowd_type, beta = coef[1], se = coef[2], z = coef[3], p = coef[4],
    beta_lower = coef[1]-critical*coef[2], beta_upper = coef[1]+critical*coef[2],
    entropy_sd = sd(frame$entropy_c), odds_ratio_one_unit = exp(coef[1]),
    odds_ratio_one_sd = exp(coef[1]*sd(frame$entropy_c)),
    type_entropy_r = cor(frame$log_type_frequency_z, frame$entropy_c),
    frequency_entropy_r = cor(frame$log_freq_c, frame$entropy_c),
    type_frequency_r = cor(frame$log_type_frequency_z, frame$log_freq_c))
}))

# ---- Write separate audit artifacts only after all verification succeeds -----
stopifnot(identical(source_hashes, tools::md5sum(source_paths)))
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)
outputs <- list(model_metrics = do.call(rbind, metrics), comparisons = do.call(rbind, changes),
  fixed_variance_blocks = do.call(rbind, blocks), coefficient_changes = do.call(rbind, coefficient_changes),
  sample_checks = do.call(rbind, sample_checks), entropy_effects = entropy_effects,
  input_manifest_check = manifest,
  source_hashes = data.frame(path = names(source_hashes), md5 = unname(source_hashes)))
for (name in names(outputs)) write.csv(outputs[[name]], file.path(OUTPUT_DIR, paste0(name, ".csv")), row.names = FALSE)
writeLines(unlist(settings), file.path(OUTPUT_DIR, "model_settings.txt"))
writeLines(c(paste("Source run:", run_id), paste("Audit time:", Sys.time()),
             "All assertions passed; no fits performed; source hashes unchanged.",
             "Saved RDS do not embed run_id: numerical/frame agreement is verified, not an embedded run signature.",
             capture.output(sessionInfo())), file.path(OUTPUT_DIR, "verification.txt"))
print(outputs$model_metrics, digits = 10)
print(outputs$comparisons, digits = 10)
message("Audit passed. Separate results: ", OUTPUT_DIR)
