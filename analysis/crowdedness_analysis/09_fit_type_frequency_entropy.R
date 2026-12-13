#!/usr/bin/env Rscript
# Isolate the role of type frequency in entropy-related TOP fit changes.
# Run from the repository root:
# Rscript --vanilla analysis/crowdedness_analysis/09_fit_type_frequency_entropy.R
# Fits only Wang Full TOP: lexical predictors + type frequency + entropy.
# Reads canonical processed crowdedness trials and saved comparison models.
# Saves a separate model and diagnostic comparisons in output/type_entropy_check/.
# A saved supplemental fit is reused on subsequent runs; original fits are untouched.

# ---- Configuration ----------------------------------------------------------
CROWD_DIR <- file.path("analysis", "crowdedness_analysis", "output")
MAIN_DIR <- file.path("analysis", "mixed_effects_entropy", "output")
OUTPUT_DIR <- file.path(CROWD_DIR, "type_entropy_check")
MODEL_PATH <- file.path(OUTPUT_DIR, "wang_full_top_type_entropy.rds")
TRIAL_FILE <- file.path("data", "processed", "wang_full_trials_with_entropy_crowdedness.csv")
PROJECT_LIBRARY <- file.path("renv", "library", "windows", "R-4.4", "x86_64-w64-mingw32")
REQUIRED_PACKAGES <- c("lme4", "insight", "performance")
CENTER_COLUMNS <- c("log_freq", "aoa", "context_familiarity", "regularity", "n_stroke", "entropy")
SCALE_COLUMNS <- c("log_sem_crowdedness", "log_sound_crowdedness", "log_type_frequency")
LEXICAL_TERMS <- c("log_freq_c", "aoa_c", "context_familiarity_c", "radical_order_c", "regularity_c", "n_stroke_c")
OPTIMIZER <- "bobyqa"
MAX_FUNCTION_EVALUATIONS <- 2e5
N_AGQ <- 1L
RADICAL_ORDER_CODE <- .5
NUMERICAL_TOLERANCE <- 1e-7
R2_TOLERANCE <- 1e-8
SINGULARITY_TOLERANCE <- 1e-4
SOURCE_MODELS <- c(
  lexical = file.path(MAIN_DIR, "wang_full_top_base.rds"),
  lexical_entropy = file.path(MAIN_DIR, "wang_full_top_entropy.rds"),
  type = file.path(CROWD_DIR, "wang_full_top_raw_base.rds"),
  raw_crowd = file.path(CROWD_DIR, "wang_full_top_raw_crowd.rds"),
  raw_entropy = file.path(CROWD_DIR, "wang_full_top_raw_crowd_ent.rds"),
  freq_crowd = file.path(CROWD_DIR, "wang_full_top_freq_crowd.rds"),
  freq_entropy = file.path(CROWD_DIR, "wang_full_top_freq_crowd_ent.rds"))
COMPARISONS <- data.frame(
  small = c("lexical", "type", "raw_crowd", "freq_crowd", "lexical", "lexical_entropy", "type_entropy", "type_entropy"),
  large = c("lexical_entropy", "type_entropy", "raw_entropy", "freq_entropy", "type", "type_entropy", "raw_entropy", "freq_entropy"))

# ---- Installed dependencies and numerical checks ----------------------------
if (dir.exists(PROJECT_LIBRARY)) .libPaths(c(PROJECT_LIBRARY, .libPaths()))
if (.Platform$OS.type == "windows") invisible(Sys.setlocale("LC_CTYPE", "Chinese (Simplified)_China.utf8"))
missing_packages <- REQUIRED_PACKAGES[!vapply(REQUIRED_PACKAGES, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_packages)) stop("Missing R packages: ", paste(missing_packages, collapse = ", "), ". No packages were installed.")
library(lme4)
assert_close <- function(x, y) stopifnot(length(x) == length(y), all(is.finite(x)),
                                       all(is.finite(y)), all(abs(x-y) < NUMERICAL_TOLERANCE))
source_files <- c(TRIAL_FILE, unname(SOURCE_MODELS),
  list.files(CROWD_DIR, pattern = "\\.(csv|txt|log)$", full.names = TRUE),
  file.path("manuscript", "tables", c("tab_crowdedness_raw.tex", "tab_crowdedness_freq.tex")))
source_hashes <- tools::md5sum(source_files)
models <- lapply(SOURCE_MODELS, readRDS)
manifest <- read.csv(file.path(CROWD_DIR, "input_manifest.csv"))
stopifnot(unname(tools::md5sum(TRIAL_FILE)) == manifest$md5[manifest$dataset == "wang_full"])

# ---- Reproduce screening and scaling from canonical processed trials --------
df <- read.csv(TRIAL_FILE)
df$.trial_row <- seq_len(nrow(df))
df <- df[which(as.logical(df$top_eligible)), , drop = FALSE]
for (column in CENTER_COLUMNS) df[[paste0(column, "_c")]] <- df[[column]] - mean(df[[column]], na.rm = TRUE)
for (column in SCALE_COLUMNS) df[[paste0(column, "_z")]] <- as.numeric(scale(df[[column]]))
df$radical_order_c <- ifelse(df$phonetic_radical_order == 1, RADICAL_ORDER_CODE, -RADICAL_ORDER_CODE)
df$subject <- factor(df$subject)
df$item <- factor(df$item)
# Retain the original crowdedness sample even though the new formula omits it.
required <- c(paste0(CENTER_COLUMNS, "_c"), paste0(SCALE_COLUMNS, "_z"), "radical_order_c")
df <- df[complete.cases(df[, required]), , drop = FALSE]
rownames(df) <- as.character(df$.trial_row)
stopifnot(identical(rownames(df), rownames(model.frame(models$raw_entropy))))
for (column in names(model.frame(models$raw_entropy))) {
  saved <- model.frame(models$raw_entropy)[[column]]
  if (is.factor(saved)) stopifnot(identical(as.character(saved), as.character(df[[column]])))
  else assert_close(saved, df[[column]])
}
stopifnot(all(df$top_binary %in% c(0, 1)), !anyNA(df[, c("top_binary", "subject", "item")]))
model_formula <- as.formula(paste("top_binary ~", paste(c(LEXICAL_TERMS,
  "log_type_frequency_z", "entropy_c", "(1 | subject)", "(1 | item)"), collapse = " + ")))

# ---- Fit the single authorized model, preserving it before extraction --------
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)
if (file.exists(MODEL_PATH)) {
  message("Reusing the saved supplemental model; no new fitting.")
  supplemental <- readRDS(MODEL_PATH)
  stopifnot(identical(formula(supplemental)[[3]], model_formula[[3]]))
} else {
  fit_warnings <- fit_messages <- character()
  writeLines(c(paste("Started:", Sys.time()), paste("Input MD5:", unname(tools::md5sum(TRIAL_FILE))),
    capture.output(model_formula), capture.output(sessionInfo())), file.path(OUTPUT_DIR, "fit_session.txt"))
  message("Fitting one Wang Full TOP model: lexical + type frequency + entropy.")
  fit_start <- Sys.time()
  supplemental <- withCallingHandlers(
    glmer(model_formula, data = df, family = binomial(link = "logit"), nAGQ = N_AGQ,
      control = glmerControl(optimizer = OPTIMIZER, optCtrl = list(maxfun = MAX_FUNCTION_EVALUATIONS))),
    warning = function(w) { fit_warnings <<- c(fit_warnings, conditionMessage(w)); invokeRestart("muffleWarning") },
    message = function(m) { fit_messages <<- c(fit_messages, conditionMessage(m)); invokeRestart("muffleMessage") })
  saveRDS(supplemental, MODEL_PATH)
  writeLines(c(paste("Finished:", Sys.time()), paste("Elapsed seconds:", as.numeric(difftime(Sys.time(), fit_start, units = "secs"))),
    "Warnings:", fit_warnings, "Messages:", fit_messages, capture.output(str(supplemental@optinfo))),
    file.path(OUTPUT_DIR, "fit_diagnostics.txt"))
}
models$type_entropy <- supplemental
stopifnot(identical(rownames(model.frame(supplemental)), rownames(df)))
for (column in names(model.frame(supplemental))) {
  actual <- model.frame(supplemental)[[column]]
  if (is.factor(actual)) stopifnot(identical(as.character(actual), as.character(df[[column]])))
  else assert_close(actual, df[[column]])
}

# ---- Extract fit, variance and coefficient evidence for all saved models -----
model_metrics <- function(model, name) {
  variance <- insight::get_variance(model, tolerance = R2_TOLERANCE)
  fixed <- var(drop(getME(model, "X") %*% fixef(model)))
  total <- fixed + variance$var.random + variance$var.residual
  r2 <- performance::r2_nakagawa(model, tolerance = R2_TOLERANCE, ci = NULL)
  assert_close(c(fixed, fixed/total), c(variance$var.fixed, r2$R2_marginal))
  vc <- as.data.frame(VarCorr(model))
  data.frame(model = name, n = nobs(model), fixed_variance = fixed,
    item_variance = vc$vcov[vc$grp == "item"], subject_variance = vc$vcov[vc$grp == "subject"],
    random_variance = variance$var.random, distribution_variance = variance$var.distribution,
    total_variance = total, r2_marginal = r2$R2_marginal, r2_conditional = r2$R2_conditional,
    loglik = as.numeric(logLik(model)), n_parameters = attr(logLik(model), "df"), aic = AIC(model), bic = BIC(model),
    singular = isSingular(model, tol = SINGULARITY_TOLERANCE),
    optimizer_ok = all(model@optinfo$conv$opt == 0),
    convergence_messages = paste(model@optinfo$conv$lme4$messages, collapse = " | "))
}
metrics <- do.call(rbind, Map(model_metrics, models, names(models)))
coefs <- do.call(rbind, lapply(names(models), function(name) {
  s <- summary(models[[name]])$coefficients
  data.frame(model = name, term = rownames(s), beta = s[, 1], se = s[, 2], z = s[, 3], p = s[, 4])
}))

# ---- Compare nested models and separate old/new fixed predictor components ---
compare_pair <- function(small_name, large_name) {
  small <- models[[small_name]]
  large <- models[[large_name]]
  sx <- getME(small, "X")
  lx <- getME(large, "X")
  shared <- colnames(sx)
  added <- setdiff(colnames(lx), shared)
  assert_close(as.numeric(sx), as.numeric(lx[, shared, drop = FALSE]))
  # The main-analysis script resets trial row names; numerical designs must match.
  stopifnot(identical(unname(getME(small, "Zt")), unname(getME(large, "Zt"))))
  assert_close(model.response(model.frame(small)), model.response(model.frame(large)))
  a <- metrics[metrics$model == small_name, ]
  b <- metrics[metrics$model == large_name, ]
  lrt <- anova(small, large, refit = FALSE)
  old_after <- drop(lx[, shared, drop = FALSE] %*% fixef(large)[shared])
  added_prediction <- drop(lx[, added, drop = FALSE] %*% fixef(large)[added])
  assert_close(b$fixed_variance, var(old_after)+var(added_prediction)+2*cov(old_after, added_prediction))
  data.frame(small = small_name, large = large_name, delta_r2 = b$r2_marginal-a$r2_marginal,
    chisq = lrt$Chisq[2], df = lrt$Df[2], p = lrt$`Pr(>Chisq)`[2],
    delta_aic = b$aic-a$aic, delta_bic = b$bic-a$bic,
    delta_fixed_variance = b$fixed_variance-a$fixed_variance,
    delta_random_variance = b$random_variance-a$random_variance,
    original_terms_variance_before = a$fixed_variance, original_terms_variance_after = var(old_after),
    added_terms_variance = var(added_prediction), twice_covariance = 2*cov(old_after, added_prediction))
}
comparisons <- do.call(rbind, Map(compare_pair, COMPARISONS$small, COMPARISONS$large))

# ---- Save only separate supplemental outputs and verify original preservation -
stopifnot(identical(source_hashes, tools::md5sum(source_files)))
write.csv(metrics, file.path(OUTPUT_DIR, "model_metrics.csv"), row.names = FALSE)
write.csv(coefs, file.path(OUTPUT_DIR, "coefficients.csv"), row.names = FALSE)
write.csv(comparisons, file.path(OUTPUT_DIR, "comparisons.csv"), row.names = FALSE)
write.csv(data.frame(path = names(source_hashes), md5 = unname(source_hashes)),
          file.path(OUTPUT_DIR, "original_file_hashes.csv"), row.names = FALSE)
writeLines(c("Trial/covariate/design checks and R2 reconstruction passed; original files unchanged.",
  capture.output(sessionInfo())), file.path(OUTPUT_DIR, "verification.txt"))
print(metrics, digits = 10)
print(comparisons, digits = 10)
message("Supplemental model and comparisons saved to ", OUTPUT_DIR)
