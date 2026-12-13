#!/usr/bin/env Rscript
# Compare entropy-related variance changes across saved retrieval models.
# Run from the repository root:
# Rscript --vanilla analysis/crowdedness_analysis/08_compare_entropy_fit_changes.R
# Reads saved main-analysis and crowdedness RDS/CSV files, without fitting.
# Writes only output/entropy_context_audit/ for comparative diagnostic use.

# ---- Configuration ----------------------------------------------------------
MAIN_DIR <- file.path("analysis", "mixed_effects_entropy", "output")
CROWD_DIR <- file.path("analysis", "crowdedness_analysis", "output")
OUTPUT_DIR <- file.path(CROWD_DIR, "entropy_context_audit")
PROJECT_LIBRARY <- file.path("renv", "library", "windows", "R-4.4", "x86_64-w64-mingw32")
DATASETS <- c("huang", "wang_small", "wang_full")
OUTCOMES <- c("top", "rt")
CONTEXTS <- c("main", "raw", "freq")
REQUIRED_PACKAGES <- c("lme4", "lmerTest", "insight")
TOLERANCE <- 1e-7
R2_TOLERANCE <- 1e-8

# ---- Load installed packages without renv activation or installation --------
if (dir.exists(PROJECT_LIBRARY)) .libPaths(c(PROJECT_LIBRARY, .libPaths()))
if (.Platform$OS.type == "windows") invisible(Sys.setlocale("LC_CTYPE", "Chinese (Simplified)_China.utf8"))
missing_packages <- REQUIRED_PACKAGES[!vapply(REQUIRED_PACKAGES, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_packages)) stop("Missing packages: ", paste(missing_packages, collapse = ", "), ". Nothing was installed.")
library(lme4)
for (function_name in c("glmer", "lmer", "refit", "bootMer")) {
  trace(function_name, where = asNamespace("lme4"),
        tracer = quote(stop("Fitting is disabled in this audit.")), print = FALSE)
}
assert_close <- function(x, y) stopifnot(length(x) == length(y),
  all(is.finite(x)), all(is.finite(y)), all(abs(x-y) < TOLERANCE))
source_files <- unlist(lapply(c(MAIN_DIR, CROWD_DIR), function(path)
  list.files(path, pattern = "\\.(rds|csv)$", full.names = TRUE)))
source_hashes <- tools::md5sum(source_files)
main_summary <- read.csv(file.path(MAIN_DIR, "model_summary.csv"))
crowd_summary <- read.csv(file.path(CROWD_DIR, "model_summary.csv"))

# ---- Extract comparable components and check them against saved summaries ---
read_model <- function(dataset, outcome, context, added) {
  if (context == "main") {
    model_name <- if (added) "entropy" else "base"
    path <- file.path(MAIN_DIR, paste0(dataset, "_", outcome, "_", model_name, ".rds"))
  } else {
    model_name <- if (added) "crowd_ent" else "crowd"
    path <- file.path(CROWD_DIR, paste0(dataset, "_", outcome, "_", context, "_", model_name, ".rds"))
  }
  readRDS(path)
}
extract_components <- function(model) {
  variance <- insight::get_variance(model, tolerance = R2_TOLERANCE)
  fixed <- var(drop(getME(model, "X") %*% fixef(model)))
  assert_close(fixed, variance$var.fixed)
  nonfixed <- variance$var.random + variance$var.residual
  data.frame(fixed, random = variance$var.random, residual = variance$var.residual,
             nonfixed, total = fixed+nonfixed, r2 = fixed/(fixed+nonfixed))
}
results <- decompositions <- sample_checks <- projections <- list()
for (dataset in DATASETS) for (outcome in OUTCOMES) for (context in CONTEXTS) {
  small <- read_model(dataset, outcome, context, FALSE)
  large <- read_model(dataset, outcome, context, TRUE)
  a <- extract_components(small)
  b <- extract_components(large)
  fa <- model.frame(small)
  fb <- model.frame(large)
  stopifnot(identical(rownames(fa), rownames(fb)),
    all(vapply(names(fa), function(column) identical(fa[[column]], fb[[column]]), logical(1))))
  saved <- if (context == "main") main_summary else crowd_summary[crowd_summary$crowd_type == context, ]
  names_pair <- if (context == "main") c("base", "entropy") else c("crowd", "crowd_ent")
  saved <- saved[saved$dataset == dataset & saved$dv == outcome, ]
  assert_close(c(a$r2, b$r2), saved$r2_marginal[match(names_pair, saved$model)])
  x <- getME(large, "X")
  beta <- fixef(large)
  shared <- setdiff(names(beta), "entropy_c")
  existing <- drop(x[, shared, drop = FALSE] %*% beta[shared])
  entropy <- x[, "entropy_c"] * beta[["entropy_c"]]
  original <- drop(getME(small, "X") %*% fixef(small))
  key <- paste(dataset, outcome, context)
  # R2 rises iff dF > F_before * d(nonfixed)/nonfixed_before.
  # This threshold distinguishes the sign without confusing F with R2.
  threshold <- a$fixed * (b$nonfixed-a$nonfixed)/a$nonfixed
  results[[key]] <- data.frame(dataset, outcome, context, n = nobs(small),
    fixed_before = a$fixed, fixed_after = b$fixed, delta_fixed = b$fixed-a$fixed,
    random_before = a$random, random_after = b$random,
    residual_before = a$residual, residual_after = b$residual,
    nonfixed_percent_change = 100*(b$nonfixed/a$nonfixed-1),
    fixed_percent_change = 100*(b$fixed/a$fixed-1),
    total_percent_change = 100*(b$total/a$total-1),
    r2_before = a$r2, r2_after = b$r2, delta_r2 = b$r2-a$r2,
    fixed_change_threshold = threshold, fixed_change_minus_threshold = b$fixed-a$fixed-threshold,
    entropy_beta = beta[["entropy_c"]],
    loglik_gain = as.numeric(logLik(large)-logLik(small)))
  decompositions[[key]] <- data.frame(dataset, outcome, context,
    old_terms_variance_before = var(original), old_terms_variance_after = var(existing),
    entropy_variance = var(entropy), twice_covariance = 2*cov(existing, entropy))
  assert_close(b$fixed, var(existing)+var(entropy)+2*cov(existing, entropy))
  if (context != "main") {
    main_model <- read_model(dataset, outcome, "main", TRUE)
    fm <- model.frame(main_model)
    # Main model row names were reset during screening: verify ordered data values.
    common_equal <- nrow(fm) == nrow(fb) && all(vapply(names(fm), function(column)
      if (is.factor(fm[[column]])) identical(as.character(fm[[column]]), as.character(fb[[column]]))
      else isTRUE(all.equal(fm[[column]], fb[[column]], tolerance = TOLERANCE, scale = 1)), logical(1)))
    stopifnot(common_equal)
    sample_checks[[key]] <- data.frame(dataset, outcome, context, n = nrow(fm), ordered_common_data_equal = common_equal)
    # Deterministic design-matrix projection, not an outcome model or GLMM refit.
    # Shows how much entropy variation remains outside each covariate span.
    lexical <- colnames(getME(main_model, "X"))
    lexical <- setdiff(lexical, "entropy_c")
    spans <- list(lexical = lexical, lexical_type = c(lexical, "log_type_frequency_z"),
                  lexical_type_crowd = shared)
    for (span in names(spans)) {
      residual_entropy <- qr.resid(qr(x[, spans[[span]], drop = FALSE]), x[, "entropy_c"])
      projections[[paste(key, span)]] <- data.frame(dataset, outcome, context, span,
        residual_entropy_fraction = var(residual_entropy)/var(x[, "entropy_c"]))
    }
  }
}

# ---- Save separate diagnostic outputs after checking source preservation ----
stopifnot(identical(source_hashes, tools::md5sum(source_files)))
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)
outputs <- list(comparative_changes = do.call(rbind, results),
  predictor_decomposition = do.call(rbind, decompositions),
  cross_analysis_samples = do.call(rbind, sample_checks),
  entropy_design_projection = do.call(rbind, projections))
for (name in names(outputs)) write.csv(outputs[[name]], file.path(OUTPUT_DIR, paste0(name, ".csv")), row.names = FALSE)
writeLines(c("No fits performed. Original RDS/CSV hashes unchanged. All assertions passed.",
  capture.output(sessionInfo())), file.path(OUTPUT_DIR, "verification.txt"))
print(outputs$comparative_changes, digits = 9)
