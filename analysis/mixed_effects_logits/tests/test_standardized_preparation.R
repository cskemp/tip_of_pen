# Synthetic data preparation/specification checks; never fits any model.
# Run from repo root: Rscript --vanilla analysis/mixed_effects_logits/tests/test_standardized_preparation.R

# ---- Configuration and isolated script environment --------------------------
analysis_env <- new.env(parent = globalenv())
source("analysis/mixed_effects_logits/02_fit_standardized_measures.R", local = analysis_env)
expect_error <- function(expr) {
  failed <- tryCatch({ force(expr); FALSE }, error = function(e) TRUE)
  stopifnot(failed)
}

# ---- Trial filtering and centering precede shared complete-case selection ----
raw <- data.frame(
  subject = rep(1:2, 4), item = 1:8,
  Character = paste0("C", 1:8), Word = paste0("word", 1:8),
  top_binary = rep(c(0, 1), 4),
  top_eligible = c(TRUE, TRUE, TRUE, TRUE, TRUE, FALSE, TRUE, FALSE),
  rt_eligible = c(TRUE, TRUE, TRUE, FALSE, TRUE, TRUE, FALSE, TRUE),
  rt = c(500, 10000, 10001, 800, 600, 700, 800, 900),
  log_freq = c(1, 2, 3, 4, NA, 6, 7, 8), aoa = 1:8,
  context_familiarity = (1:8) / 10, phonetic_radical_order = rep(c(1, 0), 4),
  regularity = (1:8) / 2, n_stroke = 11:18,
  entropy = c(1, 2, 3, NA, 5, 6, 7, 8),
  target_logit_measure = c(-.8, -.5, -.2, NA, .4, .7, 1, 1.3),
  deficit_measure = c(.1, .3, .5, NA, .9, 1.1, 1.3, 1.5),
  blocking_measure = c(-1, -.7, -.4, NA, .2, .5, .8, 1.1)
)
raw$log_rt <- log(raw$rt)
raw$.source_row <- seq_len(nrow(raw))
top <- analysis_env$prepare_data(raw, "top")
rt <- analysis_env$prepare_data(raw, "rt")
stopifnot(identical(top$.source_row, c(1L, 2L, 3L, 7L)),
          identical(rt$.source_row, c(1L, 2L, 6L, 8L)),
          identical(rownames(top), as.character(top$.source_row)))
eligible_top <- raw[raw$top_eligible, ]
stopifnot(isTRUE(all.equal(top$log_freq_c,
  raw$log_freq[top$.source_row] - mean(eligible_top$log_freq, na.rm = TRUE))))
for (metric in analysis_env$METRICS) {
  # Mean centering only, never division by an outcome-specific SD.
  stopifnot(isTRUE(all.equal(top[[paste0(metric, "_c")]],
    raw[[metric]][top$.source_row] - mean(eligible_top[[metric]], na.rm = TRUE))))
}
stopifnot(all(top$radical_order_c %in% c(-.5, .5)),
          length(analysis_env$MODEL_TERMS) == 4L,
          length(analysis_env$DATASETS) * length(analysis_env$OUTCOMES) * length(analysis_env$MODEL_TERMS) == 24L,
          length(analysis_env$DATASETS) * length(analysis_env$OUTCOMES) * length(analysis_env$METRICS) == 18L)

# ---- Canonical identity and preparation manifests use only tiny test files ---
test_dir <- tempfile("standardized_preparation_")
dir.create(test_dir)
tryCatch({
  analysis_env$CANONICAL_DIR <- test_dir
  canonical <- raw[setdiff(names(raw), c(analysis_env$METRICS, ".source_row"))]
  write.csv(canonical, file.path(test_dir, "huang_trials_with_entropy.csv"), row.names = FALSE)
  # Compare CSV-derived values on both sides, as in the real preparation flow.
  canonical <- read.csv(file.path(test_dir, "huang_trials_with_entropy.csv"))
  analysis_env$EXPECTED_ITEMS[["huang"]] <- 7L
  prepared <- cbind(canonical, raw[analysis_env$METRICS])
  checked <- analysis_env$validate_input(prepared, "huang")
  stopifnot(identical(checked$.source_row, seq_len(nrow(raw))))
  changed <- prepared
  changed$log_freq[1] <- 100
  expect_error(analysis_env$validate_input(changed, "huang"))
  changed <- prepared
  changed$target_logit_measure[1] <- NA_real_
  expect_error(analysis_env$validate_input(changed, "huang"))
  analysis_env$PREPARATION_DIR <- test_dir
  analysis_env$DATA_FILES <- setNames(file.path(test_dir, paste0(analysis_env$DATASETS, ".csv")), analysis_env$DATASETS)
  for (path in analysis_env$DATA_FILES) write.csv(prepared, path, row.names = FALSE)
  writeLines("synthetic_run", file.path(test_dir, "completed_run.txt"))
  writeLines("{}", file.path(test_dir, "run_metadata.json"))
  manifest <- data.frame(run_id = "synthetic_run", dataset = analysis_env$DATASETS,
    path = unname(analysis_env$DATA_FILES), md5 = unname(tools::md5sum(analysis_env$DATA_FILES)), sha256 = "synthetic")
  write.csv(manifest, file.path(test_dir, "output_manifest.csv"), row.names = FALSE)
  stopifnot(analysis_env$validate_preparation()$run_id == "synthetic_run")
  cat("\nchanged", file = analysis_env$DATA_FILES[[1]], append = TRUE)
  expect_error(analysis_env$validate_preparation())
}, finally = unlink(test_dir, recursive = TRUE))
cat("Synthetic R filtering, centering, 24/18 specifications, identity and manifest checks passed; no models fitted.\n")
