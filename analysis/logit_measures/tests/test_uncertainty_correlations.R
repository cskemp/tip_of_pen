#!/usr/bin/env Rscript
# Check score deduplication, linear/rank associations and plotted CSV annotations.
# Run from the repository root; no outputs are written.

# ---- Configuration ----------------------------------------------------------
source("analysis/logit_measures/correlate_uncertainty_measures.R", encoding = "UTF-8")
TEST_TOLERANCE <- 1e-12

# ---- Artificial relationships, including average ranks for ties --------------
x <- 1:10
linear <- correlate_pair(x, -2 * x + 5)
nonlinear <- correlate_pair(x, x^3)
stopifnot(abs(linear$pearson_r + 1) < TEST_TOLERANCE,
          abs(linear$spearman_rho + 1) < TEST_TOLERANCE,
          nonlinear$pearson_r < .99, abs(nonlinear$spearman_rho - 1) < TEST_TOLERANCE)
tied_x <- c(1, 1, 2, 3, 3, 4)
tied_y <- c(1, 2, 2, 4, 3, 4)
tied <- correlate_pair(tied_x, tied_y)
stopifnot(abs(tied$spearman_rho - cor(rank(tied_x), rank(tied_y))) < TEST_TOLERANCE,
          is.finite(tied$spearman_p))
expect_error <- function(expression) {
  failed <- inherits(tryCatch({ force(expression); NULL }, error = identity), "error")
  if (!failed) stop("Invalid input was accepted")
}
expect_error(correlate_pair(rep(1, 5), 1:5))
expect_error(correlate_pair(c(1, NA, 3), 1:3))

# ---- Repeated trials never reweight contexts; different words remain distinct -
toy <- data.frame(Character = c("A", "A", "A", "B"), Word = c("AA", "AA", "AB", "BC"),
  entropy = c(1, 1, 2, 3), deficit_measure = c(-1, -1, -2, NA),
  blocking_measure = c(-2, -2, -1, -3), rt_eligible = FALSE)
scores <- context_scores(toy)
stopifnot(nrow(scores) == 3L, sum(complete.cases(scores[MEASURES])) == 2L,
          sum(scores$Character == "A") == 2L)
bad <- toy
bad$entropy[2] <- 9
expect_error(context_scores(bad))
bad <- toy
bad$entropy[1] <- Inf
expect_error(context_scores(bad))

# ---- Recompute all nine results and inspect the actual plotted points ---------
contexts <- bind_rows(lapply(names(DATA_FILES), function(dataset_name)
  read_contexts(DATA_FILES[[dataset_name]], dataset_name)))
expected <- calculate_correlations(contexts)
saved <- read.csv(OUTPUT_CSV, stringsAsFactors = FALSE)
stopifnot(nrow(saved) == 9L)
for (column in names(expected)) {
  stopifnot(isTRUE(all.equal(saved[[column]], expected[[column]], tolerance = TEST_TOLERANCE)))
}
for (i in seq_len(nrow(PAIRS))) {
  plot <- make_pair_plot(contexts, saved, i)
  built <- ggplot_build(plot)
  stopifnot(nrow(built$layout$layout) == 3L,
    identical(as.integer(table(built$data[[1]]$PANEL)), unname(EXPECTED_MATCHED)),
    nrow(built$data[[2]]) == 3L)
  rows <- saved[saved$measure_x == PAIRS$measure_x[i] & saved$measure_y == PAIRS$measure_y[i], ]
  expected_labels <- paste0("r = ", formatC(rows$pearson_r, format = "f", digits = LABEL_DIGITS),
    ", rho = ", formatC(rows$spearman_rho, format = "f", digits = LABEL_DIGITS), "; n = ", rows$n)
  stopifnot(identical(built$data[[2]]$label, expected_labels),
    isTRUE(all.equal(built$data[[1]]$x, contexts[[PAIRS$measure_x[i]]])),
    isTRUE(all.equal(built$data[[1]]$y, contexts[[PAIRS$measure_y[i]]])))
}
message("Synthetic correlations, context handling, nine CSV rows and nine plot annotations passed.")
