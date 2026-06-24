#!/usr/bin/env Rscript
# ============================================================================
# fig_entropy_correlation.R
#
# Purpose: Generate 3×2 scatter plot grid showing character-level correlations
#          between model entropy and (i) TOP rate, (ii) writing latency,
#          across three datasets.
#
# Output:  results/figures/fig_entropy_correlation.pdf
#
# Usage:   Rscript fig_entropy_correlation.R
# ============================================================================

library(here)
library(dplyr)
library(ggplot2)
library(patchwork)

# ── Configuration ──────────────────────────────────────────────────────────────

DATA_FILES <- list(
  Huang        = here("data", "processed", "huang_trials_with_entropy.csv"),
  `Wang Small` = here("data", "processed", "wang_small_trials_with_entropy.csv"),
  `Wang Full`  = here("data", "processed", "wang_full_trials_with_entropy.csv")
)

OUTPUT_FILE <- here("manuscript", "figures", "fig_entropy_correlation_v3.pdf")
dir.create(dirname(OUTPUT_FILE), recursive = TRUE, showWarnings = FALSE)

# ── Aggregate to character level ──────────────────────────────────────────────

aggregate_characters <- function(trial_file, dataset_name) {
  df <- read.csv(trial_file)
  
  top_agg <- df %>%
    filter(as.logical(top_eligible)) %>%
    group_by(Character, Word) %>%
    summarise(top_rate = mean(top_binary, na.rm = TRUE),
              entropy  = first(entropy), .groups = "drop")
  
  rt_agg <- df %>%
    filter(as.logical(rt_eligible), rt <= 10000) %>%
    group_by(Character, Word) %>%
    summarise(mean_log_rt = mean(log_rt, na.rm = TRUE), .groups = "drop")
  
  top_agg %>%
    left_join(rt_agg, by = c("Character", "Word")) %>%
    filter(!is.na(entropy)) %>%
    mutate(dataset = factor(dataset_name,
                            levels = c("Huang", "Wang Small", "Wang Full")))
}

# ── Correlation label ─────────────────────────────────────────────────────────

add_cor_labels <- function(df, x_var, y_var) {
  df %>%
    group_by(dataset) %>%
    summarise(
      r = cor(.data[[x_var]], .data[[y_var]], use = "complete.obs"),
      p = cor.test(.data[[x_var]], .data[[y_var]], use = "complete.obs")$p.value,
      x = min(.data[[x_var]], na.rm = TRUE) +
        0.03 * diff(range(.data[[x_var]], na.rm = TRUE)),
      y = max(.data[[y_var]], na.rm = TRUE) -
        0.05 * diff(range(.data[[y_var]], na.rm = TRUE)),
      .groups = "drop"
    ) %>%
    mutate(
      label = paste0("r = ", formatC(r, format = "f", digits = 2), ", ",
                     ifelse(p < .001, "p < .001",
                            paste0("p = ", sub("^0", "", formatC(p, format = "f", digits = 3)))))
    )
}

# ── Shared theme ──────────────────────────────────────────────────────────────

theme_scatter <- function() {
  theme_minimal(base_size = 10) +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(color = "grey92"),
      panel.border     = element_rect(color = "grey70", fill = NA, linewidth = 0.4),
      strip.text       = element_text(face = "bold", size = 10),
      plot.title       = element_text(face = "bold", size = 11, hjust = 0.5),
      plot.margin      = margin(5, 8, 5, 5)
    )
}

# ── Logit transform with zero/one handling ────────────────────────────────────

logit_transform_vec <- function(p) {
  # Replace exact 0s with half the smallest non-zero value in this group
  # Replace exact 1s with midpoint between largest non-one value and 1
  p_nonzero <- p[p > 0 & !is.na(p)]
  p_nonone  <- p[p < 1 & !is.na(p)]
  floor_val <- min(p_nonzero) / 2
  ceil_val  <- (max(p_nonone) + 1) / 2
  p_adj <- ifelse(p == 0, floor_val, ifelse(p == 1, ceil_val, p))
  log(p_adj / (1 - p_adj))
}

# ── Main ──────────────────────────────────────────────────────────────────────

cat("Aggregating character-level data...\n")
all_chars <- bind_rows(lapply(names(DATA_FILES), function(name) {
  cat("  ", name, "\n")
  aggregate_characters(DATA_FILES[[name]], name)
}))

# Apply logit transform to TOP rate (per dataset for correct zero handling)
all_chars <- all_chars %>%
  group_by(dataset) %>%
  mutate(logit_top = ifelse(!is.na(top_rate), logit_transform_vec(top_rate), NA)) %>%
  ungroup()

cat("Generating figure...\n")

# ── Left column: TOP rate ─────────────────────────────────────────────────────

cor_top <- add_cor_labels(all_chars %>% filter(!is.na(logit_top)),
                          "entropy", "logit_top")

p_top <- ggplot(all_chars %>% filter(!is.na(logit_top)),
                aes(x = entropy, y = logit_top)) +
  geom_point(alpha = 0.35, size = 1.3, color = "#34495e") +
  geom_smooth(method = "lm", color = "#c0392b", fill = "#c0392b",
              alpha = 0.12, linewidth = 0.7) +
  geom_text(data = cor_top, aes(x = x, y = y, label = label),
            hjust = 0, size = 3, color = "#222222", fontface = "italic") +
  facet_wrap(~ dataset, ncol = 1, scales = "free") +
  labs(title = "TOP rate", x = "Entropy", y = "Logit TOP rate") +
  theme_scatter()

# ── Right column: Writing latency ─────────────────────────────────────────────

cor_rt <- add_cor_labels(all_chars %>% filter(!is.na(mean_log_rt)),
                         "entropy", "mean_log_rt")

p_rt <- ggplot(all_chars %>% filter(!is.na(mean_log_rt)),
               aes(x = entropy, y = mean_log_rt)) +
  geom_point(alpha = 0.35, size = 1.3, color = "#34495e") +
  geom_smooth(method = "lm", color = "#c0392b", fill = "#c0392b",
              alpha = 0.12, linewidth = 0.7) +
  geom_text(data = cor_rt, aes(x = x, y = y, label = label),
            hjust = 0, size = 3, color = "#222222", fontface = "italic") +
  facet_wrap(~ dataset, ncol = 1, scales = "free") +
  labs(title = "Writing latency", x = "Entropy", y = "Log latency (ms)") +
  theme_scatter()

# ── Combine ───────────────────────────────────────────────────────────────────

combined <- p_top | p_rt

ggsave(OUTPUT_FILE, combined, width = 7, height = 7.5, dpi = 300)
cat("\n✓ Figure saved to:", OUTPUT_FILE, "\n")
