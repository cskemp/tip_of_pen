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
library(patchwork)   # for combining plots with independent axes

# ── Configuration ──────────────────────────────────────────────────────────────

DATA_FILES <- list(
  Huang        = here("data", "processed", "huang_trials.csv"),
  `Wang Small` = here("data", "processed", "wang_small_trials.csv"),
  `Wang Full`  = here("data", "processed", "wang_full_trials.csv")
)

OUTPUT_FILE <- here("manuscript", "figures", "fig_entropy_correlation.pdf")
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
    mutate(dataset = dataset_name)
}

# ── Single panel function ─────────────────────────────────────────────────────

make_panel <- function(data, x_var, y_var, y_label,
                       show_x_label = TRUE, show_y_label = TRUE,
                       dataset_label = NULL) {
  
  # Compute correlation
  ct <- cor.test(data[[x_var]], data[[y_var]], use = "complete.obs")
  r_val <- ct$estimate
  p_val <- ct$p.value
  p_txt <- if (p_val < .001) "p < .001" else paste0("p = ", sub("^0", "", formatC(p_val, format = "f", digits = 3)))
  label_txt <- paste0("r = ", formatC(r_val, format = "f", digits = 2), ", ", p_txt)
  
  # Label position: top-left
  x_pos <- min(data[[x_var]], na.rm = TRUE) + 0.02 * diff(range(data[[x_var]], na.rm = TRUE))
  y_pos <- max(data[[y_var]], na.rm = TRUE) - 0.03 * diff(range(data[[y_var]], na.rm = TRUE))
  
  p <- ggplot(data, aes(x = .data[[x_var]], y = .data[[y_var]])) +
    geom_point(alpha = 0.35, size = 1.3, color = "#34495e") +
    geom_smooth(method = "lm", color = "#c0392b", fill = "#c0392b",
                alpha = 0.12, linewidth = 0.7, se = TRUE) +
    annotate("text", x = x_pos, y = y_pos, label = label_txt,
             hjust = 0, size = 3, color = "#222222", fontface = "italic") +
    theme_minimal(base_size = 10) +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(color = "grey92"),
      panel.border     = element_rect(color = "grey70", fill = NA, linewidth = 0.4),
      plot.title       = element_text(size = 10, face = "bold", hjust = 0.5),
      plot.margin      = margin(5, 8, 5, 5)
    )
  
  # Axis labels
  if (show_x_label) {
    p <- p + labs(x = "Entropy")
  } else {
    p <- p + labs(x = NULL) + theme(axis.text.x = element_text())
  }
  
  if (show_y_label) {
    p <- p + labs(y = y_label)
  } else {
    p <- p + labs(y = NULL)
  }
  
  # Dataset label on right side (for rightmost column)
  if (!is.null(dataset_label)) {
    p <- p + ggtitle(NULL) +
      theme(plot.tag = element_text(size = 10, face = "bold", angle = -90),
            plot.tag.position = "right") +
      labs(tag = dataset_label)
  }
  
  return(p)
}

# ── Main ──────────────────────────────────────────────────────────────────────

cat("Aggregating character-level data...\n")
all_data <- lapply(names(DATA_FILES), function(name) {
  cat("  ", name, "\n")
  aggregate_characters(DATA_FILES[[name]], name)
})
names(all_data) <- names(DATA_FILES)

cat("Generating figure...\n")

datasets <- names(DATA_FILES)  # c("Huang", "Wang Small", "Wang Full")

# Build 6 panels (3 datasets × 2 DVs)
panels <- list()
for (i in seq_along(datasets)) {
  ds <- datasets[i]
  df <- all_data[[ds]]
  is_bottom <- (i == length(datasets))
  
  # TOP rate panel
  panels[[paste0(ds, "_top")]] <- make_panel(
    df, "entropy", "top_rate", "TOP rate",
    show_x_label = is_bottom, show_y_label = TRUE,
    dataset_label = NULL
  )
  
  # Latency panel
  panels[[paste0(ds, "_rt")]] <- make_panel(
    df, "entropy", "mean_log_rt", "Writing latency (log ms)",
    show_x_label = is_bottom, show_y_label = TRUE,
    dataset_label = ds
  )
}

# Combine with patchwork: 3 rows × 2 columns
combined <- (panels[[1]] | panels[[2]]) /
  (panels[[3]] | panels[[4]]) /
  (panels[[5]] | panels[[6]])

# Add column titles
combined <- combined +
  plot_annotation(
    title = NULL,
    theme = theme(plot.margin = margin(5, 5, 5, 5))
  )

ggsave(OUTPUT_FILE, combined, width = 7, height = 7.5, dpi = 300)
cat("\n✓ Figure saved to:", OUTPUT_FILE, "\n")