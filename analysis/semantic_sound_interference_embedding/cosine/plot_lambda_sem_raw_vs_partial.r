# =============================================================================
# plot_lambda_sweep_raw_vs_partial.R
#
# Visualize the lambda sensitivity sweep for semantic crowdedness:
#   - Raw Pearson r(log interference, Entropy)
#   - Partial r controlling for log type frequency
#   - Star annotations (*/**/***) above points for significance
#
# Input:  SEMANTIC_cosine_partial_correlations_by_lambda.csv
# Output: Three figures (saved as PDF + PNG)
# =============================================================================

library(tidyverse)
library(here)


# ---- 0. Config ----

INPUT_CSV  <- here("data","SEMANTIC_cosine_partial_correlations_by_lambda.csv")
FIGURE_DIR <- here("figure/cosine/semantic_interference")

dir.create(FIGURE_DIR, recursive = TRUE, showWarnings = FALSE)


# ---- 1. Load & prepare data ----

df <- read_csv(INPUT_CSV, show_col_types = FALSE) %>%
  filter(dv == "Entropy")

# Lambda as ordered factor
lambda_levels <- c("0", "1e-05", "1e-04", "0.001", "0.01",
                   "0.05", "0.1", "0.5", "1", "2", "5", "10", "20")

df <- df %>%
  mutate(
    lambda_label = case_when(
      lambda == 0      ~ "0",
      lambda == 1e-05  ~ "1e-05",
      lambda == 1e-04  ~ "1e-04",
      lambda == 0.001  ~ "0.001",
      lambda == 0.01   ~ "0.01",
      lambda == 0.05   ~ "0.05",
      lambda == 0.1    ~ "0.1",
      lambda == 0.5    ~ "0.5",
      lambda == 1      ~ "1",
      lambda == 2      ~ "2",
      lambda == 5      ~ "5",
      lambda == 10     ~ "10",
      lambda == 20     ~ "20",
      TRUE             ~ as.character(lambda)
    ),
    lambda_label = factor(lambda_label, levels = lambda_levels),
    lambda_idx   = as.numeric(lambda_label),
    freq = factor(freq, levels = c("none", "raw", "log")),
    # Significance stars
    sig_raw = case_when(
      p_raw < .001 ~ "***",
      p_raw < .01  ~ "**",
      p_raw < .05  ~ "*",
      TRUE         ~ ""
    ),
    sig_partial = case_when(
      p_partial < .001 ~ "***",
      p_partial < .01  ~ "**",
      p_partial < .05  ~ "*",
      TRUE             ~ ""
    )
  )

# Pivot to long format
df_long <- df %>%
  select(freq, lambda_idx, lambda_label,
         r_raw, r_partial, sig_raw, sig_partial) %>%
  pivot_longer(
    cols      = c(r_raw, r_partial),
    names_to  = "corr_type",
    values_to = "r"
  ) %>%
  mutate(
    sig = ifelse(corr_type == "r_raw", sig_raw, sig_partial),
    corr_type = factor(
      corr_type,
      levels = c("r_raw", "r_partial"),
      labels = c("Raw Pearson r", "Partial r (controlling log type freq)")
    )
  ) %>%
  select(-sig_raw, -sig_partial)


# ---- 2. Scales ----

freq_colors <- c("none" = "#888780", "raw" = "#3266AD", "log" = "#D85A30")
freq_shapes <- c("none" = 16, "raw" = 15, "log" = 17)


# ---- 3. Vertical offset for stars to avoid overlap ----
# When three freq lines are close, stagger the star labels.

df_long <- df_long %>%
  mutate(
    nudge_y = case_when(
      freq == "log"  ~  0.025,
      freq == "none" ~  0.015,
      freq == "raw"  ~ -0.010,
    )
  )


# ---- 4. FIGURE 1: Side-by-side panels with star annotations ----

p_panels <- ggplot(df_long,
                   aes(x = lambda_idx, y = r,
                       color = freq, shape = freq, group = freq)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "grey70", linewidth = 0.4) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 2) +
  geom_text(
    data = df_long %>% filter(sig != ""),
    aes(y = r + nudge_y, label = sig),
    size = 2.5, show.legend = FALSE, fontface = "bold"
  ) +
  facet_wrap(~ corr_type, nrow = 1) +
  scale_x_continuous(breaks = 1:13, labels = lambda_levels) +
  scale_color_manual(
    values = freq_colors,
    labels = c("none" = "freq = none", "raw" = "freq = raw", "log" = "freq = log")
  ) +
  scale_shape_manual(
    values = freq_shapes,
    labels = c("none" = "freq = none", "raw" = "freq = raw", "log" = "freq = log")
  ) +
  scale_y_continuous(breaks = seq(0, 0.6, by = 0.1)) +
  coord_cartesian(ylim = c(-0.05, 0.62)) +
  labs(
    x     = expression(lambda[sem]),
    y     = "Correlation with entropy (r)",
    color = NULL, shape = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position    = "bottom",
    panel.grid.major   = element_line(color = "grey92", linewidth = 0.3),
    panel.grid.minor   = element_blank(),
    strip.text         = element_text(face = "bold", size = 12, margin = margin(b = 8)),
    axis.text.x        = element_text(angle = 45, hjust = 1, size = 8),
    plot.margin        = margin(15, 20, 10, 10)
  )

print(p_panels)

# ggsave(file.path(FIGURE_DIR, "lambda_sweep_raw_vs_partial_panels.pdf"),
#        p_panels, width = 10, height = 5.5)
ggsave(file.path(FIGURE_DIR, "lambda_sweep_raw_vs_partial_panels.png"),
        p_panels, width = 10, height = 5.5, dpi = 300)
# cat("Saved: lambda_sweep_raw_vs_partial_panels.pdf/png\n")


# ---- 5. FIGURE 2: Overlay (solid=raw, dashed=partial) with stars on partial only ----

# Stars only on partial curves to keep it clean
df_partial_stars <- df %>%
  filter(sig_partial != "") %>%
  mutate(
    nudge_y = case_when(
      freq == "log"  ~  0.025,
      freq == "none" ~  0.015,
      freq == "raw"  ~ -0.015,
    )
  )

p_overlay <- ggplot(df, aes(x = lambda_idx, color = freq, shape = freq, group = freq)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "grey70", linewidth = 0.4) +
  # Raw (solid, no stars — almost all are ***)
  geom_line(aes(y = r_raw, linetype = "Raw Pearson r"), linewidth = 0.9) +
  geom_point(aes(y = r_raw), size = 2.5) +
  # Partial (dashed)
  geom_line(aes(y = r_partial, linetype = "Partial r (ctrl log type freq)"), linewidth = 0.9) +
  geom_point(aes(y = r_partial), size = 2, alpha = 0.7) +
  # Stars on partial points only
  geom_text(
    data = df_partial_stars,
    aes(y = r_partial + nudge_y, label = sig_partial),
    size = 3, show.legend = FALSE, fontface = "bold"
  ) +
  scale_x_continuous(breaks = 1:13, labels = lambda_levels) +
  scale_color_manual(
    values = freq_colors,
    labels = c("none" = "freq = none", "raw" = "freq = raw", "log" = "freq = log")
  ) +
  scale_shape_manual(
    values = freq_shapes,
    labels = c("none" = "freq = none", "raw" = "freq = raw", "log" = "freq = log")
  ) +
  scale_linetype_manual(
    values = c("Raw Pearson r" = "solid", "Partial r (ctrl log type freq)" = "dashed")
  ) +
  coord_cartesian(ylim = c(-0.05, 0.62)) +
  labs(
    x        = expression(lambda[sem]),
    y        = "Correlation with entropy",
    color    = NULL, shape = NULL, linetype = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position    = "bottom",
    legend.box         = "vertical",
    panel.grid.minor   = element_blank(),
    panel.grid.major.x = element_blank(),
    axis.text.x        = element_text(angle = 45, hjust = 1, size = 9),
    plot.margin        = margin(10, 15, 10, 10)
  ) +
  guides(
    color    = guide_legend(order = 1),
    shape    = guide_legend(order = 1),
    linetype = guide_legend(order = 2)
  )

print(p_overlay)

# ggsave(file.path(FIGURE_DIR, "lambda_sweep_raw_vs_partial_overlay.pdf"),
#        p_overlay, width = 8, height = 5.5)
# ggsave(file.path(FIGURE_DIR, "lambda_sweep_raw_vs_partial_overlay.png"),
#        p_overlay, width = 8, height = 5.5, dpi = 300)
# cat("Saved: lambda_sweep_raw_vs_partial_overlay.pdf/png\n")


# ---- 6. FIGURE 3: Difference (frequency contribution) ----

df_diff <- df %>%
  mutate(r_diff = r_raw - r_partial)

p_diff <- ggplot(df_diff, aes(x = lambda_idx, y = r_diff,
                              color = freq, shape = freq, group = freq)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "grey70", linewidth = 0.4) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 2.5) +
  # Annotate lambda=0 values
  geom_text(
    data = df_diff %>% filter(lambda_idx == 1),
    aes(label = sprintf("%.2f", r_diff)),
    vjust = -1.2, size = 3, show.legend = FALSE
  ) +
  scale_x_continuous(breaks = 1:13, labels = lambda_levels) +
  scale_color_manual(
    values = freq_colors,
    labels = c("none" = "freq = none", "raw" = "freq = raw", "log" = "freq = log")
  ) +
  scale_shape_manual(
    values = freq_shapes,
    labels = c("none" = "freq = none", "raw" = "freq = raw", "log" = "freq = log")
  ) +
  labs(
    x     = expression(lambda[sem]),
    y     = expression(Delta * r ~~ "(raw - partial = frequency contribution)"),
    color = NULL, shape = NULL,
    title = "Type frequency contribution to crowdedness-entropy correlation"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position    = "bottom",
    panel.grid.minor   = element_blank(),
    panel.grid.major.x = element_blank(),
    axis.text.x        = element_text(angle = 45, hjust = 1, size = 9),
    plot.title         = element_text(size = 12, face = "bold"),
    plot.margin        = margin(10, 15, 10, 10)
  )

print(p_diff)

# ggsave(file.path(FIGURE_DIR, "lambda_sweep_freq_contribution.pdf"),
#        p_diff, width = 8, height = 5)
# ggsave(file.path(FIGURE_DIR, "lambda_sweep_freq_contribution.png"),
#        p_diff, width = 8, height = 5, dpi = 300)
# cat("Saved: lambda_sweep_freq_contribution.pdf/png\n")


# ---- 7. Summary table ----

summary_table <- df %>%
  select(freq, lambda_label, r_raw, sig_raw, r_partial, sig_partial) %>%
  mutate(
    r_raw     = round(r_raw, 4),
    r_partial = round(r_partial, 4),
    r_diff    = round(r_raw - r_partial, 4)
  )

cat("\n========== Summary: Entropy correlations across lambda ==========\n")
print(summary_table, n = 50)

cat("\nDone.\n")