# ==============================================================================
# 1. Load necessary libraries
# ==============================================================================
library(tidyverse)
library(readxl)  # Read Excel files
library(here)    # Path management
library(ggrepel) # Automatically adjust label positions (prevent overlap)
library(ggpubr)  # Used for adding correlation coefficients (stat_cor)

# ==============================================================================
# 2. Configuration Area (Please modify here)
# ==============================================================================

# Input file paths (Assuming local files are Excel or CSV)
# If using two sheets from the same Excel file, use the same path
# If using two separate files, specify paths individually
file_toprate <- "200char_summary_toprate.csv"        # or .xlsx
file_summary_model <- "200char_summary_model_simple_min1_epoch1.csv" # or .xlsx

# Output settings
output_plot <- "200char_toprate_logitgap_simple_min1_lr4.png"

# ==============================================================================
# 3. Data Reading (Smart detection)
# ==============================================================================
read_data <- function(file_path) {
  if (str_detect(file_path, "\\.xlsx?$")) {
    return(read_excel(file_path))
  } else {
    return(read_csv(file_path, show_col_types = FALSE))
  }
}

message("Reading data...")
df_top <- read_data(file_toprate)
df_summary_model <- read_data(file_summary_model) # Corrected variable name to match config

# ==============================================================================
# 4. Data Merging and Cleaning
# ==============================================================================
message("Merging data...")
# Use inner_join to ensure only characters present in both datasets are kept
df_merged <- df_top %>%
  inner_join(df_summary_model, by = c("Item", "Character"))

message(paste("Final sample size for analysis: N =", nrow(df_merged)))

# ==============================================================================
# 5. Plotting: Human TOP Rate vs Model Logit Gap
# ==============================================================================

# Calculate current correlation coefficient for debugging
cor_res <- cor.test(df_merged$TOP_Rate, df_merged$`Logit Gap`)
message(paste("Pearson r =", round(cor_res$estimate, 3), ", p =", round(cor_res$p.value, 3)))

p <- ggplot(df_merged, aes(x = TOP_Rate, y = `Logit Gap`)) +
  
  # A. Scatter plot (Color by TOP Rate; darker color indicates higher difficulty)
  geom_point(aes(color = TOP_Rate), size = 3, alpha = 0.7) +
  scale_color_viridis_c(option = "magma", direction = -1, name = "TOP_rate") +
  
  # B. Trend line (Linear Regression)
  geom_smooth(method = "lm", color = "#2c3e50", fill = "gray80", alpha = 0.2, size = 0.8) +
  
  # C. Automatically label correlation coefficients (R and p-value)
  stat_cor(method = "pearson", label.x.npc = "left", label.y.npc = "top", size = 5) +
  
  # E. Customize axes
  labs(
    title = "Correlation: Human Retrieval Failure vs. Model Logit Gap",
    x = "TOP Rate (Behavioral Difficulty)",
    y = "Model Logit Gap (Computational Uncertainty)"
  ) +
  theme_minimal(base_size = 14) +
  theme(
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold"),
    legend.position = "right"
  )

print(p)


# ==============================================================================
# 6. Additional Plotting: Density Distribution (Charles' Request)
# ==============================================================================
message("Generating Density Plot...")

# Define the output filename for the density plot
output_density_plot <- "200char_logitgap_density_distribution.png"

# Plotting the density of Logit Gap
p_density <- ggplot(df_merged, aes(x = `Logit Gap`)) +
  
  # A. Histogram (The bars) - showing frequency count
  geom_histogram(aes(y = ..density..), binwidth = 1, fill = "#3498db", color = "white", alpha = 0.6) +
  
  # B. Density Curve (The smooth line) - showing the distribution shape
  geom_density(color = "#2c3e50", size = 1) +
  
  # C. Add a vertical line for the mean
  geom_vline(aes(xintercept = mean(`Logit Gap`)), color = "red", linetype = "dashed", size = 0.8) +
  annotate("text", x = mean(df_merged$`Logit Gap`), y = 0, label = "Mean", vjust = -0.5, color = "red", angle = 90, hjust = -0.5) +
  
  # D. Styling
  labs(
    title = "Distribution of Model Logit Gap (Confidence Margin)",
    subtitle = paste0("N = ", nrow(df_merged), " Characters. Shows how confident the model is overall."),
    x = "Logit Gap (Higher = More Confident)",
    y = "Density"
  ) +
  theme_minimal(base_size = 14) +
  theme(
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold")
  )

print(p_density)

ggsave(output_density_plot, plot = p_density, width = 8, height = 6, dpi = 300)
message(paste("✅ Density Plot saved:", output_density_plot))

# ==============================================================================
# 7. Save Output
# ==============================================================================
ggsave(output_plot, plot = p, width = 8, height = 7, dpi = 300)
message(paste("✅ Plot saved:", output_plot))



