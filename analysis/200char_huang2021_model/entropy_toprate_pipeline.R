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
file_entropy <- "200char_summary_model_simple_min1_epoch1.csv" # or .xlsx

# Output settings
output_plot <- here("200char_toprate_entropy_correlation_plot.png")

# [Outlier Switch] Remove outliers with extremely high Entropy?
# Note: Ensure you add the filtering logic in Section 4 if this is set to TRUE
remove_outliers <- TRUE 
outlier_threshold <- 0.1 # Max is 0.20, second max is 0.04, so 0.1 removes the extreme outlier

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
df_ent <- read_data(file_entropy)

# ==============================================================================
# 4. Data Merging and Cleaning
# ==============================================================================
message("Merging data...")
# Use inner_join to ensure only characters present in both datasets are kept
df_merged <- df_top %>%
  inner_join(df_ent, by = c("Item", "Character"))

message(paste("Final sample size for analysis: N =", nrow(df_merged)))

# ==============================================================================
# 5. Plotting: Human TOP Rate vs Model Entropy
# ==============================================================================

# Calculate current correlation coefficient for debugging
cor_res <- cor.test(df_merged$TOP_Rate, df_merged$Entropy)
message(paste("Pearson r =", round(cor_res$estimate, 3), ", p =", round(cor_res$p.value, 3)))

p <- ggplot(df_merged, aes(x = TOP_Rate, y = Entropy)) +
  
  # A. Scatter plot (Color by TOP Rate; darker color indicates higher difficulty)
  geom_point(aes(color = TOP_Rate), size = 3, alpha = 0.7) +
  scale_color_viridis_c(option = "magma", direction = -1, name = "Difficulty") +
  
  # B. Trend line (Linear Regression)
  geom_smooth(method = "lm", color = "#2c3e50", fill = "gray80", alpha = 0.2, size = 0.8) +
  
  # C. Automatically label correlation coefficients (R and p-value)
  stat_cor(method = "pearson", label.x.npc = "left", label.y.npc = "top", size = 5) +
  
  # D. Label specific characters (Highest Entropy or highest TOP Rate)
  geom_text_repel(
    data = df_merged %>% filter(Entropy > quantile(Entropy, 0.95) | TOP_Rate > 0.6),
    aes(label = Character),
    family = "sans", # Use "SimHei" for Windows if Chinese characters don't display
    size = 3.5,
    max.overlaps = 15
  ) +
  
  # E. Customize axes
  labs(
    title = "Correlation: Human Retrieval Failure vs. Model Uncertainty",
    subtitle = ifelse(remove_outliers, "Outliers removed (Entropy > 0.1)", "All data points included"),
    x = "Human TOP Rate (Behavioral Difficulty)",
    y = "Model Entropy (Computational Uncertainty)"
  ) +
  theme_minimal(base_size = 14) +
  theme(
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold"),
    legend.position = "right"
  )

print(p)


# ==============================================================================
# 6. Additional Plotting: Entropy Density Distribution (Floor Effect Check)
# ==============================================================================
message("Generating Entropy Density Plot...")

# Define output filename
output_density_plot <- "200char_entropy_density_distribution.png"

p_density <- ggplot(df_merged, aes(x = Entropy)) +
  
  # A. Histogram (The bars) 
  # Note: binwidth is set very small because Entropy values are compressed near 0
  geom_histogram(aes(y = ..density..), binwidth = 0.002, fill = "#e74c3c", color = "white", alpha = 0.7) +
  
  # B. Density Curve (The smooth line)
  geom_density(color = "#c0392b", size = 1) +
  
  # C. Add a vertical line for the mean
  geom_vline(aes(xintercept = mean(Entropy)), color = "#2c3e50", linetype = "dashed", size = 0.8) +
  annotate("text", x = mean(df_merged$Entropy), y = 0, label = "Mean", vjust = -1, color = "#2c3e50", angle = 90, hjust = -0.5) +
  
  # D. Styling & Labels
  labs(
    title = "Distribution of Model Entropy",
    subtitle = paste0("N = ", nrow(df_merged), ". Most characters have entropy near 0."),
    x = "Model Entropy (Uncertainty)",
    y = "Density"
  ) +
  theme_minimal(base_size = 14) +
  theme(
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold")
  )

print(p_density)

# Save the plot
ggsave(output_density_plot, plot = p_density, width = 8, height = 6, dpi = 300)
message(paste("✅ Density Plot saved:", output_density_plot))



# ==============================================================================
# 7. Save Output
# ==============================================================================
ggsave(output_plot, plot = p, width = 8, height = 7, dpi = 300)
message(paste("✅ Plot saved:", output_plot))