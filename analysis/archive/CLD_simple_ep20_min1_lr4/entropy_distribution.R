# ==============================================================================
# 0. Setup & Libraries
# ==============================================================================
library(tidyverse)
library(data.table)
library(hexbin)  # Required for geom_hex
library(viridis) # For better color scales

# ==============================================================================
# 1. CONFIGURATION (Modify this section for each run)
# ==============================================================================
# [INPUT] Path to your evaluation CSV file
input_csv_path <- "evaluation_CLD_simple_ep20_min1_lr4.csv"

# [SETTINGS] Which epoch do you want to analyze?
target_epoch <- 1 

# [OUTPUT] Where to save the image (Filename is auto-generated)
output_filename <- paste0("entropy_wordFreq_CLD_simple_ep20_min1_lr4_epoch1", target_epoch, ".png")

# ==============================================================================
# 2. Data Loading & Preprocessing
# ==============================================================================
message(paste("Loading data from:", input_csv_path))
df <- fread(input_csv_path)

# Filter for the specific epoch
plot_data <- df %>% 
  filter(Epoch == target_epoch)

message(paste("Plotting data for Epoch:", target_epoch, "| Sample size:", nrow(plot_data)))

# ==============================================================================
# 3. Plotting (Hexbin Visualization)
# ==============================================================================
p <- ggplot(plot_data, aes(x = Frequency, y = Entropy)) +
  
  # A. Hexbin Layer: Shows density of points (great for large datasets)
  # 'bins=30' controls the resolution. Higher = smaller hexagons.
  geom_hex(bins = 35) + 
  
  # B. Color Scale: 'viridis' option C (Plasma) is good for contrast
  # 'trans = "log"' helps visualize low-density areas clearly
  scale_fill_viridis_c(option = "C", trans = "log", direction = 1, name = "Count (Log)") +
  
  # C. Trend Line: Visualizes the correlation (Frequency up -> Entropy down)
  geom_smooth(color = "white", method = "gam", size = 1.5, se = FALSE) +
  
  # D. Scales: Log scale for Frequency is mandatory for Zipfian distributions
  scale_x_log10(labels = scales::comma, breaks = c(1, 10, 100, 1000, 10000)) +
  
  # E. Labels & Titles (English for Charles)
  labs(
    title = paste("Entropy Distribution vs. Word Frequency (Epoch", target_epoch, ")"),
    subtitle = "Hexbin density plot. Lower frequency characters show higher model uncertainty.",
    x = "Word Frequency (Log Scale)",
    y = "Entropy (Uncertainty)"
  ) +
  
  # F. Theme: Clean, minimal academic style
  theme_minimal(base_size = 14) +
  theme(
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold"),
    legend.position = "right"
  )

print(p)
# ==============================================================================
# 4. Save Output
# ==============================================================================
# Saving as a wide-format image (High Resolution)
ggsave(output_filename, plot = p, width = 10, height = 6, dpi = 300)

message(paste("✅ Plot successfully saved to:", output_filename))
