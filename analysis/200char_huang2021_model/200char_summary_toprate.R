# ==============================================================================
# Function: Process raw behavioral data, calculate TOP Rate, and align with Item ID


# ==============================================================================
# 0. Load packages
# ==============================================================================
library(tidyverse)
library(readxl) 
library(data.table)

# ==============================================================================
# 1. Configuration Area
# ==============================================================================
excel_path <- "huanglxwc_tip_of_pen.xlsx" 
output_csv_name <- "200char_summary_toprate.csv" # Save for later use in correlation analysis
output_plot_name <- "200char_top_rate_scatter.png"

# ==============================================================================
# 2. Read and Clean Human Data
# ==============================================================================
message("Reading Excel file...")
df_human <- read_excel(excel_path, sheet = "Data")
df_mat   <- read_excel(excel_path, sheet = "Materials")

# Step A: Filter experimental materials (Item 1-200)
human_clean <- df_human %>%
  filter(Item >= 1, Item <= 200)

# Step B: Associate characters (Item -> Character)
human_clean <- human_clean %>%
  left_join(df_mat %>% select(Item, Character), by = "Item")

# Step C: Calculate TOP Rate (Critical Correction)
# Logic: For each character (Item)
# Numerator = Count of TOP == 'Y'
# Denominator = (Count of TOP == 'Y') + (Count of TOP == 'N')
# Note: This naturally excludes 'NA' responses, as 'NA' is neither Y nor N
human_summary <- human_clean %>%
  group_by(Item, Character) %>%
  summarise(
    Count_Y = sum(TOP == "Y", na.rm = TRUE), # Count of ToT occurrences
    Count_N = sum(TOP == "N", na.rm = TRUE), # Count of successful retrieval (No ToT)
    
    # Explicitly calculate denominator to ensure no NA inclusion
    Valid_Total = Count_Y + Count_N, 
    
    # Calculate TOP Rate
    TOP_Rate = Count_Y / Valid_Total,
    
    .groups = "drop"
  ) %>%
  # Filter out cases where Valid_Total is 0 (prevent division by zero, though rare)
  filter(Valid_Total > 0) %>%
  arrange(Item) # Sort by Item 1-200

print(human_summary)

message(paste("Human Data processing complete. Valid characters:", nrow(human_summary)))

# ==============================================================================
# 3. Plotting: Item ID vs TOP Rate (Scatter Plot)
# ==============================================================================
p <- ggplot(human_summary, aes(x = Item, y = TOP_Rate)) +
  
  # 1. Line (Show fluctuation trend / Zig-Zag)
  # Adding a thin line helps visualize "which character suddenly became difficult"
  geom_line(color = "gray80", size = 0.5) +
  
  # 2. Scatter points (Core data)
  geom_point(color = "#2980b9", size = 2, alpha = 0.7) +
  
  # 3. Label the most difficult characters (Optional, for quick check)
  # Label characters with TOP Rate > 0.6
  geom_text(
    data = subset(human_summary, TOP_Rate > 0.6),
    aes(label = Character),
    vjust = -0.5, size = 3, family = "sans" # Note: Use "Heiti TC" or similar for Mac if needed
  ) +
  
  # 4. Settings
  labs(
    title = "Human Tip-of-the-Pen (TOP) Rate per Character",
    subtitle = "Characters 1-200 sorted by Item_ID",
    x = "Item ID (1-200)",
    y = "TOP Rate (Prob. of Retrieval Failure)"
  ) +
  scale_y_continuous(limits = c(0, 1.0)) + # Fix Y-axis to 0-1
  theme_minimal(base_size = 14) +
  theme(
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold")
  )

print(p)

# ==============================================================================
# 4. Save Results (Key for modular pipeline!)
# ==============================================================================

# A. Save Plot
ggsave(output_plot_name, plot = p, width = 10, height = 6, dpi = 300)
message(paste("✅ Plot saved:", output_plot_name))

# B. Save Cleaned Data (Critical Step)
# This allows the next script to read this CSV directly without recalculating from raw Excel
write_csv(human_summary, output_csv_name)
message(paste("✅ Data saved:", output_csv_name))