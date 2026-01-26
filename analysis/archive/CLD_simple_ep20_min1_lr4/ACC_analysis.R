# ==========================================
# 1. Load Necessary Packages
# ==========================================
# If you encounter an error saying packages are missing, run the line below:
# install.packages(c("tidyverse", "data.table"))
library(tidyverse)
library(data.table)

# ==========================================
# 2. Load Data
# ==========================================
# Path to your CSV file (Please ensure the path is correct)
csv_path <- "evaluation_CLD_simple_ep20_min1_lr4.csv"

# Use fread for fast reading
print(paste("Loading file:", csv_path, "..."))
df <- fread(csv_path)

# ==========================================
# 3. Core Analysis: Calculate Accuracy per Epoch
# ==========================================
# Logic: The 'Is Correct' column is boolean (TRUE/FALSE). 
# R's mean() function treats TRUE as 1 and FALSE as 0.
# Therefore, mean(`Is Correct`) calculates the accuracy.
epoch_stats <- df %>%
  group_by(Epoch) %>%
  summarise(
    Accuracy = mean(`Is Correct`, na.rm = TRUE),  # Model Accuracy
    Avg_Entropy = mean(Entropy, na.rm = TRUE),    # Average Entropy (Model Uncertainty)
    Sample_Count = n()                            # Sample Count (Should be consistent)
  )

# Print the statistical summary
print("📊 Accuracy Statistics by Epoch:")
print(epoch_stats)

# ==========================================
# 4. Visualization: Plot Accuracy Trend
# ==========================================
# Plotting the Learning Curve
ggplot(epoch_stats, aes(x = Epoch, y = Accuracy)) +
  geom_line(color = "#0073C2", size = 1.2) +   # Blue line
  geom_point(size = 3, color = "#0073C2") +    # Data points
  geom_text(aes(label = scales::percent(Accuracy, accuracy = 0.01)), 
            vjust = -0.5, size = 3.5) +        # Show percentage labels above points
  scale_y_continuous(labels = scales::percent) + # Format Y-axis as percentage
  labs(
    title = "Model Accuracy Trend",
    subtitle = "Analysis of CLD_simple_ep20_min1_lr4",
    x = "Epoch",
    y = "Accuracy"
  ) +
  theme_minimal()

