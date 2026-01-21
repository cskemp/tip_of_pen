# ==============================================================================
# 1. Load packages
# Function: Extract [ALL] metrics from Model and align with Item ID
# ==============================================================================

library(tidyverse)
library(readxl)
library(data.table)

# ==============================================================================
# 2. Configuration Area (Please modify here)
# ==============================================================================
materials_file <- "huanglxwc_tip_of_pen.xlsx"         # Dictionary file (Materials)
# Please enter the actual path to your model file
model_csv_path <- "../CLD_simple_ep20_min1_lr4/evaluation_CLD_simple_ep20_min1_lr4.csv" 

# Output filename (save full data)
output_csv_name  <- "200char_summary_model_simple_min1_epoch1.csv"


# Define column name mapping
target_epoch <- 1              # Analyze Epoch 1 only
col_context  <- "Context Word" # Word column in model table
col_target   <- "Target Char"  # Target character column in model table

# ==============================================================================
# 3. Data Reading and Cleaning
# ==============================================================================
message("Reading Materials (Dictionary)...")
df_mat <- read_excel(materials_file, sheet = "Materials") %>%
  select(Item, Character, Word) %>%
  filter(Item >= 1, Item <= 200)

message("Reading Model Data...")
df_model <- fread(model_csv_path)

# Step A: Filter Epoch 1
df_model_ep1 <- df_model %>%
  filter(Epoch == target_epoch)

message(paste("Filtered Epoch", target_epoch, "data, starting matching..."))

# ==============================================================================
# 4. Double Matching and [Full Variable] Extraction
# ==============================================================================
model_clean <- df_mat %>%
  inner_join(
    df_model_ep1, 
    by = c(
      "Word" = col_context,      # Match Context Word
      "Character" = col_target   # Match Target Char
    )
  ) %>%
  select(
    # --- 1. Basic Identity Info (from Dictionary) ---
    Item, 
    Character, 
    Word, 
    
    # --- 2. Core Metrics (All variables listed) ---
    Epoch,          # Keep Epoch number
    Frequency,      # Word Frequency
    Entropy,        # Entropy
    `Logit Gap`,    # Logit Gap
    
    # --- 3. Probability and Logit Details ---
    `Top1 Logit`,
    `Top2 Logit`,
    `Top1 Prob`,
    `Top2 Prob`,
    `Prob Gap`,
    
    # --- 4. Prediction Result Details ---
    `Is Correct`,   # Is prediction correct
    `Target Rank`,  # Rank of target character
    `Top1 Char`,    # Who is the top 1 predicted character
    `Top2 Char`     # Who is the top 2 predicted character
  ) %>%
  arrange(Item) # Force sort by Item 1-200

# Check match count
matched_count <- nrow(model_clean)
message(paste("Matching complete! Matched", matched_count, "records."))

if(matched_count != 200) {
  warning(paste("⚠️ Warning: Matched count is not 200! Currently only", matched_count, "."))
} else {
  message("✅ Perfect! Full metrics for 200 characters extracted.")
}

# ==============================================================================
# 5. Save Results
# ==============================================================================

# Save this CSV containing all columns; this is your gold mine for future data mining
write_csv(model_clean, output_csv_name)