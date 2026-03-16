# =============================================================================
# Recompute RT (writing latency) and Duration for Huang2021 & Wang2020
# FILTERING: only Correct + TOP trials
#
# Rationale:
#   Our model takes meaning + sound embeddings as input → predicts target character.
#   This assumes successful retrieval of meaning and sound.
#   Therefore, we should only include trials where participants also had
#   successful meaning + sound retrieval:
#     - Correct trials:  meaning ✓, sound ✓, orthography ✓
#     - TOP trials:      meaning ✓, sound ✓, orthography ✗ (retrieval failure)
#   Excluded:
#     - DK (don't know):     meaning retrieval failure → doesn't match model premise
#     - InCW (incorrect):    ambiguous — may have wrong target in mind
#     - NTOP (negative TOP): misrecognized another character as target
#
# Trial coding:
#   Huang2021 `Response` column: CW, PTOP, InCW, DK, NTOP
#   Wang2020  `response(0-correct；2-TOP）` column: 0=correct, 1=DK, 2=TOP, 3=accidental, 4=always wrong
# =============================================================================

library(tidyverse)
library(readxl)
library(here)

# =========================
# 0. Paths (EDIT if needed)
# =========================
huang2021_data_path <- here("data", "huanglxwc_tip_of_pen.xlsx")
wang2020_data_path  <- here("data", "1600char_database_wang2020.xlsx")


# =============================================================================
# 1. Huang2021: Recompute RT & Duration (Correct + TOP only)
# =============================================================================
message("=== Huang2021 ===")

# --- Materials: 200 target characters ---
df_huang2021_material <- read_excel(huang2021_data_path, sheet = "Materials") %>%
  filter(Item >= 1, Item <= 200) %>%
  select(Item, Character, Word)

# --- By-trial data ---
df_huang2021_bytrial <- read_excel(huang2021_data_path, sheet = "Data") %>%
  filter(Item %in% 1:200)

# --- Check trial counts before filtering ---
message("Huang2021 trial counts by Response type:")
print(table(df_huang2021_bytrial$Response, useNA = "always"))

# --- FILTER: keep only CW (correct) and PTOP (positive TOP) ---
df_huang2021_filtered <- df_huang2021_bytrial %>%
  filter(Response %in% c("CW", "PTOP"))

message(sprintf(
  "Huang2021: %d total trials → %d after filtering (CW + PTOP)",
  nrow(df_huang2021_bytrial), nrow(df_huang2021_filtered)
))

# --- RT (Preparing.RT = writing latency) per item ---
df_huang2021_rt <- df_huang2021_filtered %>%
  group_by(Item) %>%
  summarise(
    RT_Huang       = mean(Preparing.RT, na.rm = TRUE),
    RT_Huang_sd    = sd(Preparing.RT, na.rm = TRUE),
    RT_Huang_n     = sum(!is.na(Preparing.RT)),
    .groups = "drop"
  )

# --- Duration (Writing.RT = writing duration) per item ---
df_huang2021_dr <- df_huang2021_filtered %>%
  group_by(Item) %>%
  summarise(
    DR_Huang       = mean(Writing.RT, na.rm = TRUE),
    DR_Huang_sd    = sd(Writing.RT, na.rm = TRUE),
    DR_Huang_n     = sum(!is.na(Writing.RT)),
    .groups = "drop"
  )

# --- TOP rate per item (same as before: TOP Y / (Y + N)) ---
df_huang2021_top <- df_huang2021_filtered %>%
  group_by(Item) %>%
  summarise(
    TOP_Huang_Y     = sum(TOP == "Y", na.rm = TRUE),
    TOP_Huang_N     = sum(TOP == "N", na.rm = TRUE),
    TOP_Huang_Total = TOP_Huang_Y + TOP_Huang_N,
    TOP_Huang       = TOP_Huang_Y / TOP_Huang_Total,
    .groups = "drop"
  )

# --- nStroke per item ---
df_huang2021_stroke <- df_huang2021_filtered %>%
  group_by(Item) %>%
  summarise(nStroke = first(nStroke), .groups = "drop")

# --- Combine all Huang measures ---
df_huang2021_200chars <- df_huang2021_material %>%
  left_join(df_huang2021_top,    by = "Item") %>%
  left_join(df_huang2021_rt,     by = "Item") %>%
  left_join(df_huang2021_dr,     by = "Item") %>%
  left_join(df_huang2021_stroke, by = "Item")

message("Huang2021 recomputed. Summary:")
print(summary(df_huang2021_200chars %>% select(TOP_Huang, RT_Huang, DR_Huang)))


# =============================================================================
# 2. Wang2020: Recompute RT & Duration (Correct + TOP only)
# =============================================================================
message("\n=== Wang2020 ===")

# --- By-trial data ---
df_wang2020_bytrial <- read_excel(wang2020_data_path, sheet = "bytrial")

# The response column has a Chinese name; rename for convenience
resp_col <- names(df_wang2020_bytrial)[1]  # "response(0-correct；2-TOP）"
df_wang2020_bytrial <- df_wang2020_bytrial %>%
  rename(Response_code = !!sym(resp_col))

# --- Check trial counts before filtering ---
message("Wang2020 trial counts by Response code:")
message("  0 = correct, 1 = don't know, 2 = TOP, 3 = accidental error, 4 = always wrong")
print(table(df_wang2020_bytrial$Response_code, useNA = "always"))

# --- FILTER: keep only 0 (correct) and 2 (TOP) ---
df_wang2020_filtered <- df_wang2020_bytrial %>%
  filter(Response_code %in% c(0, 2))

message(sprintf(
  "Wang2020: %d total trials → %d after filtering (0=correct + 2=TOP)",
  nrow(df_wang2020_bytrial), nrow(df_wang2020_filtered)
))

# --- RT (Latency) per item ---
df_wang2020_rt <- df_wang2020_filtered %>%
  mutate(Latency = as.numeric(Latency)) %>%
  group_by(Item, Character) %>%
  summarise(
    RT_Wang       = mean(Latency, na.rm = TRUE),
    RT_Wang_sd    = sd(Latency, na.rm = TRUE),
    RT_Wang_n     = sum(!is.na(Latency)),
    .groups = "drop"
  )

# --- Duration per item ---
df_wang2020_dr <- df_wang2020_filtered %>%
  mutate(Duration = as.numeric(Duration)) %>%
  group_by(Item, Character) %>%
  summarise(
    DR_Wang       = mean(Duration, na.rm = TRUE),
    DR_Wang_sd    = sd(Duration, na.rm = TRUE),
    DR_Wang_n     = sum(!is.na(Duration)),
    .groups = "drop"
  )

# --- TOP rate per item ---
df_wang2020_top_rate <- df_wang2020_filtered %>%
  group_by(Item, Character) %>%
  summarise(
    TOP_Wang_Y     = sum(Response_code == 2, na.rm = TRUE),
    TOP_Wang_N     = sum(Response_code == 0, na.rm = TRUE),
    TOP_Wang_Total = TOP_Wang_Y + TOP_Wang_N,
    TOP_Wang       = TOP_Wang_Y / TOP_Wang_Total,
    .groups = "drop"
  )

# --- Read character-level info (Word column) from Data sheet ---
df_wang2020_info <- read_excel(wang2020_data_path, sheet = "Data") %>%
  select(Item, Character, Word)

# --- Combine all Wang measures ---
df_wang2020_1600chars <- df_wang2020_info %>%
  left_join(df_wang2020_top_rate, by = c("Item", "Character")) %>%
  left_join(df_wang2020_rt,       by = c("Item", "Character")) %>%
  left_join(df_wang2020_dr,       by = c("Item", "Character"))

# --- Subset to the same 200 characters as Huang ---
df_wang2020_200chars <- df_wang2020_1600chars %>%
  semi_join(df_huang2021_200chars %>% select(Character, Word),
            by = c("Character", "Word"))

message("Wang2020 (200-subset) recomputed. Summary:")
print(summary(df_wang2020_200chars %>% select(TOP_Wang, RT_Wang, DR_Wang)))


# =============================================================================
# 3. Merge into single 200-item table (for use in grid scatter plot)
# =============================================================================
message("\n=== Merging ===")

# Load model data (same as your existing script)
model_data_path <- here("result", "evaluation_CLD_simple_ep20_min1_lr4_hidden24.csv")

df_model_raw <- data.table::fread(model_data_path) %>%
  as_tibble() %>%
  rename(
    Target_Char  = `Target Char`,
    Context_Word = `Context Word`,
    Is_Correct   = `Is Correct`
  ) %>%
  filter(Epoch == 14) %>%
  select(Target_Char, Context_Word, Entropy, Is_Correct)

# Restrict model to same 200 items
df_model_ep14 <- df_model_raw %>%
  semi_join(df_huang2021_200chars %>% select(Character, Word),
            by = c("Target_Char" = "Character", "Context_Word" = "Word"))

# --- Final merge ---
df_grid_200items <- df_model_ep14 %>%
  inner_join(
    df_huang2021_200chars %>%
      select(Character, Word, nStroke, TOP_Huang, TOP_Huang_Y, TOP_Huang_N, TOP_Huang_Total, RT_Huang, DR_Huang),
    by = c("Target_Char" = "Character", "Context_Word" = "Word")
  ) %>%
  inner_join(
    df_wang2020_200chars %>%
      select(Character, Word, TOP_Wang, TOP_Wang_Y, TOP_Wang_N, TOP_Wang_Total, RT_Wang, DR_Wang),
    by = c("Target_Char" = "Character", "Context_Word" = "Word")
  ) %>%
  transmute(
    Character     = Target_Char,
    Word          = Context_Word,
    # --- TOP rate ---
    TOP_Huang,
    TOP_Wang,
    # --- RT (writing latency): correct + TOP trials only ---
    RT_Huang,
    logRT_Huang   = log(RT_Huang),
    RT_Wang,
    logRT_Wang    = log(RT_Wang),
    # --- Duration: correct + TOP trials only ---
    # DR_Huang,
    # DR_Wang,
    # --- Model ---
    Entropy,
    ACC           = Is_Correct,
    # --- Lexical variables (for partial correlation later) ---
    logCHR        = NA_real_,   # placeholder: fill from your lexical data
    AoA           = NA_real_,   # placeholder
    context_word_Familiarity = NA_real_,  # placeholder
    phonetic_radical_order   = NA_real_,  # placeholder
    Regularity    = NA_real_,   # placeholder
    nStroke,
    # --- Trial counts (useful for reporting) ---
    TOP_Huang_Y,
    TOP_Huang_N,
    TOP_Huang_Total,
    TOP_Wang_Y,
    TOP_Wang_N,
    TOP_Wang_Total
  )

message(sprintf("Final merged table: %d rows", nrow(df_grid_200items)))

# --- Sanity check ---
cat("\n--- Sanity check: unique items ---\n")
df_grid_200items %>% distinct(Character, Word) %>% nrow() %>% cat("unique Character-Word pairs\n")

cat("\n--- Summary of key variables ---\n")
print(summary(df_grid_200items %>% select(TOP_Huang, TOP_Wang, RT_Huang, RT_Wang, Entropy, ACC)))

# --- Save ---
output_path <- here("data", "df_grid_200items_hidden24_ep14_trials_new.csv")
write.csv(df_grid_200items, output_path, row.names = FALSE)
message(sprintf("Saved to: %s", output_path))


# =============================================================================
# 4. Quick comparison: old (all trials) vs new (correct + TOP only)
# =============================================================================
message("\n=== Comparison: all trials vs correct+TOP ===")

# Recompute RT from ALL trials for comparison
df_huang_all <- df_huang2021_bytrial %>%
  group_by(Item) %>%
  summarise(RT_all = mean(Preparing.RT, na.rm = TRUE), .groups = "drop")

df_compare_huang <- df_huang2021_rt %>%
  inner_join(df_huang_all, by = "Item")

cat("Huang2021 RT correlation (all trials vs correct+TOP):\n")
cat(sprintf("  Pearson r = %.4f\n", cor(df_compare_huang$RT_Huang, df_compare_huang$RT_all)))
cat(sprintf("  Mean RT (all): %.1f ms | Mean RT (CW+PTOP): %.1f ms\n",
            mean(df_compare_huang$RT_all), mean(df_compare_huang$RT_Huang)))
