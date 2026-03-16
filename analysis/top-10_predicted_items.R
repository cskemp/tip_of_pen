# ============================================================
# error_analysis_top10_mismatch_z.R
# Steps:
# 1) load df_all
# 2) select needed columns
# 3) create z-scored mismatch columns for Huang & Wang
# 4) extract top/bottom 10 and save
# ============================================================

library(tidyverse)
library(readxl)
library(here)
library(ggrepel)

# -----------------------
# 0) CONFIG (EDIT HERE)
# -----------------------
# Option A (recommended): use df_all exported from your pipeline
# (should include: Character, Word, Entropy, TOP_Huang, TOP_Wang)
df_all_path <- here("data", "df_grid_200items_hidden24_ep14_trials.csv")


# -----------------------
# 1) LOAD df_all
# -----------------------
df_all <- read_csv(df_all_path,show_col_types = FALSE)

# ---- 1) Keep only what we need ----
df_mis <- df_all %>%
  select(Character, Word, Entropy, TOP_Huang, TOP_Wang) %>%
  drop_na()

# ---- 2) z-score + mismatch ----
# mismatch = z(Entropy) - z(TOP)
df_mis <- df_mis %>%
  mutate(
    zEntropy   = as.numeric(scale(Entropy)),
    zTOP_Huang = as.numeric(scale(TOP_Huang)),
    zTOP_Wang  = as.numeric(scale(TOP_Wang)),
    mismatch_Huang = zEntropy - zTOP_Huang,
    mismatch_Wang  = zEntropy - zTOP_Wang
  )

# ---- 3) helper: extract top/bottom 10 ----
extract_top_bottom10 <- function(df, mismatch_col, label) {
  df0 <- df %>%
    select(Character, Word, Entropy, TOP_Huang, TOP_Wang, all_of(mismatch_col)) %>%
    rename(mismatch = all_of(mismatch_col))
  
  top10 <- df0 %>%
    arrange(desc(mismatch)) %>%
    slice_head(n = 10) %>%
    mutate(direction = "Over-predicted (model harder)", dataset = label)
  
  bottom10 <- df0 %>%
    arrange(mismatch) %>%
    slice_head(n = 10) %>%
    mutate(direction = "Under-predicted (model easier)", dataset = label)
  
  bind_rows(top10, bottom10) %>%
    arrange(direction, desc(mismatch))
}

# ---- 4) results ----
res_h <- extract_top_bottom10(df_mis, "mismatch_Huang", "Huang")
res_w <- extract_top_bottom10(df_mis, "mismatch_Wang",  "Wang")
res_all <- bind_rows(res_h, res_w)

# ---- 5) save ----
write_csv(res_all, here("result", "top10_mismatch_z_entropy_minus_TOP_all.csv"))


