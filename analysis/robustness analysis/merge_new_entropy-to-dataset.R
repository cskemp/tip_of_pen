library(tidyverse)

# ── 1. 删掉错误的列 ──
df_huang <- read_csv(here::here("data/processed/huang_trials.csv"))
df_huang <- df_huang %>% select(-starts_with("entropy_rt"), -starts_with("entropy.rt"))
write_csv(df_huang, here::here("data/processed/huang_trials.csv"))

df_wang_s <- read_csv(here::here("data/processed/wang_small_trials.csv"))
df_wang_s <- df_wang_s %>% select(-starts_with("entropy_rt"), -starts_with("entropy.rt"))
write_csv(df_wang_s, here::here("data/processed/wang_small_trials.csv"))

df_wang_f <- read_csv(here::here("data/processed/wang_full_trials.csv"))
df_wang_f <- df_wang_f %>% select(-starts_with("entropy_rt"), -starts_with("entropy.rt"))
write_csv(df_wang_f, here::here("data/processed/wang_full_trials.csv"))

# ── 2. 加载 model 数据 ──
df_model_200 <- read_csv(here::here("data/processed/model_hidden24_ep17_200items.csv")) %>%
  select(`Target Char`, `Context Word`, Entropy) %>%
  rename(entropy_rt = Entropy)

df_model_full <- read_csv(here::here("data/processed/model_hidden24_ep17.csv")) %>%
  select(`Target Char`, `Context Word`, Entropy) %>%
  rename(entropy_rt = Entropy) %>%
  distinct()

# ── 3. 重新 merge ──
df_huang <- read_csv(here::here("data/processed/huang_trials.csv"))
df_huang <- df_huang %>% left_join(df_model_200, by = c("Character" = "Target Char", "Word" = "Context Word"))
write_csv(df_huang, here::here("data/processed/huang_trials.csv"))

df_wang_s <- read_csv(here::here("data/processed/wang_small_trials.csv"))
df_wang_s <- df_wang_s %>% left_join(df_model_200, by = c("Character" = "Target Char", "Word" = "Context Word"))
write_csv(df_wang_s, here::here("data/processed/wang_small_trials.csv"))

df_wang_f <- read_csv(here::here("data/processed/wang_full_trials.csv"))
df_wang_f <- df_wang_f %>% left_join(df_model_full, by = c("Character" = "Target Char", "Word" = "Context Word"))
write_csv(df_wang_f, here::here("data/processed/wang_full_trials.csv"))
