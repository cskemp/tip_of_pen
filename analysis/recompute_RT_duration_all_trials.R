library(readxl)
library(here)
library(ggplot2)

# huang2021
df_huang <- read_xlsx(here("data","huanglxwc_tip_of_pen.xlsx"), sheet = "Data")

p_huang_RT <- ggplot(df_huang, aes(x = Preparing.RT)) +
  geom_histogram(aes(y = after_stat(density)), bins = 30) +
  geom_density() +
  labs(title = "Distribution of RT huang2021", x = "RT", y = "Density")

p_huang_DR <- ggplot(df_huang, aes(x = Writing.RT)) +
  geom_histogram(aes(y = after_stat(density)), bins = 30) +
  geom_density() +
  labs(title = "Distribution of DR huang2021", x = "DR", y = "Density")


# wang2020
df_wang <- read_xlsx(here("data","1600char_database_wang2020.xlsx"), sheet = "bytrial")

p_wang_RT <- ggplot(df_wang, aes(x = Latency)) +
  geom_histogram(aes(y = after_stat(density)), bins = 30) +
  geom_density() +
  labs(title = "Distribution of RT wang2020", x = "Latency", y = "Density")

p_wang_DR <- ggplot(df_wang, aes(x = Duration)) +
  geom_histogram(aes(y = after_stat(density)), bins = 30) +
  geom_density() +
  labs(title = "Distribution of DR wang2020", x = "Duration", y = "Density")


# 200 characters
df_200chars <- read.csv(here("data","df_grid_200items_hidden24_ep14_trials.csv"))

p_200chars_nStroke <- ggplot(df_200chars, aes(x = nStroke)) +
  geom_histogram(aes(y = after_stat(density)), bins = 30) +
  geom_density() +
  labs(title = "Distribution of nStroke of 200 chars", x = "nStroke", y = "Density")


# save plot
ggsave(here("figure","RT_distribution_haung2021.png"), plot = p_huang_RT, width = 7, height = 5, dpi = 300)
ggsave(here("figure","RT_distribution_wang2021.png"), plot = p_wang_RT, width = 7, height = 5, dpi = 300)
ggsave(here("figure","DR_distribution_haung2021.png"), plot = p_huang_DR, width = 7, height = 5, dpi = 300)
ggsave(here("figure","DR_distribution_wang2021.png"), plot = p_wang_DR, width = 7, height = 5, dpi = 300)
ggsave(here("figure","nStroke_distribution_200chars.png"), plot = p_200chars_nStroke, width = 7, height = 5, dpi = 300)


