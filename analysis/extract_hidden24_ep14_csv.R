library(readxl)
library(here)
library(dplyr)

df_hidden24 <- read.csv(here("result", "evaluation_CLD_simple_ep20_min1_lr4_hidden24.csv"))


df_hidden24_ep14 <- df_hidden24 %>% filter(Epoch == 14)

write.csv(df_hidden24_ep14, here("result", "evaluation_CLD_simple_ep20_min1_lr4_hidden24_ep14.csv"), row.names = FALSE)

