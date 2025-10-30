library(here)
library(tidyverse)
library(readxl)
library(janitor)


huang_file_path <- here("rawdata", "huanglxwc_tip_of_pen.xlsx")

sheet_name_characters  <- "Materials"
sheet_name_data <- "Data"

characters <- read_excel( huang_file_path, sheet_name_characters, na = "NA" ) %>%
  clean_names()

huang_data <- read_excel( huang_file_path, sheet_name_data, na = "NA" ) %>%
  rename("log_freq" = FreqCount, "aoa" = AoA, "z_wfamiliarity" = zwFamiliarity) %>%
  clean_names() %>%
  mutate( top= recode(top, "Y" = TRUE, "N" = FALSE) ) %>%
  left_join(characters, by = "item") %>%
  select(-item, -word) %>%
  relocate("character", .after = "block")

write_csv(huang_data, here("data", "huanglxwc_tip_of_pen.csv"))
