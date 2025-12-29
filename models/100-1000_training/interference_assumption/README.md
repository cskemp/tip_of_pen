# Model Prediction Analysis & Homophone Observation

## Overview
This folder contains scripts and reports used to analyze the model's prediction behavior.
**Goal:** To extract the model's Top 2 predictions and explore the relationship between the guessed characters and the target characters, specifically looking for phonological patterns.

**Methodology:**
We extracted the character with the highest logit (First Guess) and the second-highest logit (Second Guess) for every sample. We then observed the results from two perspectives:
1.  **Error Analysis:** In incorrect predictions, is there a relationship between the **First Guess** and the **Target**?
2.  **Competition Analysis:** In correct predictions, is there a relationship between the **Second Guess** (Runner-up) and the **Target**?

## File structure

### extract_top2predictions.py
**Main Analysis Tool.**
* **Function:** Runs the model on the full dataset to extract the Top 2 predicted characters and their raw logits.
* **Output:** Generates the `model_top2predictions_report.csv`.

### model_top2predictions_report.csv
The raw data report containing:
* `Target`: Character, Pinyin.
* `Predictions`: First Guess (+Pinyin), Second Guess (+Pinyin).
* `Metrics`: Logit Score, Score Gap.
* `Correct?`: if target same as first guess (T/F)

**Preliminary Observations:**
Based on the raw data, we observed two tendencies:
1.  **Homophone Errors:** In some error cases, the First Guess has the same Pinyin as the Target (e.g., Target `犯` *fan4* -> Guess `贩` *fan4*).
2.  **Frequency Bias:** In many error cases, the model defaults to guessing extremely high-frequency characters (e.g., `没`, `分`), regardless of the sound.