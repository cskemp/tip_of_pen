# Frequency Assumption & Entropy Analysis

## Overview
This folder contains the validation scripts and statistical analysis used to test the **Frequency Assumption**: *Does higher frequency (practice) lead to lower entropy (uncertainty) in the model?*

## File structure

### all_trials
This folder contains the raw, unfiltered output data of correlation of entroy and frequency in all trials from the model across all random seeds.

### correct_trials
This folder contains the raw, unfiltered output data of correlation of entroy and frequency only in correct trials from the model across all random seeds.

### error_analysis
This folder contains the all trials details across all random seeds(all_trials_detailed.csv), and consistent wrong trials in 3 runs(category_A_consistent_error.csv), and the all correct trials arranged ascending order of logit gap.


---------------

# Before smoothing frequency and increasing epoched

### regression_analysis.py

Script that performs a multiple Ordinary Least Squares (OLS) regression to disentangle the factors predicting model uncertainty. It tests three predictors:
1.  **Local Training Frequency** (Practice count).
2.  **Global Corpus Frequency** (General language statistics from *Huang et al., 2021 (SUBTLEX-CH-CHR.xlsx)*).
3.  **Visual Complexity** (Stroke count).

It handles data loading with robust encoding detection (supporting both UTF-8 and GBK) and outputs the statistical significance (P-values) for each factor.

### df_regression.csv

The master dataset used for the regression analysis. It merges the model's calculated Entropy scores with external metadata.
* **Columns:** `Character`, `Entropy`, `LogFreq` (Local), `logCHR_corpus` (Global), `nstrokes` (Complexity).

### regression_result.md

A text file containing the final scientific report of the regression analysis. It summarizes the key findings:
* **Frequency Effect (Confirmed):** Both Local ($\beta = -0.89$) and Global ($\beta = -0.20$) frequency significantly predict lower entropy.
* **Complexity Effect (Null):** Visual complexity (Strokes) does not predict entropy ($p = .59$), confirming the model relies on semantic/phonological retrieval rather than visual processing.