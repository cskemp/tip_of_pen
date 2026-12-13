# Lexical covariate audit

## Frequency–AoA correlations

Character-level complete cases across all seven predictors; Pearson r and Spearman rho.

| dataset | sample | n_items | n_complete_items | frequency_aoa_r | frequency_aoa_rho |
| --- | --- | --- | --- | --- | --- |
| huang | all | 200 | 200 | -0.182 | -0.199 |
| huang | top | 200 | 200 | -0.182 | -0.199 |
| huang | rt | 200 | 200 | -0.182 | -0.199 |
| wang_small | all | 200 | 200 | -0.182 | -0.199 |
| wang_small | top | 200 | 200 | -0.182 | -0.199 |
| wang_small | rt | 199 | 199 | -0.182 | -0.198 |
| wang_full | all | 1600 | 1592 | -0.533 | -0.528 |
| wang_full | top | 1592 | 1592 | -0.533 | -0.528 |
| wang_full | rt | 1591 | 1591 | -0.532 | -0.528 |

## AoA = 12.5

| dataset | sample | n_items | n_aoa_known | n_aoa_missing | n_aoa_12_5 | pct_of_known | mean_aoa | sd_aoa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| huang | all | 200 | 200 | 0 | 59 | 29.500 | 10.845 | 1.517 |
| huang | top | 200 | 200 | 0 | 59 | 29.500 | 10.845 | 1.517 |
| huang | rt | 200 | 200 | 0 | 59 | 29.500 | 10.845 | 1.517 |
| wang_small | all | 200 | 200 | 0 | 59 | 29.500 | 10.845 | 1.517 |
| wang_small | top | 200 | 200 | 0 | 59 | 29.500 | 10.845 | 1.517 |
| wang_small | rt | 199 | 199 | 0 | 58 | 29.146 | 10.837 | 1.517 |
| wang_full | all | 1600 | 1600 | 0 | 122 | 7.625 | 9.075 | 1.724 |
| wang_full | top | 1592 | 1592 | 0 | 122 | 7.663 | 9.075 | 1.725 |
| wang_full | rt | 1591 | 1591 | 0 | 121 | 7.605 | 9.073 | 1.724 |

## huang: seven-predictor Pearson matrix

| predictor | log_freq | aoa | context_familiarity | phonetic_radical_order | regularity | n_stroke | entropy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| log_freq | 1.000 | -0.182 | 0.442 | 0.210 | -0.150 | 0.054 | -0.570 |
| aoa | -0.182 | 1.000 | -0.075 | -0.112 | 0.148 | 0.059 | 0.251 |
| context_familiarity | 0.442 | -0.075 | 1.000 | 0.138 | -0.111 | 0.024 | -0.311 |
| phonetic_radical_order | 0.210 | -0.112 | 0.138 | 1.000 | -0.200 | 0.084 | -0.081 |
| regularity | -0.150 | 0.148 | -0.111 | -0.200 | 1.000 | 0.004 | 0.219 |
| n_stroke | 0.054 | 0.059 | 0.024 | 0.084 | 0.004 | 1.000 | 0.005 |
| entropy | -0.570 | 0.251 | -0.311 | -0.081 | 0.219 | 0.005 | 1.000 |

## wang_small: seven-predictor Pearson matrix

| predictor | log_freq | aoa | context_familiarity | phonetic_radical_order | regularity | n_stroke | entropy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| log_freq | 1.000 | -0.182 | 0.442 | 0.210 | -0.150 | 0.054 | -0.570 |
| aoa | -0.182 | 1.000 | -0.075 | -0.112 | 0.148 | 0.059 | 0.251 |
| context_familiarity | 0.442 | -0.075 | 1.000 | 0.138 | -0.111 | 0.024 | -0.311 |
| phonetic_radical_order | 0.210 | -0.112 | 0.138 | 1.000 | -0.200 | 0.084 | -0.081 |
| regularity | -0.150 | 0.148 | -0.111 | -0.200 | 1.000 | 0.004 | 0.219 |
| n_stroke | 0.054 | 0.059 | 0.024 | 0.084 | 0.004 | 1.000 | 0.005 |
| entropy | -0.570 | 0.251 | -0.311 | -0.081 | 0.219 | 0.005 | 1.000 |

## wang_full: seven-predictor Pearson matrix

| predictor | log_freq | aoa | context_familiarity | phonetic_radical_order | regularity | n_stroke | entropy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| log_freq | 1.000 | -0.533 | 0.625 | 0.039 | -0.255 | -0.285 | -0.832 |
| aoa | -0.533 | 1.000 | -0.417 | 0.015 | 0.166 | 0.234 | 0.509 |
| context_familiarity | 0.625 | -0.417 | 1.000 | 0.055 | -0.168 | -0.159 | -0.602 |
| phonetic_radical_order | 0.039 | 0.015 | 0.055 | 1.000 | -0.021 | 0.112 | -0.030 |
| regularity | -0.255 | 0.166 | -0.168 | -0.021 | 1.000 | 0.217 | 0.270 |
| n_stroke | -0.285 | 0.234 | -0.159 | 0.112 | 0.217 | 1.000 | 0.271 |
| entropy | -0.832 | 0.509 | -0.602 | -0.030 | 0.270 | 0.271 | 1.000 |

## huang / top: fitted-model VIF

| term | model_vif_base | model_vif_entropy |
| --- | --- | --- |
| log_freq | 1.306 | 1.693 |
| aoa | 1.052 | 1.085 |
| context_familiarity | 1.245 | 1.255 |
| phonetic_radical_order | 1.085 | 1.095 |
| regularity | 1.064 | 1.092 |
| n_stroke | 1.013 | 1.013 |
| entropy | NA | 1.566 |

## huang / rt: fitted-model VIF

| term | model_vif_base | model_vif_entropy |
| --- | --- | --- |
| log_freq | 1.302 | 1.709 |
| aoa | 1.061 | 1.095 |
| context_familiarity | 1.238 | 1.247 |
| phonetic_radical_order | 1.091 | 1.100 |
| regularity | 1.077 | 1.103 |
| n_stroke | 1.014 | 1.014 |
| entropy | NA | 1.589 |

## wang_small / top: fitted-model VIF

| term | model_vif_base | model_vif_entropy |
| --- | --- | --- |
| log_freq | 1.295 | 1.667 |
| aoa | 1.056 | 1.087 |
| context_familiarity | 1.236 | 1.249 |
| phonetic_radical_order | 1.079 | 1.089 |
| regularity | 1.068 | 1.092 |
| n_stroke | 1.008 | 1.008 |
| entropy | NA | 1.544 |

## wang_small / rt: fitted-model VIF

| term | model_vif_base | model_vif_entropy |
| --- | --- | --- |
| log_freq | 1.283 | 1.655 |
| aoa | 1.061 | 1.091 |
| context_familiarity | 1.232 | 1.244 |
| phonetic_radical_order | 1.083 | 1.094 |
| regularity | 1.077 | 1.101 |
| n_stroke | 1.008 | 1.008 |
| entropy | NA | 1.541 |

## wang_full / top: fitted-model VIF

| term | model_vif_base | model_vif_entropy |
| --- | --- | --- |
| log_freq | 1.639 | 2.679 |
| aoa | 1.192 | 1.199 |
| context_familiarity | 1.468 | 1.482 |
| phonetic_radical_order | 1.042 | 1.043 |
| regularity | 1.059 | 1.075 |
| n_stroke | 1.052 | 1.056 |
| entropy | NA | 2.440 |

## wang_full / rt: fitted-model VIF

| term | model_vif_base | model_vif_entropy |
| --- | --- | --- |
| log_freq | 1.969 | 3.600 |
| aoa | 1.415 | 1.430 |
| context_familiarity | 1.626 | 1.677 |
| phonetic_radical_order | 1.020 | 1.020 |
| regularity | 1.101 | 1.111 |
| n_stroke | 1.142 | 1.143 |
| entropy | NA | 3.375 |

NA for entropy in Base means the term is absent.

VIF uses the fixed-slope coefficient correlation matrix, excluding the intercept; all terms have one degree of freedom.
vif.csv also includes trial-weighted and equal-item design VIFs, which need not equal fitted-model VIFs.
AoA counts refer to unique characters, not trials. Wang Small and Huang share the same 200 characters and predictors.
No outcome models were refitted. Every fitted sample and predictor was checked against canonical processed data.
