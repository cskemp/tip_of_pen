======================================================================
INTERFERENCE WITH COSINE DISTANCE
======================================================================

[1/6] Loading target dataset ...
  200 rows

[2/6] Loading SEMANTIC embeddings ...
  Loading: preprocessing/CLD_dicts_embedding/word_meaning_embeddings.pt
  Instances: 106844, dim: 768, unique chars: 4677, missing: 0

============================================================
DIAGNOSTIC: SEMANTIC — cosine vs Euclidean
============================================================
  Instances: 106844, dim: 768
  Norm — mean: 21.0291, std: 0.4568

  COSINE distance (sampled 2000 instances):
    Range: [0.002452, 1.047725]
      0th pctl: 0.002452
      1th pctl: 0.328535
      5th pctl: 0.442876
     10th pctl: 0.496056
     25th pctl: 0.574525
     50th pctl: 0.644476
     75th pctl: 0.705156
     90th pctl: 0.759546
     95th pctl: 0.793426
     99th pctl: 0.860956
    100th pctl: 1.047725
    Mean: 0.634697, SD: 0.107542
    CV (SD/Mean): 0.1694
    Fraction = 0: 0.0000

  EUCLIDEAN distance (for comparison):
    Range: [1.428118, 31.503177]
    Mean: 23.594463, SD: 2.286481
    CV (SD/Mean): 0.0969

  → Cosine CV = 0.1694 vs Euclidean CV = 0.0969
  → Cosine has MORE relative spread → better discrimination ✓

  Same-char cosine dist (N=103): mean=0.377777, max=0.689338
  Diff-char cosine dist (N=124647): mean=0.629834, min=0.004241       

[3/6] Loading SOUND embeddings ...
  Loading: preprocessing/CLD_dicts_embedding/word_pinyin_embeddings.pt
  Instances: 106844, dim: 768, unique chars: 4677, missing: 0

============================================================
DIAGNOSTIC: SOUND — cosine vs Euclidean
============================================================
  Instances: 106844, dim: 768
  Norm — mean: 0.9588, std: 0.0928

  COSINE distance (sampled 2000 instances):
    Range: [0.000000, 1.387374]
      0th pctl: 0.000000
      1th pctl: 0.367283
      5th pctl: 0.596339
     10th pctl: 0.703277
     25th pctl: 0.851323
     50th pctl: 0.975104
     75th pctl: 1.078714
     90th pctl: 1.145455
     95th pctl: 1.177856
     99th pctl: 1.233017
    100th pctl: 1.387374
    Mean: 0.945097, SD: 0.183723
    CV (SD/Mean): 0.1944
    Fraction = 0: 0.0016

  EUCLIDEAN distance (for comparison):
    Range: [0.000000, 2.104521]
    Mean: 1.315634, SD: 0.165662
    CV (SD/Mean): 0.1259

  → Cosine CV = 0.1944 vs Euclidean CV = 0.1259
  → Cosine has MORE relative spread → better discrimination ✓

  Same-char cosine dist (N=103): mean=0.040001, max=0.879559
  Diff-char cosine dist (N=124647): mean=0.948102, min=-0.000000      

[4/6] Sensitivity: SEMANTIC ...

======================================================================
SENSITIVITY: SEMANTIC (cosine distance)
======================================================================
       λ |      Entropy |    TOP_Huang |     TOP_Wang |  logRT_Huang |   logRT_Wang |
  -----------------------------------------------------------------------------------

  --- λ = 1 ---
      50/200  (13.0s)
     100/200  (25.4s)
     150/200  (37.4s)
     200/200  (49.1s)
  ✓ 200/200 valid
       1 |  +0.3501***  |  +0.1742*    |  +0.1333     |  +0.2287**   |  +0.1619*    |

  --- λ = 2 ---
      50/200  (12.3s)
     100/200  (24.3s)
     150/200  (36.4s)
     200/200  (48.2s)
  ✓ 200/200 valid
       2 |  +0.3524***  |  +0.1780*    |  +0.1411*    |  +0.2339***  |  +0.1623*    |

  --- λ = 5 ---
      50/200  (11.9s)
     100/200  (23.7s)
     150/200  (35.8s)
     200/200  (47.6s)
  ✓ 200/200 valid
       5 |  +0.3552***  |  +0.1855**   |  +0.1583*    |  +0.2441***  |  +0.1621*    |

  --- λ = 10 ---
      50/200  (11.8s)
     100/200  (23.5s)
     150/200  (35.2s)
     200/200  (47.2s)
  ✓ 200/200 valid
      10 |  +0.3544***  |  +0.1909**   |  +0.1738*    |  +0.2511***  |  +0.1595*    |

  --- λ = 20 ---
      50/200  (11.8s)
     100/200  (25.2s)
     150/200  (37.5s)
     200/200  (49.3s)
  ✓ 200/200 valid
      20 |  +0.3505***  |  +0.1940**   |  +0.1835**   |  +0.2562***  |  +0.1536*    |

  --- λ = 50 ---
      50/200  (11.8s)
     100/200  (24.3s)
     150/200  (42.0s)
     200/200  (61.0s)
  ✓ 200/200 valid
      50 |  +0.3120***  |  +0.1419*    |  +0.1255     |  +0.2272**   |  +0.0801     |

  --- λ = 100 ---
      50/200  (18.7s)
     100/200  (36.8s)
     150/200  (55.4s)
     200/200  (73.5s)
  ✓ 200/200 valid
     100 |  +0.2696***  |  +0.1011     |  +0.0815     |  +0.1811*    |  +0.0439     |

  ★ Best λ = 5  (|r| with Entropy = 0.3552)

[5/6] Sensitivity: SOUND ...

======================================================================
SENSITIVITY: SOUND (cosine distance)
======================================================================
       λ |      Entropy |    TOP_Huang |     TOP_Wang |  logRT_Huang |   logRT_Wang |
  -----------------------------------------------------------------------------------

  --- λ = 1 ---
      50/200  (18.3s)
     100/200  (35.9s)
     150/200  (55.9s)
     200/200  (74.4s)
  ✓ 200/200 valid
       1 |  +0.0080     |  +0.0479     |  +0.0071     |  +0.0613     |  +0.0943     |

  --- λ = 2 ---
      50/200  (16.6s)
     100/200  (33.7s)
     150/200  (51.6s)
     200/200  (69.1s)
  ✓ 200/200 valid
       2 |  +0.0028     |  +0.0398     |  -0.0032     |  +0.0714     |  +0.1127     |

  --- λ = 5 ---
      50/200  (16.7s)
     100/200  (33.2s)
     150/200  (50.6s)
     200/200  (68.7s)
  ✓ 200/200 valid
       5 |  -0.0151     |  -0.0168     |  -0.0433     |  +0.1006     |  +0.1590*    |

  --- λ = 10 ---
      50/200  (18.4s)
     100/200  (36.8s)
     150/200  (54.3s)
     200/200  (71.6s)
  ✓ 200/200 valid
      10 |  -0.0234     |  -0.0853     |  -0.0511     |  +0.0954     |  +0.1248     |

  --- λ = 20 ---
      50/200  (17.4s)
     100/200  (34.2s)
     150/200  (52.5s)
     200/200  (71.6s)
  ✓ 200/200 valid
      20 |  -0.0220     |  -0.1182     |  -0.0535     |  +0.0491     |  +0.0683     |

  --- λ = 50 ---
      50/200  (17.6s)
     100/200  (37.5s)
     150/200  (56.6s)
     200/200  (73.5s)
  ✓ 200/200 valid
      50 |  -0.0046     |  -0.1272     |  -0.0650     |  +0.0113     |  +0.0527     |

  --- λ = 100 ---
      50/200  (13.9s)
     100/200  (27.6s)
     150/200  (40.2s)
     200/200  (52.2s)
  ✓ 200/200 valid
     100 |  +0.0134     |  -0.1141     |  -0.0633     |  -0.0012     |  +0.0555     |

  ★ Best λ = 10  (|r| with Entropy = 0.0234)

[6/6] Applying best λ: sem=5, sound=10

======================================================================
FINAL RESULTS (cosine distance, best λ_sem=5, λ_sound=10)
======================================================================

  PEARSON correlations:
  Predictor                      DV                      r            
p   sig
  ---------------------------------------------------------------------------
  logSemInterf_cosine            Entropy           +0.3552   2.4636e-07   ***
  logSemInterf_cosine            TOP_Huang         +0.1855   8.5428e-03    **
  logSemInterf_cosine            TOP_Wang          +0.1583   2.5149e-02     *
  logSemInterf_cosine            logRT_Huang       +0.2441   4.9548e-04   ***
  logSemInterf_cosine            logRT_Wang        +0.1621   2.1856e-02     *

  logSoundInterf_cosine          Entropy           -0.0234   7.4255e-01    ns
  logSoundInterf_cosine          TOP_Huang         -0.0853   2.2955e-01    ns
  logSoundInterf_cosine          TOP_Wang          -0.0511   4.7261e-01    ns
  logSoundInterf_cosine          logRT_Huang       +0.0954   1.7893e-01    ns
  logSoundInterf_cosine          logRT_Wang        +0.1248   7.8202e-02    ns

  logSem_x_logSound_cosine       Entropy           -0.0573   4.2003e-01    ns
  logSem_x_logSound_cosine       TOP_Huang         +0.0338   6.3490e-01    ns
  logSem_x_logSound_cosine       TOP_Wang          +0.0087   9.0233e-01    ns
  logSem_x_logSound_cosine       logRT_Huang       +0.0098   8.8998e-01    ns
  logSem_x_logSound_cosine       logRT_Wang        +0.0064   9.2802e-01    ns

  SPEARMAN correlations:
  Predictor                      DV                      ρ            
p   sig
  ---------------------------------------------------------------------------
  SemInterference_cosine         Entropy           +0.3800   2.8703e-08   ***
  SemInterference_cosine         TOP_Huang         +0.1952   5.6095e-03    **
  SemInterference_cosine         TOP_Wang          +0.1556   2.7763e-02     *
  SemInterference_cosine         logRT_Huang       +0.2223   1.5606e-03    **
  SemInterference_cosine         logRT_Wang        +0.1192   9.2864e-02    ns

  SoundInterference_cosine       Entropy           -0.0296   6.7731e-01    ns
  SoundInterference_cosine       TOP_Huang         -0.0410   5.6455e-01    ns
  SoundInterference_cosine       TOP_Wang          -0.0076   9.1476e-01    ns
  SoundInterference_cosine       logRT_Huang       +0.0702   3.2350e-01    ns
  SoundInterference_cosine       logRT_Wang        +0.0820   2.4844e-01    ns

  SUMMARY STATISTICS:

    SemInterference_cosine:
      N=200, mean=5648.4466, sd=1453.9021
      min=2676.5680, max=9591.0381, skew=0.41

    SoundInterference_cosine:
      N=200, mean=236.6376, sd=171.9034
      min=36.4938, max=1227.2948, skew=2.14

  ✓ Saved → data/df_200items_with_interference_cosine.csv
  λ_sem=5, λ_sound=10

  New columns: SemInterference_cosine, SoundInterference_cosine,      
    logSemInterf_cosine, logSoundInterf_cosine, logSem_x_logSound_cosine
PS C:\Users\yoka2\Desktop\git\tip_of_pen> 