======================================================================
FREQUENCY-WEIGHTED INTERFERENCE (Euclidean distance)
======================================================================

[1/5] Loading target dataset ...
  200 rows

[2/5] Loading SEMANTIC embeddings ...
  Loading: preprocessing/CLD_dicts_embedding/word_meaning_embeddings.pt
  Instances: 106844, dim: 768, unique chars: 4677, missing: 0
  Frequency — min: 0.0, max: 46943.5, mean: 11.9, median: 0.6

  Loading SOUND embeddings ...
  Loading: preprocessing/CLD_dicts_embedding/word_pinyin_embeddings.pt
  Instances: 106844, dim: 768, unique chars: 4677, missing: 0
  Frequency — min: 0.0, max: 46943.5, mean: 11.9, median: 0.6

  Frequency info:
    Semantic .pt — instances: 106844, freq range: [0, 46943], mean: 11.9
    Sound .pt    — instances: 106844, freq range: [0, 46943], mean: 11.9

[3/5] Sensitivity sweep: SEMANTIC ...

======================================================================
SENSITIVITY: SEM | freq=none | Euclidean
======================================================================
    SEM λ=0.001 freq=none:   50/200  (12.2s)
    SEM λ=0.001 freq=none:  100/200  (23.7s)
    SEM λ=0.001 freq=none:  150/200  (34.5s)
    SEM λ=0.001 freq=none:  200/200  (45.2s)
  ✓ 200/200 valid
    SEM λ=0.01 freq=none:   50/200  (10.5s)
    SEM λ=0.01 freq=none:  100/200  (21.2s)
    SEM λ=0.01 freq=none:  150/200  (31.8s)
    SEM λ=0.01 freq=none:  200/200  (42.7s)
  ✓ 200/200 valid
    SEM λ=0.1 freq=none:   50/200  (10.7s)
    SEM λ=0.1 freq=none:  100/200  (21.4s)
    SEM λ=0.1 freq=none:  150/200  (32.2s)
    SEM λ=0.1 freq=none:  200/200  (42.9s)
  ✓ 200/200 valid
    SEM λ=1 freq=none:   50/200  (10.7s)
    SEM λ=1 freq=none:  100/200  (21.4s)
    SEM λ=1 freq=none:  150/200  (32.1s)
    SEM λ=1 freq=none:  200/200  (42.7s)
  ✓ 200/200 valid
    SEM λ=10 freq=none:   50/200  (10.8s)
    SEM λ=10 freq=none:  100/200  (21.5s)
    SEM λ=10 freq=none:  150/200  (32.3s)
    SEM λ=10 freq=none:  200/200  (43.0s)
  ✓ 200/200 valid
    SEM λ=100 freq=none:   50/200  (13.0s)
    SEM λ=100 freq=none:  100/200  (26.1s)
    SEM λ=100 freq=none:  150/200  (37.4s)
    SEM λ=100 freq=none:  200/200  (49.6s)
  ✓ 200/200 valid
c:\Users\yoka2\Desktop\git\tip_of_pen\analysis\compute_interference_freqbased_euclidean_lambdasensitivity.py:234: ConstantInputWarning: An input array is constant; the correlation coefficient is not defined.
  r, p = pearsonr(log_interf[mask], target_df.loc[mask, dv].values)
    SEM λ=1000 freq=none:   50/200  (11.9s)
    SEM λ=1000 freq=none:  100/200  (22.6s)
    SEM λ=1000 freq=none:  150/200  (33.3s)
    SEM λ=1000 freq=none:  200/200  (44.0s)
  ✓ 200/200 valid

           λ |      Entropy |    TOP_Huang |     TOP_Wang |  logRT_Huang |   logRT_Wang |
  --------------------------------------------------------------------------------
       0.001 |  +0.3927***  |  +0.2042**   |  +0.1704*    |  +0.2667***  |  +0.2064**   |
       0.010 |  +0.3778***  |  +0.1954**   |  +0.1601*    |  +0.2556***  |  +0.1925**   |
       0.100 |  +0.3761***  |  +0.1980**   |  +0.1687*    |  +0.2596***  |  +0.1885**   |
       1.000 |  +0.3618***  |  +0.2019**   |  +0.1909**   |  +0.2744***  |  +0.1692*    |
      10.000 |  +0.0498     |  +0.0162     |  +0.0669     |  +0.1016     |  +0.0602     |
     100.000 |        N/A  |        N/A  |        N/A  |        N/A  |        N/A  |
    1000.000 |        N/A  |        N/A  |        N/A  |        N/A  |        N/A  |

  ★ Best λ = 0.001  (|r| with Entropy = 0.3927)

======================================================================
SENSITIVITY: SEM | freq=raw | Euclidean
======================================================================
    SEM λ=0.001 freq=raw:   50/200  (10.9s)
    SEM λ=0.001 freq=raw:  100/200  (25.1s)
    SEM λ=0.001 freq=raw:  150/200  (39.4s)
    SEM λ=0.001 freq=raw:  200/200  (51.9s)
  ✓ 200/200 valid
    SEM λ=0.01 freq=raw:   50/200  (14.3s)
    SEM λ=0.01 freq=raw:  100/200  (29.7s)
    SEM λ=0.01 freq=raw:  150/200  (46.5s)
    SEM λ=0.01 freq=raw:  200/200  (64.5s)
  ✓ 200/200 valid
    SEM λ=0.1 freq=raw:   50/200  (18.7s)
    SEM λ=0.1 freq=raw:  100/200  (38.6s)
    SEM λ=0.1 freq=raw:  150/200  (61.6s)
    SEM λ=0.1 freq=raw:  200/200  (85.3s)
  ✓ 200/200 valid
    SEM λ=1 freq=raw:   50/200  (27.7s)
    SEM λ=1 freq=raw:  100/200  (59.0s)
    SEM λ=1 freq=raw:  150/200  (88.9s)
    SEM λ=1 freq=raw:  200/200  (118.2s)
  ✓ 200/200 valid
    SEM λ=10 freq=raw:   50/200  (29.3s)
    SEM λ=10 freq=raw:  100/200  (58.0s)
    SEM λ=10 freq=raw:  150/200  (88.0s)
    SEM λ=10 freq=raw:  200/200  (117.3s)
  ✓ 200/200 valid
    SEM λ=100 freq=raw:   50/200  (29.4s)
    SEM λ=100 freq=raw:  100/200  (57.4s)
    SEM λ=100 freq=raw:  150/200  (86.1s)
    SEM λ=100 freq=raw:  200/200  (116.0s)
  ✓ 200/200 valid
    SEM λ=1000 freq=raw:   50/200  (30.2s)
    SEM λ=1000 freq=raw:  100/200  (59.1s)
    SEM λ=1000 freq=raw:  150/200  (89.6s)
    SEM λ=1000 freq=raw:  200/200  (120.3s)
  ✓ 200/200 valid

           λ |      Entropy |    TOP_Huang |     TOP_Wang |  logRT_Huang |   logRT_Wang |
  --------------------------------------------------------------------------------
       0.001 |  +0.3592***  |  +0.1983**   |  +0.1750*    |  +0.2654***  |  +0.2047**   |
       0.010 |  +0.3449***  |  +0.1946**   |  +0.1687*    |  +0.2629***  |  +0.1871**   |
       0.100 |  +0.3441***  |  +0.1976**   |  +0.1776*    |  +0.2666***  |  +0.1825**   |
       1.000 |  +0.3380***  |  +0.2058**   |  +0.1975**   |  +0.2631***  |  +0.1594*    |
      10.000 |  +0.0498     |  +0.0162     |  +0.0669     |  +0.1016     |  +0.0602     |
     100.000 |        N/A  |        N/A  |        N/A  |        N/A  |        N/A  |
    1000.000 |        N/A  |        N/A  |        N/A  |        N/A  |        N/A  |

  ★ Best λ = 0.001  (|r| with Entropy = 0.3592)

======================================================================
SENSITIVITY: SEM | freq=log | Euclidean
======================================================================
    SEM λ=0.001 freq=log:   50/200  (28.9s)
    SEM λ=0.001 freq=log:  100/200  (56.8s)
    SEM λ=0.001 freq=log:  150/200  (85.3s)
    SEM λ=0.001 freq=log:  200/200  (114.6s)
  ✓ 200/200 valid
    SEM λ=0.01 freq=log:   50/200  (28.8s)
    SEM λ=0.01 freq=log:  100/200  (59.1s)
    SEM λ=0.01 freq=log:  150/200  (88.5s)
    SEM λ=0.01 freq=log:  200/200  (117.2s)
  ✓ 200/200 valid
    SEM λ=0.1 freq=log:   50/200  (27.9s)
    SEM λ=0.1 freq=log:  100/200  (56.6s)
    SEM λ=0.1 freq=log:  150/200  (84.6s)
    SEM λ=0.1 freq=log:  200/200  (113.0s)
  ✓ 200/200 valid
    SEM λ=1 freq=log:   50/200  (28.6s)
    SEM λ=1 freq=log:  100/200  (56.6s)
    SEM λ=1 freq=log:  150/200  (83.8s)
    SEM λ=1 freq=log:  200/200  (113.2s)
  ✓ 200/200 valid
    SEM λ=10 freq=log:   50/200  (27.4s)
    SEM λ=10 freq=log:  100/200  (55.5s)
    SEM λ=10 freq=log:  150/200  (83.4s)
    SEM λ=10 freq=log:  200/200  (114.5s)
  ✓ 200/200 valid
    SEM λ=100 freq=log:   50/200  (30.7s)
    SEM λ=100 freq=log:  100/200  (62.8s)
    SEM λ=100 freq=log:  150/200  (97.8s)
    SEM λ=100 freq=log:  200/200  (131.7s)
  ✓ 200/200 valid
    SEM λ=1000 freq=log:   50/200  (31.7s)
    SEM λ=1000 freq=log:  100/200  (65.6s)
    SEM λ=1000 freq=log:  150/200  (100.1s)
    SEM λ=1000 freq=log:  200/200  (133.2s)
  ✓ 200/200 valid

           λ |      Entropy |    TOP_Huang |     TOP_Wang |  logRT_Huang |   logRT_Wang |
  --------------------------------------------------------------------------------
       0.001 |  +0.3764***  |  +0.1892**   |  +0.1468*    |  +0.2498***  |  +0.1947**   |
       0.010 |  +0.3502***  |  +0.1773*    |  +0.1357     |  +0.2349***  |  +0.1757*    |
       0.100 |  +0.3532***  |  +0.1853**   |  +0.1520*    |  +0.2458***  |  +0.1747*    |
       1.000 |  +0.3447***  |  +0.2041**   |  +0.1923**   |  +0.2667***  |  +0.1538*    |
      10.000 |  +0.0498     |  +0.0162     |  +0.0669     |  +0.1016     |  +0.0602     |
     100.000 |        N/A  |        N/A  |        N/A  |        N/A  |        N/A  |
    1000.000 |        N/A  |        N/A  |        N/A  |        N/A  |        N/A  |

  ★ Best λ = 0.001  (|r| with Entropy = 0.3764)

[4/5] Sensitivity sweep: SOUND ...

======================================================================
SENSITIVITY: SOUND | freq=none | Euclidean
======================================================================
    SOUND λ=0.001 freq=none:   50/200  (33.6s)
    SOUND λ=0.001 freq=none:  100/200  (68.4s)
    SOUND λ=0.001 freq=none:  150/200  (103.8s)
    SOUND λ=0.001 freq=none:  200/200  (135.9s)
  ✓ 200/200 valid
    SOUND λ=0.01 freq=none:   50/200  (32.2s)
    SOUND λ=0.01 freq=none:  100/200  (63.9s)
    SOUND λ=0.01 freq=none:  150/200  (112.6s)
    SOUND λ=0.01 freq=none:  200/200  (177.7s)
  ✓ 200/200 valid
    SOUND λ=0.1 freq=none:   50/200  (84.1s)
    SOUND λ=0.1 freq=none:  100/200  (126.0s)
    SOUND λ=0.1 freq=none:  150/200  (157.2s)
    SOUND λ=0.1 freq=none:  200/200  (188.6s)
  ✓ 200/200 valid
    SOUND λ=1 freq=none:   50/200  (32.8s)
    SOUND λ=1 freq=none:  100/200  (62.1s)
    SOUND λ=1 freq=none:  150/200  (91.6s)
    SOUND λ=1 freq=none:  200/200  (122.8s)
  ✓ 200/200 valid
    SOUND λ=10 freq=none:   50/200  (31.0s)
    SOUND λ=10 freq=none:  100/200  (60.4s)
    SOUND λ=10 freq=none:  150/200  (94.1s)
    SOUND λ=10 freq=none:  200/200  (125.1s)
  ✓ 200/200 valid
    SOUND λ=100 freq=none:   50/200  (31.7s)
    SOUND λ=100 freq=none:  100/200  (61.7s)
    SOUND λ=100 freq=none:  150/200  (92.6s)
    SOUND λ=100 freq=none:  200/200  (122.8s)
  ✓ 200/200 valid
    SOUND λ=1000 freq=none:   50/200  (30.0s)
    SOUND λ=1000 freq=none:  100/200  (62.3s)
    SOUND λ=1000 freq=none:  150/200  (92.5s)
    SOUND λ=1000 freq=none:  200/200  (123.7s)
  ✓ 200/200 valid

           λ |      Entropy |    TOP_Huang |     TOP_Wang |  logRT_Huang |   logRT_Wang |
  --------------------------------------------------------------------------------
       0.001 |  +0.2669***  |  +0.1882**   |  +0.2097**   |  +0.2629***  |  +0.2994***  |
       0.010 |  +0.0583     |  +0.0733     |  +0.0814     |  +0.1214     |  +0.1587*    |
       0.100 |  +0.0309     |  +0.0572     |  +0.0635     |  +0.1013     |  +0.1381     |
       1.000 |  +0.0271     |  +0.0518     |  +0.0584     |  +0.1007     |  +0.1386     |
      10.000 |  -0.0278     |  -0.1272     |  -0.0541     |  +0.0291     |  +0.0543     |
     100.000 |  +0.0161     |  -0.1031     |  -0.0635     |  -0.0159     |  +0.0509     |
    1000.000 |  +0.0145     |  -0.0911     |  -0.0437     |  -0.0144     |  +0.0596     |

  ★ Best λ = 0.001  (|r| with Entropy = 0.2669)

======================================================================
SENSITIVITY: SOUND | freq=raw | Euclidean
======================================================================
    SOUND λ=0.001 freq=raw:   50/200  (30.8s)
    SOUND λ=0.001 freq=raw:  100/200  (61.8s)
    SOUND λ=0.001 freq=raw:  150/200  (91.4s)
    SOUND λ=0.001 freq=raw:  200/200  (121.3s)
  ✓ 200/200 valid
    SOUND λ=0.01 freq=raw:   50/200  (29.2s)
    SOUND λ=0.01 freq=raw:  100/200  (58.9s)
    SOUND λ=0.01 freq=raw:  150/200  (90.4s)
    SOUND λ=0.01 freq=raw:  200/200  (122.1s)
  ✓ 200/200 valid
    SOUND λ=0.1 freq=raw:   50/200  (31.7s)
    SOUND λ=0.1 freq=raw:  100/200  (57.1s)
    SOUND λ=0.1 freq=raw:  150/200  (82.7s)
    SOUND λ=0.1 freq=raw:  200/200  (109.8s)
  ✓ 200/200 valid
    SOUND λ=1 freq=raw:   50/200  (26.2s)
    SOUND λ=1 freq=raw:  100/200  (51.9s)
    SOUND λ=1 freq=raw:  150/200  (78.6s)
    SOUND λ=1 freq=raw:  200/200  (104.8s)
  ✓ 200/200 valid
    SOUND λ=10 freq=raw:   50/200  (27.8s)
    SOUND λ=10 freq=raw:  100/200  (54.7s)
    SOUND λ=10 freq=raw:  150/200  (81.2s)
    SOUND λ=10 freq=raw:  200/200  (106.4s)
  ✓ 200/200 valid
    SOUND λ=100 freq=raw:   50/200  (25.8s)
    SOUND λ=100 freq=raw:  100/200  (51.7s)
    SOUND λ=100 freq=raw:  150/200  (77.2s)
    SOUND λ=100 freq=raw:  200/200  (103.3s)
  ✓ 200/200 valid
    SOUND λ=1000 freq=raw:   50/200  (26.4s)
    SOUND λ=1000 freq=raw:  100/200  (55.3s)
    SOUND λ=1000 freq=raw:  150/200  (81.2s)
    SOUND λ=1000 freq=raw:  200/200  (106.9s)
  ✓ 200/200 valid

           λ |      Entropy |    TOP_Huang |     TOP_Wang |  logRT_Huang |   logRT_Wang |
  --------------------------------------------------------------------------------
       0.001 |  +0.1871**   |  +0.0984     |  +0.1185     |  +0.1200     |  +0.2215**   |
       0.010 |  +0.0648     |  +0.0834     |  +0.0909     |  +0.1213     |  +0.1720*    |
       0.100 |  +0.0283     |  +0.0718     |  +0.0753     |  +0.1106     |  +0.1441*    |
       1.000 |  +0.0216     |  +0.0672     |  +0.0685     |  +0.1106     |  +0.1421*    |
      10.000 |  -0.0258     |  -0.1242     |  -0.0860     |  +0.0591     |  +0.0423     |
     100.000 |  +0.0113     |  -0.1111     |  -0.0747     |  -0.0141     |  +0.0449     |
    1000.000 |  +0.0119     |  -0.0978     |  -0.0522     |  -0.0121     |  +0.0560     |

  ★ Best λ = 0.001  (|r| with Entropy = 0.1871)

======================================================================
SENSITIVITY: SOUND | freq=log | Euclidean
======================================================================
    SOUND λ=0.001 freq=log:   50/200  (26.3s)
    SOUND λ=0.001 freq=log:  100/200  (51.9s)
    SOUND λ=0.001 freq=log:  150/200  (76.9s)
    SOUND λ=0.001 freq=log:  200/200  (101.2s)
  ✓ 200/200 valid
    SOUND λ=0.01 freq=log:   50/200  (25.7s)
    SOUND λ=0.01 freq=log:  100/200  (52.1s)
    SOUND λ=0.01 freq=log:  150/200  (77.2s)
    SOUND λ=0.01 freq=log:  200/200  (103.0s)
  ✓ 200/200 valid
    SOUND λ=0.1 freq=log:   50/200  (43.8s)
    SOUND λ=0.1 freq=log:  100/200  (70.4s)
    SOUND λ=0.1 freq=log:  150/200  (95.0s)
    SOUND λ=0.1 freq=log:  200/200  (119.7s)
  ✓ 200/200 valid
    SOUND λ=1 freq=log:   50/200  (26.7s)
    SOUND λ=1 freq=log:  100/200  (52.9s)
    SOUND λ=1 freq=log:  150/200  (77.6s)
    SOUND λ=1 freq=log:  200/200  (103.6s)
  ✓ 200/200 valid
    SOUND λ=10 freq=log:   50/200  (24.9s)
    SOUND λ=10 freq=log:  100/200  (49.7s)
    SOUND λ=10 freq=log:  150/200  (74.1s)
    SOUND λ=10 freq=log:  200/200  (98.7s)
  ✓ 200/200 valid
    SOUND λ=100 freq=log:   50/200  (25.2s)
    SOUND λ=100 freq=log:  100/200  (51.5s)
    SOUND λ=100 freq=log:  150/200  (76.6s)
    SOUND λ=100 freq=log:  200/200  (102.5s)
  ✓ 200/200 valid
    SOUND λ=1000 freq=log:   50/200  (25.6s)
    SOUND λ=1000 freq=log:  100/200  (51.0s)
    SOUND λ=1000 freq=log:  150/200  (75.7s)
    SOUND λ=1000 freq=log:  200/200  (102.2s)
  ✓ 200/200 valid

           λ |      Entropy |    TOP_Huang |     TOP_Wang |  logRT_Huang |   logRT_Wang |
  --------------------------------------------------------------------------------
       0.001 |  +0.3316***  |  +0.1950**   |  +0.1916**   |  +0.2719***  |  +0.3116***  |
       0.010 |  +0.0659     |  +0.0745     |  +0.0793     |  +0.1233     |  +0.1609*    |
       0.100 |  +0.0306     |  +0.0573     |  +0.0630     |  +0.1019     |  +0.1385     |
       1.000 |  +0.0262     |  +0.0516     |  +0.0577     |  +0.1009     |  +0.1385     |
      10.000 |  -0.0284     |  -0.1580*    |  -0.0856     |  +0.0217     |  +0.0303     |
     100.000 |  +0.0153     |  -0.1085     |  -0.0691     |  -0.0173     |  +0.0472     |
    1000.000 |  +0.0142     |  -0.0954     |  -0.0479     |  -0.0154     |  +0.0566     |

  ★ Best λ = 0.001  (|r| with Entropy = 0.3316)

[5/5] Generating plots ...
c:\Users\yoka2\Desktop\git\tip_of_pen\analysis\compute_interference_freqbased_euclidean_lambdasensitivity.py:324: UserWarning: This figure includes Axes that are not compatible with tight_layout, so results might be incorrect.
  plt.tight_layout()
  ✓ Saved: figure\heatmap_SemInterf_freq_lambda.png
c:\Users\yoka2\Desktop\git\tip_of_pen\analysis\compute_interference_freqbased_euclidean_lambdasensitivity.py:324: UserWarning: This figure includes Axes that are not compatible with tight_layout, so results might be incorrect.
  plt.tight_layout()
  ✓ Saved: figure\heatmap_SoundInterf_freq_lambda.png
  ✓ Saved: figure\lambda_curve_SemInterf_freq.png
  ✓ Saved: figure\lambda_curve_SoundInterf_freq.png
  ✓ Saved: figure\scatter_SemInterf_freqnone_bestlam.png
  ✓ Saved: figure\scatter_SoundInterf_freqnone_bestlam.png
  ✓ Saved: figure\scatter_SemInterf_freqraw_bestlam.png
  ✓ Saved: figure\scatter_SoundInterf_freqraw_bestlam.png
  ✓ Saved: figure\scatter_SemInterf_freqlog_bestlam.png
  ✓ Saved: figure\scatter_SoundInterf_freqlog_bestlam.png

======================================================================
SAVING BEST RESULTS
======================================================================

  freq=none: best λ_sem=0.001, λ_sound=0.001
    log(SemInterf) → Entropy: r = +0.3927 ***
    log(SoundInterf) → Entropy: r = +0.2669 ***

  freq=raw: best λ_sem=0.001, λ_sound=0.001
    log(SemInterf) → Entropy: r = +0.3592 ***
    log(SoundInterf) → Entropy: r = +0.1871 **

  freq=log: best λ_sem=0.001, λ_sound=0.001
    log(SemInterf) → Entropy: r = +0.3764 ***
    log(SoundInterf) → Entropy: r = +0.3316 ***

  ✓ Saved: data\df_grid_200items_with_interference_freq_euclidean.csv

======================================================================
SUMMARY: Best λ and correlations for each version
======================================================================

  Version              Best λ_sem Best λ_snd    Sem→Ent    Snd→Ent 
  -----------------------------------------------------------------
  freq=none                0.001      0.001    +0.3927    +0.2669  
  freq=raw                 0.001      0.001    +0.3592    +0.1871  
  freq=log                 0.001      0.001    +0.3764    +0.3316  

  Done!