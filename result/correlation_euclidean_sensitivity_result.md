======================================================================
SOUND INTERFERENCE: DIAGNOSIS & FIX
======================================================================

[1] Loading target dataset ...
  200 rows

[2] Loading sound embeddings ...
  Loading: preprocessing/CLD_dicts_embedding/word_pinyin_embeddings.pt
  Instances: 106844, dim: 768, unique chars: 4677, missing: 0

[3] Running diagnostic on SOUND embedding space ...

============================================================
DIAGNOSTIC: Sound (all instances) embedding space
============================================================
  Total instances: 106844
  Unique characters: 4677
  Embedding dim: 768
  Embedding norm — mean: 0.9588, std: 0.0928

  Euclidean distance distribution (sampled 2000 instances):
      0th percentile: 0.000000
      1th percentile: 0.807421
      5th percentile: 1.031606
     10th percentile: 1.121042
     25th percentile: 1.237906
     50th percentile: 1.337404
     75th percentile: 1.420190
     90th percentile: 1.488120
     95th percentile: 1.528214
     99th percentile: 1.617318
    100th percentile: 2.104521

  Mean dist: 1.315634
  Fraction of distances < 0.001: 0.0021
  Fraction of distances < 0.01:  0.0021
  Fraction of distances < 0.1:   0.0021
  Fraction of distances < 1.0:   0.0393
  Fraction of distances = 0:     0.0021

  Same-character distances (N=103):
    Mean: 0.072431, Max: 1.107000
  Diff-character distances (N=124647):
    Mean: 1.313393, Min: 0.000000

[4] Collapsing to unique characters (sound is not contextual) ...     
  Collapsed 106844 instances → 4677 unique characters

============================================================
DIAGNOSTIC: Sound (unique characters) embedding space
============================================================
  Total instances: 4677
  Unique characters: 4677
  Embedding dim: 768
  Embedding norm — mean: 0.9610, std: 0.0975

  Euclidean distance distribution (sampled 2000 instances):
      0th percentile: 0.000000
      1th percentile: 0.817685
      5th percentile: 1.033269
     10th percentile: 1.121209
     25th percentile: 1.237870
     50th percentile: 1.340260
     75th percentile: 1.425073
     90th percentile: 1.492414
     95th percentile: 1.530416
     99th percentile: 1.607310
    100th percentile: 2.025573

  Mean dist: 1.318310
  Fraction of distances < 0.001: 0.0011
  Fraction of distances < 0.01:  0.0011
  Fraction of distances < 0.1:   0.0012
  Fraction of distances < 1.0:   0.0380
  Fraction of distances = 0:     0.0011
  Diff-character distances (N=124750):
    Mean: 1.318079, Min: 0.000000

[5] Sensitivity analysis: SOUND interference (unique chars) ...       

======================================================================
SENSITIVITY ANALYSIS: SOUND (unique chars)
======================================================================
         λ |       mean         sd |      Entropy |    TOP_Huang |     TOP_Wang |  logRT_Huang |   logRT_Wang
  -------------------------------------------------------------------------------------------------------------
       1.0 |  1263.3662    81.0459 |   +0.053      |  +0.026      |  +0.047      |  +0.057      |  +0.100      |
       5.0 |    15.6257     7.4000 |   +0.052      |  -0.035      |  -0.000      |  +0.090      |  +0.121      |
      10.0 |     6.1663     6.0167 |   +0.021      |  -0.039      |  +0.004      |  +0.079      |  +0.102      |
      50.0 |     5.8116     5.9475 |   -0.018      |  -0.009      |  +0.028      |  +0.064      |  +0.092      |
     100.0 |     5.7598     5.9051 |   -0.017      |  -0.014      |  +0.031      |  +0.067      |  +0.103      |
     500.0 |     5.7207     5.8645 |   +0.017      |  +0.052      |  +0.094      |  +0.123      |  +0.150*     |
    1000.0 |     5.7200     5.8636 |   +0.011      |  +0.057      |  +0.099      |  +0.126      |  +0.146*     |

  Best λ (highest |r| with Entropy): 1  (r = 0.0533)

[6] Loading semantic embeddings for comparison ...
  Loading: preprocessing/CLD_dicts_embedding/word_meaning_embeddings.pt
  Instances: 106844, dim: 768, unique chars: 4677, missing: 0

============================================================
DIAGNOSTIC: Semantic (all instances) embedding space
============================================================
  Total instances: 106844
  Unique characters: 4677
  Embedding dim: 768
  Embedding norm — mean: 21.0291, std: 0.4568

  Euclidean distance distribution (sampled 2000 instances):
      0th percentile: 1.428118
      1th percentile: 16.660743
      5th percentile: 19.457303
     10th percentile: 20.668213
     25th percentile: 22.423664
     50th percentile: 23.923880
     75th percentile: 25.098736
     90th percentile: 26.084345
     95th percentile: 26.693595
     99th percentile: 27.871749
    100th percentile: 31.503177

  Mean dist: 23.594463
  Fraction of distances < 0.001: 0.0000
  Fraction of distances < 0.01:  0.0000
  Fraction of distances < 0.1:   0.0000
  Fraction of distances < 1.0:   0.0000
  Fraction of distances = 0:     0.0000

  Same-character distances (N=103):
    Mean: 18.061434, Max: 24.775335
  Diff-character distances (N=124647):
    Mean: 23.476534, Min: 1.878347

[7] Sensitivity analysis: SEMANTIC interference ...

======================================================================
SENSITIVITY ANALYSIS: SEMANTIC (contextual)
======================================================================
         λ |       mean         sd |      Entropy |    TOP_Huang |     TOP_Wang |  logRT_Huang |   logRT_Wang
  -------------------------------------------------------------------------------------------------------------
       0.0 | 84730.2672   767.1236 |   +0.378***   |  +0.195**    |  +0.160*     |  +0.256***   |  +0.193**    |
       0.1 | 33693.7222  1600.6484 |   +0.377***   |  +0.196**    |  +0.164*     |  +0.257***   |  +0.190**    |
       0.1 | 10769.7810  1091.0547 |   +0.376***   |  +0.198**    |  +0.169*     |  +0.260***   |  +0.188**    |
       0.5 |     2.1898     1.8715 |   +0.367***   |  +0.202**    |  +0.190**    |  +0.266***   |  +0.176*     |
       1.0 |     0.0003     0.0008 |   +0.362***   |  +0.202**    |  +0.191**    |  +0.274***   |  +0.169*     |

  Best λ (highest |r| with Entropy): 0.01  (r = 0.3778)

======================================================================
APPLYING BEST λ VALUES
======================================================================
  Best λ_sem   = 0.01
  Best λ_sound = 1

======================================================================
FINAL RESULTS (best λ, log-transformed)
======================================================================

  Predictor                           DV                      r            p   sig
  --------------------------------------------------------------------------------
  logSemInterference                  Entropy           +0.3778   3.4734e-08   ***
  logSemInterference                  TOP_Huang         +0.1954   5.5634e-03    **
  logSemInterference                  TOP_Wang          +0.1601   2.3579e-02     *
  logSemInterference                  logRT_Huang       +0.2556   2.5989e-04   ***
  logSemInterference                  logRT_Wang        +0.1925   6.3110e-03    **

  logSoundInterference                Entropy           +0.0533   4.5358e-01    ns
  logSoundInterference                TOP_Huang         +0.0262   7.1315e-01    ns
  logSoundInterference                TOP_Wang          +0.0466   5.1219e-01    ns
  logSoundInterference                logRT_Huang       +0.0575   4.1886e-01    ns
  logSoundInterference                logRT_Wang        +0.0999   1.5913e-01    ns

  logSem_x_logSound_Interaction       Entropy           +0.0055   9.3866e-01    ns
  logSem_x_logSound_Interaction       TOP_Huang         +0.0486   4.9405e-01    ns
  logSem_x_logSound_Interaction       TOP_Wang          +0.0207   7.7091e-01    ns
  logSem_x_logSound_Interaction       logRT_Huang       +0.0318   6.5464e-01    ns
  logSem_x_logSound_Interaction       logRT_Wang        -0.0220   7.5665e-01    ns

  ✓ Saved → data/df_grid_200items_hidden24_ep14_with_interference_fixedsound.csv
  Columns added: SemInterference, SoundInterference, logSemInterference, logSoundInterference, logSem_x_logSound_Interaction

  λ_sem=0.01, λ_sound=1