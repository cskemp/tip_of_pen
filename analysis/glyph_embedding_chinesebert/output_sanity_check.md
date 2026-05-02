============================================================
GLYPH EMBEDDING SANITY CHECK
============================================================

[1/4] Loading glyph embeddings...
  Loaded 4677 characters, 1728-dim
  (extracted from 48428 words)

[2/4] Computing pairwise cosine distances...

  Distance distribution (10,934,826 pairs):
    Mean:   0.9914
    SD:     0.0549
    Min:    0.3998
    Max:    1.4150
    Q25:    0.9563
    Median: 0.9924
    Q75:    1.0278
    CV:     5.54%
  ✅ Distance distribution has reasonable spread.
  Saved histogram → analysis/glyph_crowdedness/glyph_distance_distribution.png

[3/4] Nearest-neighbor probe...
  For selected characters, showing top-10 nearest neighbors.

  猫 (cat, 犭radical)
    → 它(0.816)  潘(0.816)  关(0.826)  筛(0.839)  鳃(0.840)  蒙(0.841)  妻(0.841)  僚(0.850)  几(0.852)  心(0.855)

  江 (river, 氵radical)
    → 族(0.784)  观(0.810)  规(0.811)  狮(0.813)  缺(0.826)  思(0.829)  挲(0.829)  实(0.838)  兮(0.840)  氙(0.841)

  松 (pine, 木radical)
    → 渎(0.804)  持(0.826)  巍(0.833)  加(0.847)  它(0.850)  使(0.852)  碑(0.854)  秃(0.855)  之(0.857)  牛(0.860)

  铁 (iron, 钅radical)
    → 压(0.832)  妈(0.844)  打(0.845)  多(0.848)  机(0.850)  裁(0.852)  睛(0.854)  兜(0.856)  挝(0.858)  披(0.858)

  花 (flower, 艹radical)
    → 需(0.742)  三(0.757)  机(0.762)  听(0.762)  区(0.769)  哐(0.772)  他(0.775)  多(0.777)  一(0.777)  开(0.779)

  说 (speak, 讠radical)
    → 开(0.802)  机(0.809)  参(0.812)  町(0.813)  家(0.815)  接(0.816)  宫(0.824)  锑(0.825)  关(0.826)  军(0.830)

  想 (think, 心radical)
    → 比(0.823)  这(0.824)  龊(0.824)  泞(0.826)  摞(0.830)  证(0.832)  奋(0.834)  鬓(0.835)  啶(0.835)  谑(0.837)

  打 (hit, 扌radical)
    → 他(0.785)  区(0.814)  沿(0.816)  疆(0.823)  持(0.827)  鳃(0.828)  三(0.830)  天(0.832)  尽(0.833)  超(0.833)

  烧 (burn, 火radical)
    → 呆(0.812)  绝(0.820)  拍(0.833)  埋(0.837)  险(0.850)  温(0.850)  徊(0.854)  期(0.855)  臾(0.857)  他(0.857)

  地 (ground, 土radical)
    → 付(0.818)  自(0.831)  咲(0.838)  绶(0.849)  政(0.851)  放(0.851)  哲(0.851)  智(0.853)  后(0.856)  校(0.856)

  吃 (eat, 口radical)
    → 池(0.821)  凋(0.826)  滂(0.839)  挲(0.839)  舱(0.841)  积(0.843)  淌(0.845)  班(0.846)  咪(0.847)  霾(0.847)

  妈 (mom, 女radical)
    → 湮(0.715)  镌(0.732)  哎(0.767)  单(0.768)  批(0.770)  嬷(0.772)  达(0.775)  讥(0.776)  讴(0.782)  激(0.782)

[4/4] Within-family vs between-family distances...

  氵(water) (47 chars)
    Within-family mean dist:  0.9946 (SD=0.0531)
    Between-family mean dist: 1.0002 (SD=0.0518)
    Cohen's d: 0.107  ❌ negligible effect

  木(wood) (42 chars)
    Within-family mean dist:  0.9922 (SD=0.0519)
    Between-family mean dist: 0.9983 (SD=0.0501)
    Cohen's d: 0.119  ❌ negligible effect

  犭(animal) (15 chars)
    Within-family mean dist:  0.9902 (SD=0.0508)
    Between-family mean dist: 0.9953 (SD=0.0502)
    Cohen's d: 0.100  ❌ negligible effect

  口(mouth) (38 chars)
    Within-family mean dist:  0.9861 (SD=0.0487)
    Between-family mean dist: 0.9936 (SD=0.0520)
    Cohen's d: 0.150  ❌ negligible effect

  女(woman) (28 chars)
    Within-family mean dist:  0.9907 (SD=0.0499)
    Between-family mean dist: 0.9944 (SD=0.0522)
    Cohen's d: 0.073  ❌ negligible effect

  金钅(metal) (26 chars)
    Within-family mean dist:  0.9976 (SD=0.0444)
    Between-family mean dist: 0.9966 (SD=0.0479)
    Cohen's d: -0.020  ❌ negligible effect

  火灬(fire) (25 chars)
    Within-family mean dist:  0.9905 (SD=0.0564)
    Between-family mean dist: 0.9948 (SD=0.0501)
    Cohen's d: 0.081  ❌ negligible effect

  艹(grass) (34 chars)
    Within-family mean dist:  0.9929 (SD=0.0507)
    Between-family mean dist: 0.9941 (SD=0.0513)
    Cohen's d: 0.025  ❌ negligible effect

  言讠(speech) (30 chars)
    Within-family mean dist:  0.9993 (SD=0.0547)
    Between-family mean dist: 1.0008 (SD=0.0520)
    Cohen's d: 0.028  ❌ negligible effect

  心忄(heart) (31 chars)
    Within-family mean dist:  0.9858 (SD=0.0520)
    Between-family mean dist: 0.9941 (SD=0.0518)
    Cohen's d: 0.159  ❌ negligible effect

  手扌(hand) (40 chars)
    Within-family mean dist:  0.9888 (SD=0.0557)
    Between-family mean dist: 0.9996 (SD=0.0544)
    Cohen's d: 0.195  ❌ negligible effect

  土(earth) (28 chars)
    Within-family mean dist:  0.9908 (SD=0.0575)
    Between-family mean dist: 1.0001 (SD=0.0534)
    Cohen's d: 0.167  ❌ negligible effect

  ─────────────────────────────────
  Overall mean Cohen's d: 0.099
  Large (>0.8):     0/12
  Medium (0.5-0.8): 0/12
  Small (0.2-0.5):  0/12
  Negligible:       12/12

  ❌ FAIL: Glyph embeddings do not clearly separate radical families.
     Consider alternative representations before computing crowdedness.

✅ Sanity check complete.