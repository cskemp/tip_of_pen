# 目标支持、最强非目标支持与 TOP：分析方案

日期：2026-10-13。状态：用户已选择“两种都画，并明确区分”；新版evaluation完整核验通过后，已运行 `04_target_non_target_top.py` 并完成六图，见 `target_non_target_results_20261013.md`。保留先核验、再分析的顺序；不重训、不新增行为模型、不改正文/response/Figure 2。

## 三个主图

固定既定模型hidden22、epoch11、10 seeds。三个指标均在同一原始输入行中定义：

1. **Target Logit 对 TOP rate**：直接使用新增目标输出列，无论目标排名高低。
2. **Max Non-target Logit 对 TOP rate**：若Top1 Char为目标，取Top2 Logit；否则取Top1 Logit。用候选身份判定而非仅排名，可以明确处理最高分并列时的身份。
3. **Target Logit − Max Non-target Logit 对 TOP rate**：目标相对最强非目标的有符号优势；正值目标领先，负值目标落后，零值可能为并列或四位小数舍入后的接近。

前两个原始分数仍受共同偏移影响；第三个差值不受共同平移影响。三个图描述目标/非目标关系，不单独鉴别传递不足与阻塞来源。

## 输入与数据粒度

- 指标来源：`models/twolayers_10-random-seeds/checkpoint/evaluation_CLD_twolayers_hidden22_seed{seed}.csv`，按列名读取，尊重用户将Target Logit放在Target Rank旁的顺序。
- 行为来源：`data/processed/{huang,wang_small,wang_full}_trials.csv`，使用canonical TOP资格与二值结局。
- 每个seed内先算以上三个指标，再平均同一Character–Word的重复位置，最后等权平均10 seeds。对差值先定义后平均，保留每seed及语境级明细。
- 建议主图：**实验指定Character–Word**。每点是一个字在该实验提示词中的输出均值，TOP分子/分母也在同一Character–Word内汇总。这直接对齐行为输入。
- 与原探索可比的补充：将每字全部CLD语境内的三个指标等权平均，再对齐字符TOP rate。必须单独标为跨语境字符均值，不能与主图混称。
- 用户已明确选择两种都画；每种口径的三个PDF分开保存和标注，不混用分析单位。
- 实验语境此前覆盖Huang/Small/Full为200/200/1592条；全语境字符覆盖200/200/1600字。新核验后重新检查，缺失不补零、不用其他词语境代替。
- 不根据目标排名或模型是否正确删行；完整Target Logit使第三名及以后也能参与。

## 图形与可复查输出

三张PDF，各有Huang/Wang Small/Wang Full三个panel。y为TOP rate，x依次为目标、最强非目标、目标优势；差值图加x=0参考线。只做逐item散点和描述Pearson/Spearman关联；不新增显著性检验、回归或频率控制模型。原始峰高图仍保留。

建议输出seed级/Character–Word级指标、行为配对与缺失审计、描述关联、输入/配置记录和三个PDF。单独记录行为TOP分母及目标模型正确比例，避免把不同分母或错误率视为人的机制。

## 核验与边界

1. 三个指标必须来自同一输入，且跨seed键与重复位置数一致；rank1/2的目标值与旧top1/top2对应，rank>=3不再丢弃。
2. 用原最大logit和已有entropy验证新旧提取的一致性；原CSV全部旧列的检查由独立audit负责，不为这些图重复扫描全grid。
3. 第三图不同于旧的非负top1−top2 gap。目标排名第二时等于负gap；目标排名第三及以后可以更负，不能把旧gap直接当作目标优势。
4. 候选优势下降可能来自目标减弱、非目标增强或两者变化；两个原始分数的边际相关不能自动分解其来源。
5. 数据集重叠、Full参与原模型选择、跨语境与指定语境的估计对象不同等限制继续保留。

完整数据audit通过；实际结果与图形核验记录在独立结果文件，本文保留计算设计与口径说明。
