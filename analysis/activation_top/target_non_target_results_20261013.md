# 目标与最强非目标支持：两个分析口径的结果

2026-10-13。新版150个完整模型evaluation全部通过旧字段一致性与目标列核验后，按用户选择完成两种口径下的三个图，共六个PDF。没有重训、网络推理或新增行为模型；未修改manuscript、response或Figure 2。

## 设置与计算

固定hidden22、epoch11、10 seeds。每条输入记录内：Target Logit取新增目标列；Top1 Char为目标时Max Non-target Logit取Top2 Logit，否则取Top1 Logit；Target Margin为前两项相减。用身份判定而非只看rank，保留所有错误预测和rank>=3目标，不作选择性删除。

每个seed内先平均同一Character–Word的重复位置。实验语境口径再等权平均seeds，与同一Character–Word的canonical合资格TOP trials配对。跨语境口径在每字全部CLD语境内等权平均，再等权平均seeds，与字符TOP配对。频率和人类trial数均不加权模型语境。

三个指标分别绘制TOP散点；差值图标出x=0，负值为目标平均落后，正值为目标平均领先。均值正负不表示每个seed/语境都同方向。图中统计文字位于差值图右上，避免与零线和密集点重叠。全部六图已渲染核验。

## 覆盖

| 口径 | Huang | Wang Small | Wang Full |
|---|---:|---:|---:|
| 实验指定Character–Word | 200 | 200 | 1,592 |
| 全部CLD语境字符均值 | 200 | 200 | 1,600 |

TOP合资格trials分别为9,703/4,273/37,593（实验语境）和9,703/4,273/37,766（跨语境字符）。Full的8个实验提示词缺失依旧未填补；对应字符在其他CLD语境有输出，所以字符均值可用。完整行为配对审计包含4,000行，实际用于散点3,992行。

## 描述关联

以下为Spearman rho；未做显著性检验、拟合趋势线或频率控制。

| 口径 | 指标 | Huang | Wang Small | Wang Full |
|---|---|---:|---:|---:|
| 实验语境 | Target Logit | 0.089 | 0.102 | 0.426 |
| 实验语境 | Max Non-target Logit | 0.180 | 0.238 | 0.553 |
| 实验语境 | Target Margin | −0.158 | −0.255 | −0.611 |
| 跨语境字符均值 | Target Logit | −0.005 | 0.117 | 0.398 |
| 跨语境字符均值 | Max Non-target Logit | 0.094 | 0.229 | 0.548 |
| 跨语境字符均值 | Target Margin | −0.137 | −0.188 | −0.589 |

对应Pearson r：实验语境目标0.143/0.092/0.318、非目标0.190/0.184/0.396、差值−0.149/−0.228/−0.443；跨语境目标0.041/0.069/0.297、非目标0.105/0.149/0.388、差值−0.131/−0.169/−0.433。

两种口径、三个数据集中，差值与TOP的逐seed Spearman均为负。实验语境的逐seed rho范围：Huang−0.183至−0.090，Small−0.249至−0.163，Full−0.577至−0.539；跨语境分别为−0.207至−0.068、−0.198至−0.109、−0.567至−0.537。这是固定行为样本下训练seed变化的稳定性，不是独立行为重复。

## 可支持的解释

Wang Full的两种口径呈现相似方向：高TOP伴随较高的目标与非目标原始分数，但目标相对最强非目标的优势较小。两个200字集的原始峰高关联弱一些。现在差值明确涉及目标，而非任意两个最高候选；目标排名第三及以后也参与分析。

这增强了“目标相对支持不足与TOP关联”的描述。不能把较高的原始目标logit等同于充分的心理激活，不能由此排除TD；也不能把最强非目标与TOP的正相关解释为竞争者已经造成阻塞。原始logits共同平移、未控制频率、样本重叠及Full涉及原模型选择等边界仍在。不同指标的相关系数大小不是两种来源的因果分解，也未检验它们相关强度的差异。

## 文件与已完成核验

脚本：`04_target_non_target_top.py`。输出位于`output/target_non_target/`：

- `target_logit_top_character_word.pdf`、`max_non_target_logit_top_character_word.pdf`、`target_margin_top_character_word.pdf`：实验指定语境。
- 同名以`character_all_contexts.pdf`结尾的三个PDF：跨语境字符均值。
- `metrics_*.csv`、`metrics_by_seed_*.csv`：两种口径的指标和seed级记录。
- `pairing_audit.csv`、`coverage.csv`：行为分母、缺失、包含状态和覆盖。
- `descriptive_correlations.csv`、`descriptive_correlations_by_seed.csv`：Pearson/Spearman描述值。
- `run_metadata.json`：固定设置、平均定义、audit结果和软件版本。

已核：跨seed语境键与重复位置数一致、10 seeds完整、差值等于目标均值减非目标均值、有限值与TOP范围、缺失仅指定Full8条、跨语境字符TOP分母/比率与初步分析完全一致。PDF全部渲染检查，绘图修正未重算关联或更改数据。
