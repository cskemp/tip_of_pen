# 第二候选、领先差距及概率分散：补充观察

2026-10-12，用户同意补充三组观察后完成。固定 hidden22、epoch11、10 seeds；不重训、不新增推理或行为模型、不修改 manuscript/response/Figure 2。

## 澄清图中每点的单位

原始模型行是字符在一个词语境／位置中的输出。最初依据会议建议，先平均同一 Character–Word 的重复位置，再在每字全部 CLD 语境内等权平均，最后平均十个 seeds。因此初步图及本轮图中的每点均为**跨语境的字符均值**，不是 Character–Word。新图已在顶部标明单位。

第一与第二 logit 使用同一批语境；先前“两列来自一些语境、另一些语境”的表述不准确。真正边界是跨语境均值可能遮盖同一字符在不同语境／seed 的分布。新增 gap、前二概率和及尾部概率均在同一原始输入行内定义，然后才汇总；保留 Character–Word 明细，并没有把不同输入中的候选拼接成一次竞争。

## 实际计算与核验

- 每个 seed：106,844 positions、105,617 Character–Word 条目、4,677 字。语境键与重复位置数跨 seed 一致。
- gap 使用同一次输出中第一、第二大 logit 的差；已核保存的 gap 与减法在四位小数舍入容差内一致。
- 前二概率占比是同一次输出的 p1+p2；尾部质量为 1−(p1+p2)。只在舍入容差内将概率和裁到 [0,1]。
- entropy 使用已保存的完整分布 entropy，再进行位置／语境／seed 平均，不从平均概率重算。
- 已核最高候选身份与 Is Correct 一致、logit/probability 排序、有限值及边界。
- 字符层级两种平均顺序一致；第一大 logit 与此前输出一致（容差1e-10）。
- 实验指定 Character–Word 的 entropy 与 canonical `*_trials_with_entropy.csv` 一致（最大误差8.9e-16）。该匹配层级 Huang/Wang Small/Wang Full 可用200/200/1592条；8个缺失词语境未填补。跨全部语境字符均值仍可配对200/200/1600字。
- 所有图已渲染并视觉核验；gap 图将关联数值放到右上，避免遮挡左侧密集数据。

## 描述关联

以下是**跨语境字符均值**对各数据集 TOP rate 的 Spearman rho；无显著性检验、拟合线或频率控制。

| 指标 | Huang (200字) | Wang Small (200字) | Wang Full (1600字) |
|---|---:|---:|---:|
| 第二大 logit | 0.086 | 0.224 | 0.532 |
| 第一−第二 logit gap | −0.156 | −0.184 | −0.554 |
| entropy | 0.305 | 0.365 | 0.594 |
| 前两候选概率和 | −0.295 | −0.345 | −0.583 |

对应 Pearson r：第二logit 0.102/0.146/0.376；gap −0.145/−0.157/−0.336；entropy 0.275/0.318/0.533；前二概率和 −0.272/−0.310/−0.530。

三个数据集各自的10个 seeds 中，gap 对 TOP 均为负向，entropy 均为正向，前二概率和均为负向。Huang 的第二大原始 logit 则并非所有 seeds 都为正，且关联较弱。逐 seed rho 范围保存于 CSV；它们不是相互独立的重复实验。

## 当前可以怎样解读

1. 第二大原始 logit 与 TOP 的关系和最大 logit 类似：Full 较清楚，小集弱一些。Full 中较高 TOP 不仅伴随第一候选峰高上升，也伴随第二候选上升。
2. gap 随 TOP 增高而减小，尤其 Full：第一候选相对第二候选的领先优势减少。这个相对优势指标不受 logits 共同平移影响；它仍不是抑制机制的直接测量。
3. 更一致的是概率形状：较高 TOP 伴随较高 entropy、较低的前二概率占比，意味着更多概率质量落在第三名及以后。因此平均模式不能只概括为两根突出柱子平分概率；候选分散涉及前二之外的质量。

这些是同一输出分布的相关描述，不是四份独立机制证据。尾部质量不能确定尾部中有多少个候选、哪些候选突出，也不能区分“目标支持不足”与“竞争者支持增强”的因果来源。上述均值还不能证明同一字在每个语境都呈现相同形状。

当前可说模型的困难关联较直接体现为领先优势减少与概率分散，而不是原始峰高降低；不能据此识别人类 transmission deficit/blocking，也不能宣称模型实现了候选间抑制。数据集重叠、Full 包含原超参数选择涉及的字符、TOP 分母较小以及未控制频率的限制仍在。

## 文件

输出位于 `output/candidate_support/`：

- `second_logit_top_by_character.pdf`：第二大 logit–TOP。
- `leading_gap_top_by_character.pdf`：gap–TOP。
- `probability_shape_top_by_character.pdf`：entropy–TOP、前二概率和–TOP。
- `descriptive_correlations.csv`、`descriptive_correlations_by_seed.csv`：Pearson/Spearman 描述值。
- `character_metrics.csv`、`character_metrics_by_seed.csv`、`character_top_pairing.csv`：字符层级指标、seed明细与配对。
- `context_metrics.csv`：全部 Character–Word 层级指标，尚未跨词语境平均。
- `experimental_context_pairing_audit.csv`：指定行为词语境的单独配对审计；本轮未对这个层级新增图或关联统计。
- `run_metadata.json`：设置及平均口径。

运行与绘图说明见 `README.md`；脚本为 `02_candidate_support_top.py`。若后续要回到 manuscript 常用的 Character–Word 单位，可以直接使用已保留的 context 明细与 canonical 行为配对，不需要 `.pth` 或重训；应单独注明分析单位和覆盖变化。
