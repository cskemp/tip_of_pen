# 跨语境平均最大 logit 与 TOP：初步结果

2026-10-12，用户授权后完成。仅使用已从网络提取的 CSV 指标；没有重训、推理、新增行为模型拟合，或修改 manuscript、response、Figure 2。

## 实际分析单位与核验

固定主模型 hidden22、epoch11、10 seeds。每个 seed 的 106,844 字位置，经同一 Character–Word 重复位置平均后，得到 105,617 个字–语境条目，涵盖 4,677 个字。各 seed 的语境键及重复位置数完全一致。

每个字先在全部已评估 CLD 语境内等权平均最大 logit，再等权平均 seeds。最大值可以来自错误候选；未按模型正确与否筛选。人的 TOP rate 在每套 canonical 数据内按字符汇总，分子为 TOP 次数，分母为 `top_eligible` trials。不用全部 trials 作分母，不用行为 trial 数或训练频率加权模型语境。

这回答的是字符在模型语料中平均输出峰高与人类 TOP rate 的关系，不是实验指定词语境内的输出关联。主图三个 panel 共享坐标，每点为一个字，不含拟合线或显著性检验。

## 结果

| 数据集 | 配对字数 | 合资格 TOP trials | Pearson r | Spearman rho |
|---|---:|---:|---:|---:|
| Huang | 200 | 9,703 | 0.080 | 0.057 |
| Wang Small | 200 | 4,273 | 0.128 | 0.201 |
| Wang Full | 1,600 | 37,766 | 0.367 | 0.482 |

Huang/Wang Small 每字 CLD 语境数中位数为 6.5（范围 2–44），Wang Full 为 21（2–364）。每字人类 TOP 分母：Huang 10–64；Wang Small 3–39；Wang Full 1–47。未做分母阈值筛选；非常小分母对应的 TOP 比例不精确，当前关联为逐字等权的初步描述。

逐 seed 的 Pearson r 范围：Huang −0.045 至 0.128；Wang Small −0.004 至 0.131；Wang Full 0.205 至 0.303。Spearman rho 范围分别为 −0.043 至 0.119、0.009 至 0.146、0.252 至 0.375。跨 seed 平均预测量的关联不同于逐 seed 相关系数的平均，不应混淆。

本分析 Wang Full 的 1,600 字均可配对。此前按实验 Character–Word 提取 entropy 的 8 个缺失条目仍然缺失那个特定语境；这些字符在其他 CLD 语境有输出，所以在此次全语境字符平均中可用。八字为百、鬓、剑、届、磷、两、每、秒；没有填补缺失词语境，也没有把缺失当零。配对审计保存了全部 2,000 个 dataset–character 条目。

## 怎样理解会议里的 high bar

Huang 没有呈现清楚的单调关系；Wang Small 有较弱正向模式；Wang Full 显示较明显的正向关系，而且各 seed 均为正向。这些图没有显示简单的“TOP 越高，最高输出柱子越低”趋势。Wang Full 的低 TOP 字有不少平均最大 logit 很低，而高 TOP 字的峰高整体偏高。

这不能据此认定 blocking：当前仅看最高值，尚未证明多个候选同时突出，也未证明高峰属于目标。原始 logits 的共同偏移不影响 softmax，因此“较高／较低”不是参数化无关的心理激活。两个 200 字集与 Full 的样本范围不同且重叠，不能称三个独立重复；Full 包含原模型选择涉及的字符，关系也未控制频率等变量。

当前较稳妥的结论：峰高本身在两个小数据集中解释力有限；较大字符范围中，较高 TOP 并未伴随较低原始输出峰值。下一步若继续，才需要将峰高与候选差距／概率形状结合；本轮未执行这些新增指标分析。

后续状态：用户随后授权补充第二 logit、gap、entropy/前二概率和，已完成并记录在 `candidate_support_results.md`；本文件保留最初峰高探索的结果与当时范围。

## 输出与验证

- 图：`output/maximum_logit_top_by_character.pdf`；已渲染并视觉检查，未见标签遮挡或裁切。
- 描述结果：`output/descriptive_correlations.csv`；逐 seed：`output/descriptive_correlations_by_seed.csv`。
- 全部模型字符指标：`output/character_maximum_logit.csv`；逐 seed 字符指标：`output/character_maximum_logit_by_seed.csv`。
- 覆盖、TOP 次数／分母和模型正确比例：`output/character_top_pairing_audit.csv`。
- 配置、输入文件大小／时间和软件版本：`output/run_metadata.json`。
- 运行说明及可调整脚本：`README.md`、`01_maximum_logit_top.py`。

运行正常结束；已检查 10-seed 键与位置数一致、有限 logits、TOP 合资格二值结局、每字 10 个 seeds、全部 2,000 行配对、TOP 分子不超过分母及比例在 0–1。使用本机已有 Python 包，没有安装依赖。
