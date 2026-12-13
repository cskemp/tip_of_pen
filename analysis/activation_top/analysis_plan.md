# OrthoNet 输出支持、候选竞争与 TOP：探索方案

日期：2026-10-12。状态：用户随后授权先落实会议提出的跨语境平均最大 logit–TOP 图，再补第二大 logit、gap、entropy与前二概率和；已运行并核验，见 `initial_results.md`、`candidate_support_results.md`。其他较广指标仍为讨论方案。独立探索，不修改 manuscript、response 或 Figure 2。

## 问题与会议依据

依据 `meeting_transcript/Charles_meeting_20261012.txt` 03:13–14:48：先检查最大 softmax 前输出与 TOP 的关系，再考虑 top-one/top-two gap 及多候选模式。Charles 明确将其定位为低成本模型内部探索，是否进入论文尚未决定；即使得到清楚模式，也不能据此识别人类的 transmission deficit 或 blocking 机制。

本探索首先回答：高 TOP 的字符／语境，在现有固定模型中是否伴随较低的输出峰值、更小的领先优势、或更分散的候选支持？“弱传递”和“阻塞”只作为受限定的功能类比，不用指标直接给字符分配机制标签。

## 已核输入与实现

- 仓库规则：`AGENTS.md`；协调范围：`first_review/revision_tracker.md` T07/T09。Figure 2/T06 在另一聊天处理。
- 主模型既定设置：两隐藏层，hidden dimension 22，epoch 11，10 seeds：7、42、88、123、200、314、456、555、789、999。依据 `analysis/model_behavior/README.md` 及其提取脚本；不为本探索重新选择超参数。
- 现有评估：`models/twolayers_10-random-seeds/checkpoint/evaluation_CLD_twolayers_hidden22_seed{seed}.csv`。保存 Epoch、Context Word、Target Char、Frequency、Is Correct、Target Rank、Top1/Top2 Char、Entropy、Top1/Top2 Logit、Logit Gap、Top1/Top2 Prob、Prob Gap；数值输出四舍五入至四位小数。
- canonical 行为数据：`data/processed/huang_trials.csv`、`wang_small_trials.csv`、`wang_full_trials.csv`；参考熵及覆盖校验用同目录 `*_trials_with_entropy.csv`。TOP 分母须使用 `top_eligible`，结果用 `top_binary`，不能将全部 trial 当分母。
- 网络实现：`models/twolayers_3-random-seeds/training/train_twolayers.py` 与 evaluation 脚本，forward 返回 `output_layer(h2)`。因此 softmax 前量是字符输出 logits；真正的 hidden activations 是 ReLU 后的 h1/h2。
- embeddings 位于 `data/embeddings/word_meaning_embeddings.pt` 和 `word_pinyin_embeddings.pt`。本轮文件清单检索未找到本地 `.pth` 权重。完整 logits／hidden activations 的新增推理需先定位既有权重，不能因未找到而重训。
- 过去 gap 的定位结果：已找到各评估脚本中的提取实现及现有 CSV 字段；在 analysis、preprocessing、first_review 的 Python/R/Markdown/notebook 搜索中未找到独立 gap–TOP 统计报告或脚本。会议提及过去讨论，但旧关联结果尚未核实，不声称已复现。

## 指标与边界

令输出为 z，概率 p=softmax(z)，目标为 t；z_(1)、z_(2) 是按输出大小排序的前两项，不一定包括目标。

| 指标 | 功能 | 当前 CSV 能否得到 | 解释限制 |
|---|---|---|---|
| 最大原始 logit z_(1)；第二大 z_(2) | 直接检查会议提出的峰高与多个突出候选 | 是 | 固定模型坐标系下描述；不能当作可识别的绝对激活／连接强度 |
| leading gap z_(1)−z_(2) | 第一候选对第二候选的优势 | 是 | 等于 log(p_(1)/p_(2))；小 gap 可由近均匀分布或两个突出候选造成 |
| p_(1)、p_(2)、剩余质量 1−p_(1)−p_(2) | 区分前两项集中与大量其他候选分担 | 是 | 剩余质量不揭示尾部具体候选数与身份；受保存精度影响 |
| entropy H、effective number exp(H) | 所有候选的总体分散程度 | 是 | exp(H) 是熵的重表达，不是独立证据，也不等于有心理意义的候选数量 |
| Target Rank、正确预测比例 | 明确最高输出是否指向目标 | 是 | 错误预测不等同人类 TOP |
| 目标 logit／目标概率、目标−最强非目标 margin | 区分目标支持与非目标优势 | 目标排名前二时可局部得到；其余缺失 | 不将缺失当零，不只保留排名前二作为完整目标分析 |
| z_(1)−mean(z)、z_t−mean(z)；候选距峰值计数 | 去除共同偏移、观察多候选形状 | 否，需完整 logits | 去偏移仍不能识别生物学激活尺度或弱连接机制 |
| hidden-layer norm、活跃单元比例等 | 内部表征分布的后续描述 | 否，需权重推理 | 隐藏单元不是字符候选；尺度依赖参数化，不自动对应传递不足 |

共同平移不变性：softmax(z+c·1)=softmax(z)。例如 (0,0,0) 与 (10,10,10) 的概率与 entropy 完全相同，但最大 logit 不同。交叉熵训练不能单独识别这种共同成分；固定实现中的原始峰值可有描述关联，却不构成“所有字符的绝对支持较弱”的充分证据。也不能将低峰值直接解释为权重弱：z_j=w_j^T h+b_j 同时受输入表征、权重、偏置及正负抵消影响。

多候选共同突出是候选竞争相容模式；softmax 的归一化依赖不等于模型显式实现了候选间抑制。当前 forward 没有输出候选之间的递归或侧抑制步骤。目标本身较弱与竞争者较强也可并存，不能预设两类互斥。

理论对照：TD 原理论涉及 lexical–phonological priming 的弱传递，将其应用于正字法映射是本项目的功能类比。James & Burke (2000) 的语音启动结果支持 TD，并未发现语音相关词普遍阻塞目标；不把该口语证据当作中文 TOP 的直接证明。来源：https://pubmed.ncbi.nlm.nih.gov/11185771/ 。

## 最小方案：先用已有 CSV

1. 固定既定 epoch/hidden dimension，分块读取 10 个 seed 的评估。先核对字段、有限值、epoch、item 键、重复位置、seed 覆盖、gap 恒等式及参考 entropy；注意四位小数容差。
2. 使用 canonical 行为 trials，按 Character–Word 统计合资格 TOP 次数和分母；保留没有合资格 trials 的条目状态。Huang 与 Wang Small 分开，Wang Full 作探索背景；三者有重叠，不称三次独立验证。Wang Full 也涉及原模型选择数据，不能视为本探索新留出集。
3. 在每个 context/position、每个 seed 内先算指标，再平均重复 target positions，再等权平均 seed。gap、entropy、rank、exp(H) 等非线性指标不能从跨 seed 平均后的 logits／概率重新计算。保留 seed 级结果及正确预测比例。
4. 主图用匹配行为语境的 Character–Word。满足会议的字符汇总图时，将同一字符的行为合资格 TOP 次数／分母分别相加；模型语境默认等权平均，报告语境数、范围与正确比例。必须说明全 CLD 语境均值与实验指定语境输出回答不同问题；全 CLD 平均只作为可选敏感性描述。
5. 分数据集绘 TOP rate 对 raw maximum、leading gap、p_(1)、residual mass、entropy 的散点；同时查看 maximum×gap 的二维模式及真实 context 候选例子。只用 PDF，输出到本 analysis 目录，不写 manuscript figures。展示 TOP 分母及估计不确定性，避免少量 trials 的极端比例主导视觉解释。
6. 用描述性 Spearman 关联、seed 方向一致性与指标互相关帮助读图；不做机制分类阈值搜索、不按最漂亮的 seed／指标挑结论。若要加统计检验或控制频率，先讨论其目的、重叠样本与推论单位。本轮不新增行为模型拟合。

先保留原始 maximum 以落实 Charles 的具体建议，同时用 gap、概率质量、正确率约束其含义。已有 CSV 无法真正恢复完整目标支持或多候选身份，因此第一阶段的合理目标是确定是否值得扩展，而不是完成 TD/blocking 的鉴别。

## 何时扩展、何时停止

- 若只有原始 maximum 与 TOP 有关联，概率形状无清楚模式：报告固定参数化下的关联与平移边界，停止机制解释。
- 若小 gap 且 p_(1)+p_(2) 高、其余质量低：有少数候选共同突出模式；检查目标是否为其中之一，仍不称抑制或 blocking 被证实。
- 若小 gap 且前二质量低、entropy 高：支持更广泛的分散模式；不能仅凭此命名为 transmission deficit。
- 若关联混杂、跨 seed 不稳定：可止于描述，并用此约束讨论措辞。没有义务增加附录图。
- 若有稳定且值得解释的模式：先定位现有 `.pth`、checkpoint mapping、训练 scale_K，然后讨论一次固定模型推理，提取完整 logits、目标 margin、非目标条件 entropy 和候选距峰值计数。无需重训；若权重不可得，记录可识别性限制。
- 真正机制检验需另行定义干预及可区分预测；提高竞争者 logit 自然降低 softmax 目标概率的算术结果本身不构成 blocking 检验。重训、新架构和新增行为拟合都超出本最小探索。

## 下一步讨论

原建议以指定行为语境为主，并组合 gap／概率质量与目标排名。用户随后明确选择先按 Charles 的建议，计算每个字跨语境平均最大 logit。因此已实施部分采用全部 CLD 语境等权平均，而不是实验指定语境；仅最大 logit–TOP 的图与描述关联。其他指标和扩展仍待讨论。
