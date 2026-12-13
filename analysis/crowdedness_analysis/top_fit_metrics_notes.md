# Wang Full TOP rate：crowdedness 模型的 likelihood 与 Δmarginal R²

核查日期：2026-09-26。来源 run：`20260918T205749.089164`。
本文件为数值核查与讨论建议，不是已录入 Overleaf 的正文或正式 response。

**解释状态更新**：用户指出下文初次解释只说明负值如何在算术上产生，没有充分解释为何其他比较为正；该批评成立。不能把“GLMM R² 可以下降”写成“本组本应下降”。初版正文/response 短段尚不足以完成这个解释任务，未获用户接受。新增跨模型对照见文末；仍缺少单独识别 type frequency 与 crowdedness 作用的一个中间模型。

**补充拟合更新**：用户随后明确授权一个缺失模型，该拟合已完成；在无 crowdedness、仅控制 type frequency 的情况下，entropy 的 ΔR² 已为 −.001845271。此前“缺失模型/尚未拟合”记录保留为讨论历史，以文末最新结果为准。

## 结论与范围

负的是 **Δmarginal R²**，不是绝对 R²。Raw 和 frequency-weighted 的 Crowdedness → Crowdedness + entropy 均出现约 −.0019 的净变化，而同一步 LRT 显著、AIC/BIC 下降。数值可以同时成立，已从保存的二项 logit GLMM 重构；没有重拟合或改动原输出。

这支持 entropy 在控制 lexical variables、type frequency 和 crowdedness 后仍提供 likelihood 层面的条件贡献；不支持“marginal R² 提高”，也不能把显著性解释成很大的解释率增益。固定预测方差下降有具体系数重估与协方差分解支持，不能简写成“随机方差上升”或“entropy 与已有预测项的协方差为负”。

## 数据、模型与版本核查

- 六个保存模型（raw/freq × base/crowd/crowd_ent）均为 37,593 个相同顺序的 trials，203 subjects，1,592 items；其中 2,260 个 TOP trials。不能将这里的 pooled trial 比例与 character-level 平均 TOP rate 混用。
- 因变量为相同的 `top_binary`，无权重（prior weights 均为 1）、无 offset。`freq` 指 crowdedness predictor 的 frequency weighting，不是给行为 trials 加权。
- Base 包含 frequency、AoA、context familiarity、phonetic radical order、regularity、strokes 和 **type frequency**；它不是主 entropy 分析的六变量 Base。
- Crowdedness 增加 semantic、sound crowdedness 及其交互（3 df）；下一步增加 entropy（1 df）。相邻模型的共同 model-frame 列、固定设计列、随机设计矩阵逐项相同。
- 均为 binomial-logit，subject/item 交叉随机截距，无随机斜率或随机效应相关参数；相同 bobyqa 设置，maxfun=200,000，nAGQ=1（Laplace），非 REML。
- 独立按当前输入重建 eligibility、中心化/z 标准化及共同 complete-case 筛选，逐模型核对 trial 原始行号和变量数值。crowdedness trial 文件的全部 canonical entropy trial 列与 canonical 文件一致，唯一非逐 bit 相同的是 entropy 的浮点 CSV 往返误差，最大 4.44e−16。
- 三个 crowdedness 输入 MD5 均与原 manifest 相符。四个统计 CSV、manifest 和 completed_run 指向同一 run；六个 RDS 的系数、SE/z/p、随机方差、likelihood、AIC/BIC、R² 均与 CSV 数值一致。RDS 没有嵌入 run_id，故这是数值/数据一致性核验，不声称存在完整的嵌入式历史版本签名。
- 当前制表脚本仅在内存中构表，与两个现存 tex 逐行相同，没有重新写表。raw Base→Crowdedness 的 −.000226 在三位小数下显示为 .000；不是计算时把负值截断。
- 原记录：optimizer code=0、normal exit，无 fit/LRT/R² 警告，无 singularity，R² status=ok。本轮也验证非 singular。**六个 RDS 的 optinfo$derivs 均为 NULL**，因此没有保存的 Hessian/scaled gradient 可供独立复核；不能将“日志无异常”写成全面数值诊断或全局最优验证。没有为此新增拟合或数值导数计算。
- 本轮使用原版本 lme4 2.0-1、insight 1.5.4、performance 0.18.2；Matrix 为当前已安装 1.7-4，而原 run 为 1.7-0。全部重构检查通过。启动时有 locale 与 Matrix 构建于 R 4.4.3 的环境警告；并非原拟合警告，完整 audit sessionInfo 单独保存。

## 实际数值

| Version | Model | Marginal R² | Conditional R² | logLik | AIC | BIC |
|---|---|---:|---:|---:|---:|---:|
| 两版本 | Base | .389194493 | .634952217 | −5783.441538 | 11586.883076 | 11672.228807 |
| Raw | Crowdedness | .388968343 | .634650808 | −5781.744789 | 11589.489579 | 11700.439030 |
| Raw | + entropy | .387039064 | .628973864 | −5766.618747 | 11561.237493 | 11680.721517 |
| Weighted | Crowdedness | .388307733 | .634235558 | −5782.225086 | 11590.450171 | 11701.399622 |
| Weighted | + entropy | .386455715 | .628420400 | −5766.657756 | 11561.315513 | 11680.799537 |

所有差值均为后一个模型减前一个模型；AIC/BIC 负值表示降低。

| Version / comparison | ΔR²m | χ² | df | p | ΔAIC | ΔBIC |
|---|---:|---:|---:|---:|---:|---:|
| Raw Base→Crowdedness | −.000226150 | 3.393497 | 3 | .334840 | +2.606503 | +28.210222 |
| Weighted Base→Crowdedness | −.000886760 | 2.432904 | 3 | .487539 | +3.567096 | +29.170815 |
| Raw Crowdedness→+entropy | −.001929279 | 30.252085 | 1 | 3.7938e−08 | −28.252085 | −19.717512 |
| Weighted Crowdedness→+entropy | −.001852018 | 31.134659 | 1 | 2.4073e−08 | −29.134659 | −20.600085 |

不能把 entropy 这一步的 AIC/BIC 优势移用到 Base→Crowdedness。尤其最终模型相对 Base 的 BIC 仍更高；其相对 Crowdedness 的 BIC 下降是不同的比较。

Entropy 的系数为 raw β=.470296、SE=.084551、z=5.562272、Wald p=2.6628e−08；weighted β=.473712、SE=.083920、z=5.644806、p=1.6537e−08。Wald 95% CI 分别 [.304579, .636014]、[.309232, .638192]。这些 p 与 LRT p 不混用。entropy 仅中心化，fitted-trial SD=.953110；对应每 SD 条件 odds ratio=1.5656/1.5707，可解释关联大小，但它不是 model fit 改善指标。

## R² 重构：分布特定方差固定，分子下降比例更大

此处使用 Nakagawa latent-scale marginal R²：

`R²m = Var(Xβ) / [Var(Xβ) + σ²item + σ²subject + π²/3]`。

`Var(Xβ)` 是相同 trial 行上的固定线性预测值样本方差。Bernoulli-logit 的默认分布特定方差为 π²/3=3.289868134；额外 dispersion variance=0。**没有一个像 Gaussian residual variance 那样被重新估计并下降的 σ² 项。** 本轮以手工公式、`insight::get_variance`、`performance::r2_nakagawa` 三路复核一致。依据：[insight 文档](https://easystats.github.io/insight/reference/get_variance.html)、[performance 文档](https://easystats.github.io/performance/reference/r2_nakagawa.html)。

| 方差项 | Raw crowd | Raw +entropy | Weighted crowd | Weighted +entropy |
|---|---:|---:|---:|---:|
| 固定预测 Var(Xβ) | 3.502552039 | 3.431853872 | 3.492633763 | 3.421577348 |
| Item 随机截距 | 1.246057191 | 1.177158834 | 1.245865236 | 1.174169909 |
| Subject 随机截距 | .966245268 | .968063592 | .966132492 | .968121827 |
| 分布特定方差 | 3.289868134 | 3.289868134 | 3.289868134 | 3.289868134 |
| 总和 | 9.004722632 | 8.866944433 | 8.994499625 | 8.853737217 |

Raw 固定方差下降 2.01848%，总和下降 1.53007%；weighted 为 2.03447% 和 1.56498%。分子相对下降更快，比例自然下降。随机方差合计反而下降（raw 2.212302459→2.145222427；weighted 2.211997728→2.142291736），主要来自 item 项；subject 项略升。

一个精确代数展示是先按旧分母计分子变化，再计分母变化：raw −.007851232 + .005921953 = −.001929279；weighted −.007899985 + .006047967 = −.001852018。这是指定顺序的算术分解，不是两种因素的独立因果贡献。

## 固定预测方差为什么变小

令 L 为原有全部固定预测项之和，E 为 entropy 预测项。加入 entropy 后其余系数也重新估计，不是保持旧 L 再追加 E。

| 分量 | Raw | Weighted |
|---|---:|---:|
| 旧模型 Var(L) | 3.502552039 | 3.492633763 |
| 新模型 Var(L) | 2.213120154 | 2.198515850 |
| 新模型 Var(E) | .200922915 | .203852026 |
| 新模型 2Cov(L,E) | 1.017810803 | 1.019209471 |
| 新模型总 Var(L+E) | 3.431853872 | 3.421577348 |

Raw 旧项方差减少 1.289431885，entropy 方差及其正协方差合计补回 1.218733719，净减少 .070698167。Weighted 旧项减少 1.294117914，补回 1.223061497，净减少 .071056416。

Raw 更细的分解（交叉行均为 **2×covariance**）如下；lexical 指六个 lexical predictors，type frequency 单列：

| 分量 | Crowd | +entropy |
|---|---:|---:|
| Var(lexical) | 1.482842836 | .953868261 |
| Var(type-frequency 项) | .565265862 | .388078836 |
| Var(crowdedness 三项合计) | .008439734 | .002722240 |
| lexical × type frequency | 1.358832074 | .837337810 |
| lexical × crowdedness | .053419309 | .019280673 |
| type frequency × crowdedness | .033752225 | .011832334 |
| Var(entropy 项) | 0 | .200922915 |
| lexical × entropy | 0 | .592309354 |
| type frequency × entropy | 0 | .421518824 |
| crowdedness × entropy | 0 | .003982626 |

与之对应，raw frequency β −.642075→−.299119；type frequency β −.753088→−.623992；weighted 为 −.648671→−.296729、−.751864→−.619789。trial 行上 entropy–frequency r=−.828137、entropy–type frequency r=−.754766，frequency–type frequency r=.799020。负的 predictor 相关与负的 frequency 斜率共同产生正的预测项协方差，不能混淆二者。

这些是“共享预测信息在系数重估后重新分配”的具体统计证据；相关或系数改变本身不能证明共同心理机制，也不能识别 type frequency 单独导致负 ΔR²。现存模型缺少“六 lexical + type frequency + entropy、无 crowdedness”的中间模型，本轮不补拟合。

R² 的随机部分采用模型假设下的方差参数之和，不额外加入经验 BLUP 与固定预测值之间的样本协方差。上表的固定预测项协方差，与下面随机效应积分的曲率项不是同一概念。

## Likelihood 改善的具体数值含义

GLMM 的 `logLik` 是对随机效应积分后的 likelihood 的 Laplace 近似，不是把 subject/item 的条件众数代入后，将每个 trial 的 Bernoulli likelihood 相乘。不能把 Gaussian latency 的似然分解搬到这里。

对此处单次 Bernoulli、单位权重、nAGQ=1 模型，保存的目标值可精确重建为：

`−2 logLik_Laplace = D_conditional + ||u_hat||² + log|L L'|`。

第一项是 fitted probabilities（含随机效应条件众数）对应的 Bernoulli deviance；第二项为标准化随机效应条件众数的平方和；第三项是随机效应积分的局部曲率修正，`L` 为相应 Cholesky 因子。此处以保存的 `drsum/ussq/ldL2` 和独立的 Bernoulli log scores、u 平方和及矩阵 determinant 相互核对。依据：[lme4 GLMM 文档](https://lme4.github.io/lme4/reference/glmer.html)、[lme4 源码](https://raw.githubusercontent.com/lme4/lme4/master/src/respModule.cpp)；源码网页为当前版本，实际恒等式已在本地保存对象上验证。

| 加入 entropy 后的变化 | Raw | Weighted |
|---|---:|---:|
| 条件 Bernoulli deviance | +15.346731 | +16.171807 |
| 标准化随机效应平方和 | −13.002592 | −13.478669 |
| 积分曲率项 | −32.596224 | −33.827797 |
| 合计 Δ(−2 logLik) | −30.252085 | −31.134659 |

因此，改善不是由条件 deviance 下降驱动；它反而略升，但随机效应惩罚/积分曲率项下降更多。LRT 的 χ² 正好是上表合计的相反数。AIC 再扣除新增 1 个固定效应带来的 2 点惩罚，得到降低 28.252085/29.134659。

**合理解释**：entropy 与原有 predictors 共同描述了字符间某些系统性 TOP 差异，使模型在估计更小 item 随机方差、较低随机效应惩罚的情况下，获得更好的边际 likelihood。这与 entropy 提供 crowdedness 未完全涵盖的信息相容。它不是“item 方差每降低多少必然导致多少 likelihood 改善”的因果分解；所有参数与随机效应条件众数共同改变，曲率也依赖 fitted probabilities。

**尚未验证**：样本外预测改善；哪类字符或哪些 trial 产生主要增益；type frequency 的独立因果作用；hidden-layer 非线性或特定心理机制；样本规模/字符多样性是否调节这些效应。raw/weighted 是同一数据的两种分析，不是独立复制。无需为当前算术问题新增拟合。

## 如何回答编辑的 amount of improvement（建议，待讨论）

1. 保留全部模型 marginal R² 及带符号的相邻 ΔR²。把 ΔR² 称为 fixed-effect explained-variance proportion 的**净变化**；本例为约 −.193/−.185 个百分点，明确没有提高这个比例。不能称其为 entropy 的独立 explained variance，也不改分子为 Var(E)。Conditional R² 在这里也下降，不宜将其换上去解决方向问题。
2. 同时报告 **ΔAIC**，清楚定义为 added−previous，并与已有 LRT 并列。理由是编辑询问模型拟合改善幅度，而该模型的优化目标和 R² 并不相同；AIC 给出惩罚参数数目后的 likelihood 差异，R² 保留方差比例结果。AIC 与 LRT 共用 likelihood，不是额外独立证据，也不是“解释率提高 28 点”。BIC 可作讨论核对，不必给已经很宽的表再增加一行。
3. 若采纳 ΔAIC，预先统一用于 crowdedness 表的两种版本及两个相邻比较，不只挑选 entropy 有利的行；其他 E4 比较的统一呈现需结合已有安排讨论。现有 RDS/CSV 足够，制表无需重新拟合。
4. 表内 R²/ΔR² 建议统一四位小数，使 raw Base→Crowdedness −.0002 可见。不悄悄把负 ΔR² 改成零、正值或另一个 R²。正文只需短句解释特殊结果，不应塞入完整方差/似然分解。
5. Type frequency 的历史实现/文字定义差异仍待作者决定。当前 CSV 是词条字符位置计数而非严格 distinct-word 去重计数。上述结论针对当前已保存模型；这不是负 ΔR² 的已证实原因，不能为解决指标疑问静默更换变量或重跑上游。

## 可讨论的短文本（尚未实施）

正文可在 Wang Full TOP rate 的 entropy 比较之后补：

> For Wang Full TOP rate, adding entropy improved likelihood-based fit (AIC reductions of 28.25 and 29.13 for raw and frequency-weighted crowdedness, respectively), although marginal R² decreased slightly (ΔR²m = −.0019 in both analyses). This decrease reflects re-estimation of the existing coefficients and variance components: fixed-effect prediction variance decreased proportionally more than the total latent-scale variance. Thus, entropy contributed information beyond the lexical and crowdedness predictors in the likelihood comparison, without increasing the fixed-effect variance proportion measured by marginal R².

表注若加入 ΔAIC，可补：

> Differences are calculated as the added model minus the preceding model; negative ΔAIC indicates better likelihood-based fit after accounting for model complexity. ΔR²m is the net change in the marginal variance proportion and can be negative when coefficients and variance components are re-estimated.

E4 crowdedness 段建议保留现有总述，仅加入能自含解释的短段。以下 **will report** 是拟实施状态；实际修改后才能改成 **now report**：

> Thank you for asking us to quantify how much model fit improves. For the crowdedness analyses, we will report each model’s marginal R² and the signed change at each step, alongside ΔAIC and the likelihood-ratio tests. In Wang Full TOP rate, adding entropy reduced AIC by 28.25 and 29.13 for raw and frequency-weighted crowdedness, respectively, whereas marginal R² changed from .3890 to .3870 and from .3883 to .3865. We verified these values from the saved models using identical trials and model specifications. The small negative ΔR² values arise because re-estimation reduces fixed-effect prediction variance proportionally more than total latent-scale variance. They therefore qualify the size and nature of the gain: entropy improves likelihood-based fit beyond the lexical and crowdedness predictors, but does not increase the variance proportion measured by marginal R² in these comparisons. We will clarify this distinction in the Crowdedness Analysis section and table notes (Tables XX–XX, Page XX, Lines XX–XX).

不称所有 crowdedness 数据集的 entropy 比较均显著；不将本例归咎于 N 大，也不声称拟合改善证明特定认知机制。当前正文、表注、正式 response 和最终位置仍须作者讨论与核对。

## 可复现记录

- 脚本：[07_audit_top_fit_metrics.R](07_audit_top_fit_metrics.R)。以 `Rscript --vanilla` 运行；读取已安装 project library，不激活 renv、不安装包。对 lme4 拟合入口设置阻断，以免提取函数意外触发拟合。
- [独立核查输出](output/top_fit_metrics_audit/)：model_metrics、comparisons、fixed_variance_blocks、coefficient_changes、sample_checks、entropy_effects、input_manifest_check、source_hashes，以及 model_settings/verification。
- 六模型及原 CSV、日志、源输入和 tex 在提取前后 MD5 一致。只新增 audit 文件与本文，原分析、原表及稿件未修改。

## 跨模型对照：为什么这个例外不能仅用一般公式解释

用户追问后，新增 [08_compare_entropy_fit_changes.R](08_compare_entropy_fit_changes.R)，已读取主分析和 crowdedness 的保存对象核查 18 组 entropy 增量比较（3 数据集 × 2 outcomes × main/raw/freq），未拟合。所有 R² 与原 CSV 一致，跨分析同一数据集/outcome 的有序共同变量值一致。独立输出见 `output/entropy_context_audit/`。

### 重要修正：Wang Full TOP 主分析的固定预测方差也下降

| 比较 | 固定预测方差变化 | 随机方差变化 | Δmarginal R² |
|---|---:|---:|---:|
| Huang TOP，主分析 | +.039497 | −.035970 | +.007042 |
| Huang TOP，raw crowdedness | +.040932 | −.037087 | +.007302 |
| Wang Small TOP，主分析 | +.015592 | −.014454 | +.003187 |
| Wang Small TOP，raw crowdedness | +.012186 | −.009801 | +.002469 |
| Wang Full TOP，主分析 | **−.018206** | **−.122970** | **+.003739** |
| Wang Full TOP，raw crowdedness | **−.070698** | **−.067080** | **−.001929** |
| Wang Full TOP，weighted crowdedness | **−.071056** | **−.069706** | **−.001852** |

三个 latency 的 main/raw/freq 比较均为固定预测方差增加、ΔR² 正。Huang/Wang Small TOP 的 weighted 同样固定预测方差增加、ΔR² 正。

因此，Wang Full TOP 与其余组不同的固定方差抵消，在主分析中已经存在，并非 crowdedness 阶段才突然出现。主分析 F=3.220813→3.202607（−.565%），总方差下降1.584%，R² .361321→.365060。控制 type frequency/crowdedness 后，F 的降幅扩大到约2.02%，总方差降幅仍约1.53%，这才使 ΔR² 翻为负。更精确地，主分析的非固定方差下降2.160%，raw下降1.219%；二项分布特定方差在各模型恒定。

### 对照固定预测重估，而非只说“共线性”

| TOP 比较 | 原有项方差减少 | entropy 方差＋与原有项的2Cov | 最终固定方差净变化 |
|---|---:|---:|---:|
| Huang raw | .118428 | .159360 | +.040932 |
| Wang Small raw | .050543 | .062729 | +.012186 |
| Wang Full main | 1.464056 | 1.445850 | −.018206 |
| Wang Full raw | 1.289432 | 1.218734 | −.070698 |

前两组新增预测项及其协方差超过原有项重估带来的减少；Wang Full 则相反。由 main 到 raw，补回量减少.227117，原有项减少量仅减轻.174624，因此净固定方差下降额外扩大.052492。与此同时，entropy 所伴随的随机方差下降从.122970减小到.067080。两项变化共同解释符号翻转，而不是单独以“增加 predictor 通常会重估”作答。

Wang Full 的 entropy β 从主分析.596915降至raw .470296，其预测项方差.323676→.200923；这是相同样本/entropy上的斜率变化。该现象与额外控制项涵盖部分 entropy 相关信息相容，但不能单独归因为某一控制项。

为衡量数据中的重叠，使用设计矩阵 QR 投影（不拟合行为模型）计算 entropy 不在控制变量线性空间内的样本方差比例：Huang lexical-only .6290、加type .6033、加crowd .5406；Wang Small .6569/.6326/.5764；Wang Full .2958/.2799/.2439。Wang Full 的 entropy 与已有控制项重叠明显更强；且在 lexical-only 时就已如此。这是对本组特殊性的描述证据，不是行为 R²、独立效应大小或“重叠必然产生负ΔR²”的定理，不能替代模型比较。

### Type frequency 与 crowdedness 尚未单独识别

Wang Full 主分析 Base R²=.361321，加入 type frequency 的 crowdedness Base 已为.389194；再加raw crowdedness为.388968，weighted为.388308。故不能把主分析与crowdedness分析的差异统称为 crowdedness 的作用；两个 Base 不同，而且主要的 baseline R²差别在加入type frequency时已经出现。

要最小化地分开两者，只需新增一个当前缺失的 Wang Full TOP 模型：六个 lexical predictors + type frequency + entropy + 原 subject/item 随机截距，使用相同37,593 trials及原拟合设置（raw/freq样本相同，无需各拟合一次）。然后比较已有含type-frequency Base→该模型，并考察它与现存 crowdedness+entropy 模型的差异。这个模型可以定位符号是否在无crowdedness、仅控制type frequency时就翻转；不能保证单一变量解释所有参数重估。**仅提出方案，遵守用户“新增拟合先讨论”约束，尚未创建拟合任务或执行。**

### 第二步模型比较的科学目标

建议保持 **Base+crowdedness vs Base+crowdedness+entropy**（1 df），因为它直接检验 entropy 是否在crowdedness之外还有条件贡献。**Base vs Base+crowdedness+entropy**（4 df；这里Base已含type frequency）检验crowdedness三个项和entropy的整体增量，不能单独支持entropy超出crowdedness。后者可以补充，但不宜替代前者；如改用主分析六变量Base，还额外加入type frequency，问题与自由度又不同。

只读现有数值核对，改用crowdedness Base→最终模型也不能使ΔR²转正：raw −.002155429、χ²(4)=33.645582、p=8.8091e−07；weighted −.002738778、χ²(4)=33.567563、p=9.1395e−07。保持比较应基于研究问题，不能以差值符号选参照。尚未改表或稿件。

## 单个补充模型的结果：负 ΔR² 在控制 type frequency 后已经出现

用户明确同意后，执行 [09_fit_type_frequency_entropy.R](09_fit_type_frequency_entropy.R)。仅新拟合一次 Wang Full TOP 的 lexical + type frequency + entropy 模型，无 crowdedness；原来的七个参照模型仅读取。补充 RDS、fit_session、fit_diagnostics、model_metrics、coefficients、comparisons 与验证记录保存至 `output/type_entropy_check/`，没有覆盖原结果或稿件。

### 关键结果

| 加入 entropy 时已有的控制变量 | R² before | R² after | ΔR² |
|---|---:|---:|---:|
| 六 lexical predictors | .361321236 | .365060473 | +.003739236 |
| 六 lexical + type frequency（新检验） | .389194493 | .387349223 | **−.001845271** |
| 六 lexical + type frequency + raw crowdedness | .388968343 | .387039064 | −.001929279 |
| 六 lexical + type frequency + weighted crowdedness | .388307733 | .386455715 | −.001852018 |

**直接结论**：crowdedness 不是出现负 entropy ΔR² 的必要条件。在相同数据和模型设置下，只加入 type frequency 这层控制，就已经观察到从主分析正 ΔR² 到负 ΔR² 的转变。Raw/frequency-weighted crowdedness 的负值与该补充比较十分接近。可将此例外具体定位到当前 Wang Full TOP 中 type-frequency 控制与 entropy 增量的关系，而不能继续把它笼统归为 crowdedness 的作用。该结论不是 type frequency 的心理因果机制，也不能据此决定应删除它。

补充模型 entropy β=.452828864，SE=.079439888，z=5.700270642，Wald p=1.19617e−08。相对含type-frequency Base的 LRT χ²(1)=31.847641316、p=1.66752e−08；logLik −5783.441537823→−5767.517717165，AIC11586.883075646→11557.035434330（降低29.847641316），BIC11672.228807064→11650.915738890（降低21.313068174）。

### 方差与系数如何变化

- 固定预测方差3.507482091→3.439630867（Δ=−.067851224）；item方差1.250181627→1.182394497，subject方差.964625700→.968028460，随机方差合计2.214807328→2.150422957（Δ=−.064384371）；分布特定方差仍π²/3；总方差9.012157552→8.879921958。
- 原有项方差在重估后为2.257042820，entropy项方差.186274941，2Cov=.996313107，合计3.439630867。原有项减少1.250439271，补回1.182588047，净减少.067851224。
- Frequency β −.660229449→−.312608740；type frequency β −.763638131→−.639458393；entropy新β=.452828864。不能称两个控制变量失去作用或entropy没有额外信息。
- 同一数据中，type frequency相对六变量模型带来的R²变化：无entropy时+.027873257，有entropy时+.022288750，两者差.005584507，恰好解释entropy增量由+.003739236变为−.001845271的差额。这是非可加的模型层面R²变化，不将其命名为独立共享方差或因果中介量。
- 在新模型上再加raw/weighted crowdedness：ΔR²=−.000310159/−.000893508；χ²(3)=1.797940874/1.719921736，p=.615383/.632514，AIC增加4.202059/4.280078。这些是用于定位的补充比较，未替换正文既有的entropy条件贡献比较。

### 验证与边界

- 从canonical processed crowdedness trials重新构造中心化、标准化、joint complete-case筛选；37,593trials/203subjects/1,592items与原模型一致。随机截距、binomial-logit、nAGQ=1、bobyqa、maxfun=200000沿用原设置；保留当前type-frequency数据定义。
- 拟合于2026-09-26 22:03:34启动，耗时56.64秒；optimizer code0、Normal exit、无fit warning/message、非singular。与原模型一样optinfo$derivs=NULL，不声称完成Hessian复核。
- 初次提取中，跨主分析/补充模型的随机矩阵严格相等检查因trial行名差异而停止；拟合已提前保存。核对矩阵数值、subject/item分组和有序因变量后，改为忽略矩阵标签但保留数值结构检查，随后复用该RDS完成提取，**没有第二次拟合**。全部样本/设计/R²重构断言通过，原文件MD5未变。
- 这个结果直接支持“负值在控制type frequency后已出现”，并保留entropy显著条件贡献；不把它升级成此类GLMM普遍应有负ΔR²，也未验证所有其他数据集的type-frequency单独效应或心理机制。原正文/response草稿仍待讨论，未据此重写稿件或改表。

## 按四阶段展开 raw Wang Full TOP 的方差变化

用户要求先以六lexical Base→+type→+raw crowdedness→+entropy的顺序，将固定、随机、residual三部分列清，再讨论原因。本轮只读取既有结果与两个RDS，没有新拟合。

| 模型 | 固定 F | 随机 R | Residual D | 合计 F+R+D | Marginal R² |
|---|---:|---:|---:|---:|---:|
| 六lexical Base | 3.220813 | 2.403307 | 3.289868 | 8.913988 | .361321 |
| Base+type | 3.507482 | 2.214807 | 3.289868 | 9.012158 | .389194 |
| Base+type+crowdedness | 3.502552 | 2.212302 | 3.289868 | 9.004723 | .388968 |
| Base+type+crowdedness+entropy | 3.431854 | 2.145222 | 3.289868 | 8.866944 | .387039 |

| 相邻步骤 | ΔF | Δitem | Δsubject | ΔR合计 | ΔD | ΔR² |
|---|---:|---:|---:|---:|---:|---:|
| 加type | +.286669 | −.194128 | +.005628 | −.188500 | 0 | +.027873 |
| 加crowdedness | −.004930 | −.004124 | +.001620 | −.002505 | 0 | −.000226 |
| 加entropy | −.070698 | −.068898 | +.001818 | −.067080 | 0 | −.001929 |

这里residual是Nakagawa R²采用的Bernoulli-logit潜在尺度分布特定方差π²/3，不是从0/1残差计算并随模型估计的Gaussian σ²。F+R+D也不是固定的观测因变量总平方和。不能假定“随机/残差减少多少，就必须转入固定方差多少”。

### 最后一步的方向判定

Raw加entropy时F下降2.01848%，R本身下降3.03214%；后者的相对降幅其实更大。但R+D从5.502170593→5.435090560，仅下降1.21916%，因为D固定不变。因此F/(R+D)下降，R²随之下降。等价地，总方差下降1.53007%，小于F的降幅。若保持实际ΔF，要维持原R²，R需下降.111059984，而实际仅下降.067080032；这是代数阈值，不是假设性拟合结果。

固定/随机/residual的比例从38.8968%/24.5682%/36.5349%变为38.7039%/24.1935%/37.1026%。固定与随机占比均降低，固定的D占比上升，不表示估计的residual方差增加，也不直接表示观测预测误差增加。

### 固定预测方向的独立几何核查

从已有raw crowd/crowd_ent RDS提取两模型的固定线性预测η0、η1，只做协方差代数，不调用拟合函数。两预测相关r=.992688665；以η0方向分解中心化η1，有

`η1_centered = .982619002 × η0_centered + r`，且`Cov(η0,r)=0`。

- 原预测方向上的新方差为3.381854455，比原来的3.502552039少.120697584；
- 与原方向正交的预测变化方差为.049999417；
- 合计3.431853872，净变化−.070698167，与原R²分子完全一致。

这显示新模型既压缩原有固定预测方向上的差异，又加入新的变化模式；压缩量超过新增模式方差。它比“新增一个预测项必定增加预测值离散度”的想法更符合此处实际拟合。该正交分量不是entropy独立part R²，也不据此声称旧模型已被证明过度预测或新模型样本外校准改善。显著性检验的是允许entropy后likelihood是否改善，不是η方差是否增加；解释二者关系时应先指出此处F衡量预测值的离散程度，而不是直接计算与y的匹配误差。

全部证据仍支持type-frequency控制下出现此模式，尚未将其解释为特定心理机制；本轮未修改论文或正式回复。
