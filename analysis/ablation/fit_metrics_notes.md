# Wang Full latency: likelihood and marginal R²

核查日期：2026-09-26。原分析 run：20260918T154902.660095。

## 核查范围与证据

读取 `01_fit_models.R`、现有 CSV 和 Wang Full latency 的 Base/Full/Meaning-only
三个 RDS。运行 `02_audit_fit_metrics.R`，只提取已拟合对象并重算指标，未训练网络、
未重新拟合、未修改原始统计输出。审计 CSV 在 `output/fit_metrics_audit/`。

三个模型的 35,214 个 trial、log_rt、共同协变量、subject/item 和行顺序一致；
203 名被试、1,591 个 item；均为 ML（REML=FALSE），原摘要记录收敛且非奇异。
全部六个原输入文件的当前 MD5 与 manifest 一致。模型对象独立重建的 AIC、BIC、
R²、ΔR² 及相对 Base 的 LRT 统计量与原 CSV 在 1e-7 容差内一致。
这确认本次指标提取与计算链路，没有检验所有建模假设、全局最优或样本外预测。
R 启动有 locale/字符串编码提示，但共享列逐列比较和数值重构均通过。

## 当前数值

| 指标 | Base | Full | Meaning-only |
|---|---:|---:|---:|
| likelihood 参数数 k | 10 | 11 | 11 |
| log likelihood | -37291.091375 | -37244.989586 | -37257.323220 |
| AIC | 74602.182750 | 74511.979172 | 74536.646440 |
| BIC | 74686.874740 | 74605.140361 | 74629.807630 |
| marginal R² | .135623849 | .142074013 | .142246055 |
| Δmarginal R² vs Base | — | .006450164 | .006622206 |
| entropy β | — | .149990213 | .071031039 |
| entropy SD（实际拟合 trial） | — | .917256085 | 1.809840074 |
| β × entropy SD | — | .137579436 | .128554820 |

Full 的 AIC/BIC 都比 Meaning-only 低 24.667268；ΔR² 低 .000172043，
即约 .0172 个百分点。二者 R² 很接近是数值描述，不是统计等效检验。

## AIC/BIC 的比较对象

原脚本直接调用 `AIC(model)`、`BIC(model)`；重建公式为
`AIC = -2 logLik + 2k`、`BIC = -2 logLik + log(n) k`。
这里计算的是人类行为混合模型的参数数，不是生成 entropy 的神经网络参数数。
Full 与 Meaning-only 都有截距、六个 lexical 系数、一个 entropy 系数，
加两个随机截距方差及一个残差方差，共 11 个参数。
两者 k 和 n 一样，因此 AIC/BIC 差异完全来自 likelihood，不能归因于惩罚不同。
两者替换了 entropy predictor，彼此并非增加一列 predictor 的嵌套关系；
已有 LRT 均比较各 entropy 模型与 Base，不是直接检验 Full vs Meaning-only。

## marginal R² 的数值来源

`performance::r2_nakagawa()` 给出的是 Nakagawa marginal R²，不是 adjusted
OLS R²，也不是 entropy 的独立 partial R²。本例只有两个随机截距：

`R²_m = Var(Xβ) / [Var(Xβ) + Var(item intercept) + Var(subject intercept) + residual variance]`。

| 组成 | Base | Full | Meaning-only |
|---|---:|---:|---:|
| Var(Xβ) | .100788933 | .105364917 | .105771426 |
| item 方差 | .086183240 | .080099557 | .081684318 |
| subject 方差 | .113811257 | .113791774 | .113757874 |
| residual 方差 | .442367081 | .442363663 | .442367113 |
| 分母总量 | .743150510 | .741619912 | .743580732 |

因此 R² 的微小反向排序可以直接由数值重建。分子衡量全部固定预测值的离散程度，
不是 likelihood。分母也在每次拟合中改变，并非共同的固定观测总方差。
ML 的目标涉及固定均值和观测的协方差结构，不要求最大化上述方差比例。
Full item 方差更小；这与其更好捕捉 item 差异的解释一致，但不能仅凭一个
方差分量就证明完整的 likelihood 排序。

审计额外核验本例 Gaussian ML 的分解：
`-2 logLik = ldL2 + n[1 + log(2π residual_variance)]`。
Full/Meaning-only 的 ldL2 为 3278.323326/3302.715969；尺度项为
71211.655846/71211.930472。Full − Meaning-only 两项差分别约 -24.392643
和 -.274626，总计 -24.667268。这里展示的是优化后 likelihood 的代数分解，
不把它解释成参数变化的独立因果贡献。

## 为什么更大的 entropy β 不保证更高的 R²

entropy 仅中心化，没有除以标准差。Full 的分布更窄，不能把 .15/.07 当作
跨表征可比的预测优势比。换算为各自一个 SD 后分别为 .13758/.12855，
仍是 Full 略大，但远非两倍；这些是 predictor-standardized slopes，
不是独立解释方差，也没有检验两个系数之差。

记 L 为该模型内 lexical 部分预测，E 为 β_entropy × entropy，则：

`Var(Xβ) = Var(L) + Var(E) + 2 Cov(L,E)`。

| 分子分解 | Full | Meaning-only |
|---|---:|---:|
| Var(L) | .046502339 | .047962515 |
| Var(E) | .018928101 | .016526342 |
| 2 Cov(L,E) | .039934477 | .041282570 |
| 合计 | .105364917 | .105771426 |

Full 的 entropy 分量确实更大，但 lexical 部分和协方差项更小，最终合计略小。
两个模型各自重估 lexical 系数，不能在解释 R² 时假设 lexical 部分保持不变。
这些方差分量也不等同于各变量的独立贡献。

## Meaning-only 是否超出 lexical baseline

已有 `model_comparisons.csv` 的六个 Meaning-only vs Base LRT 均显著，
`coefficients.csv` 的六个 entropy 系数均为正：

| Dataset / outcome | χ²(1) | p | ΔR²_m |
|---|---:|---:|---:|
| Huang TOP | 14.569302 | .000135098 | .016615934 |
| Huang latency | 14.996585 | .000107706 | .007750487 |
| Wang Small TOP | 6.896436 | .008636775 | .005052150 |
| Wang Small latency | 14.485578 | .000141237 | .008618468 |
| Wang Full TOP | 65.331761 | 6.3293e-16 | .026696051 |
| Wang Full latency | 67.536310 | 2.0684e-16 | .006622206 |

这是已有结果的核查，不是新增拟合。Full 的 Wang Full latency LRT 为
χ²(1)=92.203578，p=7.8203e-22；两项 p 都检验相对 Base 的改善，不能把
p 的大小比较当作两模型的直接差异检验。同样，Sound-only 相对 Base 显著
不自动证明在 Meaning-only 之外添加 sound 有独立增益。

## 当前可用解释与待办

可以准确说明：Wang Full latency 中 Full 的 AIC/BIC 更低，而两个模型
相对 lexical baseline 的 marginal R² 增量数值接近、Meaning-only 略大。
指标针对不同数量，不是 R² 计算发生异常；不需要为了消除排序差异而换指标。
Meaning-only 六组均超出 baseline，核心的超出 lexical predictors 的预测关联保留。
不可泛化为 Full 在 Wang Full 的所有因变量或所有六组结果均占优：
Wang Full TOP 及其余四组的 AIC 都更支持 Meaning-only。

待与用户讨论最终正文/response 解释及 Full 理论定位；本次未改稿件或正式回复，
未检验样本外预测，也未处理 crowdedness 中负 ΔR² 的具体成因。

## 当前暂定状态

用户已接受本问题先按上述数值核查及解释暂定。补充的工作解释是：Full 与
lexical predictors 共同形成的预测可能更好捕捉字符间系统性 latency 差异，
其更低的未解释 item 方差和更高的 likelihood 与此一致。该解释不将单个方差
分量当作独立因果证据，也不直接证明字符规模/多样性的调节机制。用户保留原有
正文与 E4 response 的论证方向；正式文本及最终页码行号仍待核验。

## 方法来源

- [R AIC/BIC documentation](https://www.stat.ethz.ch/R-manual/R-devel/library/stats/html/AIC.html)
- [performance: Nakagawa R²](https://easystats.github.io/performance/reference/r2_nakagawa.html)
- [insight: variance components](https://easystats.github.io/insight/reference/get_variance.html)
- [Bates et al.: Fitting Linear Mixed-Effects Models Using lme4](https://lme4.github.io/lme4/articles/lmer.pdf)
