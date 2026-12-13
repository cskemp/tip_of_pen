# Target support and relative advantage: results and interpretation

Reviewed 2026-10-15. Source: the user-run analysis `20261015T173936.080496`, its
coefficient/comparison/summary CSVs, historical-Base audit, diagnostics log and
generated LaTeX table. No models were rerun for this interpretation.

## Statistical findings

All 18 saved model summaries report convergence, no singularity, available R² and
no fitting/R² warnings. The diagnostic log has no reported fitting, R² or LRT
warnings/errors. All six newly fitted Base models match the historical Base in
ordered sample, design matrix, specification, coefficients and likelihood, with
zero saved coefficient/likelihood differences. This supports comparison with the
previous analysis; it is not an exhaustive independent optimizer/Hessian audit.

The p values below are 1-df LRT p values for adding each predictor to Base, not
the coefficient-level Wald p values. Coefficients are on log-odds (TOP) or log-RT
(latency) scales, per one raw-logit unit; mean centering does not change the unit.

| Dataset | Outcome | Target β | Target LRT p | Gap β | Gap LRT p |
|---|---|---:|---:|---:|---:|
| Huang | TOP | 0.05530 | .0681 | 0.00134 | .9851 |
| Huang | Latency | 0.00886 | .1954 | −0.02169 | .1822 |
| Wang Small | TOP | 0.00845 | .7388 | −0.05900 | .3198 |
| Wang Small | Latency | 0.01672 | .0535 | −0.04422 | .0307 |
| Wang Full | TOP | 0.05007 | .00260 | −0.23420 | 2.41e−10 |
| Wang Full | Latency | 0.00406 | .1112 | −0.03195 | 1.67e−10 |

Wang Full TOP: target χ²(1)=9.070, Δ marginal R²=.013414; gap χ²(1)=40.102,
Δ marginal R²=.045042. Base R²=.361321; target=.374736; gap=.406363.
Wang Full latency: target χ²(1)=2.537, ΔR²=.000583; gap χ²(1)=40.819,
ΔR²=.005133. Base R²=.135624; target=.136206; gap=.140757.
Wang Small latency gap: χ²(1)=4.671, ΔR²=.002543. This is weaker local evidence
at the nominal .05 level, not an independent replication of Wang Full.
Huang TOP gap ΔR²=−.00000513 is essentially zero, despite displayed −0.000.

## 与 Charles 讨论方向的对应

**判断：有足够证据推进正文新增小节，但应以 Wang Full 为主要证据，不写成跨全部材料一致的机制结论。**

1. **简单 TD 操作化**：会议中的预期是更弱目标支持对应更高困难。Wang Full
   TOP的target系数显著为正，与该简单负向预期相反；这一点在协变量控制后仍成立。
   其他五组target系数也为正，但都未达到.05，不能写成每组都有反向证据，或把未显著
   当作TD无效的证明。尤其Full latency不能据此作强反TD结论。
2. **Blocking-compatible模式**：Full两个结局的gap系数显著为负，目标相对最强
   非目标的优势越小，人的TOP概率越高、成功书写latency越长。Small latency方向相同
   且名义显著；Huang没有可靠条件效应，Huang TOP点估计接近零且略正。
3. **证据强弱不对称**：可以说现有模型指标捕捉的困难与相对目标劣势相容，且Full
   TOP不符合低目标支持的简单解释；不能据此排除人类TD或证明竞争者因果阻塞。
   原始logit并非已校准的心理激活测量；用raw值的决定不取消这一解释边界。
4. **分析实际回答的问题**：此次因变量是人类TOP/logRT。分析直接建立模型指标与
   人类困难的条件关联，不是模型entropy的正式来源分解，也不是对模型错误的因果干预。
   在引言用不同高不确定性状态引出问题可以，但Results不能声称已经分解entropy机制。
5. **两项分开入模的边界**：gap在Full中带来更大的likelihood改善，但显著性大小
   不等于两效应之差已获检验，也没有检验gap是否在控制target后仍有独立增量。
   不以原始β的绝对大小比较指标强弱，因为两指标的变异范围不同。

## 正文推进建议及未定事项

建议保留entropy预测作为主线，把新分析定位为对模型输出的进一步诊断，并完整报告
三个数据集两个结局。核心叙述是：在覆盖更广的Full材料中，控制既有词汇变量后，
相对目标优势与TOP/latency仍相关，且TOP困难并不伴随更低的原始目标logit。

200字材料的限制/较小变异范围是可讨论的解释，但当前结果没有识别不显著的原因；
不将其直接归因于统计效能或材料选择。Small与Full有重叠，两个结局也不是独立研究。
Full用于原有模型配置选择的版本边界仍保留，不称独立样本外机制验证。

仅比较ΔR²也不应替代likelihood比较。已有同样本entropy分析在Full TOP/latency的
LRT χ²分别为54.763/92.204（均大于gap的40.102/40.819），而Full TOP的entropy
ΔR²=.003739小于gap的.045042。因此不能凭gap的ΔR²更大，就声称gap已胜过entropy
或应取代entropy作为论文主指标。尚未做entropy与gap共同入模的比较，也不据此自动
追加分析。

LaTeX表两位小数使Full latency target β=.00406/SE=.00255显示为0.00/0.00，
使Huang TOP gap β=.00134显示为0.00。解读应依赖未舍入CSV；是否对新增指标行
增加显示精度可后续决定，本轮没有更改表格格式。未修改正文或正式response。
