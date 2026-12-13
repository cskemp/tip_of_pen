# Lexical covariates: correlation, collinearity, and source audit

## Run and outputs

From the repository root:

```powershell
Rscript --vanilla analysis/lexical_covariates/audit_covariates.R
```

Requires installed `lme4`, `lmerTest`, and their dependencies. Uses the project R
library if present; installs nothing. Configuration is at the top of the script.
The script reads canonical `data/processed/*_trials_with_entropy.csv` and the
12 existing models in `analysis/mixed_effects_entropy/output/`. It never refits
models. Re-running replaces only this audit's outputs.

- [Numerical report](output/report.md): three seven-variable Pearson matrices,
  frequency–AoA Pearson/Spearman correlations, AoA counts, and all model VIFs.
- `*_all_*_correlation.csv`: each character has equal weight, with listwise
  complete cases across all seven predictors. Wang Full has 1,592 complete items
  out of 1,600; do not label its seven-variable matrix N=1,600.
- `*_top_*` and `*_rt_*` correlation matrices: characters retained in each
  outcome model, still with equal character weights.
- `vif.csv`: fitted-model VIF, trial-design VIF, and item-design VIF. They answer
  different questions and must not be interchanged without identifying the method.
- `*_items.csv`, `*_aoa_distribution.csv`, `aoa_summary.csv`: item values and
  AoA distributions, including the items assigned 12.5.
- `sample_checks.csv`, `overlap_checks.csv`, `input_manifest.csv`,
  `verification.txt`: sample verification, overlap, source hashes, and versions.

## Statistical interpretation

All seven predictors are one-df numeric terms (radical order is binary).
Fitted-model VIF uses the inverse of the fixed-slope coefficient correlation
matrix, excluding the intercept, following the mixed-model convention in
[`car::vif`](https://cran.r-universe.dev/car/car.pdf). The script independently
checks the one-df determinant identity. These are VIFs, not square-root VIFs.
Pearson correlation for binary radical order and a continuous variable is the
point-biserial correlation. Centering and the specified positive linear recoding
do not change correlations/design VIFs.

The 2026-10-02 run verified the ordered response, predictor values, subjects,
and items of all 12 saved models against canonical data. Base and entropy models
use identical samples within each dataset/outcome. Input hashes were unchanged.
R printed startup locale and Matrix build-version warnings; the UTF-8 character
locale was explicitly set and all data/model assertions passed.

Frequency–AoA Pearson correlations are −.182 for Huang/Wang Small and −.533
for Wang Full (seven-predictor complete cases). The shared 200 characters have
identical values for all seven predictors; these are not independent material
replications. Maximum fitted-model VIFs range from 1.283 to 3.600. AoA's own
VIFs range from 1.052 to 1.430. These diagnostics do not indicate severe
collinearity, but do not prove that variables are conceptually independent or
that model coefficients identify causal effects.

Frequency represents corpus occurrence, whereas curriculum-based AoA represents
the timing of formal introduction. Including both estimates conditional
associations and tests entropy beyond both existing controls. Their correlation
alone is not a reason to discard either. Note the stronger frequency–entropy
overlap in Wang Full (r=−.832); avoid saying all predictor correlations are low.

## AoA coding and stroke provenance (核查结论，2026-10-02)

原始论文来源：

- [Wang et al., Chinese character handwriting: A large-scale behavioral study and a database](https://www.researchgate.net/publication/331338869_Chinese_character_handwriting_A_large-scale_behavioral_study_and_a_database)：Methods → Lexical variables → AoA / Number of strokes and number of radicals。
- [Huang et al. (2021), On the tip of the pen](https://www.researchgate.net/publication/350099708_On_the_tip_of_the_pen_Effects_of_character-level_lexical_variables_and_handwriter-level_individual_differences_on_orthographic_retrieval_difficulties_in_Chinese_handwriting)：Materials、Table 1。已读取作者上传全文。

**AoA**：Wang 根据小学教材字表赋值，不是成人回忆评分。未在所查小学字表中找到的122字统一赋12.5，代表假定小学后习得，不代表测得的个人习得年龄。Huang/Wang Small均59/200（29.5%）；Wang Full为122/1600（7.625%）。正式模型的项目分母另见数值报告。

定义中应明确教材代理指标及12.5编码。它保留较早教学阶段的差异，却不能区分统一编码字的真实学习年龄；低VIF不能消除这一测量限制。是否补充替代编码敏感性分析尚未决定，本次没有拟合新模型。

**笔画**：Wang 将笔画数来源列为《印刷通用汉字字形表》和《现代汉语通用字表》；Huang Table 1列《新华字典》第11版。两文确实不同。Huang同时明确沿用Wang的14个lexical变量。

本地数据路径：Huang预处理从`huanglxwc_tip_of_pen.xlsx`的Data表读取`nStroke`；Wang从`Database.xlsx`读取同名字段。处理脚本仅重命名，没有重新计数。重叠200字的笔画数及其他协变量逐字一致。

**建议正文以Wang数据库为直接来源，并按Wang报告说明两份字表**；理由是数据传承及具体定义，而非单纯“写得更完整”。不要声称本研究重新查阅字表计数，也不要把Huang的出处改写成两份字表。现有一致性证据不能独立证明历史编制时实际查阅了哪本书；必要时由原作者确认该书目差异。

## 其余意见的后续边界

已确认Huang把context familiarity与regularity定义为主观评分；phonetic radical order定义为声旁是否先写，并非单纯右/下位置。Wang将无声旁字也归入非sound-first，因此该二元变量不能直接给出声旁右/下位置的比例。位置、规范笔顺与笔画计数的背景解释仍需单独组织，并避免把“右/下”说成通常先写。

本次是回复准备材料，未修改Overleaf、未完成正式response，最终页码行号待核对。
