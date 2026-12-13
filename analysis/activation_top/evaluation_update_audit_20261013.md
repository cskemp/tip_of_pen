# 新 evaluation CSV 的完整性与旧版一致性

2026-10-13，本地核验完成。新文件位于 `models/twolayers_10-random-seeds/checkpoint/`，旧版参照保留在 `twolayers_3-random-seeds/checkpoint/` 与 `twolayers_7-random-seeds/checkpoint/`。没有运行网络或改写这些输入CSV。

## 结论

**150 个完整模型 CSV 全部通过。去掉新增 Target Logit 后，原有15列的全部字段文本及行顺序与旧版完全一致。** 每文件25个epochs，每epoch106,844行，总计400,665,000行。数据比较覆盖全部记录，不是抽样或仅比较平均值。

新增 Target Logit 位于 Target Rank 旁，尊重用户调整后的列顺序。其余15列的相对顺序保留；分析按列名读取。

## 已检查内容

- 完整15 hidden dimensions × 10 seeds的配置，无缺失或额外完整模型配置。
- 每文件16列，仅比旧版新增Target Logit；epochs1–25与逐epoch行数完整。
- 删除目标列并规范换行后，对全部原字段生成有序SHA256；新旧逐文件一致。因此原有Frequency、Entropy、预测字、rank、top1/top2 logit/probability/gap等均保持原值与顺序。
- 新目标值全部为有限数，排名范围合法；目标rank1时Target Logit等于Top1 Logit，rank2时等于Top2 Logit。
- rank>=3时目标值不高于第二大logit；目标值不高于最大logit，top1/top2顺序正确。允许保存至四位小数造成的接近／并列。
- 全量使用内置.NET的编译流式检查；在16个重叠文件上与Python独立流式检查的原字段指纹一致。
- 同目录20个meaning/sound消融CSV与原`ablation_10-random-seeds/checkpoint/`逐字节一致，仍为15列。这些是未改动的消融文件，不应误认为已增加Target Logit。

## 验证范围的边界

原15列的一致性已完整验证。目标排名前二时，新增数值有旧CSV中的直接参照。排名第三及以后的数值通过有限值／排序一致性检查，且评估源码直接读取`logits[0,target_id]`；本地没有pth，未独立重新推理验证其精确值。当前未发现新增列的错误，可继续开展目标支持分析。

已见极少数原记录出现Target Rank=1但Top1 Char不是目标，且目标与最高logit保存值相同。这可由并列／极接近输出时argsort和softmax topk的数值选择造成；已核旧新相关字段一致，非新增列引入的差异。后续最强非目标指标用候选身份判断，避免把排序位置当作唯一候选。

## 可复查证据

`output/evaluation_audit_20261013/` 保存：

- `summary.json`：150/150通过、完整行数及检查范围。
- `per_file_audit.csv`、`per_file_details.json`：逐文件新旧指纹、行数、目标检查与通过状态。
- `native/*.json`：每文件原始核验记录。
- `co_located_ablation_audit.csv`：20个消融文件的完整字节比较。

实现为 `audit_large_csv.ps1`；CSV-aware Python检查为`03_audit_evaluation_update.py`。均不重训、不做行为拟合。

## 后续分析

用户已选择实验指定Character–Word与跨全部CLD语境字符均值两种口径都画，并明确区分。脚本`04_target_non_target_top.py`在完整audit通过后，分别绘制Target Logit、Max Non-target Logit和Target−Max Non-target三个指标对TOP rate的关系。新关联结果单独记录。
