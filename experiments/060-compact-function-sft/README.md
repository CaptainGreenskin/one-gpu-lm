# 060 · 短函数实现与仓库修复混合训练

059 在原提示下仍有 10 道组合函数题用满 512 token。代码块开始时的 token 数中位数为 3，主要长度压力出现在代码正文。[059 函数对照](../059-verified-function-sft/results/2026-11-29-function-retention)

060 按固定的 448 token 监督目标上限验证来自上游的函数实现。61 个候选中保留 35 个，使用 490 项公开上游断言和独立错误输出对照。新增样本包含 Python 20 条、JavaScript 6 条和 C++ 9 条，最长监督目标为 435 token。

从同一固定 27B 底座初始化 LoRA。在 059 已冻结的 52 次更新中追加新样本，保留每条原始记录、标签和更新归属。合计 471 条训练记录，其中独立函数记录 59 条。选入代码的长度和这些样本的训练占比同时变化，后续观察覆盖的是整组训练变化。

[训练设计](design.json) · [训练登记](training-registration.json) · [训练曲线与硬件指标](results/2026-11-29-training) · [函数开发对照](results/2026-11-29-function-retention)

用原断言复判了 39 条输出被截断且代码围栏未闭合的回答，抽取围栏后的原文后仍无新增通过。[截断输出复判](results/2026-11-29-fence-diagnostic)

原提示和评测预算沿用既定流程。正式仓库对照的配对预算与通过门槛已登记，最终测试保持封存。[仓库开发对照设计](development-design.json) · [仓库开发登记](development-registration.json)
