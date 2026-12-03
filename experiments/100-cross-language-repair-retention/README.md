# 100 · 多语言纠错与旧能力保持

098 在额外九道函数开发题中通过六道。099 为三个真实失败的 Python 答案找到了能通过两组输入的修改。我们希望知道，模型学习这些修改后，能否从原始题面独立答对，同时保住 JavaScript 和 C++ 中已经掌握的行为。

先让 098 在 093 收集的二十个原始题面上各答一次。每份程序都分别在两次独立的原生运行中接受原有用例和追加用例。训练只取事先划为可训练的来源。三道预留题只计诊断，保留它们原来的用途。

[采集、入选规则和验收门槛](collection.json) · [从原错误程序得到的三个 Python 修正](../099-sequence-contract-calibration/results/2026-12-03-paired-calibration/edited-witnesses.md) · [098 开发结果](../098-native-contract-supervision/results/2026-12-03-function-development/)

[二十份原始答卷的成绩与入选情况](parent-collection.csv) · [锁定的训练配方](design.json)

[实际训练损失与恢复证据](results/2026-12-03-training/)。

从工作站外的备份恢复适配器后，逐个校验了 145 份许可及署名文件。17 个仓库涉及训练记录，另有两个库用于独立计算测试的期望输出。[权重恢复与来源说明核验](notice-readiness.json)

[逐题开发对照和曲线](results/2026-12-03-function-development/)。

本轮的负结果已收录至编码模型技术预览。页面同时给出 065 在仓库修复上与底座的独立对照，两种评测分别计算。[ModelScope 技术预览](https://www.modelscope.ai/models/CaptainGreenskin/one-gpu-lm-27b-coding-preview)
