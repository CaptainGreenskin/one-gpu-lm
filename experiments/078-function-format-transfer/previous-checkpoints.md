# 七个候选在同一组 36 道函数开发题上的表现

两组开发题沿用相同的 27 道和 9 道题，每题一次调用，最多输出 512 个 token。脚本核对七份报告的底座和 065 对照，逐题通过标记、语言和输出 token 数完全一致。

| 模型 | 原有 27 题 | 另留 9 题 | 合计 /36 | 相对 065 新增通过 | 相对 065 退步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 14 | 7 | 21 | 4 | 4 |
| 065 | 16 | 5 | 21 | 0 | 0 |
| [067](../067-on-policy-function-corrections/results/2026-12-01-function-development/matched-functions.csv) | 15 | 6 | 21 | 7 | 7 |
| [069](../069-grounded-function-distillation/results/2026-12-01-function-development/matched-functions.csv) | 13 | 4 | 17 | 2 | 6 |
| [070](../070-function-epoch-sweep/results/2026-12-02-function-development/development.csv) | 14 | 4 | 18 | 3 | 6 |
| [071](../071-correction-span-supervision/results/2026-12-02-function-development/development.csv) | 14 | 5 | 19 | 0 | 2 |
| [072](../072-native-api-curriculum/results/2026-12-02-function-development/development.csv) | 15 | 3 | 18 | 2 | 5 |
| [074](../074-native-feedback-repairs/results/2026-12-02-function-development/development.csv) | 15 | 4 | 19 | 3 | 5 |
| [076](../076-verified-distillation-replay/results/2026-12-02-function-development/development.csv) | 13 | 5 | 18 | 1 | 4 |

36 道题中，有 11 道所有模型都做对，有 8 道所有模型都失败。七个候选合计还有 3 道题曾做对，而底座和 065 都做错。这些计数描述不同模型在哪些题上成功，实际部署的一次请求只使用一个模型。

这 36 道题被多次用于开发。评估能否迁移到新题，还需要独立数据。078 在这 36 道之外另设了 12 道开发题。

运行 `python3 experiments/078-function-format-transfer/compare_checkpoints.py --json` 可从各轮公开的逐题 CSV 重新计算。
