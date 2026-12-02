# 最近的候选在哪些开发题上取得了进展？

每套权重都对同样的 48 道开发题各作答一次。输入上限为 8,192 个 token，输出上限为 512 个 token。程序须通过全部用例，且两次执行的结果一致。各行使用相同的输入清单、测试用例和部署提示，底座成绩只列一次。

| 权重与逐题结果 | 原有 27 题 | 另留 9 题 | 迁移 12 题 | 通过函数开发门槛 |
|---|---:|---:|---:|---|
| [底座](paired-scores.csv) | 16 | 6 | 7 | 否 |
| [085](../../../085-verified-edit-supervision/results/2026-12-02-function-development/paired-scores.csv) | 16 | 7 | 5 | 否 |
| [086](../../../086-verified-edit-dose/results/2026-12-02-function-development/paired-scores.csv) | 19 | 4 | 7 | 否 |
| [088](../../../088-interface-demonstration-replay/results/2026-12-02-function-development/paired-scores.csv) | 18 | 5 | 5 | 否 |
| [091](../../../091-original-prompt-distillation/results/2026-12-03-function-development/paired-scores.csv) | 19 | 5 | 7 | 否 |
| [092](../../../092-sibling-adapter-midpoint/results/2026-12-03-function-development/paired-scores.csv) | 18 | 6 | 6 | 否 |
| [094](paired-scores.csv) | 16 | 5 | 7 | 否 |

函数开发门槛要求同一套权重在原有题至少通过 17 道，在另留题至少通过 7 道。迁移题单列。

| 题组 | 每个候选都通过 | 部分候选通过 | 所有候选都失败 | 094 首次解出 | 094 失去此前各版都通过的题 |
|---|---:|---:|---:|---:|---:|
| 原有 27 题 | 14 | 7 | 6 | 1 | 1 |
| 另留 9 题 | 3 | 5 | 1 | 0 | 0 |
| 迁移 12 题 | 5 | 3 | 4 | 1 | 0 |

最后两列将 094 与此前 5 个候选逐题比较。另留的 9 道题已被反复用于开发决策，一道题就占该组的 11.1 个百分点。判断发布资格还需要仓库开发对照和独立最终验收。

[用公开 CSV 重新生成本表](../../checkpoint_history.py)
