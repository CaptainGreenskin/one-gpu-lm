# 058 · 独立最终验收

最终质量门槛**未通过**。

| 最终测试 | 配对数 | 底座通过 | LoRA 通过 | 新增成功 | 退步 |
|---|---:|---:|---:|---:|---:|
| 新留出 | 24 | 7 | 10 | 4 | 1 |
| 历史回归 | 48 | 7 | 15 | 8 | 0 |

函数回归 9 道，底座通过 7 道，LoRA 通过 7 道。

北京时间 2026-11-28 17:58:22 至 2026-11-28 23:35:40。单卡评测用时 5.62 小时。独立复判核对 1,539 条生成回执。

![按调用数累计的成功提交](submissions-by-call.svg)

曲线合计新留出与历史回归任务，仅统计预算内通过保护测试并提交的修复。

首个模型请求前的启动故障已恢复。耗时包含故障和恢复过程，沿用原测试清单与截止时间。

未通过的检查为 `fresh_regressions`、`legacy`。

[聚合结果](summary.json) · [已审核的开发对照](https://github.com/CaptainGreenskin/one-gpu-lm/tree/27719798cb0bb4a1016084e44f28a213a6d0f82b/experiments/058-read-history-replay/results/2026-11-28-development) · [登记的发布规则](../../../022-action-repair/protocol.json)
