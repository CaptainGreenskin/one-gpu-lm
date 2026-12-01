# 065 · 独立最终验收

最终质量门槛**未通过**。

| 最终测试 | 配对数 | 底座通过 | LoRA 通过 | 新增成功 | 退步 |
|---|---:|---:|---:|---:|---:|
| 新留出 | 24 | 2 | 6 | 4 | 0 |
| 历史回归 | 48 | 11 | 19 | 8 | 0 |

函数回归 9 道，底座通过 4 道，LoRA 通过 4 道。

北京时间 2026-12-01 09:46:43 至 2026-12-01 14:30:38。单卡评测用时 4.73 小时。独立复判核对 1,547 条生成回执。

![按调用数累计的成功提交](submissions-by-call.svg)

曲线合计新留出与历史回归任务，仅统计预算内通过保护测试并提交的修复。

未通过的检查为 `legacy`。

[聚合结果](summary.json) · [已审核的开发对照](https://github.com/CaptainGreenskin/one-gpu-lm/tree/df8f47d3ac2766910d24b86cbf1db83f09fc53d1/experiments/065-observed-function-dpo/results/2026-12-01-development) · [登记的发布规则](../../../022-action-repair/protocol.json)

本次执行的协议和题集校验值与预先登记的记录一致。[最终验收登记](../../final-registration.json)
