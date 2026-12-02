# 两份同源 LoRA 取中点后，能否保住各自会做的题

085 和 088 从同一份 065 权重出发，各训练 30 步，120 次样本暴露中有 108 次完全相同。在原有 27 道开发题上，088 多做对两道；在另留 9 道题上，085 多做对两道。两组得失出现在不同的题上。092 检验把两份参数合成一份后，一次普通贪心生成能否同时保住这些能力。[085 与 088 的配对记录](../088-interface-demonstration-replay/results/2026-12-02-function-development/replay-comparison.md)

两个 LoRA 的缩放系数相同。对每个目标层，我们先对两份有效更新矩阵 `B @ A` 等权取平均，再用奇异值分解保留前八个方向。计算只用两份低秩因子，生成单个秩为 8 的标准 PEFT 适配器，整个过程在 CPU 上完成。公开的核对程序会从写回的 float32 参数和两份原始因子，独立重算每个目标层的误差。

实验固定一种配比。每道题只调用一份权重一次，每个答案在相同用例上执行两遍。对照使用底座、085 和 088 在相同输入上的归档答卷。门槛沿用原有 27 题至少通过 17 道、另留 9 题至少通过 7 道，另报 12 道迁移题。这些开发题的历史表现参与了两份权重的选择。独立最终验收另用新题。

拿到两份已登记的适配器后，在仓库根目录运行以下命令可复算中点。输出目录包含适配器、逐层误差与 SHA-256。不同数值库对奇异向量的选择可能不同，正式评测固定到登记的文件哈希。

```bash
PYTHONPATH=. python experiments/092-sibling-adapter-midpoint/compose.py \
  --left /path/to/085/adapter --right /path/to/088/adapter --out ./midpoint-output
```

[固定协议与参数标识](design.json) · [合成与误差核对](compose.py) · [开发评测](development.py) · [复算结果](report.py)

[逐题开发对照和曲线](results/2026-12-03-function-development/)。

[两份原权重的得失在合成后保住了几道](results/2026-12-03-function-development/parent-agreement.md)。
