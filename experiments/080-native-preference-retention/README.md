# 080 · 修正程序错误时保留已有行为

065 在上一轮独立验收中多解出了仓库任务，但函数回归只通过 4/9。067 在函数开发题上新增 7 道成功，也丢失了 7 道原本做对的题。用原生测试确认的真实错答做偏好训练，同时约束正确程序和仓库操作上的预测分布，能否减少这种退步？

每个训练对保留原始问题、通过原生测试的参考程序，以及 065 当场生成并两次未通过测试的完整回答。另取通过测试的 065 回答和有执行记录的仓库操作，在这些轨迹的指定位置记录训练前的 token 概率。更新时使用正向 KL 约束这些位置。只在函数开发集通过两个预定门槛后进入仓库开发评估。

[预注册规则](preregistration.json) · [训练目标与采样位置](objective.py) · [训练样本采集实验](../079-native-error-collection/) · [相同推理设置下的底座与 065 对照](../078-function-format-transfer/results/2026-12-02-format-transfer/)

## 在 CPU 上复核训练目标

在已安装 PyTorch 的环境中，从仓库根目录运行下面两条命令。第一条用微型模型比较一次计算完整损失与分批反向传播得到的梯度。第二条用 Python 标准库从已公开的匿名记录重算结果。

```bash
PYTHONPATH=. python experiments/080-native-preference-retention/check_objective.py
python experiments/080-native-preference-retention/report.py
```

单卡训练先保存 065 在每条保留轨迹最多 16 个预测位置上的概率，再更新同一份 LoRA。每个位置单独记录概率最高的 32 个 token，其余 token 的概率合并为一项。因此，图里的 KL 能反映前 32 项及剩余总概率的变化。剩余 token 之间重新分配概率的情况需要额外测量。两组保留轨迹分别计算平均值，使仓库操作和正确程序对损失的权重相同。

[080 训练曲线与独立恢复记录](results/2026-12-02-training/)。

[080 与底座、065 的函数开发对照](results/2026-12-02-function-development/)。
