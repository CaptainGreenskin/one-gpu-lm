# 071 训练和权重复核

| 监督的部分 | 实际输入 tokens | 其中计入损失的 tokens | 参数更新 | 训练环节耗时 |
| --- | ---: | ---: | ---: | ---: |
| 完整答案 | 51,881 | 3,936 | 6 | 55.1 秒 |
| 修复片段 | 51,881 | 2,908 | 6 | 55.3 秒 |

每档都从同一份 065 LoRA 出发。八条代码修复样本分别贡献 1,325 和 297 个监督 token。另十六条仓库操作的输入、顺序和监督标签完全相同。两份输出均已在工作站以外重新读取并核验 992 个张量。[训练曲线](training.png) · [来源与备份哈希](source-review.json)

在 496 个线性模块上，把每层实际加入模型的权重写成缩放后的矩阵乘积 B × A。逐层减去 065 的乘积，再合并计算两种更新方向，余弦为 0.4353。两个训练结果之间的 Frobenius 距离为 0.104649。这些数值描述参数如何变化，任务正确率另用独立开发题衡量。[数值与三个权重哈希](effective-updates.json)

复核只需要三份标准 LoRA 适配器、NumPy 和 safetensors，可以在 CPU 上完成。脚本利用低秩因子计算内积，逐层读取张量。对于每个模块，它分别计算父模型的 B 乘 A 的变化，以及 B 的变化乘新 A，再把两项相加。这样可避免展开完整的模型权重矩阵。

```bash
python3 experiments/071-correction-span-supervision/compare_lora_updates.py \
  --parent /path/to/parent --whole /path/to/whole --span /path/to/span
```
