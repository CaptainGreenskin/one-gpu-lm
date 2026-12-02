# 两种训练答案把参数改到了哪里

从工作站外的三份归档重新读取 065、局部修正组和上游参考组权重，核对每份配置和张量文件的 SHA-256。比较全部 496 个线性投影，共 64 层。对每个模块计算实际加到底座上的 LoRA 矩阵 (α/r)BA，再与 065 的同一投影相减。

| 度量 | 结果 |
|---|---:|
| 局部修正的变化量 / 065 适配器大小 | 5.687% |
| 上游参考的变化量 / 065 适配器大小 | 6.620% |
| 两种变化方向的余弦 | 0.2225 |

大小按所有有效投影拼接后的 Frobenius 范数计算。分母只含 065 的适配器贡献。方向余弦为 1 表示两组朝同一方向改变，为 0 表示正交。模型回答是否正确由单独的生成与执行测试衡量。

![分层参数变化](adapter-changes.png)

读者可用自己的三份普通线性 PEFT LoRA 目录复算，依赖 NumPy 和 safetensors。

~~~bash
python3 experiments/083-matched-native-corrections/adapter_changes.py --self-test
python3 experiments/083-matched-native-corrections/adapter_changes.py ./parent ./first ./second
~~~

[全局统计和校验值](adapter-changes.json) · [分层数据](adapter-layers.csv) · [计算程序](../../adapter_changes.py)
