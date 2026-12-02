# 在更多真实模块上收集 065 的错误和保留样本

从已通过原生测试准入的模块中，按文件内容排除先前试点、076 训练和 077 诊断使用的材料。留下 95 道训练题，含 70 道 Python、16 道 JavaScript、9 道 C++，来自三个已有 MIT 仓库。95 个参考实现合计执行 771 项原生检查，每题还复跑一份预设错误实现。

每道题使用真实 065 权重生成一次，最多输出 512 个 token。把同一份输出执行两次，单列完整成功、可复现的断言或用例失败、程序执行失败以及耗尽输出预算的答案。只有在预算内正常结束并两次得到相同原生测试失败的输出，才和参考实现组成待审核的纠错样本。这一轮衡量训练样本的实际产量。训练和独立开发验收另行登记。

在仓库根目录执行 `python3 experiments/079-native-error-collection/report.py` 可以复核统计。[冻结的规则与预算](design.json) · [生成及原生复判代码](study.py)

[实际采集产量与各语言曲线](results/2026-12-02-training-errors/)。

[26 组真实错答的逐例标签复核](results/2026-12-02-training-label-audit/)。

[长度匹配的小修复与两种语言的新训练模块](results/2026-12-02-training-repair-pilot/)。

## 用自己的 Python 模块复核错答

准备一个 Python 模块和一份带有 `>>>` 示例的 doctest 文本。Linux 机器上需要 Python 3 和可运行的 `bwrap`。在仓库根目录执行下面的命令，模块会在隔离环境中运行。

```sh
python3 experiments/079-native-error-collection/inspect_module.py my_module.py examples.txt
```

返回的 JSON 列出实际执行的示例数，以及每一处失败的调用、期望值和实际值。退出码 0 表示全部通过，1 表示存在差异，2 表示文件或执行环境有问题。可以先看异常类型和消息的差别，再判断这个失败是否适合作为训练样本。
