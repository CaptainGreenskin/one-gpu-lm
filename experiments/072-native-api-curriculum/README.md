# 072 · 用完整原生测试验证训练代码

从固定版本的 Exercism Python、JavaScript 和 C++ 练习中，筛出 88 个可直接执行的模块。保留原题的函数、类和头文件接口，逐一核对完整参考实现、未完成的起始文件和上游测试。[筛选结果与曲线](results/2026-12-02-native-admission/)

## 在自己的 Linux 机器上复核一个模块

下面以 C++ 的闰年练习为例。需要 Python 3、Git、G++、bubblewrap 和可用的非特权用户命名空间。以下命令从本项目根目录执行。

~~~bash
git clone https://github.com/exercism/cpp.git /tmp/exercism-cpp
python3 experiments/072-native-api-curriculum/check_native_module.py \
  --language cpp --exercise leap --checkout /tmp/exercism-cpp
~~~

默认检查固定提交中的参考实现。加上 --candidate ./leap.h 可以用同一套测试运行自己的答案。加上 --inspect-only 可在 macOS 或 Linux 上核对提交和输入文件的哈希。

Python 使用标准库 unittest。JavaScript 使用 Node 和 Jest 30.2.0，并通过 --node 与 --jest-modules 指定本地已安装的运行时。执行时启用练习中默认跳过的 JavaScript 用例以及 C++ 的完整用例。每次执行都在断网的临时目录中进行。

训练资料的上游提交见汇总 JSON。仓库提供核验代码、曲线与匿名计数。[Python 上游](https://github.com/exercism/python) · [JavaScript 上游](https://github.com/exercism/javascript) · [C++ 上游](https://github.com/exercism/cpp)

## 在 CPU 上复算公开结果

从项目根目录运行下面的命令，只需要 Python 标准库。脚本从逐模块记录重新统计通过的上游测试数，再从逐条训练记录加总输入和监督 token。有开发评测结果时，它还会从逐题表复算各模型的通过数、相对 065 的得失和晋级判定。

```bash
python3 -B experiments/072-native-api-curriculum/report.py
```

**072 完成单卡训练并通过两次恢复检查。** [数据与曲线](results/2026-12-02-training/)

**072 在原有 27 题通过 15 道，另 9 题通过 3 道。** [数据与曲线](results/2026-12-02-function-development/)

**在 62 个训练模块的首个差异位置上，065 和 072 分别在 60 和 60 对中更偏好正确 token。** [数据与曲线](results/2026-12-02-native-edit-scores/)
