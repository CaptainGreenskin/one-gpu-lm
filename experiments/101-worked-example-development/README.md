# 065 和原版千问共用一条可执行示例

065 的目标用途是用有限的工具调用修复仓库代码。已有证据来自受保护测试判定的单文件修复。这次检查用同一份权重直接写独立函数时，一条短示例会怎样影响底座和微调版。示例随编程语言变化，内容在生成第一份答卷前固定。

两份权重分别回答同样的 48 道开发题，每题各调用一次，最多输入 8,192 token、输出 512 token，贪心解码。每份答案用原生运行时独立执行两次。078 的同题、同权重、无示例记录提供第二组对照，可分辨添加示例给底座和微调版各带来了多少变化。两次原生执行核验同一份答案。统计单位为题目。

原有 27 题及另留的 9 道开发题分别沿用 17 和 7 道通过的门槛。12 道跨来源开发题单独列报。仓库开发对照另有 60 题，每题重复三轮。全量开发过关后才进入新的独立最终验收。这 48 道函数题已经多次用于开发。

生成与实验相同的本地推理请求：

```sh
printf '%s\n' 'Implement a Python function that returns the length of a list.' | python experiments/101-worked-example-development/example_recipe.py python
```

`report.py` 使用 Python 3.10+、Node.js 和 C++17 编译器运行三个示例及其反例，并从匿名逐题表重新计算配对结果。模型输入、生成文本和测试夹具保存在私有实验环境中。源码和公开数据可用于核对提示格式、运行预算和通过率。

[已验证的仓库修复成绩与模型卡](https://www.modelscope.ai/models/CaptainGreenskin/one-gpu-lm-27b-coding-preview) · [原始无示例对照](../078-function-format-transfer/)

[48 道开发题的逐题配对、图表和实际卡时](results/2026-12-03-function-development/)。
