# 一次调用里要求只返回完整源码，对 065 还有帮助吗？

在 076 的同预算开发对照中，底座和 065 都有 15 个答案未通过。底座的 13 个失败答案、065 的 6 个失败答案用满了 512 个输出 token。达到上限本身不能说明程序为什么失败。078 使用 061 已经公开的同一条英文指令，逐题测它对函数正确性和输出长度的影响。[原有逐题结果](../076-verified-distillation-replay/results/2026-12-02-function-development/) · [061 的九题对照](../061-function-response-format/)

底座和 065 的每个条件都只有一次贪心生成，最多 8,192 个输入 token 和 512 个输出 token。实际新增的输入开销计入结果。36 道已有题的 72 份原始答案已逐一从生成记录取回，重新执行后与公开成绩一致。新增 12 道多步骤函数开发题，Python、JavaScript 和 C++17 各 4 道。参考实现通过全部 82 个用例，12 份各含一处错误的对照实现均被原生测试识别。

两种模型都在 48 道题上接收追加指令的提示，并在 12 道新题上各接收一次原提示。新增 120 次模型调用。每个新答案独立执行两遍，完整通过且两次判分一致才计入成功。新题的迁移结果单列。065 在原有 27 道开发题通过至少 17 道、另留 9 道通过至少 7 道，才进入六个仓库的同预算开发对照。

12 道新题与项目已有的 433 条训练提示、66 条开发提示逐一比对。去掉共同的函数签名和输出要求后，按每道新题连续五词片段的集合计算，它与任意一条训练提示的最大重合比例为 1.56%，与开发提示为 2.50%。这衡量的是题面措辞，语义相似的问题仍可能使用不同表述。[逐题重合比例](transfer-prompt-overlap.json) · [适用于自有提示的复算脚本](prompt_overlap.py)

在仓库根目录执行 `python3 experiments/078-function-format-transfer/report.py` 可复算已经公开的配对结果。[冻结的指令、预算和门槛](design.json) · [执行与复判代码](study.py)

此前七个训练候选在同样的 36 道函数题上分别通过 17 至 21 道。067 相对 065 多做对 7 道，同时丢掉 7 道，总分同为 21/36。[逐题核对两个固定对照后的七轮比较](previous-checkpoints.md)

[下一次独立仓库验收的来源筛查](independent-source-screen.json)仅核对仓库身份、许可和提交历史。候选来源的顺序已固定，正式终测题仍待准入。

## 用自己的函数题试两种格式

把题面存成 UTF-8 文件，在仓库根目录生成两份请求。脚本保留输入文件的空白和换行，从已登记的设计读取指令与预算。

```bash
python3 experiments/078-function-format-transfer/request.py original < question.txt > original.json
python3 experiments/078-function-format-transfer/request.py code_only < question.txt > code-only.json
```

已经启动本项目本地推理后端时，指定它的 Unix socket、请求日志目录，以及本次调用独有的名字。答案会写到标准输出。对照两种格式时各发送一次，给两次请求各取一个名字。

```bash
python3 experiments/078-function-format-transfer/request.py code_only \
  --socket /path/to/backend.sock --journal /path/to/requests \
  --run-id my-function-code-only < question.txt
```

[完整 192 个判分、配对变化和实测卡时](results/2026-12-02-format-transfer/)。
