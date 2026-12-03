# One GPU LM

在一张工作站 GPU 上训练和评测编码模型。用同一批仓库任务、同一套工具和同样的预算对照底座与 LoRA，公开修复成功率、退步和实测卡时。

*Train and evaluate coding models on one workstation GPU. Rebuild the paired results from public measurements.*

[ModelScope 技术预览](https://www.modelscope.ai/models/CaptainGreenskin/one-gpu-lm-27b-coding-preview) · [CPU 快速复算](#cpu-快速复算) · [27B 发布进度](docs/modelscope-release.md) · [实验索引](docs/experiment-index.md) · [如何贡献](#如何贡献)

## 公开结果

最近进入独立最终验收的是 065。24 道新仓库题中，底座通过 2 道，065 通过 6 道。48 道历史仓库题中分别通过 11 道和 19 道，两组仓库题均为零退步。单轮函数题两者都只通过 4/9，发布要求 9/9。[065 最终验收与逐次提交曲线](experiments/065-observed-function-dpo/results/2026-12-01-final/)

100 从 098 继续训练 10 步。在相同的 48 个请求上，原有函数题通过 15/27，另留题通过 5/9，迁移题通过 7/12。底座分别通过 16、6、7 道，100 未通过函数开发门槛。 [配对曲线和逐题得失](experiments/100-cross-language-repair-retention/results/2026-12-03-function-development/)

098 从实际错答中确认六个行为错误，独立重做后通过 2/6。原有函数开发题通过 18/27，另留题通过 6/9，迁移题通过 8/12。 [开发对照](experiments/098-native-contract-supervision/results/2026-12-03-function-development/) · [来源题复测](experiments/098-native-contract-supervision/results/2026-12-03-source-fit/)

097 将十道训练错题的参考程序换成对原错误代码的已核验局部修正。原有函数题通过 18/27，另留函数题通过 6/9，未通过函数开发门槛。十道训练错题的独立重答从 095 的 1 道变为 1 道。 [开发对照](experiments/097-localized-repair-targets/results/2026-12-03-function-development/) · [独立重答与曲线](experiments/097-localized-repair-targets/results/2026-12-03-training-fit/)

095 用父模型实际写对的答卷自蒸馏。在相同预算下，原有题通过 13/27，另留题通过 6/9，迁移题通过 7/12，未通过函数开发门槛。七道保持题中，094 通过 5 道，095 通过 6 道。 [开发对照与曲线](experiments/095-parent-answer-retention/results/2026-12-03-function-development/) · [保持与修复复测](experiments/095-parent-answer-retention/results/2026-12-03-retention-and-reserved/)

094 用三种语言的 10 道训练错题继续微调 091。相同推理预算下，原有题通过 16/27，另留题通过 5/9，迁移题通过 7/12，未通过本轮函数开发门槛。 [六个候选的同题对照](experiments/094-multilingual-repair-sft/results/2026-12-03-function-development/checkpoint-history.md) · [开发曲线与逐题结果](experiments/094-multilingual-repair-sft/results/2026-12-03-function-development/)

092 在 CPU 上等权合成 085 与 088，原有、另留和迁移开发题分别通过 18/27、6/9、6/12。合成候选未达到预先登记的函数开发门槛（原有至少 17 道、另留至少 7 道）。 [逐题配对与两份原权重的得失](experiments/092-sibling-adapter-midpoint/results/2026-12-03-function-development/parent-agreement.md)

091 从 088 续训 14 步。7 道已教的对象题从 0 道变为 1 道，6 道数组保持题通过 6 道。在原有、另留和迁移开发题上分别通过 19/27、5/9、7/12。 [训练与开发的逐组得失](experiments/091-original-prompt-distillation/results/2026-12-03-function-development/training-and-development.md)

090 的同协议对照中，088 在原有、另留和迁移开发题上分别通过 17/27、5/9、6/12。本轮结束于函数开发门槛。 [两份权重的完整开发对照](experiments/090-matched-input-contract-development/results/2026-12-03-function-development/)

089 在同一份 088 权重上核对了调用方输入说明的影响。六道已教过的修复题，原题面通过 0/6，统一单参数说明通过 5/6，进一步写明字段通过 6/6。 [配对结果与原始开销](experiments/089-function-input-contracts/results/2026-12-02-input-contracts/)

同一句提示在 15 道数组输入题上使通过数从 14 降到 8。其中 5 份 Python 答案反复猜字段，耗尽 512 个 token，未生成完整程序。 [六道退步的逐题检查](experiments/089-function-input-contracts/results/2026-12-03-list-controls/loss-mechanisms.md)

088 用 6 份入参修复示范替换 12 次旧程序回放。开发成绩为原有题 18/27、另留题 5/9、迁移题 5/12。本轮止于函数开发验收。 [与 085 的逐题得失](experiments/088-interface-demonstration-replay/results/2026-12-02-function-development/replay-comparison.md)

087 在 14 道训练题上重放了原有代码。仅修正函数接收入参的方式，通过数从 5/14 增至 11/14，原先通过的 5 道全部保住。6 对经执行验证的修复已进入训练样本库。 [原程序与修复后的逐题实测](experiments/087-call-contract-repairs/results/2026-12-02-paired-replay/)

086 从 065 重新训练一遍，原有题、另留题和迁移题分别通过 19/27、4/9、7/12。本轮止于函数开发验收。 [0、15、30 步的实际对照](experiments/086-verified-edit-dose/results/2026-12-02-function-development/dose-response.md)

085 使用经过执行验证的完整程序和改动位置进行监督。另留开发题通过 7/9，其中 2 道此前五套权重都失败。原有题通过 16/27，迁移题通过 5/12。085 未达到函数开发门槛，本轮止于开发阶段。 [六套权重的同预算成绩](experiments/085-verified-edit-supervision/results/2026-12-02-function-development/checkpoint-history.md) · [真实训练成本](experiments/085-verified-edit-supervision/results/2026-12-02-training/) · [部署格式的训练错答](experiments/084-serving-aligned-functions/results/2026-12-02-serving-collection/)

083 在同一批错答上分别训练了两组 27B LoRA。局部修正组在原有、另留和迁移题上分别通过 18/27、5/9、7/12。48 道题中，仅局部修正组通过 0 道，仅上游参考组通过 0 道。局部修正组未通过函数开发门槛，本轮在开发阶段收尾。 [两种示范的逐题对照](experiments/083-matched-native-corrections/results/2026-12-02-function-development/target-comparison.md) · [开发对照与曲线](experiments/083-matched-native-corrections/results/2026-12-02-function-development/) · [训练与恢复](experiments/083-matched-native-corrections/results/2026-12-02-training/) · [8 道训练错题再生成](experiments/083-matched-native-corrections/results/2026-12-02-training-probe/)

080 从 065 继续训练，比较了相同输入下底座、065 和 080 的 48 份配对结果。080 在原有函数题通过 17/27，另留开发题通过 5/9，迁移题通过 7/12。080 止于函数开发验收，新一轮独立最终测试仍封存。 26 组训练错答经逐例复核，有 6 组的所有失败都涉及等价答案、输出表示、题面标点或测试环境。 [逐题成绩与曲线](experiments/080-native-preference-retention/results/2026-12-02-function-development/) · [训练与恢复](experiments/080-native-preference-retention/results/2026-12-02-training/) · [训练错答复核](experiments/079-native-error-collection/results/2026-12-02-training-label-audit/)

081 在同一份权重上明确标出异常消息的文字边界，31 道训练题从 13 道通过增加到 16 道，退步 0 道。082 在另外 17 个 JavaScript 和 C++ 训练模块中得到 11 份完整正确答卷、0 份在预算内触发测试断言的错答。另从执行异常中修复并核验了 1 份 JavaScript 答卷。[题面配对](experiments/081-quoted-training-contracts/results/2026-12-02-quoted-contracts/) · [多语言采集与额外整数用例](experiments/082-multilingual-native-errors/results/2026-12-02-multilingual-errors/) · [用自己的 Python 模块复核](experiments/079-native-error-collection/#用自己的-python-模块复核错答)

078 用相同的调用和输出预算测量“只返回完整源码”的效果。065 在原有 27 道函数开发题上从 16 道提高到 17 道，在另留的 9 道上维持 5 道，低于 7 道的门槛。额外 12 道新题从 7 道提高到 8 道。底座在同一组新题上从 5 道提高到 7 道。单卡完成 120 次新生成，用时 72 分 24 秒。[配对成绩、曲线与卡时](experiments/078-function-format-transfer/results/2026-12-02-format-transfer/) · [七个候选的新增通过和退步](experiments/078-function-format-transfer/previous-checkpoints.md) · [自己的函数题运行入口](experiments/078-function-format-transfer/#用自己的函数题试两种格式)

077 检查了训练示范的判分质量。在 23 道题上新增 81 个边界用例后，原套件漏过的 8 份预设错误实现全部被检出。把同样的用例用于三个模型生成的 69 份答案，每份答案的通过或失败结论都与原套件一致。[077 配对结果和曲线](experiments/077-native-contract-coverage/results/2026-12-02-contract-coverage/)

075 用同一底座解 13 道此前一直修不对的训练题。直接回答得到 0 份合格示范，开启低强度推理得到 4 份。076 用两种模式在全部 29 题中得到的 15 个正确程序继续训练，另加入 47 个 065 做对的程序和 22 个仓库操作。36 道同预算开发题中，076 做对 18 道，底座和 065 各做对 21 道。相对 065，076 新做对 1 道，退步 4 道，止于开发验收。[教师示范与采集成本](experiments/075-verified-teacher-programs/results/2026-12-02-teacher-hardware/) · [076 训练曲线](experiments/076-verified-distillation-replay/results/2026-12-02-training/) · [开发题逐题对照](experiments/076-verified-distillation-replay/results/2026-12-02-function-development/)

072 用 88 个通过上游原生测试的模块和 32 段仓库操作继续训练。原有 27 道函数开发题通过 15 道，另 9 道通过 3 道，低于预定的 17 道和 7 道。与 065 逐题对照，072 新做对 2 道，退步 5 道。[完整对照和曲线](experiments/072-native-api-curriculum/results/2026-12-02-function-development/) · [前 18 题中改变结论的四道题](experiments/072-native-api-curriculum/results/2026-12-02-function-development/changed-answers.md)

069 尝试把看到反例后写对的代码蒸馏到单轮回答中。36 道同预算函数开发题中，底座和 065 各通过 21 道，069 通过 17 道。相对 065，069 新做对 2 道、退步 6 道，本轮止于开发验收。[069 配对结果及曲线](experiments/069-grounded-function-distillation/results/2026-12-01-function-development/)

054 在六个新仓库家族的 60 道题上各跑三轮。底座修对并提交 **38/180（21.1%）**，LoRA 为 **77/180（42.8%）**。增幅 **21.67 个百分点**，配对 95% 区间为 **+6.67 至 +38.33 个百分点**，通过开发门槛。39 次净增全部来自单文件任务，11 道必要多文件题两组均未完成。[逐题结果、曲线与卡时](experiments/054-expanded-repair-sft/results/2026-11-26-development/)

独立最终验收的 72 道仓库题中，底座通过 **35/72**，LoRA 通过 **44/72**。LoRA 新增成功 12 道，同时有 3 道退步，未达到零退步的发布门槛。两组的 9 道函数回归均通过。[最终验收、曲线与硬件记录](experiments/054-expanded-repair-sft/results/2026-11-26-final/)

![054 底座和 LoRA 随调用次数累计首次改码及成功提交的曲线](experiments/054-expanded-repair-sft/results/2026-11-26-development/call-curves.svg)

054 在一张 RTX PRO 6000 Blackwell 96 GB 上对 27B 底座做 LoRA 微调。50 次更新的训练循环用时 **16.1 分钟**，实测峰值显存约 **90 GiB**。上一轮 053 的开发配对区间跨零，结果和曲线也保留在仓库中。[054 训练曲线与硬件记录](experiments/054-expanded-repair-sft/results/2026-11-25-training/) · [053 开发结果](experiments/053-post-edit-recheck/results/2026-11-25-development/)

## CPU 快速复算

用公开的 054 匿名测量重算通过率、配对区间和开发门槛，核对逐次结果与曲线数值。使用 Python 3.10 或以上版本的标准库即可。

```bash
git clone https://github.com/CaptainGreenskin/one-gpu-lm.git
cd one-gpu-lm
python3 -B scripts/verify_development_report.py \
  experiments/054-expanded-repair-sft/results/2026-11-26-development
```

输出包含 `"base_successes": 38`、`"candidate_successes": 77`、`"development_gate_passed": true` 和单文件、多文件分组结果。054 的任务快照、推理和训练记录保存在私有实验目录。下面的入口可用自己的任务实际训练和评测。

## 换成自己的工作

| 可以复用什么 | 起点 |
| --- | --- |
| 在自己的中文文档上测过拟合和训练遍数 | [训练与留出文档各放一个目录](experiments/007-document-curves/#用自己的文档跑) · [独立测试上的早停对照](experiments/008-online-early-stop/) |
| 测 7B 配置在不同上下文长度下的显存和吞吐 | [全参数更新、LoRA 与重算的对照](experiments/010-7b-context-scaling/) |
| 用自己的仓库任务比较底座和适配器 | [任务格式、离线判分与恢复](repo_lab/) · [27B 训练操作手册](docs/27b-training.md) · [换底座的检查项](docs/model-upgrades.md) |
| 用上游原生测试检查模型写出的 Python、JavaScript 或 C++ 模块 | [在 Linux 上用自己的答案运行测试](experiments/072-native-api-curriculum/#在自己的-linux-机器上复核一个模块) · [三个参考答案和三个未完成版本的实测结果](experiments/072-native-api-curriculum/results/2026-12-02-native-admission/cli-smoke.json) |

## 如何贡献

先试一次 CPU 复算。遇到差异时，提交操作系统、Python 版本和命令输出。也欢迎用自己的显卡、模型或文档复跑，分享运行命令、版本、耗时和可公开的指标。[贡献指南](CONTRIBUTING.md) · [提交复跑记录](https://github.com/CaptainGreenskin/one-gpu-lm/issues/new)

原创代码采用 MIT 许可，模型和数据遵循各自的许可。训练项目与知识笔记独立维护。[代码许可](LICENSE) · [InfraGuide 知识项目](https://github.com/CaptainGreenskin/infra-guide)
