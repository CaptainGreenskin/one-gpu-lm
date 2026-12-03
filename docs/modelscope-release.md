# 27B 编码模型发布目标

**2026-12-03 已发布技术预览。** 从 ModelScope 下载后，在 CPU 上运行 `python3 reproduce.py` 即可复核 065 的仓库修复增益和 098 的逐题函数得失。已在未登录状态重新下载版本 `f4e54532a2b3ef83c0b6ef3ddab9986acbeda0cf` 并使用模型卡中的国际站下载命令完成复算。预览提供模型卡、实测曲线及匿名成绩，合格的适配器参数随后发布。[ModelScope 技术预览](https://www.modelscope.ai/models/CaptainGreenskin/one-gpu-lm-27b-coding-preview)

100 从 098 继续训练 10 步。在相同的 48 个请求上，原有函数题通过 15/27，另留题通过 5/9，迁移题通过 7/12。底座分别通过 16、6、7 道，100 未通过函数开发门槛。 [配对曲线和逐题得失](../experiments/100-cross-language-repair-retention/results/2026-12-03-function-development/)

098 从实际错答中确认六个行为错误，独立重做后通过 2/6。原有函数开发题通过 18/27，另留题通过 6/9，迁移题通过 8/12。 [开发对照](../experiments/098-native-contract-supervision/results/2026-12-03-function-development/) · [来源题复测](../experiments/098-native-contract-supervision/results/2026-12-03-source-fit/)

097 将十道训练错题的参考程序换成对原错误代码的已核验局部修正。原有函数题通过 18/27，另留函数题通过 6/9，未通过函数开发门槛。十道训练错题的独立重答从 095 的 1 道变为 1 道。 [开发对照](../experiments/097-localized-repair-targets/results/2026-12-03-function-development/) · [独立重答与曲线](../experiments/097-localized-repair-targets/results/2026-12-03-training-fit/)

096 在 21 个经过双测试集准入的真实模块上采集到 5 组配对。通用复查修对 0 个，带一条真实失败信息修对 1 个。去重得到 1 个可复核修复示范。参数更新次数为零。[测量与曲线](../experiments/096-native-repair-transfer/results/2026-12-03-native-repairs/)

095 用父模型实际写对的答卷自蒸馏。在相同预算下，原有题通过 13/27，另留题通过 6/9，迁移题通过 7/12，未通过函数开发门槛。七道保持题中，094 通过 5 道，095 通过 6 道。 [开发对照与曲线](../experiments/095-parent-answer-retention/results/2026-12-03-function-development/) · [保持与修复复测](../experiments/095-parent-answer-retention/results/2026-12-03-retention-and-reserved/)

**094 开发结果。** 091 续训 10 步后，原有题、另留题和迁移题分别通过 16/27、5/9、7/12，未通过函数开发门槛。 [开发结果](../experiments/094-multilingual-repair-sft/results/2026-12-03-function-development/) · [训练题和预留题型复测](../experiments/094-multilingual-repair-sft/results/2026-12-03-training-and-reserved/)

**093 训练数据。** 091 在 15 道可训练的新题上通过 7 道。获得 8 个新题型的已核验错答。三种语言各留出一道，基线通过 3/3。 [逐题结果、分母和曲线](../experiments/093-diverse-function-collection/results/2026-12-03-multilingual-collection/)

092 在 CPU 上等权合成 085 与 088，原有、另留和迁移开发题分别通过 18/27、6/9、6/12。合成候选未达到预先登记的函数开发门槛（原有至少 17 道、另留至少 7 道）。 [逐题配对与两份原权重的得失](../experiments/092-sibling-adapter-midpoint/results/2026-12-03-function-development/parent-agreement.md)

091 从 088 续训 14 步。7 道已教的对象题从 0 道变为 1 道，6 道数组保持题通过 6 道。在原有、另留和迁移开发题上分别通过 19/27、5/9、7/12。 [训练与开发的逐组得失](../experiments/091-original-prompt-distillation/results/2026-12-03-function-development/training-and-development.md)

090 的同协议对照中，088 在原有、另留和迁移开发题上分别通过 17/27、5/9、6/12。本轮结束于函数开发门槛。 [两份权重的完整开发对照](../experiments/090-matched-input-contract-development/results/2026-12-03-function-development/)

089 在同一份 088 权重上核对了调用方输入说明的影响。六道已教过的修复题，原题面通过 0/6，统一单参数说明通过 5/6，进一步写明字段通过 6/6。 [配对结果与原始开销](../experiments/089-function-input-contracts/results/2026-12-02-input-contracts/)

同一句提示在 15 道数组输入题上使通过数从 14 降到 8。其中 5 份 Python 答案反复猜字段，耗尽 512 个 token，未生成完整程序。 [六道退步的逐题检查](../experiments/089-function-input-contracts/results/2026-12-03-list-controls/loss-mechanisms.md)

088 用 6 份入参修复示范替换 12 次旧程序回放。开发成绩为原有题 18/27、另留题 5/9、迁移题 5/12。本轮止于函数开发验收。 [与 085 的逐题得失](../experiments/088-interface-demonstration-replay/results/2026-12-02-function-development/replay-comparison.md)

087 在 14 道训练题上重放了原有代码。仅修正函数接收入参的方式，通过数从 5/14 增至 11/14，原先通过的 5 道全部保住。6 对经执行验证的修复已进入训练样本库。 [原程序与修复后的逐题实测](../experiments/087-call-contract-repairs/results/2026-12-02-paired-replay/)

086 从 065 重新训练一遍，原有题、另留题和迁移题分别通过 19/27、4/9、7/12。本轮止于函数开发验收。 [0、15、30 步的实际对照](../experiments/086-verified-edit-dose/results/2026-12-02-function-development/dose-response.md)

085 使用经过执行验证的完整程序和改动位置进行监督。另留开发题通过 7/9，其中 2 道此前五套权重都失败。原有题通过 16/27，迁移题通过 5/12。085 未达到函数开发门槛，本轮止于开发阶段。 [六套权重的同预算成绩](../experiments/085-verified-edit-supervision/results/2026-12-02-function-development/checkpoint-history.md) · [真实训练成本](../experiments/085-verified-edit-supervision/results/2026-12-02-training/) · [部署格式的训练错答](../experiments/084-serving-aligned-functions/results/2026-12-02-serving-collection/)

083 在同一批错答上分别训练了两组 27B LoRA。局部修正组在原有、另留和迁移题上分别通过 18/27、5/9、7/12。48 道题中，仅局部修正组通过 0 道，仅上游参考组通过 0 道。局部修正组未通过函数开发门槛，本轮在开发阶段收尾。 [两种示范的逐题对照](../experiments/083-matched-native-corrections/results/2026-12-02-function-development/target-comparison.md) · [开发对照与曲线](../experiments/083-matched-native-corrections/results/2026-12-02-function-development/) · [训练与恢复](../experiments/083-matched-native-corrections/results/2026-12-02-training/) · [8 道训练错题再生成](../experiments/083-matched-native-corrections/results/2026-12-02-training-probe/)

080 从 065 继续训练，比较了相同输入下底座、065 和 080 的 48 份配对结果。080 在原有函数题通过 17/27，另留开发题通过 5/9，迁移题通过 7/12。080 止于函数开发验收，新一轮独立最终测试仍封存。 与同流程的 065 相比，三组题分别新增通过 0、0、0 道，退步 0、0、1 道。 26 组训练错答经逐例复核，有 6 组的所有失败都涉及等价答案、输出表示、题面标点或测试环境。 [逐题成绩与曲线](../experiments/080-native-preference-retention/results/2026-12-02-function-development/) · [训练与恢复](../experiments/080-native-preference-retention/results/2026-12-02-training/) · [训练错答复核](../experiments/079-native-error-collection/results/2026-12-02-training-label-audit/)

081 在同一份权重上明确标出异常消息的文字边界，31 道训练题从 13 道通过增加到 16 道，退步 0 道。082 在另外 17 个 JavaScript 和 C++ 训练模块中得到 11 份完整正确答卷、0 份在预算内触发测试断言的错答。另从执行异常中修复并核验了 1 份 JavaScript 答卷。[题面配对](../experiments/081-quoted-training-contracts/results/2026-12-02-quoted-contracts/) · [多语言采集与额外整数用例](../experiments/082-multilingual-native-errors/results/2026-12-02-multilingual-errors/) · [用自己的 Python 模块复核](../experiments/079-native-error-collection/#用自己的-python-模块复核错答) · [八份已复核的训练纠错对](../experiments/079-native-error-collection/results/2026-12-02-training-repair-pilot/multilingual-intake.md)

**065 已完成独立最终验收。** 它在 24 道新仓库题上比底座多修对 4 道，在 48 道历史仓库题上多修对 8 道。单轮函数回归通过 4/9，发布要求 9/9。078 对底座和 065 同时使用固定的源码输出指令。065 达到原有开发题门槛 17/27，在另留开发题上通过 5/9，距 7/9 还差两道。078 止于函数开发验收，正式测试访问为零。[065 最终验收](../experiments/065-observed-function-dpo/results/2026-12-01-final/) · [078 配对成绩、曲线和硬件记录](../experiments/078-function-format-transfer/results/2026-12-02-format-transfer/)

**076 进展。** 076 在原有函数开发题通过 13/27，另留开发题通过 5/9。 [结果与曲线](../experiments/076-verified-distillation-replay/results/2026-12-02-function-development/)

**074 进展。** 074 在原有开发题通过 15/27，另留开发题通过 4/9。 [结果与曲线](../experiments/074-native-feedback-repairs/results/2026-12-02-function-development/)

**073 从空白生成完整模块。** 在 24 个训练模块上，底座、065、072 完整通过 15、15、14 个。在同来源的 12 个新主题上分别通过 7、7、5 个。[逐题结果与曲线](../experiments/073-native-module-rollouts/results/2026-12-02-native-modules/)

**2026-12-02 · 072 原生模块训练。** 单卡完成 30 次参数更新，训练环节用时 181.6 秒，992 个适配器张量已在工作站外恢复校验。原有开发题通过 15/27，另行留出的开发题通过 3/9，低于 17/27 和 7/9 的门槛。此次独立最终测试访问次数为零，权重保留在私有备份中。[训练回执](../experiments/072-native-api-curriculum/results/2026-12-02-training/) · [完整开发对照](../experiments/072-native-api-curriculum/results/2026-12-02-function-development/) · [八份答案的原生回放](../experiments/072-native-api-curriculum/results/2026-12-02-function-development/changed-answers.md)

**2026-12-02 · 071 修复片段监督。** 片段监督主候选在原有 27 题通过 14，另 9 题通过 5。本轮止于函数开发门槛。 [测量与曲线](../experiments/071-correction-span-supervision/results/2026-12-02-function-development/)

**2026-12-02 · 070 训练遍数。** 已选 070 在原有 27 题通过 14，另 9 题通过 4。本轮结束于函数开发门槛。 [测量与曲线](../experiments/070-function-epoch-sweep/results/2026-12-02-function-development/)

**2026-12-01 · 069 执行反馈蒸馏。** 已有 27 题中底座、065、069 各过 14、16、13 道，另 9 题各过 7、5、4 道。069 未达到已登记的函数开发门槛。 [匿名结果与曲线](../experiments/069-grounded-function-distillation/results/2026-12-01-function-development/)

**2026-12-01 · 068 测了真实报错能帮 065 修回几道训练题。** 同样给一次复查机会，只给旧代码时 7 道全部原样交回。额外给一条实际报错后修对 2/7，另外 5 道仍交回原代码。两份成功实现作为原始单轮请求的答案，再次通过各自全部用例，共 36 次。068 没有更新参数或开启最终测试，研究起点仍是 065。[配对曲线和逐题结果](../experiments/068-runtime-contract-repairs/) · [蒸馏样本核验](../experiments/068-runtime-contract-repairs/results/2026-12-01/distillation-intake.json)

**2026-12-01 · 067 完成函数开发对照。** 已有 27 题上，底座、065、067 分别通过 14、16、15 道。新留出的 9 题上分别通过 7、5、6 道。本轮止于函数开发门槛，保留 065 作为研究起点。 [训练题逐项对照](../experiments/067-on-policy-function-corrections/results/2026-12-01-collection/) · [偏好训练曲线](../experiments/067-on-policy-function-corrections/results/2026-12-01-training/) · [36 道开发题与曲线](../experiments/067-on-policy-function-corrections/results/2026-12-01-function-development/) · [候选决定](../experiments/067-on-policy-function-corrections/development-decision.json)

**2026-12-01 · 066 在函数开发对照后收尾，保留 065 作为后续训练起点。** 同预算下，底座通过 14/27 道，065 通过 16/27 道，066 通过 15/27 道。066 相对 065 新增 3 道成功，同时失去 4 道原有成功。066 的独立最终测试继续封存，权重已在工作站外恢复验证。[续训记录](../experiments/066-multilingual-function-practice/results/2026-12-01-training/) · [配对结果与曲线](../experiments/066-multilingual-function-practice/results/2026-12-01-function-development/) · [候选选择与回执核对](../experiments/066-multilingual-function-practice/development-decision.json)

**2026-12-01 · 065 已完成独立最终验收，质量门槛未通过。** 在 24 道新留出题上，底座与 065 分别通过 2 道和 6 道，新增 4 道、退步 0 道。48 道历史题分别通过 11 道和 19 道，退步 0 道。9 道函数题分别通过 4 道和 4 道。本轮适配器保留为私有备份。[最终验收与提交曲线](../experiments/065-observed-function-dpo/results/2026-12-01-final/) · [预先登记的发布门槛](../experiments/065-observed-function-dpo/final-registration.json)

在六个开发仓库的 60 道题上各运行三轮，底座修对并提交 21/180 次，065 为 43/180 次，提高 12.22 个百分点。此前的 27 道函数开发题中，底座通过 14 道，065 通过 16 道，新增 3 道、退步 1 道。其中另行留出的 9 道开发题两组各通过 7 道。[仓库开发对照与调用曲线](../experiments/065-observed-function-dpo/results/2026-12-01-development/) · [函数配对结果](../experiments/065-observed-function-dpo/results/2026-11-29-function-development/)

此前的 058 在 24 道新留出题上净增 3 道，出现 1 道退步。9 道函数回归中两组各通过 7 道，058 的权重保持私有。[058 最终结果](../experiments/058-read-history-replay/results/2026-11-28-final/)

首个计划发布的权重是通过验收的 27B 编码 LoRA，发布到 ModelScope 国际站的 CaptainGreenskin 账号。认证、发布与公开下载均使用该账号所在站点。代码、评测协议、匿名曲线和复现入口保存在 `one-gpu-lm`。模型卡固定底座及 adapter 的版本、许可、依赖和加载命令。合并权重另经导出与加载验证。[ModelScope 发布账号](https://www.modelscope.ai/profile/CaptainGreenskin) · [官方站点说明](https://www.modelscope.cn/skills/modelscope/ms-hub)

| 阶段 | 验收证据 |
|---|---|
| 验证推理流程 | [038](../experiments/038-independent-compact/) 在四个新家族的 24 道普通修复题上，等预算比较旧前缀和固定失败摘录。报告净增、退步和卡时，按冻结门槛选择下轮的流程。 |
| 验证参数收益 | 同一底座、推理流程和预算下配对比较基础权重与候选 LoRA。按[既有独立开发目标](../experiments/025-verified-distillation/cycle-spec.json)冻结至少 60 道开发题、六个家族、两种语言和三轮复跑。目标为至少 +10 个百分点、配对区间下界大于零、单个家族下降不超过 10 个百分点。 |
| 独立验收 | 开发达标后才启用封存题。沿用 [022 的完整发布门槛](../experiments/022-action-repair/protocol.json)，24 道新任务与 48 道历史回归完整配对，新任务净增至少三道，两部分零退步，9 道函数回归全通过。正式运行前核验新题的家族与任务从未进入训练或开发选择。 |
| 发布和复验 | 校验底座及训练来源的发布授权、代码和训练产物哈希、工具格式错误率、Greedy 生成保存重载一致性、敏感内容扫描和执行审计。上传脱敏模型卡、`safetensors` adapter、加载入口及联结评测的版本信息，从公开版本重新下载验哈希和加载。 |

038 的独立复验已结束。失败摘录净增两道，低于三道的门槛。下一轮参数对照统一沿用旧前缀。[038 结果与曲线](../experiments/038-independent-compact/results/2026-11-20/)

039 在六个新家族的 60 道题上与底座同预算对照。031 LoRA 与底座各完成 48/180，开发净变化 0 个百分点，未通过开发门槛。最终测试集仍封存。031 的训练输入、教师模型和上游许可材料已绑定到同一候选。[039 完整审计与曲线](../experiments/039-release-development/results/2026-11-20/) · [031 来源与许可核验](../experiments/031-correction-mix/release-provenance.md)

041 在九道训练题上采集到 27 条经审计的接续训练记录。042 将这些记录加入既有训练样本，完成 126 次更新并验证重载生成一致。独立开发对照使用六个新仓库家族的 60 道题，每题以同一推理流程和预算分别运行底座与 LoRA 各三次。完整审计后，底座完成 30/180，LoRA 完成 24/180。042 未通过开发门槛。[041 采集结果](../experiments/041-first-edit-continuation/results/2026-11-21/) · [042 训练曲线](../experiments/042-first-edit-sft/results/2026-11-21-training/) · [042 独立对照与硬件记录](../experiments/042-first-edit-sft/results/2026-11-21-development/)

044 加入符合正式评测流程的完整修复轨迹，完成 126 次更新。训练来源复核将 1,116 条动作、五个上游仓库的固定版本和十份许可与署名文件绑定到该适配器，底座许可为 Apache-2.0。六个新仓库家族的 60 道题各运行三轮配对，底座修对并提交 27/180，LoRA 21/180。开发审计完整，候选未达到净提升门槛，最终测试仍封存。 [044 训练记录](../experiments/044-deployment-recovery-sft/results/2026-11-22-training/) · [044 独立开发对照](../experiments/044-deployment-recovery-sft/results/2026-11-22-development/)

045 和 047 都从每个训练状态执行两条轨迹，分别使用贪心和采样首步，再用相同规则核对修复和提交。045 得到 5 对偏好样本，047 在 129 对训练状态上得到 16 对。048 用合计 21 对样本训练 Qwen3.8-27B 的秩 8 LoRA，完成 6 次更新。独立开发对照在六个新仓库家族的 60 道题上各做三轮配对。两组统一使用 038 保留的原始开场和相同预算，按登记的门槛从完整回放审计中判断是否晋级。 [045 配对结果](../experiments/045-first-action-forks/results/2026-11-22/) · [047 配对结果](../experiments/047-expanded-action-forks/results/2026-11-22/) · [048 训练曲线](../experiments/048-expanded-action-preference/results/2026-11-23-training/) · [048 开发登记](../experiments/048-expanded-action-preference/development-registration.json)

048 的 360 次开发评测已通过完整执行审计。底座修对并提交 24/180，LoRA 为 27/180，净增 1.67 个百分点，未达到开发门槛。两组始终未改码的 47 道题中，有 45 道在每轮都向两组模型提供过原始可编辑源码片段。最终测试继续封存。 [048 独立开发结果](../experiments/048-expanded-action-preference/results/2026-11-23-development/) · [未改码诊断](../experiments/048-expanded-action-preference/#开发结果)

049 在 13 个已查阅源码仍未改码的训练状态上，用相同的剩余预算比较原续跑和固定改码提示。提示组有两个修复通过独立评分，两组均未完成验证并提交。此次采集没有达到扩大门槛。 [049 配对结果和曲线](../experiments/049-guided-repair-suffix/results/2026-11-23/)

050 实际重放 59 条经审查的历史修复。39 条保留完整的改码、回归和提交示范，合计 160 个训练动作。5 条是必要多文件修复，低于 6 条门槛。20 条在动作规划时遇到单个补丁片段超过 512 token 上限。 [050 首轮结果和曲线](../experiments/050-verified-repair-closure/results/2026-11-23/)

050 补充轮按原预算重放这 20 条，新增 15 条合格示范。合并后有 54 条示范和 243 个训练动作，其中 8 条是必要多文件修复，达到数据准入门槛。 [050 补充轮结果和曲线](../experiments/050-verified-repair-closure/results/2026-11-23-supplement/)

051 用这 243 个动作从固定的 27B 底座训练秩 8 LoRA，完整执行 31 次更新，通过保存后重载和参数审计。独立开发对照已冻结 6 个新家族，每家族 10 道题，各做三轮配对。 [训练曲线与硬件测量](../experiments/051-repair-closure-sft/results/2026-11-23-training/) · [051 开发登记](../experiments/051-repair-closure-sft/development-registration.json)

051 开发对照完成 360 次评测，底座修对并提交 35／180，LoRA 为 44／180。净增 5.0 个百分点，配对区间下界为 −6.11 个百分点，单家族最大退步 13.33 个百分点。051 未达到开发门槛，最终测试仍封存。 [051 开发结果与曲线](../experiments/051-repair-closure-sft/results/2026-11-24-development/)

052 训练使用 67 条经重放验证的示范，要求模型在首次修改前能看到所需源码。独立开发对照完成 360 次评测，底座修对并提交 20／180，LoRA 为 27／180，净增 3.89 个百分点，配对区间下界为 −3.33 个百分点。实际改码次数增加 15 次，改码后未修对的次数增加 14 次。052 未达到开发门槛，最终测试继续封存。 [052 训练与开发记录](../experiments/052-grounded-first-edit/)

053 新增在部分补丁上实际执行的回归检查和看到失败后的修改示范，完成 41 次优化器更新。独立开发对照中，修对并提交的次数从 36／180 增至 54／180，净增 10 个百分点，配对 95% 区间为 −1.67 至 +23.33 个百分点。区间下界未达到晋级门槛。 [053 开发结果与曲线](../experiments/053-post-edit-recheck/results/2026-11-25-development/)

054 使用 79 个修复案例、394 条动作和 50 次优化器更新，适配器已通过独立恢复校验。新的 60 道开发题已完成离线参考修复核验，登记底座与 LoRA 的 360 次同预算对照。 [054 训练曲线与硬件记录](../experiments/054-expanded-repair-sft/results/2026-11-25-training/) · [054 开发验收登记](../experiments/054-expanded-repair-sft/development-registration.json)

054 的开发对照已完成 180 个配对。底座修对并提交 38／180，LoRA 为 77／180。配对提升 21.67 个百分点，95% 区间为 +6.67 至 +38.33 个百分点，满足全部开发门槛。11 道必要多文件题两组均未完成。 [054 开发结果、曲线与卡时](../experiments/054-expanded-repair-sft/results/2026-11-26-development/)

054 在 24 道新留出题上从 10／24 提高到 14／24，其中新增成功 6 道、退步 2 道。在 48 道历史回归题上从 25／48 提高到 30／48，其中新增成功 6 道、退步 1 道。工具调用格式及 9 道函数回归达到门槛。两组仓库题均出现退步，因而未通过最终质量门槛。[054 最终验收与调用曲线](../experiments/054-expanded-repair-sft/results/2026-11-26-final/)

055 降低学习率后，对固定的 9 道旧开发题做了 27 个配对，并审计了 510 条仓库请求。底座成功 15 次，055 成功 18 次，其中新增 9 次、退步 6 次。下一阶段在六个独立仓库家族上按既定预算和门槛验收。[055 诊断曲线与决策记录](../experiments/055-retention-sft/results/2026-11-26-diagnostic/)

055 的独立开发中，底座完成 12／180 次，LoRA 完成 21／180 次。净增 5.00 个百分点，配对 95% 区间为 −5.00 至 +16.67 个百分点。多文件任务两组均完成 3／48。 [055 匿名配对结果与调用曲线](../experiments/055-retention-sft/results/2026-11-27-development/)

057 增加了三条经执行验证的多文件修复示范，在六个独立家族上完成 180 个配对。底座修对并提交 27／180 次，057 为 39／180 次，净增 6.67 个百分点，配对 95% 区间为 0.00 至 +16.67 个百分点。收益来自四道单文件题，多文件题两组均为 0／30。057 未通过开发门槛，本轮对封存集的调用数为零。 [057 训练与开发记录](../experiments/057-multifile-correction-sft/)

058 给 79 条训练修复加入实际执行的两次只读查阅，继续使用同一 27B 底座与 412 个监督动作。52 次更新和保存重载检查通过，新的适配器已独立恢复。 [058 训练、试点和冻结记录](../experiments/058-read-history-replay/)

039 的最终验收方案使用 022 登记的两组任务身份。当时的新留出包含四个仓库家族，与 039 已核对的训练及开发来源无重叠。晋级检查重算该轮的开发门槛，并核对适配器和封存清单的校验值。[022 任务清单](../experiments/022-action-repair/results/2026-11-12/task-inventory.json) · [039 晋级检查](../experiments/039-release-development/promotion.py)

[发布打包入口](../experiments/039-release-development/release_package.py)重算已经回放审计的最终配对分数，核对同一适配器的分发审查、许可原文和两次独立重载。全部门槛通过后，才在新目录生成 `payload/` 和 `release-evidence.json`。前者包含两份适配器文件、带聚合结果和加载示例的模型卡，以及核验过的许可材料。后者保留在本地，记录逐文件大小与 SHA-256。发布后用实际 ModelScope 提交号补全下载校验回执。

## 恢复适配器备份

已有 031 私有备份可用以下命令恢复。运行环境需安装 NumPy 与 safetensors。命令在 CPU 上核对 SHA-256、底座 revision、目标模块、LoRA 秩和全部张量，并复查恢复目录。发布版本下载后还需在匹配底座上执行固定输入的加载和生成复验。

```bash
python -m one_gpu_lm.models.adapter_bundle \
  --adapter /path/to/backup \
  --profile experiments/031-correction-mix/candidate-profile.json \
  --receipt experiments/031-correction-mix/results/2026-11-17-training/integrity.json \
  --restore-to /path/to/restored-adapter
```

042 和 044 都已从各自的私有备份恢复到独立目录，经 CPU 核验逐文件哈希并读取各自的全部 992 个张量。用上述命令恢复这两个适配器时，`--profile` 和 `--receipt` 分别使用对应备份内的 `training-profile.json` 和 `integrity.json`。发布验收另需在匹配底座上独立加载并比对固定输入的生成结果。

## 绑定候选训练记录

后续实验的晋级入口可将通过开发复验的授权、同一候选的适配器和经核验的训练配方交给 `run_approved`，随后用 `audit_approved` 复核原登记的最终测试。打包时成组提供 `--training-protocol`、`--training-profile` 和 `--training-integrity`，核对晋级授权、训练数据、来源清单、配方及适配器哈希。模型卡根据通过核验的记录填写候选名称和训练种子。打包同时重算原最终验收门槛，并核对逐文件许可材料和独立重载回执。[最终验收入口](../experiments/039-release-development/final_campaign.py) · [打包入口](../experiments/039-release-development/release_package.py) · [训练来源校验](../one_gpu_lm/models/release_lineage.py)

041 的九份接续状态使用与 031 相同的五个训练来源和固定版本。已复核工作站快照、上游模型许可清单及十份许可与署名文件的原始字节。打包时按实际入选训练来源的版本复用材料，分发审查继续绑定具体候选、训练数据和拟发布文件。[041 来源回执](../experiments/041-first-edit-continuation/source-notices.json) · [031 来源说明](../experiments/031-correction-mix/release-provenance.md) · [Apache-2.0 分发条款](https://www.apache.org/licenses/LICENSE-2.0#redistribution)

## 核对 ModelScope 上的发布版本

在国际站账号下创建有写权限的访问令牌。在发布电脑的终端安装固定版本的 SDK，运行 `login` 并在隐藏提示中输入令牌，再用 `whoami` 核对账号。浏览器登录和命令行登录各自保存会话，国内站访问令牌仅适用于国内站。[国际站访问令牌](https://www.modelscope.ai/my/myaccesstoken) · [ModelScope 站点说明](https://github.com/modelscope/modelscope-skills#sites-domestic--international)

```bash
python -m pip install modelscope-hub==0.7.0
modelscope-hub --endpoint https://www.modelscope.ai login
modelscope-hub --endpoint https://www.modelscope.ai whoami
```

[发布入口](../experiments/039-release-development/publish_package.py)使用通过验收的打包目录和上述命令行登录态。`check` 核对回执与本地文件。`stage` 创建私有模型仓库，只上传经审核的文件，从实际 Git 提交重新下载并逐文件校验。`publish` 再次比对同一提交后开放访问，匿名下载到新目录。状态保存在打包目录的 `modelscope-release.json`，网络中断后可按原提交恢复。[ModelScope Hub SDK](https://github.com/modelscope/modelscope_hub)

```bash
PYTHONPATH=. python experiments/039-release-development/publish_package.py check --package /path/to/accepted-release
PYTHONPATH=. python experiments/039-release-development/publish_package.py stage --package /path/to/accepted-release
PYTHONPATH=. python experiments/039-release-development/publish_package.py publish \
  --package /path/to/accepted-release --download-to /path/to/fresh-download
```

`modelscope-release.json` 中的 `staged_manifest` 包含站点 `endpoint`、仓库 `repo_id`、完整 ModelScope Git 提交 `revision`，以及逐文件的 `files` 清单，每项有 `bytes` 和 `sha256`。可以将该字段单独保存为 JSON 后独立复验。回读先匿名核对仓库、公开状态和完整文件清单，再将指定提交逐文件下载到新目录并计算哈希。[下载校验实现](../one_gpu_lm/models/modelscope_readback.py)

```bash
python -m one_gpu_lm.models.modelscope_readback \
  --manifest /path/to/release-files.json \
  --out /path/to/fresh-download
```

### 下载适配器用于推理

用公开发布回执中的 `repo_id` 和完整 `revision` 分别设置 `RELEASE_REPO` 和 `RELEASE_COMMIT`。以下命令从 ModelScope 国际站的指定版本下载两个适配器文件。

```bash
python -m pip install modelscope-hub==0.7.0
modelscope-hub --endpoint https://www.modelscope.ai download \
  "$RELEASE_REPO" adapter_config.json adapter_model.safetensors \
  --revision "$RELEASE_COMMIT" --local-dir ./adapter
```

下载后按模型卡核对两个文件的 SHA-256，再用模型卡中固定的底座版本和加载示例运行推理。

### 核对恢复后的生成结果

发布前，在空闲 GPU 上分别独立加载原始适配器和恢复到新目录的副本。两次使用同一份底座文件清单、评测配置和适配器哈希回执。回执记录两个固定输入的 token 哈希与 greedy 输出 token 哈希。

```bash
python -m one_gpu_lm.verified.reload_probe capture \
  --model /path/to/verified-base --adapter /path/to/adapter \
  --profile /path/to/evaluation-profile.json \
  --base-manifest /path/to/base-files.json \
  --adapter-receipt /path/to/approved-adapter-hashes.json \
  --out /path/to/before.json

python -m one_gpu_lm.verified.reload_probe compare \
  --before /path/to/before.json --after /path/to/after.json \
  --out /path/to/reload-comparison.json
```

第二次 `capture` 使用恢复后的适配器目录，将输出写入 `after.json`。候选的 LoRA 配方与评测配置里的默认配方有差异时，两次都通过 `--adapter-profile` 提供经审计的配方。公开下载校验完成后，将下载目录再做一次 `capture`，与发布前的 `before.json` 比较。[重载校验实现](../one_gpu_lm/verified/reload_probe.py)

031、032 等历史候选保留已验证备份，模型卡会注明测试任务分布、训练种子和局限。短仓库修复结果描述本轮预算内的能力。长任务另有独立证据后在发布记录中报告。若候选落败，公开该轮开发结论，后续候选继续使用封存边界。
