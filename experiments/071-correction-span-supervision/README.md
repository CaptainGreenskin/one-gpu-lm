# Which answer tokens teach a correction?

Eight incorrect responses to familiar coding prompts now have independently verified repairs. The programs span Python, JavaScript and C++17. Each repaired answer passes the original cases and additional inputs, for a total of 784 checks across the eight programs. The wrong and repaired responses share 1,036 tokens at the starts and ends of the programs. [Training data audit](../069-grounded-function-distillation/results/2026-12-02-verified-repair-pairs/)

Two adapters start from the same 065 weights. Each sees the same eight positive programs and sixteen previously verified repository actions in the same order. In one condition all 1,325 assistant tokens in the eight programs receive loss. In the other, 297 receive loss. This interval starts at the first difference from the archived wrong answer and ends with the first retained token after the edit. A deletion therefore still supplies a next-token target. Each whole answer remains visible as causal context. The optimizer averages loss within each record, then weights each of the four records in an update equally.

Both conditions run one pass and six optimizer updates. The primary checkpoint uses the correction-span rule. Twelve newly authored development functions measure transfer for the base model, 065 and both trained arms with one greedy response each. The primary checkpoint also faces the established 27-function and separate nine-function development panels. The existing six-repository development and independent final release criteria apply.

Run `python3 experiments/071-correction-span-supervision/report.py` from the repository root to reproduce the registration checks and the available measurements. [Training and evaluation design](design.json) · [Matched native registration](training-registration.json)

**Measured training.** Both objectives completed six updates from identical starting weights on 51,881 input tokens per run. Both saved adapters passed independent recovery. [Measurements, provenance and curve](results/2026-12-02-training/)

**Measured transfer.** On twelve new functions the base, 065, whole-answer and correction-span arms solved 2, 4, 5, 5 respectively. [Paired scores and curves](results/2026-12-02-independent-transfer/)

**组合开发题错误回放。** 24 份原始输出在 CPU 上重新执行。[错误类型、预算与逐题结果](results/2026-12-02-composed-errors/)

**Measured development.** The prespecified span checkpoint solved 14/27 and 5/9 on the two function panels and missed the registered development gate. [Matched results and curves](results/2026-12-02-function-development/)
