# How many passes help a coding adapter learn its corrections?

In experiment 069 the student repaired three of twenty familiar errors under the same plain prompts. On 36 development functions it solved seventeen, compared with twenty-one for its parent. Experiment 070 varies how often the student sees its supervised answers and measures learning on both familiar and unseen requests.

Three independent 27B LoRA runs start from the same restored 065 adapter and use the same seed, optimizer, learning rate and order. Each epoch covers 48 distinct functions and 16 distinct repository actions. All arms use the two corrected C++ programs and 637 native assertions. The runs last 1, 2 and 4 epochs, respectively. GPU measurements include the cost of repeating the shorter prefixes.

Eighteen newly authored calibration functions span Python, JavaScript and C++17. Each complete reference passed its cases and each deliberately defective implementation failed during CPU admission. Base, 065 and the three epoch counts receive one greedy call per calibration prompt. We measure acquisition separately on the same twenty historical training errors as 069. An original 065 request may be reused when its prompt payload, token prefix and model identity match.

The checkpoint with the most complete calibration functions advances. Ties use the total number of passing assertions and then the earliest epoch. Only that checkpoint proceeds to the established 27+9 function development comparison. The original repository and official final criteria govern release.

From the repository root, run `python3 experiments/070-function-epoch-sweep/report.py` to check the protocol and available measurements. [Design and budgets](design.json) · [Native training registration](training-registration.json) · [Reused training diagnostic](../069-grounded-function-distillation/results/2026-12-02-training-fit/)
