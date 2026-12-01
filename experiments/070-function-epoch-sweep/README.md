# How many passes help a coding adapter learn its corrections?

In experiment 069 the student repaired three of twenty familiar errors under the same plain prompts. On 36 development functions it solved seventeen, compared with twenty-one for its parent. Experiment 070 varies how often the student sees its supervised answers and measures learning on both familiar and unseen requests.

Three independent 27B LoRA runs start from the same restored 065 adapter and use the same seed, optimizer, learning rate and order. Each epoch covers 48 distinct functions and 16 distinct repository actions. All arms use the two corrected C++ programs and 637 native assertions. The runs last 1, 2 and 4 epochs, respectively. GPU measurements include the cost of repeating the shorter prefixes.

Eighteen newly authored calibration functions span Python, JavaScript and C++17. Each complete reference passed its cases and each deliberately defective implementation failed during CPU admission. Base, 065 and the three epoch counts receive one greedy call per calibration prompt. We measure acquisition separately on the same twenty historical training errors as 069. An original 065 request may be reused when its prompt payload, token prefix and model identity match.

The checkpoint with the most complete calibration functions advances. Ties use the total number of passing assertions and then the earliest epoch. Only that checkpoint proceeds to the established 27+9 function development comparison. The original repository and official final criteria govern release.

All three runs use one training seed. On the shared first 64 records, the largest absolute difference in per-record loss between the one- and four-epoch runs was 0.00608. On the first 128 records it was 0.00582 between the two- and four-epoch runs. Each fully solved calibration function moves the selection score by 5.6 percentage points. [Shared training prefixes](results/2026-12-02-training/common-prefix.json)

From the repository root, run `python3 experiments/070-function-epoch-sweep/report.py` to check the protocol and available measurements. [Design and budgets](design.json) · [Native training registration](training-registration.json) · [Reused training diagnostic](../069-grounded-function-distillation/results/2026-12-02-training-fit/)

**Measured training.** The three corrected-data runs completed 16, 32 and 64 optimizer steps. The combined measured training-loop time was 10.90 minutes. All three saved adapters passed an independent tensor restore. [Training curves and costs](results/2026-12-02-training/)

A post-training reference audit found that one Python target changed literal underscores and dropped trailing tab characters. It passed 18/18 original cases and 22/72 added cases. All three frozen runs used that recorded target. The future correction passed 72/72 added cases. [Native replay and archive hashes](../069-grounded-function-distillation/results/2026-12-02-verified-repair-pairs/transpose-source-audit.json)

On eight familiar training specifications, the 1-, 2- and 4-epoch answers passed 312, 428 and 447 of 623 supplemental cases. On the original 161 cases, the same answers passed 120, 116 and 104. This retrospective comparison reused 40 archived responses across five models. It shows how sensitive an apparent gain can be to the inputs used for grading. [Per-model counts, execution receipts and chart](results/2026-12-02-training-contracts/)

**Measured sweep.** On the 18 calibration functions, base, 065 and the 1-, 2- and 4-epoch adapters solved 11, 11, 11, 8, 11, respectively. Training-error acquisition was 0, 2, 3, 4 of 20. The registered rule selected 1 epoch(s). [Paired results, costs and curves](results/2026-12-02-epoch-comparison/)

**Measured development.** Base, 065 and the selected 070 checkpoint solved 14, 16 and 14 of the existing 27 functions and 7, 5 and 4 of the separate nine. The candidate missed the prespecified function gate. [Paired downstream results](results/2026-12-02-function-development/)
