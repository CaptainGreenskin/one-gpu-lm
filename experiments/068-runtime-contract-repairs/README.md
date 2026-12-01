# Can a native error message help a 27B model repair its own code?

The 065 adapter produced twelve reproducible runtime failures on two **training** pools. We replayed each original program against every original case. Seven complete drafts had both a usable task contract and an identifiable failure. Two drafts reached the generation cap, two specifications requested both encoding and decoding without choosing an operation, and one omitted the names of fields inside a nested object.

For each of the seven retained tasks, 065 gets its original prompt and its own original code back. In **review**, it is asked to correct the implementation. In **feedback**, it also gets the JSON input from the first failing execution and one observed diagnostic. Both arms use one greedy completion with an 8,192-token input cap and a 512-token output cap. Arm order alternates across tasks. The first attempt is shared. Actual input lengths can differ.

Both answers face the same 66 original cases and 42 newly authored probes, six per task. Each program is scored on its own cases. The new inputs stay hidden from the model. An independently edited repair and the pinned reference are run on the same cases before collection. The primary outcome is how many tasks pass **every** original and additional case. Paired gains and losses, capped answers, and retention of previously correct cases are reported separately. These seven previously failed training tasks measure recovery when given a second attempt. Deployment quality still requires independent development and final evaluations.

The [frozen design](collection-design.json) records the base revision, adapter hashes, input digest, arm definitions and budgets. [feedback.py](feedback.py) constructs both requests. Run `python report.py` in this directory to check the design and any published anonymous results. The private execution record includes source and request hashes for each draft.

## Measured recovery

| Second attempt | Fully repaired tasks | Original cases passed | New probes passed | Exact copies of the first draft |
| --- | ---: | ---: | ---: | ---: |
| Review the existing code | 0/7 | 41/66 | 15/42 | 7/7 |
| Review with one real failure | 2/7 | 44/66 | 19/42 | 5/7 |

Feedback led to a working change for a zero step and for an empty matrix. Both arms retained all 41 originally passing cases. On the other five tasks, the model returned the exact extracted code from its first attempt in both arms. All seven pairs had distinct verified model-input prefixes. Neither arm hit the output cap. The fourteen second attempts took eight minutes including model loading and native scoring. Five tasks used Python and two used JavaScript. [Per-attempt scores](results/2026-12-01/attempts.csv) · [Draft comparisons](results/2026-12-01/draft-comparison.csv) · [Execution audit](results/2026-12-01/execution-audit.json)

![Paired native test pass fractions for each of the seven training tasks and cumulative complete repairs by generated answer length](results/2026-12-01/paired-recovery.png)

The two successful programs were replayed as answers to their original single-turn prompts. Both passed the additional probes and all their original tests, 36 case executions in total. The original inference token prefixes matched, and both targets fit in the serving budget. The two prompts were previously used for collection and were absent from the optimized 065 and 067 DPO pairs. This is a training-data result. Weight updates, independent final access and parameter publication all remained at zero. [One-turn intake](results/2026-12-01/distillation-intake.json)
