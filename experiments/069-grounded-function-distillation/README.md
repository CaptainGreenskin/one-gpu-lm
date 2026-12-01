# Distilling executable corrections into one-turn answers

Experiment 068 recovered two working solutions when the 065 adapter saw a real failure. It copied its original program on the other five tasks. Experiment 069 returns to those five training failures and twenty verified wrong answers. The teacher sees the specification, an observed failing input, the expected return, and the previous outcome. When an originally passing case exists, it also sees that example. It writes a fresh solution. The private extra probes are hidden.

Seven training contracts specify a selected operation or an output layout that the upstream prose left open. We record these as clarified prompts. A standalone student receives the specification, including any registered contract clarification. It gets no previous implementation, example outputs, or failure messages added by the teacher procedure. The observed difference in information between collection and deployment is part of the distillation method.

A full native pass below the 512-token generation cap admits a teacher target. Each fallback also goes through the native executor. Training mixes admitted one-turn functions with executed repository actions under a frozen schedule. Development compares one greedy call per function using the same input and output caps for base, 065 and the candidate. The candidate must improve on 065 across the original 27 tasks and match both controls on the separate nine-task panel before repository development. The existing repository and final release criteria apply.

The [collection registration](collection-design.json) fixes the model, adapter, source hash, tests and teacher rules. [The prompt builder](prompts.py) can be reused on separately licensed training examples.

**Measured training.** 065 produced 12/25 complete repairs on the counterexample-conditioned training prompts. The student trained on 48 plain function requests and 16 distinct repository actions. The saved adapter reload and off-workstation tensor checks passed. [Training curve and native scores](results/2026-12-01-training/)

**Measured development.** Base, 065 and 069 solved 14, 16 and 13 of the existing 27 functions and 7, 5 and 4 of the separately frozen nine functions. 069 missed its prespecified function promotion target. [Matched results and curve](results/2026-12-01-function-development/)

A supplemental C++ reference check found a limitation in one of the 21 new targets after the optimizer schedule was frozen. A sliding-window reference passed its ten registered cases. Its intermediate signed subtraction overflowed on three additional 64-bit boundary cases under the Linux undefined-behavior sanitizer. Widening the accumulator and its subtraction passed all thirteen cases. We retained that correction for future training. The registered 069 run used the original reference. [Supplemental check and both source hashes](training-reference-audit.json)

We extended the check to all seven newly authored C++ references, covering 70 registered and 27 supplemental cases. The registered programs passed all 70 original cases and 21 of the 27 additional cases. Three other boundary failures came from a scheduling reference that subtracted a deadline before checking whether lateness contributed to the result. The finish times and expected outputs were representable. The two corrected references and five original references passed all 97 cases under the sanitizer. Both corrections apply to future training. [Counts and target hashes](supplemental-cpp-audit.json)

If 069 misses the function development gate, a registered diagnostic checks how many previously failed training functions it learned. Exactly 20 of the 48 training prompts already have a matching plain-prompt 065 response. We reuse those 20 responses, generate one 069 response per prompt and replay both on the same 312 assertions. Success on these selected training examples measures learning on familiar requests. The 36 development functions measure transfer. [Training diagnostic design](training-fit-design.json)

**Measured training fit.** The parent solved 0/20 of these previously failed training functions, and 069 solved 3/20 on the same plain prompts. The number of passing assertions moved from 120 to 154 out of 312. 6 extracted programs were identical. [Paired training replays and curve](results/2026-12-02-training-fit/)

On new inputs for all three historical training successes, 069 passed 2/3 complete specifications. A shrinking JavaScript output accounted for 18 missed cases. [Contract checks and single-line replay](results/2026-12-02-training-contracts/)

Seven partial 069 answers were corrected and replayed. All seven repairs passed the original and additional cases. [Verified training-pair bank and reference-data correction](results/2026-12-02-verified-repair-pairs/)
