# Collecting function corrections from the 065 adapter

Experiment 066 solved 15 of 27 development functions against 16 for its parent, 065. We retained 065 to investigate where its own complete answers fail across a wider range of inputs and return types.

The registration fixes two training batches and their order. The first contains 59 licensed upstream tasks and four original tasks. The second adds nine original tasks. Each prompt receives one greedy answer with an 8,192-token input budget and a 512-token generation limit. Across both batches the reference implementations passed 788 native assertions before model sampling. The same prompts were sampled from 062 in experiment 064.

A candidate correction pairs a fully passing reference with an observed answer that finished below the token cap, passed at least one case and returned a wrong answer on another. Timeouts, truncations and runtime errors remain visible in the denominator. Older training tasks can reveal mistakes worth teaching. Estimates of improvement come from separate development tasks.

Run `python experiments/067-on-policy-function-corrections/report.py` at the repository root to verify the public registration. The per-pool designs record the data hashes, adapter hashes and inference budget. The release benchmark stays sealed throughout collection.

The independent development registration covers nine new functions in Python, JavaScript and C++17. All 45 reference assertions passed and all nine deliberately defective controls failed during CPU admission. The registered comparison evaluates the base, 065 and a prospective 067 adapter with identical prompts and budgets.

On the 72 training prompts, 065 solved 38 and produced ten complete partial-pass wrong answers. Twelve other responses were classified as runtime errors. Replaying those twelve on CPU reproduced the same failure reason and the same passing-assertion count on all twelve. Ten had finished below the token limit. These runtime errors were excluded from 067 training. [Paired collection](results/2026-12-01-collection/) · [Runtime replay](training-runtime-replay.json)

The 067 adapter took five updates on 15 preference pairs across 13 task families. Six prompts were new to DPO, eight reused an earlier DPO prompt with a different rejected answer or encoding, and one entire pair repeated. The saved adapter passed GPU reload and off-workstation tensor verification. [Training measurements and curve](results/2026-12-01-training/)

| Development functions passed | Base | 065 | 067 |
| --- | ---: | ---: | ---: |
| Existing 27 | 14 | 16 | 15 |
| Fresh 9 | 7 | 5 | 6 |

On the existing panel, 067 gained four tasks and lost five relative to 065. On the fresh panel it gained three and lost two. The comparison missed its prespecified promotion target, so 065 remains the research parent. The 067 independent final stayed sealed. [Paired results and curve](results/2026-12-01-function-development/) · [Matched request audit](development-receipt-audit.json) · [Promotion decision](development-decision.json)
