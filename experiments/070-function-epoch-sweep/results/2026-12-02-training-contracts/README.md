# How do the archived repairs behave on more inputs?

We re-executed the five archived answers for each of eight familiar training prompts. Each answer faced the same 161 original cases and 623 supplemental cases. The eight prompts were chosen during the 069 training audit. The 070 epoch selection had already been fixed independently.

| Model | Original cases / 161 | Added cases / 623 | Fully solved specifications / 8 |
| --- | ---: | ---: | ---: |
| 065 | 93 | 266 | 0 |
| 069 | 122 | 412 | 0 |
| e1 | 120 | 312 | 0 |
| e2 | 116 | 428 | 1 |
| e4 | 104 | 447 | 2 |

All 40 responses were matched to the generation requests, token prefixes and served weights. Programs with identical bytes for the same prompt shared one native execution. One JavaScript contract also required that the input remain unchanged on added cases. The other JavaScript contract involving invalid expressions checked whether an error was thrown.

These tasks had already appeared in training. The counts describe behavior across new input values for those tasks. They do not estimate success on an unseen repository. The supplemental cases share eight specifications, so individual cases are not independent model trials.

Run `python3 experiments/070-function-epoch-sweep/check_training_contracts.py` from the repository root to reproduce the numerical summary. [Per-task receipts](contract-replay.csv) · [Source measurements](replay-audit.json) · [Chart](training-contracts.png)
