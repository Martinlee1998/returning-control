# Frozen training-budget curve at 0.5% loss tolerance

**No tested budget meets the advancement criteria for an independent 800-task confirmation.** Across the five budgets, R with its own learned score had a higher projected marginal expert bill than the comparably trained P under all three acquisition schedules. Sharing P's score led to isolated favorable results under reference-first acquisition at 128 and 256 training tasks. Those results varied by fold and acquisition schedule, and their paired completion intervals include zero.

## Marginal results under the two own scores

Each result uses the same 736 development assessment tasks with 639 actionable decisions. All three acquisition procedures produce identical decisions and deployment calls. The last three columns give R minus P complete expert calls, using the observed calibration rate scaled to 800 tasks and the observed deployment rate scaled to 800 tasks.

| Training allocation | P / R handbacks | P / R native wins | P / R REF wins lost | P / R deployed receiver | P / R deployed expert | Full pairs | REF first | Prefix first |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 17 / 42 | 468 / 468 | 2 / 3 | 13,814 / 13,948 | 4,479 / 4,438 | +874 | +9 | +77 |
| 128 | 20 / 46 | 468 / 468 | 2 / 2 | 13,849 / 13,942 | 4,502 / 4,438 | +938 | +29 | +181 |
| 256 | 35 / 58 | 466 / 470 | 5 / 4 | 14,005 / 13,981 | 4,391 / 4,357 | +1,104 | +111 | +261 |
| 512 | 20 / 35 | 468 / 470 | 2 / 3 | 13,792 / 13,825 | 4,530 / 4,471 | +1,380 | +236 | +317 |
| 928 | 19 / 33 | 468 / 470 | 2 / 3 | 13,793 / 13,854 | 4,536 / 4,479 | +1,858 | +440 | +504 |

At 256 training tasks, own-score R gained four wins and used 34 fewer deployment expert calls. All four net wins came from one assessment band. Its reference-first complete expert premium in the observed folds was +209, +115 and +58 calls. At the pooled rates the corresponding 800/800 premium was 111 calls, with a descriptive break-even of 3,202 deployments. The 928 point reproduced both entire saved score vectors, the admissions, original wins and losses, and the complete full-pair bills exactly.

## Sharing P's score and fixing the admission set

Applying the R calibration rule to P's score separates the effect of a new cutoff from learning a new ordering. At 128 training tasks, this comparison produced 470 versus 468 wins and saved 46 deployment expert calls while adding 64 receiver calls. Its observed reference-first complete expert differences were +9, −13 and +3 calls over the three folds, with win differences +2, 0 and 0. At illustrative 800/800 rates, the complete expert delta was −26 and receiver delta +337. Prefix-first acquisition put the expert delta at +107. Removing the leading positive room left one extra win, and the fixed-cutoff room-bootstrap interval for the pooled win-rate difference was −0.38 to +0.92 percentage points.

At 256 training tasks, shared-score R won 467 versus 466 and saved 171 deployment expert calls while adding 275 receiver calls. Actual reference-first expert differences were −50, −47 and +11 with win differences +1, −1 and +1. The projected expert delta was −140 reference first and +254 prefix first. R lost eight REF wins and gained five REF failures, compared with five REF losses and one gain for P. The one-win advantage disappeared on removing the leading positive room, and the room interval was −1.09 to +1.27 points.

On **the identical P mask** at 128 and 256, R gained three and four wins for 17 and 53 additional deployment expert calls, respectively. With the leading positive room omitted, the gains were two and three wins. At 128 the gains comprised two rescued REF wins and one gained REF failure. At 256 they comprised four rescued REF wins. Neither mask had a spoil. These fixed-mask gains document recovery across rooms at these budgets, and their additional expert calls are separate from the shared-score admission changes.

Among secondary conditional comparisons, 256 own-score R won one more task and its projected reference-first expert bill was 36 calls lower. The completion gain disappears on removing the leading positive room, as does its one-win fixed-mask advantage. The secondary result does not satisfy the marginal advancement criterion.

## Costs and reproduction

The 64 original trigger-fit tasks anchor all five learning banks. Each added task follows the single frozen permutation. Same-capacity P and R heads fit on the same allocation at each size. All loss heads had both classes. The held-room fold sizes were 491/245, 490/246 and 491/245 for calibration/deployment. Eligible marginal calibration counts 428, 421 and 429 yield rank two. Conditional counts 255, 256 and 235 yield rank one. Scans recovered exactly the same first-loss cutoffs as full acquisition. Shared scalar-trigger receipts were deduplicated by role and task. REF-first sufficient training obtains the alternative only for actionable REF wins, and sufficient calibration inspects the fixed score order until it knows the kth loss. Prefix first applies to marginal risk only. All per-fold actual bills, both model roles, receiver and expert projections at 800, 5,000, 10,000 and 20,000 deployment sizes, and the five crossover/mask policies are in the numerical report.

Canonical REF on these 736 rows won 470 and used 13,704 receiver and 4,585 expert calls, including the common probe. Direct REF can omit the 639 optional diagnostic probes for 13,065 receiver calls, with the same wins and expert bill. Unfiltered P and R won 353 and 414 with 658 and 1,680 expert calls. The earlier unlearned native 800-task evaluation is separate. Its reference-first full bill was 10,973 expert calls for P and 10,997 for R, with two more marginal R wins. [Original sufficient acquisition](../acquisition/READOUT.md)

The pooled projections average the observed fold calibration charge per allocated slot and keep the observed deployment rate. A newly acquired 800-task calibration can change rank, scan length and the accepted set. All data here were already exposed during development. The bounded results support retaining the acquisition correction and stopping the budget search. No native outcomes or model calls were acquired.

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/learned_return_20261201/learning_budget.py` from the archived project root. [Frozen protocol](PROTOCOL.md) · [Numerical results](RESULTS.json.gz) · [Saved scores](FROZEN_SCORES.jsonl.gz)
