# SCONE entry allocation by block size

The same 5,877 tasks and the same two fitted listeners are used throughout. Among the 5,872 tasks in complete original four-task blocks, sort each block by task ID and split into adjacent pairs for B2. B4 retains the original blocks. For B8, merge consecutive original blocks in block-ID order within each domain. The five tasks from original incomplete blocks contribute their unaided outcomes throughout. The construction uses only IDs, and the eligible-recipient sets use the original availability of two candidate actions.

Each paid call is a third-step consultation. The original strict 0.25 gap rule chooses between the listener action and its alternative, then the listener completes steps four and five without another consultation. A rescue changes native all-five failure to success, and a spoil changes success to failure. All eligible recipients have measured outcomes for both immediate-return continuations. Fractional counts are exact expectations rounded for display.

## One call per eligible block

| Fit | Block size | Calls | Risk completions | Uniform completions | Risk rescues / spoils | Uniform rescues / spoils |
|---|---:|---:|---:|---:|---:|---:|
| 181119 | 2 | 2,936 | 2,638 | 2,607.500 | 67 / 34 | 41.000 / 38.500 |
| 181119 | 4 | 1,468 | 2,638 | 2,606.583 | 52 / 19 | 20.500 / 18.917 |
| 181119 | 8 | 734 | 2,633 | 2,605.839 | 35 / 7 | 10.250 / 9.411 |
| 181120 | 2 | 2,936 | 2,670 | 2,642.000 | 65 / 33 | 39.000 / 35.000 |
| 181120 | 4 | 1,468 | 2,668 | 2,640.167 | 50 / 20 | 19.583 / 17.417 |
| 181120 | 8 | 734 | 2,664 | 2,639.155 | 37 / 11 | 9.839 / 8.685 |

B4 exactly reproduces the original risk counts and the exact uniform expectations of 31,279/12 and 15,841/6 completions. The unaided counts are 2,605 and 2,638. Per-block results combine granularity and budget changes.

## Fixed 1,468 calls

For B2, select eligible pairs uniformly without replacement within each domain, then consult either the highest-risk or a uniformly chosen member. Quotas are 376 Alchemy, 560 Scene and 532 Tangram. There are 752, 1,120 and 1,064 eligible pairs, respectively, so each pair has inclusion probability 1/2. For B8, consult the two highest-risk eligible tasks or sample two distinct eligible tasks uniformly from each merged block. Every B8 block can supply two eligible tasks. B4 retains one call per original block. Both allocations attain each domain quota exactly. Risk ties use task ID.

| Fit | Block size | Risk completions | Uniform completions | Risk rescues / spoils | Uniform rescues / spoils |
|---|---:|---:|---:|---:|---:|
| 181119 | 2 | 2,621.500 | 2,606.250 | 33.5 / 17.0 | 20.500 / 19.250 |
| 181119 | 4 | 2,638.000 | 2,606.583 | 52.0 / 19.0 | 20.500 / 18.917 |
| 181119 | 8 | 2,639.000 | 2,606.679 | 53.0 / 19.0 | 20.500 / 18.821 |
| 181120 | 2 | 2,654.000 | 2,640.000 | 32.5 / 16.5 | 19.500 / 17.500 |
| 181120 | 4 | 2,668.000 | 2,640.167 | 50.0 / 20.0 | 19.583 / 17.417 |
| 181120 | 8 | 2,676.000 | 2,640.310 | 54.0 / 16.0 | 19.679 / 17.369 |

At equal cost, risk allocation improves pooled completions over exact uniform allocation in every cell. B8 improves pooled risk completions over B4 by one and eight, while B2 loses 16.5 and 14 relative to B4. The corresponding risk-minus-uniform gains remain positive in every domain, with different magnitudes. For example, the gain in Alchemy decreases from 6.5 to 5.5 for B4 to B8 on fit 181119. This fixed nested construction estimates sensitivity to the stated allocations on these listeners.

## Suffix evidence coverage

The archive contains all four later consultation schedules only for the union of the original risk and fixed-uniform rosters, covering 2,541/2,590 eligible tasks. At the fixed budget, the selected or expected counts of recipients with all four later schedules are as follows.

| Block size | 181119 risk / uniform | 181120 risk / uniform |
|---|---:|---:|
| 2 | 904.5 / 639.000 | 928 / 652.250 |
| 4 | 1,468 / 638.500 | 1,468 / 653.167 |
| 8 | 1,234 / 638.071 | 1,231 / 652.393 |

These coverage gaps affect any extension to calibrated return and re-entry. The reported immediate-return outcomes are complete for every eligible recipient. Later branch acquisition and new calibration would be required to evaluate those policies under the changed entry allocations.

The accompanying JSON gives the domain-level and pooled results, exact fractional expectations, and suffix coverage for both designs. A separate direct enumeration of eligible recipient subsets agreed on all 216 domain-level call, rescue and spoil counts. Run `python -B evidence/reproduce.py` from the repository root to verify the numeric results.
