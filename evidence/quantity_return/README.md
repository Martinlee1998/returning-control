# Handback decisions in ALFWorld

Copy this directory anywhere. With Python and NumPy installed, run

```sh
python -B replay.py --output results.json
```

Omit `--output` for JSON on standard output. Tested with Python 3.12 and NumPy 2.5.5. No simulator, model, network or credentials are needed.

## What to inspect

The 577 calibration trials and development samples A (589) and B (575) informed the design. The prospective comparison uses 303 reserve trials across 98 previously seen rooms. Its two subsets, valid_train (200) and valid_seen (103), are descriptive.

| Reserve policy | Wins | New wins / lost wins vs REF | Qwen calls | Flash calls |
|---|---:|---:|---:|---:|
| REF | 144 | 0 / 0 | 6,929 | 1,989 |
| fixed | 208 | 65 / 1 | 4,993 | 1,803 |
| literal20 | 214 | 71 / 1 | 4,743 | 1,646 |
| demand | 219 | 76 / 1 | 4,541 | 1,623 |
| broad | 220 | 77 / 1 | 4,508 | 1,610 |

The rules and calibration cutoffs were frozen on 13 December 2026 at 18:47:22 UTC before the reserve instructions were opened. The prespecified comparison was demand against fixed. All four schedules keep REF until handback. At the first expert action, fixed accepts a compatible complete parse. Literal20 also accepts a compatible partial parse. Demand extends fixed when the held object confirms a partial parse or when a request specifies two items before any pickup attempt. Broad additionally accepts a plural or conjunction cue before any pickup attempt in a compatible partial parse. If no early offer occurred and no pickup was attempted, each schedule offers a handback at command 20 on a live task. A rejected offer keeps REF to the end.

Under `splits.reserve.paired`, demand won 11 trials that fixed lost and lost none that fixed won. The difference was 3.63 percentage points, with a 95% room bootstrap interval of 1.77 to 5.88. Against literal20 the counts were 10 and 5, with an interval of −0.69 to 4.33 points. The latter comparison remains inconclusive. Applying the same numerical K1 threshold to demand reduced its wins to 147. With separate calibration, literal20 lost 3 of 518 opportunities in B, above the 0.5% target.

The `changed_offers` section separates 24 trials on which demand introduced a handback from six on which it moved one forward from command 20. All eleven gains were in the first group, ten on two-object tasks. In eight of those ten the recorded branch forced to start at command 20 also won. Broad won one additional trial over demand with the same number of losses against REF.

## Scoring and accounting

- `cutoffs` recomputes 18 limits using all 511 eligible calibration trials. Only lost REF wins receive finite keys, ordered by the repeat flag then mean negative log probability over up to 32 tokens preceding the action choice. Public ordering prepends an evidence tier. The threshold is the second smallest key, from floor((511 + 1) / 200). `NO_LOSS` denotes an infinite cutoff, which occurs with zero or one finite loss. A key equal to the cutoff stays with REF.
- `splits.*.policies` contains REF and 50 schedules or controls. `original/own` uses separate calibration, `original/common` uses the K1 limit and `original/all` accepts every offer. The public ordering applies to clock and K20. The primary incremental contrast compares demand and fixed under original/own. The marginal loss for demand on the reserve is 1/267, or 0.375%. Conditional on eligible REF wins it is 1/109, or 0.917%. Gains never offset losses for this test.
- `paired` gives demand minus each comparator. Intervals use 5,000 paired room draws at fixed cutoffs. `delete_range` omits each room in turn. Both use proportions. `groups` gives family and reserve subset totals. `coverage` shuffles extra early offers within prior-pickup strata, preserving their counts. Its 5,000 simulations use separate random streams per sample and recalibrate each draw in own mode. Both simulations use seed 20261214.
- Each policy row estimates independent deployment, including prefix, probe and required compiler calls. Flash prices use integer billionths of a US dollar. Cold prices use 300 units per input token and 1,200 per output token. Cached costs use recorded estimates. Qwen computation and CPU nanoseconds are separate. Demand used more controller CPU time than fixed. Its reserve cached cost estimate also exceeded REF's.
- `calibration_plus_reserve` counts full calibration REF calls once, adds first translations and reviews needed by every offer before filtering, then adds deployment under own calibration. Fixed used 5,725 Flash and 17,830 Qwen calls. Demand used 5,602 and 17,378. For actions, count the full calibration reference once and add only the suffix after each proposed handback. Including deployment, demand required 25,095 actions and fixed required 24,824. The extra calibration work outweighed the deployment savings in steps.
- `recorded_physical` separately summarizes shared collection, including failed dispatches and unsettled upper bounds. Do not sum policy costs as experimental expenditure.

## Ledger

The calibration rows of the language array give input tokens, output tokens and estimated cached cost for each draft and review. The complete account adds only the stages each proposed continuation requires. For the other samples this array contains zeros because deployment is already charged in the usage array. The physical collection account includes responses gathered for alternative schedules.

`ledger.npz` contains numerical arrays for 2,044 trials. Room indices preserve grouping and sort order. Columns for task families, resource fields and methods follow the constants in `replay.py`. In `stop`, 0 keeps REF, 1 offers after the first expert command and 2 offers after command 20. The array `first` gives the command count at the first opportunity. The same three columns in `won` and `usage` give the full paths including their prefixes. A missing branch has verdict −1. A negative evidence tier indicates no eligible handback. All paths retain the native 40-command limit.

The initial fields are the parse tier, whether any take command was attempted (`taken`), and the first three `cues` columns (explicit quantity, confirmed possession for a partial parse, broader plural cue). The remaining columns indicate eligibility at command 20 and a take attempt by then. The replay selects early offers without using either later field. It rebuilds all 16 schedules, compares the offers and cutoffs to their archived values, then recalculates outcomes and resource totals. A separate native audit replayed all 758 test paths and 18,655 commands on a second machine. Replaying individual commands, reclassifying instructions and auditing provider receipts require the original source records, which are excluded from this numerical extract.
