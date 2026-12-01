# Five listener initializations: fixed and exact split results

Original fits 181119/181120 are rechecked archival results; 181121/181122/181123 are newly trained repetitions. All fits use the same 5,877 primary tasks, 1,468 blocks, native strict all-five endpoint, and 734/734 split design.

Calls include the original full acquisition bill. Wins and misses below refer to the 734 target blocks. Exact values average over every split mathematically using the original rank calculation; they are not additional training replicates. The fixed-batch miss count is not bounded by the marginal guarantee.

## risk / exact

| Fit | Cohort | Calls P / R | Target wins P / R | Misses P / R | Calls saved | Wins gained |
|---|---|---:|---:|---:|---:|---:|
| 181119 | original | 3718.102 / 3414.570 | 228.872 / 232.518 | 2.996 / 2.996 | 303.532 | 3.646 |
| 181120 | original | 3995.299 / 3523.985 | 229.082 / 236.597 | 2.996 / 2.996 | 471.314 | 7.515 |
| 181121 | new | 4149.328 / 3540.936 | 232.073 / 239.327 | 2.996 / 2.996 | 608.392 | 7.254 |
| 181122 | new | 4110.547 / 3580.386 | 229.088 / 233.495 | 2.996 / 2.996 | 530.161 | 4.407 |
| 181123 | new | 4093.030 / 3960.582 | 243.630 / 246.153 | 2.996 / 2.996 | 132.448 | 2.523 |

Across the five initializations: calls saved = 409.169 +/- 191.000; wins gained = 5.069 +/- 2.219 (mean +/- sample SD, ddof=1).

## risk / fixed

| Fit | Cohort | Calls P / R | Target wins P / R | Misses P / R | Calls saved | Wins gained |
|---|---|---:|---:|---:|---:|---:|
| 181119 | original | 3852 / 3396 | 246 / 251 | 1 / 1 | 456 | 5 |
| 181120 | original | 4003 / 3417 | 232 / 236 | 2 / 4 | 586 | 4 |
| 181121 | new | 4207 / 3254 | 232 / 238 | 2 / 7 | 953 | 6 |
| 181122 | new | 4176 / 3491 | 241 / 245 | 2 / 4 | 685 | 4 |
| 181123 | new | 3988 / 4003 | 254 / 258 | 6 / 3 | -15 | 4 |

Across the five initializations: calls saved = 533.000 +/- 356.562; wins gained = 4.600 +/- 0.894 (mean +/- sample SD, ddof=1).

## uniform / exact

| Fit | Cohort | Calls P / R | Target wins P / R | Misses P / R | Calls saved | Wins gained |
|---|---|---:|---:|---:|---:|---:|
| 181119 | original | 3926.496 / 3412.166 | 336.328 / 343.993 | 2.996 / 2.996 | 514.330 | 7.665 |
| 181120 | original | 4154.106 / 3597.003 | 336.217 / 341.939 | 2.996 / 2.996 | 557.103 | 5.722 |
| 181121 | new | 3893.176 / 3519.115 | 341.234 / 345.695 | 2.996 / 2.996 | 374.061 | 4.461 |
| 181122 | new | 4121.887 / 3555.922 | 340.055 / 347.746 | 2.996 / 2.996 | 565.965 | 7.691 |
| 181123 | new | 4008.861 / 3564.499 | 333.904 / 340.013 | 2.996 / 2.996 | 444.362 | 6.109 |

Across the five initializations: calls saved = 491.164 +/- 81.215; wins gained = 6.330 +/- 1.373 (mean +/- sample SD, ddof=1).

## uniform / fixed

| Fit | Cohort | Calls P / R | Target wins P / R | Misses P / R | Calls saved | Wins gained |
|---|---|---:|---:|---:|---:|---:|
| 181119 | original | 3983 / 3398 | 337 / 345 | 2 / 2 | 585 | 8 |
| 181120 | original | 4095 / 3409 | 334 / 338 | 4 / 4 | 686 | 4 |
| 181121 | new | 4024 / 3790 | 344 / 345 | 1 / 1 | 234 | 1 |
| 181122 | new | 4207 / 3409 | 337 / 341 | 2 / 4 | 798 | 4 |
| 181123 | new | 3923 / 3519 | 331 / 338 | 4 / 4 | 404 | 7 |

Across the five initializations: calls saved = 541.400 +/- 224.737; wins gained = 4.800 +/- 2.775 (mean +/- sample SD, ddof=1).

## JSON field paths

`fivefit_results.json`: `per_fit.<seed>.<risk|uniform>.<permanent|reentry>.<fixed|exact>` holds absolute cost/win/miss results; fixed fields are `full_calls`, `target_wins`, `misses`; exact fields are `full_calls`, `target_success`, `target_misses`. `full_wins` retains the full 5,877-task count in both cases.

`per_fit.<seed>.<entry>.difference.<kind>.full_calls_saved` and `.completions_gained` hold paired differences. `across_fit.<entry>.<kind>.<metric>.mean` and `.sd_across_seeds` hold the five-initialization mean and sample SD. `fivefit_compact_table.json` contains the direct five-row tables.
