# ALFWorld tolerance and family comparisons

The evaluation roster contains 800 tasks. The common 64-task fitting bank used 3,403 receiver calls and 497 expert calls. Calibration calls are the union of the reference and the arm used to learn the cutoff. Matched totals add fitting, calibration and deployment calls.

## Tolerance comparisons

The marginal denominator includes actionable handbacks. The conditional denominator retains reference wins among those handbacks. Each row deploys its own calibrated cutoff. The JSON also includes both transferred cutoffs and the all-entered analysis.

| Tolerance | Denominator | Policy | Calibration n | Rank | Handbacks | Wins | Losses | Calibration receiver / expert | Deployment receiver / expert | Matched receiver / expert |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25% | Marginal | PERM | 728 | 1 | 6 | 443 | 3 | 34287 / 5337 | 17011 / 5294 | 54701 / 11128 |
| 0.25% | Marginal | REENTRY | 728 | 1 | 21 | 441 | 5 | 31377 / 6224 | 17201 / 5231 | 51981 / 11952 |
| 0.25% | Conditional | PERM | 387 | 0 | 0 | 446 | 0 | 34287 / 5337 | 16938 / 5326 | 54628 / 11160 |
| 0.25% | Conditional | REENTRY | 387 | 0 | 0 | 446 | 0 | 31377 / 6224 | 16938 / 5326 | 51718 / 12047 |
| 0.5% | Marginal | PERM | 728 | 3 | 21 | 439 | 7 | 34287 / 5337 | 17292 / 5208 | 54982 / 11042 |
| 0.5% | Marginal | REENTRY | 728 | 3 | 23 | 441 | 5 | 31377 / 6224 | 17209 / 5222 | 51989 / 11943 |
| 0.5% | Conditional | PERM | 387 | 1 | 6 | 443 | 3 | 34287 / 5337 | 17011 / 5294 | 54701 / 11128 |
| 0.5% | Conditional | REENTRY | 387 | 1 | 21 | 441 | 5 | 31377 / 6224 | 17201 / 5231 | 51981 / 11952 |
| 1% | Marginal | PERM | 728 | 7 | 25 | 439 | 7 | 34287 / 5337 | 17311 / 5185 | 55001 / 11019 |
| 1% | Marginal | REENTRY | 728 | 7 | 34 | 438 | 8 | 31377 / 6224 | 17323 / 5174 | 52103 / 11895 |
| 1% | Conditional | PERM | 387 | 3 | 21 | 439 | 7 | 34287 / 5337 | 17292 / 5208 | 54982 / 11042 |
| 1% | Conditional | REENTRY | 387 | 3 | 23 | 441 | 5 | 31377 / 6224 | 17209 / 5222 | 51989 / 11943 |

At conditional 0.25%, rank zero assigned REF to both policies. The table shows the actual matched acquisition design. Restricting calibration queries to the reference once this constant rule suffices gives the same 5,337 calibration expert calls for either policy.

## Evaluation by task family at 0.5%

Each policy cell gives wins, losses of a reference win, receiver calls and expert calls, in that order. REF wins among actionable tasks provide the conditional evaluation denominator. The full reference-win count is the first number in the REF column. Cutoffs are global across families.

| Family | Tasks | Actionable | Actionable REF wins | REF | Marginal PERM | Marginal REENTRY | Conditional PERM | Conditional REENTRY | Receiver-only | Expert-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Examine in light | 75 | 63 | 35 | 47 / 0 / 1314 / 423 | 46 / 1 / 1357 / 409 | 47 / 0 / 1322 / 417 | 46 / 1 / 1320 / 416 | 47 / 0 / 1322 / 417 | 24 / 25 / 2438 / 0 | 72 / 0 / 0 / 1050 |
| Simple placement | 176 | 132 | 101 | 145 / 0 / 2527 / 879 | 145 / 0 / 2530 / 874 | 145 / 0 / 2532 / 871 | 145 / 0 / 2528 / 877 | 145 / 0 / 2530 / 874 | 136 / 15 / 3599 / 0 | 171 / 1 / 0 / 2312 |
| Clean and place | 147 | 141 | 64 | 70 / 0 / 3392 / 1011 | 68 / 2 / 3456 / 991 | 69 / 1 / 3434 / 988 | 68 / 2 / 3450 / 998 | 69 / 1 / 3428 / 994 | 31 / 44 / 5121 / 0 | 101 / 6 / 0 / 3303 |
| Cool and place | 116 | 116 | 51 | 51 / 0 / 3002 / 883 | 51 / 0 / 3016 / 866 | 51 / 0 / 3016 / 866 | 51 / 0 / 3010 / 873 | 51 / 0 / 3016 / 866 | 32 / 23 / 4137 / 0 | 74 / 9 / 0 / 3219 |
| Heat and place | 110 | 107 | 47 | 50 / 0 / 2608 / 785 | 50 / 0 / 2612 / 780 | 50 / 0 / 2610 / 783 | 50 / 0 / 2608 / 785 | 50 / 0 / 2610 / 783 | 20 / 35 / 3952 / 0 | 72 / 8 / 0 / 2922 |
| Place two objects | 176 | 176 | 83 | 83 / 0 / 4095 / 1345 | 79 / 4 / 4321 / 1288 | 79 / 4 / 4295 / 1297 | 83 / 0 / 4095 / 1345 | 79 / 4 / 4295 / 1297 | 49 / 43 / 6384 / 0 | 160 / 2 / 0 / 3616 |
