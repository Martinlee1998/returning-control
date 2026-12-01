# Main-study margin sensitivity: original risk roster

All four margins were frozen before their return results were calculated. Native candidates and histories were actually executed; original labels, scores, primary tasks and strict success definitions remain unchanged. This retrospective sensitivity analysis does not replace the primary 0.25 margin. Uniform entry is outside its scope.

## exact 734/734

| Margin | Fit | Full calls P / R | Target wins P / R | Misses P / R | Calls saved | Wins gained |
|---:|---|---:|---:|---:|---:|---:|
| 0.10 | 181119 | 3986.998 / 3812.563 | 225.828 / 231.482 | 2.996 / 2.996 | 174.435 | 5.655 |
| 0.10 | 181120 | 4096.169 / 3629.307 | 225.876 / 236.969 | 2.996 / 2.996 | 466.862 | 11.093 |
| 0.25 | 181119 | 3718.102 / 3414.570 | 228.872 / 232.518 | 2.996 / 2.996 | 303.532 | 3.646 |
| 0.25 | 181120 | 3995.299 / 3523.985 | 229.082 / 236.597 | 2.996 / 2.996 | 471.314 | 7.515 |
| 0.50 | 181119 | 3723.066 / 3388.513 | 221.018 / 222.135 | 2.996 / 2.996 | 334.554 | 1.118 |
| 0.50 | 181120 | 3827.875 / 3328.849 | 221.633 / 224.987 | 2.994 / 2.994 | 499.026 | 3.353 |
| 1.00 | 181119 | 3053.437 / 3024.294 | 208.641 / 208.735 | 2.702 / 2.702 | 29.142 | 0.094 |
| 1.00 | 181120 | 2927.000 / 2929.000 | 214.500 / 214.500 | 1.000 / 1.000 | -2.000 | 0.000 |

| Margin | Equal-fit mean calls saved | Equal-fit mean wins gained |
|---:|---:|---:|
| 0.10 | 320.648 | 8.374 |
| 0.25 | 387.423 | 5.581 |
| 0.50 | 416.790 | 2.235 |
| 1.00 | 13.571 | 0.047 |

## fixed 734/734

| Margin | Fit | Full calls P / R | Target wins P / R | Misses P / R | Calls saved | Wins gained |
|---:|---|---:|---:|---:|---:|---:|
| 0.10 | 181119 | 3954.000 / 3925.000 | 246.000 / 249.000 | 2.000 / 1.000 | 29.000 | 3.000 |
| 0.10 | 181120 | 4051.000 / 3474.000 | 223.000 / 234.000 | 3.000 / 4.000 | 577.000 | 11.000 |
| 0.25 | 181119 | 3852.000 / 3396.000 | 246.000 / 251.000 | 1.000 / 1.000 | 456.000 | 5.000 |
| 0.25 | 181120 | 4003.000 / 3417.000 | 232.000 / 236.000 | 2.000 / 4.000 | 586.000 | 4.000 |
| 0.50 | 181119 | 3760.000 / 3374.000 | 239.000 / 241.000 | 2.000 / 1.000 | 386.000 | 2.000 |
| 0.50 | 181120 | 4015.000 / 3196.000 | 223.000 / 224.000 | 1.000 / 3.000 | 819.000 | 1.000 |
| 1.00 | 181119 | 2950.000 / 2966.000 | 222.000 / 222.000 | 3.000 / 3.000 | -16.000 | 0.000 |
| 1.00 | 181120 | 2922.000 / 2926.000 | 218.000 / 218.000 | 0.000 / 0.000 | -4.000 | 0.000 |

| Margin | Equal-fit mean calls saved | Equal-fit mean wins gained |
|---:|---:|---:|
| 0.10 | 303.000 | 7.000 |
| 0.25 | 521.000 | 4.500 |
| 0.50 | 602.500 | 1.500 |
| 1.00 | -10.000 | 0.000 |

The full bill preserves the main experiment: 1,468 initial consultations plus calibration acquisition and deployment follow-ups. New physical scorer forwards are separately recorded as experimental acquisition costs. Exact split averages condition on each fixed listener and consultation margin; a particular deployment batch may have more misses.

At margin 1.00, the advantage nearly disappears. In the fixed split, fit 181119 uses 15 additional deployment calls and one additional calibration call under R, while fit 181120 has identical zero-call deployment policies and four extra calibration acquisition calls under R. The latter fit's exact -2-call contrast also comes entirely from calibration acquisition, with identical deployment calls and wins. These acquisition differences are not intrinsic deployment costs of an identical policy.

JSON: `MARGIN_RESULTS.json -> per_margin.<margin>.per_fit.<seed>.<permanent|reentry>.<fixed|exact>`; paired contrasts under `.difference`; equal-fit means under `per_margin.<margin>.equal_fit_mean.<fixed|exact>`. All four margins are reported without selecting a replacement primary margin.
