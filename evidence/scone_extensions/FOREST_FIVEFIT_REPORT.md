# Supplement: five listener fits under the original forest protocol

All policy choices use only the original five-fold OOF training procedure. Full calls include the common training bank, formal calibration labels, and deployment. Original two fits are archived; the three new fits use the same parameters. Exact expectations average splits conditional on each initialization. Sample SD uses five initializations, not the 10,000 split draws.

## raw

| Fit | Cohort | Selected P / R | Exact full calls P / R | Exact target wins P / R | Exact misses P / R | Calls saved | Wins gained |
|---|---|---|---:|---:|---:|---:|---:|
| 181119 | original | raw / raw | 4405.332 / 4164.757 | 237.806 / 240.464 | 3.661 / 3.661 | 240.575 | 2.658 |
| 181120 | original | raw / raw | 4690.559 / 4360.147 | 233.918 / 239.404 | 3.661 / 3.661 | 330.412 | 5.485 |
| 181121 | new | raw / raw | 4659.721 / 4311.499 | 241.539 / 245.605 | 3.656 / 3.656 | 348.222 | 4.066 |
| 181122 | new | raw / raw | 4871.793 / 4468.330 | 232.091 / 236.093 | 3.660 / 3.660 | 403.463 | 4.003 |
| 181123 | new | raw / raw | 4914.043 / 4758.620 | 255.129 / 257.544 | 3.661 / 3.661 | 155.422 | 2.415 |

Across-fit mean +/- sample SD: calls saved 295.619 +/- 97.843; wins gained 3.725 +/- 1.240.

## failure

| Fit | Cohort | Selected P / R | Exact full calls P / R | Exact target wins P / R | Exact misses P / R | Calls saved | Wins gained |
|---|---|---|---:|---:|---:|---:|---:|
| 181119 | original | failure / failure | 4638.701 / 4536.760 | 238.218 / 239.248 | 3.661 / 3.661 | 101.941 | 1.030 |
| 181120 | original | failure / failure | 4778.184 / 4616.597 | 236.449 / 238.118 | 3.661 / 3.661 | 161.587 | 1.669 |
| 181121 | new | failure / failure | 4755.238 / 4581.741 | 242.405 / 244.852 | 3.656 / 3.656 | 173.498 | 2.447 |
| 181122 | new | failure / failure | 4875.781 / 4701.229 | 236.385 / 236.825 | 3.660 / 3.660 | 174.553 | 0.440 |
| 181123 | new | failure / failure | 5023.644 / 4828.726 | 255.418 / 256.772 | 3.661 / 3.661 | 194.918 | 1.353 |

Across-fit mean +/- sample SD: calls saved 161.299 +/- 35.278; wins gained 1.388 +/- 0.746.

## rescue

| Fit | Cohort | Selected P / R | Exact full calls P / R | Exact target wins P / R | Exact misses P / R | Calls saved | Wins gained |
|---|---|---|---:|---:|---:|---:|---:|
| 181119 | original | rescue / rescue | 4440.328 / 4341.463 | 234.965 / 236.098 | 3.661 / 3.661 | 98.865 | 1.133 |
| 181120 | original | rescue / rescue | 4820.632 / 4675.156 | 234.446 / 235.684 | 3.661 / 3.661 | 145.476 | 1.238 |
| 181121 | new | rescue / rescue | 4630.609 / 4676.143 | 239.051 / 238.433 | 3.656 / 3.656 | -45.534 | -0.618 |
| 181122 | new | rescue / rescue | 4720.169 / 4528.056 | 235.491 / 236.270 | 3.660 / 3.660 | 192.113 | 0.779 |
| 181123 | new | rescue / rescue | 4794.461 / 4619.831 | 256.672 / 258.379 | 3.661 / 3.661 | 174.630 | 1.708 |

Across-fit mean +/- sample SD: calls saved 113.110 +/- 95.452; wins gained 0.848 +/- 0.884.

## selected

| Fit | Cohort | Selected P / R | Exact full calls P / R | Exact target wins P / R | Exact misses P / R | Calls saved | Wins gained |
|---|---|---|---:|---:|---:|---:|---:|
| 181119 | original | raw / raw | 4405.332 / 4164.757 | 237.806 / 240.464 | 3.661 / 3.661 | 240.575 | 2.658 |
| 181120 | original | rescue / raw | 4820.632 / 4360.147 | 234.446 / 239.404 | 3.661 / 3.661 | 460.485 | 4.957 |
| 181121 | new | failure / failure | 4755.238 / 4581.741 | 242.405 / 244.852 | 3.656 / 3.656 | 173.498 | 2.447 |
| 181122 | new | rescue / raw | 4720.169 / 4468.330 | 235.491 / 236.093 | 3.660 / 3.660 | 251.839 | 0.603 |
| 181123 | new | rescue / raw | 4794.461 / 4758.620 | 256.672 / 257.544 | 3.661 / 3.661 | 35.841 | 0.872 |

Across-fit mean +/- sample SD: calls saved 232.448 +/- 153.763; wins gained 2.307 +/- 1.742.

JSON: `forest_fivefit_results.json -> per_fit.<seed>.<candidate>.<policy>.<fixed|exact|split_mc_mean>` and `across_fit.<candidate>.<metric>.<mean|sample_sd>`. These are supplementary repeated training results; original main figures and the primary raw-score 734/734 comparison are unchanged.
