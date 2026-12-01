# Conditional reference-success calibration: revision analysis

2026-11-30. Read-only replay of archived native five-state outcomes. No task, label, success criterion, expert margin, or trained listener was changed. This is a retrospective sensitivity analysis, not new independent benchmark evidence.

## Fixed designated 734-block deployment

| Design | Listener | n_s | k | P/R full calls | P/R later deployment calls | P/R deployment wins | P/R misses |
|---|---|---:|---:|---|---|---|---|
| original_734_734 | 181119 | 208 | 1 | 4020/3968 | 1092/1020 | 244/247 | 0/0 |
| original_734_734 | 181120 | 229 | 1 | 4336/3770 | 1414/826 | 229/233 | 0/2 |
| train334_cal400_target734 | 181119 | 119 | 0 | 5197/5206 | 1465/1465 | 239/239 | 0/0 |
| train334_cal400_target734 | 181120 | 130 | 0 | 5198/5211 | 1464/1464 | 229/229 | 0/0 |

P = permanent return; R = re-entry. The 334/400/734 raw row includes the common learned-model training bank. Failure and rescue rankings yield identical rank-zero deployment behavior; their old calibration acquisition bills differ, as recorded in the JSON.

## Shared random splits, conditional on the two already fitted listeners

10,000 splits use the original registered random seeds. These are Monte Carlo split averages, not exact finite-population expectations, new training seeds, or independent new tasks.

| Design | Listener | Mean n_s (observed range) | Rank-zero draws | P/R mean full calls | P/R mean deployment wins | P/R mean misses |
|---|---|---|---:|---|---|---|
| original_734_734 | 181119 | 223.392 (190–260) | 23/10000 | 3988.054/3818.563 | 226.624/230.746 | 0.974/1.007 |
| original_734_734 | 181120 | 228.918 (195–269) | 3/10000 | 4276.577/3909.564 | 228.428/233.499 | 1.018/1.004 |
| train334_cal400_target734 | 181119 | 126.272 (101–154) | 10000/10000 | 5197.000/5206.897 | 231.728/231.728 | 0.000/0.000 |
| train334_cal400_target734 | 181120 | 126.567 (92–156) | 10000/10000 | 5198.000/5212.832 | 232.433/232.433 | 0.000/0.000 |

Equal-fit mean: full calls saved 268.2522 (Monte Carlo SE 1.4529); deployment completions gained 4.5965 (Monte Carlo SE 0.0157). Fixed-split equal-fit differences are 309 calls saved and 3.5 completions gained. The fixed split and randomized split mean are different estimands.

Across the two fitted listeners separately, mean savings are 169.4912 and 367.0132 calls, and gains are 4.1221 and 5.0710 completions. With only two listener initializations these numbers do not estimate a reliable across-training confidence interval.

## Rank-zero cost accounting

All 10,000 sampled 400-block formal-calibration splits had rank zero. This does not assert that every mathematically possible subset has rank zero. At rank zero both return policies retain the same continued-consultation reference, with zero misses. Once reference outcomes determine rank zero, neither method needs alternate calibration branches. Applying this optimization identically to P and R gives:

| Account | Listener 181119, P=R | Listener 181120, P=R | Equal-fit mean |
|---|---:|---:|---:|
| Retain common 334-block learned training bank | 5197 | 5198 | 5197.5 |
| Standalone constant reference policy; omit unnecessary learning bank | 4393 | 4386 | 4389.5 |

The standalone deductions are the documented 804 and 812 extra training calls. Under the historical fixed branch-acquisition protocol, re-entry is charged extra measured branches even when its rank-zero deployed policy cannot use them. Those retrospective acquisition premiums are not an inherent policy cost or evidence that the identical deployed policy is worse.

## Guarantee and interpretation

Within the reference-success subgroup, n_s is random under block sampling. Conditional on the realized subgroup sample size and exchangeability of calibration/target successful-reference blocks, the rank construction bounds a fresh subgroup member’s first-loss probability by k/(n_s+1), at most 0.5%; rank zero retains the reference. It does not bound every realized deployment miss fraction. The finite-pool experiments condition on already fitted listeners/rankings and cannot establish generalization across retraining.

## Four-arm ordering diagnostics

The JSON reports all 16 [none,four-only,five-only,both] binary patterns separately for each domain, both fits and both entry rosters. The forbidden patterns 1001 and 1101 each occur zero times in every roster. This is an empirical check on these records, not a universal property of an imperfect expert.

## Verification

All 12 marginal 334/400/734 candidate/policy cells exactly reproduce the archived designated-deployment calls, wins, misses, full calls and full wins (60 equality checks). Conditional replay asserts misses are bounded by the first-loss envelope, rank-zero misses are zero, and wins = reference successes - misses + rescues. Original source files were only read; no source hash pass was needed.

Run `python -B evidence/reproduce.py --output-dir replay` from the repository root to regenerate the summaries and all draws. The archived summary is `conditional_results.json`.
