# Simulated re-entry restart errors using native alternative actions

This is an explicitly simulated, mode-dependent consultation-system stress test. It does not measure a naturally observed expert error rate. All original tasks, expert scores, native endpoints and P/reference trajectories remain unchanged. Only an R restart call at step five can substitute the other legal candidate, using its already executed native outcome.

Both candidates are available for every eligible restart node: 1467/1467 in fit 181119 and 1468/1468 in fit 181120. The one unconsultable first-fit node receives no perturbation. A fixed independent U is recorded for every task; all rates share U. Tasks without an eligible fourth consultation never voluntarily return and cannot receive a restart fault.

## Fixed designated deployment (734 blocks)

P cutoffs and behavior are unchanged across all rates. P later calls/wins/misses are 924/246/1 and 1081/232/2 for fits 181119 and 181120. The table reports recalibrated R; cutoff ordering reversal means R cutoff < P cutoff.

| Fit | Simulated rate | R later calls | R wins | R misses | P/R cutoff public scores | Reversed? | Actual deployment fault calls |
|---|---:|---:|---:|---:|---|---|---:|
| 181119 | 0% | 448 | 251 | 1 | 2.5104725e-06/0.0094550324 | False | 0 |
| 181119 | 1% | 448 | 251 | 1 | 2.5104725e-06/0.0094550324 | False | 0 |
| 181119 | 5% | 1262 | 242 | 0 | 2.5104725e-06/5.1083173e-09 | True | 1 |
| 181119 | 10% | 1275 | 241 | 1 | 2.5104725e-06/3.6414865e-09 | True | 4 |
| 181120 | 0% | 473 | 236 | 4 | 3.9907804e-05/0.027225377 | False | 0 |
| 181120 | 1% | 473 | 235 | 5 | 3.9907804e-05/0.027225377 | False | 1 |
| 181120 | 5% | 826 | 229 | 6 | 3.9907804e-05/0.001537631 | False | 9 |
| 181120 | 10% | 1343 | 226 | 3 | 3.9907804e-05/4.172171e-07 | True | 7 |

## Original 10,000 shared splits, re-fit each cutoff

These are Monte Carlo averages conditional on the original fitted listeners, original task pool, and one fixed simulated fault assignment. They are not independent fault realizations or new fitted models. Costs below count deployment only, isolating the behavior from optional acquisition of a changed consultation mode.

| Fit | Simulated rate | Forbidden patterns (reachable) | Taskwise first-loss ordering violations | Cutoff reversal frequency | R calls | R wins | R misses | Calls saved P−R | Wins gained R−P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 181119 | 0% | 0 (0) | 0 | 0.00% | 464.30 | 232.576 | 3.013 | 323.06 | 3.642 |
| 181119 | 1% | 3 (0) | 0 | 0.00% | 464.30 | 232.576 | 3.013 | 323.06 | 3.642 |
| 181119 | 5% | 17 (6) | 6 | 59.69% | 1003.01 | 228.171 | 1.203 | -215.66 | -0.763 |
| 181119 | 10% | 37 (13) | 13 | 93.80% | 1231.49 | 224.492 | 1.668 | -444.14 | -4.442 |
| 181120 | 0% | 0 (0) | 0 | 0.00% | 572.15 | 236.658 | 2.996 | 494.94 | 7.513 |
| 181120 | 1% | 2 (1) | 1 | 0.01% | 597.91 | 236.352 | 3.005 | 469.18 | 7.207 |
| 181120 | 5% | 21 (9) | 9 | 57.19% | 1167.81 | 230.104 | 2.526 | -100.72 | 0.959 |
| 181120 | 10% | 41 (17) | 17 | 93.37% | 1332.41 | 226.862 | 2.887 | -265.32 | -2.283 |

The forbidden pattern is none=both=1 and restarted fifth-only=0. The parenthesized count restricts to nodes at which some cutoff can return at four and query again at five. Total patterns include hypothetical restarted arms that the fixed score ordering never reaches. First-loss violations and actual cutoff reversals are therefore the more direct policy diagnostics. A failure of the sufficient condition need not reverse every cutoff.

At 1% the mean cost advantage remains positive for both fits. At 5%, R becomes more expensive in mean deployment calls for both fits, while its completion difference is negative for the first fit and positive for the second. At 10%, both mean call and completion advantages reverse. The simulated R system is recalibrated, so its conservatism can increase calls and protect reference successes while losing gains on other tasks. No claim is made that these rates occur in the original expert.

## Accounting and exact zero-rate checks

At p=0 all original four-arm labels are identical. For both policies, all 10001 fixed/randomized replay rows exactly reproduce original calls, completions, misses, rescues, historical calibration costs and historical full costs. Thus the simulation is an exact identity at zero rate on outcomes and the original ledger.

The JSON additionally supplies a conservative fresh-mode calibration bill: one separate restart-mode observation for each calibration task where that mode is reachable, even if the original score query was identical. This is a different acquisition design, not a native measured cost or an inherent R policy cost. It intentionally adds unnecessary measurements at p=0 and must not be cited as a zero-rate loss of policy efficiency. The frozen historical bill at p>0 is only a counterfactual accounting convention. Primary behavioral comparisons above use deployment calls.

Original P/reference and its fitted cutoff were independently replayed under every modified row set and are exactly unchanged. Every recorded fault assignment includes U, original recommendation, alternative action, both native state-hit vectors and terminal states. No target outcome was used to choose a fault, an action or a rate.

## Files and reproduction

`PROTOCOL.md` was frozen before the rate analysis. The compressed `frozen_fault_population.json.gz` stores every U and source action and endpoint. The replay verifies the frozen random draws, candidate identities and endpoints, recomputes the fixed and split summaries in `restart_results.json`, and writes `perturbation_action_audit.json` with each assigned alternative and its reachability.

Run `python -B evidence/reproduce.py --output-dir replay` from the repository root. The zero-rate replay checks the original marginal policies on all 10,001 fixed and randomized split rows against the conditional replay's unperturbed outputs. The supplement regenerates the needed original split arrays locally. All rate summaries and the action audit use the bundled projections.

## Action substitution is not label flipping

| Fit/rate | Assigned alternative actions | Native spoil | Native repair | Native success unchanged | Cutoff-reachable assignments |
|---|---:|---:|---:|---:|---:|
| 181119/0.01 | 15 | 3 | 0 | 12 | 3 |
| 181119/0.05 | 78 | 18 | 2 | 58 | 29 |
| 181119/0.1 | 141 | 38 | 5 | 98 | 56 |
| 181120/0.01 | 21 | 3 | 1 | 17 | 11 |
| 181120/0.05 | 80 | 24 | 2 | 54 | 37 |
| 181120/0.1 | 153 | 46 | 4 | 103 | 70 |

These are all assigned alternative actions before a policy decides whether to restart; they are not all executed fault calls. Both native repairs and unchanged failures are retained. The fixed-deployment table above reports actual executed fault calls.
