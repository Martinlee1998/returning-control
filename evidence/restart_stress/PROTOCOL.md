# Simulated re-entry restart errors using native alternative actions

Frozen 2026-11-30 before simulated-rate evaluation. This is a simulation of a changed consultation system, not observed expert unreliability or a new natural benchmark. Original rosters, scores, native candidate endpoints and published success labels are read-only.

## Native coverage and intervention

The two original risk rosters retain 1,468 tasks each. On the actual listener-fourth-step successor, 1,467/1,468 tasks have a legal fifth-step consultation. Every eligible node has both distinct legal candidate actions and both previously executed native endpoints: 100% coverage. The remaining first-fit task is unconsultable and is never perturbed. No missing endpoint is imputed.

Only re-entry's **restart** call at step five is affected: the controller must have voluntarily returned at an eligible fourth step and then requested a fifth-step consultation on its actual successor. A continuing expert and every permanent-return path retain their original behavior. At rates p in {0,0.01,0.05,0.10}, if U<p replace the original expert recommendation by the other of its two legal fifth-step candidates. U is generated before the rate analysis by NumPy default_rng(2026113004), assigning values in sorted (listener seed, domain, task ID) order; it is independent of labels. Store every U, original/replacement action, endpoint and five strict state hits. Use the same U for every p and calibration split. Neither U nor perturbation status is an online policy feature or ranking input.

This is a mode-dependent restart fault, NOT a globally noisy deterministic expert. Identical public contexts may yield different actions in continuous versus restarted consultation because mode changes the system. The source of the altered outcome is the alternative candidate's native execution, never a direct flip of a success bit. The perturbation may repair as well as spoil a task. Do not filter opportunities by whether the reference or any candidate succeeds.

## Policy and calibration

The original four-arm row order is [none,four-only,five-only,both]. Only the R five-only outcome may change, because it is exactly the restarted consultation. P does not reach this arm; none, four-only, both and the reference are unchanged. For tasks without an eligible fourth consultation, preserve the original no-voluntary-return behavior. If there is only one legal fifth candidate, the original no-call rule applies and no perturbation occurs.

At p=0 all four rows and both policies exactly reproduce the original experiment. At p>0 recompute R's complete first-loss envelope from the changed restart-system rows and recalibrate using the original marginal 0.5% rule: 734 calibration blocks, k=3, strict key comparison with original tie handling. P/reference and P cutoff remain unchanged. Report all-five forbidden patterns (none=both=1, five-only=0), taskwise first-loss ordering violations, fixed cutoff-order reversal, and the frequency of cutoff reversal over the original 10,000 shared 734/734 splits (seed 20261111083). Also report deployment calls, completions, misses and rescues, with fixed and Monte Carlo split means kept separate.

## Cost and interpretation

There are zero new GPU/API calls: all candidate endpoints and base recommendations already exist. Deployment logical calls still count each actually requested expert consultation, irrespective of whether a fault changes its action. Report those as the primary cost comparison.

For transparency report TWO calibration ledgers. (A) The frozen historical measurement bill, which reuses identical native scoring inputs; this gives exact p=0 cost replication and is only a counterfactual accounting convention at p>0. (B) A conservative fresh-mode acquisition bill, requiring an additional restart-mode observation for every calibration task whose eligible fifth key exceeds its eligible fourth key, even when the native world/action track matches the continuously consulted one. This is needed if the restarted consultation system must be measured separately and its hidden fault cannot be inferred from a continuous-mode observation. P retains its original reference bill. The latter is explicitly a simulated-system acquisition design, not an alteration of old bills or an empirical token measurement. Keep these columns separate and do not attribute their discontinuity to observed performance.

This single preregistered fault realization is a mechanism stress test. The 10,000 partitions reuse the same tasks, fitted listeners and U; they do not provide additional independent fault realizations or trained agents. The rank argument concerns marginal new-task loss under exchangeability, not a hard per-deployment miss cap. Results belong in a short appendix, with natural benchmark evidence kept separate.
