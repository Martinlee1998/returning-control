# Relative fifth-step scale sensitivity

Run from the exported paper directory with Python and NumPy.

```sh
python -B evidence/scone/stage_thresholds/reproduce.py
```

The command recalculates the original split and the first 1,000 Fig. 3 splits, checks the compact [result archive](summary.json.gz) and prints six equal-fit rows. Each row gives target follow-up calls, target successes, target misses, full-workload calls and full-workload successes in that order. To retain the expanded JSON, pass `--output ../stage-threshold-results.json`. This optional sensitivity reads the neighboring SCONE numerical ledger and figure inputs.

Over the 1,000 splits, the comparison at a fixed common scale on 606 formal calibration blocks gave 349.84 fewer full-workload calls and 5.16 more completions for re-entry. After each policy independently selected its own stage scale, re-entry saved 219.94 calls and gained 3.34 completions. On the designated split the tuned success gain was one task in the first fit and zero in the second.

The [frozen retrospective plan](plan.md) specifies the stage multipliers, pilot and calibration objectives, sampling seeds and charging rules. Of 734 non-target blocks, 128 are sampled for choosing a fifth-step multiplier. The fresh 606-block calibration determines the third first-loss key at that multiplier. Selection is repeated separately for both return policies and both risk-entry fits. A control fixes the multiplier at one using the identical 606-block subset. The larger original control uses all 734 blocks. A compressed JSON summary holds per-fit and equal-fit results, per-stage requests and split contrasts, and selection frequencies. `fixed_and_draws` contains the cell totals; the sign counts name their contrast and follow negative/tie/positive order.

On the fixed split the script separately checks the pilot scores and formal cutoff using the original lexicographic keys restricted to each training subset, and applies that cutoff to the target. On simulated draws it checks that unit-scale selections reproduce the corresponding unscaled target outcomes, and matches all three archived Fig. 3 arrays for the 1,000 historical control splits. The pilot’s candidate-label acquisition deduplicates queries across scales on each distinct successor. Native model scores, world transitions and endpoint labels are upstream observations.
