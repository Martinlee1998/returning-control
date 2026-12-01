# Five-fit reporting plan

The original evaluation listeners 181119/181120 are rechecked and clearly labeled as the original two fits. Newly registered 181121/181122/181123 are independent initialization repetitions using the identical training data, hyperparameters and DEV selection. No seed is excluded based on performance. All three domains and both original risk/fixed-uniform entry rosters are retained.

For every seed, report the original designated 734/734 split and the exact finite-pool split expectation: deployment calls, completions, reference misses/rescues, calibration calls, full calls, and full-workload completions. Report P/R paired call savings and completion changes. Across all five fits, give mean and sample SD. Any optional t4 interval is descriptive initialization variability conditional on this corpus, not a hard risk guarantee or a task-population interval.

10,000 alternate partitions are not model-training replications. Existing manuscript figures and the main original-two-fit data are not rewritten or redrawn by this extension. The new-three-fit repetition table is separate, followed by a combined-five-fit range conclusion. The derived numeric file and full results stay in listener_replication; original evidence remains read-only.

The implementation is fivefit_analysis.py. It cannot run until all new three fits have complete native endpoints for both rosters. Its original-two-fit arithmetic was already checked separately in old_twofit_analysis_validation.json, matching the published 303.5/471.3 exact net savings and equal-fit 387.4 after rounding. Additional original learned-ranking repetitions, if run, reuse exactly the frozen 334/400/734 partition and original forest/OOF procedure through new_rankings.py.
