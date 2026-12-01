# Refitting SCONE return policies to the final-world endpoint

This retrospective sensitivity analysis asks how changing the definition of success changes the calibrated controller. It uses the same two evaluation listener fits, 1,468 risk-selected blocks, public scores, 734/734 calibration split, and 0.5% nominal risk as the primary analysis. Each endpoint supplies its own reference successes, missed-success indicators and fitted cutoff. The final-world criterion aligns with the original SCONE listener evaluation. The experiment uses the source-partitioned task pool of this study.

## Results

Each fixed-deployment cell gives permanent return / re-entry on the 734 consulted target tasks. A miss is a success of the continuous-consultation reference lost by that policy. The last column gives gains and losses from switching permanent return to re-entry on the same tasks.

| Listener | Fitted endpoint | Cutoff rank | Later calls | Successes | Misses | Paired gains / losses |
|---|---|---:|---:|---:|---:|---:|
| 181119 | All five | 827 / 2,056 | 924 / 448 | 246 / 251 | 1 / 1 | 6 / 1 |
| 181119 | Final world | 529 / 952 | 1,092 / 975 | 287 / 292 | 3 / 2 | 6 / 1 |
| 181119 | Strict fifth | 529 / 952 | 1,092 / 975 | 286 / 291 | 3 / 2 | 6 / 1 |
| 181120 | All five | 585 / 1,985 | 1,081 / 473 | 232 / 236 | 2 / 4 | 7 / 3 |
| 181120 | Final world | 560 / 1,291 | 1,099 / 809 | 273 / 276 | 4 / 3 | 5 / 2 |
| 181120 | Strict fifth | 560 / 1,291 | 1,099 / 809 | 273 / 276 | 4 / 3 | 5 / 2 |

The full-workload expectations average the two fits equally and integrate over all uniform 734-block calibration subsets. They include all 5,877 task outcomes, the 1,468 initial consultations, the original policy-specific branch-labeling costs, and later deployment consultations.

| Fitted endpoint | Expected successes, permanent / re-entry | Expected calls, permanent / re-entry | Extra successes | Calls saved |
|---|---:|---:|---:|---:|
| All five | 2,660.73 / 2,666.31 | 3,856.70 / 3,469.28 | 5.58 | 387.42 |
| Final world | 3,013.20 / 3,017.74 | 4,061.23 / 3,806.93 | 4.55 | 254.30 |
| Strict fifth | 3,009.20 / 3,013.74 | 4,061.23 / 3,806.93 | 4.55 | 254.30 |

All-five success requires the world to match after each instruction. Final-world success compares the last reached world with the annotated fifth world, including episodes that stop early. Strict fifth success also requires five executed actions. In fit 181119, the single consulted task that changes score between the two terminal definitions is correct on the last world under all four schedules and stops before its fifth action. Its missed-success indicator therefore stays zero. In fit 181120 the two terminal definitions agree on every consulted task and schedule. The unselected background also contains early stops.

## Cost of fitting the cutoff

The whole-workload table charges the original branch-labeling procedure. The following counts describe an additional way to acquire labels solely for fitting. Acquire every eligible reference query first. Among reachable additional fifth-step queries on distinct off-reference successors, a reference failure cannot produce a missed reference success. On reference wins, two fifth candidates with identical endpoint indicators permit omission of the semantic score when annotated simulator outcomes for both candidates are available. For all-five success, a known fourth-state mismatch also certifies failure on both fifth choices. Candidate simulation and annotation access are assumed in this accounting of semantic consultations.

| Listener | Endpoint | Reachable extras in 1,468 blocks | Reference wins among extras | Extra queries after candidate checks |
|---|---|---:|---:|---:|
| 181119 | All five | 39 | 3 | 0 |
| 181120 | All five | 51 | 3 | 0 |
| 181119 | Final world or strict fifth | 39 | 5 | 0 |
| 181120 | Final world or strict fifth | 51 | 7 | 1 |

These are sufficient acquisition counts for the specified procedure. The single retained case is Scene task `train-3239` in fit 181120. Following the listener's incorrect fourth action, one fifth candidate recovers the correct final world and one fails. The stored expert choice fails. Switching this candidate choice would move the task's first-loss rank from 1,998 to 2,149. The fixed re-entry cutoff is below both ranks. The replay checks the masked and fully labeled first-loss positions on every enrolled task. The fit-only terminal cost averages zero and half a query per uniformly sampled calibration half for the two fits.

## Reproduction

Run the following in this directory with Python 3.10 or later. The replay uses the standard library and reads the bundled `../scone_numeric.json.gz` and `endpoint_bits.json.gz`.

```sh
python reproduce.py --output results.json
```

Use `--data /path/to/scone_numeric.json.gz` when the shared task ledger is stored elsewhere. Omitting `--output` prints JSON to standard output. The output includes both per-fit policy cells, paired changes on the fixed split, exact split expectations, original calibration charges, and the fit-only query counts.

The compressed endpoint file contains per-domain bit strings for all unassisted outcomes, four enrolled-arm outcomes per task, the two eligible fifth candidates' endpoint disagreement, and the unassisted fourth-step state match. Each domain includes its sorted task-identifier digest. The 18 SHA-256 source digests are checked against the shared numeric ledger. The endpoint projection from the native records was performed in the original research environment.
