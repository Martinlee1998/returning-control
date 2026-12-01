# Ranking and return on the main SCONE listeners

This finite-pool comparison keeps the two published listeners, the risk-based entry roster, real successor paths and all-five success endpoint. The two policies have equal training data, public inputs, forest capacity, and reference-loss tolerance. The fixed comparison keeps the original 734 deployment blocks. Of the other 734 blocks, 334 train the rankings and 400 set the policy-specific first-loss cutoff at rank two. For randomization results, the same 334 training blocks and rankings stay fixed while the 400 calibration and 734 deployment blocks are redrawn jointly for both policies and fits.

### Reproduce

From this directory inside the evidence archive:

```sh
python verify.py
python verify.py --full
python verify.py --full --refit
```

The first command uses the Python standard library. It integrates over the possible choices of 400 out of 1,134 blocks, independently implements the trajectory decisions, enumerates the paid training nodes, and compares the designated deployment counts. The second adds NumPy, reconstructs all 10,000 paired draws and conditional block bootstraps, and verifies the secondary selector. The third refits the forests from the numeric features and repeats all five out-of-fold predictions. The archived fits used Python 3.12.3, scikit-learn 1.9.1, NumPy 2.5.4 and one worker. Replaying fixed rankings was also checked on Windows with NumPy 2.3.5. Pass `--scone PATH` when the main SCONE evidence directory is elsewhere.

| File | Contents |
|---|---|
| `plan.md` | Protocol frozen before the learned-ranker comparison |
| `features.json.gz` | Public numeric nodes, source components, and training-only outcomes for each fit |
| `project.py` | Transform the original listener lattices and executed trajectories into the portable feature file |
| `source_checksums.json` | SHA-256 and sizes of the 42 original lattice, decision and trajectory files used by the projection |
| `fit.py`, `rankings.json.gz` | Training, group-held-out choices, training support, and frozen scores on remaining blocks |
| `evaluate.py`, `results.json`, `draws.npz` | Paired draws, fixed costs, cutoffs, misses, completions, and conditional intervals |
| `exact.py`, `exact.json` | Independent finite-population calculation and original-split verification |
| `scale_plan.md`, `scale_test.py`, `scale_choices.json`, `scale_results.json` | Single post-result pressure test combining the thirteen old stage scales with the two unscaled forests |

The projected fourth-step inputs are domain, public action-score margin, runner-up probability, lengths of the observed instruction/context and two candidate descriptions, each candidate's word overlap with the instruction, matching first words of the two candidate descriptions, stage, and history of the paid third-step decision. At step five, only the reached node's information is visible. The changed-action indicator equals one only if the fourth-step intervention actually selected a different action. The task ID, source-component ID, block ID, future candidates and success endpoints are excluded from forest inputs. Both models used 200 trees, depth six, leaf minimum two and seed zero. Separate models were fitted for each listener; the forest and all model selection saw only its 334 training blocks.

### Full calls and designated deployment

P denotes permanent return and R denotes re-entry. All four rows below charge each arm for the same training bank. Full calls cover the entire 5,877-task account, whereas gained successes can be attributed entirely to the 734 deployment tasks that received an initial call. Values average the two listener fits equally. The random-split means are exact.

| Ranking | Fixed P calls | Fixed R calls | Fixed extra successes | Expected P calls | Expected R calls | Expected calls saved | Expected extra successes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Runner-up | 4,616 | 4,212 | 4.5 | 4,547.95 | 4,262.45 | 285.49 | 4.07 |
| Failure | 4,792 | 4,542 | 2.5 | 4,708.44 | 4,576.68 | 131.76 | 1.35 |
| Rescue | 4,704.5 | 4,582.5 | −0.5 | 4,630.48 | 4,508.31 | 122.17 | 1.19 |
| Individually selected among three | 4,645.5 | 4,212 | 4.5 | 4,612.98 | 4,262.45 | 350.53 | 3.81 |

Both return rules selected the runner-up for listener 1. For listener 2, permanent return selected the rescue forest and re-entry selected the runner-up. That permanent choice cost more on deployment than its raw-score counterpart. The fourth row includes this selection effect. Neither learned ranking improved the absolute cost of re-entry over the original runner-up score on average here. Genuine rescue labels numbered 25 among 1,217 training nodes and 23 among 1,219.

| Ranking | Fit 1 exact savings / additional successes | Fit 2 exact savings / additional successes | Fit 1 fixed misses P/R | Fit 2 fixed misses P/R |
|---|---:|---:|---:|---:|
| Runner-up | 240.58 / 2.66 | 330.41 / 5.49 | 1 / 1 | 3 / 4 |
| Failure | 101.94 / 1.03 | 161.59 / 1.67 | 1 / 3 | 2 / 2 |
| Rescue | 98.87 / 1.13 | 145.48 / 1.24 | 0 / 1 | 4 / 5 |
| Individually selected | 240.58 / 2.66 | 460.49 / 4.96 | 1 / 1 | 4 / 4 |

Exactly averaged over the available calibration subsets, each original policy/ranking cell missed 3.66054 reference successes per 734 assisted deployment tasks (0.49875%). The risk bound conditions on the fixed training partition and exchangeability of remaining blocks. The designated deployment can exceed three losses. All progress is based on recorded tasks previously examined in the main study.

Each fit charges 1,468 initial calls on the risk roster and 252/255 extra initial calls on distinct fixed-uniform training tasks. The 334 training blocks provide 586/589 unique consulted trajectories. The shared training bank additionally requires 580/581 fourth-step queries, 586/589 fifth-step reference queries and 51/49 distinct alternative fifth-step queries, totaling 1,217/1,219 training follow-up calls. Add policy-specific reachable branch acquisition on the 400 formal risk blocks and the later calls actually made on 734 deployment tasks. The common all-five success account credits continued consultation on each risk-selected training and formal-calibration task, including 89/99 reference successes on the training blocks. The extra uniform training branches receive no outcome credit. The standalone raw rule can forgo the learning bank and execute the reference on its 334 training blocks, reducing every raw arm's charge by 804/812 calls. That reduces both equal-fit raw totals by 808. The paired differences within raw stay the same.

| Ranking | Middle 80% of full calls saved, paired split means | Middle 80% additional successes | Shared splits with both fits no worse on calls and successes | Fixed-deployment bootstrap 95% for additional successes |
|---|---:|---:|---:|---:|
| Runner-up | 77.5 to 494.55 | 1 to 6.5 | 63.62% | 0 to 9 |
| Failure | −18 to 297.05 | −0.5 to 3 | 36.24% | −1.5 to 6.5 |
| Rescue | −49.5 to 311.55 | −0.5 to 3 | 25.18% | −3.5 to 2.5 |
| Individually selected | 148.45 to 547 | 1 to 6.5 | 67.11% | 0 to 9 |

The exact mean reductions in fourth-step deployment calls under re-entry were 207.90, 115.99 and 109.74 for raw, failure and rescue scores respectively. The corresponding fifth-step reductions were 89.94, 31.48 and 21.78. The net full-workload cost also charges the extra formal-calibration branches.

The split ranges reflect which of the same 1,134 blocks calibrated the cutoff. The bootstrap resamples the 734 fixed deployment blocks together across both fits, conditional on the fitted rankings and cutoffs. The intervals have different conditioning. Neither measures the effect of retraining listeners or drawing an independent corpus.

### Secondary selector with stage-specific scales

After the four principal rows were known, a single extra selector was frozen. Each policy could choose any of the raw score's thirteen original fifth-step multipliers or either unscaled forest using the same training blocks and criterion. Listener 1 selected 1/64 for permanent return and 64 for re-entry. Listener 2 retained rescue and raw, respectively. The fixed comparison saved 292 and 473 calls and gained one and five successes. The exact expected savings were 89.41 and 460.49, with 1.15 and 4.96 extra successes. Equal-fit mean costs were 4,587.87 and 4,312.92, saving 274.95 calls and gaining 3.05 successes. Both fits simultaneously spent no more calls and completed no fewer tasks on 4,011 of the 10,000 paired draws. Full calls and completions per fit are available in the JSON.
