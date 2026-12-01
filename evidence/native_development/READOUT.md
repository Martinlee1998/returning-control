# Learned first-handback ranking on archived ALFWorld trajectories

**Stop before fresh confirmation for this fixed first-handback policy.** With its own learned score and threshold, R won two more games than learned P and used 57 fewer expert calls during deployment across 736 development assessments. Across the three folds, completing the 928-task training bill and projecting separately to 800 calibration and 800 deployment tasks added 1,810–1,906 expert calls relative to P. When both policies used the very same P admissions, R rescued one REF win for two additional expert calls. Removing that room eliminates the identical-mask effect.

## Data and decision time

The read-only extraction recovered all 1,664 original fit, calibration and evaluation records. There were 1,523 common actionable states, 109 no-entry tasks and 32 first-expert terminal tasks. The latter 141 have no live first-handback decision. The extraction verified the original native labels, common prefix, initial and current public observations, current menu, exact repeat flag and plan-token score from archival records. For every actionable row, all three branches share the same base physical call at zero-based decision index `entry+1`. The recorded numeric proposal maps to the current legal menu and is the next executed action in P and R. That check is part of the extractor's audit, outside the feature function. The feature function receives only the public prompt, resolved proposal, and that same receiver call's scores. Original room and task identifiers are used only for grouping and joining. Public histories and native labels are saved separately. [Extraction receipts](EXTRACTION_RECEIPT.json)

The frozen R threshold was 0.12550677366639795 nats. The earliest qualifying post-handback probe and subsequent burst length reproduced from physical results on all 60 actionable original fitting paths and 1,463 actionable population paths. R triggered on 35 and 877 respectively. [Trigger receipt](TRIGGER_VERIFICATION.json)

The 43 rooms containing any original trigger-fit task supplied all 928 learning tasks. Of those, 884 had an actionable feature vector. P and R heads used 192 and 135 positive native labels respectively. The other 65 rooms supplied 736 tasks in three disjoint assessment bands of 245, 246 and 245 tasks. Each assessment used the other two bands for calibration, yielding 491, 490 and 491 raw calibration tasks. The actionable denominators were 428, 421 and 429 for marginal rank two, and 255, 256 and 235 for REF-success conditional rank one. All threshold comparisons were strict. This is a room-grouped development assessment of the fixed historical continuations. Its risk rates and resampled intervals describe these room bands.

## Primary results

There were 639 actionable states and 373 actionable REF wins among the 736 assessed tasks. REF kept control throughout and won 470 tasks using 13,704 receiver and 4,585 expert calls. The tables pool each assessment band once. The budget counts all logical model calls on the selected path, including the common probe and any re-entry. R on P's mask uses exactly the same admitted tasks as P. R under the P score has a distinct threshold calibrated with the R labels. P under the R score is the reciprocal crossover.

| Calibration | Score and executed branch | Admitted | Wins | Lost REF wins | Gained REF failures | Receiver | Expert |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Marginal | P score, P | 19 | 468 | 2 | 0 | 13,793 | 4,536 |
| Marginal | P score, R threshold and branch | 22 | 468 | 2 | 0 | 13,793 | 4,529 |
| Marginal | R score, R | 33 | 470 | 3 | 3 | 13,854 | 4,479 |
| Marginal | R score, P threshold and branch | 32 | 467 | 4 | 1 | 13,941 | 4,466 |
| Marginal | P mask, R | 19 | 469 | 1 | 0 | 13,769 | 4,538 |
| Conditional | P score, P | 13 | 468 | 2 | 0 | 13,781 | 4,554 |
| Conditional | P score, R threshold and branch | 19 | 469 | 1 | 0 | 13,769 | 4,538 |
| Conditional | R score, R | 25 | 470 | 1 | 1 | 13,784 | 4,515 |
| Conditional | R score, P threshold and branch | 17 | 469 | 1 | 0 | 13,776 | 4,536 |
| Conditional | P mask, R | 13 | 469 | 1 | 0 | 13,757 | 4,556 |

At the marginal cutoffs P and R admitted 3.0% and 5.2% of actionable tasks, with observed losses of 0.31% and 0.47%. The conditional variant admitted 2.0% and 3.9%, with REF-win losses of 0.54% and 0.27%. Own R admitted 18 tasks also admitted by P, 15 R-only tasks, and left out one task admitted by P. Across R's marginal mask there were two REF-win rescues, one REF-win spoil and one rescue on a REF failure, comparing R with P on exactly those states. Consequently these raw P/R discordances are distinct from the two-win own-policy difference. Of the 57 expert calls saved by own R relative to own P, 40 came from REF-win tasks and 17 from REF-failure tasks.

For marginal own R versus own P, the fold deploy win differences were +2, -1 and +1, with expert-call differences of -15, -34 and -8. The fixed-cutoff room-bootstrap 95% descriptive intervals were −0.60 to +1.08 percentage points for completion and −0.140 to −0.025 expert calls per task, conditional on fitted scores and cutoffs. Removing the largest positive room contributor leaves +1 win and −50 expert calls. The leave-one-room-out differences span +1 to +4 wins and −59 to −43 expert calls. For the fixed-P-mask contrast, the completion interval was 0 to +0.45 points and removing its one contributing room leaves zero differences. Per-fold triplet and admission-overlap counts with both logical call roles are in the machine-readable report. [Full results](DEVELOPMENT.json)

## Rank discrimination and available history

The score-head means and population standard deviations below are across the three held-out assessment bands. The safe-prefix count is the number of actionable assessment rows scored strictly below the first observed REF-success loss in the respective score order. It uses assessed outcomes for description.

| Marginal score | P AUC | P safe-prefix counts | P admitted / wins | R AUC | R safe-prefix counts | R admitted / wins |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| Original repeat/S | .456 ± .062 | 1, 0, 0 | 9 / 467 | .432 ± .080 | 1, 4, 0 | 11 / 466 |
| Full logistic | .636 ± .052 | 1, 9, 0 | 19 / 468 | .609 ± .021 | 8, 9, 12 | 33 / 470 |
| Confidence and time logistic | .519 ± .022 | 3, 12, 0 | 18 / 466 | .461 ± .008 | 5, 0, 0 | 4 / 467 |
| Shallow forest | .605 ± .058 | 8, 1, 4 | 18 / 470 | .586 ± .047 | 10, 3, 2 | 22 / 470 |

The full features increased held-out discrimination and the R safe prefix. Coverage stayed below 6%. The shallow forest did not produce extra marginal wins for R at its own learned gate. The confidence-and-time R head won one extra game while adding 95 deployment expert calls. Neither predeclared sensitivity hit the complete-bill condition. The forest and restricted model stay in the record with every cross-score and conditional result.

Of all 1,523 actionable archival states, 1,232 followed global native action eight. Each common prefix contains exactly one expert action, at its last step. The prompt history confirms a target-type pickup in 302 states, a target held in 276, a processing or lamp-use receipt in 63, and target placement in 20. In 1,022, no target-specific progress receipt or first sighting could be derived from the public history. The common proposal aligned with an immediately required subgoal in 134 states. Thus milestone evidence was often sparse even though it varied across tasks. Inventory tracking starts from the fixed empty-reset domain prior, verified independently across all 1,664 archived games. No game-specific initial facts enter model inputs. The initial parser omitted the literal “You are not carrying anything” on ten public replies. Adding it left all 1,664 reconstructed rows exactly equal. The original expert window had exactly seven slots remaining on all actionable handbacks, so expert window slots supplied no predictive variation. Native time remaining was 40 minus the executed-step count.

## Acquisition and complete bill

Training costs use each independent head's actual required REF plus target continuation call union over its assigned learning roster. Calibration charges the REF plus cutoff-arm union per task. The original fixed R trigger was fit on 866 receiver and 62 expert calls through the original window, as counted from the truncated P paths. The R head shares all 62 expert and 751 receiver calls with its paired training bank. A P-head method with R execution or calibration shares the complete trigger-fit bank with its required P training labels. Old R baselines without score training pay the whole trigger-fit bank.

| Cost element | P receiver | P expert | R receiver | R expert |
| --- | ---: | ---: | ---: | ---: |
| Independent training-label acquisition | 43,053 | 6,506 | 39,690 | 7,576 |
| Additional original R trigger fit after union | 0 | 0 | 115 | 0 |
| Fold 0 marginal calibration | 18,788 | 3,025 | 17,197 | 3,539 |
| Fold 1 marginal calibration | 18,516 | 3,004 | 16,727 | 3,525 |
| Fold 2 marginal calibration | 19,668 | 3,141 | 18,082 | 3,670 |

Projecting each fold's acquisition rates to 800 calibration tasks and deployment rates to 800 evaluation tasks, with the learning bank fixed, makes R's full marginal receiver bill 5,762–5,944 calls lower than P's and its expert bill 1,810–1,906 calls higher. For the shared P score with the R threshold, the projected expert premium is 808–868 calls. The absolute R deployment expert saving under its own score implies a descriptive break-even range of 13,897–59,165 future tasks across the three bands. The projection scales observed rates with the same cutoffs. A larger actual calibration set can change the rank and the admitted set. This replay made zero new model or API calls.

## Reproduction

Run from the project root on the host with the old physical ledger, using the existing CPU Python environment containing NumPy and scikit-learn.

```sh
.venv/bin/python scripts/learned_return_20261201/extract.py
.venv/bin/python scripts/learned_return_20261201/verify_trigger.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/learned_return_20261201/evaluate.py
```

The model and reporting contrasts were written before the first fitted results. The complete logical bill fails the advancement standard regardless of the favorable marginal deployment expert difference. Evaluating a later initial handback, a different re-entry trigger, or a changed window requires fresh native continuation outcomes from those changed decisions. [Preregistration](PREREGISTRATION.md)
