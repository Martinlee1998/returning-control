# External return criteria on the fixed SCONE roster

30 November 2026. Two previously fitted listeners, 334 training blocks, 400 formal blocks and 734 designated deployment blocks per listener. The entry rule, consultant margin, original listeners and strict all-five native success endpoint are fixed. These are retrospective frozen-listener adaptations of return or deferral criteria. Full interactive DAgger retraining and novelty gating are outside their scope.

## Deployment and full workload

Deployment calls are the later calls on the same 734 blocks. Add 734 to include the mandated initial calls on those blocks. Full calls include all 1,468 risk-roster initial calls, 252/255 additional training initial calls, 1,217/1,219 later training calls, the later formal phase and the later deployment phase. The native variants execute their already frozen policy on all 400 formal-designated blocks. The calibrated variants book reference execution on formal blocks, and SLTD marginal calibration also books 32/43 distinct eligible alternate fifth queries. Misses count reference successes lost. Wins include gains on reference failures.

| Policy | 181119 deploy calls | 181119 full calls | 181119 wins | 181119 misses | 181120 deploy calls | 181120 full calls | 181120 wins | 181120 misses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Continued consultation reference | 1,465 | 5,197 | 239 | 0 | 1,464 | 5,198 | 229 | 0 |
| No later consultation endpoint | 0 | 2,937 | 241 | 14 | 0 | 2,942 | 229 | 13 |
| ThriftyDAgger criterion, native tuning | 1,225 | 4,825 | 242 | 0 | 969 | 4,433 | 229 | 4 |
| ThriftyDAgger criterion, no re-entry ablation | 1,382 | 5,077 | 241 | 0 | 1,373 | 5,074 | 231 | 1 |
| Lazy-style paid agreement, native | 792 | 4,161 | 241 | 5 | 798 | 4,183 | 228 | 6 |
| SLTD posterior MDP, native tuning | 1,440 | 5,155 | 240 | 0 | 1,347 | 5,002 | 229 | 0 |
| ThriftyDAgger criterion, marginal | 1,225 | 4,957 | 242 | 0 | 1,324 | 5,058 | 231 | 1 |
| Lazy-style paid agreement, marginal | 1,465 | 5,197 | 239 | 0 | 1,464 | 5,198 | 229 | 0 |
| SLTD posterior MDP, marginal | 1,267 | 5,031 | 240 | 0 | 1,347 | 5,124 | 229 | 0 |
| Each external adaptation, conditional rank zero | 1,465 | 5,197 | 239 | 0 | 1,464 | 5,198 | 229 | 0 |
| Existing runner-up, permanent marginal | 838 | 4,570 | 247 | 1 | 928 | 4,662 | 231 | 3 |
| Existing runner-up, re-entry marginal | 435 | 4,176 | 251 | 1 | 501 | 4,248 | 236 | 4 |
| Existing failure forest, permanent marginal | 992 | 4,724 | 247 | 1 | 1,126 | 4,860 | 234 | 2 |
| Existing failure forest, re-entry marginal | 742 | 4,487 | 250 | 3 | 845 | 4,597 | 236 | 2 |
| Existing rescue forest, permanent marginal | 956 | 4,688 | 241 | 0 | 987 | 4,721 | 231 | 4 |
| Existing rescue forest, re-entry marginal | 823 | 4,562 | 242 | 1 | 854 | 4,603 | 229 | 5 |

The archived ranking rows include their policy-specific acquisition charges and common training bank. Existing marginal re-entry uses fewer calls than the new marginal adaptations on both fits, with up to five missed reference successes. The native Lazy-style variant saves 673/666 later calls against the reference and loses 5/6 reference successes. Native SLTD saves 25/117 later calls with zero missed reference successes in this retrospective deployment. The native rows have empirical miss counts only.

| Later formal phase | 181119 calls / wins | 181120 calls / wins |
|---|---:|---:|
| Reference execution | 795 / 119 | 792 / 130 |
| No later consultation endpoint | 0 / 114 | 0 / 127 |
| Thrifty native | 663 / 122 | 522 / 135 |
| Thrifty no re-entry | 758 / 120 | 759 / 131 |
| Lazy native | 432 / 117 | 443 / 131 |
| SLTD native | 778 / 119 | 713 / 130 |
| SLTD marginal reference execution and calibration bank | 827 / 119 | 835 / 130 |

The formal reference takes 396/392 fourth calls and 399/400 fifth calls. The conditional calibration sizes of 119/130 give rank zero at 0.5%. All conditional deployments therefore coincide with the reference. The operational rank-zero bill uses reference measurements. A previously purchased complete SLTD formal bank would give full calls of 5,229/5,241. The historical existing re-entry bills retain their recorded alternate calibration measurements. Their minimum with the common training bank is likewise 5,197/5,198.

## Training choices and formal cutoffs

Each of the original five block-held-out folds uses both entry rosters for fitting and scores the risk representative of each held block. The selector minimizes later calls among candidates with at most one missed reference success and breaks ties by more wins, then frozen candidate order. Each fitted selection met this constraint. Lazy-style agreement has no tuned hyperparameters.

| Listener | Variant | Settings | OOF later calls / wins / misses |
|---|---|---|---:|
| 181119 | Thrifty | Return q1.00, entry q0.50 | 561 / 90 / 1 |
| 181120 | Thrifty | Return q1.00, entry q0.75 | 438 / 98 / 1 |
| 181119 | Thrifty no re-entry | Return q0.25, entry +∞ | 636 / 89 / 1 |
| 181120 | Thrifty no re-entry | Return q0.25, entry +∞ | 632 / 99 / 0 |
| 181119 | SLTD | τ = 0.25, c = 0.005 | 646 / 88 / 1 |
| 181120 | SLTD | τ = 0.25, c = 0.005 | 641 / 100 / 0 |
| 181119 | Lazy | Exact fourth-action agreement | 363 / 89 / 3 |
| 181120 | Lazy | Exact fourth-action agreement | 363 / 94 / 5 |

Thrifty's return and entry quantiles use eligible fourth and deduplicated eligible fifth risk scores on each fold's fitting inputs. After selection, the quantile is evaluated on the full fitting inputs. The 200-tree failure refit reproduces all saved formal and deployment risk scores exactly. Replay uses these saved scores and reads the reached node's risk at step five. The native numeric return cuts are 0.977424/0.967997, and the re-entry cuts are 0.667813/0.835107. The consultant executes the paid fourth action before agreement can authorize a mode switch. Unconsultable fourth steps retain supervisor mode. The nineteenth feature is zero at step four and carries the realized fourth-action change on the consulted fifth successor.

Marginal wrappers use rank two. Thrifty holds the selected entry threshold fixed and returns only on agreement with a fourth-step risk key strictly below the second formal first loss. The key pairs fourth risk with a deterministic block hash. Formal first-loss counts are 0/3, giving cutoffs +∞ and 0.4915245645 with a stored tie key. Lazy's two-member family retains the reference on both fits, with 8/7 formal first losses in the relaxed member.

SLTD holds τ fixed and evaluates the reference and every cost candidate in the frozen order. The second formal first losses are at family indices 6/4, counting the reference at index zero. Deployment uses indices 5/3 and costs 0.025/0.005. The first-loss envelope covers every earlier member. Marginal deployment envelope misses are 0/1 for Thrifty and 0/0 for Lazy and SLTD. The wrappers are adaptations in this study and inherit the registered first-loss argument under its exchangeability assumptions.

## SLTD posterior and support

Two depth-six, minimum-leaf-ten decision trees partition the 19 public inputs by stage. The target is training unaided success. The same tree can supply split rules across domains, with separate leaf identities and posteriors per domain. Each fourth action has a categorical posterior over fifth successors with total Dirichlet prior mass one. Fifth-step terminal rewards use independent Beta(0.5, 0.5) priors. The listener-only unconsultable bucket retains its reward prior since no training successor was assigned to it. The observed state excludes true prefix correctness, so the approximation may violate the Markov assumption.

Each fold and final model draw 200 posterior MDPs with seed 2026113002. The fifth-step defer decision compares the estimated probability of consulting improving reward net of its cost strictly with τ. This state-dependent rule supplies the same fifth-step continuation value for both fourth-step actions within each posterior draw. Its value includes fifth-step costs. The current fourth-step cost is then subtracted from the consultant value. Missing legal action support triggers a paid consultation. Deployment fallback counts at steps four/five are 4/2 and 4/7 for both native and marginal SLTD.

| Listener | Domain | Fourth leaves (unsupported) | Eligible fifth leaves (unsupported) |
|---|---|---:|---:|
| 181119 | Alchemy | 32 (12) | 32 (10) |
| 181119 | Scene | 32 (10) | 32 (8) |
| 181119 | Tangram | 32 (14) | 32 (15) |
| 181120 | Alchemy | 28 (5) | 33 (8) |
| 181120 | Scene | 24 (3) | 33 (9) |
| 181120 | Tangram | 28 (8) | 33 (12) |

## Agreement and query reuse

Projection compares the fourth prefix actions and checks the exporter's action-equality flag. A shared fifth query requires the same context, instruction and two candidate score requests used by the native scorer. Five source entries had equal reached worlds with different fourth actions. Four enter the compact experiment, each with different fifth query inputs and features.

| Listener | Entry and split | Task | Block |
|---|---|---|---|
| 181119 | Uniform training | Scene train-4410 | scene/block-0070 |
| 181120 | Uniform training | Scene train-4410 | scene/block-0070 |
| 181120 | Risk training | Scene train-9081 | scene/block-0312 |
| 181120 | Risk deployment | Scene train-1808 | scene/block-0165 |

The fifth source row is 181120 uniform Scene train-2292, outside the compact training bank. Exact native query identity produced zero new aliases among distinct action tracks. The original training bill still reproduces at 1,217/1,219 later calls. Matched action and scorer requests reuse the same fifth native node. Agreement is only observed after the paid fourth action.

## Reproduction and independent audit

From the repository root, run `python -B evidence/reproduce.py` to score the bundled frozen decisions. Add `--refit` with scikit-learn 1.9.1 to repeat model fitting and selection.

The bundled native_agreement.json.gz contains action and query identity annotations. The bundled external_formal_hits.json.gz contains only the 400 formal strict branch labels per fit, projected from native receipts. The fit reads the public features, archived failure rankings, agreement annotations and isolated formal labels. The evaluator reads the frozen decisions before opening the deployment outcome archive.

The original independent native audit reconstructed strict outcomes from recorded actions and per-step state hits. Its receipt records 14,416 checked native branches and 288 per-policy phase metric equalities. The decision bundle includes every OOF candidate, actual cutoffs, family decisions, posterior support tables and per-task calls. The results JSON includes formal and deployment counts, gains, full bills and historical comparisons. The baseline study ran on CPU with zero new paid inference calls.
