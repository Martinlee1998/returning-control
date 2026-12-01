# Exploratory risk and cost frontier

Higher loss tolerance opened substantially more handbacks in the archived development rooms. Across 1%, 2.5%, 5% and 10%, no pooled R policy, including the shared-score and fixed-P-mask comparisons, maintained or increased wins while lowering the projected complete expert bill relative to its corresponding P policy. These calculations reuse the original 928 learning tasks and 736 assessment tasks. The 0.5% primary result and stopping decision remain in the original readout.

## Key points on the full logistic frontier

Each pair in the table is P at its own learned gate followed by R at its own learned gate. Coverage uses all 639 actionable states, and wins use all 736 tasks. The complete expert difference adds the required training and trigger-fit costs, then projects to 800 calibration and 800 deployment tasks. Negative deployment differences favor R for expert calls.

| Marginal tolerance | P / R coverage | P / R wins | P / R REF wins lost | R−P deployed expert | R−P complete expert | Expert break-even tasks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5% original | 3.0% / 5.2% | 468 / 470 | 2 / 3 | −57 | +1,810–1,906 by fold | 13,897–59,165 by fold |
| 1% | 6.7% / 10.6% | 465 / 470 | 7 / 6 | −101 | +1,810 | 13,992 |
| 2.5% | 18.9% / 21.4% | 461 / 465 | 15 / 14 | +56 | +1,981 | None at observed rate |
| 5% | 35.1% / 47.4% | 450 / 451 | 31 / 34 | −4 | +1,916 | 353,280 |
| 10% | 65.1% / 77.8% | 419 / 437 | 68 / 60 | +379 | +2,332 | None at observed rate |

- At **1% marginal**, R won 470 tasks, the same total as always retaining REF. It lost 6 REF wins and gained 6 REF failures. R deployed with 4,309 expert and 14,061 receiver calls, compared with REF's 4,585 expert and 13,704 receiver calls. Against P at the same tolerance, R used 101 fewer deployment expert calls and 51 more deployment receiver calls. Its projected complete bill added 1,810 expert calls and saved 5,891 receiver calls relative to P.
- At **5% marginal**, R under the P score with its own R threshold won 458 games versus P's 450 and saved 55 deployment expert calls. The projected complete expert premium was 790. On the exact P mask, R won 464 while buying 318 more deployment expert calls and 346 more complete expert calls. Changed admission and recovery on the same mask therefore give different resource trade-offs.
- At **10% marginal**, R's own score admitted 497 actionable states and won 437 games, 33 below REF's 470. The additional handbacks compared with 1% brought substantially more lost REF wins. R improved over P by 18 wins while spending 379 more expert calls in deployment.
- For the **conditional** rules, the held-out loss denominator is 373 actionable REF wins. For example, at 2.5% the full logistic R gate admitted 81 tasks, won 469 and lost 8 REF wins. P admitted 59, won 464 and also lost 8 REF wins. R saved 72 deployment expert calls and added 1,842 complete expert calls.
- Across the other models, a single-fold old-score case at 10% marginal tied P on wins and lowered projected complete expert calls by 41. The pooled old-score R comparison at that tolerance won 19 more games and added 412 complete expert calls. The bounded forest and confidence-only logistic offer no pooled exception.

## Scope and accounting

Four fixed new tolerances reuse the saved P and R scores for the full logistic, confidence-and-time logistic and shallow forest, alongside the original repeat/S score. The marginal and conditional variants retain their original eligible sets and strict threshold comparison. Rank is the integer floor of `(eligible_calibration_count + 1) × alpha`. All five crossover/mask rows appear in each of the 96 fold records and 32 pooled records. The pooled calibration cost counts each held-out task's path union once for rate estimation. Each task enters two calibration folds, and a hypothetical prospective workload would acquire one 800-task calibration bank. Model fitting, original trigger-fit accounting and deployment call counts follow the frozen development ledger. Break-even divides the positive projected upfront expert or receiver premium by that role's positive per-task deployment savings, using the same observed rates. A larger calibration set can change the cutoff.

The new cutoff implementation reproduced the ranks and all deployment counts of 120 original 0.5% model, fold, estimand and policy combinations exactly. Other checks confirmed monotone coverage and loss counts as tolerance rises, and exact admission-count agreement between P and its same-mask R diagnostic. No models were refit and no native outcomes or paid calls were acquired. Higher tolerances are exploratory. [Original readout](READOUT.md) · [Full frontier JSON](EXPLORATORY_RISK_FRONTIER.json)
