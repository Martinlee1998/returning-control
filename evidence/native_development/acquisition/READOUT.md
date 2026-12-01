# Exact sufficient acquisition for first-loss cutoffs

The registered full-pair collection charged REF and the alternative on every calibration task. That bill measures the specified procedure. Less expensive prospective procedures recover **identical** scores, cutoffs, strict acceptance decisions and native deployment outcomes on these data. This sensitivity was developed after manuscript review. It changes only which labels a stand-alone learner would purchase.

1. **Reference first.** Run REF on the whole calibration roster. Compute the original marginal or conditional eligible count and rank. Visit eligible REF wins by ascending frozen handback score, breaking ties by ID only to choose a query order. Acquire the selected continuation until its kth failure is identified. Return that failure's score as the cutoff. If fewer than k losses exist, return positive infinity. Strict cutoff comparison keeps the tie treatment exact. A zero rank keeps REF.
2. **Common prefix first, marginal risk.** Collect the common prefix through the receiver probe on every task and determine the actionable count, rank and score order. Visit eligible tasks in score order, acquire each visited task's REF continuation and acquire its alternative only if REF succeeds. Stop at the kth loss. This also produces the identical cutoff, and saves the unvisited REF suffixes. The implementation uses the reference-first procedure for conditional risk because its denominator depends on REF wins.
3. **Risk-head labels.** Train a REF-relative loss head using every original training example. A REF failure fixes the binary target to zero. Only an actionable REF win requires an alternative terminal label. These are the same targets as in the registered training data. The 128-task veto utility learner still needs its P-versus-original-R continuation pair at each actual trigger since neither utility target uses the REF outcome. Deduplicate gate and training receipts within task and role.

All decisions to acquire another path use a known prefix, an already purchased label, the fixed ordering or the target rank. The replay counts actual within-task receipt unions. It does not use a held-out outcome to decide which expensive untested labels to purchase. The data currently support the cost of these specified schedules, with no assertion of global minimum cost. [Executable replay](../source/economical_acquisition.py) · [184 policy-fold-population readouts](expected.json.gz)

## Original 800 calibration and 800 deployment games

The historical common fitting acquisition cost both policies 3,403 receiver and 497 expert calls, including collecting all three branches. For a stand-alone replica using the original sample-size rule, P can fit using REF alone (1,448 receiver, 428 expert). R also needs the original truncated P paths to learn its trigger. Its fitting union is 1,771 receiver and 428 expert calls. Thus this shared 69-expert reduction in the sufficient fitting design leaves the original own-policy R−P expert differences unaffected. Holding the later 800/800 size externally fixed would be a different fitting design from reproducing the original planning rule.

| Risk and acquisition | P/R REF continuations opened at calibration | P/R alternative paths acquired | P/R calibration expert | P/R complete expert | R−P deployment wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Marginal, registered full pairs/common fitting | 800/800 | 800/800 | 5,337/6,224 | 11,042/11,943 | +2 |
| Marginal, reference first/stand-alone fitting | 800/800 | 9/12 | 5,337/5,347 | 10,973/10,997 | +2 |
| Marginal, prefix first/stand-alone fitting | 14/17 | 9/12 | 812/838 | 6,448/6,488 | +2 |
| Conditional, registered full pairs/common fitting | 800/800 | 800/800 | 5,337/6,224 | 11,128/11,952 | −2 |
| Conditional, reference first/stand-alone fitting | 800/800 | 3/9 | 5,337/5,345 | 11,059/11,004 | −2 |

Marginal uses n=728, rank 3. Conditional uses n=387, rank 1. Reference-first adds P/R incremental receiver costs of 127/129 marginal and 52/67 conditional, and expert costs of 0/10 and 0/8. Thus with a sufficient search, R costs 24 more expert calls for two more marginal completions, and saves 55 expert calls for two fewer conditional completions. The prefix-first version cuts the absolute marginal bill sharply but the R search scans three extra reference continuations, yielding +40 expert calls overall. All three protocols yield the same observed deployment wins and calls for a given policy.

## Learned policies and workload projections

| Trained policy and risk | Stand-alone P/R or P/veto training expert | Fold-specific complete expert differences at 800 calibration / 800 deployed, reference first | Pooled operating expert saving per 736 | Illustrative workload to recover the premium |
| --- | ---: | ---: | ---: | ---: |
| Full logistic, 928 training, marginal | 6,506/6,998 | +451, +391, +477 | 57 | 6,480 |
| Full logistic, 928 training, conditional | 6,506/6,998 | +466, +429, +476 | 39 | 9,419 |
| Veto, 128 trigger and 800 first-handback training, marginal | 5,592/6,302 | +658, +699, +661 | 41 | 12,873 |
| Veto, same training, conditional | 5,592/6,302 | +684, +663, +695 | 32 | 16,456 |

For the 928-task learned marginal result, the sufficient training premium is 492 expert calls. The three reference-first searches inspect 18/14/14 P alternatives and 25/21/16 R alternatives, adding 5/6/7 expert calls above P's calibration. The pooled illustrative 800-calibration premium including training is about 502, versus 1,920 under full pairing. At 800/5,000/10,000/20,000 deployments the marginal complete expert differences are approximately +440/+115/−273/−1,047. The exact marginal prefix-first design gives +504/+179/−208/−983, crossing around 7,315 tasks. The original 275-new-admission necessary condition is specific to the full-pair collection protocol.

For vetoed R on the 800-task first-handback training roster, original always-buy R uses 6,025 training expert calls under the sufficient scheme. Vetoed R uses 6,302, including the 128-task utility-fit bank. Against learned P the pooled reference-first differences at 800/5,000/10,000/20,000 are +673/+439/+160/−397 expert calls under marginal risk and +681/+498/+281/−154 under conditional risk. The same measured deployment admissions, native wins, few same-mask rescues and uncertainty from the original analysis apply.

There are favorable **shared-ordering** controls at 800. For the four-input confidence logistic, marginal R using P’s score and an R-calibrated threshold admits 37 tasks, wins 470 and uses 4,415 expert calls. Learned P admits 18, wins 466 and uses 4,470. The projected reference-first complete bills are 16,321 versus 16,348 expert calls (27 fewer for R). The prefix-first complete difference reverses to 120 extra calls for R. Under conditional calibration, R using the full P score gains one win and saves about 14 projected complete expert calls with reference-first acquisition. The own-policy confidence and forest variants all have higher projected complete expert costs at 800. A comparison selecting a shared ordering based on these outcomes supplies development information; it cannot establish a benefit from learning an R-specific ordering.

The historical 800/800 native comparison above is exact on its own rosters. The learned folds have only 490 or 491 calibration tasks and 245 or 246 deployments. For the displayed workload illustrations we scale their observed charge per allocated calibration task to 800 and hold deployment operating rates fixed. An actual 800-task calibration can change the rank, stopping position, cutoff and admitted tasks. This scaling is not a learned-policy validation on 800 independent tasks. The fold ranges and sparse native discordances limit inference about later deployments. The 1,741 remaining known games do not constitute tens of thousands of new game identities.

The portable, standard-library verifier reproduces all 184 policy-fold-risk cells and 460 acquisition accounts from within-task remapped receipts, task joins and stored scores. [Portable verification instructions](economical_portable/README.md)
