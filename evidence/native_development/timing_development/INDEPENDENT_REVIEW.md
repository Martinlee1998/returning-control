# Independent review of the 736-game timing study

**Decision. Preserve the 1,741 unused games.** A later burst clearly helped after handback at the same two-action checkpoint. The point estimate also favored returning at two actions with a burst over waiting for four actions, with lower expert use and greater receiver use. The paired uncertainty includes a completion disadvantage in that comparison. At the predeclared 0.5% tolerance, both scoring methods excluded every observed same-state rescue. These findings support reporting the value of retaining future expert access and the limits of using it to authorize an earlier handback. They do not justify spending the reserved sample on a claim of higher completion and lower complete cost under the strict rule.

## Native outcomes and resources

The cohort contains every allocated game from 65 development rooms distinct from the pilot's 43-room sampling frame. Historical k1/REF outcomes for these games were previously examined. The new k2/k4 continuations were unseen at protocol freeze. Of 736 games, 639 were originally eligible, 373 were originally eligible REF successes, 621 had a usable k2 release and 576 had a usable k4 release. All 736 remain in each raw comparison.

| Raw policy | Native wins | Lost REF successes | Gained REF failures | Operating receiver calls | Operating expert calls |
|---|---:|---:|---:|---:|---:|
| P1 | 353 | 143 | 26 | 20,962 | 658 |
| P2 | 376 | 122 | 28 | 19,994 | 1,297 |
| R1 | 414 | 91 | 35 | 18,713 | 1,680 |
| R2 | 423 | 83 | 36 | 18,298 | 2,178 |
| P4 | 416 | 80 | 26 | 17,602 | 2,521 |
| Pprogress | 404 | 72 | 6 | 17,117 | 3,373 |
| REF | 470 | 0 | 0 | 13,704 | 4,585 |

**R2 versus P4.** There were 55 R2-only wins and 48 P4-only wins, a difference of +0.95 percentage points across 736 games (paired 95% room-bootstrap interval −1.83 to +3.68). The additional 7 wins comprised 10 more successes on games REF lost and 3 fewer successes on games REF won. Operating differences were −343 expert and +696 receiver calls. Including the original 64-game trigger fit of 62 expert and 866 receiver calls gives **−281 expert** (−0.382 per game, interval −0.509 to −0.257) and **+1,562 receiver** (+2.12 per game, interval +1.49 to +2.73). Deleting any single room leaves +3 to +10 wins and 261 to 288 fewer complete expert calls. Five task families favored R2 in win count, including +11 on 82 light-inspection games. P4 won 13 more of the 225 two-object games. The family contrasts are descriptive.

**R2 versus P2 at the same release state.** The one-burst option produced 58 gains and 11 losses, or +6.39 points (interval +4.24 to +8.88). Of these, 43 restored a REF success across 32 rooms and 4 spoiled a REF success across 4 rooms. On REF failures the counts were 15 gained and 7 lost. The net advantage remains +43 to +48 wins after deletion of any room. R2 saved 1,696 operating receiver calls and added 881 operating expert calls. With fitting included the differences are −830 receiver and +943 expert. The published full REF/P2/R2 contingency table and costs agree with a direct native replay.

**Permanent-policy mixture.** The best task-independent mixture under R2's complete budget of 2,240 expert calls selects P4 with probability 0.7704 and P2 otherwise. It yields 406.82 expected wins and 18,151.14 receiver calls. R2 has 423 wins and 19,164 receiver calls, a +2.20-point difference (interval −0.43 to +4.09). The mixture was optimized again in each of 5,000 paired room draws. The point difference reaches +2.46 points at 20,000 deployments, and its interval still spans zero (−0.13 to +4.34). These are comparisons against a cohort-optimized expected budget. The interval estimates and observed differences depend on this historical room frame.

## Single-decision calibration at 0.5%

Using two room bands for calibration and the third for assessment gives marginal calibration counts 428/421/429 (loss rank 2) and conditional counts 255/256/235 (rank 1). Every threshold uses its scheduled decision-time score. Boundaries are strict, and unavailable scores cannot admit a game. Rejections include the actual cost of an extra receiver probe at a later checkpoint. Pooled losses below use the original 639 opportunities or their 373 REF-success subset, as specified. Clustered reuse makes these empirical rates.

| Ordering and denominator | Policy | Admitted | Wins | REF losses | REF-failure gains | Operating expert calls |
|---|---|---:|---:|---:|---:|---:|
| Repeat/S, marginal | P2 / R2 / P4 | 3 / 7 / 17 | 468 / 466 / 468 | 2 / 4 / 2 | 0 / 0 / 0 | 4,571 / 4,560 / 4,532 |
| Repeat/S, conditional | P2 / R2 / P4 | 1 / 1 / 6 | 469 / 469 / 469 | 1 / 1 / 1 | 0 / 0 / 0 | 4,580 / 4,580 / 4,564 |
| Pilot logistic, marginal | P2 / R2 / P4 | 7 / 11 / 18 | 469 / 469 / 468 | 2 / 2 / 4 | 1 / 1 / 2 | 4,546 / 4,537 / 4,513 |
| Pilot logistic, conditional | P2 / R2 / P4 | 7 / 7 / 4 | 469 / 468 / 469 | 2 / 2 / 1 | 1 / 0 / 0 | 4,546 / 4,555 / 4,569 |

The raw R2 empirical loss rate is 83/639 (12.99%) and its loss rate among eligible REF successes is 83/373 (22.25%). For the original marginal gate the pooled R2 loss was 4/639 (0.63%). R2 admitted all three P2 admissions and four additional games. Two additional games succeeded under REF and failed under either handback. With the learned marginal scores, all seven P2 admissions were also admitted by R2. Their paired outcomes were identical. R2's four further admissions left wins unchanged. **All 43 same-state rescues and all four spoils fell outside both own admission sets** under both scorers and both denominators.

The P2 and R2 heads each learned from 86 reached pilot checkpoints, with a Kish effective sample size of 39.21 under the frozen inverse-inclusion weights. P4 learned from 80 checkpoints with an effective size of 36.90. This evidence characterizes the original repeat/S score and these particular small-sample, 41-feature logistic heads. The ability of a differently trained public-state policy to recognize recoverable states remains open. [Training counts and weighting](heads/FIT_REPORT.json)

### Complete expert costs

Entries show actual R2 minus P2 calls for each of the three observed calibration/assessment folds. Learned accounts include the stand-alone pilot design screening and the receipt union with the gate. The complete bill sums fitting, calibration and deployment; repeated physical inputs within a task and role count once during acquisition. We compare the full paired label bank with two independently replayed acquisition schedules giving the same cutoff. REF-first acquires REF for every calibration game and opens alternatives on scored REF successes in ascending order until the loss rank is reached. Marginal prefix-first acquires all actual decision prefixes first, then opens REF and the necessary alternatives in that order.

| Scorer and denominator | Full pairs | REF-first | Prefix-first |
|---|---:|---:|---:|
| Repeat/S, marginal | +467 / +519 / +495 | +62 / +62 / +55 | +74 / +62 / +93 |
| Repeat/S, conditional | +468 / +519 / +505 | +62 / +62 / +62 | — |
| Pilot logistic, marginal | +504 / +552 / +535 | +63 / +70 / +57 | +72 / +86 / +57 |
| Pilot logistic, conditional | +504 / +564 / +541 | +63 / +76 / +63 | — |

With the original marginal ordering, REF-first rates scaled to 800 calibration and 800 deployment games imply R2 costs 34 to 62 more expert calls than P2. With learned marginal ordering the range is 43 to 70 more. Scaling observed acquisition rates to 800 is illustrative because another calibration size can change the rank and stopping time. At the later P4 checkpoint the marginal prefix-first schedule can give R2 a considerable advantage in calibration expense. Against P4, learned R2 pooled one more win and saved 734/733/784 complete expert calls across the observed folds under this schedule. Against the equally successful learned P2, R2 cost more in every fold and schedule. A favorable comparison with one later release therefore does not identify a benefit from access to re-entry under the strict rule.

## Audit scope

An independent raw-path check resolved every recorded model input against the public history and every executed action against its model receipt. It matched all 2,208 new paths and 57,655 actions, including shared pre-burst histories, checkpoint fallbacks, native wins and terminal flags. The separate simulator verifier replayed every action. A second implementation then reconstructed original scores from compact native probes, used frozen learned scores, and independently checked the 90 rule-by-fold cells and 450 complete accounts against original role/namespace receipt identities. It reproduced the two primary paired room bootstraps, room deletions, and all five permanent-mixture horizons. The separate portable scorer verifies the 1,818 learned probabilities against actual public feature vectors. [Raw path check](INDEPENDENT_SUFFIX_AUDIT.json) · [Public numerical replay](verify.py) · [Primary numerical results](EXPECTED.json.gz) · [Mixture results](PERMANENT_MIXTURE.json)

The larger development acquisition used 16,792 new receiver ledger entries and 375 expert dispatches. Settled charges at the recorded peak rates were USD 0.1386498. Four unresolved reservations top up that amount by USD 0.0058800, giving USD 0.1445298. Earlier pilot acquisition added USD 0.0365484 for 87 provider calls. The raw policy and strict-policy deployment bills above are logical model calls and separately include the fitting work required for each application. [Collection receipt](COLLECTION_RECEIPT.json)
