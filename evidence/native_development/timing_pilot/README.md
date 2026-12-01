# Pilot timing numerical replay

This development pilot sampled 96 games from the 928 historical games in the 43 original trigger-fitting rooms. The sampled games cover 35 rooms. The original trigger-fitting data, the pilot sample and the larger 736-game study have distinct roles. The pilot uses native simulator success within 40 actions and has no fitted 0.5% cutoff.

Point the verifier at the shared original native table and the portable burst-veto evidence directory. Python 3.10 or later and NumPy are required. The optional `--output` argument writes the recalculated estimates and checks.

```sh
python verify.py --formal ../../native_interactive/FORMAL_TASKS.jsonl.gz --veto ../burst_veto
```

## Inputs

- `public_design.json.gz` gives the first public readiness stratum for every historical-frame task. For sampled tasks it also records whether each later receiver probe yielded a valid repeat flag and pre-choice score, and the 12 numerical features of each actual veto candidate. The scorer takes the column order and fixed coefficients from the shared veto package.
- `native_sample.json.gz` supplies each sampled game's four new P2/R2/P4/R4 native endpoints, executed role counts, logical receipt sequences by source and role, release step, re-entry step and fallback. The original reference receipt groups support paired acquisition costs. The three historical anchors take their success, action count and logical costs from the original table. Their additional release/executed-role metadata support timing comparisons.
- `receipt.json` gives the collection verifier's aggregate counts, settled expert charges, recorded fallbacks, frame counts and sample allocation. Receipt integers in the task data are remapped independently within each game, role and archive. This preserves within-game overlap and the separate old and pilot sources. Three old receiver receipts were shared across games. The historical cross-game unique count is an aggregate from the source ledger.
- `expected.json.gz` contains the comparison targets taken from the primary pilot analysis, the exact-frame sensitivity and the historical veto-transfer calculation. The verifier reconstructs the statistics with the preceding inputs before comparing them. Native replay of simulator actions, legality, public observations and terminal flags was completed in the original environment. This small package reproduces the numerical analysis and checks its correspondence with the aggregate verifier receipt.

## Sampling and comparisons

| First public readiness stratum | Frame | Sample | Weight per sampled game |
|---|---:|---:|---:|
| After one expert action | 139 | 20 | 6.95 |
| After two expert actions | 71 | 24 | 2.95833 |
| After four expert actions | 74 | 24 | 3.08333 |
| Eligible, no marker | 600 | 20 | 30 |
| Originally ineligible | 44 | 8 | 5.5 |

The verifier rebuilds the seeded roster from the task IDs and frozen strata. It computes 9 policies, 65 paired comparisons, room-deletion checks and raw complete costs at 800, 5,000, 10,000 and 20,000 deployments, with paired within-stratum bootstrap intervals and finite-population standard errors. Raw R includes the original trigger fit of 866 receiver and 62 expert calls. The role-specific hypothetical paired calibration costs describe full pair acquisition only. The pilot produced no population-level risk certificate.

At the same two-action return, R rescued 11 reference successes across nine rooms and spoiled none. Against P4 the stratified R2 completion difference was +2.32 percentage points (95% paired interval −3.59 to +10.73), with eight R-only and 11 P-only sample wins. Neither R1 nor R2 remained on the specified favorable side of the complete-cost frontier after every room deletion.

The secondary anchored calculation uses all 928 archived P1/R1/REF outcomes. The progress policy's branch is known for all 139 early-marker games and all 644 no-marker or ineligible games. Only the remaining 145 matched later-marker games require estimation from the two later-marker samples of 24 each. Exact full-frame P1/R1/REF completion was 33.62%/40.52%/50.32%. Estimated anchored progress P/R completion was 40.80%/44.88%. The fixed-veto calculation independently reconstructs the buy decision and corresponding native path for all four timing rules. The pilot games are disjoint from its 128-task training roster and share the same historical room frame.

The 384 later paths contain 9,986 verified native actions. Physical acquisition required 2,971 new receiver evaluations and 87 settled expert dispatches at USD 0.0365484. Logical deployment counts and estimated future operating costs are reported separately from these original physical acquisitions.

`PROTOCOL.md` preserves the pilot's specified full-pair planning account. The separate `../acquisition/` study describes cheaper ordered calibration schedules; they do not change this pilot's raw native outcomes. The manuscript reports the pilot in Supplementary Section S10.
