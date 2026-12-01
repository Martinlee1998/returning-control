# Independent native ALFWorld acquisition

The study used 64 fitting tasks, 800 calibration tasks and 800 evaluation tasks. All three branches have observed native endpoints. The fit and population replay receipts cover 5,655 and 136,551 native actions respectively. The 4,800 population records include 20 observed policy failures. They remain losses in the analysis. The win label comes from TextWorld's native `st.won`. An unresolved service or infrastructure failure would leave a null outcome and prevent complete-roster calibration.

## Offline replay

The repository's default command includes this evidence. To verify the main study alone, run from the repository root.

~~~sh
python -B evidence/native_interactive/verify.py native_primary.json
~~~

This command uses Python and NumPy. It binds the task rows to the frozen rosters and native verification receipts, reconstructs the fitted gate and policy cutoffs, verifies all 12 crossover rows and both role-specific call accounts, and reproduces the room-cluster intervals. The original compact_replay.py is also included and uses only the standard library. No simulator or model is loaded for either command.

The secondary analysis reproduces the 0.25%, 0.5% and 1% calibration tolerances and the six task-family counts using the global cutoffs. It includes both reset controls on the same 800 evaluation tasks. Each control started from reset and paid its own logical actions. Its fitting and calibration bills are zero. The paired interval and completion replay can also run on its own with `python -B evidence/native_interactive/verify_reset.py native_reset_controls.json`.

| File | Contents |
|---|---|
| FORMAL_TASKS.jsonl.gz | One compact record per frozen task. It retains eligibility, shared score, native outcomes, failures and logical calls of each of the three branches. |
| FORMAL_REPORT.json | Primary and auxiliary estimands, matched full bills, cutoff crossovers, paired intervals, acquisition and physical-accounting receipts. |
| FIT.json, SPLIT.json, ACQUISITION.json.gz | Fitting task identities, calibration and evaluation roles, and the blind physical execution order. |
| GATE.json, CONFIG.json, GEOMETRY.json, FINAL_FROZEN.json | Fitting maxima, decision settings, engineering geometry and the pre-acquisition freeze receipt. |
| fit/VERIFIED.json, population/VERIFIED.json | Complete native replay receipts and per-task native counts. |
| ORDERING_RECEIPT.json | Native triplet pattern checks and observed runtime/model metadata. |
| reset_controls/RESET_TASKS.jsonl.gz, reset_controls/ROSTER.json.gz | Two verified reset endpoints per evaluation task and their frozen execution order. |
| reset_controls/RESET_REPORT.json | Complete reset native report, per-role logical totals, paired differences and separate physical billing scopes. |
| FINAL_NATIVE_RESOURCE_AUDIT.json | Recorded terminal causes, physical receiver work and cache reuse by scope, with logical and native totals cross-checked against the task ledgers. |
| SECONDARY_WITH_CONTROLS.json, SECONDARY_TABLES_WITH_CONTROLS.md | Tolerance and six-family results, including both reset policies. |
| POSTHOC_RESET_MIX.json | Algebraic expectation of assigning whole-task reset policies to match expected expert calls. |
| MARGINAL_FIXED_RESCUES.json | Recorded public action histories for the two evaluation gains under re-entry at the same marginal permanent cutoff. |

## Cost accounts

For a calibrated policy, the logical full bill adds the common 64-task fitting bank, the within-task union of reference and that cutoff's learner during calibration, and the selected evaluation path. Each total is reported separately for receiver and expert. For example, re-entry at the permanent cutoff uses the permanent calibration acquisition and the resulting re-entry deployment path. One reference outcome is credited per fit or calibration task in full-workload completions. The acquisition of all measured arms and provider dispatches, retries, cache reuse, device timing, tokens and dollars are separate research accounts.

The distributed primary report is the canonical snapshot made before reset-control acquisition. Its physical ledger stops at ID 98138, comprising 85,262 local receiver rows and 12,876 expert rows. The portable replay reads the saved receipt and never opens the shared database. The optional reporting update limits its physical aggregates to that boundary. Its verification receipt records an exact match to the canonical physical account after control records had been appended, with both primary artifacts unchanged.

The reset report records incremental control dispatches separately from the combined provider ledger. The portable verifier checks that subtracting the incremental reservations, dispatches, token counts and charges from the combined amounts recovers the original primary physical receipt. The full logical policy bills continue treating each executed policy separately, even when a physical response was reused across experiments.

The post-hoc mixture assigns Flash alone at reset with probability equal to the evaluated policy's expert calls divided by 16,422. Otherwise it assigns the receiver alone. The completion and receiver-call expectations use the two observed reset paths. No randomized router was executed. The calculation matches expected evaluation expert calls and gives no equivalence of total compute, monetary cost or risk.

## Original native execution

See the [native experiment source and runtime notes](../../experiments/native_alfworld/). The original archive names in the freeze receipts identify snapshots whose source files are expanded in that directory.
