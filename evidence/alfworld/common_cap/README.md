# Common four-action cap in ALFWorld

From this directory, with Python 3.10+ and NumPy, run

```sh
python -B cap_analysis.py
```

Use `--ledger-dir` to specify an alternate location for the original official and additional-room ledgers and their verification helpers. The program checks both protocol digests, regenerates the two locked duration permutations, checks overlapping outcomes against the original branches, and recomputes the paired counts and room-aware percentile intervals.

Each record in `newroom_cap96.jsonl.gz` contains the native actions in the shared initial prefix and up to four subsequent expert actions. The three policies' handoff durations index the same task's `branches` dictionary. Each distinct duration has the public state hash, terminal indicator and both receivers' native outcomes and suffix actions. For new 4B executions, the record includes each public prompt's SHA-256 cache key. Native success is the simulator's win flag within the common 40-action total horizon. Counts at a terminal handoff inherit the existing endpoint. For official tasks the original ledger already contains all four forced-duration branches.

The original task ID, cohort and asset hash identify each game. The original trace manifest's source hash, public-program receipt digest and per-continuation receipt hashes link the compact release to the original full traces. These digests permit identification of source runs. Recalculating the numerical contrasts uses the bundled records. Executing a new native branch requires the original games, environment, controller code and model weights.

* `PROTOCOL.md` and `FREEZE.txt` record the four-action cap protocol and its timestamped digest. The earlier uncapped results were known when this follow-up was designed.
* `MATCH_PROTOCOL.md`, `MATCH_FREEZE.txt` and `ASSIGNMENT.json` document the separately frozen equal-cost control. `duration_assignment.py` reconstructs it from the original capacity and cost fields. The numbered durations measure expert actions after the common prefix. Reassignment visits longer durations first and uses a seeded random tie ordering and recipient draw. The matched comparison is conditional on that assignment.
* The native execution and export ran in the original project environment. Exact source snapshots and previously executed greedy receiver suffixes were reused only when the complete public state agreed. Other continuations replayed the expert prefix and executed the frozen model or program from that state.
* `audit_native.py` replayed every released suffix from its verified state in a separate native pass. Its receipt matches all 234 outcomes from 117 distinct task--duration states across 96 tasks. Of the 234 outcomes, 156 required a new native receiver continuation, 54 reused the original handoff snapshot, four used the remainder of an already executed 4B suffix and 20 inherited a terminal state.
* `cap_analysis.py` reports each policy's total wins and logical expert calls, matched gains/losses and subgroup counts for the first event occurring by four, occurring later, or never occurring. Percentile intervals use exact convolution of the empirical bootstrap distribution. The four official rooms are fixed strata with tasks resampled within room. The additional-room bootstrap draws 48 intact pairs of tasks.

The all_assignments subdirectory reconstructs the expectation or bounds over the feasible duration assignments. Its partial support leaves 109 additional-room 4B cells unobserved. The recorded audit scripts are kept to verify source digests. Their native runtime is external to the numerical supplement.
