# ALFWorld numerical companion

The frozen hand-written receiver, development inspection counts and an action check from a saved native handback are in [public_receiver](public_receiver/). The default numerical replay includes this decision check.

Run the following command with Python 3 and NumPy. The verifier reads the two gzip-compressed JSON Lines files next to the script. An optional directory argument selects another copy of the ledgers.

```sh
python verify.py
```

The output gives the event-versus-duration and same-trigger outcome tables, the immediate-program comparison on the 96 additional tasks, and the transfer of the two source rankings. All comparisons use one original task as their unit. A win requires native success within 40 actions from reset, counting every executor. The first four actions belong to the base model unless the task ends sooner.

## Samples and comparisons

- **Official.** All 134 tasks in the official unseen-validation split belong to four previously used rooms. The event policy gives the receiver control at the first confirmed operation or after four expert actions. A task can therefore reach the four-action cap and return without a trigger. The duration control weights that same task's four recorded fixed-duration branches by (1,0,1,10)/12, the frozen development distribution. The verifier resamples paired task differences within each of the four fixed rooms, retaining room sizes and the original roster order (10,000 draws, seed 181132). The program timing comparison was added after the program-from-reset result was known. Its zero-width interval reflects identical program endpoints across timings on every recorded official task.
- **Additional rooms.** The 96 tasks come from the official training split, two per room in 48 rooms outside documented prior project use. Here the first event can occur after the fourth expert action. Without an event the expert continues to termination or the horizon. The cost-matched control reassigns the observed expert durations to tasks with sufficient capacity. The verifier checks the single frozen assignment and resamples the 48 intact room pairs (5,000 draws, seed 181118). These intervals condition on that assignment. A separate development-duration control was assigned before target execution.
- **Same-trigger outcomes.** The verifier uses `trigger_open` to compare continuing with the expert versus releasing to a receiver from the same nonterminal state. This yields 33 official states and 35 additional-room states. Six more new-room tasks ended in success at the trigger. The full-workload comparison retains them. On the 55 new-room tasks without an event, the immediate program and the event policy both won 2, only the immediate program won 48, and both failed 5. Each of the 48 discordant tasks used all 36 expert actions after entry.
- **Ranking transfer.** Only a nonterminal trigger in expert actions 1–4 qualifies in both samples. For each receiver, the source groups estimate smoothed paired advantage and receiver failure. A fixed SHA-256 order resolves ties. The top half, rounded down, retain the expert. Tasks without an eligible trigger follow their full expert trajectory. The two rankings selected identical tasks for each receiver in the 11 eligible target cases.

The [matched four-action experiment](common_cap/README.md) repeats the timing comparison on both cohorts with a common cap and reassigns the observed event durations at the same total expert cost. It includes native action traces for the additional rooms and a replay receipt.

The [expectation over feasible reassignments](common_cap/all_assignments/PROTOCOL.md) averages the capped comparison over its entire assignment rule. The numerical check uses task-specific capacities and the native outcome at each positive-weight duration.

## Ledger fields

Each line is one task. The gzip files contain 134 or 96 lines in roster order.

| Field | Definition |
|---|---|
| `game_id`, `id`, `room`, `family` | Public-release relative asset path, its first 16 SHA-256 hex characters, source room and task family. These are provenance and grouping variables. |
| `entry_active` | The common four-action prefix left an opportunity to act. |
| `trigger_step`, `trigger_open` | Native action number of the first qualifying public operation in the sample's observation window; null if absent. An open trigger leaves a receiver action available. |
| `goal_count_change` | Offline change at the trigger in the maximum number of dynamic goal conditions satisfied under one consistent binding. Null without a trigger. |
| `early_group` | Public operation group on an eligible early trigger, or null. Used for the ranking transfer only. |
| `expert_full_win`, `expert_full_calls` | Endpoint and logical expert calls if the expert completes the episode after the base prefix. |
| `immediate`, `event` | Paired policy records. The immediate receiver takes control after the base prefix with zero expert calls. Each record contains `expert_calls`, `base_win` (4B receiver) and `program_win`. A terminal state contributes its inherited endpoint. |
| Official `fixed`, `reset_program_win`, `exposure` | Four paired policy records in planned duration order 1, 2, 3, 4; the independent program endpoint from reset; and prior project exposure category. Early endings truncate actual expert costs. |
| New-room `matched`, `matched_donor`, `dev` | Cost-matched paired policy record, ID of the task whose realized duration was assigned, and the paired policy record for the prospective development-duration control. In the measured timing arms each expert call issued one native expert action. |

## Timing outcomes and the worked example

Figure 4 pairs the immediate and event-based outcomes of each receiver on all 96 additional tasks. The four categories partition that cohort. The event details are observed on the waiting branch.

[The pencil example](pencil_example.json) preserves the actions and observations from the official task discussed in the household section. The source comparison records the same public action history in the four-expert-action arm and the event-to-4B arm. Consequently, the expert's observed step-8 action in the former establishes the 4B receiver's first action in the latter. The case file separates these public events from evaluator-only goal counts, native outcomes and trace-alignment evidence. The actor could use the public text and admissible commands. Task IDs, offline completion flags and the remaining unsatisfied predicate are analyst information.

[The aggregate receipts](aggregate_receipts.json) preserve three quantities whose granular source inputs are outside this compact release. These are the new-room program-from-reset win count, expert input-token totals for the two matched-cost arms, and the official opening-text-cluster sensitivity interval. The verifier recomputes the two tables' primary intervals directly from the task ledgers. The 86 immediate-program wins in the new rooms can also be recomputed directly. The separate reset policy's 86 wins are available here as an aggregate.

The public artifact paths identify the underlying ALFWorld tasks. The ledgers contain measured continuations and can support alternative summaries of those continuations. Simulating a new action would require the environment state and controller.

## Source records

Source names below are relative to the study's `results/deadline_20261118/` directory. Running the verifier requires only the files in this companion.

| Material | Source |
|---|---|
| Official roster, paired endpoints, expert costs and reset | `alfworld_official_return/TASKS.jsonl`, `alfworld_receiver_crossover/{episodes,handoff_labels}.jsonl`, `alfworld_official_return/official_public_receiver/ungated/episodes.jsonl` |
| Additional-room roster, paired endpoints for Fig. 4, duration assignment | `alfworld_newroom_timing/selection/tasks.jsonl`, `alfworld_newroom_timing/analysis/handoff_labels.jsonl`, `alfworld_newroom_timing/MATCH.json` |
| Early groups, full expert endpoints and calls | `alfworld_receiver_value_transfer/{SOURCE134_ROWS,TARGET96_ROWS}.jsonl` |
| Goal transitions and official pencil example | `alfworld_event_audit/{official134,newroom96}_FACTS_COMPACT.json`; the example's `provenance` object names the original public-event, detailed fact, receiver and trajectory comparison records |
| Aggregate receipts | `alfworld_newroom_timing/analysis/SUMMARY.json`, `alfworld_official_return/OPENING_CLUSTER_SENSITIVITY.json` |


### Transfer of an early-event ranking

The two scores were estimated on 33 nonterminal official events, grouping publicly observed operations as target pickup, requested processing or correct destination, and other. Within a group of size n with e expert wins and v receiver wins, paired advantage was (e−v)/(n+2) and receiver failure was (n−v+1)/(n+2). There were 20 source pickups; 4B failed on 18, while the expert had ten more wins than 4B. Both rankings and their independent hash tie ordering were fixed before evaluating the additional rooms.

Only first nonterminal events within four expert actions were eligible on the new tasks. Nine were pickups and two were requested processing or correct placement. The highest-ranked five kept the expert; the remaining six handed back. A task without an eligible event retained the expert to the episode limit or termination. Both rankings selected the same five for a given receiver. The two policies consequently agreed at 27/96 wins and 2,626 expert calls with 4B, and 30/96 and 2,649 calls with the program.
