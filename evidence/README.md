# Numerical supplement

From the repository root, run

~~~sh
python -B evidence/reproduce.py
~~~

The replay uses Python 3.10 or later and NumPy. It works offline with the distributed records and prints PASS after the numerical checks. Use a new or empty output directory to keep the reconstructed tables, summaries and logs.

~~~sh
python -B evidence/reproduce.py --output-dir replay
~~~

The original replay scripts are preserved where possible. The portable entry point uses the numeric inputs to the figures. The four manuscript figure PDFs are separate from this directory.

| Evidence | Replay or saved outputs |
|---|---|
| SCONE main comparison and cutoff checks | [scone](scone/) contains the compact task and branch ledger, recorded scores and reference summaries. The replay reconstructs both entry rosters, the full-bill and held-deployment comparison, paired intervals, 10,000 calibration splits and alternative endpoint checks. The generated table_inputs.json contains the primary and external-return tables. |
| Shared learned rankings | [fair_rankers](scone/fair_rankers/) contains public numerical inputs, frozen scores, acquisition bills and exact split calculations. |
| Additional SCONE fits and expert margins | [scone_extensions](scone_extensions/) reproduces the five-fit fixed and exact results, the frozen learned-ranking repetition and all four margins on the original risk roster. It includes the complete compact native projections, training selection records and verification receipts. |
| Conditional protection of reference successes | [conditional_risk](conditional_risk/) contains the protocol, summary and script for both calibration designs. The 10,000 paired draws are regenerated on demand. |
| Restart action substitution and ordering | [restart_stress](restart_stress/) contains the frozen random draws and both recorded legal candidate endpoints, the simulated rate results and the separate native ordering audit. The replay checks exact zero-rate identity against the reconstructed original ledger, then verifies all rates and the candidate substitution counts. |
| External return criteria | [external_return](external_return/) contains the protocol, all out-of-fold candidate statistics and frozen decisions, query identity annotations, isolated formal labels and the scoring script. |
| First-call allocation | [uniform_entry](scone/uniform_entry/) contains the exact uniform lottery records. [entry_granularity](entry_granularity/) reconstructs the nested two-, four- and eight-task comparisons from the same immediate-return branches. |
| Household comparisons | [alfworld](alfworld/) contains paired records on 134 official and 96 additional tasks, wait-cap comparisons, and bounds for the incomplete assignment support. [public_receiver](alfworld/public_receiver/) includes the frozen program's decision code and a recorded native action fixture. |
| Independent native ALFWorld study | [native_interactive](native_interactive/) contains the 64 fitting, 800 calibration and 800 evaluation task records, logical role-specific bills, frozen sources and native verification receipts. The replay reconstructs the primary cutoffs and crossovers, both 800-task reset controls, and the tolerance and six-family analyses. |
| Public-state and timed native handback development | [native_development](native_development/) contains the learned-return studies, ordered acquisition, the 96-task timing pilot, the 736-task timing study and the subsequent [rescue-timing study](native_development/rescue_timing/). The replay checks original outcomes, frozen scores, thresholds, complete costs, paired rescue delays and the final controller's same-mask and own-gate comparisons. |
| Data provenance and endpoints | [audit](audit/) contains the margin-development panel, canonical identifier mapping, compact source signatures, and the strict endpoint audit. The replay also checks the program's public-inspection coverage against both household cohorts. |
| Secondary measurements | [secondary](secondary/) preserves archived timing, model-size and ensemble counts. |

For an optional local refit of the learned comparisons, install scikit-learn 1.9.1 and run

~~~sh
python -B evidence/reproduce.py --refit
~~~

The refit repeats the training-only folds, posterior sampling, policy selection and first-loss calibration using the distributed numerical records. It includes the original forest recipe for the three added listeners. The optional full source-split verifier accepts the twelve pinned upstream public SCONE TSVs. The default replay verifies their compact signatures and archived split assignments without downloading the original text or state files. [Full source-split verifier](scone/source_split/README.md)

This supplement replays recorded actions, branch outcomes and model scores. The strict endpoint audit checks projected native labels and recorded boundary-case action masks. Timing and native-execution receipts describe the original environment. Re-executing the original language models, simulators or listener training requires upstream software, corpus releases and the original experiment environment. The [public repository](https://github.com/Martinlee1998/returning-control) contains the numerical evidence, offline replay code and native ALFWorld source snapshots. From the repository root, run `python reproduce.py --output-dir replay`. Original third-party data and software remain subject to their respective upstream terms.

The restart stress varies the probability of selecting the other legal candidate after returning control and consulting again. It uses recorded native continuations under an imposed substitution rule. The rates describe the simulation. The native ordering audit uses the original actions and outcomes.

The independent native ALFWorld records and their numerical replay are included. End-to-end simulator and model execution requires the original research dependencies described in the native study's README.

[Quantity and progress](quantity_return/) covers the later study of human instructions. The replay rebuilds 16 offer schedules on 2,044 trials, calibrates them and reports the paired results for the 303 reserved trials in `quantity_return.json`. The file includes the separate costs of calibration and deployment, room intervals and the distinction between introducing a handback and moving it earlier.

[Handback after a confirmed action](progress_return/) compares 27 schedules with three ways of interpreting instructions. The four earlier populations informed development. The further 583 trials test the frozen policies. See `progress_return.json` for the paired results, two calibration accounts, the matched allocation experiment and the sensitivity to empty provider responses. The prespecified adaptive rule exceeded its observed loss target. The comparison at fixed interpreter effort met it.

[Checking the proposed destination](destination_check/) tests 291 human instructions on games previously used with template goals. See `destination_check.json` for the four rejected offers, the ten comparisons and the trade-off between deployment and calibration costs. The five-sample reuse calculation includes development data.

[Repeating the interpretations](service_repeat/) holds the same 291 tasks and all reference actions fixed across a provider update. See `service_repeat.json` for reference fingerprint groups, decision changes and bounds for two empty responses.

[Second human instructions](second_instruction/) reruns all five samples from reset. The primary comparison exceeded its loss target by one. The last comparison isolates timing at fixed interpreter effort. See `second_instruction.json`.

[Third human instructions](confirmed_return/) use a shared interpreter to compare progress and broad. Progress gained 235 completions and reduced all four primary costs. Both policies lost more reference wins than the observed 0.5% criterion allowed. See `confirmed_return.json`.

[Platform sensitivity](platform_return/) uses 577 calibration and 1,692 deployment games with their original descriptions. Search gained 28 completions over progress and lost three reference wins in 1,529 opportunities. See `platform_return.json` for the four policies, rooms and costs.

[Second descriptions on the transfer games](search_handoff/) compare search with progress on the 4080. The new rule gained 41 completions and reduced the four costs, but lost nine reference successes where seven were allowed. See `search_handoff.json` for the 37 timings and the transport sensitivity calculation.

The [fixed-cutoff replication](replication_return/) uses third descriptions of the same 1,692 games and the original 5080 calibration. Search gained 21 completions relative to progress, lost seven reference successes in 1,530 opportunities and reduced all four cost totals at peak prices. At recorded cache and time rates it cost USD 0.0051 more.

The [quantity comparison](quantity_search/) tests whether an earlier handback helps a program making two deliveries. The 4080 comparison gained 17 completions relative to progress but missed the loss criterion. A separate analysis of the 5080 replication gained 14. Both room intervals include zero. The matched analysis links the three runs by game and checks repeated instructions.
