# Returning Control After Expert Consultation in Sequential Language Tasks

Research code and numerical evidence for Yanqi Li's study of when a cheaper executor should regain control after an expert consultation, and whether it should retain the option to consult again. The comparisons distinguish permanent handback from re-entry and count expert calls during calibration as well as deployment.

On 5,877 SCONE tasks, recalibrating for re-entry saved 409 expert calls including calibration and added 5.07 completions in exact expectation over random calibration and deployment half-splits, averaged across five listener fits. On 800 held-out ALFWorld tasks, re-entry at the permanent cutoff restored two completions. With separate calibration, its deployment change was +2 completions and +14 expert calls under marginal calibration over eligible tasks, or −2 completions and −63 calls when calibrating conditional loss of reference successes.

The complete cost depends on how calibration labels are acquired. The registered full-pair procedure spent 887 additional expert calls for re-entry. A reference-first ordered acquisition replay recovers exactly the same cutoffs and outcomes with far fewer alternative paths. Including fitting, calibration and deployment, re-entry then uses 24 additional expert calls for two additional completions marginally, or saves 55 calls with two fewer completions conditionally. Marginal prefix-first acquisition reduces both absolute bills further and gives a 40-call re-entry premium. These acquisition comparisons preserve the original native success labels and risk denominators.

A later development study acquired 2,208 native continuations on 736 historical tasks in 65 rooms outside a 96-task pilot. At the same two-action handback, re-entry completed 423 tasks to permanent return's 376: it rescued 43 reference successes in 32 rooms and spoiled four, with a higher complete expert bill. Against permanent return after four actions, it gained seven completions and used 281 fewer complete expert calls, while adding 1,562 receiver calls. The paired completion interval was −1.83 to +3.68 percentage points. Both frozen strict scorers excluded every observed same-state rescue at 0.5%. These results document recovery at a second release time without establishing a strict calibrated expert-call advantage over matched permanent return. The study protocol, native verification summaries, complete costs and permanent-mixture controls are included in the [timing evidence](evidence/native_development/timing_development/).

A paired rescue-timing study then acquired 540 native paths on 180 sampled development tasks. Waiting two more receiver actions before the same maximum three-action rescue helped 15 tasks and harmed 11 relative to immediate rescue, across 14 rooms. A learned timing controller restored six reference successes in six rooms and spoiled one at the same 33 trial handbacks. With its own nominal 0.5% gate, it completed 467 of 736 tasks versus 469 for a permanent selector sharing the common action-value heads. It saved 61 operating expert calls but used 636 more after training and calibration across three separately charged rotations. The [rescue-timing evidence](evidence/native_development/rescue_timing/) includes the frozen policy, fixed-rescue controls, public trajectory examples and NumPy replays. All 612 newly acquired paths passed native replay. The next study used the 1,741 reserved games for design and calibration.

On 303 additional trials with human instructions, the [quantity and progress rule](evidence/quantity_return/) completed 219 tasks compared with 208 under the grammar schedule. Both lost the same reference win in 267 opportunities. The eleven gains came from eleven familiar rooms and all involved tasks where the grammar schedule would have kept control. Ten required moving two objects. Including calibration, the new rule saved 123 Flash and 452 Qwen calls and required 271 more simulator actions. A partial-parse alternative completed 214 tasks and a broader plural rule completed 220.

On [583 further trials](evidence/progress_return/) in familiar rooms, the primary adaptive policy completed 410 tasks against 341 for the broader rule. It lost four reference successes in 566 opportunities, exceeding the 0.5% target. Changing the handback rule alone while retaining full interpretation yielded 418 completions and one lost reference success. This saved 2,203 Qwen calls and 265 Flash calls including full calibration. Longer translations added $0.42 at uncached rates, and the simulator executed 744 more actions. A more permissive handback at command 20 completed 417 tasks.

On [291 held-out human instructions](evidence/destination_check/) for familiar games, the checked rule completed 246 tasks against 224 for the broader rule. Both preserved all 117 actionable reference wins. The destination check itself kept one reference win but gave up three other completions. With a shared full interpreter the timing change yielded 249 wins, and a permissive late return gave 251. The checked rule saved 584 Qwen and 158 Flash calls in deployment. With one full calibration it saved 584 Qwen calls, used 44 additional Flash calls and took 1,120 extra actions.

After a Flash service update, we [repeated interpretation](evidence/service_repeat/) with the same reference actions and thresholds. Checked progress completed 248 tasks against 224. The advantage changed by 0.69 percentage points across runs (95% paired room interval from -1.14 to 2.33). Both policies again retained all 117 actionable reference wins.

With [second descriptions of all 2,341 games](evidence/second_instruction/), checked progress completed 1,795 tasks against 1,590, but lost 11 reference wins in 2,154 opportunities. The observed 0.5% criterion allowed ten. Holding the full interpreter fixed, progress completed 1,842 tasks, lost nine reference wins and saved 6,849 Qwen and 1,519 Flash calls including calibration. The uncached Flash bill increased by $0.089.

On the [third descriptions](evidence/confirmed_return/), the same cascade interpreter served both timing rules. Progress completed 1,805 games against 1,570 and saved 7,985 Qwen calls, 1,495 Flash calls, 1,857 actions and $0.222 at uncached rates, including calibration. It lost 15 reference successes among 2,156 opportunities. Broad lost 13. The limit was ten.

The [5080 study](evidence/platform_return/) repeated calibration and deployment from the original descriptions of familiar games. Accounting for the amount of search left to do gave 1,218 completions against 1,190 for progress and lost three reference wins in 1,529 opportunities. Search used fewer calls and actions and saved $0.053 at uncached rates, including calibration.

On [second descriptions of those 1,692 games](evidence/search_handoff/), the 4080 run gave 1,404 completions for search and 1,363 for progress. Search improved all four cost totals. It lost nine reference successes in 1,526 opportunities, two above the limit. Progress lost twelve.

With [third descriptions on the 5080](evidence/replication_return/), search completed 1,160 tasks and progress completed 1,139. Search met the loss limit exactly. The saving of USD 0.0073 at uncached peak prices disappeared at recorded cache and time rates. These games and the calibration are shared with the first-description run.

[Allowing more time for two deliveries](evidence/quantity_search/) gained four completions on the 4080 relative to the same rule without the quantity distinction. Requiring a listed destination cost twelve against the original search rule. The variant missed the joint criterion on both systems.

## Reproduce the numerical results

Use Python 3.10 or newer. From the repository root, install NumPy and run the replay.

```sh
python -m pip install -r requirements.txt
python reproduce.py --output-dir replay
```

Use a new or empty output directory. The replay works offline with the distributed ledgers and prints `PASS` after the numerical checks. It writes `replay/table_inputs.json` plus underlying summaries and logs. Omit `--output-dir` for a check with temporary outputs. Run without Python's `-O` option so the assertions remain enabled.

With Python 3.11 or newer, the optional local refit repeats the learned ranking and return-policy fits using the bundled numerical inputs. Use a separate output directory.

```sh
python -m pip install -r requirements-refit.txt
python reproduce.py --refit --output-dir refit
```

## Code and data

| Location | Contents |
|---|---|
| [`evidence/scone/`](evidence/scone/) and [`evidence/scone_extensions/`](evidence/scone_extensions/) | SCONE ledgers, policy replays, split checks, five listener fits, learned rankings and margin sensitivity. |
| [`evidence/conditional_risk/`](evidence/conditional_risk/), [`evidence/external_return/`](evidence/external_return/) and [`evidence/restart_stress/`](evidence/restart_stress/) | Conditional calibration, comparison policies and simulated restart substitutions checked against recorded native branches. |
| [`evidence/alfworld/`](evidence/alfworld/) and [`evidence/native_interactive/`](evidence/native_interactive/) | Household crossover and independent native studies, reset controls, logical cost ledgers and a frozen public-observation receiver with a recorded action fixture. |
| [`evidence/native_development/`](evidence/native_development/) | Public-state and training-budget comparisons, exact ordered acquisition, handback and rescue timing, and learned whole-policy control with independent numerical replays. |
| [`evidence/quantity_return/`](evidence/quantity_return/) | Handback decisions from observed instruction and pickup cues, paired room comparisons, matched offer simulations and complete resource accounts. |
| [`evidence/progress_return/`](evidence/progress_return/) | Timing and interpreter effort on a further 583 trials, calibration costs, matched offer counts and sensitivity to three transport failures. |
| [`evidence/destination_check/`](evidence/destination_check/) | Navigation menu checks, held-out human instructions and the cost of sharing calibration. |
| [`evidence/service_repeat/`](evidence/service_repeat/) | Paired interpreter replication, original expert fingerprint groups and transport sensitivity. |
| [`evidence/second_instruction/`](evidence/second_instruction/) | Second descriptions, all five cohorts, matched room intervals and sensitivity to six disrupted calls. |
| [`evidence/confirmed_return/`](evidence/confirmed_return/) | Third descriptions, paired timing rules using the same interpreter, costs and two empty responses. |
| [`evidence/platform_return/`](evidence/platform_return/) | First descriptions on a second system, independent calibration and four timing rules. |
| [`evidence/search_handoff/`](evidence/search_handoff/) | Second descriptions, search decisions, 37 timing rules and one empty response. |
| [`evidence/replication_return/`](evidence/replication_return/) | Fixed 5080 calibration on third descriptions, historical groups and prices. |
| [`evidence/quantity_search/`](evidence/quantity_search/) | Quantity and destination checks, nine timing rules and matched outcomes. |
| [`experiments/native_alfworld/`](experiments/native_alfworld/) | Original native acquisition, branch policy, and reporting source snapshots with runtime and dependency notes. |
| [`evidence/`](evidence/) | Complete replay guide, including additional analyses and provenance checks. |

The numerical replay reconstructs comparisons from recorded branch endpoints, actions and model scores. The optional refit trains downstream ranking and decision policies. Re-running the native collection requires additional simulator assets, model weights, Linux runtime dependencies and provider access. Original SCONE listener training depends on the pinned upstream implementation and the original DyNet pipeline. The training method, split verifier and checkpoint selections are documented in [listener training](evidence/scone_extensions/TRAINING_METHOD.md) and [the SCONE split guide](evidence/scone/source_split/README.md).

Cite the paper using [`CITATION.cff`](CITATION.cff). Upstream software and data remain subject to their own terms.
