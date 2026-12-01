# Frozen ALFWorld public receiver

The receiver accepts the initial public observation with its task text, executed action and observation history, current public observation, and current admissible menu. It applies the frozen `strong(Ordinary(), ...)` policy followed by `repair(..., "both")`, as in the official crossover and additional-room rollouts. The decision code reads the initial observation, history and menu. The latest action feedback is also present in the history. The policy uses the original development location frequencies from 582 public inspections on 25 tasks. The frequency table carries coverage IDs for provenance. The running receiver reads only the aggregate inspection and presence counts.

The numerical package contains the decision functions rather than the model or environment runners. These callers choose when to invoke the receiver, execute the result and record the endpoint separately. The receiver has no input for a game identifier, PDDL state, reward, win flag, planner, or future observation. It parses bindings, reconstructs state and breaks ties from the public inputs. The torch-free decision fragments preserve the original action logic, including menu ordering and the two repair routes.

| Bundled file | Original source and retained behavior |
|---|---|
| actors.py | scripts/natural_native_20261110/actors.py, task parser and public replay plus Ordinary |
| public_binding.py | scripts/natural_native_20261110/public_binding.py, copied whole |
| search_receiver.py | scripts/natural_native_20261110/search_receiver.py, public location scoring and search tie order |
| rollout.py | scripts/natural_event_20261110/rollout.py, strong |
| posthoc_receiver.py | scripts/natural_event_20261110/posthoc_receiver.py, repair |
| DEV_LOCATION_MODEL.json | results/natural_native_20261110/DEV_LOCATION_MODEL.json, copied byte for byte |

SOURCE_MAP.json records the six frozen source digests, original runner digests, fragment ranges and extracted file hashes. The source digests agree with both the official reset and official crossover freeze receipts. The official and additional-room runner sources agree with their recorded digests. The extraction removes unused native and learned-model imports, keeps the original statement bodies, and changes one import inside strong to a package-relative import. extract_frozen.py can regenerate the same fragments from a checkout with those archived files and receipts.

The program was fixed before its official executions. The official crossover comparison was registered after the program's reset performance had been inspected.

## Recorded-action check

Run from the repository root.

~~~sh
python -B evidence/alfworld/public_receiver/verify.py
~~~

The fixture comes from official task 0a42210ac205a203 at the feedback_fixed4 handback. The original native replay hands back after action seven, `take pencil 1 from desk 2`. The fixture contains the input from the corresponding archived checkpoint and the program's recorded next action from its crossover receipt. The initial draft is `go to shelf 1`. The public history records the lamp at desk 1, so the repair chooses `go to desk 1`, matching the saved action. The fixture tests only that decision. The source archive paths and hashes used to project the fixture are kept apart from the public inputs.

To use the receiver with another public state, change to this directory's parent and pass a JSON object with `initial`, `history`, `observation` and `admissible`.

~~~sh
python -B -m public_receiver < public_state.json
~~~

A complete rerun of the original experiments requires the upstream corpus, native environment and model executors. Neither the action check nor the portable numerical replay loads them.
