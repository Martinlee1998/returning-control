# Returning Control After Expert Consultation in Sequential Language Tasks

Research code and numerical evidence for Yanqi Li's study of when a cheaper executor should regain control after an expert consultation, and whether it should retain the option to consult again. The comparisons distinguish permanent handback from re-entry and count expert calls during calibration as well as deployment.

On 5,877 SCONE tasks, recalibrating for re-entry saved 409 expert calls including calibration and added 5.07 completions in exact expectation over random calibration and deployment half-splits, averaged across five listener fits. On 800 held-out ALFWorld tasks, re-entry at the permanent cutoff restored two completions. With separate calibration, the re-entry cutoff required 887 more calibration expert calls under each of the two risk criteria. Its deployment change was +2 completions and +14 expert calls under marginal calibration over eligible tasks, or −2 completions and −63 calls when calibrating conditional loss of reference successes. These are results for the recorded cohorts and policies.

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
| [`experiments/native_alfworld/`](experiments/native_alfworld/) | Original native acquisition, branch policy, and reporting source snapshots with runtime and dependency notes. |
| [`evidence/`](evidence/) | Complete replay guide, including additional analyses and provenance checks. |

The numerical replay reconstructs comparisons from recorded branch endpoints, actions and model scores. The optional refit trains downstream ranking and decision policies. Re-running the native collection requires additional simulator assets, model weights, Linux runtime dependencies and provider access. Original SCONE listener training depends on the pinned upstream implementation and the original DyNet pipeline. The training method, split verifier and checkpoint selections are documented in [listener training](evidence/scone_extensions/TRAINING_METHOD.md) and [the SCONE split guide](evidence/scone/source_split/README.md).

Cite the paper using [`CITATION.cff`](CITATION.cff). Upstream software and data remain subject to their own terms.
