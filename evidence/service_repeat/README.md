# Repeating the interpreter requests

On 14 December 2026, [DeepSeek announced a change to the Flash endpoint](https://api-docs.deepseek.com/updates/). The 291 instructions, reference actions, calibration data, release thresholds and 40-command success criterion were held fixed. The repeat collected new interpretations on all 263 eligible trials. The first and short requests were identical across runs. The full interpreter reviewed the newly generated first draft. This changed 29 review inputs.

Run `python -B replay.py --output results.json` with NumPy installed and the sibling `progress_return` and `destination_check` directories intact. For a different layout pass `--base` and `--destination` respectively. The anonymized arrays in `service.npz` contain no instructions, task labels in natural language, response text or account identifiers. No API access is required.

The full paired reports are under `splits.original` and `splits.repeat`. The script uses the same ten comparisons and charges the same calibration procedure as the original. It also reconstructs matched transitions, the difference between the two paired gaps and 5,000 room resamples. Of 103 rooms, four had at least one expert reply carrying the less frequent service fingerprint. The metadata use A for the original interpretation fingerprint and B for the repeat. Neither label identifies weights. The original and repeat share the same 291 tasks.

Two empty HTTP 522 responses were each followed by one separately recorded, identical request. The unresolved amounts are included at their maximum in the physical upper bound. The sensitivity analysis allows either policy to win each affected task. All trajectories were checked using the simulator's native success flag on a second machine.
