# One-call stopping policy over 1,000 paired half-splits

On 734 consulted deployment tasks, the one-call controller missed an average 7.36 reference successes (1.003%) and re-entry missed 2.95 (0.402%). Both figures average the same two trained listeners. The one-call policy saved 37.81 calls over the full workload and completed 4.68 fewer tasks on average. Its calibration grid qualified in 13.7% and 3.5% of draws by fit. The registered fallback governed the other draws.

With Python 3.10+ and NumPy installed, run these commands from this directory. The first summarizes the supplied table immediately. The second regenerates the source ranks from the adjacent compact four-arm archive, refits both policies on every draw, and compares every output field with the archive.

```sh
python -B reproduce.py
python -B reproduce.py --refit --workers 4
```

`draws.csv.gz` contains two records per draw in lexicographic listener order. Draws 0–999 are the first 1,000 shared Figure 3 half-splits. Each fits on 734 blocks and deploys on the other 734. Within a draw, both listeners use the same blocks. Each one-call fit uses the [locked penalty grid and calibration procedure](../single_call_plan.md). Re-entry uses that draw's third calibration first-loss rank. Original Figure 3 calls, successes and misses matched on all 2,000 fit/draws. This retrospective comparison was added after the fixed deployment analysis.

The columns `qualified`, `penalty`, `oof_misses` and `oof_calls` describe calibration-only selection. The `one_` and `reentry_` columns give deployment calls, five-step successes, reference-only losses (`misses`), and controller-only successes (`recoveries`). The full bill includes 1,468 shared entry calls, full-branch calibration calls and deployment calls. `fit_only_full` instead uses the reference-first fitting procedure; it charges a distinct base-successor fifth query on each reference success where the one-call objective might need it. `whole_success` also counts calibration reference outcomes and all unaided tasks. `wins` and `losses` compare the two controllers directly on paired deployment tasks. Printed uncertainty describes Monte Carlo precision and variability across splits of these fixed tasks.
