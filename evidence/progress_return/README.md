# Handback from public progress signals

Run the numerical replay with Python 3.10 or later and NumPy. It was tested with Python 3.12 and NumPy 2.5.5.

```sh
python -B replay.py --output results.json
```

The console shows the primary comparison for each sample. The JSON gives the full results. No simulator, credentials or network access are needed.

The two files `allocation.py` and `strata.npz` reproduce the matched-offer check and the worst-case effect of the three empty transport responses. The rows are indexed by their order in the ledger. See `assignment` in the generated output. Of 5,000 matched allocations with full interpretation, 101 reached 418 wins within the marginal loss target. Assigning either paired result to each of the three affected trials puts the primary net gain between 66 and 72.

On the 583 new trials, the prespecified adaptive rule completed 410 tasks against 341 for the earlier broad rule. The adaptive rule lost four of 566 opportunities, above the 0.5% target. Holding interpreter effort fixed isolated the timing change. This comparison yielded 418 wins with one loss against 341 wins with no losses. A permissive late alternative finished 417 tasks with two losses. The full-interpreter timing change saved model calls but increased Flash cost and total simulator actions under exhaustive calibration.

## Reading the comparison

`splits[tag].comparisons[0]` compares `ADAPTIVE/progress` with `PANEL/broad` on the same trials. Positive net wins favor the first rule. Positive cost differences mean it used more resources. The calibration sample, A, B and the 303 reserve trials informed development. Only a split named `extension` supplies a subsequent test. Its new parent groups describe previously unused task configurations within rooms.

`PANEL` uses the original interpreter with review of invalid drafts. `COMPACT` uses a single short draft. Both first try the local grammar. `ADAPTIVE` chooses between them at the first opportunity using public pickup evidence and the instruction. The progress rule can inspect an interpretation before proposing a handback. The broad comparator uses grammar, quantity and pickup history. A rejected or unusable preview still incurs its fee. Each trial permits at most one offer under a given schedule.

## Reconstructed quantities

- `cutoffs` uses 511 eligible calibration trials. Only lost reference wins receive finite keys, ordered by repeat flag and receiver score. The public ordering prepends the evidence tier. At 0.5% the second key is the cutoff. Fewer than two finite losses give an infinite cutoff. A tie keeps the reference policy.
- `splits[tag].modes[mode]` reports the reference, 27 schedules each with their own cutoff, the common first-action cutoff and unrestricted acceptance, plus two public-order controls. Marginal loss counts missed reference wins over all eligible trials. Conditional loss uses eligible reference successes. Groups retain the global decisions and include task family, eligibility, source and parent novelty where available.
- `lifecycle` charges one full reference calibration and one deployment. Exhaustive acquisition examines all eligible calibration trials. Ordered acquisition examines reference successes in ascending key order until the second loss, breaking ties by roster order. Each account charges requested interpretations once and adds only the continuation beyond a shared prefix. `with_reset_actions` also counts replaying that prefix. Prices are in billionths of a US dollar. CPU times are in nanoseconds. These are separate policy accounts on shared observations.
- The 18 paired comparisons resample rooms 5,000 times with seed 20261214 and fixed cutoffs. Intervals for completion differences use proportions. Cost intervals hold calibration fixed and rescale the sampled deployment to its original size. `deletion` gives the range after omitting one room at a time.

## Numerical records

`ledger.npz` contains numeric arrays only. Each trial records the reference and available continuations after the first expert action or command 20. A verdict of −1 indicates an unavailable branch. Every path has a 40-command limit. The replay takes recorded offers, preview flags, interpreter choices and native branch outcomes as observations. It reconstructs selection and charges, then checks them against archived numerical audit totals, selection masks and paired intervals. Reinterpreting the text or rerunning individual commands requires the original study environment.
