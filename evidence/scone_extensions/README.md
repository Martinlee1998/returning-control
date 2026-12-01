# SCONE listener and expert margin sensitivity

Run the manuscript's offline numerical replay from the source root.

~~~sh
python -B evidence/reproduce.py --output-dir replay
~~~

For these SCONE extensions alone, run `python -B evidence/scone_extensions/verify_scone_extensions.py replay`.
The standalone command uses Python and NumPy. It reads the distributed native outcome projections and frozen learned scores, and rebuilds the analysis JSON files with the original finite-pool calculations.

## Five listener fits

The original two fits are 181119 and 181120. The three new initializations are 181121, 181122 and 181123. Each fit uses the same 5,877 primary tasks, split source groups, native all-five endpoint, and 734 calibration / 734 deployment blocks. Both initial entry rosters have four recorded native outcomes per consulted task. The recorded designated split and the exact expectation over half-splits are reported separately. The across-fit variability is the sample standard deviation across these five initializations on the same corpus.

- `fivefit_compact_table.json` gives the five individual paired comparisons for both rosters under `<risk|uniform>.<fixed|exact>`.
- `fivefit_results.json` gives policy cells at `per_fit.<seed>.<risk|uniform>.<permanent|reentry>.<fixed|exact>` and paired `full_calls_saved` and `completions_gained` under the entry's `difference`.
- `across_fit.<entry>.<fixed|exact>.<metric>.<mean|sd_across_seeds>` provides the mean and sample standard deviation.
- `checkpoint_selection.json` preserves the selected DEV epochs, accuracies and original training arguments with project-relative paths. The training protocol, settings and independent native audit are next to it.

## Learned-ranking repetition

The learned-ranking experiment uses 334 training, 400 formal calibration and 734 deployment blocks. The 19 public inputs, original 200-tree forests and training-only five-fold selection are unchanged. The replay verifies the original frozen rankings for the three new listeners over the 24 designated cells and the 10,000 conditional splits, including the exact finite-pool means. The original two listener results are reused from the archived ranking analysis. This is a separate acquisition budget from the five-fit 734/734 comparison.

- `forest_fivefit_results.json` contains `per_fit.<seed>.<raw|failure|rescue|selected>.<permanent|reentry>.<fixed|exact|split_mc_mean>` and `across_fit.<candidate>.<metric>.<mean|sample_sd>`.
- `new_learned_results.json` and `new_learned_exact.json` contain the original new-fit replay outputs with training bills and fitted ranking choices. Frozen features and predictions are included.
- Add `--refit` to the replay to repeat the original forest fitting and out-of-fold choices with scikit-learn 1.9.1. The default numerical replay uses the distributed model scores.

## Consultation margin

The four margins 0.10, 0.25, 0.50 and 1.00 use the original two listeners and the same initial risk-based enrollment roster. A margin can change the action chosen after consultation, and hence the reached successor. The native fourth- and fifth-step branches are scored with the original all-five endpoint. This sensitivity keeps 0.25 as the primary margin.

- `MARGIN_RESULTS.json` gives individual fits and policies under `per_margin.<0.1|0.25|0.5|1.0>.per_fit.<seed>.<permanent|reentry>.<fixed|exact>` and means under `equal_fit_mean.<fixed|exact>`. Paired fields are `full_calls_saved` and `wins_gained`.
- The original task tables are identical at all four margins. The original 0.25 risk paths are also identical row for row. The bundle shares these inputs with the original SCONE archive and stores separate risk paths for the other three margins. The input identity and native verification receipts are included.

The replay verifies the numerical projections and all per-fit and average results. Listener training, native transition verification and expert scoring ran in the original project environment. Model weights, original scorer inputs and simulator runtimes are outside this bundle. The five-fit and margin analyses retain the original parameters and share the existing Pool implementation. The portable five-fit script uses the original fixed 97.5th-percentile t critical value for four degrees of freedom. The default replay requires neither SciPy nor scikit-learn.
