# Portable training-budget replay

Run `python verify.py` with Python 3.10 or newer. The verifier uses only the standard library. For a different release layout, pass the directories holding the two shared tables:

```sh
python verify.py --veto-evidence PATH_TO_VETO_PORTABLE --acquisition PATH_TO_ECONOMICAL_PORTABLE
```

The default project layout locates `../../burst_veto/evidence.jsonl.gz` and `../../acquisition/scores_and_prefix_counts.jsonl.gz`, relative to this verifier. The first input supplies archived native win flags, logical deployment counts, room bands and task-local role receipt equivalence. The second supplies common-prefix counts and the previous 928-size score vectors for an exact cross-check. The shared tables carry the numerical native endpoints needed to run the verifier without the original physical ledger or simulator. They are reused here without duplication.

- `ROSTERS.json` gives the five nested training allocations.
- `FROZEN_SCORES.jsonl.gz` gives the P and R scores at all five sizes, keyed by benchmark identity. Inactive tasks have missing scores.
- `expected.json.gz` contains numerical reference results for each fold, risk population and crossover.

The verifier reconstructs the frozen roster from the original 64-task anchor and seeded permutation, checks the 928-task scores against the original shared scores, and calculates first-loss ranks and strict decisions from the score and native-outcome tables. It then verifies native outcomes, both logical deployment call counts, actual training and calibration receipt unions, and complete actual fold bills for all 150 policy-fold-risk combinations and 375 acquisition accounts. It also checks rate-based projections at 800, 5,000, 10,000 and 20,000 deployment tasks with 800 calibration tasks. These projections hold observed decision and acquisition rates fixed. The package replays frozen predictions and does not retrain the heads or execute new native branches.
