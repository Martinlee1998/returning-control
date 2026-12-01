# Portable single-burst veto replay

Run `python verify.py` from any directory with Python 3.10 or newer. The verifier uses the standard library, the four numerical files alongside it, and the original compact native ledger in `../../native_interactive/`. It matches the success flags and logical calls against that ledger, then checks the frozen burst predictor on all 912 reached candidates, raw held-room veto outcomes, all 54 policy-by-band-by-risk cells and their acquisition unions, and the archived 928-task permanent-return sensitivity.

- `features.jsonl.gz` contains the 12 public candidate inputs in the order recorded by the model, the frozen candidate score, and four archived first-handback scores per task.
- `evidence.jsonl.gz` contains the original native 40-step success flags, archived logical call counts, old development bands, training stages, and the receipt equivalence needed for union arithmetic. Receipt integers are replaced independently within each task and role. They allow overlap accounting within a task.
- `frozen_trigger.json` contains the fixed imputation, missingness, feature selection, standardization, and Ridge coefficients for the veto. The full learner uses predicted utility strictly above zero to buy a burst.
- `expected.json` contains the compared numerical outputs, including selected thresholds, role-specific training and calibration acquisition, and workload projections.

Features and archived scores are separate from labels and costs. Files contain benchmark task and room identifiers, numerical controller inputs, outcomes, and local receipt equivalents. They contain no prompts, raw provider responses, provider request identifiers, absolute paths, account names, or credentials. This packet verifies the numerical replay with fixed first-handback scores. Reconstructing those scores from original prompts and re-executing native trajectories require the original research environment.
