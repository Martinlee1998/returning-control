# Frozen conditional reference-success calibration

2026-11-30. Retrospective sensitivity analysis; the original results are already known.

Sources are the read-only archived `scone_numeric.json.gz`, frozen rankings and training feature file. Retain all tasks, both evaluation listeners, native five-state success labels, original risk roster, and original 0.25 expert margin. No scoring, task, model, or success-definition change is permitted.

Compare the original 734/734 design and the frozen 334 training / 400 formal calibration / 734 deployment design. For the latter, report raw, failure and rescue frozen rankings separately. No ranking refit or target-driven selection occurs.

For each fit and draw let n_s be the number of reference successes among the calibration blocks. Keep only their first-loss keys and use k=floor(0.005*(n_s+1)). For k=0 use the consult-all cutoff. For k>0 use the k-th smallest key, with the original tie handling. Deployment never observes its reference label to choose a decision. Reference labels are used only after replay for scoring. Conditional and marginal variants use the identical shared splits and frozen inputs.

Report fixed results and 10,000 Monte Carlo splits using original registered split seeds. Report n_s, rank frequencies including rank zero, calibration and deployment calls, full workload calls, five-state completions, misses, rescues, and conditional realized miss fractions. Monte Carlo means are not exact finite-population means or independent listener replications. A rank bound is marginal over exchangeable successful-reference blocks, not a per-deployment hard cap.

Charge the complete archived policy-specific calibration acquisition bank to preserve the original full-account comparison, even for rank-zero draws. This is conservative for rank zero: once all reference outcomes are known and k=0, alternate calibration branches are unnecessary. Report that optional reduction explicitly; never silently remove it from one method. The 334/400/734 learned-ranking comparison charges the same frozen training bank to both policies. Raw standalone costs may separately deduct the documented 804/812 redundant training calls.

Also enumerate all 16 original four-arm binary outcome patterns by fit, entry and domain, with order [none,four-only,five-only,both]. The forbidden pattern is none=both=1 and five-only=0, irrespective of four-only.
