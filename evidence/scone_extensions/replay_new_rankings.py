"""Replay the frozen ranking recipe on the three additional listener fits."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SCONE = HERE.parent / "scone"
FAIR = SCONE / "fair_rankers"
SEEDS = ("181121", "181122", "181123")


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def exact_expectations(numeric, scores, features, simulated):
    path = FAIR / "exact.py"
    source = path.read_text(encoding="utf-8")
    # These are the two adaptations in the original three-new-fit driver.
    for needle, replacement in (
        ('value = sum(out["pair"][s+"/"+name][k] for s in SEEDS)/2',
         'value = sum(out["pair"][s+"/"+name][k] for s in SEEDS)/len(SEEDS)'),
        ('assert abs(estimated["mean"]-v) < 5*estimated["mcse"],',
         'assert abs(estimated["mean"]-v) <= max(5*estimated["mcse"],1e-8),'),
    ):
        assert source.count(needle) == 1
        source = source.replace(needle, replacement)
    namespace = dict(__file__=str(path), __name__="new_listener_exact")
    exec(compile(source, str(path), "exec"), namespace)
    result = namespace["exact"](numeric, scores, features, simulated)
    result["adaptations"] = (
        "Original exact expectation; average denominator changed from 2 to len(SEEDS)=3. "
        "Zero-MCSE numeric check permits 1e-8 roundoff; no policy/label/scoring change."
    )
    return result


def replay(out, refit):
    sys.path[:0] = [str(FAIR), str(SCONE)]
    import project

    project.SEEDS = SEEDS
    features = HERE / "new_features.json.gz"
    scores = HERE / "new_rankings.json.gz"
    numeric = HERE / "new_threefit_numeric.json.gz"
    if refit:
        import fit

        assert fit.SEEDS == SEEDS
        project.write_gz(out / "new_rankings_refit.json.gz", fit.learn(features))

    import evaluate

    assert evaluate.SEEDS == SEEDS and evaluate.REPS == 10000
    result, _ = evaluate.run(numeric, features, scores, evaluate.REPS)
    result["listener_initializations"] = list(SEEDS)
    result["interpretation"] = (
        "Original frozen 334/400/734 forest protocol repeated for three new listeners; "
        "no new parameter grid. The 10,000 conditional splits are not training replicates."
    )
    for events in result["joint_events"].values():
        events["all_fits_no_worse_on_full_calls_and_wins"] = events.pop(
            "both_fits_no_worse_on_full_calls_and_wins"
        )
        events["same_plus_all_reentry_miss_counts_at_most_three"] = events.pop(
            "same_plus_both_reentry_miss_counts_at_most_three"
        )
    exact = exact_expectations(numeric, scores, features, result)
    assert exact["fixed_verified"] == 24
    write(out / "new_learned_results.json", result)
    write(out / "new_learned_exact.json", exact)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--refit", action="store_true")
    args = cli.parse_args()
    out = args.output.resolve()
    if out == HERE:
        cli.error("Use a separate replay output directory.")
    out.mkdir(parents=True, exist_ok=True)
    replay(out, args.refit)


if __name__ == "__main__":
    main()
