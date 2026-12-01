"""Replay completed SCONE extensions from the portable numerical supplement."""
import argparse
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from legacy_replay import compare, load, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    work = args.output_dir.resolve()
    if work == HERE:
        parser.error("Use a separate output directory.")
    work.mkdir(parents=True, exist_ok=True)
    for analysis, expected in (
        ("fivefit_analysis.py", ("fivefit_results.json", "fivefit_compact_table.json")),
        ("margin_analysis.py", ("MARGIN_RESULTS.json",)),
        ("replay_new_rankings.py", ("new_learned_results.json", "new_learned_exact.json")),
        ("forest_fivefit_report.py", ("forest_fivefit_results.json",)),
    ):
        refit = ["--refit"] if args.refit and analysis == "replay_new_rankings.py" else []
        run(HERE / analysis, work, work, *refit)
        for name in expected:
            compare(load(work / name), load(HERE / name), name)
    if args.refit:
        with gzip.open(HERE / "new_rankings.json.gz", "rt", encoding="utf-8") as stream:
            expected = json.load(stream)
        with gzip.open(work / "new_rankings_refit.json.gz", "rt", encoding="utf-8") as stream:
            actual = json.load(stream)
        for key in ("input_sha256", "fits"):
            compare(actual[key], expected[key], f"new learned-ranking refit/{key}")
    print("Five listener fits, the learned-ranking repetition and all four consultation margins verified.")


if __name__ == "__main__":
    main()
