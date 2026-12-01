"""Summarize the saved paired draws, or refit both controllers from four-arm outcomes."""

import argparse
import csv
import gzip
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile

for name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import numpy as np
import engine


HERE = Path(__file__).resolve().parent


def read_draws():
    with gzip.open(HERE / "draws.csv.gz", "rt", encoding="utf-8", newline="") as f:
        records = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]
    assert [(r["draw"], r["seed"]) for r in records] == [
        (d, int(s)) for d in range(1000) for s in engine.SEEDS
    ]
    return records


def describe(records):
    data = {k: np.asarray([r[k] for r in records]).reshape(1000, 2) for k in records[0]}
    assert np.all(
        data["one_misses"] - data["reentry_misses"]
        == data["one_recoveries"]
        - data["reentry_recoveries"]
        - data["wins"]
        + data["losses"]
    )
    assert np.array_equal(data["qualified"].astype(bool), data["oof_misses"] <= 3)
    print(
        "fit  method   later calls  full calls  consulted successes  misses  deployments above three"
    )
    for idx, label in enumerate((*engine.SEEDS, "mean  ")):

        def fit(x):
            return x.mean(axis=1) if idx == 2 else x[:, idx]

        for method in ("one", "reentry"):
            means = [
                fit(data[method + "_" + k]).mean()
                for k in ("calls", "full_calls", "successes", "misses")
            ]
            percent = 100 * fit(data[method + "_misses"] > 3).mean()
            print(
                f"{label} {method:7}",
                *(f"{v:12.3f}" for v in means),
                f"{percent:12.2f}%",
            )
        print(
            f"  One-call out-of-fold qualification: {100 * fit(data['qualified']).mean():.2f}%"
        )
        for k in ("calls", "full_calls", "successes", "misses"):
            delta = fit(data["one_" + k] - data["reentry_" + k])
            lo, hi = np.quantile(delta, [0.1, 0.9])
            print(
                f"  Paired {k}: {delta.mean():.4f} (MC SE {delta.std(ddof=1) / math.sqrt(len(delta)):.4f}), P10/P90 {lo:.2f}/{hi:.2f}"
            )


def refit(job):
    draw, members = job
    mask = np.zeros(1468, dtype=bool)
    mask[members] = True
    return [dict(draw=draw, **engine.score_fit(s, mask)) for s in engine.SEEDS]


def reproduce(records, workers):
    with tempfile.TemporaryDirectory(prefix="scone_one_call_") as temp:
        work = Path(temp)
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(HERE.parent / "verify_factorial.py"),
                "--output",
                str(work / "factorial_audit.json"),
                "--export-ranks",
                str(work / "block_policy_ranks.csv.gz"),
            ],
            check=True,
        )
        rng = np.random.default_rng(20261111083)
        jobs = [(i, rng.choice(1468, 734, replace=False)) for i in range(1000)]
        with multiprocessing.Pool(
            workers, initializer=engine.setup, initargs=(work,)
        ) as pool:
            for draw, batch in enumerate(pool.imap(refit, jobs, chunksize=2)):
                for idx, row in enumerate(batch):
                    observed = {k: int(v) for k, v in row.items()}
                    expected = records[draw * 2 + idx]
                    if observed != expected:
                        changed = [
                            k for k in expected if observed.get(k) != expected[k]
                        ]
                        raise ValueError(
                            f"Mismatch on draw {draw}, fit {row['seed']}, fields {changed}"
                        )
    print("All 2,000 fit/draw records reproduced from the four-arm data.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit", action="store_true", help="Recompute all 1,000 paired half-splits"
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="CPU processes for the optional refit"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    records = read_draws()
    if args.refit:
        reproduce(records, args.workers)
    describe(records)


if __name__ == "__main__":
    main()
