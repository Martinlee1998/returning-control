"""Replay Figure 3 on the archived, shared calibration splits.

The saved pair in each row is the mean difference across two fitted listener
sets on one split. Call savings count permanent minus re-entry calls, and
success gains count re-entry minus permanent successes.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from verify_factorial import INF, SEEDS, hash32, nodes_and_curve


HERE = Path(__file__).resolve().parent
REPETITIONS = 10_000
RANDOM_SEED = 20261111083
ABSENT = np.iinfo(np.int32).max
POLICIES = ("reentry", "permanent")


def branch_arrays(rows, blocks):
    by_block = {record[2]: record for record in rows}
    assert set(by_block) == set(blocks)
    available_keys = []
    success = []
    for block in blocks:
        _, _, _, scores, successors, outcomes = by_block[block]
        names = ["4", "5/" + successors[0], "5/" + successors[1]]
        keys = [
            (score, hash32("bvi-sequential-return-node", block + "/" + name))
            if score is not None
            else INF
            for score, name in zip(scores, names)
        ]
        available_keys.append(keys)
        success.append(outcomes)
    ordered = sorted({key for keys in available_keys for key in keys if key != INF})
    ranks = {key: i for i, key in enumerate(ordered)}
    ranks[INF] = ABSENT
    nodes = np.asarray(
        [[ranks[key] for key in keys] for keys in available_keys], dtype=np.int32
    )
    curves = {}
    for policy in POLICIES:
        trajectories = [nodes_and_curve(by_block[block], policy) for block in blocks]
        first_loss = np.array([ranks[t[2]] for t in trajectories], dtype=np.int32)
        label_calls = np.array([t[3] for t in trajectories], dtype=np.int16)
        curves[policy] = first_loss, label_calls
    return nodes, np.array(success, dtype=np.int8), curves


def replay(data):
    blocks = sorted(row[2] for row in data["paths"][SEEDS[0]]["risk"])
    n = len(blocks)
    calibration_size = n // 2
    rank = int(0.005 * (calibration_size + 1))
    assert (n, calibration_size, rank) == (1468, 734, 3)
    fits = [branch_arrays(data["paths"][seed]["risk"], blocks) for seed in SEEDS]
    rng = np.random.default_rng(RANDOM_SEED)
    # Last dimension: deployment calls, deployment successes, misses, calibration calls.
    results = np.empty((REPETITIONS, len(fits), len(POLICIES), 4), dtype=np.int16)
    indices = np.arange(n)
    for start in range(0, REPETITIONS, 32):
        stop = min(start + 32, REPETITIONS)
        calibration = np.zeros((stop - start, n), dtype=bool)
        for mask in calibration:
            mask[rng.choice(n, calibration_size, replace=False)] = True
        target = ~calibration
        for fit, (nodes, success, curves) in enumerate(fits):
            for j, policy in enumerate(POLICIES):
                onsets, label_calls = curves[policy]
                masked = np.where(calibration, onsets, ABSENT)
                threshold = np.partition(masked, rank - 1, axis=1)[:, rank - 1, None]
                handback = (nodes[:, 0] < threshold) & (nodes[:, 0] != ABSENT)
                fifth = np.where(handback, nodes[:, 1], nodes[:, 2])
                ask5 = (fifth != ABSENT) & (fifth >= threshold)
                if policy == "permanent":
                    ask5 &= ~handback
                ask4 = (nodes[:, 0] != ABSENT) & ~handback
                arm = (~handback).astype(np.int8) + 2 * ask5
                outcome = success[indices, arm]
                result = results[start:stop, fit, j]
                result[:, 0] = np.sum((ask4.astype(np.int8) + ask5) * target, axis=1)
                result[:, 1] = np.sum(outcome * target, axis=1)
                result[:, 2] = np.sum((success[:, 3] > outcome) * target, axis=1)
                result[:, 3] = np.sum(label_calls * calibration, axis=1)
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--per-listener", type=Path,
                     help="Write separate changes by shared split and listener for Figure 3")
    cli.add_argument(
        "--compare", type=Path, help="Optional original six-policy simulation file"
    )
    args = cli.parse_args()
    with gzip.open(HERE / "scone_numeric.json.gz", "rt", encoding="utf-8") as stream:
        results = replay(json.load(stream))
    if args.compare:
        with np.load(args.compare, allow_pickle=False) as archived:
            original = archived["samples"][:, 2:6, :].reshape(REPETITIONS, 2, 2, 3)
            np.testing.assert_array_equal(results[:, :, :, :3], original)
    # Store integer sums of paired differences. Divide by 2 when plotting the two-fit mean.
    individual_savings = results[:, :, 1, 0] - results[:, :, 0, 0]
    individual_wins = results[:, :, 0, 1] - results[:, :, 1, 1]
    if args.per_listener is not None:
        np.savez_compressed(args.per_listener, calls_saved=individual_savings, tasks_gained=individual_wins,
                            reentry_misses=results[:, :, POLICIES.index("reentry"), 2])
    savings = individual_savings.sum(axis=1)
    wins = individual_wins.sum(axis=1)
    extra_labels = (results[:, :, 0, 3] - results[:, :, 1, 3]).sum(axis=1)
    favored = (individual_savings >= 0) & (individual_wins >= 0)
    np.testing.assert_array_equal(favored.sum(axis=0), [9025, 9889])
    assert favored.all(axis=1).sum() == 8930
    np.testing.assert_array_equal(
        (results[:, :, :, 2] > 3).sum(axis=0), [[3482, 3432], [3427, 3471]]
    )
    np.savez_compressed(
        args.output,
        twice_calls_saved=savings.astype(np.int16),
        twice_tasks_gained=wins.astype(np.int16),
        twice_extra_calibration_calls=extra_labels.astype(np.int16),
        both_fits_no_worse=np.asarray(favored.all(axis=1).sum(), dtype=np.int32),
    )
    for title, net in (
        ("deployment", savings),
        ("including calibration", savings - extra_labels),
    ):
        print(
            title,
            "no worse on both:",
            np.count_nonzero((net >= 0) & (wins >= 0)),
            "of",
            REPETITIONS,
            "call savings P10/median/P90:",
            np.quantile(net / 2, [0.1, 0.5, 0.9]),
        )


if __name__ == "__main__":
    main()
