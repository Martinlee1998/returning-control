"""Replay the frozen pilot-selected stage-scale comparison on recorded SCONE paths."""

import argparse
import bisect
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SCONE = HERE.parent
sys.path.insert(0, str(SCONE))
from replay_splits import ABSENT, RANDOM_SEED, branch_arrays
from verify_factorial import SEEDS, hash32, nodes_and_curve

REPS = 1000
POLICIES = ("permanent", "reentry")
DESIGNS = ("shared734", "shared606", "scaled606")
EXPONENTS = sorted(range(-6, 7), key=lambda j: (abs(j), j))
METRICS = (
    "calls4",
    "calls5",
    "target_calls",
    "target_wins",
    "target_misses",
    "target_gains",
    "reference_label_calls",
    "pilot_extra_labels",
    "formal_extra_labels",
    "full_calls",
    "full_wins",
)


def make_splits(names):
    # These draws depend only on block names and sample sizes.
    cal = np.empty((REPS + 1, 734), dtype=np.int16)
    pilots = np.empty((REPS + 1, 128), dtype=np.int16)
    formal = np.empty((REPS + 1, 606), dtype=np.int16)
    target = np.empty_like(cal)
    n = len(names)
    assert n == 1468
    fixed = sorted(
        range(n), key=lambda i: hash32("bvi-calibrated-return-fold-20261111", names[i])
    )[:734]
    cal[0] = sorted(fixed)
    rng = np.random.default_rng(RANDOM_SEED)
    pilot_stream = np.random.default_rng(20261111085)
    fixed_stream = np.random.default_rng(20261111084)
    for i in range(len(cal)):
        if i:
            cal[i] = np.sort(rng.choice(n, 734, replace=False))
        stream = pilot_stream if i else fixed_stream
        pilots[i] = np.sort(stream.choice(cal[i], 128, replace=False))
        formal[i] = np.setdiff1d(cal[i], pilots[i], assume_unique=True)
        target[i] = np.setdiff1d(np.arange(n), cal[i], assume_unique=True)
        assert len(np.unique(np.concatenate((pilots[i], formal[i], target[i])))) == n
    return cal, pilots, formal, target


def scaled_rows(rows, j):
    scale = 2.0**j
    return [
        [
            d,
            task,
            b,
            [scores[0], *(None if v is None else scale * v for v in scores[1:])],
            tracks,
            wins,
        ]
        for d, task, b, scores, tracks, wins in rows
    ]


def actions(nodes, cohort, cutoff, policy):
    q4 = nodes[cohort, 0]
    # The fourth decision reads only q4 and the fitted cutoff.
    release = q4 < cutoff
    fourth_call = (q4 != ABSENT) & ~release
    fifth = np.where(release, nodes[cohort, 1], nodes[cohort, 2])
    fifth_call = (fifth != ABSENT) & (fifth >= cutoff)
    if policy == "permanent":
        fifth_call &= ~release
    arm = (~release).astype(np.int8) + 2 * fifth_call
    return fourth_call, fifth_call, arm


def pilot_selection(arrays, pilots, policy):
    costs = []
    for j in EXPONENTS:
        nodes, wins, curves = arrays[j]
        onset, _ = curves[policy]
        pilot_onsets = onset[pilots]
        cut = pilot_onsets.min(axis=1, keepdims=True)
        ask4, ask5, arm = actions(nodes, pilots, cut, policy)
        assert not np.any(pilot_onsets < cut)
        assert not np.any(wins[pilots, 3] > wins[pilots, arm])
        costs.append(ask4.sum(axis=1) + ask5.sum(axis=1))
    index = np.argmin(np.stack(costs, axis=0), axis=0)
    return np.array(EXPONENTS)[index], np.stack(costs, axis=0)


def cell(arrays, policy, design, exponents, split, background):
    cal, pilots, formal, target = split
    field = np.zeros((len(cal), len(METRICS)), dtype=np.int32)
    ranks = np.zeros(len(cal), dtype=np.int32)
    ref_cost = arrays[0][2]["permanent"][1]
    union = np.maximum.reduce([v[2][policy][1] - ref_cost for v in arrays.values()])
    assert np.all((union == 0) | (union == 1))
    for j in set(exponents):
        ix = np.flatnonzero(exponents == j)
        nodes, wins, curves = arrays[int(j)]
        onsets, labels = curves[policy]
        extra = labels - ref_cost
        sample = cal[ix] if design == "shared734" else formal[ix]
        threshold = np.partition(onsets[sample], 2, axis=1)[:, 2, None]
        ranks[ix] = threshold[:, 0]
        t = target[ix]
        a4, a5, arm = actions(nodes, t, threshold, policy)
        y = wins[t, arm]
        y_ref = wins[t, 3]
        # Common reference outcomes and call costs on all 734 non-deployment tasks.
        cal_ref = wins[cal[ix], 3].sum(axis=1)
        label_base = ref_cost[cal[ix]].sum(axis=1)
        label_pilot = (
            union[pilots[ix]].sum(axis=1)
            if design == "scaled606"
            else np.zeros(len(ix), dtype=int)
        )
        label_formal = extra[sample].sum(axis=1)
        n4, n5 = a4.sum(axis=1), a5.sum(axis=1)
        calls = n4 + n5
        sy = y.sum(axis=1)
        full_calls = 1468 + label_base + label_pilot + label_formal + calls
        field[ix] = np.stack(
            [
                n4,
                n5,
                calls,
                sy,
                (y_ref > y).sum(axis=1),
                (y_ref < y).sum(axis=1),
                label_base,
                label_pilot,
                label_formal,
                full_calls,
                background + cal_ref + sy,
            ],
            axis=1,
        )
    return field, ranks


def check_raw_keys(rows, names, split, policy, selected, pilot_totals, scaled):
    """Rebuild on the fixed split using original tuples and each training subset alone."""
    _, pilot, formal, target = [x[0] for x in split]
    by = {r[2]: r for r in rows}

    def curves_for(indices, j):
        return [
            nodes_and_curve(r, policy)
            for r in scaled_rows([by[names[i]] for i in indices], j)
        ]

    choices = []
    for i, j in enumerate(EXPONENTS):
        curves = curves_for(pilot, j)
        cut = min(r[2] for r in curves)
        values = [r[1][bisect.bisect_left(r[0], cut)] for r in curves]
        assert all(v[2] == 0 for v in values)
        cost = int(sum(v[1] for v in values))
        assert cost == pilot_totals[i, 0]
        choices.append((cost, abs(j), j))
    j = min(choices)[2]
    assert j == selected[0]
    cut = sorted(r[2] for r in curves_for(formal, j))[2]
    curves = curves_for(target, j)
    states = np.stack([r[1][bisect.bisect_left(r[0], cut)] for r in curves]).sum(axis=0)
    for value, metric in zip(
        states[:4], ("target_wins", "target_calls", "target_misses", "target_gains")
    ):
        assert value == scaled[0, METRICS.index(metric)]


def summarize(arr):
    return {
        "fixed": dict(zip(METRICS, arr[0].tolist())),
        "draw_mean": dict(zip(METRICS, arr[1:].mean(axis=0).tolist())),
    }


def difference(arr):
    out = summarize(arr)
    out["draw_sign_counts_negative_tie_positive"] = {
        metric: [int((v < 0).sum()), int((v == 0).sum()), int((v > 0).sum())]
        for metric in ("target_calls", "target_wins", "target_misses", "full_calls")
        for v in [arr[1:, METRICS.index(metric)]]
    }
    return out


def replay():
    with gzip.open(SCONE / "scone_numeric.json.gz", "rt", encoding="utf8") as stream:
        data = json.load(stream)
    names = sorted(r[2] for r in data["paths"][SEEDS[0]]["risk"])
    split = make_splits(names)
    raw = {}
    achieved = {}
    choice = {}
    for seed in SEEDS:
        rows = data["paths"][seed]["risk"]
        assert sorted(r[2] for r in rows) == names
        ids = {(r[0], r[1]) for r in rows}
        background = sum(r[4] for r in data["tasks"][seed] if (r[0], r[1]) not in ids)
        arrays = {j: branch_arrays(scaled_rows(rows, j), names) for j in EXPONENTS}
        ref_cost = arrays[0][2]["permanent"][1]
        shared = {r[2]: r[4][0] == r[4][1] for r in rows}
        off = np.array([not shared[b] for b in names])
        for nodes, _, curves in arrays.values():
            feasible = off & (nodes[:, 0] < nodes[:, 1]) & (nodes[:, 1] != ABSENT)
            np.testing.assert_array_equal(ref_cost, curves["permanent"][1])
            np.testing.assert_array_equal(ref_cost + feasible, curves["reentry"][1])
        choice[seed] = {}
        for policy in POLICIES:
            selected, pilot_cost = pilot_selection(arrays, split[1], policy)
            choice[seed][policy] = {
                "fixed_j": int(selected[0]),
                "fixed_pilot_calls_by_j": {
                    str(j): int(cost) for j, cost in zip(EXPONENTS, pilot_cost[:, 0])
                },
                "draw_count_by_j": {
                    str(j): int((selected[1:] == j).sum()) for j in sorted(EXPONENTS)
                },
            }
            for design in DESIGNS:
                js = selected if design == "scaled606" else np.zeros_like(selected)
                arr, cuts = cell(arrays, policy, design, js, split, background)
                raw[seed, policy, design] = arr
                achieved[seed, policy, design] = (
                    int(cuts[0]) + 1
                )  # 1-based within the selected scaled roster
                if design == "scaled606":
                    check_raw_keys(
                        rows, names, split, policy, selected, pilot_cost, arr
                    )
            # With j=0 the tuned and fixed scales give identical target decisions.
            # Acquisition still differs because the tuned pilot examined all scales.
            same = selected == 0
            for metric in (
                "calls4",
                "calls5",
                "target_wins",
                "target_misses",
                "target_gains",
                "reference_label_calls",
                "formal_extra_labels",
                "full_wins",
            ):
                column = METRICS.index(metric)
                np.testing.assert_array_equal(
                    raw[seed, policy, "scaled606"][same, column],
                    raw[seed, policy, "shared606"][same, column],
                )
        assert [achieved[seed, p, "shared734"] for p in POLICIES] == (
            [827, 2056] if seed == SEEDS[0] else [585, 1985]
        )

    def vals(p, d, metric):
        return sum(raw[s, p, d][1:, METRICS.index(metric)] for s in SEEDS)

    with np.load(SCONE / "split_pairs.npz", allow_pickle=False) as file:
        for col, metric, sign in (
            ("twice_calls_saved", "target_calls", -1),
            ("twice_tasks_gained", "target_wins", 1),
            ("twice_extra_calibration_calls", "formal_extra_labels", 1),
        ):
            reproduced = sign * (
                vals("reentry", "shared734", metric)
                - vals("permanent", "shared734", metric)
            )
            np.testing.assert_array_equal(reproduced, file[col][:REPS])
    for policy in POLICIES:
        for design in DESIGNS:
            raw["equal_fit_mean", policy, design] = np.mean(
                [raw[s, policy, design] for s in SEEDS], axis=0
            )
    result = {
        "fixed_and_draws": {},
        "reentry_minus_permanent": {},
        "scaled606_minus_shared606": {},
        "selection": choice,
        "fixed_cutoff_ranks_by_selected_scale": {
            "/".join(key): rank for key, rank in achieved.items()
        },
        "pilot_n": 128,
        "formal_n": 606,
        "target_n": 734,
        "draws": REPS,
        "rank_bounds": {
            "shared734": 3 / 735,
            "shared606": 3 / 607,
            "scaled606": 3 / 607,
        },
    }
    for seed in (*SEEDS, "equal_fit_mean"):
        result["fixed_and_draws"][seed] = {
            f"{p}/{d}": summarize(raw[seed, p, d]) for p in POLICIES for d in DESIGNS
        }
        result["reentry_minus_permanent"][seed] = {
            d: difference(raw[seed, "reentry", d] - raw[seed, "permanent", d])
            for d in DESIGNS
        }
        result["scaled606_minus_shared606"][seed] = {
            p: difference(raw[seed, p, "scaled606"] - raw[seed, p, "shared606"])
            for p in POLICIES
        }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--output", type=Path, help="Optionally write all summary fields to JSON."
    )
    args = cli.parse_args()
    results = replay()
    with gzip.open(HERE / "summary.json.gz", "rt", encoding="utf8") as reference:
        assert results == json.load(reference)
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    for name, panel in results["fixed_and_draws"]["equal_fit_mean"].items():
        print(
            name,
            *(
                f"{k}="
                + "/".join(
                    f"{v:.3f}"
                    for v in (
                        r["target_calls"],
                        r["target_wins"],
                        r["target_misses"],
                        r["full_calls"],
                        r["full_wins"],
                    )
                )
                for k, r in panel.items()
            ),
        )
