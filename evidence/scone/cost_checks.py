"""Reproduce the workload cost comparisons and retrospective calibration-size checks."""

import argparse
from bisect import bisect_right
import gzip
import json
import math
from pathlib import Path

import numpy as np

from verify_factorial import (
    ENTRIES,
    POLICIES,
    SEEDS,
    hash32,
    nodes_and_curve,
    prob_crossed,
)


HERE = Path(__file__).resolve().parent


def immediate_controls(tasks, paths):
    blocks = sorted(
        {r[2] for r in paths["risk"]},
        key=lambda b: hash32("bvi-calibrated-return-fold-20261111", b),
    )
    calibration = set(blocks[:734])
    result = {}
    for entry in ("none", *ENTRIES):
        assisted = (
            {(r[0], r[1]): r[5][0] for r in paths[entry]} if entry != "none" else {}
        )
        outcomes = [(r[3], assisted.get((r[0], r[1]), r[4])) for r in tasks]
        result[entry] = dict(
            full_wins=sum(y for _, y in outcomes),
            fixed_target_wins=sum(y for b, y in outcomes if b not in calibration),
            full_calls=len(assisted),
        )
    return result


def exact_cell(paths, tasks, policy, calibration_size):
    n_blocks = len(paths)
    target_size = n_blocks - calibration_size
    rank = math.floor(0.005 * (calibration_size + 1))
    curves = [nodes_and_curve(row, policy) for row in paths]
    onsets = sorted(curve[2] for curve in curves)
    expected_targets = np.zeros(5)
    for keys, states, own_onset, _ in curves:
        mean = states[0].astype(float)
        for key, change in zip(keys, np.diff(states, axis=0)):
            other_onsets_below = bisect_right(onsets, key) - int(own_onset <= key)
            mean += (
                prob_crossed(n_blocks - 1, other_onsets_below, calibration_size, rank)
                * change
            )
        expected_targets += mean
    expected_targets *= target_size / n_blocks
    wins, calls, misses, gains, reentries = expected_targets

    ids = {(row[0], row[1]) for row in paths}
    complete_blocks = {row[2] for row in paths}
    assert len(ids) == len(complete_blocks) == n_blocks
    background = sum(row[4] for row in tasks if (row[0], row[1]) not in ids)
    tails = sum(row[4] for row in tasks if row[3] not in complete_blocks)
    target_background = tails + (background - tails) * target_size / n_blocks
    reference_wins = sum(row[5][3] for row in paths)
    target_reference_wins = reference_wins * target_size / n_blocks
    target_reference_calls = (
        sum(curve[1][0][1] for curve in curves) * target_size / n_blocks
    )
    label_calls = sum(curve[3] for curve in curves) * calibration_size / n_blocks
    assert math.isclose(wins, target_reference_wins + gains - misses, abs_tol=1e-8)
    assert misses / target_size <= rank / (calibration_size + 1) + 1e-9
    return {
        "n_cal": calibration_size,
        "n_target": target_size,
        "rank": rank,
        "label_calls": label_calls,
        "later_calls": calls,
        "target_misses": misses,
        "target_gains": gains,
        "reentries": reentries,
        "full_calls": n_blocks + label_calls + calls,
        "full_wins": background + reference_wins * calibration_size / n_blocks + wins,
        "deployment_wins": target_background + wins,
        "deployment_wins_under_reference": target_background + target_reference_wins,
        "later_calls_under_reference": target_reference_calls,
    }


def standardize(cells, cost):
    """Allocate remaining budget to the continued reference on deployment tasks."""
    budget = max(c[cost] for c in cells.values())
    out = {}
    for name, c in cells.items():
        cost_increment = c["later_calls_under_reference"] - c["later_calls"]
        gap = budget - c[cost]
        p = gap / cost_increment if gap > 1e-10 else 0.0
        assert 0 <= p <= 1
        assert math.isclose(c[cost] + p * cost_increment, budget, abs_tol=1e-8)
        win_change = c["deployment_wins_under_reference"] - c["deployment_wins"]
        out[name] = {
            "reference_probability": p,
            "matched_budget": budget,
            "deployment_wins": c["deployment_wins"] + p * win_change,
        }
    return out


def comparisons(per_seed):
    def average_difference(field, a, b):
        return float(
            np.mean([row[a][field] - row[b][field] for row in per_seed.values()])
        )

    return {
        "entry_with_permanent": average_difference(
            "deployment_wins", "risk/permanent", "uniform/permanent"
        ),
        "entry_with_reentry": average_difference(
            "deployment_wins", "risk/reentry", "uniform/reentry"
        ),
        "return_after_risk_entry": average_difference(
            "deployment_wins", "risk/reentry", "risk/permanent"
        ),
        "return_after_uniform_entry": average_difference(
            "deployment_wins", "uniform/reentry", "uniform/permanent"
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(HERE / "scone_numeric.json.gz", "rt", encoding="utf-8") as stream:
        data = json.load(stream)

    half, size_check, matched_followup, matched_total, immediate = {}, {}, {}, {}, {}
    for seed in SEEDS:
        tasks = data["tasks"][seed]
        paths = data["paths"][seed]
        immediate[seed] = immediate_controls(tasks, paths)
        half[seed] = {
            f"{entry}/{policy}": exact_cell(paths[entry], tasks, policy, 734)
            for entry in ENTRIES
            for policy in POLICIES
        }
        matched_followup[seed] = standardize(half[seed], "later_calls")
        matched_total[seed] = standardize(half[seed], "full_calls")
        size_check[seed] = {
            str(n): {
                p: half[seed]["risk/" + p]
                if n == 734
                else exact_cell(paths["risk"], tasks, p, n)
                for p in POLICIES
            }
            for n in (367, 734, 1101)
        }

    payback = {}
    for entry in ENTRIES:
        pairs = [
            (x[f"{entry}/permanent"], x[f"{entry}/reentry"]) for x in half.values()
        ]
        premium = np.mean([r["label_calls"] - p["label_calls"] for p, r in pairs])
        gross_saving = np.mean([p["later_calls"] - r["later_calls"] for p, r in pairs])
        mean_reentries = np.mean([r["reentries"] for _, r in pairs])
        payback[entry] = {
            "additional_calibration_calls": premium,
            "later_calls_saved_per_target": gross_saving / 734,
            "break_even_targets": math.ceil(premium / (gross_saving / 734)),
            "expected_reentries": mean_reentries,
            "break_even_charge_per_reentry": (gross_saving - premium) / mean_reentries,
        }
    result = {
        "immediate_controls": immediate,
        "half_split": half,
        "calibration_size": size_check,
        "payback": payback,
        "matched_followup": matched_followup,
        "matched_total": matched_total,
        "matched_followup_deployment_contrasts": comparisons(matched_followup),
        "matched_total_deployment_contrasts": comparisons(matched_total),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        "Deployment contrasts at matched total cost:",
        result["matched_total_deployment_contrasts"],
    )
    print(
        "Expected calibration payback (risk entry):",
        payback["risk"]["break_even_targets"],
        "tasks",
    )


if __name__ == "__main__":
    main()
