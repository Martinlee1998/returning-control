"""Refit SCONE return cutoffs to each endpoint. Python standard library only."""

import argparse
import bisect
import gzip
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ENDPOINTS = ("all5", "final_world", "strict_fifth")
POLICIES = ("permanent", "reentry")
METRICS = ("success", "calls", "miss", "gross_gain")
N = 1468
CALIBRATION = 734
K = 3
INF = math.inf


def digest(tag, identifier):
    return hashlib.sha256(f"{tag}/{identifier}".encode()).digest()


def order_digest(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def read_gzip_json(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


@dataclass(frozen=True)
class Case:
    task: str
    block: str
    ranks: tuple
    same_track: bool
    wins: tuple  # Neither later call, fourth only, fifth only, both.
    base_fourth_correct: bool
    fifth_candidates_differ: bool

    @property
    def extra_label(self):
        four, base, _ = self.ranks
        return not self.same_track and four < base < INF

    @property
    def reference_calls(self):
        four, _, paid = self.ranks
        return int(four < INF) + int(paid < INF)


def load_fit(seed, ledger, endpoint_bits):
    paths = ledger["paths"][seed]["risk"]
    all_tasks = ledger["tasks"][seed]
    nodes = {}
    for _, _, block, scores, tracks, _ in paths:
        labels = ("4", f"5/{tracks[0]}", f"5/{tracks[1]}")
        nodes[block] = [
            (score, digest("bvi-sequential-return-node", f"{block}/{label}"))
            if score is not None
            else None
            for label, score in zip(labels, scores)
        ]
    keys = sorted({key for row in nodes.values() for key in row if key is not None})
    ordinal = {key: i + 1 for i, key in enumerate(keys)}
    assert len(paths) == len(nodes) == N
    calibration = set(
        sorted(nodes, key=lambda b: digest("bvi-calibrated-return-fold-20261111", b))[
            :CALIBRATION
        ]
    )

    background = Counter()
    cases = {e: [] for e in ENDPOINTS}
    for domain in ("alchemy", "scene", "tangram"):
        bits = endpoint_bits["seeds"][seed][domain]
        enrolled = sorted((r for r in paths if r[0] == domain), key=lambda r: r[1])
        tasks = sorted((r for r in all_tasks if r[0] == domain), key=lambda r: r[1])
        ids = {r[1] for r in enrolled}
        assert len(enrolled) == len(ids) == bits["arm_n"]
        assert order_digest(r[1] for r in enrolled) == bits["arm_order_sha256"]
        assert len(tasks) == bits["baseline_n"]
        assert order_digest(r[1] for r in tasks) == bits["baseline_order_sha256"]
        for i, row in enumerate(tasks):
            assert int(bits["baseline_bits"]["all5"][i]) == row[4]
            if row[1] not in ids:
                for endpoint in ENDPOINTS:
                    background[endpoint] += int(bits["baseline_bits"][endpoint][i])
        for i, (_, task, block, _, tracks, known_all5) in enumerate(enrolled):
            ranks = tuple(ordinal.get(key, INF) for key in nodes[block])
            wins = {
                e: tuple(map(int, bits["arm_bits"][e][4 * i : 4 * i + 4]))
                for e in ENDPOINTS
            }
            assert list(wins["all5"]) == known_all5
            assert all(
                a <= b for a, b in zip(wins["strict_fifth"], wins["final_world"])
            )
            for e in ENDPOINTS:
                cases[e].append(
                    Case(
                        task,
                        block,
                        ranks,
                        tracks[0] == tracks[1],
                        wins[e],
                        bits["base_fourth_correct"][i] == "1",
                        bits["fifth_base_candidates_differ"][e][i] == "1",
                    )
                )
    return cases, calibration, background


def trajectory(case, endpoint, reentry):
    """Cross one public node key at a time. Independently mask optional labels for fitting."""
    four, base, paid = case.ranks
    events = sorted(set(case.ranks) - {INF})
    first = INF
    masked_first = INF
    states = []
    for crossed in [-INF, *events]:
        handback = four <= crossed
        fifth = base if handback else paid
        use5 = crossed < fifth < INF and (reentry or not handback)
        arm = int(not handback) + 2 * int(use5)
        success = case.wins[arm]
        reference = case.wins[3]
        miss = reference > success
        calls = int(not handback and four < INF) + int(use5)
        states.append((success, calls, int(miss), int(success > reference)))
        if miss:
            first = min(first, crossed)

        # A failed reference cannot generate a first loss. Otherwise, when a
        # separate fifth-step score would be needed, use certified endpoint bits.
        if not reference:
            continue
        if arm == 2 and case.same_track:
            fitted_success = reference
        elif arm == 2 and case.extra_label:
            if endpoint == "all5" and not case.base_fourth_correct:
                fitted_success = 0
            elif not case.fifth_candidates_differ:
                fitted_success = case.wins[0]
            else:
                fitted_success = case.wins[2]
        else:
            fitted_success = case.wins[arm]
        if reference > fitted_success:
            masked_first = min(masked_first, crossed)
    assert first == masked_first
    return events, states, first


@lru_cache(None)
def probability_of_crossing(lower_keys):
    """Exact leave-one-target-out probability for a uniformly sampled calibration set."""
    population = N - 1
    count = sum(
        math.comb(lower_keys, j) * math.comb(population - lower_keys, CALIBRATION - j)
        for j in range(min(lower_keys + 1, K))
        if 0 <= CALIBRATION - j <= population - lower_keys
    )
    return count / math.comb(population, CALIBRATION)


def fit(cases, endpoint, policy, calibration, background):
    reentry = policy == "reentry"
    curves = {c.block: trajectory(c, endpoint, reentry) for c in cases}
    onsets = sorted(item[2] for item in curves.values())
    cutoff = sorted(curves[b][2] for b in calibration)[K - 1]
    fixed = {}
    expected = [0.0] * len(METRICS)
    for block, (events, states, first) in curves.items():
        if block not in calibration:
            fixed[block] = states[bisect.bisect_left(events, cutoff)]
        conditional = list(states[0])
        for event, before, after in zip(events, states, states[1:]):
            lower = bisect.bisect_right(onsets, event) - int(first <= event)
            w = probability_of_crossing(lower)
            for j in range(len(METRICS)):
                conditional[j] += w * (after[j] - before[j])
        for j in range(len(METRICS)):
            expected[j] += conditional[j] * (N - CALIBRATION) / N
    label_cost = {
        c.block: c.reference_calls + int(reentry and c.extra_label) for c in cases
    }
    expected_labels = sum(label_cost.values()) * CALIBRATION / N
    ref_cal_success = sum(c.wins[3] for c in cases) * CALIBRATION / N
    obs = {k: sum(v[j] for v in fixed.values()) for j, k in enumerate(METRICS)}
    summary = {
        "cutoff_rank": cutoff,
        "fixed_consulted": obs,
        "expected_consulted": dict(zip(METRICS, expected)),
        "fixed_calibration_calls": sum(label_cost[b] for b in calibration),
        "expected_calibration_calls": expected_labels,
        "expected_whole_success": background + ref_cal_success + expected[0],
        "expected_whole_calls": N + expected_labels + expected[1],
    }
    return summary, fixed


def compare(cases, endpoint, calibration, background):
    p, p_rows = fit(cases, endpoint, "permanent", calibration, background)
    r, r_rows = fit(cases, endpoint, "reentry", calibration, background)
    gained = sum(r_rows[b][0] > p_rows[b][0] for b in p_rows)
    lost = sum(r_rows[b][0] < p_rows[b][0] for b in p_rows)
    changes = {
        "fixed_paired_gains": gained,
        "fixed_paired_losses": lost,
        "fixed_success": gained - lost,
        "fixed_calls": r["fixed_consulted"]["calls"] - p["fixed_consulted"]["calls"],
        "expected_success": r["expected_whole_success"] - p["expected_whole_success"],
        "expected_deployment_calls": r["expected_consulted"]["calls"]
        - p["expected_consulted"]["calls"],
        "expected_whole_calls": r["expected_whole_calls"] - p["expected_whole_calls"],
    }
    reachable = [c for c in cases if c.extra_label]
    reference_wins = [c for c in reachable if c.wins[3]]
    retained = [
        c
        for c in reference_wins
        if c.fifth_candidates_differ and (endpoint != "all5" or c.base_fourth_correct)
    ]
    onset_sensitivity = {}
    for case in retained:
        # The semantic score selects one of two candidates with opposite
        # endpoint bits. Check the per-task onset under either choice.
        onsets = {}
        for value in (0, 1):
            wins = (*case.wins[:2], value, case.wins[3])
            first = trajectory(replace(case, wins=wins), endpoint, True)[2]
            onsets[str(value)] = first if math.isfinite(first) else None
        onset_sensitivity[case.task] = onsets
    costs = {
        "retained_case_first_loss_by_fifth_outcome": onset_sensitivity,
        "reachable_extra": len(reachable),
        "reference_first_upper": len(reference_wins),
        "candidate_checked_upper": len(retained),
        "candidate_checked_ids": [c.task for c in retained],
        "fixed_extra_after_checks": sum(c.block in calibration for c in retained),
        "expected_extra_after_checks": len(retained) * CALIBRATION / N,
        "observed_wrong_fourth_with_recoverable_fifth": [
            c.task
            for c in retained
            if not c.base_fourth_correct and c.fifth_candidates_differ
        ],
    }
    return {
        "permanent": p,
        "reentry": r,
        "reentry_minus_permanent": changes,
        "fit_only": costs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=HERE.parent / "scone_numeric.json.gz"
    )
    parser.add_argument(
        "--output", type=Path, help="Write the JSON output here; defaults to stdout."
    )
    args = parser.parse_args()
    ledger = read_gzip_json(args.data)
    bits = read_gzip_json(HERE / "endpoint_bits.json.gz")
    assert len(bits["source_sha256"]) == 18
    assert all(
        ledger["sources"][k]["sha256"] == v for k, v in bits["source_sha256"].items()
    )
    result = {"per_seed": {}, "equal_fit_mean": {}}
    for seed in ("181119", "181120"):
        cases, cal, background = load_fit(seed, ledger, bits)
        result["per_seed"][seed] = {
            e: compare(cases[e], e, cal, background[e]) for e in ENDPOINTS
        }
    for e in ENDPOINTS:
        contrasts = [
            v[e]["reentry_minus_permanent"] for v in result["per_seed"].values()
        ]
        result["equal_fit_mean"][e] = {
            k: mean(row[k] for row in contrasts) for k in contrasts[0]
        }
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
