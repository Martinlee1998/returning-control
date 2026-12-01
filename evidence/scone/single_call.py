"""Replay the frozen one-remaining-call stopping policy using Python's standard library."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


HERE = Path(__file__).resolve().parent
PENALTIES = (0, 8, 32, 128, 512, 2048, 8192)
DOMAINS = ("alchemy", "scene", "tangram")


def fold(block, stage, n):
    key = f"one-call-{stage}-v1|{block}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % n


@dataclass(frozen=True)
class Episode:
    block: str
    domain: str
    fourth: tuple
    fifth: tuple
    hits: tuple
    ranks: tuple
    shared: bool
    cal: bool


def load_inputs(work):
    with gzip.open(HERE / "scone_numeric.json.gz", "rt", encoding="utf-8") as f:
        data = json.load(f)
    with gzip.open(work / "block_policy_ranks.csv.gz", "rt", encoding="utf-8") as f:
        table = {
            (r["seed"], r["block"]): r
            for r in csv.DictReader(f)
            if r["entry"] == "risk"
        }
    audit = json.loads((work / "factorial_audit.json").read_text(encoding="utf-8"))
    for seed, rosters in data["paths"].items():
        tasks = {(row[0], row[1]): row for row in data["tasks"][seed]}
        rows = []
        for domain, selected, block, scores, tracks, hits in rosters["risk"]:
            stored = table[seed, block]
            task = tasks[domain, selected]
            assert task[3] == block and stored["selected_id"] == selected
            assert hits == [
                int(stored[k + "_all5"]) for k in ("none", "four", "five", "both")
            ]
            ranks = tuple(
                int(stored[k]) if stored[k] else None
                for k in ("rank_4", "rank_5_base", "rank_5_paid")
            )
            assert [r is None for r in ranks] == [score is None for score in scores]
            if ranks[0] is None:
                assert (
                    tracks[0] == tracks[1] and hits[0] == hits[1] and hits[2] == hits[3]
                )
            rows.append(
                Episode(
                    block,
                    domain,
                    (scores[0], task[5]),
                    (scores[1], task[5], scores[0]),
                    tuple(hits),
                    ranks,
                    tracks[0] == tracks[1],
                    stored["calibration"] == "1",
                )
            )
        yield seed, rows, audit["per_seed"][seed]["cells"]["risk/reentry"]


def quantile(values, fraction):
    """Linear interpolation at (n-1)*q, equivalent to the NumPy linear convention."""
    at = (len(values) - 1) * fraction
    low = math.floor(at)
    return values[low] + (at - low) * (values[math.ceil(at)] - values[low])


class Smoother:
    def __init__(self, samples):
        # samples consist only of (domain, available features, training target).
        self.cuts = {}
        self.groups = defaultdict(lambda: [0, 0.0])
        if not samples:
            self.base = 0.0
            return
        self.base = sum(y for _, _, y in samples) / len(samples)
        for domain in DOMAINS:
            for i in range(len(samples[0][1])):
                pooled = [
                    features[i] for _, features, _ in samples if features[i] is not None
                ]
                local = [
                    features[i]
                    for d, features, _ in samples
                    if d == domain and features[i] is not None
                ]
                vals = sorted(local or pooled)
                quantiles = (1 / 3, 2 / 3) if i == 0 else (0.5,)
                self.cuts[domain, i] = (
                    [quantile(vals, q) for q in quantiles] if vals else []
                )
        for domain, features, y in samples:
            for key in self.keys(domain, features):
                state = self.groups[key]
                state[0] += 1
                state[1] += y

    def keys(self, domain, features):
        bins = tuple(
            bisect_right(self.cuts[domain, i], x) if x is not None else -1
            for i, x in enumerate(features)
        )
        return ((domain,), (domain, bins[0]), (domain, *bins))

    def predict(self, domain, features):
        estimate = self.base
        if self.cuts:
            for key in self.keys(domain, features):
                n, total = self.groups.get(key, (0, 0))
                estimate = (total + 10 * estimate) / (n + 10)
        return estimate


def fit_fifth(rows):
    return Smoother(
        [
            (r.domain, r.fifth, r.hits[3] * (r.hits[2] - r.hits[0]))
            for r in rows
            if r.fifth[0] is not None
        ]
    )


def fifth_score(model, r):
    return model.predict(r.domain, r.fifth) if r.fifth[0] is not None else 0.0


def fit_stopping_policy(rows):
    fifth_oof = {}
    for held in range(4):
        train = [r for r in rows if fold(r.block, "inner", 4) != held]
        model = fit_fifth(train)
        for r in rows:
            if fold(r.block, "inner", 4) == held:
                fifth_oof[r.block] = fifth_score(model, r)
    assert len(fifth_oof) == len(rows)
    rules = {}
    for penalty in PENALTIES:
        gains, costs = [], []
        for r in rows:
            if r.fourth[0] is None:
                continue
            wait_call = penalty * fifth_oof[r.block] > 1
            wait_win = r.hits[2 if wait_call else 0]
            gains.append((r.domain, r.fourth, r.hits[3] * (r.hits[1] - wait_win)))
            costs.append((r.domain, r.fourth, 1 - int(wait_call)))
        rules[penalty] = Smoother(gains), Smoother(costs)
    return fit_fifth(rows), rules


def choose(model, domain, fourth_info, fifth_info_supplier, penalty):
    # Delay reading any fifth state until after a decision to wait.
    fifth_model, rules = model
    gains, costs = rules[penalty]
    if fourth_info[0] is not None:
        if penalty * gains.predict(domain, fourth_info) > costs.predict(
            domain, fourth_info
        ):
            return 1
    fifth_info = fifth_info_supplier()
    if (
        fifth_info[0] is not None
        and penalty * fifth_model.predict(domain, fifth_info) > 1
    ):
        return 2
    return 0


def original_arm(r, cutoff):
    rank4, base_rank, expert_rank = r.ranks
    pay4 = rank4 is not None and rank4 >= cutoff
    rank5 = expert_rank if pay4 else base_rank
    return int(pay4) + 2 * int(rank5 is not None and rank5 >= cutoff)


def summarize(rows, arms, reference):
    metrics = Counter()
    for r in rows:
        arm = arms[r.block]
        outcome = r.hits[arm]
        baseline = r.hits[reference[r.block]]
        metrics.update(
            n=1,
            calls4=int(bool(arm & 1)),
            calls5=int(bool(arm & 2)),
            successes=outcome,
            misses=int(r.hits[3] > outcome),
            recoveries=int(r.hits[3] < outcome),
            paired_wins=int(outcome > baseline),
            paired_losses=int(outcome < baseline),
        )
    metrics["calls"] = metrics["calls4"] + metrics["calls5"]
    return dict(metrics)


def cal_bill(rows):
    ref4 = sum(r.ranks[0] is not None for r in rows)
    ref5 = sum(r.ranks[2] is not None for r in rows)
    distinct = [r for r in rows if not r.shared and r.ranks[1] is not None]
    reachable = [
        r for r in distinct if r.ranks[0] is not None and r.ranks[0] < r.ranks[1]
    ]
    return dict(
        reference_fourth=ref4,
        reference_fifth=ref5,
        distinct_base_fifth=len(distinct),
        reentry_reachable_base_fifth=len(reachable),
        one_call_full=ref4 + ref5 + len(distinct),
        reentry_full=ref4 + ref5 + len(reachable),
        reentry_verified_fit_only=ref4 + ref5,
    )


def estimate(seed, rows, stored):
    calibration = [r for r in rows if r.cal]
    target = [r for r in rows if not r.cal]
    assert (
        len(calibration) == len(target) == 734 and len({r.block for r in rows}) == 1468
    )
    ref = {r.block: original_arm(r, stored["cutoff_rank"]) for r in rows}
    cv = {p: {} for p in PENALTIES}
    for held in range(5):
        train = [r for r in calibration if fold(r.block, "outer", 5) != held]
        model = fit_stopping_policy(train)
        for r in calibration:
            if fold(r.block, "outer", 5) == held:
                for p in PENALTIES:
                    cv[p][r.block] = choose(
                        model, r.domain, r.fourth, lambda: r.fifth, p
                    )
    cv_stats = {p: summarize(calibration, cv[p], ref) for p in PENALTIES}
    qualified = [p for p in PENALTIES if cv_stats[p]["misses"] <= 3]
    if qualified:
        selected = min(
            qualified, key=lambda p: (cv_stats[p]["calls"], cv_stats[p]["misses"], p)
        )
    else:
        selected = min(
            PENALTIES, key=lambda p: (cv_stats[p]["misses"], cv_stats[p]["calls"], p)
        )
    # Complete selection before accessing any target endpoints in candidate evaluation.
    final = fit_stopping_policy(calibration)
    ledger = cal_bill(calibration)
    baseline = summarize(target, ref, ref)
    assert baseline["calls"] == stored["fixed_later_calls"]
    assert ledger["reentry_full"] == stored["fixed_calibration_later_calls"]
    background = stored["fixed_deployment_successes"] - baseline["successes"]
    baseline["deployment_successes_2941"] = stored["fixed_deployment_successes"]
    baseline["full_calls"] = 1468 + ledger["reentry_full"] + baseline["calls"]
    baseline["fit_only_full_calls"] = (
        1468 + ledger["reentry_verified_fit_only"] + baseline["calls"]
    )
    result = dict(
        seed=seed,
        selected=selected,
        qualified=qualified,
        fallback=not bool(qualified),
        calibration_bills=ledger,
        reference_deployment=baseline,
        grid={},
    )
    for p in PENALTIES:
        arms = {
            r.block: choose(final, r.domain, r.fourth, lambda: r.fifth, p)
            for r in target
        }
        stats = summarize(target, arms, ref)
        assert stats["calls"] <= len(target)
        assert (
            stats["successes"] - baseline["successes"]
            == stats["paired_wins"] - stats["paired_losses"]
        )
        stats["deployment_successes_2941"] = stats["successes"] + background
        stats["full_calls"] = 1468 + ledger["one_call_full"] + stats["calls"]
        result["grid"][p] = dict(calibration_oof=cv_stats[p], deployment=stats)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        seed: estimate(seed, rows, stored)
        for seed, rows, stored in load_inputs(args.work_dir)
    }
    assert set(result) == {"181119", "181120"}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
