"""Refit the registered stopping and re-entry policies on one shared half-split."""

import functools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import single_call as ev

ev.fold = functools.lru_cache(None)(ev.fold)
SEEDS = ("181119", "181120")
DATA = {}
INF = 10**9


def loss_onset(row):
    if row.hits[3]:
        for rank in sorted(set(k for k in row.ranks if k is not None)):
            if not row.hits[ev.original_arm(row, rank + 1)]:
                return rank
    return INF


def setup(data_dir):
    for seed, rows, stored in ev.load_inputs(data_dir):
        rows.sort(key=lambda r: r.block)
        DATA[seed] = (rows, np.array([loss_onset(r) for r in rows]), stored)


def predict_all(model, row):
    return [
        ev.choose(model, row.domain, row.fourth, lambda: row.fifth, p)
        for p in ev.PENALTIES
    ]


def score_fit(seed, mask):
    rows, onsets, stored = DATA[seed]
    calibration = [r for r, valid in zip(rows, mask) if valid]
    target = [r for r, valid in zip(rows, mask) if not valid]
    assert len(calibration) == len(target) == 734
    cutoff = int(np.partition(onsets[mask], 2)[2])
    oof = [[0, 0] for _ in ev.PENALTIES]
    for outer in range(5):
        train = [r for r in calibration if ev.fold(r.block, "outer", 5) != outer]
        model = ev.fit_stopping_policy(train)
        for r in calibration:
            if ev.fold(r.block, "outer", 5) == outer:
                for i, arm in enumerate(predict_all(model, r)):
                    oof[i][0] += int(r.hits[3] > r.hits[arm])
                    oof[i][1] += int(arm != 0)
    qualifying = [i for i, x in enumerate(oof) if x[0] <= 3]
    if qualifying:
        selected = min(
            qualifying, key=lambda i: (oof[i][1], oof[i][0], ev.PENALTIES[i])
        )
    else:
        selected = min(
            range(len(oof)), key=lambda i: (oof[i][0], oof[i][1], ev.PENALTIES[i])
        )
    penalty = ev.PENALTIES[selected]
    model = ev.fit_stopping_policy(calibration)
    ref = {r.block: ev.original_arm(r, cutoff) for r in target}
    one = {
        r.block: ev.choose(model, r.domain, r.fourth, lambda: r.fifth, penalty)
        for r in target
    }
    cost = ev.cal_bill(calibration)
    row = dict(
        seed=seed,
        threshold=cutoff,
        penalty=penalty,
        qualified=int(bool(qualifying)),
        oof_misses=oof[selected][0],
        oof_calls=oof[selected][1],
    )
    potential = sum(
        not r.shared and r.ranks[1] is not None and r.hits[3] for r in calibration
    )
    for name, arms in (("one", one), ("reentry", ref)):
        totals = ev.summarize(target, arms, ref)
        for key in ("calls", "calls4", "calls5", "successes", "misses", "recoveries"):
            row[name + "_" + key] = totals[key]
        if name == "one":
            row["wins"], row["losses"] = totals["paired_wins"], totals["paired_losses"]
        label_cost = cost["one_call_full" if name == "one" else "reentry_full"]
        row[name + "_label_calls"] = label_cost
        row[name + "_full_calls"] = 1468 + label_cost + totals["calls"]
        row[name + "_fit_only_full"] = (
            1468
            + cost["reference_fourth"]
            + cost["reference_fifth"]
            + totals["calls"]
            + (potential if name == "one" else 0)
        )
        row[name + "_whole_success"] = (
            stored["background_successes"]
            + sum(r.hits[3] for r in calibration)
            + totals["successes"]
        )
    assert (
        row["wins"] - row["losses"] == row["one_successes"] - row["reentry_successes"]
    )
    return row
