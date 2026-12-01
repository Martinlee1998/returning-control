"""Recompute the ALFWorld handback tables from the two compact task ledgers."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np


def read_ledger(directory, name, expected_tasks):
    with gzip.open(directory / (name + ".jsonl.gz"), "rt", encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    assert len(rows) == len({r["id"] for r in rows}) == expected_tasks
    for row in rows:
        assert row["id"] == hashlib.sha256(row["game_id"].encode()).hexdigest()[:16]
        assert (row["early_group"] is not None) == (
            row["trigger_open"] and row["trigger_step"] <= 8
        )
    return rows


def interval(rows, differences, fixed_rooms):
    by_room = defaultdict(list)
    for row, value in zip(rows, differences):
        by_room[row["room"]].append(value)
    if fixed_rooms:
        rng = np.random.default_rng(181132)
        sums = np.zeros(10000)
        for room in sorted(by_room):
            values = np.array(by_room[room])
            indices = rng.integers(len(values), size=(len(sums), len(values)))
            sums += values[indices].sum(axis=1)
    else:
        totals = np.array([sum(by_room[room]) for room in sorted(by_room)])
        rng = np.random.default_rng(181118)
        indices = rng.integers(len(totals), size=(5000, len(totals)))
        sums = totals[indices].sum(axis=1)
    return np.quantile(100 * sums / len(rows), [0.025, 0.975])


def rounded(value):
    return str(Decimal(str(value)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def print_tables(rows, official):
    name = "Official" if official else "Additional rooms"
    expected = {
        (True, "base_win"): (10, 15.67, "-4.23", "-8.15", "-0.62", [5, 12, 2, 14]),
        (True, "program_win"): (128, 128, "0.00", "0.00", "0.00", [17, 0, 14, 2]),
        (False, "base_win"): (14, 15, "-1.04", "-8.33", "6.25", [5, 16, 1, 13]),
        (False, "program_win"): (38, 41, "-3.13", "-10.42", "4.17", [21, 0, 9, 5]),
    }
    for receiver in ["base_win", "program_win"]:
        control = []
        control_calls = []
        for row in rows:
            if official:
                weights = [1 / 12, 0, 1 / 12, 10 / 12]
                control.append(
                    sum(w * a[receiver] for w, a in zip(weights, row["fixed"]))
                )
                control_calls.append(
                    sum(w * a["expert_calls"] for w, a in zip(weights, row["fixed"]))
                )
            else:
                control.append(row["matched"][receiver])
                control_calls.append(row["matched"]["expert_calls"])
        event = np.array([r["event"][receiver] for r in rows])
        delta = event - control
        lo, hi = interval(rows, delta, official)
        calls = sum(r["event"]["expert_calls"] for r in rows)
        print(
            f"{name}, {receiver}: wins {event.sum()}/{sum(control):.2f}, "
            f"expert calls {calls}/{sum(control_calls):.1f}, "
            f"event - control {rounded(100 * delta.mean())} pp [{rounded(lo)}, {rounded(hi)}]"
        )
        pairs = Counter(
            (r["expert_full_win"], r["event"][receiver])
            for r in rows
            if r["trigger_open"]
        )
        counts = [pairs[state] for state in [(1, 1), (1, 0), (0, 1), (0, 0)]]
        assert (
            int(event.sum()),
            round(sum(control), 2),
            rounded(100 * delta.mean()),
            rounded(lo),
            rounded(hi),
            counts,
        ) == expected[official, receiver]
        assert (calls, round(sum(control_calls), 1)) == (
            (484, 486.8) if official else (2251, 2251)
        )
        print("  Actual triggers [both, expert only, receiver only, neither]:", counts)


def compare_immediate_program(rows):
    strata = defaultdict(Counter)
    by_id = {r["id"]: r for r in rows}
    assert {r["matched_donor"] for r in rows} == set(by_id)
    for r in rows:
        matched = r["matched"]["expert_calls"]
        assert matched == by_id[r["matched_donor"]]["event"]["expert_calls"]
        assert matched <= r["expert_full_calls"]
        group = (
            "no trigger"
            if r["trigger_step"] is None
            else ("actual handback" if r["trigger_open"] else "terminal trigger")
        )
        pair = (r["immediate"]["program_win"], r["event"]["program_win"])
        strata[group][pair] += 1
        if pair == (1, 0):
            assert group == "no trigger" and r["event"]["expert_calls"] == 36
    print(
        "Additional rooms, immediate program vs event [both, immediate only, event only, neither]"
    )
    for group in ["actual handback", "terminal trigger", "no trigger"]:
        print(" ", group, [strata[group][p] for p in [(1, 1), (1, 0), (0, 1), (0, 0)]])
    assert strata["actual handback"] == {(1, 1): 30, (0, 0): 5}
    assert strata["terminal trigger"] == {(1, 1): 6}
    assert strata["no trigger"] == {(1, 1): 2, (1, 0): 48, (0, 0): 5}


def check_worlds(official, new, directory):
    for rows, totals in (
        (official, (133, 3, 128, 35, 93, 6)),
        (new, (94, 6, 86, 29, 57, 14)),
    ):
        active = [r for r in rows if r["entry_active"]]
        available = [
            bool(r["immediate"]["program_win"] or r["immediate"]["base_win"])
            for r in active
        ]
        assert all(win or not r["expert_full_win"] for win, r in zip(available, active))
        observed = (
            len(active),
            sum(r["immediate"]["base_win"] for r in rows),
            sum(r["immediate"]["program_win"] for r in rows),
            sum(r["expert_full_win"] for r in rows),
            sum(win and not r["expert_full_win"] for win, r in zip(available, active)),
            sum((r["goal_count_change"] or 0) > 0 for r in rows),
        )
        assert observed == totals
    assert sum(r["reset_program_win"] for r in official) == 128
    assert sum((r["goal_count_change"] or 0) > 0 for r in new if r["trigger_open"]) == 8
    assert tuple(
        sum(r["dev"][key] for r in new)
        for key in ("base_win", "program_win", "expert_calls")
    ) == (26, 58, 1663)
    case = json.loads((directory / "pencil_example.json").read_text(encoding="utf8"))
    row = next(r for r in official if r["id"] == case["id"])
    assert row["game_id"] == case["game_id"]
    assert (
        row["trigger_open"]
        and row["trigger_step"] == case["public_observations"]["trigger"]["step"]
    )
    assert row["goal_count_change"] == (
        case["offline_scoring"]["expert_suffix"][0]["max_satisfied"]
        - case["offline_scoring"]["max_satisfied_before_trigger"]
    )


def transfer(official, new):
    source = [r for r in official if r["early_group"]]
    eligible = [r for r in new if r["early_group"]]
    print(f"Early nonterminal triggers: {len(source)} source, {len(eligible)} target")
    for receiver in ["base_win", "program_win"]:
        scores = {}
        for group in {r["early_group"] for r in source}:
            members = [r for r in source if r["early_group"] == group]
            wins = sum(r["event"][receiver] for r in members)
            n = len(members)
            scores[group] = (
                (sum(r["expert_full_win"] for r in members) - wins) / (n + 2),
                (n - wins + 1) / (n + 2),
            )
        selected = []
        for score_index in [0, 1]:

            def rank(r, scores=scores, score_index=score_index):
                tie = hashlib.sha256(
                    ("alfworld-value-transfer-tie-v1/" + r["id"]).encode()
                ).digest()
                return -scores[r["early_group"]][score_index], tie

            selected.append(
                {r["id"] for r in sorted(eligible, key=rank)[: len(eligible) // 2]}
            )
        assert selected[0] == selected[1]
        release = {r["id"] for r in eligible} - selected[0]
        wins = sum(
            r["event"][receiver] if r["id"] in release else r["expert_full_win"]
            for r in new
        )
        calls = sum(
            r["event"]["expert_calls"] if r["id"] in release else r["expert_full_calls"]
            for r in new
        )
        assert (len(source), len(eligible), len(selected[0])) == (33, 11, 5)
        assert (wins, calls) == ((27, 2626) if receiver == "base_win" else (30, 2649))
        print(
            f"  {receiver}: both rankings retain {len(selected[0])}, {wins} wins, {calls} calls"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data_dir", nargs="?", type=Path, default=Path(__file__).resolve().parent
    )
    directory = parser.parse_args().data_dir
    official = read_ledger(directory, "official134", 134)
    new = read_ledger(directory, "newroom96", 96)
    assert len({r["room"] for r in official}) == 4
    assert sorted(Counter(r["room"] for r in new).values()) == [2] * 48
    print_tables(official, True)
    print_tables(new, False)
    compare_immediate_program(new)
    check_worlds(official, new, directory)
    transfer(official, new)


if __name__ == "__main__":
    main()
