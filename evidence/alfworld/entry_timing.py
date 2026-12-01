"""Post hoc paired changes from immediate handback to waiting, for each receiver."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from verify import read_ledger

HERE = Path(__file__).resolve().parent
RECEIVERS = ("base", "program")


def discrete_interval(strata):
    """Integer multiplicities of ordered bootstrap draws, with lower-inverse-CDF quantiles."""
    distribution = {0: 1}
    arrangements = 1
    for scores in strata:
        frequency = Counter(scores)
        for _ in range(len(scores)):
            summed = Counter()
            for old, ways in distribution.items():
                for score, multiplicity in frequency.items():
                    summed[old + score] += ways * multiplicity
            distribution = summed
        arrangements *= len(scores) ** len(scores)
    assert sum(distribution.values()) == arrangements
    lower = None
    cumulative = 0
    for value, ways in sorted(distribution.items()):
        cumulative += ways
        if lower is None and 40 * cumulative >= arrangements:
            lower = value
        if 40 * cumulative >= 39 * arrangements:
            return [lower, value]
    raise AssertionError("incomplete bootstrap distribution")


def analyze(rows, whole_rooms):
    n = len(rows)
    changes = defaultdict(list)
    pairs = {r: defaultdict(Counter) for r in RECEIVERS}
    for row in rows:
        category = (
            "open_trigger"
            if row["trigger_open"]
            else ("no_trigger" if row["trigger_step"] is None else "terminal_trigger")
        )
        differences = []
        for r in RECEIVERS:
            before, after = (row[p][r + "_win"] for p in ("immediate", "event"))
            pairs[r][category][(before, after)] += 1
            differences.append(after - before)
        base, program = differences
        changes[row["room"]].append((base, program, program - base))
    if whole_rooms:
        assert sorted(map(len, changes.values())) == [2] * 48
    else:
        assert sorted(map(len, changes.values())) == [11, 19, 27, 77]
    output = {}
    for i, metric in enumerate((*RECEIVERS, "interaction_program_minus_base")):
        by_room = [[task[i] for task in tasks] for tasks in changes.values()]
        room_totals = [sum(room) for room in by_room]
        strata = [room_totals] if whole_rooms else by_room
        ci = discrete_interval(strata)
        change = sum(room_totals)
        out = {
            "task_sum": change,
            "pp": 100 * change / n,
            "ci_tasks": ci,
            "ci_pp": [100 * x / n for x in ci],
        }
        if metric in RECEIVERS:
            trigger = pairs[metric]
            totals = sum(trigger.values(), Counter())
            out.update(
                immediate=totals[1, 0] + totals[1, 1],
                event=totals[0, 1] + totals[1, 1],
                gains_losses=[totals[0, 1], totals[1, 0]],
                rooms_by_difference=dict(sorted(Counter(room_totals).items())),
                pairs_by_trigger={
                    k: {f"{x}{y}": v[x, y] for x in (0, 1) for y in (0, 1)}
                    for k, v in trigger.items()
                },
            )
        output[metric] = out
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    output = {}
    expected = {
        "official": ((3, 10, 7, 0), (128, 128, 0, 0), (-7, [-12, -2]), [2, 12], [0, 0]),
        "additional": (
            (6, 14, 11, 3),
            (86, 38, 0, 48),
            (-56, [-66, -46]),
            [1, 15],
            [-59, -37],
        ),
    }
    for cohort, filename, size in (
        ("official", "official134", 134),
        ("additional", "newroom96", 96),
    ):
        summary = analyze(read_ledger(HERE, filename, size), cohort == "additional")
        a, b, interaction, ci_base, ci_program = expected[cohort]
        for name, counts, ci in (("base", a, ci_base), ("program", b, ci_program)):
            s = summary[name]
            assert (s["immediate"], s["event"], *s["gains_losses"]) == counts
            assert s["ci_tasks"] == ci
        d = summary["interaction_program_minus_base"]
        assert (d["task_sum"], d["ci_tasks"]) == interaction
        output[cohort] = summary
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")
    for cohort, summaries in output.items():
        for name, s in summaries.items():
            print(
                f"{cohort} {name}: {s['task_sum']:+d} tasks, {s['pp']:+.6f} pp; interval {s['ci_pp']}"
            )


if __name__ == "__main__":
    main()
