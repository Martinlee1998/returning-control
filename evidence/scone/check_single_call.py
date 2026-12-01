"""Check the archived original decisions and the stopping policy's information boundary."""

import argparse
import csv
import gzip
import hashlib
from dataclasses import replace
import json
from pathlib import Path

import single_call as ev


def schedule_bounds(work):
    """Oracle preservation and total-success ceilings on the admissible schedules."""
    with gzip.open(work / "block_policy_ranks.csv.gz", "rt", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    result = {}
    for seed in ("181119", "181120"):
        for entry in ("risk", "uniform"):
            pool = [r for r in rows if r["seed"] == seed and r["entry"] == entry]
            assert len(pool) == 1468
            panels = {}
            for fold, roster in (
                ("full", pool),
                ("calibration", [r for r in pool if r["calibration"] == "1"]),
                ("deployment", [r for r in pool if r["calibration"] == "0"]),
            ):
                ref = sum(int(r["both_all5"]) for r in roster)
                panels[fold] = {}
                for restriction, options in (
                    ("no_fifth", ("none", "four")),
                    ("one_call", ("none", "four", "five")),
                ):
                    best = [max(int(r[a + "_all5"]) for a in options) for r in roster]
                    misses = sum(int(r["both_all5"]) > y for r, y in zip(roster, best))
                    panels[fold][restriction] = dict(
                        tasks=len(roster),
                        reference_successes=ref,
                        minimum_missed_reference_successes=misses,
                        maximum_preserved_reference_successes=ref - misses,
                        maximum_all_five_successes=sum(best),
                    )
            result[f"{seed}/{entry}"] = panels
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    here = parser.parse_args().work_dir
    result = json.loads((here / "single_call.json").read_text(encoding="utf-8"))
    bounds = schedule_bounds(here)
    for panel, expected in (
        ("181119/risk", (17, 6, 1)),
        ("181120/risk", (21, 8, 3)),
        ("181119/uniform", (15, 5, 1)),
        ("181120/uniform", (19, 7, 1)),
    ):
        rows = bounds[panel]
        assert (
            tuple(
                rows[fold][restriction]["minimum_missed_reference_successes"]
                for fold, restriction in (
                    ("full", "no_fifth"),
                    ("deployment", "no_fifth"),
                    ("full", "one_call"),
                )
            )
            == expected
        )
    fitting = {}
    fingerprint = {
        "181119": "f5dbe8e0c9527196503042e2693e84de79c4ea8012d52f06bef70145760e08ad",
        "181120": "c6288f953b58344a73f9da4cbb0602d58def19a926a11790ad32f20dad17280a",
    }
    for seed, rows, source in ev.load_inputs(here):
        calibration = [r for r in rows if r.cal]
        target = [r for r in rows if not r.cal]
        assert not {r.block for r in calibration}.intersection(r.block for r in target)
        stored = result[seed]
        # Portable fingerprints of the archived OOF and deployment fields at every penalty.
        normalized = json.dumps(stored, sort_keys=True, separators=(",", ":")).encode(
            "utf8"
        )
        assert hashlib.sha256(normalized).hexdigest() == fingerprint[seed]
        model = ev.fit_stopping_policy(calibration)
        # On reference failure the B-weighted objective is invariant to either fifth outcome.
        masked_cal = [
            replace(r, hits=(r.hits[0], r.hits[1], 1 - r.hits[2], 0))
            if not r.hits[3]
            else r
            for r in calibration
        ]
        masked = ev.fit_stopping_policy(masked_cal)
        table = {p: [] for p in ev.PENALTIES}
        for r in target:
            for p in ev.PENALTIES:
                arm = ev.choose(model, r.domain, r.fourth, lambda: r.fifth, p)
                assert arm in (0, 1, 2)
                assert arm != 1 or r.ranks[0] is not None
                assert arm != 2 or r.ranks[1] is not None
                alter_future = ev.choose(
                    model, r.domain, r.fourth, lambda: (0.0, 0.2, None), p
                )
                assert (arm == 1) == (alter_future == 1)
                assert arm == ev.choose(masked, r.domain, r.fourth, lambda: r.fifth, p)
                table[p].append(
                    (
                        arm,
                        r.hits[arm],
                        r.hits[3],
                        r.hits[ev.original_arm(r, source["cutoff_rank"])],
                    )
                )
        for p, measured in table.items():
            entry = stored["grid"][str(p)]["deployment"]
            assert entry["successes"] == sum(row[1] for row in measured)
            assert entry["calls"] == sum(row[0] != 0 for row in measured)
            assert entry["misses"] == sum(b > win for _, win, b, _ in measured)
            assert entry["paired_wins"] == sum(win > ref for _, win, _, ref in measured)
            assert entry["paired_losses"] == sum(
                win < ref for _, win, _, ref in measured
            )
        possible_queries = sum(
            not r.shared and r.ranks[1] is not None and r.hits[3] for r in calibration
        )
        bills = stored["calibration_bills"]
        selected = stored["grid"][str(stored["selected"])]["deployment"]
        assert (
            stored["selected"] == 512 and stored["fallback"] and not stored["qualified"]
        )
        fitting[seed] = dict(
            extra_calibration_queries=possible_queries,
            fit_only_calibration_calls=bills["reference_fourth"]
            + bills["reference_fifth"]
            + possible_queries,
            fit_only_total_calls=1468
            + bills["reference_fourth"]
            + bills["reference_fifth"]
            + possible_queries
            + selected["calls"],
        )
        assert possible_queries == 9
        assert bounds[seed + "/risk"]["deployment"]["one_call"][
            "minimum_missed_reference_successes"
        ] == (1 if seed == "181119" else 2)
        print(
            seed,
            "target decisions checked",
            sum(map(len, table.values())),
            "distinct extra fifth queries after reference-success screening",
            possible_queries,
        )
    (here / "single_call_checks.json").write_text(
        json.dumps({"bounds": bounds, "fit_only": fitting}, indent=2) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
