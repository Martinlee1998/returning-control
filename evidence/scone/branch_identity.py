"""Locate the source of the paired cutoff and deployment effects by fourth-step successor."""

import argparse
import csv
import gzip
import json
from bisect import bisect_left
from collections import Counter
from pathlib import Path

from verify_factorial import INF, hash32, nodes_and_curve

ROOT = Path(__file__).resolve().parent


def state_at(curve, cutoff):
    keys, states, _, _ = curve
    return states[bisect_left(keys, cutoff)]


def crossed_cutoffs(rows, ranks, panel, entry):
    """Apply both return rules at each of the two cutoffs from verify_factorial."""
    out = {}
    for rule in ("permanent", "reentry"):
        for fitted_for in ("permanent", "reentry"):
            cutoff = panel[f"{entry}/{fitted_for}"]["cutoff_rank"]
            counts = {fold: Counter() for fold in ("calibration", "deployment")}
            for domain, task, block, scores, tracks, wins in rows:
                r = ranks[block]
                assert (r["selected_id"], r["domain"]) == (task, domain)
                q4, q_base, q_paid = (
                    int(r[key]) if r[key] else None
                    for key in ("rank_4", "rank_5_base", "rank_5_paid")
                )
                released = q4 is not None and q4 < cutoff
                q5 = q_base if released else q_paid
                ask4 = q4 is not None and not released
                ask5 = (
                    q5 is not None
                    and q5 >= cutoff
                    and (rule == "reentry" or not released)
                )
                arm = int(not released) + 2 * int(ask5)
                win = wins[arm]
                fold = "calibration" if r["calibration"] == "1" else "deployment"
                counts[fold].update(
                    tasks=1,
                    successes=win,
                    calls4=int(ask4),
                    calls5=int(ask5),
                    calls=int(ask4) + int(ask5),
                    misses=int(wins[3] > win),
                    gains=int(win > wins[3]),
                    reference_successes=wins[3],
                )
            for c in counts.values():
                assert (
                    c["tasks"] == 734
                    and c["successes"]
                    == c["reference_successes"] + c["gains"] - c["misses"]
                )
            if fitted_for == rule:
                assert (
                    counts["deployment"]["calls"]
                    == panel[f"{entry}/{rule}"]["fixed_later_calls"]
                )
            out[f"{rule}@{fitted_for}"] = {"cutoff_rank": cutoff, **counts}
    return out


def examine(rows, delayed_records=None):
    paths = {r[2]: r for r in rows}
    cal = set(
        sorted(paths, key=lambda b: hash32("bvi-calibrated-return-fold-20261111", b))[
            :734
        ]
    )
    curves = {
        p: {key: nodes_and_curve(r, p) for key, r in paths.items()}
        for p in ("permanent", "reentry")
    }
    cuts = {p: sorted(cc[b][2] for b in cal)[2] for p, cc in curves.items()}
    grouped = {kind: Counter() for kind in ("same", "distinct")}
    critical = {p: [] for p in curves}
    for block, record in paths.items():
        domain, rid, _, _, tracks, wins = record
        z = grouped["same" if tracks[0] == tracks[1] else "distinct"]
        z["all"] += 1
        z["ref_success"] += wins[3]
        o_perm = curves["permanent"][block][2]
        o_re = curves["reentry"][block][2]
        if o_re > o_perm and delayed_records is not None:
            assert tracks[0] == tracks[1] and list(wins) == [0, 0, 1, 1]
            delayed_records.append((domain, rid))
        z["onset_earlier"] += int(o_re < o_perm)
        z["onset_later"] += int(o_re > o_perm)
        z["onset_equal_finite"] += int(o_re == o_perm != INF)
        for policy in curves:
            if block in cal and curves[policy][block][2] == cuts[policy]:
                critical[policy].append((domain, block, rid, tracks, wins))
        if block in cal:
            continue
        z["deployment"] += 1

        p = state_at(curves["permanent"][block], cuts["permanent"])
        mid = state_at(curves["reentry"][block], cuts["permanent"])
        r = state_at(curves["reentry"][block], cuts["reentry"])
        for name, old, new in (("open", p, mid), ("refit", mid, r), ("combined", p, r)):
            z[name + "_wins_gained"] += int(new[0] > old[0])
            z[name + "_wins_lost"] += int(new[0] < old[0])
            z[name + "_calls_saved"] += int(old[1] - new[1])
        z["reentered"] += int(r[4])
    return {
        "by_fourth_successor": grouped,
        "first_loss_defining_fixed_cutoff": critical,
    }



def risk_roster_overlap(paths):
    """Compare enrollment before interpreting overlap in changed deployment outcomes."""
    enrolled, changed = [], []
    for by_entry in paths.values():
        records = {r[2]: r for r in by_entry["risk"]}
        ordered = sorted(records, key=lambda b: hash32("bvi-calibrated-return-fold-20261111", b))
        calibration, deployment = ordered[:734], ordered[734:]
        curves = {rule: {b: nodes_and_curve(r, rule) for b, r in records.items()}
                  for rule in ("permanent", "reentry")}
        cutoffs = {rule: sorted(by_block[b][2] for b in calibration)[2]
                   for rule, by_block in curves.items()}
        enrolled.append({(records[b][0], records[b][1]) for b in deployment})
        changed.append({(records[b][0], records[b][1]) for b in deployment if
                        state_at(curves["permanent"][b], cutoffs["permanent"])[0] !=
                        state_at(curves["reentry"][b], cutoffs["reentry"])[0]})
    shared = enrolled[0] & enrolled[1]
    any_change = changed[0] | changed[1]
    return {
        "risk_enrolled_per_fit": [len(v) for v in enrolled],
        "risk_enrolled_by_both": len(shared),
        "changed_in_either_fit": len(any_change),
        "changed_among_tasks_enrolled_by_only_one_fit": len(any_change - shared),
        "changed_among_tasks_enrolled_by_both": len(any_change & shared),
        "changed_in_both_fits": len(changed[0] & changed[1]),
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    with gzip.open(ROOT / "scone_numeric.json.gz", "rt", encoding="utf-8") as f:
        data = json.load(f)
    fixed = json.loads(
        (args.work_dir / "factorial_audit.json").read_text(encoding="utf8")
    )
    with gzip.open(
        args.work_dir / "block_policy_ranks.csv.gz", "rt", encoding="utf8"
    ) as stream:
        rank_rows = list(csv.DictReader(stream))
    cross = {}
    for seed, rosters in data["paths"].items():
        panel = fixed["per_seed"][seed]["cells"]
        cross[seed] = {}
        for entry, rows in rosters.items():
            ranks = {
                r["block"]: r
                for r in rank_rows
                if (r["seed"], r["entry"]) == (seed, entry)
            }
            cross[seed][entry] = crossed_cutoffs(rows, ranks, panel, entry)
    (args.work_dir / "cutoff_crossover.json").write_text(
        json.dumps(cross, indent=2) + "\n", encoding="utf8"
    )
    overlap = risk_roster_overlap(data["paths"])
    delayed_records = []
    out = {
        seed: {entry: examine(rows, delayed_records) for entry, rows in rosters.items()}
        for seed, rosters in data["paths"].items()
    }
    overlap["delayed_loss_records"] = len(delayed_records)
    overlap["distinct_delayed_loss_tasks"] = len(set(delayed_records))
    (args.work_dir / "enrollment_overlap.json").write_text(
        json.dumps(overlap, indent=2) + "\n", encoding="utf8"
    )
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for seed, rosters in out.items():
        for entry, study in rosters.items():
            for kind, group in study["by_fourth_successor"].items():
                print(
                    seed,
                    entry,
                    kind,
                    *(
                        group[k]
                        for k in (
                            "all",
                            "onset_earlier",
                            "onset_later",
                            "combined_wins_gained",
                            "combined_wins_lost",
                            "combined_calls_saved",
                            "reentered",
                        )
                    ),
                )


if __name__ == "__main__":
    main()
