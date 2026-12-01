"""Replay the completed native main study without a simulator or model."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import random

import numpy as np

from compact_replay import replay

HERE = Path(__file__).resolve().parent
ARMS = ("reference", "permanent", "reentry")
ROLES = ("base", "expert")
ACTIONABLE = "actionable_handback"


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def task_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def check_binding(tasks, report):
    assigned = read(HERE / "SPLIT.json")
    frozen = read(HERE / "FINAL_FROZEN.json")
    fit = read(HERE / "FIT.json")
    acquisition = read(HERE / "ACQUISITION.json.gz")["tasks"]
    sequence = assigned["calibration_ids"] + assigned["evaluation_ids"]
    assert len(sequence) == len(set(sequence)) == len(acquisition)
    random.Random(assigned["execution_seed"]).shuffle(sequence)
    assert sequence == [t["id"] for t in acquisition]
    metadata = {t["id"]: t for t in fit["tasks"] + acquisition}
    assert len(metadata) == len(tasks) == len({t["id"] for t in tasks})
    groups = {key: [t for t in tasks if t["split"] == key] for key in ("fit", "calibration", "evaluation")}
    expected = {"fit": [t["id"] for t in fit["tasks"]],
                "calibration": assigned["calibration_ids"], "evaluation": assigned["evaluation_ids"]}
    assert tuple(map(len, expected.values())) == (frozen["n_fit"], frozen["n_cal"], frozen["n_evaluation"])
    for group, rows in groups.items():
        assert [t["id"] for t in rows] == expected[group]
        census = report["task_split_inventory"][group]
        assert census == dict(n=len(rows), rooms=len({t["room"] for t in rows}),
                              families=dict(Counter(t["family"] for t in rows)),
                              prior_room_tasks=sum(metadata[t["id"]]["prior_room"] for t in rows))
        name = "cal" if group == "calibration" else group
        for category, values in report["eligibility"][name].items():
            matches = [t for t in rows if t["eligibility"] == category]
            assert values == dict(tasks=len(matches), reference_successes=sum(t["arms"]["reference"]["won"] for t in matches))
        for t in rows:
            assert all(t[k] == metadata[t["id"]][k] for k in ("room", "family"))
            assert t["eligibility"] in report["eligibility"][name]
            assert (t["score"] is not None) == (t["eligibility"] == ACTIONABLE)
            assert (t["entry"] is None) == (t["eligibility"] == "no_first_entry")
            assert set(t["arms"]) == set(ARMS)
            if t["score"] is None:
                assert t["arms"]["reference"] == t["arms"]["permanent"] == t["arms"]["reentry"]
            for arm in t["arms"].values():
                assert type(arm["won"]) is bool and 0 <= arm["native_actions"] <= 40
                assert arm["status"] in ("completed", "policy_failure")
                assert bool(arm["policy_error"]) == (arm["status"] == "policy_failure")
                assert not (arm["status"] == "policy_failure" and arm["won"])

    verified_steps = {}
    for name, rows in (("fit", groups["fit"]), ("population", groups["calibration"] + groups["evaluation"])):
        receipt = read(HERE / name / "VERIFIED.json")
        record = {r["id"]: r for r in receipt["records"]}
        assert receipt["complete"] and receipt["tasks"] == len(rows) == len(record)
        assert receipt["episodes"] == 3 * len(rows)
        assert receipt["n_native_actions_replayed"] == sum(r["native_steps"] for r in record.values())
        for t in rows:
            r = record[t["id"]]
            assert r["ref_won"] == t["arms"]["reference"]["won"]
            assert r["eligibility"] == t["eligibility"]
            assert r["native_steps"] == sum(a["native_actions"] for a in t["arms"].values())
        verified_steps[name] = receipt["n_native_actions_replayed"]

    fit_gate = read(HERE / "GATE.json")
    assert {r["id"] for r in fit_gate["fit"]} == set(expected["fit"])
    assert all(bool(r["eligible_states"]) == (r["maximum"] is not None) for r in fit_gate["fit"])
    maxima = sorted(r["maximum"] for r in fit_gate["fit"] if r["maximum"] is not None)
    k = (len(maxima) + 1) // 2
    assert (fit_gate["n_finite"], fit_gate["rank"]) == (len(maxima), k)
    assert fit_gate["gate"] == frozen["gate"] == (maxima[k - 1] if k else "inf")
    successes = sum(t["eligibility"] == ACTIONABLE and t["arms"]["reference"]["won"] for t in groups["fit"])
    assert successes == assigned["fit_successful_opportunities"] == frozen["fit_successful_opportunities"]
    p = successes / len(expected["fit"])
    n, z = len(expected["fit"]), 1.2815515655446004
    lower = (p + z*z/(2*n) - z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1 + z*z/n)
    assert math.isclose(lower, assigned["fit_one_sided90_wilson_lower"], abs_tol=1e-12)
    failures = {split: sum(a["status"] == "policy_failure" for t in rows for a in t["arms"].values())
                for split, rows in groups.items()}
    return groups, dict(gate=fit_gate["gate"], fit_finite_maxima=len(maxima),
                        native_verified_actions=verified_steps, observed_policy_failures=failures)


def arm_at(task, arm, threshold):
    score = task["score"]
    if isinstance(threshold, list):
        cutoff = tuple(threshold)
    else:
        assert threshold in ("keep reference", "positive infinity")
        cutoff = (-math.inf,) if threshold == "keep reference" else (math.inf,)
    returned = score is not None and (int(score["repeat"]), score["score"]) < cutoff
    return task["arms"][arm if returned else "reference"]


def check_intervals(evaluation, procedures):
    for procedure in procedures.values():
        selection = {(a, b): [arm_at(t, a, procedure["calibration"][b]["threshold"]) for t in evaluation]
                     for a in ARMS[1:] for b in ARMS[1:]}
        for name, (left, right) in {
            "permit_reentry_at_permanent_cutoff": (("permanent", "permanent"), ("reentry", "permanent")),
            "recalibrated_reentry_minus_permanent": (("permanent", "permanent"), ("reentry", "reentry")),
            "recalibrate_within_reentry": (("reentry", "permanent"), ("reentry", "reentry")),
        }.items():
            rooms = defaultdict(lambda: np.zeros(6, dtype=float))
            for t, a, b in zip(evaluation, selection[left], selection[right], strict=True):
                active = t["eligibility"] == ACTIONABLE
                ref_won = t["arms"]["reference"]["won"]
                rooms[t["room"]] += np.array([
                    1, int(b["won"])-int(a["won"]), b["calls"].get("expert", 0)-a["calls"].get("expert", 0),
                    int(ref_won and not b["won"])-int(ref_won and not a["won"]), active, active and ref_won,
                ])
            data = np.array([rooms[key] for key in sorted(rooms)])
            original = procedure["intervals"][name]
            assert len(data) == original["rooms"] and original["draws"] == 5000
            weights = np.random.default_rng(202611303204).multinomial(
                len(data), np.full(len(data), 1/len(data)), size=original["draws"])
            samples = weights @ data
            for key, col, den in (("completion_difference", 1, 0), ("expert_calls_per_task_difference", 2, 0),
                                  ("miss_per_actionable_difference", 3, 4),
                                  ("miss_per_actionable_ref_win_difference", 3, 5)):
                valid = samples[:, den] > 0
                expected = original[key]
                assert int(valid.sum()) == expected["usable_draws"]
                np.testing.assert_allclose(data[:, col].sum()/data[:, den].sum(), expected["estimate"], atol=1e-12, rtol=0)
                np.testing.assert_allclose(np.quantile(samples[valid, col]/samples[valid, den], [.025,.975]),
                                           expected["percentile95"], atol=1e-12, rtol=0)


def check_reference(groups, report):
    cal, ev = groups["calibration"], groups["evaluation"]
    ref_cal = {r: sum(t["arms"]["reference"]["calls"].get(r, 0) for t in cal) for r in ROLES}
    assert ref_cal == report["reference_only_calibration"]
    research_cal = {r: sum(t["all_arm_union_calls"][r] for t in cal) for r in ROLES}
    assert research_cal == report["actual_calibration_research_bank"]
    ref = report["reference_eval"]
    assert ref["n"] == len(ev)
    assert ref["won"] == sum(t["arms"]["reference"]["won"] for t in ev)
    assert ref["native_actions"] == sum(t["arms"]["reference"]["native_actions"] for t in ev)
    for role in ROLES:
        assert ref[role+"_calls"] == sum(t["arms"]["reference"]["calls"].get(role, 0) for t in ev)
    return dict(reference_full_workload={r: report["actual_fit_bank"][r] + ref_cal[r] + ref[r+"_calls"] for r in ROLES},
                reference_full_workload_successes=report["fit_cal_common_reference_successes"] + ref["won"])


def check_ordering(groups, report):
    observed = read(HERE / "ORDERING_RECEIPT.json")
    for split, rows in groups.items():
        entry = observed["ordering"][split]
        patterns = report["native_triplets_REF_PERM_REENTRY"]["cal" if split == "calibration" else split]
        assert patterns == entry["patterns"]
        assert patterns["110"] == len(entry["spoiled"]) and patterns["101"] == entry["reference_rescues"]
        spoils = [t for t in rows if [t["arms"][a]["won"] for a in ARMS] == [True, True, False]]
        assert {t["id"] for t in spoils} == {r["id"] for r in entry["spoiled"]}
        for estimand, proc in report["procedures"].items():
            for learner, fit in proc["calibration"].items():
                count = sum(arm_at(t, "reentry", fit["threshold"]) is t["arms"]["reentry"] for t in spoils)
                assert count == entry["spoils_at_calibrated_handback"][estimand][learner]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = read(HERE / "FORMAL_REPORT.json")
    tasks = task_rows(HERE / "FORMAL_TASKS.jsonl.gz")
    groups, binding = check_binding(tasks, report)
    checks = replay(HERE)
    check_intervals(groups["evaluation"], report["procedures"])
    check_ordering(groups, report)
    boundary = read(HERE / "reset_controls/PRIMARY_LEDGER_BOUNDARY.json")
    assert sum(report["physical"]["reservation_rows"].values()) == boundary["last_primary_id"]
    boundary_check = read(HERE / "PRIMARY_BOUNDARY_VERIFICATION.json")
    assert boundary_check["boundary"] == boundary["last_primary_id"]
    assert boundary_check["read_only_physical_replay_equal_to_original"] and boundary_check["canonical_files_mtimes_unchanged"]
    result = dict(**checks, **binding, **check_reference(groups, report), logical_fit=report["actual_fit_bank"],
                  reference_eval=report["reference_eval"], procedures=report["procedures"],
                  recorded_physical_acquisition=report["physical"], primary_ledger_boundary=boundary,
                  gate_learning_subset=report["gate_only_permanent_window_fit"])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Native roster, gate, eligibility, role-specific bills, cutoff crossovers and room intervals verified.")


if __name__ == "__main__":
    main()
