"""Rebuild completed reset-control contrasts on the same evaluation tasks."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import math
import json

import numpy as np

from verify import HERE, arm_at, read, task_rows

CONTROL = HERE / "reset_controls"
MEASURES = ("won", "expert_calls", "base_calls", "native_actions")


def paired(tasks, first, second):
    grouped = defaultdict(lambda: np.zeros(1 + len(MEASURES)))
    for t, a, b in zip(tasks, first, second, strict=True):
        grouped[t["room"]] += [1] + [b[k] - a[k] for k in MEASURES]
    values = np.array([grouped[k] for k in sorted(grouped)])
    weights = np.random.default_rng(202611303204).multinomial(
        len(values), np.full(len(values), 1 / len(values)), size=5000
    )
    samples = weights @ values
    differences = samples[:, 1:] / samples[:, :1]
    result = {f: dict(mean_difference=float(values[:, j + 1].sum() / len(tasks)),
                      percentile95=np.quantile(differences[:, j], [.025, .975]).tolist())
              for j, f in enumerate(MEASURES)}
    return dict(n=len(tasks), rooms=len(values),
                second_only_wins=sum(b["won"] and not a["won"] for a, b in zip(first, second)),
                first_only_wins=sum(a["won"] and not b["won"] for a, b in zip(first, second)), **result)


def deployment_arm(arm):
    return dict(won=int(arm["won"]), native_actions=arm["native_actions"],
                base_calls=arm["calls"].get("base", 0), expert_calls=arm["calls"].get("expert", 0))


def verify_physical(report, primary):
    inc = report["physical"]["incremental_reset_controls"]
    combined = report["physical"]["combined_formal_research"]
    main = primary["physical"]
    keys = [
        ("reservations", "all_provider_charge_rows"),
        ("unknown_usage", "unknown_usage"),
        ("known_peak_USD", "known_usage_peak_USD"),
        ("unknown_reserved_USD", "unknown_reserved_USD"),
        ("dispatch_artifacts", "requests_with_dispatch_artifact"),
        ("before_dispatch_input_limit", "input_limit_before_dispatch"),
        ("known_input_tokens", "known_prompt_tokens"),
        ("known_output_tokens", "known_completion_tokens"),
    ]
    for control_key, primary_key in keys:
        delta = combined.get(control_key, 0) - inc.get(control_key, 0)
        assert math.isclose(delta, main.get(primary_key, 0), rel_tol=0, abs_tol=1e-8)
    model_counts = read(HERE / "ORDERING_RECEIPT.json")["known_primary_response_models"]
    assert model_counts == report["physical"]["known_primary_response_models"]
    assert Counter(combined["known_response_models"]) == Counter(model_counts) + Counter(inc["known_response_models"])


def verify_reset_mix(primary, report):
    mix = read(HERE / "POSTHOC_RESET_MIX.json")
    assert mix["status"] == "post-hoc descriptive expectation"
    assert mix["n"] == report["n_eval"] and mix["single_model_endpoints"] == report["arms"]
    base, expert = (report["arms"][role] for role in ("base", "expert"))
    policies = {"reference": primary["reference_eval"]}
    for name in ("actionable_marginal", "actionable_conditional_ref_win"):
        for arm in ("permanent", "reentry"):
            policies[name + "_" + arm] = primary["procedures"][name]["deployment"][arm + "_at_" + arm + "_cutoff"]
    assert policies.keys() == mix["comparisons"].keys()
    for name, policy in policies.items():
        row = mix["comparisons"][name]
        p = Fraction(policy["expert_calls"], expert["expert_calls"])
        expected_wins = base["won"] + p * (expert["won"] - base["won"])
        expected_base_calls = (1 - p) * base["base_calls"]
        assert row["p_flash_exact"] == str(p) and row["p_flash"] == float(p)
        assert row["expected_expert_calls"] == policy["expert_calls"]
        assert row["observed_wins"] == policy["won"]
        assert row["observed_receiver_calls"] == policy["base_calls"]
        for key, value in (
            ("mix_expected_wins", expected_wins),
            ("observed_minus_mix_wins", policy["won"] - expected_wins),
            ("mix_expected_receiver_calls", expected_base_calls),
            ("observed_minus_mix_receiver_calls", policy["base_calls"] - expected_base_calls),
        ):
            assert math.isclose(row[key], float(value), rel_tol=0, abs_tol=1e-10)
    return mix


def verify_native_resource_audit(main_rows, reset_rows, primary, report):
    audit = read(HERE / "FINAL_NATIVE_RESOURCE_AUDIT.json")
    boundary = read(CONTROL / "PRIMARY_LEDGER_BOUNDARY.json")["last_primary_id"]
    assert audit["primary_last_id"] == boundary
    assert audit["evaluation_ids_exactly_matched"] == len(reset_rows)
    assert audit["physical_provider"] == report["physical"]
    assert audit["unresolved_provider_usage"] == report["physical"]["combined_formal_research"]["unknown_usage"]
    for role, counter in primary["physical"]["reservation_rows"].items():
        assert audit["scopes"]["primary"][role]["new_physical_reservations"] == counter
    increments = audit["scopes"]["incremental_controls"]
    assert sum(v["new_physical_reservations"] for v in increments.values()) == audit["formal_last_id"] - boundary
    assert increments["expert"]["new_physical_reservations"] == report["physical"]["incremental_reset_controls"]["reservations"]
    for split in ("fit", "calibration", "evaluation"):
        rows = [row for row in main_rows if row["split"] == split]
        entries = Counter("no_entry" if row["entry"] is None else str(row["entry"] + 1) for row in rows)
        assert entries == audit["shared_first_expert_action_one_based"][split]
        for arm in ("reference", "permanent", "reentry"):
            records = [row["arms"][arm] for row in rows]
            key = f"{split}_{arm}"
            totals = audit["native_and_logical_totals"][key]
            assert totals == dict(tasks=len(records), native_actions=sum(r["native_actions"] for r in records),
                                  base_logical_calls=sum(r["calls"].get("base", 0) for r in records),
                                  expert_logical_calls=sum(r["calls"].get("expert", 0) for r in records))
            outcomes = Counter()
            for r in records:
                label = ("native_win" if r["won"] else "policy_failure_" + r["policy_error"]
                         if r["status"] == "policy_failure" else "40_action_horizon")
                if label == "40_action_horizon":
                    assert r["native_actions"] == 40
                outcomes[label] += 1
            assert outcomes == audit["native_endpoint_counts"][key]
    for role in ("base", "expert"):
        name = f"reset_controls_{role}"
        records = [row[role] for row in reset_rows]
        counts = audit["native_endpoint_counts"][name]
        assert counts["native_win"] == sum(r["won"] for r in records)
        assert counts["40_action_horizon"] == sum(
            r["native_actions"] == 40 and not r["won"] and not r["policy_failures"] for r in records)
        assert sum(v for k, v in counts.items() if k.startswith("policy_failure_")) == sum(
            r["policy_failures"] for r in records)
        totals = audit["native_and_logical_totals"][name]
        assert totals == dict(tasks=len(records), native_actions=sum(r["native_actions"] for r in records),
                              **{role + "_logical_calls": sum(r[role + "_calls"] for r in records)})
    return audit


def verify_controls():
    report = read(CONTROL / "RESET_REPORT.json")
    primary = read(HERE / "FORMAL_REPORT.json")
    main_rows = task_rows(HERE / "FORMAL_TASKS.jsonl.gz")
    evaluation = {t["id"]: t for t in main_rows if t["split"] == "evaluation"}
    manifest = read(CONTROL / "ROSTER.json.gz")
    assert set(manifest["roles"]) == {"base", "expert"} and manifest["horizon"] == 40
    roster = manifest["tasks"]
    acquisition = read(HERE / "ACQUISITION.json.gz")["tasks"]
    assert roster == [r for r in acquisition if r["id"] in evaluation]
    rows = task_rows(CONTROL / "RESET_TASKS.jsonl.gz")
    assert report["complete"] and report["n_eval"] == len(rows) == len(roster) == len(evaluation)
    assert [r["id"] for r in rows] == [r["id"] for r in roster] and set(evaluation) == {r["id"] for r in rows}
    tasks = [evaluation[r["id"]] for r in rows]
    assert all(r["room"] == t["room"] == manifest["room"] for r, t, manifest in zip(rows, tasks, roster, strict=True))
    references = {"reference": [deployment_arm(t["arms"]["reference"]) for t in tasks]}
    for variant in ("actionable_marginal", "actionable_conditional_ref_win"):
        procedure = primary["procedures"][variant]
        for rule, cutoff in procedure["calibration"].items():
            references[variant + "_" + rule] = [
                deployment_arm(arm_at(t, rule, cutoff["threshold"])) for t in tasks
            ]
    for role, other in (("base", "expert"), ("expert", "base")):
        selected = [t[role] for t in rows]
        for t in selected:
            assert t["won"] in (0, 1) and t["policy_failures"] in (0, 1)
            assert t["won"] + t["policy_failures"] <= 1 and 0 <= t["native_actions"] <= 40
            assert t[other + "_calls"] == 0 and t[role + "_calls"] == t["native_actions"] + t["policy_failures"]
        expected = report["arms"][role]
        assert expected["n"] == len(selected) and expected["fitting_calls"] == expected["calibration_calls"] == 0
        for key in (*MEASURES, "policy_failures"):
            assert sum(t[key] for t in selected) == expected[key]
        for policy, compare_to in references.items():
            np.testing.assert_equal(paired(tasks, compare_to, selected),
                                    report["paired"][role + "_minus_primary_policy"][policy])
    np.testing.assert_equal(paired(tasks, [t["base"] for t in rows], [t["expert"] for t in rows]),
                            report["paired"]["expert_only_minus_receiver_only"])
    verify_physical(report, primary)
    return dict(**report, posthoc_reset_mix=verify_reset_mix(primary, report),
                recorded_native_resource_audit=verify_native_resource_audit(main_rows, rows, primary, report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(verify_controls(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Complete reset controls, paired native comparisons, separate physical scopes and algebraic reset mixtures verified.")
