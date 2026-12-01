"""Reproduce rank cutoffs, policy crossover outcomes and bills from compact native records."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path


def replay(directory):
    report = json.loads((directory / "FORMAL_REPORT.json").read_text())
    with gzip.open(directory / "FORMAL_TASKS.jsonl.gz", "rt", encoding="utf-8") as stream:
        tasks = [json.loads(line) for line in stream]
    assert len({t["id"] for t in tasks}) == len(tasks)
    fit = [t for t in tasks if t["split"] == "fit"]
    calibration = [t for t in tasks if t["split"] == "calibration"]
    evaluation = [t for t in tasks if t["split"] == "evaluation"]
    assert [len(fit), len(calibration), len(evaluation)] == [report[k] for k in ("n_fit", "n_cal", "n_eval")]
    assert len(fit) + len(calibration) + len(evaluation) == len(tasks)
    alternatives = ("permanent", "reentry")
    fit_cost = {r: sum(t["all_arm_union_calls"][r] for t in fit) for r in ("base", "expert")}
    assert fit_cost == report["actual_fit_bank"]
    reference_credits = sum(t["arms"]["reference"]["won"] for t in fit + calibration)
    assert reference_credits == report["fit_cal_common_reference_successes"]
    patterns = {}
    for group, sample in (("fit", fit), ("cal", calibration), ("evaluation", evaluation)):
        observed = Counter("".join(str(int(t["arms"][a]["won"])) for a in ("reference", *alternatives)) for t in sample)
        patterns[group] = {f"{i:03b}": observed[f"{i:03b}"] for i in range(8)}
    assert patterns == report["native_triplets_REF_PERM_REENTRY"]
    infinity = (math.inf, math.inf)
    keep = (-math.inf, -math.inf)

    def handback_key(task):
        s = task["score"]
        return None if s is None else (int(s["repeat"]), s["score"])

    checked = 0
    for target, procedure in report["procedures"].items():
        if target == "all_entered_marginal":
            eligible = [t for t in calibration if t["entry"] is not None]
        else:
            assert target in ("actionable_marginal", "actionable_conditional_ref_win")
            eligible = [t for t in calibration if t["eligibility"] == "actionable_handback"]
            if target == "actionable_conditional_ref_win":
                eligible = [t for t in eligible if t["arms"]["reference"]["won"]]
        rank = (len(eligible) + 1) // 200
        for learner in alternatives:
            keys = sorted(handback_key(t) if t["arms"]["reference"]["won"] and not t["arms"][learner]["won"]
                          else infinity for t in eligible)
            threshold = keys[rank-1] if rank else keep
            recorded = procedure["calibration"][learner]
            canonical = "keep reference" if threshold == keep else "positive infinity" if threshold == infinity else list(threshold)
            assert (recorded["n"], recorded["rank"], recorded["threshold"]) == (len(eligible), rank, canonical)
            assert recorded["finite_losses"] == sum(k != infinity for k in keys)
            bank = {r: sum(t["calibration_union_calls"][learner][r] for t in calibration) for r in ("base", "expert")}
            for policy in alternatives:
                totals = Counter()
                for t in evaluation:
                    key = handback_key(t)
                    returned = key is not None and key < threshold
                    arm = t["arms"][policy if returned else "reference"]
                    ref_won = t["arms"]["reference"]["won"]
                    totals.update(dict(won=int(arm["won"]), miss=int(ref_won and not arm["won"]),
                                       gained_reference_failures=int(arm["won"] and not ref_won), returned=int(returned),
                                       reentered=int(arm["reentry"] is not None), native_actions=arm["native_actions"],
                                       base_calls=arm["calls"].get("base", 0), expert_calls=arm["calls"].get("expert", 0)))
                comparison = procedure["deployment"][policy + "_at_" + learner + "_cutoff"]
                assert all(comparison[k] == v for k, v in totals.items())
                assert comparison["matched_calibration_acquisition"] == bank
                assert comparison["matched_full_workload_receiver_bill"] == fit_cost["base"] + bank["base"] + totals["base_calls"]
                assert comparison["matched_full_workload_expert_bill"] == fit_cost["expert"] + bank["expert"] + totals["expert_calls"]
                assert comparison["full_workload_successes"] == reference_credits + totals["won"]
                checked += 1
        for projection in procedure["amortization"].values():
            baseline, candidate = [procedure["deployment"][projection[k]] for k in ("baseline", "candidate")]
            premium = ((candidate["matched_full_workload_expert_bill"] - candidate["expert_calls"])
                       - (baseline["matched_full_workload_expert_bill"] - baseline["expert_calls"]))
            saving = baseline["expert_calls"] - candidate["expert_calls"]
            horizon = math.ceil(max(0, premium) * len(evaluation) / saving) if saving > 0 else None
            assert projection["upfront_expert_premium"] == premium
            assert projection["measured_deployment_expert_saving"] == saving
            assert projection["projected_tasks_to_recover_premium"] == horizon
    return {"tasks": len(tasks), "calibrated_crossover_rows_verified": checked}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, help="Directory containing FORMAL_REPORT.json and FORMAL_TASKS.jsonl.gz")
    print(json.dumps(replay(parser.parse_args().directory)))
