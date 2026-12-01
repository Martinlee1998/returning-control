"""Replay both reset arms and compare them on exactly the primary evaluation tasks."""
import argparse
import gzip
import json
import math
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.revision_20261130.interactive.formal_manifest import OUT, save
from scripts.revision_20261130.interactive.collection_timing import collection_timing
from scripts.revision_20261130.interactive.reset_controls import BASE, CONTROL, ROLES
from scripts.revision_20261130.interactive.v3_study import POLICY_FAILURE_STATUSES
from scripts.revision_20261130.interactive.v4_qualify import messages


def verify_episode(task, role, record, db):
    import scripts.natural_native_20261110.native
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

    assert record["task"] == task and record["arm"] == role
    assert record["execution_status"] in ("completed", "policy_failure")
    assert all(record[k] is None for k in ("entry", "reentry", "first_return_risk", "probe_failure"))
    assert not record["risk"]
    trace, calls = record["trace"], record["calls"]
    failed = record["execution_status"] == "policy_failure"
    assert len(trace) <= 40 and len(calls) == len(trace) + int(failed)
    env = textworld.start(str(BASE / "assets" / task["game_id"]),
                          request_infos=textworld.EnvInfos(won=True, admissible_commands=True),
                          wrappers=[AlfredDemangler(shuffle=False)])
    try:
        state, reward, done = env.reset(), 0., False
        initial = state.feedback
        ids = []
        for i, saved in enumerate([record["initial_state"]] + trace):
            menu = sorted(state.admissible_commands)
            assert saved["observation"] == state.feedback and saved["admissible_commands"] == menu
            assert saved["native_won"] == bool(state.won) and saved["native_reward"] == float(reward)
            assert saved["native_done"] == bool(done)
            if i == len(calls):
                break
            assert not (done or state.won) and i < 40
            call = calls[i]
            assert call["step"] == i and call["role"] == role
            ids.append(call["physical_id"])
            receipt_role, wire, raw = db.execute(
                "SELECT role,messages,result FROM calls WHERE id=?", (ids[-1],)
            ).fetchone()
            assert receipt_role == role and json.loads(wire) == messages(initial, trace[:i], state.feedback, menu)
            result = json.loads(raw)
            valid = (result["status"] in ("ok", "length") and not result.get("parse_error")
                     and type(result.get("choice")) is int and 0 <= result["choice"] < len(menu))
            if i < len(trace):
                assert valid and trace[i]["action"] == menu[result["choice"]]
                state, reward, done = env.step(trace[i]["action"])
            else:
                reason = "invalid_json_choice" if result["status"] == "ok" and result.get("parse_error") else result["status"]
                assert not valid and failed and reason in POLICY_FAILURE_STATUSES and record["error"] == role + "_" + reason
        assert type(record["outcome"]) is bool and record["native_won"] == record["outcome"] == bool(state.won)
        assert record["native_done"] == bool(done) and record["truncated"] == (len(trace) == 40 and not state.won)
        assert (failed and not state.won) or (not record["error"] and (done or state.won or len(trace) == 40))
        return dict(won=int(state.won), native_actions=len(trace), base_calls=len(calls) if role == "base" else 0,
                    expert_calls=len(calls) if role == "expert" else 0, policy_failures=int(failed), physical_ids=ids)
    finally:
        env.close()


def replay_task(task):
    with sqlite3.connect(f"file:{OUT / 'physical.sqlite'}?mode=ro", uri=True) as db:
        result = {}
        for role in ROLES:
            path = CONTROL / role / (task["id"] + ".json")
            result[role] = verify_episode(task, role, json.loads(path.read_text()), db) if path.is_file() else None
        return result


def paired(tasks, first, second):
    import numpy as np

    fields = ("won", "expert_calls", "base_calls", "native_actions")
    grouped = defaultdict(lambda: np.zeros(1 + len(fields)))
    for t, a, b in zip(tasks, first, second, strict=True):
        grouped[t["room"]] += np.array([1] + [b[f] - a[f] for f in fields])
    values = np.array([grouped[k] for k in sorted(grouped)])
    rng = np.random.default_rng(202611303204)
    weights = rng.multinomial(len(values), np.full(len(values), 1 / len(values)), size=5000)
    samples = weights @ values
    diffs = samples[:, 1:] / samples[:, :1]
    result = {f: dict(mean_difference=float(values[:, j+1].sum() / len(tasks)),
                      percentile95=np.quantile(diffs[:, j], [.025, .975]).tolist()) for j, f in enumerate(fields)}
    return dict(n=len(tasks), rooms=len(values), second_only_wins=sum(b["won"] and not a["won"] for a, b in zip(first, second)),
                first_only_wins=sum(a["won"] and not b["won"] for a, b in zip(first, second)), **result)


def selected(row, policy="reference", cutoff="keep reference"):
    score = row["score"]
    if isinstance(cutoff, str):
        assert cutoff in ("keep reference", "positive infinity")
        threshold = (math.inf, math.inf) if cutoff == "positive infinity" else (-math.inf, -math.inf)
    else:
        threshold = tuple(cutoff)
    returned = score is not None and (int(score["repeat"]), score["score"]) < threshold
    arm = row["arms"][policy if returned else "reference"]
    return dict(won=int(arm["won"]), native_actions=arm["native_actions"], base_calls=arm["calls"].get("base", 0),
                expert_calls=arm["calls"].get("expert", 0))


def physical_bill(primary_id):
    with sqlite3.connect(f"file:{OUT / 'physical.sqlite'}?mode=ro", uri=True) as db:
        spending = {}
        for group, minimum in (("incremental_reset_controls", primary_id), ("combined_formal_research", 0)):
            count, unknown, known, reserved = db.execute("""
                SELECT count(*),sum(known IS NULL),sum(coalesce(known,0)),
                       sum(CASE WHEN known IS NULL THEN reserved ELSE 0 END)
                FROM provider_charges WHERE physical_id>?""", (minimum,)).fetchone()
            metered = Counter()
            models = Counter()
            for directory, raw in db.execute("SELECT directory,result FROM calls WHERE role='expert' AND id>?", (minimum,)):
                r = json.loads(raw) if raw else {}
                if r.get("response_model"):
                    models[r["response_model"]] += 1
                metered["dispatch_artifacts"] += bool(list(Path(directory).glob("*.request.json")))
                metered["before_dispatch_input_limit"] += r.get("status") == "input_limit"
                metered["known_input_tokens"] += r.get("prompt_tokens") or 0
                metered["known_output_tokens"] += r.get("generated_tokens") or 0
            spending[group] = dict(reservations=count, unknown_usage=unknown or 0, known_peak_USD=(known or 0)/1e9,
                                   unknown_reserved_USD=(reserved or 0)/1e9, known_response_models=dict(models), **metered)
        all_models = Counter(spending["combined_formal_research"]["known_response_models"])
        controls = spending["incremental_reset_controls"]["known_response_models"]
        spending["known_primary_response_models"] = dict(all_models - Counter(controls))
        spending["incremental_reset_controls"]["collection_timing"] = collection_timing([CONTROL])
        spending["combined_formal_research"]["collection_timing"] = collection_timing([OUT, CONTROL])
        return spending


def primary_policies(tasks):
    with gzip.open(OUT / "FORMAL_TASKS.jsonl.gz", "rt", encoding="utf-8") as stream:
        primary = {d["id"]: d for d in map(json.loads, stream) if d["split"] == "evaluation"}
    assert set(primary) == {t["id"] for t in tasks}
    primary_report = json.loads((OUT / "FORMAL_REPORT.json").read_text())
    policies = {"reference": [selected(primary[t["id"]]) for t in tasks]}
    for estimand in ("actionable_marginal", "actionable_conditional_ref_win"):
        procedure = primary_report["procedures"][estimand]
        for rule, fit in procedure["calibration"].items():
            rows = [selected(primary[t["id"]], rule, fit["threshold"]) for t in tasks]
            source = procedure["deployment"][rule + "_at_" + rule + "_cutoff"]
            assert all(sum(r[f] for r in rows) == source[f] for f in ("won", "expert_calls", "base_calls", "native_actions"))
            policies[estimand + "_" + rule] = rows
    return policies


def win_bounds(first, second):
    lower = upper = 0
    for a, b in zip(first, second, strict=True):
        lower += (b["won"] if b else 0) - (a["won"] if a else 1)
        upper += (b["won"] if b else 1) - (a["won"] if a else 0)
    return dict(count_bounds=[lower, upper], rate_bounds=[lower/len(first), upper/len(first)])


def partial_report(tasks, validated, policies):
    counts, differences = {}, {}
    for role in ROLES:
        rows = [r[role] for r in validated]
        missing = [t["id"] for t, row in zip(tasks, rows, strict=True) if row is None]
        wins = sum(row["won"] for row in rows if row is not None)
        bounds = [wins, wins + len(missing)]
        counts[role] = dict(observed_wins=wins, missing_ids=missing, completion_count_bounds=bounds,
                            completion_rate_bounds=[v/len(tasks) for v in bounds])
        differences[role + "_minus_primary_policy"] = {name: win_bounds(ref, rows) for name, ref in policies.items()}
    differences["expert_only_minus_receiver_only"] = win_bounds([r["base"] for r in validated], [r["expert"] for r in validated])
    report = dict(complete=False, assigned=len(tasks), arms=counts, paired_completion_bounds=differences)
    # Keep interruption snapshots when the same roster is subsequently resumed.
    from scripts.revision_20261130.interactive.v3_study import store_new
    import uuid
    store_new(CONTROL / ("PARTIAL_BOUNDS-" + uuid.uuid4().hex + ".json"), report)


def main(partial=False):
    tasks = json.loads((CONTROL / "ROSTER.json").read_text())["tasks"]
    wanted = {t["id"] for t in tasks}
    assert len(tasks) == len(wanted) == 800
    for role in ROLES:
        seen = {p.stem for p in (CONTROL / role).glob("*.json")}
        assert seen <= wanted and (partial or seen == wanted)
    with ProcessPoolExecutor(max_workers=6) as pool:
        validated = list(pool.map(replay_task, tasks, chunksize=2))
    policies = primary_policies(tasks)
    if partial:
        partial_report(tasks, validated, policies)
        return
    last_id = json.loads((CONTROL / "PRIMARY_LEDGER_BOUNDARY.json").read_text())["last_primary_id"]
    summaries, comparisons = {}, {}
    for role in ROLES:
        rows = [t[role] for t in validated]
        uses = [i for r in rows for i in r["physical_ids"]]
        summaries[role] = {key: sum(r[key] for r in rows)
                           for key in ("won", "expert_calls", "base_calls", "native_actions", "policy_failures")}
        summaries[role].update(n=len(tasks), fitting_calls=0, calibration_calls=0,
                               reused_primary_logical_calls=sum(i <= last_id for i in uses),
                               distinct_new_receipts_used=len({i for i in uses if i > last_id}))
        comparisons[role + "_minus_primary_policy"] = {name: paired(tasks, ref, rows) for name, ref in policies.items()}
    comparisons["expert_only_minus_receiver_only"] = paired(tasks, [r["base"] for r in validated], [r["expert"] for r in validated])
    with gzip.open(CONTROL / "RESET_TASKS.jsonl.gz", "wt", encoding="utf-8") as stream:
        for task, row in zip(tasks, validated, strict=True):
            compact = {a: {k: v for k, v in r.items() if k != "physical_ids"} for a, r in row.items()}
            stream.write(json.dumps(dict(id=task["id"], room=task["room"], **compact), separators=(",", ":")) + "\n")
    save(CONTROL / "RESET_REPORT.json", dict(complete=True, n_eval=len(tasks), arms=summaries, paired=comparisons,
                                              physical=physical_bill(last_id)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    main(parser.parse_args().partial)
