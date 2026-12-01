"""Fresh TextWorld replay plus exact-input and timing checks for the 384 pilot rows."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import hashlib
import json
import sqlite3

from scripts.revision_20261130.interactive.plan_gate import plan_score
from scripts.revision_20261130.interactive.v4_qualify import messages
from scripts.timing_return_20261201.collect import (
    ARMS, BASE, BURST, DESIGN, FORMAL, GATE, HORIZON, OUT, POLICY_FAILURE_STATUSES, RECORDS,
    ROOT, TIMES, WINDOW,
    load_design, read, record_path, reference, save, source_call, valid_choice,
)


def replay(task, row, results):
    import scripts.natural_native_20261110.native
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

    env = textworld.start(str(BASE / "assets" / task["game_id"]),
                        request_infos=textworld.EnvInfos(won=True, admissible_commands=True),
                        wrappers=[AlfredDemangler(shuffle=False)])
    trace = row["trace"]
    try:
        st, reward, done = env.reset(), 0.0, False
        first = st.feedback
        for step, point in enumerate([row["initial_state"], *trace]):
            assert point["observation"] == st.feedback
            assert point["admissible_commands"] == sorted(st.admissible_commands)
            assert point["native_won"] == bool(st.won) and point["native_reward"] == float(reward)
            assert point["native_done"] == bool(done)
            calls = results.get(step, [])
            for _, wire, _ in calls:
                assert wire == messages(first, trace[:step], st.feedback, sorted(st.admissible_commands))
            if step < len(trace):
                assert not done and not st.won and calls
                last = calls[-1][2]
                action = trace[step]["action"]
                assert valid_choice(last) and action == sorted(st.admissible_commands)[last["choice"]]
                st, reward, done = env.step(action)
        assert row["outcome"] == row["native_won"] == row["last_native_won"] == bool(st.won)
        assert row["native_done"] == bool(done)
    finally:
        env.close()


def receipt_signal(row, step, result):
    current, trace = row["trace"][step - 1], row["trace"]
    action = current["admissible_commands"][result["choice"]]
    repeat = any(
        h["action"] == action and s["observation"] == current["observation"]
        for s, h in zip([row["initial_state"], *trace[:step - 1]], trace[:step], strict=True)
    )
    score = plan_score(result)
    return repeat, score


def check_policy(row, ref, eligible, results):
    trace, calls = row["trace"], row["calls"]
    k, arm, entry = row["k"], row["arm"], row["entry"]
    assert row["execution_status"] in ("completed", "policy_failure")
    assert len(trace) <= HORIZON and entry == ref["entry"]
    assert [c["step"] for c in calls] == sorted(c["step"] for c in calls)
    assert row["truncated"] == (len(trace) == HORIZON and not row["outcome"])
    if row["execution_status"] == "policy_failure":
        last_role, _, last_result = results[len(trace)][-1]
        status = last_result["status"]
        if status == "ok" and not valid_choice(last_result):
            status = "invalid_json_choice"
        assert not valid_choice(last_result) and status in POLICY_FAILURE_STATUSES
        assert row["error"] == last_role + "_" + status and not row["outcome"]
    else:
        assert not row["error"] and (row["outcome"] or row["native_done"] or row["truncated"])
    ref_calls = [source_call(c) for c in ref["calls"]]
    cut = None if entry is None else entry + k
    reachable = (eligible and cut < HORIZON and cut <= len(ref["trace"]) and
                 not ref["trace"][cut - 1]["native_won"] and not ref["trace"][cut - 1]["native_done"])
    assert row["checkpoint_replayed"] == reachable
    assert row["first_return_risk"] == ref["first_return_risk"]
    if row["fallback_reason"]:
        assert row["release_step"] is None and row["reentry"] is None
        assert trace == ref["trace"] and row["error"] == ref["error"]
        diagnostic = row["release_probe_failure"]
        if diagnostic:
            assert reachable and row["fallback_reason"] == "scheduled_probe_unavailable"
            prefix_len = sum(c["step"] < cut for c in ref_calls)
            assert calls[prefix_len] == {k: v for k, v in diagnostic.items() if k != "status"}
            assert calls[:prefix_len] + calls[prefix_len + 1:] == ref_calls
            req = results[cut][0][2]
            assert not valid_choice(req) or plan_score(req) is None
        else:
            assert not reachable and calls == ref_calls
        return

    assert reachable and not row["release_probe_failure"]
    assert row["release_step"] == cut and len(trace) > cut
    assert trace[:cut] == ref["trace"][:cut]
    assert [c for c in calls if c["step"] < cut] == [c for c in ref_calls if c["step"] < cut]
    assert [r[0] for r in results[cut]] == ["base"]
    repeated, score = receipt_signal(row, cut, results[cut][0][2])
    assert score is not None
    assert row["release_risk"] == dict(score=score, metric="first32_prechoice_nats", repeat=repeated)
    trigger = None
    for t in range(cut + 1, len(trace) + 1):
        receipts = results.get(t, [])
        if not receipts:
            assert t == len(trace)
            continue
        roles = [r[0] for r in receipts]
        in_burst = trigger is not None and t < min(trigger + BURST, entry + WINDOW)
        if in_burst:
            assert roles == ["expert"]
            continue
        assert roles[0] == "base"
        result = receipts[0][2]
        if arm == "reentry" and trigger is None and t < entry + WINDOW and valid_choice(result):
            repeated, score = receipt_signal(row, t, result)
            if repeated or (score is not None and score >= GATE):
                assert roles == ["base", "expert"]
                trigger = t
                continue
        assert roles == ["base"]
    assert trigger == row["reentry"]


def check_task(args):
    task, parent = args
    path, ref, eligible = reference(task, parent)
    rows = {}
    checks = []
    with closing(sqlite3.connect(f"file:{FORMAL / 'physical.sqlite'}?mode=ro", uri=True)) as old, closing(
            sqlite3.connect(f"file:{OUT / 'physical.sqlite'}?mode=ro", uri=True)) as pilot:
        dbs = {"formal": old, "pilot": pilot}
        cache = {}
        for k in TIMES:
            for arm in ARMS:
                record = record_path(task, k, arm)
                row = rows[k, arm] = read(record)
                assert row["task"] == task and row["k"] == k and row["arm"] == arm
                assert row["reference_record"] == str(path.relative_to(ROOT))
                results = {}
                for call in row["calls"]:
                    i = call["step"]
                    assert 0 <= i <= len(row["trace"])
                    source, ident = call["physical_source"], call["physical_id"]
                    if (source, ident) not in cache:
                        role, wire, raw = dbs[source].execute(
                            "SELECT role,messages,result FROM calls WHERE id=?", (ident,)
                        ).fetchone()
                        cache[source, ident] = (role, json.loads(wire), json.loads(raw))
                    receipt = cache[source, ident]
                    assert receipt[0] == call["role"]
                    results.setdefault(i, []).append(receipt)
                check_policy(row, ref, eligible, results)
                replay(task, row, results)
                checks.append(dict(k=k, arm=arm, won=row["outcome"], release_step=row["release_step"],
                                   reentry=row["reentry"], steps=len(row["trace"]),
                                   fallback_reason=row["fallback_reason"],
                                   logical_calls=dict(Counter(f'{c["physical_source"]}_{c["role"]}'
                                                              for c in row["calls"]))))
            p, r = (rows[k, a] for a in ARMS)
            split = r["reentry"]
            assert p["release_step"] == r["release_step"]
            assert p["trace"][:split] == r["trace"][:split]
    return dict(id=task["id"], checks=checks)


def verify():
    tasks = load_design()
    wanted = {t["id"] for t, _ in tasks}
    for k in TIMES:
        for arm in ARMS:
            assert {p.stem for p in (RECORDS / f"k{k}" / arm).glob("*.json")} == wanted
    frozen = read(OUT / "INPUTS.json")["design_sha256"]
    assert frozen == {name: hashlib.sha256((DESIGN / name).read_bytes()).hexdigest() for name in frozen}
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(check_task, tasks, chunksize=1))
    with closing(sqlite3.connect(f"file:{OUT / 'physical.sqlite'}?mode=ro", uri=True)) as db:
        count_by_role = dict(db.execute("SELECT role,count(*) FROM calls GROUP BY role"))
        reserved = db.execute("SELECT charged FROM provider_balance WHERE singleton=1").fetchone()[0]
        known, unknown = db.execute(
            "SELECT coalesce(sum(known),0),sum(known IS NULL) FROM provider_charges"
        ).fetchone()
    summary = dict(complete=True, tasks=len(results), rows=len(results)*4,
                   native_steps=sum(c["steps"] for x in results for c in x["checks"]),
                   ledger_rows_by_role=count_by_role, api_peak_usd=reserved / 1e9,
                   api_known_usd=known / 1e9, api_unknown_reservations=unknown)
    save(OUT / "VERIFIED.json", dict(summary, results=results))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    verify()
