"""Verify fixed timing from indexed receipts and a separate TextWorld replay."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
import json

from scripts.timing_development_20261201.collect import record_path as development_record
from scripts.timing_return_20261201.verify import check_policy, receipt_signal, replay
from scripts.timing_return_20261201.collect import POLICY_FAILURE_STATUSES, source_call, valid_choice
from scripts.rescue_timing_20261201.collect import (
    ARCHIVES, ARMS, BURST, DELAYS, FORMAL, HORIZON, OUT, ROOT, WINDOW,
    load_design, open_db, physical_accounts, read, record_path, save,
)


def check_schedule(row, ref, p2, eligible, receipts):
    trace, calls = row["trace"], row["calls"]
    assert row["k"] == p2["k"] == 2 and row["entry"] == ref["entry"] == p2["entry"]
    assert row["first_return_risk"] == ref["first_return_risk"]
    assert row["original_eligible"] == eligible and row["rescue_allowance"] == BURST
    assert row["execution_status"] in ("completed", "policy_failure")
    assert len(trace) <= HORIZON and row["truncated"] == (len(trace) == HORIZON and not row["outcome"])
    assert [c["step"] for c in calls] == sorted(c["step"] for c in calls)
    assert row["reentry"] is None and row["release_step"] == p2["release_step"]
    assert row["checkpoint_replayed"] == p2["checkpoint_replayed"]
    assert row["fallback_reason"] == p2["fallback_reason"]
    if row["fallback_reason"]:
        assert row["rescue_checkpoint"] is None and row["rescue_start"] is None
        check_policy(dict(row, arm="permanent"), ref, eligible, receipts)
        return

    assert eligible and row["checkpoint_replayed"] and not row["release_probe_failure"]
    cut = row["entry"] + 2
    assert row["release_step"] == cut and len(trace) >= cut + 1
    assert trace[:cut] == ref["trace"][:cut]
    assert [c for c in calls if c["step"] < cut] == [source_call(c) for c in ref["calls"] if c["step"] < cut]
    assert [r[0] for r in receipts[cut]] == ["base"]
    repeated, score = receipt_signal(row, cut, receipts[cut][0][2])
    assert score is not None and row["release_risk"] == dict(score=score, metric="first32_prechoice_nats", repeat=repeated)

    checkpoint = cut + 1
    start = checkpoint + DELAYS[row["arm"]]
    assert start + BURST <= row["entry"] + WINDOW
    assert trace[:start] == p2["trace"][:start]
    assert [c for c in calls if cut <= c["step"] < start] == [c for c in p2["calls"] if cut <= c["step"] < start]
    active_end = len(trace) + (row["execution_status"] == "policy_failure")
    assert row["rescue_checkpoint"] == (checkpoint if checkpoint < active_end else None)
    assert row["rescue_start"] == (start if start < active_end else None)
    for step in range(cut, active_end):
        expected = "expert" if start <= step < start + BURST else "base"
        assert [r[0] for r in receipts[step]] == [expected]
    assert max(receipts) < active_end
    if row["execution_status"] == "policy_failure":
        role, _, result = receipts[len(trace)][0]
        status = result["status"] if result["status"] != "ok" else "invalid_json_choice"
        assert status in POLICY_FAILURE_STATUSES and not valid_choice(result)
        assert row["error"] == role + "_" + status and not row["outcome"]
    else:
        assert not row["error"] and (row["outcome"] or row["native_done"] or row["truncated"])


def read_receipts(row, databases, shared):
    receipts = {}
    for call in row["calls"]:
        source, ident, step = call["physical_source"], call["physical_id"], call["step"]
        assert 0 <= step <= len(row["trace"])
        key = source, ident
        if key not in shared:
            role, wire, result = databases[source].execute(
                "SELECT role,messages,result FROM calls WHERE id=?", (ident,)).fetchone()
            shared[key] = role, json.loads(wire), json.loads(result)
        assert call["role"] == shared[key][0]
        receipts.setdefault(step, []).append(shared[key])
    return receipts


def check_task(job):
    task, parent = job
    reference_file = FORMAL / "population" / "reference" / (task["id"] + ".json")
    ref = read(reference_file)
    p2 = read(development_record(task, 2, "permanent"))
    eligible = parent["eligibility"] == "actionable_handback"
    assert ref["outcome"] == parent["arms"]["reference"]["won"] and p2["task"] == task
    rows, shared = {}, {}
    with ExitStack() as stack:
        dbs = {key: stack.enter_context(closing(open_db(path)))
               for key, path in {**ARCHIVES, "rescue": OUT}.items()}
        for arm in ARMS:
            row = read(record_path(task, arm))
            assert row["task"] == task and row["arm"] == arm
            assert row["reference_record"] == str(reference_file.relative_to(ROOT))
            receipts = read_receipts(row, dbs, shared)
            check_schedule(row, ref, p2, eligible, receipts)
            replay(task, row, receipts)
            roles = Counter(c["role"] for c in row["calls"])
            realized_roles = Counter(receipts[step][-1][0] for step in range(len(row["trace"])))
            rows[arm] = dict(won=row["outcome"], steps=len(row["trace"]), status=row["execution_status"],
                             release=row["release_step"], checkpoint=row["rescue_checkpoint"],
                             start=row["rescue_start"], fallback=row["fallback_reason"], error=row["error"],
                             calls_by_role=roles, actions_by_role=realized_roles)
    return dict(id=task["id"], room=task["room"], originally_eligible=eligible, ref_won=ref["outcome"], arms=rows)


def verify():
    tasks = load_design()
    expected = {task["id"] for task, _ in tasks}
    for arm in ARMS:
        assert {p.stem for p in (OUT / "records" / arm).glob("*.json")} == expected
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(check_task, tasks, chunksize=2))
    summary = dict(complete=True, tasks=len(rows), rooms=len({r["room"] for r in rows}),
                   scheduled_paths=len(rows) * len(ARMS),
                   native_steps=sum(arm["steps"] for row in rows for arm in row["arms"].values()),
                   physical_accounts=physical_accounts(OUT))
    save(OUT / "VERIFIED.json", dict(summary, rows=rows))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    verify()
