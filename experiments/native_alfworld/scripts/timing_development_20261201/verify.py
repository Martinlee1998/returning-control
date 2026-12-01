"""Independently replay all development suffixes and their indexed public receipts."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, ExitStack
import hashlib
import json
import sqlite3

from scripts.timing_return_20261201.verify import check_policy, replay
from scripts.timing_development_20261201.collect import (
    DESIGN, EPISODES, FORMAL, OUT, PILOT, RECORDS, ROOT,
    load_design, read, record_path, save,
)


def check_task(job):
    task, parent = job
    path = FORMAL / "population" / "reference" / (task["id"] + ".json")
    ref = read(path)
    eligible = parent["eligibility"] == "actionable_handback"
    assert ref["outcome"] == parent["arms"]["reference"]["won"] and ref["task"]["id"] == task["id"]
    cache, records, checks = {}, {}, []
    with ExitStack() as stack:
        db = {
            source: stack.enter_context(closing(sqlite3.connect(
                f"file:{folder / 'physical.sqlite'}?mode=ro", uri=True)))
            for source, folder in (("formal", FORMAL), ("pilot", PILOT), ("development", OUT))
        }
        for k, arm in EPISODES:
            row = records[k, arm] = read(record_path(task, k, arm))
            assert row["task"] == task and row["k"] == k and row["arm"] == arm
            assert row["reference_record"] == str(path.relative_to(ROOT))
            payloads = {}
            for call in row["calls"]:
                step = call["step"]
                assert 0 <= step <= len(row["trace"])
                source, ident = call["physical_source"], call["physical_id"]
                if (source, ident) not in cache:
                    role, messages, result = db[source].execute(
                        "SELECT role,messages,result FROM calls WHERE id=?", (ident,)
                    ).fetchone()
                    cache[source, ident] = (role, json.loads(messages), json.loads(result))
                receipt = cache[source, ident]
                assert receipt[0] == call["role"]
                payloads.setdefault(step, []).append(receipt)
            check_policy(row, ref, eligible, payloads)
            replay(task, row, payloads)
            checks.append(dict(
                k=k, arm=arm, won=row["outcome"], steps=len(row["trace"]), status=row["execution_status"],
                error=row["error"], fallback_reason=row["fallback_reason"], release_step=row["release_step"],
                reentry=row["reentry"], logical_calls=dict(Counter(
                    f'{c["physical_source"]}_{c["role"]}' for c in row["calls"])),
            ))
        p, r = records[2, "permanent"], records[2, "reentry"]
        cut = r["reentry"]
        assert r["release_step"] == p["release_step"] and r["trace"][:cut] == p["trace"][:cut]
        if cut is None:
            assert (p["calls"], p["outcome"]) == (r["calls"], r["outcome"])
        else:
            def common_calls(episode):
                return [c for c in episode["calls"] if c["step"] < cut or
                        c["step"] == cut and c["role"] == "base"]
            assert common_calls(p) == common_calls(r)
    return dict(id=task["id"], checks=checks)


def verify():
    tasks = load_design()
    wanted = {task["id"] for task, _ in tasks}
    for k, arm in EPISODES:
        assert {p.stem for p in (RECORDS / f"k{k}" / arm).glob("*.json")} == wanted
    assert not (RECORDS / "k4" / "reentry").exists()
    design = read(OUT / "INPUTS.json")["design_sha256"]
    assert design == {name: hashlib.sha256((DESIGN / name).read_bytes()).hexdigest() for name in design}
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(check_task, tasks, chunksize=2))
    with closing(sqlite3.connect(f"file:{OUT / 'physical.sqlite'}?mode=ro", uri=True)) as db:
        counts = dict(db.execute("SELECT role,count(*) FROM calls GROUP BY role"))
        balance = db.execute("SELECT charged FROM provider_balance WHERE singleton=1").fetchone()[0]
        known, unknown = db.execute(
            "SELECT coalesce(sum(known),0),coalesce(sum(known IS NULL),0) FROM provider_charges"
        ).fetchone()
    summary = dict(complete=True, tasks=len(rows), rooms=65, rows=len(rows)*len(EPISODES),
                   native_steps=sum(c["steps"] for r in rows for c in r["checks"]),
                   ledger_rows_by_role=counts, api_known_peak_usd=known / 1e9,
                   api_unknown_reservations=unknown, api_total_known_plus_reserved_usd=balance / 1e9)
    save(OUT / "VERIFIED.json", dict(summary, results=rows))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    verify()
