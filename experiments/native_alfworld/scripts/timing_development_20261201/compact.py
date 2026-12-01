"""Package replayable native actions and receipt unions without raw provider responses."""
from collections import Counter
from contextlib import closing
import gzip
import json
import os
from pathlib import Path
import sqlite3
import uuid

from scripts.timing_development_20261201.collect import (
    DESIGN, EPISODES, FORMAL, OUT, load_design, read, record_path, save,
)
from scripts.revision_20261130.interactive.collection_timing import collection_timing

ROLES = ("base", "expert")
ANCHORS = ((8, "reference"), (1, "permanent"), (1, "reentry"))


def role_ids(calls):
    return {role: {(c.get("physical_source", "formal"), c["physical_id"])
                   for c in calls if c["role"] == role} for role in ROLES}


def compact_branch(record, k, eligible):
    calls = record["calls"]
    release_score = None if k == 8 else (
        record["first_return_risk"] if k == 1 and eligible else record.get("release_risk"))
    probe = None
    if release_score:
        step = record["entry"] + k
        base = [c for c in calls if c["step"] == step and c["role"] == "base"]
        assert len(base) == 1
        probe = dict(score=release_score["score"], repeat=release_score["repeat"], step=step,
                     status="valid", proposal=record["trace"][step]["action"],
                     physical_source=base[0].get("physical_source", "formal"),
                     physical_id=base[0]["physical_id"])
    elif record.get("release_probe_failure"):
        probe = record["release_probe_failure"]
    last_roles = {c["step"]: c["role"] for c in calls}
    trace = record["trace"]
    executed = Counter(last_roles[step] for step in range(len(trace)))
    logical = Counter(c["role"] for c in calls)
    return dict(
        won=record["outcome"], entry=record["entry"], native_steps=len(trace),
        native_done=record["native_done"], execution_status=record["execution_status"], error=record["error"],
        fallback_reason=record.get("fallback_reason"), reentry=record["reentry"],
        release_probe=probe, calls={r: logical[r] for r in ROLES},
        native_actions_by_role={r: executed[r] for r in ROLES},
        call_receipts=[[c["step"], c["role"], c.get("physical_source", "formal"), c["physical_id"]]
                       for c in calls],
        actions=[s["action"] for s in trace],
    )


def row_report(task, parent, verified):
    eligible = parent["eligibility"] == "actionable_handback"
    records = {(k, arm): read(FORMAL / "population" / arm / (task["id"] + ".json"))
               for k, arm in ANCHORS}
    checks = {(c["k"], c["arm"]): c for c in verified["checks"]}
    if set(checks) != set(EPISODES) or len(verified["checks"]) != len(EPISODES):
        raise ValueError(f"Missing native verifier coverage for {task['id']}")
    for k, arm in EPISODES:
        row = records[k, arm] = read(record_path(task, k, arm))
        check = checks[k, arm]
        counts = Counter(f'{c["physical_source"]}_{c["role"]}' for c in row["calls"])
        if (row["task"]["id"] != task["id"] or row["outcome"] != check["won"] or
                len(row["trace"]) != check["steps"] or dict(counts) != check["logical_calls"]):
            raise ValueError(f"Native compact input disagrees with verification for {task['id']}")
    ref = records[8, "reference"]
    ref_ids = role_ids(ref["calls"])
    branches, unions = {}, {}
    for (k, arm), row in records.items():
        name = "REF" if k == 8 else f"{'P' if arm == 'permanent' else 'R'}{k}"
        branches[name] = compact_branch(row, k, eligible)
        ids = role_ids(row["calls"])
        unions[name] = {role: len(ref_ids[role] | ids[role]) for role in ROLES}
    return dict(task, original_eligibility=parent["eligibility"], branches=branches,
                ref_plus_alternative_unique_calls=unions)


def physical_accounts():
    report = {role: Counter() for role in ROLES}
    with closing(sqlite3.connect(f"file:{OUT / 'physical.sqlite'}?mode=ro", uri=True)) as db:
        for role, directory, raw in db.execute("SELECT role,directory,result FROM calls"):
            r = json.loads(raw) if raw else {}
            params = r.get("numeric_decode") or {}
            c = report[role]
            c["ledger_rows"] += 1
            c["input_limit_before_dispatch"] += int(r.get("status") == "input_limit")
            c["prompt_tokens_reported"] += r.get("prompt_tokens") or 0
            c["generated_tokens_reported"] += r.get("generated_tokens") or 0
            c["numeric_decoder_additional_forwards"] += params.get("additional_forwards", 0)
            if role == "expert":
                c["request_dispatch_artifacts"] += int(any(Path(directory).glob("*.request.json")))
    return report


def compact():
    verified = read(OUT / "VERIFIED.json")
    if verified["complete"] is not True or verified["tasks"] != 736 or verified["rows"] != 2208:
        raise ValueError("Portable evidence requires all 2,208 native checks")
    tasks = load_design()
    checks = {r["id"]: r for r in verified["results"]}
    if len(verified["results"]) != 736 or set(checks) != {t["id"] for t, _ in tasks}:
        raise ValueError("Verifier and frozen development roster disagree")
    directory = OUT / "portable"
    directory.mkdir(exist_ok=True)
    path = directory / "NATIVE_TIMING_TASKS.jsonl.gz"
    if not path.exists():
        temporary = path.with_suffix(".tmp-" + uuid.uuid4().hex)
        with temporary.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out:
            for task, old in tasks:
                row = row_report(task, old, checks[task["id"]])
                out.write((json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8"))
        os.link(temporary, path)
        temporary.unlink()
    save(directory / "INDEX.json", dict(
        tasks=len(tasks), new_native_rows=verified["rows"], historical_anchor_rows=len(tasks)*3,
        verified_native_actions=verified["native_steps"], known_api_peak_usd=verified["api_known_peak_usd"],
        unknown_api_reservations=verified["api_unknown_reservations"],
        known_and_reserved_api_usd=verified["api_total_known_plus_reserved_usd"],
        new_physical_accounts=physical_accounts(), acquisition_timing=collection_timing([OUT]),
        call_receipt_columns=["step", "role", "physical_source", "physical_id"],
        receipt_scope="Use matching source, role and physical ID for exact within-task call unions.",
        caveat=("Task records contain native actions and aggregate call references. Full simulator traces, "
                "exact requests, and model/provider responses remain in the research ledger. "
                "The historical k=1 P/R and REF paths are archived controls."),
    ))
    for name in ("CONFIG.json", "ROSTER.json", "DEVELOPMENT_BANDS.json"):
        save(directory / name, read(DESIGN / name))


if __name__ == "__main__":
    compact()
