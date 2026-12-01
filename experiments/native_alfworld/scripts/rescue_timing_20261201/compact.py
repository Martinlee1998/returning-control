"""Export step-indexed branch and receipt provenance after all native checks."""
from contextlib import ExitStack, closing
import gzip
import json
import os
import uuid

from scripts.revision_20261130.interactive.collection_timing import collection_timing
from scripts.revision_20261130.interactive.plan_gate import plan_score
from scripts.timing_development_20261201.collect import record_path as development_record
from scripts.timing_development_20261201.compact import compact_branch, role_ids
from scripts.timing_return_20261201.collect import valid_choice
from scripts.rescue_timing_20261201.collect import (
    ARCHIVES, ARMS, DESIGN, FORMAL, OUT, load_design, open_db, read, record_path, save,
)
from scripts.rescue_timing_20261201.verify import read_receipts


def public_receivers(row, databases, shared):
    result = []
    for step, receipts in read_receipts(row, databases, shared).items():
        for role, _, receipt in receipts:
            if role != "base":
                continue
            item = dict(step=step, status=receipt["status"], valid_choice=valid_choice(receipt))
            if item["valid_choice"]:
                st = row["trace"][step - 1] if step else row["initial_state"]
                action = st["admissible_commands"][receipt["choice"]]
                item.update(proposal=action, score=plan_score(receipt), repeat=any(
                    before["observation"] == st["observation"] and transition["action"] == action
                    for before, transition in zip([row["initial_state"], *row["trace"]], row["trace"][:step])))
            result.append(item)
    return result


def compact():
    verified = read(OUT / "VERIFIED.json")
    tasks = load_design()
    expected = {task["id"] for task, _ in tasks}
    checks = {row["id"]: row for row in verified["rows"]}
    assert verified["complete"] and verified["scheduled_paths"] == len(tasks) * len(ARMS)
    assert set(checks) == expected and len(verified["rows"]) == len(tasks)
    roster = {t["id"]: t for t in read(DESIGN / "ROSTER.json")["tasks"]}
    directory = OUT / "portable"
    directory.mkdir(exist_ok=True)
    filename = directory / "NATIVE_RESCUE_TASKS.jsonl.gz"
    if not filename.exists():
        temporary = filename.with_suffix(".tmp-" + uuid.uuid4().hex)
        with ExitStack() as stack:
            repositories = {**ARCHIVES, "rescue": OUT}
            databases = {k: stack.enter_context(closing(open_db(v))) for k, v in repositories.items()}
            raw = stack.enter_context(temporary.open("xb"))
            encoded = stack.enter_context(gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0))
            for task, parent in tasks:
                ident = task["id"]
                arms = {}
                for label, key in (("REF", "reference"), ("P1", "permanent"), ("R1", "reentry")):
                    arms[label] = read(FORMAL / "population" / key / (ident + ".json"))
                for label, k, key in (("P2", 2, "permanent"), ("R2", 2, "reentry"), ("P4", 4, "permanent")):
                    arms[label] = read(development_record(task, k, key))
                for label in ARMS:
                    arms[label] = read(record_path(task, label))
                    assert arms[label]["outcome"] == checks[ident]["arms"][label]["won"]
                branches, unions, shared = {}, {}, {}
                ref_ids = role_ids(arms["REF"]["calls"])
                eligible = checks[ident]["originally_eligible"]
                for label, row in arms.items():
                    k = 8 if label == "REF" else row.get("k", 1)
                    branch = compact_branch(row, k, eligible)
                    if label in ARMS:
                        branch.update({key: row[key] for key in ("rescue_checkpoint", "rescue_start", "rescue_allowance")})
                    if label in (*ARMS, "P2", "R2"):
                        branch["public_receivers"] = public_receivers(row, databases, shared)
                    ids = role_ids(row["calls"])
                    unions[label] = {role: len(ids[role] | ref_ids[role]) for role in ref_ids}
                    branches[label] = branch
                out = dict(roster[ident], original_eligibility=parent["eligibility"], branches=branches,
                           ref_plus_alternative_unique_calls=unions)
                encoded.write((json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        os.link(temporary, filename)
        temporary.unlink()
    save(directory / "INDEX.json", dict(
        tasks=len(tasks), scheduled_paths=verified["scheduled_paths"], rooms=verified["rooms"],
        native_steps=verified["native_steps"], physical_accounts=verified["physical_accounts"],
        acquisition_timing=collection_timing([OUT]),
        receipt_columns=["step", "role", "source", "physical_id"],
        archived_controls=["REF", "P1", "R1", "P2", "R2", "P4"], new_native_arms=list(ARMS),
        note="Deduplicate actual receipts within a task and role by source and physical id.",
    ))


if __name__ == "__main__":
    compact()
