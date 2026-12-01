"""Reconcile closed Stage 3 requests, verified paths, and physical charges by phase."""
from collections import Counter
from contextlib import closing
import gzip
import json
import os
import uuid

from scripts.rescue_timing_20261201.collect import open_db, read, save
from scripts.rescue_timing_20261201.stage3_native import OUT, STAGE3


def account():
    assert (STAGE3 / "CONTROLLER_DONE.json").is_file()
    settled = read(OUT / "ACCOUNTS.json")
    files = {folder: {(p.parent.name, p.stem): p for p in (OUT / folder).glob("*/*.json")}
             for folder in ("requests", "records", "verified", "pending")}
    assert not files["pending"]
    assert files["requests"].keys() == files["records"].keys() == files["verified"].keys()
    requests = {key: read(path) for key, path in files["requests"].items()}
    proofs = {}
    phases = {phase: dict(requests=0, native_actions=0, logical_calls=Counter(),
                          physical_rows=Counter(), provider_charges=Counter())
              for phase in ("calibration", "assessment")}
    for (arm, ident), request in requests.items():
        proof = read(files["verified"][arm, ident])
        assert proof["verified_native"] and proof["arm"] == arm and proof["id"] == ident
        proofs[arm, ident] = proof
        stage = phases[request["stage"]]
        stage["requests"] += 1
        stage["native_actions"] += proof["native_steps"]
        stage["logical_calls"].update(proof["calls"])
    with closing(open_db(OUT)) as db:
        for role, tag, reserved, known in db.execute("""SELECT c.role,c.tag,p.reserved,p.known
            FROM calls c LEFT JOIN provider_charges p ON p.physical_id=c.id"""):
            ident, position = tag.split("_rescue_", 1)
            arm, _ = position.rsplit("_", 1)
            owner = phases[requests[arm, ident]["stage"]]
            owner["physical_rows"][role] += 1
            if role == "expert":
                assert reserved is not None
                cost = owner["provider_charges"]
                if known is None:
                    cost["unknown_requests"] += 1
                    cost["unknown_reserved_nanodollars"] += reserved
                else:
                    cost["known_peak_nanodollars"] += known
    for field in ("unknown_reserved_nanodollars", "known_peak_nanodollars"):
        assert sum(p["provider_charges"][field] for p in phases.values()) == settled[field]
    assert sum(p["provider_charges"]["unknown_requests"] for p in phases.values()) == settled["unknown_reservations"]
    for role, receipt in settled["roles"].items():
        assert sum(p["physical_rows"][role] for p in phases.values()) == receipt["ledger_rows"]
    native_actions = sum(phase["native_actions"] for phase in phases.values())
    report = dict(phases=phases, complete_verified_paths=len(requests), native_actions=native_actions, collection=settled,
                  allocation="Physical rows and their charges are assigned to the phase of the first request that dispatched them.")
    save(OUT / "ACCOUNT_BY_PHASE.json", report)
    portable = OUT / "portable"
    portable.mkdir(exist_ok=True)
    archive = portable / "NATIVE_CONTROLLER_TASK_ARMS.jsonl.gz"
    if not archive.exists():
        temporary = archive.with_suffix(".tmp-" + uuid.uuid4().hex)
        with temporary.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out:
            for key in sorted(requests):
                row = dict(request=requests[key], verified_branch=proofs[key])
                out.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        os.link(temporary, archive)
        temporary.unlink()
    save(portable / "INDEX.json", dict(report, evidence=archive.name,
         receipt_columns=["step", "role", "physical_source", "physical_id"],
         scope="Newly acquired Stage 3 paths only. Historical Stage 2, P2, R2 and REF evidence is referenced by source."))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    account()
