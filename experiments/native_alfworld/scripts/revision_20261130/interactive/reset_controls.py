"""Two prespecified single-model arms on the original evaluation identities only."""
import argparse
import fcntl
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import sqlite3
import sys
import tarfile
import time
import uuid

from scripts.revision_20261130.interactive.formal_manifest import OUT, save
from scripts.revision_20261130.interactive.v4_branches import (
    BASE, ROOT, PREFIX, Calls, PlanEpisode, Worker, run_chunk, store_new,
)

CONTROL = OUT / "reset_controls"
ROLES = ("base", "expert")


def freeze_protocol():
    CONTROL.mkdir(exist_ok=True)
    source = Path(__file__).with_name("RESET_CONTROLS_PROTOCOL.md")
    frozen = CONTROL / source.name
    if frozen.exists():
        assert source.read_bytes() == frozen.read_bytes()
        return
    if (OUT / "SPLIT.json").exists() or (OUT / "population").exists():
        raise RuntimeError("The addendum must be archived before evaluation assignment and acquisition.")
    with frozen.open("xb") as stream:
        stream.write(source.read_bytes())


def freeze_roster():
    assert (CONTROL / "RESET_CONTROLS_PROTOCOL.md").is_file()
    ids = json.loads((OUT / "SPLIT.json").read_text())["evaluation_ids"]
    wanted = set(ids)
    assert len(ids) == len(wanted) == 800
    acquisition = json.loads((OUT / "ACQUISITION.json").read_text())["tasks"]
    tasks = [task for task in acquisition if task["id"] in wanted]
    assert len(tasks) == len(ids) and {t["id"] for t in tasks} == wanted
    target = CONTROL / "ROSTER.json"
    if not target.exists() and (OUT / "population").exists():
        raise RuntimeError("The control roster must be frozen before primary population acquisition.")
    save(target, dict(tasks=tasks, roles=list(ROLES), horizon=40, formal_api_cap_USD=85))
    snapshot = CONTROL / "FROZEN_CONTROL_SOURCE.tar.gz"
    if not snapshot.exists():
        with tarfile.open(snapshot, "x:gz") as package:
            for name in ("reset_controls.py", "reset_controls_report.py", "formal_with_reset_controls.sh"):
                package.add(Path(__file__).with_name(name), arcname=name)


def collect():
    # A single writer shares the original physical cache and its atomically reserved budget.
    for required in (OUT / "FORMAL_REPORT.json", OUT / "FORMAL_TASKS.jsonl.gz", OUT / "population/VERIFIED.json"):
        if not required.is_file():
            raise RuntimeError(f"Primary acquisition and analysis must finish first: {required.name}")
    tasks = json.loads((CONTROL / "ROSTER.json").read_text())["tasks"]
    cfg = json.loads((OUT / "CONFIG.json").read_text())
    geometry = json.loads((OUT / "GEOMETRY.json").read_text())["cohort_tasks"]
    if all((CONTROL / role / (t["id"] + ".json")).exists() for t in tasks for role in ROLES):
        return
    launch = CONTROL / ("launch-" + uuid.uuid4().hex)
    launch.mkdir()
    with (BASE / "gpu.lock").open("a") as lock, ExitStack() as stack:
        fcntl.flock(lock, fcntl.LOCK_EX)
        start = CONTROL / "PRIMARY_LEDGER_BOUNDARY.json"
        if not start.exists():
            with sqlite3.connect(f"file:{OUT / 'physical.sqlite'}?mode=ro", uri=True) as db:
                last_id = db.execute("SELECT max(id) FROM calls").fetchone()[0]
            save(start, dict(last_primary_id=last_id))
        calls = Calls(launch, OUT, "vllm_worker", expert_cap=256, max_paid_calls=None,
                      gpu_python=ROOT / ".venv-interactive-vllm/bin/python", continuous=True,
                      retry_infrastructure=True, budget_cap=cfg["formal_api_cap_USD"])
        stack.callback(calls.db.close)
        stack.callback(calls.gpu.close)
        calls.pool = stack.enter_context(ThreadPoolExecutor(max_workers=12))
        calls.native_pool = stack.enter_context(ThreadPoolExecutor(max_workers=12))
        slots = []
        for _ in range(geometry * len(ROLES)):
            worker = Worker([sys.executable, "-u", "-m", PREFIX + "v3_native"], launch / "native.stderr")
            slots.append(worker)
            stack.callback(worker.close)
        for offset in range(0, len(tasks), geometry):
            jobs = [(task, role) for task in tasks[offset:offset+geometry] for role in ROLES
                    if not (CONTROL / role / (task["id"] + ".json")).exists()]
            if not jobs:
                continue
            # Pure role names bypass all entry and re-entry decisions in PlanEpisode.
            episodes = [PlanEpisode(task, role, launch, slot, gate=None)
                        for (task, role), slot in zip(jobs, slots)]
            run_chunk(episodes, calls)
            pending = []
            for episode in episodes:
                row = episode.pack()
                target = CONTROL
                if row["execution_status"] == "pending_infrastructure":
                    target = launch / "pending"
                    pending.append((episode.task["id"], episode.arm, episode.error))
                store_new(target / episode.arm / (episode.task["id"] + ".json"), row)
            print(time.strftime("%FT%T"), "reset controls", offset, len(jobs), "pending", pending, flush=True)
            if pending:
                raise RuntimeError("Recover incomplete control paths on their assigned identities.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze-protocol", "freeze-roster", "collect"])
    stage = parser.parse_args().stage
    {"freeze-protocol": freeze_protocol, "freeze-roster": freeze_roster, "collect": collect}[stage]()
