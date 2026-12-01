"""Independent-room native development collection with its own physical ledger."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import gzip
import hashlib
import json
import sqlite3
import subprocess
import sys
import tarfile
import time
import uuid

from scripts.revision_20261130.interactive.v3_study import POLICY_FAILURE_STATUSES, run_chunk
from scripts.timing_return_20261201.collect import (
    BASE, FORMAL, GATE, HORIZON, OUT as PILOT, ROOT, WINDOW, BURST, Calls, TimedEpisode,
    read, save, store_new, worker,
)

DESIGN = ROOT / "results/timing_development_20261201"
OUT = DESIGN / "newledger"
RECORDS = OUT / "records"
EPISODES = ((2, "permanent"), (2, "reentry"), (4, "permanent"))
CAP = 10
PROVIDER_WALL_TIMEOUT = 180


def load_design():
    cfg = read(DESIGN / "CONFIG.json")
    roster = read(DESIGN / "ROSTER.json")["tasks"]
    assert len(roster) == len({t["id"] for t in roster}) == 736
    assert len({t["room"] for t in roster}) == 65
    assert cfg["tasks"] == 736 and cfg["room_count"] == 65
    assert cfg["horizon"] == HORIZON and cfg["expert_window_actions_including_entry"] == WINDOW
    assert cfg["max_bursts"] == 1 and cfg["max_burst_actions"] == BURST
    assert cfg["concrete_arms"] == {"2": ["permanent", "reentry"], "4": ["permanent"]}
    assert cfg["expected_terminal_or_policy_failure_records"] == len(roster) * len(EPISODES)
    assert cfg["new_provider_peak_or_reserved_cap_usd"] == CAP
    assert cfg["fresh_confirmatory_pool_used"] is False and cfg["new_native_outputs_seen_at_freeze"] is False
    assert ROOT / cfg["parent_source"] == FORMAL and ROOT / cfg["original_pilot_records"] == PILOT
    assert OUT == ROOT / cfg["newledger"]
    pilot_rooms = {r["room"] for r in read(ROOT / cfg["pilot_design"] / "ROSTER.json")["tasks"]}
    assert not ({t["room"] for t in roster} & pilot_rooms)
    assert read(FORMAL / "GATE.json")["gate"] == GATE
    with gzip.open(FORMAL / "FORMAL_TASKS.jsonl.gz", "rt") as f:
        all_rows = list(map(json.loads, f))
    fitting_rooms = {row["room"] for row in all_rows if row["split"] == "fit"}
    population = {r["id"]: r for r in all_rows if r["room"] not in fitting_rooms}
    assert set(population) == {t["id"] for t in roster}
    return [(task, population[task["id"]]) for task in roster]


class DevelopmentEpisode(TimedEpisode):
    def __init__(self, task, parent, k, arm, launch, slot):
        # The inherited checkpoint check uses this field solely for historical eligibility.
        stratum = None if parent["eligibility"] == "actionable_handback" else "ineligible_at_1"
        super().__init__(dict(task, stratum=stratum), parent, k, arm, launch, slot)
        self.task = task


class DevelopmentCalls(Calls):
    def expert(self, item):
        ident, req, path = item
        # HTTP timeouts are inactivity bounds. A separate wall deadline also covers
        # a provider that keeps the connection open without sending a result.
        args = [sys.executable, "-u", "-B", "-m", "scripts.timing_development_20261201.expert_worker",
                str(path), str(ident), str(self.expert_cap)]
        try:
            process = subprocess.run(args, input=json.dumps(req), text=True, capture_output=True,
                                     timeout=PROVIDER_WALL_TIMEOUT, cwd=ROOT)
        except subprocess.TimeoutExpired:
            return ident, dict(status="provider_wall_timeout", usage=None)
        if process.returncode:
            return ident, dict(status="provider_worker_exit", usage=None, returncode=process.returncode)
        return ident, json.loads(process.stdout)

    def reconcile(self, directory, previous, n):
        try:
            return super().reconcile(directory, previous, n)
        except json.JSONDecodeError:
            # An abrupt stop can interrupt writing the final receipt. Its reservation
            # stays charged until valid usage is recovered.
            return previous or dict(status="incomplete_provider_receipt", usage=None)

    def resolve(self, jobs):
        answers = {}
        misses = []
        for i, (role, req) in enumerate(jobs):
            wire = json.dumps(req["messages"], ensure_ascii=False, separators=(",", ":"))
            key = role + hashlib.sha256(wire.encode()).hexdigest()
            for source, db in self.cache_sources.items():
                hit = db.execute("SELECT id, role, messages, result FROM calls WHERE key=?", (key,)).fetchone()
                if hit and hit[3]:
                    ident, old_role, old_wire, raw = hit
                    assert role == old_role and wire == old_wire
                    result = json.loads(raw)
                    if result["status"] in POLICY_FAILURE_STATUSES | {"ok"}:
                        answers[i] = ((source, ident), result)
                        break
            if i not in answers:
                misses.append((i, role, req))
        if misses:
            resolved = super().resolve([(role, req) for _, role, req in misses])
            for (i, _, _), (ident, result) in zip(misses, resolved, strict=True):
                answers[i] = (("development", ident), result)
        return [answers[i] for i in range(len(jobs))]


def record_path(task, k, arm):
    return RECORDS / f"k{k}" / arm / (task["id"] + ".json")


def snapshot():
    designs = tuple(DESIGN / name for name in (
        "CONFIG.json", "ROSTER.json", "PROTOCOL.md", "DEVELOPMENT_BANDS.json"))
    save(OUT / "INPUTS.json", dict(
        design_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in designs},
        api_cap_usd=CAP, native_horizon=HORIZON, expert_window=WINDOW, gate=GATE, burst_max=BURST,
        record_arms=[list(c) for c in EPISODES], historical_expert_cap=256,
        receiver_backend="vllm_worker with inherited max_num_seqs=16 and max_num_batched_tokens=1024",
        exact_cache_ledgers={"formal": str((FORMAL / "physical.sqlite").relative_to(ROOT)),
                             "pilot": str((PILOT / "physical.sqlite").relative_to(ROOT))},
    ))
    path = OUT / "FROZEN_SOURCE.tar.gz"
    if path.exists():
        return
    paths = [
        "scripts/revision_20261130/interactive",
        "scripts/timing_return_20261201/collect.py",
        "scripts/timing_return_20261201/verify.py",
        "scripts/timing_development_20261201",
        "scripts/natural_native_20261110/native.py",
        "scripts/ircot_control_20261031/models.py",
        "scripts/tau2_native_20261026/native_deepseek.py",
    ]
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex)
    with tarfile.open(temporary, "x:gz") as archive:
        for rel in paths:
            source = ROOT / rel
            files = [source] if source.is_file() else sorted(source.glob("*"))
            for f in files:
                if f.is_file() and f.suffix in (".py", ".sh", ".md"):
                    archive.add(f, arcname=str(f.relative_to(ROOT)), recursive=False)
        for p in designs:
            archive.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
    temporary.rename(path)


def collect(slots_n):
    tasks = load_design()
    jobs = [(t, p, k, arm) for t, p in tasks for k, arm in EPISODES]
    OUT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((OUT / "study.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX)
        gpu_lock = stack.enter_context((BASE / "gpu.lock").open("r"))
        todo = [(t, p, k, a) for t, p, k, a in jobs if not record_path(t, k, a).exists()]
        snapshot()
        if not todo:
            return
        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
        launch = OUT / ("launch-" + uuid.uuid4().hex)
        launch.mkdir()
        store_new(launch / "START.json", dict(created=time.time(), remaining=len(todo), native_slots=slots_n,
                                             provider_wall_timeout_seconds=PROVIDER_WALL_TIMEOUT))
        with tarfile.open(launch / "EXECUTOR_SOURCE.tar.gz", "x:gz") as archive:
            for path in sorted((ROOT / "scripts/timing_development_20261201").glob("*.py")):
                archive.add(path, arcname=path.name, recursive=False)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=slots_n))
        native_pool = stack.enter_context(ThreadPoolExecutor(max_workers=slots_n))
        calls = DevelopmentCalls(
            launch, OUT, "vllm_worker", expert_cap=256, max_paid_calls=None,
            gpu_python=ROOT / ".venv-interactive-vllm/bin/python", continuous=True,
            retry_infrastructure=True, budget_cap=CAP,
        )
        stack.callback(calls.db.close)
        stack.callback(calls.gpu.close)
        calls.pool, calls.native_pool = pool, native_pool
        calls.cache_sources = {}
        for name, path in (("formal", FORMAL), ("pilot", PILOT)):
            conn = sqlite3.connect(f"file:{path / 'physical.sqlite'}?mode=ro", uri=True)
            stack.callback(conn.close)
            calls.cache_sources[name] = conn
        slots = []
        for _ in range(slots_n):
            slot = worker(launch)
            stack.callback(slot.close)
            slots.append(slot)
        for offset in range(0, len(todo), slots_n):
            start = time.perf_counter()
            cohort = todo[offset:offset + slots_n]
            pending = [native_pool.submit(DevelopmentEpisode, *job, launch, slot)
                       for job, slot in zip(cohort, slots)]
            episodes = [f.result() for f in pending]
            run_chunk(episodes, calls)
            broken = []
            for e in episodes:
                path = record_path(e.task, e.k, e.arm)
                if e.pending_infrastructure:
                    path = launch / "pending" / path.relative_to(RECORDS)
                    broken.append((e.task["id"], e.k, e.arm, e.error))
                store_new(path, e.pack())
            metrics = dict(offset=offset, committed=len(episodes)-len(broken), pending=len(broken),
                           release_actions=sum(e.release_step is not None for e in episodes),
                           wall_seconds=time.perf_counter()-start)
            with (launch / "cohorts.jsonl").open("a") as out:
                out.write(json.dumps(metrics) + "\n")
            print(json.dumps(metrics), flush=True)
            if broken:
                raise RuntimeError(f"unresolved physical receipts; preserve and reconcile on retry: {broken}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--native-slots", type=int, choices=(16, 18, 24), default=24)
    collect(cli.parse_args().native_slots)
