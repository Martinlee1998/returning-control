"""Collect fixed-delay rescue paths in a fresh native/physical ledger."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3
import time
import uuid

from scripts.revision_20261130.interactive.v3_study import POLICY_FAILURE_STATUSES, run_chunk
from scripts.timing_development_20261201.collect import (
    DevelopmentCalls, FORMAL, OUT as DEVELOPMENT, PILOT, PROVIDER_WALL_TIMEOUT,
    ROOT, BASE, load_design as load_development, read, save, store_new, worker,
)
from scripts.timing_return_20261201.collect import BURST, HORIZON, WINDOW, Calls
from scripts.rescue_timing_20261201.native_policy import ARMS, DELAYS, RescueEpisode


DESIGN = ROOT / "results/rescue_timing_20261201"
OUT = DESIGN / "newledger"
CAP = 5
ARCHIVES = {"formal": FORMAL, "pilot": PILOT, "development": DEVELOPMENT}
USABLE = POLICY_FAILURE_STATUSES | {"ok"}


def load_design():
    config = read(DESIGN / "CONFIG.json")
    roster = read(DESIGN / "ROSTER.json")["tasks"]
    population = {task["id"]: (task, parent) for task, parent in load_development()}
    bands = read(DEVELOPMENT.parent / "DEVELOPMENT_BANDS.json")["room_bands"]
    assert len(roster) == len({task["id"] for task in roster}) == config["tasks"] == 180
    assert Counter(task["band"] for task in roster) == {b: config["tasks_per_band"] for b in range(3)}
    assert config["release_expert_actions"] == 2
    assert config["receiver_actions_before_burst"] == {arm: 1 + delay for arm, delay in DELAYS.items()}
    assert config["expert_window_actions_including_entry"] == WINDOW and config["native_horizon"] == HORIZON
    assert config["max_burst_actions"] == BURST and config["burst_limit"] == 1
    assert config["fresh_ids_allocated"] == 0 and config["expected_new_scheduled_records"] == len(roster) * len(ARMS)
    tasks = []
    for task in roster:
        old, parent = population[task["id"]]
        assert all(task.get(key, old[key]) == old[key] for key in ("id", "game_id", "room"))
        assert task["band"] == bands[str(old["room"])]
        tasks.append((old, parent))
    return tasks


def record_path(task, arm):
    return OUT / "records" / arm / (task["id"] + ".json")


def open_db(folder):
    return sqlite3.connect(f"file:{folder / 'physical.sqlite'}?mode=ro", uri=True)


class RescueCalls(DevelopmentCalls):
    def __init__(self, launch, out, archives, offline=False, *, source="rescue", budget_cap=CAP):
        self.cache_sources = archives
        self.offline = offline
        self.source = source
        super().__init__(launch, out, None if offline else "vllm_worker", expert_cap=256,
                         max_paid_calls=0 if offline else None,
                         gpu_python=ROOT / ".venv-interactive-vllm/bin/python", continuous=True,
                         retry_infrastructure=True, budget_cap=0 if offline else budget_cap)

    def resolve(self, jobs):
        answers = [None] * len(jobs)
        misses = []
        for idx, (role, req) in enumerate(jobs):
            wire = json.dumps(req["messages"], ensure_ascii=False, separators=(",", ":"))
            key = role + hashlib.sha256(wire.encode()).hexdigest()
            for source, db in self.cache_sources.items():
                hit = db.execute("SELECT id,role,messages,result FROM calls WHERE key=?", (key,)).fetchone()
                if hit and hit[3]:
                    ident, old_role, old_wire, raw = hit
                    assert (role, wire) == (old_role, old_wire)
                    result = json.loads(raw)
                    if result["status"] in USABLE:
                        answers[idx] = ((source, ident), result)
                        break
            if answers[idx] is None:
                misses.append(idx)
        if misses:
            if self.offline:
                raise LookupError(f"Cache-only smoke reached new {jobs[misses[0]][0]} input")
            resolved = Calls.resolve(self, [jobs[idx] for idx in misses])
            for idx, (ident, result) in zip(misses, resolved, strict=True):
                answers[idx] = ((self.source, ident), result)
        return answers

    def settle_old_receipts(self):
        pending = self.db.execute("""SELECT c.id,c.messages,c.directory,c.result FROM calls c
            JOIN provider_charges p ON p.physical_id=c.id WHERE p.known IS NULL""").fetchall()
        for ident, wire, directory, raw in pending:
            menu = json.loads(json.loads(wire)[-1]["content"])["current_menu"]
            previous = json.loads(raw) if raw else None
            try:
                receipt = self.reconcile(directory, previous, len(menu))
            except (ValueError, KeyError, IndexError, TypeError):
                continue
            self.budget.settle(ident, receipt)
            if receipt.get("usage") and (not previous or previous["status"] not in USABLE):
                self.db.execute("UPDATE calls SET result=? WHERE id=?", (json.dumps(receipt), ident))
        self.db.commit()


def physical_accounts(out, cap=CAP):
    report = defaultdict(Counter)
    with closing(open_db(out)) as db:
        for role, folder, raw in db.execute("SELECT role,directory,result FROM calls"):
            result = json.loads(raw) if raw else {}
            usage = result.get("usage") or {}
            count = report[role]
            count["ledger_rows"] += 1
            count[f'status:{result.get("status", "unresolved")}'] += 1
            count["prompt_tokens_reported"] += result.get("prompt_tokens") or usage.get("prompt_tokens") or 0
            count["generated_tokens_reported"] += result.get("generated_tokens") or usage.get("completion_tokens") or 0
            count["numeric_decoder_additional_forwards"] += (result.get("numeric_decode") or {}).get("additional_forwards", 0)
            if role == "expert":
                count["dispatch_artifacts"] += int(any(Path(folder).glob("*.request.json")))
        charged = db.execute("SELECT charged FROM provider_balance WHERE singleton=1").fetchone()[0]
        known, unknown, reserved = db.execute("""SELECT coalesce(sum(known),0),
            count(*)-count(known), coalesce(sum(CASE WHEN known IS NULL THEN reserved END),0)
            FROM provider_charges""").fetchone()
    assert charged == known + reserved and charged <= round(cap * 1e9)
    return dict(roles=report, known_peak_nanodollars=known, unknown_reservations=unknown,
                unknown_reserved_nanodollars=reserved, charged_nanodollars=charged,
                cap_nanodollars=round(cap * 1e9))


def collect(slots):
    tasks = load_design()
    assert read(DESIGN / "PHASE1_AUDIT.json")["approved"] is True
    assert read(DESIGN / "OFFLINE_QUALIFICATION.json")["passed"] is True
    assert read(DESIGN / "COLLECTION_CONFIG.json")["new_provider_known_plus_reserved_cap_usd"] == CAP
    OUT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((OUT / "study.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX)
        save(OUT / "INPUTS.json", dict(tasks=[t["id"] for t, _ in tasks], delays=DELAYS,
             common_expert_actions=2, common_actual_receiver_actions=1, burst_allowance=BURST,
             expert_window=WINDOW, native_horizon=HORIZON, cap_usd=CAP,
             provider_wall_timeout_seconds=PROVIDER_WALL_TIMEOUT,
             historical_ledgers={key: str(p.relative_to(ROOT)) for key, p in ARCHIVES.items()}))
        todo = [(t, p, arm) for t, p in tasks for arm in ARMS if not record_path(t, arm).exists()]
        if not todo:
            return
        gpu_lock = stack.enter_context((BASE / "gpu.lock").open("r"))
        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
        launch = OUT / ("launch-" + uuid.uuid4().hex)
        launch.mkdir()
        store_new(launch / "START.json", dict(created=time.time(), remaining=len(todo), native_slots=slots))
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=slots))
        native_pool = stack.enter_context(ThreadPoolExecutor(max_workers=slots))
        archives = {key: stack.enter_context(closing(open_db(path))) for key, path in ARCHIVES.items()}
        calls = RescueCalls(launch, OUT, archives)
        stack.callback(calls.db.close)
        stack.callback(calls.gpu.close)
        stack.callback(calls.settle_old_receipts)
        calls.pool, calls.native_pool = pool, native_pool
        workers = []
        for _ in range(slots):
            slot = worker(launch)
            stack.callback(slot.close)
            workers.append(slot)
        for offset in range(0, len(todo), slots):
            began = time.monotonic()
            cohort = todo[offset:offset + slots]
            pending = [native_pool.submit(RescueEpisode, *job, launch, slot) for job, slot in zip(cohort, workers)]
            episodes = [job.result() for job in pending]
            run_chunk(episodes, calls)
            broken = []
            for episode in episodes:
                path = record_path(episode.task, episode.rescue_arm)
                if episode.pending_infrastructure:
                    path = launch / "pending" / path.relative_to(OUT / "records")
                    broken.append((episode.task["id"], episode.rescue_arm, episode.error))
                store_new(path, episode.pack())
            progress = dict(offset=offset, committed=len(episodes) - len(broken), pending=broken,
                            wall_seconds=time.monotonic() - began)
            with (launch / "cohorts.jsonl").open("a") as log:
                log.write(json.dumps(progress) + "\n")
            print(json.dumps(progress), flush=True)
            if broken:
                raise RuntimeError("Unresolved physical receipts retained for the owned retry")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--native-slots", type=int, choices=(12, 18, 24), default=24)
    collect(cli.parse_args().native_slots)
