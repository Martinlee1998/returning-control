"""Frozen timed handbacks using the original models, prompts, and TextWorld."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import hashlib
import json
import sqlite3
import sys
import time
import uuid

from scripts.revision_20261130.interactive.formal_manifest import OUT as FORMAL, save
from scripts.revision_20261130.interactive.v3_study import (
    BASE, BURST, HORIZON, POLICY_FAILURE_STATUSES, PREFIX, ROOT, WINDOW,
    Worker, run_chunk, store_new,
)
from scripts.revision_20261130.interactive.v4_branches import Calls, PlanEpisode

DESIGN = ROOT / "results/learned_return_20261201/timing_pilot"
OUT = ROOT / "results/timing_return_20261201/runtime"
RECORDS = OUT / "records"
GATE = 0.12550677366639795
ARMS = ("permanent", "reentry")
TIMES = (2, 4)


def read(path):
    return json.loads(path.read_text())


def load_design():
    cfg = read(DESIGN / "CONFIG.json")
    roster = read(DESIGN / "ROSTER.json")
    assert cfg["tasks"] == roster["n"] == len({t["id"] for t in roster["tasks"]}) == 96
    assert cfg["horizon"] == HORIZON and cfg["expert_window_actions_including_entry"] == WINDOW
    assert cfg["max_burst_actions"] == BURST and tuple(cfg["new_native_release_after_expert_actions"]) == TIMES
    assert ROOT / cfg["parent_source"] == FORMAL and read(ROOT / cfg["parent_trigger"])["gate"] == GATE
    with gzip.open(FORMAL / "FORMAL_TASKS.jsonl.gz", "rt") as f:
        population = {r["id"]: r for r in map(json.loads, f)}
    return [(task, population[task["id"]]) for task in roster["tasks"]]


def reference(task, parent):
    phase = "fit" if parent["split"] == "fit" else "population"
    path = FORMAL / phase / "reference" / (task["id"] + ".json")
    row = read(path)
    assert row["task"]["game_id"] == task["game_id"] and row["task"]["id"] == task["id"]
    assert len(row["trace"]) <= HORIZON and row["outcome"] == parent["arms"]["reference"]["won"]
    assert row["execution_status"] in ("completed", "policy_failure")
    eligible = parent["eligibility"] == "actionable_handback"
    assert eligible == (task["stratum"] != "ineligible_at_1")
    return path, row, eligible


def worker(launch):
    return Worker([sys.executable, "-u", "-m", PREFIX + "v3_native"], launch / "native.stderr")


def source_call(call):
    return dict(call, physical_source="formal")


def valid_choice(result):
    return (result["status"] in ("ok", "length") and
            type(result.get("choice")) is int and not result.get("parse_error"))


class ReadThroughCalls(Calls):
    def resolve(self, jobs):
        answers, misses, positions = [None] * len(jobs), [], []
        for i, (role, req) in enumerate(jobs):
            wire = json.dumps(req["messages"], ensure_ascii=False, separators=(",", ":"))
            key = role + hashlib.sha256(wire.encode()).hexdigest()
            historical = self.historical.execute(
                "SELECT id,role,messages,result FROM calls WHERE key=?", (key,)
            ).fetchone()
            if historical and historical[3]:
                ident, old_role, old_wire, raw = historical
                assert old_role == role and old_wire == wire
                result = json.loads(raw)
                if result["status"] in POLICY_FAILURE_STATUSES | {"ok"}:
                    answers[i] = (("formal", ident), result)
                    continue
            positions.append(i)
            misses.append((role, req))
        if misses:
            for i, (ident, result) in zip(positions, super().resolve(misses), strict=True):
                answers[i] = (("pilot", ident), result)
        return answers


class TimedEpisode(PlanEpisode):
    def __init__(self, task, parent, k, arm, launch, slot):
        path, self.ref, eligible = reference(task, parent)
        self.ref_path = str(path.relative_to(ROOT))
        assert (BASE / "assets" / task["game_id"]).is_file()
        super().__init__(task, arm, launch, slot, window=WINDOW, gate=GATE)
        assert self.initial_state == self.ref["initial_state"]
        self.k = k
        self.entry = self.ref["entry"]
        self.cut = None if self.entry is None else self.entry + k
        self.first_return_risk = self.ref["first_return_risk"]
        self.risk = dict(self.ref["risk"])
        self.release_step = self.release_risk = self.release_probe_failure = None
        self.fallback_reason = None
        self.checkpoint_replayed = False
        if not eligible:
            self.keep_reference("original_ineligibility")
        elif (self.cut >= HORIZON or self.cut > len(self.ref["trace"]) or
              self.ref["trace"][self.cut - 1]["native_done"] or
              self.ref["trace"][self.cut - 1]["native_won"]):
            self.keep_reference("reference_terminal_or_policy_failure_before_release")
        else:
            self.replay_reference(self.cut)
            self.calls = [source_call(c) for c in self.ref["calls"] if c["step"] < self.cut]
            self.checkpoint_replayed = True

    def replay_reference(self, stop):
        assert self.trace == self.ref["trace"][:len(self.trace)]
        for old in self.ref["trace"][len(self.trace):stop]:
            self.step(old["action"])
            assert self.trace[-1] == old

    def keep_reference(self, reason):
        self.fallback_reason = reason
        self.calls.extend(source_call(c) for c in self.ref["calls"] if c["step"] >= len(self.trace))
        self.replay_reference(len(self.ref["trace"]))
        self.probe_failure = self.ref["probe_failure"]
        self.error = self.ref["error"]
        assert self.st["native_won"] == self.ref["outcome"]

    def done(self):
        return bool(self.fallback_reason) or super().done()

    def query_role(self):
        t = len(self.trace)
        if self.reentry is not None and t < min(self.reentry + BURST, self.entry + WINDOW):
            return "expert"
        return "base"

    def request(self):
        req = super().request()
        req["tag"] = f'{self.task["id"]}_k{self.k}_{self.arm}_{len(self.trace)}'
        return req

    def step(self, action):
        self.st = self.worker.send({"action": action})
        self.trace.append(dict(action=action, **self.st))

    def act(self, role, ident, result):
        t = len(self.trace)
        source, physical_id = ident
        call = dict(step=t, role=role, physical_source=source, physical_id=physical_id)
        self.calls.append(call)
        status = result["status"]
        valid = valid_choice(result)
        if not valid and status == "ok":
            status = "invalid_json_choice"
        signal = None
        if valid and role == "base":
            action = self.st["admissible_commands"][result["choice"]]
            repeated = any(
                old["observation"] == self.st["observation"] and step["action"] == action
                for old, step in zip([self.initial_state] + self.trace, self.trace)
            )
            signal = self.handback_signal(result, repeated)
        if t == self.cut:
            assert role == "base"
            if signal is None and (valid or status in POLICY_FAILURE_STATUSES):
                self.release_probe_failure = dict(call, status="empty_score" if valid else status)
                self.keep_reference("scheduled_probe_unavailable")
                return False
            if valid:
                self.release_step = t
                self.release_risk = signal
        if not valid:
            self.error = role + "_" + status
            self.pending_infrastructure = status not in POLICY_FAILURE_STATUSES
            return False
        if (self.arm == "reentry" and role == "base" and self.reentry is None and
                self.release_step is not None and self.release_step < t < self.entry + WINDOW):
            if repeated or (signal is not None and self.reentry_trigger(signal)):
                self.reentry = t
                self.risk["reentry_signal"] = signal or {"repeat": True, "score": None}
                return True
        self.step(self.st["admissible_commands"][result["choice"]])
        return False

    def pack(self):
        return dict(super().pack(), k=self.k, release_step=self.release_step,
                    release_risk=self.release_risk, release_probe_failure=self.release_probe_failure,
                    fallback_reason=self.fallback_reason, reference_record=self.ref_path,
                    checkpoint_replayed=self.checkpoint_replayed)


def record_path(task, k, arm):
    return RECORDS / f"k{k}" / arm / (task["id"] + ".json")


def collect(cohort_episodes):
    tasks = load_design()
    jobs = [(t, p, k, a) for t, p in tasks for k in TIMES for a in ARMS]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "study.lock").open("a") as study_lock, (BASE / "gpu.lock").open("r") as gpu_lock:
        fcntl.flock(study_lock, fcntl.LOCK_EX)
        jobs = [(t, p, k, a) for t, p, k, a in jobs if not record_path(t, k, a).exists()]
        if not jobs:
            return
        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
        launch = OUT / ("launch-" + uuid.uuid4().hex)
        launch.mkdir()
        frozen = {name: hashlib.sha256((DESIGN / name).read_bytes()).hexdigest()
                  for name in ("CONFIG.json", "ROSTER.json", "PROTOCOL.md")}
        save(OUT / "INPUTS.json", dict(design_sha256=frozen, gate=GATE, physical_api_cap_usd=3))
        store_new(launch / "START.json", dict(created=time.time(), remaining=len(jobs),
                                             cohort_episodes=cohort_episodes))
        slots = []
        calls = None
        with ThreadPoolExecutor(max_workers=cohort_episodes) as pool, ThreadPoolExecutor(
                max_workers=cohort_episodes) as native_pool, sqlite3.connect(
                    f"file:{FORMAL / 'physical.sqlite'}?mode=ro", uri=True) as historical:
            try:
                calls = ReadThroughCalls(
                    launch, OUT, "vllm_worker", expert_cap=256, max_paid_calls=None,
                    gpu_python=ROOT / ".venv-interactive-vllm/bin/python", continuous=True,
                    retry_infrastructure=True, budget_cap=3,
                )
                calls.pool, calls.native_pool, calls.historical = pool, native_pool, historical
                for _ in range(cohort_episodes):
                    slots.append(worker(launch))
                for i in range(0, len(jobs), cohort_episodes):
                    began = time.perf_counter()
                    chunk = jobs[i:i + cohort_episodes]
                    eps = [f.result() for f in [
                        native_pool.submit(TimedEpisode, t, p, k, a, launch, slot)
                        for (t, p, k, a), slot in zip(chunk, slots)
                    ]]
                    run_chunk(eps, calls)
                    missing = []
                    for e in eps:
                        record = e.pack()
                        if e.pending_infrastructure:
                            missing.append((e.task["id"], e.k, e.arm, e.error))
                            path = launch / "pending" / f"k{e.k}" / e.arm / (e.task["id"] + ".json")
                        else:
                            path = record_path(e.task, e.k, e.arm)
                        store_new(path, record)
                    committed = len(eps) - len(missing)
                    metrics = dict(offset=i, committed=committed, pending=missing,
                                   released=sum(e.release_step is not None for e in eps),
                                   seconds=time.perf_counter() - began)
                    print(json.dumps(metrics), flush=True)
                    if missing:
                        raise RuntimeError("unresolved provider receipt, retry via owned supervisor")
            finally:
                for slot in slots:
                    slot.close()
                if calls:
                    calls.gpu.close()
                    calls.db.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--cohort-episodes", type=int, choices=(4, 8, 12, 16), default=16)
    collect(cli.parse_args().cohort_episodes)
