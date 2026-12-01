"""Development-only native trajectories with shared exact-input inference receipts."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
import queue
import signal
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time
import threading
import uuid
import zipfile

from scripts.revision_20261130.interactive.v3_public import LABELS, SYSTEM, messages

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "results/revision_20261130/interactive"
WORK = BASE / "development_v3"
PREFIX = "scripts.revision_20261130.interactive."
HORIZON, WINDOW, BURST = 40, 8, 3
POLICY_FAILURE_STATUSES = {"length","invalid_choice","invalid_json_choice","input_limit"}

def store_new(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp-" + uuid.uuid4().hex)
    tmp.write_text(json.dumps(item, ensure_ascii=False) + "\n")
    os.link(tmp, path)
    tmp.unlink()

class Worker:
    def __init__(self, args, err):
        self.err = err.open("a")
        self.p = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.err, text=True, bufsize=1,start_new_session=True)
        self.responses=queue.Queue()
        def drain():
            try:
                for line in self.p.stdout:
                    if line.startswith("@@"):
                        self.responses.put(line)
                    else:
                        self.err.write(line)
                        self.err.flush()
            finally:
                self.responses.put(None)
        self.reader=threading.Thread(target=drain,daemon=True)
        self.reader.start()

    def send(self, obj):
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()
        try:
            line=self.responses.get(timeout=float(os.getenv("BVI_RPC_TIMEOUT_SECONDS","360")))
        except queue.Empty:
            self.stop_owned_group()
            raise RuntimeError(f"worker timeout {self.p.pid}; incomplete physical request")
        if line is None:
            raise RuntimeError(f"worker {self.p.pid} exited {self.p.poll()}")
        r=json.loads(line[2:])
        if not r.pop("ok"):
            raise RuntimeError(r["error"])
        return r

    def stop_owned_group(self):
        if self.p.poll() is None and os.getpgid(self.p.pid)==self.p.pid:
            os.killpg(self.p.pid,signal.SIGTERM)
            try:
                self.p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid,signal.SIGKILL)
                self.p.wait(timeout=8)

    def close(self):
        try:
            self.p.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.p.wait(timeout=90)
        except subprocess.TimeoutExpired:
            self.stop_owned_group()
        self.reader.join(timeout=3)
        self.err.close()

class ModelCalls:
    def __init__(self, launch, work=WORK, gpu_module="v3_gpu", expert_cap=128,
                 max_paid_calls=1200, gpu_options=(), gpu_python=None, continuous=False,
                 retry_infrastructure=False,budget_cap=None):
        self.launch = launch
        self.expert_cap = expert_cap
        self.max_paid_calls = max_paid_calls
        self.continuous=continuous
        self.retry_infrastructure=retry_infrastructure
        self.db = sqlite3.connect(work / "physical.sqlite")
        self.db.execute("CREATE TABLE IF NOT EXISTS calls (id INTEGER PRIMARY KEY, key TEXT UNIQUE, role TEXT, messages TEXT, tag TEXT, directory TEXT, result TEXT)")
        self.db.commit()
        self.budget=None
        if budget_cap is not None:
            from scripts.revision_20261130.interactive.provider_budget import ProviderBudget
            self.budget=ProviderBudget(self.db,budget_cap)
        self.gpu = Worker([str(gpu_python or ROOT / ".venv-semantic-qlora/bin/python"), "-u", "-m",
                           PREFIX+gpu_module, str(launch / "loader"), *gpu_options], launch / "gpu.stderr") if gpu_module else None
        self.batch = 0

    def expert(self, item):
        ident, req, path = item
        from scripts.ircot_control_20261031.models import FlashModel
        model = FlashModel(path, max_requests=1, timeout=60)
        receipt = model.generate(req["messages"], self.expert_cap, str(ident))
        return ident, self.parse(receipt, req["n"])

    @staticmethod
    def parse(receipt, n):
        raw = (receipt.get("raw_text") or "").strip().strip("`").strip()
        match = re.search(r"(?:^|\n)\s*Choice\s*:\s*([^\s.]+)\.?\s*$", raw, flags=re.I)
        label = match.group(1) if match else raw
        if receipt["status"] == "ok" and label in LABELS[:n]:
            receipt["choice"] = LABELS.index(label)
        elif receipt["status"] == "ok":
            receipt["status"] = "invalid_choice"
        return receipt

    def reconcile(self, directory, previous, n):
        directory=Path(directory)
        meters=list(directory.glob("*.meter.json"))
        responses=list(directory.glob("*.response.json"))
        # A raw response can settle an old unknown even when an earlier meter recorded a timeout.
        if responses:
            raw=json.loads(responses[0].read_text())
            choice=raw["choices"][0]
            usage=raw.get("usage") or {}
            receipt=dict(status="ok" if choice["finish_reason"]=="stop" else choice["finish_reason"],
                raw_text=choice["message"]["content"], response_model=raw.get("model"),
                request_id=raw.get("id"),usage=usage,prompt_tokens=usage.get("prompt_tokens"),
                generated_tokens=usage.get("completion_tokens"))
            return self.parse(receipt,n)
        if meters:
            return self.parse(json.loads(meters[0].read_text()),n)
        return previous or {"status":"interrupted_physical_request","usage":None}

    def resolve(self, jobs):
        wall_start=time.time()
        began=time.perf_counter()
        gpu_wait=backend_time=0.
        answers, pending = {}, {}
        for role, req in jobs:
            wire = json.dumps(req["messages"], ensure_ascii=False, separators=(",", ":"))
            key = role + hashlib.sha256(wire.encode()).hexdigest()
            if key in answers or key in pending:
                continue
            row = self.db.execute("SELECT id,messages,directory,result FROM calls WHERE key=?", (key,)).fetchone()
            if row and row[3] is None and role=="base":
                # An unevaluated GPU request has no paid side effect. Keep its interrupted
                # physical reservation, and give the local retry a fresh receipt number.
                ident=row[0]
                self.db.execute("UPDATE calls SET key=?,result=? WHERE id=?",
                    (key+"-interrupted-"+str(ident), json.dumps({"status":"interrupted_local_batch"}),ident))
                self.db.commit()
                row=None
            if row:
                ident, previous, directory, result = row
                assert previous == wire
                recovered=json.loads(result) if result else None
                if role=="expert" and (recovered is None or recovered["status"] not in POLICY_FAILURE_STATUSES|{"ok"}):
                    recovered=self.reconcile(directory,recovered,req["n"])
                    result = json.dumps(recovered)
                    self.db.execute("UPDATE calls SET result=? WHERE id=?", (result, ident))
                    if self.budget:
                        self.budget.settle(ident,recovered)
                    self.db.commit()
                if (role=="expert" and self.retry_infrastructure and
                        recovered["status"] not in POLICY_FAILURE_STATUSES | {"ok"}):
                    # Identify the old physical request permanently and charge its unknown
                    # reservation. Never reissue a successful, length- or parse-failed answer.
                    already=self.db.execute("SELECT COUNT(*) FROM calls WHERE key GLOB ?",
                        (key+"-unresolved-*",)).fetchone()[0]
                    if not already:
                        self.db.execute("UPDATE calls SET key=? WHERE id=?",(key+"-unresolved-"+str(ident),ident))
                        self.db.commit()
                    else:
                        answers[key]=(ident,recovered)
                        continue
                else:
                    answers[key]=(ident,recovered)
                    continue
            if role=="base" and self.gpu is None:
                raise RuntimeError("uncached receiver decision requires GPU")
            if role == "expert" and self.max_paid_calls is not None and self.db.execute("SELECT count(*) FROM calls WHERE role='expert'").fetchone()[0] >= self.max_paid_calls:
                raise RuntimeError("development reservation exhausted")
            path = self.launch / ("call-" + uuid.uuid4().hex)
            cur = self.db.execute("INSERT INTO calls(key,role,messages,tag,directory) VALUES(?,?,?,?,?)",
                                  (key, role, wire, req["tag"], str(path)))
            if self.budget and role=="expert":
                self.budget.reserve(cur.lastrowid,req["messages"],self.expert_cap)
            self.db.commit()
            pending[key] = (cur.lastrowid, req, path)
        completed = {}
        for key, (ident, req, path) in pending.items():
            if len(json.dumps(req["messages"]).encode()) > 12000:
                completed[ident] = {"status": "input_limit", "usage": None}
        experts = [item for key, item in pending.items() if key.startswith("expert") and item[0] not in completed]
        futures = [self.pool.submit(self.expert, item) for item in experts]
        local = [item for key, item in pending.items() if key.startswith("base") and item[0] not in completed]
        offset=0
        while offset < len(local):
            end=len(local) if self.continuous else offset+1
            # Bound padded prefill and KV-cache space under the Windows GPU residency limit.
            while end<len(local) and end-offset<6:
                largest=max(len(item[1]["messages"][-1]["content"]) for item in local[offset:end+1])
                if (end-offset+1)*(largest+850)>15000:
                    break
                end+=1
            batch = local[offset:end]
            offset=end
            rpc_start=time.perf_counter()
            result = self.gpu.send({"requests": [req for _, req, _ in batch]})
            gpu_wait+=time.perf_counter()-rpc_start
            backend_time+=result["seconds"]
            self.batch += 1
            store_new(self.launch / f"gpu_batch_{self.batch:06d}.json",
                      {"ids":[x[0] for x in batch], **result})
            completed.update((ident, r) for (ident, _, _), r in zip(batch, result["results"], strict=True))
        join_start=time.perf_counter()
        for future in futures:
            ident, result = future.result()
            completed[ident] = result
        residual_api_wait=time.perf_counter()-join_start if futures else 0.
        for key,(ident, req, path) in pending.items():
            answer = completed[ident]
            self.db.execute("UPDATE calls SET result=? WHERE id=?", (json.dumps(answer), ident))
            if self.budget and key.startswith("expert"):
                self.budget.settle(ident,answer)
            answers[key] = (ident, answer)
        self.db.commit()
        with (self.launch/"wave_timing.jsonl").open("a") as timing:
            timing.write(json.dumps(dict(wall_start=wall_start,elapsed=time.perf_counter()-began,
                logical=len(jobs),new_local=len(local),new_provider=len(experts),gpu_rpc_wait=gpu_wait,
                receiver_generation_wall=backend_time,provider_join_wait_after_receiver=residual_api_wait))+"\n")
        return [answers[role+hashlib.sha256(json.dumps(req["messages"], ensure_ascii=False,
                    separators=(",", ":")).encode()).hexdigest()] for role, req in jobs]

def roster(stage):
    if stage=="interface":
        return [r for old in ["debug", "extension"] for r in
                json.loads((BASE / f"llm_pilot_v2_{old}/FROZEN.json").read_text())["roster"]]
    rows = [json.loads(s) for s in (BASE/"CANDIDATES.jsonl").read_text().splitlines()]
    used = {r["id"] for r in json.loads((BASE/"PILOT_EXCLUSIONS.json").read_text())["tasks"]}
    counts, selected = Counter(), []
    for r in rows:
        if r["id"] not in used and counts[r["family"]] < 3:
            counts[r["family"]] += 1
            selected.append(r)
    return selected

class Episode:
    def __init__(self, task, arm, launch, worker, window=WINDOW):
        self.task, self.arm, self.worker = task, arm, worker
        self.window = window
        self.trace, self.calls, self.risk = [], [], {}
        self.entry, self.reentry, self.error = None, None, None
        self.pending_infrastructure=False
        self.first_return_risk = None
        self.probe_failure = None
        path = BASE / "assets" / task["game_id"]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(ROOT / "external/alfworld_text_20261118.zip") as z:
                path.write_bytes(z.read(task["game_id"]))
        self.st = self.worker.send({"path": str(path)})
        self.initial_state = self.st
        self.initial = self.st["observation"]

    def done(self):
        return bool(self.error or self.st["native_won"] or self.st["native_done"] or len(self.trace)>=HORIZON)

    def request(self):
        menu = self.st["admissible_commands"]
        return dict(n=len(menu), messages=messages(self.initial, self.trace, self.st["observation"], menu),
                    tag=f"{self.task['id']}_{self.arm}_{len(self.trace)}")

    def query_role(self):
        t = len(self.trace)
        if self.arm in ("base","expert"):
            return self.arm
        if self.entry is None or t == self.entry + 1:
            return "base"
        if (self.arm == "reference" or self.probe_failure is not None) and t < self.entry + self.window:
            return "expert"
        if self.reentry is not None and t < min(self.reentry+BURST, self.entry+self.window):
            return "expert"
        return "base"

    def uncertainty(self, result):
        return 1 - math.exp(max(result["menu_logprobs"]))

    def handback_signal(self,result,repeated):
        return {"uncertainty":self.uncertainty(result),"repeat":repeated}

    def reentry_trigger(self,signal):
        return signal["repeat"] or signal["uncertainty"]>=.20

    def act(self, role, ident, result):
        self.calls.append(dict(step=len(self.trace), role=role, physical_id=ident))
        if result["status"] != "ok":
            if (self.arm in ("reference","permanent","reentry") and role=="base" and self.entry is not None
                    and len(self.trace)==self.entry+1 and result["status"] in POLICY_FAILURE_STATUSES):
                # This paid/local observation is only a handback score. A missing score
                # keeps the reference controller, which can still choose a valid action.
                self.probe_failure={"physical_id":ident,"status":result["status"]}
                return True
            self.error = role + "_" + result["status"]
            self.pending_infrastructure=result["status"] not in POLICY_FAILURE_STATUSES
            return False
        t, menu = len(self.trace), self.st["admissible_commands"]
        action = menu[result["choice"]]
        if role=="base" and self.arm not in ("base","expert"):
            uncertainty = self.uncertainty(result)
            repeated = any(h["action"]==action and previous["observation"]==self.st["observation"]
                           for previous, h in zip([self.initial_state]+self.trace,self.trace))
            risky = repeated or uncertainty >= .20
            if self.entry is None and t>=2 and (risky or t>=7):
                self.entry = t
                self.risk["entry_signal"] = dict(uncertainty=uncertainty, repeat=repeated)
                return True
            if self.entry is not None and t == self.entry+1:
                self.first_return_risk = self.handback_signal(result,repeated)
                if self.first_return_risk is None:
                    self.probe_failure={"physical_id":ident,"status":"empty_score"}
                if self.arm=="reference" or self.probe_failure is not None:
                    return True
            if (self.arm=="reentry" and self.reentry is None and self.entry is not None
                    and self.entry+2 <= t < self.entry+self.window):
                signal=self.handback_signal(result,repeated)
                if repeated or (signal is not None and self.reentry_trigger(signal)):
                    self.reentry = t
                    self.risk["reentry_signal"] = signal if signal is not None else {"repeat":True,"score":None}
                    return True
        self.st = self.worker.send({"action": action})
        self.trace.append(dict(action=action, **self.st))
        return False

    def pack(self):
        execution_status=("pending_infrastructure" if self.pending_infrastructure else
                          "policy_failure" if self.error else "completed")
        outcome=None if self.pending_infrastructure else self.st["native_won"]
        return dict(task=self.task, arm=self.arm, initial_state=self.initial_state, trace=self.trace,
                    calls=self.calls, entry=self.entry, reentry=self.reentry, risk=self.risk,
                    first_return_risk=self.first_return_risk, probe_failure=self.probe_failure,native_won=outcome,
                    outcome=outcome, execution_status=execution_status, last_native_won=self.st["native_won"],
                    native_done=self.st["native_done"], error=self.error,
                    truncated=len(self.trace)>=HORIZON and not self.st["native_won"])

def run_chunk(active, models):
    def apply(actions):
        native_pool=getattr(models,"native_pool",None)
        if not native_pool:
            return [e.act(role,ident,result) for e,role,ident,result in actions]
        futures=[native_pool.submit(e.act,role,ident,result) for e,role,ident,result in actions]
        return [f.result() for f in futures]
    while any(not e.done() for e in active):
        live = [e for e in active if not e.done()]
        roles = [e.query_role() for e in live]
        requests = [e.request() for e in live]
        results = models.resolve(list(zip(roles, requests)))
        flags=apply([(e,role,ident,r) for e,role,(ident,r) in zip(live,roles,results,strict=True)])
        deferred=[(e,req) for e,req,flag in zip(live,requests,flags,strict=True) if flag]
        if deferred:
            results = models.resolve([("expert", req) for e, req in deferred])
            apply([(e,"expert",ident,r) for (e,_),(ident,r) in zip(deferred,results,strict=True)])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["interface", "branches"])
    args = parser.parse_args()
    out = WORK / args.stage
    out.mkdir(parents=True, exist_ok=True)
    tasks = roster(args.stage)
    arms = ["base","expert"] if args.stage=="interface" else ["reference","permanent","reentry"]
    protocol = dict(stage=args.stage, tasks=tasks, arms=arms, system=SYSTEM, plan_tokens=24,
        horizon=HORIZON, window=WINDOW, reentry_burst_max=BURST, uncertainty_threshold=.2,
        entry="earliest repeat or uncertainty >= .20 on actions 3..8; mandatory at 8 if alive",
        reentry="after at least one returned action, first repeat or uncertainty >= .20 in window",
        native_score="TextWorld won", scope="development_only", max_development_expert_requests=1200,
        max_input_bytes=12000, output_cap=128, peak_usd_bound_including_128_template_tokens=4.55040)
    frozen = out / "DESIGN.json"
    if frozen.exists():
        assert json.loads(frozen.read_text())==protocol
    else:
        store_new(frozen, protocol)
    with (BASE / "gpu.lock").open("a") as lock, ThreadPoolExecutor(max_workers=6) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX)
        launch = WORK / ("launch-" + uuid.uuid4().hex)
        launch.mkdir()
        models = ModelCalls(launch)
        models.pool = pool
        slots = []
        try:
            for _ in range(6):
                slots.append(Worker([sys.executable,"-u","-m",PREFIX+"v3_native"], launch/"native.stderr"))
            for arm in arms:
                remaining = [r for r in tasks if not (out / arm / (r["id"]+".json")).exists()]
                for i in range(0,len(remaining),len(slots)):
                    eps = [Episode(r, arm, launch, slot) for r,slot in zip(remaining[i:i+len(slots)],slots)]
                    run_chunk(eps, models)
                    for e in eps:
                        store_new(out / arm / (e.task["id"]+".json"), e.pack())
                    print(time.strftime("%FT%T"), arm, i, [(e.task["id"],e.st["native_won"],len(e.trace),e.error) for e in eps], flush=True)
        finally:
            for slot in slots:
                slot.close()
            models.gpu.close()
            models.db.close()

if __name__ == "__main__":
    main()
