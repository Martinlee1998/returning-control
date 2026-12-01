"""Dedicated, resumable fit/population collector. All state lives on the remote D-backed project."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
import sqlite3
import sys
import tarfile
import time
import uuid
from scripts.revision_20261130.interactive.formal_manifest import OUT,save
from scripts.revision_20261130.interactive.v4_branches import (
    BASE,ROOT,PREFIX,Calls,PlanEpisode,Worker,store_new,run_chunk)
from scripts.revision_20261130.interactive.plan_gate import plan_score

def fit_gate():
    tasks=json.loads((OUT/"FIT.json").read_text())["tasks"]
    data=[]
    db=sqlite3.connect(f"file:{OUT/'physical.sqlite'}?mode=ro",uri=True)
    for task in tasks:
        row=json.loads((OUT/"fit/permanent"/(task["id"]+".json")).read_text())
        assert row["execution_status"] in ("completed","policy_failure") and type(row["outcome"]) is bool
        entry=row["entry"]
        values=[]
        for c in row["calls"]:
            if entry is None or c["role"]!="base" or not entry+2<=c["step"]<entry+8:
                continue
            r=json.loads(db.execute("SELECT result FROM calls WHERE id=?",(c["physical_id"],)).fetchone()[0])
            if r["status"] in ("ok","length") and type(r.get("choice")) is int and not r.get("parse_error"):
                s=plan_score(r)
                if s is not None:
                    values.append(s)
        data.append(dict(id=task["id"],eligible_states=len(values),maximum=max(values) if values else None))
    db.close()
    maxima=sorted(d["maximum"] for d in data if d["maximum"] is not None)
    k=math.ceil(len(maxima)/2)
    save(OUT/"GATE.json",dict(gate=maxima[k-1] if k else "inf",rank=k,n_finite=len(maxima),fit=data))

def init_config():
    source=BASE/"development_v5_vllm/branches_plan_window8/DESIGN.json"
    config=json.loads(source.read_text())
    for key in ("tasks","max_paid_calls_all_v4_dev","max_paid_calls_all_v5_dev","peak_reservation_usd","gate_source","reentry_threshold","scheduling"):
        config.pop(key,None)
    config.update(stage="independent_fit_then_blind_population",formal_api_cap_USD=85,
        fitting_gate="ceil(N/2)-th finite maximum from 64 fitting permanent branches",
        initial_development_gate=json.loads((BASE/"development_v5_vllm/PLAN_GATE.json").read_text())["threshold"],
        alpha=0.005,primary_eligibility="live after common initial expert action with remaining horizon and valid common proposal+score",
        room_analysis="paired and room-clustered",roster_formula="CURRENT_PROTOCOL.md and formal_manifest.py",
        backend=dict(vllm="0.34.0",torch="2.14.0+cu130",dtype="bfloat16",max_model_len=8192,
                     max_num_seqs=16,max_num_batched_tokens=1024,temperature=0,enforce_eager=True),
        acquisition_order="population runner reads ACQUISITION.json only")
    save(OUT/"CONFIG.json",config)
    protocol=ROOT/"scripts/revision_20261130/interactive/CURRENT_PROTOCOL.md"
    saved=OUT/"CURRENT_PROTOCOL.md"
    if saved.exists():
        assert saved.read_bytes()==protocol.read_bytes()
    else:
        with saved.open("xb") as f:
            f.write(protocol.read_bytes())
    source_archive=OUT/"FROZEN_SOURCE.tar.gz"
    if not source_archive.exists():
        modules=["vllm_worker.py","v3_study.py","v3_native.py","v4_branches.py","v4_qualify.py",
                 "llm_pilot_v2.py","plan_gate.py","provider_budget.py","return_analysis.py",
                 "formal_run.py","formal_manifest.py","formal_geometry.py","formal_validate.py","formal_queue.sh"]
        with tarfile.open(source_archive,"x:gz") as archive:
            for name in modules:
                archive.add(protocol.parent/name,arcname=name)
            archive.add(protocol,arcname=protocol.name)
            archive.add(ROOT/"scripts/ircot_control_20261031/models.py",arcname="prior/physical_models.py")

def collect(phase):
    cfg=json.loads((OUT/"CONFIG.json").read_text())
    population=phase=="population"
    tasks=json.loads((OUT/("ACQUISITION.json" if population else "FIT.json")).read_text())["tasks"]
    out=OUT/("population" if population else "fit")
    arms=["reference","permanent"] if phase=="fit-prefix" else ["reentry"] if phase=="fit-reentry" else ["reference","permanent","reentry"]
    threshold=cfg["initial_development_gate"] if phase=="fit-prefix" else float(json.loads((OUT/"GATE.json").read_text())["gate"])
    launch=OUT/("launch-"+uuid.uuid4().hex)
    launch.mkdir()
    geometry=json.loads((OUT/"GEOMETRY.json").read_text())["cohort_tasks"]
    store_new(launch/"START.json",dict(phase=phase,created=time.time(),cohort_tasks=geometry,arms=arms))
    todo=lambda r,a:not (out/a/(r["id"]+".json")).exists()
    if not any(todo(r,a) for r in tasks for a in arms):
        return
    with (BASE/"gpu.lock").open("a") as lock, ThreadPoolExecutor(max_workers=12) as api_pool, ThreadPoolExecutor(max_workers=12) as native_pool:
        fcntl.flock(lock,fcntl.LOCK_EX)
        calls=Calls(launch,OUT,"vllm_worker",expert_cap=256,max_paid_calls=None,
                    gpu_python=ROOT/".venv-interactive-vllm/bin/python",continuous=True,
                    retry_infrastructure=True,budget_cap=cfg["formal_api_cap_USD"])
        calls.pool=api_pool
        calls.native_pool=native_pool
        slots=[]
        try:
            for _ in range(geometry*len(arms)):
                slots.append(Worker([sys.executable,"-u","-m",PREFIX+"v3_native"],launch/"native.stderr"))
            for offset in range(0,len(tasks),geometry):
                cohort=tasks[offset:offset+geometry]
                jobs=[(r,a) for r in cohort for a in arms if todo(r,a)]
                if not jobs:
                    continue
                eps=[PlanEpisode(r,a,launch,slot,window=8,gate=threshold) for (r,a),slot in zip(jobs,slots,strict=False)]
                run_chunk(eps,calls)
                missing=[]
                for e in eps:
                    record=e.pack()
                    if record["execution_status"]=="pending_infrastructure":
                        store_new(launch/"pending"/e.arm/(e.task["id"]+".json"),record)
                        missing.append((e.task["id"],e.arm,e.error))
                    else:
                        store_new(out/e.arm/(e.task["id"]+".json"),record)
                print(time.strftime("%FT%T"),phase,"offset",offset,"committed",len(eps)-len(missing),"pending",missing,flush=True)
                if missing:
                    raise RuntimeError("unresolved provider record; reconcile before collection continues")
                request=OUT/"REQUEST_GPU_RELEASE"
                if request.exists():
                    request.rename(launch/"RELEASE_ACK")
                    raise SystemExit(75)
        finally:
            for s in slots:
                s.close()
            calls.gpu.close()
            calls.db.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["init-config","fit-prefix","fit-gate","fit-reentry","population"])
    a=p.parse_args()
    if a.phase=="init-config":
        init_config()
    elif a.phase=="fit-gate":
        fit_gate()
    else:
        collect(a.phase)
