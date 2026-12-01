"""Short paired, warmed engineering check; inputs are held-out from all formal sampling."""
import fcntl
import json
import os
import statistics
import time
import uuid
from scripts.revision_20261130.interactive.formal_manifest import OUT,save
from scripts.revision_20261130.interactive.v3_study import BASE,ROOT,PREFIX,Worker,store_new
from scripts.revision_20261130.interactive.plan_gate import plan_score

def main():
    destination=OUT/"GEOMETRY.json"
    if destination.exists():
        return
    source=json.loads((BASE/"runtime_benchmark/BENCHMARK_ROSTER.json").read_text())
    tasks={}
    for r in source["samples"]:
        tasks.setdefault(r["id"],[]).append(r)
    rows=[r for group in tasks.values() for r in group[:2]]
    assert len(rows)==12
    requests=[]
    for r in rows:
        p=BASE/"development_v4"/r["source"]
        mm=json.loads(p.with_name(p.name.replace(".out.json",".in.json")).read_text())
        requests.append(dict(messages=mm,n=r["n"]))
    launch=OUT/("launch-geometry-"+uuid.uuid4().hex)
    launch.mkdir(parents=True)
    with (BASE/"gpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        gpu=Worker([str(ROOT/".venv-interactive-vllm/bin/python"),"-u","-m",PREFIX+"vllm_worker",str(launch/"loader")],launch/"gpu.stderr")
        try:
            # First pass is only the cache/runtime warmup. Compare both orders afterward.
            warm=gpu.send({"requests":requests})
            store_new(launch/"warm.json",warm)
            runs=[]
            for i,width in enumerate((6,12,12,6)):
                batches=[gpu.send({"requests":requests[j:j+width]}) for j in range(0,len(requests),width)]
                store_new(launch/f"run-{i}.json",batches)
                rr=[r for b in batches for r in b["results"]]
                runs.append(dict(width=width,seconds=sum(b["seconds"] for b in batches),results=rr))
        finally:
            gpu.close()
    gate=json.loads((BASE/"development_v5_vllm/PLAN_GATE.json").read_text())["threshold"]
    times={n:statistics.mean(r["seconds"] for r in runs if r["width"]==n) for n in (6,12)}
    agrees=[]
    for small,big in ((runs[0],runs[1]),(runs[3],runs[2])):
        action=signal=0
        errors=[]
        for a,b in zip(small["results"],big["results"],strict=True):
            sa,sb=plan_score(a),plan_score(b)
            action+=int(a["status"]=="ok" and b["status"]=="ok" and a.get("choice") is not None and a.get("choice")==b.get("choice"))
            if sa is not None and sb is not None:
                errors.append(abs(sa-sb))
                signal+=int((sa>=gate)==(sb>=gate))
        agrees.append(dict(valid_action_matches=action,gate_indicator_matches=signal,
                           median_absolute_score_difference=statistics.median(errors) if errors else None))
    speedup=times[6]/times[12]
    accept=speedup>=1.15 and all(r["valid_action_matches"]>=11 and r["gate_indicator_matches"]>=11 for r in agrees)
    save(destination,dict(cohort_tasks=12 if accept else 6,local_backend_max_num_seqs=16,
        pairs=[dict(id=r["id"],step=r["step"]) for r in rows],mean_warmed_seconds=times,
        speedup=speedup,agreement=agrees,selection="12 only with >=1.15x speedup and >=11/12 action and gate matches in both orderings",
        parallel_native_workers=12,details=launch.name))

if __name__=="__main__":
    main()
