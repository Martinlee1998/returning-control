"""Stage the disjoint workload. Invocation is reserved for the approved frozen protocol."""
import argparse
import json
import math
import random
import tarfile
from pathlib import Path
from scripts.revision_20261130.interactive.v3_study import BASE,store_new
from scripts.revision_20261130.interactive.return_analysis import has_opportunity

OUT=BASE/"formal_native_v1"
FIT_SEED=202611303201
ASSIGN_SEED=202611303202
ORDER_SEED=202611303203

def save(path,obj):
    if path.exists():
        if json.loads(path.read_text())!=obj:
            raise RuntimeError(f"attempt to change frozen file {path.name}")
    else:
        store_new(path,obj)

def unused():
    rows=[json.loads(s) for s in (BASE/"CANDIDATES.jsonl").read_text().splitlines()]
    excluded={r["id"] for r in json.loads((BASE/"PILOT_EXCLUSIONS.json").read_text())["tasks"]}
    dev=json.loads((BASE/"development_v5_vllm/branches/DESIGN.json").read_text())["tasks"]
    excluded.update(r["id"] for r in dev)
    rows=sorted((r for r in rows if r["id"] not in excluded),key=lambda r:r["id"])
    assert len({r["id"] for r in rows})==len(rows)
    return rows

def fit_manifest():
    rows=unused()
    random.Random(FIT_SEED).shuffle(rows)
    save(OUT/"FIT.json",dict(purpose="independent fitting",seed=FIT_SEED,tasks=rows[:64]))

def population_manifest():
    fit=json.loads((OUT/"FIT.json").read_text())["tasks"]
    receipt=json.loads((OUT/"fit/VERIFIED.json").read_text())
    assert receipt["complete"] and {r["id"] for r in receipt["records"]}=={r["id"] for r in fit}
    eligible_success=0
    for task in fit:
        tid=task["id"]
        r=json.loads((OUT/"fit/reference"/(tid+".json")).read_text())
        p=json.loads((OUT/"fit/permanent"/(tid+".json")).read_text())
        if not all(e["execution_status"] in ("completed","policy_failure") and type(e["outcome"]) is bool for e in (r,p)):
            raise RuntimeError("unresolved fit record")
        eligible_success+=int(has_opportunity({"reference":r}) and r["outcome"])
    n=len(fit)
    prop=eligible_success/n
    z=1.2815515655446004
    lower=(prop+z*z/(2*n)-z*math.sqrt(prop*(1-prop)/n+z*z/(4*n*n)))/(1+z*z/n)
    used={r["id"] for r in fit}
    rest=[r for r in unused() if r["id"] not in used]
    random.Random(ASSIGN_SEED).shuffle(rest)
    n_eval=800
    cap=len(rest)-n_eval
    n_cal=min(cap,max(800,math.ceil(225/lower))) if lower>0 else cap
    cal,ev=rest[:n_cal],rest[n_cal:n_cal+n_eval]
    acquisition=cal+ev
    random.Random(ORDER_SEED).shuffle(acquisition)
    save(OUT/"SPLIT.json",dict(assignment_seed=ASSIGN_SEED,execution_seed=ORDER_SEED,
        fit_n=n,fit_successful_opportunities=eligible_success,fit_one_sided90_wilson_lower=lower,
        n_cal=n_cal,n_eval=n_eval,calibration_ids=[r["id"] for r in cal],evaluation_ids=[r["id"] for r in ev]))
    save(OUT/"ACQUISITION.json",dict(tasks=acquisition))
    frozen=dict(protocol="CURRENT_PROTOCOL.md",semantic_source_archive="FROZEN_SOURCE.tar.gz",
        alpha=.005,n_fit=n,n_cal=n_cal,n_evaluation=n_eval,fit_successful_opportunities=eligible_success,
        gate=json.loads((OUT/"GATE.json").read_text())["gate"],
        geometry=json.loads((OUT/"GEOMETRY.json").read_text())["cohort_tasks"],
        assignment_seed=ASSIGN_SEED,execution_seed=ORDER_SEED,formal_budget_USD=85,
        complete_fit_replay=receipt["n_native_actions_replayed"])
    save(OUT/"FINAL_FROZEN.json",frozen)
    archive=OUT/"FROZEN_ANALYSIS.tar.gz"
    if not archive.exists():
        scripts=Path(__file__).resolve().parent
        with tarfile.open(archive,"x:gz") as package:
            for name in ("formal_report.py","formal_validate.py","formal_manifest.py","return_analysis.py","compact_replay.py","collection_timing.py"):
                package.add(scripts/name,arcname=name)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["fit","population"])
    args=parser.parse_args()
    (fit_manifest if args.stage=="fit" else population_manifest)()
