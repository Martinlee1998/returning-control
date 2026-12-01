"""Fit the three frozen timing-secondary state heads, using only the verified pilot."""
from collections import Counter
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import sqlite3

import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.learned_return_20261201.extract import public_features
from scripts.timing_development_20261201.heads_score import features_at_probe, predict_model

FORMAL = Path("results/revision_20261130/interactive/formal_native_v1")
PILOT = Path("results/timing_return_20261201/runtime")
DESIGN = Path("results/learned_return_20261201/timing_pilot")
OUT = Path("results/timing_development_20261201/heads")
HEADS = {"P2":(2,"permanent"),"R2":(2,"reentry"),"P4":(4,"permanent")}
ROLES = ("base","expert")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, document):
    path.write_text(json.dumps(document,indent=2,allow_nan=False)+"\n",encoding="utf8")


def write_rows(path, data):
    with gzip.open(path,"wt",encoding="utf8") as f:
        for row in data:
            f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")


def receipt_key(call):
    return call["role"],call.get("physical_source","formal"),call["physical_id"]


def receipt_set(calls):
    return {receipt_key(c) for c in calls}


def costs(banks):
    counts = Counter(role for bank in banks for role,_,_ in bank)
    return {r:counts[r] for r in ROLES}


def formal_branch(row,arm):
    phase = "fit" if row["split"]=="fit" else "population"
    return read(FORMAL/phase/arm/f'{row["id"]}.json')


def prompt_at(ref,step):
    trace = ref["trace"][:step]
    initial = ref["initial_state"]["observation"]
    return {
        "initial_observation":initial,
        "your_task":initial.split("Your task is to:")[-1].strip(),
        "history":[{key:v[key] for key in ("action","observation")} for v in trace],
        "current_observation":trace[-1]["observation"],
        "current_menu":{str(i):a for i,a in enumerate(trace[-1]["admissible_commands"])},
    }


def readiness_screen(row,ref):
    if row["eligibility"]!="actionable_handback":
        assert row["score"] is None and row["eligibility"] in ("no_first_entry","first_expert_terminal")
        return "ineligible_at_1",receipt_set(ref["calls"])
    e = ref["entry"]
    label = "eligible_no_marker"
    paid_through = None
    for k in (1,2,4):
        step = e+k
        if step>len(ref["trace"]):
            break
        paid_through = step
        if ref["trace"][step-1]["native_done"]:
            break
        f = public_features(prompt_at(ref,step),"",0.0,False,0.0)
        if f["target_held"]==1 or f["goal_count"]==2 and f["confirmed_placed_count"]>0:
            label = f"ready_at_{k}"
            break
    assert paid_through is not None
    # If a precheckpoint attempt terminates the path, count that attempt. Otherwise
    # keep the executed prefix and the old mandatory k1 receiver probe.
    failed_before_k4 = label=="eligible_no_marker" and len(ref["trace"])<e+4
    if failed_before_k4:
        return label,receipt_set(ref["calls"])
    return label,receipt_set(
        c for c in ref["calls"] if c["step"]<paid_through or c["step"]==e+1 and c["role"]=="base"
    )


def actual_checkpoint(k, branches, ref, dbs):
    assert all(r["k"]==k for r in branches)
    risk = branches[0]["release_risk"]
    assert all(b["release_risk"]==risk for b in branches)
    e = ref["entry"]
    if risk is None:
        attempted = {receipt_key(c) for b in branches for c in b["calls"]
                     if b.get("release_probe_failure") and c["step"]==e+k and c["role"]=="base"}
        assert all(b.get("fallback_reason") for b in branches)
        return None,None,attempted
    step = e+k
    assert all(b["release_step"]==step for b in branches)
    prefix = [{x:s[x] for x in ("action","observation")} for s in ref["trace"][:step]]
    ref_calls = [receipt_key(c) for c in ref["calls"] if c["step"]<step]
    assert all([receipt_key(c) for c in b["calls"] if c["step"]<step]==ref_calls for b in branches)
    assert [c["step"] for c in ref["calls"] if c["role"]=="expert" and c["step"]<step]==list(range(e,step))
    probes = [[receipt_key(c) for c in b["calls"] if c["role"]=="base" and c["step"]==step] for b in branches]
    assert all(len(p)==1 and p==probes[0] for p in probes)
    role,source,identifier = probes[0][0]
    raw_role,messages,result = dbs[source].execute(
        "SELECT role,messages,result FROM calls WHERE id=?",(identifier,)
    ).fetchone()
    assert raw_role==role
    messages = json.loads(messages)
    assert [m["role"] for m in messages]==["system","user"]
    public = json.loads(messages[1]["content"])
    response = json.loads(result)
    assert public==prompt_at(ref,step)
    proposal = public["current_menu"][str(response["choice"])]
    for b in branches:
        assert [{x:s[x] for x in ("action","observation")} for s in b["trace"][:step]]==prefix
        assert b["trace"][step]["action"]==proposal
    values = features_at_probe(public,response)
    assert values["step"]==step and values["s"]==risk["score"] and bool(values["repeat"])==risk["repeat"]
    receipt = dict(step=step,source=source,physical_id=identifier,proposal=proposal)
    return values,receipt,{probes[0][0]}


def fit_and_export(X,y,weight):
    classes = np.unique(y)
    assert len(y)>0
    if len(classes)==1:
        constant = int(classes[0])
        return {"constant_probability":constant},np.repeat(constant,len(y))
    pipe = make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
                         VarianceThreshold(),StandardScaler(),LogisticRegression(C=.1,max_iter=1000))
    pipe.fit(X,y,logisticregression__sample_weight=weight)
    step = pipe.named_steps
    imputer, selector, scaler, lr = (step[k] for k in
        ("simpleimputer","variancethreshold","standardscaler","logisticregression"))
    result = {
        "medians":imputer.statistics_.tolist(),"indicator_indices":imputer.indicator_.features_.tolist(),
        "retained":selector.get_support(indices=True).tolist(),"means":scaler.mean_.tolist(),
        "scales":scaler.scale_.tolist(),"coefficients":lr.coef_[0].tolist(),
        "intercept":float(lr.intercept_[0]),
    }
    return result,pipe.predict_proba(X)[:,1]


def main():
    roster = read(DESIGN/"ROSTER.json")
    pilot_tasks = {r["id"]:r for r in roster["tasks"]}
    verified = read(PILOT/"VERIFIED.json")
    assert verified["complete"] and verified["tasks"]==96 and verified["rows"]==384
    pilot_checks = {(r["id"],c["k"],c["arm"]):c for r in verified["results"] for c in r["checks"]}
    with gzip.open(FORMAL/"FORMAL_TASKS.jsonl.gz","rt",encoding="utf8") as f:
        formal = list(map(json.loads,f))
    fit_rooms = {r["room"] for r in formal if r["split"]=="fit"}
    frame = [r for r in formal if r["room"] in fit_rooms]
    assert len(frame)==928 and len(pilot_tasks)==96 and set(pilot_tasks)<{r["id"] for r in frame}
    banks, public_rows, labels = {},{},{}
    strata = Counter()
    with ExitStack() as stack:
        dbs = {source:stack.enter_context(sqlite3.connect(f"file:{path/'physical.sqlite'}?mode=ro",uri=True))
               for source,path in (("formal",FORMAL),("pilot",PILOT))}
        for row in frame:
            i = row["id"]
            ref = formal_branch(row,"reference")
            stratum,screen = readiness_screen(row,ref)
            strata[stratum] += 1
            trigger = set()
            if row["split"]=="fit":
                p = formal_branch(row,"permanent")
                e = p["entry"]
                trigger = receipt_set(c for c in p["calls"] if e is None or c["step"]<e+8)
            banks[i] = { "screen":screen,"old_gate":trigger }
            if i not in pilot_tasks:
                continue
            design = pilot_tasks[i]
            assert design["stratum"]==stratum and design["population_weight"]==design["population_n"]/design["sample_n"]
            assert ref["outcome"]==row["arms"]["reference"]["won"]
            public_rows[i] = {"id":i,"checkpoints":{}}
            labels[i] = {"id":i,"stratum":stratum,"sampling_weight":design["population_weight"],
                         "reference_win":ref["outcome"],"heads":{}}
            physical = {}
            for name,(k,a) in HEADS.items():
                branch = read(PILOT/"records"/f"k{k}"/a/f"{i}.json")
                check = pilot_checks[i,k,a]
                logical = Counter(f'{c.get("physical_source","formal")}_{c["role"]}' for c in branch["calls"])
                assert (branch["outcome"],len(branch["trace"]),dict(logical)) == (
                    check["won"],check["steps"],check["logical_calls"])
                physical[name] = branch
            for k,names in ((2,("P2","R2")),(4,("P4",))):
                values,receipt,attempts = actual_checkpoint(k,[physical[n] for n in names],ref,dbs)
                public_rows[i]["checkpoints"][str(k)] = {"features":values,"probe":receipt}
                for n in names:
                    branch = physical[n]
                    reached = values is not None
                    labels[i]["heads"][n] = {
                        "native_win":branch["outcome"],"trainable":reached,
                        "target":int(ref["outcome"] and not branch["outcome"]) if reached else None,
                    }
                    whole = receipt_set(ref["calls"])|receipt_set(branch["calls"])
                    sufficient = receipt_set(ref["calls"])|attempts
                    if reached and ref["outcome"]:
                        sufficient |= receipt_set(branch["calls"])
                    assert sufficient<=whole
                    banks[i][f"{n}_full"] = whole
                    banks[i][f"{n}_sufficient"] = sufficient
    assert strata==roster["stratum_sizes"]
    assert costs(b["old_gate"] for b in banks.values())=={"base":866,"expert":62}
    columns = sorted(next(c["features"] for t in public_rows.values() for c in t["checkpoints"].values() if c["features"]))
    assert len(columns)==41
    output = {"feature_columns":columns,"models":{},"penalty_C":.1,
              "fit_input":"verified native pilot 96 only",
              "weights":"inverse stratum inclusion probability normalized to mean 1 among reached examples"}
    predictions = {i:{"id":i,"scores":{}} for i in pilot_tasks}
    fit_report = {}
    for n,(k,_) in HEADS.items():
        used = [i for i in pilot_tasks if labels[i]["heads"][n]["trainable"]]
        xs = [public_rows[i]["checkpoints"][str(k)]["features"] for i in used]
        assert all(set(v)==set(columns) for v in xs)
        vals = [[v[c] for c in columns] for v in xs]
        X = np.asarray(vals,dtype=float)
        y = np.asarray([labels[i]["heads"][n]["target"] for i in used])
        weight = np.asarray([labels[i]["sampling_weight"] for i in used])
        weight /= np.mean(weight)
        model,score = fit_and_export(X,y,weight)
        output["models"][n] = model
        recalculated = np.array([predict_model(v,model) for v in vals])
        assert np.allclose(recalculated,score,rtol=0,atol=1e-14)
        for i in pilot_tasks:
            predictions[i]["scores"][n] = None
        for i,p,w in zip(used,recalculated,weight,strict=True):
            predictions[i]["scores"][n] = float(p)
            labels[i]["heads"][n]["normalized_loss_weight"] = float(w)
        fit_report[n] = {"reached":len(used),"positive":int(y.sum()),"weight_mean":float(weight.mean()),
                         "weight_min":float(weight.min()),"weight_max":float(weight.max()),
                         "weight_effective_n":float(weight.sum()**2/(weight@weight)),
                         "maximum_prediction_export_error":float(np.max(np.abs(recalculated-score)))}
    cost_report = {}
    for n in HEADS:
        cost_report[n] = {}
        for mode in ("full","sufficient"):
            label = f"{n}_{mode}"
            charge = lambda b: b.get(label,set())
            gate = lambda b: b["old_gate"] if n=="R2" else set()
            cost_report[n][mode] = {
                "pilot_labels_and_features":costs(charge(b) for b in banks.values()),
                "plus_required_trigger":costs(charge(b)|gate(b) for b in banks.values()),
                "full_design_including_screen":costs(charge(b)|gate(b)|b["screen"] for b in banks.values()),
                "screen_plus_pilot_excluding_trigger":costs(charge(b)|b["screen"] for b in banks.values()),
                "trigger_increment_after_screen_and_pilot":costs(gate(b)-b["screen"]-charge(b) for b in banks.values()),
            }
    write(OUT/"HEADS.json",output)
    write(OUT/"FIT_REPORT.json",{"fit":fit_report,"readiness_frame_strata":strata,
                                 "readiness_screen_calls":costs(b["screen"] for b in banks.values()),
                                 "costs":cost_report,"new_api_calls":0})
    write_rows(OUT/"PILOT_FEATURES.jsonl.gz",public_rows.values())
    write_rows(OUT/"PILOT_LABELS.jsonl.gz",labels.values())
    write_rows(OUT/"PILOT_SCORES.jsonl.gz",predictions.values())
    write_rows(OUT/"TRAINING_RECEIPTS.jsonl.gz",
               ({"id":i,"local_unions":{k:sorted(v) for k,v in b.items()}} for i,b in banks.items()))
    print(fit_report)
    print(cost_report)


if __name__ == "__main__":
    main()
