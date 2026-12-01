"""Evaluate the frozen nested handback label budgets without native/model acquisition."""
from collections import defaultdict
import gzip
import importlib.util
import json
import math
import random

import numpy as np

from evaluate import ARMS, OUT, POLICIES, ROLES, apply_cutoff, gate_cutoff, model, read_gzip, room_intervals, summarize
from burst_veto import contrast, projected

F,P,R = ARMS
DEST = OUT.parent/"learning_budget"
BUDGETS = (64,128,256,512,928)


def acquisition_module():
    spec = importlib.util.spec_from_file_location("economical_acquisition",OUT.parent/"economical_acquisition.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def array(bill):
    return np.array([bill[role] for role in ROLES])


def fit_probabilities(X, ys, train, actionable):
    p = np.full(len(ys),math.inf)
    classes = np.unique(ys[train])
    if len(classes) == 1:
        p[actionable] = int(classes[0])
    else:
        learner = model("full_logistic")
        learner.fit(X[train],ys[train])
        p[actionable] = learner.predict_proba(X[actionable])[:,1]
    return [(float(v),) for v in p], len(classes)==1


def fold_aggregate(rows, schedule):
    first = rows[0]["schedules"][schedule]
    train = first["training_total"]
    n = sum(r["n"] for r in rows)
    cal_n = sum(r["n_cal"] for r in rows)
    cal = {role:sum(r["schedules"][schedule]["calibration_calls"][role] for r in rows) for role in ROLES}
    deploy = {role:sum(r["calls"][role] for r in rows) for role in ROLES}
    return {
        "n":n,"calibration_slots_across_three_folds":cal_n,"training_total":train,
        "calibration_calls":cal,"calls":deploy,
        "projected_complete_bill":projected(array(train),array(cal),cal_n,array(deploy),n),
    }


def main():
    econ = acquisition_module()
    labels = read_gzip(OUT/"LABELS_AND_COSTS.jsonl.gz")
    features_by_id = {r["id"]:r.get("features",{}) for r in read_gzip(OUT/"PUBLIC_HISTORY.jsonl.gz")}
    with gzip.open(OUT/"SCORES_AND_BANDS.json.gz","rt",encoding="utf8") as f:
        archived = json.load(f)
    old = json.loads((OUT/"DEVELOPMENT.json").read_text(encoding="utf8"))
    legacy_928 = {f["assessment_band"]:f["risks"] for f in old["folds"] if f["model"]=="full_logistic"}
    rosters = json.loads((DEST/"ROSTERS.json").read_text(encoding="utf-8-sig"))
    ordered = rosters["ordered_ids"]
    seed = rosters["seed"]
    ids = [r["id"] for r in labels]
    band_map = archived["bands_by_task"]
    bands = np.array([str(band_map[i]) for i in ids])
    anchored = sorted(r["id"] for r in labels if r["split"]=="fit")
    rest = sorted(set(ordered)-set(anchored))
    random.Random(seed).shuffle(rest)
    assert seed==202612010401 and len(anchored)==64 and ordered==anchored+rest
    assert set(ordered)=={i for i in ids if band_map[i]=="train"} and len(ordered)==928
    actionable = np.array([r["eligibility"]=="actionable_handback" for r in labels])
    observed = np.array([[r["arms"][a]["won"] for a in ARMS] for r in labels])
    losses = {a:observed[:,0]&~observed[:,j] for j,a in enumerate(ARMS) if j}
    calls = {a:np.stack([array({k:r["arms"][a]["calls"].get(k,0) for k in ROLES}) for r in labels])
             for a in ARMS}
    columns = sorted(next(v for v in features_by_id.values() if v))
    X = np.array([[features_by_id[i].get(c) for c in columns] for i in ids],dtype=float)
    all_results = {"new_calls":0,"budgets":{},"native_baselines":{}}
    all_scores = {i:{} for i in ids}
    held = bands!="train"
    for j,a in enumerate(ARMS):
        all_results["native_baselines"][a] = {
            "wins":int(observed[held,j].sum()),"calls":dict(zip(ROLES,calls[a][held].sum(0).tolist())),
            "ref_losses":int((observed[held,0]&~observed[held,j]).sum()),
        }
    for count in BUDGETS:
        allocated = set(ordered[:count])
        train = np.array([i in allocated for i in ids])
        trained = train&actionable
        heads, degenerate = {},{}
        for arm,y in losses.items():
            heads[arm],degenerate[arm] = fit_probabilities(X,y,trained,actionable)
            for i,v in zip(ids,heads[arm],strict=True):
                all_scores[i].setdefault(str(count),{})[arm] = v[0] if math.isfinite(v[0]) else None
            if count==928:
                expected = archived["scores_in_label_row_order"]["full_logistic"][arm]
                assert all(v==list(s) if v is not None else math.isinf(s[0])
                           for v,s in zip(expected,heads[arm],strict=True))
        order = {a:{i:s for i,s,t in zip(ids,head,actionable,strict=True) if t} for a,head in heads.items()}
        budget = {"learning_tasks":count,"actionable_training":int(trained.sum()),"degenerate":degenerate,
                  "positive_labels":{a:int((trained&v).sum()) for a,v in losses.items()},"folds":[],"pooled":{}}
        all_results["budgets"][str(count)] = budget
        price_cache = {
            (key,mode):econ.training("budget",score_arm,execute,cutoff,set(anchored),allocated,mode)
            for key,(execute,score_arm,cutoff) in POLICIES.items() for mode in ("full","sufficient")
        }
        for risk,subset in (("marginal",actionable),("conditional",actionable&observed[:,0])):
            pooled = defaultdict(list)
            room_data = defaultdict(list)
            schedules = ["full_pairs","ref_first"]+([] if risk=="conditional" else ["prefix_first"])
            for b in range(3):
                test = bands==str(b)
                cal = held&~test
                eval_ids = [i for i,t in zip(ids,test,strict=True) if t]
                cal_ids = [i for i,t in zip(ids,cal,strict=True) if t]
                test_rooms = [r["room"] for r,t in zip(labels,test,strict=True) if t]
                local_calls = {a:c[test] for a,c in calls.items()}
                states = {}
                fold = {"risk":risk,"band":b,"n_cal":len(cal_ids),"n_deploy":len(eval_ids),"policies":{}}
                for name,(execute,head,target) in POLICIES.items():
                    cut, cut_receipt = gate_cutoff(heads[head],losses[target],cal&subset)
                    local_score = [s for s,t in zip(heads[head],test,strict=True) if t]
                    admitted = apply_cutoff(local_score,cut,actionable[test])
                    row,won,paid = summarize(admitted,execute,observed[test],actionable[test],local_calls)
                    row.update(cutoff=cut_receipt,n_cal=len(cal_ids),coverage=row["admit"]/row["eligible"],
                               observed_risk=row["ref_losses"]/int((subset&test).sum()),schedules={})
                    states[name] = won,paid
                    if count==928:
                        expected = legacy_928[b][risk]
                        assert all(row[k]==expected["policies"][name][k] for k in ("admit","wins","ref_losses","calls"))
                    for schedule in schedules:
                        cal_receipt, stop = econ.scanned_cal(cal_ids,order[head],target,risk=="conditional",schedule)
                        assert cal_receipt["rank"]==cut_receipt["rank"]
                        assert stop==cut or stop is None and cut is not None and math.isinf(cut[0])
                        dep_replay = econ.apply(eval_ids,order[head],execute,stop,cal_receipt["rank"])
                        assert all(dep_replay[k]==row[k] for k in dep_replay)
                        training = price_cache[name,"full" if schedule=="full_pairs" else "sufficient"]
                        calibration = cal_receipt["calls"]
                        row["schedules"][schedule] = {
                            "training_total":training,"calibration_calls":calibration,"calibration_search":cal_receipt,
                            "actual_complete":econ.totals([training,calibration,row["calls"]]),
                            "projected_complete_bill":projected(array(training),array(calibration),len(cal_ids),
                                                               array(row["calls"]),len(eval_ids)),
                        }
                        if count==928 and schedule=="full_pairs":
                            prev = legacy_928[b][risk]["policies"][name]
                            assert calibration==prev["calibration_calls"] and row["schedules"][schedule]["actual_complete"]==prev["full_calls"]
                    fold["policies"][name] = row
                    pooled[name].append(row)
                for name,row in fold["policies"].items():
                    pw,pc = states["P/P"]
                    w,c = states[name]
                    for room,fw,v,u,a1,a2 in zip(test_rooms,observed[test,0],pw,w,pc,c,strict=True):
                        room_data[name].append((room,(int(fw),int(v),int(u),a1,a2)))
                    for schedule in schedules:
                        one = dict(row["schedules"][schedule],calls=row["calls"])
                        p = fold["policies"]["P/P"]
                        two = dict(p["schedules"][schedule],calls=p["calls"])
                        row["schedules"][schedule]["versus_P_own"] = contrast(one,two,len(cal_ids),len(eval_ids))
                budget["folds"].append(fold)
            pool = {}
            for name, rows in pooled.items():
                summary = {k:sum(r[k] for r in rows) for k,v in rows[0].items() if type(v) is int}
                summary["calls"] = econ.totals(r["calls"] for r in rows)
                summary["coverage"] = summary["admit"]/summary["eligible"]
                summary["observed_risk"] = summary["ref_losses"]/summary["eligible" if risk=="marginal" else "eligible_ref_wins"]
                summary["schedules"] = {s:fold_aggregate(rows,s) for s in schedules}
                summary["versus_P_own_room_sensitivity"] = room_intervals(room_data[name],["P/P",name])
                pool[name] = summary
            for row in pool.values():
                for name,s in row["schedules"].items():
                    p = pool["P/P"]["schedules"][name]
                    s["versus_P_own"] = contrast(s,p,s["calibration_slots_across_three_folds"],s["n"])
            budget["pooled"][risk] = pool

    (DEST/"RESULTS.json").write_text(json.dumps(all_results,indent=2,allow_nan=False)+"\n",encoding="utf8")
    with gzip.open(DEST/"FROZEN_SCORES.jsonl.gz","wt",encoding="utf8") as f:
        for i,scores in all_scores.items():
            f.write(json.dumps(dict(id=i,scores=scores),allow_nan=False)+"\n")
    print("Verified 928 exact score and policy matches. Wrote all 150 policy-fold-risk cells.")


if __name__=="__main__":
    main()
