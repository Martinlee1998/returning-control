"""Frozen offline comparison of learned and original first-handback scores."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from extract import ARMS, OUT, ROLES

F, P, R = ARMS
ABLATION = ["s", "repeat", "step", "choice_uncertainty"]
POLICIES = {"P/P": (P,P,P), "R/P": (R,P,R), "R/R": (R,R,R), "P/R": (P,R,P), "R/Pmask": (R,P,P)}


def read_gzip(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return list(map(json.loads,f))


def room_groups(labels):
    rooms = Counter(r["room"] for r in labels)
    fit_rooms = {r["room"] for r in labels if r["split"] == "fit"}
    weights = [0,0,0]
    bands = [set(),set(),set()]
    for room in sorted(rooms.keys()-fit_rooms,key=lambda r:(-rooms[r],r)):
        idx = min(range(3),key=lambda i:(weights[i],i))
        bands[idx].add(room)
        weights[idx] += rooms[room]
    return fit_rooms,bands


def summarize(accept, execution, observed, eligibility, calls):
    ref, p, r = observed.T
    comparator = p if execution == P else r
    won = np.where(accept,comparator,ref)
    loss = ref & ~won
    gain = ~ref & won
    paid = np.where(accept[:,None], calls[execution], calls[F])
    return {
        "n":len(won), "eligible":int(eligibility.sum()), "eligible_ref_wins":int((eligibility&ref).sum()),
        "admit":int(accept.sum()), "admit_ref_win":int((accept&ref).sum()),
        "wins":int(won.sum()), "ref_losses":int(loss.sum()), "ref_failure_gains":int(gain.sum()),
        "rescues_ref_win":int((accept&ref&~p&r).sum()), "spoils_ref_win":int((accept&ref&p&~r).sum()),
        "rescues_ref_failure":int((accept&~ref&~p&r).sum()), "spoils_ref_failure":int((accept&~ref&p&~r).sum()),
        "calls":dict(zip(ROLES,paid.sum(axis=0).tolist(),strict=True)),
        "saved_expert_refwin":int((calls[F]-paid)[ref,1].sum()),
        "saved_expert_reffail":int((calls[F]-paid)[~ref,1].sum()),
    }, won, paid


def gate_cutoff(scores, loss, eligible):
    n = int(sum(eligible))
    k = (n+1)//200
    sorted_loss = sorted(score for score, failed, use in zip(scores,loss,eligible,strict=True)
                         if failed and use)
    if k == 0:
        cutoff = None
    elif len(sorted_loss) < k:
        cutoff = (math.inf,) * len(scores[0])
    else:
        cutoff = sorted_loss[k-1]
    serial = cutoff if cutoff is None or math.isfinite(cutoff[0]) else "positive infinity"
    return cutoff,{"n":n,"rank":k,"losses":len(sorted_loss),"cutoff":serial}


def apply_cutoff(scores, cutoff, eligible):
    return np.array([bool(use and cutoff is not None and s < cutoff)
                     for use,s in zip(eligible,scores,strict=True)])


def get_auc(scores, loss, subset):
    a = loss[subset]
    if len(set(a)) < 2:
        return None
    keys = [s for use,s in zip(subset,scores,strict=True) if use]
    ranks = {k:i for i,k in enumerate(sorted(set(keys)))}
    return float(roc_auc_score(a,[ranks[k] for k in keys]))


def model(kind):
    prep = [SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),VarianceThreshold()]
    if kind == "forest":
        predictor = RandomForestClassifier(n_estimators=64,max_depth=3,min_samples_leaf=25,random_state=20261201)
    else:
        prep.append(StandardScaler())
        predictor = LogisticRegression(C=.1,max_iter=1000)
    return make_pipeline(*prep,predictor)


def room_intervals(records, arms, seed=20261201):
    groups = {}
    for room, data in records:
        vec = groups.setdefault(room,np.zeros(5))
        ref_out, p_out, r_out, p_cost, r_cost = data
        vec += [1,r_out-p_out, r_cost[0]-p_cost[0],r_cost[1]-p_cost[1],ref_out]
    arr = np.stack(list(groups.values()))
    weights = np.random.default_rng(seed).multinomial(len(arr),np.full(len(arr),1/len(arr)),size=5000)
    sample = weights@arr
    rates = sample[:,1:4]/sample[:,0,None]
    total = arr.sum(axis=0)
    largest = max(groups,key=lambda room:(abs(groups[room][1]),abs(groups[room][3]),room))
    after = total-groups[largest]
    positive = max(groups,key=lambda room:(groups[room][1],abs(groups[room][3]),room))
    after_positive = total-groups[positive]
    after_any = total[1:4]-arr[:,1:4]
    return {"contrast":arms,"rooms":len(groups),"tasks":int(total[0]),"difference":total[1:4].astype(int).tolist(),
            "per_task":(total[1:4]/total[0]).tolist(),"percentile_95":np.quantile(rates,[.025,.975],axis=0).T.tolist(),
            "largest_abs_win_contribution_room_removed":largest,
            "after_removal_difference":after[1:4].astype(int).tolist(),
            "after_removal_tasks":int(after[0]),
            "largest_positive_win_contribution_room_removed":positive,
            "after_positive_room_removal_difference":after_positive[1:4].astype(int).tolist(),
            "after_positive_room_removal_tasks":int(after_positive[0]),
            "leave_one_room_out_ranges":np.stack([after_any.min(axis=0),after_any.max(axis=0)],axis=1).astype(int).tolist()}


def paired_patterns(observed, pmask, rmask, calls):
    table = {}
    for (f,p,r), a,b, fc,pc,rc in zip(observed,pmask,rmask,calls[F],calls[P],calls[R],strict=True):
        key = f"{int(f)}{int(p)}{int(r)}"
        masks = "both" if a and b else "P_only" if a else "R_only" if b else "neither"
        cell = table.setdefault(key,{}).setdefault(masks,
            {"n":0,"p_wins":0,"r_wins":0,"p_base":0,"p_expert":0,"r_base":0,"r_expert":0})
        pb, pe = pc if a else fc
        rb, re = rc if b else fc
        delta = dict(n=1,p_wins=int(p if a else f),r_wins=int(r if b else f),
                     p_base=int(pb),p_expert=int(pe),r_base=int(rb),r_expert=int(re))
        for k,v in delta.items():
            cell[k] += v
    return table


def run(directory):
    feature_rows = {r["id"]:r for r in read_gzip(directory/"PUBLIC_HISTORY.jsonl.gz")}
    labels = read_gzip(directory/"LABELS_AND_COSTS.jsonl.gz")
    assert len(feature_rows) == len(labels) == 1664
    rooms, bands = room_groups(labels)
    train = np.array([r["room"] in rooms for r in labels])
    actionable = np.array([feature_rows[r["id"]]["decision"] is not None for r in labels])
    assert np.array_equal(actionable,[r["eligibility"] == "actionable_handback" for r in labels])
    wins = np.array([[t["arms"][a]["won"] for a in ARMS] for t in labels])
    losses = {P:wins[:,0]&~wins[:,1],R:wins[:,0]&~wins[:,2]}
    call = {a:np.array([[r["arms"][a]["calls"].get(role,0) for role in ROLES] for r in labels]) for a in ARMS}
    union = {a:np.array([[r["calibration_union_calls"][a][role] for role in ROLES] for r in labels]) for a in (P,R)}
    gate = np.array([[r["gate_cost"][role] for role in ROLES] for r in labels]).sum(axis=0)
    gate_increment = np.array([[r["gate_increment_with_reentry_training"][role] for role in ROLES] for r in labels]).sum(axis=0)
    train_labels = {a:union[a][train].sum(axis=0) for a in (P,R)}
    old_values = [feature_rows[l["id"]].get("features",{}) for l in labels]
    columns = sorted(next(d for d in old_values if d))
    specs = {"old":None,"full_logistic":columns,"confidence_logistic":ABLATION,"forest":columns}
    inputs = {k:np.array([[d.get(c) for c in cols] for d in old_values],dtype=float)
              for k,cols in specs.items() if cols}
    old = [(d["repeat"],d["s"]) if d else (0,math.inf) for d in old_values]
    report = {
        "versions":{"numpy":np.__version__,"sklearn":sklearn.__version__},"fit_room_count":len(rooms),
        "counts":{"fit":int(train.sum()),"fit_actionable":int(sum(train&actionable)),
                  "fit_ref_success_actionable":int(sum(train&actionable&wins[:,0]))},
        "feature_columns":columns,"gate_fit_calls":dict(zip(ROLES,gate.tolist(),strict=True)),
        "labels_in_train":{a:int(sum(loss&train&actionable)) for a,loss in losses.items()},
        "folds":[],"summaries":{},
    }
    comparisons = {}
    projection = {}
    assignments = {r["id"]: "train" if t else next(i for i,band in enumerate(bands) if r["room"] in band)
                   for r,t in zip(labels,train,strict=True)}
    score_rows = {}
    for kind,cols in specs.items():
        scores = {P:old,R:old}
        if cols:
            for target in (P,R):
                m = model(kind)
                m.fit(inputs[kind][train&actionable],losses[target][train&actionable])
                p = np.full(len(labels),math.inf)
                p[actionable] = m.predict_proba(inputs[kind][actionable])[:,1]
                scores[target] = [(float(v),) for v in p]
        score_rows[kind] = {a:[s if math.isfinite(s[0]) and all(map(math.isfinite,s)) else None for s in values]
                            for a,values in scores.items()}
        for i,band in enumerate(bands):
            assess = np.array([r["room"] in band for r in labels])
            cal = ~train & ~assess
            assert (train.astype(int)+cal+assess == 1).all()
            summary = {"model":kind,"assessment_band":i,"cal_tasks":int(cal.sum()),
                       "assess_tasks":int(assess.sum()),"assess_rooms":len(band),"risks":{}}
            for risk, subset in (("marginal",actionable),("conditional",actionable&wins[:,0])):
                observed, avail = wins[assess],actionable[assess]
                eval_costs = {a:c[assess] for a,c in call.items()}
                cuts = {}
                policies = {}
                masks = {}
                states = {}
                for name,(execute,head,calibrate) in POLICIES.items():
                    cutoff, receipt = gate_cutoff(scores[head],losses[calibrate],subset&cal)
                    assess_score = [s for present,s in zip(assess,scores[head],strict=True) if present]
                    masks[name] = apply_cutoff(assess_score,cutoff,avail)
                    result, w, paid = summarize(masks[name],execute,observed,avail,eval_costs)
                    cuts[name] = receipt
                    states[name] = w,paid
                    training = train_labels[head] if cols else np.zeros(2,dtype=int)
                    gate_needed = R in (execute,calibrate) or cols is not None and head == R
                    add_gate = np.zeros(2,dtype=int)
                    if gate_needed:
                        add_gate = gate if cols is None else gate_increment if head == R else np.zeros(2,dtype=int)
                    cal_cost = union[calibrate][cal].sum(axis=0)
                    deploy = paid.sum(axis=0)
                    full = training+add_gate+cal_cost+deploy
                    projected = training+add_gate+800*(cal_cost/cal.sum()+deploy/assess.sum())
                    def roles(values):
                        return dict(zip(ROLES,values.tolist(),strict=True))
                    saving = (eval_costs[F]-paid).sum(axis=0)
                    ordering_mask = avail if risk == "marginal" else avail & observed[:,0]
                    assess_loss = losses[execute][assess]
                    low_keys = [s for s,use,lost in zip(assess_score,ordering_mask,assess_loss,strict=True) if use and lost]
                    first_assessment_loss = min(low_keys) if low_keys else None
                    result.update(
                        train_calls=roles(training),gate_increment_calls=roles(add_gate),
                        calibration_calls=roles(cal_cost),full_calls=roles(full),projected_800_800_calls=roles(projected),
                        saved_calls_vs_ref=roles(saving),auc=get_auc(assess_score,assess_loss,ordering_mask),
                        first_assessment_loss_key=first_assessment_loss,
                        safe_before_first_assessment_loss=int(sum(use and (first_assessment_loss is None or s<first_assessment_loss)
                            for s,use in zip(assess_score,ordering_mask,strict=True))),
                        admitted_coverage=result["admit"]/result["eligible"],
                        observed_loss_rate=result["ref_losses"]/int(ordering_mask.sum()),
                    )
                    policies[name] = result
                summary["risks"][risk] = {"cutoffs":cuts,"policies":policies,"triplet_overlap":paired_patterns(
                    observed,masks["P/P"],masks["R/R"],eval_costs)}
                for name in ("R/R","R/P","R/Pmask","P/R"):
                    base_w,base_cost = states["P/P"]
                    w,cost = states[name]
                    key = (kind,risk,name)
                    pack = comparisons.setdefault(key,[])
                    for l,f,a,b,x,y in zip([l for yes,l in zip(assess,labels,strict=True) if yes],
                                          observed[:,0],base_w,w,base_cost,cost,strict=True):
                        pack.append((l["room"],(int(f),int(a),int(b),x,y)))
                    p0,p1 = policies["P/P"],policies[name]
                    diff = {role:p1["projected_800_800_calls"][role]-p0["projected_800_800_calls"][role] for role in ROLES}
                    premiums = {role:sum(p1[k][role]-p0[k][role] for k in ("train_calls","gate_increment_calls"))
                                +800*(p1["calibration_calls"][role]-p0["calibration_calls"][role])/cal.sum() for role in ROLES}
                    saving = {role:(p0["calls"][role]-p1["calls"][role])/assess.sum() for role in ROLES}
                    breakeven = {role:math.ceil(max(0,premiums[role])/saving[role]) if saving[role]>0 else None for role in ROLES}
                    projection.setdefault(key,[]).append({"full_800_800_delta":diff,"upfront_at_800_cal_delta":premiums,
                                                         "deploy_saving_per_task":saving,"break_even_tasks":breakeven})
            report["folds"].append(summary)
    for key,pack in comparisons.items():
        record = room_intervals(pack,["P/P",key[-1]])
        record["projected_per_fold"] = projection[key]
        report["summaries"][" ".join(key)] = record
    return report, assignments, score_rows


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,default=OUT)
    args = cli.parse_args()
    report,bands,scores = run(args.out)
    (args.out/"DEVELOPMENT.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    with gzip.open(args.out/"SCORES_AND_BANDS.json.gz","wt",encoding="utf8") as f:
        json.dump({"bands_by_task":bands,"scores_in_label_row_order":scores},f,allow_nan=False)
    print(f"wrote {len(report['folds'])} model-fold records")


if __name__ == "__main__":
    main()
