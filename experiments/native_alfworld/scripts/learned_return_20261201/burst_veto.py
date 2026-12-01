"""Frozen, exact historical replay of one permanent veto at the old burst candidate."""
from collections import Counter, defaultdict
import gzip
import json
import math
import sqlite3

import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import apply_cutoff, gate_cutoff, model, read_gzip, room_intervals, summarize
from extract import ARMS, OUT, ROLES, SOURCE, public_features, role_sets

F, P, R = ARMS
V = "veto_reentry"
REFERENCE_DIRECT = "REF/minimal"
REFERENCE_CANONICAL = "REF/with_probe"
DEST = OUT.parent/"burst_veto"
DEPLOY_COUNTS = (800,5000,10000,20000)
FEATURES = (
    "s","repeat","choice_uncertainty","window_remaining","target_held","goal_count",
    "requires_processing","confirmed_processed_count","visible_takeable_target",
    "proposal_progress","steps_since_progress","public_progress_count",
)
POLICIES = {
    "P/P": (P,P,P),
    "V/P": (V,P,V),
    "V/V": (V,V,V),
    "P/V": (P,V,P),
    "V/Pmask": (V,P,P),
    "R/P": (R,P,R),
    "R/R": (R,R,R),
    "P/R": (P,R,P),
    "R/Pmask": (R,P,P),
}


def as_roles(values):
    return dict(zip(ROLES,values.tolist(),strict=True))


def union(*banks):
    return {role:set().union(*(v[role] for v in banks)) for role in ROLES}


def cost(banks):
    return np.array([len(banks[role]) for role in ROLES])


def read_branches(label):
    phase = "fit" if label["split"] == "fit" else "population"
    return {
        a:json.loads((SOURCE/phase/a/(label["id"]+".json")).read_text(encoding="utf8"))
        for a in ARMS
    }


def get_candidate(arms, db):
    p,r = arms[P],arms[R]
    trigger = r["reentry"]
    if trigger is None:
        assert (p["trace"],p["calls"],p["outcome"]) == (r["trace"],r["calls"],r["outcome"])
        return None,None
    entry = r["entry"]
    assert p["entry"] == entry and entry+2 <= trigger < entry+8
    assert p["initial_state"]["observation"] == r["initial_state"]["observation"]
    trace = r["trace"][:trigger]
    assert p["trace"][:trigger] == trace

    def prefix_calls(arm):
        return [c for c in arm["calls"] if c["step"]<trigger or c["step"]==trigger and c["role"]=="base"]

    p_prefix,r_prefix = prefix_calls(p),prefix_calls(r)
    assert p_prefix == r_prefix
    probe = r_prefix[-1]
    assert probe["role"] == "base" and probe["step"] == trigger
    role,msg,result = db.execute(
        "SELECT role,messages,result FROM calls WHERE id=?",(probe["physical_id"],)
    ).fetchone()
    messages, response = json.loads(msg),json.loads(result)
    assert role == "base" and [m["role"] for m in messages] == ["system","user"]
    public = json.loads(messages[1]["content"])
    assert public["initial_observation"] == r["initial_state"]["observation"]
    assert public["current_observation"] == trace[-1]["observation"]
    assert public["history"] == [{k:s[k] for k in ("action","observation")} for s in trace]
    assert public["current_menu"] == {str(i):a for i,a in enumerate(trace[-1]["admissible_commands"])}
    assert type(response["choice"]) is int and not response.get("parse_error")
    proposal = public["current_menu"][str(response["choice"])]
    assert proposal == p["trace"][trigger]["action"]
    prior_obs = [public["initial_observation"]]+[s["observation"] for s in trace[:-1]]
    repeat = any(x==public["current_observation"] and s["action"]==proposal
                 for x,s in zip(prior_obs,trace,strict=True))
    lp = response["generated_logprobs"]
    stop = min(response.get("choice_token_positions",[len(lp)]))
    lp = lp[:min(32,stop)]
    score = -sum(lp)/len(lp) if lp and all(map(math.isfinite,lp)) else None
    choice_lp = response["choice_token_logprobs"]
    uncertainty = 1-math.exp(sum(choice_lp)/len(choice_lp))
    signal = r["risk"]["reentry_signal"]
    assert signal["repeat"] == repeat and signal["score"] == score
    values = public_features(public,proposal,score,repeat,uncertainty)
    processing = [values[name] for name in ("requires_clean","requires_heat","requires_cool")]
    values["requires_processing"] = None if all(x is None for x in processing) else int(any(processing))
    values["window_remaining"] = entry+8-trigger
    receipt = {"entry":entry,"step":trigger,"physical_id":probe["physical_id"],
               "proposal":proposal,"values":dict(zip(FEATURES,[values[k] for k in FEATURES],strict=True))}
    return [values[k] for k in FEATURES],receipt


def screening_calls(p):
    entry = p["entry"]
    failed = (p.get("probe_failure") or {}).get("physical_id")
    if failed is not None:
        index = next(i for i,c in enumerate(p["calls"]) if c["physical_id"]==failed)
        return p["calls"][:index+1]
    return [c for c in p["calls"] if entry is None or c["step"] < entry+8]


def burst_summary(mask, buy, obs, branch_cost, reached):
    ref,p,r = obs.T
    candidate = mask&reached
    accepted = candidate&buy
    rejected = candidate&~buy
    rescue = ~p&r
    spoil = p&~r
    d = branch_cost[R]-branch_cost[P]
    return {
        "tasks":int(mask.sum()),"candidates":int(candidate.sum()),
        "native_positive":int((candidate&rescue).sum()),"native_negative":int((candidate&spoil).sum()),
        "native_neutral":int((candidate&~rescue&~spoil).sum()),
        "accept":int(accepted.sum()), "reject":int(rejected.sum()),
        "accepted_rescues":int((accepted&rescue).sum()),"accepted_spoils":int((accepted&spoil).sum()),
        "rejected_rescues":int((rejected&rescue).sum()),"avoided_spoils":int((rejected&spoil).sum()),
        "rejected_ref_win_rescues":int((rejected&rescue&ref).sum()),
        "avoided_ref_win_spoils":int((rejected&spoil&ref).sum()),
        "success_delta_vs_always_buy":int((rejected&spoil).sum()-(rejected&rescue).sum()),
        "expert_calls_saved_vs_always_buy":int(d[rejected,1].sum()),
        "receiver_calls_saved_vs_always_buy":int(d[rejected,0].sum()),
    }


def fit_trigger(features, utility):
    ridge = make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
                          VarianceThreshold(),StandardScaler(),Ridge(alpha=10))
    return ridge.fit(features,utility)


def fit_score(features, outcome, train, actionable):
    keep = train&actionable
    assert len(set(outcome[keep])) == 2
    clf = model("full_logistic")
    clf.fit(features[keep],outcome[keep])
    result = np.full(len(train),math.inf)
    result[actionable] = clf.predict_proba(features[actionable])[:,1]
    return [(float(x),) for x in result]


def projected(upfront, calibration, cal_n, deployment, test_n):
    base = upfront+800*calibration/cal_n
    rate = deployment/test_n
    return {str(n):as_roles(base+n*rate) for n in DEPLOY_COUNTS}


def contrast(one, two, cal_n, test_n):
    result = {}
    for role in ROLES:
        upfront_diff = (
            one["training_total"][role]-two["training_total"][role]
            + 800*(one["calibration_calls"][role]-two["calibration_calls"][role])/cal_n
        )
        saves = (two["calls"][role]-one["calls"][role])/test_n
        result[role] = {
            "upfront_premium":upfront_diff,"deployment_saving_per_task":saves,
            "break_even_tasks":math.ceil(max(0,upfront_diff)/saves) if saves>0 else None,
            "complete_delta":{str(n):upfront_diff-saves*n for n in DEPLOY_COUNTS},
        }
    return result


def main():
    rosters = json.loads((DEST/"ROSTERS.json").read_text(encoding="utf-8-sig"))
    burst_set = set(rosters["burst_train_ids"])
    hand_set = set(rosters["first_handback_train_ids"])
    labels = read_gzip(OUT/"LABELS_AND_COSTS.jsonl.gz")
    hand_features = {row["id"]:row.get("features",{}) for row in read_gzip(OUT/"PUBLIC_HISTORY.jsonl.gz")}
    with gzip.open(OUT/"SCORES_AND_BANDS.json.gz","rt",encoding="utf8") as f:
        saved = json.load(f)
    band_by_id = saved["bands_by_task"]
    assert len(burst_set) == 128 and len(hand_set) == 800 and not burst_set & hand_set
    assert burst_set | hand_set == {k for k,v in band_by_id.items() if v=="train"}
    assert len(labels) == len(hand_features) == len(band_by_id) == 1664
    n = len(labels)
    ids = [row["id"] for row in labels]
    burst_train = np.array([i in burst_set for i in ids])
    head_train = np.array([i in hand_set for i in ids])
    bands = np.array([str(band_by_id[i]) for i in ids])
    assess_all = bands!="train"
    actionable = np.array([r["eligibility"]=="actionable_handback" for r in labels])
    observations = np.array([[r["arms"][a]["won"] for a in ARMS] for r in labels])
    calls = {
        a:np.array([[t["arms"][a]["calls"].get(role,0) for role in ROLES] for t in labels])
        for a in ARMS
    }
    call_ids, gate_ids, stage_one, receipts = [],[],[],[]
    reached = np.zeros(n,dtype=bool)
    candidate_features = np.full((n,len(FEATURES)),np.nan)
    with sqlite3.connect(f"file:{SOURCE/'physical.sqlite'}?mode=ro",uri=True) as db:
        for i,row in enumerate(labels):
            arms = read_branches(row)
            features,receipt = get_candidate(arms,db)
            bank = {a:role_sets(arms[a]["calls"]) for a in ARMS}
            call_ids.append(bank)
            phase_fit = row["split"]=="fit"
            gate_ids.append(role_sets(screening_calls(arms[P])) if phase_fit else role_sets([]))
            allocation = role_sets([])
            if receipt:
                reached[i] = True
                candidate_features[i] = features
                receipt.update(id=ids[i],room=row["room"])
                receipts.append(receipt)
            if burst_train[i]:
                allocation = union(bank[P],bank[R]) if reached[i] else role_sets(screening_calls(arms[P]))
            stage_one.append(allocation)
    assert reached.sum()==912 and (actionable&reached).sum()==912
    assert as_roles(sum((cost(bank) for bank in gate_ids),np.zeros(2,dtype=int))) == {"base":866,"expert":62}
    assert sum(t["split"]=="fit" and j in burst_set for j,t in zip(ids,labels,strict=True)) == 7

    old_delta = observations[:,2].astype(int)-observations[:,1]
    expert_delta = (calls[R]-calls[P])[:,1]
    utility = old_delta-expert_delta/40
    eligible_train = burst_train&reached
    prediction = np.full(n,np.nan)
    if eligible_train.any():
        ridge = fit_trigger(candidate_features[eligible_train],utility[eligible_train])
        prediction[reached] = ridge.predict(candidate_features[reached])
    buy = prediction>0
    observations_v = np.stack([observations[:,0],observations[:,1],
                               np.where(buy,observations[:,2],observations[:,1])],axis=1)
    calls[V] = np.where(buy[:,None],calls[R],calls[P])
    chosen = [R if take else P for take in buy]
    unions = {a:np.stack([cost(union(b[F],b[a if a!=V else chosen[i]])) for i,b in enumerate(call_ids)])
              for a in (P,R,V)}
    train_cost = {a:unions[a][head_train].sum(axis=0) for a in (P,R,V)}
    stage_cost = sum((cost(bank) for bank in stage_one),np.zeros(2,dtype=int))
    columns = sorted(next(x for x in hand_features.values() if x))
    X = np.array([[hand_features[i].get(k) for k in columns] for i in ids],dtype=float)
    losses = {P:observations[:,0]&~observations[:,1],R:observations[:,0]&~observations[:,2],
              V:observations_v[:,0]&~observations_v[:,2]}
    scores = {a:fit_score(X,y,head_train,actionable) for a,y in losses.items()}

    def training_requirements(head, executor, cutoff):
        needs_veto = V in (head,executor,cutoff)
        needs_gate = needs_veto or R in (head,executor,cutoff)
        gate_add = np.zeros(2,dtype=int)
        if needs_gate:
            for i,(gate,arms) in enumerate(zip(gate_ids,call_ids,strict=True)):
                if not any(gate.values()):
                    continue
                pair = role_sets([])
                if head_train[i]:
                    pair = union(arms[F],arms[chosen[i] if head==V else head])
                present = union(pair,stage_one[i]) if needs_veto else pair
                gate_add += np.array([len(gate[role]-present[role]) for role in ROLES])
        return train_cost[head],stage_cost if needs_veto else np.zeros(2,dtype=int),gate_add

    result = {
        "native_endpoints":"unchanged REF/P/R labels; V chooses archived R or P permanently",
        "new_model_or_api_calls":0,"original_trigger_candidates":int(reached.sum()),
        "feature_columns":FEATURES,"first_handback_head_columns":columns,
        "counts":{"burst_train":int(burst_train.sum()),"burst_train_candidates":int(eligible_train.sum()),
                  "head_train":int(head_train.sum()),"head_train_actionable":int((head_train&actionable).sum()),
                  "assessment":int(assess_all.sum()),"assessment_actionable":int((assess_all&actionable).sum())},
        "head_positive_labels":{a:int((head_train&actionable&v).sum()) for a,v in losses.items()},
        "burst_screening_cost":as_roles(stage_cost),
        "raw_branch":{},"folds":[],"pooled":{},"room_intervals":{},
    }
    raw_splits = {"burst_train":burst_train,"head_train":head_train,
                  "assessment":assess_all,"all":np.ones(n,dtype=bool)}
    for split,mask in raw_splits.items():
        result["raw_branch"][split] = burst_summary(mask,buy,observations,calls,reached)
        result["raw_branch"][split]["accepted_rooms"] = len({
            t["room"] for t,selected in zip(labels,mask&buy,strict=True) if selected
        })
        result["raw_branch"][split]["branches"] = {
            a:{"wins":int((v&mask).sum()),"calls":as_roles(calls[a][mask].sum(axis=0))}
            for a,v in ((P,observations[:,1]),(R,observations[:,2]),(V,observations_v[:,2]))
        }

    candidate_labels = []
    for receipt,j in zip(receipts,np.flatnonzero(reached),strict=True):
        receipt.pop("room")
        receipt.update(prediction=float(prediction[j]),buy=bool(buy[j]))
        candidate_labels.append(dict(id=ids[j],native_delta=int(old_delta[j]),expert_delta=int(expert_delta[j]),
                                     room=labels[j]["room"],band=str(bands[j]),
                                     training_role="veto" if burst_train[j] else "head" if head_train[j] else None))
    for risk,subset in (("marginal",actionable),("conditional",actionable&observations[:,0])):
        pooled = defaultdict(list)
        room_data = defaultdict(list)
        for band in range(3):
            assess = bands==str(band)
            cal = assess_all&~assess
            cal_n,test_n = int(cal.sum()),int(assess.sum())
            local_calls = {a:v[assess] for a,v in calls.items()}
            fold = {"risk":risk,"band":band,"n_cal":cal_n,"n_assess":test_n,"policies":{}}
            local_states = {}
            admission = {}
            for name,(execute,head,calibrate) in POLICIES.items():
                cutoff,cut = gate_cutoff(scores[head],losses[calibrate],subset&cal)
                local_scores = [s for s,t in zip(scores[head],assess,strict=True) if t]
                mask = apply_cutoff(local_scores,cutoff,actionable[assess])
                outcome = observations if execute == R else observations_v
                sub_calls = dict(local_calls)
                if execute == V:
                    sub_calls[R] = local_calls[V]
                row,won,paid = summarize(mask,R if execute==V else execute,outcome[assess],
                                         actionable[assess],sub_calls)
                train_head,train_veto,gate = training_requirements(head,execute,calibrate)
                cal_bill = unions[calibrate][cal].sum(axis=0)
                row.update(cutoff=cut,coverage=row["admit"]/row["eligible"],
                           observed_risk=row["ref_losses"]/int((subset&assess).sum()),
                           head_training_calls=as_roles(train_head),veto_training_calls=as_roles(train_veto),
                           extra_prior_gate_training_calls=as_roles(gate),
                           training_total=as_roles(train_head+train_veto+gate),
                           calibration_calls=as_roles(cal_bill),
                           observed_complete_bill=as_roles(train_head+train_veto+gate+cal_bill+paid.sum(axis=0)),
                           projected_complete_bill=projected(train_head+train_veto+gate,cal_bill,cal_n,paid.sum(axis=0),test_n))
                if execute in (V,R):
                    admitted = np.zeros(n,dtype=bool)
                    admitted[assess] = mask
                    row["admitted_burst_details"] = burst_summary(admitted,buy if execute==V else reached,
                                                                  observations,calls,reached)
                local_states[name] = (won,paid)
                admission[name] = mask
                fold["policies"][name] = row
                pooled[name].append(row)
            vmask,rmask = admission["V/V"],admission["R/R"]
            fold["V_R_own_admission_overlap"] = {
                "both":int((vmask&rmask).sum()),"V_only":int((vmask&~rmask).sum()),
                "R_only":int((~vmask&rmask).sum()),"neither":int((~vmask&~rmask).sum()),
            }
            for ref_name in (REFERENCE_CANONICAL,REFERENCE_DIRECT):
                ref_paid = calls[F][assess].copy()
                if ref_name == REFERENCE_DIRECT:
                    ref_paid[:,0] -= actionable[assess]
                ref_row = dict(
                    n=test_n,eligible=int(actionable[assess].sum()),eligible_ref_wins=int((actionable&assess&observations[:,0]).sum()),
                    admit=0,wins=int(observations[assess,0].sum()),ref_losses=0,ref_failure_gains=0,
                    coverage=0,observed_risk=0,calls=as_roles(ref_paid.sum(axis=0)),
                    training_total=as_roles(np.zeros(2,dtype=int)),calibration_calls=as_roles(np.zeros(2,dtype=int)),
                    projected_complete_bill=projected(np.zeros(2),np.zeros(2),cal_n,ref_paid.sum(axis=0),test_n),
                )
                fold["policies"][ref_name] = ref_row
                pooled[ref_name].append(ref_row)
                local_states[ref_name] = observations[assess,0],ref_paid
            for name,row in fold["policies"].items():
                row["versus_P_own"] = contrast(row,fold["policies"]["P/P"],cal_n,test_n)
                row["versus_R_own"] = contrast(row,fold["policies"]["R/R"],cal_n,test_n)
            for a,b in (("P/P","V/V"),("P/P","V/Pmask"),("R/R","V/V"),("R/Pmask","V/Pmask")):
                aw,ac = local_states[a]
                bw,bc = local_states[b]
                rooms = [t["room"] for t,selected in zip(labels,assess,strict=True) if selected]
                for rr,rf,ao,bo,ca,cb in zip(rooms,observations[assess,0],aw,bw,ac,bc,strict=True):
                    room_data[a,b].append((rr,(int(rf),int(ao),int(bo),ca,cb)))
            result["folds"].append(fold)
        aggregate = {}
        for name, rows in pooled.items():
            row = {k:sum(r[k] for r in rows) for k,v in rows[0].items() if type(v) is int}
            row["coverage"] = row["admit"]/row["eligible"]
            row["observed_risk"] = row["ref_losses"]/row["eligible" if risk=="marginal" else "eligible_ref_wins"]
            training = np.array([rows[0]["training_total"][k] for k in ROLES])
            cal = np.array([sum(x["calibration_calls"][k] for x in rows) for k in ROLES])
            assert np.all(cal%2==0)
            deploy = np.array([sum(x["calls"][k] for x in rows) for k in ROLES])
            row.update(training_total=as_roles(training),calibration_calls=as_roles(cal//2),calls=as_roles(deploy),
                       projected_complete_bill=projected(training,cal//2,int(assess_all.sum()),deploy,row["n"]))
            for k in ("head_training_calls","veto_training_calls","extra_prior_gate_training_calls"):
                if k in rows[0]:
                    row[k] = rows[0][k]
            if "admitted_burst_details" in rows[0]:
                row["admitted_burst_details"] = {
                    key:sum(x["admitted_burst_details"][key] for x in rows)
                    for key in rows[0]["admitted_burst_details"]
                }
            aggregate[name] = row
        for name,row in aggregate.items():
            row["versus_P_own"] = contrast(row,aggregate["P/P"],int(assess_all.sum()),row["n"])
            row["versus_R_own"] = contrast(row,aggregate["R/R"],int(assess_all.sum()),row["n"])
        result["pooled"][risk] = aggregate
        result["room_intervals"][risk] = {
            f"{a} -> {b}":room_intervals(data,[a,b]) for (a,b),data in room_data.items()
        }
    (DEST/"RESULTS.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    with gzip.open(DEST/"CANDIDATES.jsonl.gz","wt",encoding="utf8") as f:
        for row in receipts:
            f.write(json.dumps(row,allow_nan=False)+"\n")
    with gzip.open(DEST/"CANDIDATE_LABELS.jsonl.gz","wt",encoding="utf8") as f:
        for row in candidate_labels:
            f.write(json.dumps(row,allow_nan=False)+"\n")
    with gzip.open(DEST/"FIRST_HANDBACK_SCORES.jsonl.gz","wt",encoding="utf8") as f:
        for j,tid in enumerate(ids):
            row = {"id":tid, "scores":{a:v[j][0] if actionable[j] else None for a,v in scores.items()}}
            f.write(json.dumps(row,allow_nan=False)+"\n")
    with gzip.open(DEST/"ACQUISITION_RECEIPTS.jsonl.gz","wt",encoding="utf8") as f:
        for j,tid in enumerate(ids):
            bank = dict(call_ids[j],veto_training=stage_one[j],old_trigger_fit=gate_ids[j])
            serial = {a:{k:sorted(v) for k,v in calls.items()} for a,calls in bank.items()}
            row = {"id":tid,"preexisting_branches_and_training_receipt_ids":serial,
                   "vetoed_reentry_selected_branch":chosen[j]}
            f.write(json.dumps(row,allow_nan=False)+"\n")
    print(result["counts"],result["raw_branch"]["assessment"],result["burst_screening_cost"])


if __name__=="__main__":
    main()
