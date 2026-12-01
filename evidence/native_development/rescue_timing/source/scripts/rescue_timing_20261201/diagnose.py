"""Diagnose existing timing branches without executing or splicing any trajectory."""
from collections import Counter, defaultdict
from contextlib import closing, ExitStack
import argparse
import gzip
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from scripts.timing_development_20261201.heads_score import features_at_probe

ROOT=Path("results/timing_development_20261201")
RUN=ROOT/"newledger"
FORMAL=Path("results/revision_20261130/interactive/formal_native_v1")
PILOT=Path("results/timing_return_20261201/runtime")
OUT=Path("results/rescue_timing_20261201/diagnostic")
ROLES=("base","expert")
ARMS=("REF","P1","R1","P2","R2","P4")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_rows(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return list(map(json.loads,f))


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def export_rows(path,rows):
    with gzip.open(path,"wt",encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")


def timed_branch(i,arm):
    return read(RUN/"records"/"k2"/arm/f"{i}.json")


def logical_identity(c):
    return c["physical_source"],c["role"],c["physical_id"]


def public_probe(branch,step,db,columns):
    probes=[c for c in branch["calls"] if c["step"]==step and c["role"]=="base"]
    if not probes:
        return None,None,"absorbed_after_one"
    assert len(probes)==1
    probe=probes[0]
    role,msg,response=db[probe["physical_source"]].execute(
        "SELECT role,messages,result FROM calls WHERE id=?",(probe["physical_id"],)
    ).fetchone()
    assert role=="base"
    payload=json.loads(msg)
    assert [m["role"] for m in payload]==["system","user"]
    public=json.loads(payload[1]["content"])
    response=json.loads(response)
    if response.get("status") not in ("ok","length") or type(response.get("choice")) is not int or response.get("parse_error"):
        return None,probe,"invalid_post_probe"
    lp=response["generated_logprobs"]
    stop=min(response.get("choice_token_positions",[len(lp)]))
    if not lp[:min(32,stop)]:
        return None,probe,"empty_post_score"
    trace=branch["trace"][:step]
    assert len(trace)==step
    assert public["history"]==[{k:t[k] for k in ("action","observation")} for t in trace]
    assert public["initial_observation"]==branch["initial_state"]["observation"]
    assert public["current_observation"]==trace[-1]["observation"]
    assert public["current_menu"]=={str(i):a for i,a in enumerate(trace[-1]["admissible_commands"])}
    features=features_at_probe(public,response)
    assert features.keys()==set(columns)
    return [features[k] for k in columns],probe,"available"


def extract_post_one():
    checked=read(RUN/"VERIFIED.json")
    assert checked["complete"] and checked["tasks"]==736 and checked["rows"]==2208
    numerical=load_rows(ROOT/"portable"/"PUBLIC_FEATURES.jsonl.gz")
    columns=read(ROOT/"portable"/"HEADS.json")["feature_columns"]
    assert len(columns)==41 and len(numerical)==736
    out=[]
    counter=Counter()
    with ExitStack() as stack:
        db={name:stack.enter_context(closing(sqlite3.connect(f"file:{path/'physical.sqlite'}?mode=ro",uri=True)))
            for name,path in (("formal",FORMAL),("pilot",PILOT),("development",RUN))}
        for row in numerical:
            i=row["id"]
            initial=row["checkpoint2"]
            p=timed_branch(i,"permanent")
            r=timed_branch(i,"reentry")
            assert p["release_step"]==r["release_step"]
            if initial is None:
                assert p["release_step"] is None
                counter["unavailable_release"]+=1
                out.append(dict(id=i,at_release=None,after_one=None,status="unavailable_release"))
                continue
            release=p["release_step"]
            assert release==p["entry"]+2 and initial[columns.index("step")]==release
            step=release+1
            assert p["trace"][:step]==r["trace"][:step] and len(p["trace"])>=step
            assert r["reentry"] is None or r["reentry"]>=step
            vector,probe,kind=public_probe(p,step,db,columns)
            if probe is not None:
                same=[c for c in r["calls"] if c["step"]==step and c["role"]=="base"]
                assert len(same)==1 and logical_identity(same[0])==logical_identity(probe)
            else:
                assert not any(c["step"]==step and c["role"]=="base" for c in r["calls"])
            counter[kind]+=1
            out.append(dict(id=i,at_release=initial,after_one=vector,status=kind,
                            release_step=release,post_step=step if probe else None))
    assert len(out)==736
    export_rows(OUT/"POST_ONE_PUBLIC.jsonl.gz",out)
    dump(OUT/"EXTRACTION.json",dict(counts=counter,feature_columns=columns,
         history="P2/R2 common public receiver proposal after exactly one native receiver action following k2 release"))
    print(dict(counter))


def w(row,a):
    return row["branches"][a]["won"]


def loss(row,a):
    return w(row,"REF") and not w(row,a)


def frozen_keys(scores,kind,arm,i):
    key=scores[i][kind][arm]
    return tuple(key) if key is not None else None


def fixed_score_tails(rows,scores):
    report={}
    for kind,arms in (("original",ARMS[1:]),("learned",("P2","R2","P4"))):
        report[kind]={}
        for arm in arms:
            report[kind][arm]={}
            for ref_only in (False,True):
                phases=[]
                for fold in range(3):
                    pairs=[(k,r["id"],r) for r in rows
                           if r["eligible"] and (k:=frozen_keys(scores,kind,arm,r["id"])) is not None]
                    groups={a:sorted((k,i,r) for k,i,r in pairs if (r["band"]==fold)==eval_group)
                            for a,eval_group in (("calibration",False),("assessment",True))}
                    n=sum(r["eligible"] and r["band"]!=fold and (not ref_only or w(r,"REF")) for r in rows)
                    rank=(n+1)//200
                    cal_loss=[k for k,_,r in groups["calibration"] if loss(r,arm)]
                    threshold=cal_loss[rank-1] if rank and rank<=len(cal_loss) else None
                    assess=groups["assessment"]
                    selected=[(k,i,r) for k,i,r in assess if rank and (threshold is None or k<threshold)]
                    view=[(k,i,r) for k,i,r in assess if not ref_only or w(r,"REF")]
                    first=next((k for k,_,r in view if loss(r,arm)),None)
                    phases.append(dict(band=fold,original_calibration_n=n,rank=rank,
                        finite_calibration_losses=len(cal_loss),calibration_threshold=threshold,
                        calibration_loss_ties=sum(k==threshold for k in cal_loss),
                        calibration_threshold_loss_ids=[i for k,i,r in groups["calibration"] if k==threshold and loss(r,arm)],
                        calibration_all_ties=sum(k==threshold for k,_,_ in groups["calibration"]),
                        assessment_all_ties=sum(k==threshold for k,_,_ in assess),
                        first_assessed_loss_key=first,
                        first_assessed_loss_ids=[i for k,i,r in view if k==first and loss(r,arm)],
                        assessment_before_first_loss=sum(first is None or k<first for k,_,_ in view),
                        assessment_first_loss_ties=sum(k==first for k,_,_ in view),
                        assessment_first_loss_position=min((j+1 for j,(k,_,_) in enumerate(view) if k==first),default=None),
                        accepted=len(selected),accepted_loss=sum(loss(r,arm) for _,_,r in selected),
                        accepted_ref_failure_gain=sum(not w(r,"REF") and w(r,arm) for _,_,r in selected)))
                report[kind][arm]["conditional" if ref_only else "marginal"]=phases
    return report


def run_oracle(rows,n_loss_allowed,arms):
    """Minimum native deployment expert bill for each exact observed win count."""
    n=len(rows)
    inf=10**7
    costs=np.full((n_loss_allowed+1,n+1),inf,dtype=np.int32)
    costs[0,0]=0
    for row in rows:
        options={}
        for a in arms:
            won=int(w(row,a))
            lost=int(row["eligible"] and loss(row,a))
            cost=row["branches"][a]["calls"]["expert"]
            options[won,lost]=min(cost,options.get((won,lost),inf))
        updated=np.full_like(costs,inf)
        for (won,lost),cost in options.items():
            if lost>n_loss_allowed:
                continue
            to=updated[lost:,won:]
            np.minimum(to,costs[:n_loss_allowed+1-lost,:n+1-won]+cost,out=to)
        costs=updated
    return np.min(costs,axis=0),inf


def gate_one(rows):
    n=len(rows)
    cap=3
    unavailable=10**7
    cost=np.full((2,cap+1,n+1),unavailable,dtype=np.int32)
    cost[0,0,0]=0
    for r in rows:
        nxt=np.full_like(cost,unavailable)
        for arm in ("REF","P2","R2"):
            win=int(w(r,arm))
            lost=int(r["eligible"] and loss(r,arm))
            rescue=arm=="R2" and w(r,"REF") and not w(r,"P2") and w(r,"R2")
            experts=r["branches"][arm]["calls"]["expert"]
            for prev in (0,1):
                result=nxt[int(prev or rescue),lost:,win:]
                incoming=cost[prev,:cap+1-lost,:n+1-win]+experts
                np.minimum(result,incoming,out=result)
        cost=nxt
    rescue_cost=cost[1].min(axis=0)
    budget=4546
    needed=470
    attainable=np.flatnonzero(rescue_cost<=budget)
    near=rescue_cost[needed:]
    return dict(
        menu=["REF","P2","R2"],maximum_REF_losses=cap,minimum_wins=needed,expert_operating_budget=budget,
        requires_at_least_one_R2_rescued_REF_win=True,maximum_wins_at_budget=int(attainable[-1]) if len(attainable) else None,
        minimum_operating_expert_for_target=int(near.min()) if np.any(near<unavailable) else None,
        passed=bool(np.any(near<=budget)),
        interpretation="Task-wise hindsight allocation of complete observed branches; fitting and calibration omitted."
    )


def oracle_summary(rows):
    all_menu=ARMS
    keep_k2=("REF","P2","R2")
    permanent=("REF","P1","P2","P4")
    report={}
    ref_wins=sum(w(r,"REF") for r in rows)
    reference_budgets={a:sum(r["branches"][a]["calls"]["expert"] for r in rows) for a in ("P4","R2","REF")}
    for allowed in (0,1,3):
        report[str(allowed)]={}
        for name,arms in (("observed_k2_menu",keep_k2),("observed_permanent_menu",permanent),("all_observed_timing_arms",all_menu)):
            cost,inf=run_oracle(rows,allowed,arms)
            # Include the original trigger bank when treating R as an available option.
            # If no R branch is purchased, a separately computed permanent menu needs no such charge.
            fee=62 if any(a in ("R1","R2") for a in arms) else 0
            finite=cost<inf
            front={}
            for a,budget in reference_budgets.items():
                options=np.flatnonzero(finite&(cost+fee<=budget))
                free=np.flatnonzero(finite&(cost<=budget))
                front[a]={"budget":budget,"maximum_wins_with_R_gate_charge":int(options[-1]) if len(options) else None,
                          "maximum_wins_without_fixed_charge":int(free[-1]) if len(free) else None}
            best=int(np.min(cost[ref_wins:]))
            report[str(allowed)][name]={"reference_wins":ref_wins,"minimum_deploy_expert_at_least_REF_wins":best,
                "minimum_expert_with_R_gate_if_menu_has_R":best+fee,"budget_frontier":front}
    return report


def loss_patterns(rows,raw):
    failed=[r for r in rows if loss(r,"R2")]
    groups=defaultdict(list)
    for r in failed:
        groups["spoiled_P2_win" if w(r,"P2") else "also_lost_by_P2"].append(r)
    result={}
    for name,subset in dict(groups,all_R2_ref_losses=failed).items():
        status=Counter()
        for t in subset:
            rec=raw[t["id"]]["branches"]["R2"]
            status["burst" if rec["reentry"] is not None else "no_burst"]+=1
            status[rec["execution_status"]]+=1
            status["horizon_40" if rec["native_steps"]==40 else "stopped_before_40"]+=1
        result[name]=dict(n=len(subset),rooms=len({r["room"] for r in subset}),
            families=Counter(r["family"] for r in subset),statuses=status,
            wins_in_other_retained_arms={a:sum(w(r,a) for r in subset) for a in ("P1","R1","P2","P4")})
    return result


def linear():
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
        VarianceThreshold(),StandardScaler(),LogisticRegression(C=.1,max_iter=1000))


def metrics(y,prob):
    first=float(prob[y].min()) if y.any() else None
    positive=int(y.sum())
    ap=roc=None
    if 0<positive<len(y):
        desc=np.argsort(-prob,kind="stable")
        ends=np.r_[np.flatnonzero(np.diff(prob[desc])),len(desc)-1]
        hits=np.cumsum(y[desc])[ends]
        ap=float(np.dot(np.diff(np.r_[0,hits])/positive,hits/(ends+1)))
        negatives=(ends+1)-hits
        # Earlier score groups are wins, same-score opposite labels receive half credit.
        hit_count=np.diff(np.r_[0,hits])
        neg_count=np.diff(np.r_[0,negatives])
        roc=float(np.dot(hit_count,len(y)-positive-negatives+.5*neg_count)/(positive*(len(y)-positive)))
    return dict(n=len(y),positives=positive,auroc=roc,average_precision=ap,
                before_first_positive=int(np.sum(prob<first)) if first is not None else len(prob),
                tie_at_first_positive=int(np.sum(prob==first)) if first is not None else 0)


def export_params(model):
    steps=model.named_steps
    imp=steps["simpleimputer"]
    variance=steps["variancethreshold"]
    scaler=steps["standardscaler"]
    lr=steps["logisticregression"]
    return dict(
        medians=imp.statistics_.tolist(),indicator_indices=imp.indicator_.features_.tolist(),
        retained=variance.get_support(indices=True).tolist(),means=scaler.mean_.tolist(),
        scales=scaler.scale_.tolist(),coefficients=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0]),
    )


def frozen_prediction(x,params):
    from scripts.timing_development_20261201.heads_score import predict_model

    return np.asarray([predict_model([None if np.isnan(v) else float(v) for v in row],params) for row in x])

def prediction_update(rows,post,frozen_models=None):
    cohort=[r for r in rows if post[r["id"]]["after_one"] is not None]
    x={view:np.asarray([post[r["id"]][view] for r in cohort],dtype=float) for view in ("at_release","after_one")}
    band=np.array([r["band"] for r in cohort])
    rwin=np.array([w(r,"REF") for r in cohort])
    targets={
        "ref_loss_R2":np.array([loss(r,"R2") for r in cohort]),
        "paired_R2_rescue":np.array([not w(r,"P2") and w(r,"R2") for r in cohort]),
    }
    evaluations={}
    bank={}
    predictions={r["id"]:{"id":r["id"],"predictions":{}} for r in cohort}
    for name,truth in targets.items():
        folds=[]
        bank[name]={}
        oof={view:np.full(len(truth),np.nan) for view in x}
        for k in range(3):
            assessment=band==k
            train=~assessment
            contrast={}
            bank[name][str(k)]={}
            for view,X in x.items():
                if frozen_models is not None:
                    params=frozen_models[name][str(k)][view]
                    probs=frozen_prediction(X[assessment],params)
                elif len(np.unique(truth[train]))<2:
                    params={"constant_probability":float(truth[train][0])}
                    probs=np.repeat(params["constant_probability"],int(assessment.sum()))
                else:
                    model=linear().fit(X[train],truth[train])
                    params=export_params(model)
                    probs=model.predict_proba(X[assessment])[:,1]
                bank[name][str(k)][view]=params
                oof[view][assessment]=probs
                contrast[view]={"all_matched":metrics(truth[assessment],probs),
                    "REF_win_only":metrics(truth[assessment&rwin],probs[rwin[assessment]])}
            folds.append(dict(band=k,n=int(assessment.sum()),positive=int(truth[assessment].sum()),scores=contrast))
        pooled={}
        for view,probs in oof.items():
            assert np.isfinite(probs).all()
            pooled[view]={"all_matched":metrics(truth,probs),"REF_win_only":metrics(truth[rwin],probs[rwin])}
        ap=lambda d:d["all_matched"]["average_precision"]
        lifts=[ap(f["scores"]["after_one"])-ap(f["scores"]["at_release"])
               if all(ap(v) is not None for v in f["scores"].values()) else None for f in folds]
        pooled_lift=ap(pooled["after_one"])-ap(pooled["at_release"])
        evaluations[name]=dict(folds=folds,pooled=pooled,pooled_AP_lift=pooled_lift,band_AP_lifts=lifts,
            bands_with_higher_AP=sum(x is not None and x>0 for x in lifts),
            gate_satisfied=pooled_lift>0 and sum(x is not None and x>0 for x in lifts)>=2)
        for j,r in enumerate(cohort):
            predictions[r["id"]]["predictions"][name]={view:float(prob[j]) for view,prob in oof.items()}
    return dict(matched_rows=len(cohort),matched_rooms=len({r["room"] for r in cohort}),heads=evaluations,
                gate_two_passed=any(x["gate_satisfied"] for x in evaluations.values())),predictions.values(),bank

def sampling_support(rows,post):
    quantities={
        "matched_after_one":lambda r:post[r["id"]]["after_one"] is not None,
        "R2_REF_win_losses":lambda r:loss(r,"R2"),
        "R2_REF_win_rescues":lambda r:w(r,"REF") and w(r,"R2") and not w(r,"P2"),
        "R2_REF_win_spoils":lambda r:w(r,"REF") and w(r,"P2") and not w(r,"R2"),
    }
    result={}
    for name,has in quantities.items():
        counts=[]
        for k in range(3):
            band=[r for r in rows if r["band"]==k]
            counts.append((len(band),sum(has(r) for r in band)))
        result[name]=dict(historical_populations_and_event_counts=counts,
            expected_from_60_per_band=sum(60*k/n for n,k in counts),
            probability_zero_from_split_SRS=math.prod(math.comb(n-k,60)/math.comb(n,60) for n,k in counts))
    return result


def require_equal(actual, expected):
    if isinstance(expected,dict):
        assert actual.keys()==expected.keys()
        for key in expected:
            require_equal(actual[key],expected[key])
    elif isinstance(expected,(list,tuple)):
        assert len(actual)==len(expected)
        for v,w in zip(actual,expected,strict=True):
            require_equal(v,w)
    elif type(expected) is float:
        assert math.isclose(actual,expected,rel_tol=1e-10,abs_tol=1e-12),(actual,expected)
    else:
        assert actual==expected,(actual,expected)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--extract-only",action="store_true")
    cli.add_argument("--replay",type=Path,help="Recompute and check the numerical diagnostic without the physical ledgers.")
    cli.add_argument("--archived-data",type=Path,default=ROOT/"analysis")
    cli.add_argument("--export-models",action="store_true",help="Reconstruct one fixed historical model set and verify it before saving coefficients for future NumPy-only replay.")
    args=cli.parse_args()
    if args.extract_only:
        OUT.mkdir(parents=True,exist_ok=True)
        extract_post_one()
        return
    packet=args.replay or OUT
    rows=load_rows(args.archived_data/"NATIVE_EVIDENCE.jsonl.gz")
    scores={r["id"]:r for r in load_rows(args.archived_data/"PUBLIC_SCORES.jsonl.gz")}
    post={r["id"]:r for r in load_rows(packet/"POST_ONE_PUBLIC.jsonl.gz")}
    if args.replay:
        status=load_rows(packet/"R2_STATUS.jsonl.gz")
    else:
        status=[]
        for r in load_rows(RUN/"portable"/"NATIVE_TIMING_TASKS.jsonl.gz"):
            b=r["branches"]["R2"]
            status.append(dict(id=r["id"],branches={"R2":{k:b[k] for k in ("reentry","execution_status","native_steps")}}))
    raw={r["id"]:r for r in status}
    assert len(rows)==len(scores)==len(raw)==len(post)==736
    assert sum(r["eligible"] for r in rows)==639 and sum(r["eligible"] and w(r,"REF") for r in rows)==373
    freeze_path=packet/"FROZEN_MODELS.json"
    if args.export_models:
        assert args.replay and not freeze_path.exists()
    frozen=read(freeze_path) if args.replay and not args.export_models else None
    incremental,predictions,bank=prediction_update(rows,post,frozen_models=frozen)
    support=gate_one(rows)
    output=dict(fixed_scores=fixed_score_tails(rows,scores),oracle=oracle_summary(rows),loss_patterns=loss_patterns(rows,raw),
                cross_room_update=incremental,gate_one=support,reference_sampling_support=sampling_support(rows,post),
                native_probe_authorization_gates_passed=support["passed"] and incremental["gate_two_passed"],
                new_native_runs=0,new_inference_calls=0)
    if args.replay:
        require_equal(output,read(packet/"RESULTS.json"))
        require_equal(list(predictions),load_rows(packet/"OOF_SCORES.jsonl.gz"))
        if args.export_models:
            dump(freeze_path,bank)
        print("Verified fixed ranks/ties, all 83 loss patterns, exact oracle and both cross-room feature comparisons.")
    else:
        export_rows(OUT/"R2_STATUS.jsonl.gz",status)
        export_rows(OUT/"OOF_SCORES.jsonl.gz",predictions)
        dump(OUT/"RESULTS.json",output)


if __name__=="__main__":
    main()
