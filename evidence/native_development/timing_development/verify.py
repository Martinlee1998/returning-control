"""Independent numerical replay of the verified 736-task timing development study."""
import argparse
from collections import Counter
import gzip
from itertools import combinations, product
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROLES=("base","expert")
ARMS=("P1","P2","R1","R2","P4","REF","Pprogress")
OLD={"REF":"reference","P1":"permanent","R1":"reentry"}
HEADS=("P2","R2","P4")
MIX=("P1","P2","P4","Pprogress","REF")
CROSS={"R2_at_P2_order":("R2","P2","R2"),
       "P2_at_R2_order":("P2","R2","P2"),
       "R2_at_P2_mask":("R2","P2","P2")}
SEED=202612010502


def records(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return list(map(json.loads,f))


def gz(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return json.load(f)


def js(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def by_id(rows):
    table={r["id"]:r for r in rows}
    assert len(table)==len(rows)
    return table


def check(actual,expected,where=()):
    if isinstance(expected,dict):
        for k,x in expected.items():
            check(actual[k],x,where+(k,))
    elif isinstance(expected,list):
        assert len(actual)==len(expected),where
        for i,(a,b) in enumerate(zip(actual,expected,strict=True)):
            check(a,b,where+(i,))
    elif type(expected) is float:
        assert math.isclose(actual,expected,rel_tol=1e-11,abs_tol=1e-13),(where,actual,expected)
    else:
        assert actual==expected,(where,actual,expected)


def tally(sets):
    c=Counter(item[0] for group in sets for item in group)
    return {r:c[r] for r in ROLES}


def sum_calls(costs):
    c=Counter()
    for table in costs:
        c.update(table)
    return {r:c[r] for r in ROLES}


def prob(x,m):
    if "constant_probability" in m:
        return m["constant_probability"]
    z=[u if u is not None else v for u,v in zip(x,m["medians"],strict=True)]
    z.extend(float(x[i] is None) for i in m["indicator_indices"])
    logit=m["intercept"]+math.fsum((z[i]-mean)*beta/sigma for i,mean,beta,sigma in
                  zip(m["retained"],m["means"],m["coefficients"],m["scales"],strict=True))
    return 1/(1+math.exp(-logit)) if logit>=0 else math.exp(logit)/(1+math.exp(logit))


def verify_heads(models,formal,training_frame,pilot):
    x=by_id(records(HERE/"PILOT_FEATURES.jsonl.gz"))
    y=by_id(records(HERE/"PILOT_LABELS.jsonl.gz"))
    s=by_id(records(HERE/"PILOT_SCORES.jsonl.gz"))
    p_rows=by_id(gz(pilot/"native_sample.json.gz"))
    p_design=gz(pilot/"public_design.json.gz")
    assert x.keys()==y.keys()==s.keys()==p_rows.keys()==p_design["sample"].keys() and len(x)==96
    assert set(training_frame)=={r[0] for r in p_design["frame"]}
    strata=dict(p_design["frame"])
    N=Counter(strata.values())
    n=Counter(strata[i] for i in x)
    columns=models["feature_columns"]
    assert len(columns)==len(set(columns))==41 and models["penalty_C"]==.1
    total=0
    for name in HEADS:
        selected=[]
        m=models["models"][name]
        for i in x:
            original=formal[i]["arms"]["reference"]["won"]
            c=p_rows[i]["branches"][name]
            available=c["release_step"] is not None
            v=x[i]["checkpoint"+name[1]]
            label=y[i]["heads"][name]
            assert y[i]["reference_win"]==original and label["native_win"]==c["won"]
            assert label["trainable"]==available==(v is not None)
            assert label["target"]==(int(original and not c["won"]) if available else None)
            assert y[i]["stratum"]==strata[i]
            check(y[i]["sampling_weight"],N[strata[i]]/n[strata[i]])
            if not available:
                assert s[i]["scores"][name] is None
                continue
            values=[v[k] for k in columns]
            check(prob(values,m),s[i]["scores"][name])
            selected.append((i,values))
        weights=np.array([N[strata[i]]/n[strata[i]] for i,_ in selected])
        for (i,_),w in zip(selected,weights/weights.mean(),strict=True):
            check(y[i]["heads"][name]["normalized_loss_weight"],float(w))
        arr=np.array([v for _,v in selected],dtype=float)
        missing=np.isnan(arr)
        med=[float(np.median(arr[~missing[:,j],j])) if (~missing[:,j]).any()
             else 0.0 for j in range(arr.shape[1])]
        check(med,m["medians"])
        check(np.flatnonzero(missing.any(axis=0)).tolist(),m["indicator_indices"])
        filled=np.where(missing,med,arr)
        expanded=np.concatenate((filled,missing[:,m["indicator_indices"]]),axis=1)
        kept=expanded[:,m["retained"]]
        assert np.flatnonzero(np.ptp(expanded,axis=0)>0).tolist()==m["retained"]
        check(kept.mean(axis=0).tolist(),m["means"])
        check(kept.std(axis=0).tolist(),m["scales"])
        total+=len(selected)
    assert total==252


def load(formal_file,pilot):
    formal=by_id(records(formal_file))
    raw=by_id(records(HERE/"NATIVE_EVIDENCE.jsonl.gz"))
    scores=by_id(records(HERE/"PUBLIC_SCORES.jsonl.gz"))
    features=by_id(records(HERE/"PUBLIC_FEATURES.jsonl.gz"))
    models=js(HERE/"HEADS.json")
    banks=records(HERE/"TRAINING_UNIONS.jsonl.gz")
    ids=js(HERE/"TRAINING_FRAME.json")
    assert len(banks)==len(ids)==len(set(ids))==928
    assert raw.keys()==scores.keys()==features.keys() and len(raw)==736
    fit={i for i,r in formal.items() if r["split"]=="fit"}
    assert len(fit)==64 and set(ids)==formal.keys()-raw.keys()
    assert fit=={i for i,b in zip(ids,banks,strict=True) if b["old_gate"]}
    withheld={r["room"] for r in raw.values()}
    assert len(withheld)==65 and not withheld&{formal[i]["room"] for i in ids}
    assert Counter(r["band"] for r in raw.values())=={0:245,1:246,2:245}
    verify_heads(models,formal,ids,pilot)
    total_features=0
    for i,t in raw.items():
        o=formal[i]
        f=features[i]
        old=scores[i]["original"]
        assert all(t[k]==o[k] for k in ("room","family"))
        assert t["original_eligibility"]==o["eligibility"]
        assert t["eligible"]==(o["score"] is not None)
        assert old["P1"]==old["R1"]==([int(o["score"]["repeat"]),o["score"]["score"]] if t["eligible"] else None)
        assert old["P2"]==old["R2"]
        for local,native in OLD.items():
            m=o["arms"][native]
            b=t["branches"][local]
            assert (b["won"],b["native_steps"],b["calls"])==(
                m["won"],m["native_actions"],{r:m["calls"].get(r,0) for r in ROLES})
        for h in HEADS:
            z=f["checkpoint"+h[1]]
            assert (z is None)==(old[h] is None)
            if z is None:
                assert scores[i]["learned"][h] is None
            else:
                assert [int(z[models["feature_columns"].index("repeat")]),z[models["feature_columns"].index("s")]]==old[h]
                check(prob(z,models["models"][h]),scores[i]["learned"][h][0])
                total_features+=1
        k=8
        for j in (1,2,4):
            v=f["readiness"].get(str(j))
            if v is not None and (v[0]==1 or v[1]==2 and v[2]>0):
                k=j
                break
        chosen="REF" if k==8 else f"P{k}"
        assert t["progress"]==k and t["branches"]["Pprogress"]==t["branches"][chosen]
        assert old["Pprogress"]==old.get(chosen)
        for b in t["branches"].values():
            b["receipts"]={tuple(q) for q in b["receipts"]}
        for key in ("diagnostics","prefixes"):
            t[key]={a:{tuple(q) for q in v} for a,v in t[key].items()}
        for arm,u in t["reject_calls"].items():
            later=(arm in ("P2","R2","P4") or arm=="Pprogress" and k in (2,4))
            v=dict(t["branches"]["REF"]["calls"])
            v["base"]+=len(t["diagnostics"][arm]) if later else 0
            assert u==v,(i,arm,u,v)
            assert t["diagnostics"][arm]<=t["prefixes"][arm]<=t["branches"][arm]["receipts"]
        assert t["diagnostics"]["P2"]==t["diagnostics"]["R2"]
        t["scores"]=scores[i]
    assert sum(t["eligible"] for t in raw.values())==639
    assert sum(t["eligible"] and t["branches"]["REF"]["won"] for t in raw.values())==373
    banks=[{k:{tuple(q) for q in v} for k,v in t.items()} for t in banks]
    return list(raw.values()),banks,total_features


def outcome(t,arm):
    return t["branches"][arm]["won"]


def score(t,system,head):
    x=t["scores"][system][head]
    return tuple(x) if x is not None else None


def make_state(t, arm, admitted, head=None):
    b=t["branches"][arm if head is None or admitted else "REF"]
    z=dict(b,admitted=admitted)
    if head is not None and not admitted:
        z.update(calls=t["reject_calls"][head],returned=False,probe_attempted=bool(t["diagnostics"][head]),
                 extra=t["reject_calls"][head]["base"]-b["calls"]["base"])
    return z


def summarize(pairs):
    count=Counter()
    branches=Counter()
    for t,b in pairs:
        truth=outcome(t,"REF")
        elig=t["eligible"]
        count.update(dict(wins=b["won"],ref_losses=truth and not b["won"],
            ref_failure_gains=not truth and b["won"],eligible=elig,eligible_ref_wins=elig and truth,
            returned=b["returned"],admitted=b["admitted"],native_steps=b["native_steps"],
            diagnostic_probes=b["probe_attempted"],extra_receiver_calls_on_rejection=b.get("extra",0)))
        branches[b["branch"]]+=1
    m,c=count["eligible"],count["eligible_ref_wins"]
    return dict(n=len(pairs),**count,calls=sum_calls(b["calls"] for _,b in pairs),
                executed_by_role=sum_calls(b["executed_by_role"] for _,b in pairs),branches=dict(branches),
                coverage=count["admitted"]/m if m else None,marginal_loss=count["ref_losses"]/m if m else None,
                conditional_loss=count["ref_losses"]/c if c else None)


def derive_rank(cal,system,head,target,risk):
    active=[t for t in cal if t["eligible"]]
    n=sum(risk=="marginal" or outcome(t,"REF") for t in active)
    ordered=sorted((score(t,system,head),t["id"],t) for t in active if score(t,system,head) is not None)
    losses=[(key,i) for key,i,t in ordered if outcome(t,"REF") and not outcome(t,target)]
    rank=(n+1)//200
    stop=losses[rank-1] if rank and len(losses)>=rank else None
    # Stop at the exact kth record for acquisition, then use only its score for strict admission.
    scanned=[(key,i,t) for key,i,t in ordered if rank and (stop is None or (key,i)<=stop)]
    visited={i for _,i,_ in scanned}
    alt={i for _,i,t in scanned if outcome(t,"REF")}
    return n,rank,stop[0] if stop else None,len(losses),visited,alt,min(rank,len(losses))


def acquisition(rows,head,target,mode,stop):
    n,k,bound,nlost,visited,alt,purchased=stop
    costs=[]
    for t in rows:
        i=t["id"]
        ref=t["branches"]["REF"]["receipts"]
        other=t["branches"][target]["receipts"]
        if mode=="full_pairs":
            chosen=ref|other
        elif mode=="ref_first":
            chosen=ref|(t["diagnostics"][head] if k and t["eligible"] and outcome(t,"REF") else set())
            if i in alt:
                chosen|=other
        else:
            assert mode=="prefix_first"
            chosen=t["prefixes"][head]|(ref if i in visited else set())|(other if i in alt else set())
        costs.append(chosen)
    return dict(eligible=n,rank=k,finite_losses=nlost,
        cutoff=list(bound) if bound is not None else "positive infinity" if k else "keep REF",
        reference_suffixes_opened=len(visited) if mode=="prefix_first" else len(rows),
        alternatives_opened=len(rows) if mode=="full_pairs" else len(alt),
        relevant_REF_losses_observed=purchased,calls=tally(costs))


def trained(banks,head,gate,mode,screen):
    keys=["old_gate"] if gate else []
    if head:
        keys.append(f'{head}_{"full" if mode=="full_pairs" else "sufficient"}')
        if screen:
            keys.append("screen")
    return tally(set().union(*(b.get(k,set()) for k in keys)) for b in banks)


def account(upfront,cal,dep,n_c,n_d):
    return dict(training_and_gate=upfront,calibration=cal,deployment=dep,
       actual_complete={r:upfront[r]+cal[r]+dep[r] for r in ROLES},
       rate_illustration_800_cal={str(n):{r:upfront[r]+800*cal[r]/n_c+n*dep[r]/n_d for r in ROLES}
                                  for n in (800,5000,10000,20000)})


def recheck_cells(rows,banks,gold):
    policies={system:dict({a:(a,a,a) for a in (HEADS if system=="learned" else
                      ("P1","R1","P2","R2","P4","Pprogress"))},**CROSS)
              for system in ("original","learned")}
    cells=accounts=0
    for system,family in gold.items():
        for risk,block in family.items():
            all_decisions={a:{} for a in policies[system]}
            for fold in block["folds"]:
                b=fold["band"]
                cal=[t for t in rows if t["band"]!=b]
                assess=[t for t in rows if t["band"]==b]
                assert (len(cal),len(assess))==(fold["n_cal"],fold["n_assess"])
                assert set(fold["policies"])==set(policies[system])
                for name,(execute,head,target) in policies[system].items():
                    truth=fold["policies"][name]
                    location=(system,risk,b,name)
                    stop=derive_rank(cal,system,head,target,risk)
                    n,k,bound,_,_,_,_=stop
                    decisions=[]
                    for t in assess:
                        order=score(t,system,head)
                        ok=bool(k and t["eligible"] and order is not None and (bound is None or order<bound))
                        state=make_state(t,execute,ok,head)
                        decisions.append((t,state))
                        all_decisions[name][t["id"]]=state
                    dep=summarize(decisions)
                    check(dep,truth["deployment"],location)
                    modes={"full_pairs","ref_first"}|({"prefix_first"} if risk=="marginal" else set())
                    assert set(truth["schedules"])==modes
                    for mode,reference in truth["schedules"].items():
                        cal_result=acquisition(cal,head,target,mode,stop)
                        check(cal_result,reference["calibration"],location+(mode,))
                        for scenario,expected in reference["accounts"].items():
                            learned=head if system=="learned" else None
                            need_gate=any(a.startswith("R") for a in (execute,target)) or learned=="R2"
                            fit=trained(banks,learned,need_gate,mode,scenario=="standalone_screened_pilot")
                            check(account(fit,cal_result["calls"],dep["calls"],len(cal),len(assess)),
                                  expected,location+(mode,scenario))
                            accounts+=1
                    cells+=1
            for name in all_decisions:
                check(summarize([(t,all_decisions[name][t["id"]]) for t in rows]),block["pooled"][name],(system,risk,name))
            assert all(all_decisions["P2"][i]["admitted"]==all_decisions["R2_at_P2_mask"][i]["admitted"]
                       for i in all_decisions["P2"])
    assert (cells,accounts)==(90,450)
    return cells,accounts


def pair_raw(rows,primary,baseline,expected):
    groups=Counter()
    names=("wins","receiver","expert","ref_losses","native_steps")
    pieces={}
    for t in rows:
        a,b=t["branches"][baseline],t["branches"][primary]
        flag=t["branches"]["REF"]["won"]
        d=np.array([1,int(b["won"])-int(a["won"]),b["calls"]["base"]-a["calls"]["base"],
            b["calls"]["expert"]-a["calls"]["expert"],int(flag and not b["won"])-int(flag and not a["won"]),
            b["native_steps"]-a["native_steps"]],dtype=np.int64)
        pieces.setdefault(t["room"],np.zeros_like(d))
        pieces[t["room"]]+=d
        groups["gains"]+=d[1]>0
        groups["losses"]+=d[1]<0
    order=sorted(pieces)
    vectors=np.stack([pieces[r] for r in order])
    summed=vectors.sum(axis=0)
    check(dict(zip(names,summed[1:].tolist())),expected["delta"])
    check(int(groups["gains"]),expected["gains"])
    check(int(groups["losses"]),expected["losses"])
    units=np.random.default_rng(SEED).multinomial(len(order),np.repeat(1/len(order),len(order)),size=5000)
    every=units@vectors
    quantiles=np.quantile(every[:,1:]/every[:,:1],[.025,.975],axis=0).T
    check(dict(zip(names,quantiles.tolist())),expected["room_bootstrap_95_per_task"])
    for i,r in enumerate(order):
        left=summed-vectors[i]
        loo=dict(zip(("n",*names),left.tolist()))
        check(expected["leave_one_room_out"][r],loo)
    fixed={"base":0,"expert":0} if baseline in ("R1","R2") else {"base":866,"expert":62}
    check({a:int(summed[i])+fixed[a] for i,a in ((2,"base"),(3,"expert"))},expected["full_role_delta"])
    full=every[:,1:]/every[:,:1]
    full[:,1]+=fixed["base"]/len(rows)
    full[:,2]+=fixed["expert"]/len(rows)
    check(dict(zip(names,np.quantile(full,[.025,.975],axis=0).T.tolist())),
          expected["room_bootstrap_95_full_per_task"])
    for i,r in enumerate(order):
        left=summed-vectors[i]
        check(int(left[2])+fixed["base"],expected["leave_one_room_out"][r]["full_receiver"])
        check(int(left[3])+fixed["expert"],expected["leave_one_room_out"][r]["full_expert"])


def pure_frontier(totals,n):
    raw={arm:{"wins":v["wins"]*n/736,
              "base":v["calls"]["base"]*n/736+(866 if arm in ("R1","R2") else 0),
              "expert":v["calls"]["expert"]*n/736+(62 if arm in ("R1","R2") else 0)}
         for arm,v in totals.items()}
    costs={a:n*v["calls"]["expert"]+(62*736 if a in ("R1","R2") else 0) for a,v in totals.items()}
    affordable=[a for a in MIX if costs[a]<=costs["R2"]]
    candidate=[a for a in MIX if costs["R2"]<=costs[a]]
    dominates=[a for a in candidate if totals["R2"]["wins"]>totals[a]["wins"]]
    return dict(complete_expected_counts=raw,affordable_permanents=affordable,
                permanents_R2_can_match_or_undercut=candidate,permanents_R2_dominates=dominates)


def best_mix(values,budget):
    menu=[]
    for i,v in enumerate(values):
        if v[2]<=budget+1e-10:
            menu.append((float(v[0]),-float(v[1]),-float(v[2]),i,i,0.))
    for i,j in combinations(range(len(values)),2):
        a,b=values[i],values[j]
        if min(a[2],b[2])+1e-10<budget<max(a[2],b[2])-1e-10:
            u=(budget-a[2])/(b[2]-a[2])
            v=(1-u)*a+u*b
            menu.append((float(v[0]),-float(v[1]),-float(v[2]),i,j,float(u)))
    if not menu:
        return None
    w,x,y,i,j,u=max(menu)
    return dict(first=MIX[i],second=MIX[j],weight_second=u,wins=w,base=-x,expert=-y)


def mixture(rows,gold):
    groups={}
    all_values=[]
    for t in rows:
        base=np.array([[int(t["branches"][a]["won"]),t["branches"][a]["calls"]["base"],
                        t["branches"][a]["calls"]["expert"]] for a in (*MIX,"R2")])
        groups.setdefault(t["room"],[]).append(base)
        all_values.append(base)
    sizes=np.array([len(v) for v in groups.values()])
    totals=np.stack([np.sum(v,axis=0) for v in groups.values()])
    sample=np.random.default_rng(SEED).multinomial(len(sizes),np.repeat(1/len(sizes),len(sizes)),size=5000)
    resamples=np.einsum("dr,rpc->dpc",sample,totals)/(sample@sizes)[:,None,None]
    means=np.mean(all_values,axis=0)
    for n,e in gold.items():
        n=int(n)
        r=means[-1]*n+np.array([0,866,62])
        computed=best_mix(means[:-1]*n,r[2])
        check(computed,e["best_permanent"])
        check(dict(zip(("wins","base","expert"),r.tolist())),e["R2"])
        check((r[0]-computed["wins"])/n,e["completion_rate_difference"])
        check(r[1]-computed["base"],e["receiver_calls_difference"])
        ds=[]
        for repl in resamples:
            opt=best_mix(repl[:-1]*n,repl[-1,2]*n+62)
            if opt:
                ds.append(repl[-1,0]-opt["wins"]/n)
        check(np.quantile(ds,[.025,.975]).tolist(),e["paired_resampled_95"])
        assert len(ds)==e["bootstrap_feasible_draws"]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--formal",type=Path,default=HERE.parent.parent/"native_interactive"/"FORMAL_TASKS.jsonl.gz")
    cli.add_argument("--pilot",type=Path,default=HERE.parent/"timing_pilot")
    args=cli.parse_args()
    rows,banks,scores_verified=load(args.formal,args.pilot)
    expected=gz(HERE/"EXPECTED.json.gz")
    gold=expected["analysis"]
    assert expected["collection"]["new_native_rows"]==2208
    assert sum(t["branches"][a]["native_steps"] for t in rows for a in HEADS)==expected["collection"]["verified_native_actions"]==57655
    assert trained(banks,None,True,"full_pairs",False)=={"base":866,"expert":62}
    totals={}
    for a in ARMS:
        totals[a]=summarize([(t,make_state(t,a,t["branches"][a]["returned"])) for t in rows])
        check(totals[a],gold["raw"][a],(a,))
    for n,d in gold["raw_frontier"].items():
        check(pure_frontier(totals,int(n)),d,("raw_frontier",n))
    assert len(gold["raw_by_family"])==6
    for name,expected in gold["raw_by_family"].items():
        group=[t for t in rows if t["family"]==name]
        for a in ARMS:
            check(summarize([(t,make_state(t,a,t["branches"][a]["returned"])) for t in group]),
                  expected[a],(name,a))
    patterns={"".join(map(str,b)):0 for b in product((0,1),repeat=3)}
    for t in rows:
        k="".join(str(int(outcome(t,a))) for a in ("REF","P2","R2"))
        patterns[k]+=1
    check(patterns,gold["raw_same_timing_triplets"]["counts"])
    for base in ("P4","P2","P1","Pprogress","REF","R1"):
        pair_raw(rows,"R2",base,gold["raw_pairs"][f"R2_minus_{base}"])
    cells,accounts=recheck_cells(rows,banks,gold["calibrated"])
    mixture(rows,js(HERE/"PERMANENT_MIXTURE.json"))
    print(json.dumps(dict(tasks=736,new_native_paths=2208,verified_scores=scores_verified,
                          pilot_predictions=252,calibrated_cells=cells,full_accounts=accounts,
                          room_bootstrap_draws=5000,mixture_horizons=5)))


if __name__=="__main__":
    main()
