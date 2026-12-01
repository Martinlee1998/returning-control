"""Numerical replay of the 96-task development pilot. Python 3.10+ and NumPy."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import random
import numpy as np

HERE=Path(__file__).resolve().parent
P=("P1","P2","P4","REF","Pprogress")
R=("R1","R2","R4","REF","Rprogress")
ROLES=("base","expert")
HORIZONS=(800,5000,10000,20000)
ANCHORS={"REF":"reference","P1":"permanent","R1":"reentry"}
QUOTAS={"ready_at_1":20,"ready_at_2":24,"ready_at_4":24,"eligible_no_marker":20,"ineligible_at_1":8}

def packed(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return json.load(f)

def lines(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return list(map(json.loads,f))

def check(a,b,where="result"):
    if isinstance(b,dict):
        assert a.keys()==b.keys(), (where,a.keys()^b.keys())
        for k,v in b.items():
            check(a[k],v,f"{where}.{k}")
    elif isinstance(b,list):
        assert len(a)==len(b),where
        for n,(v,w) in enumerate(zip(a,b)):
            check(v,w,f"{where}[{n}]")
    elif isinstance(b,(int,float)):
        assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-11),(where,a,b)
    else:
        assert a==b,(where,a,b)

class Sample:
    def __init__(self,ids,frame,old):
        self.ids=ids
        self.rooms=np.array([old[i]["room"] for i in ids])
        groups=np.array([frame[i] for i in ids])
        self.groups=[np.flatnonzero(groups==s) for s in sorted(QUOTAS)]
        sizes=Counter(frame.values())
        self.weights=np.array([sizes[s]/QUOTAS[s] for s in groups])
        self.draws=np.zeros((4000,len(ids)))
        rng=np.random.default_rng(202612010202)
        for g in self.groups:
            n=len(g)
            self.draws[:,g]=rng.multinomial(n,[1/n]*n,size=4000)*self.weights[g]
        self.delete={}
        for room in sorted(set(self.rooms)):
            w=self.weights.copy()
            w[self.rooms==room]=0
            if all(w[g].sum() for g in self.groups):
                for g in self.groups:
                    w[g]*=self.weights[g].sum()/w[g].sum()
                self.delete[room]=w

    def mean(self,x):
        return (self.weights@x)/928

    def estimate(self,values,denom=None):
        d=np.ones(len(values)) if denom is None else denom
        total=self.weights@d
        point=self.weights@values/total
        errors=values-point*d
        variance=0
        for g in self.groups:
            N,n=self.weights[g].sum(),len(g)
            variance+=(N/total)**2*(1-n/N)*np.var(errors[g],ddof=1)/n
        den=self.draws@d
        keep=den>0
        iv=np.quantile((self.draws@values)[keep]/den[keep],[.025,.975])
        return dict(estimate=point,finite_population_se=math.sqrt(variance),paired_stratified_percentile95=iv.tolist())

def k_for(stratum):
    return int(stratum[-1]) if stratum.startswith("ready_at_") else 8

def ridge(x,m):
    imputed=[v if v is not None else m["imputer_median"][j] for j,v in enumerate(x)]
    imputed.extend(float(x[j] is None) for j in m["missing_indicator_columns"])
    terms=[(imputed[j]-mean)/sd*c for j,mean,sd,c in zip(m["retained_columns"],m["scaler_mean"],
           m["scaler_scale"],m["ridge_coefficients"],strict=True)]
    return m["ridge_intercept"]+math.fsum(terms)

def veto_fit(rows):
    costs={}
    for label in ("trigger","veto_screen_and_labels","union","incremental_veto_over_trigger"):
        c=Counter()
        for t in rows:
            banks=t["unique_local_receipts"]
            for role in ROLES:
                g=set(banks["old_trigger_fit"][role])
                v=set(banks["veto_training"][role])
                c[role]+=len({"trigger":g,"veto_screen_and_labels":v,"union":v|g,"incremental_veto_over_trigger":v-g}[label])
        costs[label]=dict(c)
    return costs

def extract(sample,design,old,public,receipt,model):
    count=Counter()
    fallback=Counter()
    distinct=Counter()
    actions=0
    rows=[]
    for task in sample:
        i=task["id"]
        source=old[i]
        policy={}
        for p,arm in ANCHORS.items():
            branch=source["arms"][arm]
            a=task["anchors"][p]
            union=source["calibration_union_calls"][arm] if p!="REF" else branch["calls"]
            policy[p]=dict(won=int(branch["won"]),steps=branch["native_actions"],release=a["actual_release"],
                   burst=int(branch["reentry"] is not None),**{r:branch["calls"].get(r,0) for r in ROLES},
                   **{"exec_"+r:a["executed"].get(r,0) for r in ROLES},**{"union_"+r:union.get(r,0) for r in ROLES})
        ref=task["reference_receipts"]
        for role in ROLES:
            assert len(ref.get("formal_"+role,[]))==policy["REF"][role]
        all_task_keys={}
        for name,b in task["branches"].items():
            k=int(name[-1])
            probed=public[i]["probes"][str(k)] is not None
            assert (b["release_step"] is not None)==probed
            if probed:
                repeat,s=public[i]["probes"][str(k)]
                assert type(repeat) is bool and math.isfinite(s) and b["release_step"]==source["entry"]+k
            else:
                assert b["fallback"] and b["won"]==bool(policy["REF"]["won"])
            if b["reentry"] is not None:
                assert probed and name.startswith("R") and b["release_step"]<b["reentry"]<source["entry"]+8
            call=b["receipts"]
            stats=dict(won=int(b["won"]),steps=b["steps"],release=k if probed else policy["REF"]["release"],
                       burst=int(b["reentry"] is not None))
            actions+=b["steps"]
            if b["fallback"]:
                fallback[b["fallback"]]+=1
            assert sum(b["executed"].values())==b["steps"]<=40
            for cat,items in call.items():
                count[cat]+=len(items)
                all_task_keys.setdefault(cat,set()).update(items)
            for role in ROLES:
                keys=["formal_"+role,"pilot_"+role]
                stats[role]=sum(len(call.get(key,[])) for key in keys)
                stats["union_"+role]=sum(len(set(call.get(key,[]))|set(ref.get(key,[]))) for key in keys)
                stats["exec_"+role]=b["executed"].get(role,0)
            policy[name]=stats
        for cat,keys in all_task_keys.items():
            distinct[cat]+=len(keys)
        k=k_for(design[i])
        for side in ("P","R"):
            policy[side+"progress"]=policy["REF" if k==8 else side+str(k)]
        for j in (1,2,4):
            x=public[i]["veto_features"][str(j)]
            assert (x is not None)==bool(policy[f"R{j}"]["burst"])
            accept=x is not None and ridge(x,model)>model["buy_threshold_strict_lower_bound"]
            policy[f"V{j}"]=policy[("R" if accept else "P")+str(j)]
        policy["Vprogress"]=policy["REF" if k==8 else "V"+str(k)]
        rows.append(policy)
    assert sum(len(t["branches"]) for t in sample)==receipt["native_validation"]["rows"]==384
    assert actions==receipt["native_validation"]["native_steps"]==9986
    assert dict(count)==receipt["logical_by_source_role"] and dict(fallback)==receipt["fallback_counts"]
    # The task-local sets count cross-task sharing separately. Provider dispatches are global.
    assert all(distinct[k]>=n for k,n in receipt["distinct"].items())
    for r,n in receipt["native_validation"]["ledger_rows_by_role"].items():
        assert n==receipt["acquisition"][r]["requests_with_dispatch_artifact"]==receipt["distinct"]["pilot_"+r]
        assert distinct["pilot_"+r]==n
    amounts=receipt["settled_dispatch_nanodollars"]
    assert len(amounts)==receipt["acquisition"]["expert"]["requests_with_dispatch_artifact"]
    assert all(type(x) is int and x>=0 for x in amounts)
    assert math.isclose(sum(amounts)*1e-9,receipt["native_validation"]["api_known_usd"],abs_tol=1e-15)
    assert receipt["native_validation"]["api_unknown_reservations"]==0
    return {p:{k:np.array([s[p][k] for s in rows]) for k in rows[0][p]} for p in rows[0]}

def raw_analysis(d,ar,eligible,fit):
    policies=tuple(dict.fromkeys(P+R))
    ref=ar["REF"]["won"]
    out={}
    for p in policies:
        b=ar[p]
        loss=ref*(1-b["won"])
        out[p]=dict(completion=d.estimate(b["won"]),eligible_harm=d.estimate(loss*eligible,eligible),
            eligible_ref_win_harm=d.estimate(loss*eligible,eligible*ref),gains_on_ref_failures=d.estimate(b["won"]*(1-ref)),
            sample_wins=int(sum(b["won"])),ref_losses=int(sum(loss*eligible)),release={str(k):int(sum(b["release"]==k)) for k in (0,1,2,4,8)},
            reentries=int(sum(b["burst"])),roles={r:[d.estimate(b[r]),d.estimate(b["exec_"+r]),
                    d.estimate(b["union_"+r]) if p!="REF" else None] for r in ROLES})
    pairs={}
    for aa,bb in ((R,P),(P,P),(R,R)):
        for a in aa:
            for b in bb:
                na,nb=ar[a],ar[b]
                delta=na["won"]-nb["won"]
                rescue=(delta==1)&(ref==1)
                same=(na["release"]>0)&(na["release"]==nb["release"])
                premium=(int(a.startswith("R") and a!="REF")-int(b.startswith("R") and b!="REF"))
                pairs[f"{a}_vs_{b}"]=dict(completion=d.estimate(delta),gain=int(sum(delta==1)),loss=int(sum(delta==-1)),
                    rescue=int(sum(rescue)),spoil=int(sum((delta==-1)&(ref==1))),rescue_rooms=len(set(d.rooms[rescue&same])),
                    cost={r:{str(n):premium*fit[r]+n*d.mean(na[r]-nb[r]) for n in HORIZONS} for r in ROLES})
    return out,pairs

def frontier(d,ar,fit):
    out={}
    for n in HORIZONS:
        means={p:d.mean(ar[p]["won"]) for p in P}
        charges={p:d.mean(ar[p]["expert"])*n for p in P}
        permanent=[p for p in P if not any(charges[q]<=charges[p]+1e-9 and means[q]>=means[p]-1e-12
                    and (charges[q]<charges[p]-1e-9 or means[q]>means[p]+1e-12) for q in P)]
        passed=[]
        reversals={}
        for candidate,baseline in zip(R,P,strict=True):
            if candidate=="REF":
                continue
            a=ar[candidate]
            ref=ar["REF"]["won"]
            net=(a["won"]-ar[baseline]["won"])*ref
            same=(a["release"]>0)&(a["release"]==ar[baseline]["release"])
            positive_rooms=set(d.rooms[(net==1)&same])
            def qualifies(w):
                attainable=[]
                dominates=False
                for p in P:
                    b=ar[p]
                    money=fit["expert"]+n*(w@(a["expert"]-b["expert"]))/928
                    gain=w@(a["won"]-b["won"])
                    earlier=((a["release"]>0)&(b["release"]>a["release"]))
                    if money>=-1e-9:
                        attainable.append(gain>0)
                    if money<=1e-9 and gain>0 and w@earlier>0:
                        dominates=True
                return bool(attainable and all(attainable) and dominates and w@net>0)
            if len(positive_rooms)>=2 and qualifies(d.weights):
                passed.append(candidate)
            reversals[candidate]=[room for room,w in d.delete.items() if not qualifies(w)]
        out[str(n)]=dict(permanent=permanent,passed=passed,reversals=reversals)
    return out

def anchored(design,sample_ids,old,ar):
    ids=list(design)
    n=len(ids)
    known=np.array([k_for(design[i]) in (1,8) for i in ids])
    eligible=np.array([old[i]["eligibility"]=="actionable_handback" for i in ids])
    target_won=np.array([old[i]["arms"]["reference"]["won"] for i in ids])
    assert sum(known)==783 and sum(eligible)==884 and sum(eligible*target_won)==423
    pos={i:j for j,i in enumerate(sample_ids)}
    rng=np.random.default_rng(202612010203)
    groups=[]
    for k in (2,4):
        idx=[j for j,i in enumerate(ids) if k_for(design[i])==k and i in pos]
        N=sum(k_for(design[i])==k for i in ids)
        assert len(idx)==24
        groups.append((idx,N,rng.multinomial(24,[1/24]*24,size=4000)))
    def estimate(x,den=928,exact=False):
        if exact:
            return dict(estimate=x.sum()/den,finite_population_se=0.)
        fixed=x[known].sum()
        total=fixed
        v=0.
        boot=np.full(4000,fixed)
        for idx,N,weights in groups:
            y=x[idx]
            total+=N*y.mean()
            v+=(N/den)**2*(1-len(y)/N)*np.var(y,ddof=1)/len(y)
            boot+=(weights@y)*(N/len(y))
        return dict(estimate=total/den,finite_population_se=math.sqrt(v),
                    paired_stratified_percentile95=np.quantile(boot/den,[.025,.975]).tolist())
    metrics={}
    for p in tuple(ANCHORS)+("Pprogress","Rprogress"):
        obs=[]
        for j,i in enumerate(ids):
            k=k_for(design[i])
            if p in ANCHORS or known[j]:
                a=ANCHORS[p] if p in ANCHORS else ANCHORS["REF" if k==8 else p[0]+"1"]
                b=old[i]["arms"][a]
                obs.append([int(b["won"]),*[b["calls"].get(r,0) for r in ROLES]])
            elif i in pos:
                obs.append([ar[p][field][pos[i]] for field in ("won",*ROLES)])
            else:
                obs.append([np.nan]*3)
        metrics[p]=np.array(obs,dtype=float)
    stats={}
    for p,values in metrics.items():
        w=values[:,0]
        def desc(x,den=n):
            return estimate(x,den,p in ANCHORS)
        loss=(1-w)*eligible*target_won
        stats[p]=dict(completion=desc(w),harm_on_eligible=desc(loss,884),harm_on_eligible_ref_wins=desc(loss,423),
                      gain_on_ref_failures=desc(w*(1-target_won)),calls={r:desc(values[:,j+1]) for j,r in enumerate(ROLES)})
    pairs={}
    for a,b in (("Pprogress","P1"),("Rprogress","R1"),("Pprogress","REF"),("Rprogress","REF"),("Rprogress","Pprogress")):
        baseline=metrics[b][:,0]
        pairs[a+"_vs_"+b]=estimate(metrics[a][:,0]-(baseline.mean() if b in ANCHORS else baseline))
    return stats,pairs

def transfer(d,ar,public,frame,fit):
    out={}
    for k in ("1","2","4","progress"):
        v=ar["V"+k]
        counts=Counter()
        for j,i in enumerate(d.ids):
            time=k_for(frame[i]) if k=="progress" else int(k)
            x=public[i]["veto_features"].get(str(time))
            if x is not None:
                counts["candidates"]+=1
                counts["accepted"]+=v["burst"][j]
        pairs={}
        for b in ("P"+k,"R"+k,"REF"):
            diff=v["won"]-ar[b]["won"]
            fixed=fit["trigger"] if b=="R"+k else dict.fromkeys(ROLES,0)
            pairs[b]=dict(completion=d.estimate(diff),gain=int(sum(diff==1)),loss=int(sum(diff==-1)),
                cost={r:{str(n):fit["union"][r]-fixed[r]+n*d.mean(v[r]-ar[b][r]) for n in HORIZONS} for r in ROLES})
        out[k]=dict(completion=d.estimate(v["won"]),**counts,vetoed=counts["candidates"]-counts["accepted"],pairs=pairs)
    return out

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--formal",type=Path,required=True,help="Original native FORMAL_TASKS.jsonl.gz")
    cli.add_argument("--veto",type=Path,required=True,help="Portable veto directory with frozen_trigger.json and evidence.jsonl.gz")
    cli.add_argument("--output",type=Path,help="Optional complete recalculated result JSON")
    args=cli.parse_args()
    old={r["id"]:r for r in lines(args.formal)}
    evidence=lines(args.veto/"evidence.jsonl.gz")
    model=json.loads((args.veto/"frozen_trigger.json").read_text(encoding="utf8"))
    receipt=json.loads((HERE/"receipt.json").read_text(encoding="utf8"))
    public=packed(HERE/"public_design.json.gz")
    frame=dict(public["frame"])
    sample=packed(HERE/"native_sample.json.gz")
    ids=[t["id"] for t in sample]
    old_rooms={r["room"] for r in old.values() if r["split"]=="fit"}
    assert len(old)==1664 and len(old_rooms)==43
    assert {i for i,r in old.items() if r["room"] in old_rooms}==set(frame)
    assert len(frame)==928 and len(ids)==len(set(ids))==96 and set(ids)==set(public["sample"])
    assert len({old[i]["room"] for i in ids})==35
    assert {r["id"] for r in evidence if r["training_stage"]=="veto"}.isdisjoint(ids)
    rng=random.Random(receipt["sampling_seed"])
    selected=[]
    for s,n in QUOTAS.items():
        group=sorted(i for i,h in frame.items() if h==s)
        assert receipt["strata"][s]==dict(frame_n=len(group),sample_n=n)
        rng.shuffle(group)
        selected+=group[:n]
    rng.shuffle(selected)
    assert selected==ids
    d=Sample(ids,frame,old)
    fit=veto_fit(evidence)
    eligible=np.array([old[i]["eligibility"]=="actionable_handback" for i in ids])
    ar=extract(sample,frame,old,public["sample"],receipt,model)
    primary,pairs=raw_analysis(d,ar,eligible,fit["trigger"])
    anchor,anchor_pairs=anchored(frame,ids,old,ar)
    observed=dict(primary=primary,pairs=pairs,frontier=frontier(d,ar,fit["trigger"]),anchor=anchor,anchor_pairs=anchor_pairs,
                  transfer=transfer(d,ar,public["sample"],frame,fit),transfer_fit=fit)
    check(observed,packed(HERE/"expected.json.gz"))
    if args.output:
        args.output.write_text(json.dumps(observed,indent=2,default=float,allow_nan=False)+"\n",encoding="utf8")
    print(f"Verified 96 sampled tasks, 384 continuations, 9 policies, {len(pairs)} paired comparisons, "
          "five exact or partly anchored policies, and four veto timings.")

if __name__=="__main__":
    main()
