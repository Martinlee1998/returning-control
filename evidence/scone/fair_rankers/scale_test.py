"""One separately frozen, post-result selector including the published stage scales."""
import argparse
import bisect
import json
import sys
from pathlib import Path

import numpy as np
from evaluate import (CANDIDATES, POLICIES, REPS, FIELDS, billing, cell, delta,
                      differences, make_masks, paired_boot, summarize)
from exact import trace, expectation
from project import SEEDS, partition, read_gz

EXPS = sorted(set(range(-6,7))-{0},key=lambda j:(abs(j),j))
NAMES = (*CANDIDATES,*("raw_2^"+str(j) for j in EXPS))


def rescale(values, name):
    j = int(name.split("^")[1])
    return [x if x is None or i == 0 else x*(2.**j) for i,x in enumerate(values)]


def select(features, rankings):
    # There are no formal or deployment outcomes in either of these two files.
    from verify_factorial import nodes_and_curve
    audits = {}
    for seed in SEEDS:
        fits = rankings["fits"][seed]
        records = [r for r in features["fits"][seed] if "training_hits" in r and "risk" in r["entries"]]
        assert len(records)==334
        stats = {p:dict(fits["oof"][p]) for p in POLICIES}
        for p in POLICIES:
            for name in (*["raw"],*NAMES[3:]):
                rows = []
                for r in records:
                    vals = [None if x is None else x[4] for x in r["xs"]]
                    if name != "raw":
                        vals = rescale(vals,name)
                    rows.append([r["domain"],r["rid"],r["block"],vals,r["tracks"],r["training_hits"]])
                curves = [nodes_and_curve(r,p) for r in rows]
                cut = min(t[2] for t in curves)
                y = sum((t[1][bisect.bisect_left(t[0],cut)] for t in curves), start=np.zeros(5,dtype=int))
                stats[p][name] = dict(calls=int(y[1]),wins=int(y[0]),misses=int(y[2]))
                assert not y[2]
                if name == "raw":
                    assert stats[p][name] == fits["oof"][p][name]
        selected = {p:min(NAMES,key=lambda k:(stats[p][k]["calls"],-stats[p][k]["wins"],NAMES.index(k))) for p in POLICIES}
        audits[seed]=dict(selected=selected,oof=stats)
    return audits


def evaluate(source,features,rankings,audit):
    train,formal,depl=partition([r[2] for r in source["paths"][SEEDS[0]]["risk"]])
    test=sorted(set(formal)|set(depl))
    masks=make_masks([test.index(b) for b in formal],len(test),REPS)
    rng=np.random.default_rng(20261116042)
    boot=np.vstack([np.bincount(rng.integers(734,size=734),minlength=734) for _ in range(10_000)]).astype(np.int16)
    res=dict(absolute={},paired={},exact={},exact_paired={},bootstrap_95={},joint={})
    c,fixed,ex={},{},{}
    favored,riskok=[],[]
    for s in SEEDS:
        by={r[2]:r for r in source["paths"][s]["risk"]}
        points=rankings["fits"][s]["scores"]
        chosen={(r[0],r[1]) for r in by.values()}
        bg=sum(r[4] for r in source["tasks"][s] if (r[0],r[1]) not in chosen)
        sw=sum(by[b][5][3] for b in train)
        bill=billing(features["fits"][s],set(train))
        for p in POLICIES:
            name=audit[s]["selected"][p]
            rows=[]
            for b in test:
                rr=by[b].copy()
                rr[3]=points[b][name] if name in CANDIDATES else rescale(points[b]["raw"],name)
                rows.append(rr)
            c[s,p],fixed[s,p],cut=cell(rows,test,masks,p,bill,bg,sw)
            x=expectation([trace(rr,rr[3],p) for rr in rows])
            x["full_calls"]=1468+bill["training_extra_initial"]+bill["training_later_calls"]+x["formal_calls"]+x["target_calls"]
            x["full_wins"]=bg+sw+sum(rr[5][3] for rr in rows)*400/1134+x["target_wins"]
            ex[s,p]=x
            res["absolute"][s+"/"+p]=dict(**summarize(c[s,p]),fixed_cutoff=cut,score=name)
            res["exact"][s+"/"+p]=x
    for s in (*SEEDS,"equal_mean"):
        if s=="equal_mean":
            for p in POLICIES:
                c[s,p]=(c[SEEDS[0],p]+c[SEEDS[1],p])/2
                fixed[s,p]=(fixed[SEEDS[0],p]+fixed[SEEDS[1],p])/2
                ex[s,p]={k:(ex[SEEDS[0],p][k]+ex[SEEDS[1],p][k])/2 for k in ex[SEEDS[0],p]}
                res["absolute"][s+"/"+p]=summarize(c[s,p])
                res["exact"][s+"/"+p]=ex[s,p]
        d=delta(c[s,"permanent"],c[s,"reentry"])
        res["paired"][s]=differences(d)
        res["exact_paired"][s]=dict(full_calls_saved=ex[s,"permanent"]["full_calls"]-ex[s,"reentry"]["full_calls"],
                    wins_gained=ex[s,"reentry"]["target_wins"]-ex[s,"permanent"]["target_wins"])
        for k,exact in res["exact_paired"][s].items():
            assert abs(exact-res["paired"][s][k]["mean"]) < 5*res["paired"][s][k]["mcse"]
        res["bootstrap_95"][s]=paired_boot([fixed[s,p].astype(float) for p in POLICIES],boot,d[0,-1])
        if s in SEEDS:
            favored.append((d[1:,1]>=0)&(d[1:,2]>=0))
            riskok.append(c[s,"reentry"][1:,FIELDS.index("misses")]<=3)
    both=np.all(favored,axis=0)
    res["joint"]=dict(each_fit_no_worse=[int(x.sum()) for x in favored],both_no_worse=int(both.sum()),
                      both_no_worse_and_both_reentry_at_most_three=int((both & np.all(riskok,axis=0)).sum()))
    return res


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    base=Path(__file__).resolve().parent
    cli.add_argument("phase",choices=("choose","evaluate"))
    cli.add_argument("--scone",type=Path,default=base.parent)
    cli.add_argument("--choices",type=Path,default=base/"scale_choices.json")
    cli.add_argument("--output",type=Path)
    a=cli.parse_args()
    sys.path.insert(0,str(a.scone.resolve()))
    features=read_gz(base/"features.json.gz")
    rank=read_gz(base/"rankings.json.gz")
    if a.phase=="choose":
        choices=select(features,rank)
        a.choices.write_text(json.dumps(choices,indent=2)+"\n",encoding="utf8")
        print({k:v["selected"] for k,v in choices.items()})
    else:
        choices=json.loads(a.choices.read_text(encoding="utf8"))
        report=evaluate(read_gz(a.scone/"scone_numeric.json.gz"),features,rank,choices)
        if a.output:
            a.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
        print(report["exact_paired"],report["joint"])
