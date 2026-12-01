"""Refit the registered action contrasts independently on portable native endpoints."""
import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]/"results"
NEW = ROOT/"rescue_timing_20261201"
FOLDER = NEW/"controller"
METHODS = ("adaptive","permanent","fixed_delay","fixed_trigger")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scores(head, matrix, logistic=False):
    if "constant" in head:
        return np.full(len(matrix),head["constant"])
    prep=head["prep"]
    raw=np.asarray(matrix,dtype=float)
    missing=np.isnan(raw)
    all_cols=np.c_[np.where(missing,prep["medians"],raw),missing[:,prep["indicators"]]]
    z=(all_cols[:,prep["retained"]]-prep["mean"])/prep["std"]
    value=z@head["coef"]+head["intercept"]
    return 1/(1+np.exp(-value)) if logistic else value


def refit(head, features, outcomes, logistic=False):
    x=np.array(features,dtype=float)
    y=np.asarray(outcomes)
    assert len(y)==head["n"]
    if len(np.unique(y))==1:
        z=np.full(len(y),y[0])
    else:
        model=make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
                            VarianceThreshold(),StandardScaler(),
                            LogisticRegression(C=.1,max_iter=1000) if logistic else Ridge(alpha=.25*len(y)))
        model.fit(x,y)
        z=model.predict_proba(x)[:,1] if logistic else model.predict(x)
    err=float(abs(z-scores(head,x,logistic)).max())
    assert err<1e-7,err
    return err


def main():
    frozen=read(FOLDER/"FITTED.json")
    public=read(FOLDER/"PUBLIC_NODES.json")
    config=read(NEW/"STAGE3_CONFIG.json")
    assert config["features"]==public["feature_order"]==frozen["feature_order"]
    ids={t["id"]:t for t in read(NEW/"ROSTER.json")["tasks"]}
    old={t["id"]:t for t in public["rows"]}
    with gzip.open(NEW/"newledger/portable/NATIVE_RESCUE_TASKS.jsonl.gz","rt") as f:
        paths={r["id"]:r["branches"] for r in map(json.loads,f)}
    seen=[]
    errs=[]
    paid=0
    for j in range(3):
        group=[i for i in old if i in ids and ids[i]["band"]==j]
        b=frozen["banks"][str(j)]
        model=b["model"]
        assert b["training_ids"]==group and len(group)==60
        held_rooms={t["room"] for t in old.values() if t["band"]!=j}
        assert all(old[i]["room"] not in held_rooms for i in group)
        def val(i,arm):
            native=paths[i][arm]
            expert=sum(c[1]=="expert" for c in native["call_receipts"])
            return int(native["won"])-expert*.05
        def x(i,k):
            node=old[i]["nodes"][k]
            return node["x"] if node else None
        last={i:"P2" for i in group}
        for k in (3,2,1):
            avail=[i for i in group if x(i,0) is not None and x(i,k) is not None]
            data=[x(i,k) for i in avail]
            d="D"+str(k-1)
            targets=[val(i,d)-val(i,"P2") for i in avail]
            inner=model["inner"][str(k)]
            errs.append(refit(inner["rescue"],data,targets))
            actions=[{ "permanent":0.0 } for i in avail]
            if k<3:
                w=[val(i,last[i])-val(i,"P2") for i in avail]
                errs.append(refit(inner["wait"],data,w))
                for a,score in zip(actions,scores(inner["wait"],data),strict=True):
                    a["wait"]=score
            for a,score in zip(actions,scores(inner["rescue"],data),strict=True):
                a["rescue"]=score
            current={i:"P2" for i in group}
            for i,a in zip(avail,actions,strict=True):
                current[i]={"permanent":"P2","rescue":d,"wait":last[i]}[max(a,key=a.get)]
            last=current
        first=[i for i in group if x(i,0) is not None]
        data=[x(i,0) for i in first]
        for method in METHODS:
            trial={"adaptive":last,"fixed_delay":dict.fromkeys(first,"D1"),
                   "fixed_trigger":dict.fromkeys(first,"R2")}.get(method)
            plans=["REF","P2","P4"]+(["T"] if trial else [])
            values=[[] for i in first]
            for plan in plans:
                if plan=="REF":
                    score=[0.0]*len(first)
                else:
                    arms=[trial[i] if plan=="T" else plan for i in first]
                    y=[val(i,a)-val(i,"REF") for i,a in zip(first,arms,strict=True)]
                    head=model["outer"][method][plan]
                    errs.append(refit(head,data,y))
                    score=scores(head,data)
                for a,s in zip(values,score,strict=True):
                    a.append(s)
            targets=[]
            for i,vs in zip(first,values,strict=True):
                plan=plans[np.argmax(vs)]
                arm=trial[i] if plan=="T" else plan
                targets.append(int(paths[i]["REF"]["won"] and not paths[i][arm]["won"]))
                if method=="adaptive" and plan=="T" and arm.startswith("D"):
                    nd=1+int(arm[1])
                    consulted=old[i]["nodes"][nd]["call"]
                    assert consulted in paths[i]["P2"]["call_receipts"]
                    assert consulted not in paths[i][arm]["call_receipts"]
                    assert paths[i][arm]["actions"][:consulted[0]]==paths[i]["P2"]["actions"][:consulted[0]]
                    paid+=1
            errs.append(refit(model["risk"][method],data,targets,True))
            assert sum(targets)==b["training_proposals"][method]["target_positives"]
        seen.append(len(first))
    out=dict(fitted_heads_checked=len(errs),max_abs_training_prediction_delta=max(errs),
             valid_training_rows=seen,observed_trial_preemption_probe_costs_checked=paid)
    (FOLDER/"INDEPENDENT_FIT.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))


if __name__=="__main__":
    main()
