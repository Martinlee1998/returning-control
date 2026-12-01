"""Fixed Stage 3 heads and public-only prescribed routing."""
import math

import numpy as np

from scripts.rescue_timing_20261201.controller_inputs import Archive, DELAYS, has_vector, k2_calls

PRICE=.05
RIDGE=.25
LOGISTIC=.1
POLICIES=("adaptive","permanent","fixed_delay","fixed_trigger")
OUTER_TIES=("REF","P2","P4","T")


def preprocess(rows):
    x=np.asarray(rows,dtype=float)
    missing=np.isnan(x)
    med=[float(np.median(x[~missing[:,i],i])) if (~missing[:,i]).any() else 0.0
         for i in range(x.shape[1])]
    with_values=np.where(missing,med,x)
    indicator=np.flatnonzero(missing.any(axis=0)).tolist()
    x=np.concatenate([with_values,missing[:,indicator]],axis=1)
    keep=np.flatnonzero(np.ptp(x,axis=0)>0).tolist()
    x=x[:,keep]
    average=x.mean(0)
    stdev=x.std(0)
    fit=dict(medians=med,indicators=indicator,retained=keep,mean=average.tolist(),std=stdev.tolist())
    return (x-average)/stdev,fit


def vector(x,fit):
    values=[v if v is not None else m for v,m in zip(x,fit["medians"],strict=True)]
    values.extend(float(x[i] is None) for i in fit["indicators"])
    return [(values[j]-m)/s for j,m,s in zip(fit["retained"],fit["mean"],fit["std"],strict=True)]


def ridge(rows,y):
    if not len(y):
        return {"constant":0.0,"n":0}
    values=np.asarray(y,dtype=float)
    bias=values.mean()
    if np.ptp(values)==0:
        return {"constant":float(bias),"n":len(y)}
    X,prep=preprocess(rows)
    gram=(X.T@X)/len(X)+RIDGE*np.eye(X.shape[1])
    coefficients=np.linalg.solve(gram,(X.T@(values-bias))/len(X))
    return dict(prep=prep,coef=coefficients.tolist(),intercept=float(bias),n=len(y))


def classifier(rows,y):
    if not len(y):
        return {"constant":0.0,"n":0,"empty":True}
    positives=int(sum(y))
    if positives in (0,len(y)):
        return {"constant":float(positives/len(y)),"n":len(y),"positives":positives}
    X,prep=preprocess(rows)
    if X.shape[1]==0:
        return {"constant":float(positives/len(y)),"n":len(y),"positives":positives}
    from sklearn.linear_model import LogisticRegression

    fit=LogisticRegression(C=LOGISTIC,max_iter=1000).fit(X,y)
    return dict(prep=prep,coef=fit.coef_[0].tolist(),intercept=float(fit.intercept_[0]),
                n=len(y),positives=positives)


def predict(x,head,logistic=False):
    if "constant" in head:
        return head["constant"]
    result=head["intercept"]+math.fsum(a*b for a,b in zip(vector(x,head["prep"]),head["coef"],strict=True))
    if not logistic:
        return result
    if result>=0:
        return 1/(1+math.exp(-result))
    value=math.exp(result)
    return value/(1+value)


def select(ordered,values):
    return max(ordered,key=lambda a:values[a])


def inner_route(t,bank,start=1):
    consulted=k2_calls(t)
    decisions=[]
    for k in range(start,4):
        node=t["nodes"][k]
        if node is not None and node["call"] is not None:
            consulted.append(tuple(node["call"]))
        if not has_vector(node):
            decisions.append([k,"unavailable"])
            return "P2",consulted,decisions
        x=node["x"]
        heads=bank[str(k)]
        values={"permanent":0.0,"rescue":predict(x,heads["rescue"])}
        if k<3:
            values["wait"]=predict(x,heads["wait"])
        choice=select(values.keys() if k==3 else ("permanent","wait","rescue"),values)
        decisions.append([k,choice])
        if choice=="rescue":
            return DELAYS[k-1],consulted,decisions
        if choice=="permanent":
            return "P2",consulted,decisions
    raise AssertionError("the final node cannot wait")


def propose_initial(t,bank,policy):
    node=t["nodes"][0]
    probes=k2_calls(t)
    if not has_vector(node) or bank["risk"][policy].get("empty"):
        return dict(plan="REF",score=None,calls=probes)
    x=node["x"]
    heads=bank["outer"][policy]
    legal=OUTER_TIES[:-1] if policy=="permanent" else OUTER_TIES
    values={a:0 if a=="REF" else predict(x,heads[a]) for a in legal}
    plan=select(legal,values)
    score=None if plan=="REF" else predict(x,bank["risk"][policy],logistic=True)
    return dict(plan=plan,score=score,calls=probes)


def materialize(t,bank,policy,offer,accepted=True):
    plan=offer["plan"] if accepted else "REF"
    if plan=="T":
        if policy=="adaptive":
            arm,calls,decisions=inner_route(t,bank["inner"])
            return dict(plan=plan,branch=arm,score=offer["score"],calls=calls,decisions=decisions,trial=True)
        arm={"fixed_delay":"D1","fixed_trigger":"R2"}[policy]
    else:
        arm=plan
    return dict(plan=plan,branch=arm,score=offer["score"],calls=offer["calls"],decisions=[],trial=False)

def utility(path):
    return int(path.won)-PRICE*path.role_counts()["expert"]


def fit_bank(ordered_rows):
    labels=Archive(fit_only={t["id"] for t in ordered_rows})
    inner={}
    for k in (3,2,1):
        rs=[t for t in ordered_rows if has_vector(t["nodes"][0]) and has_vector(t["nodes"][k])]
        X=[t["nodes"][k]["x"] for t in rs]
        learn={"rescue":[]}
        if k<3:
            learn["wait"]=[]
        for t in rs:
            i=t["id"]
            ref=utility(labels.actual(i,"P2"))
            learn["rescue"].append(utility(labels.actual(i,DELAYS[k-1]))-ref)
            if k<3:
                arm,_,_=inner_route(t,inner,start=k+1)
                learn["wait"].append(utility(labels.actual(i,arm))-ref)
        inner[str(k)]={key:ridge(X,target) for key,target in learn.items()}
    first=[t for t in ordered_rows if has_vector(t["nodes"][0])]
    X=[t["nodes"][0]["x"] for t in first]
    common={key:ridge(X,[utility(labels.actual(t["id"],key))-utility(labels.actual(t["id"],"REF"))
                       for t in first]) for key in ("P2","P4")}
    outer={}
    for policy in POLICIES:
        outer[policy]=dict(common)
        if policy=="permanent":
            continue
        outcomes=[]
        for t in first:
            if policy=="adaptive":
                arm,calls,_=inner_route(t,inner)
                path=labels.at_route(t,arm,calls,trial=True)
            else:
                arm={"fixed_delay":"D1","fixed_trigger":"R2"}[policy]
                path=labels.actual(t["id"],arm)
            outcomes.append(utility(path)-utility(labels.actual(t["id"],"REF")))
        outer[policy]["T"]=ridge(X,outcomes)
    bank={"inner":inner,"outer":outer,"risk":{p:{"constant":0.0} for p in POLICIES}}
    fit_summary={}
    for policy in POLICIES:
        plan_counts={}
        loss=[]
        for t in first:
            route=materialize(t,bank,policy,propose_initial(t,bank,policy))
            plan_counts[route["plan"]]=plan_counts.get(route["plan"],0)+1
            actual=labels.at_route(t,route["branch"],route["calls"],route["trial"])
            loss.append(int(labels.actual(t["id"],"REF").won and not actual.won))
        bank["risk"][policy]=classifier(X,loss)
        fit_summary[policy]={"proposals":plan_counts,"target_positives":int(sum(loss)),"valid_rows":len(first)}
    return bank,fit_summary
