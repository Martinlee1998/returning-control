"""Validate the strict threshold, selected native outcomes and standalone expenses independently."""
from collections import Counter
import gzip
import json

from scripts.rescue_timing_20261201.audit_controller_fit import FOLDER, METHODS, scores


def pick(row,model,policy):
    first=row["public"]["nodes"][0]
    plan="REF"
    if first and first["x"] is not None:
        val={"REF":0.0}
        for a in ("P2","P4","T"):
            if a in model["outer"][policy]:
                val[a]=scores(model["outer"][policy][a],[first["x"]])[0]
        plan=max(val,key=val.get)
    risk=scores(model["risk"][policy],[first["x"]],True)[0] if plan!="REF" else None
    return plan,risk


def realize(row,model,method,plan):
    arm=plan
    pub=row["public"]
    probes=set()
    def inspect(j):
        node=pub["nodes"][j]
        if node and node["call"]:
            probes.add(tuple(node["call"]))
        return node and node["x"]
    inspect(0)
    if plan=="T":
        if method=="adaptive":
            arm="P2"
            for j in (1,2,3):
                x=inspect(j)
                if x is None:
                    break
                options={"permanent":0.0}
                inner=model["inner"][str(j)]
                for action in ("wait","rescue"):
                    if action in inner:
                        options[action]=scores(inner[action],[x])[0]
                next_action=max(options,key=options.get)
                if next_action=="permanent":
                    break
                if next_action=="rescue":
                    arm="D"+str(j-1)
                    break
        else:
            arm={"fixed_delay":"D1","fixed_trigger":"R2"}[method]
    path=row["branches"][arm]
    calls=list(map(tuple,path["calls"]))
    probes.difference_update(calls)
    assert all(c[1]=="base" for c in probes)
    return arm,path["won"],calls+list(probes)


def receipt_charge(calls):
    return Counter(c[0] for c in {k[1:] for k in calls})


def main():
    here=FOLDER/"portable"
    with gzip.open(here/"EXPECTED.json.gz","rt") as f:
        expected=json.load(f)
    with gzip.open(here/"ROWS.jsonl.gz","rt") as f:
        rows={r["public"]["id"]:r for r in map(json.loads,f)}
    audits={}
    selected={m:{} for m in METHODS}
    for j,m in expected["models"].items():
        model=m["model"]
        for method in METHODS:
            calibration=Counter()
            ranked=[]
            cal_band=(int(j)+1)%3
            eval_band=(int(j)+2)%3
            for i,r in rows.items():
                pub=r["public"]
                if pub["band"] != cal_band:
                    continue
                ref=r["branches"]["REF"]
                base=list(map(tuple,ref["calls"]))
                if ref["won"] and pub["eligible"]:
                    first=pub["nodes"][0]
                    if first and first["call"]:
                        base.append(tuple(first["call"]))
                    plan,risk=pick(r,model,method)
                    if risk is not None:
                        ranked.append((risk,i,plan,set(c[1:] for c in base)))
                calibration+=receipt_charge(base)
            boundary=float("inf")
            visited=[]
            for risk,i,plan,bought in sorted(ranked,key=lambda x:(x[0],x[1])):
                a,won,calls=realize(rows[i],model,method,plan)
                calibration.update(c[0] for c in ({k[1:] for k in calls}-bought))
                visited.append(i)
                if not won:
                    boundary=risk
                    break
            c=expected["calibration"][j][method]
            assert c["rank"]==1 and c["rank_conditional"]==0
            assert c["acquired_calls"]==dict(calibration)
            assert visited==[item["id"] for item in c["scanned"]]
            if c["cutoff"] is None:
                assert boundary==float("inf")
            else:
                assert abs(boundary-c["cutoff"])<1e-12
            train=Counter()
            for i in m["training_ids"]:
                r=rows[i]
                node=r["public"]["nodes"]
                branches=["REF"]
                all_calls=[]
                if node[0] and node[0]["call"]:
                    all_calls.append(tuple(node[0]["call"]))
                if node[0] and node[0]["x"] is not None:
                    branches+=["P2","P4"]
                    if method=="adaptive":
                        branches+=["D"+str(k-1) for k in (1,2,3) if node[k] and node[k]["x"] is not None]
                    if method in ("fixed_delay","fixed_trigger"):
                        branches.append("D1" if method=="fixed_delay" else "R2")
                for a in branches:
                    all_calls+=list(map(tuple,r["branches"][a]["calls"]))
                train+=receipt_charge(all_calls)
            if method=="fixed_trigger":
                train.update(base=866,expert=62)
            dep=Counter()
            win=loss=admissions=0
            for i,r in rows.items():
                if r["public"]["band"]!=eval_band:
                    continue
                plan,risk=pick(r,model,method)
                admit=r["public"]["eligible"] and risk is not None and risk<boundary
                arm,won,calls=realize(r,model,method,plan if admit else "REF")
                admissions+=int(admit)
                win+=int(won)
                loss+=int(r["branches"]["REF"]["won"] and not won)
                selected[method][i]=(admit,plan,arm,won)
                dep.update(c[1] for c in calls)
            official=expected["results"]["fold_marginal"][j]["policies"][method]
            assert official["training"]==dict(train)
            assert official["deployment"]["wins"]==win and official["deployment"]["ref_losses"]==loss
            assert official["observed_complete"]==dict(calibration+dep+train)
            assert official["deployment"]["assessed_handoffs"]==admissions
            audits[(j,method)]=dict(wins=win,losses=loss,admitted=admissions,
                                    operating_expert=dep["expert"],complete_expert=(train+dep+calibration)["expert"])
    baseline=selected["permanent"]
    mask=Counter()
    differences=Counter()
    for i,(accepted,plan,arm,win) in selected["adaptive"].items():
        if accepted and plan=="T":
            change=int(win)-int(rows[i]["branches"]["P2"]["won"])
            mask[str(change)]+=1
        differences[str(int(win)-int(baseline[i][3]))]+=1
    sums={p:dict(sum((Counter(audits[j,p]) for j in expected["models"]),Counter())) for p in METHODS}
    out=dict(policy_totals=sums,whole_policy_pair_with_permanent=differences,adaptive_T_vs_P2_at_same_mask=mask)
    (FOLDER/"INDEPENDENT_RESULTS.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))


if __name__=="__main__":
    main()
