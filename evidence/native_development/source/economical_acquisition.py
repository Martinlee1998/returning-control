"""Reproduce sufficient label-acquisition schedules with the original native receipts."""
import gzip
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / "revision_20261130/interactive/formal_native_v1"
VETO = HERE / "burst_veto"
F, P, R, V = "reference", "permanent", "reentry", "veto_reentry"
ROLES = ("base","expert")


def rows(path):
    return list(map(json.loads, gzip.open(path,"rt")))


def original_ids(receipts):
    return {(role,i) for role in ROLES for i in receipts[role]}


def count(receipts):
    return {role:sum(k==role for k,_ in receipts) for role in ROLES}


def totals(bills):
    seq=list(bills)
    return {role:sum(b[role] for b in seq) for role in ROLES}


native = {r["id"]:r for r in rows(NATIVE/"FORMAL_TASKS.jsonl.gz")}
prefix_cost = {r["id"]:{k:r[k] for k in ROLES} for r in rows(HERE/"EFFICIENT_COMMON_PREFIX.jsonl.gz")}
receipts = rows(VETO/"ACQUISITION_RECEIPTS.jsonl.gz")
banks = {r["id"]:{k:original_ids(v) for k,v in r["preexisting_branches_and_training_receipt_ids"].items()} for r in receipts}
veto_branch = {r["id"]:r["vetoed_reentry_selected_branch"] for r in receipts}
for i in native:
    banks[i][V]=banks[i][veto_branch[i]]
    shared=count(banks[i][F]&banks[i][P]&banks[i][R])
    assert all(prefix_cost[i][k]<=shared[k] for k in ROLES)


def exposed(i):
    return native[i]["eligibility"]=="actionable_handback"


def won(i,a):
    return native[i]["arms"][veto_branch[i] if a==V else a]["won"]


def bill_arm(i,a):
    return native[i]["arms"][veto_branch[i] if a==V else a]["calls"]


def scanned_cal(cal, ordering, target, conditional, schedule):
    active=[i for i in cal if exposed(i)]
    n=sum(won(i,F) for i in active) if conditional else len(active)
    k=(n+1)//200
    ordered=sorted(active,key=lambda i:(ordering[i],i))
    # Initialize the explicitly charged prefix or full reference bank per task.
    work={i:(None if schedule=="prefix_first" else set(banks[i][F])) for i in cal}
    stop=None
    loss=0
    inspect_ref,inspect_alt=[],[]
    if k:
        for i in ordered:
            if schedule=="prefix_first":
                inspect_ref.append(i)
                work[i]=set(banks[i][F])
            if won(i,F):
                inspect_alt.append(i)
                work[i].update(banks[i][target])
                if not won(i,target):
                    loss+=1
                    if loss==k:
                        stop=ordering[i]
                        break
    all_losses=sorted(ordering[i] for i in active if won(i,F) and not won(i,target))
    full_cut=all_losses[k-1] if k and len(all_losses)>=k else None
    assert stop==full_cut
    if schedule=="full_pairs":
        for i in cal:
            work[i].update(banks[i][target])
    base=totals(prefix_cost[i] if x is None else count(x) for i,x in work.items())
    return dict(calls=base,n=n,rank=k,cutoff=list(stop) if stop is not None else ("positive infinity" if k else "keep REF"),
                inspected_ref_suffix=(len(inspect_ref) if schedule=="prefix_first" else len(cal)),
                inspected_alternatives=len(cal) if schedule=="full_pairs" else len(inspect_alt),
                actual_loss_count_inspected=loss), stop


def training(src,head,execute,target,fitids,train,method):
    has_v=V in (head,execute,target)
    needs_r=has_v or R in (head,execute,target)
    charge=[]
    for i in native:
        b=banks[i]
        paid=set()
        if src=="original":
            if i in fitids:
                paid.update(b[F])
                if method=="historical_common":
                    paid.update(b[P]|b[R])
        elif i in train and head is not None:
            paid.update(b[F])
            if method=="full" or (exposed(i) and won(i,F)):
                paid.update(b[head])
        if has_v:
            paid.update(b["veto_training"])
        if needs_r:
            paid.update(b["old_trigger_fit"])
        charge.append(count(paid))
    return totals(charge)


def apply(eval_ids,order,target,cutoff,k):
    checked=[]
    for i in eval_ids:
        admit=bool(k and exposed(i) and (cutoff is None or order[i]<cutoff))
        arm=target if admit else F
        checked.append((int(admit),int(won(i,arm)),bill_arm(i,arm)))
    return dict(admit=sum(x[0] for x in checked),wins=sum(x[1] for x in checked),
                calls={role:sum(x[2].get(role,0) for x in checked) for role in ROLES})


def run():
    dev=HERE/"development"
    label_order=[q["id"] for q in rows(dev/"LABELS_AND_COSTS.jsonl.gz")]
    sc=json.load(gzip.open(dev/"SCORES_AND_BANDS.json.gz","rt"))
    bands=sc["bands_by_task"]
    older={a:{i:tuple(v) for i,v in zip(label_order,x) if v is not None}
           for a,x in sc["scores_in_label_row_order"]["old"].items()}
    srcs={"original":older}
    for kind, aa in sc["scores_in_label_row_order"].items():
        srcs["928_"+kind]={a:{i:tuple(v) for i,v in zip(label_order,x) if v is not None} for a,x in aa.items()}
    vhead=rows(VETO/"FIRST_HANDBACK_SCORES.jsonl.gz")
    srcs["800_veto"]={a:{x["id"]:(x["scores"][a],) for x in vhead if x["scores"][a] is not None} for a in (P,R,V)}
    roster=json.loads((VETO/"ROSTERS.json").read_text())
    fitids={i for i,t in native.items() if t["split"]=="fit"}
    bank_cache={}
    out={}
    for src,scores in srcs.items():
        original=src=="original"
        train=set(roster["first_handback_train_ids"]) if src=="800_veto" else {i for i,v in bands.items() if v=="train"}
        pairs={"P/P":(P,P,P),"R/R":(R,R,R),"R/Pscore":(R,P,R),"R/Pmask":(R,P,P),"P/Rscore":(P,R,P)}
        if src=="800_veto":
            pairs.update({"V/V":(V,V,V),"V/Pscore":(V,P,V),"V/Pmask":(V,P,P),"P/Vscore":(P,V,P)})
        out[src]=[]
        for band in ([None] if original else [0,1,2]):
            cal=[i for i in native if (native[i]["split"]=="calibration" if original else bands[i] not in ("train",band))]
            ev=[i for i in native if (native[i]["split"]=="evaluation" if original else bands[i]==band)]
            assert cal and ev and not(set(cal)&set(ev))
            for cond in (False,True):
                for nm,(execute,h,tar) in pairs.items():
                    row=dict(band=band,conditional=cond,policy=nm,cal_tasks=len(cal),deploy_tasks=len(ev),schedules={})
                    head=None if original or src=="928_old" else h
                    for schedule in ["full_pairs","ref_first"]+([] if cond else ["prefix_first"]):
                        cal_bill,stop=scanned_cal(cal,scores[h],tar,cond,schedule)
                        dep=apply(ev,scores[h],execute,stop,cal_bill["rank"])
                        method=("historical_common" if original else "full") if schedule=="full_pairs" else "sufficient"
                        key=(src,head,execute,tar,method)
                        if key not in bank_cache:
                            bank_cache[key]=training(src,head,execute,tar,fitids,train,method)
                        bank=bank_cache[key]
                        complete=totals([bank,cal_bill["calls"],dep["calls"]])
                        proj={str(n):{r:bank[r]+800*cal_bill["calls"][r]/len(cal)+n*dep["calls"][r]/len(ev) for r in ROLES}
                              for n in (800,5000,10000,20000)}
                        row["schedules"][schedule]=dict(training=bank,calibration=cal_bill,deployment=dep,
                                                       actual_complete=complete,projected_complete=proj)
                    assert all(q["deployment"]==dep for q in row["schedules"].values())
                    out[src].append(row)
    return out


if __name__=="__main__":
    output=run()
    (HERE/"EFFICIENT_ACQUISITION.json").write_text(json.dumps(output,indent=2)+"\n")
    print("Verified",sum(len(v) for v in output.values()),"policy-fold-population comparisons")
