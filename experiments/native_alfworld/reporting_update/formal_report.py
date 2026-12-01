"""Paired complete-roster cutoffs, crossover deployment, room intervals and acquisition bills."""
from collections import Counter,defaultdict
import gzip
import json
import math
from pathlib import Path
import sqlite3
import numpy as np
from scripts.revision_20261130.interactive.formal_manifest import OUT
from scripts.revision_20261130.interactive.collection_timing import collection_timing
from scripts.revision_20261130.interactive.return_analysis import (
    REFERENCE,PERMANENT,REENTRY,KEEP_REFERENCE,acquisition,calibrate,counterfactual,
    deploy,eligibility,eligibility_table,validate_roster)

def read_rows(phase,ids):
    return [{a:json.loads((OUT/phase/a/(tid+".json")).read_text()) for a in (REFERENCE,PERMANENT,REENTRY)}
            for tid in ids]

def union_calls(rows,arms):
    counts=Counter()
    for t in rows:
        for role in ("base","expert"):
            counts[role]+=len({c["physical_id"] for a in arms for c in t[a]["calls"] if c["role"]==role})
    return dict(counts)

def gate_learning_work(rows):
    counts=Counter()
    for t in rows:
        e=t[PERMANENT]
        for c in e["calls"]:
            if e["entry"] is None or c["step"]<e["entry"]+8:
                counts[c["role"]]+=1
    return dict(counts)

def summaries(rows):
    counts=Counter()
    for row in rows:
        counts.update({k:int(v) for k,v in row.items()})
    for label,den in (("miss_per_actionable","handback_opportunity"),
                      ("miss_per_actionable_ref_win","reference_won_with_opportunity"),
                      ("miss_per_entered","entered")):
        counts[label]=counts["miss"]/counts[den] if counts[den] else None
    counts["n"]=len(rows)
    return dict(counts)

def room_intervals(eval_tasks,one,two,draws=5000):
    # Percentile intervals conditional on this fitted threshold pair; retain room/task pairing.
    grouped=defaultdict(lambda:np.zeros(6,dtype=float))
    for t,a,b in zip(eval_tasks,one,two,strict=True):
        grouped[t[REFERENCE]["task"]["room"]]+=np.array([
            1,b["won"]-a["won"],b["expert_calls"]-a["expert_calls"],b["miss"]-a["miss"],
            int(b["handback_opportunity"]),int(b["reference_won_with_opportunity"])])
    data=np.array([grouped[k] for k in sorted(grouped)])
    rng=np.random.default_rng(202611303204)
    weights=rng.multinomial(len(data),np.full(len(data),1/len(data)),size=draws)
    samples=weights@data
    result={}
    for name,col,den in (("completion_difference",1,0),("expert_calls_per_task_difference",2,0),
                         ("miss_per_actionable_difference",3,4),("miss_per_actionable_ref_win_difference",3,5)):
        mask=samples[:,den]>0
        ratios=samples[mask,col]/samples[mask,den]
        result[name]=dict(estimate=float(data[:,col].sum()/data[:,den].sum()) if data[:,den].sum() else None,
                          percentile95=np.quantile(ratios,[.025,.975]).tolist() if len(ratios) else None,
                          usable_draws=int(mask.sum()))
    return {"rooms":len(data),"draws":draws,**result}

def amortization(table, baseline, candidate):
    first,second=table[baseline],table[candidate]
    n=first["n"]
    assert n==second["n"] and n>0
    fit_difference=second["common_fit_acquisition"]["expert"]-first["common_fit_acquisition"]["expert"]
    cal_difference=second["matched_calibration_acquisition"]["expert"]-first["matched_calibration_acquisition"]["expert"]
    premium=fit_difference+cal_difference
    saving=first["expert_calls"]-second["expert_calls"]
    # Exact ceiling of the fixed premium divided by measured saving per allocated evaluation task.
    count=(max(0,premium)*n+saving-1)//saving if saving>0 else None
    return dict(baseline=baseline,candidate=candidate,common_fit_expert_difference=fit_difference,
                matched_calibration_expert_difference=cal_difference,upfront_expert_premium=premium,
                measured_eval_tasks=n,measured_deployment_expert_saving=saving,
                saved_expert_calls_per_eval_task=saving/n,
                projected_tasks_to_recover_premium=count,
                interpretation="Projected at the observed deployment mean over all evaluation tasks. Null means no positive operating saving to amortize a premium.")

def primary_physical(directory):
    boundary=directory/"reset_controls/PRIMARY_LEDGER_BOUNDARY.json"
    with sqlite3.connect(f"file:{directory/'physical.sqlite'}?mode=ro",uri=True) as db:
        if boundary.is_file():
            last_id=json.loads(boundary.read_text())["last_primary_id"]
        else:
            if any((directory/"reset_controls").glob("launch-*")):
                raise ValueError("post-control ledger requires the immutable primary boundary")
            last_id=db.execute("SELECT coalesce(max(id),0) FROM calls").fetchone()[0]
        provider=db.execute("""SELECT count(*),sum(known IS NULL),sum(coalesce(known,0)),sum(CASE WHEN known IS NULL THEN reserved ELSE 0 END)
            FROM provider_charges WHERE physical_id<=?""",(last_id,)).fetchone()
        calls=db.execute("SELECT role,count(*) FROM calls WHERE id<=? GROUP BY role",(last_id,)).fetchall()
        paid=Counter()
        for request_dir,raw in db.execute("SELECT directory,result FROM calls WHERE role='expert' AND id<=?",(last_id,)):
            r=json.loads(raw) if raw else {}
            paid["requests_with_dispatch_artifact"]+=bool(list(Path(request_dir).glob("*.request.json")))
            paid["input_limit_before_dispatch"]+=int(r.get("status")=="input_limit")
            paid["known_prompt_tokens"]+=r.get("prompt_tokens") or 0
            paid["known_completion_tokens"]+=r.get("generated_tokens") or 0
    return dict(**paid,collection_timing=collection_timing([directory]),reservation_rows=dict(calls),all_provider_charge_rows=provider[0],
                unknown_usage=provider[1],known_usage_peak_USD=provider[2]/1e9,unknown_reserved_USD=provider[3]/1e9)

def main():
    split=json.loads((OUT/"SPLIT.json").read_text())
    fit_ids=[r["id"] for r in json.loads((OUT/"FIT.json").read_text())["tasks"]]
    cal_ids,eval_ids=split["calibration_ids"],split["evaluation_ids"]
    assert not(set(cal_ids)&set(eval_ids) or set(fit_ids)&(set(cal_ids)|set(eval_ids)))
    checked=json.loads((OUT/"population/VERIFIED.json").read_text())
    assert checked["complete"] and {r["id"] for r in checked["records"]}==set(cal_ids)|set(eval_ids)
    fit=read_rows("fit",fit_ids);cal=read_rows("population",cal_ids);ev=read_rows("population",eval_ids)
    for tasks,roster in ((fit,fit_ids),(cal,cal_ids),(ev,eval_ids)):
        validate_roster(tasks,roster)
    common_success=sum(t[REFERENCE]["outcome"] for t in fit+cal)
    common_fit_bank=union_calls(fit,[REFERENCE,PERMANENT,REENTRY])
    ref_eval=[counterfactual(t,PERMANENT,KEEP_REFERENCE) for t in ev]
    bill={p:acquisition(cal,p) for p in (PERMANENT,REENTRY)}
    ref_bill=union_calls(cal,[REFERENCE])
    procedures={}
    for estimand,kwargs in (("actionable_marginal",{}),("actionable_conditional_ref_win",{"reference_success_only":True}),
                            ("all_entered_marginal",{"all_entered":True})):
        fits={p:calibrate(cal,p,roster_ids=cal_ids,**kwargs) for p in (PERMANENT,REENTRY)}
        table={}
        deployed={}
        for fit_policy,cut in fits.items():
            for execution in (PERMANENT,REENTRY):
                name=execution+"_at_"+fit_policy+"_cutoff"
                # Calibration acquisition follows the learner of the cutoff, not its deployment arm.
                rows=deploy(ev,roster_ids=eval_ids,policy=execution,threshold=cut["threshold"])
                deployed[name]=rows
                table[name]=dict(**summaries(rows),own_calibration=(execution==fit_policy),
                    matched_calibration_acquisition=bill[fit_policy],
                    calibration_plus_deployment_expert=bill[fit_policy]["expert"]+sum(r["expert_calls"] for r in rows),
                    common_fit_acquisition=common_fit_bank,
                    matched_full_workload_expert_bill=common_fit_bank["expert"]+bill[fit_policy]["expert"]+sum(r["expert_calls"] for r in rows),
                    matched_full_workload_receiver_bill=common_fit_bank["base"]+bill[fit_policy]["base"]+sum(r["base_calls"] for r in rows),
                    gained_reference_failures=sum(r["won"] and not t[REFERENCE]["outcome"] for t,r in zip(ev,rows,strict=True)),
                    full_workload_successes=common_success+sum(r["won"] for r in rows))
                if cut["rank"]==0:
                    table[name]["retrospective_sufficient_calibration_bill"]=ref_bill
        p=deployed["permanent_at_permanent_cutoff"]
        same=deployed["reentry_at_permanent_cutoff"]
        own=deployed["reentry_at_reentry_cutoff"]
        parsed={}
        for a,cut in fits.items():
            threshold=cut["threshold"]
            parsed[a]={**cut,"threshold":list(threshold) if all(math.isfinite(x) for x in threshold)
                       else "positive infinity" if threshold[0]>0 else "keep reference"}
        pcut= fits[PERMANENT]["threshold"]
        rcut= fits[REENTRY]["threshold"]
        ordering="equal" if pcut==rcut else "reentry_more_permissive" if rcut>pcut else "permanent_more_permissive"
        nominal="permanent_at_permanent_cutoff"
        transferred="reentry_at_permanent_cutoff"
        refitted="reentry_at_reentry_cutoff"
        procedures[estimand]=dict(calibration=parsed,cutoff_order=ordering,deployment=table,amortization={
            "permit_reentry_at_permanent_cutoff":amortization(table,nominal,transferred),
            "recalibrated_reentry_minus_permanent":amortization(table,nominal,refitted),
            "recalibrate_within_reentry":amortization(table,transferred,refitted)},intervals={
            "permit_reentry_at_permanent_cutoff":room_intervals(ev,p,same),
            "recalibrated_reentry_minus_permanent":room_intervals(ev,p,own),
            "recalibrate_within_reentry":room_intervals(ev,same,own)})
    def patterns(tasks):
        counts=Counter("".join(str(int(t[a]["outcome"])) for a in (REFERENCE,PERMANENT,REENTRY)) for t in tasks)
        return {f"{i:03b}":counts[f"{i:03b}"] for i in range(8)}
    inventories={}
    rooms={}
    for name,rows in (("fit",fit),("calibration",cal),("evaluation",ev)):
        tasks=[t[REFERENCE]["task"] for t in rows]
        rooms[name]={t["room"] for t in tasks}
        inventories[name]=dict(n=len(tasks),rooms=len(rooms[name]),families=dict(Counter(t["family"] for t in tasks)),
            prior_room_tasks=sum(bool(t["prior_room"]) for t in tasks))
    report=dict(n_fit=len(fit),n_cal=len(cal),n_eval=len(ev),eligibility={
        "fit":eligibility_table(fit),"cal":eligibility_table(cal),"evaluation":eligibility_table(ev)},
        native_triplets_REF_PERM_REENTRY={"fit":patterns(fit),"cal":patterns(cal),"evaluation":patterns(ev)},
        task_split_inventory=inventories,room_intersections={
            a+"_and_"+b:len(rooms[a]&rooms[b]) for a,b in (("fit","calibration"),("fit","evaluation"),("calibration","evaluation"))},
        reference_eval=summaries(ref_eval),fit_cal_common_reference_successes=common_success,
        actual_fit_bank=common_fit_bank,gate_only_permanent_window_fit=gate_learning_work(fit),
        actual_calibration_research_bank=union_calls(cal,[REFERENCE,PERMANENT,REENTRY]),
        reference_only_calibration=ref_bill,procedures=procedures,
        physical=primary_physical(OUT),
        interpretation="Crossover rows evaluate transferred thresholds. The original rank bound attaches only to the policy whose own losses calibrated that threshold. Full-workload successes count each fit/calibration task once under REF.")
    report_path=OUT/"FORMAL_REPORT.json"
    if report_path.exists():
        if json.loads(report_path.read_text())!=report:
            raise ValueError("regenerated report differs from the preserved primary report")
    else:
        with report_path.open("x") as file:
            file.write(json.dumps(report,indent=2,allow_nan=False)+"\n")
    compact_path=OUT/"FORMAL_TASKS.jsonl.gz"
    verifying=compact_path.exists()
    with gzip.open(compact_path,"rt" if verifying else "xt",encoding="utf-8") as stream:
        for split_name,tasks in (("fit",fit),("calibration",cal),("evaluation",ev)):
            for t in tasks:
                ref=t[REFERENCE]
                compact=dict(id=ref["task"]["id"],room=ref["task"]["room"],family=ref["task"]["family"],
                    split=split_name,eligibility=eligibility(t),entry=ref["entry"],score=ref["first_return_risk"],
                    arms={a:dict(won=e["outcome"],native_actions=len(e["trace"]),reentry=e["reentry"],
                                 status=e["execution_status"],policy_error=e["error"],
                                 calls=dict(Counter(c["role"] for c in e["calls"]))) for a,e in t.items()},
                    all_arm_union_calls=union_calls([t],[REFERENCE,PERMANENT,REENTRY]),
                    calibration_union_calls={a:acquisition([t],a) for a in (PERMANENT,REENTRY)})
                if verifying:
                    if json.loads(stream.readline())!=compact:
                        raise ValueError(f"regenerated compact task differs for {compact['id']}")
                else:
                    stream.write(json.dumps(compact,allow_nan=False,separators=(",",":"))+"\n")
        if verifying and stream.readline():
            raise ValueError("preserved primary export contains extra tasks")
    print("Complete formal report",OUT/"FORMAL_REPORT.json")

if __name__=="__main__":
    main()
