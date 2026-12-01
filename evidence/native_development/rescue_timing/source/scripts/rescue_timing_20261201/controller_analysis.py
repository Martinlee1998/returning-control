"""Ordered calibration and receipt accounting for separately charged rotations with disjoint rooms within each rotation."""
from collections import Counter, defaultdict

import numpy as np

from scripts.rescue_timing_20261201.controller_inputs import (
    Archive, CONTROLLER, STUDY, NATIVE, DELAYS, ROLES, MissingPath, data, freeze, has_vector, k2_calls,
    read, read_lines,
)
from scripts.rescue_timing_20261201.controller_model import POLICIES, materialize, propose_initial

FITTED=CONTROLLER/"FITTED.json"
CUTS=CONTROLLER/"CALIBRATED.json"
ROUTES=CONTROLLER/"ASSESSMENT_ROUTES.json"
LEDGER_DONE=STUDY/"stage3"/"CONTROLLER_DONE.json"
ORIGINAL_TRIGGER={"base":866,"expert":62}
SEED=202612010903
DRAWS=5000


def count_sets(banks):
    counts=Counter(z[0] for bank in banks for z in bank)
    return {k:counts[k] for k in ROLES}


def totals(*banks):
    return {k:sum(b[k] for b in banks) for k in ROLES}


def actual_route(t,archive,r):
    return archive.at_route(t,r["branch"],r["calls"],r["trial"])


def request_branch(error,rotation,policy,stage):
    assert error.arm in DELAYS
    request=NATIVE/"requests"/error.arm/f"{error.id}.json"
    if (NATIVE/"pending"/error.arm/f"{error.id}.json").exists():
        return dict(task_id=error.id,arm=error.arm,state="pending_infrastructure")
    if not request.exists():
        freeze(request,dict(task_id=error.id,arm=error.arm,rotation=rotation,controller=policy,stage=stage,
                            reason="next_required_ordered_REF_win_label" if stage=="calibration" else "admitted_delay_suffix"))
    return dict(task_id=error.id,arm=error.arm,state="awaiting_verified_native_path")


def collection_phase(config,j,rows,bank,policy,archive,permit_requests=True):
    # Read only the calibration role's reference labels.
    names={t["id"]:t for t in rows}
    references={i:archive.actual(i,"REF") for i in names}
    n=sum(t["eligible"] for t in rows)
    n_cond=sum(t["eligible"] and references[t["id"]].won for t in rows)
    bounds=config["bands"][(j+1)%3]
    assert (n,n_cond,len(rows))==(bounds["eligible"],bounds["eligible_ref_wins"],bounds["allocated"])
    assert (n+1)//200==1 and (n_cond+1)//200==0
    purchased={i:p.receipts() for i,p in references.items()}
    cold_conditional=count_sets(purchased.values())
    ranked=[]
    for i,t in names.items():
        if t["eligible"] and references[i].won:
            offer=propose_initial(t,bank,policy)
            purchased[i].update(tuple(c)[1:] for c in offer["calls"])
            if offer["score"] is not None:
                ranked.append((offer["score"],i,offer))
    ranked.sort()
    visited=[]
    cutoff=None
    for score,i,offer in ranked:
        t=names[i]
        r=materialize(t,bank,policy,offer)
        try:
            path=actual_route(t,archive,r)
        except MissingPath as error:
            if not permit_requests:
                raise
            return None,request_branch(error,j,policy,"calibration")
        purchased[i].update(path.receipts())
        visited.append(dict(id=i,score=score,plan=r["plan"],branch=r["branch"],lost=not path.won,
                            route=r))
        if not path.won:
            cutoff=score
            break
    return dict(rank=1,eligible=n,eligible_REF_wins=n_cond,rank_conditional=0,
                conditional_reference_only_calibration=cold_conditional,
                cutoff=cutoff,cutoff_display=cutoff if cutoff is not None else "positive infinity",
                examined_REF_wins=len(visited),total_ranked_REF_wins=len(ranked),scanned=visited,
                acquired_calls=count_sets(purchased.values())),None


def calibrate(config):
    if CUTS.exists():
        print("All calibration cutoffs already frozen.")
        return
    models=read(FITTED)["banks"]
    all_rows=data()
    receipts={}
    waits=[]
    archive=Archive()
    for j in range(3):
        band=(j+1)%3
        rows=[r for r in all_rows if r["band"]==band]
        cells={}
        for policy in POLICIES:
            receipt,wait=collection_phase(config,j,rows,models[str(j)]["model"],policy,archive)
            if wait:
                waits.append(dict(rotation=j,controller=policy,**wait))
            else:
                cells[policy]=receipt
        receipts[str(j)]=cells
    if waits:
        print(dict(calibration_pending=waits,complete_cells=sum(map(len,receipts.values()))))
        return
    freeze(CUTS,dict(status="all 12 cutoffs frozen before assessment route/label opening",banks=receipts))
    print("Frozen all 12 calibration cutoffs.")


def seal_routes(rows,models,cal):
    route_plan=[]
    for t in rows:
        j=(t["band"]+1)%3
        bank=models[str(j)]["model"]
        decisions={}
        for policy in POLICIES:
            offer=propose_initial(t,bank,policy)
            cutoff=cal[str(j)][policy]["cutoff"]
            acceptable=t["eligible"] and offer["score"] is not None and (cutoff is None or offer["score"]<cutoff)
            r=materialize(t,bank,policy,offer,accepted=acceptable)
            decisions[policy]=dict(offered=offer["plan"],admit=acceptable,**r)
        route_plan.append(dict(id=t["id"],rotation=j,policy=decisions))
    return route_plan


def training_bill(j,policy,models,all_rows,archive):
    known={r["id"]:r for r in all_rows}
    bank=models[str(j)]["training_ids"]
    assert len(bank)==60 and all(known[i]["band"]==j for i in bank)
    labels=[]
    for i in bank:
        t=known[i]
        owned=archive.actual(i,"REF").receipts()
        owned.update(x[1:] for x in k2_calls(t))
        if has_vector(t["nodes"][0]):
            for branch in ("P2","P4"):
                owned.update(archive.actual(i,branch).receipts())
            if policy=="adaptive":
                for q,a in enumerate(DELAYS,1):
                    node=t["nodes"][q]
                    if has_vector(node):
                        owned.update(archive.actual(i,a).receipts())
                    # Full P2 is needed for the baseline utility and already pays every reached post-probe.
            elif policy=="fixed_delay":
                owned.update(archive.actual(i,"D1").receipts())
            elif policy=="fixed_trigger":
                owned.update(archive.actual(i,"R2").receipts())
        labels.append(owned)
    fit=count_sets(labels)
    if policy=="fixed_trigger":
        # Original gate-fit tasks occur in different rooms and identities than the 736 Stage 3 allocation.
        fit=totals(fit,ORIGINAL_TRIGGER)
    return fit

def role_paths(rows,plans,archive,all_rows,permit_requests=True):
    by_id={t["id"]:t for t in all_rows}
    states={}
    missing=[]
    for record in plans:
        i,j=record["id"],record["rotation"]
        t=by_id[i]
        individual={}
        for policy,route in record["policy"].items():
            try:
                individual[policy]=actual_route(t,archive,route)
            except MissingPath as e:
                if not permit_requests:
                    raise
                missing.append(dict(rotation=j,controller=policy,**request_branch(e,j,policy,"assessment")))
        if len(individual)!=len(POLICIES):
            continue
        ref=archive.actual(i,"REF")
        assert ref.won==rows[i]["branches"]["REF"]["won"]
        chosen=record["policy"]["adaptive"]
        alternative=(archive.at_route(t,"P2",k2_calls(t))
                     if chosen["admit"] and chosen["plan"]=="T" else individual["adaptive"])
        individual["adaptive_T_as_P2"]=alternative
        states[i]=individual
    return states,missing


def summary(ids,states,old,policy,route_map):
    counts=Counter()
    calls=[]
    for i in ids:
        p=states[i][policy]
        ref=old[i]["branches"]["REF"]["won"]
        dpolicy="adaptive" if policy=="adaptive_T_as_P2" else policy
        model=route_map[i]["policy"][dpolicy]
        counts.update(wins=int(p.won),ref_losses=int(ref and not p.won),
                      ref_fail_gains=int(not ref and p.won),native_steps=p.native_steps,
                      assessed_handoffs=int(model["admit"]))
        if model["admit"]:
            counts[f'admitted_plan:{model["plan"]}']+=1
            counts[f'actual_arm:{p.branch}']+=1
        calls.append(p.role_counts())
    return dict(n=len(ids),**counts,calls=totals(*calls))


def front_line(pure,budget):
    possible=[]
    for a,v in pure.items():
        if v["expert"]<=budget:
            possible.append((v["wins"],-v["base"],-v["expert"],a,a,0.0))
    names=list(pure)
    for i,a in enumerate(names):
        x=pure[a]
        for b in names[i+1:]:
            y=pure[b]
            if min(x["expert"],y["expert"])<budget<max(x["expert"],y["expert"]):
                r=(budget-x["expert"])/(y["expert"]-x["expert"])
                possible.append(((1-r)*x["wins"]+r*y["wins"],-((1-r)*x["base"]+r*y["base"]),
                                 -budget,a,b,r))
    if not possible:
        return None
    win,rx,e,a,b,fraction=max(possible)
    return dict(wins=win,base=-rx,expert=-e,arms=[a,b],second_probability=fraction)


def paired(ids,states,old,a,b,rotation_map,upfront,projected_expert_upfront):
    rng=np.random.default_rng(SEED)
    rooms=sorted({old[i]["room"] for i in ids})
    index={r:n for n,r in enumerate(rooms)}
    values=np.zeros((len(rooms),4),dtype=np.int64)
    discord=Counter()
    supports=defaultdict(set)
    sample=[]
    for i in ids:
        p,q=states[i][a],states[i][b]
        w=int(p.won)-int(q.won)
        costs={k:p.role_counts()[k]-q.role_counts()[k] for k in ROLES}
        ref=old[i]["branches"]["REF"]["won"]
        room=old[i]["room"]
        values[index[room]]+=[1,w,costs["base"],costs["expert"]]
        sample.append([w,costs["expert"]])
        label=("gain" if w>0 else "loss")+"_"+("ref_win" if ref else "ref_fail")
        if w:
            discord[label]+=1
            supports[label].add(room)
    D=rng.multinomial(len(rooms),[1/len(rooms)]*len(rooms),size=DRAWS)@values
    raw=values.sum(0)
    fixed={r:sum(f[r] for f in upfront.values()) for r in ROLES}
    complete_diffs=D[:,1:].astype(float)/D[:,:1]
    complete_diffs[:,1]+=fixed["base"]/len(ids)
    complete_diffs[:,2]+=fixed["expert"]/len(ids)
    room_deletion={}
    for n,r in enumerate(rooms):
        rest=raw-values[n]
        room_deletion[r]=dict(n=int(rest[0]),native_win_delta=int(rest[1]),
                              deployment_receiver_delta=int(rest[2]),deployment_expert_delta=int(rest[3]))
    s=np.array(sample)
    choose=rng.multinomial(800,np.repeat(1/len(s),len(s)),size=DRAWS)
    draw=choose@s
    sum_sq=choose@(s*s)
    se=np.sqrt(np.maximum(sum_sq/800-(draw/800)**2,0)/800)
    premium=float(np.mean(list(projected_expert_upfront.values())))
    direction=(draw[:,0]>0)&(draw[:,1]+premium<0)
    support=(draw[:,0]/800-1.96*se[:,0]>0)&((draw[:,1]+premium)/800+1.96*se[:,1]<0)
    early=Counter()
    early_rooms=defaultdict(set)
    for i in ids:
        x=rotation_map[i]["policy"].get(a,rotation_map[i]["policy"]["adaptive"])
        y=rotation_map[i]["policy"].get(b,rotation_map[i]["policy"]["adaptive"])
        ae=x["admit"] and x["plan"] in ("P2","T")
        be=y["admit"] and y["plan"] in ("P2","T")
        name="both" if ae and be else ("candidate_only" if ae else "control_only" if be else "neither")
        early[name]+=1
        early_rooms[name].add(old[i]["room"])
    return dict(candidate=a,control=b,n=len(ids),rooms=len(rooms),
        deployment_delta=dict(wins=int(raw[1]),base=int(raw[2]),expert=int(raw[3])),
        discordances=dict(discord),discordance_rooms={k:len(r) for k,r in supports.items()},
        early_two_action_handbacks=dict(early),early_handback_rooms={k:len(v) for k,v in early_rooms.items()},
        complete_delta_across_three_separate_cycles={r:int(raw[j])+fixed[r] for r,j in (("base",2),("expert",3))},
        bootstrap_95_complete_fixed_upfront_per_task=dict(zip(("wins","base","expert"),
                     np.quantile(complete_diffs,[.025,.975],axis=0).T.tolist(),strict=True)),
        room_deletion_deployment_deltas=room_deletion,
        power_diagnostic_800=dict(assumptions="Historical task-pair rates, independent multinomial draws, frozen decisions and estimated average acquisition premium. This diagnostic does not estimate results of changing the calibration rank.",
            draws=DRAWS,average_projected_acquisition_expert_premium=premium,
            fraction_direction_both=float(direction.mean()),fraction_wald_95_both=float(support.mean())))


def report_result(all_rows,old,states,plans,models,cal,archive):
    idx={t["id"]:t for t in plans}
    ids=list(idx)
    folds={}
    eval_standalone={}
    fit_ledgers={}
    for j in range(3):
        used=[i for i in ids if idx[i]["rotation"]==j]
        cells={}
        for policy in POLICIES:
            estimate=summary(used,states,old,policy,idx)
            fit=training_bill(j,policy,models,all_rows,archive)
            c=cal[str(j)][policy]
            assert c["rank_conditional"]==0
            price=totals(fit,c["acquired_calls"],estimate["calls"])
            illustrative={r:fit[r]+800*c["acquired_calls"][r]/cal_size((j+1)%3)+800*estimate["calls"][r]/len(used)
                          for r in ROLES}
            cells[policy]=dict(deployment=estimate,training=fit,calibration=c["acquired_calls"],
                               observed_complete=price,rate_illustration_800_800=illustrative)
        pure={}
        for arm in ("P1","P2","P4","Pprogress","REF"):
            pure[arm]=dict(wins=sum(old[i]["branches"][arm]["won"] for i in used),
                           **totals(*(old[i]["branches"][arm]["calls"] for i in used)))
        bound=cells["adaptive"]["observed_complete"]["expert"]
        adaptive_wins=cells["adaptive"]["deployment"]["wins"]
        illustrative_budget=cells["adaptive"]["rate_illustration_800_800"]["expert"]
        pure_800={a:{k:v*800/len(used) for k,v in p.items()} for a,p in pure.items()}
        folds[str(j)]=dict(assessment_n=len(used),policies=cells,raw_permanent_controls=pure,
                      affordable_pure_permanents=[a for a,p in pure.items() if p["expert"]<=bound],
                      pure_permanents_adaptive_dominates=[a for a,p in pure.items()
                                                         if bound<=p["expert"] and adaptive_wins>p["wins"]],
                      permanent_mixture_at_adaptive_complete_budget=front_line(pure,bound),
                      permanent_mixture_at_illustrative_800_budget=front_line(pure_800,illustrative_budget))
        fit_ledgers[j]=cells
        cold_ref={r:sum(old[i]["branches"]["REF"]["calls"][r] for i in used) for r in ROLES}
        eval_standalone[str(j)]=dict(wins=pure["REF"]["wins"],actual_deployment=cold_ref,training={r:0 for r in ROLES},
            calibration_reference_only=cal[str(j)]["adaptive"]["conditional_reference_only_calibration"],
            optional_model_training_skipped=True,additional_k2_diagnostics=0,
            total_if_choose_pure_REF_without_calibrating=cold_ref,
            total_if_reproduce_conditional_rank=totals(cold_ref,
                cal[str(j)]["adaptive"]["conditional_reference_only_calibration"]),rank=0)
    contrasts={}
    for baseline in ("permanent","fixed_delay","fixed_trigger","adaptive_T_as_P2"):
        upfront={}
        projected_expert={}
        for j,d in fit_ledgers.items():
            if baseline=="adaptive_T_as_P2":
                upfront[j]={r:0 for r in ROLES}
                projected_expert[j]=0
            else:
                c=d["adaptive"]; b=d[baseline]
                upfront[j]={role:c["training"][role]-b["training"][role]+c["calibration"][role]-b["calibration"][role]
                             for role in ROLES}
                projected_expert[j]=c["training"]["expert"]-b["training"]["expert"] + (
                    800*(c["calibration"]["expert"]-b["calibration"]["expert"])/cal_size((j+1)%3))
        contrasts[baseline]=paired(ids,states,old,"adaptive",baseline,idx,upfront,projected_expert)
    pooled={p:summary(ids,states,old,p,idx) for p in (*POLICIES,"adaptive_T_as_P2")}
    mask=contrasts["adaptive_T_as_P2"]
    pair=contrasts["permanent"]
    delay=contrasts["fixed_delay"]
    passed_parts=dict(
        positive_same_mask_recovery_beyond_one_room=mask["deployment_delta"]["wins"]>0 and
            min(v["native_win_delta"] for v in mask["room_deletion_deployment_deltas"].values())>0,
        adds_earlier_two_action_handback=pair["early_two_action_handbacks"].get("candidate_only",0)>0,
        more_wins_and_lower_complete_expert_cost_than_permanent=pair["deployment_delta"]["wins"]>0 and
            pair["complete_delta_across_three_separate_cycles"]["expert"]<0,
        higher_wins_at_or_below_fixed_delay_complete_expert=delay["deployment_delta"]["wins"]>0 and
            delay["complete_delta_across_three_separate_cycles"]["expert"]<=0,
    )
    return dict(fold_marginal=folds,pooled_marginal_deployment=pooled,rank_zero_conditional_REF=eval_standalone,
                contrasts=contrasts,assessment_ids=len(ids),fresh_gate_parts=passed_parts,
                advancement_supported=all(passed_parts.values()))


def cal_size(band):
    return (245,246,245)[band]


def assess(config):
    cal=read(CUTS)["banks"]
    models=read(FITTED)["banks"]
    all_rows=data()
    if not ROUTES.exists():
        plans=seal_routes(all_rows,models,cal)
        freeze(ROUTES,dict(status="assessment routes freeze before opening their native outcomes",rows=plans))
    plans=read(ROUTES)["rows"]
    old={r["id"]:r for r in read_lines(STUDY.parent/"timing_development_20261201"/"analysis"/"NATIVE_EVIDENCE.jsonl.gz")}
    assert old.keys()=={r["id"] for r in plans}
    archive=Archive()
    states,missing=role_paths(old,plans,archive,all_rows)
    if missing:
        print(dict(assessment_pending=missing,assessments_resolved=len(states)))
        return
    results=report_result(all_rows,old,states,plans,models,cal,archive)
    if not (CONTROLLER/"RESULTS.json").exists():
        freeze(CONTROLLER/"RESULTS.json",results)
    from scripts.rescue_timing_20261201.controller_packet import build_packet
    if not (CONTROLLER/"portable"/"EXPECTED.json.gz").exists():
        build_packet(config,all_rows,old,models,cal,plans,results,archive)
    if not LEDGER_DONE.exists():
        freeze(LEDGER_DONE,dict(complete=True,assessment_tasks=736,controller="all four locked Stage 3 policies"))
    print(dict(assessment_complete=len(states),results=str(CONTROLLER/"RESULTS.json")))
