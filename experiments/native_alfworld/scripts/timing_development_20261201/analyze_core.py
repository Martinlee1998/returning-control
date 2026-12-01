"""Pure timing-study arithmetic. No access to native ledgers."""
from collections import Counter, defaultdict
from itertools import product

import numpy as np

ROLES = ("base","expert")
RAW = ("P1","P2","R1","R2","P4","REF","Pprogress")
PERMANENT = ("P1","P2","P4","Pprogress","REF")
HORIZONS = (736,800,5000,10000,20000)
SEED = 202612010502
DRAWS = 5000
ORIGINAL = {a:(a,a,a) for a in ("P1","R1","P2","R2","P4","Pprogress")}
CROSSED = {"R2_at_P2_order":("R2","P2","R2"),
           "P2_at_R2_order":("P2","R2","P2"),
           "R2_at_P2_mask":("R2","P2","P2")}
ORIGINAL.update(CROSSED)
LEARNED = dict({a:(a,a,a) for a in ("P2","R2","P4")},**CROSSED)


def bill(costs):
    return {role:sum(c[role] for c in costs) for role in ROLES}


def count_receipts(items):
    c = Counter(x[0] for x in items)
    return {role:c[role] for role in ROLES}


def old_gate_required(*policies):
    return any(a in ("R1","R2") for a in policies)


def begin_training(banks, head=None, gate=False, mode="full"):
    out = {}
    for stage,screen in (("available_pilot",False),("standalone_screened_pilot",True)):
        accum = Counter()
        for item in banks:
            owned = set()
            if head is not None:
                owned |= item.get(f"{head}_{mode}",set())
                if screen:
                    owned |= item["screen"]
            if gate:
                owned |= item["old_gate"]
            accum.update(count_receipts(owned))
        out[stage] = {r:accum[r] for r in ROLES}
    return out


def ref_loss(row, alt):
    return row["branches"]["REF"]["won"] and not row["branches"][alt]["won"]


def score(row, encoder, head):
    value = row["scores"][encoder].get(head)
    return tuple(value) if value is not None else None


def exact_cutoff(rows, encoder, head, target, risk):
    eligible = [r for r in rows if r["eligible"] and (risk=="marginal" or r["branches"]["REF"]["won"])]
    keys = sorted(k for r in eligible if ref_loss(r,target)
                  and (k:=score(r,encoder,head)) is not None)
    rank = (len(eligible)+1)//200
    cutoff = keys[rank-1] if rank and rank<=len(keys) else None
    return rank,cutoff,len(eligible),len(keys)


def calibration(rows, encoder, head, target, risk, mode):
    rank, cutoff, n, finite_losses = exact_cutoff(rows,encoder,head,target,risk)
    all_order = sorted((k,r["id"],r) for r in rows if r["eligible"]
                       and (k:=score(r,encoder,head)) is not None)
    rows_by_id = {r["id"]:r for r in rows}
    purchased = {}
    for r in rows:
        i = r["id"]
        ref = r["branches"]["REF"]["receipts"]
        if mode=="full_pairs":
            purchased[i] = ref | r["branches"][target]["receipts"]
        elif mode=="ref_first":
            checkpoint_probe = r["diagnostics"][head] if rank and r["eligible"] and r["branches"]["REF"]["won"] else set()
            purchased[i] = ref | checkpoint_probe
        else:
            assert mode=="prefix_first" and risk=="marginal"
            purchased[i] = r["prefixes"][head].copy()
    visited,tested,losses = [],[],0
    stop = None
    if rank:
        for k,i,r in all_order:
            if mode=="prefix_first":
                purchased[i] |= r["branches"]["REF"]["receipts"]
                visited.append(i)
            if r["branches"]["REF"]["won"]:
                tested.append(i)
                purchased[i] |= r["branches"][target]["receipts"]
                if ref_loss(r,target):
                    losses += 1
                    if losses==rank:
                        stop = k
                        break
    assert stop==cutoff
    return rank,cutoff,dict(
        eligible=n,rank=rank,finite_losses=finite_losses,
        cutoff=list(cutoff) if cutoff is not None else "positive infinity" if rank else "keep REF",
        reference_suffixes_opened=len(visited) if mode=="prefix_first" else len(rows),
        alternatives_opened=len(rows) if mode=="full_pairs" else len(tested),
        relevant_REF_losses_observed=losses,
        calls=bill([count_receipts(purchased[i]) for i in rows_by_id]),
    )


def result_path(row,execute,admit,head=None):
    if admit or head is None:
        out = row["branches"][execute]
        return dict(out,admitted=bool(admit))
    ref = row["branches"]["REF"]
    actual = row["reject_calls"][head]
    return dict(ref,calls=actual,admitted=False,returned=False,branch="REF",
                probe_attempted=bool(row["diagnostics"][head]),
                extra_rejected_receiver=actual["base"]-ref["calls"]["base"])


def deployment(rows, encoder, execute, head, rank, cutoff):
    states = []
    for r in rows:
        key = score(r,encoder,head)
        admit = bool(rank and r["eligible"] and key is not None and (cutoff is None or key<cutoff))
        states.append(result_path(r,execute,admit,head))
    return states


def summarize(rows, states):
    n = len(rows)
    counts = Counter()
    patterns = Counter()
    for r,s in zip(rows,states,strict=True):
        f = r["branches"]["REF"]["won"]
        rank = r["eligible"]
        counts.update({
            "wins":s["won"],"ref_losses":f and not s["won"],"ref_failure_gains":not f and s["won"],
            "eligible":rank,"eligible_ref_wins":rank and f,
            "returned":s["returned"],"admitted":s["admitted"],"native_steps":s["native_steps"],
            "diagnostic_probes":s["probe_attempted"],
            "extra_receiver_calls_on_rejection":s.get("extra_rejected_receiver",0),
        })
        patterns[s["branch"]] += 1
    return dict(n=n,**counts,calls=bill([s["calls"] for s in states]),
                executed_by_role=bill([s["executed_by_role"] for s in states]),
                branches=dict(patterns),coverage=counts["admitted"]/counts["eligible"] if counts["eligible"] else None,
                marginal_loss=counts["ref_losses"]/counts["eligible"] if counts["eligible"] else None,
                conditional_loss=counts["ref_losses"]/counts["eligible_ref_wins"] if counts["eligible_ref_wins"] else None)


def paired(rows, baseline, candidate, fixed_difference=None):
    fields=("wins","receiver","expert","ref_losses","native_steps")
    groups=defaultdict(lambda: np.zeros(1+len(fields),dtype=np.int64))
    gains=defaultdict(lambda: {"gains":0,"losses":0})
    for t,a,b in zip(rows,baseline,candidate,strict=True):
        f=t["branches"]["REF"]["won"]
        d=int(b["won"])-int(a["won"])
        groups[t["room"]] += [1,d,b["calls"]["base"]-a["calls"]["base"],b["calls"]["expert"]-a["calls"]["expert"],
                              int(f and not b["won"])-int(f and not a["won"]),b["native_steps"]-a["native_steps"]]
        gains[t["room"]]["gains"]+=d>0
        gains[t["room"]]["losses"]+=d<0
    rooms=sorted(groups)
    x=np.stack([groups[k] for k in rooms])
    w=np.random.default_rng(SEED).multinomial(len(x),[1/len(x)]*len(x),size=DRAWS)
    total=x.sum(0)
    boots=w@x
    fixed=fixed_difference or {r:0 for r in ROLES}
    rates=boots[:,1:]/boots[:,:1]
    full=rates.copy()
    for i,role in ((1,"base"),(2,"expert")):
        full[:,i]+=fixed[role]/len(rows)
    leave=total-x
    return {
        "n":int(total[0]),"rooms":len(rooms),"gains":sum(g["gains"] for g in gains.values()),
        "losses":sum(g["losses"] for g in gains.values()),
        "gain_rooms":sum(g["gains"]>0 for g in gains.values()),"loss_rooms":sum(g["losses"]>0 for g in gains.values()),
        "delta":dict(zip(fields,total[1:].tolist(),strict=True)),
        "full_role_delta":{role:int(total[i])+fixed[role] for role,i in (("base",2),("expert",3))},
        "room_bootstrap_95_per_task":dict(zip(fields,np.quantile(rates,[.025,.975],axis=0).T.tolist(),strict=True)),
        "room_bootstrap_95_full_per_task":dict(zip(fields,np.quantile(full,[.025,.975],axis=0).T.tolist(),strict=True)),
        "leave_one_room_out":{
            k:dict(n=int(a[0]),**dict(zip(fields,a[1:].tolist(),strict=True)),
                   full_expert=int(a[3])+fixed["expert"],full_receiver=int(a[2])+fixed["base"]) for k,a in zip(rooms,leave,strict=True)
        },
    }


def triplets(rows):
    out={''.join(map(str,x)):0 for x in product((0,1),repeat=3)}
    per_room=defaultdict(Counter)
    by_pattern=defaultdict(list)
    for r in rows:
        key="".join(str(int(r["branches"][a]["won"])) for a in ("REF","P2","R2"))
        out[key]+=1
        per_room[r["room"]][key]+=1
        by_pattern[key].append(r)
    return {"counts":out,"room_cells":dict(per_room),
            "calls_by_pattern":{key:{a:bill([r["branches"][a]["calls"] for r in pattern])
                                     for a in ("REF","P2","R2")} for key,pattern in by_pattern.items()},
            "ref_win_rescues":out["101"],"ref_win_spoils":out["110"],
            "rescue_rooms":sum(c["101"]>0 for c in per_room.values()),
            "spoil_rooms":sum(c["110"]>0 for c in per_room.values())}


def overlap(a,b):
    out=Counter()
    for p,r in zip(a,b,strict=True):
        x,y=p["admitted"],r["admitted"]
        out["both" if x and y else "left_only" if x else "right_only" if y else "neither"]+=1
    return dict(out)


def overlap_triplets(rows,left,right):
    cells=defaultdict(lambda: defaultdict(list))
    for row,p,r in zip(rows,left,right,strict=True):
        x,y=p["admitted"],r["admitted"]
        group="both" if x and y else "P2_only" if x else "R2_only" if y else "neither"
        key="".join(str(int(row["branches"][a]["won"])) for a in ("REF","P2","R2"))
        cells[group][key].append((row,p,r))
    return {group:{key:{"tasks":len(cases),
                        "P2_native_wins":sum(p["won"] for _,p,_ in cases),
                        "R2_native_wins":sum(r["won"] for _,_,r in cases),
                        "P2_calls":bill([p["calls"] for _,p,_ in cases]),
                        "R2_calls":bill([r["calls"] for _,_,r in cases])}
                       for key,cases in v.items()} for group,v in cells.items()}


def total_accounts(fit,cal,deploy,ncal,ndep):
    return {
        "training_and_gate":fit,"calibration":cal,"deployment":deploy,
        "actual_complete":{r:fit[r]+cal[r]+deploy[r] for r in ROLES},
        "rate_illustration_800_cal":{str(n):{r:fit[r]+800*cal[r]/ncal+n*deploy[r]/ndep for r in ROLES}
                                      for n in HORIZONS if n!=736},
    }


def evaluate(rows, training_banks):
    gate_only=begin_training(training_banks,gate=True)["available_pilot"]
    assert gate_only=={"base":866,"expert":62}
    raw={a:[result_path(r,a,r["branches"][a]["returned"]) for r in rows] for a in RAW}
    raw_summaries={key:summarize(rows,value) for key,value in raw.items()}
    raw_pairs={}
    for a,b in (("P4","R2"),("P2","R2"),("P1","R2"),("Pprogress","R2"),("REF","R2"),("R1","R2")):
        diff=gate_only if not old_gate_required(a) else None
        raw_pairs[f"{b}_minus_{a}"]=paired(rows,raw[a],raw[b],diff)
    family={}
    for key in sorted({r["family"] for r in rows}):
        indices=[i for i,r in enumerate(rows) if r["family"]==key]
        selected=[rows[i] for i in indices]
        family[key]={a:summarize(selected,[raw[a][i] for i in indices]) for a in RAW}
        family[key]["REF_P2_R2"]=triplets(selected)
    frontier={}
    for n in HORIZONS:
        totals={a:{"wins":v["wins"]*n/len(rows),
                   "base":v["calls"]["base"]*n/len(rows)+(gate_only["base"] if old_gate_required(a) else 0),
                   "expert":v["calls"]["expert"]*n/len(rows)+(gate_only["expert"] if old_gate_required(a) else 0)}
                for a,v in raw_summaries.items()}
        def exact_expert(a):
            gate = gate_only["expert"]*len(rows) if old_gate_required(a) else 0
            return raw_summaries[a]["calls"]["expert"]*n+gate

        r=totals["R2"]
        frontier[str(n)]={
            "complete_expected_counts":totals,
            "affordable_permanents":[a for a in PERMANENT if exact_expert(a)<=exact_expert("R2")],
            "permanents_R2_can_match_or_undercut":[a for a in PERMANENT if exact_expert("R2")<=exact_expert(a)],
            "permanents_R2_dominates":[a for a in PERMANENT if exact_expert("R2")<=exact_expert(a) and r["wins"]>totals[a]["wins"]],
        }
    availability = {
        a:{"valid_scores":sum(r["scores"]["original"].get(a) is not None for r in rows),
           "no_score_among_original_eligible":sum(r["eligible"] and r["scores"]["original"].get(a) is None for r in rows),
           "unavailable_with_attempt":sum(r["scores"]["original"].get(a) is None and bool(r["diagnostics"][a]) for r in rows),
           "fallback_reasons":dict(Counter(r["branches"][a]["fallback_reason"] or "none" for r in rows))}
        for a in RAW if a!="REF"
    }
    output=dict(raw=raw_summaries,raw_pairs=raw_pairs,raw_by_family=family,raw_frontier=frontier,
                checkpoint_availability=availability,
                raw_same_timing_triplets=triplets(rows),calibrated={})
    for encoder,connect in (("original",ORIGINAL),("learned",LEARNED)):
        summaries={}
        for risk in ("marginal","conditional"):
            states=defaultdict(dict)
            fold_output=[]
            for band in range(3):
                assess=[r for r in rows if r["band"]==band]
                cal=[r for r in rows if r["band"]!=band]
                policies={}
                fold_states={}
                for name,(execute,head,target) in connect.items():
                    policy={"schedules":{}}
                    schedule_names=("full_pairs","ref_first","prefix_first") if risk=="marginal" else ("full_pairs","ref_first")
                    for mode in schedule_names:
                        rank,cut,acquire=calibration(cal,encoder,head,target,risk,mode)
                        outcomes=deployment(assess,encoder,execute,head,rank,cut)
                        if name in fold_states:
                            assert outcomes==fold_states[name]
                        fold_states[name]=outcomes
                        summary=summarize(assess,outcomes)
                        fit=begin_training(training_banks,head if encoder=="learned" else None,
                                           old_gate_required(execute,head if encoder=="learned" else target,target),
                                           "full" if mode=="full_pairs" else "sufficient")
                        policy.update(deployment=summary)
                        policy["schedules"][mode]=dict(calibration=acquire,
                            accounts={key:total_accounts(v,acquire["calls"],summary["calls"],len(cal),len(assess))
                                      for key,v in fit.items()})
                        states[name].update({r["id"]:s for r,s in zip(assess,outcomes,strict=True)})
                    policies[name]=policy
                fold_output.append(dict(band=band,n_cal=len(cal),n_assess=len(assess),policies=policies,
                    P2_R2_mask_overlap=overlap(fold_states["P2"],fold_states["R2"])))
            p={a:[s[r["id"]] for r in rows] for a,s in states.items()}
            pooled={a:summarize(rows,x) for a,x in p.items()}
            summaries[risk]=dict(folds=fold_output,pooled=pooled,
                P2_R2_mask_overlap=overlap(p["P2"],p["R2"]),
                P2_R2_outcomes_and_costs_by_mask=overlap_triplets(rows,p["P2"],p["R2"]),
                same_P2_mask_outcomes_and_costs=overlap_triplets(rows,p["P2"],p["R2_at_P2_mask"]),
                paired_vs_P2={a:paired(rows,p["P2"],p[a]) for a in p if a!="P2"},
                R2_paired_vs_P4=paired(rows,p["P4"],p["R2"]))
        output["calibrated"][encoder]=summaries
    return output
