"""Separate entered-task calibration for a single native handback opportunity.

The caller supplies a pre-assigned fit/calibration/evaluation roster and complete
native triplets. This module never selects, extends or replaces the roster.
"""
from collections import Counter
import math

REFERENCE, PERMANENT, REENTRY = "reference", "permanent", "reentry"
NO_LOSS = (math.inf, math.inf)
KEEP_REFERENCE = (-math.inf, -math.inf)

def has_live_post_entry(task):
    ref=task[REFERENCE]
    entry=ref["entry"]
    if entry is None or len(ref["trace"])<=entry or entry+1>=40:
        return False
    after_first=ref["trace"][entry]
    return not (after_first["native_won"] or after_first["native_done"])

def eligibility(task):
    r=task[REFERENCE]
    entry=r["entry"]
    if entry is None:
        return "no_first_entry"
    if len(r["trace"])<=entry:
        return "first_expert_action_unexecuted"
    after=r["trace"][entry]
    if after["native_won"] or after["native_done"]:
        return "first_expert_terminal"
    if entry+1>=40:
        return "horizon_after_first_expert"
    if r["first_return_risk"] is None:
        return "non_actionable_score_missing"
    return "actionable_handback"

def has_opportunity(task):
    return eligibility(task)=="actionable_handback"

def eligibility_table(tasks):
    categories=("no_first_entry","first_expert_action_unexecuted","first_expert_terminal",
                "horizon_after_first_expert","non_actionable_score_missing","actionable_handback")
    counts={k:dict(tasks=0,reference_successes=0) for k in categories}
    for task in tasks:
        row=counts[eligibility(task)]
        row["tasks"]+=1
        row["reference_successes"]+=int(task[REFERENCE]["outcome"])
    return counts

def score(task):
    state=task[REFERENCE]["first_return_risk"]
    if state is None:
        return None
    return (int(state["repeat"]),state["score"] if "score" in state else state["uncertainty"])

def missed(task, policy):
    if any(task[a].get("execution_status") not in ("completed","policy_failure")
            or type(task[a].get("outcome")) is not bool for a in (REFERENCE,policy)):
        raise ValueError("missing infrastructure outcome cannot be scored")
    return bool(task[REFERENCE]["native_won"] and not task[policy]["native_won"])

def validate_roster(tasks, roster_ids):
    ids=list(roster_ids)
    if len(set(ids))!=len(ids):
        raise ValueError("duplicate frozen task identity")
    seen=set()
    for task in tasks:
        if set(task)!={REFERENCE,PERMANENT,REENTRY}:
            raise ValueError("incomplete triplet")
        ref=task[REFERENCE]
        tid=ref["task"]["id"]
        if tid in seen:
            raise ValueError("duplicate acquired task")
        seen.add(tid)
        prefix_end=40 if ref["entry"] is None else ref["entry"]+1
        probe_ids=[]
        for arm,row in task.items():
            if (row["task"]["id"]!=tid or row.get("execution_status") not in ("completed","policy_failure")
                    or type(row.get("outcome")) is not bool or row["outcome"]!=row["native_won"]):
                raise ValueError(f"{tid} {arm}: missing or inconsistent outcome")
            if (row["entry"]!=ref["entry"] or row["initial_state"]!=ref["initial_state"]
                    or row["trace"][:prefix_end]!=ref["trace"][:prefix_end]
                    or row["first_return_risk"]!=ref["first_return_risk"]
                    or [c for c in row["calls"] if c["step"]<prefix_end]!=
                       [c for c in ref["calls"] if c["step"]<prefix_end]):
                raise ValueError(f"{tid} {arm}: inconsistent common decision prefix")
            last=(row["trace"] or [row["initial_state"]])[-1]
            if (row["native_won"]!=last["native_won"] or row["native_done"]!=last["native_done"] or
                row["execution_status"]=="completed" and (row.get("error") or not (
                    last["native_done"] or last["native_won"] or len(row["trace"])==40)) or
                row["execution_status"]=="policy_failure" and (not row.get("error") or row["outcome"])):
                raise ValueError(f"{tid} {arm}: invalid terminal or failure evidence")
            if has_live_post_entry(task):
                probes=[c["physical_id"] for c in row["calls"] if c["step"]==prefix_end and c["role"]=="base"]
                if len(probes)!=1:
                    raise ValueError(f"{tid} {arm}: missing or repeated handback probe")
                probe_ids.extend(probes)
                if score(task) is None and (not row.get("probe_failure") or
                    row["trace"]!=ref["trace"] or row["outcome"]!=ref["outcome"] or row["calls"]!=ref["calls"]):
                    raise ValueError(f"{tid} {arm}: missing-score fallback differs from reference")
        if len(set(probe_ids))>1:
            raise ValueError(f"{tid}: unequal common handback-probe receipt")
    if seen!=set(ids):
        raise ValueError("acquired rows do not cover the complete frozen roster")

def calibrate(tasks, policy, *, roster_ids, reference_success_only=False, all_entered=False):
    if policy not in (REENTRY, PERMANENT):
        raise ValueError("unknown return policy")
    tasks=list(tasks)
    validate_roster(tasks,roster_ids)
    keys=[]
    for task in tasks:
        ref=task[REFERENCE]
        if ref["entry"] is None or (not all_entered and not has_opportunity(task)):
            continue
        if reference_success_only and not ref["native_won"]:
            continue
        key=score(task)
        if key is None:
            assert not missed(task,policy),"no return opportunity yet outcomes differ"
        keys.append(key if key is not None and missed(task,policy) else NO_LOSS)
    # alpha=1/200 exactly; strict inequality at a finite cutoff preserves tied-key validity.
    rank=(len(keys)+1)//200
    threshold=sorted(keys)[rank-1] if rank else KEEP_REFERENCE
    return dict(n=len(keys),rank=rank,threshold=threshold,finite_losses=sum(k!=NO_LOSS for k in keys))

def counterfactual(task, policy, threshold):
    key=score(task)
    returned=key is not None and key<threshold
    arm=policy if returned else REFERENCE
    row=task[arm]
    calls=Counter(c["role"] for c in row["calls"])
    return dict(returned=returned,won=int(row["native_won"]),miss=int(missed(task,arm)),
                base_calls=calls["base"],expert_calls=calls["expert"],native_actions=len(row["trace"]),
                reentered=row["reentry"] is not None,entered=row["entry"] is not None,
                handback_opportunity=has_opportunity(task),
                reference_won_with_opportunity=bool(task[REFERENCE]["native_won"] and has_opportunity(task)),
                reference_won_entered=task[REFERENCE]["native_won"] and row["entry"] is not None)

def deploy(tasks,*,roster_ids,policy,threshold):
    tasks=list(tasks)
    validate_roster(tasks,roster_ids)
    return [counterfactual(t,policy,threshold) for t in tasks]

def acquisition(tasks, policy):
    # The policy-specific calibration design acquires the reference plus its alternative.
    # A common physical request within that task is acquired once to label both arms.
    acquired=Counter()
    for task in tasks:
        by_role={role:set() for role in ("base","expert")}
        for arm in (REFERENCE,policy):
            for c in task[arm]["calls"]:
                by_role[c["role"]].add(c["physical_id"])
        for role,ids in by_role.items():
            acquired[role]+=len(ids)
    return dict(acquired)

def validate_fixtures():
    def task(risk, perm, reentry, ref=True, entered=True):
        result={}
        for arm,won in [(REFERENCE,ref),(PERMANENT,perm),(REENTRY,reentry)]:
            result[arm]=dict(entry=1 if entered else None,reentry=None,native_won=won,outcome=won,
                execution_status="completed",initial_state=dict(native_done=False,native_won=False),
                first_return_risk={"repeat":False,"uncertainty":risk} if entered else None,
                native_done=True,error=None,calls=[dict(step=2,role="base",physical_id=17)] if entered else [],
                trace=([dict(native_done=False,native_won=False) for _ in range(2)] if entered else [])
                      +[dict(native_done=True,native_won=won)])
        return result
    one=task(.1,False,True)
    other=task(.2,True,False)
    easy=task(.05,True,True)
    def check(rows,policy,**kwargs):
        ids=[str(i) for i in range(len(rows))]
        triplets=[{a:dict(e,task={"id":tid}) for a,e in t.items()} for tid,t in zip(ids,rows)]
        return calibrate(triplets,policy,roster_ids=ids,**kwargs)
    cal=[one,other]+[easy]*197
    p=check(cal,PERMANENT)
    r=check(cal,REENTRY)
    assert p["rank"]==1 and p["threshold"]==(0,.1) and r["threshold"]==(0,.2)
    assert not counterfactual(one,PERMANENT,p["threshold"])["returned"]
    assert counterfactual(one,REENTRY,r["threshold"])["returned"]
    assert check(cal[:-1],PERMANENT)["threshold"]==KEEP_REFERENCE
    assert check([easy]*199,PERMANENT)["threshold"]==NO_LOSS
    assert check([easy]*197+[task(0,False,False,ref=False)]*2,
                     PERMANENT,reference_success_only=True)["rank"]==0
    assert check(cal+[task(0,True,True,entered=False)],PERMANENT)["n"]==199
    terminal=task(0,True,True)
    for arm in terminal.values():
        arm["first_return_risk"]=None
        arm["trace"]=arm["trace"][:2]
        arm["calls"]=[]
        arm["trace"][-1].update(native_done=True,native_won=True)
    assert check([terminal]*199,REENTRY)["n"]==0
    assert check([terminal]*199,REENTRY,all_entered=True)["threshold"]==NO_LOSS
    assert not counterfactual(terminal,REENTRY,NO_LOSS)["returned"]
    broken=task(.1,False,True)
    broken[REFERENCE].update(execution_status="pending_infrastructure",outcome=None,native_won=None)
    try:
        check([broken],PERMANENT)
    except ValueError:
        pass
    else:
        raise AssertionError("missing reference outcome accepted")
    try:
        calibrate([],PERMANENT,roster_ids=["frozen-missing"])
    except ValueError:
        pass
    else:
        raise AssertionError("missing roster row accepted")

if __name__=="__main__":
    validate_fixtures()
    print("Strict threshold, terminal policy, conditional rank and separate-cutoff fixtures passed.")
