"""Stratified paired analysis for the verified 180-game rescue-timing study."""
from collections import Counter
import argparse
import gzip
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

STUDY=Path("results/rescue_timing_20261201")
LEDGER=STUDY/"newledger"
OLD=Path("results/timing_development_20261201/analysis/NATIVE_EVIDENCE.jsonl.gz")
OUT=STUDY/"analysis"
DELAY={"D0":0,"D1":1,"D2":2}
CONTROLS=("P2","R2","REF","P1","P4","Pprogress")
ARMS=(*DELAY,*CONTROLS)
SEED=202612010903
DRAWS=5000
ROLES=("base","expert")
GATE={"base":866,"expert":62}
HORIZONS=(180,736,800,5000,10000,20000)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return list(map(json.loads,f))


def sha_order(seed,t):
    return hashlib.sha256(f'{seed}|{t["id"]}'.encode()).hexdigest(),t["id"]


def frozen_assignment():
    config=read(STUDY/"CONFIG.json")
    roster=read(STUDY/"ROSTER.json")
    old=rows(OLD)
    assert len(old)==config["source_tasks"]==736
    assert sum(x["eligible"] for x in old)==639
    assert sum(x["eligible"] and x["branches"]["REF"]["won"] for x in old)==373
    assert config["alpha"]==.005 and config["max_burst_actions"]==3 and config["burst_limit"]==1
    assert config["expert_window_actions_including_entry"]==8 and config["native_horizon"]==40
    assert config["receiver_actions_before_burst"]=={a:d+1 for a,d in DELAY.items()}
    assert config["fresh_ids_allocated"]==0
    frame={b:[r for r in old if r["band"]==b] for b in range(3)}
    selected=[r for group in frame.values()
              for r in sorted(group,key=lambda x:sha_order(config["selection_seed"],x))[:60]]
    selected.sort(key=lambda x:sha_order(config["execution_seed"],x))
    assert [r["id"] for r in selected]==[r["id"] for r in roster["tasks"]]
    populations={b:len(v) for b,v in frame.items()}
    assert populations=={int(k):v for k,v in roster["frame_size_per_band"].items()}
    assert len(selected)==roster["tasks_selected"]==config["tasks"]==180
    assert len({r["room"] for r in selected})==roster["room_count"]==55
    for a,b in zip(selected,roster["tasks"],strict=True):
        assert all(a[k]==b[k] for k in ("id","room","family","band"))
        assert b["sampling_weight"]==populations[a["band"]]/60
    return config,selected,populations


def decode_arm(row,arm):
    assert row["rescue_allowance"]==3
    steps=row["native_steps"]
    calls=row["call_receipts"]
    assert type(row["won"]) is bool and steps<=40
    assert row["execution_status"] in ("completed","policy_failure")
    assert all(0<=c[0]<=steps and c[1] in ROLES for c in calls)
    counts=Counter(c[1] for c in calls)
    assert counts==Counter(row["calls"])
    last={c[0]:c[1] for c in calls}
    executed=Counter(last[i] for i in range(steps))
    assert executed==Counter(row["native_actions_by_role"])
    probe=row["release_probe"]
    release=probe["step"] if probe is not None and probe["status"]=="valid" else None
    checkpoint=row["rescue_checkpoint"]
    start=row["rescue_start"]
    burst=[c for c in calls if start is not None and c[0]>=start and c[1]=="expert"]
    if release is None:
        assert start is None and checkpoint is None and row["fallback_reason"]
        reason=row["fallback_reason"]
    else:
        assert release==row["entry"]+2 and last[release]=="base"
        assert checkpoint is None or checkpoint==release+1
        if start is not None:
            assert start==checkpoint+DELAY[arm]
            assert [c[0] for c in burst]==list(range(start,start+len(burst)))
            assert burst and len(burst)<=3 and burst[-1][0]<row["entry"]+8
            assert not any(c[0]==start and c[1]=="base" for c in calls)
            reason="burst_purchased"
        elif row["won"]:
            reason="won_before_burst"
        elif row["execution_status"]=="policy_failure":
            reason="policy_failure_before_burst"
        else:
            assert row["native_done"] or steps==40
            reason="terminal_or_horizon_before_burst"
    return dict(won=row["won"],native_steps=steps,entered_at=row["entry"],release_step=release,
                rescue_checkpoint=checkpoint,burst_start=start,
                burst_calls=len(burst),burst_executed=sum(c[0]<steps for c in burst),
                outcome_path=reason,execution_status=row["execution_status"],native_done=row["native_done"],
                calls={k:counts[k] for k in ROLES},executed={k:executed[k] for k in ROLES},
                receipts={tuple(c[1:]) for c in calls})

def require_complete(config,selected):
    verified=read(LEDGER/"VERIFIED.json")
    assert verified["complete"] is True and verified["tasks"]==config["tasks"]==180
    assert verified["scheduled_paths"]==config["expected_new_scheduled_records"]==540
    ids={r["id"] for r in selected}
    checks={r["id"]:r for r in verified["rows"]}
    assert len(checks)==len(verified["rows"])==180 and checks.keys()==ids
    for arm in DELAY:
        assert {q.stem for q in (LEDGER/"records"/arm).glob("*.json")}==ids
    for v in checks.values():
        assert set(v["arms"])==set(DELAY)
    return verified,checks


def source_inputs():
    cfg,old,frame=frozen_assignment()
    verified,checks=require_complete(cfg,old)
    compact_rows=rows(LEDGER/"portable"/"NATIVE_RESCUE_TASKS.jsonl.gz")
    compact={q["id"]:q for q in compact_rows}
    assert len(compact)==len(compact_rows)==180 and compact.keys()==checks.keys()
    selected=[]
    physical=set()
    for parent in old:
        i=parent["id"]
        study={}
        checked=checks[i]
        assert (checked["room"],checked["originally_eligible"],checked["ref_won"])==(
            parent["room"],parent["eligible"],parent["branches"]["REF"]["won"])
        ver=checked["arms"]
        source=compact[i]
        assert all(source[k]==parent[k] for k in ("room","family","band"))
        assert source["original_eligibility"]==parent["original_eligibility"]
        assert source["sampling_weight"]==frame[parent["band"]]/60
        for name in ("REF","P2","R2","P1","P4"):
            anchor=source["branches"][name]
            archived=parent["branches"][name]
            assert all(anchor[k]==archived[k] for k in ("native_steps","won","calls"))
        for arm in DELAY:
            raw=source["branches"][arm]
            trial=study[arm]=decode_arm(raw,arm)
            value=ver[arm]
            assert (
                trial["won"],trial["native_steps"],trial["execution_status"],trial["release_step"],
                trial["rescue_checkpoint"],trial["burst_start"],raw["fallback_reason"],raw["error"]
            )==(
                value["won"],value["steps"],value["status"],value["release"],value["checkpoint"],
                value["start"],value["fallback"],value["error"]
            )
            assert Counter(trial["calls"])==Counter(value["calls_by_role"])
            assert Counter(trial["executed"])==Counter(value["actions_by_role"])
            physical.update(trial["receipts"])
        assert len({v["release_step"] for v in study.values()})==1
        assert len({v["entered_at"] for v in study.values()})==1
        assert study["D0"]["release_step"] is not None or all(
            v["won"]==parent["branches"]["REF"]["won"] for v in study.values()
        )
        paths={a:dict(parent["branches"][a]) for a in CONTROLS}
        paths.update(study)
        selected.append(dict(id=i,room=parent["room"],family=parent["family"],band=parent["band"],
                             originally_eligible=parent["eligible"],arms=paths))
    assert sum(t["arms"][a]["native_steps"] for t in selected for a in DELAY)==verified["native_steps"]
    per_task=Counter()
    for row in selected:
        per_task.update(k[0] for k in set().union(*(row["arms"][a]["receipts"] for a in DELAY)))
    metadata={k:v for k,v in verified.items() if k!="rows"}
    return selected,frame,dict(verification=metadata,
        logical_unique_collecting_three_new_arms={r:per_task[r] for r in ROLES},
        physical_unique_by_source_and_role={f"{source}/{role}":n for (source,role),n in
            Counter((source,role) for role,source,_ in physical).items()})


def design_coordinates(rows,population):
    b=np.asarray([t["band"] for t in rows])
    n=np.asarray([sum(b==k) for k in range(3)])
    size=np.asarray([population[k] for k in range(3)])
    assert n.tolist()==[60,60,60] and sum(size)==736
    return b,n,size,size[b]/n[b]


def bootstraps(rows,b,size):
    rng=np.random.default_rng(SEED)
    weights=np.zeros((DRAWS,len(rows)),dtype=float)
    all_rooms=sorted({r["room"] for r in rows})
    loo=np.zeros((len(all_rooms),len(rows)),dtype=float)
    for band in range(3):
        keys=sorted({r["room"] for r in rows if r["band"]==band})
        index={r:i for i,r in enumerate(keys)}
        which=[i for i,t in enumerate(rows) if t["band"]==band]
        assignments=np.asarray([index[rows[i]["room"]] for i in which])
        draws=rng.multinomial(len(keys),np.repeat(1/len(keys),len(keys)),size=DRAWS)
        translated=draws[:,assignments]
        weights[:,which]=size[band]*translated/translated.sum(axis=1)[:,None]
        for q,r in enumerate(all_rooms):
            keep=np.asarray([rows[i]["room"]!=r for i in which])
            loo[q,which]=size[band]*keep/keep.sum()
    return weights,loo,all_rooms


def metric_arrays(rows,arm):
    refs=np.asarray([t["arms"]["REF"]["won"] for t in rows],dtype=bool)
    eligible=np.asarray([t["originally_eligible"] for t in rows],dtype=bool)
    paths=[t["arms"][arm] for t in rows]
    won=np.asarray([p["won"] for p in paths],dtype=bool)
    return {
        "wins":won,"ref_losses":eligible&refs&~won,"new_non_ref_wins":~refs&won,
        "base":np.asarray([p["calls"]["base"] for p in paths]),
        "expert":np.asarray([p["calls"]["expert"] for p in paths]),
        "native_steps":np.asarray([p["native_steps"] for p in paths]),
    }


def fit_charge(arm,role):
    return GATE[role] if arm=="R2" else 0


def tabulate(rows,arm,m,weights):
    n=len(rows)
    totals={k:int(v.sum()) for k,v in m.items()}
    scaled={k:float(weights@v) for k,v in m.items()}
    out=dict(raw=totals,weighted_to_736=scaled,weighted_mean_per_task={k:v/736 for k,v in scaled.items()},
             upfront_gate_calls={r:fit_charge(arm,r) for r in ROLES},
             raw_complete_calls={r:totals[r]+fit_charge(arm,r) for r in ROLES},
             projected_complete_calls={str(n0):{r:scaled[r]*n0/736+fit_charge(arm,r) for r in ROLES}
                                       for n0 in HORIZONS})
    eligible=np.array([t["originally_eligible"] for t in rows])
    ref_win=np.array([t["arms"]["REF"]["won"] for t in rows])
    for risk,subset in (("marginal",eligible),("conditional",eligible&ref_win)):
        n_risk=float(weights@subset)
        out[f"weighted_empirical_{risk}_loss"]=scaled["ref_losses"]/n_risk if n_risk else None
    if arm=="R2":
        starts=Counter(t["arms"][arm]["reentry"] for t in rows if t["arms"][arm]["reentry"] is not None)
        out["observed_signal_burst_starts"]=dict(starts)
    if arm in DELAY:
        p=[t["arms"][arm] for t in rows]
        distribution=Counter(q["outcome_path"] for q in p)
        out.update(k2_release=sum(q["release_step"] is not None for q in p),
            live_after_one=sum(q["rescue_checkpoint"] is not None for q in p),
            purchased_burst=sum(q["burst_start"] is not None for q in p),
            burst_actions_purchased=sum(q["burst_calls"] for q in p),
            burst_actions_executed=sum(q["burst_executed"] for q in p),
            purchased_burst_lengths=dict(Counter(q["burst_calls"] for q in p if q["burst_calls"])),
            purchased_burst_start_action_indices=dict(Counter(q["burst_start"] for q in p if q["burst_calls"])),
            actual_receiver_actions_before_purchase=dict(Counter(q["burst_start"]-q["release_step"]
                                                                 for q in p if q["burst_calls"])),
            early_terminal_and_fallback=dict(distribution),
            early_terminal_and_fallback_weighted_to_736={
                reason:float(weights@np.array([q["outcome_path"]==reason for q in p])) for reason in distribution})
        assert sum(distribution.values())==n
    return out


def compare(rows,name_a,name_b,metrics,weights,bootstrap,loo,rooms,band):
    a,b=metrics[name_a],metrics[name_b]
    d={k:b[k].astype(np.int64)-a[k].astype(np.int64) for k in a}
    gained=~a["wins"]&b["wins"]
    lost=a["wins"]&~b["wins"]
    ref=np.asarray([t["arms"]["REF"]["won"] for t in rows])
    def cells(selector):
        return dict(tasks=int(selector.sum()),gains=int((gained&selector).sum()),losses=int((lost&selector).sum()),
                    weighted_gains=float(weights@(gained&selector)),weighted_losses=float(weights@(lost&selector)))
    labels=np.asarray([t["room"] for t in rows])
    group={room:cells(labels==room) for room in rooms}
    w_diff={k:float(weights@v) for k,v in d.items()}
    fixed={r:fit_charge(name_b,r)-fit_charge(name_a,r) for r in ROLES}
    per_horizon={str(n):{k:n*w_diff[k]/736+fixed[k] for k in ROLES} for n in HORIZONS}
    return dict(first=name_a,second=name_b,whole_sample=cells(np.ones(len(rows),dtype=bool)),
        reference_wins=cells(ref),reference_failures=cells(~ref),
        by_band={str(k):cells(band==k) for k in range(3)},by_room=group,
        rooms_with_gains=sum(v["gains"]>0 for v in group.values()),
        rooms_with_losses=sum(v["losses"]>0 for v in group.values()),
        rooms_with_discordance=sum(v["gains"]+v["losses"]>0 for v in group.values()),
        raw_differences={k:int(v.sum()) for k,v in d.items()},weighted_differences_to_736=w_diff,
        projected_complete_call_differences=per_horizon,
        percentile95_room_bootstrap_per_game={
            k:np.quantile(bootstrap@v/736,[.025,.975]).tolist() for k,v in d.items()},
        percentile95_room_bootstrap_complete_call_difference_at_736={
            k:np.quantile(bootstrap@d[k]+fixed[k],[.025,.975]).tolist() for k in ROLES},
        leave_one_room_out_weighted={
            room:{k:float(loo[j]@v+(fixed[k] if k in ROLES else 0)) for k,v in d.items()}
            for j,room in enumerate(rooms)})


def evaluate(rows,population):
    assert len(rows)==180 and len({t["id"] for t in rows})==180
    b,_,size,w=design_coordinates(rows,population)
    boot,loo,rooms=bootstraps(rows,b,size)
    metrics={a:metric_arrays(rows,a) for a in ARMS}
    tabulations={a:tabulate(rows,a,metrics[a],w) for a in ARMS}
    pairs=[("D2","D0"),("D0","D1"),("D2","D1")]
    pairs += [(base,arm) for base in ("P2","R2","REF","P1","P4","Pprogress") for arm in DELAY]
    differences={f"{l}_to_{r}":compare(rows,l,r,metrics,w,boot,loo,rooms,b) for l,r in pairs}
    primary=differences["D2_to_D0"]
    menu=("P2","D0","D1","D2")
    oracle=np.any([metrics[a]["wins"] for a in menu],axis=0)
    regrets={a:float(w@(oracle&~metrics[a]["wins"])) for a in menu}
    ref_win=metrics["REF"]["wins"]
    rescues=ref_win&~metrics["P2"]["wins"]&np.any([metrics[a]["wins"] for a in DELAY],axis=0)
    trials={a:ref_win&~metrics["P2"]["wins"]&metrics[a]["wins"] for a in DELAY}
    checks=dict(
        two_directions=primary["whole_sample"]["gains"]>0 and primary["whole_sample"]["losses"]>0,
        at_least_two_discordant_rooms=primary["rooms_with_discordance"]>=2,
        weighted_oracle_beats_every_fixed_member=all(x>0 for x in regrets.values()),
        observes_REF_win_rescue_of_P2_failure=bool(np.any(rescues)),
    )
    eligibility=np.asarray([t["originally_eligible"] for t in rows])
    return dict(arms=tabulations,comparisons=differences,primary="D2_to_D0",
                weighted_room_resampling=dict(seed=SEED,draws=DRAWS,room_count=len(rooms)),
                observed_denominators=dict(original_eligible=int(eligibility.sum()),
                    eligible_REF_wins=int((eligibility&ref_win).sum()),
                    weighted_original_eligible=float(w@eligibility),
                    weighted_eligible_REF_wins=float(w@(eligibility&ref_win)),rank_0_005=0),
                mechanism=dict(conditions=checks,passed=all(checks.values()),
                    oracle=dict(raw_wins=int(oracle.sum()),weighted_wins=float(w@oracle),
                                weighted_additional_wins_vs_fixed=regrets),
                    any_ref_win_rescue=dict(raw=int(rescues.sum()),weighted=float(w@rescues),
                        ids=[t["id"] for t,m in zip(rows,rescues,strict=True) if m],
                        rooms=len({t["room"] for t,m in zip(rows,rescues,strict=True) if m})),
                    ref_win_rescue_by_delay={a:dict(raw=int(x.sum()),weighted=float(w@x))
                                             for a,x in trials.items()}))


def public_rows(data):
    # Keep source and role equivalence while replacing all historical receipt IDs.
    old=sorted({k for t in data for a in DELAY for k in t["arms"][a]["receipts"]})
    replacement={k:(k[0],k[1],i) for i,k in enumerate(old)}
    for t in data:
        arms={}
        for a,p in t["arms"].items():
            arms[a]={k:v for k,v in p.items() if k!="receipts"}
            if a in DELAY:
                arms[a]["receipt_ids"]=[replacement[k] for k in sorted(p["receipts"])]
        yield dict(t,arms=arms)


def compare_numeric(actual,expected):
    if isinstance(expected,dict):
        assert actual.keys()==expected.keys()
        for key in expected:
            compare_numeric(actual[key],expected[key])
    elif isinstance(expected,list):
        assert len(actual)==len(expected)
        for a,b in zip(actual,expected,strict=True):
            compare_numeric(a,b)
    elif type(expected) is float:
        assert math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-10),(actual,expected)
    else:
        assert actual==expected,(actual,expected)


def verify_collection(inputs,expected):
    unions=[]
    global_unique=set()
    for r in inputs:
        ids={tuple(x) for a in DELAY for x in r["arms"][a]["receipt_ids"]}
        unions.append(ids)
        global_unique.update(ids)
    roles=Counter(role for bank in unions for role,_,_ in bank)
    assert {r:roles[r] for r in ROLES}==expected["logical_unique_collecting_three_new_arms"]
    sources=Counter(f"{src}/{role}" for role,src,_ in global_unique)
    assert dict(sources)==expected["physical_unique_by_source_and_role"]

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay",type=Path,help="Recompute results from the compact phase-2 analysis packet.")
    args=cli.parse_args()
    if args.replay:
        expected=read(args.replay/"RESULTS.json")
        inputs=rows(args.replay/"NATIVE_NUMERICAL.jsonl.gz")
        verify_collection(inputs,expected["collection"])
        observed=evaluate(inputs,{int(k):v for k,v in expected["frame_sizes"].items()})
        compare_numeric(json.loads(json.dumps(observed,allow_nan=False)),expected["analysis"])
        print("Verified phase-2 paired and weighted numerical replay.")
        return
    data,frame,collection=source_inputs()
    report=dict(frame_sizes=frame,collection=collection,analysis=evaluate(data,frame))
    OUT.mkdir(parents=True,exist_ok=True)
    with gzip.open(OUT/"NATIVE_NUMERICAL.jsonl.gz","wt",encoding="utf8") as f:
        for row in public_rows(data):
            f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
    (OUT/"RESULTS.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("Analyzed all 180 tasks and 540 verified delay paths.")


if __name__=="__main__":
    main()
