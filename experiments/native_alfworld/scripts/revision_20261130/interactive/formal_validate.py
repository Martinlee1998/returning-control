"""Fresh native replay and public-receipt checks for every frozen task and every branch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sqlite3
from scripts.revision_20261130.interactive.formal_manifest import OUT,save
from scripts.revision_20261130.interactive.plan_gate import plan_score
from scripts.revision_20261130.interactive.return_analysis import validate_roster,has_live_post_entry,eligibility
from scripts.revision_20261130.interactive.v4_qualify import BASE,messages

def replay(job):
    phase,task,gate=job
    import scripts.natural_native_20261110.native
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
    import textworld
    tid=task["id"]
    trip={a:json.loads((OUT/phase/a/(tid+".json")).read_text()) for a in ("reference","permanent","reentry")}
    validate_roster([trip],[tid])
    db=sqlite3.connect(f"file:{OUT/'physical.sqlite'}?mode=ro",uri=True)
    total=0
    cache={}
    for arm,e in trip.items():
        assert e["task"]==task
        trace=e["trace"]
        env=textworld.start(str(BASE/"assets"/task["game_id"]),request_infos=textworld.EnvInfos(
            won=True,admissible_commands=True),wrappers=[AlfredDemangler(shuffle=False)])
        try:
            st,reward,done=env.reset(),0.,False
            initial=st.feedback
            expected_reentry=None
            for i,h in enumerate([e["initial_state"]]+trace):
                assert h["observation"]==st.feedback and h["admissible_commands"]==sorted(st.admissible_commands)
                assert h["native_done"]==bool(done) and h["native_won"]==bool(st.won) and h["native_reward"]==float(reward)
                calls=[c for c in e["calls"] if c["step"]==i]
                req=messages(initial,trace[:i],st.feedback,sorted(st.admissible_commands))
                last=None
                for c in calls:
                    ident=c["physical_id"]
                    if ident not in cache:
                        role,wire,raw=db.execute("SELECT role,messages,result FROM calls WHERE id=?",(ident,)).fetchone()
                        cache[ident]=(role,json.loads(wire),json.loads(raw))
                    role,mm,r=cache[ident]
                    assert role==c["role"] and mm==req
                    last=r
                    entry=e["entry"]
                    valid=r["status"] in ("ok","length") and type(r.get("choice")) is int and not r.get("parse_error")
                    if role=="base" and valid and entry is not None and i>entry:
                        action=sorted(st.admissible_commands)[r["choice"]]
                        previous=[e["initial_state"]]+trace[:i]
                        repeat=any(old["observation"]==st.feedback and step["action"]==action
                                   for old,step in zip(previous,trace[:i]))
                        value=plan_score(r)
                        if i==entry+1 and has_live_post_entry(trip) and value is not None:
                            assert e["first_return_risk"]==dict(score=value,metric="first32_prechoice_nats",repeat=repeat)
                        if arm=="reentry" and expected_reentry is None and e.get("probe_failure") is None and entry+2<=i<entry+8:
                            if repeat or (value is not None and value>=gate):
                                expected_reentry=i
                if i<len(trace):
                    assert last is not None
                    action=trace[i]["action"]
                    assert last["status"] in ("ok","length") and not last.get("parse_error")
                    assert sorted(st.admissible_commands)[last["choice"]]==action
                    st,reward,done=env.step(action)
            assert bool(st.won)==e["outcome"]
            if arm=="reentry":
                assert e["reentry"]==expected_reentry
                if expected_reentry is not None:
                    assert trace[:expected_reentry]==trip["permanent"]["trace"][:expected_reentry]
            total+=len(trace)
        finally:
            env.close()
    db.close()
    return dict(id=tid,native_steps=total,eligibility=eligibility(trip),ref_won=trip["reference"]["outcome"])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["fit","population"])
    phase=p.parse_args().phase
    tasks=json.loads((OUT/("FIT.json" if phase=="fit" else "ACQUISITION.json")).read_text())["tasks"]
    gate=float(json.loads((OUT/"GATE.json").read_text())["gate"])
    wanted={r["id"] for r in tasks}
    assert len(wanted)==len(tasks)
    for arm in ("reference","permanent","reentry"):
        assert {p.stem for p in (OUT/phase/arm).glob("*.json")}==wanted
    with ProcessPoolExecutor(max_workers=6) as pool:
        records=list(pool.map(replay,[(phase,t,gate) for t in tasks],chunksize=2))
    summary=dict(phase=phase,complete=True,tasks=len(tasks),episodes=len(tasks)*3,
                 n_native_actions_replayed=sum(r["native_steps"] for r in records),records=records)
    save(OUT/phase/"VERIFIED.json",summary)
    print(json.dumps({k:v for k,v in summary.items() if k!="records"}))

if __name__=="__main__":
    main()
