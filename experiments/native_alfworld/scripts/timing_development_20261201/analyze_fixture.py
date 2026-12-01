"""Synthetic tests for strict ties, probes, counters and portable accounting."""
import json
from scripts.timing_development_20261201.analyze_core import RAW, calibration, deployment, evaluate
from scripts.timing_development_20261201.analyze_inputs import portable_rows
from scripts.timing_development_20261201.analyze_inputs import probe_bill


def proof(step,role,id):
    return [step,role,"formal",id]


def path(calls):
    return {"call_receipts":calls,
            "calls":{role:sum(c[1]==role for c in calls) for role in ("base","expert")}}


ref = path([proof(0,"base",1),proof(1,"expert",2),proof(2,"base",3),proof(2,"expert",4),
            proof(3,"expert",7),proof(4,"base",8)])
early = dict(path([proof(0,"base",1),proof(1,"expert",2),proof(2,"base",3),proof(3,"base",55)]),
             release_probe={"step":2,"physical_id":3,"physical_source":"formal","status":"valid"})
diag,price,prefix = probe_bill(ref,early)
assert price==ref["calls"] and diag=={("base","formal",3)} and len(prefix)==3
late = dict(path([proof(0,"base",1),proof(1,"expert",2),proof(2,"base",3),proof(2,"expert",4),
                  proof(3,"base",55),proof(4,"base",57)]),
            release_probe={"step":3,"physical_id":55,"physical_source":"formal","status":"valid"})
diag,price,prefix = probe_bill(ref,late)
assert diag=={("base","formal",55)} and price=={"base":4,"expert":3}
assert len(prefix)==5 and ("expert","formal",7) not in prefix
failed = dict(path(ref["call_receipts"][:4]+[proof(3,"base",55)]+ref["call_receipts"][4:]),
              release_probe={"step":3,"physical_id":55,"physical_source":"formal","status":"invalid"})
assert probe_bill(ref,failed)==(diag,price,prefix)
terminal = dict(ref,release_probe=None)
assert probe_bill(ref,terminal)==(set(),ref["calls"],{tuple(c[1:]) for c in ref["call_receipts"]})


def fixture(i,score,ref_win,alt_win,failed=False):
    make_receipts = lambda b:{tuple(c[1:]) for c in b["call_receipts"]}
    branch = failed_record if failed else late if score is not None else terminal
    probe,bill,prefix = probe_bill(ref,branch)
    spec = lambda raw,won,name:dict(raw,won=won,branch=name,returned=name!="REF",
                                    probe_attempted=name!="REF",native_steps=5,
                                    executed_by_role={"base":2,"expert":3},receipts=make_receipts(raw),fallback_reason=None)
    return dict(id=f"{i:03}",eligible=True,branches={"REF":spec(ref,ref_win,"REF"),"P2":spec(branch,alt_win,"P2")},
                scores={"original":{"P2":None if score is None else [score]}},
                diagnostics={"P2":probe},reject_calls={"P2":bill},prefixes={"P2":prefix})


failed_record = failed
rows = [fixture(0,0.1,False,False),fixture(1,0.2,True,False),fixture(2,0.2,True,True),
        fixture(3,None,True,True,True)]+[fixture(i,None,True,True) for i in range(4,199)]
for mode in ("full_pairs","ref_first","prefix_first"):
    rank,cut,info = calibration(rows,"original","P2","P2","marginal",mode)
    assert (rank,cut)==(1,(.2,))
    states = deployment(rows,"original","P2","P2",rank,cut)
    assert [a["admitted"] for a in states[:4]]==[True,False,False,False]
    assert states[1]["won"] and states[1]["calls"]=={"base":4,"expert":3}
    assert states[3]["won"] and states[3]["calls"]=={"base":4,"expert":3}
    if mode=="ref_first":
        assert info["alternatives_opened"]==1 and info["calls"]["base"]==len(rows)*3+4
    if mode=="prefix_first":
        assert info["reference_suffixes_opened"]==2
print("Synthetic valid, failed and terminal probe cases, strict ties and all acquisition schedules passed.")


def synthetic_full(i):
    r = fixture(i,.1+i/100,i%5!=0,i%3!=0)
    r.update(room=str(i%9),family=str(i%3),band=i%3)
    alt = r["branches"]["P2"]
    for a in RAW:
        if a not in r["branches"]:
            r["branches"][a] = dict(alt,branch=a)
        if a!="REF":
            r["diagnostics"][a]=r["diagnostics"]["P2"]
            r["reject_calls"][a]=r["reject_calls"]["P2"]
            r["prefixes"][a]=r["prefixes"]["P2"]
            r["scores"]["original"][a]=[.1+i/100]
    r["scores"]["learned"]={a:[.2+i/100] for a in ("P2","R2","P4")}
    return r


full_rows = [synthetic_full(i) for i in range(303)]
gate = [{"screen":set(),"old_gate":{("base",i) for i in range(866)}|{("expert",i) for i in range(62)}}]
result = evaluate(full_rows,gate)
cells = sum(len(fold["policies"]) for e in result["calibrated"].values()
            for r in e.values() for fold in r["folds"])
assert cells==90
assert len(list(portable_rows(full_rows)))==303
json.dumps(result,allow_nan=False)
print("All 90 synthetic policy/fold/estimand cells and their ledgers serialized.")
