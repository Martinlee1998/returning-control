"""Verify the two main listeners' immediate-return first-call lottery from frozen numeric records."""

import argparse
import bisect
import gzip
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

def replay(archive, projection):
    with gzip.open(archive, "rt", encoding="utf8") as f:
        data = json.load(f)
    with gzip.open(projection, "rt", encoding="utf8") as f:
        traces = json.load(f)
    report = {}
    for seed, tasks in data["tasks"].items():
        native = {(r["domain"],r["task"]):r for r in traces[seed]}
        assert len(native) == len(tasks) == 5877
        risk_ids = {r[2]:(r[1],r[5][0]) for r in data["paths"][seed]["risk"]}
        fixed_ids = {r[2]:(r[1],r[5][0]) for r in data["paths"][seed]["uniform"]}
        rank = lambda block:hashlib.sha256(("bvi-calibrated-return-fold-20261111/"+block).encode()).digest()
        fixed_target = set(sorted(risk_ids,key=rank)[734:])
        groups = defaultdict(list)
        for domain,rid,group,block,cpu,ambiguity in tasks:
            r = native[domain,rid]
            assert r["block"]==block and r["cpu"]==cpu
            groups[block].append((r,ambiguity))
        items = []
        for block, rows in groups.items():
            n=len(rows)
            elig=[r for r,x in rows if x is not None and n==4]
            risk=sorted(elig,key=lambda r:(-next(x for t,x in rows if t["task"]==r["task"]),r["task"]))
            uniform=sorted(elig,key=lambda r:(
                hashlib.blake2s(("61981/holdout-block-uniform/"+r["domain"]+"/"+r["task"]).encode(),digest_size=8).digest(),
                r["task"]))
            cpu=sum(r["cpu"] for r,_ in rows)
            increments=[]
            for r,x in rows:
                assert r["eligible"] == (x is not None and n==4)
                if not r["eligible"]:
                    assert r["gap"] is None
                    continue
                outcome=r["alternative"] if r["gap"]>.25 else r["cpu"]
                assert outcome==r["outcome"]
                increments.append(outcome-r["cpu"])
            if n==4:
                assert (risk[0]["task"],risk[0]["outcome"])==risk_ids[block]
                assert (uniform[0]["task"],uniform[0]["outcome"])==fixed_ids[block]
                ri=risk[0]["outcome"]-risk[0]["cpu"]
                ui=uniform[0]["outcome"]-uniform[0]["cpu"]
            else:
                assert not risk and not uniform and not increments
                ri=ui=0
            items.append(dict(block=block,n=n,domain=rows[0][0]["domain"],cpu=cpu,risk=cpu+ri,fixed=cpu+ui,
                              increments=increments,target=n<4 or block in fixed_target,
                              full_suffix_records=len({risk[0]["task"],uniform[0]["task"]}) if n==4 else 0))

        def describe(chosen):
            n=sum(r["n"] for r in chosen)
            expected=Fraction()
            covered_slots=Fraction()
            cpu=risk=fixed=slots=eligible=full_suffix_records=0
            pmf=[1.0]
            offset=0
            for item in chosen:
                cpu+=item["cpu"]
                risk+=item["risk"]
                fixed+=item["fixed"]
                x=item["increments"]
                if x:
                    slots+=1
                    eligible+=len(x)
                    full_suffix_records+=item["full_suffix_records"]
                    covered_slots+=Fraction(item["full_suffix_records"],len(x))
                    expected+=Fraction(sum(x),len(x))
                    freq=Counter(x)
                    lo,hi=min(freq),max(freq)
                    offset+=lo
                    if lo!=hi:
                        nxt=[0.0]*(len(pmf)+hi-lo)
                        for delta,count in freq.items():
                            weight=count/len(x)
                            for i,mass in enumerate(pmf):
                                nxt[i+delta-lo]+=weight*mass
                        pmf=nxt
            expected+=cpu
            assert math.isclose(sum(pmf),1)
            minimum=offset+cpu
            assert math.isclose(float(expected),sum((minimum+i)*p for i,p in enumerate(pmf)))
            cdf=list(itertools.accumulate(pmf))
            ci=[minimum+bisect.bisect_left(cdf,q) for q in (.025,.975)]
            return dict(tasks=n,eligible=eligible,paid=slots,unaided=cpu,risk=risk,fixed=fixed,
                        exact_uniform=float(expected),risk_minus_fixed=risk-fixed,
                        risk_minus_uniform=float(risk-expected),
                        risk_minus_fixed_per1000=(risk-fixed)*1000/n,
                        risk_minus_uniform_per1000=float(risk-expected)*1000/n,
                        uniform_draw_95pct_range=ci, full_suffix_candidate_records=full_suffix_records,
                        expected_draws_with_archived_full_suffix=float(covered_slots),
                        fraction_uniform_draws_with_archived_full_suffix=float(covered_slots/slots))
        report[seed]={"all":describe(items),"fixed_target":describe([x for x in items if x["target"]]),
                      "domains":{d:describe([x for x in items if x["domain"]==d])
                                 for d in sorted({x["domain"] for x in items})}}
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("projection",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    text=json.dumps(replay(a.archive,a.projection),indent=2)
    if a.output:a.output.write_text(text+"\n",encoding="utf8")
    print(text)
