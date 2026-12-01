"""Compact, NumPy-only replay of frozen Stage 3 models, thresholds and bills."""
from collections import defaultdict
import gzip
import json
import math

from scripts.rescue_timing_20261201.controller_analysis import (
    collection_phase, report_result, role_paths, seal_routes,
)
from scripts.rescue_timing_20261201.controller_inputs import (
    CONTROLLER, DELAYS, PathData, STUDY, call_key, read_lines,
)

PACKET=CONTROLLER/"portable"


def normalized(x):
    return json.loads(json.dumps(x,allow_nan=False))


def check(a,b):
    if isinstance(b,dict):
        assert a.keys()==b.keys(),(a.keys(),b.keys())
        for k in a:
            check(a[k],b[k])
    elif isinstance(b,list):
        assert len(a)==len(b)
        for v,w in zip(a,b,strict=True):
            check(v,w)
    elif type(b) is float:
        assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-12),(a,b)
    else:
        assert a==b,(a,b)


def without_call_ids(route):
    return {k:v for k,v in route.items() if k!="calls"}


def intentions(plans):
    return [dict(id=r["id"],rotation=r["rotation"],
                policy={p:without_call_ids(v) for p,v in r["policy"].items()}) for r in plans]


def calculation_receipts(cal):
    return {j:{p:dict({k:v for k,v in c.items() if k!="scanned"},
        scanned=[dict({k:v for k,v in s.items() if k!="route"},route=without_call_ids(s["route"])) for s in c["scanned"]])
        for p,c in cells.items()} for j,cells in cal.items()}


def calibrations(config,all_rows,models,cal,archive):
    rebuilt={}
    for j,model in models.items():
        bi=(int(j)+1)%3
        scope=[t for t in all_rows if t["band"]==bi]
        rebuilt[j]={}
        for p in cal[j]:
            built,missing=collection_phase(config,int(j),scope,model["model"],p,archive,permit_requests=False)
            assert missing is None
            rebuilt[j][p]=built
    return rebuilt


def build_packet(config,all_rows,old,models,cal,plans,results,archive):
    assert len(plans)==736
    computed=calibrations(config,all_rows,models,cal,archive)
    check(normalized(calculation_receipts(computed)),calculation_receipts(cal))
    used=defaultdict(dict)
    for (i,a),raw in archive.cached.items():
        used[i][a]=dict(won=raw["outcome"],native_steps=len(raw["trace"]),
                       calls=[call_key(c) for c in raw["calls"]],start=raw.get("rescue_start"))
    PACKET.mkdir(parents=True,exist_ok=True)
    with gzip.open(PACKET/"ROWS.jsonl.gz","wt",encoding="utf8") as out:
        for t in all_rows:
            i=t["id"]
            paths=used[i]
            source_receipts={c[1:] for p in paths.values() for c in p["calls"]}
            source_receipts.update(tuple(n["call"])[1:] for n in t["nodes"] if n and n["call"])
            indices={k:j for j,k in enumerate(sorted(source_receipts))}
            def remap(c):
                step,role,source,physical=c
                return [step,role,source,indices[(role,source,physical)]]
            nodes=[dict(n,call=remap(n["call"]) if n["call"] else None) if n else None for n in t["nodes"]]
            g={a:dict(p,calls=[remap(c) for c in p["calls"]]) for a,p in paths.items()}
            controls={a:{k:x[k] for k in ("won","calls","native_steps")} for a,x in old[i]["branches"].items()}
            line=dict(public=dict(t,nodes=nodes),branches=g,historical_controls=dict(room=t["room"],branches=controls))
            out.write(json.dumps(line,separators=(",",":"),allow_nan=False)+"\n")
    with gzip.open(PACKET/"EXPECTED.json.gz","wt",encoding="utf8") as out:
        packet=dict(config=config,models=models,calibration=calculation_receipts(cal),
                    routes=intentions(plans),results=results)
        json.dump(packet,out,separators=(",",":"),allow_nan=False)


class NumericalArchive:
    def __init__(self,records):
        self.records=records

    def actual(self,i,arm):
        row=self.records[i][arm]
        return PathData(row["won"],row["native_steps"],tuple(tuple(x) for x in row["calls"]),arm)

    def at_route(self,t,arm,consulted=(),trial=False):
        i=t["id"]
        p=self.actual(i,arm)
        if trial and arm in DELAYS:
            base=self.actual(i,"P2")
            start=t["nodes"][1+DELAYS.index(arm)]["step"]
            assert self.records[i][arm]["start"]==start
            assert [c for c in p.calls if c[0]<start]==[c for c in base.calls if c[0]<start]
            assert any(c[0]==start and c[1]=="base" for c in consulted)
        owned=list(p.calls)
        for c in consulted:
            c=tuple(c)
            if c not in owned:
                owned.append(c)
        return PathData(p.won,p.native_steps,tuple(owned),arm)


def verify_packet(directory=PACKET):
    expected_path=directory/"EXPECTED.json.gz"
    with gzip.open(expected_path,"rt",encoding="utf8") as inp:
        expected=json.load(inp)
    records=read_lines(directory/"ROWS.jsonl.gz")
    data=[r["public"] for r in records]
    assert len(data)==len({r["id"] for r in data})==736
    old={r["public"]["id"]:r["historical_controls"] for r in records}
    archive=NumericalArchive({r["public"]["id"]:r["branches"] for r in records})
    for j,m in expected["models"].items():
        train=set(m["training_ids"])
        assert len(train)==60 and sum(t["id"] in train and t["band"]==int(j) for t in data)==60
    cal=calibrations(expected["config"],data,expected["models"],expected["calibration"],archive)
    check(normalized(calculation_receipts(cal)),expected["calibration"])
    plans=seal_routes(data,expected["models"],cal)
    check(normalized(intentions(plans)),expected["routes"])
    states,missing=role_paths(old,plans,archive,data,permit_requests=False)
    assert len(states)==736 and not missing
    observed=report_result(data,old,states,plans,expected["models"],cal,archive)
    check(normalized(observed),expected["results"])
    print("Verified 12 frozen cutoffs, 736 assessments, native pair contrasts and exact receipt-union bills.")
    return observed


if __name__=="__main__":
    verify_packet()
