"""Exact assignment expectations and sharp observed-data bounds for binary outcomes."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from fractions import Fraction
from itertools import permutations
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECEIVERS = ("base", "program")


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def marginals(rows):
    capacities = [min(4,r["expert_full_calls"]) for r in rows]
    copies = Counter(min(4,r["event"]["expert_calls"]) for r in rows)
    out = {}
    for c in set(capacities):
        surviving = Fraction(1)
        assigned = 0
        probs = {}
        for d, count in sorted(copies.items(), reverse=True):
            eligible = sum(x>=d for x in capacities) - assigned
            assert count <= eligible
            if c >= d and surviving:
                probs[d] = surviving * Fraction(count,eligible)
                surviving -= probs[d]
            assigned += count
        assert surviving == 0
        out[c] = probs
    for d in copies:
        assert sum(out[c].get(d,0) for c in capacities) == copies[d]
    return out


def fmt(q):
    return {"fraction":str(q), "decimal":float(q)}


def check_small_case():
    caps=[0,1,2,3,3,4]
    ds=[0,1,1,2,2,3]
    valid=[p for p in set(permutations(ds)) if all(d<=c for d,c in zip(p,caps))]
    rows=[{"expert_full_calls":c,"event":{"expert_calls":d}} for c,d in zip(caps,ds)]
    analytic=marginals(rows)
    for i,c in enumerate(caps):
        for d in set(ds):
            assert analytic[c].get(d,0)==Fraction(sum(x[i]==d for x in valid), len(valid))


def compute(rows, common, extra=()):
    probs = marginals(rows)
    n = len(rows)
    ids = {r["id"] for r in rows}
    assert len(ids)==n and n in (96,134)
    if common is not None:
        assert set(common) == ids
    observed = {k:{} for k in RECEIVERS}
    def add(tid,d,rec,value):
        assert tid in ids and value in (0,1)
        key=(tid,d)
        assert observed[rec].setdefault(key,value) == value
    for r in rows:
        original=[r["immediate"],r["event"]]
        if common is None:
            original.extend(r["fixed"])
        else:
            original.extend([r["dev"],r["matched"]])
            for d,b in common[r["id"]]["branches"].items():
                for rec in RECEIVERS:
                    add(r["id"],int(d),rec,b[rec]["success"])
        for a in original:
            for rec in RECEIVERS:
                add(r["id"],a["expert_calls"],rec,a[rec+"_win"])
    original_cells={rec:set(values) for rec,values in observed.items()}
    capacity_by_id={r["id"]:min(4,r["expert_full_calls"]) for r in rows}
    extra_cells={rec:set() for rec in RECEIVERS}
    for e in extra:
        for rec in RECEIVERS:
            if rec in e:
                key=(e["id"],e["duration"])
                assert key not in original_cells[rec] and key not in extra_cells[rec]
                assert probs[capacity_by_id[e["id"]]].get(e["duration"], 0) > 0
                extra_cells[rec].add(key)
                add(*key,rec,e[rec]["success"])
    results={}
    missing={}
    for rec in RECEIVERS:
        low=Fraction(0)
        unknown=Fraction(0)
        miss=[]
        count=0
        eventwins=0
        invariant=0
        varies=0
        observed_event_only=Fraction(0)
        observed_control_only=Fraction(0)
        for r in rows:
            ti=r["id"]
            c=min(4,r["expert_full_calls"])
            evd=min(4,r["event"]["expert_calls"])
            event=observed[rec][ti,evd]
            eventwins+=event
            measured=[]
            for d,w in probs[c].items():
                assert w>0
                count+=1
                if (ti,d) not in observed[rec]:
                    unknown+=w
                    miss.append((ti,d))
                else:
                    win=observed[rec][ti,d]
                    low+=w*win
                    observed_event_only+=w*(event==1 and win==0)
                    observed_control_only+=w*(event==0 and win==1)
                    measured.append(win)
            invariant+=int(len(measured)==len(probs[c]) and len(set(measured))==1)
            varies+=int(len(set(measured))>1)
        results[rec]={"event_wins":eventwins, "lower":fmt(low), "upper":fmt(low+unknown),
                      "unknown_mass":fmt(unknown), "positive_weight_cells":count,
                      "missing_cells":len(miss),"fully_observed_invariant_tasks":invariant,
                      "tasks_with_observed_variation":varies,
                      "event_only_observed_weight":fmt(observed_event_only),
                      "control_only_observed_weight":fmt(observed_control_only),
                      "difference_event_minus_expectation_bounds":
                      [fmt(eventwins-low-unknown),fmt(eventwins-low)]}
        missing[rec]=miss
    return results,missing


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ledgers",type=Path,default=HERE.parent.parent)
    cli.add_argument("--cap",type=Path,default=HERE.parent/"newroom_cap96.jsonl.gz")
    cli.add_argument("--extra",type=Path)
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    check_small_case()
    protocol_hash,protocol_name=(HERE/"FREEZE.txt").read_text().splitlines()[1].split()
    assert hashlib.sha256((HERE/protocol_name).read_bytes()).hexdigest()==protocol_hash
    cap={r["id"]:r for r in read_rows(args.cap)}
    data={}
    for file,n in [("official134",134),("newroom96",96)]:
        rows=read_rows(args.ledgers/(file+".jsonl.gz"))
        assert len(rows)==n
        extra=read_rows(args.extra) if n==96 and args.extra else []
        result,missing=compute(rows,cap if n==96 else None,extra)
        data[file]={"outcomes":result,"missing":missing,
                    "expert_calls_per_assignment":sum(min(4,r["event"]["expert_calls"]) for r in rows)}
        for rec,r in result.items():
            print(file,rec,r["lower"],r["upper"],"missing",r["missing_cells"],"/",r["positive_weight_cells"])
    if args.extra:
        mode="partial" if args.extra.name.startswith("partial") else "native"
        audit_path=args.extra.parent/(mode+"_audit.json")
        if audit_path.exists():
            audit=json.loads(audit_path.read_bytes())
            assert hashlib.sha256(args.extra.read_bytes()).hexdigest()==audit["ledger_sha256"]
            assert hashlib.sha256((HERE/"collect_support.py").read_bytes()).hexdigest()==audit["verifier_sha256"]
            assert audit["failures"]==0
            assert sum(1 for r in extra for k in RECEIVERS if k in r)==audit["replayed_receiver_suffixes"]
    if args.output:
        args.output.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
