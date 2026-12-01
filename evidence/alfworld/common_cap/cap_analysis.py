"""Paired native comparisons under a common expert wait cap on 134 + 96 tasks."""

import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from duration_assignment import assign

HERE = Path(__file__).resolve().parent
TIMINGS = ["immediate", "event4", "fixed4", "matched4", "event"]
RECEIVERS = ["base", "program"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timing(record, d):
    return record["fixed"][d-1] if d else record["immediate"]


def check_receipts():
    for fname in ["FREEZE.txt", "MATCH_FREEZE.txt"]:
        for line in (HERE / fname).read_text().splitlines()[1:]:
            digest, filename = line.split()
            assert sha(HERE / filename) == digest


def additional_arms(rows, roster):
    ledger = HERE / "newroom_cap96.jsonl.gz"
    with gzip.open(ledger, "rt") as stream:
        extra = {r["id"]:r for r in (json.loads(line) for line in stream)}
    assert len(extra) == len(rows) == 96
    receipt = HERE / "native_replay_receipt.json"
    if receipt.exists():
        audit = json.loads(receipt.read_bytes())
        assert audit["ledger_sha256"] == sha(ledger)
        assert audit["verifier_sha256"] == sha(HERE / "audit_native.py")
        assert audit["tasks"] == len(extra) and audit["failures"] == 0
        assert audit["actual_prefixes_and_receiver_suffixes_replayed"] == sum(
            2*len(row["branches"]) for row in extra.values())
    methods = {rec:Counter() for rec in RECEIVERS}
    for row in rows:
        q = extra[row["id"]]
        assert q["room"] == row["room"] and q["donor"] == roster[row["id"]]["donor"]
        assert q["event4"] == min(4, row["event"]["expert_calls"])
        assert q["fixed4"] == len(q["expert_actions"]) == min(4, row["expert_full_calls"])
        assert q["matched4"] == roster[row["id"]]["duration"]
        assert set(q["branches"]) == {str(q[k]) for k in ("event4","fixed4","matched4")}
        for duration, b in q["branches"].items():
            assert b["native_step"] == len(q["entry_actions"]) + int(duration)
            for rec in RECEIVERS:
                r = b[rec]
                methods[rec][r["method"]] += 1
                n = len(r["suffix_actions"])
                assert 0 <= n <= 40 - b["native_step"] and r["success"] in (0, 1)
                assert (n == 0) == b["already_terminal"]
                if rec=="base" and r["method"]=="native_replay":
                    assert n == len(r["public_message_hashes"])
                for a in ("immediate", "event", "dev", "matched"):
                    if int(duration) == row[a]["expert_calls"]:
                        assert r["success"] == row[a][rec + "_win"]
        for name in ["event4","fixed4","matched4"]:
            b = q["branches"][str(q[name])]
            row[name] = {"expert_calls":q[name], **{k + "_win":b[k]["success"] for k in RECEIVERS}}
    return methods


def paired(rows, left, right, receiver, new_rooms, discrete_interval):
    changes = defaultdict(list)
    pairs = Counter()
    event_groups = defaultdict(Counter)
    for r in rows:
        a,b = (r[name][receiver + "_win"] for name in [left, right])
        changes[r["room"]].append(a-b)
        pairs[(a,b)] += 1
        step = r["trigger_step"]
        group = "no_event" if step is None else ("by_four" if step <= 8 else "later")
        event_groups[group][(a,b)] += 1
    strata = list(changes.values())
    if new_rooms:
        assert sorted(map(len, strata)) == [2]*48
        strata = [[sum(x) for x in strata]]
    else:
        assert sorted(map(len,strata)) == [11,19,27,77]
    interval = discrete_interval(strata)
    def fmt(cnt):
        return {k:cnt[p] for k,p in zip(("both","left_only","right_only","neither"),
                                            [(1,1),(1,0),(0,1),(0,0)])}
    diff = pairs[1,0]-pairs[0,1]
    return dict(paired=fmt(pairs), diff=diff, pp=100*diff/len(rows),
                ci_pp=[100*x/len(rows) for x in interval], ci_tasks=interval,
                eventual_trigger={g:fmt(cnt) for g,cnt in event_groups.items()})


def analyze(ledgers):
    sys.path.insert(0, str(ledgers.resolve()))
    from entry_timing import discrete_interval
    from verify import interval, read_ledger
    check_receipts()
    a = json.loads((HERE / "ASSIGNMENT.json").read_bytes())
    results = {}
    for fname,n in [("official134",134), ("newroom96",96)]:
        rows = read_ledger(ledgers, fname,n)
        assert assign(rows) == a[fname]
        if fname == "official134":
            for r in rows:
                r["event4"] = r["event"]
                r["fixed4"] = r["fixed"][3]
                r["matched4"] = timing(r, a[fname][r["id"]]["duration"])
            methods = None
        else:
            methods = additional_arms(rows,a[fname])
        assert all(r["matched4"]["expert_calls"] == a[fname][r["id"]]["duration"] for r in rows)
        assert sorted(r["matched4"]["expert_calls"] for r in rows) == sorted(r["event4"]["expert_calls"] for r in rows)
        counts = {name:{k:sum(r[name][k] for r in rows) for k in ("expert_calls","base_win","program_win")} for name in TIMINGS}
        contrasts = {}
        for left,right in [("event4","fixed4"),("event4","matched4"),("event4","immediate"),("event","event4")]:
            contrasts[left + "-" + right] = {rec:paired(rows,left,right,rec, fname=="newroom96",discrete_interval) for rec in RECEIVERS}
        if fname == "newroom96":
            counts["matched"] = {k:sum(r["matched"][k] for r in rows) for k in counts["event"]}
            assert counts["matched"]["expert_calls"] == counts["event"]["expert_calls"]
            legacy = {}
            for rec in RECEIVERS:
                metric = rec + "_win"
                diff = [r["event"][metric] - r["matched"][metric] for r in rows]
                legacy[rec] = dict(diff=sum(diff), pp=100*sum(diff)/n,
                                   ci_pp=list(interval(rows,diff,False)),
                                   resamples=5000, seed=181118)
            contrasts["event-matched"] = legacy
        results[fname] = dict(n=n, counts=counts, contrasts=contrasts, continuation_methods=methods,
                              reassigned_duration_count=sum(r["event4"]["expert_calls"]!=r["matched4"]["expert_calls"] for r in rows))
    return results


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ledger-dir",type=Path, default=HERE.parent)
    p.add_argument("--json",type=Path)
    args = p.parse_args()
    results=analyze(args.ledger_dir)
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n")
    for name,q in results.items():
        print(name, q["counts"])
        for contrast,receivers in q["contrasts"].items():
            print(contrast, {rec:(x["diff"], x["ci_pp"]) for rec,x in receivers.items()}, "(tasks, interval pp)")
