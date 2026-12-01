"""Independent finite-population expectation, using integer combinatorics and tuple keys."""
import argparse
import bisect
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from project import SEEDS, digest, partition, read_gz

METRICS = ("calls4","calls5","target_wins","misses","recoveries","reentries")
ALWAYS = (float("inf"), b"")


def trace(row, pred, policy):
    _, _, block, _, tracks, wins = row
    ids = ["4","5/"+tracks[0],"5/"+tracks[1]]
    keys = [ALWAYS if x is None else (x, digest("bvi-sequential-return-node",block+"/"+k))
            for x,k in zip(pred,ids)]
    def rollout(crossed):
        # A missing fourth node takes the reference continuation, which reuses
        # the same actual action as the base path. It spends no consultation.
        stopped = keys[0] < ALWAYS and keys[0] <= crossed
        fourth = int(not stopped and keys[0] < ALWAYS)
        offered = policy == "reentry" or not stopped
        last = keys[1 if stopped else 2]
        fifth = int(offered and last < ALWAYS and last > crossed)
        outcome = wins[int(not stopped) + 2*fifth]
        return (fourth,fifth,outcome,int(outcome<wins[3]),int(outcome>wins[3]),int(stopped and fifth))
    events = sorted(set(keys) - {ALWAYS})
    initial = rollout((-float("inf"),b""))
    changes = [(event,rollout(event)) for event in events]
    boundary = next((event for event,state in changes if state[3]),ALWAYS)
    label = int(keys[0] < ALWAYS) + int(keys[2] < ALWAYS)
    if policy == "reentry" and tracks[0] != tracks[1] and keys[0] < keys[1] < ALWAYS:
        label += 1
    return initial,changes,boundary,label


@lru_cache(None)
def p_crossed(below):
    # A deployment block is excluded from the 1,133 possible calibration
    # blocks. Cross its key iff fewer than two of the 400 selected losses
    # are at or below that key.
    other_n, n = 1133, 400
    enough_higher = other_n-below
    zero = math.comb(enough_higher,n) if enough_higher >= n else 0
    one = below * math.comb(enough_higher,n-1) if enough_higher >= n-1 else 0
    return (zero+one)/math.comb(other_n,n)


def expectation(curves):
    boundaries = sorted(c[2] for c in curves)
    total = [0.] * 6
    for state, events, own, _ in curves:
        expectation = list(state)
        for event, nxt in events:
            below = bisect.bisect_right(boundaries,event)-int(own<=event)
            p = p_crossed(below)
            for k in range(6):
                expectation[k] += p*(nxt[k]-state[k])
            state = nxt
        for k in range(6):
            total[k] += expectation[k]
    result = dict(zip(METRICS, [v*734/1134 for v in total]))
    result["target_calls"] = result["calls4"] + result["calls5"]
    result["formal_calls"] = sum(c[3] for c in curves)*400/1134
    assert result["misses"] <= 734*2/401 + 1e-9
    return result


def exact(archive, scores, features, simulated):
    core, trained, projected = map(read_gz,(archive,scores,features))
    out = dict(cell={},pair={}, fixed_verified=0)
    for seed in SEEDS:
        rows = core["paths"][seed]["risk"]
        tr, formal, depl = partition([r[2] for r in rows])
        src = set(tr)
        held = [r for r in rows if r[2] not in src]
        inputs = [r for r in projected["fits"][seed] if r["block"] in src]
        # Charge every training call once by enumerating actual node identities.
        charges = {(r["domain"],r["rid"],k) for r in inputs
                   for x,k in zip(r["xs"],["4",*["5/"+t for t in r["tracks"]]]) if x is not None}
        distinct_initial = {(r["domain"],r["rid"]) for r in inputs}
        initial_and_training = 1468+len(distinct_initial)-334+len(charges)
        reftrain = sum(r[5][3] for r in rows if r[2] in src)
        selected = {(r[0],r[1]) for r in rows}
        background = sum(r[4] for r in core["tasks"][seed] if (r[0],r[1]) not in selected)
        for p in ("permanent","reentry"):
            for candidate in ("raw","failure","rescue","selected"):
                name = trained["fits"][seed]["selected"][p] if candidate=="selected" else candidate
                label = seed+"/"+candidate+"/"+p
                curves = {r[2]:trace(r,trained["fits"][seed]["scores"][r[2]][name],p) for r in held}
                a = expectation(list(curves.values()))
                a["full_calls"] = initial_and_training + a["formal_calls"] + a["target_calls"]
                a["full_wins"] = background + reftrain + sum(r[5][3] for r in held)*400/1134 + a["target_wins"]
                out["cell"][label] = a
                cut = sorted(curves[b][2] for b in formal)[1]
                fixed = defaultdict(int)
                for b in depl:
                    init, events, _, _ = curves[b]
                    state = init
                    for key, value in events:
                        if key >= cut:
                            break
                        state = value
                    for metric, count in zip(METRICS,state):
                        fixed[metric] += count
                fixed["target_calls"] = fixed["calls4"] + fixed["calls5"]
                fixed["formal_calls"] = sum(curves[b][3] for b in formal)
                fixed["full_calls"] = initial_and_training + fixed["formal_calls"] + fixed["target_calls"]
                recorded = simulated["absolute"][label]["fixed"]
                assert all(recorded[k] == v for k,v in fixed.items())
                out["fixed_verified"] += 1
    for name in ("raw","failure","rescue","selected"):
        for s in SEEDS:
            v = [out["cell"][s+"/"+name+"/"+p] for p in ("permanent","reentry")]
            out["pair"][s+"/"+name] = dict(full_calls_saved=v[0]["full_calls"]-v[1]["full_calls"],
                    wins_gained=v[1]["target_wins"]-v[0]["target_wins"])
        for k in ("full_calls_saved","wins_gained"):
            value = sum(out["pair"][s+"/"+name][k] for s in SEEDS)/2
            out["pair"].setdefault("equal_mean/"+name,{})[k]=value
        for s in (*SEEDS,"equal_mean"):
            for k,v in out["pair"][s+"/"+name].items():
                estimated = simulated["paired"][s+"/"+name][k]
                assert abs(estimated["mean"]-v) < 5*estimated["mcse"], (s,name,k,estimated,v)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    this = Path(__file__).resolve().parent
    cli.add_argument("--scone", type=Path, default=this.parent)
    cli.add_argument("--here", type=Path, default=this)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    base = args.here
    result = exact(args.scone/"scone_numeric.json.gz",base/"rankings.json.gz",base/"features.json.gz",
                   json.loads((base/"results.json").read_text(encoding="utf8")))
    if args.output:
        args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    for k,r in result["pair"].items():
        print(k, *(f"{key}={v:.6f}" for key,v in r.items()))
