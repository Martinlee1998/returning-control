"""Independently calculate the 180-game mechanism decision from native action records."""
from collections import Counter
from fractions import Fraction
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]/"results"
NEW = ROOT/"rescue_timing_20261201"
OLD = ROOT/"timing_development_20261201"
DELAYS = ("D0","D1","D2")


def rows(path):
    with gzip.open(path,"rt") as file:
        return {r["id"]:r for r in map(json.loads,file)}


def main():
    roster = json.loads((NEW/"ROSTER.json").read_text())["tasks"]
    histories = rows(NEW/"newledger/portable/NATIVE_RESCUE_TASKS.jsonl.gz")
    archived = rows(OLD/"newledger/portable/NATIVE_TIMING_TASKS.jsonl.gz")
    assert len(roster) == len(histories) == len({t["id"] for t in roster}) == 180
    assert set(histories) == {t["id"] for t in roster}
    operating, united, counts, oracle, cells = {}, Counter(), Counter(), 0, Counter()
    rooms, grooms, lrooms, rrooms = set(),set(),set(),set()
    strata = {b:{} for b in range(3)}
    for t in roster:
        i,b,r = t["id"],t["band"],t["room"]
        rows_here = histories[i]["branches"]
        n = [245,246,245][b]
        w = Fraction(n,60)
        won = {a:x["won"] for a,x in rows_here.items()}
        for name in ("P2","R2","P4","REF"):
            assert all(rows_here[name][key] == value for key,value in archived[i]["branches"][name].items())
        receipts = set()
        p = rows_here["P2"]
        for j,a in enumerate(DELAYS):
            x = rows_here[a]
            cs = x["call_receipts"]
            assert x["native_steps"] == len(x["actions"]) <= 40
            cost = Counter(c[1] for c in cs)
            assert cost == Counter(x["calls"])
            for role in ("base","expert"):
                operating[a,role] = operating.get((a,role),0)+cost[role]
            receipts.update(tuple(c[1:]) for c in cs)
            start = x["rescue_start"]
            if start is not None:
                assert start == x["entry"]+3+j
                assert x["actions"][:start] == p["actions"][:start]
                at = [c[1] for c in cs if c[0]==start]
                assert at == ["expert"]
                assert [c[0] for c in cs if c[0]>=start and c[1]=="expert"] == list(range(start,min(start+3,len(x["actions"])+(x["execution_status"]=="policy_failure" and x["error"].startswith("expert_")))))
            elif x["fallback_reason"] is None:
                assert x["actions"] == p["actions"][:len(x["actions"])]
            counts["native_steps"] += x["native_steps"]
        united.update(key[0] for key in receipts)
        anywin = any(won[a] for a in (*DELAYS,"P2"))
        oracle += anywin
        for a in (*DELAYS,"P2"):
            counts[a] += won[a]
            counts["weighted_oracle_excess_"+a] += w*(anywin-won[a])
        delta = int(won["D0"])-int(won["D2"])
        dc = [delta, rows_here["D0"]["calls"]["expert"]-rows_here["D2"]["calls"]["expert"],
              rows_here["D0"]["calls"]["base"]-rows_here["D2"]["calls"]["base"]]
        acc = strata[b].setdefault(r,np.zeros(4))
        acc += np.array([1,*dc])
        if delta:
            rooms.add(r)
            (grooms if delta>0 else lrooms).add(r)
            cells["D0_only" if delta>0 else "D2_only"] += 1
        if won["REF"] and not won["P2"] and any(won[a] for a in DELAYS):
            cells["rescued"] += 1
            rrooms.add(r)
    rng=np.random.default_rng(202612010903)
    draws=np.zeros((5000,3))
    mean=np.zeros(3)
    for b in range(3):
        group=np.array([strata[b][r] for r in sorted(strata[b])])
        num=len(group)
        reps=rng.multinomial(num,np.full(num,1/num),size=5000) @ group
        frac = [245,246,245][b]/736
        draws += frac*reps[:,1:]/reps[:,:1]
        mean += frac*group[:,1:].sum(axis=0)/group[:,0].sum()
    published=json.loads((NEW/"analysis/RESULTS.json").read_text())
    primary=published["analysis"]["comparisons"]["D2_to_D0"]
    for j,k in enumerate(("wins","expert","base")):
        assert np.isclose(mean[j]*736,primary["weighted_differences_to_736"][k])
        assert np.allclose(np.quantile(draws[:,j],[.025,.975]),primary["percentile95_room_bootstrap_per_game"][k])
    assert dict(united)==published["collection"]["logical_unique_collecting_three_new_arms"]
    passed=bool(cells["D0_only"] and cells["D2_only"] and len(rooms)>=2 and cells["rescued"] and
                all(counts["weighted_oracle_excess_"+a]>0 for a in (*DELAYS,"P2")))
    assert passed == published["analysis"]["mechanism"]["passed"]
    out={"passed":passed,"native_steps":counts["native_steps"],"wins":{a:counts[a] for a in (*DELAYS,"P2")},
         "oracle_wins":oracle,"paired_counts":dict(cells),"gain_rooms":len(grooms),"loss_rooms":len(lrooms),
         "discordant_rooms":len(rooms),"rescue_rooms":len(rrooms),"mean_D0_minus_D2":dict(zip(("wins","expert","base"),mean)),
         "ci_D0_minus_D2":dict(zip(("wins","expert","base"),np.quantile(draws,[.025,.975],axis=0).T.tolist())),
         "unique_paired_training_label_calls":dict(united)}
    (NEW/"PHASE2_AUDIT.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
