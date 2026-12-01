"""Verify the fixed learning-budget curve using shared numerical receipts and Python stdlib."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
ROLES = ("base", "expert")
F, P, R = "reference", "permanent", "reentry"
POLICIES = {"P/P":(P,P,P), "R/P":(R,P,R), "R/R":(R,R,R), "P/R":(P,R,P), "R/Pmask":(R,P,P)}
BUDGETS = (64, 128, 256, 512, 928)
HORIZONS = (800, 5000, 10000, 20000)


def load_lines(path):
    records = {}
    with gzip.open(path,"rt",encoding="utf8") as f:
        for line in f:
            data = json.loads(line)
            tid = data["id"]
            assert tid not in records
            records[tid] = data
    return records


def add(counter, receipt_set):
    counter.update(role for role,_ in receipt_set)


def role_count(counter):
    return {role:counter[role] for role in ROLES}


def compare(actual, expected, context):
    if isinstance(expected,dict):
        assert actual.keys()==expected.keys(),context
        for key,value in expected.items():
            compare(actual[key],value,context+(key,))
    elif type(expected) is float:
        assert math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-12),(context,actual,expected)
    else:
        assert actual==expected,(context,actual,expected)


def verify(evidence_path, auxiliary_path):
    native = load_lines(evidence_path)
    auxiliary = load_lines(auxiliary_path)
    frozen = load_lines(HERE/"FROZEN_SCORES.jsonl.gz")
    with gzip.open(HERE/"expected.json.gz","rt",encoding="utf8") as f:
        expected_cells = json.load(f)
    roster = json.loads((HERE/"ROSTERS.json").read_text(encoding="utf-8-sig"))
    ordered = roster["ordered_ids"]
    assert native.keys()==auxiliary.keys()==frozen.keys() and len(native)==1664
    assert roster["seed"]==202612010401 and roster["budgets"]==list(BUDGETS)
    train_ids = {i for i,t in native.items() if t["holdout_band"]=="train"}
    anchors = sorted(i for i,t in native.items() if t["original_gate_fit"])
    rest = sorted(train_ids-set(anchors))
    random.Random(roster["seed"]).shuffle(rest)
    assert len(anchors)==64 and len(train_ids)==928 and anchors+rest==ordered
    banks = {
        i:{arm:{(role,k) for role in ROLES for k in counts[role]}
           for arm,counts in task["unique_local_receipts"].items()}
        for i,task in native.items()
    }
    holdouts = {b:[i for i,t in native.items() if t["holdout_band"]==b] for b in range(3)}
    assert [len(v) for v in holdouts.values()]==[245,246,245]

    def won(i,arm):
        return native[i]["native_wins"][arm]

    def active(i):
        return native[i]["actionable"]

    def score(i,count,head):
        return frozen[i]["scores"][str(count)][head]

    for i in native:
        for n in BUDGETS:
            assert all((score(i,n,a) is not None)==active(i) for a in (P,R))
        if active(i):
            cached = auxiliary[i]["score"]["full_logistic"]
            assert all([score(i,928,a)]==v for a,v in zip((P,R),cached,strict=True))

    @lru_cache(maxsize=None)
    def training(count, key, full):
        execute,head,target = POLICIES[key]
        r_required = R in (execute,head,target)
        out = Counter()
        for i in ordered[:count]:
            known = set(banks[i][F])
            if full or active(i) and won(i,F):
                known |= banks[i][head]
            if r_required:
                known |= banks[i]["old_trigger_fit"]
            add(out,known)
        # Every old trigger-fit task is in every prefix. There is no out-of-prefix gate cost.
        return role_count(out)

    checked = set()
    accounts = 0
    for cell in expected_cells:
        n,b,risk,key = (cell[k] for k in ("budget","band","risk","policy"))
        context = (n,b,risk,key)
        assert context not in checked
        checked.add(context)
        expected = cell["expected"]
        go,head,target = POLICIES[key]
        assess = holdouts[b]
        cal = sorted(i for band,tasks in holdouts.items() if band!=b for i in tasks)
        actionable_cal = [i for i in cal if active(i)]
        conditions = [i for i in actionable_cal if risk=="marginal" or won(i,F)]
        rank = (len(conditions)+1)//200
        failures = sorted(score(i,n,head) for i in conditions if won(i,F) and not won(i,target))
        threshold = failures[rank-1] if rank and rank<=len(failures) else None
        compare({"n":len(conditions),"rank":rank,"losses":len(failures),
                 "cutoff":[threshold] if threshold is not None else "positive infinity" if rank else None},
                expected["cutoff"],context+("cutoff",))

        deployment = Counter()
        deploy_cost = Counter()
        for i in assess:
            release = rank>0 and active(i) and (threshold is None or score(i,n,head)<threshold)
            arm = go if release else F
            ref, p_w, r_w = (won(i,a) for a in (F,P,R))
            deployment.update({
                "admit":release,"wins":won(i,arm),"ref_losses":ref and not won(i,arm),
                "ref_failure_gains":not ref and won(i,arm),"eligible":active(i),
                "eligible_ref_wins":active(i) and ref,
                "rescues_ref_win":release and ref and not p_w and r_w,
                "spoils_ref_win":release and ref and p_w and not r_w,
                "rescues_ref_failure":release and not ref and not p_w and r_w,
                "spoils_ref_failure":release and not ref and p_w and not r_w,
            })
            deploy_cost.update(native[i]["logical_calls"][arm])
        for k,value in deployment.items():
            assert expected[k]==value,(context,k,expected[k],value)
        assert expected["calls"]==role_count(deploy_cost)
        assert expected["n_cal"]==len(cal) and expected["n_deploy"]==len(assess)
        visited, tested = set(),set()
        stop, loss = None,0
        if rank:
            for i in sorted(actionable_cal,key=lambda i:(score(i,n,head),i)):
                visited.add(i)
                if won(i,F):
                    tested.add(i)
                    if not won(i,target):
                        loss += 1
                        if loss==rank:
                            stop = score(i,n,head)
                            break
        assert stop==threshold
        schedules = ("full_pairs","ref_first","prefix_first") if risk=="marginal" else ("full_pairs","ref_first")
        assert set(expected["accounts"])==set(schedules)
        for schedule in schedules:
            pair = schedule=="full_pairs"
            prefix = schedule=="prefix_first"
            actual = Counter()
            for i in cal:
                if prefix and i not in visited:
                    actual.update(dict(zip(ROLES,auxiliary[i]["prefix"],strict=True)))
                else:
                    bought = banks[i][F]
                    if pair or i in tested:
                        bought = bought|banks[i][target]
                    add(actual,bought)
            cal_cost = role_count(actual)
            fit = training(n,key,pair)
            account = {
                "training_total":fit,"calibration_calls":cal_cost,
                "calibration_search":{
                    "calls":cal_cost,"n":len(conditions),"rank":rank,
                    "cutoff":[stop] if stop is not None else "positive infinity" if rank else "keep REF",
                    "inspected_ref_suffix":len(visited) if prefix else len(cal),
                    "inspected_alternatives":len(cal) if pair else len(tested),
                    "actual_loss_count_inspected":loss,
                },
                "actual_complete":{role:fit[role]+cal_cost[role]+deploy_cost[role] for role in ROLES},
                "projected_complete_bill":{str(h):{role:fit[role]+800*cal_cost[role]/len(cal)
                                                  +h*deploy_cost[role]/len(assess) for role in ROLES}
                                           for h in HORIZONS},
            }
            compare(account,expected["accounts"][schedule],context+(schedule,))
            accounts += 1
    assert checked=={(n,b,risk,p) for n in BUDGETS for b in range(3)
                     for risk in ("marginal","conditional") for p in POLICIES}
    assert accounts==375
    return {"policy_fold_risk_cells":len(checked),"collection_accounts":accounts}


if __name__ == "__main__":
    base = HERE.parent
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--veto-evidence",type=Path,default=base/"burst_veto",
                     help="Directory with the shared evidence.jsonl.gz")
    cli.add_argument("--acquisition",type=Path,default=base/"acquisition",
                     help="Directory with the shared scores_and_prefix_counts.jsonl.gz")
    args = cli.parse_args()
    print(json.dumps(verify(args.veto_evidence/"evidence.jsonl.gz",
                            args.acquisition/"scores_and_prefix_counts.jsonl.gz")))
