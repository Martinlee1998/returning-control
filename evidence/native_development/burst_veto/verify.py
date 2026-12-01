"""Independently replay portable numerical burst-veto data. Python 3.10+, standard library only."""
import gzip
import json
import math
from collections import Counter
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent
F, P, R, V = "reference", "permanent", "reentry", "veto_reentry"
ROLES = ("base", "expert")
WORKLOADS = (800, 5000, 10000, 20000)
POLICIES = {
    "P/P": (P,P,P),
    "V/P": (V,P,V),
    "V/V": (V,V,V),
    "P/V": (P,V,P),
    "V/Pmask": (V,P,P),
    "R/P": (R,P,R),
    "R/R": (R,R,R),
    "P/R": (P,R,P),
    "R/Pmask": (R,P,P),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_records(path):
    with gzip.open(path,"rt",encoding="utf8") as stream:
        return {row["id"]:row for row in map(json.loads,stream)}


def compare(actual, expected, context=()):
    if isinstance(expected,dict):
        for k,v in expected.items():
            compare(actual[k],v,context+(k,))
    elif isinstance(expected,list):
        assert len(actual)==len(expected), context
        for i,(a,e) in enumerate(zip(actual,expected,strict=True)):
            compare(a,e,context+(i,))
    elif type(expected) is float:
        assert math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-12), (context,actual,expected)
    else:
        assert actual == expected, (context,actual,expected)


def trigger_score(values, model):
    imputed = [x if x is not None else m for x,m in zip(values,model["imputer_median"],strict=True)]
    flags = [int(values[i] is None) for i in model["missing_indicator_columns"]]
    augmented = imputed + flags
    selected = [augmented[i] for i in model["retained_columns"]]
    terms = [
        (x-mean)/scale*coef for x,mean,scale,coef in
        zip(selected,model["scaler_mean"],model["scaler_scale"],model["ridge_coefficients"],strict=True)
    ]
    return math.fsum(terms)+model["ridge_intercept"]


def sum_calls(rows, accessor):
    totals = Counter()
    for row in rows:
        totals.update(accessor(row))
    return {role:totals[role] for role in ROLES}


def joined_cost(row, *banks):
    refs = row["unique_local_receipts"]
    return {role:len(set().union(*(refs[b][role] for b in banks))) for role in ROLES}


def effective(row, arm):
    if arm != V:
        return arm
    return R if row["buy"] else P


def native(row, arm):
    return row["native_wins"][effective(row,arm)]


def score(row, head):
    return row["first_handback_scores"][head]


def training_parts(rows, executor, head, cutoff):
    needs_veto = V in (executor,head,cutoff)
    needs_trigger = needs_veto or R in (executor,head,cutoff)
    head_bank = []
    veto_bank = []
    gate_delta = []
    for row in rows:
        existing = []
        phase = row["training_stage"]
        if phase=="head" or head=="P928" and phase=="veto":
            branch = effective(row,P if head=="P928" else head)
            existing.extend((F,branch))
            head_bank.append(joined_cost(row,*existing))
        if phase == "veto" and needs_veto:
            existing.append("veto_training")
            veto_bank.append(joined_cost(row,"veto_training"))
        if needs_trigger and row["original_gate_fit"]:
            before = joined_cost(row,*existing)
            after = joined_cost(row,*existing,"old_trigger_fit")
            gate_delta.append({role:after[role]-before[role] for role in ROLES})
    h,s,g = (sum_calls(bank,lambda r:r) for bank in (head_bank,veto_bank,gate_delta))
    return {
        "head_training_calls":h,"veto_training_calls":s,"extra_prior_gate_training_calls":g,
        "training_total":{role:h[role]+s[role]+g[role] for role in ROLES},
    }


def project(row, cal_n):
    return {str(n):{
        role:row["training_total"][role]+800*row["calibration_calls"][role]/cal_n
        +n*row["calls"][role]/row["n"] for role in ROLES
    } for n in WORKLOADS}


def evaluate(rows, train_parts, execute, head, calibration_arm, band, risk):
    test = [r for r in rows if r["holdout_band"]==band]
    cal = [r for r in rows if type(r["holdout_band"]) is int and r["holdout_band"]!=band]
    eligible_cal = [r for r in cal if r["actionable"] and (risk=="marginal" or native(r,F))]
    losses = sorted(score(r,head) for r in eligible_cal if native(r,F) and not native(r,calibration_arm))
    rank = (len(eligible_cal)+1)//200
    threshold = None if rank==0 else losses[rank-1] if rank<=len(losses) else math.inf
    decisions = {
        r["id"]:bool(r["actionable"] and threshold is not None and score(r,head)<threshold)
        for r in test
    }
    path = [(r,execute if decisions[r["id"]] else F) for r in test]
    result = {
        "n":len(test),"eligible":sum(r["actionable"] for r in test),
        "eligible_ref_wins":sum(r["actionable"] and native(r,F) for r in test),
        "admit":sum(decisions.values()),"wins":sum(native(r,a) for r,a in path),
        "ref_losses":sum(native(r,F) and not native(r,a) for r,a in path),
        "ref_failure_gains":sum(not native(r,F) and native(r,a) for r,a in path),
        "calls":sum_calls(path,lambda p:p[0]["logical_calls"][effective(*p)]),
        "calibration_calls":sum_calls(cal,lambda r:joined_cost(r,F,effective(r,calibration_arm))),
        "cutoff":{
            "n":len(eligible_cal),"rank":rank,"losses":len(losses),
            "cutoff":None if threshold is None else "positive infinity" if math.isinf(threshold) else [threshold],
        },
    }
    result.update(train_parts)
    result["projected_complete_bill"] = project(result,len(cal))
    return result


def aggregate(cells):
    names = ("n","eligible","eligible_ref_wins","admit","wins","ref_losses","ref_failure_gains")
    pooled = {name:sum(cell[name] for cell in cells) for name in names}
    pooled["training_total"] = cells[0]["training_total"]
    pooled["calls"] = sum_calls(cells,lambda r:r["calls"])
    cal = sum_calls(cells,lambda r:r["calibration_calls"])
    assert all(x%2==0 for x in cal.values())
    pooled["calibration_calls"] = {k:v//2 for k,v in cal.items()}
    pooled["projected_complete_bill"] = project(pooled,pooled["n"])
    return pooled


def contrast(veto, baseline):
    result = {}
    for role in ROLES:
        n = baseline["n"]
        n_deploy_delta = baseline["calls"][role]-veto["calls"][role]
        # Fraction arithmetic tracks an exact integer breakpoint.
        train = veto["training_total"][role]-baseline["training_total"][role]
        calibration = veto["calibration_calls"][role]-baseline["calibration_calls"][role]
        premium_units = train*n + 800*calibration
        result[role] = {
            "upfront_premium":premium_units/n,"deployment_saving_per_task":n_deploy_delta/n,
            "break_even_tasks":(max(0,premium_units)+n_deploy_delta-1)//n_deploy_delta if n_deploy_delta>0 else None,
            "complete_delta":{str(size):(premium_units-size*n_deploy_delta)/n for size in WORKLOADS},
        }
    return result


def raw_burst(rows):
    heldout = [r for r in rows if type(r["holdout_band"]) is int]
    candidates = [r for r in heldout if r["burst_candidate"] is not None]
    bought = [r for r in candidates if r["buy"]]
    vetoed = [r for r in candidates if not r["buy"]]

    def count(rows, p, r, ref_win=False):
        return sum(native(x,P)==p and native(x,R)==r and (not ref_win or native(x,F)) for x in rows)

    raw = {
        "tasks":len(heldout),"candidates":len(candidates),"native_positive":count(candidates,False,True),
        "native_negative":count(candidates,True,False),"native_neutral":sum(native(x,P)==native(x,R) for x in candidates),
        "accept":len(bought),"reject":len(vetoed),"accepted_rescues":count(bought,False,True),
        "accepted_spoils":count(bought,True,False),"rejected_rescues":count(vetoed,False,True),
        "avoided_spoils":count(vetoed,True,False),"rejected_ref_win_rescues":count(vetoed,False,True,True),
        "avoided_ref_win_spoils":count(vetoed,True,False,True),
        "accepted_rooms":len({x["room"] for x in bought}),
        "branches":{a:{"wins":sum(native(r,a) for r in heldout),
                       "calls":sum_calls(heldout,lambda r:r["logical_calls"][effective(r,a)])}
                    for a in (P,R,V)},
    }
    raw["success_delta_vs_always_buy"] = raw["branches"][V]["wins"]-raw["branches"][R]["wins"]
    for role,name in (("base","receiver"),("expert","expert")):
        raw[f"{name}_calls_saved_vs_always_buy"] = raw["branches"][R]["calls"][role]-raw["branches"][V]["calls"][role]
    return raw


def main():
    features = read_records(DIRECTORY/"features.jsonl.gz")
    evidence = read_records(DIRECTORY/"evidence.jsonl.gz")
    model = read_json(DIRECTORY/"frozen_trigger.json")
    expected = read_json(DIRECTORY/"expected.json")
    assert len(features)==1664 and features.keys()==evidence.keys()
    original = read_records(DIRECTORY.parent.parent / "native_interactive/FORMAL_TASKS.jsonl.gz")
    assert original.keys() == evidence.keys()
    for key, row in evidence.items():
        for arm in (F, P, R):
            assert row["native_wins"][arm] == original[key]["arms"][arm]["won"]
            for role in ROLES:
                assert row["logical_calls"][arm][role] == original[key]["arms"][arm]["calls"].get(role, 0)
    rows = []
    for key,c in features.items():
        candidate = c["burst_candidate"]
        buy = False
        if candidate is not None:
            prediction = trigger_score(candidate["features"],model)
            compare(prediction,candidate["score"],("trigger score",key))
            buy = prediction>0
            assert buy==(candidate["score"]>0)
        row = dict(evidence[key],buy=buy,burst_candidate=candidate,first_handback_scores=c["first_handback_scores"])
        assert row["actionable"] == all(v is not None for v in row["first_handback_scores"].values())
        if candidate is None:
            assert row["native_wins"][P]==row["native_wins"][R]
            assert row["logical_calls"][P]==row["logical_calls"][R]
        rows.append(row)

    assert sum(r["burst_candidate"] is not None for r in rows)==912
    assert Counter(r["training_stage"] for r in rows)=={None:736,"head":800,"veto":128}
    assert sum(r["original_gate_fit"] and r["training_stage"]=="veto" for r in rows)==7
    assert sum(r["original_gate_fit"] and r["training_stage"]=="head" for r in rows)==57
    assert sum_calls(rows,lambda r:joined_cost(r,"old_trigger_fit"))=={"base":866,"expert":62}
    compare(raw_burst(rows),expected["raw_heldout_burst"],("raw held-out bursts",))

    results = {"marginal":[],"conditional":[]}
    training = {name:training_parts(rows,*args) for name,args in POLICIES.items()}
    checked = 0
    for form in expected["cells"]:
        risk,band = form["risk"],form["band"]
        own_v = None
        for name,args in POLICIES.items():
            cell = evaluate(rows,training[name],*args,band,risk)
            compare(cell,form["policies"][name],(risk,band,name))
            if name=="V/V":
                own_v = cell
            checked += 1
        results[risk].append((band,own_v))

    baseline_train = training_parts(rows,P,"P928",P)
    for risk, cells in results.items():
        baseline_cells = [evaluate(rows,baseline_train,P,"P928",P,band,risk) for band,_ in cells]
        baseline = aggregate(baseline_cells)
        veto = aggregate([r for _,r in cells])
        compare(baseline,expected["P928"][risk]["baseline"],(risk,"P928"))
        compare(veto,expected["P928"][risk]["veto"],(risk,"V128+800"))
        compare(contrast(veto,baseline),expected["P928"][risk]["contrast"],(risk,"P928 contrast"))
    assert checked==54
    print("Verified 912 frozen burst predictions, 54 deployment cells and their call unions, raw held-out burst counts, and both P928 comparisons.")


if __name__=="__main__":
    main()
