"""Prespecified tolerance and task-family analyses from compact, completed native episodes."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

POLICIES = ("permanent", "reentry")
REF = "reference"
ESTIMANDS = ("actionable_marginal", "actionable_conditional_ref_win", "all_entered_marginal")
INFINITY = (float("inf"), float("inf"))
KEEP = (-float("inf"), -float("inf"))


def key(task):
    signal = task["score"]
    return (int(signal["repeat"]), signal["score"]) if signal is not None else None


def display(cut):
    if cut == KEEP:
        return "keep reference"
    if cut == INFINITY:
        return "positive infinity"
    return list(cut)


def eligible(task, estimand):
    if estimand == "all_entered_marginal":
        return task["entry"] is not None
    return (task["eligibility"] == "actionable_handback" and
            (estimand != "actionable_conditional_ref_win" or task["arms"][REF]["won"]))


def returned(task, cutoff):
    score = key(task)
    return score is not None and score < cutoff


def counts(tasks, choose):
    result = Counter()
    for task in tasks:
        arm, back = choose(task)
        ref = task["arms"][REF]["won"]
        result.update(dict(n=1, actionable=int(task["eligibility"]=="actionable_handback"),
                           reference_successes=int(ref), actionable_reference_successes=int(ref and task["eligibility"]=="actionable_handback"),
                           won=int(arm["won"]), lost=int(ref and not arm["won"]), gained=int(arm["won"] and not ref),
                           base=arm["calls"].get("base",0), expert=arm["calls"].get("expert",0), handbacks=int(back),
                           reentries=int(arm.get("reentry") is not None), actions=arm["native_actions"]))
    return dict(result)


def chooser(policy, cutoff):
    def choose(task):
        back = returned(task, cutoff)
        return task["arms"][policy if back else REF], back
    return choose


def summarize_fit(cal, ev, policy, denominator):
    loss_keys = sorted(key(t) if t["arms"][REF]["won"] and not t["arms"][policy]["won"] else INFINITY for t in cal)
    rank = (len(loss_keys)+1)//denominator
    cut = loss_keys[rank-1] if rank else KEEP
    details = dict(n=len(cal),rank=rank,threshold=display(cut),finite_loss_keys=sum(k!=INFINITY for k in loss_keys),
                   equal_loss_keys=sum(v==cut for v in loss_keys),strictly_lower_loss_keys=sum(v<cut for v in loss_keys),
                   evaluation_handback_keys_equal=sum(key(t)==cut for t in ev))
    return cut, details


def validate_evidence(main, groups):
    for phase, rows in (("fit", groups["fit"]), ("population", groups["calibration"]+groups["evaluation"])):
        verified = json.loads((main/phase/"VERIFIED.json").read_text())
        by_id = {r["id"]:r for r in verified["records"]}
        assert verified["complete"] and set(by_id)=={t["id"] for t in rows}
        assert verified["tasks"]==len(rows) and verified["episodes"]==3*len(rows)
        for t in rows:
            r=by_id[t["id"]]
            assert r["ref_won"]==t["arms"][REF]["won"] and r["eligibility"]==t["eligibility"]
            assert all(a["status"] in ("completed","policy_failure") for a in t["arms"].values())
            assert r["native_steps"]==sum(a["native_actions"] for a in t["arms"].values())
        assert sum(r["native_steps"] for r in by_id.values())==verified["n_native_actions_replayed"]

def write_tables(path, data):
    text=["# ALFWorld tolerance and family comparisons","",
        "The evaluation roster contains 800 tasks. The common 64-task fitting bank used 3,403 receiver calls and 497 expert calls. Calibration calls are the union of the reference and the arm used to learn the cutoff. Matched totals add fitting, calibration and deployment calls.",
        "","## Tolerance comparisons","","The marginal denominator includes actionable handbacks. The conditional denominator retains reference wins among those handbacks. Each row deploys its own calibrated cutoff. The JSON also includes both transferred cutoffs and the all-entered analysis.","",
        "| Tolerance | Denominator | Policy | Calibration n | Rank | Handbacks | Wins | Losses | Calibration receiver / expert | Deployment receiver / expert | Matched receiver / expert |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    names={"actionable_marginal":"Marginal","actionable_conditional_ref_win":"Conditional"}
    for tolerance,items in data["procedures"].items():
        for name,label in names.items():
            for policy in POLICIES:
                procedure=items[name]
                fit=procedure["calibration"][policy]
                row=procedure["deployment"][policy+"_at_"+policy+"_cutoff"]
                bank,full=row["calibration"],row["full_matched_bill"]
                arm_name="PERM" if policy=="permanent" else "REENTRY"
                text.append(f"| {tolerance} | {label} | {arm_name} | {fit['n']} | {fit['rank']} | {row['handbacks']} | {row['won']} | {row['lost']} | {bank['base']} / {bank['expert']} | {row['base']} / {row['expert']} | {full['base']} / {full['expert']} |")
    text += ["","At conditional 0.25%, rank zero assigned REF to both policies. The table shows the actual matched acquisition design. Restricting calibration queries to the reference once this constant rule suffices gives the same 5,337 calibration expert calls for either policy.","",
       "## Evaluation by task family at 0.5%","","Each policy cell gives wins, losses of a reference win, receiver calls and expert calls, in that order. REF wins among actionable tasks provide the conditional evaluation denominator. The full reference-win count is the first number in the REF column. Cutoffs are global across families.",""]
    standalone=data["standalone_coverage"]=="complete"
    header="| Family | Tasks | Actionable | Actionable REF wins | REF | Marginal PERM | Marginal REENTRY | Conditional PERM | Conditional REENTRY |"
    text += [header + (" Receiver-only | Expert-only |" if standalone else ""), "|---|"+"---:|"*(10 if standalone else 8)]
    labels={"look_at_obj_in_light":"Examine in light","pick_and_place_simple":"Simple placement",
        "pick_clean_then_place_in_recep":"Clean and place","pick_cool_then_place_in_recep":"Cool and place",
        "pick_heat_then_place_in_recep":"Heat and place","pick_two_obj_and_place":"Place two objects"}
    for family,stats in data["family_primary"].items():
        ref=stats[REF]
        cells=[labels[family],str(ref["n"]),str(ref["actionable"]),str(ref["actionable_reference_successes"])]
        columns=[ref]+[stats[name][p+"_at_"+p+"_cutoff"] for name in names for p in POLICIES]
        if standalone:
            columns.extend(stats[p+"_only"] for p in ("base","expert"))
        for item in columns:
            cells.append(" / ".join(str(item[k]) for k in ("won","lost","base","expert")))
        text.append("| "+" | ".join(cells)+" |")
    if not standalone:
        text+=["","Standalone controls are still being collected on these same identities."]
    path.write_text("\n".join(text)+"\n",encoding="utf-8")


def main(directory, output, with_controls=False, tables=None):
    with gzip.open(directory/"FORMAL_TASKS.jsonl.gz","rt",encoding="utf-8") as stream:
        all_rows=list(map(json.loads,stream))
    groups={split:[t for t in all_rows if t["split"]==split] for split in ("fit","calibration","evaluation")}
    fit,cal,ev=groups.values()
    validate_evidence(directory,groups)
    primary=json.loads((directory/"FORMAL_REPORT.json").read_text())
    split=json.loads((directory/"SPLIT.json").read_text())
    assert [t["id"] for t in cal]==split["calibration_ids"] and [t["id"] for t in ev]==split["evaluation_ids"]
    fit_bill={r:sum(t["all_arm_union_calls"][r] for t in fit) for r in ("base","expert")}
    banks={p:{r:sum(t["calibration_union_calls"][p][r] for t in cal) for r in ("base","expert")} for p in POLICIES}
    assert len({t["id"] for t in all_rows})==len(all_rows)
    families={f:[t for t in ev if t["family"]==f] for f in sorted({t["family"] for t in ev})}
    refs=lambda t:(t["arms"][REF],False)
    family_results={f:{REF:counts(tasks,refs)} for f,tasks in families.items()}
    assert len(families)==6
    procedures={}
    for denominator,label in ((400,"0.25%"),(200,"0.5%"),(100,"1%")):
        procedures[label]={}
        for name in ESTIMANDS:
            sub=[t for t in cal if eligible(t,name)]
            fits={p:summarize_fit(sub,ev,p,denominator) for p in POLICIES}
            pset,rset=({t["id"] for t in ev if returned(t,fits[p][0])} for p in POLICIES)
            comparison=dict(permanent_only_handbacks=len(pset-rset),reentry_only_handbacks=len(rset-pset),
                            both_handback=len(pset&rset),neither_handback=len(ev)-len(pset|rset))
            rows={}
            for source,(threshold,details) in fits.items():
                for action in POLICIES:
                    choice=chooser(action,threshold)
                    row=counts(ev,choice)
                    row.update(common_fit=fit_bill,calibration=banks[source],
                        full_matched_bill={r:fit_bill[r]+banks[source][r]+row[r] for r in ("base","expert")})
                    title=action+"_at_"+source+"_cutoff"
                    rows[title]=row
                    if denominator==200:
                        original=primary["procedures"][name]
                        assert all(details[k]==original["calibration"][source][k] for k in ("n","rank","threshold"))
                        orig=original["deployment"][title]
                        for k,j in (("won","won"),("lost","miss"),("gained","gained_reference_failures"),("handbacks","returned"),
                                    ("reentries","reentered"),("base","base_calls"),("expert","expert_calls"),("actions","native_actions")):
                            assert row[k]==orig[j]
                        assert row["full_matched_bill"]=={"base":orig["matched_full_workload_receiver_bill"],
                                                         "expert":orig["matched_full_workload_expert_bill"]}
                        if name!="all_entered_marginal":
                            for family,tasks in families.items():
                                family_results[family].setdefault(name,{})[title]=counts(tasks,choice)
            procedures[label][name]=dict(calibration={p:fits[p][1] for p in POLICIES},handback_sets=comparison,deployment=rows)
    if with_controls:
        controls_dir=directory/"reset_controls"
        report=json.loads((controls_dir/"RESET_REPORT.json").read_text())
        assert report["complete"] and report["n_eval"]==len(ev)
        with gzip.open(controls_dir/"RESET_TASKS.jsonl.gz","rt",encoding="utf-8") as stream:
            controls={row["id"]:row for row in map(json.loads,stream)}
        assert set(controls)=={t["id"] for t in ev}
        for role in ("base","expert"):
            def choose(t):
                x=controls[t["id"]]
                assert x["room"]==t["room"]
                arm=x[role]
                return dict(won=arm["won"],calls={"base":arm["base_calls"],"expert":arm["expert_calls"]},
                            native_actions=arm["native_actions"]),False
            for family,tasks in families.items():
                family_results[family][role+"_only"]=counts(tasks,choose)
            cohort=counts(ev,choose)
            assert all(cohort[k]==report["arms"][role][j] for k,j in (("won","won"),("base","base_calls"),("expert","expert_calls")))
    output.parent.mkdir(parents=True,exist_ok=True)
    data=dict(n_fit=len(fit),n_cal=len(cal),n_eval=len(ev),full_reference=counts(ev,refs),procedures=procedures,
              family_primary=family_results,standalone_coverage="complete" if with_controls else "pending",
              costs="Each cutoff's matched bill sums the same 64-task fit bank, the union of calibration REF and that cutoff's training arm inputs, and evaluation calls on its chosen paths.")
    output.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    if tables is not None:
        write_tables(tables,data)
    return data


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("primary_directory",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--with-controls",action="store_true")
    parser.add_argument("--tables",type=Path)
    args=parser.parse_args()
    main(args.primary_directory,args.output,args.with_controls,args.tables)
