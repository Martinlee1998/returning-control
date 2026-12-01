"""Recalculate archived handback decisions at exploratory risk tolerances."""
from collections import defaultdict
from fractions import Fraction
import gzip
import json
import math

import numpy as np

from evaluate import ARMS, OUT, POLICIES, ROLES, apply_cutoff, read_gzip, summarize

F, P, R = ARMS
RISK_LEVELS = (Fraction("0.01"), Fraction("0.025"), Fraction("0.05"), Fraction("0.10"))


def count_roles(values):
    return dict(zip(ROLES, values.tolist(), strict=True))


def cutoff_at(scores, loss, eligible, alpha):
    n = int(eligible.sum())
    rank = (n+1)*alpha.numerator//alpha.denominator
    keys = sorted(v for v,lost,use in zip(scores,loss,eligible,strict=True) if lost and use)
    threshold = None if rank == 0 else keys[rank-1] if rank <= len(keys) else (math.inf,)
    display = "positive infinity" if threshold is not None and math.isinf(threshold[0]) else threshold
    return threshold, {"eligible":n,"rank":rank,"threshold":display,"calibration_losses":len(keys)}


def add_bills(row, training, gate, cal, cal_n, deploy, deploy_n):
    row["standalone_training_calls"] = count_roles(training)
    row["incremental_trigger_fit_calls"] = count_roles(gate)
    row["calibration_calls"] = count_roles(cal)
    row["observed_logical_bill"] = count_roles(training+gate+cal+deploy)
    row["projected_800_800_complete_bill"] = count_roles(training+gate+800*(cal/cal_n+deploy/deploy_n))


def advantages(row, reference, cal_n, deploy_n):
    rates = {}
    for role in ROLES:
        premium = (
            row["standalone_training_calls"][role]-reference["standalone_training_calls"][role]
            + row["incremental_trigger_fit_calls"][role]-reference["incremental_trigger_fit_calls"][role]
            + 800*(row["calibration_calls"][role]-reference["calibration_calls"][role])/cal_n
        )
        saving = (reference["calls"][role]-row["calls"][role])/deploy_n
        rates[role] = {
            "upfront_premium_at_800_cal":premium,
            "deployment_saving_per_task":saving,
            "break_even_tasks":math.ceil(max(0,premium)/saving) if saving>0 else None,
            "full_800_800_delta":premium-800*saving,
        }
    return rates


def main():
    archived = json.loads((OUT/"DEVELOPMENT.json").read_text(encoding="utf8"))
    labels = read_gzip(OUT/"LABELS_AND_COSTS.jsonl.gz")
    with gzip.open(OUT/"SCORES_AND_BANDS.json.gz","rt",encoding="utf8") as f:
        frozen = json.load(f)
    task_bands = np.array([str(frozen["bands_by_task"][r["id"]]) for r in labels])
    observed = np.array([[r["arms"][a]["won"] for a in ARMS] for r in labels])
    eligible = np.array([r["eligibility"]=="actionable_handback" for r in labels])
    calls = {
        a:np.array([[r["arms"][a]["calls"].get(role,0) for role in ROLES] for r in labels])
        for a in ARMS
    }
    old_folds = {(f["model"],f["assessment_band"]):f for f in archived["folds"]}
    report = {"title":"Exploratory archived risk/cost frontier","alphas":[float(x) for x in RISK_LEVELS],
              "original_primary_alpha":0.005,"training_tasks":int(sum(task_bands=="train")),
              "assessment_tasks":int(sum(task_bands!="train")),"new_model_calls":0,"refit":False,
              "bill_roles":ROLES,"folds":[],"pooled":[]}

    for model, heads in frozen["scores_in_label_row_order"].items():
        scores = {
            a:[tuple(x) if x is not None else (math.inf,) for x in heads[a]]
            for a in (P,R)
        }
        for alpha in RISK_LEVELS:
            for risk, subset in (("marginal",eligible),("conditional",eligible&observed[:,0])):
                combined = defaultdict(list)
                for band in range(3):
                    test = task_bands==str(band)
                    cal = (task_bands!="train")&~test
                    n_cal, n_test = int(cal.sum()),int(test.sum())
                    fold = {"model":model,"alpha":float(alpha),"risk":risk,"band":band,
                            "n_cal":n_cal,"n_assess":n_test,"policies":{}}
                    local_calls = {a:v[test] for a,v in calls.items()}
                    for name,(execute,head,target) in POLICIES.items():
                        j = ARMS.index(target)
                        loss = observed[:,0]&~observed[:,j]
                        threshold, detail = cutoff_at(scores[head],loss,subset&cal,alpha)
                        local_scores = [v for v,use in zip(scores[head],test,strict=True) if use]
                        mask = apply_cutoff(local_scores,threshold,eligible[test])
                        row,_,paid = summarize(mask,execute,observed[test],eligible[test],local_calls)
                        previous = old_folds[model,band]["risks"][risk]["policies"][name]
                        training, gate, cal_bill = (
                            np.array([previous[k][role] for role in ROLES])
                            for k in ("train_calls","gate_increment_calls","calibration_calls")
                        )
                        row.update(detail=detail,
                                   coverage=row["admit"]/row["eligible"],
                                   risk_observed=row["ref_losses"]/int(sum(subset&test)))
                        add_bills(row,training,gate,cal_bill,n_cal,paid.sum(axis=0),n_test)
                        fold["policies"][name] = row
                        combined[name].append(row)
                    for name,row in fold["policies"].items():
                        row["versus_P_own"] = advantages(row,fold["policies"]["P/P"],n_cal,n_test)
                    report["folds"].append(fold)
                pool = {"model":model,"alpha":float(alpha),"risk":risk,"policies":{}}
                for name, rows in combined.items():
                    values = {k:sum(r[k] for r in rows) for k,v in rows[0].items() if type(v) is int}
                    values["calls"] = {role:sum(r["calls"][role] for r in rows) for role in ROLES}
                    values["calibration_ranks"] = [r["detail"]["rank"] for r in rows]
                    values["coverage"] = values["admit"]/values["eligible"]
                    denominator = values["eligible"] if risk=="marginal" else values["eligible_ref_wins"]
                    values["risk_observed"] = values["ref_losses"]/denominator
                    training = np.array([rows[0]["standalone_training_calls"][role] for role in ROLES])
                    gate = np.array([rows[0]["incremental_trigger_fit_calls"][role] for role in ROLES])
                    cal_bill = np.array([sum(r["calibration_calls"][role] for r in rows) for role in ROLES])
                    deploy = np.array([values["calls"][role] for role in ROLES])
                    # Every held-out room serves in exactly two calibration folds.
                    assert np.all(cal_bill%2==0)
                    add_bills(values,training,gate,cal_bill//2,report["assessment_tasks"],deploy,values["n"])
                    pool["policies"][name] = values
                for row in pool["policies"].values():
                    row["versus_P_own"] = advantages(
                        row,pool["policies"]["P/P"],report["assessment_tasks"],row["n"]
                    )
                report["pooled"].append(pool)
    (OUT/"EXPLORATORY_RISK_FRONTIER.json").write_text(
        json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8"
    )
    print(f"Archived scores only: {len(report['folds'])} fold records, {len(report['pooled'])} pooled records")


if __name__ == "__main__":
    main()
