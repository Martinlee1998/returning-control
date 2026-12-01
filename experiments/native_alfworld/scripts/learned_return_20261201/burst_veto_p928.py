"""Compare the existing 928-task P head with the frozen 128+800 veto pipeline."""
import gzip
import json
import math

import numpy as np

from burst_veto import DEST, as_roles, contrast, projected
from evaluate import ARMS, OUT, ROLES, apply_cutoff, gate_cutoff, read_gzip, room_intervals, summarize

F,P,R = ARMS
V = "veto_reentry"


def main():
    rows = read_gzip(OUT/"LABELS_AND_COSTS.jsonl.gz")
    selected = {r["id"]:r["vetoed_reentry_selected_branch"] for r in read_gzip(DEST/"ACQUISITION_RECEIPTS.jsonl.gz")}
    veto_scores = {r["id"]:r["scores"][V] for r in read_gzip(DEST/"FIRST_HANDBACK_SCORES.jsonl.gz")}
    with gzip.open(OUT/"SCORES_AND_BANDS.json.gz","rt",encoding="utf8") as f:
        frozen = json.load(f)
    archived = json.loads((OUT/"DEVELOPMENT.json").read_text(encoding="utf8"))
    veto = json.loads((DEST/"RESULTS.json").read_text(encoding="utf8"))
    old_folds = {r["assessment_band"]:r for r in archived["folds"] if r["model"]=="full_logistic"}
    veto_folds = {(r["risk"],r["band"]):r for r in veto["folds"]}
    band = np.array([str(frozen["bands_by_task"][r["id"]]) for r in rows])
    eligibility = np.array([r["eligibility"]=="actionable_handback" for r in rows])
    permanent_scores = [tuple(p) if p is not None else (math.inf,) for p in
                        frozen["scores_in_label_row_order"]["full_logistic"][P]]
    veto_scores = [(v,) if (v:=veto_scores[r["id"]]) is not None else (math.inf,) for r in rows]
    wins = np.array([[t["arms"][a]["won"] for a in (F,P,selected[t["id"]])] for t in rows])
    calls = {a:np.array([[t["arms"][a if a!=V else selected[t["id"]]]["calls"].get(k,0)
                          for k in ROLES] for t in rows]) for a in (F,P,V)}
    out = {"new_fits":0,"new_calls":0,"folds":[],"pooled":{}}
    for risk in ("marginal","conditional"):
        subset = eligibility if risk=="marginal" else eligibility&wins[:,0]
        totals = []
        paired = []
        for b,old in old_folds.items():
            test = band==str(b)
            cal = ~test&(band!="train")
            results = []
            paid_by_method, won_by_method = [],[]
            for a,j,scores,record in (
                (P,1,permanent_scores,old["risks"][risk]["policies"]["P/P"]),
                (V,2,veto_scores,veto_folds[risk,b]["policies"]["V/V"]),
            ):
                threshold,receipt = gate_cutoff(scores,wins[:,0]&~wins[:,j],subset&cal)
                local_scores = [s for s,z in zip(scores,test,strict=True) if z]
                admitted = apply_cutoff(local_scores,threshold,eligibility[test])
                summary,won,paid = summarize(admitted,a if a==P else R,wins[test],eligibility[test],
                                              {F:calls[F][test],P:calls[P][test],R:calls[V][test]})
                for k in ("admit","wins","ref_losses","ref_failure_gains","calls"):
                    assert summary[k]==record[k]
                assert receipt["rank"] == (old["risks"][risk]["cutoffs"]["P/P"] if a==P else record["cutoff"])["rank"]
                summary.update(
                    training_total=record["train_calls" if a==P else "training_total"],
                    calibration_calls=record["calibration_calls"],cutoff=receipt,
                    coverage=summary["admit"]/summary["eligible"],
                    observed_risk=summary["ref_losses"]/int(sum(subset&test)),
                )
                amounts = [np.array([summary[field][role] for role in ROLES])
                           for field in ("training_total","calibration_calls","calls")]
                summary["projected_complete_bill"] = projected(
                    amounts[0],amounts[1],int(cal.sum()),amounts[2],int(test.sum())
                )
                results.append(summary)
                won_by_method.append(won)
                paid_by_method.append(paid)
            for t,rf,wp,wv,cp,cv in zip(
                [r for r,z in zip(rows,test,strict=True) if z],wins[test,0],
                *won_by_method,*paid_by_method,strict=True,
            ):
                paired.append((t["room"],(int(rf),int(wp),int(wv),cp,cv)))
            out["folds"].append(dict(risk=risk,band=b,P928=results[0],V128_800=results[1],
                                    V_relative_to_P928=contrast(results[1],results[0],int(cal.sum()),int(test.sum()))))
            totals.append(results)
        pooled = []
        for method in range(2):
            its_rows = [r[method] for r in totals]
            summary = {k:sum(r[k] for r in its_rows) for k,v in its_rows[0].items() if type(v) is int}
            totals_by_role = {
                k:np.array([sum(r[k][role] for r in its_rows) for role in ROLES])
                for k in ("calibration_calls","calls")
            }
            totals_by_role["calibration_calls"] //= 2
            training = np.array([its_rows[0]["training_total"][role] for role in ROLES])
            summary.update(training_total=as_roles(training),
                           **{k:as_roles(v) for k,v in totals_by_role.items()})
            summary["projected_complete_bill"] = projected(
                training,totals_by_role["calibration_calls"],summary["n"],totals_by_role["calls"],summary["n"]
            )
            pooled.append(summary)
        out["pooled"][risk] = dict(P928=pooled[0],V128_800=pooled[1],
                                  V_relative_to_P928=contrast(pooled[1],pooled[0],pooled[0]["n"],pooled[0]["n"]),
                                  room_intervals=room_intervals(paired,["P928","V128_800"]))
    (DEST/"P928_SENSITIVITY.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for risk,r in out["pooled"].items():
        print(risk,r["V_relative_to_P928"]["expert"])


if __name__=="__main__":
    main()
