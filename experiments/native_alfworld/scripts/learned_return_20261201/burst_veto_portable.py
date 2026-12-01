"""Prepare the minimal numerical burst-veto replay packet from existing artifacts."""
import gzip
import json
import shutil

from burst_veto import DEST, FEATURES
from evaluate import ARMS, OUT, ROLES, read_gzip


def write_rows(destination, rows):
    with gzip.open(destination,"wt",encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")


def normalize_receipts(raw):
    """Preserve within-task equality, remove all original receipt identifiers."""
    serial = {a:{} for a in raw}
    for role in ROLES:
        unique = sorted({x for bank in raw.values() for x in bank[role]})
        local_ids = {physical:i for i,physical in enumerate(unique)}
        for arm, bank in raw.items():
            serial[arm][role] = [local_ids[k] for k in bank[role]]
    return serial


def main():
    destination = DEST/"portable"
    destination.mkdir(exist_ok=True)
    labels = read_gzip(OUT/"LABELS_AND_COSTS.jsonl.gz")
    score = {s["id"]:s["scores"] for s in read_gzip(DEST/"FIRST_HANDBACK_SCORES.jsonl.gz")}
    acquisition = {r["id"]:r for r in read_gzip(DEST/"ACQUISITION_RECEIPTS.jsonl.gz")}
    candidates = {r["id"]:r for r in read_gzip(DEST/"CANDIDATES.jsonl.gz")}
    with gzip.open(OUT/"SCORES_AND_BANDS.json.gz","rt",encoding="utf8") as f:
        frozen_base = json.load(f)
    rosters = json.loads((DEST/"ROSTERS.json").read_text(encoding="utf-8-sig"))
    burst_train = set(rosters["burst_train_ids"])
    head_train = set(rosters["first_handback_train_ids"])
    p928 = frozen_base["scores_in_label_row_order"]["full_logistic"]["permanent"]
    assert len(labels) == len(score) == len(acquisition) == len(p928) == 1664

    feature_rows, evidence_rows = [],[]
    for row, baseline in zip(labels,p928,strict=True):
        tid = row["id"]
        public = candidates.get(tid)
        first_handoff = dict(score[tid],P928=baseline[0] if baseline is not None else None)
        candidate = None if public is None else {
            "features":[public["values"][name] for name in FEATURES],"score":public["prediction"],
        }
        feature_rows.append({"id":tid,"first_handback_scores":first_handoff,"burst_candidate":candidate})
        train = "veto" if tid in burst_train else "head" if tid in head_train else None
        evidence_rows.append({
            "id":tid,"room":row["room"],"holdout_band":frozen_base["bands_by_task"][tid],
            "training_stage":train,"original_gate_fit":row["split"]=="fit",
            "actionable":row["eligibility"]=="actionable_handback",
            "native_wins":{a:row["arms"][a]["won"] for a in ARMS},
            "logical_calls":{a:{k:row["arms"][a]["calls"].get(k,0) for k in ROLES} for a in ARMS},
            "unique_local_receipts":normalize_receipts(acquisition[tid]["preexisting_branches_and_training_receipt_ids"]),
        })

    write_rows(destination/"features.jsonl.gz",feature_rows)
    write_rows(destination/"evidence.jsonl.gz",evidence_rows)
    shutil.copyfile(DEST/"FROZEN_VETO_MODEL.json",destination/"frozen_trigger.json")
    report = json.loads((DEST/"RESULTS.json").read_text(encoding="utf8"))
    sensitivity = json.loads((DEST/"P928_SENSITIVITY.json").read_text(encoding="utf8"))
    cell_fields = (
        "admit","wins","ref_losses","ref_failure_gains","calls","training_total",
        "head_training_calls","veto_training_calls","extra_prior_gate_training_calls",
        "calibration_calls","projected_complete_bill","cutoff",
    )
    expected = {
        "raw_heldout_burst":report["raw_branch"]["assessment"],
        "cells":[{
            "risk":f["risk"],"band":f["band"],"policies":{
                name:{k:r[k] for k in cell_fields} for name,r in f["policies"].items() if "/" in name and "REF/" not in name
            }} for f in report["folds"]],
        "P928": {risk:{
            "baseline":{k:r["P928"][k] for k in cell_fields if k in r["P928"]},
            "veto":{k:r["V128_800"][k] for k in cell_fields if k in r["V128_800"]},
            "contrast":r["V_relative_to_P928"],
        } for risk,r in sensitivity["pooled"].items()},
    }
    (destination/"expected.json").write_text(json.dumps(expected,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
