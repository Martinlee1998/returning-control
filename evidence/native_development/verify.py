"""Read frozen predictions and independently reconstruct policies against native labels."""
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import argparse

here = Path(__file__).resolve().parent
dev = here
orig = here.parent / "native_interactive"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()


def lines(path):
    with gzip.open(path, "rt") as handle:
        return list(map(json.loads, handle))


compact = {x["id"]: x for x in lines(orig / "FORMAL_TASKS.jsonl.gz")}
labels = lines(dev / "LABELS_AND_COSTS.jsonl.gz")
with gzip.open(dev / "SCORES_AND_BANDS.json.gz", "rt") as handle:
    scores = json.load(handle)
bands = scores["bands_by_task"]
rooms = defaultdict(set)
for tid, row in compact.items():
    rooms[row["room"]].add(bands[tid])
assert all(len(x) == 1 for x in rooms.values())
assert set(bands) == set(compact) == {r["id"] for r in labels}
reported = json.loads((dev / "DEVELOPMENT.json").read_text())
P, R, F = "permanent", "reentry", "reference"
policies = {"P/P": (P, P, P), "R/R": (R, R, R), "R/P": (R, P, R),
            "P/R": (P, R, P), "R/Pmask": (R, P, P)}
all_rows = [compact[r["id"]] for r in labels]
fit_pool = [r for r in all_rows if bands[r["id"]] == "train"]
report = {}
verified = 0
for model, heads in scores["scores_in_label_row_order"].items():
    for risk in ["marginal", "conditional"]:
        accounts = defaultdict(Counter)
        overlap = defaultdict(Counter)
        loss_ranks = []
        for band in range(3):
            outer = next(f for f in reported["folds"] if f["model"] == model and f["assessment_band"] == band)
            inner = outer["risks"][risk]
            indices = [i for i,row in enumerate(all_rows) if bands[row["id"]] == band]
            cal = [i for i,row in enumerate(all_rows) if bands[row["id"]] not in (band, "train")]
            masks = {}
            deployed = {}
            for label, (execute, head, cutoff_target) in policies.items():
                keys = []
                for i in cal:
                    r = all_rows[i]
                    ok = r["score"] is not None and (risk == "marginal" or r["arms"][F]["won"])
                    if ok:
                        harm = r["arms"][F]["won"] and not r["arms"][cutoff_target]["won"]
                        keys.append(tuple(heads[head][i]) if harm else (math.inf,))
                k = (len(keys) + 1) // 200
                th = sorted(keys)[k-1] if k else (-math.inf,)
                if label == "P/P":
                    loss_ranks.append([len(keys), k])
                admit = {i for i in indices if all_rows[i]["score"] is not None and tuple(heads[head][i]) < th}
                masks[label] = admit
                chosen = {i: all_rows[i]["arms"][execute if i in admit else F] for i in indices}
                deployed[label] = chosen
                totals = Counter(admit=len(admit), wins=sum(x["won"] for x in chosen.values()),
                                 ref_losses=sum(all_rows[i]["arms"][F]["won"] and not x["won"] for i,x in chosen.items()))
                for role in ["base","expert"]:
                    totals[role] = sum(x["calls"].get(role,0) for x in chosen.values())
                accounts[label].update(totals)
                observed = inner["policies"][label]
                assert list(totals.values()) == [observed["admit"], observed["wins"], observed["ref_losses"],
                                                 observed["calls"]["base"], observed["calls"]["expert"]]
                for role in ["base", "expert"]:
                    train = sum(x["calibration_union_calls"][head][role] for x in fit_pool) if model != "old" else 0
                    gate_needed = R in (execute, cutoff_target) or (model != "old" and head == R)
                    gate = (sum(x["gate_cost"][role] for x in labels) if model == "old"
                            else sum(x["gate_increment_with_reentry_training"][role] for x in labels) if head == R else 0)
                    fixed = train + (gate if gate_needed else 0)
                    c = sum(all_rows[i]["calibration_union_calls"][cutoff_target][role] for i in cal)
                    assert observed["full_calls"][role] == fixed + c + totals[role]
                    projected = fixed + 800*(c/len(cal) + totals[role]/len(indices))
                    assert abs(observed["projected_800_800_calls"][role] - projected) < 1e-7
                verified += 1
            for i in indices:
                original = all_rows[i]["arms"]
                t = "".join(str(int(original[k]["won"])) for k in (F,P,R))
                m = ("both" if i in masks["P/P"] and i in masks["R/R"] else
                     "P_only" if i in masks["P/P"] else "R_only" if i in masks["R/R"] else "neither")
                left, right = (deployed[p][i] for p in ("P/P","R/R"))
                cell = Counter(n=1,wins=int(right["won"])-int(left["won"]))
                for role in ("base","expert"):
                    cell[role] = right["calls"].get(role,0) - left["calls"].get(role,0)
                overlap[t+" "+m].update(cell)
        report[model+" "+risk] = dict(totals=accounts, overlap=overlap, calibration_ranks=loss_ranks)

out = {"verified_model_population_fold_policy_cells": verified, "comparisons": report}
args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(verified, "policy cells agree")
