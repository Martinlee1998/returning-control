"""Independently reconstruct the advancement gates from native branch receipts and public vectors."""
from collections import Counter
import gzip
from itertools import groupby
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, kron, vstack
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2] / "results"
OLD = ROOT / "timing_development_20261201"
NEW = ROOT / "rescue_timing_20261201"
DIAG = NEW / "diagnostic"


def lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = list(map(json.loads, stream))
    assert len(rows) == len({r["id"] for r in rows})
    return {r["id"]: r for r in rows}


def arithmetic_ap(events, scores):
    sequence = sorted(zip(scores, events, strict=True), key=lambda xy: -xy[0])
    seen = successes = 0
    numerator = 0.0
    for _, block in groupby(sequence, key=lambda xy: xy[0]):
        labels = [y for _, y in block]
        seen += len(labels)
        new = sum(labels)
        successes += new
        numerator += new * (successes / seen)
    return numerator / successes


def gate_one(raw):
    arms = ("REF", "P2", "R2")
    n = len(raw)
    wins, costs, losses, rescues = [], [], [], []
    for row in raw.values():
        b = row["branches"]
        for arm in arms:
            wins.append(int(b[arm]["won"]))
            costs.append(b[arm]["calls"]["expert"])
            losses.append(int(b["REF"]["won"] and not b[arm]["won"] and row["original_eligibility"] == "actionable_handback"))
            rescues.append(int(arm == "R2" and b["REF"]["won"] and not b["P2"]["won"] and b["R2"]["won"]))
    m = len(wins)
    one_per_game = kron(eye(n), np.ones((1, 3)), format="csr")
    matrix = vstack((one_per_game, csr_matrix([wins, costs, losses, rescues])), format="csr")
    constraint = LinearConstraint(matrix, [1]*n+[470,0,0,1], [1]*n+[n,4546,3,n])
    def solve(objective):
        fit = milp(np.asarray(objective), integrality=np.ones(m), bounds=Bounds(np.zeros(m),np.ones(m)),
                   constraints=[constraint], options={"mip_rel_gap": 0})
        assert fit.success
        x = np.rint(fit.x).astype(int)
        assert np.array_equal(one_per_game @ x, np.ones(n))
        return {"wins":int(x @ wins), "expert":int(x @ costs), "losses":int(x @ losses), "rescues":int(x @ rescues)}
    return {"min_cost_witness": solve(costs), "max_wins_witness": solve(-np.asarray(wins))}


def main():
    raw = lines(OLD / "newledger/portable/NATIVE_TIMING_TASKS.jsonl.gz")
    pre = lines(OLD / "portable/PUBLIC_FEATURES.jsonl.gz")
    features = lines(DIAG / "POST_ONE_PUBLIC.jsonl.gz")
    official = lines(DIAG / "OOF_SCORES.jsonl.gz")
    bands = json.loads((OLD / "DEVELOPMENT_BANDS.json").read_text())["room_bands"]
    columns = json.loads((OLD / "portable/HEADS.json").read_text())["feature_columns"]
    assert len(raw) == 736 and features.keys() == raw.keys() == pre.keys()
    assert len(columns) == 41
    status = Counter()
    matched = []
    for i, row in raw.items():
        p, r = (row["branches"][a] for a in ("P2", "R2"))
        f = features[i]
        assert f["at_release"] == pre[i]["checkpoint2"]
        if f["at_release"] is None:
            assert p["release_probe"] is None or p["release_probe"]["status"] != "valid"
            assert f["after_one"] is None
        else:
            t = p["entry"] + 2
            assert row["original_eligibility"] == "actionable_handback"
            assert p["release_probe"]["step"] == t == r["release_probe"]["step"] == f["at_release"][columns.index("step")]
            assert p["actions"][:t+1] == r["actions"][:t+1]
            assert p["actions"][t] == r["actions"][t] == p["release_probe"]["proposal"]
            assert r["reentry"] is None or r["reentry"] >= t+1
            paired = [[c for c in arm["call_receipts"] if c[:2] == [t+1,"base"]] for arm in (p,r)]
            assert paired[0] == paired[1]
            if f["after_one"] is None:
                assert len(p["actions"]) == t+1 and not paired[0] and p["native_done"] == r["native_done"]
            else:
                assert len(paired[0]) == 1 and f["after_one"][columns.index("step")] == t+1
                matched.append(i)
        status[f["status"]] += 1
    assert set(official) == set(matched)
    band = np.array([bands[raw[i]["room"]] for i in matched])
    rooms = np.array([raw[i]["room"] for i in matched])
    b = [raw[i]["branches"] for i in matched]
    labels = {"ref_loss_R2": [int(x["REF"]["won"] and not x["R2"]["won"]) for x in b],
              "paired_R2_rescue": [int(x["R2"]["won"] and not x["P2"]["won"]) for x in b]}
    results = {}
    for label, truth in labels.items():
        y = np.asarray(truth)
        scores = {}
        for view in ("at_release", "after_one"):
            x = np.array([features[i][view] for i in matched],dtype=float)
            pred = np.full(len(y),np.nan)
            for held in range(3):
                assess = band == held
                train = ~assess
                assert not set(rooms[train]) & set(rooms[assess])
                ztrain, ztest = x[train], x[assess]
                for transform in (SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
                                  VarianceThreshold(), StandardScaler()):
                    ztrain = transform.fit_transform(ztrain)
                    ztest = transform.transform(ztest)
                model = LogisticRegression(C=.1, max_iter=1000).fit(ztrain,y[train])
                pred[assess] = model.predict_proba(ztest)[:,1]
            saved = np.array([official[i]["predictions"][label][view] for i in matched])
            assert np.max(np.abs(pred-saved)) < .0001
            scores[view] = {"pooled": arithmetic_ap(y,saved),
                            "per_band": [arithmetic_ap(y[band==k],saved[band==k]) for k in range(3)],
                            "max_refit_probability_error":float(np.max(np.abs(pred-saved)))}
        after, before = scores["after_one"], scores["at_release"]
        scores["passed"] = bool(after["pooled"] > before["pooled"] and
                                sum(a>b for a,b in zip(after["per_band"],before["per_band"],strict=True)) >= 2)
        results[label] = scores
    oracle = gate_one(raw)
    assert oracle["min_cost_witness"]["expert"] == 1850 and oracle["max_wins_witness"]["wins"] == 513
    output = {"chronology_counts":status, "original_eligible":sum(x["original_eligibility"]=="actionable_handback" for x in raw.values()),
              "original_eligible_ref_wins":sum(x["original_eligibility"]=="actionable_handback" and x["branches"]["REF"]["won"] for x in raw.values()),
              "oracle":oracle,"matched_predictions":results,"approved":any(v["passed"] for v in results.values())}
    (NEW / "PHASE1_AUDIT.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(output))


if __name__ == "__main__":
    main()
