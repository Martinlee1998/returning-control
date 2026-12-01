"""Fit rankings and choose each policy's candidate using training blocks only."""
import argparse
import bisect
import hashlib
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

from project import SEEDS, digest, partition, read_gz, write_gz

CANDIDATES = ("raw", "failure", "rescue")
POLICIES = ("permanent", "reentry")


def unique_nodes(rows):
    examples = []
    for item in rows:
        hits = item["training_hits"]
        for i, (left, right) in enumerate(((0, 3), (0, 2), (1, 3))):
            x = item["xs"][i]
            if x is None or (i == 2 and item["tracks"][0] == item["tracks"][1]):
                continue
            examples.append((x, 1 - hits[left], int(hits[right] > hits[left])))
    return examples


def predict(training, test):
    examples = unique_nodes(training)
    x, failures, rescues = map(np.asarray, zip(*examples))
    models = {}
    for name, y in (("failure", failures), ("rescue", rescues)):
        # This is the original fit_binary_classifier, including its fallback.
        if np.unique(y).size < 2:
            models[name] = float(y[0])
        else:
            models[name] = RandomForestClassifier(n_estimators=200, max_depth=6,
                min_samples_leaf=2, random_state=0, n_jobs=1).fit(x, y)
    xx = np.asarray([v for r in test for v in r["xs"] if v is not None])
    answers = {name: iter(model.predict_proba(xx)[:, 1].tolist() if isinstance(model, RandomForestClassifier)
                                  else [model] * len(xx)) for name, model in models.items()}
    values = {}
    for r in test:
        scores = {"raw": [None if v is None else v[4] for v in r["xs"]]}
        for name in models:
            scores[name] = [None if v is None else next(answers[name]) for v in r["xs"]]
        assert r["block"] not in values
        values[r["block"]] = scores
    assert all(next(v, None) is None for v in answers.values())
    return values, dict(nodes=len(x), failure_positive=int(failures.sum()), rescue_positive=int(rescues.sum()))


def curve_row(r, scores, hits):
    return [r["domain"], r["rid"], r["block"], scores, r["tracks"], hits]


def rank(train, test):
    from verify_factorial import nodes_and_curve
    training_blocks = {r["block"] for r in train}
    assert len(training_blocks) == 334 and not training_blocks.intersection(r["block"] for r in test)
    order = sorted(training_blocks, key=lambda b: digest("fair-rank-oof-20261116", b))
    folds = {b: i % 5 for i, b in enumerate(order)}
    oof = {}
    counts = []
    risk = [r for r in train if "risk" in r["entries"]]
    for fold in range(5):
        fit = [r for r in train if folds[r["block"]] != fold]
        held = [r for r in risk if folds[r["block"]] == fold]
        assert {r["group"] for r in fit}.isdisjoint(r["group"] for r in held)
        scored, support = predict(fit, held)
        assert not oof.keys() & scored.keys()
        oof.update(scored)
        counts.append(support)
    assert set(oof) == training_blocks
    selected, audit = {}, {}
    for policy in POLICIES:
        audit[policy] = {}
        for name in CANDIDATES:
            curves = [nodes_and_curve(curve_row(r, oof[r["block"]][name], r["training_hits"]), policy) for r in risk]
            cutoff = min(x[2] for x in curves)
            observed = np.sum([states[bisect.bisect_left(keys, cutoff)] for keys, states, _, _ in curves], axis=0)
            wins, calls, misses = map(int, observed[:3])
            assert misses == 0
            audit[policy][name] = dict(calls=calls, wins=wins, misses=misses)
        selected[policy] = min(CANDIDATES, key=lambda k: (audit[policy][k]["calls"],
                                                   -audit[policy][k]["wins"], CANDIDATES.index(k)))
    scores, support = predict(train, test)
    return dict(selected=selected, oof=audit, support=support, fold_support=counts, scores=scores)


def learn(features):
    projected = read_gz(features)
    result = dict(sklearn=sklearn.__version__, numpy=np.__version__,
                  input_sha256=hashlib.sha256(features.read_bytes()).hexdigest(), fits={})
    for seed in SEEDS:
        records = projected["fits"][seed]
        blocks = [r["block"] for r in records if "risk" in r["entries"]]
        trainblocks, formal, deploy = partition(blocks)
        training = set(trainblocks)
        train = [r for r in records if r["block"] in training]
        test = [r for r in records if r["block"] not in training]
        assert len(formal) == 400 and len(deploy) == 734 and len(test) == 1134
        assert all("training_hits" in r for r in train)
        assert all("training_hits" not in r and r["entries"] == ["risk"] for r in test)
        assert {r["group"] for r in train}.isdisjoint(r["group"] for r in test)
        result["fits"][seed] = rank(train, test)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scone", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    sys.path.insert(0, str(args.scone.resolve()))
    result = learn(args.features)
    write_gz(args.output, result)
    for seed, info in result["fits"].items():
        print(seed, info["support"], info["selected"], info["oof"])
