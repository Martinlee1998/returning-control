"""Paid exact-agreement return, with optional failure-risk entry and return gates."""
import math

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from external_data import decision, thrifty_key
from fit import unique_nodes

QUANTILES = (0.25, 0.50, 0.75, 0.90, 1.00)
RETURN_LEVELS = ("-inf", *QUANTILES, "+inf")
ENTRY_LEVELS = (*QUANTILES, "+inf")
ZERO_KEY = (-math.inf, b"")
ALL_KEY = (math.inf, b"")


class FailureRisk:
    def __init__(self, training):
        examples = unique_nodes([t.row for t in training])
        xs, ys, _ = map(np.asarray, zip(*examples))
        if np.unique(ys).size < 2:
            self.model = float(ys[0])
        else:
            self.model = RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=2,
                                                random_state=0, n_jobs=1).fit(xs, ys)
        scores = self._predict(xs)
        self.quantiles = {
            stage: dict(zip(QUANTILES, np.quantile(scores[xs[:, i] == 1], QUANTILES).tolist()))
            for stage, i in ((4, 12), (5, 13))
        }

    def cut(self, stage, level):
        if level in ("-inf", "+inf"):
            return float(level)
        return self.quantiles[stage][level]

    def predict(self, tasks):
        # Held folds contain only the risk row of each block.
        rx = np.asarray([x for t in tasks for x in t.xs if x is not None])
        scores = iter(self._predict(rx).tolist())
        return {t.block: [None if x is None else next(scores) for x in t.xs] for t in tasks}

    def _predict(self, xs):
        if isinstance(self.model, float):
            return np.full(len(xs), self.model)
        return self.model.predict_proba(xs)[:, 1]


def replay(task, risks, return_cut, entry_cut, *, lazy=False, keyed=False):
    q4 = task.eligible4
    # Agreement can be observed only after paying for and executing the
    # fourth-step expert action. Only that action's fifth node is reached.
    handback = False
    if q4 and task.action_agrees:
        if lazy:
            handback = True
        else:
            value = thrifty_key(task, risks[0]) if keyed else risks[0]
            handback = value < return_cut
    q5 = False
    if task.xs[2] is not None:
        q5 = not handback or (not lazy and risks[2] >= entry_cut)
    return decision(task, q4, q5, return5=handback, reenter5=handback and q5)


def run(tasks, scores, return_cut, entry_cut, *, keyed=False):
    return {t.block: replay(t, scores[t.block], return_cut, entry_cut, keyed=keyed) for t in tasks}


def lazy_run(tasks):
    return {t.block: replay(t, None, None, None, lazy=True) for t in tasks}
