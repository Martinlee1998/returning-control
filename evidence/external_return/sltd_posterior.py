"""Two-stage posterior MDP for the frozen listener and consultant."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from external_data import DOMAINS, decision

SAMPLES = 200
POSTERIOR_SEED = 2026113002
TAUS = (0.05, 0.25, 0.50, 0.75, 0.95)
COSTS = (0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.10, 0.25)
UNCONSULTABLE = -1


class Partitions:
    def __init__(self, train):
        samples4, samples5 = [], []
        for task in train:
            if task.eligible4:
                samples4.append((task.xs[0], task.training_hits[0]))
            for i in (1, 2):
                # A shared native node supplies one pair of reward observations.
                if task.xs[i] is not None and (i == 1 or not task.action_agrees):
                    samples5.append((task.xs[i], task.training_hits[i - 1]))
        self.trees = {}
        for stage, samples in ((4, samples4), (5, samples5)):
            xs, ys = zip(*samples)
            self.trees[stage] = DecisionTreeClassifier(
                max_depth=6, min_samples_leaf=10, random_state=0
            ).fit(xs, ys)

    @lru_cache(maxsize=10000)
    def leaf(self, stage, features):
        return int(self.trees[stage].apply([features])[0])

    def node(self, task, i):
        features = task.xs[i]
        if features is None:
            return UNCONSULTABLE
        return self.leaf(4 if i == 0 else 5, tuple(features))

    def leaves(self, stage, domain):
        # The tree is fitted across the three domains. Keep all reachable
        # leaves under this domain's one-hot features, including empty cells.
        tree = self.trees[stage].tree_
        domain_idx = DOMAINS.index(domain)

        def visit(node):
            left, right = tree.children_left[node], tree.children_right[node]
            if left == right:
                return [int(node)]
            feature = tree.feature[node]
            if feature < len(DOMAINS):
                child = left if int(feature == domain_idx) <= tree.threshold[node] else right
                return visit(child)
            return visit(left) + visit(right)

        return sorted(visit(0))


@dataclass
class DomainMDP:
    fourth: list
    fifth: list
    transitions: np.ndarray
    success: np.ndarray
    observations: np.ndarray
    transition_draws: np.ndarray
    reward_draws: np.ndarray

    @classmethod
    def fit(cls, partitions, train, domain, rng):
        fourth = partitions.leaves(4, domain)
        fifth = partitions.leaves(5, domain) + [UNCONSULTABLE]
        transitions = np.zeros((len(fourth), 2, len(fifth)), dtype=int)
        success = np.zeros((len(fifth), 2), dtype=int)
        observations = np.zeros_like(success)
        for task in train:
            if task.row["domain"] != domain:
                continue
            nodes = [partitions.node(task, i) for i in range(3)]
            hits = task.training_hits
            if task.eligible4:
                for consult in (0, 1):
                    transitions[fourth.index(nodes[0]), consult, fifth.index(nodes[1 + consult])] += 1
            for i in (1, 2):
                if i == 2 and task.action_agrees:
                    assert hits[0] == hits[1] and hits[2] == hits[3]
                    continue
                last = fifth.index(nodes[i])
                observations[last, 0] += 1
                success[last, 0] += hits[i - 1]
                if nodes[i] != UNCONSULTABLE:
                    observations[last, 1] += 1
                    success[last, 1] += hits[i + 1]
                else:
                    assert hits[i - 1] == hits[i + 1]
        prior = 1.0 / len(fifth)
        transition_draws = np.stack([
            rng.dirichlet(counts + prior, size=SAMPLES)
            for counts in transitions.reshape(-1, len(fifth))
        ], axis=1).reshape(SAMPLES, len(fourth), 2, len(fifth))
        reward_draws = rng.beta(success + 0.5, observations - success + 0.5,
                               size=(SAMPLES, len(fifth), 2))
        np.testing.assert_allclose(transition_draws.sum(axis=-1), 1.0)
        return cls(fourth, fifth, transitions, success, observations, transition_draws, reward_draws)

    def policy(self, tau, cost):
        prob5 = np.mean(self.reward_draws[:, :, 1] - cost > self.reward_draws[:, :, 0], axis=0)
        unsupported5 = (self.observations == 0).any(axis=1)
        query5 = (prob5 > tau) | unsupported5
        # Index -1 is the terminal listener-only bucket. It has no legal deferral.
        query5[-1] = unsupported5[-1] = False
        # Both fourth-step actions face this SAME future policy, with the
        # applicable fifth-step consultation charge inside its value.
        continuation = np.where(query5, self.reward_draws[:, :, 1] - cost,
                                self.reward_draws[:, :, 0])
        values4 = np.einsum("knas,ks->kna", self.transition_draws, continuation)
        prob4 = np.mean(values4[:, :, 1] - cost > values4[:, :, 0], axis=0)
        unsupported4 = (self.transitions.sum(axis=-1) == 0).any(axis=1)
        query4 = (prob4 > tau) | unsupported4
        actions4 = {leaf: (bool(q), bool(u)) for leaf, q, u in zip(self.fourth, query4, unsupported4)}
        actions5 = {leaf: (bool(q), bool(u)) for leaf, q, u in zip(self.fifth, query5, unsupported5)}
        return actions4, actions5

    def support(self):
        return dict(fourth_leaves=self.fourth, fifth_leaves=self.fifth,
                    transition_counts=self.transitions.tolist(), success_counts=self.success.tolist(),
                    fifth_action_observations=self.observations.tolist())


class PosteriorMDP:
    def __init__(self, training):
        self.partitions = Partitions(training)
        rng = np.random.default_rng(POSTERIOR_SEED)
        self.domains = {d: DomainMDP.fit(self.partitions, training, d, rng) for d in DOMAINS}

    def run(self, tasks, tau, cost):
        policies = {d: mdp.policy(tau, cost) for d, mdp in self.domains.items()}
        decisions = {}
        for task in tasks:
            actions4, actions5 = policies[task.row["domain"]]
            q4, unsupported4 = (actions4[self.partitions.node(task, 0)]
                                if task.eligible4 else (False, False))
            reached = 2 if q4 or not task.eligible4 else 1
            q5, unsupported5 = actions5[self.partitions.node(task, reached)]
            decisions[task.block] = decision(task, q4, q5, return5=task.eligible4 and not q4,
                                            reenter5=task.eligible4 and not q4 and q5,
                                            unsupported4=unsupported4, unsupported5=unsupported5)
        return decisions

    def support(self):
        return {domain: model.support() for domain, model in self.domains.items()}
