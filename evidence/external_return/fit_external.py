"""Fit on archived training rows, calibrate on isolated formal outcomes, freeze decisions."""
import argparse
from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
import sklearn

from external_data import FAIR, OUT, digest, input_tasks, measure, no_query, read_gz, reference, thrifty_key, write_gz
from paid_return import ALL_KEY, ENTRY_LEVELS, RETURN_LEVELS, ZERO_KEY, FailureRisk, lazy_run, run
from sltd_posterior import COSTS, TAUS, POSTERIOR_SEED, SAMPLES, PosteriorMDP

THRIFTY_CANDIDATES = tuple((r, e) for r in RETURN_LEVELS for e in ENTRY_LEVELS)
SLTD_CANDIDATES = tuple((t, c) for t in TAUS for c in COSTS)


def ratings(decisions, hits, settings, keys):
    return [dict(parameters=dict(zip(keys, params)), **measure(decisions[params], hits))
            for params in settings]


def select(ratings):
    eligible = [r for r in ratings if r["misses"] <= 1]
    if eligible:
        best = min(eligible, key=lambda r: (r["later_calls"], -r["wins"]))
        return best["parameters"], False
    best = min(ratings, key=lambda r: (r["misses"], r["later_calls"], -r["wins"]))
    return best["parameters"], True


def tune(train):
    risk = [t for t in train if "risk" in t.row["entries"]]
    blocks = sorted({t.block for t in train}, key=lambda b: digest("fair-rank-oof-20261116", b))
    assert len(blocks) == len(risk) == 334
    folds = {b: i % 5 for i, b in enumerate(blocks)}
    thrifty = {k: {} for k in THRIFTY_CANDIDATES}
    sltd = {k: {} for k in SLTD_CANDIDATES}
    support = []
    for fold in range(5):
        fit = [t for t in train if folds[t.block] != fold]
        held = [t for t in risk if folds[t.block] == fold]
        assert {t.row["group"] for t in fit}.isdisjoint(t.row["group"] for t in held)
        failure, mdp = FailureRisk(fit), PosteriorMDP(fit)
        scores = failure.predict(held)
        for r, e in THRIFTY_CANDIDATES:
            thrifty[r, e].update(run(held, scores, failure.cut(4, r), failure.cut(5, e)))
        for tau, cost in SLTD_CANDIDATES:
            sltd[tau, cost].update(mdp.run(held, tau, cost))
        support.append(dict(fold=fold, training_tasks=len(fit), held_blocks=len(held),
                            quantiles=failure.quantiles, sltd=mdp.support()))
    hits = {t.block: t.training_hits for t in risk}
    thrifty = ratings(thrifty, hits, THRIFTY_CANDIDATES, ("return_quantile", "entry_quantile"))
    sltd = ratings(sltd, hits, SLTD_CANDIDATES, ("tau", "c"))
    no_reentry = [r for r in thrifty if r["parameters"]["entry_quantile"] == "+inf"]
    return {
        "fold_support": support,
        "thrifty": {"candidates": thrifty, "selection": select(thrifty)},
        "thrifty_no_reentry": {"selection": select(no_reentry)},
        "lazy": {"oof": measure(lazy_run(risk), hits)},
        "sltd": {"candidates": sltd, "selection": select(sltd)},
    }


def finite_calibration(family, hits, rank):
    assert all(d.keys() == hits.keys() for d in family)
    first = {}
    after_loss_recover = 0
    for block, outcomes in hits.items():
        losses = [i for i, member in enumerate(family) if outcomes[3] > outcomes[member[block].arm]]
        if losses:
            first[block] = losses[0]
            after_loss_recover += int(any(i not in losses for i in range(losses[0], len(family))))
    assert 0 not in first.values()
    ordered = sorted(first.values())
    limit = ordered[rank - 1] if 0 < rank <= len(ordered) else None
    index = 0 if rank == 0 else (len(family) - 1 if limit is None else limit - 1)
    if rank:
        assert sum(i <= index for i in ordered) <= rank - 1
    return dict(rank=rank, index=index, stopping_index=limit, first_loss_index=first,
                formal_recovery_after_first_loss=after_loss_recover,
                formal_family=[measure(member, hits) for member in family])


def continuous_calibration(tasks, hits, scores, entry, rank):
    initial = run(tasks.values(), scores, ZERO_KEY, entry, keyed=True)
    assert initial == {b: reference(t) for b, t in tasks.items()}
    relaxed = run(tasks.values(), scores, ALL_KEY, entry, keyed=True)
    first = {b: thrifty_key(tasks[b], scores[b][0]) for b in tasks
             if hits[b][3] > hits[b][relaxed[b].arm]}
    assert all(tasks[b].action_agrees and relaxed[b].return5 for b in first)
    ordered = sorted(first.values())
    cutoff = ZERO_KEY if rank == 0 else (ordered[rank - 1] if len(ordered) >= rank else ALL_KEY)
    selected = run(tasks.values(), scores, cutoff, entry, keyed=True)
    if rank:
        assert sum(k < cutoff for k in ordered) <= rank - 1
    audit = dict(rank=rank, cutoff=key_record(cutoff),
                 first_loss_keys={b: key_record(k) for b, k in first.items()},
                 formal_selected=measure(selected, hits), formal_maximum=measure(relaxed, hits))
    return cutoff, audit


def key_record(key):
    score, tie = key
    return [score if math.isfinite(score) else ("+inf" if score > 0 else "-inf"), tie.hex()]


def numeric(value):
    return value if math.isfinite(value) else ("+inf" if value > 0 else "-inf")


def fit(train, formal, target, bill, formal_hits, ranking):
    oof = tune(train)
    failure, mdp = FailureRisk(train), PosteriorMDP(train)
    tasks = formal | target
    scores = {b: r["failure"] for b, r in ranking.items()}
    reproduced = failure.predict(tasks.values())
    assert reproduced.keys() == scores.keys() == tasks.keys()
    max_diff = max(abs(a - b) for block in scores for a, b in zip(scores[block], reproduced[block])
                   if a is not None)
    assert max_diff < 1e-12

    refs = {b: reference(t) for b, t in tasks.items()}
    lazy = lazy_run(tasks.values())
    params = {name: oof[name]["selection"][0] for name in ("thrifty", "thrifty_no_reentry", "sltd")}
    cuts = {name: (failure.cut(4, params[name]["return_quantile"]),
                   failure.cut(5, params[name]["entry_quantile"]))
            for name in ("thrifty", "thrifty_no_reentry")}
    tau, cost = params["sltd"]["tau"], params["sltd"]["c"]
    sltd_family = [refs] + [mdp.run(tasks.values(), tau, c) for c in COSTS]
    member_names = ["reference"] + ["sltd_cost_" + str(c) for c in COSTS]
    decisions = {"reference": refs, "no_query": {b: no_query(t) for b, t in tasks.items()},
                 "lazy_native": lazy, "sltd_native": sltd_family[1 + COSTS.index(cost)]}
    decisions.update(zip(member_names, sltd_family))
    for name, (ret, entry) in cuts.items():
        decisions[name + "_native"] = run(tasks.values(), scores, ret, entry)
    decisions["thrifty_maximum"] = run(tasks.values(), scores, ALL_KEY, cuts["thrifty"][1], keyed=True)

    n_success = sum(y[3] for y in formal_hits.values())
    marginal_rank = (len(formal) + 1) // 200
    conditional_rank = (n_success + 1) // 200
    assert (marginal_rank, conditional_rank) == (2, 0)
    sltd_formal = [{b: member[b] for b in formal} for member in sltd_family]
    lazy_formal = [{b: member[b] for b in formal} for member in (refs, lazy)]
    calibration = {}
    for name, rank in (("marginal", marginal_rank), ("conditional", conditional_rank)):
        cutoff, thrifty_audit = continuous_calibration(formal, formal_hits, scores, cuts["thrifty"][1], rank)
        lazy_audit = finite_calibration(lazy_formal, formal_hits, rank)
        sltd_audit = finite_calibration(sltd_formal, formal_hits, rank)
        decisions[f"thrifty_{name}"] = run(tasks.values(), scores, cutoff, cuts["thrifty"][1], keyed=True)
        decisions[f"lazy_{name}"] = (refs, lazy)[lazy_audit["index"]]
        decisions[f"sltd_{name}"] = sltd_family[sltd_audit["index"]]
        calibration[name] = {"thrifty": thrifty_audit, "lazy": lazy_audit, "sltd": sltd_audit}
    for name in ("thrifty", "lazy", "sltd"):
        assert decisions[name + "_conditional"] == refs
    return dict(
        training_bill=bill, oof=oof, sltd_support=mdp.support(), selected=params,
        frozen_failure_max_refit_difference=max_diff,
        full_training_risk_quantiles=failure.quantiles,
        full_training_cutoffs={name: dict(return_cut=numeric(r), entry_cut=numeric(e))
                               for name, (r, e) in cuts.items()},
        formal_reference_wins=n_success, calibration=calibration,
        formal_blocks=sorted(formal), target_blocks=sorted(target), sltd_member_names=member_names,
        decisions={name: {b: asdict(d) for b, d in group.items()} for name, group in decisions.items()},
    )


def main(output):
    sources = (FAIR / "features.json.gz", FAIR / "rankings.json.gz",
               OUT / "native_agreement.json.gz", OUT / "external_formal_hits.json.gz")
    ranking = read_gz(sources[1])
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    assert ranking["input_sha256"] == hashes[sources[0].name]
    formal_hits = read_gz(sources[3])
    out = dict(schema=1, versions=dict(python=sys.version.split()[0], sklearn=sklearn.__version__,
                                      numpy=np.__version__),
               source_sha256=hashes, posterior=dict(k=SAMPLES, seed=POSTERIOR_SEED,
                                                   transition_prior_mass=1.0, reward_prior=[0.5, 0.5]),
               fits={})
    for seed, train, formal, target, bill in input_tasks():
        assert formal_hits[seed].keys() == formal.keys()
        out["fits"][seed] = fit(train, formal, target, bill, formal_hits[seed],
                               ranking["fits"][seed]["scores"])
        print(seed, out["fits"][seed]["selected"], flush=True)
    write_gz(output, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    main(cli.parse_args().output)
