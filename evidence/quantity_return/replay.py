"""Offline reconstruction of handback decisions from a numerical trial ledger."""
import argparse
import json
from pathlib import Path

import numpy as np


SPLITS = ("cal", "test_a", "test_b", "reserve")
FAMILIES = ("look_at_obj_in_light", "pick_and_place_simple", "pick_clean_then_place_in_recep",
            "pick_cool_then_place_in_recep", "pick_heat_then_place_in_recep", "pick_two_obj_and_place")
ARMS = ("demand", "fixed", "literal20", "literal", "idle20", "k1", "k20", "clock", "early",
        "confirmed", "quantity", "quantity_only", "no_progress_check", "no_grammar",
        "demand_early", "broad")
ORDERS = {"original": ARMS, "public": ("clock", "k20")}
FIELDS = ("actions", "qwen_calls", "qwen_numeric_forwards", "qwen_input_known",
          "qwen_numeric_input_known", "qwen_output", "expert_calls", "first_calls", "review_calls",
          "flash_input", "flash_output", "cached_nano", "controller_cpu_ns", "input_limit")
PHYSICAL = ("qwen_calls", "qwen_forwards", "qwen_numeric_forwards", "qwen_input_known",
            "qwen_numeric_input_known", "qwen_output", "input_limit", "expert_calls",
            "first_calls", "review_calls", "flash_input", "flash_output", "cached_min_nano",
            "cached_max_nano", "ref_actions", "branch_actions", "prefix_actions", "branches",
            "recovery_prefix_actions", "expert_failed_dispatches", "translation_failed_dispatches",
            "expert_unresolved_upper_nano", "translation_unresolved_upper_nano")
FOCAL = "original/own/demand"
SEED, DRAWS = 20261214, 5000


def offers(tier, taken, cues):
    """Use only the initial prefix for early offers, then the command-20 flags."""
    if tier < 0:
        return [0] * len(ARMS)
    multi, held, plural, live20, take20 = map(bool, cues)
    clear = tier < 2
    urgent = multi and not taken
    grounded = tier == 2 and held
    demand = clear or grounded or urgent
    early = dict(demand=demand, fixed=clear, literal20=tier < 3, literal=tier < 3,
                 idle20=False, k1=True, k20=False, clock=clear, early=clear,
                 confirmed=clear or grounded, quantity=clear or urgent, quantity_only=urgent,
                 no_progress_check=clear or grounded or multi, no_grammar=grounded or urgent,
                 demand_early=demand, broad=demand or (tier == 2 and plural and not taken))

    def stop(arm):
        if early[arm]:
            return 1
        if arm in ("early", "literal", "demand_early"):
            return 0
        return 2 if live20 and (not take20 or arm in ("clock", "k20")) else 0

    return [stop(a) for a in ARMS]


def read():
    with np.load(Path(__file__).with_name("ledger.npz"), allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    cuts = data.pop("frozen")
    physical = data.pop("physical")
    rows = data["part"]
    rebuilt = np.array([offers(t, prior, c) for t, prior, c in
                        zip(data["tier"], data["taken"], data["cues"])])
    assert np.array_equal(rebuilt, data["stop"]), "Offer times disagree with original paths"
    data["stop"] = rebuilt
    assert np.bincount(rows).tolist() == [577, 589, 575, 200, 103]
    assert np.array_equal(data["tier"] >= 0, data["won"][:, 1] >= 0)
    assert np.isin(data["won"], [-1, 0, 1]).all() and (data["won"][:, 0] >= 0).all()
    assert np.isin(data["stop"], [0, 1, 2]).all()
    assert (np.take_along_axis(data["won"], data["stop"], axis=1) >= 0).all()
    assert ((data["usage"][:, :, 0] >= 0) & (data["usage"][:, :, 0] <= 40)).all()
    return ({tag: {k: v[np.minimum(rows, 3) == i] for k, v in data.items()}
             for i, tag in enumerate(SPLITS)}, cuts, physical)


def key(data, i, order):
    repeat, score = data["score"][i]
    original = (int(repeat), float(score))
    return (int(data["tier"][i]), *original) if order == "public" else original


def calibrate(data, frozen):
    active = np.flatnonzero(data["tier"] >= 0)
    rank = (len(active) + 1) // 200
    assert rank == 2 and len(active) == 511
    result, check = {}, []
    for order, arms in ORDERS.items():
        result[order] = {}
        for arm in arms:
            stop = data["stop"][:, ARMS.index(arm)]
            # Unoffered tasks follow REF. Nonlosses occupy the positive-infinity tail.
            losses = sorted(key(data, i, order) for i in active
                            if data["won"][i, 0] and not data["won"][i, stop[i]])
            cutoff = losses[rank-1] if len(losses) >= rank else None
            result[order][arm] = dict(n=len(active), rank=rank, finite_losses=len(losses),
                                      threshold=list(cutoff) if cutoff is not None else "NO_LOSS")
            check.append([len(losses), *([-1.] * (3-len(cutoff or ()))), *(cutoff or ())])
    assert np.array_equal(check, frozen), "Calibration does not match the frozen limits"
    return result


def schedules(data, limits):
    n = len(data["tier"])
    yield "reference", np.zeros(n, int), np.zeros(n, int)
    for order, arms in ORDERS.items():
        scores = [key(data, i, order) for i in range(n)]
        for arm in arms:
            j = ARMS.index(arm)
            for mode in (("own", "common", "all") if order == "original" else ("own",)):
                limit = limits[order]["k1" if mode == "common" else arm]["threshold"]
                stop = data["stop"][:, j].copy()
                if mode != "all" and limit != "NO_LOSS":
                    stop[[k >= tuple(limit) for k in scores]] = 0
                yield f"{order}/{mode}/{arm}", stop, data["routing"][:, j]


def flash(cost):
    cost["flash_calls"] = cost["expert_calls"] + cost["first_calls"] + cost["review_calls"]
    cost["peak_nano"] = 300 * cost["flash_input"] + 1200 * cost["flash_output"]
    return cost


def tally(data, stop, timing, mask):
    ix = np.flatnonzero(mask)
    chosen = stop[ix]
    win = data["won"][ix, chosen]
    ref = data["won"][ix, 0]
    active = data["tier"][ix] >= 0
    cost = dict(zip(FIELDS, map(int, data["usage"][ix, chosen].sum(axis=0))))
    cost["qwen_forwards"] = cost["qwen_calls"] + cost["qwen_numeric_forwards"]
    cost["routing_ns"] = int(timing[ix].sum())
    cost["cached_max_nano"] = cost["cached_min_nano"] = cost.pop("cached_nano")
    den, cond = int(active.sum()), int(ref[active].sum())
    miss = int((win < ref).sum())
    return dict(n=len(ix), wins=int(win.sum()), gain=int((win > ref).sum()), miss=miss,
                marginal_n=den, conditional_n=cond, marginal_rate=miss/den if den else None,
                conditional_rate=miss/cond if cond else None, meets_target=200*miss <= den if den else None,
                released=int((chosen != 0).sum()), early=int((chosen == 1).sum()),
                late=int((chosen == 2).sum()), **flash(cost))


def contrasts(data, scores):
    _, group = np.unique(data["room"], return_inverse=True)
    size = np.bincount(group)
    n = len(size)
    weights = np.random.default_rng(SEED).multinomial(n, [1/n]*n, size=DRAWS)
    den = weights @ size
    pairs = {}
    for name, other in scores.items():
        d = scores[FOCAL] - other
        net = np.bincount(group, weights=d).astype(np.int64)
        interval = np.quantile((weights @ net)/den, [.025, .975])
        deleted = (d.sum()-net)/(len(d)-size)
        pairs[name] = dict(gain=int((d > 0).sum()), loss=int((d < 0).sum()), net=int(d.sum()),
                           rooms=n, rooms_better=int((net > 0).sum()), rooms_worse=int((net < 0).sum()),
                           percentile95=interval.tolist(), delete_range=[float(deleted.min()), float(deleted.max())])
    return pairs


def ranges(x):
    lo, mid, hi = np.quantile(x, [.025, .5, .975])
    return dict(mean=float(x.mean()), median=float(mid), q025=float(lo), q975=float(hi))


def coverage(panels, scores):
    """Shuffle extra early offers within prior-take strata, recalibrating each draw."""
    unique = sorted({tuple(v) for p in panels.values() for v in p["score"][p["tier"] >= 0]})
    ranks = {k: i for i, k in enumerate(unique)}
    inf = len(unique)
    result = dict(seed=SEED, draws=DRAWS, splits={})
    limits = None
    streams = np.random.SeedSequence(SEED).spawn(len(SPLITS))
    for tag, stream in zip(SPLITS, streams):
        p = panels[tag]
        active = p["tier"] >= 0
        stops = p["stop"][active]
        taken = p["taken"][active]
        rank = np.array([ranks[tuple(v)] for v in p["score"][active]])
        fixed, demand, late = (stops[:, ARMS.index(a)] for a in ("fixed", "demand", "idle20"))
        assert ((fixed != 1) | (demand == 1)).all()
        assert np.array_equal(demand, np.where(demand == 1, 1, late))
        early = np.tile(fixed == 1, (DRAWS, 1))
        rng = np.random.default_rng(stream)
        part = result["splits"][tag] = {"strata": {}}
        for prior in (False, True):
            pool = np.flatnonzero((fixed != 1) & (taken == prior))
            k = int((demand[pool] == 1).sum())
            part["strata"]["take" if prior else "no_take"] = dict(pool=len(pool), extra=k)
            if k:
                order = np.argpartition(rng.random((DRAWS, len(pool))), k-1, axis=1)
                early[np.arange(DRAWS)[:, None], pool[order[:, :k]]] = True
        offer = np.where(early, 1, late)
        col = np.arange(len(rank))
        won = p["won"][active]
        ref = won[:, 0]
        actions = p["usage"][active, :, 0]
        if tag == "cal":
            missed = won[col, offer] < ref
            losses = np.where(missed, rank, inf)
            j = (len(rank)+1)//200 - 1
            limits = np.partition(losses, j, axis=1)[:, j]
            result["random_infinite_cutoffs"] = int((limits == inf).sum())
        for mode in ("all", "own"):
            chosen = offer if mode == "all" else np.where(rank < limits[:, None], offer, 0)
            y = won[col, chosen]
            d = scores[tag][f"original/{mode}/demand"][active]
            f = scores[tag][f"original/{mode}/fixed"][active]
            gain, miss = (y > ref).sum(axis=1), (y < ref).sum(axis=1)
            wins = int(p["won"][:, 0].sum()) + gain - miss
            steps = int(p["usage"][:, 0, 0].sum()) + (actions[col, chosen] - actions[:, 0]).sum(axis=1)
            met, high = 200*miss <= len(rank), y.sum(axis=1) >= d.sum()
            part[mode] = dict(meets_marginal=int(met.sum()), wins_at_least_demand=int(high.sum()),
                              jointly=int((met & high).sum()),
                              random=dict(wins=ranges(wins), miss=ranges(miss), gain=ranges(gain),
                                          actions=ranges(steps), released=ranges((chosen != 0).sum(axis=1))))
            for name, diff in (("demand_vs_random", d-y), ("random_vs_fixed", y-f)):
                part[mode][name] = dict(gain=ranges((diff > 0).sum(axis=1)),
                                        loss=ranges((diff < 0).sum(axis=1)), net=ranges(diff.sum(axis=1)))
    return result


def lifecycle(reports, data):
    """One calibration pass per policy followed by one reserve deployment."""
    cal = reports["cal"]["policies"]
    ref = cal["reference"]
    totals = {}
    for arm in ARMS:
        proposals = cal["original/all/"+arm]
        run = reports["reserve"]["policies"]["original/own/"+arm]
        annotation = ref["flash_calls"] + proposals["first_calls"] + proposals["review_calls"]
        stop = data["stop"][:, ARMS.index(arm)]
        rows = np.flatnonzero(stop)
        prefix = np.where(stop[rows] == 1, data["first"][rows], 20)
        suffix = data["usage"][rows, stop[rows], 0] - prefix
        assert (prefix > 0).all() and (suffix >= 0).all()
        steps = ref["actions"] + int(suffix.sum())
        stage = [FIELDS.index(k) for k in ("first_calls","review_calls")]
        charged = data["usage"][rows,stop[rows]][:,stage]
        assert np.array_equal(charged.sum(axis=0), [proposals["first_calls"], proposals["review_calls"]])
        extra = (data["language"][rows]*charged[:,:,None]).sum(axis=(0,1))
        counts = {k:ref[k]+run[k]+int(x) for k,x in zip(("flash_input","flash_output","cached_max_nano"),extra)}
        counts["peak_nano"] = 300*counts["flash_input"] + 1200*counts["flash_output"]
        for k in ("controller_cpu_ns","routing_ns"):
            counts[k] = proposals[k]+run[k]
        totals[arm] = dict(calibration_flash=annotation, calibration_qwen=ref["qwen_calls"],
                           deployment_flash=run["flash_calls"], deployment_qwen=run["qwen_calls"],
                           calibration_actions=steps, deployment_actions=run["actions"],
                           actions=steps+run["actions"],
                           flash_calls=annotation+run["flash_calls"],
                           qwen_calls=ref["qwen_calls"]+run["qwen_calls"],**counts)
    return totals


def changed_offers(data, limits):
    """Separate new releases from moves of an existing release to an earlier step."""
    stops = {name: stop for name, stop, _ in schedules(data, limits)}
    old, new = stops["original/own/fixed"], stops[FOCAL]
    assert (new[old != new] == 1).all()
    result = {}
    for code, label in ((0, "new_release"), (2, "moved_earlier")):
        idx = np.flatnonzero((old == code) & (new == 1))
        d = data["won"][idx, 1] - data["won"][idx, code]
        two = idx[(d > 0) & (data["family"][idx] == FAMILIES.index("pick_two_obj_and_place"))]
        later = data["won"][two, 2]
        result[label] = dict(n=len(idx), gain=int((d > 0).sum()), loss=int((d < 0).sum()),
                             two_object_gain=len(two), observed_at_20=int((later >= 0).sum()),
                             also_won_at_20=int((later == 1).sum()))
    return result


def main():
    if not __debug__:
        raise RuntimeError("Run without Python optimization flags")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    panels, frozen, physical = read()
    limits = calibrate(panels["cal"], frozen)
    reports, scores = {}, {}
    for i, (tag, data) in enumerate(panels.items()):
        n = len(data["tier"])
        scores[tag] = {}
        groups = {f"family/{name}": data["family"] == j for j, name in enumerate(FAMILIES)}
        if tag == "reserve":
            groups.update({"split/valid_train": data["part"] == 3, "split/valid_seen": data["part"] == 4})
        subgroup, policies = {k: {} for k in groups}, {}
        for name, stop, timing in schedules(data, limits):
            scores[tag][name] = data["won"][np.arange(n), stop]
            policies[name] = tally(data, stop, timing, np.ones(n, bool))
            for label, mask in groups.items():
                subgroup[label][name] = tally(data, stop, timing, mask)
        reports[tag] = dict(policies=policies, groups=subgroup, paired=contrasts(data, scores[tag]),
                            recorded_physical=flash(dict(zip(PHYSICAL, map(int, physical[i])))))
    output = dict(cutoffs=limits, splits=reports, coverage=coverage(panels, scores),
                  changed_offers=changed_offers(panels["reserve"], limits),
                  calibration_plus_reserve=lifecycle(reports, panels["cal"]))
    text = json.dumps(output, allow_nan=False, separators=(",", ":"))
    if args.output:
        args.output.write_text(text+"\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
