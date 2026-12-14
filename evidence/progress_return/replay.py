"""Recompute household handback decisions and costs from anonymous numeric observations."""
import argparse
import json
from pathlib import Path

import numpy as np


MODES = ("PANEL", "COMPACT", "ADAPTIVE")
TAGS = ("cal", "test_a", "test_b", "reserve", "extension")
FAMILIES = ("look_at_obj_in_light", "pick_and_place_simple", "pick_clean_then_place_in_recep",
            "pick_cool_then_place_in_recep", "pick_heat_then_place_in_recep", "pick_two_obj_and_place")
SOURCES = ("cal", "test_a", "test_b", "train", "valid_train", "valid_seen", "valid_unseen",
           "test_seen", "test_unseen")
ARMS = ("demand", "fixed", "literal20", "literal", "idle20", "k1", "k20", "clock", "early",
        "confirmed", "quantity", "quantity_only", "no_progress_check", "no_grammar",
        "demand_early", "broad", "ready", "attempt", "take_match", "before_only",
        "without_validation", "progress", "progress_all", "process_only", "no_fallback",
        "any_ready", "evidence_only")
ORDERS = {"original": ARMS, "public": ("clock", "k20")}
COST = ("actions", "qwen_calls", "qwen_numeric_forwards", "qwen_input_known", "qwen_numeric_input_known",
        "qwen_missing_lengths", "qwen_output", "input_limit", "controller_cpu_ns", "expert_calls",
        "first_calls", "review_calls", "compact_calls", "flash_input", "flash_output",
        "cached_min_nano", "cached_max_nano", "routing_ns", "parse_ns")
TOTAL = COST + ("flash_calls", "qwen_forwards", "peak_nano")
COUNTS = ("n", "wins", "miss", "gain", "marginal_n", "conditional_n", "released", "early", "late",
          "declined_previews")
METRICS = ("wins", "miss", "actions", "qwen_calls", "qwen_forwards", "qwen_input_known", "qwen_output",
           "flash_calls", "first_calls", "review_calls", "compact_calls", "expert_calls", "flash_input",
           "flash_output", "peak_nano", "cached_min_nano", "cached_max_nano", "controller_cpu_ns",
           "routing_ns", "parse_ns")
PAIRS = [("ADAPTIVE/progress", "PANEL/broad")]
PAIRS += [(m + "/progress", m + "/broad") for m in MODES]
PAIRS += [("ADAPTIVE/progress", m + "/progress") for m in MODES[:2]]
PAIRS += [("ADAPTIVE/progress", "ADAPTIVE/" + a) for a in (
    "ready", "attempt", "take_match", "process_only", "before_only", "without_validation",
    "any_ready", "progress_all", "fixed", "demand", "literal20", "evidence_only")]

SEED, DRAWS = 20261214, 5000
FIELDS = COUNTS + TOTAL
CHARGES = ("exhaustive", "ordered")
ACT, CPU, ROUTE, PARSE = (COST.index(k) for k in ("actions", "controller_cpu_ns", "routing_ns", "parse_ns"))


def read():
    with np.load(Path(__file__).with_name("ledger.npz"), allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    expected = {k: arrays.pop(k) for k in list(arrays)
                if k in ("checks", "intervals", "frozen") or k.startswith("selected_")}
    part = arrays["part"]
    counts = np.bincount(part)
    assert counts[:4].tolist() == [577, 589, 575, 303]
    assert len(counts) in (4, 5) and (len(counts) == 4 or counts[4] == 583)
    assert np.isin(arrays["won"], [-1, 0, 1]).all()
    assert np.isin(arrays["offer"], [0, 1, 2]).all()
    assert not arrays["preview"][:, :, :16].any()
    assert (arrays["usage"] >= 0).all() and (arrays["usage"][..., ACT] <= 40).all()
    assert (arrays["won"][:, :, 0] >= 0).all()
    active = arrays["tier"] >= 0
    assert np.array_equal(active, arrays["first"] > 0)
    for j in (0, 1):
        assert np.array_equal(active, arrays["won"][:, j, 1] >= 0)
        assert (np.take_along_axis(arrays["won"][:, j], arrays["offer"][:, j], axis=1) >= 0).all()
    assert not arrays["offer"][~active].any() and not arrays["preview"][~active].any()
    return {TAGS[i]: {k: v[part == i] for k, v in arrays.items()} for i in range(len(counts))}, expected


def choose(panel, mode):
    """Use the selected interpreter on each task, including the selector's CPU time."""
    n = len(panel["part"])
    ix = np.arange(n)
    which = panel["short"].astype(int) if mode == "ADAPTIVE" else np.full(n, MODES.index(mode))
    data = {k: panel[k][ix, which] for k in ("offer", "preview", "won", "usage", "fee", "route_ns")}
    if mode == "ADAPTIVE":
        data["route_ns"] += panel["switch_ns"][:, None]
    data["first"] = panel["first"]
    data["active"] = panel["tier"] >= 0
    data["original"] = [(int(rep), float(score)) for rep, score in panel["score"]]
    data["public"] = [(int(tier), *key) for tier, key in zip(panel["tier"], data["original"])]
    return data


def costs(x):
    """Append counts and cold price derived from usage in the base columns."""
    flash = sum(x[..., COST.index(k + "_calls")] for k in ("expert", "first", "review", "compact"))
    forwards = x[..., COST.index("qwen_calls")] + x[..., COST.index("qwen_numeric_forwards")]
    peak = 300*x[..., COST.index("flash_input")] + 1200*x[..., COST.index("flash_output")]
    assert np.all(x[..., COST.index("cached_max_nano")] <= peak)
    return np.concatenate((x, np.stack((flash, forwards, peak), axis=-1)), axis=-1)


def record(labels, values):
    return dict(zip(labels, map(int, values)))


def numbers(d, names):
    return [d.get(k, 0) for k in names]


def calibrate(d, order, a):
    """A missed reference win supplies a finite score. All other slots count at infinity."""
    ix = np.flatnonzero(d["active"])
    rank = (len(ix) + 1) // 200
    assert rank == 2 and len(ix) == 511
    offer = d["offer"][:, a]
    keys = d[order]
    won = d["won"]
    # Python's stable sort retains roster order at equal keys.
    successes = np.array(sorted(ix[won[ix, 0] == 1], key=keys.__getitem__))
    losses = np.flatnonzero(won[successes, offer[successes]] == 0)
    threshold = []
    ordered = successes
    if len(losses) >= rank:
        ordered = successes[:losses[rank-1]+1]
        threshold = list(keys[ordered[-1]])
    cut = dict(n=len(ix), rank=rank, finite_losses=len(losses), threshold=threshold or "NO_LOSS")
    check = [len(ix), rank, len(losses), *([-1.]*(3-len(threshold))), *threshold]

    # Both accounts pay for every reference once. Only suffixes are additional.
    reference = d["usage"][:, 0].sum(axis=0)
    bills = {}
    for mode, visited in zip(CHARGES, (ix, ordered)):
        proposed = visited[offer[visited] > 0]
        interpreted = visited[d["preview"][visited, a] | (offer[visited] > 0)]
        total = reference + d["fee"][interpreted].sum(axis=0)
        total[ROUTE] += d["route_ns"][visited, a].sum()
        stop = offer[proposed]
        prefix = np.where(stop == 1, d["first"][proposed], 20)
        suffix = d["usage"][proposed, stop]
        assert (suffix[:, ACT] >= prefix).all()
        total[ACT] += (suffix[:, ACT] - prefix).sum()
        total[CPU] += suffix[:, CPU].sum()
        bills[mode] = dict(record(TOTAL, costs(total)), ref_n=len(won), route_count=len(visited),
                           suffixes=len(proposed), prefix_replay=int(prefix.sum()))
    return cut, bills, check


def deploy(d, order=None, a=None, limit=None):
    """A declined or invalid preview still incurs the interpreter charge."""
    n = len(d["first"])
    ix = np.arange(n)
    stop = np.zeros(n, dtype=int)
    declined = np.zeros(n, dtype=bool)
    if a is not None:
        stop[:] = d["offer"][:, a]
        if limit != "NO_LOSS":
            threshold = tuple(limit)
            stop[[k >= threshold for k in d[order]]] = 0
        declined = d["preview"][:, a] & (stop == 0)
    usage = d["usage"][ix, stop]
    if a is not None:
        # A selected branch includes the language bill, but parser CPU is separate.
        usage[declined] += d["fee"][declined]
        usage[stop > 0, PARSE] += d["fee"][stop > 0, PARSE]
        usage[:, ROUTE] += d["route_ns"][:, a]
    wins = d["won"][ix, stop]
    ref = d["won"][:, 0]
    assert (wins >= 0).all()
    counts = np.column_stack((np.ones(n, dtype=int), wins, wins < ref, wins > ref,
                              d["active"], d["active"] & (ref == 1), stop > 0, stop == 1,
                              stop == 2, declined))
    return np.concatenate((counts, costs(usage)), axis=1), stop


def summary(totals):
    r = record(FIELDS, totals)
    r["losses"] = r["n"] - r["wins"]
    n, w = r["marginal_n"], r["conditional_n"]
    r["marginal_rate"] = r["miss"]/n if n else None
    r["conditional_rate"] = r["miss"]/w if w else None
    r["observed_within_target"] = 200*r["miss"] <= n if n else None
    return r


def complete(deployment, bills):
    result = {}
    for mode, cal in bills.items():
        full = {k: deployment[k] + cal[k] for k in TOTAL}
        full["with_reset_actions"] = full["actions"] + cal["prefix_replay"]
        for k in ("n", "wins", "losses", "miss", "gain", "declined_previews"):
            full[k] = deployment[k]
        for k in ("suffixes", "prefix_replay", "route_count", "ref_n"):
            full[k] = cal[k]
        result[mode] = dict(calibration=cal, complete=full)
    return result


def strata(panel):
    result = {}
    for key, labels in (("family", FAMILIES), ("source", SOURCES), ("new_parent", ("seen", "new")),
                        ("certified", ("no", "yes"))):
        for i in np.unique(panel[key]):
            if i >= 0:
                result[key + "/" + labels[i]] = panel[key] == i
    active = panel["tier"] >= 0
    result["eligible/yes"] = active
    result["eligible/no"] = ~active
    return result


def verify(d, life, stop, expected, checked):
    values = numbers(d, COUNTS + TOTAL)
    for mode in CHARGES:
        values.extend(numbers(life[mode]["calibration"], TOTAL + ("suffixes", "prefix_replay", "route_count")))
        values.extend(numbers(life[mode]["complete"], TOTAL + ("with_reset_actions",)))
    assert np.array_equal(values, checked), "Disagreement with audited costs or outcomes"
    assert np.array_equal(np.packbits(stop > 0), expected), "Selected trials differ from the audit"


def replay_mode(tag, mode, data, cal, masks, expected, keep):
    j = TAGS.index(tag)-1
    i = MODES.index(mode)*sum(map(len, ORDERS.values()))
    d = choose(data, mode)
    policies, lifecycle, groups, cuts = {}, {}, {}, {}
    rows, stop = deploy(d)
    policies["reference"] = summary(rows.sum(axis=0))
    groups["reference"] = {k: summary(rows[v].sum(axis=0)) for k, v in masks.items()}
    for order, arms in ORDERS.items():
        cuts[order] = {}
        for arm in arms:
            a = ARMS.index(arm)
            cut, fees, check = calibrate(cal, order, a)
            assert np.array_equal(check, expected["frozen"][i]), "Different loss cutoff"
            cuts[order][arm] = cut
            name = order + "/own/" + arm
            rows, stop = deploy(d, order, a, cut["threshold"])
            r = policies[name] = summary(rows.sum(axis=0))
            life = lifecycle[name] = complete(r, fees)
            verify(r, life, stop, expected["selected_" + tag][i], expected["checks"][j, i])
            groups[name] = {k: summary(rows[v].sum(axis=0)) for k, v in masks.items()}
            if order == "original":
                keep[mode + "/" + arm] = (rows, stop, life)
            i += 1
    for a, arm in enumerate(ARMS):
        for label, cutoff in (("all", "NO_LOSS"), ("common", cuts["original"]["k1"]["threshold"])):
            rows, _ = deploy(d, "original", a, cutoff)
            policies["original/" + label + "/" + arm] = summary(rows.sum(axis=0))
    return cuts, dict(policies=policies, lifecycle=lifecycle, groups=groups)


def discordant(y):
    return dict(n=len(y), gain=int((y > 0).sum()), loss=int((y < 0).sum()), net=int(y.sum()))


def room_draws(room):
    _, group = np.unique(room, return_inverse=True)
    sizes = np.bincount(group)
    n = len(sizes)
    draws = np.random.default_rng(SEED).multinomial(n, [1/n]*n, size=DRAWS)
    return group, sizes, draws, draws @ sizes


def compare(pair, paths, masks, bootstrap, expected):
    method, alternative = pair
    a, early, left = paths[method]
    b, late, right = paths[alternative]
    delta = (a-b)[:, [FIELDS.index(k) for k in METRICS]]
    y = delta[:, 0]
    group, sizes, draws, denominator = bootstrap
    rooms, n = len(sizes), len(y)
    net = np.zeros((rooms, len(METRICS)), dtype=float)
    np.add.at(net, group, delta)
    means = (draws @ net)/denominator[:, None]
    interval = np.quantile(means[:, 0], [.025, .975])
    deletion = (y.sum()-net[:, 0])/(n-sizes)
    drops = [float(deletion.min()), float(deletion.max())]
    pos, neg = int((net[:, 0] > 0).sum()), int((net[:, 0] < 0).sum())
    observed = discordant(y)
    check = [observed["net"], observed["gain"], observed["loss"], *interval, *drops, pos, neg]
    moves = {}
    for change, indicator in (("added", (late == 0) & (early > 0)),
                              ("retained_REF", (late > 0) & (early == 0)),
                              ("earlier", (early > 0) & (early < late)),
                              ("later", (late > 0) & (late < early)), ("same_stop", early == late)):
        moves[change] = discordant(y[indicator])
    assert sum(x["n"] for x in moves.values()) == n

    # Resample the deployment rooms only. Each method's calibration stays fixed.
    cost = {}
    for mode in CHARGES:
        fixed = np.array([left[mode]["calibration"].get(k, 0) - right[mode]["calibration"].get(k, 0)
                          for k in METRICS])
        bands = np.quantile(means*n + fixed, [.025, .975], axis=0)
        life = cost[mode] = {}
        for j, k in enumerate(METRICS):
            change = left[mode]["complete"][k] - right[mode]["complete"][k]
            assert change == delta[:, j].sum() + fixed[j]
            life[k] = dict(delta=change, percentile95=bands[:, j].tolist())
            check.extend([change, *bands[:, j]])
        life["with_reset_actions"] = (left[mode]["complete"]["with_reset_actions"]
                                      - right[mode]["complete"]["with_reset_actions"])
    assert np.allclose(check, expected, rtol=1e-12, atol=1e-10), "Room contrasts differ from the audit"
    return dict(method=method, comparator=alternative, **observed, difference=float(y.mean()),
                interval95=interval.tolist(), deletion=drops, room_count=rooms, positive_rooms=pos,
                negative_rooms=neg, moves=moves, groups={k: discordant(y[v]) for k, v in masks.items()},
                costs=cost)


def replay():
    panels, expected = read()
    calibrated = {mode: choose(panels["cal"], mode) for mode in MODES}
    reports, cutoffs = {}, {}
    for tag, data in panels.items():
        if tag == "cal":
            continue
        paths, modes = {}, {}
        masks = strata(data)
        for mode in MODES:
            cutoffs[mode], modes[mode] = replay_mode(tag, mode, data, calibrated[mode], masks, expected, paths)
        draws = room_draws(data["room"])
        bands = expected["intervals"][TAGS.index(tag)-1]
        comparisons = [compare(pair, paths, masks, draws, bands[i]) for i, pair in enumerate(PAIRS)]
        primary = comparisons[0]
        active = modes["ADAPTIVE"]["policies"]["original/own/progress"]
        joint = bool(active["observed_within_target"] and primary["interval95"][0] > 0)
        reports[tag] = dict(development=tag != "extension", short=int(data["short"].sum()),
                            observed_joint=joint, modes=modes, comparisons=comparisons)
    return dict(cutoffs=cutoffs, splits=reports, seed=SEED, room_resamples=DRAWS)


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the complete numerical report as JSON")
    args = parser.parse_args()
    result = replay()
    if "extension" in result["splits"]:
        from allocation import experiment
        result["assignment"] = experiment(read()[0],result["splits"]["extension"],choose,ARMS)
    if args.output:
        args.output.write_text(json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n",
                               encoding="utf-8")
    for tag, panel in result["splits"].items():
        primary = panel["comparisons"][0]
        lower, upper = primary["interval95"]
        m = panel["modes"]
        x = m["ADAPTIVE"]["policies"]["original/own/progress"]
        y = m["PANEL"]["policies"]["original/own/broad"]
        print(f"{tag}  wins {x['wins']} vs {y['wins']} of {x['n']}  "
              f"losses {x['miss']}/{x['marginal_n']}  "
              f"difference {100*primary['difference']:+.2f} pp [{100*lower:.2f}, {100*upper:.2f}]")
    print("PASS")


if __name__ == "__main__":
    main()
