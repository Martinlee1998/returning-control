"""Offline replay of the four handback gates on third descriptions using 5080 calibration.

Run python -B replay.py --output report.json with NumPy installed. The first
577 rows are the archived first-instruction calibration from platform_return.
The last 1,692 are paired third-instruction deployments. Output IDs
are one-based positions across both sets. The inputs are recorded proposals,
native outcomes and metered costs. This script does not call a language model
or a simulator. Each of the two stand-alone subset comparisons includes one
full calibration. Use --incidents incidents.json for the transport sensitivity.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


N, CAL = 2269, 577
ARMS = ("search", "progress", "broad", "progress_all")
COHORTS = ("cal", "dev736_shared", "dev736_separate", "transfer956_shared", "transfer956_separate")
FAMILIES = ("look_at_obj_in_light", "pick_and_place_simple", "pick_clean_then_place_in_recep",
            "pick_cool_then_place_in_recep", "pick_heat_then_place_in_recep", "pick_two_obj_and_place")
ROUTES = ("none", "local", "short", "full", "escalate")
MODES = ("exhaustive", "ordered")
# Path costs exclude interpretation. Column order is reference, first opportunity, step 20.
PATH = ("actions", "expert_calls", "qwen_calls", "qwen_numeric_forwards", "qwen_input_known",
        "qwen_missing_lengths", "qwen_numeric_input_known", "qwen_output", "input_limit",
        "controller_cpu_ns", "flash_input", "flash_output", "cached_min_nano", "cached_max_nano")
FEE = ("compact_calls", "first_calls", "review_calls", "flash_input", "flash_output",
       "cached_min_nano", "cached_max_nano")
METRICS = ("wins", "miss", "actions", "qwen_calls", "qwen_forwards", "qwen_input_known", "qwen_output",
           "flash_calls", "first_calls", "review_calls", "compact_calls", "expert_calls", "flash_input",
           "flash_output", "peak_nano", "cached_min_nano", "cached_max_nano", "controller_cpu_ns",
           "routing_ns", "parse_ns")


def expense(keys, amounts):
    bill = Counter(dict(zip(keys, map(int, amounts), strict=True)))
    bill["flash_calls"] = sum(bill[k + "_calls"] for k in ("expert", "compact", "first", "review"))
    bill["peak_nano"] = 300 * bill["flash_input"] + 1200 * bill["flash_output"]
    if "qwen_calls" in bill:
        bill["qwen_forwards"] = bill["qwen_calls"] + bill["qwen_numeric_forwards"]
    assert min(bill.values()) >= 0
    assert bill["cached_min_nano"] <= bill["cached_max_nano"] <= bill["peak_nano"]
    return bill


def decode(data):
    expected = dict(affected=(), cohort=(), family=(), room=(), new_parent=(), route=(), first=(), repeat=(), score=(),
                    won=(3,), cost=(3, len(PATH)), fee=(len(FEE),), parse_ns=(),
                    offer=(4,), preview=(4,), routing_ns=(4,))
    assert set(data) == set(expected)
    for name, shape in expected.items():
        assert data[name].shape == (N, *shape) and data[name].dtype.kind in "biuf"
    assert np.array_equal(data["cohort"], np.repeat(np.arange(5), [CAL, 257, 479, 307, 649]))
    assert np.isfinite(data["score"]).all()
    assert np.isin(data["repeat"], (0, 1)).all() and np.isin(data["won"], (-1, 0, 1)).all()
    assert np.all(data["routing_ns"] >= 0) and np.all(data["parse_ns"] >= 0)
    cal_rooms = set(data["room"][:CAL])
    assert not data["affected"][:CAL].any()
    assert len(cal_rooms) == 36 and len(set(data["room"][CAL:])) == 108
    rows = []
    for i in range(N):
        first = int(data["first"][i])
        route = ROUTES[data["route"][i]]
        assert 0 <= first <= 8 and bool(first) == (route != "none")
        key = [int(data["repeat"][i]), float(data["score"][i])] if first else None
        fee = expense(FEE, data["fee"][i])
        assert fee["compact_calls"] == int(route in ("short", "escalate"))
        assert fee["first_calls"] == int(route in ("full", "escalate"))
        assert fee["review_calls"] <= fee["first_calls"]
        ref = int(data["won"][i, 0])
        assert ref in (0, 1) and (data["won"][i, 1] >= 0) == bool(first)
        paths = {}
        for j, stop in enumerate((0, first, 20)):
            won = int(data["won"][i, j])
            if won == -1:
                assert not data["cost"][i, j].any()
                continue
            bill = expense(PATH, data["cost"][i, j])
            assert stop <= bill["actions"] <= 40 and (not stop or first and stop <= paths[0]["actions"])
            bill.update(n=1, wins=won, losses=1-won, gain=int(won > ref), miss=int(won < ref))
            paths[stop] = bill
        offers = data["offer"][i].tolist()
        assert all(s in paths for s in offers)
        assert bool(data["preview"][i, 0]) == bool(first) and not data["preview"][i, 2]
        if not first:
            assert not (any(offers) or data["preview"][i].any() or data["routing_ns"][i].any()
                        or data["parse_ns"][i] or fee.total())
        cohort = COHORTS[data["cohort"][i]]
        shared = data["room"][i] in cal_rooms
        assert shared == (cohort == "cal" or cohort.endswith("_shared"))
        rows.append(dict(id=i+1, room=str(int(data["room"][i])), cal_room=shared, cohort=cohort,
                         family=FAMILIES[data["family"][i]], new_parent=bool(data["new_parent"][i]),
                         route=route, key=key, ref=bool(ref), paths=paths, fee=fee, offer=offers,
                         preview=data["preview"][i].tolist(), timing=data["routing_ns"][i].tolist(),
                         parse=int(data["parse_ns"][i])))
    return rows


def fit(cal, j):
    active = [r for r in cal if r["key"] is not None]
    rank = (len(active) + 1) // 200
    ordered = sorted((r for r in active if r["ref"]), key=lambda r: r["key"])
    failures = [i for i, r in enumerate(ordered) if not r["paths"][r["offer"][j]]["wins"]]
    if rank == 0:
        limit, end = "KEEP_REFERENCE", 0
    elif len(failures) < rank:
        limit, end = "NO_LOSS", len(ordered)
    else:
        end = failures[rank - 1] + 1
        limit = ordered[end - 1]["key"]
    cut = dict(n=len(active), rank=rank, finite_losses=len(failures), threshold=limit)
    # Calibration always buys the reference once. Each candidate adds only its
    # interpreter, routing and suffix. Reset replay is accounted for separately.
    base = Counter(ref_n=len(cal))
    for row in cal:
        base.update(row["paths"][0])
    for name in ("n", "wins", "losses", "gain", "miss"):
        del base[name]
    charges = {}
    for mode, visits in zip(MODES, (active, ordered[:end]), strict=True):
        paid = base.copy()
        paid["route_count"] = len(visits)
        for row in visits:
            stop = row["offer"][j]
            paid["routing_ns"] += row["timing"][j]
            if stop or row["preview"][j]:
                paid.update(row["fee"])
                paid["parse_ns"] += row["parse"]
            if stop:
                path = row["paths"][stop]
                paid.update(suffixes=1, prefix_replay=stop, actions=path["actions"]-stop,
                            controller_cpu_ns=path["controller_cpu_ns"])
        charges[mode] = paid
    return cut, charges


def deploy(test, j, limit, charges):
    stops, bills, selected = [], [], []
    cost = Counter()
    for row in test:
        key = row["key"]
        allow = key is not None and (limit == "NO_LOSS" or isinstance(limit, list) and key < limit)
        stop = row["offer"][j] if allow else 0
        bill = row["paths"][stop].copy()
        bill["routing_ns"] += row["timing"][j]
        if stop or row["preview"][j]:
            bill.update(row["fee"])
            bill["parse_ns"] += row["parse"]
            if not stop:
                bill["declined_previews"] += 1
        if stop:
            selected.append(row["id"])
        stops.append(stop or None)
        bills.append(bill)
        cost.update(bill)
    eligible = sum(r["key"] is not None for r in test)
    eligible_wins = sum(r["key"] is not None and r["ref"] for r in test)
    # The metering report only includes input-limit events when present.
    if not cost["input_limit"]:
        cost.pop("input_limit", None)
    totals = dict(cost, early=len(selected)-stops.count(20), late=stops.count(20), released=len(selected),
                  marginal_n=eligible, conditional_n=eligible_wins, selected=selected,
                  observed_within_target=bool(eligible and 200 * cost["miss"] <= eligible))
    assert cost["wins"] == sum(r["ref"] for r in test) + cost["gain"] - cost["miss"]
    result = {"deployed": totals}
    for mode, calibration in charges.items():
        total = cost.copy()
        total.update(calibration)
        total["with_reset_actions"] = total["actions"] + total["prefix_replay"]
        result[mode] = dict(total)
    return result, stops, bills


def compare(test, other, arms, choices, paths, paid, rooms):
    idx, sizes, weights = rooms
    n, den = len(test), weights @ sizes
    delta = np.zeros((len(sizes), len(METRICS)), dtype=np.float64)
    discordant, families = Counter(), {}
    for i, row in enumerate(test):
        a, b = paths["search"][i], paths[other][i]
        d = a["wins"] - b["wins"]
        group = families.setdefault(row["family"], Counter())
        group.update(n=1, gain=int(d > 0), loss=int(d < 0), net=d)
        if d:
            u, v = choices["search"][i], choices[other][i]
            move = ("added" if v is None else "retained_REF" if u is None else
                    "earlier" if u < v else "later" if u > v else "same_stop")
            sign = "gain" if d > 0 else "loss"
            discordant.update([sign, move + "_" + sign])
        delta[idx[i]] += [a[k] - b[k] for k in METRICS]
    net = delta[:, 0]
    rates = (weights @ delta) / den[:, None]
    leave = (net.sum() - net) / (n - sizes)
    costs = {}
    for mode in MODES:
        # Each paired room draw has its own deployment denominator, with one
        # fixed calibration per arm added to the rescaled deployment estimate.
        extra = np.array([paid["search"][mode][k] - paid[other][mode][k] for k in METRICS])
        band = np.quantile(rates * n + extra, [.025, .975], axis=0)
        lhs, rhs = arms["search"][mode], arms[other][mode]
        costs[mode] = {}
        for col, key in enumerate(METRICS):
            observed = lhs.get(key, 0) - rhs.get(key, 0)
            assert observed == extra[col] + delta[:, col].sum()
            costs[mode][key] = dict(delta=observed, percentile95=band[:, col].tolist())
        costs[mode]["with_reset_actions"] = lhs["with_reset_actions"] - rhs["with_reset_actions"]
    return dict(method="CASCADE/search", comparator="CASCADE/" + other, n=n, discordant=dict(discordant),
                net=int(net.sum()), difference=float(net.sum()/n),
                interval95=np.quantile(rates[:, 0], [.025, .975]).tolist(), room_count=len(sizes),
                positive_rooms=int((net > 0).sum()), negative_rooms=int((net < 0).sum()),
                deletion=[float(leave.min()), float(leave.max())], families=families, costs=costs)


def evaluate(test, cuts, paid):
    arms, choices, paths = {}, {}, {}
    for j, arm in enumerate(ARMS):
        arms[arm], choices[arm], paths[arm] = deploy(test, j, cuts[arm]["threshold"], paid[arm])
    # Room codes were sorted as strings. Each subset starts at the same seed.
    labels, idx = np.unique([r["room"] for r in test], return_inverse=True)
    count = len(labels)
    weights = np.random.default_rng(20261214).multinomial(count, [1/count]*count, size=5000)
    return arms, choices, paths, (idx, np.bincount(idx), weights)


def study(data):
    if not __debug__:
        raise RuntimeError("Please run without -O")
    rows = decode(data)
    cal, test = rows[:CAL], rows[CAL:]
    cuts, paid = {}, {}
    for j, arm in enumerate(ARMS):
        cuts[arm], paid[arm] = fit(cal, j)
    arms, choices, paths, rooms = evaluate(test, cuts, paid)
    pairs = {k: compare(test, k, arms, choices, paths, paid, rooms) for k in ARMS[1:]}
    focal = pairs["progress"]
    criteria = dict(positive_interval=focal["interval95"][0] > 0, risk=arms["search"]["deployed"]["observed_within_target"])
    for key in ("actions", "flash_calls", "qwen_calls", "peak_nano"):
        criteria[key] = focal["costs"]["exhaustive"][key]["delta"] < 0
    groups, cases = {}, []
    for i, row in enumerate(test):
        wins = {a: paths[a][i]["wins"] for a in ARMS}
        stops = {a: choices[a][i] for a in ARMS}
        active = row["key"] is not None
        cases.append(dict(id=row["id"], room=row["room"], family=row["family"], cohort=row["cohort"],
                          eligible=active, ref=row["ref"], wins=wins, stops=stops, route=row["route"]))
        delta = wins["search"] - wins["progress"]
        for key in ("cohort", "family", "cal_room", "new_parent", "room"):
            group = groups.setdefault(key + "/" + str(row[key]), Counter())
            group.update(n=1, ref=int(row["ref"]), eligible=int(active), gain=int(delta > 0),
                         loss=int(delta < 0), net=delta, **wins)
            group.update({a+"_miss": int(row["ref"] and not w) for a, w in wins.items()})
    report = dict(cuts=cuts, arms=arms, comparisons=pairs, cases=cases, criteria=criteria,
                  joint=all(criteria.values()), groups=groups)
    for label, subset in (("dev736", test[:736]), ("transfer956", test[736:])):
        assert all(row["cohort"].startswith(label + "_") for row in subset)
        sub, stops, bills, draws = evaluate(subset, cuts, paid)
        report[label] = dict(comparison=compare(subset, "progress", sub, stops, bills, paid, draws),
                             deployed={a: sub[a]["deployed"] for a in ARMS})
    return report


def sensitivity(report, affected):
    """Describe transport-affected cases without moving the cutoff or replacing any row."""
    cases = report["cases"]
    result = {}
    for value, label in ((True, "affected"), (False, "unaffected")):
        subset = [c for c in cases if bool(affected[c["id"] - 1]) == value]
        differences = [c["wins"]["search"] - c["wins"]["progress"] for c in subset]
        denominator = sum(c["eligible"] for c in subset)
        result[label] = dict(n=len(subset), actionable=denominator,
                             actionable_wins=sum(c["eligible"] and c["ref"] for c in subset),
                             paired_gain=differences.count(1), paired_loss=differences.count(-1),
                             net=sum(differences),
                             wins={a: sum(c["wins"][a] for c in subset) for a in ARMS},
                             misses={a: sum(c["ref"] and not c["wins"][a] for c in subset) for a in ARMS})
    result["affected"]["ids"] = [c["id"] for c in cases if affected[c["id"] - 1]]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--incidents", type=Path)
    args = parser.parse_args()
    with np.load(Path(__file__).with_name("replication.npz"), allow_pickle=False) as archive:
        data = dict(archive)
    report = study(data)
    if args.incidents:
        with args.incidents.open("w", encoding="utf8") as dest:
            json.dump(sensitivity(report, data["affected"]), dest, indent=2, allow_nan=False)
            dest.write("\n")
    if args.output:
        with args.output.open("w", encoding="utf8") as dest:
            json.dump(report, dest, indent=2, allow_nan=False)
            dest.write("\n")
    for name, item in report["arms"].items():
        d = item["deployed"]
        print(name, "wins", d["wins"], "misses", d["miss"], "actionable", d["marginal_n"], "selected", d["released"])
    for name, item in report["comparisons"].items():
        print("search versus", name, "net", item["net"], "room interval", item["interval95"])
    for name in ("dev736", "transfer956"):
        item = report[name]["comparison"]
        print(name, "search versus progress net", item["net"], "room interval", item["interval95"])
    print("Joint criterion", report["joint"])


if __name__ == "__main__":
    main()
