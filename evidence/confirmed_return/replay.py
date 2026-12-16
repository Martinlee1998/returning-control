"""Replay the frozen cascade on third instructions using only anonymous numeric data."""
import argparse
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
MAIN, BASE = "CASCADE/progress", "CASCADE/broad"
ARMS = ("progress", "broad", "progress_all", "take_match", "before_only",
        "any_ready", "without_validation", "ready")
OTHERS = tuple("CASCADE/" + k for k in ARMS[1:]) + (
    "PANEL/broad", "PANEL/progress", "PANEL/progress_all", "ADAPTIVE/progress",
    "COMPACT/progress", "GROUNDED/progress")
MECHANISM = ("PANEL/progress", "PANEL/broad")
FLAGS = ("exact_first", "normalized_first", "other_first", "repeated_first",
         "exact_second", "normalized_second", "other_second", "repeated_second",
         "repeated_third", "linebreaks")
ROUTES = ("none", "local", "full", "short", "escalate")
MOVES = ("added", "retained_REF", "earlier", "later", "same_stop")
TARGETS = ("qwen_calls", "flash_calls", "actions", "peak_nano")


def wording(directory=None):
    if directory is None:
        options = [HERE.parents[1] / "alfworld_wording_20261214/portable"]
        options.extend(p.parent for p in HERE.parent.glob("*/wording.npz"))
        directory = next((p for p in options if (p / "replay.py").is_file()), None)
    if not directory:
        raise FileNotFoundError("Specify the second-description replay directory with --wording")
    spec = importlib.util.spec_from_file_location("wording_evidence", Path(directory) / "replay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cascade(e, rows, facts, timing, expected, prior_cues):
    """Rebuild the selector before applying any offer, risk score or outcome."""
    active = rows["tier"] >= 0
    assert facts.dtype.kind == "b" and facts.shape == (len(active), 10) and not facts[~active].any()
    local, treatment, number, light, valid, processed, two, inspect, visible, review = facts.T
    assert not facts[~valid, 5:9].any() and valid[local].all()
    probe = active & ~local & (treatment | number | light)
    supported = (treatment & processed) | (number & two) | (light & inspect)
    short = probe & valid & supported & (inspect | visible)
    escalate = probe & ~short
    full = active & ~local & ~probe
    routes = np.select((local, full, short, escalate), (1, 2, 3, 4), default=0)
    assert np.array_equal(routes, expected) and np.array_equal(active, routes != 0)
    assert timing.shape == active.shape and (timing >= 0).all() and not timing[~active].any()
    ix = prior_cues >= 0
    codes = valid.astype(int) + 2*inspect + 4*visible
    assert np.array_equal(codes[ix], prior_cues[ix])
    first_col, review_col, compact_col = [e.COST.index(k + "_calls") for k in ("first", "review", "compact")]
    fee = rows["fee"]
    assert np.array_equal(fee[:, 0, first_col], active & ~local)
    assert np.array_equal(fee[:, 0, review_col], review)
    assert np.array_equal(fee[:, 1, compact_col], active & ~local)
    assert not fee[:, 1, [first_col, review_col]].any() and not fee[:, 0, compact_col].any()
    # The selector timing replaces both the old adaptive switch and the
    # single-pass parsing time. A fallback retains the compact request cost.
    data = e.choose(dict(rows, short=short, switch_ns=np.zeros_like(timing)), "ADAPTIVE")
    extra = np.zeros_like(data["fee"])
    extra[escalate] = fee[escalate, 1]
    extra[:, e.PARSE] = 0
    data["fee"] += extra
    data["fee"][:, e.PARSE] = timing
    for stop in (1, 2):
        live = data["won"][:, stop] >= 0
        data["usage"][live, stop] += extra[live]
    assert np.array_equal(data["fee"][:, first_col], full | escalate)
    assert np.array_equal(data["fee"][:, review_col], review & (full | escalate))
    assert np.array_equal(data["fee"][:, compact_col], probe)
    assert not data["fee"][local, :e.PARSE].any()
    return data, routes, extra


def consultations(e, bundle, used, totals):
    """Count only previews and executed releases, including rejected short drafts."""
    panel, routes, extra = bundle
    def summarize(usage):
        return e.record(e.TOTAL, e.costs(usage[used].sum(axis=0)))
    language = summarize(panel["fee"])
    escalation = summarize(extra)
    phases = {label: int((used & (routes == i)).sum()) for i, label in enumerate(ROUTES)}
    assert phases["none"] == 0 and phases["escalate"] == escalation["compact_calls"]
    for k in ("compact_calls", "first_calls", "review_calls", "parse_ns"):
        assert language[k] == totals[k], k
    assert language["compact_calls"] == phases["short"] + phases["escalate"]
    assert language["first_calls"] == phases["full"] + phases["escalate"]
    return dict(routes=phases, interpreters=language, extra_compact_on_escalation=escalation)


def use(e, cal, test, j, stop, totals, life):
    data = test[0]
    used = data["preview"][:, j] | (stop > 0)
    result = dict(deployment=consultations(e, test, used, totals))
    data = cal[0]
    correct = np.flatnonzero(data["active"] & (data["won"][:, 0] == 1))
    ordered = sorted(correct, key=data["original"].__getitem__)
    for mode in e.CHARGES:
        bill = life[mode]["calibration"]
        visited = data["active"].copy()
        if mode == "ordered":
            visited[:] = False
            visited[ordered[:bill["route_count"]]] = True
        used = visited & (data["preview"][:, j] | (data["offer"][:, j] > 0))
        result[mode] = consultations(e, cal, used, bill)
    return result


def contrast(e, pair, paths, masks, draws, expected):
    value = e.compare(pair, paths, masks, draws, expected)
    left, right = (paths[m][2] for m in pair)
    for mode in e.CHARGES:
        for stage in ("calibration", "complete"):
            a, b = left[mode][stage], right[mode][stage]
            value.setdefault(stage + "_delta", {})[mode] = {k: a[k] - b[k] for k in a}
    return value


def verify_pair(e, result, archive, i):
    families = [[result["groups"]["family/" + f][k] for k in ("n", "gain", "loss", "net")]
                for f in e.FAMILIES]
    moves = [[result["moves"][m][k] for k in ("gain", "loss")] for m in MOVES]
    resets = [result["costs"][m]["with_reset_actions"] for m in e.CHARGES]
    assert np.array_equal(families, archive["pair_families"][i])
    assert np.array_equal(moves, archive["pair_moves"][i])
    assert np.array_equal(resets, archive["pair_resets"][i])


def sensitivity(w, e, archive, paths):
    # Apply the previously specified missing-transport bounds to the new
    # matched comparison as well as the original full-interpreter comparisons.
    earlier = w.incident_bounds(e, archive, paths)
    with patch.multiple(w, METHOD=MAIN, OTHERS=(BASE, MAIN)):
        current = w.incident_bounds(e, archive, paths)
    earlier["policies"].update(current["policies"])
    earlier["comparisons"].update(current["comparisons"])
    return earlier


def replay(base=None, prior=None, ledger=HERE / "confirmation.npz"):
    if not __debug__:
        raise RuntimeError("Assertions required")
    w = wording(prior)
    e = w.engine(base)
    with np.load(ledger, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    cal, rows = w.unpack(e, a)
    fit, cal_veto = w.grounded(e, cal, a["cal_cues"], a["cal_ns"])
    run, veto = w.grounded(e, rows, a["cues"], a["ns"])
    assert np.array_equal(np.packbits(veto), a["veto"])
    bundles = {}
    for tag, source, checks in (("cal", cal, "cal_cues"), ("extension", rows, "cues")):
        bundles[tag] = cascade(e, source, a[tag + "_facts"], a[tag + "_parse_ns"], a[tag + "_routes"], a[checks])
    train, test = bundles["cal"], bundles["extension"]
    masks = w.groups(e, rows)
    registered = tuple(masks)
    masks.update({"veto/yes": veto, "incident/yes": a["incident_mask"], "incident/no": ~a["incident_mask"]})
    for i, name in enumerate(FLAGS):
        masks["wording/" + name] = rows["flags"][:, i]
    masks["wording/changed_both"] = ~(masks["wording/exact_first"] | masks["wording/exact_second"])
    for i, name in enumerate(ROUTES):
        masks["route/" + name] = test[1] == i
    for i, name in enumerate(("treatment", "number", "light"), 1):
        masks["cue/" + name] = a["extension_facts"][:, i]

    ref, _ = e.deploy(run)
    policies = {"reference": e.summary(ref.sum(axis=0))}
    groups = {"reference": {k: e.summary(ref[m].sum(axis=0)) for k, m in masks.items()}}
    paths, cuts, accounts, usage = {}, {}, {}, {}
    for name in (w.METHOD, *w.OTHERS, *("CASCADE/" + arm for arm in ARMS)):
        mode, arm = name.split("/")
        j = w.KEEP.index(arm)
        if mode == "CASCADE":
            training, deployment = train[0], test[0]
            key, mask, check = (a[k][j] for k in ("cascade_limits", "cascade_selected", "cascade_billing"))
        elif name == w.METHOD:
            training, deployment = fit, run
            key, mask, check = a["cut"], a["selected"], a["checks"]
        else:
            training, deployment = e.choose(cal, mode), e.choose(rows, mode)
            key, mask, check = (a[k][w.OTHERS.index(name)] for k in ("limits", "accepted", "billing"))
        cut, costs, limit = e.calibrate(training, "original", j)
        assert np.array_equal(limit, key), name
        values, stop = e.deploy(deployment, "original", j, cut["threshold"])
        totals = policies[name] = e.summary(values.sum(axis=0))
        complete = accounts[name] = e.complete(totals, costs)
        e.verify(totals, complete, stop, mask, check)
        cuts[name], paths[name] = cut, (values, stop, complete)
        groups[name] = {k: e.summary(values[m].sum(axis=0)) for k, m in masks.items()}
        if mode == "CASCADE":
            usage[name] = use(e, train, test, j, stop, totals, complete)

    draws = e.room_draws(rows["room"])
    earlier = [contrast(e, (w.METHOD, other), paths, masks, draws, expected)
               for other, expected in zip(w.OTHERS, a["intervals"], strict=True)]
    pairs = [(MAIN, other) for other in OTHERS] + [MECHANISM]
    comparisons = []
    for i, (pair, expected) in enumerate(zip(pairs, a["pair_intervals"], strict=True)):
        item = contrast(e, pair, paths, masks, draws, expected)
        verify_pair(e, item, a, i)
        comparisons.append(item)
    w.check_groups(e, groups[w.METHOD], earlier[0]["groups"], registered, a["groups"])
    w.check_groups(e, groups[MAIN], comparisons[0]["groups"], registered, a["cascade_groups"])
    primary = comparisons[0]
    passed = bool(policies[MAIN]["observed_within_target"] and primary["interval95"][0] > 0)
    resources = {k: primary["costs"]["exhaustive"][k]["delta"] < 0 for k in TARGETS}
    routes = {tag: {label: int((x[1] == i).sum()) for i, label in enumerate(ROUTES)}
              for tag, x in bundles.items()}
    study = dict(annotation_index=2, development=False, observed_joint=passed, resources=resources,
                 vetoed=int(veto.sum()), cal_vetoed=int(cal_veto.sum()), routes=routes,
                 overlap={k: int(rows["flags"][:, i].sum()) for i, k in enumerate(FLAGS)},
                 cutoffs=cuts, policies=policies, lifecycle=accounts, groups=groups, consultations=usage,
                 comparisons=comparisons, previous_comparisons=earlier,
                 incident_bounds=sensitivity(w, e, a, paths))
    return dict(primary=MAIN, comparator=BASE, calibration_n=len(cal["first"]),
                seed=e.SEED, room_resamples=e.DRAWS, splits={"confirmation": study})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="Progress replay.py and ledger.npz directory")
    parser.add_argument("--wording", type=Path, help="Second-description replay.py directory")
    parser.add_argument("--ledger", type=Path, default=HERE / "confirmation.npz")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = replay(args.base, args.wording, args.ledger)
    text = json.dumps(result, allow_nan=False, separators=(",", ":"))
    if args.output:
        args.output.write_text(text + "\n", encoding="utf8")
        study = result["splits"]["confirmation"]
        for key in (MAIN, BASE, *MECHANISM):
            row = study["policies"][key]
            print(key, row["wins"], "/", row["n"], "wins,", row["miss"], "/", row["marginal_n"], "losses")
    else:
        print(text)
