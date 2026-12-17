"""Offline matched transfer on 1,692 official games with second instructions."""
import argparse
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
COHORTS = ("dev736_shared", "dev736_separate", "transfer956_shared", "transfer956_separate")
SIZES = (257, 479, 307, 649)
FLAGS = ("exact_first", "normalized_first", "other_first", "repeated_first", "repeated_second", "linebreaks")
EXTRA = ("search", "no_semantics", "no_route_check", "no_wait", "no_search_wait",
         "no_pickup_wait", "strict_menu", "width8", "width12", "skip_late")
MAIN, BASE, BROAD = "CASCADE/search", "CASCADE/progress", "CASCADE/broad"
MATCHED = ("progress", "broad", *EXTRA[1:], "progress_all", "take_match", "before_only",
           "any_ready", "without_validation", "ready")
OTHERS = tuple("CASCADE/" + arm for arm in MATCHED) + (
    "PANEL/broad", "PANEL/progress", "PANEL/progress_all", "ADAPTIVE/progress",
    "COMPACT/progress", "GROUNDED/progress")


def companion(directory, name, study):
    if directory is None:
        choices = (HERE.parent / name, HERE.parents[1] / study / "portable")
        directory = next((p for p in choices if (p / "replay.py").is_file()), None)
    if not directory:
        raise FileNotFoundError("Missing evidence directory " + name)
    spec = importlib.util.spec_from_file_location(name + "_evidence", Path(directory) / "replay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unpack(e, data):
    cal = e.read()[0]["cal"]
    rows = {k[4:]: v for k, v in data.items() if k.startswith("row_")}
    assert np.array_equal(rows["cohort"], np.repeat(np.arange(4), SIZES))
    assert np.array_equal(rows["cal_room"], rows["cohort"] % 2 == 0)
    assert np.array_equal(rows["new_parent"], ~(rows["cal_parent"] | rows["parent_2341"]))
    assert len(np.unique(rows["room"])) == 108 and len(np.unique(rows["room"][~rows["cal_room"]])) == 72
    assert (rows["certified"] == -1).all() and (rows["source"] == e.SOURCES.index("train")).all()
    assert np.isin(rows["offer"], [0, 1, 2]).all() and np.isin(rows["won"], [-1, 0, 1]).all()
    assert (rows["usage"] >= 0).all() and (rows["usage"][..., e.ACT] <= 40).all()
    active = rows["tier"] >= 0
    assert np.array_equal(active, rows["first"] > 0)
    assert not rows["offer"][~active].any() and not rows["preview"][~active].any()
    for j in (0, 1):
        assert (rows["won"][:, j, 0] >= 0).all() and np.array_equal(active, rows["won"][:, j, 1] >= 0)
        assert (np.take_along_axis(rows["won"][:, j], rows["offer"][:, j], axis=1) >= 0).all()
    return cal, rows


def requests(fields, arm):
    """Use the first expert prefix alone. Codes 0, 1 and 2 mean decline, now and wait."""
    assert arm in EXTRA and fields.shape[1] == 12
    op, count, clean, heat, cool, plural, visible, width, seen, picked, matched, named = fields.T
    # Program classes 1 to 5 are place, clean, heat, cool and inspect.
    assert np.isin(op, np.arange(6)).all() and (count[op == 0] == 0).all()
    assert np.isin(count[op != 0], (1, 2)).all() and (width >= 0).all() and (seen >= 0).all()
    assert np.isin(fields[:, [2, 3, 4, 5, 6, 9, 10, 11]], (0, 1)).all() and (matched <= picked).all()
    conflict = (((clean == 1) & (op != 2)) | ((heat == 1) & (op != 3)) |
                ((cool == 1) & (op != 4)) | ((plural == 1) & (count == 1)))
    wide = width > {"width8": 8, "width12": 12}.get(arm, 10)
    decline = op == 0
    if arm != "no_semantics":
        decline |= conflict
    if arm != "no_route_check":
        decline |= (op != 5) & (visible == 0) & (wide | (picked == 1) | (arm == "strict_menu"))
    search = wide & (seen < count) & (arm != "no_search_wait")
    mismatch = (picked == 1) & (named == 0) & (arm != "no_pickup_wait")
    wait = (matched == 0) & (search | mismatch) & (arm != "no_wait")
    return np.select((decline, wait), (0, 0 if arm == "skip_late" else 2), default=1).astype("i1")


def extend(bundle, fields, live20, ns):
    """Resolve command 20 availability only after the policy has asked to wait."""
    data = bundle[0]
    active = data["active"]
    assert not fields[~active].any() and np.array_equal(live20, data["won"][:, 2] >= 0)
    answers = np.column_stack([requests(fields, arm) for arm in EXTRA])
    offers = np.where((answers == 2) & ~live20[:, None], 0, answers)
    assert offers.shape == ns.shape and (ns >= 0).all() and not ns[~active].any()
    data["offer"] = np.column_stack((data["offer"], offers))
    data["preview"] = np.column_stack((data["preview"], np.broadcast_to(active[:, None], offers.shape)))
    data["route_ns"] = np.column_stack((data["route_ns"], ns))
    return answers


def labels(w, e, rows, a, routes, veto, answers):
    with patch.object(w, "COHORTS", COHORTS):
        masks = w.groups(e, rows)
    registered = tuple(masks)
    for i, key in enumerate(FLAGS):
        masks["wording/" + key] = rows["flags"][:, i]
    masks["wording/changed"] = ~rows["flags"][:, 0]
    masks["veto/yes"] = veto
    masks["incident/yes"] = a["incident_mask"]
    masks["incident/no"] = ~a["incident_mask"]
    for key in ("cal_room", "cal_parent", "parent_2341"):
        masks[key + "/yes"] = rows[key]
        masks[key + "/no"] = ~rows[key]
    masks["history/dev736"] = rows["cohort"] < 2
    masks["history/transfer956"] = rows["cohort"] >= 2
    masks["separate/new_parent"] = (~rows["cal_room"]) & (rows["new_parent"] == 1)
    for i, label in enumerate(("none", "local", "full", "short", "escalate")):
        masks["route/" + label] = routes == i
    for i, label in enumerate(("decline", "now", "wait")):
        masks["search/" + label] = (answers[:, 0] == i) & (rows["first"] > 0)
    return masks, registered


def by_room(e, rows, paths, pair):
    i = e.FIELDS.index("wins")
    a, b = (paths[k][0] for k in pair)
    result = []
    for room in np.unique(rows["room"]):
        mask = rows["room"] == room
        assert len(np.unique(rows["cal_room"][mask])) == 1
        left, right = a[mask], b[mask]
        result.append(dict(room=int(room), cal_room=bool(rows["cal_room"][mask][0]),
                           method=e.summary(left.sum(axis=0)), comparator=e.summary(right.sum(axis=0)),
                           discordant=e.discordant(left[:, i] - right[:, i])))
    return result


def sensitivity(w, e, data, paths):
    result = w.incident_bounds(e, data, paths)
    with patch.multiple(w, METHOD=MAIN, OTHERS=(BASE, MAIN)):
        primary = w.incident_bounds(e, data, paths)
    with patch.multiple(w, METHOD=MAIN, OTHERS=(BROAD, BASE)):
        broad = w.incident_bounds(e, data, paths)
    result["policies"].update(primary["policies"])
    result["policies"].update(broad["policies"])
    result["comparisons"].update(primary["comparisons"])
    result["against_cascade_broad"] = broad["comparisons"]
    return result


def replay(base=None, wording=None, confirmation=None, ledger=HERE / "transfer.npz"):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    e = companion(base, "progress_return", "alfworld_progress_20261214")
    w = companion(wording, "second_instruction", "alfworld_wording_20261214")
    c = companion(confirmation, "confirmed_return", "alfworld_confirmation_20261215")
    with np.load(ledger, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    cal, rows = unpack(e, a)
    with patch.object(w, "KEEP", e.ARMS):
        fit, cal_veto = w.grounded(e, cal, a["cal_cues"], a["cal_ns"])
        run, veto = w.grounded(e, rows, a["cues"], a["ns"])
    assert np.array_equal(np.packbits(veto), a["veto"])
    bundles, answers = {}, {}
    for tag, source, cues in (("cal", cal, "cal_cues"), ("extension", rows, "cues")):
        bundle = c.cascade(e, source, a[tag + "_facts"], a[tag + "_parse_ns"], a[tag + "_routes"], a[cues])
        fields = a[tag + "_fields"]
        assert np.array_equal(fields[:, 5], a[tag + "_facts"][:, 2] & (fields[:, 0] > 0))
        answers[tag] = extend(bundle, fields, a[tag + "_live20"], a[tag + "_extra_ns"])
        bundles[tag] = bundle
    train, test = bundles["cal"], bundles["extension"]
    masks, registered = labels(w, e, rows, a, test[1], veto, answers["extension"])
    ref, _ = e.deploy(run)
    policies = {"reference": e.summary(ref.sum(axis=0))}
    groups = {"reference": {k: e.summary(ref[m].sum(axis=0)) for k, m in masks.items()}}
    paths, cuts, accounts, use = {}, {}, {}, {}

    def evaluate(name, training, deployment, order, j, key, selected, checks):
        cut, fees, computed = e.calibrate(training, order, j)
        assert np.array_equal(computed, key), name
        values, stop = e.deploy(deployment, order, j, cut["threshold"])
        totals = policies[name] = e.summary(values.sum(axis=0))
        complete = accounts[name] = e.complete(totals, fees)
        e.verify(totals, complete, stop, selected, checks)
        paths[name], cuts[name] = (values, stop, complete), cut
        groups[name] = {k: e.summary(values[m].sum(axis=0)) for k, m in masks.items()}
        if name.startswith("CASCADE/"):
            use[name] = c.use(e, train, test, j, stop, totals, complete)
            if j >= len(e.ARMS):
                assert totals["declined_previews"] + totals["released"] == totals["marginal_n"]
                for mode in e.CHARGES:
                    assert sum(use[name][mode]["routes"].values()) == fees[mode]["route_count"]

    index = 0
    for mode in e.MODES:
        training, deployment = e.choose(cal, mode), e.choose(rows, mode)
        for order, arms in e.ORDERS.items():
            for arm in arms:
                name = mode + ("/" if order == "original" else "/public/") + arm
                evaluate(name, training, deployment, order, e.ARMS.index(arm), a["limits"][index],
                         a["selected_controls"][index], a["billing"][index])
                index += 1
    assert len(a["limits"]) == index
    evaluate(w.METHOD, fit, run, "original", e.ARMS.index("progress"), a["cut"], a["selected"], a["checks"])
    for j, arm in enumerate(e.ARMS + EXTRA):
        evaluate("CASCADE/" + arm, train[0], test[0], "original", j, a["cascade_limits"][j],
                 a["cascade_selected"][j], a["cascade_billing"][j])

    draws = e.room_draws(rows["room"])
    earlier = [c.contrast(e, (w.METHOD, k), paths, masks, draws, band)
               for k, band in zip(w.OTHERS, a["intervals"], strict=True)]
    controls = [c.contrast(e, pair, paths, masks, draws, band)
                for pair, band in zip(e.PAIRS, a["control_intervals"], strict=True)]
    pairs = [(MAIN, k) for k in OTHERS] + [c.MECHANISM]
    comparisons = []
    for i, (pair, band) in enumerate(zip(pairs, a["pair_intervals"], strict=True)):
        item = c.contrast(e, pair, paths, masks, draws, band)
        c.verify_pair(e, item, a, i)
        comparisons.append(item)
    w.check_groups(e, groups[w.METHOD], earlier[0]["groups"], registered, a["groups"])
    w.check_groups(e, groups[MAIN], comparisons[0]["groups"], registered, a["cascade_groups"])
    primary = comparisons[0]
    resources = {k: primary["costs"]["exhaustive"][k]["delta"] < 0 for k in c.TARGETS}
    passed = bool(policies[MAIN]["observed_within_target"] and primary["interval95"][0] > 0)
    routes = {tag: {label: int((x[1] == i).sum()) for i, label in enumerate(c.ROUTES)}
              for tag, x in bundles.items()}
    decisions = {}
    for tag, requests0 in answers.items():
        data = bundles[tag][0]
        decisions[tag] = {}
        for j, arm in enumerate(EXTRA):
            counts = {key: int(((requests0[:, j] == v) & data["active"]).sum())
                      for v, key in enumerate(("decline", "now", "wait"))}
            counts["live_at_20_after_wait"] = int((data["offer"][:, len(e.ARMS)+j] == 2).sum())
            decisions[tag][arm] = counts
    info = dict(annotation_index=1, development=False, observed_joint=passed, resources=resources,
                vetoed=int(veto.sum()), cal_vetoed=int(cal_veto.sum()), routes=routes, decisions=decisions,
                overlap={k: int(rows["flags"][:, i].sum()) for i, k in enumerate(FLAGS)},
                cutoffs=cuts, policies=policies, lifecycle=accounts, groups=groups, consultations=use,
                comparisons=comparisons, previous_comparisons=earlier, control_comparisons=controls,
                by_room={other: by_room(e, rows, paths, (MAIN, other)) for other in (BASE, BROAD)},
                incident_bounds=sensitivity(w, e, a, paths))
    return dict(primary=MAIN, comparator=BASE, calibration_n=len(cal["first"]),
                seed=e.SEED, room_resamples=e.DRAWS, splits={"transfer": info})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="progress_return directory")
    parser.add_argument("--wording", type=Path, help="second_instruction directory")
    parser.add_argument("--confirmation", type=Path, help="confirmed_return directory")
    parser.add_argument("--ledger", type=Path, default=HERE / "transfer.npz")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = replay(args.base, args.wording, args.confirmation, args.ledger)
    text = json.dumps(result, allow_nan=False, separators=(",", ":"))
    if args.output:
        args.output.write_text(text + "\n", encoding="utf8")
        study = result["splits"]["transfer"]
        for key in (MAIN, BASE, BROAD):
            row = study["policies"][key]
            print(key, row["wins"], "/", row["n"], "wins,", row["miss"], "/", row["marginal_n"], "losses")
    else:
        print(text)
