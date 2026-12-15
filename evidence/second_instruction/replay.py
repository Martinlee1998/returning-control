"""Reconstruct handbacks on second descriptions of 2,341 previously evaluated games.

Pass --base pointing to the progress evidence directory with replay.py and ledger.npz.
Only the calibration block of that ledger enters the comparison. No model calls are made.
The incident sensitivity treats empty HTTP 522 responses and one empty API timeout
as uncertainty in the affected tasks. It does not alter any observed result.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
METHOD = "GROUNDED/progress"
OTHERS = ("PANEL/broad", "PANEL/progress", "ADAPTIVE/progress", "PANEL/progress_all",
          "COMPACT/progress", "PANEL/take_match", "PANEL/before_only", "PANEL/any_ready",
          "PANEL/without_validation", "PANEL/ready")
KEEP = tuple(dict.fromkeys(a.split("/")[1] for a in OTHERS))
COHORTS = ("test_a", "test_b", "reserve", "extension", "language")
SIZES = (589, 575, 303, 583, 291)
FLAGS = ("unchanged", "normalized_same", "linebreaks", "other_first", "repeated_second")
INCIDENT_COUNTS = ("dispatches", "settled", "settled_nano", "unresolved_max_nano")
MECHANISM = ("PANEL/progress", "PANEL/broad")
MOVES = ("added", "retained_REF", "earlier", "later", "same_stop")


def engine(directory):
    if directory is None:
        choices = (HERE.parent.parent / "alfworld_progress_20261214/portable",
                   HERE.parent / "progress_return", HERE.parent / "progress")
        directory = next((p for p in choices if (p / "ledger.npz").is_file()), None)
    if not directory:
        raise FileNotFoundError("Pass --base with the progress evidence directory")
    spec = importlib.util.spec_from_file_location("progress_evidence", Path(directory) / "replay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unpack(e, source):
    cal = e.read()[0]["cal"]
    for k in ("offer", "preview", "route_ns"):
        cal[k] = cal[k][:, :, [e.ARMS.index(name) for name in KEEP]]
    rows = {k[4:]: v for k, v in source.items() if k.startswith("row_")}
    rows["part"] = rows["cohort"]
    assert np.array_equal(rows["cohort"], np.repeat(np.arange(len(SIZES)), SIZES))
    assert len(np.unique(rows["room"])) == 112
    assert np.isin(rows["offer"], [0, 1, 2]).all()
    assert np.isin(rows["won"], [-1, 0, 1]).all() and (rows["won"][:, :, 0] >= 0).all()
    assert np.array_equal(rows["tier"] >= 0, rows["first"] > 0)
    assert (rows["usage"] >= 0).all() and (rows["usage"][..., e.ACT] <= 40).all()
    for j in (0, 1):
        assert np.array_equal(rows["tier"] >= 0, rows["won"][:, j, 1] >= 0)
        assert (np.take_along_axis(rows["won"][:, j], rows["offer"][:, j], axis=1) >= 0).all()
    return cal, rows


def grounded(e, rows, cues, ns):
    data = e.choose(rows, "ADAPTIVE")
    j = KEEP.index("progress")
    active = rows["short"] & (data["offer"][:, j] != 0)
    assert np.isin(cues, [-1, 0, 1, 3, 5, 7]).all() and np.array_equal(active, cues >= 0)
    assert data["preview"][active, j].all() and (ns[~active] == 0).all()
    # The low bit records a program, the next two inspection and a visible destination.
    veto = active & ~(((cues & 1) != 0) & ((cues & 6) != 0))
    data["offer"][veto, j] = 0
    data["route_ns"][:, j] += ns
    return data, veto


def groups(e, rows):
    masks = {}
    for field, values, labels in (
        ("cohort", rows["cohort"], COHORTS), ("split", rows["source"], e.SOURCES),
        ("family", rows["family"], e.FAMILIES), ("new_parent", rows["new_parent"], ("False", "True")),
        ("certified", rows["certified"], ("False", "True", "None"))):
        for i in np.unique(values):
            masks[field + "/" + labels[i]] = values == i
    return masks


def check_groups(e, summary, pairs, keys, expected):
    labels = ("n", "wins", "miss", "gain", "marginal_n", "conditional_n") + e.TOTAL
    for k, receipt in zip(sorted(keys), expected, strict=True):
        paired = [-1, -1] if k.startswith("certified/") else [pairs[k]["gain"], pairs[k]["loss"]]
        assert np.array_equal([summary[k][v] for v in labels] + paired, receipt), k


def check_mechanism(e, contrast, data):
    families = [[contrast["groups"]["family/" + key][k] for k in ("n", "gain", "loss", "net")]
                for key in e.FAMILIES]
    moves = [[contrast["moves"][move][k] for k in ("gain", "loss")] for move in MOVES]
    resets = [contrast["costs"][mode]["with_reset_actions"] for mode in e.CHARGES]
    assert np.array_equal(families, data["mechanism_families"])
    assert np.array_equal(moves, data["mechanism_moves"])
    assert np.array_equal(resets, data["mechanism_resets"])


def incident_bounds(e, data, paths):
    """Bound each quantity separately, allowing REF success and eligibility to change."""
    mask = data["incident_mask"]
    baseline, fixed = OTHERS[:2]
    n = len(paths[baseline][0])
    assert mask.shape == (n,) and mask.dtype == np.bool_
    m = int(mask.sum())
    bill = dict(zip(INCIDENT_COUNTS, map(int, data["incident_totals"]), strict=True))
    assert min(bill.values()) >= 0 and bill["dispatches"] - bill["settled"] >= m
    bill["unresolved"] = bill["dispatches"] - bill["settled"]
    bill["upper_nano"] = bill["settled_nano"] + bill["unresolved_max_nano"]
    policies, pairs = {}, {}
    for name in (METHOD, fixed, baseline):
        stable = e.summary(paths[name][0][~mask].sum(axis=0))
        limits = {k: [stable[k], stable[k]+m] for k in ("wins", "miss", "marginal_n", "conditional_n")}
        low, high = limits["miss"]
        for label in ("marginal", "conditional"):
            # Each extra loss also enters its denominator. Both extreme rates
            # are attained when all affected tasks enter the denominator.
            d = limits[label+"_n"][1]
            assert high <= d
            limits[label+"_rate"] = [low/d, high/d] if d else [None, None]
        d = limits["marginal_n"][1]
        limits["worst_within_target"] = bool(d and 200*high <= d)
        policies[name] = dict(bounds=limits)
    col = e.FIELDS.index("wins")
    for name in (METHOD, fixed):
        difference = paths[name][0][:, col] - paths[baseline][0][:, col]
        stable = int(difference[~mask].sum())
        observed = dict(net=int(difference.sum()))
        limits = dict(net=[stable-m, stable+m])
        for k, sign in (("gain", 1), ("loss", -1)):
            observed[k] = int((difference == sign).sum())
            clean = int(((difference == sign) & ~mask).sum())
            limits[k] = [clean, clean+m]
        pairs[name] = dict(comparator=baseline, observed=observed, bounds=limits)
    return dict(sensitivity_only=True, n=n, affected=m, target="1/200", physical=bill,
                policies=policies, comparisons=pairs)


def replay(directory=None, ledger=HERE / "wording.npz"):
    e = engine(directory)
    with np.load(ledger, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    if "mechanism_interval" not in data:
        raise ValueError("The wording archive predates the mechanism checks. Re-export with --append-mechanism.")
    cal, rows = unpack(e, data)
    fit, cal_veto = grounded(e, cal, data["cal_cues"], data["cal_ns"])
    run, veto = grounded(e, rows, data["cues"], data["ns"])
    assert np.array_equal(np.packbits(veto), data["veto"])
    masks = groups(e, rows)
    registered = tuple(masks)
    masks["veto/yes"] = veto
    masks["wording/changed"] = ~rows["flags"][:, 0]
    for i, name in enumerate(FLAGS):
        masks["wording/" + name] = rows["flags"][:, i]
    totals, cuts, accounts, subsets, paths = {}, {}, {}, {}, {}
    ref, _ = e.deploy(run)
    totals["reference"] = e.summary(ref.sum(axis=0))
    subsets["reference"] = {k: e.summary(ref[m].sum(axis=0)) for k, m in masks.items()}
    for i, name in enumerate((METHOD, *OTHERS)):
        mode, rule = name.split("/")
        j = KEEP.index(rule)
        training, test = (fit, run) if i == 0 else (e.choose(cal, mode), e.choose(rows, mode))
        cut, costs, key = e.calibrate(training, "original", j)
        choices, stop = e.deploy(test, "original", j, cut["threshold"])
        counts = totals[name] = e.summary(choices.sum(axis=0))
        life = accounts[name] = e.complete(counts, costs)
        if i == 0:
            assert np.array_equal(key, data["cut"])
            e.verify(counts, life, stop, data["selected"], data["checks"])
        else:
            assert np.array_equal(key, data["limits"][i-1])
            e.verify(counts, life, stop, data["accepted"][i-1], data["billing"][i-1])
        cuts[name], paths[name] = cut, (choices, stop, life)
        subsets[name] = {k: e.summary(choices[m].sum(axis=0)) for k, m in masks.items()}
    draws = e.room_draws(rows["room"])
    paired = []
    # Preserve the order and endpoint of the primary study. The last pair
    # changes the handback rule while holding the full interpreter fixed.
    pairs = [(METHOD, other) for other in OTHERS] + [MECHANISM]
    expected = [*data["intervals"], data["mechanism_interval"]]
    for (method, other), target in zip(pairs, expected, strict=True):
        result = e.compare((method, other), paths, masks, draws, target)
        for mode in e.CHARGES:
            left, right = accounts[method][mode], accounts[other][mode]
            for stage in ("calibration", "complete"):
                delta = {k: left[stage][k] - right[stage][k] for k in left[stage]}
                result.setdefault(stage + "_delta", {})[mode] = delta
        paired.append(result)
    check_mechanism(e, paired[-1], data)
    check_groups(e, subsets[METHOD], paired[0]["groups"], registered, data["groups"])
    passed = bool(totals[METHOD]["observed_within_target"] and paired[0]["interval95"][0] > 0)
    study = dict(annotation_index=1, development=False, observed_joint=passed, vetoed=int(veto.sum()),
                 cal_vetoed=int(cal_veto.sum()), checked=int((data["cues"] >= 0).sum()),
                 overlap={k: int(rows["flags"][:, i].sum()) for i, k in enumerate(FLAGS)},
                 cutoffs=cuts, policies=totals, lifecycle=accounts, groups=subsets, comparisons=paired,
                 incident_bounds=incident_bounds(e, data, paths))
    return dict(primary=METHOD, comparator=OTHERS[0], calibration_n=len(cal["first"]),
                seed=e.SEED, room_resamples=e.DRAWS, splits={"wording": study})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="Earlier progress ledger.npz and replay.py directory")
    parser.add_argument("--ledger", type=Path, default=HERE / "wording.npz")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = replay(args.base, args.ledger)
    text = json.dumps(report, allow_nan=False, separators=(",", ":"))
    if args.output:
        args.output.write_text(text + "\n", encoding="utf8")
        block = report["splits"]["wording"]
        r = block["policies"][METHOD]
        print("wording", r["wins"], "/", r["n"], "wins,", r["miss"], "/", r["marginal_n"],
              "losses,", len(block["comparisons"]), "comparisons")
    else:
        print(text)
