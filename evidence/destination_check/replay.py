"""Offline reconstruction of the destination check with the earlier progress ledger."""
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


def base(path=None):
    """Read the companion replay from its project or distribution location."""
    if path is None:
        choices = (HERE.parent.parent / "alfworld_progress_20261214/portable",
                   HERE.parent / "progress_return", HERE.parent / "progress")
        path = next((p for p in choices if (p / "ledger.npz").is_file()), None)
    if path is None:
        raise FileNotFoundError("Use --base to specify the earlier progress evidence directory")
    spec = importlib.util.spec_from_file_location("progress_evidence", Path(path) / "replay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unpack(engine, source):
    panels, _ = engine.read()
    assert tuple(panels) == ("cal", "test_a", "test_b", "reserve", "extension")
    columns = [engine.ARMS.index(a) for a in KEEP]
    for panel in panels.values():
        for key in ("offer", "preview", "route_ns"):
            panel[key] = panel[key][:, :, columns]
    if "new_part" in source:
        data = {k[4:]: v for k, v in source.items() if k.startswith("new_")}
        assert set(data) == set(panels["cal"])
        assert len(data["part"]) == 291 and (data["part"] == 5).all()
        assert (data["certified"] == -1).all() and int(data["new_parent"].sum()) == 130
        assert len(np.unique(data["room"])) == 103
        assert np.array_equal(data["tier"] >= 0, data["first"] > 0)
        assert np.isin(data["offer"], [0, 1, 2]).all()
        assert np.isin(data["won"], [-1, 0, 1]).all() and (data["won"][:, :, 0] >= 0).all()
        assert (data["usage"] >= 0).all() and (data["usage"][..., engine.ACT] <= 40).all()
        for j in (0, 1):
            choices = np.take_along_axis(data["won"][:, j], data["offer"][:, j], axis=1)
            assert (choices >= 0).all()
        panels["language"] = data
    return panels


def apply(engine, panel, cues, elapsed):
    """Apply the check before calibration. Keep charges for vetoed previews."""
    data = engine.choose(panel, "ADAPTIVE")
    j = KEEP.index("progress")
    offer = data["offer"][:, j]
    checked = panel["short"] & (offer != 0)
    assert np.array_equal(checked, cues >= 0)
    assert np.isin(cues, [-1, 0, 1, 3, 5, 7]).all()
    assert data["preview"][checked, j].all() and (elapsed[~checked] == 0).all()
    program = (cues & 1) != 0
    inspection = (cues & 2) != 0
    visible = (cues & 4) != 0
    veto = checked & ~(program & (inspection | visible))
    offer[veto] = 0
    data["route_ns"][:, j] += elapsed
    return data, veto


def study(engine, panels, tag, source):
    data = panels[tag]
    cal = panels["cal"]
    arch = {k[len(tag)+1:]: v for k, v in source.items() if k.startswith(tag + "_")}
    menus, veto = apply(engine, data, arch["cues"], arch["ns"])
    training, cal_veto = apply(engine, cal, source["cal_cues"], arch["cal_ns"])
    assert np.array_equal(np.packbits(veto), arch["veto"])
    masks = engine.strata(data)
    masks["veto/yes"] = veto
    paths, policies, limits, accounts, groups = {}, {}, {}, {}, {}
    reference, _ = engine.deploy(menus)
    policies["reference"] = engine.summary(reference.sum(axis=0))
    for name in (METHOD, *OTHERS):
        mode, rule = name.split("/")
        j = KEEP.index(rule)
        if name == METHOD:
            fit, run = training, menus
        else:
            fit, run = engine.choose(cal, mode), engine.choose(data, mode)
        cut, charges, key = engine.calibrate(fit, "original", j)
        rows, selected = engine.deploy(run, "original", j, cut["threshold"])
        totals = engine.summary(rows.sum(axis=0))
        full = engine.complete(totals, charges)
        if name == METHOD:
            assert np.array_equal(key, source["cut"])
            engine.verify(totals, full, selected, arch["selected"], arch["checks"])
        groups[name] = {k: engine.summary(rows[mask].sum(axis=0)) for k, mask in masks.items()}
        paths[name] = rows, selected, full
        policies[name], limits[name], accounts[name] = totals, cut, full
    draws = engine.room_draws(data["room"])
    comparisons = []
    for i, other in enumerate(OTHERS):
        result = engine.compare((METHOD, other), paths, masks, draws, arch["intervals"][i])
        for mode in engine.CHARGES:
            left, right = (accounts[name][mode] for name in (METHOD, other))
            for field, key in (("calibration", "calibration_delta"), ("complete", "complete_delta")):
                names = sorted(left[field].keys() | right[field].keys())
                result.setdefault(key, {})[mode] = {
                    k: left[field].get(k, 0) - right[field].get(k, 0) for k in names}
        comparisons.append(result)
    passed = bool(policies[METHOD]["observed_within_target"] and comparisons[0]["interval95"][0] > 0)
    return dict(development=tag != "language", vetoed=int(veto.sum()), cal_vetoed=int(cal_veto.sum()),
                checked=int((arch["cues"] >= 0).sum()), observed_joint=passed, cutoffs=limits,
                policies=policies, lifecycle=accounts, groups=groups, comparisons=comparisons)


def shared_calibration(splits, engine):
    """Describe reuse on the observed mix, including development rows exactly once."""
    from collections import Counter
    methods = (METHOD, *OTHERS)
    sample = splits["language"]
    result = {}
    for name in methods:
        deployment = Counter()
        for group in splits.values():
            deployment.update({k:v for k,v in group["policies"][name].items() if type(v) is int})
        assert deployment["n"]==2341 and deployment["marginal_n"]==2139
        totals = {}
        for mode in engine.CHARGES:
            use = Counter(sample["lifecycle"][name][mode]["calibration"])
            for group in splits.values():
                cal = group["lifecycle"][name][mode]["calibration"]
                assert all(v==use[k] for k,v in cal.items() if not k.endswith("_ns"))
            use.update(deployment)
            use["with_reset_actions"]=use["actions"]+use["prefix_replay"]
            totals[mode]=dict(use)
        result[name]=totals
    x,y=(result[name]["exhaustive"] for name in (METHOD,OTHERS[0]))
    assert (x["wins"],y["wins"],x["miss"],y["miss"])==(1877,1666,4,4)
    assert x["actions"]-y["actions"]==-1297 and x["with_reset_actions"]-y["with_reset_actions"]==-90
    return dict(description="Retrospective mix of four development samples and one test. No independent pooled claim.",
                calibration_timing_source="language",resources=result)


def replay(directory=None, ledger=HERE / "ground.npz"):
    engine = base(directory)
    with np.load(ledger, allow_pickle=False) as z:
        source = {k: z[k] for k in z.files}
    panels = unpack(engine, source)
    result = {tag: study(engine, panels, tag, source) for tag in panels if tag != "cal"}
    report=dict(primary=METHOD, comparator=OTHERS[0], calibration_n=len(panels["cal"]["part"]),
                seed=engine.SEED, room_resamples=engine.DRAWS, splits=result)
    if "language" in result:
        report["retrospective"]=shared_calibration(result, engine)
    return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="Directory holding the progress ledger.npz and replay.py")
    parser.add_argument("--ledger", type=Path, default=HERE / "ground.npz")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = replay(args.base, args.ledger)
    text = json.dumps(report, allow_nan=False, separators=(",", ":"))
    if args.output:
        args.output.write_text(text + "\n", encoding="utf8")
        for name, group in report["splits"].items():
            r = group["policies"][METHOD]
            print(name, r["wins"], "/", r["n"], "wins,", r["miss"], "/", r["marginal_n"],
                  "losses,", group["vetoed"], "vetoes")
    else:
        print(text)
