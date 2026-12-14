"""Repeat the matched 291-task service comparison from the three numerical packages."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
POLICIES = dict(checked="GROUNDED/progress", broad="PANEL/broad", full="PANEL/progress",
                permissive="PANEL/progress_all", short="COMPACT/progress", unchecked="ADAPTIVE/progress")
STAGES = ("extension/translate/first", "extension/translate/review", "compact/extension")


def destination(path):
    if path is None:
        options = (HERE.parent / "destination_check", HERE.parents[1] / "alfworld_grounding_20261214/portable")
        path = next((p for p in options if (p / "ground.npz").is_file()), None)
    if path is None:
        raise FileNotFoundError("Specify the destination_check directory with --destination")
    spec = importlib.util.spec_from_file_location("destination_evidence", Path(path) / "replay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample(d, engine, source):
    panels = d.unpack(engine, source)
    study = d.study(engine, panels, "language", source)
    panel = panels["language"]
    paths = {}
    for key, name in POLICIES.items():
        mode, arm = name.split("/")
        j = d.KEEP.index(arm)
        if key == "checked":
            data, _ = d.apply(engine, panel, source["language_cues"], source["language_ns"])
        else:
            data = engine.choose(panel, mode)
        rows, selected = engine.deploy(data, "original", j, study["cutoffs"][name]["threshold"])
        totals = engine.summary(rows.sum(axis=0))
        assert totals == study["policies"][name]
        def steps(codes):
            return np.where(codes == 1, data["first"], np.where(codes == 2, 20, 0))
        summary = {k: totals[k] for k in ("wins", "miss", "qwen_calls", "flash_calls", "actions", "peak_nano")}
        paths[key] = rows[:, engine.FIELDS.index("wins")], steps(data["offer"][:, j]), steps(selected), summary
    return study, paths


def contrast(engine, y, x, rooms):
    group, counts, draws, denominator = engine.room_draws(rooms)
    net = np.bincount(group, weights=y - x)
    interval = np.quantile((draws @ net) / denominator, [.025, .975])
    return dict(n=len(x), room_count=len(counts), gain=int((y > x).sum()), loss=int((y < x).sum()),
                net=int(net.sum()), estimate=float(net.sum()/len(x)), interval95=interval.tolist())


def paired(engine, source, studies, before, after):
    ref = source["new_won"][:, 0, 0]
    valid = source["new_tier"] >= 0
    room = source["new_room"]
    assert (len(ref), ref.sum(), valid.sum(), ref[valid].sum()) == (291, 145, 263, 117)
    exposure = source["exposure"]
    assert exposure.shape == ref.shape and np.isin(exposure, [0, 1, 2, 3]).all()
    assert source["expert_counts"][0] > source["expert_counts"][1] > 0
    rare = (exposure & 2) != 0
    masks = dict(all=np.ones_like(valid), no_minor_fingerprint=~rare, minor_included=rare)
    for i, name in enumerate(("none", "A", "B", "A+B")):
        if (exposure == i).any():
            masks[name] = exposure == i
    by_policy = {}
    for key in POLICIES:
        x, y = before[key], after[key]
        by_policy[key] = dict(before=x[3], after=y[3], pair=contrast(engine, y[0], x[0], room),
                              offer_changes=int((x[1] != y[1]).sum()),
                              selection_changes=int((x[2] != y[2]).sum()))
    groups = {}
    for name, m in masks.items():
        block = dict(n=int(m.sum()), marginal=int(valid[m].sum()), conditional=int(ref[m & valid].sum()))
        for tag, sample_paths in (("original", before), ("repeat", after)):
            a, b = sample_paths["checked"][0][m], sample_paths["broad"][0][m]
            pair = contrast(engine, a, b, room[m])
            pair.update(checked=int(a.sum()), broad=int(b.sum()), checked_misses=int((a < ref[m]).sum()),
                        broad_misses=int((b < ref[m]).sum()))
            if name == "all":
                primary = studies[tag]["comparisons"][0]
                assert pair["net"] == primary["net"] and np.allclose(pair["interval95"], primary["interval95"])
            block[tag] = pair
        groups[name] = block
    old_gap = before["checked"][0] - before["broad"][0]
    gap = after["checked"][0] - after["broad"][0]
    flag = source["incident"]
    assert flag.shape == ref.shape and flag.dtype.kind == "b"
    count = int(flag.sum())
    net = int(gap[~flag].sum())
    lo = int((after["checked"][0][~flag] < ref[~flag]).sum())
    money = source["physical"]
    assert money.shape == (2, 2) and (money >= 0).all()
    assert (money.sum(axis=1) <= [5 * 10**9, 10**9]).all()
    service = {}
    for stage, same in zip(STAGES, source["identical"], strict=True):
        assert 0 <= same <= valid.sum()
        service[stage] = dict(previous={"A": dict(n=int(valid.sum()))}, repeated={"B": dict(n=int(valid.sum()))},
                              identical_requests=int(same))
    return dict(service=service, expert_calls=dict(zip(("A", "B"), map(int, source["expert_counts"]))),
                by_policy=by_policy, subgroups=groups, paired_gap_change=contrast(engine, gap, old_gap, room),
                physical=dict(settled_nano=int(money[:, 0].sum()), unresolved_max_nano=int(money[:, 1].sum())),
                affected_tasks=count, net_bounds=[net-count, net+count], loss_bounds=[lo, lo+int(ref[flag & valid].sum())])


def replay(base=None, directory=None, ledger=HERE / "service.npz"):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    d = destination(directory)
    engine = d.base(base)
    with np.load(d.HERE / "ground.npz", allow_pickle=False) as z:
        old = {k: z[k] for k in z.files if k.startswith(("new_", "language_")) or k in ("cut", "cal_cues")}
    with np.load(ledger, allow_pickle=False) as z:
        new = {k: z[k] for k in z.files}
    new["cal_cues"] = old["cal_cues"]
    # The translator is the only service being repeated. Compare in roster order.
    for k in ("cut", "new_part", "new_room", "new_family", "new_source", "new_new_parent",
              "new_certified", "new_tier", "new_score", "new_first"):
        assert np.array_equal(old[k], new[k]), k
    for k in ("new_usage", "new_won"):
        assert np.array_equal(old[k][:, :, 0], new[k][:, :, 0]), k
    studies = {}
    studies["original"], before = sample(d, engine, old)
    studies["repeat"], after = sample(d, engine, new)
    assert studies["original"]["cutoffs"] == studies["repeat"]["cutoffs"]
    results = paired(engine, new, studies, before, after)
    results.update(splits=studies, seed=engine.SEED, room_resamples=engine.DRAWS)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="Progress directory with replay.py and ledger.npz")
    parser.add_argument("--destination", type=Path, help="Destination directory with replay.py and ground.npz")
    parser.add_argument("--ledger", type=Path, default=HERE / "service.npz")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = replay(args.base, args.destination, args.ledger)
    text = json.dumps(result, allow_nan=False, separators=(",", ":"))
    if args.output:
        args.output.write_text(text + "\n", encoding="utf8")
        print(result["subgroups"]["all"], result["paired_gap_change"], result["physical"])
    else:
        print(text)
