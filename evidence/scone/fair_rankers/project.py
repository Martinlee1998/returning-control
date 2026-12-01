"""Project archived traces to online features; retain labels only for ranking-training blocks."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

DOMAINS = ("alchemy", "scene", "tangram")
SEEDS = ("181119", "181120")
NAMES = (
    "alchemy scene tangram log_listener_margin runner_up_probability log_instruction_words "
    "log_context_words cpu_action_words alternative_action_words cpu_overlap alternative_overlap "
    "same_action_verb stage4 stage5 paid3_changed abs_paid3_gap runner_up3 "
    "current_runner_up_minus_runner_up3 actual_expert4_changed"
).split()


def digest(tag, block):
    return hashlib.sha256((tag + "/" + block).encode()).digest()


def partition(blocks):
    order = sorted(blocks, key=lambda b: digest("bvi-calibrated-return-fold-20261111", b))
    train = sorted(order[:734], key=lambda b: digest("fair-rank-training-20261116", b))[:334]
    chosen = set(train)
    return sorted(train), sorted(set(order[:734]) - chosen), sorted(order[734:])


def lines(path):
    with path.open(encoding="utf8") as stream:
        return {r["id"]: r for r in map(json.loads, stream)}


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        return json.load(stream)


def write_gz(path, obj):
    payload = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
    path.write_bytes(gzip.compress(payload, mtime=0))


def features(domain, stage, fifth, t3changed, gap, risk3, actual_changed):
    sentence = stage["instruction"].lower().split()
    a, b = (stage[k].lower().split() for k in ("cpu", "alternative"))
    words = set(sentence)
    def overlap(action):
        return len(words.intersection(action)) / max(1, len(words.union(action)))
    x = [int(domain == d) for d in DOMAINS] + [
        math.log1p(max(0, stage["listener_margin"])), stage["risk"],
        math.log1p(len(sentence)), math.log1p(len(stage["context"].split())),
        len(a), len(b), overlap(a), overlap(b), int(a[:1] == b[:1]),
        int(not fifth), int(fifth), int(t3changed), abs(gap), risk3,
        stage["risk"] - risk3, int(actual_changed),
    ]
    assert len(x) == len(NAMES) and all(math.isfinite(v) for v in x)
    return x


def strict(arm, native, armname):
    if "strict_hits" in arm:
        return int(arm["strict_hits"][0])
    track = native["tracks"][native["early_track" if armname in ("early", "through") else "immediate_track"]]
    selected = track["candidates"][int(arm["changed5"])]
    executed = [v is not None for v in track["prefix_actions"]] + [selected["action"] is not None]
    assert len(executed) == len(selected["hits"]) == 5
    return int(all(a and b for a, b in zip(selected["hits"], executed)))


def project(archive, source):
    numeric = read_gz(archive)
    out = dict(schema=1, features=NAMES, fits={})
    for seed in SEEDS:
        paths = numeric["paths"][seed]
        tasks = {(r[0], r[1]): r for r in numeric["tasks"][seed]}
        train, formal, target = partition([r[2] for r in paths["risk"]])
        assert (len(train), len(formal), len(target)) == (334, 400, 734)
        training = set(train)
        groups = [{r[2] for r in tasks.values() if r[3] in set(side)} for side in (train, formal, target)]
        assert all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i))
        records = {}
        for d in DOMAINS:
            orig = source / "source_replication" / seed / d / "native"
            lattice = lines(orig / "lattice.jsonl")
            for entry, folder in (("risk", "reentry_replication"), ("uniform", "joint_entry_return")):
                run = source / folder / seed / d
                native = lines(run / "native.jsonl")
                decision = lines(orig / "decisions.jsonl" if entry == "risk" else run / "random_decisions.jsonl")
                episodes = lines(run / "episodes.jsonl")
                for domain, rid, block, public_scores, tracks, hits in paths[entry]:
                    if domain != d or (entry == "uniform" and block not in training):
                        continue
                    r = native[rid]
                    assert r["block_id"] == block and r["source_group"] == tasks[d, rid][2]
                    assert [r["immediate_track"], r["early_track"]] == tracks
                    lat = lattice[rid]["stages"]
                    changed = r["t3_changed"]
                    gap = decision[rid]["t3_gap"]
                    third = lat["t3"]["risk"]
                    assert third == tasks[d, rid][5]
                    xs = []
                    fourth = lat["t4r" if changed else "t4c"]
                    if r["t4_eligible"]:
                        xs.append(features(d, fourth, False, changed, gap, third, False))
                    else:
                        xs.append(None)
                    for k, track_name in enumerate(tracks):
                        node = r["tracks"][track_name]
                        actual = k == 1 and tracks[0] != tracks[1]
                        xs.append(features(d, node["stage"], True, changed, gap, third, actual) if node["eligible"] else None)
                    assert [None if x is None else x[4] for x in xs] == public_scores
                    if tracks[0] == tracks[1]:
                        assert xs[1] == xs[2]
                    key = d + "/" + rid
                    item = dict(domain=d, rid=rid, group=r["source_group"], block=block, tracks=tracks, xs=xs)
                    # Only the training projection contains outcome labels. Check the
                    # strict all-five endpoint on these records against the parent archive.
                    if block in training:
                        arms = episodes[rid]["arms"]
                        success = [strict(arms[name], r, name) for name in ("immediate", "early", "late", "through")]
                        assert success == hits
                        item["training_hits"] = success
                    if key in records:
                        assert records[key][0] == item
                        records[key][1].append(entry)
                    else:
                        records[key] = [item, [entry]]
        out["fits"][seed] = [dict(**item, entries=entries) for _, (item, entries) in sorted(records.items())]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("source", type=Path, help="original results/deadline_20261118")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_gz(args.output, project(args.archive, args.source))
