"""Replay both SCONE enrollment and return rules from the accompanying numeric records."""

import argparse
import csv
import io
import bisect
import gzip
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DOMAINS = ("alchemy", "scene", "tangram")
SEEDS = ("181119", "181120")
ENTRIES = ("risk", "uniform")
POLICIES = ("permanent", "reentry")
CELLS = [(e, p) for e in ENTRIES for p in POLICIES]
INF = (math.inf, b"")
COEF = {
    "entry_given_permanent": [1, 0, -1, 0],
    "entry_given_reentry": [0, 1, 0, -1],
    "return_given_risk": [-1, 1, 0, 0],
    "return_given_random": [0, 0, -1, 1],
    "entry_main_average": [0.5, 0.5, -0.5, -0.5],
    "return_main_average": [-0.5, 0.5, -0.5, 0.5],
    "interaction": [-1, 1, 1, -1],
}


def hash8(tag, key):
    return hashlib.blake2s(f"61981/{tag}/{key}".encode(), digest_size=8).digest()


def hash32(tag, key):
    return hashlib.sha256(f"{tag}/{key}".encode()).digest()


def nodes_and_curve(row, policy):
    domain, rid, b, scores, tracks, wins = row
    names = ["4", "5/" + tracks[0], "5/" + tracks[1]]
    keys = [
        (score, hash32("bvi-sequential-return-node", b + "/" + node)) if score is not None else INF
        for score, node in zip(scores, names)
    ]
    events = sorted(set(keys) - {INF})

    def evaluate(crossed):
        handback = keys[0] != INF and keys[0] <= crossed
        last = keys[1] if handback else keys[2]
        use5 = last != INF and last > crossed and (policy == "reentry" or not handback)
        pay4 = not handback and keys[0] != INF
        win = wins[int(not handback) + 2 * int(use5)]
        return np.array(
            [
                win,
                int(pay4) + int(use5),
                int(wins[3] > win),
                int(win > wins[3]),
                int(handback and use5),
            ]
        )

    states = [evaluate((-math.inf, b""))] + [evaluate(x) for x in events]
    first = next((e for e, z in zip(events, states[1:]) if z[2]), INF)
    cal_cost = int(keys[0] != INF) + int(keys[2] != INF)
    if policy == "reentry" and tracks[0] != tracks[1] and keys[1] != INF and keys[0] < keys[1]:
        cal_cost += 1
    return events, states, first, cal_cost


@lru_cache(None)
def prob_crossed(total, lower, draw, rank):
    return sum(
        math.comb(lower, j) * math.comb(total - lower, draw - j)
        for j in range(min(lower + 1, rank))
        if 0 <= draw - j <= total - lower
    ) / math.comb(total, draw)


def recover_rosters(rows):
    by = {}
    groups = set()
    roster = {e: {} for e in ENTRIES}
    for d in DOMAINS:
        source = sorted(
            (r for r in rows if r[0] == d),
            key=lambda r: (hash8("holdout-block-order", d + "/" + r[1]), r[1]),
        )
        for i in range(0, len(source), 4):
            block = f"{d}/block-{i // 4:04d}"
            rr = source[i : i + 4]
            assert all(r[3] == block for r in rr)
            for r in rr:
                assert r[2] not in groups
                groups.add(r[2])
            by[block] = rr
            if len(rr) < 4:
                continue
            eligible = [r for r in rr if r[5] is not None]
            assert eligible
            roster["risk"][block] = min(eligible, key=lambda r: (-r[5], r[1]))[1]
            roster["uniform"][block] = min(
                eligible, key=lambda r: (hash8("holdout-block-uniform", d + "/" + r[1]), r[1])
            )[1]
    return by, roster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference-dir", type=Path, help="Optional original joint_entry_return folder to check"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--export-ranks",
        type=Path,
        help="Write a derived gzip CSV with explicit ranks, costs and baselines",
    )
    args = parser.parse_args()
    rank_rows = []
    data = json.loads(gzip.decompress((HERE / "scone_numeric.json.gz").read_bytes()))
    blocks = {}
    source_identity = None
    result = {"per_seed": {}}
    domain_by_block = {}
    for s in SEEDS:
        rows = data["tasks"][s]
        members, rosters = recover_rosters(rows)
        assert len(rows) == 5877 and len(rosters["risk"]) == 1468
        identity = sorted((d, rid, g, b) for d, rid, g, b, _, _ in rows)
        if source_identity is not None:
            assert identity == source_identity
        source_identity = identity
        all_blocks = set(rosters["risk"])
        cal = set(
            sorted(all_blocks, key=lambda b: hash32("bvi-calibrated-return-fold-20261111", b))[:734]
        )
        target = all_blocks - cal
        tails = {b for b, rr in members.items() if len(rr) < 4}
        domain_by_block.update({b: rr[0][0] for b, rr in members.items()})
        base = {(d, rid): cpu for d, rid, _, _, cpu, _ in rows}
        seed_out = result["per_seed"][s] = {
            "entry_roster_shared_blocks": sum(
                rosters["risk"][b] == rosters["uniform"][b] for b in all_blocks
            ),
            "cells": {},
        }
        for entry in ENTRIES:
            records = {r[2]: r for r in data["paths"][s][entry]}
            assert {b: r[1] for b, r in records.items()} == rosters[entry]
            background = sum(
                sum(r[4] for r in rr if b in tails or r[1] != rosters[entry].get(b))
                for b, rr in members.items()
            )
            nodes = sorted(
                {node for r in records.values() for node in nodes_and_curve(r, "reentry")[0]}
            )
            if args.export_ranks:
                positions = {key: i + 1 for i, key in enumerate(nodes)}
                for b, r in sorted(records.items()):
                    d, rid, _, scores, tracks, wins = r
                    node_names = ["4", "5/" + tracks[0], "5/" + tracks[1]]
                    ranks = [
                        positions[(v, hash32("bvi-sequential-return-node", b + "/" + nm))]
                        if v is not None
                        else ""
                        for v, nm in zip(scores, node_names)
                    ]
                    rc = {
                        "seed": s,
                        "entry": entry,
                        "domain": d,
                        "block": b,
                        "selected_id": rid,
                        "calibration": int(b in cal),
                        "selected_unaided_all5": base[d, rid],
                        "block_unaided_all5": sum(rr[4] for rr in members[b]),
                        "same_successor": int(tracks[0] == tracks[1]),
                    }
                    for nm, rank in zip(("4", "5_base", "5_paid"), ranks):
                        rc["rank_" + nm] = rank
                    for ix, nm in enumerate(("none", "four", "five", "both")):
                        rc[nm + "_all5"] = wins[ix]
                        rc[nm + "_calls4"] = int(bool(ix % 2) and scores[0] is not None)
                        rc[nm + "_calls5"] = int(ix >= 2 and scores[1 + ix % 2] is not None)
                    rank_rows.append(rc)
            for policy in POLICIES:
                curves = {b: nodes_and_curve(r, policy) for b, r in records.items()}
                onsets = sorted(z[2] for z in curves.values())
                n = len(cal)
                N = len(all_blocks)
                k = math.floor(0.005 * (n + 1))
                cut = sorted(curves[b][2] for b in cal)[k - 1]
                logical_cal_cost = sum(z[3] for z in curves.values()) * n / N
                expected = np.zeros(5)
                ref_success = 0
                ledger = {}
                cal_all5 = 0
                cal_calls = 0
                for b, r in records.items():
                    d, rid, *_ = r
                    # A different enrolled ID changes exactly which one of these four cpu outcomes is removed.
                    selected_unassisted = base[d, rid]
                    other_three = sum(row[4] for row in members[b] if row[1] != rid)
                    assert selected_unassisted + other_three == sum(row[4] for row in members[b])
                    events, states, first, label_cost = curves[b]
                    fixed = states[bisect.bisect_left(events, cut)]
                    if b in cal:
                        cal_all5 += other_three + states[0][0]
                        cal_calls += label_cost
                    else:
                        ledger[b] = [other_three + fixed[0], fixed[1]]
                    weights = [
                        prob_crossed(N - 1, bisect.bisect_right(onsets, x) - int(first <= x), n, k)
                        for x in events
                    ]
                    vv = states[0].astype(float)
                    for w, a, prev in zip(weights, states[1:], states):
                        vv += w * (a - prev)
                    expected += vv * (1 - n / N)
                    ref_success += states[0][0] * n / N
                for b in tails:
                    ledger[b] = [sum(row[4] for row in members[b]), 0]
                blocks[s, entry, policy] = ledger
                fixed = np.sum(list(ledger.values()), axis=0)
                seed_out["cells"][entry + "/" + policy] = dict(
                    cutoff_rank=bisect.bisect_left(nodes, cut) + 1,
                    calibration_rank=k,
                    cutoff_public_score=cut[0],
                    fixed_deployment_successes=int(fixed[0]),
                    fixed_later_calls=int(fixed[1]),
                    fixed_calibration_later_calls=int(cal_calls),
                    fixed_calibration_successes=int(cal_all5),
                    expected_whole_calls=N + logical_cal_cost + expected[1],
                    expected_whole_successes=background + ref_success + expected[0],
                    expected_calibration_later_calls=logical_cal_cost,
                    expected_deployment_later_calls=expected[1],
                    expected_consulted_successes=expected[0],
                    expected_misses=expected[2],
                    expected_gains=expected[3],
                    expected_reentries=expected[4],
                    background_successes=int(background),
                    reference_calibration_successes=ref_success,
                )

    result["fixed"] = {}
    rng = np.random.default_rng(181122)
    for group in ["pooled", *DOMAINS]:
        keys = sorted(b for b in target if group == "pooled" or domain_by_block[b] == group)
        tail_keys = sorted(b for b in tails if group == "pooled" or domain_by_block[b] == group)
        den = 4 * len(keys) + sum(len(members[b]) for b in tail_keys)
        weights = lambda b: np.array(
            [np.mean([blocks[s, e, p][b] for s in SEEDS], axis=0) for e, p in CELLS]
        )
        arr = np.stack([weights(b) for b in keys])
        obs = arr.sum(axis=0) + sum(weights(b) for b in tail_keys)
        out = result["fixed"][group] = {
            "N": den,
            "cells": {
                "/".join(c): {"successes": y[0], "later_calls": y[1]} for c, y in zip(CELLS, obs)
            },
            "effects": {},
        }
        resamples = np.zeros((10000, 4, 2))
        for d in sorted({domain_by_block[b] for b in keys}):
            stratum = arr[[domain_by_block[b] == d for b in keys]].reshape(-1, 8)
            unique, count = np.unique(stratum, axis=0, return_counts=True)
            draws = rng.multinomial(len(stratum), count / len(stratum), 10000)
            resamples += (draws @ unique).reshape(-1, 4, 2)
        for effect, c in COEF.items():
            point = np.array(c) @ obs
            ci = np.quantile(np.einsum("j,rjk->rk", c, resamples), [0.025, 0.975], axis=0)
            out["effects"][effect] = dict(
                success_difference=point[0],
                later_calls_difference=point[1],
                success_pp=100 * point[0] / den,
                ci95_success_pp=(100 * ci[:, 0] / den).tolist(),
                ci95_calls=ci[:, 1].tolist(),
            )
    if args.reference_dir:
        ref_fixed = json.loads(
            (args.reference_dir / "FIXED_SPLIT_PAIRED.json").read_text(encoding="utf8")
        )
        ref_expect = json.loads(
            (args.reference_dir / "JOINT_STATS.json").read_text(encoding="utf8")
        )["panels"]
        for group, v in result["fixed"].items():
            for name, cell in v["cells"].items():
                x = ref_fixed["cells"][group][name.replace("uniform", "random")]
                assert (
                    cell["successes"] == x["target_all5"]
                    and cell["later_calls"] == x["target_additional_calls"]
                )
            for name, ef in v["effects"].items():
                x = ref_fixed["effects"][group][name]
                assert np.allclose(ef["ci95_success_pp"], x["ci95_target_all5_rate_pp"])
                assert np.allclose(ef["ci95_calls"], x["ci95_target_additional_calls"])
        for s, sv in result["per_seed"].items():
            for name, c in sv["cells"].items():
                remote_name = name.replace("uniform", "random")
                x = ref_expect[s]["groups"]["pooled"]["cells"][remote_name.replace("/", "_")]
                assert (
                    c["cutoff_rank"]
                    == ref_fixed["thresholds"][s + "/" + remote_name]["threshold_rank"]
                )
                for generated, stored in [
                    ("expected_whole_calls", "whole_calls"),
                    ("expected_whole_successes", "all5"),
                    ("expected_calibration_later_calls", "calibration_calls"),
                    ("expected_deployment_later_calls", "target_calls"),
                    ("expected_consulted_successes", "target_all5"),
                    ("expected_misses", "target_missed"),
                    ("expected_reentries", "target_reentries"),
                ]:
                    assert np.isclose(c[generated], x[stored], rtol=0, atol=1e-8), (
                        generated,
                        c[generated],
                        x[stored],
                    )
        result["reference_checks"] = (
            "Passed all 8 cutoff ranks; 8 expected component sets; 16 fixed domain and pooled cells; all 28 paired domain and pooled bootstrap effect intervals."
        )
    if args.export_ranks:
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=list(rank_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rank_rows)
        args.export_ranks.write_bytes(gzip.compress(buf.getvalue().encode("utf8"), mtime=0))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(args.output)
    for s in SEEDS:
        print(s, result["per_seed"][s]["entry_roster_shared_blocks"])
    print(result["fixed"]["pooled"])


if __name__ == "__main__":
    main()
