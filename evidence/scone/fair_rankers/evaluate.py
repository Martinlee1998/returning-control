"""Replay the conditional block randomization on stored rankings; only NumPy is needed."""
import argparse
import bisect
import json
import math
import sys
from pathlib import Path

import numpy as np
from project import SEEDS, partition, read_gz, write_gz

CANDIDATES = ("raw", "failure", "rescue")
POLICIES = ("permanent", "reentry")
REPS = 10_000
FIELDS = ("calls4", "calls5", "target_calls", "target_wins", "misses", "recoveries",
          "reentries", "formal_calls", "formal_reference", "target_reference",
          "full_calls", "full_wins", "envelope_misses")


def billing(records, train):
    rows = [r for r in records if r["block"] in train]
    risk = [r for r in rows if "risk" in r["entries"]]
    assert len(risk) == len(train)
    cost = lambda index: sum(r["xs"][index] is not None for r in rows)
    reference = sum(int(r["xs"][0] is not None) + int(r["xs"][2] is not None) for r in risk)
    extra = sum(r["xs"][1] is not None and r["tracks"][0] != r["tracks"][1] for r in rows)
    return dict(training_blocks=len(train), training_tasks=len(rows),
                training_extra_initial=len(rows) - len(risk), training_fourth=cost(0),
                training_reference_fifth=cost(2), training_distinct_fifth=extra,
                training_later_calls=cost(0) + cost(2) + extra,
                training_risk_reference_later=reference)


def make_masks(fixed, n, reps):
    rng = np.random.default_rng(20261116041)
    masks = np.zeros((reps + 1, n), dtype=bool)
    masks[0, fixed] = True
    for i in range(1, len(masks)):
        masks[i, rng.choice(n, 400, replace=False)] = True
    assert np.all(masks.sum(axis=1) == 400)
    return masks


def counts(nodes, hits, policy, cut):
    from replay_splits import ABSENT
    return4 = (nodes[:, 0] != ABSENT) & (nodes[:, 0] < cut)
    fourth = (nodes[:, 0] != ABSENT) & ~return4
    fifth_node = np.where(return4, nodes[:, 1], nodes[:, 2])
    fifth = (fifth_node != ABSENT) & (fifth_node >= cut)
    if policy == "permanent":
        fifth &= ~return4
    arm = (~return4).astype(np.int8) + 2 * fifth
    wins = hits[np.arange(len(hits)), arm]
    return fourth, fifth, wins, return4 & fifth


def check_fixed(rows, formal, target, policy, expected_cut, expected):
    from verify_factorial import nodes_and_curve
    curves = {r[2]: nodes_and_curve(r, policy) for r in rows}
    cut = sorted(curves[b][2] for b in formal)[1]
    assert cut == expected_cut
    def evaluate(bs):
        return sum((c[1][bisect.bisect_left(c[0], cut)] for b in bs for c in [curves[b]]), start=np.zeros(5))
    direct = evaluate(target)
    np.testing.assert_array_equal(direct, [expected[FIELDS.index(k)] for k in
                                  ("target_wins", "target_calls", "misses", "recoveries", "reentries")])
    assert sum(curves[b][3] for b in formal) == expected[FIELDS.index("formal_calls")]


def cell(rows, blocks, masks, policy, bill, background, trainwins):
    from replay_splits import ABSENT, branch_arrays
    from verify_factorial import INF, hash32
    nodes, hits, curves = branch_arrays(rows, blocks)
    onset, labels = curves[policy]
    ref = hits[:, 3]
    result = np.zeros((len(masks), len(FIELDS)), dtype=np.int32)
    basecost = 1468 + bill["training_extra_initial"] + bill["training_later_calls"]
    fixed_rows = None
    fixed_threshold = None
    for start in range(0, len(masks), 32):
        selection = masks[start:start + 32]
        target = ~selection
        cut = np.partition(np.where(selection, onset, ABSENT), 1, axis=1)[:, 1, None]
        fourth, fifth, success, entered = counts(nodes, hits, policy, cut)
        sums = lambda x: (x * target).sum(axis=1)
        c4, c5 = sums(fourth), sums(fifth)
        nw = sums(success)
        missing, gains = sums(ref > success), sums(ref < success)
        nr = sums(entered)
        formal_calls = (selection * labels).sum(axis=1)
        formal_y = (selection * ref).sum(axis=1)
        target_y = sums(ref)
        envelope = sums(onset < cut)
        assert np.all(missing <= envelope)
        assert np.all(np.sum((onset < cut) * selection, axis=1) <= 1)
        assert np.all(nw == target_y - missing + gains)
        result[start:start + len(selection)] = np.stack([c4, c5, c4+c5, nw, missing, gains,
            nr, formal_calls, formal_y, target_y, basecost + formal_calls + c4 + c5,
            background + trainwins + formal_y + nw, envelope], axis=1)
        if start == 0:
            column = target[0]
            fixed_threshold = int(cut[0, 0])
            fixed_rows = np.stack([fourth[0, column].astype(int) + fifth[0, column],
                success[0, column], (ref > success[0])[column]], axis=1)
    by_block = {r[2]: r for r in rows}
    keys = sorted({(score, hash32("bvi-sequential-return-node", b + "/" + key))
           for b, row in by_block.items() for score, key in
           zip(row[3], ("4", "5/" + row[4][0], "5/" + row[4][1])) if score is not None})
    fixed_key = INF if fixed_threshold == ABSENT else keys[fixed_threshold]
    check_fixed(rows, [b for i,b in enumerate(blocks) if masks[0,i]],
                [b for i,b in enumerate(blocks) if not masks[0,i]], policy, fixed_key, result[0])
    return result, fixed_rows, dict(score=fixed_key[0] if math.isfinite(fixed_key[0]) else None,
                                   tie=fixed_key[1].hex(), eligible_node_rank=fixed_threshold+1)


def summarize(values):
    return dict(fixed=dict(zip(FIELDS, values[0].tolist())),
                draw_mean=dict(zip(FIELDS, values[1:].mean(axis=0).tolist())))


def delta(permanent, reentry):
    ix = {k:FIELDS.index(k) for k in FIELDS}
    a = permanent - reentry
    return np.stack([a[:,ix["target_calls"]], a[:,ix["full_calls"]], -a[:,ix["target_wins"]],
                     -a[:,ix["misses"]], -a[:,ix["formal_calls"]]], axis=1)


DIFF = ("target_calls_saved","full_calls_saved","wins_gained","additional_misses","additional_formal_calls")


def differences(data):
    return {key: dict(fixed=float(x[0]), mean=float(x[1:].mean()),
                      q10_median_q90=np.quantile(x[1:], [.1,.5,.9]).tolist(),
                      mcse=float(x[1:].std(ddof=1)/math.sqrt(len(x)-1)),
                      negative_tie_positive=[int((x[1:]<0).sum()),int((x[1:]==0).sum()),int((x[1:]>0).sum())])
            for key, x in zip(DIFF, data.T)}


def paired_boot(fixed, boot, extra):
    a, b = fixed
    d = b-a
    d[:,0] *= -1
    total = np.einsum("nb,bm->nm", boot, d)
    lo, hi = np.quantile(total, [.025,.975], axis=0)
    return dict(target_calls_saved=[lo[0], hi[0]], full_calls_saved=[lo[0]-extra,hi[0]-extra],
                wins_gained=[lo[1],hi[1]], additional_misses=[lo[2],hi[2]])


def run(source, features, ranking, reps):
    data, projected, rankings = read_gz(source), read_gz(features), read_gz(ranking)
    blocks = sorted(r[2] for r in data["paths"][SEEDS[0]]["risk"])
    train, formal, deploy = partition(blocks)
    training = set(train)
    test = sorted(set(formal) | set(deploy))
    assert len(test) == 1134 and len(blocks) == 1468 and not training.intersection(test)
    masks = make_masks([test.index(b) for b in formal], len(test), reps)
    boot_rng = np.random.default_rng(20261116042)
    # Repeated blocks count multiple times and both fits always draw the same block.
    boot = np.vstack([np.bincount(boot_rng.integers(734, size=734), minlength=734) for _ in range(10_000)]).astype(np.int16)
    c, fixed = {}, {}
    summary = dict(draws=reps, cutoff_rank=2, bound=2/401, training_blocks=334,
            formal_blocks=400, deployment_blocks=734, billing={}, score_selection={}, fixed_cutoffs={}, absolute={},
            paired={}, fixed_bootstrap_95={}, joint_events={}, raw_without_training_bank={})
    for seed in SEEDS:
        allrows = data["paths"][seed]["risk"]
        by = {r[2]:r for r in allrows}
        assert set(by) == set(blocks)
        records = projected["fits"][seed]
        fits = rankings["fits"][seed]
        assert all("training_hits" not in r for r in records if r["block"] in test)
        assert set(fits["scores"]) == set(test)
        chosen = {(r[0],r[1]) for r in allrows}
        bg = sum(r[4] for r in data["tasks"][seed] if (r[0],r[1]) not in chosen)
        trainwins = sum(by[b][5][3] for b in train)
        bill = billing(records, training)
        summary["billing"][seed] = dict(**bill, training_reference_wins=trainwins, background_wins=bg)
        summary["score_selection"][seed] = {k:v for k,v in fits.items() if k != "scores"}
        summary["fixed_cutoffs"][seed] = {}
        for candidate in CANDIDATES:
            rows = []
            for b in test:
                item = by[b].copy()
                item[3] = fits["scores"][b][candidate]
                if candidate == "raw":
                    assert item == by[b]
                rows.append(item)
            for p in POLICIES:
                key = seed,candidate,p
                c[key], fixed[key], cut = cell(rows,test,masks,p,bill,bg,trainwins)
                summary["fixed_cutoffs"][seed][candidate+"/"+p] = cut
        for p in POLICIES:
            choice = fits["selected"][p]
            c[seed,"selected",p] = c[seed,choice,p]
            fixed[seed,"selected",p] = fixed[seed,choice,p]
            discount = (bill["training_extra_initial"] + bill["training_later_calls"] - bill["training_risk_reference_later"])
            raw = c[seed,"raw",p][:,FIELDS.index("full_calls")] - discount
            summary["raw_without_training_bank"][seed+"/"+p] = dict(deduction=discount,
                      fixed=int(raw[0]), draw_mean=float(raw[1:].mean()))
    samples = {}
    for name in (*CANDIDATES, "selected"):
        favored = []
        risk_pass = []
        for seed in (*SEEDS, "equal_mean"):
            if seed == "equal_mean":
                for p in POLICIES:
                    c[seed,name,p] = np.mean([c[s,name,p] for s in SEEDS], axis=0)
                    fixed[seed,name,p] = np.mean([fixed[s,name,p] for s in SEEDS], axis=0)
            v = [c[seed,name,p] for p in POLICIES]
            for p, vals in zip(POLICIES,v):
                summary["absolute"][seed+"/"+name+"/"+p] = summarize(vals)
            key = seed+"/"+name
            a = delta(*v)
            summary["paired"][key] = differences(a)
            summary["fixed_bootstrap_95"][key] = paired_boot([fixed[seed,name,p].astype(float) for p in POLICIES],boot,a[0,-1])
            if seed in SEEDS:
                favored.append((a[1:,1]>=0) & (a[1:,2]>=0))
                risk_pass.append(v[1][1:,FIELDS.index("misses")] <= 3)
                samples[seed+"_"+name] = a.astype(np.int16)
        both = np.all(favored, axis=0)
        summary["joint_events"][name] = dict(both_fits_no_worse_on_full_calls_and_wins=int(both.sum()),
                       same_plus_both_reentry_miss_counts_at_most_three=int((both & np.all(risk_pass,axis=0)).sum()),
                       each_fit_no_worse=[int(x.sum()) for x in favored],
                       each_fit_reentry_miss_limit=[int(x.sum()) for x in risk_pass])
    return summary, samples


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--scone", type=Path, default=Path(__file__).resolve().parent.parent)
    cli.add_argument("--features", type=Path, default=Path(__file__).resolve().parent/"features.json.gz")
    cli.add_argument("--rankings", type=Path, default=Path(__file__).resolve().parent/"rankings.json.gz")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--samples", type=Path)
    cli.add_argument("--verify", type=Path)
    a = cli.parse_args()
    sys.path.insert(0,str(a.scone.resolve()))
    report, samples = run(a.scone/"scone_numeric.json.gz",a.features,a.rankings,REPS)
    if a.output:
        a.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",encoding="utf8")
    if a.samples:
        np.savez_compressed(a.samples,**samples)
    if a.verify:
        assert report == json.loads(a.verify.read_text(encoding="utf8"))
    for name in (*CANDIDATES,"selected"):
        for seed in (*SEEDS,"equal_mean"):
            row=report["paired"][seed+"/"+name]
            print(name,seed,[(k, round(row[k]["fixed"],3),round(row[k]["mean"],3)) for k in DIFF])
