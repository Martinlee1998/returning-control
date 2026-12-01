"""Independent finite-pool audit using the compact numerical task and trajectory ledgers."""

import argparse
import bisect
import gzip
import hashlib
import json
import math
from itertools import combinations, combinations_with_replacement
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parent
SEEDS = ("181119", "181120")
ENTRIES = ("risk", "uniform")
N = 1468
INF = 10**8
REPS = 20000


def comb(n, k):
    return math.comb(n, k) if 0 <= k <= n else 0


def hashname(tag, name):
    return hashlib.sha256(f"{tag}/{name}".encode()).digest()


class Pool:
    def __init__(self, rows, maps=None):
        rows = sorted(rows, key=lambda row: row[2])
        self.names = [row[2] for row in rows]
        self.domain = np.array([row[0] for row in rows])
        keys = []
        for domain, _, block, scores, tracks, wins in rows:
            names = ["4", "5/" + tracks[0], "5/" + tracks[1]]
            triple = []
            for x, name in zip(scores, names):
                if x is not None and maps:
                    x = bisect.bisect_right(maps[domain], x) / len(maps[domain])
                key = (
                    None
                    if x is None
                    else (x, hashname("bvi-sequential-return-node", block + "/" + name))
                )
                triple.append(key)
            keys.append(triple)
        ordered = sorted({k for triple in keys for k in triple if k is not None})
        ranks = {key: ix + 1 for ix, key in enumerate(ordered)}
        self.four, self.base, self.paid = np.array(
            [[ranks.get(key, INF) for key in triple] for triple in keys]
        ).T
        self.y = np.array([row[5] for row in rows], dtype=np.int8)
        same = np.array([row[4][0] == row[4][1] for row in rows])
        assert np.all(self.base[same] == self.paid[same])
        self.extra = ((~same) & (self.base < INF) & (self.base > self.four)).astype(int)
        self.normal = (self.four < INF).astype(int) + (self.paid < INF)
        events = np.sort(np.stack([self.four, self.base, self.paid]), axis=0)
        self.b = []
        self.reversals = []
        for reentry in (False, True):
            onset = np.full(N, INF)
            reversal = np.zeros(N, dtype=bool)
            for e in events:
                cutoff = np.minimum(e + 1, INF)
                outcome = self.state(cutoff, reentry)[0]
                loss = (self.y[:, 3] == 1) & (outcome == 0)
                reversal |= (onset < INF) & ~loss
                onset = np.where(loss & (onset == INF), e, onset)
            self.b.append(onset)
            self.reversals.append(int(reversal.sum()))

    def state(self, cutoff, reentry, subset=None):
        if subset is None:
            subset = np.arange(N)
        r4 = self.four[subset]
        release = r4 < cutoff
        r5 = np.where(release, self.base[subset], self.paid[subset])
        call5 = (r5 < INF) & (r5 >= cutoff) & (reentry | ~release)
        call4 = (r4 < INF) & ~release
        arm = (~release).astype(int) + 2 * call5
        success = self.y[subset, arm]
        calls = call4.astype(int) + call5
        misses = (self.y[subset, 3] > success).astype(int)
        gains = (self.y[subset, 3] < success).astype(int)
        return success, calls, misses, gains, (release & call5).astype(int)

    def exact(self, n, reentry, k=None):
        # Condition on which block supplies the kth calibration onset. Given that
        # block, the other calibration labels are simple samples from the smaller
        # and larger onset strata, of sizes k-1 and n-k respectively.
        k = (n + 1) // 200 if k is None else k
        target = N - n
        b = self.b[int(reentry)]
        finite = np.sort(b[b < INF])
        assert len(np.unique(finite)) == len(finite)
        z = np.zeros(5)
        mass = 0.0
        for j, cut in enumerate(finite, start=1):
            p = comb(j - 1, k - 1) * comb(N - j, n - k) / comb(N, n)
            if p == 0:
                continue
            prob_target = np.where(b > cut, 1 - (n - k) / (N - j), 0.0)
            if j > 1:
                prob_target[b < cut] = 1 - (k - 1) / (j - 1)
            assert np.isclose(prob_target.sum(), target)
            z += p * (np.stack(self.state(cut, reentry)) @ prob_target)
            mass += p
        finite_count = len(finite)
        for h in range(k):
            p = comb(finite_count, h) * comb(N - finite_count, n - h) / comb(N, n)
            if p == 0:
                continue
            prob_target = np.where(
                b < INF, 1 - h / finite_count, 1 - (n - h) / (N - finite_count)
            )
            z += p * (np.stack(self.state(INF, reentry)) @ prob_target)
            mass += p
        assert abs(mass - 1) < 1e-12
        y, calls, misses, gains, reopened = z
        assert misses / target <= k / (n + 1) + 1e-12
        return {
            "target_success": y,
            "target_followup_calls": calls,
            "target_misses": misses,
            "target_gains": gains,
            "reentries": reopened,
            "calibration_calls": float(n * (self.normal + reentry * self.extra).mean()),
        }


def exact_economics(per_seed, n):
    target = N - n
    deltas = []
    for cells in per_seed:
        p, r = cells
        deltas.append(
            [
                r["calibration_calls"] - p["calibration_calls"],
                p["target_followup_calls"] - r["target_followup_calls"],
                r["target_success"] - p["target_success"],
            ]
        )
    out = {}
    for name, (label, saved, wins) in zip(
        [*SEEDS, "mean"], [*deltas, np.mean(deltas, axis=0)]
    ):
        rate = saved / target
        be = math.ceil(label / rate) if rate > 0 else None
        out[name] = {
            "label": label,
            "deployment_saving": saved,
            "full_saving": saved - label,
            "saving_per_target": rate,
            "target_success_gain": wins,
            "crossover": be,
            "gain_at_crossover": wins * be / target if be is not None else None,
        }
    return out


def stats(x):
    return {
        "mean": float(x.mean()),
        "q10_q50_q90": np.quantile(x, [0.1, 0.5, 0.9]).tolist(),
        "less": int((x < 0).sum()),
        "equal": int((x == 0).sum()),
        "greater": int((x > 0).sum()),
    }


def randomization(pools, crossover):
    rng = np.random.default_rng(20261111)
    samples = {}
    n = 734
    k = 3
    for start in range(0, REPS, 100):
        draws = rng.permuted(
            np.broadcast_to(np.arange(N), (min(100, REPS - start), N)), axis=1
        )
        cal, deployment = draws[:, :n], draws[:, n:]
        for entry in ENTRIES:
            summary = {}
            for s in SEEDS:
                pool = pools[s, entry]
                cal_cost = pool.extra[cal].sum(axis=1)
                decisions = []
                for q in (0, 1):
                    cut = np.partition(pool.b[q][cal], k - 1, axis=1)[:, k - 1 : k]
                    decisions.append(pool.state(cut, bool(q), deployment))
                cost = decisions[0][1] - decisions[1][1]
                win = decisions[1][0] - decisions[0][0]
                for m in (crossover[entry], N - n):
                    net = cost[:, :m].sum(axis=1) - cal_cost
                    # Store integer numerator so conditional ties are treated exactly.
                    expected = m * cost.sum(axis=1) - (N - n) * cal_cost
                    gain = win[:, :m].sum(axis=1)
                    summary[s, m] = np.stack([net, expected, gain], axis=1)
            for m in (crossover[entry], N - n):
                summary["mean", m] = (summary[SEEDS[0], m] + summary[SEEDS[1], m]) / 2
            for (s, m), values in summary.items():
                samples.setdefault(f"{entry}/{m}/{s}", []).append(values)
    out = {}
    for key, values in samples.items():
        net, expected, gain = np.concatenate(values).T
        out[key] = {
            "actual_net_calls_saved": stats(net),
            "conditional_expected_calls_saved": stats(expected / (N - n)),
            "completions_gained": stats(gain),
            "jointly_at_least_as_good": int(((net >= 0) & (gain >= 0)).sum()),
        }
    return out


def batch_bound(n, t, r, k):
    # More than r targets preceding the kth calibration draw iff at most k-1
    # calibration assignments in the first r+k positions of a tie-broken list.
    if k == 0:
        return 0.0
    return sum(comb(n, j) * comb(t, r + k - j) for j in range(k)) / comb(n + t, r + k)


def check_rank_proof():
    # Include tied finite losses, ties at infinity, and the consult-all branch.
    tests = 0
    population = 6
    for onsets in combinations_with_replacement([1, 2, 3, INF], population):
        for n in range(1, population):
            cohort = tuple(range(population))
            for k in range(n + 1):
                counts = []
                for sample in combinations(cohort, n):
                    rest = [i for i in cohort if i not in sample]
                    cutoff = sorted(onsets[i] for i in sample)[k - 1] if k else 0
                    counts.append(sum(onsets[i] < cutoff for i in rest))
                assert sum(counts) * (n + 1) <= k * (population - n) * len(counts)
                tests += 1
    return tests


def transfer(pool, cal, dom):
    source = cal & (pool.domain != dom)
    own = cal & (pool.domain == dom)
    test = np.flatnonzero(~cal & (pool.domain == dom))
    n, M = int(own.sum()), int(source.sum())
    k = (n + 1) // 200
    results = {}
    for reentry in (False, True):
        b = pool.b[int(reentry)]
        local = int(np.sort(b[own])[k - 1]) if k else 0
        if k:
            finite = sorted(x for x in b[source] if x < INF)
            dist = [
                (val, comb(j - 1, k - 1) * comb(M - j, n - k) / comb(M, n))
                for j, val in enumerate(finite, 1)
            ]
            dist.append(
                (
                    INF,
                    sum(
                        comb(len(finite), h) * comb(M - len(finite), n - h) / comb(M, n)
                        for h in range(k)
                    ),
                )
            )
        else:
            dist = [(0, 1.0)]

        def values(cut, rule):
            return np.array([v.sum() for v in pool.state(cut, rule, test)[:3]])

        expected = sum(p * values(cut, reentry) for cut, p in dist if p)
        assert abs(sum(p for cut, p in dist) - 1) < 1e-12
        results["reentry" if reentry else "permanent"] = {
            "n": n,
            "target": len(test),
            "rank": k,
            "local_success_calls_misses": values(local, reentry).tolist(),
            "transfer_success_calls_misses": expected.tolist(),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Directory containing freshly generated factorial_audit.json and cost_results.json",
    )
    work = parser.parse_args().work_dir
    data = json.loads(gzip.decompress((WORK / "scone_numeric.json.gz").read_bytes()))
    primary = json.loads((work / "factorial_audit.json").read_text(encoding="utf8"))
    sizes = json.loads((work / "cost_results.json").read_text(encoding="utf8"))[
        "calibration_size"
    ]
    pools, exact, shift, levels = {}, {}, {}, {}
    for s in SEEDS:
        for entry in ENTRIES:
            rows = data["paths"][s][entry]
            pool = pools[s, entry] = Pool(rows)
            for n in (367, 734, 1101):
                exact[s, entry, n] = [pool.exact(n, bool(p)) for p in (0, 1)]
                for i, policy in enumerate(("permanent", "reentry")):
                    result = exact[s, entry, n][i]
                    if n == 734:
                        previous = primary["per_seed"][s]["cells"][entry + "/" + policy]
                        for ours, theirs in [
                            (
                                "target_followup_calls",
                                "expected_deployment_later_calls",
                            ),
                            ("target_success", "expected_consulted_successes"),
                            ("target_misses", "expected_misses"),
                            ("reentries", "expected_reentries"),
                            ("calibration_calls", "expected_calibration_later_calls"),
                        ]:
                            assert abs(result[ours] - previous[theirs]) < 1e-8
                    if entry == "risk":
                        previous = sizes[s][str(n)][policy]
                        for ours, theirs in [
                            ("target_followup_calls", "later_calls"),
                            ("target_misses", "target_misses"),
                            ("calibration_calls", "label_calls"),
                            ("target_gains", "target_gains"),
                        ]:
                            assert abs(result[ours] - previous[theirs]) < 1e-8
            if entry != "risk":
                continue
            levels[s] = {
                str(k): {
                    "permanent": pool.exact(734, False, k),
                    "reentry": pool.exact(734, True, k),
                }
                for k in (1, 3, 7)
            }
            split = set(
                sorted(
                    pool.names,
                    key=lambda b: hashname("bvi-calibrated-return-fold-20261111", b),
                )[:734]
            )
            cal = np.array([b in split for b in pool.names])
            domains = sorted(set(pool.domain))
            maps = {
                d: sorted(
                    row[3][0]
                    for row in rows
                    if row[0] == d and row[2] in split and row[3][0] is not None
                )
                for d in domains
            }
            mapped = Pool(rows, maps)
            shift[s] = {
                d: {"raw": transfer(pool, cal, d), "cdf": transfer(mapped, cal, d)}
                for d in domains
            }
    assert all(p.names == next(iter(pools.values())).names for p in pools.values())
    economics = {
        e: {
            str(n): exact_economics([exact[s, e, n] for s in SEEDS], n)
            for n in (367, 734, 1101)
        }
        for e in ENTRIES
    }
    mc = randomization(
        pools, {e: economics[e]["734"]["mean"]["crossover"] for e in ENTRIES}
    )
    out = {
        "economics": economics,
        "operating_points_by_rank": levels,
        "shift": shift,
        "simulation_repetitions": REPS,
        "simulation": mc,
        "small_enumerated_rank_cases": check_rank_proof(),
        "worst_batch_overrun": {
            str(n): {str(k): batch_bound(n, N - n, (N - n) // 200, k) for k in range(4)}
            for n in (734, 978)
        },
        "trajectories": {
            f"{s}/{e}": {
                "extra_branches": int(p.extra.sum()),
                "extra_on_ref_success": int((p.extra * p.y[:, 3]).sum()),
                "reversal_counts": p.reversals,
                "finite_onsets": [int((b < INF).sum()) for b in p.b],
            }
            for (s, e), p in pools.items()
        },
    }
    (work / "calibration_checks.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
