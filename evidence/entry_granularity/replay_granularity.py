"""Exact nested SCONE entry allocations with immediate listener return."""
import argparse
import gzip
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

SCONE = Path(__file__).resolve().parents[1] / "scone"
BANK = SCONE / "uniform_entry"
QUOTA = {"alchemy": 376, "scene": 560, "tangram": 532}
FIELDS = ("calls", "rescues", "spoils", "archived_full_suffix_recipients")


@dataclass(frozen=True)
class Recipient:
    task: str
    risk: float | None
    change: int
    full_suffix: bool

    def counts(self):
        return (1, int(self.change > 0), int(self.change < 0), int(self.full_suffix))


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def collect(seed, numeric, traces):
    rows = {(r["domain"], r["task"]): r for r in traces}
    covered = {(r[0], r[1]) for choice in ("risk", "uniform")
               for r in numeric["paths"][seed][choice]}
    assert len(rows) == len(traces) == len(numeric["tasks"][seed]) == 5877
    groups = defaultdict(list)
    for d, rid, _, block, cpu, risk in numeric["tasks"][seed]:
        row = rows[d, rid]
        assert (row["block"], row["cpu"]) == (block, cpu)
        groups[block].append((row, risk))
    by_domain = {}
    for domain, quota in QUOTA.items():
        parents, leftovers = [], []
        unaided, eligible_tasks, suffix_tasks, tasks = 0, 0, 0, 0
        for block, records in sorted(groups.items()):
            if not block.startswith(domain + "/"):
                continue
            tasks += len(records)
            unaided += sum(r["cpu"] for r, _ in records)
            members = []
            assert set(r["domain"] for r, _ in records) == {domain}
            for row, risk in sorted(records, key=lambda pair: pair[0]["task"]):
                eligible = len(records) == 4 and risk is not None
                assert row["eligible"] == eligible
                assert row["cpu"] in (0, 1) and row["alternative"] in (0, 1)
                if eligible:
                    assert math.isfinite(risk) and math.isfinite(row["gap"])
                    outcome = row["alternative"] if row["gap"] > 0.25 else row["cpu"]
                    assert outcome == row["outcome"]
                    full_suffix = (domain, row["task"]) in covered
                    members.append(Recipient(row["task"], risk, outcome - row["cpu"], full_suffix))
                    eligible_tasks += 1
                    suffix_tasks += full_suffix
                else:
                    assert row["gap"] is None and not row["risk"] and not row["fixed"]
                    members.append(Recipient(row["task"], None, 0, False))
            if len(members) == 4:
                highest = sorted((r for r in members if r.risk is not None), key=risk_key)[0]
                assert [r["task"] for r, _ in records if r["risk"]] == [highest.task]
                parents.append((block, members))
            else:
                leftovers.extend(r.task for r in members)
        assert len(parents) == quota and len(parents) % 2 == 0
        assert tasks == 4 * quota + len(leftovers)
        by_domain[domain] = {
            "parents": parents, "excluded_original_incomplete_tasks": leftovers,
            "tasks": tasks, "unaided": unaided, "eligible_tasks": eligible_tasks,
            "full_suffix_candidate_tasks": suffix_tasks,
        }
    assert sum(v["tasks"] for v in by_domain.values()) == 5877
    return by_domain


def risk_key(row):
    return -row.risk, row.task


def nested(ordered_parents):
    parents = [items for _, items in ordered_parents]
    return {
        2: [p[i:i + 2] for p in parents for i in (0, 2)],
        4: parents,
        8: [parents[i] + parents[i + 1] for i in range(0, len(parents), 2)],
    }


def allocate(blocks, calls_per_block, quota=None):
    eligible = [sorted((r for r in block if r.risk is not None), key=risk_key) for block in blocks]
    eligible = [block for block in eligible if block]
    if quota is not None and quota > len(eligible):
        raise ValueError(f"Fixed quota {quota} exceeds {len(eligible)} eligible blocks")
    inclusion = Fraction(quota, len(eligible)) if quota is not None else Fraction(1)
    totals = {p: {key: Fraction(0) for key in FIELDS} for p in ("risk", "uniform")}
    for block in eligible:
        assert len(block) >= calls_per_block
        # Selecting k distinct recipients uniformly within a block gives
        # each eligible task the same marginal inclusion probability k/n.
        for policy, members, weight in (
            ("risk", block[:calls_per_block], inclusion),
            ("uniform", block, inclusion * Fraction(calls_per_block, len(block))),
        ):
            for r in members:
                for key, count in zip(FIELDS, r.counts()):
                    totals[policy][key] += weight * count
    expected_calls = len(eligible) * calls_per_block * inclusion
    assert all(v["calls"] == expected_calls for v in totals.values())
    if quota is not None:
        assert expected_calls == quota
    return len(eligible), totals


def numeric(value):
    return int(value) if value.denominator == 1 else float(value)


def record(unaided, totals):
    summary = {}
    for policy, counts in totals.items():
        values = dict(counts, completions=unaided + counts["rescues"] - counts["spoils"])
        summary[policy] = {k: numeric(v) for k, v in values.items()}
        summary[policy]["exact"] = {k: str(v) for k, v in values.items()}
    gain = totals["risk"]["rescues"] - totals["risk"]["spoils"] - (
        totals["uniform"]["rescues"] - totals["uniform"]["spoils"]
    )
    summary["risk_minus_uniform_completions"] = numeric(gain)
    summary["risk_minus_uniform_completions_exact"] = str(gain)
    return summary


def summarize(domain_rows, reference):
    results = {}
    for design in ("one_per_eligible_block", "fixed_1468"):
        by_size = {}
        for size in (2, 4, 8):
            domains, sums = {}, {p: {k: Fraction(0) for k in FIELDS} for p in ("risk", "uniform")}
            for name, detail in domain_rows.items():
                blocks = nested(detail["parents"])[size]
                fixed = design == "fixed_1468"
                quota = QUOTA[name] if fixed and size == 2 else None
                n, totals = allocate(blocks, 2 if fixed and size == 8 else 1, quota)
                if fixed:
                    assert totals["risk"]["calls"] == totals["uniform"]["calls"] == QUOTA[name]
                for policy, counts in totals.items():
                    for key, value in counts.items():
                        sums[policy][key] += value
                result = record(detail["unaided"], totals)
                result.update(complete_blocks=len(blocks), eligible_blocks=n)
                if quota is not None:
                    result["eligible_block_selection_probability"] = str(Fraction(quota, n))
                if size == 4:
                    ref = reference["domains"][name]
                    assert result["risk"]["completions"] == ref["risk"]
                    assert result["uniform"]["completions"] == ref["exact_uniform"]
                    assert result["uniform"]["archived_full_suffix_recipients"] == ref[
                        "expected_draws_with_archived_full_suffix"
                    ]
                domains[name] = result
            pooled = record(sum(d["unaided"] for d in domain_rows.values()), sums)
            pooled["complete_blocks"] = sum(d["complete_blocks"] for d in domains.values())
            pooled["eligible_blocks"] = sum(d["eligible_blocks"] for d in domains.values())
            if size == 4:
                assert pooled["risk"]["completions"] == reference["all"]["risk"]
                assert pooled["uniform"]["completions"] == reference["all"]["exact_uniform"]
                assert pooled["risk"]["calls"] == reference["all"]["paid"]
            by_size[str(size)] = dict(pooled=pooled, domains=domains)
        results[design] = by_size
    return results


def main(output):
    numeric_archive = read_gz(SCONE / "scone_numeric.json.gz")
    all_traces = read_gz(BANK / "tasks.json.gz")
    original = json.loads((BANK / "replay.json").read_text(encoding="utf-8"))
    fits, block_members = {}, None
    for seed, traces in all_traces.items():
        domains = collect(seed, numeric_archive, traces)
        membership = {domain: [(b, [r.task for r in members]) for b, members in v["parents"]]
                      for domain, v in domains.items()}
        assert block_members is None or block_members == membership
        block_members = membership
        results = summarize(domains, original[seed])
        fits[seed] = dict(
            coverage={d: {k: v for k, v in rows.items() if k != "parents"} for d, rows in domains.items()},
            **results,
        )
        for design, sizes in results.items():
            print(seed, design, [(n, s["pooled"]["risk"]["calls"],
                                  s["pooled"]["risk"]["completions"], s["pooled"]["uniform"]["completions"])
                                 for n, s in sizes.items()])
    output.write_text(json.dumps(dict(
        schema=1, endpoint="archived strict all-five success with immediate return after third consultation",
        domain_fixed_quotas=QUOTA, fits=fits,
    ), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    main(cli.parse_args().output)
