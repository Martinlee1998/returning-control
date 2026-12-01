"""Reconstruct per-task first-loss onsets with the off-reference fifth labels masked."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE
ARMS = ("none", "four", "five", "both")
INF = math.inf


def onset(row, policy, base_fourth_correct, masked):
    """A loss exists only for a through-success task; the scoring endpoints remain separate."""
    if int(row["both_all5"]) == 0:
        return INF, 0
    four, five_base, five_paid = [
        int(row["rank_" + k]) if row["rank_" + k] else INF
        for k in ("4", "5_base", "5_paid")
    ]
    added_label = False
    loss_onset = INF
    for crossed in sorted({four, five_base, five_paid} - {INF}):
        handback = four <= crossed
        fifth = five_base if handback else five_paid
        query_fifth = (
            fifth != INF and fifth > crossed and (policy == "reentry" or not handback)
        )
        arm = ARMS[int(not handback) + 2 * int(query_fifth)]
        if not masked or arm != "five":
            won = int(row[arm + "_all5"])
        elif row["same_successor"] == "1":
            # The queried fifth successor is identical to the reference trajectory.
            won = int(row["both_all5"])
        else:
            # Presence in this table was determined without using an arm's outcome.
            assert base_fourth_correct is not None
            if not base_fourth_correct:
                won = 0
            else:
                # Required whenever the fourth annotated state was correct, including
                # instances in which the unconsulted fifth action would be correct.
                added_label = True
                won = int(row["five_all5"])
        if not won:
            loss_onset = min(loss_onset, crossed)
    return loss_onset, int(added_label)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Directory holding the generated factorial audit and rank CSV; also receives this check's outputs",
    )
    work = cli.parse_args().work_dir
    source = json.loads((HERE / "step_hits.json").read_text(encoding="utf8"))
    sources = json.loads((SOURCE / "provenance.json").read_text(encoding="utf8"))[
        "source_files"
    ]
    assert all(sources[k]["sha256"] == v for k, v in source["source_sha256"].items())
    previous = json.loads((work / "factorial_audit.json").read_text(encoding="utf8"))[
        "per_seed"
    ]
    rows_path = work / "block_policy_ranks.csv.gz"
    with gzip.open(rows_path, "rt", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    by = defaultdict(list)
    for r in rows:
        by[r["seed"], r["entry"]].append(r)
    records = {(r["seed"], r["entry"], r["block"]): r for r in source["records"]}
    assert len(records) == len(source["records"])
    seen = set()
    evidence = []
    result = {}
    for (seed, entry), group in by.items():
        counts = Counter()
        vectors = {p: [] for p in ("permanent", "reentry")}
        for r in group:
            fourth = int(r["rank_4"] or 0)
            fifth = int(r["rank_5_base"] or 0)
            reachable = r["same_successor"] == "0" and fourth > 0 and fifth > fourth
            selected_reference_cost = int(r["both_calls4"]) + int(r["both_calls5"])
            fixed = int(r["calibration"])
            counts["reference_calls_in_pool"] += selected_reference_cost
            counts["fixed_calibration_reference_calls"] += (
                fixed * selected_reference_cost
            )
            key = (seed, entry, r["block"])
            x = records.get(key)
            assert reachable == (x is not None)
            if x is not None:
                seen.add(key)
                assert x["id"] == r["selected_id"] and x["domain"] == r["domain"]
                win = min(x["through_hits"])
                assert win == int(r["both_all5"]) and min(
                    x["base_queried_hits"]
                ) == int(r["five_all5"])
                assert min(x["base_no_query_hits"]) == int(r["none_all5"])
                assert (
                    x["base_no_query_hits"][:4]
                    == x["base_other_candidate_hits"][:4]
                    == x["base_queried_hits"][:4]
                )
                counts["reachable_extra"] += 1
                counts["fixed_extra"] += fixed
                if not win:
                    counts["through_failed"] += 1
                elif x["base_no_query_hits"][3] == 0:
                    counts["through_won_base4_wrong"] += 1
                else:
                    counts["through_won_base4_correct_query_needed"] += 1
                    counts["fixed_retained_extra"] += fixed
                if win:
                    evidence.append(
                        dict(
                            seed=seed,
                            entry=entry,
                            domain=x["domain"],
                            task=x["id"],
                            block=x["block"],
                            fixed_calibration=fixed,
                            rank4=fourth,
                            rank5_base=fifth,
                            rank5_paid=r["rank_5_paid"],
                            arm_all5="".join(r[a + "_all5"] for a in ARMS),
                            base_no_query="".join(map(str, x["base_no_query_hits"])),
                            base_other_candidate="".join(
                                map(str, x["base_other_candidate_hits"])
                            ),
                            base_queried="".join(map(str, x["base_queried_hits"])),
                            reference="".join(map(str, x["through_hits"])),
                        )
                    )
            # Make the pruned paid-fifth endpoint inaccessible to the fitting routine.
            fit_row = r.copy()
            if x is not None and (
                not int(r["both_all5"]) or not x["base_no_query_hits"][3]
            ):
                del fit_row["five_all5"]
            fourth_hit = x["base_no_query_hits"][3] if x is not None else None
            for p in vectors:
                original, _ = onset(r, p, None, False)
                blinded, reads = onset(fit_row, p, fourth_hit, True)
                assert original == blinded
                counts[p + "_masked_extra_labels_in_fit"] += reads
                vectors[p].append((original, blinded, fixed))
        assert len(group) == 1468
        thresholds = {}
        for p, v in vectors.items():
            thresholds[p] = {}
            assert len(v) == 1468
            for alpha in (0.0025, 0.005, 0.01):
                k = math.floor((734 + 1) * alpha)
                cut = [sorted(row[col] for row in v if row[2])[k - 1] for col in [0, 1]]
                assert cut[0] == cut[1]
                thresholds[p][str(alpha)] = dict(
                    k=k, cutoff_rank=int(cut[0]) if math.isfinite(cut[0]) else None
                )
            assert (
                thresholds[p]["0.005"]["cutoff_rank"]
                == previous[seed]["cells"][entry + "/" + p]["cutoff_rank"]
            )
        panel = previous[seed]["cells"][entry + "/reentry"]
        ref = counts["reference_calls_in_pool"]
        orig = ref + counts["reachable_extra"]
        cheaper = ref + counts["through_won_base4_correct_query_needed"]
        assert math.isclose(orig / 2, panel["expected_calibration_later_calls"])
        result[f"{seed}/{entry}"] = dict(
            original_reachable_extra=counts["reachable_extra"],
            reference_failure=counts["through_failed"],
            reference_success_base_fourth_wrong=counts["through_won_base4_wrong"],
            reference_success_base_fourth_correct=counts[
                "through_won_base4_correct_query_needed"
            ],
            fit_only_added_fifth_queries=counts["reentry_masked_extra_labels_in_fit"],
            original_fixed_calibration_calls=counts["fixed_calibration_reference_calls"]
            + counts["fixed_extra"],
            optimized_fixed_calibration_calls=counts[
                "fixed_calibration_reference_calls"
            ]
            + counts["fixed_retained_extra"],
            original_expected_calibration_calls=orig / 2,
            optimized_expected_calibration_calls=cheaper / 2,
            original_expected_whole_calls=panel["expected_whole_calls"],
            optimized_expected_whole_calls=panel["expected_whole_calls"]
            - (orig - cheaper) / 2,
            unchanged_individual_onsets_per_policy=1468,
            fixed_thresholds=thresholds,
        )
    assert seen == set(records)
    assert len(records) == 158 and len(evidence) == 15
    assert sum(r["reference_failure"] for r in result.values()) == 143
    assert all(r["fit_only_added_fifth_queries"] == 0 for r in result.values())
    with (work / "reference_success_cases.csv").open(
        "w", encoding="utf8", newline=""
    ) as s:
        w = csv.DictWriter(s, fieldnames=list(evidence[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(evidence)
    pooled = {}
    for entry in ("risk", "uniform"):
        panels = [result[s + "/" + entry] for s in ["181119", "181120"]]
        pooled[entry] = {
            k: statistics.mean(p[k] for p in panels)
            for k in (
                "original_expected_calibration_calls",
                "optimized_expected_calibration_calls",
                "original_expected_whole_calls",
                "optimized_expected_whole_calls",
            )
        }
    (work / "cost_summary.json").write_text(
        json.dumps(
            dict(
                source_hashes_verified=len(
                    sources.keys() & source["source_sha256"].keys()
                ),
                source_score_table_sha256=hashlib.sha256(
                    rows_path.read_bytes()
                ).hexdigest(),
                n_reachable_extra=len(records),
                n_reachable_extra_with_reference_success=len(evidence),
                panels=result,
                pooled=pooled,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
    for k, z in result.items():
        print(
            k,
            {
                c: z[c]
                for c in (
                    "original_reachable_extra",
                    "reference_failure",
                    "reference_success_base_fourth_wrong",
                    "reference_success_base_fourth_correct",
                    "original_fixed_calibration_calls",
                    "optimized_fixed_calibration_calls",
                    "original_expected_calibration_calls",
                    "optimized_expected_calibration_calls",
                )
            },
        )
    print(pooled)


if __name__ == "__main__":
    main()
