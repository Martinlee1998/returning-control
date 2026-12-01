"""Check source overlap, original margin choices, and strict endpoint consistency."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent
SCONE = EVIDENCE / "scone"


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def margin(panel, reference, sensitivity):
    assert len(panel) == reference["n"]
    assert sum(row["in_quarter"] for row in panel) == reference["focused_n"]
    checked = 0
    for target, recorded in reference["leave_domain_out"].items():
        candidates = []
        grid = [float(r["cutoff"]) for r in recorded["grid"]]
        grid += [v for v in sensitivity["margins"] if v not in grid]
        source = {domain: [r for r in panel if r["in_quarter"] and r["domain"] == domain]
                  for domain in reference["domain_n"] if domain != target}
        assert {d: len(rows) for d, rows in source.items()} == recorded["source_gated_n"]
        for cutoff in grid:
            cells = {}
            for d, rows in source.items():
                switched = [r for r in rows if r["observed_gap"] > cutoff]
                gains = [sum(r["alternative"][j] - r["cpu"][j] for r in switched) for j in (0, 1)]
                cells[d] = dict(n=len(rows), switches=len(switched), suffix_gain=gains[0],
                                terminal_gain=gains[1])
            rate = sum(v["suffix_gain"] / v["n"] for v in cells.values()) / len(cells)
            candidates.append((cutoff, rate, sum(v["switches"] for v in cells.values()), cells))
        for record, (_, rate, switches, _) in zip(recorded["grid"], candidates):
            assert int(record["switches"]) == switches
            assert math.isclose(record["equal_domain_suffix_gain"], rate, abs_tol=1e-12, rel_tol=0)
            checked += 1
        best = max(candidates[:len(recorded["grid"])], key=lambda r: (round(r[1], 12), -r[2], r[0]))
        assert best[0] == float(recorded["selected"]["cutoff"]) == 0.25
        for record in sensitivity["results"][target]["candidates"]:
            _, rate, switches, cells = next(r for r in candidates if r[0] == record["margin"])
            assert record["source_domains"] == cells and record["switches"] == switches
            assert math.isclose(record["equal_domain_suffix_gain"], rate, abs_tol=1e-12, rel_tol=0)
            checked += 1
        narrowed = [r for r in candidates if r[0] in sensitivity["margins"]]
        best = max(narrowed, key=lambda r: (round(r[1], 12), -r[2], r[0]))
        assert best[0] == sensitivity["results"][target]["selected_margin"]
    return checked


def source_overlap(panel):
    signatures = read(HERE / "source_signatures.json.gz")["domains"]
    expected = read(HERE / "source_intersections.json")
    reference = read(SCONE / "source_split/reference.json")["domains"]
    with (HERE / "old_margin_id_mapping.tsv").open(encoding="utf-8", newline="") as stream:
        mapping = {(r["domain"], r["old_id"]): r["canonical_id"]
                   for r in csv.DictReader(stream, delimiter="\t")}
    assert set(mapping) == {(r["domain"], r["id"].split("/", 1)[1]) for r in panel}
    with gzip.open(HERE / "source_assignments.tsv.gz", "rt", encoding="utf-8") as stream:
        lines = list(stream)[1:]
    out = {}
    for domain, sigs in signatures.items():
        old_ids = {task for (d, _), task in mapping.items() if d == domain}
        test = [s for s in sigs if s[0] == "test"]
        source = [s for s in test if s[1] in old_ids]
        primary = [s for s in sigs if s[0] == "train"]
        rows = [line for line in lines if line.startswith(domain + "\t")]
        digest = hashlib.sha256("".join(rows).encode("utf-8")).hexdigest()
        assert digest == reference[domain]["assignment_rows_sha256"]
        primary_ids = {r.split("\t")[1] for r in rows if r.split("\t")[4] == "1"}
        assert primary_ids == {s[1] for s in primary} and len(old_ids) == len(source)

        def intersections(target):
            keys = {
                "exact_id": lambda r: r[1],
                "raw_numeric": lambda r: r[2],
                "five_instructions": lambda r: r[3],
                "six_states": lambda r: r[4],
                "full_paired": lambda r: tuple(r[3:5]),
            }
            return {name: len({key(r) for r in source} & {key(r) for r in target})
                    for name, key in keys.items()}

        components = {s[-1] for s in source}
        result = dict(margin_test_n=len(source), primary_train_n=len(primary),
                      margin_vs_main=intersections(primary),
                      connected_component_overlap_primary=[s[1] for s in primary if s[-1] in components],
                      official_test_total=len(test), margin_vs_all_official_test=intersections(test),
                      split_reference_verified=True)
        assert result == expected[domain]
        out[domain] = result
    return out


def strict_endpoints():
    ledger = read(SCONE / "scone_numeric.json.gz")
    audit = read(HERE / "scone_original_endpoints.json.gz")
    expected = read(HERE / "strict_endpoint_audit.json")
    assert audit["jobs"] == expected["jobs"] and audit["boundary_cases"] == expected["boundary_cases"]
    baselines, arms = 0, 0
    for seed, rows in ledger["tasks"].items():
        cached = {(dom, task): all5 for dom, task, _, _, all5, _ in rows}
        projected = {(dom, task): a for dom, task, a, _, _ in audit["baseline"][seed]}
        assert cached == projected
        assert all(a == b for _, _, a, b, _ in audit["baseline"][seed])
        assert sum(n < 5 for _, _, _, _, n in audit["baseline"][seed]) == expected["baseline"][seed]["stopped_n"]
        baselines += len(cached)
        for entry, records in ledger["paths"][seed].items():
            cached = {(r[0], r[1]): r[5] for r in records}
            projected = {(dom, task): a for dom, task, a, _, _ in audit["paths"][seed][entry]}
            assert cached == projected
            assert all(a == b for _, _, a, b, _ in audit["paths"][seed][entry])
            arms += 4 * len(cached)
    assert arms == expected["all_branch_arms"]
    for case in audit["boundary_cases"]:
        hits, actions = case["hits"], case["executed"]
        assert case["all5"] == int(all(hits))
        assert case["strict_all5"] == int(all(h and a for h, a in zip(hits, actions)))
    return dict(baselines=baselines, continuation_arms=arms, boundary_cases=len(audit["boundary_cases"]))


def program_coverage(expected):
    model = read(HERE / "program_location_model.json")
    covered = {r["id"] for r in model["coverage"]}
    rooms = {r.split("/")[2].rsplit("-", 1)[1] for r in covered}
    assert {r.split("/")[1] for r in covered} == {"valid_seen"}
    assert len(covered) == expected["coverage_tasks"]
    assert sorted(rooms) == sorted(expected["coverage_rooms"])
    assert sum(r["inspected"] for r in model["coverage"]) == model["n_inspections"] == expected["native_inspections"]
    for name, vals in expected["cohorts"].items():
        archive = "official134" if name == "official134" else "newroom96"
        with gzip.open(EVIDENCE / f"alfworld/{archive}.jsonl.gz", "rt", encoding="utf-8") as stream:
            cohort = [json.loads(line) for line in stream]
        assert len(cohort) == vals["n"]
        assert sorted(covered & {r["game_id"] for r in cohort}) == vals["task_overlap"]
        assert sorted(rooms & {r["room"] for r in cohort}) == vals["room_overlap"]
    return dict(tasks=len(covered), rooms=len(rooms), inspections=model["n_inspections"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    provenance = read(HERE / "provenance_checks.json")
    panel = read(HERE / "margin_panel.json.gz")
    result = dict(
        margin_candidate_checks=margin(panel, provenance["margin_selection"], read(HERE / "margin_source_sensitivity.json")),
        source_overlap=source_overlap(panel),
        native_labels=strict_endpoints(),
        program_coverage=program_coverage(provenance["program_frequency"]),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Margin grids, source intersections, strict native label consistency and program coverage verified.")


if __name__ == "__main__":
    main()
