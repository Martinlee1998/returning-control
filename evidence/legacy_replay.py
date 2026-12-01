"""Rebuild and check the numerical exhibits in the accompanying evidence package."""

import argparse
import gzip
import hashlib
import json
import math
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
SCONE = HERE / "scone"


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def compare(actual, expected, location):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), location
        for key in expected:
            compare(actual[key], expected[key], f"{location}/{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), location
        for i, (x, y) in enumerate(zip(actual, expected)):
            compare(x, y, f"{location}/{i}")
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=0, abs_tol=1e-8), (
            location,
            actual,
            expected,
        )
    else:
        assert actual == expected, (location, actual, expected)


def run(script, work, *args, log_name=None):
    command = [sys.executable, "-B", str(script), *map(str, args)]
    child = subprocess.run(
        command,
        check=False,
        cwd=work,
        text=True,
        encoding="utf8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if log_name is None:
        log_name = script.parent.name if script.name == "reproduce.py" else script.stem
    (work / (log_name + ".log")).write_text(child.stdout, encoding="utf8")
    if child.returncode:
        sys.stderr.write(child.stdout)
        raise SystemExit(f"{script.name} exited with status {child.returncode}")


def check_shape(factorial, work):
    cases = load(SCONE / "worked_examples.json")
    shape, = (case for case in cases if (case["task"], case["seed"]) == ("train-4440", 181120))
    observed = shape["observed_shape_orders"]
    branch = shape["fifth_on_listener_successor"]
    assert not shape["expert_changed_fourth_action"]
    assert branch == shape["fifth_on_consulted_successor"]
    fifth = shape["fifth"][branch]
    hits = [all(candidate) for candidate in fifth["candidate_state_hits"]]
    assert hits == [False, True] and fifth["second_minus_first_instruction_score"] > 0.25
    seed = str(shape["seed"])
    cells = factorial["per_seed"][seed]["cells"]
    cutoff = cells["risk/reentry"]["cutoff_public_score"]
    assert cells["risk/permanent"]["cutoff_public_score"] < shape["fourth"]["risk"] < cutoff
    assert cutoff == fifth["risk"]
    defining = load(work / "branch_identity.json")[seed]["risk"]["first_loss_defining_fixed_cutoff"]
    assert defining["reentry"] == [[shape["domain"], shape["block"], shape["task"],
                                   [branch, branch], [0, 0, 1, 1]]]
    alone, helped = observed["fifth_candidate_states"]
    assert alone[0] == "C" and alone.index("B") > 1
    assert helped.index("C") + 1 == helped.index("B")
    print("Tangrams example: native fifth-step outcomes and fitted call schedules verified.")


def check_figure_inputs(factorial, work):
    check_shape(factorial, work)
    inputs = load(SCONE / "domain_effects.json")["effects"]
    rebuilt = {}
    for group in ("pooled", "alchemy", "scene", "tangram"):
        fixed = factorial["fixed"][group]
        rebuilt[group] = {}
        for effect in ("entry_main_average", "return_main_average"):
            result = fixed["effects"][effect]
            rebuilt[group][effect] = {
                "target_n": fixed["N"],
                "target_all5_count_difference": result["success_difference"],
                "target_all5_rate_difference_pp": result["success_pp"],
                "ci95_target_all5_rate_pp": result["ci95_success_pp"],
            }
    compare(rebuilt, inputs, "Figure 2 plotting input")
    (work / "domain_effects.json").write_text(
        json.dumps({"effects": rebuilt}, indent=2) + "\n", encoding="utf8"
    )

    with (
        np.load(work / "split_pairs.npz", allow_pickle=False) as fresh,
        np.load(SCONE / "split_pairs.npz", allow_pickle=False) as original,
    ):
        assert set(fresh.files) == set(original.files)
        for field in fresh.files:
            np.testing.assert_array_equal(fresh[field], original[field], err_msg=field)
        both_fits = int(fresh["both_fits_no_worse"].item())
        calls = fresh["twice_calls_saved"] / 2
        wins = fresh["twice_tasks_gained"] / 2
        net = calls - fresh["twice_extra_calibration_calls"] / 2
    assert calls.shape == wins.shape == net.shape == (10000,)
    good = np.count_nonzero((calls >= 0) & (wins >= 0))
    net_good = np.count_nonzero((net >= 0) & (wins >= 0))
    ties = np.count_nonzero((calls >= 0) & (wins == 0))
    assert (good, ties, net_good, both_fits) == (9937, 49, 9934, 8930)
    assert (np.count_nonzero(wins < 0), np.count_nonzero(calls < 0)) == (62, 1)
    np.testing.assert_array_equal(np.rint(np.quantile(calls, [.1, .5, .9])), [256, 412, 565])
    np.testing.assert_array_equal(np.quantile(wins, [.1, .5, .9]), [3, 5.5, 8])
    with np.load(work / "per_listener.npz", allow_pickle=False) as per_listener:
        saved, gained = per_listener["calls_saved"], per_listener["tasks_gained"]
        misses = per_listener["reentry_misses"]
    np.testing.assert_array_equal(saved.mean(axis=1), calls)
    np.testing.assert_array_equal(gained.mean(axis=1), wins)
    favorable = (saved >= 0) & (gained >= 0)
    np.testing.assert_array_equal(favorable.sum(axis=0), [9025, 9889])
    assert favorable.all(axis=1).sum() == both_fits
    within_three = np.count_nonzero((favorable & (misses <= 3)).all(axis=1))
    assert within_three == 4719
    assert (saved < 0).any(axis=1).sum() == 185
    assert (gained < 0).any(axis=1).sum() == 890
    print(
        "Domain figure inputs: all 8 estimates and intervals reproduced."
    )
    print(
        f"Split figure inputs: 20,000 individual-listener points verified on 10,000 shared splits; "
        f"{favorable[:, 0].sum():,} and {favorable[:, 1].sum():,} no worse separately, "
        f"{both_fits:,} for both listeners, {good:,} for the two-listener mean "
        f"({net_good:,} including calibration)."
    )
    print(f"On {within_three:,} splits both listeners also missed at most three reference successes each.")


def verify(work):
    manifest = load(SCONE / "provenance.json")
    numeric = SCONE / "scone_numeric.json.gz"
    assert (
        hashlib.sha256(numeric.read_bytes()).hexdigest()
        == manifest["verified_compact_artifacts"][numeric.name]["sha256"]
    )
    with gzip.open(SCONE / "reference_results.json.gz", "rt", encoding="utf8") as file:
        reference = json.load(file)
    run(
        SCONE / "verify_factorial.py",
        work,
        "--output",
        work / "factorial_audit.json",
        "--export-ranks",
        work / "block_policy_ranks.csv.gz",
    )
    factorial = load(work / "factorial_audit.json")
    compare(factorial, reference["factorial"], "factorial")
    print(
        "SCONE: 5,877 tasks, 1,468 complete blocks, 8 calibrated cells and 28 paired effects verified."
    )
    run(SCONE / "cost_checks.py", work, "--output", work / "cost_results.json")
    costs = load(work / "cost_results.json")
    for name, whole, fixed in (
        ("none", 2621.5, 1300),
        ("uniform", 2624, 1302),
        ("risk", 2653, 1318.5),
    ):
        controls = [panel[name] for panel in costs["immediate_controls"].values()]
        assert np.mean([c["full_wins"] for c in controls]) == whole
        assert np.mean([c["fixed_target_wins"] for c in controls]) == fixed
    for field, values in (
        ("matched_followup_deployment_contrasts", (16.10, 15.55, 1.21, 1.76)),
        ("matched_total_deployment_contrasts", (16.11, 15.61, 1.42, 1.91)),
    ):
        names = (
            "entry_with_permanent",
            "entry_with_reentry",
            "return_after_risk_entry",
            "return_after_uniform_entry",
        )
        assert tuple(round(costs[field][name], 2) for name in names) == values
    run(SCONE / "check_fit_only.py", work, "--work-dir", work)
    fitted = load(work / "cost_summary.json")
    compare(
        {k: fitted[k] for k in ("panels", "pooled")}, reference["fit_only"], "fit only"
    )
    run(
        SCONE / "branch_identity.py",
        work,
        "--output",
        work / "branch_identity.json",
        "--work-dir",
        work,
    )
    compare(
        load(work / "branch_identity.json"),
        reference["branch_identity"],
        "branch identity",
    )
    print(
        "Fit-only and branch identity: 158 additional branches, 143 reference failures, 15 fourth-state mismatches, 11,744 identical first-loss keys."
    )
    overlap = load(work / "enrollment_overlap.json")
    assert (overlap["delayed_loss_records"], overlap["distinct_delayed_loss_tasks"]) == (62, 49)
    print("Loss boundaries: 62 delayed-loss records across four rosters represent 49 distinct tasks.")
    assert (overlap["risk_enrolled_by_both"], overlap["changed_in_either_fit"],
            overlap["changed_among_tasks_enrolled_by_only_one_fit"],
            overlap["changed_among_tasks_enrolled_by_both"], overlap["changed_in_both_fits"]) == (390, 15, 12, 3, 2)
    cross = load(work / "cutoff_crossover.json")
    for seed, expected in (("181119", (247, 330, 4)), ("181120", (233, 342, 8))):
        cells = cross[seed]["risk"]
        swapped = cells["permanent@reentry"]
        assert (
            tuple(
                swapped["deployment"][key] for key in ("successes", "calls", "misses")
            )
            == expected
        )
        assert (
            swapped["calibration"]["misses"],
            cells["reentry@reentry"]["calibration"]["misses"],
        ) == (11, 2)
    print(
        "Crossed cutoffs: permanent return at the re-entry cutoff had 247/330/4 and 233/342/8 deployment successes/calls/misses; both calibration panels had 11 misses."
    )
    run(
        SCONE / "single_call.py",
        work,
        "--work-dir",
        work,
        "--output",
        work / "single_call.json",
    )
    run(SCONE / "check_single_call.py", work, "--work-dir", work)
    print(
        "One-call policy: all 7 penalties per fit rechecked; fallback 512 used 351/399 deployment calls and missed 4/5 reference successes; oracle minimum 1/2."
    )

    run(SCONE / "check_calibration.py", work, "--work-dir", work)
    cal = load(work / "calibration_checks.json")
    compare(
        {field: cal[field] for field in reference["calibration"]},
        reference["calibration"],
        "independent calibration",
    )
    levels = cal["operating_points_by_rank"]
    expected = {
        "1": (1203.0, 912.4, 227.45, 232.05, 1.00),
        "3": (928.0, 518.0, 228.98, 234.56, 3.00),
        "7": (529.5, 333.3, 229.46, 231.90, 6.99),
    }

    def mean(rank, rule, key, digits):
        return round(
            float(np.mean([fit[rank][rule][key] for fit in levels.values()])), digits
        )

    for k, row in expected.items():
        reported = tuple(
            mean(k, rule, field, digits)
            for field, digits in (("target_followup_calls", 1), ("target_success", 2))
            for rule in ("permanent", "reentry")
        )
        assert reported == row[:4]
        assert (
            mean(k, "permanent", "target_misses", 2)
            == mean(k, "reentry", "target_misses", 2)
            == row[4]
        )
    small = cal["simulation"]["risk/41/mean"]["actual_net_calls_saved"]
    print(
        "Calibration: exact size, tolerance, matched-cost, batch-overrun and domain-transfer checks passed."
    )
    print(
        f"Small deployment: higher total cost in {small['less']:,}/20,000 paired draws at m=41; P10/P90 net calls saved {small['q10_q50_q90'][0]:g}/{small['q10_q50_q90'][2]:g}."
    )
    run(SCONE / "replay_splits.py", work, "--output", work / "split_pairs.npz",
        "--per-listener", work / "per_listener.npz")
    check_figure_inputs(factorial, work)
    run(HERE / "alfworld/verify.py", work)
    run(HERE / "alfworld/entry_timing.py", work, "--output", work / "entry_timing.json")
    print(
        "ALFWorld: 134 official and 96 additional tasks; paired timing intervals, trigger outcomes and ranking transfer verified."
    )
    print(
        "ALFWorld entry timing: paired receiver interaction -7/134 official, -56/96 additional; exact resampling intervals verified."
    )
    run(SCONE / "endpoints/reproduce.py", work, "--output", work / "endpoint_refits.json")
    terminal = load(work / "endpoint_refits.json")["equal_fit_mean"]["final_world"]
    compare(terminal["expected_whole_calls"], -254.29855445251633, "final-world calls")
    compare(terminal["expected_success"], 4.5450848560774375, "final-world successes")
    run(SCONE / "stage_thresholds/reproduce.py", work, "--output", work / "stage_thresholds.json")
    run(SCONE / "single_call_splits/reproduce.py", work)
    print("Alternative endpoints and stage-specific cutoffs refitted; repeated single-call records summarized.")
    run(SCONE / "verify_order_claim.py", work)
    print("Shared-score cutoff ordering: the only harmful fifth-only pattern is absent in all four complete rosters.")
    run(SCONE / "fair_rankers/verify.py", work, "--full", log_name="fair_rankers")
    print("Matched scores: 16 fixed cells, exact split means, 10,000 shared draws and the extended score choice verified.")
    uniform = SCONE / "uniform_entry"
    run(uniform / "replay_entry.py", work, numeric, uniform / "tasks.json.gz",
        "--output", work / "uniform_entry.json")
    compare(load(work / "uniform_entry.json"), load(uniform / "replay.json"), "uniform entry")
    print("Uniform entry: exact task-allocation expectations verified in both fits after immediate return.")
    cap = HERE / "alfworld/common_cap"
    run(cap / "cap_analysis.py", work, "--json", work / "common_cap.json")
    compare(load(work / "common_cap.json"), load(cap / "cap_results.json"), "common wait limit")
    print("Matched wait limits: official and additional cohorts, exact paired intervals and expenditure verified.")
    assignments = cap / "all_assignments"
    support = next(p for p in (assignments / "native_support.jsonl.gz",
                               assignments / "partial_support.jsonl.gz") if p.exists())
    kind = support.name.split("_", 1)[0]
    published = load(assignments / (kind + "_results.json"))
    assert (assignments / (kind + "_audit.json")).is_file()
    run(assignments / "expectation.py", work, "--extra", support,
        "--output", work / "assignment_expectations.json")
    compare(load(work / "assignment_expectations.json"), published, "duration assignment law")
    official = published["official134"]["outcomes"]
    extra = published["newroom96"]["outcomes"]
    assert official["program"]["fully_observed_invariant_tasks"] == 134
    assert extra["program"]["fully_observed_invariant_tasks"] == 96
    base = extra["base"]
    lower, upper = base["lower"]["decimal"], base["upper"]["decimal"]
    assert lower > base["event_wins"]
    result = f"mean {lower:.2f}" if base["missing_cells"] == 0 else f"bounds [{lower:.2f}, {upper:.2f}]"
    print(f"All feasible capped-duration reassignments: official 4B mean {official['base']['lower']['decimal']:.2f}, "
          f"additional 4B {result}; program outcome invariant on every task in both cohorts.")
    print("Original numerical exhibits verified.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--output-dir",
        type=Path,
        help="Keep results and child logs in this new or empty directory.",
    )
    args = cli.parse_args()
    if not __debug__ or sys.flags.optimize:
        cli.error(
            "Run without Python's optimization flag to enable numerical assertions."
        )
    if args.output_dir:
        path = args.output_dir.resolve()
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            cli.error("--output-dir must be a new or empty directory.")
        path.mkdir(parents=True, exist_ok=True)
        context = nullcontext(path)
    else:
        context = TemporaryDirectory(prefix="handoff-evidence-")
    with context as directory:
        verify(Path(directory))
        if args.output_dir:
            print(f"Outputs: {directory}")


if __name__ == "__main__":
    main()
