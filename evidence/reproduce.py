"""Reconstruct the manuscript's numerical comparisons from distributed records."""
import argparse
from contextlib import nullcontext
import gzip
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from legacy_replay import compare, load, run, verify

HERE = Path(__file__).resolve().parent


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def table_inputs(work):
    factorial = load(work / "factorial_audit.json")
    immediate = load(work / "cost_results.json")["immediate_controls"]
    primary = {}
    for policy in ("none", "uniform", "risk"):
        rows = [panel[policy] for panel in immediate.values()]
        primary[policy + "/immediate"] = dict(
            full_successes=mean(r["full_wins"] for r in rows),
            full_calls=mean(r["full_calls"] for r in rows),
            fixed_deployment_successes=mean(r["fixed_target_wins"] for r in rows),
            fixed_deployment_later_calls=0,
        )
    for policy, fixed in factorial["fixed"]["pooled"]["cells"].items():
        rows = [f["cells"][policy] for f in factorial["per_seed"].values()]
        primary[policy] = dict(
            full_successes=mean(r["expected_whole_successes"] for r in rows),
            full_calls=mean(r["expected_whole_calls"] for r in rows),
            fixed_deployment_successes=fixed["successes"],
            fixed_deployment_later_calls=fixed["later_calls"],
        )
    external = load(work / "external_results.json")["fits"]
    external_rows = {}
    for method in external["181119"]["cells"]:
        rows = [fit["cells"][method] for fit in external.values()]
        external_rows[method] = dict(
            later_calls=mean(r["deployment"]["later_calls"] for r in rows),
            full_calls=mean(r["full_calls"] for r in rows),
            wins=mean(r["deployment"]["wins"] for r in rows),
            misses=mean(r["deployment"]["misses"] for r in rows),
        )
    for policy in ("raw/permanent", "raw/reentry"):
        rows = [fit["existing_ranking_cells"][policy]["marginal"] for fit in external.values()]
        external_rows[policy] = dict(
            later_calls=mean(r["target_calls"] for r in rows),
            full_calls=mean(r["full_calls"] for r in rows),
            wins=mean(r["target_wins"] for r in rows),
            misses=mean(r["misses"] for r in rows),
        )
    fivefit = load(work / "fivefit_results.json")
    margins = load(work / "MARGIN_RESULTS.json")
    forest = load(work / "forest_fivefit_results.json")
    native = load(work / "native_primary.json")
    native["reset_controls"] = load(work / "native_reset_controls.json")
    native["secondary"] = load(work / "native_secondary.json")
    timing = read_gz(HERE / "native_development/timing_development/EXPECTED.json.gz")["analysis"]
    return dict(
        primary_scone=primary,
        external_return=external_rows,
        listener_replication=dict(
            per_fit=load(work / "fivefit_compact_table.json"),
            across_fit=fivefit["across_fit"],
        ),
        learned_ranking_replication=forest["across_fit"],
        expert_margin_sensitivity={margin: cell["equal_fit_mean"]
                                   for margin, cell in margins["per_margin"].items()},
        native_interactive=native,
        native_public_state_development=load(work / "native_development.json"),
        native_timing_pilot=load(work / "native_timing_pilot.json"),
        native_rescue_timing=load(work / "native_rescue_timing.json"),
        quantity_return=load(work / "quantity_return.json"),
        progress_return=load(work / "progress_return.json"),
        destination_check=load(work / "destination_check.json"),
        service_repeat=load(work / "service_repeat.json"),
        second_instruction=load(work / "second_instruction.json"),
        confirmed_return=load(work / "confirmed_return.json"),
        platform_return=load(work / "platform_return.json"),
        search_handoff=load(work / "search_handoff.json"),
        replication_return=load(work / "replication_return.json"),
        quantity_search=load(work / "quantity_search.json"),
        matched_search=load(work / "matched_search.json"),
        native_timing_development=dict(
            raw=timing["raw"],
            calibrated={scorer: {risk: panel["pooled"] for risk, panel in populations.items()}
                        for scorer, populations in timing["calibrated"].items()},
        ),
    )


def replay_revisions(work, refit):
    conditional = HERE / "conditional_risk"
    external = HERE / "external_return"
    entry = HERE / "entry_granularity"
    audit = HERE / "audit"
    restart = HERE / "restart_stress"
    run(conditional / "conditional_replay.py", work, "--output", work)
    compare(load(work / "conditional_results.json"), load(conditional / "conditional_results.json"),
            "conditional risk")
    run(external / "evaluate_external.py", work, "--output", work / "external_results.json")
    compare(load(work / "external_results.json"), load(external / "external_results.json"),
            "frozen external baselines")
    run(entry / "replay_granularity.py", work, "--output", work / "entry_granularity.json")
    compare(load(work / "entry_granularity.json"), load(entry / "entry_granularity.json"),
            "entry granularity")
    run(audit / "replay_audits.py", work, "--output", work / "provenance_audit.json")
    print("Conditional calibration, external baselines, entry granularity and provenance audits verified.")
    run(HERE / "alfworld/public_receiver/verify.py", work, log_name="public_receiver_fixture")
    print("Frozen ALFWorld receiver matched the recorded next action at the pencil handback.")
    run(restart / "restart_stress.py", work, "--output", work,
        "--conditional-draws", work / "conditional_draws.npz")
    actual = load(work / "restart_results.json")
    expected = load(restart / "restart_results.json")
    compare({k: v for k, v in actual.items() if k != "numpy_version"},
            {k: v for k, v in expected.items() if k != "numpy_version"}, "restart stress")
    compare(load(work / "fault_outcome_direction_audit.json"),
            load(restart / "fault_outcome_direction_audit.json"), "restart substitution directions")
    run(restart / "verify_ordering.py", work)
    print("Native ordering counts, exact zero-rate identity and all simulated restart rates verified.")
    run(HERE / "scone_extensions/verify_scone_extensions.py", work, work,
        *(["--refit"] if refit else []))
    print("Five listener fits, the learned-ranking repetition and all four consultation margins verified.")
    native = HERE / "native_interactive"
    run(native / "verify.py", work, work / "native_primary.json", log_name="native_primary")
    run(native / "verify_reset.py", work, work / "native_reset_controls.json")
    run(native / "secondary_analysis.py", work, native, work / "native_secondary.json", "--with-controls",
        "--tables", work / "native_secondary_tables.md")
    compare(load(work / "native_secondary.json"), load(native / "SECONDARY_WITH_CONTROLS.json"), "native secondary")
    assert (work / "native_secondary_tables.md").read_text(encoding="utf-8") == (
        native / "SECONDARY_TABLES_WITH_CONTROLS.md").read_text(encoding="utf-8")
    print("Independent ALFWorld primary, reset controls, tolerances and task-family replays verified.")
    run(HERE / "native_development/verify.py", work, work / "native_development.json")
    print("All 120 public-state handback development cells and complete policy bills verified.")
    run(HERE / "native_development/burst_veto/verify.py", work, log_name="native_burst_veto")
    print("Single-burst veto predictions, native labels, all 54 policy cells and acquisition unions verified.")
    run(HERE / "native_development/acquisition/verify.py", work, log_name="native_acquisition")
    run(HERE / "native_development/learning_budget/verify.py", work,
        "--veto-evidence", HERE / "native_development/burst_veto",
        "--acquisition", HERE / "native_development/acquisition", log_name="native_learning_budget")
    print("Exact ordered acquisition and all 150 nested learning-budget policy cells verified.")
    run(HERE / "native_development/timing_pilot/verify.py", work,
        "--formal", native / "FORMAL_TASKS.jsonl.gz",
        "--veto", HERE / "native_development/burst_veto",
        "--output", work / "native_timing_pilot.json", log_name="native_timing_pilot")
    print("The 96-task timing pilot, weighted comparisons, exact anchors and frozen veto transfer verified.")
    run(HERE / "native_development/timing_development/verify.py", work,
        log_name="native_timing_development")
    print("All 736 timing tasks, 90 calibrated cells, 450 accounts and permanent mixtures verified.")
    run(HERE / "native_development/rescue_timing/verify.py", work,
        "--output", work / "native_rescue_timing.json", log_name="native_rescue_timing")
    print("Rescue timing, separate room-band calibration, and learned versus fixed controllers verified.")
    run(HERE / "quantity_return/replay.py", work,
        "--output", work / "quantity_return.json", log_name="quantity_return")
    print("Quantity and progress offers, cutoffs and paired room comparisons reproduced.")
    run(HERE / "progress_return/replay.py", work,
        "--output", work / "progress_return.json", log_name="progress_return")
    print("Progress, interpreter effort, matched offers and transport sensitivity verified.")
    run(HERE / "destination_check/replay.py", work,
        "--output", work / "destination_check.json", log_name="destination_check")
    print("Destination checks, language transfer, resource totals and retrospective reuse verified.")
    run(HERE / "service_repeat/replay.py", work,
        "--output", work / "service_repeat.json", log_name="service_repeat")
    print("Paired interpretation repeat and service fingerprint groups verified.")
    run(HERE / "second_instruction/replay.py", work,
        "--output", work / "second_instruction.json", log_name="second_instruction")
    print("Second instructions, calibration costs, transport bounds and fixed-interpreter comparison verified.")
    run(HERE / "confirmed_return/replay.py", work,
        "--output", work / "confirmed_return.json", log_name="confirmed_return")
    print("Third descriptions, cascade routing, paired outcomes and calibration accounts verified.")
    run(HERE / "platform_return/replay.py", work,
        "--output", work / "platform_return.json", log_name="platform_return")
    print("First descriptions, new calibration, search and progress on the 5080 verified.")
    run(HERE / "search_handoff/replay.py", work,
        "--output", work / "search_handoff.json", log_name="search_handoff")
    print("Second descriptions on the transfer games, search decisions, room comparisons and charges verified.")
    run(HERE / "replication_return/replay.py", work,
        "--output", work / "replication_return.json", log_name="replication_return")
    print("Third descriptions with the first 5080 calibration, paired outcomes and costs verified.")
    run(HERE / "quantity_search/replay.py", work,
        "--output", work / "quantity_search.json", log_name="quantity_search")
    run(HERE / "quantity_search/paired.py", work,
        work / "platform_return.json", work / "replication_return.json",
        work / "quantity_search.json", "--output", work / "matched_search.json",
        log_name="matched_search")
    print("Quantity rule and matched language and system comparisons verified.")
    if refit:
        run(HERE / "scone/fair_rankers/verify.py", work, "--refit", log_name="ranker_refit")
        fitted = work / "external_refit.json.gz"
        run(external / "fit_external.py", work, "--output", fitted)
        actual = read_gz(fitted)
        expected = read_gz(external / "external_decisions.json.gz")
        # Runtime versions are reported in every refit and can differ from the archived values.
        compare({k: v for k, v in actual.items() if k != "versions"},
                {k: v for k, v in expected.items() if k != "versions"}, "external policy refit")
        print("Training-only forests, posterior MDP and frozen external decisions refitted and verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="keep the replays and logs in a new or empty directory")
    parser.add_argument("--refit", action="store_true", help="also refit the learned policies using scikit-learn")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run Python without -O to enable the numerical assertions.")
    if args.output_dir:
        work = args.output_dir.resolve()
        if work.exists() and (not work.is_dir() or any(work.iterdir())):
            parser.error("--output-dir must be a new or empty directory")
        work.mkdir(parents=True, exist_ok=True)
        context = nullcontext(work)
    else:
        context = TemporaryDirectory(prefix="returning-control-evidence-")
    with context as directory:
        work = Path(directory)
        verify(work)
        replay_revisions(work, args.refit)
        result = table_inputs(work)
        (work / "table_inputs.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print("PASS")
        if args.output_dir:
            print(f"Outputs: {work}")


if __name__ == "__main__":
    main()
