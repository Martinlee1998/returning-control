"""Secondary historical-frame anchor for the adaptive timing policies."""
import argparse
from collections import Counter
import gzip
import json
import math

import numpy as np

from scripts.timing_return_20261201.analyze import (
    BOOT_DRAWS, ROLES, VOLUMES, pays_trigger, progress_choice, summaries, trigger_bill,
)
from scripts.timing_return_20261201.collect import DESIGN, FORMAL, OUT, read, save

ANCHOR_POLICIES = ("P1", "R1", "REF")
ADAPTIVE_POLICIES = ("Pprogress", "Rprogress")
FRAME = OUT / "EXACT_FRAME_INPUTS.json"


def freeze():
    """Only old native records and public readiness are read in this step."""
    with gzip.open(FORMAL / "FORMAL_TASKS.jsonl.gz", "rt") as f:
        original = list(map(json.loads, f))
    train_rooms = {r["room"] for r in original if r["split"] == "fit"}
    frame = []
    for old in original:
        if old["room"] not in train_rooms:
            continue
        phase = "fit" if old["split"] == "fit" else "population"
        path = FORMAL / phase
        ref_file = old["id"] + ".json"
        ref = read(path / "reference" / ref_file)
        eligible = old["eligibility"] == "actionable_handback"
        k = progress_choice(ref, eligible)
        baselines = dict(
            REF=summaries(ref, ref, 8, eligible),
            P1=summaries(read(path / "permanent" / ref_file), ref, 1, eligible),
            R1=summaries(read(path / "reentry" / ref_file), ref, 1, eligible),
        )
        for p, arm in zip(ANCHOR_POLICIES, ("permanent", "reentry", "reference"), strict=True):
            expected = old["arms"][arm]
            assert baselines[p]["won"] == expected["won"]
            assert baselines[p]["native_actions"] == expected["native_actions"]
            for role in ROLES:
                assert baselines[p]["logical"][role] == expected["calls"].get(role, 0)
        stratum = f"ready_at_{k}" if k < 8 else ("eligible_no_marker" if eligible else "ineligible_at_1")
        known = {"Pprogress": "P1", "Rprogress": "R1"} if k == 1 else (
            dict.fromkeys(ADAPTIVE_POLICIES, "REF") if k == 8 else None)
        frame.append(dict(id=old["id"], room=old["room"], stratum=stratum, k=k, eligible=eligible,
                          baseline=baselines, adaptive_known_source=known))
    roster = read(DESIGN / "ROSTER.json")
    assert len(frame) == len({r["id"] for r in frame}) == 928
    assert dict(Counter(r["stratum"] for r in frame)) == roster["stratum_sizes"]
    by_id = {r["id"]: r for r in frame}
    for r in roster["tasks"]:
        old = by_id[r["id"]]
        assert (r["stratum"], r["room"]) == (old["stratum"], old["room"])
    assert sum(r["eligible"] for r in frame) == 884
    assert sum(r["eligible"] and r["baseline"]["REF"]["won"] for r in frame) == 423
    save(FRAME, dict(
        secondary_precomplete_specification=True, frame_n=928, task_ids_with_exact_adaptive=783,
        task_ids_with_unknown_later_adaptive=145,
        assignment=("First public marker at k=1 uses the archived k=1 branch. The no-marker and "
                    "originally ineligible strata use the archived REF branch. The k=2 and k=4 strata "
                    "are estimated separately from their sampled native timed paths."),
        prefix_cost=("Archived paths keep the original common receiver probe and actual logical calls. "
                     "The deterministic marker introduces no model request at unselected checkpoints."),
        comparison=("Use exact full-frame k=1 P and R and minimal REF. Resample paired later timing "
                    "paths within their two original strata and leave the 783 known contributions fixed."),
        rows=frame,
    ))
    print("928-task historical frame frozen, 783 adaptive endpoints exact and 145 later endpoints unresolved", flush=True)


def endpoints(frame, sample, policy):
    if policy in ANCHOR_POLICIES:
        return [r["baseline"][policy] for r in frame]
    return [r["baseline"][r["adaptive_known_source"][policy]] if r["adaptive_known_source"] else
            sample.get(r["id"], {}).get("policies", {}).get(policy) for r in frame]


def evaluate():
    frame = read(FRAME)["rows"]
    later = read(OUT / "TIMING_TASKS.json")["tasks"]
    verified = read(OUT / "VERIFIED.json")
    assert verified["complete"] and verified["rows"] == 384
    assert len(later) == 96 and {r["id"] for r in later} == {v["id"] for v in verified["results"]}
    sample = {r["id"]: r for r in later}
    N = len(frame)
    known = np.array([r["adaptive_known_source"] is not None for r in frame])
    rng = np.random.default_rng(202612010203)
    groups = []
    for k, pop in ((2, 71), (4, 74)):
        ids = np.array([i for i, r in enumerate(frame) if r["k"] == k and r["id"] in sample])
        assert len(ids) == 24 and sum(r["k"] == k for r in frame) == pop
        draws = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=BOOT_DRAWS)
        groups.append((ids, pop, draws))
    assert known.sum() == 783 and N == 928
    policies = ANCHOR_POLICIES + ADAPTIVE_POLICIES
    paths = {p: endpoints(frame, sample, p) for p in policies}

    def metric(policy, fn):
        return np.array([fn(r) if r else np.nan for r in paths[policy]])

    def estimate(values, denominator=N, exact=False):
        if exact:
            assert np.isfinite(values).all()
            return dict(estimate=float(values.sum() / denominator),
                        exact_historical_frame=True, finite_population_se=0.)
        assert np.isfinite(values[known]).all()
        old_total = values[known].sum()
        new_total, variance = 0., 0.
        boot = np.full(BOOT_DRAWS, old_total)
        for ids, pop, draws in groups:
            vals = values[ids]
            assert np.isfinite(vals).all()
            n = len(vals)
            new_total += pop * vals.mean()
            boot += (draws @ vals) * (pop / n)
            variance += (pop / denominator)**2 * (1 - n / pop) * float(vals.var(ddof=1)) / n
        return dict(estimate=float((old_total + new_total) / denominator), known_n=783,
                    estimated_n=145, sampled_later_n=48, finite_population_se=math.sqrt(variance),
                    paired_stratified_percentile95=np.quantile(boot / denominator, [.025, .975]).tolist())

    full_won = metric("REF", lambda r: r["won"])
    eligible = np.array([r["eligible"] for r in frame])
    stats = {}
    fit = trigger_bill()
    for p in policies:
        exact = p in ANCHOR_POLICIES
        won = metric(p, lambda r: r["won"])
        lost = full_won * (1 - won) * eligible
        operating = {role: estimate(metric(p, lambda r: r["logical"][role]), exact=exact) for role in ROLES}
        stats[p] = dict(
            completion=estimate(won, exact=exact),
            harm_on_eligible=estimate(lost, denominator=884, exact=exact),
            harm_on_eligible_ref_wins=estimate(lost, denominator=423, exact=exact),
            gain_on_ref_failures=estimate(won * (1 - full_won), exact=exact),
            calls_per_task=operating,
            complete_raw_calls={str(n): {role: n * operating[role]["estimate"] +
                                        (fit[role] if pays_trigger(p) else 0) for role in ROLES} for n in VOLUMES},
        )
    pairs = {}
    for p, baseline in (("Pprogress", "P1"), ("Rprogress", "R1"), ("Pprogress", "REF"),
                        ("Rprogress", "REF"), ("Rprogress", "Pprogress")):
        a = metric(p, lambda r: r["won"])
        b = metric(baseline, lambda r: r["won"])
        exact_baseline = baseline in ANCHOR_POLICIES
        cost = {}
        for role in ROLES:
            a_role = metric(p, lambda r: r["logical"][role])
            b_role = metric(baseline, lambda r: r["logical"][role])
            op = estimate(a_role - (b_role.mean() if exact_baseline else b_role))
            fixed = (int(pays_trigger(p)) - int(pays_trigger(baseline))) * fit[role]
            cost[role] = dict(operating_delta=op, fixed_delta=fixed, complete_raw_delta={
                str(n): fixed + n * op["estimate"] for n in VOLUMES})
        difference = estimate(a - (b.mean() if exact_baseline else b))
        assert math.isclose(difference["estimate"], stats[p]["completion"]["estimate"] -
                            stats[baseline]["completion"]["estimate"], abs_tol=1e-12)
        pairs[f"{p}_vs_{baseline}"] = dict(completion_delta=difference, cost=cost)
    save(OUT / "EXACT_FRAME_SENSITIVITY.json", dict(
        secondary_only=True, primary_analysis_unchanged=True, new_model_calls=0, frame_n=N,
        historical_exact_adaptive_tasks=783, native_later_target_tasks=145, sampled_later_tasks=48,
        boot_draws=BOOT_DRAWS,
        uncertainty_note=("The known 783 adaptive branches and all full-frame original anchors are held fixed. "
                          "Both later strata resample entire paired task rows. Finite-population SE includes "
                          "the sampling fraction of each later stratum."),
        policies=stats, pairs=pairs,
    ))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("freeze", "evaluate"))
    args = cli.parse_args()
    (freeze if args.action == "freeze" else evaluate)()
