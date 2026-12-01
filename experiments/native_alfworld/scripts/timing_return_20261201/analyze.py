"""Design-weighted timing pilot, paired uncertainty, and complete expert-call frontiers."""
from collections import Counter
from contextlib import closing
from itertools import product
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from scripts.learned_return_20261201.extract import public_features
from scripts.revision_20261130.interactive.collection_timing import collection_timing
from scripts.timing_return_20261201.collect import (
    ARMS, FORMAL, OUT, TIMES, WINDOW, load_design, read, record_path, reference, save,
)

ROLES = ("base", "expert")
P = ("P1", "P2", "P4", "REF", "Pprogress")
R = ("R1", "R2", "R4", "REF", "Rprogress")
POLICIES = tuple(dict.fromkeys(P + R))
VOLUMES = (800, 5000, 10000, 20000)
CALIBRATION_N = 800
BOOT_DRAWS = 4000


def pays_trigger(policy):
    return policy in R and policy != "REF"


def calls_by_role(calls):
    by_role = {role: set() for role in ROLES}
    for c in calls:
        ident = c.get("physical_source", "formal"), c["physical_id"]
        by_role[c["role"]].add(ident)
    return by_role


def trigger_bill():
    total = Counter()
    fit = read(FORMAL / "FIT.json")["tasks"]
    for task in fit:
        row = read(FORMAL / "fit" / "permanent" / (task["id"] + ".json"))
        relevant = (c for c in row["calls"] if row["entry"] is None or c["step"] < row["entry"] + WINDOW)
        total.update({role: len(ids) for role, ids in calls_by_role(relevant).items()})
    return {"tasks": len(fit), **total}


def progress_choice(ref, eligible):
    if eligible:
        initial = ref["initial_state"]["observation"]
        for k in (1, 2, 4):
            t = ref["entry"] + k - 1
            trace = ref["trace"]
            if t >= len(trace) or trace[t]["native_done"] or trace[t]["native_won"]:
                break
            public = dict(
                your_task=initial.split("Your task is to:")[-1].strip(),
                history=[{n: h[n] for n in ("action", "observation")} for h in trace[:t + 1]],
                current_observation=trace[t]["observation"],
                current_menu={str(i): a for i, a in enumerate(trace[t]["admissible_commands"])},
            )
            features = public_features(public, "", 0., False, 0.)
            if (features["target_held"] == 1 or
                    features["goal_count"] == 2 and features["confirmed_placed_count"] > 0):
                return k
    return 8


def summaries(row, ref, intended, slot):
    calls = row["calls"]
    last_role = {c["step"]: c["role"] for c in calls}
    action_roles = Counter(last_role[t] for t in range(len(row["trace"])))
    release = None
    if row["entry"] is not None:
        if intended == 1 and slot:
            release = 1
        elif intended in TIMES and row["release_step"] is not None:
            release = intended
        elif row["entry"] + WINDOW < len(row["trace"]) and last_role[row["entry"] + WINDOW] == "base":
            release = WINDOW
    logical = Counter(c["role"] for c in calls)
    source_logical = Counter(f'{c.get("physical_source", "formal")}_{c["role"]}' for c in calls)
    ref_calls, alt_calls = calls_by_role(ref["calls"]), calls_by_role(calls)
    acquisition = {role: len(ref_calls[role] | alt_calls[role]) for role in ROLES}
    return dict(won=row["outcome"], intended=intended, release=release, native_actions=len(row["trace"]),
                reentry=row["reentry"], logical={role: logical[role] for role in ROLES},
                executed={role: action_roles[role] for role in ROLES}, source_logical=dict(source_logical),
                hypothetical_cutoff_acquisition=acquisition,
                fallback_reason=row.get("fallback_reason"), execution_status=row["execution_status"])


def task_rows(verified):
    rows = []
    for task, old in load_design():
        path, ref, eligible = reference(task, old)
        k = progress_choice(ref, eligible)
        expected = f"ready_at_{k}" if k in (1, 2, 4) else (
            "eligible_no_marker" if eligible else "ineligible_at_1")
        assert task["stratum"] == expected
        policies = {"REF": summaries(ref, ref, 8, eligible)}
        for arm, short in zip(ARMS, ("P", "R"), strict=True):
            first = read(path.parent.parent / arm / path.name)
            policies[short + "1"] = summaries(first, ref, 1, eligible)
            for timing in TIMES:
                row = read(record_path(task, timing, arm))
                c = verified[task["id"]][timing, arm]
                logical = Counter(f'{x["physical_source"]}_{x["role"]}' for x in row["calls"])
                if (row["task"]["id"] != task["id"] or row["k"] != timing or row["arm"] != arm or
                        row["outcome"] != c["won"] or len(row["trace"]) != c["steps"] or
                        dict(logical) != c["logical_calls"]):
                    raise ValueError(f"record disagrees with native verification for {task['id']} k{timing} {arm}")
                policies[short + str(timing)] = summaries(row, ref, timing, eligible)
            selected = policies["REF" if k == 8 else short + str(k)]
            policies[short + "progress"] = selected
        rows.append(dict(id=task["id"], room=task["room"], stratum=expected, eligible=eligible,
                         weight=task["population_weight"], frame_n=task["population_n"],
                         adaptive_k=k, policies=policies))
    return rows


class Design:
    def __init__(self, rows):
        self.rows = rows
        self.weights = np.array([x["weight"] for x in rows])
        self.frame_n = int(self.weights.sum().round())
        assert self.frame_n == 928
        self.groups = self.group_indices("stratum")
        self.rooms = self.group_indices("room")
        self.draws = self.bootstrap_weights()
        self.delete = self.leave_room_out_weights()

    def group_indices(self, field):
        labels = np.array([x[field] for x in self.rows])
        return {k: np.flatnonzero(labels == k) for k in sorted(set(labels))}

    def bootstrap_weights(self):
        rng = np.random.default_rng(202612010202)
        weights = np.zeros((BOOT_DRAWS, len(self.rows)))
        for ids in self.groups.values():
            weights[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)),
                                               size=BOOT_DRAWS) * self.weights[ids]
        return weights

    def leave_room_out_weights(self):
        result = {}
        for room, dropped in self.rooms.items():
            weights = self.weights.copy()
            weights[dropped] = 0
            for ids in self.groups.values():
                total = weights[ids].sum()
                if total:
                    weights[ids] *= self.weights[ids].sum() / total
            if math.isclose(weights.sum(), self.frame_n):
                result[room] = weights
        return result

    def mean(self, values):
        return float(self.weights @ values / self.frame_n)

    def describe(self, values, denominator=None):
        denom = np.ones(len(self.rows)) if denominator is None else denominator
        weight_denom = self.weights @ denom
        if not weight_denom:
            return dict(estimate=None, paired_stratified_percentile95=None, finite_population_se=None)
        point = float(self.weights @ values / weight_denom)
        boot_denoms = self.draws @ denom
        use = boot_denoms > 0
        interval = np.quantile((self.draws @ values)[use] / boot_denoms[use], [.025, .975]).tolist()
        linearized = values - point * denom
        variance = 0.0
        for ids in self.groups.values():
            n, N = len(ids), self.rows[ids[0]]["frame_n"]
            variance += (N / weight_denom)**2 * (1 - n / N) * float(np.var(linearized[ids], ddof=1)) / n
        return dict(estimate=point, paired_stratified_percentile95=interval, finite_population_se=math.sqrt(variance))


def stats_for_policy(design, policy, data, fit):
    ref, alt = data["REF"], data[policy]
    eligible = np.array([r["eligible"] for r in design.rows], dtype=int)
    loss = ref["won"] * (1 - alt["won"])
    gains = (1 - ref["won"]) * alt["won"]
    mean = design.describe
    released = alt["release"] > 0
    role_metrics = {role: dict(
        deployment_calls_per_task=mean(alt[role]),
        executed_native_actions_per_task=mean(alt["actions_" + role]),
        original_trigger_fixed_calls=fit[role] if pays_trigger(policy) else 0,
        hypothetical_calibration_union_per_task=mean(alt["union_" + role]) if policy != "REF" else None,
    ) for role in ROLES}
    return dict(
        completion=mean(alt["won"]), raw_sample_wins=int(alt["won"].sum()),
        wins_lost_on_ref_successes=mean(loss), gains_on_ref_failures=mean(gains),
        raw_sample_ref_losses=int(loss.sum()), raw_sample_ref_failure_gains=int(gains.sum()),
        eligible_harm=mean(loss * eligible, eligible),
        eligible_ref_win_harm=mean(loss * eligible, eligible * ref["won"]),
        raw_eligible_losses=int((loss * eligible).sum()), raw_eligible_count=int(eligible.sum()),
        raw_eligible_ref_wins=int((eligible * ref["won"]).sum()),
        actual_release_rates={str(k): mean((alt["release"] == k).astype(int)) for k in (0, 1, 2, 4, 8)},
        sampled_release_counts={str(k): int(np.sum(alt["release"] == k)) for k in (0, 1, 2, 4, 8)},
        mean_release_among_returned=mean(alt["release"], released),
        raw_reentries=int(alt["reentered"].sum()), roles=role_metrics,
    )


def comparisons(design, candidate, baseline, data, fit):
    a, b, ref = data[candidate], data[baseline], data["REF"]
    win_delta = a["won"] - b["won"]
    gain = (win_delta == 1).astype(int)
    loss = (win_delta == -1).astype(int)
    both_return = (a["release"] > 0) & (b["release"] > 0)
    earlier = both_return & (a["release"] < b["release"])
    same_return = both_return & (a["release"] == b["release"])
    rescue = gain * ref["won"]
    spoil = loss * ref["won"]
    expert_delta = a["expert"] - b["expert"]
    raw_fit_delta = {role: (int(pays_trigger(candidate)) - int(pays_trigger(baseline))) * fit[role]
                     for role in ROLES}
    digest = dict(
        candidate=candidate, baseline=baseline, completion_delta=design.describe(win_delta),
        raw_gain=int(gain.sum()), raw_loss=int(loss.sum()),
        ref_win_rescue=design.describe(rescue), ref_win_spoil=design.describe(spoil),
        ref_win_net_rescue=design.describe(rescue - spoil),
        raw_ref_win_rescues=[dict(id=r["id"], room=r["room"], same_release=bool(same_return[i]))
                            for i, r in enumerate(design.rows) if rescue[i]],
        raw_ref_win_spoils=[dict(id=r["id"], room=r["room"], same_release=bool(same_return[i]))
                           for i, r in enumerate(design.rows) if spoil[i]],
        ref_failure_gain=design.describe(gain * (1 - ref["won"])),
        ref_failure_loss=design.describe(loss * (1 - ref["won"])),
        candidate_returns_earlier=int(earlier.sum()),
        candidate_returns_later=int((both_return & (a["release"] > b["release"])).sum()),
        candidate_alone_returns=int(((a["release"] > 0) & (b["release"] == 0)).sum()),
        baseline_alone_returns=int(((b["release"] > 0) & (a["release"] == 0)).sum()),
        weighted_candidate_returns_earlier=design.mean(earlier),
        same_actual_release=int(same_return.sum()),
        stratum={}, room={}, leave_room_out={}, costs={},
    )
    for label, groups in (("stratum", design.groups), ("room", design.rooms)):
        for name, ids in groups.items():
            digest[label][name] = dict(
                n=len(ids), gain=int(gain[ids].sum()), loss=int(loss[ids].sum()),
                ref_win_rescues=int(rescue[ids].sum()), ref_win_spoils=int(spoil[ids].sum()),
                expert_delta_mean=float(expert_delta[ids].mean()),
                design_weighted_completion_delta=float(np.average(win_delta[ids], weights=design.weights[ids])),
            )
    for room, weights in design.delete.items():
        digest["leave_room_out"][room] = dict(
            completion_delta=float(weights @ win_delta / design.frame_n),
            expert_delta_per_task=float(weights @ expert_delta / design.frame_n),
            ref_win_net_rescue=float(weights @ (rescue - spoil) / design.frame_n),
            candidate_returns_earlier=bool(weights @ earlier > 0),
        )
    for role in ROLES:
        delta = a[role] - b[role]
        c = a["union_" + role] if candidate != "REF" else np.zeros(len(design.rows))
        d = b["union_" + role] if baseline != "REF" else np.zeros(len(design.rows))
        hypothetical_delta = design.mean(c - d) * CALIBRATION_N
        operating_delta = design.describe(delta)
        avg = operating_delta["estimate"]
        premium = raw_fit_delta[role]
        conditional_premium = premium + hypothetical_delta
        lo, hi = operating_delta["paired_stratified_percentile95"]
        digest["costs"][role] = dict(
            operating_delta_per_task=operating_delta,
            executed_actions_delta_per_task=design.describe(a["actions_" + role] - b["actions_" + role]),
            raw_upfront_delta=premium, raw_break_even_tasks=math.ceil(premium / -avg) if premium > 0 and avg < 0 else None,
            hypothetical_cutoff_acquisition_delta=hypothetical_delta,
            hypothetical_cutoff_upfront_delta=conditional_premium,
            hypothetical_cutoff_break_even_tasks=math.ceil(conditional_premium / -avg)
            if conditional_premium > 0 and avg < 0 else None,
            by_deployment={str(n): dict(
                raw_complete_delta=premium + n * avg,
                raw_percentile95=[premium + n * lo, premium + n * hi],
                hypothetical_cutoff_complete_delta=premium_and_estimate(
                    premium, design.describe(n * delta + CALIBRATION_N * (c - d))),
            ) for n in VOLUMES},
        )
    return digest


def premium_and_estimate(premium, summary):
    return dict(estimate=premium + summary["estimate"],
                paired_stratified_percentile95=[premium + v for v in summary["paired_stratified_percentile95"]],
                finite_population_se=summary["finite_population_se"])


def arrays(rows):
    result = {}
    for p in POLICIES:
        values = [r["policies"][p] for r in rows]
        result[p] = {
            "won": np.array([v["won"] for v in values], dtype=int),
            "release": np.array([v["release"] or 0 for v in values], dtype=int),
            "reentered": np.array([v["reentry"] is not None for v in values], dtype=int),
        }
        for role in ROLES:
            result[p][role] = np.array([v["logical"][role] for v in values], dtype=int)
            result[p]["actions_" + role] = np.array([v["executed"][role] for v in values], dtype=int)
            result[p]["union_" + role] = np.array([v["hypothetical_cutoff_acquisition"][role] for v in values], dtype=int)
    return result


def physical_accounts():
    with closing(sqlite3.connect(f"file:{OUT / 'physical.sqlite'}?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT id,role,directory,result FROM calls").fetchall()
        budget = db.execute(
            """SELECT count(*),coalesce(sum(known),0),
                      coalesce(sum(CASE WHEN known IS NULL THEN reserved ELSE 0 END),0),
                      coalesce(sum(known IS NULL),0) FROM provider_charges"""
        ).fetchone()
    counts = {role: Counter() for role in ROLES}
    local_ids = set()
    for path in OUT.glob("launch-*/gpu_batch_*.json"):
        local_ids.update(read(path)["ids"])
    for ident, role, directory, raw in rows:
        status = "unsettled" if raw is None else json.loads(raw)["status"]
        counts[role]["ledger_rows"] += 1
        counts[role]["predispatch_input_limit"] += int(status == "input_limit")
        counts[role]["requests_with_dispatch_artifact"] += (
            int(ident in local_ids) if role == "base" else
            int(any(Path(directory).glob("*.request.json")))
        )
        counts[role]["status_" + status] += 1
    logical = Counter()
    branch_status, branch_error, fallbacks = Counter(), Counter(), Counter()
    unique = {f"{source}_{role}": set() for source, role in product(("formal", "pilot"), ROLES)}
    for task, _ in load_design():
        for k, arm in product(TIMES, ARMS):
            row = read(record_path(task, k, arm))
            branch_status[row["execution_status"]] += 1
            if row["error"]:
                branch_error[row["error"]] += 1
            if row["fallback_reason"]:
                fallbacks[row["fallback_reason"]] += 1
            for c in row["calls"]:
                key = f'{c["physical_source"]}_{c["role"]}'
                logical[key] += 1
                unique[key].add(c["physical_id"])
    return dict(
        actual_research_ledger=counts, new_provider_charge_rows=budget[0],
        known_peak_usd=budget[1] / 1e9, unknown_reserved_usd=budget[2] / 1e9,
        unknown_reservations=budget[3], total_reserved_or_known_usd=(budget[1] + budget[2]) / 1e9,
        new_provider_hard_cap_usd=3,
        acquired_branch_logical_calls_with_multiplicity=logical,
        distinct_referenced_receipts={k: len(v) for k, v in unique.items()},
        acquired_branch_status=dict(branch_status), acquired_branch_policy_errors=dict(branch_error),
        acquired_branch_fallbacks=dict(fallbacks),
        timing=collection_timing([OUT]),
    )


def pair_key(candidate, baseline):
    return f"{candidate}_vs_{baseline}"


def frontier(data, comparisons_by_pair):
    result = {}
    for n in VOLUMES:
        policies = {}
        for p in POLICIES:
            stats = data[p]
            roles = {}
            for role, m in stats["roles"].items():
                fixed = m["original_trigger_fixed_calls"]
                operating = m["deployment_calls_per_task"]["estimate"]
                hypothetical = (m["hypothetical_calibration_union_per_task"] or {}).get("estimate", 0)
                roles[role] = dict(raw_total=fixed + n * operating, trigger_fixed=fixed,
                                   deployment_calls=n * operating,
                                   hypothetical_cutoff_acquisition=CALIBRATION_N * hypothetical,
                                   hypothetical_cutoff_total=fixed + n * operating + CALIBRATION_N * hypothetical)
            policies[p] = dict(completion=stats["completion"]["estimate"], roles=roles)
        p_frontier = []
        for p in P:
            here = policies[p]
            x, y = here["roles"]["expert"]["raw_total"], here["completion"]
            dominators = []
            for q in P:
                other = policies[q]
                xx, yy = other["roles"]["expert"]["raw_total"], other["completion"]
                if xx <= x + 1e-9 and yy >= y - 1e-12 and (xx < x - 1e-9 or yy > y + 1e-12):
                    dominators.append(q)
            here["P_dominators"] = dominators
            if not dominators:
                p_frontier.append(p)
        candidates = {}
        for candidate, same in zip(R, P, strict=True):
            if candidate == "REF":
                continue
            at_same_timing = comparisons_by_pair[pair_key(candidate, same)]
            rescue_rooms = sorted({row["room"] for row in at_same_timing["raw_ref_win_rescues"] if row["same_release"]})
            same_timing_gate = len(rescue_rooms) >= 2 and at_same_timing["ref_win_net_rescue"]["estimate"] > 0
            pairs = {p: comparisons_by_pair[pair_key(candidate, p)] for p in P}
            cost = lambda d: d["costs"]["expert"]["by_deployment"][str(n)]["raw_complete_delta"]
            affordable_P = [p for p, d in pairs.items() if cost(d) >= -1e-9]
            earlier_and_ahead = [
                p for p, d in pairs.items() if cost(d) <= 1e-9
                and d["candidate_returns_earlier"] > 0 and d["completion_delta"]["estimate"] > 0
            ]
            strictly_above = bool(affordable_P) and all(
                pairs[p]["completion_delta"]["estimate"] > 0 for p in affordable_P)
            rooms_reversing = []
            for room in at_same_timing["leave_room_out"]:
                if at_same_timing["leave_room_out"][room]["ref_win_net_rescue"] <= 0:
                    rooms_reversing.append(room)
                    continue
                room_pairs = {
                    p: (d["leave_room_out"][room]["completion_delta"],
                        d["costs"]["expert"]["raw_upfront_delta"] +
                        n * d["leave_room_out"][room]["expert_delta_per_task"])
                    for p, d in pairs.items()
                }
                room_affordable_P = [p for p, (_, d) in room_pairs.items() if d >= -1e-9]
                room_earlier_and_ahead = [
                    p for p, (win, d) in room_pairs.items() if d <= 1e-9 and win > 0
                    and pairs[p]["leave_room_out"][room]["candidate_returns_earlier"]
                ]
                if (not room_earlier_and_ahead or not room_affordable_P or
                        any(room_pairs[p][0] <= 0 for p in room_affordable_P)):
                    rooms_reversing.append(room)
            candidates[candidate] = dict(
                same_timing_net_ref_win_rescue_and_two_rooms=same_timing_gate,
                verified_rescue_rooms=rescue_rooms, cost_feasible_P=affordable_P,
                earlier_and_ahead_vs_P=earlier_and_ahead, strictly_above_budget_feasible_P=strictly_above,
                raw_gates_pass=bool(same_timing_gate and earlier_and_ahead and strictly_above),
                leave_one_room_out_reversals=rooms_reversing,
            )
        result[str(n)] = dict(policies=policies, P_frontier=p_frontier, R_candidate_gates=candidates)
    return result


def report():
    verified = read(OUT / "VERIFIED.json")
    wanted = {task["id"]: task for task, _ in load_design()}
    checks = verified["results"]
    if (verified["complete"] is not True or verified["tasks"] != 96 or verified["rows"] != 384 or
            len(checks) != 96 or {row["id"] for row in checks} != set(wanted)):
        raise ValueError("analysis requires completed native verification of exactly the 96 frozen games")
    verified_by_task = {}
    for row in checks:
        branches = row["checks"]
        if len(branches) != 4 or {(c["k"], c["arm"]) for c in branches} != set(product(TIMES, ARMS)):
            raise ValueError(f"incomplete native verification for {row['id']}")
        verified_by_task[row["id"]] = {(c["k"], c["arm"]): c for c in branches}
    rows = task_rows(verified_by_task)
    design, data, fit = Design(rows), arrays(rows), trigger_bill()
    stats = {p: stats_for_policy(design, p, data, fit) for p in POLICIES}
    pairs = set(product(R, P)) | set(product(P, P)) | set(product(R, R))
    pair_stats = {pair_key(a, b): comparisons(design, a, b, data, fit) for a, b in sorted(pairs)}
    report_data = dict(
        development_only=True, tasks=len(rows), target_frame_tasks=design.frame_n,
        sampling_strata={label: dict(sample_n=len(ids), frame_n=rows[ids[0]]["frame_n"])
                         for label, ids in design.groups.items()},
        observed_rooms=len(design.rooms), bootstrap_draws=BOOT_DRAWS,
        uncertainty_note=("Paired stratified task bootstrap, design-weighted point estimates and finite-population SE. "
                          "Leave-one-room-out restandardizes each stratum. Sparse paired events and historical "
                          "room restrictions limit interpretation."),
        release_timing_note=("Times count expert-prefix actions. A diagnostic fallback that reaches an "
                             "actual receiver action after the window is counted as k=8."),
        original_fixed_trigger_cost=fit, raw_cutoff_cost=0,
        calibration_planning_note=("Conditional use of the raw operating rates after 800 calibration acquisitions. "
                                   "Post-cutoff operating rates at 0.5% are unobserved. Generic cutoff costs "
                                   "exclude any separately required new learned-label bank."),
        raw_empirical_harm_only=True, known_historical_frame_denominators=dict(eligible=884, eligible_ref_win=423),
        policies=stats, comparisons=pair_stats,
        primary_timing_diagnostics=["Pprogress_vs_P1", "Rprogress_vs_R1"],
        frontier=frontier(stats, pair_stats), research_acquisition=physical_accounts(),
    )
    save(OUT / "TIMING_ANALYSIS.json", report_data)
    save(OUT / "TIMING_TASKS.json", dict(tasks=rows))
    write_summary(report_data)
    return report_data


def write_summary(data):
    def number(x):
        return f"{x:,.1f}"

    def pct(x):
        return f"{x * 100:.2f}%"

    def points(x):
        return f"{x * 100:+.2f} pp"

    effort = data["research_acquisition"]
    lines = [
        "# Native timed handback development pilot", "",
        f"The pilot replay-verified all 384 later branches on 96 sampled tasks across {data['observed_rooms']} "
        "rooms. Estimates use the frozen 928-task historical frame. Raw loss counts and paired intervals "
        "describe this pilot. A deployment using a fitted 0.5% cutoff remains unobserved.", "",
        "## Native outcomes and calls", "",
        "| Policy | Weighted completion | Sample wins | Eligible REF-win losses | Receiver calls/task | Expert calls/task |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for p in POLICIES:
        stats = data["policies"][p]
        roles = stats["roles"]
        lines.append(
            f"| {p} | {pct(stats['completion']['estimate'])} | {stats['raw_sample_wins']} | "
            f"{stats['raw_eligible_losses']}/{stats['raw_eligible_ref_wins']} | "
            f"{number(roles['base']['deployment_calls_per_task']['estimate'])} | "
            f"{number(roles['expert']['deployment_calls_per_task']['estimate'])} |"
        )
    lines += ["", "## Primary paired comparisons", "",
              "| Candidate | Baseline | Paired wins gained/lost | Weighted completion difference | Paired 95% interval |",
              "|---|---|---:|---:|---:|"]
    for key in data["primary_timing_diagnostics"]:
        d = data["comparisons"][key]
        interval = d["completion_delta"]["paired_stratified_percentile95"]
        lines.append(
            f"| {d['candidate']} | {d['baseline']} | {d['raw_gain']}/{d['raw_loss']} | "
            f"{points(d['completion_delta']['estimate'])} | {points(interval[0])} to {points(interval[1])} |"
        )
    lines += ["", "## Same-time re-entry versus permanent return", "",
              "| Timing | R gains/losses overall | REF-win rescues/spoils | Rescue rooms | Added expert calls/task |",
              "|---|---:|---:|---:|---:|"]
    for r, p in zip(R, P, strict=True):
        label = "k=8" if r == "REF" else r[1:]
        d = data["comparisons"][pair_key(r, p)]
        rescued = d["raw_ref_win_rescues"]
        lines.append(
            f"| {label} | {d['raw_gain']}/{d['raw_loss']} | "
            f"{len(rescued)}/{len(d['raw_ref_win_spoils'])} | "
            f"{len({a['room'] for a in rescued if a['same_release']})} | "
            f"{d['costs']['expert']['operating_delta_per_task']['estimate']:+.2f} |"
        )
    lines += ["", "## Complete expert budget", "",
              "| Deployments | Permanent frontier | R candidates meeting raw gates | Candidates stable under room deletion |",
              "|---|---|---|---|"]
    for n in VOLUMES:
        f = data["frontier"][str(n)]
        qualified = [p for p, q in f["R_candidate_gates"].items() if q["raw_gates_pass"]]
        robust = [p for p in qualified if not f["R_candidate_gates"][p]["leave_one_room_out_reversals"]]
        lines.append(f"| {n:,} | {', '.join(f['P_frontier'])} | {', '.join(qualified) or 'None'} | "
                     f"{', '.join(robust) or 'None'} |")
    fit = data["original_fixed_trigger_cost"]
    lines.append("")
    lines.append(
        f"Raw R includes the original {fit['tasks']}-task trigger fit "
        f"({fit['base']} receiver and {fit['expert']} expert calls). "
        "Raw P and REF have zero fitted-cutoff acquisition. "
        "The JSON contains all comparator pairs, paired uncertainty, room deletion, both role costs, "
        "and the hypothetical charge for 800 calibration acquisitions."
    )
    lines += ["", "## Research acquisition", "",
              f"The pilot issued {effort['actual_research_ledger']['expert']['requests_with_dispatch_artifact']:,} "
              "provider requests with dispatch artifacts and completed "
              f"{effort['actual_research_ledger']['base']['requests_with_dispatch_artifact']:,} "
              "new receiver evaluations. "
              f"Known peak-rate provider charges were ${effort['known_peak_usd']:.6f}. "
              f"Unresolved reservations were ${effort['unknown_reserved_usd']:.6f}. "
              "Logical branch calls also include exact historical and pilot-ledger reuse."]
    path = OUT / "TIMING_SUMMARY.md"
    text = "\n".join(lines) + "\n"
    if path.exists():
        assert path.read_text() == text
    else:
        with path.open("x") as f:
            f.write(text)


def plot(data):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(11, 8), layout="constrained")
    FigureCanvasAgg(fig)
    for ax, volume in zip(fig.subplots(2, 2).flat, VOLUMES, strict=True):
        table = data["frontier"][str(volume)]
        policies = table["policies"]
        x = lambda p: policies[p]["roles"]["expert"]["raw_total"] / 1000
        y = lambda p: policies[p]["completion"] * 100
        front = sorted(table["P_frontier"], key=x)
        ax.plot([x(p) for p in front], [y(p) for p in front], color="#177b85", lw=1, alpha=.55)
        for i, p in enumerate(POLICIES):
            color = "#b05227" if pays_trigger(p) else "#177b85"
            ax.scatter(x(p), y(p), marker="s" if pays_trigger(p) else "o", color=color, s=19)
            ax.annotate(p, (x(p), y(p)), xytext=(4, 5 if i % 2 == 0 else -9),
                        textcoords="offset points", fontsize=7, color=color)
        ax.set_title(f"{volume:,} deployments")
        ax.set_xlabel("Total expert calls (thousands)")
        ax.set_ylabel("Native completion (%)")
        ax.margins(x=.15, y=.18)
        ax.grid(alpha=.22)
    fig.suptitle("Raw timing policies on the historical room frame")
    fig.savefig(OUT / "TIMING_FRONTIER.png", dpi=175)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-existing", action="store_true")
    parsed = parser.parse_args()
    if parsed.plot_existing:
        plot(read(OUT / "TIMING_ANALYSIS.json"))
    else:
        report()
