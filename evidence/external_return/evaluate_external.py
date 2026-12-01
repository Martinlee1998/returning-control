"""Score frozen decisions against the archived strict native branch outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

from external_data import (
    Decision, FAIR, OUT, SCONE, input_tasks, measure, no_query, read_gz, reference, thrifty_key,
)


def prior_rows(seed, ranking, conditional):
    rows = {}
    for name in ("raw", "failure", "rescue"):
        for policy in ("permanent", "reentry"):
            key = f"{seed}/{name}/{policy}"
            rows[name + "/" + policy] = {
                "marginal": ranking["absolute"][key]["fixed"],
                "conditional_recorded_acquisition": conditional["outputs"][
                    f"train334_cal400_target734/{seed}/{name}/conditional/{policy}"
                ]["fixed"],
            }
    return rows


def validate_native(task, hits, stored):
    domain, rid, block, _, tracks, archived_hits = stored
    assert (domain, rid, block, tracks) == (
        task.row["domain"], task.row["rid"], task.block, task.row["tracks"]
    )
    assert hits == archived_hits and all(y in (0, 1) for y in hits)
    if task.action_agrees:
        assert hits[0] == hits[1] and hits[2] == hits[3]
    for i in (1, 2):
        if task.xs[i] is None:
            assert hits[i - 1] == hits[i + 1]
    assert hits[no_query(task).arm] == hits[0]
    assert hits[reference(task).arm] == hits[3]


def envelope(fit, name, target, hits, scores):
    rank = name.rsplit("_", 1)[1]
    policy = name.rsplit("_", 1)[0]
    frozen = fit["decisions"]
    receipt = fit["calibration"][rank][policy]
    if policy == "thrifty":
        score, tie = receipt["cutoff"]
        cutoff = (float(score), bytes.fromhex(tie))
        return sum(
            y[3] > y[frozen["thrifty_maximum"][b]["arm"]] and
            thrifty_key(target[b], scores[b]["failure"][0]) < cutoff
            for b, y in hits.items()
        )
    family = ["reference", "lazy_native"] if policy == "lazy" else fit["sltd_member_names"]
    return sum(
        any(y[3] > y[frozen[n][b]["arm"]] for n in family[:receipt["index"] + 1])
        for b, y in hits.items()
    )


def score_fit(seed, train, formal, target, bill, fit, data, formal_projection, scores):
    all_tasks = formal | target
    archived = {r[2]: r for r in data["paths"][seed]["risk"]}
    hits = {b: archived[b][5] for b in all_tasks}
    formal_hits = {b: hits[b] for b in formal}
    target_hits = {b: hits[b] for b in target}
    assert formal_hits == formal_projection
    assert set(fit["formal_blocks"]) == formal.keys() and set(fit["target_blocks"]) == target.keys()
    assert fit["training_bill"] == bill
    for block, task in all_tasks.items():
        validate_native(task, hits[block], archived[block])
    risk_train = {t.block: t for t in train if "risk" in t.row["entries"]}
    for block, task in risk_train.items():
        validate_native(task, task.training_hits, archived[block])

    selected = {(r[0], r[1]) for r in archived.values()}
    background = sum(r[4] for r in data["tasks"][seed] if (r[0], r[1]) not in selected)
    training_wins = sum(archived[b][5][3] for b in risk_train)
    formal_reference_wins = sum(y[3] for y in formal_hits.values())
    assert fit["formal_reference_wins"] == formal_reference_wins
    formal_reference = measure({b: reference(t) for b, t in formal.items()}, formal_hits)
    formal_extra = sum(t.distinct_fifth for t in formal.values())
    training_fixed = bill["training_extra_initial"] + bill["training_later_calls"]
    initial = len(archived)
    assert initial == 1468
    comparison = {}
    for name, rows in fit["decisions"].items():
        if name in fit["sltd_member_names"][1:] or name == "thrifty_maximum":
            continue
        assert rows.keys() == all_tasks.keys()
        decisions = {b: Decision(**r) for b, r in rows.items()}
        for b, d in decisions.items():
            t = all_tasks[b]
            assert d.arm % 2 == (d.q4 or not t.eligible4)
            assert not d.q4 or t.eligible4
            assert not d.q5 or t.xs[1 + d.arm % 2] is not None
            if name.startswith(("thrifty", "lazy")):
                assert d.q4 == t.eligible4 and (not d.return5 or t.action_agrees)
        deployment = measure({b: decisions[b] for b in target}, target_hits)
        if name.endswith("_marginal") or name.endswith("_conditional"):
            deployment["envelope_misses"] = envelope(fit, name, target, target_hits, scores)
            assert deployment["misses"] <= deployment["envelope_misses"]
            formal_phase = dict(**formal_reference, usage="reference execution and calibration")
            formal_phase["distinct_fifth_acquisition"] = formal_extra if name == "sltd_marginal" else 0
            if name.endswith("_conditional"):
                assert deployment["misses"] == deployment["gains"] == 0
                assert all(decisions[b] == reference(t) for b, t in all_tasks.items())
        else:
            formal_phase = dict(**measure({b: decisions[b] for b in formal}, formal_hits),
                                usage="frozen-policy execution", distinct_fifth_acquisition=0)
        formal_phase["measurement_inclusive_calls"] = (
            formal_phase["later_calls"] + formal_phase["distinct_fifth_acquisition"]
        )
        comparison[name] = dict(
            deployment=deployment,
            formal=formal_phase,
            full_calls=initial + training_fixed + formal_phase["measurement_inclusive_calls"] +
            deployment["later_calls"],
            full_wins=background + training_wins + formal_phase["wins"] + deployment["wins"],
        )

    force = comparison["reference"]
    assert force["deployment"]["later_calls"] == sum(t.reference_calls for t in target.values())
    assert force["deployment"]["wins"] == sum(y[3] for y in target_hits.values())
    none = comparison["no_query"]["deployment"]
    assert none["later_calls"] == 0 and none["wins"] == sum(y[0] for y in target_hits.values())
    action_world_cases = [
        dict(block=t.block, domain=t.row["domain"], rid=t.row["rid"], entries=t.row["entries"],
             split=split, action_equal=t.action_agrees, world_equal=t.same_world4,
             same_fifth_query=t.same_fifth_query, fifth_profiles_equal=t.xs[1] == t.xs[2])
        for split, rows in (("training", train), ("formal", formal.values()), ("deployment", target.values()))
        for t in rows if not t.action_agrees and t.same_world4
    ]
    return dict(
        training_bill=bill, fixed_risk_initial_calls=initial, target_initial_calls=len(target),
        background_wins=background, training_reference_wins=training_wins,
        formal_reference_wins=formal_reference_wins, formal_full_bank_extra_fifth=formal_extra,
        conditional_reference_only_full_calls=force["full_calls"],
        sltd_conditional_full_calls_if_full_formal_bank_purchased=force["full_calls"] + formal_extra,
        action_world_distinctions=action_world_cases, source_endpoint_checks=len(archived),
        cells=comparison,
    )


def main(decision_file, output):
    assert decision_file.is_file(), "Freeze the policy decisions before opening deployment outcomes."
    frozen = read_gz(decision_file)
    archive = read_gz(SCONE / "scone_numeric.json.gz")
    formal_hits = read_gz(OUT / "external_formal_hits.json.gz")
    scores = read_gz(FAIR / "rankings.json.gz")
    ranking = json.loads((FAIR / "results.json").read_text(encoding="utf8"))
    conditional = json.loads((OUT.parent / "conditional_risk/conditional_results.json").read_text(encoding="utf8"))
    report = dict(schema=1, decisions_sha256=hashlib.sha256(decision_file.read_bytes()).hexdigest(), fits={})
    for seed, train, formal, target, bill in input_tasks():
        cells = score_fit(seed, train, formal, target, bill, frozen["fits"][seed], archive,
                          formal_hits[seed], scores["fits"][seed]["scores"])
        cells["existing_ranking_cells"] = prior_rows(seed, ranking, conditional)
        archived_ref = cells["existing_ranking_cells"]["raw/permanent"]["conditional_recorded_acquisition"]
        assert [cells["cells"]["reference"]["deployment"][k] for k in ("later_calls", "wins", "misses")] == [
            archived_ref[k] for k in ("deployment_calls", "deployment_wins", "misses")
        ]
        report["fits"][seed] = cells
        print(seed, {p: (r["deployment"]["later_calls"], r["full_calls"], r["deployment"]["wins"],
                         r["deployment"]["misses"]) for p, r in cells["cells"].items()})
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--decisions", type=Path, default=OUT / "external_decisions.json.gz")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    main(args.decisions, args.output)
