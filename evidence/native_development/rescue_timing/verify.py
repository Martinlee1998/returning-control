"""Replay the three rescue-timing stages with Python and NumPy, using shared native evidence."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "source"))

from scripts.rescue_timing_20261201 import analyze, diagnose, controller_packet


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_gzip(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return json.load(f)


def lines(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return list(map(json.loads,f))


def near(a,b):
    assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12),(a,b)


def replay_diagnosis(archive):
    saved = sys.argv
    try:
        replace=["diagnose", "--replay", str(HERE/"phase1"), "--archived-data", str(archive)]
        sys.argv=replace
        diagnose.main()
    finally:
        sys.argv=saved
    output = load(HERE/"phase1"/"RESULTS.json")
    independent=load(HERE/"independent"/"PHASE1_AUDIT.json")
    assert independent["approved"] and output["native_probe_authorization_gates_passed"]
    assert (independent["original_eligible"],independent["original_eligible_ref_wins"])==(639,373)
    assert independent["chronology_counts"]==load(HERE/"phase1"/"EXTRACTION.json")["counts"]
    oracle=output["gate_one"]
    assert independent["oracle"]["min_cost_witness"]["expert"]==oracle["minimum_operating_expert_for_target"]
    assert independent["oracle"]["max_wins_witness"]["wins"]==oracle["maximum_wins_at_budget"]
    for label,pair in independent["matched_predictions"].items():
        theory=output["cross_room_update"]["heads"][label]
        assert pair["passed"]==theory["gate_satisfied"]
        for phase in ("at_release","after_one"):
            near(pair[phase]["pooled"],theory["pooled"][phase]["all_matched"]["average_precision"])
            expected=[c["scores"][phase]["all_matched"]["average_precision"] for c in theory["folds"]]
            for a,b in zip(pair[phase]["per_band"],expected,strict=True):
                near(a,b)
    return {"oracle":oracle,"public_signal":output["cross_room_update"],
            "native_probe_authorization_gates_passed":output["native_probe_authorization_gates_passed"]}


def seed_order(seed,row):
    tid=row["id"]
    return hashlib.sha256(f"{seed}|{tid}".encode()).hexdigest(),tid


def sample(native):
    cfg=load(HERE/"CONFIG.json")
    roster=load(HERE/"ROSTER.json")
    bands={k:[r for r in native.values() if r["band"]==k] for k in range(3)}
    selected=[r for b in bands.values() for r in sorted(b,key=lambda z:seed_order(cfg["selection_seed"],z))[:60]]
    selected.sort(key=lambda z:seed_order(cfg["execution_seed"],z))
    assert [r["id"] for r in selected]==[r["id"] for r in roster["tasks"]]
    assert len(selected)==cfg["tasks"]==roster["tasks_selected"]==180
    band_sizes={k:len(v) for k,v in bands.items()}
    for expected,row in zip(roster["tasks"],selected,strict=True):
        assert all(expected[k]==row[k] for k in ("id","room","family","band"))
        near(expected["sampling_weight"],band_sizes[row["band"]]/60)
    assert band_sizes=={int(k):v for k,v in roster["frame_size_per_band"].items()}
    return selected,band_sizes


def check_anchors(reported,past):
    for arm,z in reported.items():
        if arm in past:
            assert all(z[k]==past[arm][k] for k in ("won","calls","native_steps")),(arm,z)


def replay_delays(native):
    selected,counts=sample(native)
    expected=load_gzip(HERE/"phase2"/"EXPECTED.json.gz")
    assert counts=={int(k):v for k,v in expected["frame_sizes"].items()}
    rows=lines(HERE/"phase2"/"NATIVE_NUMERICAL.jsonl.gz")
    for t,h in zip(rows,selected,strict=True):
        assert all(t[k]==h[k] for k in ("id","room","family","band"))
        assert t["originally_eligible"]==h["eligible"]
        check_anchors(t["arms"],h["branches"])
    indexed={r["id"]:r for r in rows}
    examples=load(HERE/"EXAMPLES.json")["examples"]
    assert len(examples)==2
    signs=[]
    for e in examples:
        b=indexed[e["id"]]["arms"]
        assert e["room"]==indexed[e["id"]]["room"]
        for arm,x in e["arms"].items():
            assert all(b[arm][k]==x[k] for k in ("won","native_steps","burst_start"))
        signs.append(int(b["D0"]["won"])-int(b["D2"]["won"]))
    assert set(signs)=={-1,1}
    metadata=expected["collection"]["verification"]
    assert metadata["scheduled_paths"]==540
    assert sum(t["arms"][a]["native_steps"] for t in rows for a in analyze.DELAY)==metadata["native_steps"]==12842
    analyze.verify_collection(rows,expected["collection"])
    result=analyze.evaluate(rows,counts)
    analyze.compare_numeric(json.loads(json.dumps(result,allow_nan=False)),expected["analysis"])
    audit=load(HERE/"independent"/"PHASE2_AUDIT.json")
    assert audit["passed"]==result["mechanism"]["passed"]
    assert audit["oracle_wins"]==result["mechanism"]["oracle"]["raw_wins"]
    assert audit["wins"]=={k:result["arms"][k]["raw"]["wins"] for k in audit["wins"]}
    raw=result["comparisons"]["D2_to_D0"]
    assert (raw["whole_sample"]["gains"],raw["whole_sample"]["losses"])==(
        audit["paired_counts"]["D0_only"],audit["paired_counts"]["D2_only"])
    assert result["mechanism"]["any_ref_win_rescue"]["raw"]==audit["paired_counts"]["rescued"]
    for key,a in audit["mean_D0_minus_D2"].items():
        near(raw["weighted_differences_to_736"][key]/736,a)
        for l,r in zip(raw["percentile95_room_bootstrap_per_game"][key],audit["ci_D0_minus_D2"][key],strict=True):
            near(l,r)
    print("Verified 180 allocated games, 540 rescue branches, matched controls and weighted room comparisons.")
    return result,metadata["physical_accounts"],selected


def replay_controller(native,selected):
    frame=lines(HERE/"stage3"/"ROWS.jsonl.gz")
    expected=load_gzip(HERE/"stage3"/"EXPECTED.json.gz")
    assert expected["config"]==load(HERE/"STAGE3_CONFIG.json")
    training_by_band={b:{x["id"] for x in selected if x["band"]==b} for b in range(3)}
    for k,m in expected["models"].items():
        assert set(m["training_ids"])==training_by_band[int(k)]
    assert len(frame)==len({x["public"]["id"] for x in frame})==len(native)==736
    for row in frame:
        pr=row["public"]
        h=native[pr["id"]]
        assert all(pr[k]==h[k] for k in ("room","family","band","eligible"))
        check_anchors(row["historical_controls"]["branches"],h["branches"])
        check_anchors({a:dict(x,calls={role:sum(c[1]==role for c in x["calls"]) for role in ("base","expert")})
                      for a,x in row["branches"].items()},h["branches"])
    observed=controller_packet.verify_packet(HERE/"stage3")
    audit=load(HERE/"independent"/"INDEPENDENT_RESULTS.json")
    for arm,c in audit["policy_totals"].items():
        n=observed["pooled_marginal_deployment"][arm]
        proposed=dict(wins=n["wins"],losses=n["ref_losses"],admitted=n["assessed_handoffs"],
                      operating_expert=n["calls"]["expert"],
                      complete_expert=sum(f["policies"][arm]["observed_complete"]["expert"]
                                          for f in observed["fold_marginal"].values()))
        assert c==proposed,(arm,c,proposed)
    assert not observed["advancement_supported"]
    return observed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=HERE.parent/"timing_development")
    parser.add_argument("--output",type=Path,help="Write verified table inputs to this file.")
    args=parser.parse_args()
    source=lines(args.archive/"NATIVE_EVIDENCE.jsonl.gz")
    native={r["id"]:r for r in source}
    assert len(source)==len(native)==736
    diagnosis=replay_diagnosis(args.archive)
    delays,collection,selected=replay_delays(native)
    controller=replay_controller(native,selected)
    receipt=load(HERE/"stage3"/"COLLECTION_RECEIPT.json")
    assert collection["unknown_reservations"]==receipt["unknown_reservations"]==0
    spent=collection["charged_nanodollars"]+receipt["charged_nanodollars"]
    assert spent==253635000
    summary=dict(phase1=diagnosis,
        phase2={a:v["raw"] for a,v in delays["arms"].items()},
        phase3=controller["pooled_marginal_deployment"],
        phase3_complete_expert={p:sum(
            f["policies"][p]["observed_complete"]["expert"] for f in controller["fold_marginal"].values())
            for p in ("adaptive","permanent","fixed_delay","fixed_trigger")},
        phase3_complete_receiver={p:sum(
            f["policies"][p]["observed_complete"]["base"] for f in controller["fold_marginal"].values())
            for p in ("adaptive","permanent","fixed_delay","fixed_trigger")},
        phase3_fresh_gate=controller["fresh_gate_parts"],
        new_collection_spend_USD=spent/1e9,fresh_identities_used=0)
    if args.output:
        args.output.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("Verified rescue timing and the four frozen controllers; new spend USD 0.253635.")


if __name__=="__main__":
    main()
