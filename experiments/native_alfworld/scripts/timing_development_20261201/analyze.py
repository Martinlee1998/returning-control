"""Analyze the complete 736-task timing study or replay its numerical evidence."""
import argparse
import json
from pathlib import Path

from scripts.timing_development_20261201.analyze_core import bill, count_receipts, evaluate
from scripts.timing_development_20261201.analyze_inputs import (
    OUT, portable_rows, portable_training, prepare, read_portable, write_jsonl,
)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay",type=Path,help="Replay an already authorized numerical evidence directory.")
    args = cli.parse_args()
    if args.replay:
        folder = args.replay
        rows,training = read_portable(folder/"NATIVE_EVIDENCE.jsonl.gz",folder/"PUBLIC_SCORES.jsonl.gz",
                                      folder/"TRAINING_UNIONS.jsonl.gz")
        expected = json.loads((folder/"RESULTS.json").read_text(encoding="utf8"))["analysis"]
        observed = evaluate(rows,training)
        # Normalize integer/tuple representations through JSON for a check independent of the native stores.
        assert json.loads(json.dumps(observed,allow_nan=False))==expected
        print(f"Verified numerical replay on {len(rows)} allocated tasks.")
        return
    rows,training,scores,index,config = prepare()
    result = evaluate(rows,training)
    anchors = bill([count_receipts(set().union(*(r["branches"][a]["receipts"] for a in ("REF","P1","R1"))))
                    for r in rows])
    result = {"collection":dict(index,historical_anchor_logical_union=anchors,
                                original_pilot_provider_peak_usd=0.0365484,original_pilot_provider_requests=87),
              "caps":{"study_peak_or_reserved_usd":config["new_provider_peak_or_reserved_cap_usd"],
                      "revision_usd":config["overall_revision_cap_usd"]},
              "analysis":result}
    OUT.mkdir(parents=True,exist_ok=True)
    write_jsonl(OUT/"NATIVE_EVIDENCE.jsonl.gz",portable_rows(rows))
    write_jsonl(OUT/"PUBLIC_SCORES.jsonl.gz",scores)
    write_jsonl(OUT/"TRAINING_UNIONS.jsonl.gz",portable_training(training))
    (OUT/"RESULTS.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(f"Analyzed all {len(rows)} verified native tasks.")


if __name__=="__main__":
    main()
