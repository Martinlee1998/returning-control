"""Rebuild the locked within-cohort permutation from capacity and event timing."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def assign(rows):
    def rng(label):
        coded = hashlib.sha256(("2026111801/" + label).encode()).digest()
        return np.random.default_rng(int.from_bytes(coded[:8], "big"))

    tie, pick = rng("duration-tie"), rng("recipient")
    rows = {r["id"]: r for r in rows}
    capacities = {i: min(4, r["expert_full_calls"]) for i, r in rows.items()}
    durations = {i: min(4, r["event"]["expert_calls"]) for i, r in rows.items()}
    order = sorted([(-durations[i], tie.random(), i) for i in sorted(rows)])
    remaining = set(rows)
    result = {}
    for neg_duration, _, donor in order:
        duration = -neg_duration
        eligible = sorted(i for i in remaining if capacities[i] >= duration)
        recipient = eligible[pick.integers(len(eligible))]
        remaining.remove(recipient)
        result[recipient] = {"duration": duration, "donor": donor}
    assert not remaining
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ledger_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = {}
    for name in ["official134", "newroom96"]:
        with gzip.open(args.ledger_dir / (name + ".jsonl.gz"), "rt") as stream:
            data[name] = assign([json.loads(line) for line in stream])
    args.out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
