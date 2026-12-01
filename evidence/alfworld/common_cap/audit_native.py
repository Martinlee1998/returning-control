"""Independently execute every exported suffix in TextWorld and check its endpoint."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from run_cap import HERE, SOURCE, file_hash, fingerprint, read, save, state_at


def verify_task(row):
    from scripts.alfworld_menu_return_20261118.native_worker import Session

    tid = row["id"]
    p = SOURCE / "cpu_inputs" / (tid + ".json")
    assert file_hash(p) == row["source_sha256"]
    doc = read(p)
    full, prefix = (doc["arms"]["expert_full"]["state"],doc["prefix"]["state"])
    assert file_hash(Path(doc["task"]["local_path"])) == row["asset_sha256"]
    n = 0
    for d, b in row["branches"].items():
        st = state_at(full,len(prefix["history"])+int(d))
        assert fingerprint(st) == b["state_sha256"]
        for rec in ["base", "program"]:
            native = Session(doc["task"], st)
            try:
                for action in b[rec]["suffix_actions"]:
                    native.step(action)
                final = native.pack()
                assert final["done"] and int(final["won"]) == b[rec]["success"]
            finally:
                native.close()
            n += 1
    return n


def main():
    ledger = HERE / "newroom_cap96.jsonl.gz"
    with gzip.open(ledger, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    with ProcessPoolExecutor(max_workers=4) as pool:
        totals = list(pool.map(verify_task, rows))
    save(HERE / "native_replay_receipt.json",
         dict(ledger_sha256=file_hash(ledger), verifier_sha256=file_hash(Path(__file__)),
              tasks=len(rows), actual_prefixes_and_receiver_suffixes_replayed=sum(totals),
              failures=0))


if __name__ == "__main__":
    main()
