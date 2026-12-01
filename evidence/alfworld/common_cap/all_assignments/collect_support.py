"""Collect finite-support native endpoints, validating source and public state hashes."""

import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from run_support import HERE, support_jobs, run_cap


def replay(item):
    from scripts.alfworld_menu_return_20261118.native_worker import Session
    task, state, rec = item
    session=Session(task,state)
    try:
        for action in rec["suffix_actions"]:
            session.step(action)
        final=session.pack()
        assert final["done"] and bool(final["won"]) == bool(rec["success"])
    finally:
        session.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    p.add_argument("--audit",action="store_true")
    args=p.parse_args()
    jobs,cap=support_jobs()
    records={}
    replay_items=[]
    methods={rec:Counter() for rec in jobs}
    for rec,jj in jobs.items():
        for q in jj:
            if args.partial and not q["dest"].is_file():
                continue
            r=run_cap.read(q["dest"])
            tid=q["task"]["id"]
            d=q["duration"]
            digest=run_cap.fingerprint(q["state"])
            assert (r["id"],r["receiver"],r["duration"],r["state_hash"],r["source_hash"]) == (
                tid,rec,d,digest,q["source_hash"])
            assert r["first_trigger"]==q["trigger"] and r["arms"]==["assignment_support"]
            row=records.setdefault((tid,d),dict(id=tid,room=q["task"]["scene"],duration=d,
                    source_sha256=q["source_hash"],state_sha256=digest,asset_sha256=cap[tid]["asset_sha256"]))
            keys=["success","method","original_arm","original_duration","original_receipt_sha256",
                  "suffix_actions","public_message_hashes"]
            row[rec]={k:r[k] for k in keys if k in r}
            row[rec]["receipt_sha256"]=run_cap.file_hash(q["dest"])
            methods[rec][r["method"]]+=1
            replay_items.append((q["task"],q["state"],row[rec]))
    if args.audit:
        with ProcessPoolExecutor(max_workers=6) as pool:
            list(pool.map(replay,replay_items,chunksize=4))
    path=HERE/("partial_support.jsonl.gz" if args.partial else "native_support.jsonl.gz")
    lines="".join(json.dumps(r,sort_keys=True)+"\n" for _,r in sorted(records.items()))
    path.write_bytes(gzip.compress(lines.encode(),mtime=0))
    if args.audit:
        verified=dict(ledger_sha256=run_cap.file_hash(path),verifier_sha256=run_cap.file_hash(Path(__file__)),
                      replayed_receiver_suffixes=len(replay_items),failures=0, methods=methods)
        name="partial_audit.json" if args.partial else "native_audit.json"
        run_cap.save(HERE/name, verified)
    print(path.name,len(records),"states",len(replay_items),"receiver endpoints",methods)


if __name__=="__main__":
    main()
