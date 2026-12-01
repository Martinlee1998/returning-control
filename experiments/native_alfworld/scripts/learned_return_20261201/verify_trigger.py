"""Audit the frozen R replay trigger against its physical receiver evidence."""
from collections import Counter
import gzip
import json
import math
import sqlite3

from extract import SOURCE, OUT

with gzip.open(SOURCE/"FORMAL_TASKS.jsonl.gz","rt",encoding="utf8") as f:
    tasks = list(map(json.loads,f))
fitted = json.loads((SOURCE/"GATE.json").read_text())["gate"]
counts = Counter()
with sqlite3.connect(f"file:{SOURCE/'physical.sqlite'}?mode=ro",uri=True) as db:
    for row in tasks:
        if row["eligibility"] != "actionable_handback":
            continue
        split = "fit" if row["split"] == "fit" else "population"
        branch = json.loads((SOURCE/split/"reentry"/f"{row['id']}.json").read_text())
        assert branch["reentry"] == row["arms"]["reentry"]["reentry"]
        e = branch["entry"]
        r = branch["reentry"]
        trace = branch["trace"]
        detected = None
        for c in branch["calls"]:
            t = c["step"]
            if c["role"] != "base" or not e+2 <= t < e+8 or r is not None and t > r:
                continue
            raw = json.loads(db.execute("SELECT result FROM calls WHERE id=?",(c["physical_id"],)).fetchone()[0])
            if raw["status"] not in ("ok","length") or raw.get("parse_error") or type(raw.get("choice")) is not int:
                continue
            prefix = raw["generated_logprobs"]
            stop = min(raw.get("choice_token_positions",[len(prefix)]))
            lp = prefix[:min(32,stop)]
            s = -sum(lp)/len(lp) if lp and all(map(math.isfinite,lp)) else None
            previous = [branch["initial_state"]] + trace[:t-1]
            current = trace[t-1]
            proposed = current["admissible_commands"][raw["choice"]]
            repeat = any(x["observation"] == current["observation"] and y["action"] == proposed
                         for x,y in zip(previous,trace[:t],strict=True))
            if repeat or s is not None and s >= fitted:
                detected = t
                break
        assert detected == r, (row["id"],e,detected,r)
        if r is not None:
            expert = [c["step"] for c in branch["calls"] if c["role"] == "expert" and c["step"] > e]
            assert expert == list(range(r,r+len(expert))) and 1 <= len(expert) <= min(3,e+8-r)
        counts[f"{split}_checked"] += 1
        counts[f"{split}_triggered"] += r is not None
result = {"frozen_gate":fitted,"counts":counts}
(OUT/"TRIGGER_VERIFICATION.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
print(result)
