"""Label-blind gate from the fixed permanent-return development trajectories."""
import json
import math
import sqlite3
import statistics
from scripts.revision_20261130.interactive.v3_study import BASE,store_new

def plan_score(result):
    lp=result["generated_logprobs"]
    stop=min(result.get("choice_token_positions",[len(lp)]))
    prefix=lp[:min(32,stop)]
    # The empty-prefix model case carries no usable planning score.
    if not prefix or not all(math.isfinite(v) for v in prefix):
        return None
    return -sum(prefix)/len(prefix)

def main():
    work=BASE/"development_v5_vllm"
    branch=work/"branches"
    expected=json.loads((branch/"DESIGN.json").read_text())["tasks"]
    db=sqlite3.connect(f"file:{work/'physical.sqlite'}?mode=ro",uri=True)
    rows=[]
    for r in expected:
        path=branch/"permanent"/(r["id"]+".json")
        e=json.loads(path.read_text())
        assert e["execution_status"] in ("policy_failure","completed")
        entry=e["entry"]
        scores=[]
        if entry is not None:
            for call in e["calls"]:
                if call["role"]=="base" and entry+2<=call["step"]<entry+8:
                    result=json.loads(db.execute("SELECT result FROM calls WHERE id=?",(call["physical_id"],)).fetchone()[0])
                    if result["status"]=="ok" and not result.get("parse_error"):
                        s=plan_score(result)
                        if s is not None:
                            scores.append(s)
        rows.append(dict(id=r["id"],entry_action_one_based=entry+1 if entry is not None else None,
                         window_scores=scores,maximum=max(scores) if scores else None))
    maxima=sorted(x["maximum"] for x in rows if x["maximum"] is not None)
    if not maxima:
        raise ValueError("no eligible post-handback re-entry state")
    rank=math.ceil(len(maxima)/2)
    value=maxima[rank-1]
    design=dict(score="negative mean raw log probability over first min(32,m) actual natural-output tokens preceding choice digit, includes JSON opening; first 32 natural tokens for a bounded completion; empty yields unavailable score",
        source="all fixed 18 initial permanent paths, no terminal outcome used in fitting",
        window=8,rank_one_based=rank,n_finite=len(maxima),threshold=value,gate="first S>=threshold or exact observation/action repeat",
        ties_at_threshold=sum(v==value for v in maxima),rows=rows)
    path=work/"PLAN_GATE.json"
    if path.exists():
        assert json.loads(path.read_text())==design
    else:
        store_new(path,design)
    pooled=[s for r in rows for s in r["window_scores"]]
    print(json.dumps(dict(threshold=value,n=len(maxima),n_states=len(pooled),
        range=[min(pooled),max(pooled)],median=statistics.median(pooled))))

if __name__=="__main__":
    main()
