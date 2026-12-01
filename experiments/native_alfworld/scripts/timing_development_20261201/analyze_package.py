"""Package verified timing results with numerical decision-time input evidence."""
from contextlib import ExitStack, closing
import gzip
import json
from pathlib import Path
import shutil
import sqlite3

from scripts.learned_return_20261201.extract import public_features
from scripts.timing_development_20261201.analyze_inputs import (
    DESIGN, NEW, OUT, PORTABLE as COMPACT, check_completion, public_prompt, read, read_gzip, write_jsonl,
)
from scripts.timing_development_20261201.heads_score import features_at_probe, load_models, predict_model

PACKAGE = DESIGN/"portable"


def public_vector(q,ref,db,columns):
    if q is None or q["status"]!="valid":
        return None
    role,request,response = db[q["physical_source"]].execute(
        "SELECT role,messages,result FROM calls WHERE id=?",(q["physical_id"],)
    ).fetchone()
    assert role=="base"
    public=json.loads(json.loads(request)[1]["content"])
    raw=json.loads(response)
    assert public==public_prompt(ref,q["step"])
    assert public["current_menu"][str(raw["choice"])]==q["proposal"]
    f=features_at_probe(public,raw)
    assert f["s"]==q["score"] and bool(f["repeat"])==q["repeat"]
    return [f[k] for k in columns]


def marker_records(ref,eligible):
    markers={}
    if eligible:
        for k in (1,2,4):
            t=ref["entry"]+k
            if t>len(ref["trace"]) or ref["trace"][t-1]["native_done"] or ref["trace"][t-1]["native_won"]:
                break
            f=public_features(public_prompt(ref,t),"",0.,False,0.)
            markers[str(k)]=[f["target_held"],f["goal_count"],f["confirmed_placed_count"]]
    return markers


def main():
    cfg, roster, _, bands, index = check_completion()
    assert index["verified_native_actions"]==57655
    native={r["id"]:r for r in read_gzip(OUT/"NATIVE_EVIDENCE.jsonl.gz")}
    scores={r["id"]:r for r in read_gzip(OUT/"PUBLIC_SCORES.jsonl.gz")}
    compact={r["id"]:r for r in read_gzip(COMPACT/"NATIVE_TIMING_TASKS.jsonl.gz")}
    assert native.keys()==scores.keys()==compact.keys()==roster.keys()
    trained=load_models()
    columns=trained["feature_columns"]
    frame={"formal":Path(cfg["parent_source"]),"pilot":Path(cfg["original_pilot_records"]),"development":NEW}
    features=[]
    with ExitStack() as stack:
        db={a:stack.enter_context(closing(sqlite3.connect(f"file:{x/'physical.sqlite'}?mode=ro",uri=True)))
            for a,x in frame.items()}
        for i,row in compact.items():
            ref=read(frame["formal"]/"population"/"reference"/f"{i}.json")
            assert native[i]["band"]==bands[row["room"]]
            assert row["branches"]["P2"]["release_probe"]==row["branches"]["R2"]["release_probe"]
            f2=public_vector(row["branches"]["P2"]["release_probe"],ref,db,columns)
            f4=public_vector(row["branches"]["P4"]["release_probe"],ref,db,columns)
            for head,values in (("P2",f2),("R2",f2),("P4",f4)):
                p=None if values is None else [predict_model(values,trained["models"][head])]
                assert p==scores[i]["learned"][head]
            markers=marker_records(ref,native[i]["eligible"])
            selected=next((int(k) for k,(h,n,p) in markers.items() if h==1 or n==2 and p>0),8)
            assert selected==native[i]["progress"]
            features.append(dict(id=i,checkpoint2=f2,checkpoint4=f4,readiness=markers))

    PACKAGE.mkdir(parents=True,exist_ok=True)
    for name in ("NATIVE_EVIDENCE.jsonl.gz","PUBLIC_SCORES.jsonl.gz","TRAINING_UNIONS.jsonl.gz","PERMANENT_MIXTURE.json"):
        shutil.copyfile(OUT/name,PACKAGE/name)
    shutil.copyfile(DESIGN/"heads"/"HEADS.json",PACKAGE/"HEADS.json")
    write_jsonl(PACKAGE/"PUBLIC_FEATURES.jsonl.gz",features)
    private=read_gzip(DESIGN/"heads"/"PILOT_FEATURES.jsonl.gz")
    flattened=({ "id":r["id"], "checkpoint2":r["checkpoints"]["2"]["features"],
                 "checkpoint4":r["checkpoints"]["4"]["features"] } for r in private)
    write_jsonl(PACKAGE/"PILOT_FEATURES.jsonl.gz",flattened)
    for name in ("PILOT_LABELS.jsonl.gz","PILOT_SCORES.jsonl.gz"):
        shutil.copyfile(DESIGN/"heads"/name,PACKAGE/name)
    training_ids=[r["id"] for r in read_gzip(DESIGN/"heads"/"TRAINING_RECEIPTS.jsonl.gz")]
    assert len(training_ids)==len(set(training_ids))==928
    (PACKAGE/"TRAINING_FRAME.json").write_text(json.dumps(training_ids,separators=(",",":"))+"\n",encoding="utf8")
    with gzip.open(PACKAGE/"EXPECTED.json.gz","wt",encoding="utf8") as f:
        json.dump(read(OUT/"RESULTS.json"),f,separators=(",",":"),allow_nan=False)
    print(f"Packaged {len(features)} verified feature records and {len(training_ids)} receipt banks.")


if __name__=="__main__":
    main()
