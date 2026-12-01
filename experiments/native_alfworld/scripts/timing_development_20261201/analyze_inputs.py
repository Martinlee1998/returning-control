"""Load only fully verified timing records; export independent numerical replay inputs."""
from collections import Counter
from contextlib import closing, ExitStack
import gzip
import json
from pathlib import Path
import sqlite3

from scripts.learned_return_20261201.extract import public_features
from scripts.timing_development_20261201.heads_score import features_at_probe, load_models, score_checkpoint

DESIGN = Path("results/timing_development_20261201")
OUT = DESIGN/"analysis"
NEW = DESIGN/"newledger"
PORTABLE = NEW/"portable"
ARMS = ("P1","R1","REF","P2","R2","P4")
NEW_ARMS = {(2,"permanent"):"P2",(2,"reentry"):"R2",(4,"permanent"):"P4"}
ROLES = ("base","expert")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_gzip(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return list(map(json.loads,f))


def check_completion():
    config = read(DESIGN/"CONFIG.json")
    roster = read(DESIGN/"ROSTER.json")
    bands = read(DESIGN/"DEVELOPMENT_BANDS.json")["room_bands"]
    verified = read(NEW/"VERIFIED.json")
    expected = {r["id"]:r for r in roster["tasks"]}
    checks = {r["id"]:r["checks"] for r in verified["results"]}
    assert config["tasks"]==len(expected)==len(roster["tasks"])==len(checks)==len(verified["results"])==736
    assert verified["complete"] is True and verified["rows"]==config["expected_terminal_or_policy_failure_records"]==2208
    assert expected.keys()==checks.keys() and len(bands)==65 and set(bands)=={r["room"] for r in expected.values()}
    assert Counter(bands[v["room"]] for v in expected.values())=={0:245,1:246,2:245}
    for value in checks.values():
        assert len(value)==3 and {(item["k"],item["arm"]) for item in value}==set(NEW_ARMS)
    index = read(PORTABLE/"INDEX.json")
    assert index["tasks"]==736 and index["new_native_rows"]==2208 and index["historical_anchor_rows"]==2208
    return config,expected,checks,bands,index


def receipt(call):
    return tuple(call[1:])


def probe_key(probe):
    if probe is None:
        return None
    return ("base",probe["physical_source"],probe["physical_id"])


def branch_record(branch, name):
    q = branch["release_probe"]
    valid = q is not None and q["status"]=="valid"
    return dict(won=branch["won"],calls=branch["calls"],native_steps=branch["native_steps"],
                executed_by_role=branch["native_actions_by_role"],branch=name,returned=valid,
                probe_attempted=q is not None,receipts={receipt(c) for c in branch["call_receipts"]},
                fallback_reason=branch["fallback_reason"],reentry=branch["reentry"])


def probe_bill(ref, alt):
    q = alt["release_probe"]
    key = probe_key(q)
    if not q:
        return set(),ref["calls"].copy(),{receipt(c) for c in alt["call_receipts"]}
    step = q["step"]
    exact = [step,*key]
    assert sum(c==exact for c in alt["call_receipts"])==1
    prefix = {receipt(c) for c in alt["call_receipts"] if c[0]<step}|{key}
    charged = ref["calls"].copy()
    if exact not in ref["call_receipts"]:
        charged[key[0]] += 1
    return {key},charged,prefix


def public_prompt(ref,step):
    trace = ref["trace"][:step]
    initial = ref["initial_state"]["observation"]
    return dict(initial_observation=initial,your_task=initial.split("Your task is to:")[-1].strip(),
                history=[{k:s[k] for k in ("action","observation")} for s in trace],
                current_observation=trace[-1]["observation"],
                current_menu={str(i):a for i,a in enumerate(trace[-1]["admissible_commands"])})


def progress(ref, actionable):
    if not actionable:
        return 8
    for k in (1,2,4):
        step = ref["entry"]+k
        if step>len(ref["trace"]):
            break
        last = ref["trace"][step-1]
        if last["native_done"] or last["native_won"]:
            break
        f = public_features(public_prompt(ref,step),"",0.0,False,0.0)
        if f["target_held"]==1 or f["goal_count"]==2 and f["confirmed_placed_count"]>0:
            return k
    return 8


def learned_probe(k,q,ref,db,models):
    if q is None or q["status"]!="valid":
        return {name:None for name in ({2:("P2","R2"),4:("P4",)}[k])}
    role, messages, response = db[q["physical_source"]].execute(
        "SELECT role,messages,result FROM calls WHERE id=?",(q["physical_id"],)
    ).fetchone()
    assert role=="base"
    msg = json.loads(messages)
    assert [m["role"] for m in msg]==["system","user"]
    public = json.loads(msg[1]["content"])
    raw = json.loads(response)
    assert public==public_prompt(ref,q["step"])
    assert public["current_menu"][str(raw["choice"])]==q["proposal"]
    features = features_at_probe(public,raw)
    assert features["s"]==q["score"] and bool(features["repeat"])==q["repeat"]
    return {name:[value] for name,value in score_checkpoint(k,public,raw,models).items()}


def compact_consistency(t,checks):
    assert set(t["branches"])==set(ARMS)
    for branch in t["branches"].values():
        assert type(branch["won"]) is bool and branch["native_steps"]<=40
        assert sum(branch["native_actions_by_role"].values())==branch["native_steps"]
        assert Counter(c[1] for c in branch["call_receipts"])==Counter(branch["calls"])
    for c in checks:
        b = t["branches"][NEW_ARMS[c["k"],c["arm"]]]
        assert (b["won"],b["native_steps"],b["reentry"],b["execution_status"],b["error"],b["fallback_reason"])==(
            c["won"],c["steps"],c["reentry"],c["status"],c["error"],c["fallback_reason"])
        assert dict(Counter(f"{a[2]}_{a[1]}" for a in b["call_receipts"]))==c["logical_calls"]
        if c["release_step"] is not None:
            assert b["release_probe"]["step"]==c["release_step"]
    assert t["branches"]["P2"]["release_probe"]==t["branches"]["R2"]["release_probe"]


def prepare():
    config, expected, checks, bands, index = check_completion()
    compact = read_gzip(PORTABLE/"NATIVE_TIMING_TASKS.jsonl.gz")
    assert len(compact)==736 and {r["id"] for r in compact}==expected.keys()
    progress_frozen = read(DESIGN/"PROGRESS_TIMES.json")
    assert progress_frozen.keys()==expected.keys()
    models = load_models()
    sources = {"formal":Path(config["parent_source"]),"pilot":Path(config["original_pilot_records"]),"development":NEW}
    out, scores = [],[]
    with ExitStack() as stack:
        db = {k:stack.enter_context(closing(sqlite3.connect(f"file:{p/'physical.sqlite'}?mode=ro",uri=True)))
              for k,p in sources.items()}
        for t in compact:
            i = t["id"]
            item = {key:t[key] for key in expected[i]}
            assert item==expected[i]
            compact_consistency(t,checks[i])
            raw=t["branches"]
            eligible=t["original_eligibility"]=="actionable_handback"
            ref = read(sources["formal"]/"population"/"reference"/f"{i}.json")
            assert ref["entry"]==raw["REF"]["entry"] and ref["outcome"]==raw["REF"]["won"]
            k = progress(ref,eligible)
            assert progress_frozen[i]==k
            chosen = f"P{k}" if k!=8 else "REF"
            branches = {a:branch_record(raw[a],a) for a in ARMS}
            branches["Pprogress"] = dict(branches[chosen],branch=chosen)
            old_scores = {}
            diagnostics, reject, prefixes = {},{},{}
            for a in ARMS:
                if a=="REF":
                    continue
                q = raw[a]["release_probe"]
                old_scores[a] = [int(q["repeat"]),q["score"]] if q and q["status"]=="valid" else None
                diagnostics[a],reject[a],prefixes[a] = probe_bill(raw["REF"],raw[a])
                if a in ("P2","R2","P4") and q and q["status"]=="valid":
                    assert reject[a]["base"]==raw["REF"]["calls"]["base"]+1
            old_scores["Pprogress"] = old_scores.get(chosen)
            diagnostics["Pprogress"] = diagnostics.get(chosen,set())
            reject["Pprogress"] = reject.get(chosen,raw["REF"]["calls"])
            if chosen=="REF":
                e = ref["entry"]
                prefixes["Pprogress"] = ({receipt(c) for c in raw["REF"]["call_receipts"] if c[0]<e+4}
                                          if eligible and e+4<=len(ref["trace"]) else branches["REF"]["receipts"].copy())
            else:
                prefixes["Pprogress"] = prefixes[chosen]
            learned = learned_probe(2,raw["P2"]["release_probe"],ref,db,models)
            learned.update(learned_probe(4,raw["P4"]["release_probe"],ref,db,models))
            assert all((learned[a] is None)==(old_scores[a] is None) for a in learned)
            feat = {"id":i,"original":old_scores,"learned":learned}
            scores.append(feat)
            out.append(dict(id=i,room=item["room"],family=item["family"],band=bands[item["room"]],
                            eligible=eligible,original_eligibility=t["original_eligibility"],progress=k,
                            branches=branches,diagnostics=diagnostics,reject_calls=reject,prefixes=prefixes,
                            scores={k:feat[k] for k in ("original","learned")}))
    assert sum(r["eligible"] for r in out)==639
    assert sum(r["eligible"] and r["branches"]["REF"]["won"] for r in out)==373
    training = [
        {k:{tuple(value) for value in values} for k,values in r["local_unions"].items()}
        for r in read_gzip(DESIGN/"heads"/"TRAINING_RECEIPTS.jsonl.gz")
    ]
    return out,training,scores,index,config


def write_jsonl(path, rows):
    with gzip.open(path,"wt",encoding="utf8") as f:
        for item in rows:
            f.write(json.dumps(item,separators=(",",":"),allow_nan=False)+"\n")


def portable_rows(rows):
    for row in rows:
        receipt_groups = dict(row["diagnostics"],**{f"prefix_{a}":v for a,v in row["prefixes"].items()})
        receipt_groups.update({f"branch_{a}":v["receipts"] for a,v in row["branches"].items()})
        all_receipts = set().union(*receipt_groups.values())
        index = {k:n for n,k in enumerate(sorted(all_receipts))}
        local = lambda x: [[c[0],index[c]] for c in sorted(x)]
        public_branches = {a:dict(v,receipts=local(v["receipts"])) for a,v in row["branches"].items()}
        yield dict({k:v for k,v in row.items() if k not in ("scores","diagnostics","prefixes","branches")},
                   branches=public_branches,diagnostics={a:local(x) for a,x in row["diagnostics"].items()},
                   prefixes={a:local(x) for a,x in row["prefixes"].items()})


def portable_training(rows):
    for banks in rows:
        index = {k:n for n,k in enumerate(sorted(set().union(*banks.values())))}
        yield {a:[[c[0],index[c]] for c in sorted(b)] for a,b in banks.items()}


def read_portable(evidence, scores, training):
    score_map = {r["id"]:{k:r[k] for k in ("original","learned")} for r in read_gzip(scores)}
    rows=read_gzip(evidence)
    assert len(rows)==len(score_map)==736 and {r["id"] for r in rows}==score_map.keys()
    assert len({r["room"] for r in rows})==65
    assert Counter(r["band"] for r in rows)=={0:245,1:246,2:245}
    assert sum(r["eligible"] for r in rows)==639
    assert sum(r["eligible"] and r["branches"]["REF"]["won"] for r in rows)==373
    for r in rows:
        r["scores"] = score_map[r["id"]]
        for b in r["branches"].values():
            b["receipts"] = {tuple(x) for x in b["receipts"]}
        for k in ("diagnostics","prefixes"):
            r[k] = {a:{tuple(x) for x in v} for a,v in r[k].items()}
    bank_rows = [{k:{tuple(x) for x in v} for k,v in row.items()} for row in read_gzip(training)]
    assert len(bank_rows)==928
    return rows,bank_rows
