"""Prepare decision-time input nodes and resolve complete verified controller paths."""
from contextlib import ExitStack, closing
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import sqlite3

from scripts.timing_development_20261201.heads_score import features_at_probe

STUDY=Path("results/rescue_timing_20261201")
CONTROLLER=STUDY/"controller"
NATIVE=STUDY/"stage3"/"native"
PHASE2=STUDY/"newledger"
TIMING=Path("results/timing_development_20261201")
FORMAL=Path("results/revision_20261130/interactive/formal_native_v1")
PILOT=Path("results/timing_return_20261201/runtime")
BANKS={"formal":FORMAL,"pilot":PILOT,"development":TIMING/"newledger","rescue":PHASE2,"rescue_stage3":NATIVE}
SEVEN=("s","repeat","choice_uncertainty","public_progress_count","steps_since_progress","target_held","step")
ROLES=("base","expert")
DELAYS=("D0","D1","D2")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_lines(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return list(map(json.loads,f))


def freeze(path,val):
    assert not path.exists(),f"Already frozen: {path}"
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".pending")
    with tmp.open("x",encoding="utf8") as f:
        json.dump(val,f,indent=2,allow_nan=False)
        f.write("\n")
    tmp.replace(path)


def call_key(c):
    return c["step"],c["role"],c.get("physical_source","formal"),c["physical_id"]


def historical(i,plan):
    if plan=="REF":
        return FORMAL/"population"/"reference"/f"{i}.json"
    mark={"P2":("k2","permanent"),"P4":("k4","permanent"),"R2":("k2","reentry")}[plan]
    return TIMING/"newledger"/"records"/mark[0]/mark[1]/f"{i}.json"


def node_at(branch,step,db):
    candidates=[call_key(c) for c in branch["calls"] if c["step"]==step and c["role"]=="base"]
    if not candidates:
        return {"step":step,"call":None,"x":None}
    assert len(candidates)==1
    call=candidates[0]
    _,_,source,number=call
    role,messages,result=db[source].execute("SELECT role,messages,result FROM calls WHERE id=?",(number,)).fetchone()
    assert role=="base"
    response=json.loads(result)
    payload=json.loads(messages)
    assert [m["role"] for m in payload]==["system","user"]
    public=json.loads(payload[1]["content"])
    prefix=branch["trace"][:step]
    assert len(prefix)==step
    assert public["history"]==[{k:s[k] for k in ("action","observation")} for s in prefix]
    assert public["initial_observation"]==branch["initial_state"]["observation"]
    assert public["current_observation"]==prefix[-1]["observation"]
    assert public["current_menu"]=={str(j):a for j,a in enumerate(prefix[-1]["admissible_commands"])}
    lp=response.get("generated_logprobs",[])
    positions=response.get("choice_token_positions",[len(lp)])
    scoring_window=lp[:min(32,min(positions,default=len(lp)))]
    valid=(type(response.get("choice")) is int and not response.get("parse_error")
           and response["status"] in ("ok","length") and scoring_window and all(map(math.isfinite,scoring_window)))
    x=None
    if valid:
        f=features_at_probe(public,response)
        assert f["step"]==step
        x=[f[k] for k in SEVEN]
    return {"step":step,"call":list(call),"x":x}


def prepare_public():
    verified=read(TIMING/"newledger"/"VERIFIED.json")
    assert verified["complete"] and verified["tasks"]==736 and verified["rows"]==2208
    roster=read(TIMING/"ROSTER.json")["tasks"]
    bands=read(TIMING/"DEVELOPMENT_BANDS.json")["room_bands"]
    output=[]
    with ExitStack() as stack:
        db={name:stack.enter_context(closing(sqlite3.connect(f"file:{root/'physical.sqlite'}?mode=ro",uri=True)))
            for name,root in BANKS.items() if name in ("formal","pilot","development")}
        for task in roster:
            i=task["id"]
            p2=read(historical(i,"P2"))
            eligible=p2["fallback_reason"]!="original_ineligibility"
            k2=p2["release_step"]
            failure=p2["release_probe_failure"]
            nodes=[None]*4
            if k2 is not None:
                assert eligible and k2==p2["entry"]+2
                nodes[0]=node_at(p2,k2,db)
                assert nodes[0]["x"] is not None
                for after in (1,2,3):
                    node=node_at(p2,k2+after,db)
                    if node["call"] is not None:
                        nodes[after]=node
                    else:
                        break
            elif failure is not None:
                assert eligible
                nodes[0]=node_at(p2,failure["step"],db)
                assert nodes[0]["x"] is None
            output.append(dict(id=i,room=task["room"],family=task["family"],band=bands[task["room"]],
                               eligible=eligible,nodes=nodes))
    assert len(output)==736 and sum(t["eligible"] for t in output)==639
    freeze(CONTROLLER/"PUBLIC_NODES.json",{"feature_order":SEVEN,"rows":output})


def data():
    bank=read(CONTROLLER/"PUBLIC_NODES.json")
    assert bank["feature_order"]==list(SEVEN)
    return bank["rows"]


def training_ids():
    tasks=read(STUDY/"ROSTER.json")["tasks"]
    return {t["id"] for t in tasks}


def has_vector(node):
    return node is not None and node["x"] is not None


@dataclass(frozen=True)
class PathData:
    won: bool
    native_steps: int
    calls: tuple
    branch: str

    def role_counts(self):
        return {role:sum(c[1]==role for c in self.calls) for role in ROLES}

    def receipts(self):
        return {c[1:] for c in self.calls}


class MissingPath(Exception):
    def __init__(self,i,arm):
        self.id=i
        self.arm=arm
        super().__init__(f"{i}/{arm}")


class Archive:
    def __init__(self,fit_only=None):
        self.allowed=fit_only
        self.stage_two=training_ids()
        self.cached={}

    def raw(self,i,plan):
        if self.allowed is not None:
            assert i in self.allowed,"attempt to access another room role's outcome during fitting"
        key=(i,plan)
        if key in self.cached:
            return self.cached[key]
        if plan in DELAYS:
            if i in self.stage_two:
                path=PHASE2/"records"/plan/f"{i}.json"
            else:
                proof=NATIVE/"verified"/plan/f"{i}.json"
                if not proof.is_file():
                    raise MissingPath(i,plan)
                path=NATIVE/"records"/plan/f"{i}.json"
        else:
            path=historical(i,plan)
        raw=read(path)
        assert raw["task"]["id"]==i and type(raw["outcome"]) is bool
        if plan in DELAYS:
            assert raw["arm"]==plan and raw["rescue_allowance"]==3
            if i not in self.stage_two:
                check=read(proof)
                assert check["verified_native"] is True
                if "won" in check:
                    assert check["won"]==raw["outcome"]
        self.cached[key]=raw
        return raw

    def actual(self,i,plan):
        r=self.raw(i,plan)
        return PathData(r["outcome"],len(r["trace"]),tuple(call_key(c) for c in r["calls"]),plan)

    def at_route(self,t,plan,consulted=(),trial=False):
        i=t["id"]
        raw=self.raw(i,plan)
        path=self.actual(i,plan)
        if trial and plan in DELAYS:
            earlier=self.raw(i,"P2")
            start=raw["rescue_start"]
            expected=t["nodes"][1+DELAYS.index(plan)]["step"]
            assert start==expected and raw["release_step"]==earlier["release_step"]
            assert raw["trace"][:start]==earlier["trace"][:start]
            assert [call_key(c) for c in raw["calls"] if c["step"]<start]==[
                call_key(c) for c in earlier["calls"] if c["step"]<start]
            assert any(x[0]==start and x[1]=="base" for x in consulted)
        calls=list(path.calls)
        for c in consulted:
            c=tuple(c)
            if c not in calls:
                calls.append(c)
        return PathData(path.won,path.native_steps,tuple(calls),path.branch)


def k2_calls(t):
    node=t["nodes"][0]
    return [tuple(node["call"])] if node is not None and node["call"] is not None else []
