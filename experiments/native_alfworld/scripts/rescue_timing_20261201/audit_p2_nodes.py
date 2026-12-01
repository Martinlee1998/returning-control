"""Read-only preflight on old P2 histories. Run in the native workspace."""
from collections import Counter
from contextlib import ExitStack, closing
import json
from pathlib import Path
import sqlite3

from scripts.timing_development_20261201.heads_score import features_at_probe

OLD = Path("results/timing_development_20261201")
SOURCES = {
    "formal": Path("results/revision_20261130/interactive/formal_native_v1"),
    "pilot": Path("results/timing_return_20261201/runtime"),
    "development": OLD / "newledger",
}
PUBLIC = ("s","repeat","choice_uncertainty","public_progress_count","steps_since_progress","target_held","step")


def key(call):
    return (call["role"],call["physical_source"],call["physical_id"])


def record(k, arm, task):
    path = SOURCES["development"] / f"records/k{k}" / arm / (task + ".json")
    return json.loads(path.read_text())


def main():
    states = [Counter() for _ in range(4)]
    charges = Counter()
    tasks = json.loads((OLD / "ROSTER.json").read_text())["tasks"]
    with ExitStack() as opened:
        db = {s: opened.enter_context(closing(sqlite3.connect(f"file:{p}/physical.sqlite?mode=ro",uri=True)))
              for s,p in SOURCES.items()}
        for task in tasks:
            i = task["id"]
            p = record(2,"permanent",i)
            r = record(2,"reentry",i)
            p4 = record(4,"permanent",i)
            ref = json.loads(Path(p["reference_record"]).read_text())
            if p["release_step"] is None:
                continue
            probes = {c["step"]:c for c in p["calls"] if c["role"]=="base"}
            assert p["release_step"] == p["entry"]+2
            for j,counts in enumerate(states):
                t = p["release_step"]+j
                c = probes.get(t)
                if c is None:
                    assert t >= len(p["trace"])
                    counts["stopped"] += 1
                    continue
                role, source, ident = key(c)
                row = db[source].execute("SELECT role,messages,result FROM calls WHERE id=?",(ident,)).fetchone()
                assert role == row[0] == "base"
                public = json.loads(json.loads(row[1])[-1]["content"])
                response = json.loads(row[2])
                trace = p["trace"][:t]
                assert len(trace)==t and public["history"] == [{k:x[k] for k in ("action","observation")} for x in trace]
                assert public["current_observation"] == trace[-1]["observation"]
                assert public["current_menu"] == {str(n):a for n,a in enumerate(trace[-1]["admissible_commands"])}
                if response["status"] not in ("ok","length") or type(response.get("choice")) is not int or response.get("parse_error"):
                    counts["invalid_choice"] += 1
                    continue
                probs = response["generated_logprobs"]
                if not probs[:min(32, min(response.get("choice_token_positions",[len(probs)])))]:
                    counts["empty_score"] += 1
                    continue
                values = features_at_probe(public,response)
                assert all(k in values for k in PUBLIC) and values["step"] == t
                counts["valid"] += 1
                if j == 0:
                    # Older P4/REF paths need this probe if the k2 policy queries it.
                    for name, path in (("P4",p4),("REF",ref)):
                        ids = {(x["role"],x.get("physical_source","formal"),x["physical_id"]) for x in path["calls"]}
                        charges[f"k2_extra_{name}"] += key(c) not in ids
                elif r["reentry"] == t:
                    seen = [x for x in r["calls"] if x["step"] == t]
                    assert r["trace"][:t] == trace and [x["role"] for x in seen] == ["base","expert"]
                    assert key(seen[0]) == key(c)
                    charges["observed_preemption_probe_and_expert"] += 1
    print(json.dumps({"frame":len(tasks),"decisions_after_receiver_actions":states,"old_path_probe_checks":charges}))


if __name__ == "__main__":
    main()
