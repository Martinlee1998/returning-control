"""Recover decision-time information from the shared physical probe."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import re
import sqlite3

ARMS = ("reference", "permanent", "reentry")
ROLES = ("base", "expert")
SOURCE = Path("results/revision_20261130/interactive/formal_native_v1")
OUT = Path("results/learned_return_20261201/development")


def goal_fields(goal):
    goal = goal.lower().rstrip(".")
    forms = (
        (r"put (a|an|the|some|two) (?:(clean|hot|cold|cool) )?(\w+) (?:in|on) (?:the )?(\w+)",
         lambda n, p, o, d: (int(n == "two") + 1, {"hot": "heat", "cold": "cool"}.get(p, p), o, d)),
        (r"find two (\w+) and put them (?:in|on) (?:the )?(\w+)", lambda o,d: (2,None,o,d)),
        (r"(clean|heat|cool) (?:a|an|the|some) (\w+) and put it (?:in|on) (?:the )?(\w+)",
         lambda p,o,d: (1,p,o,d)),
        (r"(?:examine|look at) (?:the )?(\w+) (?:with|under) (?:the )?(\w+)", lambda o,d: (1,"light",o,d)),
    )
    for pattern, fields in forms:
        match = re.fullmatch(pattern, goal)
        if match:
            return fields(*match.groups())
    return None, None, None, None


def public_features(public, proposal, score, repeat, uncertainty):
    history = public["history"]
    obs = public["current_observation"]
    menu = list(public["current_menu"].values())
    count, process, target, destination = goal_fields(public["your_task"])
    verbs = ("go", "open", "take", "move", "clean", "heat", "cool", "use", "examine", "close")
    verb = proposal.partition(" ")[0]
    out = {
        "s": score, "repeat": int(repeat), "step": len(history), "choice_uncertainty": uncertainty,
        "legal_commands": len(menu), "visits": sum(x["action"].startswith("go to ") for x in history),
        "unique_visited": len({x["action"] for x in history if x["action"].startswith("go to ")}),
        "unique_observations": len({x["observation"] for x in history}),
        "same_observation_count": sum(x["observation"] == obs for x in history[:-1]),
        "unique_open_commands": len({x["action"] for x in history if x["action"].startswith("open ")}),
    }
    for name in verbs:
        out[f"proposes_{name}"] = int(verb == name)
    out["goal_parsed"] = int(target is not None)
    semantic = (
        "goal_count", "requires_clean", "requires_heat", "requires_cool", "requires_light",
        "visible_takeable_target", "historically_seen_target_count", "target_held", "other_held",
        "confirmed_taken_count", "confirmed_processed_count", "confirmed_placed_count",
        "visible_goal_destination", "legal_processing", "proposal_progress", "proposal_targets_object",
        "proposal_goal_destination", "steps_since_progress", "public_progress_count", "inventory_unknown",
    )
    out.update(dict.fromkeys(semantic))
    if not target:
        return out

    target_id = re.compile(rf"\b{re.escape(target)} \d+\b")
    destination_id = re.compile(rf"\b{re.escape(destination)} \d+\b")
    known_objects, taken, processed, placed = set(), set(), set(), set()
    held = None
    inventory_known = True  # Native initial inventory starts empty.
    progress_steps = []
    for i, event in enumerate(history):
        action = event["action"].lower()
        response = event["observation"].lower()
        action_verb = action.partition(" ")[0]
        instance = target_id.search(action)
        found = set(target_id.findall(response.partition("you see ")[2]))
        progress = bool(found - known_objects)
        known_objects.update(found)
        if action_verb == "take":
            pick = re.match(r"you pick up the (\w+ \d+) from the ", response)
            if pick:
                held = pick[1]
                inventory_known = True
                if target_id.fullmatch(held):
                    progress |= held not in taken
                    taken.add(held)
                    placed.discard(held)
                    known_objects.add(held)
            else:
                inventory_known = False
        elif action_verb == "move":
            move = re.fullmatch(r"you move the (\w+ \d+) to the (\w+ \d+)\.", response)
            if move:
                held = None
                inventory_known = True
                if target_id.fullmatch(move[1]) and destination_id.fullmatch(move[2]):
                    progress |= move[1] not in placed
                    placed.add(move[1])
            else:
                inventory_known = False
        elif action_verb in ("clean", "heat", "cool") and instance and process == action_verb:
            if response.startswith(f"you {process} the {instance[0]} using the "):
                progress |= instance[0] not in processed
                processed.add(instance[0])
        elif action_verb == "use" and process == "light" and destination_id.search(action):
            if response.startswith(f"you turn on the {destination_id.search(action)[0]}"):
                progress |= "light" not in processed
                processed.add("light")
        elif action_verb == "inventory":
            if response.startswith(("you are carrying nothing","you are not carrying anything")):
                held, inventory_known = None, True
            elif (item := re.match(r"you are carrying:?(?: a| an| the)? (\w+ \d+)", response)):
                held, inventory_known = item[1], True
        if progress:
            progress_steps.append(i)

    is_target = bool(held and target_id.fullmatch(held))
    goal_action = bool(target_id.search(proposal))
    goal_destination = bool(destination_id.search(proposal))
    visible_take = any(a.startswith("take ") and target_id.search(a) for a in menu)
    is_processing = process in ("heat", "cool", "clean")
    legal_processing = is_processing and any(a.startswith(process + " ") and target_id.search(a) for a in menu)
    early_take = verb == "take" and goal_action
    required_process = is_processing and verb == process and goal_action
    final_move = (
        verb == "move" and goal_action and goal_destination
        and (not is_processing or held in processed)
    )
    light_action = process == "light" and verb == "use" and is_target and goal_destination
    obs_lower = obs.lower()
    visible_destination = bool(destination_id.search(obs_lower))
    out.update(
        goal_count=count, requires_clean=int(process == "clean"), requires_heat=int(process == "heat"),
        requires_cool=int(process == "cool"), requires_light=int(process == "light"),
        visible_takeable_target=int(visible_take), historically_seen_target_count=len(known_objects),
        target_held=int(is_target) if inventory_known else None,
        other_held=int(held is not None and not is_target) if inventory_known else None,
        confirmed_taken_count=len(taken), confirmed_processed_count=len(processed),
        confirmed_placed_count=len(placed), visible_goal_destination=int(visible_destination),
        legal_processing=int(legal_processing), proposal_progress=int(early_take or required_process or final_move or light_action),
        proposal_targets_object=int(goal_action), proposal_goal_destination=int(goal_destination),
        steps_since_progress=len(history)-1-progress_steps[-1] if progress_steps else None,
        public_progress_count=len(progress_steps), inventory_unknown=int(not inventory_known),
    )
    return out


def role_sets(calls):
    result = {role: set() for role in ROLES}
    for call in calls:
        result[call["role"]].add(call["physical_id"])
    return result


def recover(row, database, source):
    tid = row["id"]
    phase = "fit" if row["split"] == "fit" else "population"
    branches = {arm: json.loads((source/phase/arm/f"{tid}.json").read_text()) for arm in ARMS}
    ref = branches["reference"]
    entry = row["entry"]
    assert all(b["entry"] == entry and b["task"]["id"] == tid for b in branches.values())
    sets = {a: role_sets(b["calls"]) for a,b in branches.items()}
    for a in ARMS:
        assert branches[a]["outcome"] == row["arms"][a]["won"]
        assert len(branches[a]["trace"]) == row["arms"][a]["native_actions"] <= 40
        assert dict(Counter(c["role"] for c in branches[a]["calls"])) == {
            k:v for k,v in row["arms"][a]["calls"].items() if v
        }
    gate = role_sets(
        c for c in branches["permanent"]["calls"] if entry is None or c["step"] < entry+8
    ) if phase == "fit" else role_sets([])
    label_row = {k: row[k] for k in ("id","room","split","eligibility","arms","calibration_union_calls")}
    label_row["gate_cost"] = {role: len(gate[role]) for role in ROLES}
    label_row["gate_increment_with_reentry_training"] = {
        role: len(gate[role] - sets["reentry"][role] - sets["reference"][role]) for role in ROLES
    }
    for arm in ARMS[1:]:
        assert row["calibration_union_calls"][arm] == {
            role: len(sets[arm][role] | sets["reference"][role]) for role in ROLES
        }

    if row["eligibility"] != "actionable_handback":
        retained = len(ref["trace"]) if entry is None else entry+1
        prefix = [{k:e[k] for k in ("action","observation")} for e in ref["trace"][:retained]]
        assert entry is None or retained == len(ref["trace"])
        for b in branches.values():
            assert b["initial_state"]["observation"] == ref["initial_state"]["observation"]
            assert [{k:e[k] for k in ("action","observation")} for e in b["trace"][:retained]] == prefix
        return {"id":tid, "decision":None, "public_prefix":prefix}, label_row, None

    decision = entry + 1
    probes = [[c for c in b["calls"] if c["role"] == "base" and c["step"] == decision]
              for b in branches.values()]
    assert all(len(p) == 1 and p == probes[0] for p in probes)
    expert = [[c for c in b["calls"] if c["role"] == "expert" and c["step"] == entry]
              for b in branches.values()]
    assert all(len(p) == 1 and p == expert[0] for p in expert)
    rid = probes[0][0]["physical_id"]
    role, payload, raw = database.execute(
        "SELECT role,messages,result FROM calls WHERE id=?", (rid,)
    ).fetchone()
    messages = json.loads(payload)
    response = json.loads(raw)
    assert role == "base" and [m["role"] for m in messages] == ["system","user"]
    public = json.loads(messages[1]["content"])
    assert set(public) == {"initial_observation","current_observation","history","current_menu","your_task"}
    assert len(public["history"]) == decision
    assert public["your_task"] == public["initial_observation"].split("Your task is to:")[-1].strip()
    for arm, b in branches.items():
        prefix = [{k:e[k] for k in ("action","observation")} for e in b["trace"][:decision]]
        assert public["history"] == prefix
        assert public["initial_observation"] == b["initial_state"]["observation"]
        assert public["current_observation"] == b["trace"][entry]["observation"]
        assert public["current_menu"] == {str(i):a for i,a in enumerate(b["trace"][entry]["admissible_commands"])}
        assert b["first_return_risk"] == row["score"]
    assert type(response["choice"]) is int and response["status"] in ("ok","length")
    proposal = public["current_menu"][str(response["choice"])]
    assert not response.get("parse_error")
    assert all(b["trace"][decision]["action"] == proposal for a,b in branches.items() if a != "reference")
    stop = min(response.get("choice_token_positions",[len(response["generated_logprobs"])]))
    lp = response["generated_logprobs"][:min(32,stop)]
    s = -sum(lp)/len(lp)
    choice_lp = response["choice_token_logprobs"]
    uncertainty = 1 - math.exp(sum(choice_lp)/len(choice_lp))
    previous = [public["initial_observation"]] + [h["observation"] for h in public["history"][:-1]]
    repeat = any(x == public["current_observation"] and h["action"] == proposal
                 for x,h in zip(previous,public["history"],strict=True))
    assert math.isclose(s,row["score"]["score"],rel_tol=1e-12,abs_tol=1e-12)
    assert repeat == row["score"]["repeat"]
    assert 40-decision >= 32 and entry+8-decision == 7
    features = public_features(public,proposal,s,repeat,uncertainty)
    receipt = {
        "task":tid, "step":decision, "entry":entry, "common_probe_physical_id":rid,
        "common_expert_physical_id":expert[0][0]["physical_id"], "choice":response["choice"],
        "prefix_length":len(public["history"]), "proposal":proposal, "score":s, "repeat":repeat,
        "goal":public["your_task"], "last_common_step":public["history"][-1],
        "current_menu_size":len(public["current_menu"]), "verified_arms":list(ARMS),
    }
    feature_row = {"id":tid,"decision":decision,"features":features,"public":public,"proposal":proposal}
    return feature_row, label_row, receipt


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", type=Path, default=SOURCE)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with gzip.open(args.source/"FORMAL_TASKS.jsonl.gz","rt",encoding="utf8") as f:
        rows = list(map(json.loads,f))
    assert len(rows) == len({r["id"] for r in rows}) == 1664
    receipts = []
    counts = Counter()
    with (
        sqlite3.connect(f"file:{args.source/'physical.sqlite'}?mode=ro",uri=True) as db,
        gzip.open(args.out/"PUBLIC_HISTORY.jsonl.gz","wt",encoding="utf8") as public,
        gzip.open(args.out/"LABELS_AND_COSTS.jsonl.gz","wt",encoding="utf8") as outcomes,
    ):
        for row in rows:
            a,b,receipt = recover(row,db,args.source)
            public.write(json.dumps(a,allow_nan=False)+"\n")
            outcomes.write(json.dumps(b,allow_nan=False)+"\n")
            counts[row["eligibility"]] += 1
            if receipt:
                counts["parsed_goal"] += a["features"]["goal_parsed"]
                if len(receipts) < 4 or receipt["repeat"] and not any(x["repeat"] for x in receipts):
                    receipts.append(receipt)
    (args.out/"EXTRACTION_RECEIPT.json").write_text(
        json.dumps({"counts":counts,"samples":receipts},indent=2)+"\n",encoding="utf8"
    )
    print(dict(counts))


if __name__ == "__main__":
    main()
