"""Read the saved pencil handback and corresponding native program action."""
import argparse
import hashlib
import json
from pathlib import Path

TASK = "0a42210ac205a203"
ARM = "feedback_fixed4"
BASE = Path("results/deadline_20261118")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def project(root):
    crossover_path = BASE / "alfworld_receiver_crossover" / "tasks" / f"{TASK}.json"
    crossover_raw = (root / crossover_path).read_bytes()
    crossover = json.loads(crossover_raw)
    arm = crossover["arms"][ARM]
    recorded = crossover["unique_prefix_results"][arm["result_key"]]
    checkpoint_path = BASE / "alfworld_official_return" / "shards" / crossover["source_shard"] / "CHECKPOINT.json"
    checkpoint_raw = (root / checkpoint_path).read_bytes()
    episode = json.loads(checkpoint_raw)["episodes"][TASK]
    prefix = episode["prefix"]["state"]
    expert = episode["arms"]["expert_full"]["state"]
    handback = len(prefix["history"]) + episode["rule_events"][ARM]["expert_steps"]
    assert handback == recorded["handback_steps"] == 7
    assert handback < min(40, len(expert["history"]))
    history = expert["history"][:handback]
    state = dict(initial=expert["initial"], history=history, observation=history[-1]["observation"],
                 admissible=history[-1]["admissible"], won=False, done=False)
    source_state_hash = sha(json.dumps(state, sort_keys=True).encode())
    assert source_state_hash == recorded["handback_state_sha256"] == arm["result_key"]
    assert arm["actual_handback"] and recorded["native_replay_verified"]
    recorded_action = recorded["suffix_actions"][0]
    assert history[-1]["action"] == "take pencil 1 from desk 2"
    assert recorded_action in state["admissible"] and recorded_action == "go to desk 1"
    public = dict(initial=state["initial"],
                  history=[{field: row[field] for field in ("action", "observation")} for row in history],
                  observation=state["observation"], admissible=state["admissible"])
    return dict(
        provenance=dict(task=TASK, arm=ARM, native_actions_before_handback=handback,
                        source_state_sha256=source_state_hash,
                        source_artifacts={str(checkpoint_path.as_posix()): sha(checkpoint_raw),
                                          str(crossover_path.as_posix()): sha(crossover_raw)}),
        public=public, recorded_next_action=recorded_action,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original_checkout", type=Path)
    out = project(cli.parse_args().original_checkout)
    print(json.dumps(out, indent=2, ensure_ascii=True))
