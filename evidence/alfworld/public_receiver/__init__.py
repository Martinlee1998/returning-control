"""Run the frozen ALFWorld receiver on the four public inputs."""
import json
from pathlib import Path

from .actors import Ordinary
from .posthoc_receiver import repair
from .rollout import strong

MODEL_PATH = Path(__file__).with_name("DEV_LOCATION_MODEL.json")
MODEL_FIELDS = ("locations", "object_presence", "overall_presence", "n_inspections")


def choose(initial, history, observation, admissible):
    archived = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    model = {key: archived[key] for key in MODEL_FIELDS}
    public = dict(observation=observation, admissible=admissible)
    draft = strong(Ordinary(), model, initial, history, public)
    action, reason = repair(initial, history, public, draft, "both")
    return dict(action=action, draft_action=draft["action"], repair=reason)
