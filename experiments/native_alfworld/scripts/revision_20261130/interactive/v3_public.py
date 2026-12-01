"""Shared observational interface. Task identity and evaluator fields never enter it."""
import json
import string
from scripts.revision_20261130.interactive.llm_pilot_v2 import SYSTEM as V2

LABELS = list(string.ascii_uppercase + string.ascii_lowercase + string.digits)
LABELS += "red blue green pink gold gray goldfish sun sea sky map hat cup pine oak dog cat".split()
KNOWLEDGE = V2.split("At every step choose")[0].rstrip()
SYSTEM = KNOWLEDGE + (
    "\nUse the public history and whole current menu. Think of the next needed operation "
    "in at most twelve words. Then select the exact case-sensitive label for one current "
    "command. Reply on two lines: Plan: <brief plan> then Choice: <label>."
)

def messages(initial, history, obs, menu):
    if len(menu) > len(LABELS):
        raise ValueError("menu_exceeds_label_vocabulary")
    public = {
        "initial_observation": initial,
        "history": [[step["action"], step["observation"]] for step in history],
        "current_observation": obs,
        "current_menu": dict(zip(LABELS, menu)),
        "your_task": initial.split("Your task is to:")[-1].strip(),
    }
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(public, separators=(",", ":"))}]
