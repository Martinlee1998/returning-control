"""Public decision code extracted from scripts/natural_native_20261110/search_receiver.py."""
import re
from collections import Counter
from .actors import goal


def kind(name):
    return re.sub(r"\s+\d+$", "", name)


def estimates(model, place, target):
    typ = kind(place)
    n = max(1, model["n_inspections"])
    prior = model["overall_presence"].get(target, 0) / n
    average_richness = sum(model["overall_presence"].values()) / n
    count = model["locations"].get(typ, 0)
    present = model["object_presence"].get(typ, {})
    richness = (sum(present.values()) + 2 * average_richness) / (count + 2)
    probability = (present.get(target, 0) + 2 * prior) / (count + 2)
    return prior, richness, probability


def route_action(ordinary, model, mode, initial, history, admissible):
    draft = ordinary.choose(initial, history, admissible)
    if draft["rule"] != "unresolved_search" or mode == "ordinary":
        return draft["action"]
    target = goal(initial)["obj"]
    visits = Counter(h["action"][6:] for h in history if h["action"].startswith("go to "))
    current = next((h["action"][6:] for h in reversed(history) if h["action"].startswith("go to ")), None)
    moves = [a for a in admissible if a.startswith("go to ") and a[6:] != current]
    if not moves:
        return draft["action"]
    def rank(cmd):
        place = cmd[6:]
        _, richness, probability = estimates(model, place, target)
        return (visits[place], -probability if mode == "target" else 0, -richness, cmd)

    return min(moves, key=rank)
