"""Resolve two public instruction forms found in the development material."""
import re


def normalize_initial(observation):
    def normalize(match):
        task = match.group(2).strip().rstrip(".")
        det = r"(?:(?:a|an|the|some)\s+)?"
        process = re.fullmatch(
            rf"(clean|heat|cool)\s+{det}(\w+)\s+and\s+(?:put|place)\s+it\s+(in|on)\s+{det}(\w+)",
            task, re.I)
        if process:
            verb, item, prep, destination = process.groups()
            adjective = {"heat": "hot", "clean": "clean", "cool": "cool"}[verb.lower()]
            return f"{match.group(1)}put a {adjective} {item} {prep} {destination}."
        examine = re.fullmatch(rf"examine\s+{det}(\w+)\s+with\s+{det}(\w+)", task, re.I)
        if examine:
            return f"{match.group(1)}look at {examine[1]} under the {examine[2]}."
        return match.group(0)

    return re.sub(r"(Your task is to:[ \t]*)([^\r\n]+)", normalize, observation, flags=re.I)
