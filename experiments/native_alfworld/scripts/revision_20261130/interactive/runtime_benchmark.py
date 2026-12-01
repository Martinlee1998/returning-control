"""Exact read_choice helper and model path from the original runtime benchmark."""
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[3]
WEIGHTS=ROOT/"external/models/qwen3-4b-instruct-2507"

def read_choice(raw,n):
    raw=raw.strip()
    if raw.startswith("```"):
        raw=re.sub(r"^```(?:json)?\s*","",raw)
        raw=re.sub(r"\s*```$","",raw)
    try:
        v=json.loads(raw)["choice"]
        return v if type(v) is int and 0<=v<n else None
    except (KeyError,ValueError,TypeError):
        return None
