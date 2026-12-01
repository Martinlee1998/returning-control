"""Generate the frozen sample using identifiers and room assignments only."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/rescue_timing_20261201"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def order(seed, task_id):
    return hashlib.sha256(f"{seed}|{task_id}".encode("utf-8")).hexdigest(), task_id


def main():
    config = load(OUT / "CONFIG.json")
    roster_path = ROOT / config["source_roster"]
    band_path = ROOT / config["source_bands"]
    source = load(roster_path)["tasks"]
    bands = load(band_path)["room_bands"]
    assert len({item["id"] for item in source}) == len(source) == config["source_tasks"]
    counts = Counter(bands[item["room"]] for item in source)
    selected = []
    for band, size in sorted(counts.items()):
        group = sorted(
            (item for item in source if bands[item["room"]] == band),
            key=lambda item: order(config["selection_seed"], item["id"]),
        )
        sample = group[:config["tasks_per_band"]]
        selected.extend(dict(item, band=band, sampling_weight=size / len(sample)) for item in sample)
    selected.sort(key=lambda item: order(config["execution_seed"], item["id"]))
    assert len({item["id"] for item in selected}) == len(selected) == config["tasks"]
    data = {
        "tasks_selected": len(selected),
        "room_count": len({item["room"] for item in selected}),
        "frame_size_per_band": dict(sorted(counts.items())),
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (roster_path, band_path)},
        "tasks": selected,
    }
    roster = OUT / "ROSTER.json"
    encoded = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if roster.exists():
        if roster.read_bytes() != encoded:
            raise ValueError("Existing frozen roster differs from deterministic reconstruction")
    else:
        roster.write_bytes(encoded)
    print(f"{len(selected)} tasks in {data['room_count']} rooms; sha256={hashlib.sha256(encoded).hexdigest()}")


if __name__ == "__main__":
    main()
