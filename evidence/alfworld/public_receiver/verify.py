"""Check the frozen fragments and replay one native public-state action."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from public_receiver import choose


def main():
    mapping = json.loads((HERE / "SOURCE_MAP.json").read_text(encoding="utf-8"))
    for file, item in mapping["files"].items():
        actual = hashlib.sha256((HERE / file).read_bytes()).hexdigest()
        assert actual == item["sha256"], file
    fixture = json.loads((HERE / "pencil_fixture.json").read_text(encoding="utf-8"))
    public = fixture["public"]
    assert set(public) == {"initial", "history", "observation", "admissible"}
    assert all(set(row) == {"action", "observation"} for row in public["history"])
    result = choose(**public)
    assert result["action"] == fixture["recorded_next_action"]
    assert result["action"] in public["admissible"]
    assert result["repair"]["rule"] == "observed_destination"
    print(f"Frozen ALFWorld receiver matched the recorded post-pickup action: {result['action']}.")


if __name__ == "__main__":
    main()
