"""Extract the public decision functions from a hash-verified original checkout."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = "results/deadline_20261118"
RESET_RECEIPT = f"{RESULTS}/alfworld_official_return/official_public_receiver/FROZEN.json"
CROSSOVER_RECEIPT = f"{RESULTS}/alfworld_receiver_crossover/FROZEN.json"
NEWROOM_RECEIPT = f"{RESULTS}/alfworld_newroom_timing/FROZEN.json"
OFFICIAL_RUNNER = "scripts/alfworld_official_return_20261118/public_receiver.py"
NEWROOM_RUNNER = "scripts/alfworld_newroom_timing_20261118/receiver.py"
BINDING = "scripts/natural_native_20261110/public_binding.py"
MODEL = "results/natural_native_20261110/DEV_LOCATION_MODEL.json"

SOURCES = {
    "actors.py": ("scripts/natural_native_20261110/actors.py",
                  "import re\nimport time", ("goal", "replay", "Ordinary")),
    "search_receiver.py": ("scripts/natural_native_20261110/search_receiver.py",
                           "import re\nfrom collections import Counter\nfrom .actors import goal",
                           ("kind", "estimates", "route_action")),
    "rollout.py": ("scripts/natural_event_20261110/rollout.py",
                   "from .search_receiver import route_action", ("strong",)),
    "posthoc_receiver.py": ("scripts/natural_event_20261110/posthoc_receiver.py",
                            "import re\nfrom .actors import replay\nfrom .public_binding import normalize_initial",
                            ("repair",)),
}
ORIGINAL_IMPORT = "from scripts.natural_native_20261110.public_binding import normalize_initial"
PORTABLE_IMPORT = "from .public_binding import normalize_initial"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_json(root, origin):
    return json.loads((root / origin).read_text(encoding="utf-8"))


def extract(root, output):
    official = read_json(root, RESET_RECEIPT)
    crossover = read_json(root, CROSSOVER_RECEIPT)
    newroom = read_json(root, NEWROOM_RECEIPT)
    frozen = official["source_sha256"]
    assert frozen.keys() == {s for s, _, _ in SOURCES.values()} | {BINDING, MODEL}
    assert frozen == crossover["policy_hashes"]
    runners = {OFFICIAL_RUNNER: official["runner_sha256"], NEWROOM_RUNNER: newroom["source_hashes"]["receiver.py"]}
    for path, digest in (frozen | runners).items():
        assert sha((root / path).read_bytes()) == digest, path
    metadata = dict(
        official_freeze=RESET_RECEIPT, official_crossover_freeze=CROSSOVER_RECEIPT,
        additional_room_freeze=NEWROOM_RECEIPT, frozen_source_sha256=frozen,
        original_runner_sha256=runners, files={},
    )
    output.mkdir(parents=True, exist_ok=True)
    for target, (source, imports, names) in SOURCES.items():
        original = (root / source).read_text(encoding="utf-8")
        lines = original.splitlines(keepends=True)
        nodes = {n.name: n for n in ast.parse(original).body
                 if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        contents, fragments = [], {}
        for name in names:
            n = nodes[name]
            text = "".join(lines[n.lineno - 1:n.end_lineno]).rstrip("\n")
            portable = text.replace(ORIGINAL_IMPORT, PORTABLE_IMPORT) if name == "strong" else text
            fragments[name] = dict(source_lines=[n.lineno, n.end_lineno],
                                   original_sha256=sha(text.encode()), portable_sha256=sha(portable.encode()))
            contents.append(portable)
        data = (f'"""Public decision code extracted from {source}."""\n{imports}\n\n\n'
                + "\n\n\n".join(contents) + "\n").encode("utf-8")
        (output / target).write_bytes(data)
        metadata["files"][target] = dict(source=source, sha256=sha(data), fragments=fragments)
    for source in (BINDING, MODEL):
        name = Path(source).name
        data = (root / source).read_bytes()
        (output / name).write_bytes(data)
        metadata["files"][name] = dict(source=source, sha256=sha(data), byte_identical=True)
    (output / "SOURCE_MAP.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original_checkout", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    extract(args.original_checkout, args.output)
