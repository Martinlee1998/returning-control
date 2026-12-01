"""Make compact overlap inputs from the twelve pinned public SCONE TSVs."""
import argparse
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SPLIT = HERE.parent / "scone/source_split"
sys.path.insert(0, str(SPLIT))
from verify_split import REFERENCE, components, digest, read_tasks, reconstruct


def project(public_data):
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    with gzip.open(HERE / "source_assignments.tsv.gz", "rt", encoding="utf-8") as stream:
        primary = {(d, task) for d, task, _, _, use, _ in
                   (line.rstrip("\n").split("\t") for line in list(stream)[1:]) if use == "1"}
    signatures = {}
    for domain in ("alchemy", "scene", "tangrams"):
        slug = "tangram" if domain == "tangrams" else domain
        tasks = read_tasks(public_data, domain, reference, False)
        summary, _ = reconstruct(slug, tasks)
        assert summary == reference["domains"][slug]
        rows = []
        for group in components(tasks):
            group_key = digest(sorted((r.fold, r.id) for r in group))
            for row in group:
                if row.fold == "test" or (row.fold == "train" and (slug, row.id) in primary):
                    rows.append([row.fold, row.id, row.number, digest(row.words),
                                 digest(row.states), group_key])
        signatures[slug] = sorted(rows)
    return dict(fields=["fold", "id", "raw_numeric", "instruction_sha256", "state_sha256",
                        "component_sha256"], domains=signatures)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("public_data", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    data = json.dumps(project(args.public_data), separators=(",", ":")).encode()
    args.output.write_bytes(gzip.compress(data, mtime=0))
