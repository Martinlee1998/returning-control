"""Recreate the SCONE listener-fit and evaluation groups from the public TSVs."""
import argparse
import base64
import collections
import hashlib
import json
from pathlib import Path
import re
import sys
import urllib.error
import urllib.request
from typing import NamedTuple


FOLDS = ("train", "dev", "test", "train-orig")
REPOSITORY = "junzeye/neural-meaning-representation"
REFERENCE = Path(__file__).with_name("reference.json")
HEADER = "domain\ttask_id\tsource_component\tassignment\tprimary\tofficial_contacts\n"


class Task(NamedTuple):
    fold: str
    id: str
    number: str
    states: tuple
    words: tuple


def digest(value):
    # The original split used Python's default JSON separators (including spaces).
    data = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def fetch_tsv(name, metadata, commit):
    url = f"https://raw.githubusercontent.com/{REPOSITORY}/{commit}/rlong/{name}"
    try:
        with urllib.request.urlopen(url, timeout=20) as response:
            return response.read()
    except (urllib.error.URLError, TimeoutError):
        blob = metadata["git_blob"]
        url = f"https://api.github.com/repos/{REPOSITORY}/git/blobs/{blob}"
        request = urllib.request.Request(url, headers={"User-Agent": "SCONE-split-reproduction"})
        with urllib.request.urlopen(request, timeout=20) as response:
            return base64.b64decode(json.load(response)["content"])


def read_tasks(folder, domain, reference, download):
    tasks = []
    for fold in FOLDS:
        name = f"{domain}-{fold}.tsv"
        path = folder / name
        metadata = reference["files"][name]
        missing = not path.exists()
        if missing and download:
            raw = fetch_tsv(name, metadata, reference["data_commit"])
        else:
            raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != metadata["sha256"]:
            raise ValueError(f"Input checksum differs for {name}")
        if missing:
            folder.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)

        for line in raw.decode("utf-8").splitlines():
            fields = line.split("\t")
            match = re.fullmatch(r"(?:(?:train|dev|test)-)?[A-E]?(\d+)", fields[0])
            if match is None or len(fields) % 2:
                raise ValueError(f"Invalid TSV record in {name}: {fields[0]}")
            states = tuple(" ".join(s.split()) for s in fields[1::2])
            words = tuple(" ".join(u.split()) for u in fields[2::2])
            tasks.append(Task(fold, fields[0], match[1], states, words))
    return tasks


def components(tasks):
    parent = list(range(len(tasks)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)

    first_seen = {}
    for i, r in enumerate(tasks):
        keys = [("id", r.number), ("paired_sequence", r.states, r.words)]
        if len(r.states) == 6:
            keys.append(("six_states", r.states))
        if len(r.words) == 5:
            keys.append(("five_instructions", r.words))
        for key in keys:
            join(i, first_seen.setdefault(key, i))

    # Match an entire original annotation to every exact contiguous window.
    # A literal '?' in an original record stays a literal symbol.
    lengths = {len(r.words) for r in tasks if r.fold == "train-orig"}
    windows = collections.defaultdict(list)
    for i, r in enumerate(tasks):
        if r.fold != "train-orig":
            for length in lengths:
                for j in range(len(r.words) - length + 1):
                    windows[(r.states[j:j+length+1], r.words[j:j+length])].append(i)
    for i, r in enumerate(tasks):
        if r.fold == "train-orig":
            for j in windows.get((r.states, r.words), ()):
                join(i, j)

    result = collections.defaultdict(list)
    for i, task in enumerate(tasks):
        result[root(i)].append(task)
    return result.values()


def transition_statements(task):
    return zip(task.states[:-1], task.words, task.states[1:])


def count_overlaps(fit, primary):
    words = {u for t in fit for u in t.words}
    transitions = {tr for t in fit for tr in transition_statements(t)}
    texts = {t.words for t in fit}
    worlds = {t.states for t in fit}
    return {
        "primary_with_fit_instruction": sum(any(u in words for u in t.words) for t in primary),
        "primary_with_fit_instruction_and_transition": sum(
            any(tr in transitions for tr in transition_statements(t)) for t in primary
        ),
        "primary_with_fit_five_instructions": sum(t.words in texts for t in primary),
        "primary_with_fit_six_states": sum(t.states in worlds for t in primary),
    }


def reconstruct(domain, tasks):
    rows, fit, primary = [], [], []
    group_counts = collections.Counter()
    contacts = collections.Counter()
    for group in components(tasks):
        train = [r for r in group if r.fold == "train"]
        if not train:
            continue
        ids = sorted(r.id for r in train)
        component = domain + ":" + digest(ids)[:20]
        official = ",".join(sorted({r.fold for r in group if r.fold in ("dev", "test")}))
        representative = None
        if official:
            assignment = "excluded"
            contacts[official] += 1
        elif int(digest(["source-holdout-v1", domain, component]), 16) % 3 == 0:
            assignment = "fit"
            fit.extend(train)
        else:
            assignment = "heldout"
            representative = min(train, key=lambda r: digest(["source-primary-v1", domain, component, r.id]))
            primary.append(representative)
        group_counts[assignment] += 1
        for r in train:
            rows.append((r.id, component, assignment, int(r == representative), official))

    # One canonical row per TRAIN record, including all transitive exclusions.
    lines = ["\t".join([domain, *map(str, row)]) + "\n" for row in sorted(rows)]
    counts = collections.Counter(r[2] for r in rows)
    summary = {
        "public_train_rows": len(rows), "excluded_components": group_counts["excluded"],
        "excluded_rows": counts["excluded"], "excluded_components_by_official_fold": dict(contacts),
        "fit_components": group_counts["fit"], "fit_rows": len(fit),
        "held_components": group_counts["heldout"], "held_rows": counts["heldout"],
        "primary_tasks": len(primary), "extra_held_versions": counts["heldout"] - len(primary),
        "complete_blocks": len(primary) // 4, "tail_tasks": len(primary) % 4,
        **count_overlaps(fit, primary),
        "assignment_rows_sha256": hashlib.sha256("".join(lines).encode("utf-8")).hexdigest(),
    }
    return summary, lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="directory containing the twelve rlong TSVs")
    parser.add_argument("--download", action="store_true", help="fetch missing public input files")
    parser.add_argument("--assignments", type=Path, help="write the verified split to a new TSV file")
    args = parser.parse_args()
    reference = json.loads(REFERENCE.read_text(encoding="utf-8-sig"))
    summaries, lines = {}, []
    for domain in ("alchemy", "scene", "tangrams"):
        tasks = read_tasks(args.data_dir, domain, reference, args.download)
        slug = "tangram" if domain == "tangrams" else domain
        summary, assignments = reconstruct(slug, tasks)
        if summary != reference["domains"][slug]:
            raise ValueError(f"Split differs from archived {slug} manifest or counts:\n{summary}")
        summaries[slug] = summary
        lines.extend(assignments)
    if args.assignments:
        with args.assignments.open("x", encoding="utf-8", newline="") as output:
            output.write(HEADER)
            output.writelines(lines)
    keys = ("public_train_rows", "excluded_rows", "fit_rows", "primary_tasks", "complete_blocks",
            "tail_tasks", "primary_with_fit_instruction", "primary_with_fit_instruction_and_transition")
    totals = {key: sum(r[key] for r in summaries.values()) for key in keys}
    print(json.dumps({"domains": summaries, "totals": totals}, indent=2))
    print("PASS: 12 input hashes, all original TRAIN assignments, domain counts and overlap counts.", file=sys.stderr)


if __name__ == "__main__":
    main()
