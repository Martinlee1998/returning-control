"""Reconstruct the native ordering counts from the compact action and endpoint projections."""
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent
DOMAINS = ("alchemy", "scene", "tangram")
FIELDS = (
    "n", "reference_and_none", "same_action", "different_action",
    "different_action_same_fourth_world", "same_action_same_history",
    "fifth_only_equals_reference", "forbidden", "all_action_different_world_same",
)


def read_gz(path):
    with gzip.open(EVIDENCE / path, "rt", encoding="utf8") as stream:
        return json.load(stream)


def main():
    expected = json.loads((HERE / "ordering_structure.json").read_text(encoding="utf8"))
    agreement = read_gz("external_return/native_agreement.json.gz")
    endpoints = read_gz("audit/scone_original_endpoints.json.gz")["paths"]
    counts, exceptions = {}, {}
    for seed, entries in endpoints.items():
        for entry, records in entries.items():
            annotations = agreement["fits"][seed][entry]
            assert {domain + "/" + rid for domain, rid, *_ in records} == annotations.keys()
            for endpoint, index in (("all_five", 3), ("final_world", 4)):
                domains = {d: dict.fromkeys(FIELDS, 0) for d in DOMAINS}
                for row in records:
                    domain, rid = row[:2]
                    values = row[index]
                    same_action, same_world = annotations[domain + "/" + rid][3:5]
                    tally = domains[domain]
                    tally["n"] += 1
                    tally["all_action_different_world_same"] += int(not same_action and same_world)
                    if not (values[0] and values[3]):
                        continue
                    tally["reference_and_none"] += 1
                    tally["same_action"] += int(same_action)
                    tally["different_action"] += int(not same_action)
                    tally["different_action_same_fourth_world"] += int(not same_action and same_world)
                    tally["same_action_same_history"] += int(same_action and same_world)
                    tally["fifth_only_equals_reference"] += int(values[2] == values[3])
                    tally["forbidden"] += int(not values[2])
                    if not same_action:
                        exceptions[seed, entry, domain, rid, endpoint] = (values, same_world)
                domains["pooled"] = {key: sum(v[key] for v in domains.values()) for key in FIELDS}
                for d, tally in domains.items():
                    counts["/".join((seed, entry, d, endpoint))] = tally
    assert counts == expected["counts"]
    for row in expected["exceptions"]:
        key = (str(row["seed"]), row["entry"], row["domain"], row["id"], row["endpoint"])
        assert exceptions.pop(key) == (row["outcomes"], row["same_fourth_world"])
        assert row["cpu_prefix_actions"][3] != row["paid_prefix_actions"][3]
    assert not exceptions
    print(f"Native ordering structure: {len(counts)} endpoint/domain cells verified.")


if __name__ == "__main__":
    main()
