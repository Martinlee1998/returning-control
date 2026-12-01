"""Verify the sufficient condition for ordered first-loss keys, using every enrolled block."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


SCONE = Path(__file__).resolve().parent
DOMAINS = ("alchemy", "scene", "tangram")


def read(name):
    with gzip.open(SCONE / name, "rt", encoding="utf-8") as file:
        return json.load(file)


def main():
    archive = read("scone_numeric.json.gz")
    endpoints = read("endpoints/endpoint_bits.json.gz")["seeds"]
    for seed, rosters in archive["paths"].items():
        # The ledger contains all 5,877 tasks. Its 1,468 complete blocks supply
        # one enrolled member each. The five tasks in partial blocks are unassisted.
        task_rows = archive["tasks"][seed]
        sizes = Counter(row[3] for row in task_rows)
        complete = {block for block, size in sizes.items() if size == 4}
        assert len(task_rows) == 5877 and len(complete) == 1468
        assert sum(size for size in sizes.values() if size != 4) == 5
        for roster, rows in rosters.items():
            assert len(rows) == 1468 and {row[2] for row in rows} == complete
            pairs = Counter()
            for domain, task, block, scores, tracks, outcomes in rows:
                assert len(outcomes) == 4 and set(outcomes) <= {0, 1}
                neither, fourth_only, fifth_only, both = outcomes
                if tracks[0] == tracks[1]:
                    assert neither == fourth_only and fifth_only == both
                if both:
                    pairs[neither, fifth_only] += 1
            # At a shared cutoff the two rules have the same fourth decision.
            # If they differ, P used neither consultation and R used fifth only.
            # Only a reference win can contribute to the missed-success loss.
            assert pairs[1, 0] == 0
            print(seed, roster, "complete blocks", len(rows), "reference wins",
                  sum(pairs.values()), "never/fifth-only", dict(sorted(pairs.items())))

        # Independent explanation on the two risk rosters. Entries cover
        # ALL risk-selected tasks and are keyed by the archive's order digest.
        rows = rosters["risk"]
        checked = changed = correct_on_other_fourth = 0
        final_reference_wins = Counter()
        for domain in DOMAINS:
            ordered = sorted((row for row in rows if row[0] == domain), key=lambda row: row[1])
            bits = endpoints[seed][domain]
            ids = [row[1] for row in ordered]
            digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
            assert len(ids) == len(set(ids)) == bits["arm_n"] == len(bits["base_fourth_correct"])
            assert digest == bits["arm_order_sha256"]
            four_arms = bits["arm_bits"]["all5"]
            assert len(four_arms) == 4 * len(ids)
            for name in ("final_world", "strict_fifth"):
                series = bits["arm_bits"][name]
                assert len(series) == 4 * len(ids)
                for offset in range(0, len(series), 4):
                    neither, _, fifth_only, both = map(int, series[offset:offset+4])
                    assert not (both and neither and not fifth_only)
                    final_reference_wins[name] += both
            for index, row in enumerate(ordered):
                fourth_correct = bits["base_fourth_correct"][index]
                assert fourth_correct in "01"
                assert list(map(int, four_arms[4 * index:4 * index + 4])) == row[5]
                checked += 1
                if row[5][3] and row[4][0] != row[4][1]:
                    changed += 1
                    correct_on_other_fourth += int(fourth_correct)
        assert checked == 1468 and correct_on_other_fourth == 0
        print(seed, "risk alternative-endpoint reference wins", dict(final_reference_wins))
        print(seed, "risk fourth correctness coverage", checked,
              "reference wins on distinct fourth tracks", changed,
              "correct unassisted fourth world in those cases", correct_on_other_fourth)


if __name__ == "__main__":
    main()
