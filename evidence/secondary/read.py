"""List or display the manuscript's archived secondary measurements."""

import argparse
import gzip
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", nargs="?")
    args = parser.parse_args()
    data_file = Path(__file__).with_name("archived_measurements.json.gz")
    with gzip.open(data_file, "rt", encoding="utf8") as stream:
        records = json.load(stream)
    if args.comparison is None:
        for name, item in records.items():
            print(f"{name:31s} {item['project_relative_source']}")
    elif args.comparison in records:
        print(json.dumps(records[args.comparison], ensure_ascii=False, indent=2))
    else:
        parser.error(f"unknown comparison {args.comparison!r}; omit it to list all names")


if __name__ == "__main__":
    main()
