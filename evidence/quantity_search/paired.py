"""Descriptive matched-game checks across language and inference settings."""
from pathlib import Path
import argparse
import json
import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def effects(cases):
    return np.array([r["wins"]["search"] - r["wins"]["progress"] for r in cases])


def paired(first, other):
    x, y = effects(first), effects(other)
    table = np.zeros((3, 3), int)
    np.add.at(table, (x+1, y+1), 1)
    return dict(first_net=int(x.sum()), other_net=int(y.sum()),
                ordered_labels=["progress only", "tied", "search only"],
                first_rows_other_columns=table.tolist(),
                same_game_search_miss=sum(
                    a["ref"] and b["ref"] and not a["wins"]["search"] and not b["wins"]["search"]
                    for a, b in zip(first, other, strict=True)))


def review(cases):
    rooms, idx, sizes = np.unique([t["room"] for t in cases], return_inverse=True, return_counts=True)
    n = len(rooms)
    draws = np.random.default_rng(20261214).multinomial(n, [1/n]*n, 5000)
    d = effects(cases)
    ratio = (draws @ np.bincount(idx, weights=d)) / (draws @ sizes)
    return dict(n=len(d), rooms=n, net=int(d.sum()), interval=np.quantile(ratio, [.025, .975]).tolist(),
                opportunities=sum(t["eligible"] for t in cases),
                lost=sum(t["ref"] and not t["wins"]["search"] for t in cases))


def transitions(cases, left, right):
    pairs=[a for a in cases if a["stops"][left]!=a["stops"][right]]
    return dict(changed_stops=len(pairs),
                gains=sum(t["wins"][left] > t["wins"][right] for t in pairs),
                losses=sum(t["wins"][left] < t["wins"][right] for t in pairs))


def compare(a, b, c):
    first, third = a["cases"], b["cases"]
    other, same = (c[k]["cases"] for k in ("primary4080", "secondary5080"))
    assert len(first)==len(third)==len(other)==len(same)==1692
    for i, group in enumerate(zip(first, third, other, same, strict=True), 578):
        assert all(t["id"]==i for t in group)
        for key in ("room", "cohort", "family"):
            assert len({t[key] for t in group})==1
        for kind in ("stops", "wins"):
            assert all(same[i-578][kind][k]==v for k,v in third[i-578][kind].items())
    out = dict(first_third_5080=paired(first, third), third_5080_4080=paired(third, other))
    repeats = read(Path(__file__).with_name("repeats.json"))
    for how in ("exact", "normalized"):
        repeated = set(repeats[how+"_first"]) | set(repeats[how+"_second"])
        assert repeated <= {t["id"] for t in third}
        out["third_5080_without_"+how] = review([r for r in third if r["id"] not in repeated])
    for name, data in (("third_4080",other),("third_5080",same)):
        out[name] = dict(search_vs_progress=review(data),
                         menu_vs_search=transitions(data,"strict_menu","search"),
                         single_vs_menu=transitions(data,"single","strict_menu"))
    assert out["third_5080"]["search_vs_progress"]["interval"] == b["comparisons"]["progress"]["interval95"]
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first")
    parser.add_argument("third")
    parser.add_argument("quantity")
    parser.add_argument("--output", type=Path, required=True)
    args=parser.parse_args()
    data=compare(*map(read,(args.first,args.third,args.quantity)))
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n",encoding="utf8")
    print("Matched games across the three reports.")
