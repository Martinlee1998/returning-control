"""Shared archive inputs, cost accounting, and four-arm replay."""
from pathlib import Path
from dataclasses import dataclass
import sys

OUT = Path(__file__).resolve().parent
SCONE = OUT.parent / "scone"
FAIR = SCONE / "fair_rankers"
sys.path.insert(0, str(FAIR))
from project import DOMAINS, NAMES, SEEDS, digest, partition, read_gz, write_gz
from evaluate import billing

ARMS = ("immediate", "early", "late", "through")


@dataclass(frozen=True)
class Task:
    row: dict
    action_agrees: bool
    same_world4: bool
    same_fifth_query: bool

    @property
    def block(self):
        return self.row["block"]

    @property
    def xs(self):
        return self.row["xs"]

    @property
    def eligible4(self):
        return self.xs[0] is not None

    @property
    def training_hits(self):
        return self.row["training_hits"]

    @property
    def reference_calls(self):
        return int(self.eligible4) + int(self.xs[2] is not None)

    @property
    def distinct_fifth(self):
        return self.xs[1] is not None and not self.same_fifth_query


@dataclass(frozen=True)
class Decision:
    arm: int
    q4: bool
    q5: bool
    return5: bool = False
    reenter5: bool = False
    unsupported4: bool = False
    unsupported5: bool = False

    def __post_init__(self):
        assert 0 <= self.arm <= 3 and self.arm // 2 == self.q5
        assert not self.reenter5 or (self.return5 and self.q5)


def decision(task, q4, q5, **audit):
    assert not q4 or task.eligible4
    use_consulted_track = q4 or not task.eligible4
    reached = 2 if use_consulted_track else 1
    assert not q5 or task.xs[reached] is not None
    return Decision(int(use_consulted_track) + 2 * int(q5), bool(q4), bool(q5), **audit)


def reference(task):
    return decision(task, task.eligible4, task.xs[2] is not None)


def no_query(task):
    return decision(task, False, False)


def thrifty_key(task, risk4):
    return risk4, digest("bvi-external-thrifty-return-20261130", task.block)


def measure(decisions, outcomes):
    reference_wins = sum(hits[3] for hits in outcomes.values())
    result = dict(blocks=len(decisions), wins=0, misses=0, gains=0, reference_wins=reference_wins)
    assert decisions.keys() == outcomes.keys()
    for field in ("q4", "q5", "return5", "reenter5", "unsupported4", "unsupported5"):
        result[field] = sum(getattr(d, field) for d in decisions.values())
    for block, d in decisions.items():
        hits = outcomes[block]
        win = hits[d.arm]
        result["wins"] += win
        result["misses"] += int(hits[3] > win)
        result["gains"] += int(win > hits[3])
    result["later_calls"] = result["q4"] + result["q5"]
    assert result["wins"] == reference_wins - result["misses"] + result["gains"]
    return result


def input_tasks():
    features = read_gz(FAIR / "features.json.gz")
    agreement = read_gz(OUT / "native_agreement.json.gz")
    assert features["features"] == NAMES and len(NAMES) == 19
    for seed in SEEDS:
        rows = features["fits"][seed]
        risk_blocks = [r["block"] for r in rows if "risk" in r["entries"]]
        assert len(risk_blocks) == len(set(risk_blocks)) == 1468
        train, formal, target = map(set, partition(risk_blocks))
        assert (len(train), len(formal), len(target)) == (334, 400, 734)
        assert train.isdisjoint(formal | target) and formal.isdisjoint(target)
        groups = [{r["group"] for r in rows if r["block"] in split} for split in (train, formal, target)]
        assert all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i))
        tasks = []
        for r in rows:
            key = r["domain"] + "/" + r["rid"]
            annotations = [agreement["fits"][seed][e][key] for e in r["entries"]]
            assert all(a == annotations[0] for a in annotations)
            block, group, e4, agrees, same_world, e5, same_query = annotations[0]
            assert (block, group, e4) == (r["block"], r["group"], r["xs"][0] is not None)
            assert e5 == [x is not None for x in r["xs"][1:]]
            assert agrees == (r["tracks"][0] == r["tracks"][1])
            assert not same_query or all(e5)
            assert e4 or agrees
            assert all(x is None or x[-1] == int(i == 2 and not agrees)
                       for i, x in enumerate(r["xs"]))
            assert ("training_hits" in r) == (block in train)
            if block not in train:
                assert r["entries"] == ["risk"]
            tasks.append(Task(r, agrees, same_world, same_query))
        train_tasks = [r for r in tasks if r.block in train]
        bill = billing(rows, train)
        assert bill["training_distinct_fifth"] == sum(t.distinct_fifth for t in train_tasks)
        assert (bill["training_tasks"], bill["training_later_calls"], bill["training_extra_initial"]) == {
            "181119": (586, 1217, 252), "181120": (589, 1219, 255),
        }[seed]
        yield seed, train_tasks, {r.block: r for r in tasks if r.block in formal}, {
            r.block: r for r in tasks if r.block in target
        }, bill
