"""Verify published cells without writing files. Add --full for the paired draws."""
import argparse
import json
import math
import sys
from pathlib import Path

from exact import exact
from project import read_gz


def equivalent(a, b, prefix="root"):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), prefix
        for k in a:
            equivalent(a[k], b[k], prefix+"."+k)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), prefix
        for i, (left,right) in enumerate(zip(a,b)):
            equivalent(left, right, f"{prefix}[{i}]")
    elif isinstance(a, float):
        assert math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-9), (prefix,a,b)
    else:
        assert a == b, (prefix,a,b)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def verify(scone, here, full, refit):
    source = scone/"scone_numeric.json.gz"
    ratings = here/"rankings.json.gz"
    inputs = here/"features.json.gz"
    published = read(here/"results.json")
    analytic = exact(source, ratings, inputs, published)
    equivalent(analytic, read(here/"exact.json"))
    print("Independent integer enumeration verified 16 fixed cells and exact split means.")
    if not (full or refit):
        return
    sys.path.insert(0,str(scone.resolve()))
    if refit:
        from fit import learn
        scores = learn(inputs)
        reference = read_gz(ratings)
        equivalent(scores["fits"],reference["fits"])
        assert scores["input_sha256"] == reference["input_sha256"]
        print("Re-fitted forest scores, five held-out folds and every training choice verified.")
    if full:
        import numpy as np
        from evaluate import run, REPS
        import scale_test
        simulated, pairs = run(source, inputs, ratings, REPS)
        equivalent(simulated,published)
        with np.load(here/"draws.npz",allow_pickle=False) as stored:
            assert set(pairs)==set(stored)
            for key,arr in pairs.items():
                np.testing.assert_array_equal(arr,stored[key])
        projected, rankings = read_gz(inputs), read_gz(ratings)
        selection = scale_test.select(projected,rankings)
        equivalent(selection,read(here/"scale_choices.json"))
        pressure = scale_test.evaluate(read_gz(source),projected,rankings,selection)
        equivalent(pressure, read(here/"scale_results.json"))
        print("10,000 shared draws, paired bootstrap, per-fit label bills and the 15-candidate sensitivity verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--scone",type=Path,default=here.parent)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    verify(args.scone,here,args.full,args.refit)
