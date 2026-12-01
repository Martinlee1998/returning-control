"""Score frozen weighted handback heads from a public checkpoint and receiver receipt."""
import json
import math
from pathlib import Path

from scripts.learned_return_20261201.extract import public_features

MODEL_PATH = Path("results/timing_development_20261201/heads/HEADS.json")
CHECKPOINT_HEADS = {2: ("P2","R2"), 4: ("P4",)}


def load_models(path=MODEL_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def features_at_probe(public, response):
    expected = {"initial_observation","current_observation","history","current_menu","your_task"}
    assert set(public)==expected
    assert response["status"] in ("ok","length")
    assert type(response["choice"]) is int and not response.get("parse_error")
    proposal = public["current_menu"][str(response["choice"])]
    history = public["history"]
    preceding = [public["initial_observation"]]+[step["observation"] for step in history[:-1]]
    repeat = any(obs==public["current_observation"] and step["action"]==proposal
                 for obs,step in zip(preceding,history,strict=True))
    logprobs = response["generated_logprobs"]
    stop = min(response.get("choice_token_positions",[len(logprobs)]))
    prefix = logprobs[:min(32,stop)]
    assert prefix and all(map(math.isfinite,prefix))
    score = -sum(prefix)/len(prefix)
    choice = response["choice_token_logprobs"]
    assert choice and all(map(math.isfinite,choice))
    uncertainty = 1-math.exp(sum(choice)/len(choice))
    return public_features(public,proposal,score,repeat,uncertainty)


def predict_model(values, model):
    if "constant_probability" in model:
        return model["constant_probability"]
    augmented = [x if x is not None else m for x,m in zip(values,model["medians"],strict=True)]
    augmented += [int(values[i] is None) for i in model["indicator_indices"]]
    linear = model["intercept"]+math.fsum(
        (augmented[i]-m)/s*b for i,m,s,b in
        zip(model["retained"],model["means"],model["scales"],model["coefficients"],strict=True)
    )
    if linear >= 0:
        return 1/(1+math.exp(-linear))
    v = math.exp(linear)
    return v/(1+v)


def score_checkpoint(k, public, response, frozen_models):
    names = CHECKPOINT_HEADS[k]
    if public is None or response is None:
        assert public is None and response is None
        return {name:math.inf for name in names}
    vector = features_at_probe(public,response)
    columns = frozen_models["feature_columns"]
    assert set(vector)==set(columns)
    return {name:predict_model([vector[c] for c in columns],frozen_models["models"][name])
            for name in names}
