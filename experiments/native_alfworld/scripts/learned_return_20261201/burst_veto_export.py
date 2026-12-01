"""Export the unchanged veto coefficients after exact archived-prediction verification."""
import json

import numpy as np

from burst_veto import DEST, FEATURES, fit_trigger
from evaluate import read_gzip


def predict_frozen(model, X):
    missing = np.isnan(X)
    filled = np.where(missing,np.array(model["imputer_median"]),X)
    augmented = np.concatenate([filled,missing[:,model["missing_indicator_columns"]]],axis=1)
    kept = augmented[:,model["retained_columns"]]
    standardized = (kept-np.array(model["scaler_mean"]))/np.array(model["scaler_scale"])
    return standardized@np.array(model["ridge_coefficients"])+model["ridge_intercept"]


def main():
    candidates = read_gzip(DEST/"CANDIDATES.jsonl.gz")
    outcomes = {r["id"]:r for r in read_gzip(DEST/"CANDIDATE_LABELS.jsonl.gz")}
    training = np.array([outcomes[r["id"]]["training_role"]=="veto" for r in candidates])
    features = np.array([[r["values"][k] for k in FEATURES] for r in candidates],dtype=np.float64)
    utility = np.array([outcomes[r["id"]]["native_delta"]-outcomes[r["id"]]["expert_delta"]/40
                        for r in candidates],dtype=np.float64)
    old = np.array([r["prediction"] for r in candidates])
    assert len(candidates) == len(outcomes) == 912 and int(training.sum()) == 72
    pipeline = fit_trigger(features[training],utility[training])
    assert np.array_equal(pipeline.predict(features),old)
    steps = pipeline.named_steps
    imputer = steps["simpleimputer"]
    selector = steps["variancethreshold"]
    scaler = steps["standardscaler"]
    ridge = steps["ridge"]
    model = {
        "feature_order":list(FEATURES),
        "fit_rows":int(training.sum()),
        "ridge_alpha":10,
        "expert_call_weight":1/40,
        "buy_threshold_strict_lower_bound":0,
        "imputer_median":imputer.statistics_.tolist(),
        "missing_indicator_columns":imputer.indicator_.features_.tolist(),
        "retained_columns":selector.get_support(indices=True).tolist(),
        "scaler_mean":scaler.mean_.tolist(),
        "scaler_scale":scaler.scale_.tolist(),
        "ridge_coefficients":ridge.coef_.tolist(),
        "ridge_intercept":float(ridge.intercept_),
        "archived_predictions_verified_exact":len(old),
        "archived_minimum_absolute_margin":float(np.min(np.abs(old))),
    }
    clean = predict_frozen(model,features)
    assert np.allclose(clean,old,rtol=0,atol=1e-15)
    assert np.array_equal(clean>0,old>0)
    model["export_max_absolute_prediction_error"] = float(np.max(np.abs(clean-old)))
    (DEST/"FROZEN_VETO_MODEL.json").write_text(
        json.dumps(model,indent=2,allow_nan=False)+"\n",encoding="utf8"
    )
    print(model["archived_predictions_verified_exact"], model["export_max_absolute_prediction_error"])


if __name__ == "__main__":
    main()
