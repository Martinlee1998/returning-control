"""Exploratory transport of the frozen historical burst veto to verified timing paths."""
from collections import Counter
from contextlib import closing
import gzip
import json
import math
import sqlite3
import sys

import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.timing_return_20261201.analyze import Design, ROLES, VOLUMES
from scripts.timing_return_20261201.collect import FORMAL, OUT, ROOT, load_design, read, record_path, reference, save

HISTORICAL = ROOT / "results/learned_return_20261201/burst_veto"


def rows(name):
    with gzip.open(HISTORICAL / f"{name}.jsonl.gz", "rt", encoding="utf8") as f:
        return list(map(json.loads, f))


def reconstruct(columns):
    """Restore the fixed historical ridge and check all published historical predictions."""
    train_ids = set(read(HISTORICAL / "ROSTERS.json")["burst_train_ids"])
    labels = {r["id"]: r for r in rows("CANDIDATE_LABELS")}
    candidates = rows("CANDIDATES")
    assert len(candidates) == len(labels) == 912 and len(train_ids) == 128
    assert {v["id"] for v in candidates} == set(labels)
    features = np.array([[v["values"][k] for k in columns] for v in candidates], dtype=float)
    target = np.array([labels[v["id"]]["native_delta"] - labels[v["id"]]["expert_delta"] / 40 for v in candidates])
    training = np.array([v["id"] in train_ids for v in candidates])
    assert training.sum() == 72
    model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                          VarianceThreshold(), StandardScaler(), Ridge(alpha=10))
    model.fit(features[training], target[training])
    predictions = model.predict(features)
    published = np.array([v["prediction"] for v in candidates])
    peak_error = float(np.max(np.abs(predictions - published)))
    assert peak_error < 1e-12 and np.array_equal(predictions > 0, [v["buy"] for v in candidates])
    imputer, selector, scaler, ridge = (step for _, step in model.steps)
    provenance = dict(
        training_task_ids=sorted(train_ids), historical_candidate_rows_verified=len(candidates),
        trained_candidate_rows=int(training.sum()), max_error_vs_saved_predictions=peak_error,
        features=list(columns), missing_value_medians=imputer.statistics_.tolist(),
        missing_indicator_indices=imputer.indicator_.features_.tolist(),
        variance_selector_mask=selector.get_support().tolist(),
        scale_mean=scaler.mean_.tolist(), scale_std=scaler.scale_.tolist(),
        coefficients=ridge.coef_.tolist(), intercept=float(ridge.intercept_), accept_if_prediction_strictly_above=0,
    )
    return model, train_ids, provenance


def historical_costs():
    fixed_veto, trigger, together = Counter(), Counter(), Counter()
    for row in rows("ACQUISITION_RECEIPTS"):
        banks = row["preexisting_branches_and_training_receipt_ids"]
        for role in ROLES:
            v, t = set(banks["veto_training"][role]), set(banks["old_trigger_fit"][role])
            fixed_veto[role] += len(v)
            trigger[role] += len(t)
            together[role] += len(v | t)
    assert fixed_veto == Counter(base=4514, expert=325) and trigger == Counter(base=866, expert=62)
    return dict(veto_screen_and_labels=dict(fixed_veto), trigger=dict(trigger), union=dict(together),
                incremental_veto_over_trigger={role: together[role] - trigger[role] for role in ROLES})


def transport_pair(p, r, k, db, get_candidate):
    t = r["reentry"]
    if t is None:
        assert (p["trace"], p["calls"], p["outcome"]) == (r["trace"], r["calls"], r["outcome"])
        return None, None
    if k > 1:
        assert p["release_step"] == r["release_step"] == r["entry"] + k < t
    source = next(c for c in r["calls"] if c["step"] == t and c["role"] == "base").get(
        "physical_source", "formal")
    feature_row, receipt = get_candidate({"permanent": p, "reentry": r}, db[source])
    return feature_row, dict(receipt, physical_source=source)


def collect_choices(model, get_candidate):
    checked = read(OUT / "TIMING_TASKS.json")["tasks"]
    frozen = load_design()
    assert len(checked) == len(frozen) == len({r["id"] for r in checked}) == 96
    with closing(sqlite3.connect(f"file:{FORMAL / 'physical.sqlite'}?mode=ro", uri=True)) as old, closing(
            sqlite3.connect(f"file:{OUT / 'physical.sqlite'}?mode=ro", uri=True)) as pilot:
        for (task, parent), receipt in zip(frozen, checked, strict=True):
            assert task["id"] == receipt["id"]
            path, _, _ = reference(task, parent)
            choices = {}
            for k in (1, 2, 4):
                p, r = (read(path.parent.parent / arm / path.name if k == 1 else record_path(task, k, arm))
                        for arm in ("permanent", "reentry"))
                feature_row, candidate = transport_pair(p, r, k, {"formal": old, "pilot": pilot}, get_candidate)
                prediction = float(model.predict(np.array([feature_row], dtype=float))[0]) if candidate else None
                choice = f"R{k}" if prediction is not None and prediction > 0 else f"P{k}"
                choices[str(k)] = dict(path=choice, old_candidate=candidate, prediction=prediction)
            choices["8"] = dict(path="REF", old_candidate=None, prediction=None)
            receipt["choices"] = choices
    return checked


def contrast(design, selected, baseline, ref, fixed_selected, fixed_baseline):
    as_array = lambda records, key: np.array([r[key] for r in records], dtype=int)
    won, base, full = (as_array(records, "won") for records in (selected, baseline, ref))
    delta = won - base
    rescue = delta == 1
    spoil = delta == -1
    by_role = {}
    for role in ROLES:
        operating = np.array([a["logical"][role] - b["logical"][role] for a, b in zip(selected, baseline, strict=True)])
        upfront = fixed_selected[role] - fixed_baseline[role]
        saving = -design.mean(operating)
        by_role[role] = dict(
            fixed_delta=upfront, deployment_delta_per_task=design.describe(operating),
            raw_total_delta={str(n): upfront - n * saving for n in VOLUMES},
            break_even_tasks=math.ceil(upfront / saving) if upfront > 0 and saving > 0 else None,
        )
    return dict(
        native_completion_delta=design.describe(delta),
        sample_gains=int(rescue.sum()), sample_losses=int(spoil.sum()),
        ref_win_rescues=[dict(id=r["id"], room=r["room"]) for i, r in enumerate(design.rows) if rescue[i] and full[i]],
        ref_win_spoils=[dict(id=r["id"], room=r["room"]) for i, r in enumerate(design.rows) if spoil[i] and full[i]],
        ref_failures_gained=int((rescue & (full == 0)).sum()), ref_failures_lost=int((spoil & (full == 0)).sum()),
        role_cost_deltas=by_role,
        leave_room_out_completion_delta={room: float(w @ delta / design.frame_n) for room, w in design.delete.items()},
    )


def main():
    native = read(OUT / "VERIFIED.json")
    assert native["complete"] and native["rows"] == 384 and native["tasks"] == 96
    # Reuse the original implementation for the exact shared candidate and feature contract.
    sys.path.insert(0, str(ROOT / "scripts/learned_return_20261201"))
    from burst_veto import FEATURES, get_candidate

    assert list(FEATURES) == read(HISTORICAL / "RESULTS.json")["feature_columns"]
    model, old_train, provenance = reconstruct(FEATURES)
    fixed = historical_costs()
    tasks = collect_choices(model, get_candidate)
    task_ids = {r["id"] for r in tasks}
    assert task_ids.isdisjoint(old_train)
    trigger_ids = {r["id"] for r in read(FORMAL / "FIT.json")["tasks"]}
    design = Design(tasks)
    ref = [r["policies"]["REF"] for r in tasks]
    zero = dict.fromkeys(ROLES, 0)
    results = {}
    for timing in ("1", "2", "4", "progress"):
        chosen = [r["choices"][str(r["adaptive_k"]) if timing == "progress" else timing] for r in tasks]
        selected = [r["policies"][v["path"]] for r, v in zip(tasks, chosen, strict=True)]
        baselines = {p: [r["policies"][p] for r in tasks] for p in ("P" + timing, "R" + timing)}
        baselines["REF"] = ref
        reached = np.array([r["old_candidate"] is not None for r in chosen], dtype=int)
        accepted = np.array([r["path"].startswith("R") and r["path"] != "REF" for r in chosen], dtype=int)
        results[timing] = dict(
            completion=design.describe(np.array([r["won"] for r in selected], dtype=int)),
            sample_candidates=int(reached.sum()), sample_accepted=int(accepted.sum()),
            sample_vetoed=int((reached - accepted).sum()),
            weighted_vetoed_per_task=design.describe(reached - accepted),
            paired={p: contrast(design, selected, baseline, ref, fixed["union"],
                                fixed["trigger"] if p == "R" + timing else zero)
                    for p, baseline in baselines.items()},
        )
    save(OUT / "VETO_FIXED_RECONSTRUCTION.json", provenance)
    save(OUT / "VETO_TIMING_TRANSFER.json", dict(
        exploratory_development=True, incremental_inference_calls=0, pilot_tasks=96,
        overlap_with_veto_train=0, overlap_with_scalar_gate_fit=len(task_ids & trigger_ids),
        shared_training_room_frame=True, first_handback_cutoff=None, fixed_calls=fixed, policies=results,
        per_task=[dict(id=r["id"], room=r["room"], stratum=r["stratum"], adaptive_k=r["adaptive_k"],
                       choices=r["choices"]) for r in tasks],
        restrictions=("Frozen one-time veto at the original scalar trigger on that timing branch. "
                      "Transfer uses exact native archived branch selection on historical training rooms and "
                      "carries no independent or strict-risk certification."),
    ))


if __name__ == "__main__":
    main()
