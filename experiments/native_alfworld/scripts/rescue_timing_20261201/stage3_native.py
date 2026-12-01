"""Execute and verify only the Stage 3 controller's atomically published requests."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import argparse
import fcntl
import json
import time
import uuid

from scripts.revision_20261130.interactive.v3_study import run_chunk
from scripts.timing_development_20261201.collect import load_design as load_development
from scripts.timing_development_20261201.collect import record_path as development_record
from scripts.timing_development_20261201.compact import compact_branch
from scripts.rescue_timing_20261201.collect import (
    ARCHIVES, ARMS, BASE, CAP, DESIGN, FORMAL, OUT as STAGE2, ROOT, RescueCalls,
    load_design as load_stage2, open_db, physical_accounts, read, save, store_new, worker,
)
from scripts.rescue_timing_20261201.native_policy import RescueEpisode
from scripts.rescue_timing_20261201.verify import check_schedule, read_receipts, replay


STAGE3 = DESIGN / "stage3"
CONTROLLER = DESIGN / "controller"
OUT = STAGE3 / "native"
SOURCE = "rescue_stage3"
HISTORICAL = {**ARCHIVES, "rescue": STAGE2}


def allowed_tasks():
    acquired = {task["id"] for task, _ in load_stage2()}
    return {task["id"]: (task, parent) for task, parent in load_development() if task["id"] not in acquired}


def requests(out, tasks, config, bands):
    pending = []
    for path in sorted((out / "requests").glob("*/*.json")):
        arm, ident = path.parent.name, path.stem
        if arm not in ARMS or ident not in tasks:
            raise ValueError(f"Request outside the frozen missing-arm frame: {arm}/{ident}")
        request = read(path)
        if not set(config["new_branch_request_fields"]) <= request.keys():
            raise ValueError(f"Incomplete frozen request provenance: {arm}/{ident}")
        if (request["arm"], request["task_id"]) != (arm, ident):
            raise ValueError(f"Request file identity mismatch: {arm}/{ident}")
        stage, rotation = request["stage"], request["rotation"]
        if stage not in ("calibration", "assessment") or type(rotation) is not int or not 0 <= rotation < 3:
            raise ValueError(f"Invalid phase or rotation for {arm}/{ident}")
        expected_band = config["rotation_order"][rotation][f"{stage}_band"]
        if bands[str(tasks[ident][0]["room"])] != expected_band:
            raise ValueError(f"Request outside its frozen {stage} band: {arm}/{ident}")
        if request["controller"] not in config["candidates"] or not request["reason"]:
            raise ValueError(f"Invalid controller provenance for {arm}/{ident}")
        if (out / "verified" / arm / path.name).exists():
            continue
        if stage == "assessment" and not all((CONTROLLER / name).is_file() for name in (
                "CALIBRATED.json", "ASSESSMENT_ROUTES.json")):
            raise RuntimeError("Assessment acquisition attempted before the cutoffs and admissions froze")
        if (out / "pending" / arm / path.name).exists():
            raise RuntimeError(f"A previously requested path needs infrastructure recovery: {arm}/{ident}")
        pending.append((*tasks[ident], arm))
    return pending


def verify_record(task, parent, row, databases):
    ident = task["id"]
    ref_path = FORMAL / "population" / "reference" / (ident + ".json")
    ref = read(ref_path)
    p2 = read(development_record(task, 2, "permanent"))
    eligible = parent["eligibility"] == "actionable_handback"
    assert row["task"] == task and row["arm"] in ARMS
    assert row["reference_record"] == str(ref_path.relative_to(ROOT))
    assert ref["outcome"] == parent["arms"]["reference"]["won"] and p2["task"] == task
    receipts = read_receipts(row, databases, {})
    check_schedule(row, ref, p2, eligible, receipts)
    replay(task, row, receipts)
    branch = compact_branch(row, 2, eligible)
    timing = {key: row[key] for key in ("rescue_start", "rescue_checkpoint", "rescue_allowance")}
    return dict(branch, **timing, id=ident, arm=row["arm"], verified_native=True)


def acquire_batch(jobs, calls, pool, slots, launch, databases):
    fresh, verify_only = [], []
    for task, parent, arm in jobs:
        raw = OUT / "records" / arm / (task["id"] + ".json")
        if raw.exists():
            verify_only.append((task, parent, raw, arm))
        else:
            fresh.append((task, parent, raw, arm))
    futures = [pool.submit(RescueEpisode, task, parent, arm, launch, slot)
               for (task, parent, _, arm), slot in zip(fresh, slots)]
    episodes = [future.result() for future in futures]
    run_chunk(episodes, calls)
    broken = [(episode, job) for episode, job in zip(episodes, fresh, strict=True) if episode.pending_infrastructure]
    for episode, (task, parent, raw, arm) in zip(episodes, fresh, strict=True):
        if not episode.pending_infrastructure:
            store_new(raw, episode.pack())
            verify_only.append((task, parent, raw, arm))
    for task, parent, raw, arm in verify_only:
        result = verify_record(task, parent, read(raw), databases)
        assert result["arm"] == arm
        store_new(OUT / "verified" / arm / raw.name, result)
    if broken:
        # Let the inherited exact-input ledger recover or make its single metered retry.
        # Never promote a provider/GPU request failure to a native outcome.
        store_new(launch / f"retry-{uuid.uuid4().hex}.json", [
            {"id": episode.task["id"], "arm": episode.rescue_arm, "error": episode.error}
            for episode, _ in broken])
    return [job for _, job in broken]


def run(slots, once):
    tasks = allowed_tasks()
    assert len(tasks) == 556
    config = read(DESIGN / "STAGE3_CONFIG.json")
    assert config["reserved_ids_allocated"] == 0 and config["new_branch_arms"] == list(ARMS)
    assert read(DESIGN / "PHASE2_AUDIT.json")["passed"] is True
    bands = read(HISTORICAL["development"].parent / "DEVELOPMENT_BANDS.json")["room_bands"]
    prior = read(STAGE2 / "VERIFIED.json")
    assert prior["complete"] and prior["scheduled_paths"] == 540
    stage2_charge = prior["physical_accounts"]["charged_nanodollars"]
    remaining_cap = (round(CAP * 1e9) - stage2_charge) / 1e9
    assert 0 <= remaining_cap <= CAP
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "native.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = requests(OUT, tasks, config, bands)
        if not queue:
            return
        assert len(read(CONTROLLER / "FITTED.json")["banks"]) == 3
        save(OUT / "INPUTS.json", dict(stage2_charged_nanodollars=stage2_charge,
             stage3_cap_nanodollars=round(remaining_cap * 1e9), combined_cap_nanodollars=round(CAP * 1e9),
             historical_namespaces=list(HISTORICAL), current_namespace=SOURCE))
        with ExitStack() as stack:
            gpu_lock = stack.enter_context((BASE / "gpu.lock").open("r"))
            fcntl.flock(gpu_lock, fcntl.LOCK_EX)
            launch = OUT / ("launch-" + uuid.uuid4().hex)
            launch.mkdir()
            archives = {key: stack.enter_context(closing(open_db(path))) for key, path in HISTORICAL.items()}
            calls = RescueCalls(launch, OUT, archives, source=SOURCE, budget_cap=remaining_cap)
            stack.callback(calls.db.close)
            stack.callback(calls.gpu.close)
            stack.callback(calls.settle_old_receipts)
            databases = {**archives, SOURCE: calls.db}
            provider_pool = stack.enter_context(ThreadPoolExecutor(max_workers=slots))
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=slots))
            calls.pool, calls.native_pool = provider_pool, pool
            workers = []
            retrying = set()
            while True:
                if queue:
                    batch = queue[:slots]
                    while len(workers) < len(batch):
                        slot = worker(launch)
                        stack.callback(slot.close)
                        workers.append(slot)
                    unresolved = acquire_batch(batch, calls, pool, workers, launch, databases)
                    print(json.dumps(dict(verified=len(batch) - len(unresolved), retrying=len(unresolved))), flush=True)
                    for task, _, _, arm in unresolved:
                        key = task["id"], arm
                        if key in retrying:
                            store_new(OUT / "pending" / arm / (task["id"] + ".json"),
                                      dict(id=task["id"], arm=arm, status="unresolved_infrastructure"))
                            raise RuntimeError(f"Unresolved native receipt after recovery: {arm}/{task['id']}")
                        retrying.add(key)
                elif once or (STAGE3 / "CONTROLLER_DONE.json").is_file():
                    break
                else:
                    time.sleep(2)
                queue = requests(OUT, tasks, config, bands)
        accounts = physical_accounts(OUT, cap=remaining_cap)
        save(launch / "ACCOUNTS.json", accounts)
        if (STAGE3 / "CONTROLLER_DONE.json").is_file():
            save(OUT / "ACCOUNTS.json", accounts)
        print(json.dumps(accounts), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native-slots", type=int, choices=(6, 12, 24), default=12)
    cli.add_argument("--once", action="store_true", help="Exit when the current request queue is empty")
    args = cli.parse_args()
    run(args.native_slots, args.once)
