"""Observed research collection times from the collector's per-wave execution ledger."""
import json


def collection_timing(roots):
    windows = []
    fields = ("elapsed", "gpu_rpc_wait", "receiver_generation_wall", "provider_join_wait_after_receiver")
    totals = {field: 0. for field in fields}
    waves = 0
    for root in roots:
        for path in root.glob("launch-*/wave_timing.jsonl"):
            start = end = None
            with path.open() as stream:
                for line in stream:
                    wave = json.loads(line)
                    start = wave["wall_start"] if start is None else min(start, wave["wall_start"])
                    stop = wave["wall_start"] + wave["elapsed"]
                    end = stop if end is None else max(end, stop)
                    for field in fields:
                        totals[field] += wave[field]
                    waves += 1
            if start is not None:
                windows.append((start, end))
    return dict(recorded_waves=waves, logged_launches=len(windows),
                first_to_last_acquisition_wave_wall_seconds=(max(b for a,b in windows)-min(a for a,b in windows)) if windows else 0.,
                sum_within_launch_first_to_last_wave_wall_seconds=sum(b-a for a,b in windows),
                summed_monotonic_wave_seconds=totals,
                interpretation="Research acquisition for all recorded branches. First-to-last span includes pauses between launches. Within-launch spans include gaps between waves. Model initialization before the first wave and verification after collection are outside these spans. Provider join time is the residual after concurrent receiver inference.")
