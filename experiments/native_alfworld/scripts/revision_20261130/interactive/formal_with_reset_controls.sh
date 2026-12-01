#!/bin/bash
# Primary blind acquisition completes before either single-model trajectory is acquired.
set -euo pipefail
project=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
cd "$project"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1
export BVI_RPC_TIMEOUT_SECONDS=360
py="$project/.venv/bin/python"
prefix=scripts.revision_20261130.interactive
out=results/revision_20261130/interactive/formal_native_v1
"$py" -u -m "$prefix.reset_controls" freeze-roster
if [[ ! -f "$out/reset_controls/PRIMARY_ANALYSIS_COMPLETE" ]]; then
    bash scripts/revision_20261130/interactive/formal_queue.sh population
    "$py" -u -m "$prefix.compact_replay" "$out"
    touch "$out/reset_controls/PRIMARY_ANALYSIS_COMPLETE"
fi
for attempt in 1 2 3; do
    if "$py" -u -m "$prefix.reset_controls" collect; then
        "$py" -u -m "$prefix.reset_controls_report"
        exit 0
    fi
    if [[ "$attempt" -lt 3 ]]; then sleep 5; fi
done
"$py" -u -m "$prefix.reset_controls_report" --partial
exit 1
