#!/bin/bash
# The original collection ran as a user service to survive shell disconnects.
set -euo pipefail
project=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
cd "$project"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1
export BVI_RPC_TIMEOUT_SECONDS=360
py="$project/.venv/bin/python"
prefix=scripts.revision_20261130.interactive
run_stage(){
  local phase=$1 code=0
  for try in 1 2 3; do
    "$py" -u -m "$prefix.formal_run" "$phase" && return 0
    code=$?
    if [ "$code" = 75 ]; then return 75; fi
    if [ "$try" -lt 3 ]; then sleep 5; fi
  done
  return "$code"
}
case "${1:-}" in
  fit)
    "$py" -u -m "$prefix.formal_geometry"
    run_stage fit-prefix
    "$py" -u -m "$prefix.formal_run" fit-gate
    run_stage fit-reentry
    "$py" -u -m "$prefix.formal_validate" fit
    ;;
  population)
    test -f results/revision_20261130/interactive/formal_native_v1/fit/VERIFIED.json
    test -f results/revision_20261130/interactive/formal_native_v1/GATE.json
    test -f results/revision_20261130/interactive/formal_native_v1/SPLIT.json
    test -f results/revision_20261130/interactive/formal_native_v1/ACQUISITION.json
    run_stage population
    "$py" -u -m "$prefix.formal_validate" population
    "$py" -u -m "$prefix.formal_report"
    ;;
  *) echo "Expected fit or population" >&2; exit 2 ;;
esac
