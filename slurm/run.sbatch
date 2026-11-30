#!/bin/bash
# sbatch options come from [tool.cluv.sbatch_args] in pyproject.toml (all clusters,
# with per-cluster overrides) and from per-experiment flags in slurm/__main__.py.

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR}}"
EXPERIMENT="${EXPERIMENT:?EXPERIMENT not set — submit via python -m slurm submit}"
cd "$REPO_ROOT"

mkdir -p "/scratch/${USER}/logs/mue/${SLURM_JOB_NAME}"

module load python/3.13 cuda/12

if [[ ! -d .venv ]]; then
    echo "Missing .venv in $REPO_ROOT — run cluv sync before running"
    exit 1
fi

VENV="${REPO_ROOT}/.venv/bin/python"


task_id="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID not set}"
eval "$("$VENV" -m slurm.prepare_task "$EXPERIMENT" "$task_id")"
echo "experiment=${EXPERIMENT} task=${task_id}: ${MAIN_ARGS}"
exec "$VENV" ${MAIN_ARGS}
