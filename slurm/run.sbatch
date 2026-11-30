#!/bin/bash
#SBATCH --time=3:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=32G
#SBATCH --gres=gpu:l40s:1
#SBATCH --output=/scratch/%u/logs/mue/%x/%j_%a.out
#SBATCH --error=/scratch/%u/logs/mue/%x/%j_%a.err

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
