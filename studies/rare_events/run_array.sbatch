#!/bin/bash
# Run one task of an experiment module as a Slurm array job (one CPU core per task).
# Submit from the repository root. TASK in ARGS is replaced by the array index, for example:
#   sbatch --array=0-99 --export=ALL,MODULE=headroom,ARGS="run main TASK" studies/rare_events/run_array.sbatch
#   sbatch --array=0-17 --export=ALL,MODULE=polishing,ARGS="train-slice TASK --slices 18" studies/rare_events/run_array.sbatch
# Set the partition, time limit, memory and account for your cluster on the command line (-p, -t, --mem, -A).
#SBATCH -J rare-events
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -o logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs
THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
export POLISHING_THREADS=$THREADS CHAIN16_THREADS=$THREADS
export RARE_EVENTS_OUT="${RARE_EVENTS_OUT:-$PWD/output}" PYTHONUNBUFFERED=1
I="${SLURM_ARRAY_TASK_ID:-0}"
exec python -m "studies.rare_events.${MODULE:?set MODULE}" ${ARGS//TASK/$I}
