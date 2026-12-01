#!/bin/bash
#PBS -N ss1_baseline_smoketest
#PBS -l select=1:ncpus=12:ngpus=1:mem=96gb:scratch_ssd=100gb:gpu_mem=16gb
#PBS -l walltime=00:30:00
#PBS -j oe

set -u

NAME=ss1_smoketest
PROJECT_DIR="/storage/brno2/home/$USER/soundspaces/sound-spaces"
LOG_DIR="$PROJECT_DIR/logs"
MODEL_OUT="$PROJECT_DIR/data/models/replica_audiogoal_depth_$NAME"
mkdir -p "$LOG_DIR" "$MODEL_OUT"
START_TIME="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/job-${START_TIME}-${PBS_JOBID:-manual}-${NAME}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

test -n "${SCRATCHDIR:-}" || {
    echo >&2 "Variable SCRATCHDIR is not set!"
    exit 1
}

echo "Smoke test started on $(hostname) at $(date)"
nvidia-smi

module add mambaforge
set +u
mamba activate /storage/brno2/home/miapp/.conda/envs/ss
set -u

mkdir -p "$SCRATCHDIR/data"
cp -r "$PROJECT_DIR/data/"* "$SCRATCHDIR/data/"
cp -r "$PROJECT_DIR/ss_baselines" "$PROJECT_DIR/soundspaces" "$PROJECT_DIR/configs" "$SCRATCHDIR/"
cd "$SCRATCHDIR"

export PYTHONPATH="$SCRATCHDIR:$PYTHONPATH"
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TF_ENABLE_ONEDNN_OPTS=0
export MALLOC_TRIM_THRESHOLD_=0
export MALLOC_ARENA_MAX=2

# One update with the production worker count checks the same worker/IPC path
# while keeping the checkpoint output separate from the real training run.
stdbuf -oL -eL python -u ss_baselines/av_nav/run.py \
    --run-type train \
    --exp-config ss_baselines/av_nav/config/audionav/replica/train_telephone/audiogoal_depth.yaml \
    --model-dir "$MODEL_OUT" \
    NUM_PROCESSES 9 \
    NUM_UPDATES 1 \
    TASK_CONFIG.SIMULATOR.USE_RENDERED_OBSERVATIONS True
STATUS=$?

clean_scratch
echo "Smoke test finished with status $STATUS at $(date)"
exit "$STATUS"
