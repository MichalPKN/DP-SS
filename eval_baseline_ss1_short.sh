#!/bin/bash
#PBS -N ss1_eval_short
#PBS -l select=1:ncpus=4:ngpus=1:mem=64gb:scratch_ssd=100gb:gpu_mem=16gb
#PBS -l walltime=02:00:00
#PBS -j oe

set -eo pipefail

PROJECT_DIR="/storage/brno2/home/$USER/soundspaces/sound-spaces"
MODEL_OUT="$PROJECT_DIR/data/models/replica_audiogoal_depth_ss1_short"
CHECKPOINT="$MODEL_OUT/data/ckpt.1.pth"
LOG_DIR="$PROJECT_DIR/logs"
mkdir -p "$LOG_DIR"
START_TIME="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/job-${START_TIME}-${PBS_JOBID:-manual}-ss1-eval-short.log"

exec > >(tee -a "$LOG_FILE") 2>&1

test -n "${SCRATCHDIR:-}" || { echo >&2 "Variable SCRATCHDIR is not set!"; exit 1; }
test -f "$CHECKPOINT" || { echo >&2 "Checkpoint not found: $CHECKPOINT"; exit 1; }
for required_path in \
    "$PROJECT_DIR/data/datasets/audionav/replica/v1/val/val.json.gz" \
    "$PROJECT_DIR/data/scene_datasets/replica"; do
    test -e "$required_path" || {
        echo >&2 "Required evaluation data is missing: $required_path"
        echo >&2 "Download the SoundSpaces datasets and Replica scene data before submitting this job."
        exit 1
    }
done

echo "Evaluation started on $(hostname) at $(date)"
nvidia-smi

module add mambaforge
mamba activate /storage/brno2/home/miapp/.conda/envs/ss

mkdir -p "$SCRATCHDIR/data"
cp -a -L "$PROJECT_DIR/data/." "$SCRATCHDIR/data/"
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

python -u ss_baselines/av_nav/run.py \
    --run-type eval \
    --exp-config ss_baselines/av_nav/config/audionav/replica/train_telephone/audiogoal_depth.yaml \
    --model-dir "$MODEL_OUT" \
    EVAL_CKPT_PATH_DIR "$CHECKPOINT" \
    TEST_EPISODE_COUNT 2 \
    NUM_PROCESSES 2 \
    TASK_CONFIG.DATASET.CONTENT_SCENES "['room_0']" \
    TASK_CONFIG.SIMULATOR.USE_RENDERED_OBSERVATIONS True \
    VIDEO_OPTION "[]" \
    VISUALIZATION_OPTION "[]"

cp -r "$MODEL_OUT/tb" "$MODEL_OUT/tb_eval_short" 2>/dev/null || true
clean_scratch
echo "Evaluation finished at $(date)"
