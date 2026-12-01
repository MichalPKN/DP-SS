#!/bin/bash
#PBS -N ss1_baseline_test_short
#PBS -l select=1:ncpus=2:ngpus=1:mem=64gb:scratch_ssd=100gb:gpu_mem=16gb
#PBS -l walltime=10:00:00
#PBS -j oe

NAME=ss1_short

# 1. Define your persistent storage directory (CHANGE THIS TO YOUR PATH)
PROJECT_DIR="/storage/brno2/home/$USER/soundspaces/sound-spaces"
LOG_DIR="$PROJECT_DIR/logs"
mkdir -p "$LOG_DIR"
START_TIME="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/job-${START_TIME}-${PBS_JOBID:-manual}-${NAME}.log"

# Keep a persistent copy of the live job output; PBS also receives the same stream.
exec > >(tee -a "$LOG_FILE") 2>&1

# Safety check: ensure SCRATCHDIR exists
test -n "$SCRATCHDIR" || { echo >&2 "Variable SCRATCHDIR is not set!"; exit 1; }

echo "Job started on $(hostname) at $(date)"
echo "Live log: $LOG_FILE"
nvidia-smi

# 2. Activate your Conda / Miniconda environment (CHANGE THIS TO YOUR CONDA PATH)
module add mambaforge
mamba activate /storage/brno2/home/miapp/.conda/envs/ss

# 3. Copy data to fast local SSD scratch to avoid network I/O bottlenecks
echo "Copying dataset to local SSD scratch ($SCRATCHDIR)..."
mkdir -p "$SCRATCHDIR/data"
cp -r "$PROJECT_DIR/data/"* "$SCRATCHDIR/data/"

# Move into the repo directory
cd "$PROJECT_DIR"

# Temporarily point the repo's data symlink (or path) to SCRATCHDIR if needed,
# OR run directly from SCRATCHDIR by copying the code too:
cp -r "$PROJECT_DIR/ss_baselines" "$PROJECT_DIR/soundspaces" "$PROJECT_DIR/configs" "$SCRATCHDIR/"
cd "$SCRATCHDIR"

# Ensure Python can find both packages
export PYTHONPATH="$SCRATCHDIR:$PYTHONPATH"
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet

# Prevent CPU thread oversubscription across VectorEnv workers
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TF_ENABLE_ONEDNN_OPTS=0
# Force glibc to return freed memory to the OS immediately
export MALLOC_TRIM_THRESHOLD_=0
# Limit the number of memory arenas to prevent multiprocessing memory bloat
export MALLOC_ARENA_MAX=2

# 4. Run a bounded SoundSpaces 1.0 AudioGoal + Depth smoke test on one Replica scene.
# True uses the pre-rendered RIRs and scene observations from SoundSpaces 1.0.
MODEL_OUT="$PROJECT_DIR/data/models/replica_audiogoal_depth_$NAME"
mkdir -p "$MODEL_OUT"

echo "Starting one-scene SoundSpaces 1.0 smoke training..."
stdbuf -oL -eL python -u ss_baselines/av_nav/run.py \
    --run-type train \
    --exp-config ss_baselines/av_nav/config/audionav/replica/train_telephone/audiogoal_depth.yaml \
    --model-dir "$MODEL_OUT" \
    NUM_UPDATES 100 \
    NUM_PROCESSES 2 \
    TASK_CONFIG.DATASET.CONTENT_SCENES "['room_0']" \
    TASK_CONFIG.SIMULATOR.USE_RENDERED_OBSERVATIONS True

# 5. Clean up local scratch before exiting
clean_scratch
echo "Job finished at $(date)"
