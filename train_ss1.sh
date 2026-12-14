#!/bin/bash
#PBS -N ss1_av_wan_unheard
#PBS -l select=1:ncpus=12:ngpus=1:mem=196gb:scratch_ssd=100gb:gpu_mem=16gb
#PBS -l walltime=96:00:00
#PBS -j oe

# Submit from this repository to pin the job to a commit:
# qsub -v TRAIN_COMMIT="$(git rev-parse HEAD)" train_ss1.sh
# Without TRAIN_COMMIT, the job copies the live working tree when it starts.
# Smoke run:
# qsub -v TRAIN_COMMIT="$(git rev-parse HEAD)",TRAIN_MODE=smoke -l select=1:ncpus=2:ngpus=1:mem=32gb:scratch_ssd=100gb:gpu_mem=16gb -l walltime=02:00:00 train_ss1.sh
# or just
# qsub -v TRAIN_MODE=smoke -l select=1:ncpus=2:ngpus=1:mem=32gb:scratch_ssd=100gb:gpu_mem=16gb -l walltime=02:00:00 train_ss1.sh
NAME=ss1_av_wan_unheard
TRAIN_SPLIT=train_multiple
TRAIN_MODE="${TRAIN_MODE:-${1:-full}}"
case "$TRAIN_MODE" in
    full)
        NUM_UPDATES=10000
        TRAIN_ARGS=(NUM_UPDATES "$NUM_UPDATES")
        ;;
    smoke|test)
        TRAIN_MODE=smoke
        NAME="${NAME}_smoke_${PBS_JOBID:-$(date +%Y%m%d_%H%M%S)}"
        NUM_UPDATES=1
        TRAIN_ARGS=(NUM_UPDATES "$NUM_UPDATES" NUM_PROCESSES 2 TASK_CONFIG.DATASET.CONTENT_SCENES "['room_0']")
        ;;
    *)
        echo >&2 "Unknown TRAIN_MODE '$TRAIN_MODE'; expected 'full', 'smoke', or 'test'."
        exit 2
        ;;
esac

# 1. Define your persistent storage directory (CHANGE THIS TO YOUR PATH)
PROJECT_DIR="/storage/brno2/home/$USER/soundspaces/sound-spaces"
TRAIN_COMMIT="${TRAIN_COMMIT:-}"
if [ -n "$TRAIN_COMMIT" ]; then
    TRAIN_COMMIT="$(git -C "$PROJECT_DIR" rev-parse --verify "${TRAIN_COMMIT}^{commit}")" || {
        echo >&2 "TRAIN_COMMIT '$TRAIN_COMMIT' is not a valid commit in $PROJECT_DIR."
        exit 2
    }
fi
LOG_DIR="$PROJECT_DIR/logs"
mkdir -p "$LOG_DIR"
START_TIME="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/job-${START_TIME}-${PBS_JOBID:-manual}-${NAME}.log"

# Keep a persistent copy of the live job output; PBS also receives the same stream.
exec > >(tee -a "$LOG_FILE") 2>&1

# Safety check: ensure SCRATCHDIR exists
test -n "$SCRATCHDIR" || { echo >&2 "Variable SCRATCHDIR is not set!"; exit 1; }

echo "Job started on $(hostname) at $(date)"
echo "Training mode: $TRAIN_MODE"
if [ -n "$TRAIN_COMMIT" ]; then
    echo "Training code commit: $TRAIN_COMMIT"
else
    echo "Training code source: live working tree at job start"
fi
echo "Training split: $TRAIN_SPLIT (unheard evaluation split: test_multiple_unheard)"
echo "Live log: $LOG_FILE"
nvidia-smi

# 2. Activate your Conda / Miniconda environment (CHANGE THIS TO YOUR CONDA PATH)
module add mambaforge
mamba activate /storage/brno2/home/miapp/.conda/envs/ss

# 3. Copy data to fast local SSD scratch to avoid network I/O bottlenecks
echo "Copying dataset to local SSD scratch ($SCRATCHDIR)..."
mkdir -p "$SCRATCHDIR/data"
cp -r "$PROJECT_DIR/data/"* "$SCRATCHDIR/data/"

if [ -n "$TRAIN_COMMIT" ]; then
    # Extract committed code without changing the shared checkout.
    (
        set -o pipefail
        git -C "$PROJECT_DIR" archive "$TRAIN_COMMIT" ss_baselines soundspaces configs |
            tar -x -C "$SCRATCHDIR"
    ) || {
        echo >&2 "Failed to stage code from commit $TRAIN_COMMIT."
        exit 1
    }
else
    cp -r "$PROJECT_DIR/ss_baselines" "$PROJECT_DIR/soundspaces" "$PROJECT_DIR/configs" "$SCRATCHDIR/" || {
        echo >&2 "Failed to copy the live working tree into scratch."
        exit 1
    }
fi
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

# 4. Run the SoundSpaces 1.0 AV-WAN baseline on Replica.
# True uses the pre-rendered RIRs and scene observations from SoundSpaces 1.0.
MODEL_OUT="$PROJECT_DIR/data/models/replica_audiogoal_depth_$NAME"
mkdir -p "$MODEL_OUT"
MONITOR_LOG="$LOG_DIR/ram_monitor_${PBS_JOBID}.log"


echo "Starting SoundSpaces 1.0 training loop..."

RUN_COUNT=0
FAILURE_COUNT=0
MAX_FAILURES=5
CHECKPOINT_DIR="$MODEL_OUT/data"
# Checkpoint files are numbered sequentially; the update represented by
# ckpt.N is N * CHECKPOINT_INTERVAL.
CHECKPOINT_INTERVAL=50
HOURS_PER_CHUNK=6

while true; do
    echo "--- Starting training chunk $((RUN_COUNT+1)) ---"
    RESUME_ARGS=()
    LATEST_CKPT="$(find "$CHECKPOINT_DIR" -maxdepth 1 -type f -name 'ckpt.*.pth' -print | sort -V | tail -n 1)"
    if [ -n "$LATEST_CKPT" ]; then
        CKPT_INDEX="$(basename "$LATEST_CKPT" | cut -d. -f2)"
        RESUME_UPDATE=$((CKPT_INDEX * CHECKPOINT_INTERVAL + 1))
        echo "Latest checkpoint: $LATEST_CKPT"
        echo "Resuming at update $RESUME_UPDATE"
        if [ "$RESUME_UPDATE" -ge "$NUM_UPDATES" ]; then
            echo "Latest checkpoint is at or beyond the configured training limit ($NUM_UPDATES updates)." >&2
            exit 0
        fi
        RESUME_ARGS=(RESUME_CHECKPOINT "$LATEST_CKPT" RESUME_UPDATE "$RESUME_UPDATE")
    else
        echo "No checkpoint found; starting from update 0"
    fi

    # Stop at a chunk boundary. SIGTERM avoids Python's KeyboardInterrupt path,
    # which can leave VectorEnv workers closing the IPC pipe mid-rollout.
    timeout --signal=TERM --kill-after=120s "$((HOURS_PER_CHUNK * 3600))s" \
        stdbuf -oL -eL python -u ss_baselines/av_wan/run.py \
        --run-type train \
        --exp-config ss_baselines/av_wan/config/audionav/replica/train_with_am.yaml \
        --model-dir "$MODEL_OUT" \
        "${TRAIN_ARGS[@]}" \
        TASK_CONFIG.DATASET.SPLIT "$TRAIN_SPLIT" \
        TASK_CONFIG.SIMULATOR.USE_RENDERED_OBSERVATIONS True \
        "${RESUME_ARGS[@]}"
    EXIT_STATUS=$?

    echo "Training chunk $((RUN_COUNT+1)) exited with status $EXIT_STATUS. Clearing RAM..."

    # Increment the counter
    RUN_COUNT=$((RUN_COUNT+1))

    # check RAM usage
    RAM_USAGE=$(free -m | awk '/^Mem:/ {print $3}')
    echo "Current RAM usage: ${RAM_USAGE} MB"
    echo "Current RAM usage: ${RAM_USAGE} MB" | tee -a "$MONITOR_LOG"

    if [ "$EXIT_STATUS" -eq 0 ]; then
        echo "Training completed normally."
        break
    elif [ "$EXIT_STATUS" -eq 124 ]; then
        FAILURE_COUNT=0
        echo "Chunk time limit reached; resuming from the latest checkpoint."
    else
        FAILURE_COUNT=$((FAILURE_COUNT+1))
        if [ "$FAILURE_COUNT" -gt "$MAX_FAILURES" ]; then
            echo "Training failed $FAILURE_COUNT times; giving up." >&2
            exit "$EXIT_STATUS"
        fi
        echo "Training stopped unexpectedly (status $EXIT_STATUS)." >&2
        echo "Retrying from the latest complete checkpoint in 30 seconds."
        sleep 30
    fi
done

# 5. Clean up local scratch before exiting
clean_scratch
echo "Job finished at $(date)"
