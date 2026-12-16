#!/bin/bash
#PBS -N ss1_av_wan
#PBS -l select=1:ncpus=12:ngpus=1:mem=196gb:scratch_ssd=100gb:gpu_mem=16gb
#PBS -l walltime=96:00:00
#PBS -j oe

# Choose TRAIN_MODEL=av_wan_stereo to train the stereo/IPD and audio-guided
# depth-attention variant; the original AV-WAN remains the default.
# Example: qsub -v TRAIN_MODEL=av_wan_stereo train_ss1.sh
# smoke version: qsub -v TRAIN_MODEL=av_wan_stereo,TRAIN_MODE=smoke -l select=1:ncpus=2:ngpus=1:mem=32gb:scratch_ssd=100gb:gpu_mem=16gb -l walltime=02:00:00 train_ss1.sh
# TRAIN_PROFILE=heard (default) uses train_telephone; unheard uses train_multiple.
# The profile is also included in NAME. TRAIN_SPLIT can override its default.
# Use test_multiple_unheard for evaluation, not as a training split.
# Example: qsub -v TRAIN_PROFILE=unheard train_ss1.sh
# Submit from this repository to pin the job to a commit:
# qsub -v TRAIN_COMMIT="$(git rev-parse HEAD)" train_ss1.sh
# Or select a branch without switching the current checkout:
# qsub -v TRAIN_BRANCH=av_wan train_ss1.sh
# Use TRAIN_BRANCH=origin/branch-name for an origin tracking branch.
# TRAIN_BRANCH and TRAIN_COMMIT use committed code; uncommitted changes are excluded.
# Without either, the job copies the live working tree (including uncommitted changes).
# Heard and unheard profiles are available for both Replica and Matterport3D.
# Select Matterport3D with: qsub -v TRAIN_DATASET=matterport train_ss1.sh
# Unheard splits are for evaluation; use eval_ss1_unheard.sh after training.
# or with commit:
# qsub -v TRAIN_COMMIT="$(git rev-parse HEAD)",TRAIN_DATASET=matterport train_ss1.sh
# Smoke run:
# qsub -v TRAIN_COMMIT="$(git rev-parse HEAD)",TRAIN_MODE=smoke -l select=1:ncpus=2:ngpus=1:mem=32gb:scratch_ssd=100gb:gpu_mem=16gb -l walltime=02:00:00 train_ss1.sh
# or just
# qsub -v TRAIN_MODE=smoke -l select=1:ncpus=2:ngpus=1:mem=32gb:scratch_ssd=100gb:gpu_mem=16gb -l walltime=02:00:00 train_ss1.sh
TRAIN_MODEL="${TRAIN_MODEL:-av_wan}"
MODEL_ARGS=()
case "$TRAIN_MODEL" in
    av_wan)
        ;;
    av_wan_stereo)
        MODEL_ARGS=(
            STEREO_ATTENTION True
            ENCODE_DEPTH True
            TASK_CONFIG.TASK.SPECTROGRAM_SENSOR.TYPE StereoSpectrogramSensor
        )
        ;;
    *)
        echo >&2 "Unknown TRAIN_MODEL '$TRAIN_MODEL'; expected 'av_wan' or 'av_wan_stereo'."
        exit 2
        ;;
esac
TRAIN_DATASET="${TRAIN_DATASET:-replica}"
case "$TRAIN_DATASET" in
    replica)
        DATASET_KEY=replica
        DATASET_CONFIG=ss_baselines/av_wan/config/audionav/replica/train_with_am.yaml
        HEARD_TRAIN_SPLIT=train_telephone
        UNHEARD_TRAIN_SPLIT=train_multiple
        SMOKE_SCENE=room_0
        ;;
    matterport|mp3d)
        TRAIN_DATASET=matterport
        DATASET_KEY=matterport
        DATASET_CONFIG=ss_baselines/av_wan/config/audionav/mp3d/train_with_am.yaml
        HEARD_TRAIN_SPLIT=train_telephone
        UNHEARD_TRAIN_SPLIT=train_multiple
        SMOKE_SCENE=
        ;;
    *)
        echo >&2 "Unknown TRAIN_DATASET '$TRAIN_DATASET'; expected 'replica' or 'matterport'."
        exit 2
        ;;
esac
TRAIN_PROFILE="${TRAIN_PROFILE:-heard}"
case "$TRAIN_PROFILE" in
    heard)
        DEFAULT_TRAIN_SPLIT="$HEARD_TRAIN_SPLIT"
        ;;
    unheard)
        DEFAULT_TRAIN_SPLIT="$UNHEARD_TRAIN_SPLIT"
        ;;
    *)
        echo >&2 "Unknown TRAIN_PROFILE '$TRAIN_PROFILE'; expected 'heard' or 'unheard'."
        exit 2
        ;;
esac
TRAIN_SPLIT="${TRAIN_SPLIT:-$DEFAULT_TRAIN_SPLIT}"
NAME="${NAME:-ss1_${TRAIN_MODEL}_${TRAIN_PROFILE}}"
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
        TRAIN_ARGS=(NUM_UPDATES "$NUM_UPDATES" NUM_PROCESSES 2)
        ;;
    *)
        echo >&2 "Unknown TRAIN_MODE '$TRAIN_MODE'; expected 'full', 'smoke', or 'test'."
        exit 2
        ;;
esac
if [ "$TRAIN_MODE" = smoke ] && [ -n "$SMOKE_SCENE" ]; then
    TRAIN_ARGS+=(TASK_CONFIG.DATASET.CONTENT_SCENES "['$SMOKE_SCENE']")
fi

# 1. Define your persistent storage directory (CHANGE THIS TO YOUR PATH)
PROJECT_DIR="/storage/brno2/home/$USER/soundspaces/sound-spaces"
TRAIN_BRANCH="${TRAIN_BRANCH:-}"
TRAIN_COMMIT="${TRAIN_COMMIT:-}"
if [ -n "$TRAIN_BRANCH" ] && [ -n "$TRAIN_COMMIT" ]; then
    echo >&2 "Set only one of TRAIN_BRANCH or TRAIN_COMMIT."
    exit 2
fi
if [ -n "$TRAIN_BRANCH" ]; then
    if ! git check-ref-format --branch "$TRAIN_BRANCH" >/dev/null; then
        echo >&2 "TRAIN_BRANCH '$TRAIN_BRANCH' is not a valid branch name."
        exit 2
    fi

    if [[ "$TRAIN_BRANCH" == origin/* ]]; then
        BRANCH_REFS=("refs/remotes/$TRAIN_BRANCH" "refs/heads/$TRAIN_BRANCH")
    else
        BRANCH_REFS=("refs/heads/$TRAIN_BRANCH" "refs/remotes/origin/$TRAIN_BRANCH")
    fi
    BRANCH_REF=
    for REF in "${BRANCH_REFS[@]}"; do
        if git -C "$PROJECT_DIR" rev-parse --verify --quiet "${REF}^{commit}" >/dev/null; then
            BRANCH_REF="$REF"
            break
        fi
    done
    if [ -z "$BRANCH_REF" ]; then
        echo >&2 "TRAIN_BRANCH '$TRAIN_BRANCH' was not found as a local branch or origin tracking branch in $PROJECT_DIR."
        echo >&2 "Fetch the branch first, or set TRAIN_COMMIT to a commit hash."
        exit 2
    fi
    TRAIN_COMMIT="$(git -C "$PROJECT_DIR" rev-parse --verify "${BRANCH_REF}^{commit}")" || {
        echo >&2 "Failed to resolve TRAIN_BRANCH '$TRAIN_BRANCH' to a commit."
        exit 2
    }
fi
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
echo "Training model: $TRAIN_MODEL"
echo "Training profile: $TRAIN_PROFILE"
echo "Training mode: $TRAIN_MODE"
echo "Training dataset: $TRAIN_DATASET"
if [ -n "$TRAIN_BRANCH" ]; then
    echo "Training code branch: $TRAIN_BRANCH"
    echo "Training code commit: $TRAIN_COMMIT"
elif [ -n "$TRAIN_COMMIT" ]; then
    echo "Training code commit: $TRAIN_COMMIT"
else
    echo "Training code source: live working tree at job start"
fi
echo "Training split: $TRAIN_SPLIT"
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

# 4. Run the SoundSpaces 1.0 AV-WAN baseline on the selected dataset.
# True uses the pre-rendered RIRs and scene observations from SoundSpaces 1.0.
MODEL_OUT="$PROJECT_DIR/data/models/${DATASET_KEY}_audiogoal_depth_$NAME"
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
        --exp-config "$DATASET_CONFIG" \
        --model-dir "$MODEL_OUT" \
        "${TRAIN_ARGS[@]}" \
        "${MODEL_ARGS[@]}" \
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
