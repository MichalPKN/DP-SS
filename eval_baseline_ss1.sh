#!/bin/bash
#PBS -N ss1_eval
#PBS -l select=1:ncpus=12:ngpus=1:mem=64gb:scratch_ssd=100gb:gpu_mem=16gb
#PBS -l walltime=23:00:00
#PBS -j oe

set -euo pipefail

MODEL_NAME="${MODEL_NAME:-av_nav}"
PROJECT_DIR="${PROJECT_DIR:-/storage/brno2/home/$USER/soundspaces/sound-spaces}"
MODEL_DIR="${MODEL_DIR:-$PROJECT_DIR/data/models/replica_audiogoal_depth_ss1}"
TRAIN_EPISODES="${TRAIN_EPISODES:-1000}"
VAL_EPISODES="${VAL_EPISODES:-500}"
TEST_EPISODES="${TEST_EPISODES:-1000}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"

for configured_path in "$PROJECT_DIR" "$MODEL_DIR"; do
    case "$configured_path" in
        /*) ;;
        *)
            echo >&2 "Project and model paths must be absolute: $configured_path"
            exit 1
            ;;
    esac
done

validate_positive_integer() {
    local value_name="$1"
    local value="$2"
    if ! [[ "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo >&2 "$value_name must be a positive integer; got: $value"
        exit 1
    fi
}
validate_positive_integer TRAIN_EPISODES "$TRAIN_EPISODES"
validate_positive_integer VAL_EPISODES "$VAL_EPISODES"
validate_positive_integer TEST_EPISODES "$TEST_EPISODES"
validate_positive_integer NUM_PROCESSES "$NUM_PROCESSES"

CHECKPOINT="${CHECKPOINT:-}"
if [ -z "$CHECKPOINT" ]; then
    if [ -d "$MODEL_DIR/data" ]; then
        CHECKPOINT="$(find "$MODEL_DIR/data" -maxdepth 1 -type f -name 'ckpt.*.pth' -print | sort -V | tail -n 1)"
    fi
fi
if [ -z "$CHECKPOINT" ] || [ ! -f "$CHECKPOINT" ]; then
    echo >&2 "No checkpoint found. Set CHECKPOINT or check MODEL_DIR: $MODEL_DIR"
    exit 1
fi

DATASET_DIR="$PROJECT_DIR/data/datasets/audionav/replica/v1"
for required_path in \
    "$DATASET_DIR/train_telephone/train_telephone.json.gz" \
    "$PROJECT_DIR/data/scene_datasets/replica/replica.scene_dataset_config.json" \
    "$PROJECT_DIR/data/scene_observations/replica" \
    "$PROJECT_DIR/data/sounds/1s_all" \
    "$PROJECT_DIR/data/metadata/replica" \
    "$PROJECT_DIR/data/binaural_rirs"; do
    if [ ! -e "$required_path" ]; then
        echo >&2 "Required Replica evaluation data is missing: $required_path"
        exit 1
    fi
done

test -n "${SCRATCHDIR:-}" || { echo >&2 "Variable SCRATCHDIR is not set!"; exit 1; }

LOG_DIR="$PROJECT_DIR/logs"
mkdir -p "$LOG_DIR"
RUN_ID="$(date +%Y%m%d_%H%M%S)-${PBS_JOBID:-manual}"
LOG_FILE="$LOG_DIR/eval-${RUN_ID}.log"
RESULT_DIR="${RESULT_DIR:-$MODEL_DIR/evaluations/$RUN_ID}"
case "$RESULT_DIR" in
    /*) ;;
    *)
        echo >&2 "RESULT_DIR must be an absolute path: $RESULT_DIR"
        exit 1
        ;;
esac
mkdir -p "$RESULT_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "Evaluation started on $(hostname) at $(date)"
echo "Checkpoint: $CHECKPOINT"
echo "Results: $RESULT_DIR"
echo "Replica train_telephone has 106,818 episodes; evaluating $TRAIN_EPISODES episodes by default."
echo "Set TRAIN_EPISODES=106818 to evaluate the full training split."
echo "Replica val_telephone and test_telephone contain 500 and 1,000 episodes."
nvidia-smi

module add mambaforge
set +u
mamba activate /storage/brno2/home/miapp/.conda/envs/ss
set -u

mkdir -p "$SCRATCHDIR/data/datasets/audionav" \
    "$SCRATCHDIR/data/scene_datasets" \
    "$SCRATCHDIR/data/scene_observations" \
    "$SCRATCHDIR/data/metadata"
cp -a "$PROJECT_DIR/data/datasets/audionav/replica" "$SCRATCHDIR/data/datasets/audionav/"
cp -a "$PROJECT_DIR/data/scene_datasets/replica" "$SCRATCHDIR/data/scene_datasets/"
cp -a "$PROJECT_DIR/data/scene_observations/replica" "$SCRATCHDIR/data/scene_observations/"
cp -a "$PROJECT_DIR/data/metadata/replica" "$SCRATCHDIR/data/metadata/"
cp -a "$PROJECT_DIR/data/binaural_rirs" "$SCRATCHDIR/data/"
cp -a "$PROJECT_DIR/data/sounds" "$SCRATCHDIR/data/"
mkdir -p "$SCRATCHDIR/checkpoint"
cp "$CHECKPOINT" "$SCRATCHDIR/checkpoint/"
cp -r "$PROJECT_DIR/ss_baselines" "$PROJECT_DIR/soundspaces" "$PROJECT_DIR/configs" "$SCRATCHDIR/"
mkdir -p "$SCRATCHDIR/results"
cd "$SCRATCHDIR"

export PYTHONPATH="$SCRATCHDIR${PYTHONPATH:+:$PYTHONPATH}"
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

CHECKPOINT_IN_SCRATCH="$SCRATCHDIR/checkpoint/$(basename "$CHECKPOINT")"
SPLITS=(train_telephone)
EPISODE_COUNTS=("$TRAIN_EPISODES")
for split in val_telephone test_telephone; do
    if [ -f "$DATASET_DIR/$split/$split.json.gz" ]; then
        SPLITS+=("$split")
        if [ "$split" = "val_telephone" ]; then
            EPISODE_COUNTS+=("$VAL_EPISODES")
        else
            EPISODE_COUNTS+=("$TEST_EPISODES")
        fi
    else
        echo "Skipping $split: no Replica dataset file found."
    fi
done

python - "$SCRATCHDIR/data/datasets/audionav/replica/v1" "${SPLITS[@]}" <<'PY'
import gzip
import json
import os
import re
import sys

dataset_root, *splits = sys.argv[1:]
for split in splits:
    split_dir = os.path.join(dataset_root, split)
    manifest_path = os.path.join(split_dir, f"{split}.json.gz")
    scene_episodes = {}

    with gzip.open(manifest_path, "rt") as manifest_file:
        manifest = json.load(manifest_file)

    episodes = manifest.get("episodes")
    if not isinstance(episodes, list):
        raise SystemExit(f"Dataset manifest has no episode list: {manifest_path}")

    for episode in episodes:
        if not isinstance(episode, dict):
            raise SystemExit(f"Invalid episode entry in {manifest_path}")
        scene_id = episode.get("scene_id", "")
        scene = scene_id.split("/", 1)[0] if isinstance(scene_id, str) else ""
        if not re.fullmatch(r"[A-Za-z0-9_-]+", scene):
            raise SystemExit(f"Episode has no valid scene_id in {manifest_path}")
        scene_path = os.path.join(split_dir, "content", f"{scene}.json.gz")
        if not os.path.isfile(scene_path):
            scene_episodes.setdefault(scene_path, []).append(episode)

    if not scene_episodes:
        continue

    for scene_path, episodes_for_scene in scene_episodes.items():
        os.makedirs(os.path.dirname(scene_path), exist_ok=True)
        with gzip.open(scene_path, "wt") as scene_file:
            json.dump({"episodes": episodes_for_scene}, scene_file)

    manifest["episodes"] = []
    with gzip.open(manifest_path, "wt") as manifest_file:
        json.dump(manifest, manifest_file)

    print(
        f"Created {len(scene_episodes)} missing scene shard(s) "
        f"from the {split} dataset manifest."
    )
PY

index=0
while [ "$index" -lt "${#SPLITS[@]}" ]; do
    split="${SPLITS[$index]}"
    episode_count="${EPISODE_COUNTS[$index]}"
    echo
    echo "===== Evaluating $split ($episode_count episodes) at $(date) ====="
    python -u "ss_baselines/$MODEL_NAME/run.py" \
        --run-type eval \
        --exp-config "ss_baselines/$MODEL_NAME/config/audionav/replica/train_telephone/audiogoal_depth.yaml" \
        --model-dir "$SCRATCHDIR/results/$split" \
        EVAL_CKPT_PATH_DIR "$CHECKPOINT_IN_SCRATCH" \
        EVAL.SPLIT "$split" \
        TEST_EPISODE_COUNT "$episode_count" \
        NUM_PROCESSES "$NUM_PROCESSES" \
        TASK_CONFIG.DATASET.CONTENT_SCENES "['*']" \
        TASK_CONFIG.SIMULATOR.USE_RENDERED_OBSERVATIONS True \
        VIDEO_OPTION "[]" \
        VISUALIZATION_OPTION "[]"

    mkdir -p "$RESULT_DIR/$split"
    cp -a "$SCRATCHDIR/results/$split/tb" "$RESULT_DIR/$split/"
    index=$((index + 1))
done

SUMMARY_ARGS=()
for split in train_telephone val_telephone test_telephone; do
    if [ ! -f "$RESULT_DIR/$split/tb/${split}_stats_0.json" ]; then
        continue
    fi
    SUMMARY_ARGS+=("$split=$RESULT_DIR/$split/tb/${split}_stats_0.json")
done
python "$PROJECT_DIR/scripts/summarize_av_nav_eval.py" \
    --output-dir "$RESULT_DIR" \
    "${SUMMARY_ARGS[@]}"

echo
echo "Evaluation finished at $(date)"
echo "Per-episode JSON, TensorBoard logs, and summary reports: $RESULT_DIR"
clean_scratch
