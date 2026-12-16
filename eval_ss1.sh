#!/bin/bash
#PBS -N ss1_eval
#PBS -l select=1:ncpus=12:ngpus=1:mem=128gb:scratch_ssd=100gb:gpu_mem=16gb
#PBS -l walltime=23:00:00
#PBS -j oe

# Examples:
# qsub -v MODEL_FOLDER=ss1_av_wan_heard eval_ss1.sh
# qsub -v PROFILE=unheard eval_ss1.sh
# qsub -v PROFILE=heard,EVAL_DATASET=matterport,EVAL_MODE=smoke eval_ss1.sh
# qsub -v EVAL_DATASET=matterport eval_ss1.sh

set -euo pipefail

MODEL_NAME="${MODEL_NAME:-av_wan}"
PROJECT_DIR="${PROJECT_DIR:-/storage/brno2/home/$USER/soundspaces/sound-spaces}"
TRAIN_MODEL="${TRAIN_MODEL:-av_wan}"
PROFILE="${PROFILE:-heard}"
case "$PROFILE" in
    heard|unheard)
        ;;
    *)
        echo >&2 "Unknown PROFILE '$PROFILE'; expected 'heard' or 'unheard'."
        exit 2
        ;;
esac
case "$PROFILE" in
    heard)
        SPLITS=(train_telephone val_telephone test_telephone)
        ;;
    unheard)
        SPLITS=(train_multiple val_multiple_unheard test_multiple_unheard)
        ;;
    *)
        echo >&2 "Unable to select evaluation splits for PROFILE '$PROFILE'."
        exit 2
        ;;
esac
EVAL_DATASET="${EVAL_DATASET:-replica}"
EVAL_MODE="${EVAL_MODE:-full}"
case "$EVAL_MODE" in
    full)
        DEFAULT_EPISODES=
        DEFAULT_NUM_PROCESSES=4
        ;;
    smoke)
        DEFAULT_EPISODES=1
        DEFAULT_NUM_PROCESSES=1
        ;;
    *)
        echo >&2 "Unknown EVAL_MODE '$EVAL_MODE'; expected 'full' or 'smoke'."
        exit 2
        ;;
esac
case "$EVAL_DATASET" in
    replica)
        DATASET_DIR_NAME=replica
        MODEL_DATASET_KEY=replica
        ;;
    matterport|mp3d)
        EVAL_DATASET=matterport
        DATASET_DIR_NAME=mp3d
        MODEL_DATASET_KEY=matterport
        ;;
    *)
        echo >&2 "Unknown EVAL_DATASET '$EVAL_DATASET'; expected 'replica' or 'matterport'."
        exit 2
        ;;
esac
MODEL_FOLDER="${MODEL_FOLDER:-${NAME:-ss1_${TRAIN_MODEL}_${PROFILE}}}"
if [ -z "$MODEL_FOLDER" ] || [[ "$MODEL_FOLDER" == */* ]]; then
    echo >&2 "MODEL_FOLDER must be a folder name, not a path: $MODEL_FOLDER"
    exit 2
fi
MODEL_DIR="${MODEL_DIR:-$PROJECT_DIR/data/models/${MODEL_DATASET_KEY}_audiogoal_depth_$MODEL_FOLDER}"
EXP_CONFIG="ss_baselines/$MODEL_NAME/config/audionav/$DATASET_DIR_NAME/test_with_am.yaml"
NUM_PROCESSES="${NUM_PROCESSES:-$DEFAULT_NUM_PROCESSES}"
EPISODES="${EPISODES:-$DEFAULT_EPISODES}"
TRAIN_EVAL_EPISODES="${TRAIN_EVAL_EPISODES:-1000}"
CHECKPOINT="${CHECKPOINT:-}"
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

for configured_path in "$PROJECT_DIR" "$MODEL_DIR"; do
    case "$configured_path" in
        /*) ;;
        *)
            echo >&2 "Project and model must be absolute: $configured_path"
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
validate_positive_integer NUM_PROCESSES "$NUM_PROCESSES"
validate_positive_integer TRAIN_EVAL_EPISODES "$TRAIN_EVAL_EPISODES"
if [ -n "$EPISODES" ]; then
    validate_positive_integer EPISODES "$EPISODES"
fi

if [ -z "$CHECKPOINT" ] && [ -d "$MODEL_DIR/data" ]; then
    CHECKPOINT="$(find "$MODEL_DIR/data" -maxdepth 1 -type f -name 'ckpt.*.pth' -print | sort -V | tail -n 1)"
fi
if [ -z "$CHECKPOINT" ] || [ ! -f "$CHECKPOINT" ]; then
    echo >&2 "No checkpoint found. Set CHECKPOINT or check MODEL_DIR: $MODEL_DIR"
    exit 1
fi

DATASET_DIR="$PROJECT_DIR/data/datasets/audionav/$DATASET_DIR_NAME/v1"
for SPLIT in "${SPLITS[@]}"; do
    SPLIT_DIR="$DATASET_DIR/$SPLIT"
    if [ ! -e "$SPLIT_DIR/$SPLIT.json.gz" ]; then
        echo >&2 "Required $PROFILE evaluation data is missing: $SPLIT_DIR/$SPLIT.json.gz"
        exit 1
    fi
done
for required_path in \
    "$PROJECT_DIR/data/scene_datasets/$DATASET_DIR_NAME/$DATASET_DIR_NAME.scene_dataset_config.json" \
    "$PROJECT_DIR/data/scene_observations/$DATASET_DIR_NAME" \
    "$PROJECT_DIR/data/metadata/$DATASET_DIR_NAME" \
    "$PROJECT_DIR/data/binaural_rirs" \
    "$PROJECT_DIR/data/sounds/1s_all"; do
    if [ ! -e "$required_path" ]; then
        echo >&2 "Required $PROFILE evaluation data is missing: $required_path"
        exit 1
    fi
done

test -n "${SCRATCHDIR:-}" || { echo >&2 "Variable SCRATCHDIR is not set!"; exit 1; }

cleanup_scratch() {
    local exit_code=$?
    trap - EXIT
    if command -v clean_scratch >/dev/null 2>&1; then
        clean_scratch || echo >&2 "Warning: clean_scratch failed."
    fi
    exit "$exit_code"
}
trap cleanup_scratch EXIT

LOG_DIR="$PROJECT_DIR/logs"
mkdir -p "$LOG_DIR"
RUN_ID="$(date +%Y%m%d_%H%M%S)-${PBS_JOBID:-manual}"
LOG_FILE="$LOG_DIR/eval-${PROFILE}-${RUN_ID}.log"
if [ "$EVAL_MODE" = smoke ]; then
    DEFAULT_RESULT_DIR="$MODEL_DIR/evaluations/smoke-${PROFILE}-$RUN_ID"
else
    DEFAULT_RESULT_DIR="$MODEL_DIR/evaluations/${PROFILE}-$RUN_ID"
fi
RESULT_DIR="${RESULT_DIR:-$DEFAULT_RESULT_DIR}"
case "$RESULT_DIR" in
    /*) ;;
    *)
        echo >&2 "RESULT_DIR must be an absolute path: $RESULT_DIR"
        exit 1
        ;;
esac
mkdir -p "$RESULT_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "$MODEL_NAME ($TRAIN_MODEL) $EVAL_DATASET $PROFILE evaluation ($EVAL_MODE) started on $(hostname) at $(date)"
echo "Splits: ${SPLITS[*]}"
echo "Checkpoint: $CHECKPOINT"
echo "Model directory: $MODEL_DIR"
echo "Model folder: $MODEL_FOLDER"
echo "Results: $RESULT_DIR"
echo "Workers: $NUM_PROCESSES"
if [ -n "$EPISODES" ]; then
    echo "Episode limit: $EPISODES"
else
    echo "Train split episode limit: $TRAIN_EVAL_EPISODES"
    echo "Validation and test: all episodes"
fi
nvidia-smi

module add mambaforge
set +u
mamba activate /storage/brno2/home/miapp/.conda/envs/ss
set -u

mkdir -p "$SCRATCHDIR/data/datasets/audionav/$DATASET_DIR_NAME/v1" \
    "$SCRATCHDIR/data/scene_datasets" \
    "$SCRATCHDIR/data/scene_observations" \
    "$SCRATCHDIR/data/metadata" \
    "$SCRATCHDIR/data/sounds" \
    "$SCRATCHDIR/checkpoint"
for SPLIT in "${SPLITS[@]}"; do
    cp -a "$DATASET_DIR/$SPLIT" "$SCRATCHDIR/data/datasets/audionav/$DATASET_DIR_NAME/v1/"
done
cp -a "$PROJECT_DIR/data/scene_datasets/$DATASET_DIR_NAME" "$SCRATCHDIR/data/scene_datasets/"
cp -a "$PROJECT_DIR/data/scene_observations/$DATASET_DIR_NAME" "$SCRATCHDIR/data/scene_observations/"
cp -a "$PROJECT_DIR/data/metadata/$DATASET_DIR_NAME" "$SCRATCHDIR/data/metadata/"
cp -a "$PROJECT_DIR/data/binaural_rirs" "$SCRATCHDIR/data/"
cp -a "$PROJECT_DIR/data/sounds/1s_all" "$SCRATCHDIR/data/sounds/"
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
STATS_SPECS=()
for SPLIT in "${SPLITS[@]}"; do
    STAGED_MANIFEST="$SCRATCHDIR/data/datasets/audionav/$DATASET_DIR_NAME/v1/$SPLIT/$SPLIT.json.gz"
    STAGED_CONTENT_DIR="$SCRATCHDIR/data/datasets/audionav/$DATASET_DIR_NAME/v1/$SPLIT/content"
    SPLIT_EPISODES="$(python - "$STAGED_MANIFEST" "$STAGED_CONTENT_DIR" <<'PY'
import gzip
import json
import os
import re
import sys

manifest_path, content_dir = sys.argv[1:]
with gzip.open(manifest_path, "rt") as manifest_file:
    manifest = json.load(manifest_file)

episodes = manifest.get("episodes")
if not isinstance(episodes, list):
    raise SystemExit(f"Dataset manifest has no episode list: {manifest_path}")

missing_shards = {}
for episode in episodes:
    if not isinstance(episode, dict):
        raise SystemExit(f"Invalid episode entry in {manifest_path}")
    scene_id = episode.get("scene_id", "")
    scene = scene_id.split("/", 1)[0] if isinstance(scene_id, str) else ""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", scene):
        raise SystemExit(f"Episode has no valid scene_id in {manifest_path}")
    scene_path = os.path.join(content_dir, f"{scene}.json.gz")
    if not os.path.isfile(scene_path):
        missing_shards.setdefault(scene_path, []).append(episode)

for scene_path, scene_episodes in missing_shards.items():
    os.makedirs(os.path.dirname(scene_path), exist_ok=True)
    with gzip.open(scene_path, "wt") as scene_file:
        json.dump({"episodes": scene_episodes}, scene_file)

if missing_shards:
    manifest["episodes"] = []
    with gzip.open(manifest_path, "wt") as manifest_file:
        json.dump(manifest, manifest_file)
    print(
        f"Created {len(missing_shards)} missing scene shard(s) "
        "from the split manifest.",
        file=sys.stderr,
    )

shard_paths = [
    os.path.join(content_dir, name)
    for name in os.listdir(content_dir)
    if name.endswith(".json.gz")
] if os.path.isdir(content_dir) else []
if not shard_paths:
    raise SystemExit(f"No scene shards found in {content_dir}")

episode_count = 0
for shard_path in shard_paths:
    with gzip.open(shard_path, "rt") as shard_file:
        shard = json.load(shard_file)
    shard_episodes = shard.get("episodes")
    if not isinstance(shard_episodes, list):
        raise SystemExit(f"Scene shard has no episode list: {shard_path}")
    episode_count += len(shard_episodes)

if episode_count == 0:
    raise SystemExit(f"No episodes found in scene shards under {content_dir}")
print(episode_count)
PY
)"
    if [ -n "$EPISODES" ]; then
        if [ "$EPISODES" -gt "$SPLIT_EPISODES" ]; then
            echo >&2 "EPISODES ($EPISODES) exceeds the $SPLIT episode count ($SPLIT_EPISODES)."
            exit 1
        fi
        EPISODES_TO_EVAL="$EPISODES"
    elif [ "$SPLIT" = "${SPLITS[0]}" ] && [ "$TRAIN_EVAL_EPISODES" -lt "$SPLIT_EPISODES" ]; then
        EPISODES_TO_EVAL="$TRAIN_EVAL_EPISODES"
    else
        EPISODES_TO_EVAL="$SPLIT_EPISODES"
    fi
    echo "Dataset episodes in $SPLIT: $SPLIT_EPISODES; evaluating: $EPISODES_TO_EVAL"

    echo "Running $MODEL_NAME ($TRAIN_MODEL) $EVAL_DATASET $PROFILE evaluation on $SPLIT at $(date)"
    python -u "ss_baselines/$MODEL_NAME/run.py" \
        --run-type eval \
        --exp-config "$EXP_CONFIG" \
        --model-dir "$SCRATCHDIR/results/$SPLIT" \
        EVAL_CKPT_PATH_DIR "$CHECKPOINT_IN_SCRATCH" \
        EVAL.SPLIT "$SPLIT" \
        TEST_EPISODE_COUNT "$EPISODES_TO_EVAL" \
        NUM_PROCESSES "$NUM_PROCESSES" \
        "${MODEL_ARGS[@]}" \
        TASK_CONFIG.DATASET.CONTENT_SCENES "['*']" \
        TASK_CONFIG.SIMULATOR.USE_RENDERED_OBSERVATIONS True \
        VIDEO_OPTION "[]" \
        VISUALIZATION_OPTION "[]"

    STATS_FILE="$SCRATCHDIR/results/$SPLIT/tb/${SPLIT}_stats_0.json"
    if [ ! -f "$STATS_FILE" ]; then
        echo >&2 "Evaluation did not produce episode statistics: $STATS_FILE"
        exit 1
    fi
    EVALUATED_EPISODES="$(python - "$STATS_FILE" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stats_file:
    stats = json.load(stats_file)
if not isinstance(stats, dict):
    raise SystemExit(f"Expected an episode-statistics object in {sys.argv[1]}")
print(len(stats))
PY
)"
    if [ "$EVALUATED_EPISODES" -ne "$EPISODES_TO_EVAL" ]; then
        echo >&2 "Expected $EPISODES_TO_EVAL evaluated episodes in $SPLIT, got $EVALUATED_EPISODES."
        exit 1
    fi

    mkdir -p "$RESULT_DIR/$SPLIT"
    cp -a "$SCRATCHDIR/results/$SPLIT/tb" "$RESULT_DIR/$SPLIT/"
    STATS_SPECS+=("$SPLIT=$RESULT_DIR/$SPLIT/tb/${SPLIT}_stats_0.json")
done

python "$PROJECT_DIR/scripts/summarize_av_nav_eval.py" \
    --output-dir "$RESULT_DIR" \
    "${STATS_SPECS[@]}"

echo
echo "$PROFILE evaluation finished at $(date)"
echo "Per-episode JSON, TensorBoard logs, and summaries: $RESULT_DIR"
