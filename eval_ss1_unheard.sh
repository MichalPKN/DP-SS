#!/bin/bash
#PBS -N ss1_eval_unheard
#PBS -l select=1:ncpus=12:ngpus=1:mem=128gb:scratch_ssd=100gb:gpu_mem=16gb
#PBS -l walltime=96:00:00
#PBS -j oe

set -euo pipefail

MODEL_NAME="${MODEL_NAME:-av_wan}"
PROJECT_DIR="${PROJECT_DIR:-/storage/brno2/home/$USER/soundspaces/sound-spaces}"
MODEL_DIR="${MODEL_DIR:-$PROJECT_DIR/data/models/replica_audiogoal_depth_ss1_av_wan_unheard}"
SPLIT=test_multiple_unheard
NUM_PROCESSES="${NUM_PROCESSES:-4}"
EPISODES="${EPISODES:-}"
CHECKPOINT="${CHECKPOINT:-}"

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

DATASET_DIR="$PROJECT_DIR/data/datasets/audionav/replica/v1"
SPLIT_DIR="$DATASET_DIR/$SPLIT"
for required_path in \
    "$SPLIT_DIR/$SPLIT.json.gz" \
    "$PROJECT_DIR/data/scene_datasets/replica/replica.scene_dataset_config.json" \
    "$PROJECT_DIR/data/scene_observations/replica" \
    "$PROJECT_DIR/data/metadata/replica" \
    "$PROJECT_DIR/data/binaural_rirs" \
    "$PROJECT_DIR/data/sounds/1s_all"; do
    if [ ! -e "$required_path" ]; then
        echo >&2 "Required unheard-evaluation data is missing: $required_path"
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
LOG_FILE="$LOG_DIR/eval-unheard-${RUN_ID}.log"
RESULT_DIR="${RESULT_DIR:-$MODEL_DIR/evaluations/unheard-$RUN_ID}"
case "$RESULT_DIR" in
    /*) ;;
    *)
        echo >&2 "RESULT_DIR must be an absolute path: $RESULT_DIR"
        exit 1
        ;;
esac
mkdir -p "$RESULT_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "$MODEL_NAME unheard evaluation started on $(hostname) at $(date)"
echo "Split: $SPLIT"
echo "Checkpoint: $CHECKPOINT"
echo "Model directory: $MODEL_DIR"
echo "Results: $RESULT_DIR"
echo "Workers: $NUM_PROCESSES"
if [ -n "$EPISODES" ]; then
    echo "Episode limit: $EPISODES"
else
    echo "Episode limit: all episodes in the split"
fi
nvidia-smi

module add mambaforge
set +u
mamba activate /storage/brno2/home/miapp/.conda/envs/ss
set -u

mkdir -p "$SCRATCHDIR/data/datasets/audionav/replica/v1" \
    "$SCRATCHDIR/data/scene_datasets" \
    "$SCRATCHDIR/data/scene_observations" \
    "$SCRATCHDIR/data/metadata" \
    "$SCRATCHDIR/data/sounds" \
    "$SCRATCHDIR/checkpoint"
cp -a "$SPLIT_DIR" "$SCRATCHDIR/data/datasets/audionav/replica/v1/"
cp -a "$PROJECT_DIR/data/scene_datasets/replica" "$SCRATCHDIR/data/scene_datasets/"
cp -a "$PROJECT_DIR/data/scene_observations/replica" "$SCRATCHDIR/data/scene_observations/"
cp -a "$PROJECT_DIR/data/metadata/replica" "$SCRATCHDIR/data/metadata/"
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

STAGED_MANIFEST="$SCRATCHDIR/data/datasets/audionav/replica/v1/$SPLIT/$SPLIT.json.gz"
STAGED_CONTENT_DIR="$SCRATCHDIR/data/datasets/audionav/replica/v1/$SPLIT/content"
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
else
    EPISODES_TO_EVAL="$SPLIT_EPISODES"
fi
echo "Dataset episodes: $SPLIT_EPISODES; evaluating: $EPISODES_TO_EVAL"

CHECKPOINT_IN_SCRATCH="$SCRATCHDIR/checkpoint/$(basename "$CHECKPOINT")"
echo "Running $MODEL_NAME unheard evaluation at $(date)"
python -u "ss_baselines/$MODEL_NAME/run.py" \
    --run-type eval \
    --exp-config "ss_baselines/$MODEL_NAME/config/audionav/replica/test_with_am.yaml" \
    --model-dir "$SCRATCHDIR/results/$SPLIT" \
    EVAL_CKPT_PATH_DIR "$CHECKPOINT_IN_SCRATCH" \
    EVAL.SPLIT "$SPLIT" \
    TEST_EPISODE_COUNT "$EPISODES_TO_EVAL" \
    NUM_PROCESSES "$NUM_PROCESSES" \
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
    echo >&2 "Expected $EPISODES_TO_EVAL evaluated episodes, got $EVALUATED_EPISODES."
    exit 1
fi

cp -a "$SCRATCHDIR/results/$SPLIT/tb" "$RESULT_DIR/"
python "$PROJECT_DIR/scripts/summarize_av_nav_eval.py" \
    --output-dir "$RESULT_DIR" \
    "$SPLIT=$RESULT_DIR/tb/${SPLIT}_stats_0.json"

echo
echo "Unheard evaluation finished at $(date)"
echo "Per-episode JSON, TensorBoard logs, and summaries: $RESULT_DIR"
