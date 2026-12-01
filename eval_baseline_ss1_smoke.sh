#!/bin/bash
#PBS -N ss1_smoke
#PBS -l select=1:ncpus=2:ngpus=1:mem=32gb:scratch_ssd=20gb:gpu_mem=16gb
#PBS -l walltime=01:00:00
#PBS -j oe

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/storage/brno2/home/$USER/soundspaces/sound-spaces}"
MODEL_DIR="${MODEL_DIR:-$PROJECT_DIR/data/models/replica_audiogoal_depth_ss1}"
SCENE="${SCENE:-apartment_2}"
EPISODES="${EPISODES:-1}"

for configured_path in "$PROJECT_DIR" "$MODEL_DIR"; do
    case "$configured_path" in
        /*) ;;
        *)
            echo >&2 "Project and model paths must be absolute: $configured_path"
            exit 1
            ;;
    esac
done
if ! [[ "$SCENE" =~ ^[[:alnum:]_-]+$ ]]; then
    echo >&2 "SCENE must be a scene name, not a path: $SCENE"
    exit 1
fi
if ! [[ "$EPISODES" =~ ^[1-9][0-9]*$ ]]; then
    echo >&2 "EPISODES must be a positive integer; got: $EPISODES"
    exit 1
fi

CHECKPOINT="${CHECKPOINT:-}"
if [ -z "$CHECKPOINT" ] && [ -d "$MODEL_DIR/data" ]; then
    CHECKPOINT="$(find "$MODEL_DIR/data" -maxdepth 1 -type f -name 'ckpt.*.pth' -print | sort -V | tail -n 1)"
fi
if [ -z "$CHECKPOINT" ] || [ ! -f "$CHECKPOINT" ]; then
    echo >&2 "No checkpoint found. Set CHECKPOINT or check MODEL_DIR: $MODEL_DIR"
    exit 1
fi

SPLIT=val_telephone
DATASET_DIR="$PROJECT_DIR/data/datasets/audionav/replica/v1/$SPLIT"
for required_path in \
    "$DATASET_DIR/$SPLIT.json.gz" \
    "$PROJECT_DIR/data/scene_datasets/replica/replica.scene_dataset_config.json" \
    "$PROJECT_DIR/data/scene_datasets/replica/$SCENE" \
    "$PROJECT_DIR/data/scene_observations/replica/$SCENE.pkl" \
    "$PROJECT_DIR/data/metadata/replica/$SCENE" \
    "$PROJECT_DIR/data/binaural_rirs/replica/$SCENE" \
    "$PROJECT_DIR/data/sounds/1s_all"; do
    if [ ! -e "$required_path" ]; then
        echo >&2 "Required smoke-test data is missing: $required_path"
        exit 1
    fi
done
if ! gzip -dc "$DATASET_DIR/$SPLIT.json.gz" | grep -F "\"scene_id\": \"$SCENE/" >/dev/null; then
    echo >&2 "Scene $SCENE is not present in $SPLIT."
    exit 1
fi
test -n "${SCRATCHDIR:-}" || { echo >&2 "Variable SCRATCHDIR is not set!"; exit 1; }

LOG_DIR="$PROJECT_DIR/logs"
mkdir -p "$LOG_DIR"
RUN_ID="$(date +%Y%m%d_%H%M%S)-${PBS_JOBID:-manual}"
LOG_FILE="$LOG_DIR/smoke-${RUN_ID}.log"
RESULT_DIR="${RESULT_DIR:-$MODEL_DIR/evaluations/smoke-$RUN_ID}"
case "$RESULT_DIR" in
    /*) ;;
    *)
        echo >&2 "RESULT_DIR must be an absolute path: $RESULT_DIR"
        exit 1
        ;;
esac
mkdir -p "$RESULT_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "Smoke evaluation started on $(hostname) at $(date)"
echo "Checkpoint: $CHECKPOINT"
echo "Split: $SPLIT; scene: $SCENE; episodes: $EPISODES; processes: 1"
echo "Results: $RESULT_DIR"
nvidia-smi

module add mambaforge
set +u
mamba activate /storage/brno2/home/miapp/.conda/envs/ss
set -u

mkdir -p "$SCRATCHDIR/data/datasets/audionav/replica/v1" \
    "$SCRATCHDIR/data/scene_datasets/replica" \
    "$SCRATCHDIR/data/scene_observations/replica" \
    "$SCRATCHDIR/data/metadata/replica" \
    "$SCRATCHDIR/checkpoint"
cp -a "$DATASET_DIR" "$SCRATCHDIR/data/datasets/audionav/replica/v1/"
STAGED_DATASET_DIR="$SCRATCHDIR/data/datasets/audionav/replica/v1/$SPLIT"
STAGED_MANIFEST="$STAGED_DATASET_DIR/$SPLIT.json.gz"
STAGED_SCENE_FILE="$STAGED_DATASET_DIR/content/$SCENE.json.gz"
if [ ! -f "$STAGED_SCENE_FILE" ]; then
    python - "$STAGED_MANIFEST" "$STAGED_SCENE_FILE" "$SCENE" <<'PY'
import gzip
import json
import os
import sys

manifest_path, scene_path, scene = sys.argv[1:]
with gzip.open(manifest_path, "rt") as manifest_file:
    manifest = json.load(manifest_file)

episodes = manifest.get("episodes")
if not isinstance(episodes, list):
    raise SystemExit(f"Dataset manifest has no episode list: {manifest_path}")

scene_episodes = [
    episode
    for episode in episodes
    if episode.get("scene_id", "").split("/", 1)[0] == scene
]
if not scene_episodes:
    raise SystemExit(
        f"No episodes for scene {scene!r} in {manifest_path}, and "
        f"the scene shard is missing: {scene_path}"
    )

os.makedirs(os.path.dirname(scene_path), exist_ok=True)
with gzip.open(scene_path, "wt") as scene_file:
    json.dump({"episodes": scene_episodes}, scene_file)

manifest["episodes"] = []
with gzip.open(manifest_path, "wt") as manifest_file:
    json.dump(manifest, manifest_file)

print(
    f"Created missing {scene} scene shard from "
    f"{len(scene_episodes)} episodes in the validation manifest."
)
PY
fi
cp -a "$PROJECT_DIR/data/scene_datasets/replica/replica.scene_dataset_config.json" \
    "$PROJECT_DIR/data/scene_datasets/replica/$SCENE" \
    "$SCRATCHDIR/data/scene_datasets/replica/"
cp -a "$PROJECT_DIR/data/scene_observations/replica/$SCENE.pkl" \
    "$SCRATCHDIR/data/scene_observations/replica/"
cp -a "$PROJECT_DIR/data/metadata/replica/$SCENE" "$SCRATCHDIR/data/metadata/replica/"
cp -a "$PROJECT_DIR/data/binaural_rirs" "$SCRATCHDIR/data/"
cp -a "$PROJECT_DIR/data/sounds" "$SCRATCHDIR/data/"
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
echo "Running one small Replica validation evaluation at $(date)"
python -u ss_baselines/av_nav/run.py \
    --run-type eval \
    --exp-config ss_baselines/av_nav/config/audionav/replica/val_telephone/audiogoal_depth.yaml \
    --model-dir "$SCRATCHDIR/results" \
    EVAL_CKPT_PATH_DIR "$CHECKPOINT_IN_SCRATCH" \
    EVAL.SPLIT "$SPLIT" \
    TEST_EPISODE_COUNT "$EPISODES" \
    NUM_PROCESSES 1 \
    TASK_CONFIG.DATASET.CONTENT_SCENES "['$SCENE']" \
    TASK_CONFIG.SIMULATOR.USE_RENDERED_OBSERVATIONS True \
    VIDEO_OPTION "[]" \
    VISUALIZATION_OPTION "[]"

cp -a "$SCRATCHDIR/results/tb" "$RESULT_DIR/"
python "$PROJECT_DIR/scripts/summarize_av_nav_eval.py" \
    --output-dir "$RESULT_DIR" \
    "$SPLIT-$SCENE=$RESULT_DIR/tb/${SPLIT}_stats_0.json"

echo
echo "Smoke evaluation finished at $(date)"
echo "Per-episode JSON, TensorBoard logs, and summaries: $RESULT_DIR"
clean_scratch
