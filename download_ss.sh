#!/bin/bash
#PBS -N download_soundspaces
#PBS -l select=1:ncpus=2:mem=8gb:scratch_local=150gb
#PBS -l walltime=14:00:00
#PBS -j oe

# Ensure clean exit and scratch cleanup on failure or completion
trap 'clean_scratch' TERM EXIT

TARGET_DIR="/storage/brno2/home/miapp/soundspaces/sound-spaces/data"
REPO_DIR="/storage/brno2/home/miapp/soundspaces/sound-spaces"

mkdir -p "$TARGET_DIR"
cd "$SCRATCHDIR" || exit 1

echo "Starting downloads and extraction in $SCRATCHDIR at $(date)"

# Download, extract, and immediately remove the archive to save scratch space
wget -q --show-progress http://dl.fbaipublicfiles.com/SoundSpaces/binaural_rirs.tar && \
    tar xf binaural_rirs.tar && rm binaural_rirs.tar

wget -q --show-progress http://dl.fbaipublicfiles.com/SoundSpaces/metadata.tar.xz && \
    tar xf metadata.tar.xz && rm metadata.tar.xz

wget -q --show-progress http://dl.fbaipublicfiles.com/SoundSpaces/sounds.tar.xz && \
    tar xf sounds.tar.xz && rm sounds.tar.xz

wget -q --show-progress http://dl.fbaipublicfiles.com/SoundSpaces/datasets.tar.xz && \
    tar xf datasets.tar.xz && rm datasets.tar.xz

wget -q --show-progress http://dl.fbaipublicfiles.com/SoundSpaces/pretrained_weights.tar.xz && \
    tar xf pretrained_weights.tar.xz && rm pretrained_weights.tar.xz

echo "Moving extracted data to $TARGET_DIR at $(date)"
rsync -a "$SCRATCHDIR/" "$TARGET_DIR/"

# ------------------------------------------------------------------
# OPTIONAL: Uncomment below ONLY if scene datasets (Replica/MP3D) 
# and your Conda environment are already set up (see note below).
# ------------------------------------------------------------------
# module add conda-modules-py37
# conda activate soundspaces_env  # <-- Change to your actual env name
# cd "$REPO_DIR" || exit 1
# python scripts/cache_observations.py

echo "Finished at $(date)"