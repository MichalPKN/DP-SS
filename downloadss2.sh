#!/bin/bash
#PBS -N download_rirs
#PBS -l select=1:ncpus=4:mem=32gb:scratch_local=50gb
#PBS -l walltime=16:00:00
#PBS -o /storage/brno2/home/miapp/soundspaces/sound-spaces/rirs_pbs.out
#PBS -e /storage/brno2/home/miapp/soundspaces/sound-spaces/rirs_pbs.err

TARGET_DIR=$(realpath /storage/brno12-cerit/home/miapp/soundspaces_data/binaural_rirs)
LOG_FILE="/storage/brno2/home/miapp/soundspaces/sound-spaces/download_rirs.log"

exec > "$LOG_FILE" 2>&1

echo "===================================================="
echo "Job $PBS_JOBID started on $(hostname) at $(date)"
echo "Target: $TARGET_DIR (brno12-cerit - Unlimited Inodes)"
echo "===================================================="

cd "$TARGET_DIR" || exit 1

# Extracting directly with no-same-owner avoids millions of chown/chmod calls on NFS
wget --progress=dot:giga -O - "http://dl.fbaipublicfiles.com/SoundSpaces/binaural_rirs.tar" | \
    tar xf - -C "$TARGET_DIR" --strip-components=1 --no-same-owner --no-same-permissions \
    --checkpoint=10000 --checkpoint-action=echo="[%d] Extracted %u blocks into brno12-cerit"

echo "===================================================="
echo "Extraction completed at $(date)"
ls -lh "$TARGET_DIR"
echo "===================================================="