#!/bin/bash
#SBATCH --job-name=t6ss_ny2027
#SBATCH --partition=rtx4090
#SBATCH --qos=rtx4090-6hours
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=t6ss_ny2027_%A_%a.out
#SBATCH --error=t6ss_ny2027_%A_%a.err

# 4x RTX 4090 SLURM array for T6SS_NewYear_2027 (750 frames, 4K Cycles cinema 128s, sheath-flash v2).
# Submit:
#   ARR=$(sbatch --parsable hpc/scicore_newyear_4090.sbatch)
# (Generate optional SFX WAVs first via: pixi run generate-newyear-audio)
# Then encode from the rendered frames/ directory (with optional SFX WAV):
#   $BLENDER_BIN -b --factory-startup --python scripts/encode_pngs_to_mp4.py -- \
#     "$STAGE_DIR/runs/movie_4k_cycles_v2_dark/frames" "$STAGE_DIR/T6SS_NewYear_2027.mp4" 1 750 30 \
#     "$REPO_DIR/animations/newyear_2027/data/soundtrack_candidates/soundtrack_v1_ratchet_pyro.wav"

set -euo pipefail

REPO_DIR="${REPO_DIR:-${HOME}/T6SS-3D-Animation}"
STAGE_DIR="${STAGE_DIR:-${HOME}/T6SS_NewYear_Stage}"
BLENDER_BIN="${BLENDER_BIN:-${HOME}/apps/blender-5.3.0-linux-x64/blender}"

PRESET="${PRESET:-cinema}"          # cinema (128s) | fast (64s)
SHEATH_FLASH="${SHEATH_FLASH:-v2}"  # off | v1 | v2 | v3
RES="${RES:-4k}"                    # 1080p | 4k
RUN_NAME="${RUN_NAME:-movie_${RES}_cycles_${SHEATH_FLASH}_dark}"
N_TASKS="${SLURM_ARRAY_TASK_COUNT:-4}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

if [ "$RES" = "4k" ]; then
    RES_W=3840; RES_H=2160
else
    RES_W=1920; RES_H=1080
fi

FRAMES_DIR="${STAGE_DIR}/runs/${RUN_NAME}/frames"
mkdir -p "$FRAMES_DIR"

FRAME_LIST=$(python3 - <<EOF
import os
tid, n = ${TASK_ID}, ${N_TASKS}
fdir = "${FRAMES_DIR}"
todo = [str(f) for f in range(1 + tid, 751, n) if not (os.path.isfile(os.path.join(fdir, f"frame_{f:05d}.png")) and os.path.getsize(os.path.join(fdir, f"frame_{f:05d}.png")) > 1024)]
print(",".join(todo))
EOF
)

if [ -z "$FRAME_LIST" ]; then
    echo "[task ${TASK_ID}] All assigned New Year 2027 frames already rendered."
    exit 0
fi

export CUDA_VISIBLE_DEVICES="0"
export NY_CYCLES_PRESET="$PRESET"
export NY_SHEATH_FLASH="$SHEATH_FLASH"
export NY_RES_W="$RES_W"
export NY_RES_H="$RES_H"
export NY_OVERWRITE="0"

"$BLENDER_BIN" -b --factory-startup \
    "${REPO_DIR}/animations/newyear_2027/T6SS_NewYear_2027.blend" \
    -o "${FRAMES_DIR}/frame_#####.png" \
    -F PNG \
    --python-exit-code 1 \
    --python "${REPO_DIR}/animations/newyear_2027/cycles_newyear_lookdev.py" \
    -f "$FRAME_LIST"
