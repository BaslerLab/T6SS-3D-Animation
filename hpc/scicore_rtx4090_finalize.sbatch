#!/bin/bash
#SBATCH --job-name=t6ss_fin
#SBATCH --partition=rtx4090
#SBATCH --qos=rtx4090-6hours
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=t6ss_fin_%j.out
#SBATCH --error=t6ss_fin_%j.err

# Finalize job chained after scicore_rtx4090_array16.sbatch via --dependency=afterok:<ARRAY_ID>.
# Completes: cosine seam blend (3391..3420), EEVEE transition (3421..3770), engine-matched
# 3D legend PiP rendering & compositing, Tile 0 3D model, 16-CPU NumPy fluorescence (3726..7700),
# H.264 MP4 encode, and container verification.

set -euo pipefail

REPO_DIR="${REPO_DIR:-${HOME}/T6SS-3D-Animation}"
STAGE_DIR="${STAGE_DIR:-${HOME}/T6SS_Stage}"
BLENDER_BIN="${BLENDER_BIN:-${HOME}/apps/blender-5.3.0-linux-x64/blender}"

VARIANT="${VARIANT:-full}"          # full | short
PRESET="${PRESET:-RTHigh}"
RES="${RES:-4k}"
RUN_NAME="${RUN_NAME:-movie_${RES}_${PRESET}}"
START="${START:-$([ "$VARIANT" = "short" ] && echo 765 || echo 1)}"
END="${END:-7700}"
VIDEO_NAME="${VIDEO_NAME:-$([ "$VARIANT" = "short" ] && echo "T6SS_Vibrio_Short_${RES}_${PRESET}.mp4" || echo "T6SS_Vibrio_${RES}_${PRESET}.mp4")}"

if [ "$VARIANT" = "short" ]; then
    BLEND_FILE="${REPO_DIR}/animations/short/T6SS_Animation_Short.blend"
    if [ ! -f "$BLEND_FILE" ]; then
        echo "ERROR: Short blend not found at ${BLEND_FILE}. Build it first with: pixi run build-short" >&2
        exit 2
    fi
else
    BLEND_FILE="${REPO_DIR}/T6SS_Animation.blend"
    if [ ! -f "$BLEND_FILE" ]; then
        echo "ERROR: Baked blend not found at ${BLEND_FILE}. Run: pixi run build-scene" >&2
        exit 2
    fi
fi
if [ ! -f "${REPO_DIR}/data/pdb_templates.blend" ]; then
    echo "ERROR: ${REPO_DIR}/data/pdb_templates.blend not found (needed for 3D legend PiPs). Run: pixi run download-pdb && pixi run build-templates" >&2
    exit 2
fi

mkdir -p "$STAGE_DIR"
ln -sfn "$BLEND_FILE" "${STAGE_DIR}/T6SS_Animation.blend"

echo "[finalize] variant=${VARIANT} preset=${PRESET} res=${RES} frames=${START}..${END} run=${RUN_NAME} blend=${BLEND_FILE}"

"$BLENDER_BIN" -b --factory-startup --python-exit-code 1 \
    --python "${REPO_DIR}/scripts/render_parallel.py" -- \
    --variant "$VARIANT" \
    --preset "$PRESET" \
    --res "$RES" \
    --start "$START" \
    --end "$END" \
    --subdir "$RUN_NAME" \
    --video-name "$VIDEO_NAME" \
    --wsl-dir "$REPO_DIR" \
    --local-dir "$STAGE_DIR" \
    --blender-exe "$BLENDER_BIN" \
    --eevee-workers 4 \
    --cycles-workers 2 \
    --fluor-workers 16 \
    --gpus 0 \
    --skip-sync
