#!/bin/bash
#SBATCH --job-name=t6ss_4k_16g
#SBATCH --partition=rtx4090
#SBATCH --qos=rtx4090-6hours
#SBATCH --array=0-15
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=t6ss_arr_%A_%a.out
#SBATCH --error=t6ss_arr_%A_%a.err

# Parameterized 16x RTX 4090 SLURM array for Cycles structural frames (Full or Short).
# Note: --mem=64G prevents OOM kills seen at 36G during dense 4K Cycles Act 6 frames.
# Override any variable via: sbatch --export=ALL,VARIANT=short,START=765,RUN_NAME=short_4k_RTHigh ...

set -euo pipefail

REPO_DIR="${REPO_DIR:-${HOME}/T6SS-3D-Animation}"
STAGE_DIR="${STAGE_DIR:-${HOME}/T6SS_Stage}"
BLENDER_BIN="${BLENDER_BIN:-${HOME}/apps/blender-5.3.0-linux-x64/blender}"

VARIANT="${VARIANT:-full}"          # full | short
PRESET="${PRESET:-RTHigh}"          # RTHigh | RTMed | RTLow
RES="${RES:-4k}"                    # 1080p | 4k
RUN_NAME="${RUN_NAME:-movie_${RES}_${PRESET}}"
START="${START:-$([ "$VARIANT" = "short" ] && echo 765 || echo 1)}"
CYCLES_END="${CYCLES_END:-3420}"
N_TASKS="${SLURM_ARRAY_TASK_COUNT:-16}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

if [ "$RES" = "4k" ]; then
    RES_W=3840; RES_H=2160
else
    RES_W=1920; RES_H=1080
fi

case "$PRESET" in
    RTHigh) SAMPLES=256; ADAPT=0.005; LOOK=high; DOF=1; AO=16; BOUNCES="8,4,4,6,32" ;;
    RTMed)  SAMPLES=192; ADAPT=0.008; LOOK=med;  DOF=0; AO=12; BOUNCES="8,4,4,6,32" ;;
    RTLow)  SAMPLES=48;  ADAPT=0.025; LOOK=standard; DOF=0; AO=8; BOUNCES="4,2,2,3,24" ;;
    *) echo "ERROR: Unsupported Cycles preset '$PRESET'" >&2; exit 2 ;;
esac
IFS=',' read -r B_MAX B_DIFF B_GLOS B_TRAN B_ALPH <<< "$BOUNCES"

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

FRAMES_DIR="${STAGE_DIR}/runs/${RUN_NAME}/frames"
mkdir -p "$FRAMES_DIR"

# Compute strided interleaved frame list for this task; skip existing PNGs > 1 KB (safe resume)
FRAME_LIST=$(python3 - <<EOF
import os
start, end, tid, n = ${START}, ${CYCLES_END}, ${TASK_ID}, ${N_TASKS}
fdir = "${FRAMES_DIR}"
todo = []
for f in range(start + tid, end + 1, n):
    p = os.path.join(fdir, f"frame_{f:05d}.png")
    if not (os.path.isfile(p) and os.path.getsize(p) > 1024):
        todo.append(str(f))
print(",".join(todo))
EOF
)

if [ -z "$FRAME_LIST" ]; then
    echo "[task ${TASK_ID}] All assigned frames already rendered in ${FRAMES_DIR}."
    exit 0
fi

export T6SS_VARIANT="$VARIANT"
export T6SS_RENDER_ENGINE="cycles"
export T6SS_GPU_INDEX="0"
export T6SS_RES_W="$RES_W"
export T6SS_RES_H="$RES_H"
export T6SS_RENDER_SAMPLES="$SAMPLES"
export T6SS_ADAPTIVE_THRESHOLD="$ADAPT"
export T6SS_MAX_BOUNCES="$B_MAX"
export T6SS_DIFFUSE_BOUNCES="$B_DIFF"
export T6SS_GLOSSY_BOUNCES="$B_GLOS"
export T6SS_TRANSMISSION_BOUNCES="$B_TRAN"
export T6SS_TRANSPARENT_BOUNCES="$B_ALPH"
export T6SS_AO_SAMPLES="$AO"
export T6SS_LOOK_TIER="$LOOK"
export T6SS_ENABLE_DOF="$DOF"
export T6SS_ACT8_VARIANT="v1"
export T6SS_NO_OVERWRITE="1"

echo "[task ${TASK_ID}/${N_TASKS}] variant=${VARIANT} preset=${PRESET} res=${RES_W}x${RES_H} blend=${BLEND_FILE}"
echo "[task ${TASK_ID}/${N_TASKS}] frames=$(echo "$FRAME_LIST" | tr ',' '\n' | wc -l) -> ${FRAMES_DIR}"

"$BLENDER_BIN" -b --factory-startup \
    "$BLEND_FILE" \
    -o "${FRAMES_DIR}/frame_#####.png" \
    -F PNG \
    --python-exit-code 1 \
    --python "${REPO_DIR}/scripts/cycles_lookdev_override.py" \
    -f "$FRAME_LIST"
