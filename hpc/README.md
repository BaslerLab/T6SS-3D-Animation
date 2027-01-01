# sciCORE HPC Rendering Guide (University of Basel)

Lessons, real benchmarks, and ready-to-submit SLURM array scripts from rendering `T6SS-3D-Animation` 4K `RTHigh` (`256` samples, Cycles OptiX + optical bokeh DOF) on **sciCORE** `rtx4090` nodes.

## Why `rtx4090` / `l40s` Instead of `a100` / `h200`?

- Blender Cycles **OptiX** relies heavily on dedicated **RT cores**. Consumer/workstation RTX GPUs (`RTX 4090`, `L40S`) outperform datacenter compute GPUs (`A100`, `H200`) per GPU-hour for ray-traced scenes.
- **Measured real-world comparison (`3,420` frames of 4K `RTHigh`):**
  - **Local workstation (2× RTX PRO 6000):** ~**12 hours** total wall-clock time.
  - **sciCORE (`16× RTX 4090` SLURM array):** **~1 h 25 m** per array (`1 h 17 m – 1 h 31 m` across completed tasks) + ~15 min finalize (`EEVEE` transitions + parallel PiPs + 16-CPU NumPy microscopy + MP4 encode).

## 1. Check Available GPU Partitions, QoS & Free GPUs

```bash
# List GPU partitions and your account's permitted QoS tiers
sinfo -o "%25P %10a %12l %6D %25G %8c %8m" | grep -iE "l40|gpu|4090"
sacctmgr show assoc user=$USER format=account,partition,qos,maxtres

# Check exact GPU model and free slots per node (note: xargs -n 1 avoids "too many arguments")
sinfo -N -h -p rtx4090,l40s,a100,a100-80g,h200 -o "%N" | sort -u | xargs -n 1 scontrol show node | grep -E "NodeName=|Partitions=|Gres=|AllocTRES="

# Verify which accounts/QoS are allowed on a partition
scontrol show partition rtx4090 | grep -E "PartitionName=|AllowAccounts=|AllowQos=|MaxTime="
```

> **QoS gotcha:** On `rtx4090`, use `--qos=rtx4090-6hours` (or `rtx4090-1day` / `rtx4090-1week`), **not** `--qos=30min`, which fails with `(Job's QOS not permitted to use this partition)`. Shared partitions like `emgpu` may restrict `AllowAccounts`.

## 2. One-Time Portable Blender 5.3 Setup & Staging

Use the official portable Linux x64 tarball (bundles Python 3.13, NumPy, OCIO, CUDA, and OptiX libraries — no Conda/Apptainer needed):

```bash
mkdir -p ~/apps && cd ~/apps
wget https://download.blender.org/release/Blender5.3/blender-5.3.0-linux-x64.tar.xz
tar -xf blender-5.3.0-linux-x64.tar.xz
~/apps/blender-5.3.0-linux-x64/blender --version
```

Stage your repository, baked `.blend`, and `data/pdb_templates.blend` (required by `scicore_rtx4090_finalize.sbatch` for PiP rendering) onto shared sciCORE storage (never rely on node-local `$TMPDIR` for multi-job arrays — shared `$STAGE_DIR` enables safe resume if a task hits timeout or OOM):

```bash
rsync -avP --exclude 'renders/' --exclude '*.mp4' --exclude '*.blend1' \
  ./T6SS-3D-Animation/ <user>@login.scicore.unibas.ch:~/T6SS-3D-Animation/
```

## 3. Single-GPU Smoke Test First

Always test 1 frame interactively before launching a 16-GPU array:

```bash
srun --partition=rtx4090 --qos=rtx4090-6hours --gres=gpu:rtx4090:1 --cpus-per-task=8 --mem=64G --time=00:20:00 --pty bash
nvidia-smi
# Render 1 test frame
T6SS_RENDER_ENGINE=cycles T6SS_LOOK_TIER=high T6SS_ENABLE_DOF=1 T6SS_RENDER_SAMPLES=64 \
  ~/apps/blender-5.3.0-linux-x64/blender -b --factory-startup ~/T6SS-3D-Animation/T6SS_Animation.blend \
  -o /tmp/smoke_#####.png -F PNG --python ~/T6SS-3D-Animation/scripts/cycles_lookdev_override.py -f 1590
```

## 4. Submit `16× RTX 4090` Array + Dependent Finalize Job

```bash
cd "$HOME/T6SS-3D-Animation"

# Full animation (frames 1..7700, 4K RTHigh)
ARRAY_ID=$(sbatch --parsable hpc/scicore_rtx4090_array16.sbatch)
FIN_ID=$(sbatch --parsable --dependency=afterok:${ARRAY_ID} hpc/scicore_rtx4090_finalize.sbatch)
echo "Submitted array=${ARRAY_ID} finalize=${FIN_ID}"

# Short flagellum-free animation (frames 765..7700, 4K RTHigh)
ARRAY_ID=$(sbatch --parsable --export=ALL,VARIANT=short,START=765,RUN_NAME=short_4k_RTHigh hpc/scicore_rtx4090_array16.sbatch)
FIN_ID=$(sbatch --parsable --dependency=afterok:${ARRAY_ID} --export=ALL,VARIANT=short,START=765,RUN_NAME=short_4k_RTHigh hpc/scicore_rtx4090_finalize.sbatch)
echo "Submitted short array=${ARRAY_ID} finalize=${FIN_ID}"

# New Year 2027 fireworks (750 frames, 4K Cycles cinema, sheath-flash v2)
sbatch hpc/scicore_newyear_4090.sbatch
```

## 5. Monitor, Handle OOM & Resume Safely

```bash
squeue -u $USER
ls "$HOME/T6SS_Stage/runs/movie_4k_RTHigh/frames/" | wc -l
sacct -u $USER -S 2026-12-09 --format=JobID%18,JobName%14,State%14,ExitCode,Elapsed | grep -vE '\.(batch|extern)'
tail -n 30 t6ss_fin_*.out
```

- **Memory lesson (`--mem=64G`):** In our initial 16-GPU run (`36160687`), tasks `8` and `9` hit `OUT_OF_MEMORY (0:125)` at ~50 min with `--mem=36G` during dense 4K Cycles frames. All templates here request **`--mem=64G`**.
- **Safe resume:** Re-submitting the array (or running `sbatch --array=8,9 hpc/scicore_rtx4090_array16.sbatch`) automatically skips every existing PNG larger than `1 KB` and renders only the missing frames.
- **Finalize stage looks "quiet" while PiPs render:** Stage `2b/4` (`render_legend_pips.py`) runs 8 turntables in parallel (~8 min at 4K `96s` Cycles) before printing `MERGED_MANIFEST_OK` and advancing to `composite_legend_pips.py` and 16-CPU NumPy microscopy.
