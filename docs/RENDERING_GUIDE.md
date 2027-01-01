# Rendering Guide — T6SS-3D-Animation (`v5.0`)

This guide covers all **7 quality presets**, **Windows 11 dual-GPU Vulkan EEVEE pinning**, **Cycles OptiX/CUDA**, **surgical frame re-renders**, **WSL2 offline verification**, and **sciCORE HPC** rendering for the **Full**, **Short**, and **New Year 2027** animations.

For SLURM array job templates, QoS rules, and sciCORE benchmarks, see [`hpc/README.md`](../hpc/README.md).

> [!IMPORTANT]
> **Fresh-clone prerequisites:** Gitignored build artifacts (`data/pdb_templates.blend`, baked `T6SS_Animation.blend`, and `animations/short/T6SS_Animation_Short.blend`) must be built locally before rendering: run `pixi run download-pdb && pixi run build-templates && pixi run build-scene` (and `pixi run build-short` for `--variant short`).

---

## 1. Quality Presets (`scripts/render_parallel.py`)

Every preset runs at either `1080p` (`1920 × 1080`, default) or `4K` (`3840 × 2160`, `--res 4k` / `--4k`). All look-dev modifications are applied **in memory** by `scripts/cycles_lookdev_override.py` — the `.blend` file on disk is never modified.

| Preset | Engine | Samples | Adaptive | Bounces (`Max/D/G/Tr/Alpha`) | AO | PiP Samples | Look Tier | DOF | Notes |
|---|---|---:|---:|---|---:|---:|---|---:|---|
| `EEVEE` | EEVEE | `24` | — | `4/2/2/2/T24` | `8` | `24` | `standard` | No | Fast baseline; untouched legacy look. |
| `EEVEE_HQ` | EEVEE | `24` | — | `4/2/2/2/T24` | `8` | `24` | `high` | No | In-memory Catmull-Clark `SUBSURF` (`lvl 2` heroes & ribosome, `lvl 1` pools) + `lvl 2` 3D PiPs. |
| `EEVEE_Cinema` | EEVEE | `32` | — | `4/2/2/2/T24` | `4` | `24` | `cinema` (`fast`) | Yes | Fast Cinema profile (alias: `EEVEE_CinemaFast`): half-res RT, `2×6` shadows, hero L2 / pool L1 `SUBSURF`, optical DOF bokeh, EEVEE-matched PiPs. |
| `EEVEE_CinemaUltra` | EEVEE | `64` | — | `4/2/2/2/T24` | `12` | `24` | `cinema` | Yes | Maximum-quality EEVEE Cinema with full-res RT, higher AO/sample count, optical DOF bokeh. |
| `RTLow` | Cycles | `48` | `0.025` | `4/2/2/3/T24` | `8` | `32` | `standard` | No | Fast path-traced preview (bumped from `16`s to eliminate denoiser flicker). |
| `RTMed` | Cycles | `192` | `0.008` | `8/4/4/6/T32` | `12` | `64` | `med` | No | Balanced Cycles with `med` `SUBSURF`, Disk lights, Fresnel rim, Fog Glow. |
| `RTHigh` | Cycles | `256` | `0.005` | `8/4/4/6/T32` | `16` | `96` | `high` | Yes | Flagship Cycles: `high` `SUBSURF`, Random Walk SSS, micro-bump, Fresnel rim, metric `k = 0.013` optical bokeh DOF, isolated zero-DOF `Scene_HUD`. |

> **Why `Act8_Liner_Fade` `v1` is the default:** In `cycles_lookdev_override.py`, `--act8-variant v1` smoothly fades the cytoplasmic liner during the Act 8 model-to-fluorescence transition (`3381+`) without the dark bottom-half artifact or abrupt membrane-complex pop-in seen in earlier tests. Keep it at its default (`v1`).
>
> **Why Cycles motion blur stays off:** Geometry Nodes cutaway/pool culling shifts instance array indices across subframes, causing spiderweb streaks on ejected `Hcp` hexamers and cytoplasmic pools.

---

## 2. Full vs. Short Animation (`--variant`)

A single shared script suite drives both movies via `--variant {full,short}`:

- **`--variant full` (default):** `7,700` frames (`256.7 s @ 30 fps`), includes the `28`-part / `13`-stator polar flagellar motor, `47` T6SS sites, `T6SS_Animation.blend`, `T6SS_Vibrio_Animation.mp4`, staging dir `C:\Temp\T6SS_Render`.
- **`--variant short`:** Starts at frame **`765`** (default `--start 765`), removes flagella & patches the pole (`animations/short/patch_short_no_flagellum.py`), aligns DOF Option 2 & `HUD_00_Vibrio_Facts` (`770..860`), overrides PiP windows (`pip_01_ribosome` `910..995`, `pip_02_tssbc_ext` `995..1080`), outputs `T6SS_Vibrio_Short.mp4`, staging dir `C:\Temp\T6SS_Render_Short`.

For **New Year 2027**, use its standalone renderer `animations/newyear_2027/render_newyear.py` (see [`animations/newyear_2027/README.md`](../animations/newyear_2027/README.md)).

---

## 3. Windows 11 Dual-GPU Rendering

Always launch via Blender's embedded Python with `--factory-startup --python-exit-code 1` (corporate `AllSigned` PowerShell GPO blocks unsigned `.ps1` scripts):

### Dual-GPU Vulkan Pinning for EEVEE (Blender 5.3+)
Blender 5.3 supports explicit Vulkan GPU pinning via `system.gpu_backend = 'VULKAN'` and `system.gpu_preferred_device`. `render_parallel.py` probes available Vulkan device IDs automatically and interleaves workers across all GPUs (e.g. `['10de/2bb4/0', '10de/2bb4/1']`).

- **Recommended worker count (`--eevee-workers`):** Use **`4`** workers across 2 GPUs (`2` per GPU) for `EEVEE_Cinema` / `EEVEE_CinemaUltra`. Pushing to **`6` workers** on Windows can trigger `0xC0000005` (`3221225477`) access violations under heavy VRAM/driver contention.
- **Recommended Cycles/Fluor workers:** `--cycles-workers 4` (2 per GPU) and `--fluor-workers 16` (pure-NumPy CPU fan-out).
- **Important:** Do **not** use PowerShell `@extra` array splatting after Blender's `--` separator; PowerShell can split or mangle tokens (e.g. `- - s k i p - s y n c`). Pass flags directly as literal arguments.

### Full Animation Examples (Windows PowerShell)

```powershell
# 1080p EEVEE_Cinema (dual-GPU Vulkan pinning, 4 EEVEE workers)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 `
  --python "\\wsl.localhost\Ubuntu\<path-to-T6SS-3D-Animation>\scripts\render_parallel.py" -- `
  --variant full --preset EEVEE_Cinema --eevee-workers 4 --fluor-workers 16 --overwrite

# 4K RTHigh Cycles (flagship path tracing + calibrated k=0.013 DOF bokeh + 96s PiPs)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 `
  --python "\\wsl.localhost\Ubuntu\<path-to-T6SS-3D-Animation>\scripts\render_parallel.py" -- `
  --variant full --preset RTHigh --res 4k --cycles-workers 4 --fluor-workers 16 --overwrite
```

### Short Animation Examples (Windows PowerShell)

```powershell
# 1080p EEVEE_Cinema (Short)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 `
  --python "\\wsl.localhost\Ubuntu\<path-to-T6SS-3D-Animation>\scripts\render_parallel.py" -- `
  --variant short --preset EEVEE_Cinema --eevee-workers 4 --fluor-workers 16 --overwrite

# 4K EEVEE_CinemaUltra (Short)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 `
  --python "\\wsl.localhost\Ubuntu\<path-to-T6SS-3D-Animation>\scripts\render_parallel.py" -- `
  --variant short --preset EEVEE_CinemaUltra --res 4k --eevee-workers 4 --fluor-workers 16 --overwrite
```

### Overnight Batch Runner (`14` Jobs: `7` Presets × `1080p / 4K`)

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --factory-startup --python-exit-code 1 `
  --python "\\wsl.localhost\Ubuntu\<path-to-T6SS-3D-Animation>\scripts\render_overnight_all.py" -- `
  --variant full --only 1080p_EEVEE_Cinema,1080p_RTHigh,4k_EEVEE_Cinema,4k_RTHigh `
  --eevee-workers 4 --cycles-workers 4 --fluor-workers 16
```

---

## 4. Surgical Frame Re-Renders & Fast Iteration

Use `--frames`, `--skip-sync`, `--skip-encode`, and `--subdir` to verify look-dev changes in seconds or patch only modified frames inside an existing sequence:

```powershell
# Render 4 key test frames without touching the main movie directory
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 `
  --python "\\wsl.localhost\Ubuntu\<path-to-T6SS-3D-Animation>\scripts\render_parallel.py" -- `
  --variant short --preset EEVEE_Cinema --res 4k --frames 1590,1591,2350,2351 `
  --subdir test_4k_cinema --eevee-workers 4 --skip-encode --overwrite

# Re-render only the Act 8 transition frames (3375-3420) and re-encode the MP4
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 `
  --python "\\wsl.localhost\Ubuntu\<path-to-T6SS-3D-Animation>\scripts\render_parallel.py" -- `
  --variant short --preset EEVEE_Cinema --frames 3375-3420 --eevee-workers 4 --skip-sync --overwrite
```

Add `--overwrite-pips` if you changed PiP geometry/look-dev and want Stage 2b to regenerate the cached `data/legend_pips_*/` turntables.

---

## 5. WSL2 Headless Rules (Verification Only)

WSL2 `pixi` (`bpy 5.3.0`) runs on CPU / Software OpenGL (`llvmpipe`):

- **DO use WSL2 for:** Building `.blend` files (`build-scene`, `build-short`, `build-newyear`), running `verify-scene`, pure-NumPy physics self-tests (`pixi run selftest-physics`), audio synthesis (`generate-newyear-audio`), GIF encoding (`make_newyear_gifs.py`), and single-frame sanity checks.
- **DO NOT use WSL2 for:** Full multi-frame production renders (hundreds of seconds per frame on Software GL).

```bash
pixi run verify-scene
pixi run selftest-physics
```

---

## 6. Remote Rendering on sciCORE HPC (SLURM)

For 4K `RTHigh` Cycles, distributing frames `1..3420` across **16× RTX 4090** GPUs via a SLURM array cuts wall time from **~12 h** (local 2× RTX PRO 6000) to **~1.5 h** with automatic resume-safety and `--mem=64G` per task. See [`hpc/README.md`](../hpc/README.md) for the exact `sbatch` templates, QoS constraints, and troubleshooting tips.
