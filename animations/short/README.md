# Short Animation — Flagellum-Free *Vibrio cholerae* T6SS & Virtual Microscopy

Independent T6SS-focused variant (**`765..7700` = `6,936` frames @ `30 fps` = `3m 51.2s`**) with all polar flagellar motor objects, pole openings, and flagellum narration cards removed. Uses the **exact same shared `scripts/` and `data/`** via `--variant short` — zero duplicated pipeline code.

![Short T6SS Animation 27-Frame 480p Preview](./preview_t6ss_short_480p.gif)

## Timeline Overview (`765..7700`)

Starting at `f = 765` eliminates the legacy `5×` slow-motion ramp from Act 2 (`GN_Bio_Clock Speed_Mult = 0.20` on `450..765`), keeping Short **100% frame-for-frame aligned with Full from `f = 925..7700`**.

| Frame Range | Time | Section | Notes |
|---|---|---|---|
| `765..820` | `0:00–0:01.8` | Intact curved rod | Centered closed-pole cell with T6SS-only `HUD_00_Vibrio_Facts` (`770..860`) |
| `820..900` | `0:01.8–0:04.5` | Cell cutaway | `Cutaway_PoleToPole` slices open the cell into the cytoplasm |
| `830..925` | `0:02.2–0:05.3` | Smooth camera ease-in | Transitions seamlessly into protein diffusion view (`HUD_02A` at `905..1085`) |
| `910..2860` | `0:04.8–1:09.8` | **T6SS Structural Section** | **Identical to Full** (`pip_01_ribosome` `910..995`, `pip_02_tssbc_ext` `995..1080`) |
| `2861..3770` | `1:09.8–1:40.2` | Fluorescence Transition | Uniform `5.5 nm` PG, `Act8_Liner_Fade` `v1`, `EXACT` `Cytoplasmic_Lining` |
| `3726..7700` | `1:38.7–3:51.2` | **5-Channel Virtual Microscopy** | **Identical to Full** — WF, TIRF, Confocal+RL, OMX `2D/3D-SIM`, `2D TIRF-SIM` |

## Zero-Rebake Build

Creates `animations/short/T6SS_Animation_Short.blend` (`~5.4 GiB`, gitignored) read-only from the baked Full `T6SS_Animation.blend` without touching the packed `Ribosomes_70S` / pool Simulation Zone caches:

```bash
pixi run build-short
# or explicitly:
python animations/short/patch_short_no_flagellum.py --source-blend T6SS_Animation.blend --out-blend animations/short/T6SS_Animation_Short.blend
```

## Rendering

### Windows 11 Dual-GPU (Blender 5.3+)

Use `--variant short` on the shared [render_parallel.py](../../scripts/render_parallel.py) orchestrator (automatically defaults to `--start 765`, `C:\Temp\T6SS_Render_Short`, `T6SS_Vibrio_Short.mp4`, Short PiP windows `910..1080`, and omits `LD_Flagellum_Fill`):

```powershell
# Recommended fast cinematic 4K (dual-GPU Vulkan EEVEE pinning; use --eevee-workers 4 for stability)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 --python "scripts\render_parallel.py" -- --variant short --preset EEVEE_Cinema --res 4k --eevee-workers 4 --fluor-workers 16 --overwrite

# Maximum-quality ray-traced 4K (Cycles OptiX 765..3420 + seam + EEVEE + pure-NumPy microscopy)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 --python "scripts\render_parallel.py" -- --variant short --preset RTHigh --res 4k --eevee-workers 4 --cycles-workers 4 --fluor-workers 16 --overwrite

# 1080p EEVEE_Cinema preview / movie
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 --python "scripts\render_parallel.py" -- --variant short --preset EEVEE_Cinema --res 1080p --eevee-workers 4 --fluor-workers 16 --overwrite
```

### sciCORE HPC (`16× RTX 4090`)

See [hpc/README.md](../../hpc/README.md) (`VARIANT=short START=765`).

### Regenerating the Preview GIF

To regenerate [`preview_t6ss_short_480p.gif`](./preview_t6ss_short_480p.gif) (`27` frames, `854×480`, `25.1 s`, `4.00 MiB`) from a rendered Short MP4 (adjust `--mp4` if using `--subdir` / overnight output under `animations/short/renders/<run>/`):

```bash
blender --background --factory-startup --python animations/short/make_short_preview_gif.py -- \
    --mp4 animations/short/T6SS_Vibrio_Short.mp4 \
    --out animations/short/preview_t6ss_short_480p.gif \
    --height 480
```
