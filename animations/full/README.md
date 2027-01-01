# Full Animation — Polar Flagellum + T6SS + 5-Channel Virtual Microscopy

The complete **`7,700`-frame (`4m 16.7s @ 30 fps`)** quantitative *Vibrio cholerae* animation combining the 28-part, 13-stator Na⁺-driven polar sheathed flagellar motor, dynamic Type VI Secretion System (T6SS) assembly/contraction/recycling, and pure-NumPy 5-channel live-cell fluorescence microscopy.

## Timeline Overview (`1..7700`)

| Frame Range | Time | Section | Highlights |
|---|---|---|---|
| `1..215` | `0:00–0:07` | Exterior *V. cholerae* | Intact curved rod with polar sheathed flagellum & `HUD_00_Vibrio_Facts` |
| `216..765` | `0:07–0:25` | Cutaway & Polar Flagellar Motor | `Cutaway_PoleToPole` opens cell; `5×` slow-motion (`0.2 Hz`) 13-stator motor close-up |
| `766..1085` | `0:25–0:36` | Cytoplasmic Diffusion | Crowded 70S ribosomes & T6SS pools; `pip_01_ribosome` (`820..945`) & `pip_02_tssbc_ext` (`945..1075`) |
| `1086..2030` | `0:36–1:07` | T6SS Nucleation & Assembly | `TagX` cleaves uniform `~5.5 nm` PG meshwork; `TssJ₁₅L₁₀M₁₀`, Baseplate, `VgrG₃–PAAR`, `TssA₁₂ + Hcp₆` |
| `2031..2860` | `1:07–1:35` | Contraction & `ClpV₆` Recycling | Hero `Site_05` firing wave, Hcp/VgrG ejection & uniform `ClpV₆` disassembly |
| `2861..3420` | `1:35–1:54` | Transition to Fluorescence | Dimming lights (`Act8_Liner_Fade` `v1`), Cycles → EEVEE cosine seam (`3391..3420`) |
| `3421..3770` | `1:54–2:05` | Closed Cell & Method Card | Calibrated EEVEE glowing cell & `HUD_05A` 5-channel microscopy panel |
| `3726..7700` | `2:04–4:16` | **5-Channel Virtual Microscopy** | Large-cell PSF (`3726..3890`), Tile 0 `3D model` (`3960+`), WF `20/100 ms`, TIRF `100/500 ms`, Confocal Raw & 5-slice 3D RL-TV, OMX `2D/3D-SIM`, `2D TIRF-SIM` |

## Build & Bake

From the repository root (note: baked `T6SS_Animation.blend` is `~5.4 GiB` and gitignored):

```bash
pixi run download-pdb
pixi run build-templates
pixi run build-scene        # writes T6SS_Animation_unbaked.blend (~9.6 MB) & bakes T6SS_Animation.blend (~5.4 GiB)
pixi run verify-scene
```

*(To refresh only the tracked lightweight unbaked `.blend` without baking caches: `T6SS_SKIP_BAKE=1 pixi run build-scene`.)*

## Rendering

### Windows 11 Dual-GPU (Blender 5.3+)

```powershell
# Recommended fast cinematic 4K (dual-GPU Vulkan EEVEE pinning, EEVEE-matched PiPs)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 --python "scripts\render_parallel.py" -- --variant full --preset EEVEE_Cinema --res 4k --eevee-workers 4 --fluor-workers 16 --overwrite

# Maximum-quality ray-traced 4K (Cycles OptiX 1..3420 + seam + EEVEE + pure-NumPy microscopy)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 --python "scripts\render_parallel.py" -- --variant full --preset RTHigh --res 4k --eevee-workers 4 --cycles-workers 4 --fluor-workers 16 --overwrite

# Full 1080p quick check
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 --python "scripts\render_parallel.py" -- --variant full --preset EEVEE_Cinema --res 1080p --eevee-workers 4 --fluor-workers 16 --overwrite
```

See [docs/RENDERING_GUIDE.md](../../docs/RENDERING_GUIDE.md) for all 7 presets (`EEVEE`, `EEVEE_HQ`, `EEVEE_Cinema`, `EEVEE_CinemaUltra`, `RTLow`, `RTMed`, `RTHigh`), worker stability notes, and surgical `--frames` re-renders.

### sciCORE HPC (`16× RTX 4090`)

See [hpc/README.md](../../hpc/README.md) (`VARIANT=full`).

## Narration & Subtitles

- Timing-checked `.srt` subtitles and `_VO.txt` scripts: [`subtitles/`](../../subtitles/) (High-School & BSc3 tracks).
