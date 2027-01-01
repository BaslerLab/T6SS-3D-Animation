# New Year 2027 Celebration — Two-Wave T6SS Fireworks

Standalone, cache-free **750-frame (`25.0 s @ 30 fps`)** celebratory spin-off of *Vibrio cholerae* T6SS: 10 full-cell-width dorsal assemblies polymerize ~5× faster inside a studio-lit cutaway cell, dim into a dark night sky, fire in two randomized volleys with color-matched sheath contraction flashes (`v2`), cascade outward and downward like real willow fireworks for an extra `+1.0 s`, and self-assemble into **`"HAPPY NEW YEAR"`**, **`"2027"`**, and **`"Best wishes from the Basler Lab!"`** while `ClpV₆` disassembles every contracted sheath before frame `750`.

![T6SS New Year 2027 Fireworks](./preview_2027_400p.gif)

## Included Files

| File | Purpose |
|---|---|
| `T6SS_NewYear_2027.blend` | Ready-to-render, self-contained `6.4 MB` packed scene (zero simulation caches) |
| `preview_2027_400p.gif` | `15`-frame (`712x400`, `6.43 s` loop, `0.75 MB`) chronological preview GIF |
| `build_newyear_2027.py` | Procedural builder (reads base cell geometry & PDB templates read-only) |
| `cycles_newyear_lookdev.py` | Dark Cycles OptiX override (`--sheath-flash v2` firework-color-matched fuse flash) |
| `render_newyear.py` | Parallel dual-GPU renderer (EEVEE Vulkan or Cycles OptiX + auto MP4/audio mux) |
| `generate_newyear_audio.py` | Pure-NumPy 48 kHz realistic, music-free SFX synthesizer (`v1` ratchet, `v2` hydraulic, `v3` coil-winding) |
| `mux_audio_to_mp4.py` | Blender 5.3 VSE H.264 + AAC 48 kHz stereo muxer (Standard sRGB passthrough) |
| `make_newyear_gifs.py` | Pure-Python + NumPy GIF89a encoder with roundtrip LZW verifier (`400p–1200p`) |

## Timeline (`1..750 @ 30 fps`)

| Frame Range | Time | Action |
|---|---|---|
| `1..90` | `0.0–3.0 s` | Studio-lit cutaway cell; 10 dorsal full-cell-width T6SS sheaths assemble (~5× speed) |
| `90..165` | `3.0–5.5 s` | Camera zooms out (`Y=-3950 → -6800`); studio lights & background dim to dark sky |
| `162..199` | `5.4–6.6 s` | **Wave 1** (6 staggered outer/mid sites) fire with `v2` color-matched sheath flashes |
| `198..289` | `6.6–9.6 s` | Wave 1 detonations + `+1.0 s` (`52 f`) outward/downward firework cascade |
| `250..386` | `8.3–12.9 s` | Wave 1 sparkles rearrange smoothly into **`"HAPPY NEW YEAR"`** |
| `341..353` | `11.4–11.8 s` | **Wave 2** (4 central hero sites) fire `0.5 s` tighter after Wave 1 |
| `377..442` | `12.6–14.7 s` | Wave 2 starbursts + `+1.0 s` willow cascade |
| `429..519` | `14.3–17.3 s` | Wave 2 sparkles assemble **`"2027"`** |
| `525..580` | `17.5–19.3 s` | **`"Best wishes from the Basler Lab!"`** fades in (off-center right, italic serif) |
| `580..750` | `19.3–25.0 s` | Finale hold; all 10 contracted sheaths & `ClpV₆` fully disassembled by `f=745` |

## Commands

### Rebuild Scene (Optional — `.blend` is already included)

```bash
pixi run python animations/newyear_2027/build_newyear_2027.py --source-blend T6SS_Animation.blend
# (animations/short/T6SS_Animation_Short.blend also works if built)
```

### Render (Windows 11 Dual-GPU, Blender 5.3+)

```powershell
# Quick 1080p Cycles preview of firing, cascade & finale
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 --python "animations\newyear_2027\render_newyear.py" -- --engine cycles --preset fast --sheath-flash v2 --res 1080p --workers 4 --frames 164,226,252,346,385,630 --subdir preview_cycles --overwrite --skip-encode

# Full 4K Cycles dark v2 MP4 (128 samples, dual GPU)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 --python "animations\newyear_2027\render_newyear.py" -- --engine cycles --preset cinema --sheath-flash v2 --res 4k --workers 4 --subdir movie_4k_cycles_v2_dark --overwrite

# Fast 1080p EEVEE MP4
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 --python "animations\newyear_2027\render_newyear.py" -- --engine eevee --res 1080p --workers 4 --subdir movie_1080p_eevee --overwrite
```

`--sheath-flash` accepts `v1` (emerald pulse), `v2` (firework-color-matched fuse flash, default), `v3` (high-energy wave surge), or `off`.

### Generate Realistic Music-Free SFX Audio, Mux & Export GIFs

```bash
# Generate all 3 realistic SFX WAVs (no scipy required; pure NumPy + FFT)
pixi run generate-newyear-audio
# Note: render_newyear.py auto-picks data/T6SS_NewYear_2027_soundtrack.wav if present,
# otherwise falls back to data/soundtrack_candidates/soundtrack_v1_ratchet_pyro.wav.

# Mux chosen WAV into an existing silent MP4 (Standard sRGB passthrough + AAC 48 kHz stereo)
pixi run python animations/newyear_2027/mux_audio_to_mp4.py -- animations/newyear_2027/renders/movie_4k_cycles_v2_dark/T6SS_NewYear_2027.mp4 animations/newyear_2027/data/soundtrack_candidates/soundtrack_v1_ratchet_pyro.wav animations/newyear_2027/renders/movie_4k_cycles_v2_dark/T6SS_NewYear_2027_with_sound.mp4

# Export 15-frame chronological GIF at 400p, 600p, 900p & 1200p directly from 4K MP4
pixi run python animations/newyear_2027/make_newyear_gifs.py -- --mp4 animations/newyear_2027/renders/movie_4k_cycles_v2_dark/T6SS_NewYear_2027.mp4 --v1-15f-heights 400,600,900,1200
```

### sciCORE HPC (`4× RTX 4090`)

See [hpc/scicore_newyear_4090.sbatch](../../hpc/scicore_newyear_4090.sbatch) and [hpc/README.md](../../hpc/README.md).
