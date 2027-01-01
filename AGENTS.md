# AGENTS.md — T6SS-3D-Animation (`v5.0`)

Instructions for AI coding agents working in **T6SS-3D-Animation** (`BaslerLab/T6SS-3D-Animation`).

---

## 1. Mission & Repository Boundary

**T6SS-3D-Animation** is a unified **Blender 5.3** + pure-NumPy 5-channel virtual microscopy monorepo driving **three animations** from shared structural scripts and cryo-EM/AlphaFold templates:
1. **Full** (`1..7700` @ `30 fps`, polar flagellum + 47 T6SS sites) — `--variant full`
2. **Short** (`765..7700` @ `30 fps`, flagellum-free, closed pole) — `--variant short`
3. **New Year 2027** (`1..750` @ `30 fps`, standalone cache-free `6.4 MB` fireworks `.blend` + SFX + GIF) — `animations/newyear_2027/`

- **Documentation Portals:** Keep Markdown docs (`README.md`, `docs/*.md`) as the primary GitHub-rendered reference alongside optional local/GitHub Pages HTML portals (`index.html`, `Development_History.html`, `T6SS_Technical_Report.html`).

---

## 2. Monorepo Layout (`v5.0`)

```text
T6SS-3D-Animation/
├── T6SS_Animation.blend                  # ~5.5 GB baked Full scene (GITIGNORED)
├── T6SS_Animation_unbaked.blend          # ~9.6 MB unbaked tracked source .blend (bpy 5.3.0)
├── pixi.toml                             # Python 3.13 + numpy + bpy==5.3.0 tasks
├── AGENTS.md                             # This file
├── README.md / index.html                # GitHub & Pages portals
├── Development_History.html              # Chronological milestone gallery (v0.1 -> v5.0)
├── T6SS_Technical_Report.html            # Full structural & microscopy specification
├── animations/
│   ├── full/README.md                    # Full animation timeline & commands
│   ├── short/
│   │   ├── README.md
│   │   └── patch_short_no_flagellum.py   # Zero-rebake patch (--source-blend / --out-blend)
│   └── newyear_2027/
│       ├── README.md
│       ├── T6SS_NewYear_2027.blend       # Tracked ~6.4 MB cache-free scene
│       ├── preview_2027_400p.gif         # Tracked 0.75 MB 15-frame GIF
│       ├── build_newyear_2027.py         # Procedural builder
│       ├── cycles_newyear_lookdev.py     # Dark Cycles sky + v2 sheath flash
│       ├── render_newyear.py             # Dual-GPU parallel renderer
│       ├── generate_newyear_audio.py     # Pure-NumPy 48 kHz realistic SFX synthesizer
│       ├── mux_audio_to_mp4.py           # Blender 5.3 VSE AAC muxer
│       └── make_newyear_gifs.py          # Pure-Python/NumPy GIF89a + LZW verifier
├── scripts/                              # Shared Full/Short pipeline (--variant full|short)
│   ├── build_vibrio_scene.py             # Main scene builder (47 sites, uniform PG, EXACT liner)
│   ├── gn_builders.py                    # Geometry Nodes & Simulation Zone physics
│   ├── patch_pg_and_cyto.py              # Uniform 5.5 nm PG & cytoplasmic patch helper
│   ├── flagellar_motor_builder.py        # 28-part / 13-stator polar motor builder
│   ├── inspect_and_build_pdb_meshes.py   # Heavy-atom 6-start cryo-EM & AlphaFold meshes
│   ├── hud_builders.py                   # Variant-aware HUDs & isolated Scene_HUD ViewLayer
│   ├── cycles_lookdev_override.py        # 7 presets, k=0.013 DOF, Act8_Liner_Fade v1
│   ├── render_legend_pips.py             # 8 rotating 3D PiPs (--variant full|short)
│   ├── composite_legend_pips.py          # Idempotent PiP compositor (--variant full|short)
│   ├── render_model3d_tile_worker.py     # Tile 0 Cycles 3D model worker (translucent distal IM)
│   ├── render_fluor_hud_assets.py        # Channel badges & Tile 0 LUT assets
│   ├── render_fluor_v4_worker.py         # Frames 3726..7700 3x2 microscopy & crossfade
│   ├── simulate_fluor_physics.py         # Pure-NumPy 5-ch PSF + Brownian walk simulator
│   ├── simulate_tirf.py                  # 1.49 NA TIRF & 2D TIRF-SIM
│   ├── simulate_confocal.py              # Spinning-disk confocal + 5-slice 3D RL-TV
│   ├── reconstruct_sim.py                # DeltaVision OMX Flex 2D/3D-SIM Wiener
│   ├── render_parallel.py                # Parallel GPU/CPU orchestrator (--variant, Vulkan pin)
│   ├── render_overnight_all.py           # 14-job overnight runner (7 presets x 1080p/4K)
│   ├── encode_pngs_to_mp4.py             # Audio-aware H.264 MP4 muxer
│   ├── verify_vibrio_offline.py          # Offline structural/conservation/schedule verifier
│   └── verify_mp4.py                     # Container/frame/audio verifier (--expect-audio)
├── data/                                 # PDB/AF fetchers, timelines, LUTs, bundled fonts (incl. LiberationSerif-Italic)
├── docs/                                 # TECHNICAL_REPORT.md, DEVELOPMENT_HISTORY.md, RENDERING_GUIDE.md, images/, history/
├── hpc/                                  # sciCORE SLURM templates (16x RTX 4090, finalize, New Year)
└── subtitles/                            # High-School & BSc3 calm-pace .srt + _VO.txt scripts
```

---

## 3. Execution Environments (WSL2, Windows 11, sciCORE HPC)

- **WSL2 (`bpy 5.3.0` / `pixi`):** Offline scene building, `verify-scene`, pure-NumPy self-tests (`pixi run selftest-physics`), SFX synthesis, GIF creation, single-frame checks. **Never** run full multi-frame renders on WSL2 Software GL.
- **Windows 11 Dual-GPU (Blender 5.3+):** Use `scripts/render_parallel.py` (never unsigned `.ps1`; corporate `AllSigned` GPO). Supported presets (7): `EEVEE`, `EEVEE_HQ`, `EEVEE_Cinema` (alias `EEVEE_CinemaFast`), `EEVEE_CinemaUltra`, `RTLow`, `RTMed`, `RTHigh`.
  - **Do not** use PowerShell `@extra` splatting after Blender's `--` separator.
  - **Vulkan EEVEE worker limit:** Keep `--eevee-workers 4` across 2 GPUs; `6` workers can crash (`0xC0000005` / `3221225477`).
- **sciCORE HPC (SLURM):** Use `hpc/scicore_rtx4090_array16.sbatch` + `hpc/scicore_rtx4090_finalize.sbatch` (`--mem=64G` to avoid `0:125` OOM at `36G`; `--qos=rtx4090-6hours`, not `30min`; `xargs -n 1 scontrol show node`).

---

## 4. Non-Negotiable Scientific, Optical & Blender 5.3 Invariants

1. **Metric Scale & Calibrated DOF (`1 BU = 1 nm`):** `scale_length = 1e-9`, `lens = 45.0 mm`, `DOF_BASE_K = 0.013` in `cycles_lookdev_override.py` ramping to `f/16.0` before the `3391..3420` seam.
2. **Whole-Cell Proteomic Conservation & Universal Photon Yield:** Lin et al. (2019) defaults (`25,318 TssB`, `3,164 ClpV`, `1,905 TssM`, `154 TssG`, `455 TssA`, `0.000%` error); `PHI_0 = 1.50 e⁻ / FP / 20 ms`.
3. **Cryo-EM Geometry & Sheath Symmetry:** Heavy-atom `auth_seq_id` Kabsch alignment (`5MXN`/`3J9G`, `~0.139 nm` RMSD, 6-start outer ridges). Never regress to Cα / `label_seq_id`.
4. **Uniform PG & Clean Envelope (`v5.0`):**
   - `Cytoplasmic_Lining` Boolean uses **`EXACT`** solver (fixes dark bottom-half cutaway caps).
   - `Keep_Assembled_Rim = 1.0` prevents abrupt `TssJLM` pop-in on `Site_10` / portal frames.
   - `Act8_Liner_Fade` default is **`v1`** (removes brief white envelope edges in Act 8).
   - Maintain uniform `~5.5 nm` PG continuity around poles and the `Site_08` portal.
5. **Known Blender 5.3 Pitfalls:**
   - `ShaderNodeMath('LOGARITHM')`: explicitly wire Base = `math.e` (defaults to `0.5`).
   - `Scene_HUD` ViewLayer crash (`BKE_view_layer_copy_data`): gate strictly on `enable_dof` and sync view layers/frame/depsgraph immediately after creation.
   - Cycles Motion Blur: keep disabled (GN cutaway/pool culling shifts instance indices).
   - Vulkan GPU pinning: use `system.gpu_backend = 'VULKAN'` and valid enum values from `gpu_preferred_device` (never `'PROBE'`).
   - `oim.pixels.foreach_set(...)`: cast arrays to `np.float32` (NumPy promotions to `float64` raise `TypeError`).
6. **New Year 2027 Biological Consistency:**
   - Assemblies perpendicular to cell surface, spanning full cell width; `ClpV₆` disassembles sheaths all at once (never by shortening contracted sheath); `v2` firework-color-matched sheath flash is the default; keep `BurstCore_InvFacing` and no background text before particles assemble.
7. **Unified `--variant {full,short}` Parity:** Any edit to HUDs, PiP ranges, DOF keyframes, or `render_parallel.py` must preserve both `--variant full` (`1..7700`) and `--variant short` (`765..7700`, `HUD_00_Vibrio_Facts`, `pip_01_ribosome` `910..995`, `pip_02_tssbc_ext` `995..1080`, no `LD_Flagellum_Fill`).

---

## 5. Verification & Git Hygiene

```bash
pixi run selftest-physics
pixi run verify-scene
```

- **Never commit** `T6SS_Animation.blend`, `animations/short/T6SS_Animation_Short.blend`, `*.blend1`, `*.mp4`, `*.wav`, `renders/`, `animations/*/renders/`, `data/legend_pips*/`, `*.out`, `*.err`, `.gif_tmp/`, `*.cif.gz`, or `__pycache__/`.
- **Keep tracked:** `T6SS_Animation_unbaked.blend` (`~9.6 MB`), `animations/newyear_2027/T6SS_NewYear_2027.blend` (`~6.4 MB`), and `animations/newyear_2027/preview_2027_400p.gif` (`~0.75 MB`).
- **Never rewrite pushed Git history** after publishing `v5.0`; make forward commits and annotated tags (`v5.1+`).
- **Never run `git push`** unless explicitly instructed by the user.
