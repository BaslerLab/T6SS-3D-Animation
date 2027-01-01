# T6SS-3D-Animation: Quantitative 3D Molecular Modeling & Virtual Live-Cell Microscopy of the Type 6 Secretion System

**Topics:** `t6ss` · `type-6-secretion-system` · `vibrio-cholerae` · `structural-biology` · `cryo-em` · `alphafold` · `blender` · `fluorescence-microscopy` · `structured-illumination-microscopy` · `confocal-microscopy` · `tirf` · `biophysics` · `3d-modeling` · `slurm` · `hpc`

A biophysically calibrated **Blender 5.3** (`1 BU = 1 nm`) and **pure-NumPy virtual live-cell microscopy** monorepo depicting the *Vibrio cholerae* Type VI Secretion System (T6SS) — along with its 28-part, 13-stator Na⁺-driven polar flagellar motor — across **three animations**, **seven look-dev presets**, **dual-GPU Windows Vulkan/OptiX rendering**, and **sciCORE HPC SLURM arrays**.

![T6SS-3D-Animation T6SS Short Animation & 5-Channel Virtual Microscopy Preview](./animations/short/preview_t6ss_short_480p.gif)

*27-frame (`854×480`, `25.1 s`) chronological preview of the T6SS Short animation: exterior Vibrio cholerae, live cutaway, TagX uniform `5.5 nm` PG cleavage, `TssJ₁₅L₁₀M₁₀`/baseplate/sheath assembly, `5,000×` contraction & `ClpV₆` recycling, followed by 5 virtual live-cell microscopy modalities (WF, TIRF, Confocal + 3D RL, OMX `3D-SIM`, `2D TIRF-SIM`).*

---

## At a Glance: Three Animations

| Animation | Guide | Frames (`30 fps`) | Duration | Highlights |
|---|---|---:|---:|---|
| **Full** (*Vibrio* T6SS + Polar Flagellum) | [`animations/full/README.md`](./animations/full/README.md) | `1..7700` | `4m 16.7s` | 28-part / 13-stator Na⁺ polar flagellar motor, 47 T6SS sites, `TssJ₁₅L₁₀M₁₀` + `TagX` uniform `5.5 nm` PG portal, 8 rotating 3D PiPs, Tile 0 `3D model`, 5-ch WF / TIRF / Confocal+RL / OMX `2D/3D-SIM` / `2D TIRF-SIM` |
| **Short** (T6SS-Only, Flagellum-Free) | [`animations/short/README.md`](./animations/short/README.md) | `765..7700` | `3m 51.2s` | Closed pole, zero-rebake patch from Full (`--variant short`), T6SS-only HUD, Option 2 DOF alignment, frame-for-frame aligned with Full from `f = 925..7700` |
| **New Year 2027** (Fireworks Celebration) | [`animations/newyear_2027/README.md`](./animations/newyear_2027/README.md) | `1..750` | `25.0s` | Cache-free `6.4 MB` `.blend`, 10 dorsal assemblies firing in 2 waves with `v2` color-matched sheath flashes, `+1.0 s` willow cascade, `"HAPPY NEW YEAR" / "2027" / "Best wishes from the Basler Lab!"`, realistic music-free 48 kHz SFX WAV synthesizer & LZW GIF89a encoder |

### Documentation (GitHub-Rendered Markdown)

| Document | Contents |
|---|---|
| **[`docs/TECHNICAL_REPORT.md`](./docs/TECHNICAL_REPORT.md)** | Full structural biology, all 23 acts/sub-acts (`Act 1–13B`, `1..7700`), PDB/AlphaFold tables, Lin et al. proteomics, exposure/LUT calibration table, microscopy math & verification benchmarks |
| **[`docs/DEVELOPMENT_HISTORY.md`](./docs/DEVELOPMENT_HISTORY.md)** | Complete chronicle across all 18 milestones (`v0.1 → v5.0`), architecture evolution matrix, before/after figures & bugs solved |
| **[`docs/RENDERING_GUIDE.md`](./docs/RENDERING_GUIDE.md)** | All 7 look-dev presets, Windows dual-GPU Vulkan EEVEE pinning, PowerShell quoting notes, surgical `--frames` re-renders & WSL2 rules |
| **[`hpc/README.md`](./hpc/README.md)** | sciCORE HPC (`16× RTX 4090`) SLURM array & finalize templates, QoS rules, `--mem=64G` OOM lessons & real benchmarks |
| **[`AGENTS.md`](./AGENTS.md)** | Non-negotiable biophysics, optical & Blender `5.3` invariants for automated/AI coding agents |

*(Standalone HTML versions — `T6SS_Technical_Report.html`, `Development_History.html`, and `index.html` — are also included for local viewing or GitHub Pages.)*

---

## 1. Structural & Biophysical Modeling (`1 BU = 1 nm`, Blender `5.3`)

Every macromolecular template is built directly from **experimental RCSB PDB cryo-EM / X-ray coordinates** and **AlphaFold DB predicted models** at exact nanometer scale (`scale_length = 1e-9`) via [`scripts/inspect_and_build_pdb_meshes.py`](./scripts/inspect_and_build_pdb_meshes.py):

- **Envelope & Uniform `5.5 nm` Peptidoglycan:** Curved *Vibrio cholerae* spherocylinder (`~840 × 2,333 nm`) with outer membrane, LPS carpet, continuous **`~5.5 nm` cryo-ET-spaced peptidoglycan sacculus** across body and poles, inner plasma membrane, and `EXACT` Boolean `Cytoplasmic_Lining` cutaway (no dark bottom-half cap glitch).
- **Dynamic Portal Cleavage & Trans-Envelope Assembly:** At Hero `Site_08`, IM-anchored **`TagX`-like PG hydrolase** (`AF-Q6F913`) carves a **`~34 nm` portal** (`min_r: 1.0 → 16.3 nm`) before the full **`~1.71 MDa` `TssJ₁₅L₁₀M₁₀` membrane complex** (`6IXH` + `AF-Q9KN45` `TssM` + `AF-Q9KN50` `TssL`) spans OM → PG → IM → cytoplasmic hooks.
- **Heavy-Atom 6-Start Contractile Sheath:** Built from non-H heavy atoms using exact `auth_seq_id` Kabsch alignment (`5MXN` extended `rise = 3.78 nm`, `+23.5°/ring` → `3J9G` contracted `rise = 2.18 nm`, `+29.4°/ring`, **`0.139 nm` RMSD**), preserving authentic 6-start outer ridges with zero chirality inversion (`det(R) = +1`).
- **Baseplate, Needle, Cap & Recycling:** `6GIY` `C₆` baseplate + `4MTK`/`4JIV` `VgrG–PAAR` spike + `Hcp₆` tube (fragmented into 4 diffusing chunks on ejection), `6HS5` `TssA₁₂` distal cap star complex, `6DJU`/`4UQX` `ClpV₆` AAA+ ATPase unfoldase (`~108–111` hexamers/sheath, non-degradative recycling), `4YBB` `70S` ribosomes (`1,800` crowders), and a **28-part / 13-stator `Na⁺` polar flagellar motor** (`Full` only).
- **8 Rotating 3D Molecular Legend PiPs (`f = 820..2860`):** Engine- and look-matched turntables (`SCHEMA_VERSION = 4`) with bundled `DejaVuSans` fonts and `10 nm` physical scale bars.

### Exact Whole-Cell Proteomics & Diffusion (Lin et al., *Nat. Commun.* 2019)

| Channel | UniProt / Locus | Whole-Cell Copies | Oligomer State | `D` (µm²/s @ 37 °C) | Bound / Complex | Silent Optical λ |
|---|---|---:|---|---:|---|---|
| **`TssB` / `TssBC`** (Sheath) | `Q9KN58` (`VCA0107`) | **`25,318`** | Heterodimer (71 kDa) | `3.80` (3D cyto) | `6 × N_rings` | `sfGFP` `488/515 nm` |
| **`ClpV`** (ATPase) | `Q9KN49` (`VCA0116`) | **`3,164`** (`527` hexamers) | Hexamer (570 kDa) | `1.20` (3D cyto) | `~48–111` hexamers | `mScarlet` `561/610 nm` |
| **`TssM`** (Membrane Complex) | `Q9KN45` (`VCA0120`) | **`1,905`** | 2D Inner Membrane | `0.050` (2D IM) | `10` / complex | `sfGFP` `488/515 nm` |
| **`TssG`** (Baseplate Wedge) | `Q9KN54` (`VCA0111`) | **`154`** | `TssEFGK` (473 kDa) | `1.50` (3D cyto) | `6` / baseplate | `sfGFP` `488/515 nm` |
| **`TssA`** (Distal Cap) | `Q9KN46` (`VCA0119`) | **`455`** (`38` dodecamers) | Dodecamer (370 kDa) | `1.15` (3D cyto) | `12` / growing tip | `sfGFP` `488/515 nm` |

### Multi-Act Narrative Overview (`Full: 1..7700` @ `30 fps`)

| Acts | Frames | Duration | Content |
|---|---:|---:|---|
| **Acts 1–2** | `1..735` | `24.5 s` | Intact *V. cholerae* exterior → cutaway → `5×` slow-motion polar flagellar motor (`0.20 Hz`, omitted in `Short`) |
| **Acts 3–4** | `735..1835` | `36.7 s` | Cytoplasmic diffusion + 3D PiPs → `Site_08` ultra-close `TagX` PG cleavage → `TssJ₁₅L₁₀M₁₀` → Baseplate → Sheath & `TssA₁₂` |
| **Acts 5–7** | `1835..3150` | `43.8 s` | Full-chord assemblies, `5,000×` slowed Hero `Site_05` contraction wave (`75 f`), unclipped needle & `ClpV₆` unfolding hold |
| **Act 8–9** | `3150..3890` | `24.7 s` | Glow reveal, `Act8_Liner_Fade v1`, Cycles → EEVEE cosine seam (`3391..3420`), cell re-closure & seamless Large-Cell PSF → `3×2` shrink |
| **Acts 10–13** | `3891..7700` | `127.0 s` | Pure-NumPy `3×2` 5-channel microscopy (`Merge, TssB, ClpV / TssG, TssM, TssA`) + Tile 0 `Merge → 3D model` (`3960..3990`) |

---

## 2. Pure-NumPy First-Principles Live-Cell Microscopy (`f = 3726..7700`)

All fluorescence frames are generated **outside Blender** by pure-NumPy physics engines (`simulate_fluor_physics.py`, `simulate_tirf.py`, `simulate_confocal.py`, `reconstruct_sim.py`) driven by the `47`-site biological schedule (`data/v4_scene_timeline.json`):

- **Single Universal Photon Yield:** Every free and bound molecule emits identically at **`PHI_0 = 1.50 e⁻ / FP / 20 ms`** with **`0.000%` conservation error** (`N_free = N_total - N_bound`).
- **True Confined Brownian Walks During Every Exposure:** Cytoplasmic proteins (with `ClpV₆` & `TssA₁₂` walking as intact oligomers) and 2D inner-membrane `TssM` (`MSD / 4Dt = 1.004`, `pole/mid = 0.983`) integrate motion across `t_base × exp_mult × n_diff_frames` before optical convolution and Poisson shot + camera read noise.
- **Five Sequenced Experimental Modalities (`6`-panel `3×2` layout):**

| Modality | Frames | Camera / Optics | Pixel / Resolution | Highlights |
|---|---:|---|---|---|
| **Widefield (`20 / 100 ms`)** | `3891..4994` | Kinetix 12-bit (`1,000 e⁻` well), `1.45 NA` | `65 nm/px` | `16.25 nm` noiseless ramp → `~17%` vs `~85%` well fill |
| **TIRF (`100 / 500 ms`)** | `4995..5444` | Kinetix 16-bit (`15k e⁻` well), `1.49 NA`, `d_p = 100 nm` | `65 nm/px` | Isolates coverslip-proximal dynamics (`y_focus = -385 nm`) |
| **Spinning-Disk Confocal + 3D RL-TV** | `5445..6044` | CrestOptics `50/250 µm` disk, `5×` illum, 16-bit | `65 nm/px` | `5.20×` optical sectioning; `5`-slice 3D RL-TV (`244 nm` dip `1.86 → 5.29`) |
| **OMX Flex `2D/3D-SIM`** | `6045..7250` | `pco.edge 4.2` (`10 ms`), `60×/1.42 NA` | `80 → 40 nm/px` | Raw stripes (`20 f` hold) → `2D-SIM` → **9-slice** `3D-SIM` Mid & Z-MIP (`TssM` int/rim `0.0379`) |
| **`2D TIRF-SIM` (`9×25 / 9×100 ms`)** | `7251..7700` | `1.49 NA`, sequential `3×3` Gustafsson Wiener | `32.5 nm/px` (`~90 nm` XY) | High-SNR coverslip-proximal super-resolution finale |

---

## 3. Rendering Presets, Dual-GPU Vulkan & sciCORE HPC

All 7 quality presets apply look-dev **in memory** via [`scripts/cycles_lookdev_override.py`](./scripts/cycles_lookdev_override.py) at `1080p` or `4K` (`--res 4k`) — **14 overnight batch jobs** via [`scripts/render_overnight_all.py`](./scripts/render_overnight_all.py):

| Preset | Engine | Samples | Look Tier | DOF | Key Feature |
|---|---|---:|---|---:|---|
| `EEVEE` | EEVEE | `24` | `standard` | No | Fast baseline |
| `EEVEE_HQ` | EEVEE | `24` | `high` | No | In-memory Catmull-Clark `SUBSURF` + lvl-2 3D PiPs |
| `EEVEE_Cinema` | EEVEE | `32` | `cinema` (`fast`) | Yes | Half-res RT, optical bokeh, EEVEE-matched PiPs, dual-GPU Vulkan pin |
| `EEVEE_CinemaUltra` | EEVEE | `64` | `cinema` | Yes | Full-res RT, `12`s AO, maximum EEVEE Cinema quality |
| `RTLow` | Cycles | `48` | `standard` | No | Fast path-traced preview (flicker-free `48`s) |
| `RTMed` | Cycles | `192` | `med` | No | Balanced Cycles (`med` `SUBSURF`, Disk lights, Fresnel rim, Fog Glow) |
| `RTHigh` | Cycles | `256` | `high` | Yes | Flagship Cycles (`high` `SUBSURF`, SSS, micro-bump, `k=0.013` bokeh, sharp `Scene_HUD`) |

**Measured 4K `RTHigh` Performance (`3,420` structural Cycles frames):**
- **Local workstation (`2× RTX PRO 6000`):** ~**`12 hours`** wall time.
- **sciCORE HPC (`16× RTX 4090` SLURM array):** ~**`1 h 25 m`** (`1 h 17 m – 1 h 31 m`/task, `--mem=64G`) + ~**`15 min`** finalize (EEVEE transitions, parallel PiPs, 16-CPU NumPy microscopy, MP4 encode).

See [`docs/RENDERING_GUIDE.md`](./docs/RENDERING_GUIDE.md) and [`hpc/README.md`](./hpc/README.md) for complete setup and tuning instructions.

---

## 4. Visual Showcase

### `v5.0` Highlights (`EEVEE_Cinema`, Uniform PG & New Year 2027)

| `EEVEE_Cinema`: `TssJ₁₅L₁₀M₁₀` Portal (`f = 1590`) | `EEVEE_Cinema`: Contraction & `ClpV₆` (`f = 2350`) |
|---|---|
| ![EEVEE_Cinema TssJ15L10M10 portal, uniform PG, TagX and DOF bokeh at f=1590](./docs/images/v50_fig22_eevee_cinema_portal_f1590.png) | ![EEVEE_Cinema contracted sheaths, ClpV6 unfolding and EEVEE-matched PiP at f=2350](./docs/images/v50_fig23_eevee_cinema_contraction_f2350.png) |

| New Year 2027: Wave 2 `v2` Sheath Flash (`f = 346`) | New Year 2027: Finale & Disassembly (`f = 630`) |
|---|---|
| ![New Year 2027 dark sky with Wave 2 yellow and cyan v2 sheath flashes at f=346](./docs/images/v50_fig24_newyear_2027_firing_v2_f346.png) | ![New Year 2027 HAPPY NEW YEAR 2027 Best wishes from the Basler Lab finale at f=630](./docs/images/v50_fig25_newyear_2027_finale_f630.png) |

### Structural & 5-Channel Microscopy Highlights

| `TssJ₁₅L₁₀M₁₀` & `TagX` Anatomy (`6IXH + AF`) | `RTHigh` Polar Flagellum + Bokeh (`f = 550`) |
|---|---|
| ![Full TssJ15L10M10 and TagX anatomy](./docs/images/v4_fig00_tssjlm_tagx_anatomy.png) | ![RTHigh polar flagellum at f=550](./docs/images/v42_fig16_rthigh_motor_f550.png) |

| `RTHigh` `k = 0.013` DOF (`f = 1590`) | Confocal + 5-Slice 3D RL Deconv (`f = 5900`) |
|---|---|
| ![RTHigh k=0.013 portal at f=1590](./docs/images/v43_fig21_rthigh_k013_portal_f1590.png) | ![Confocal 3D RL deconv at f=5900](./docs/images/v4_fig11_confocal_deconv_f5900.png) |

| OMX Flex 9-Slice `3D-SIM` Z-MIP (`f = 7140`) | `2D TIRF-SIM` `9×100 ms` Finale (`f = 7580`) |
|---|---|
| ![OMX 3D-SIM Z-MIP at f=7140](./docs/images/v4_fig15_omx_3dsim_mip_f7140.png) | ![2D TIRF-SIM 9x100 ms finale at f=7580](./docs/images/v42_fig19_tirfsim_100ms_f7580.png) |

*(Browse all 18 milestones and historical before/after snapshots in [`docs/DEVELOPMENT_HISTORY.md`](./docs/DEVELOPMENT_HISTORY.md).)*

---

## 5. Repository Layout

```text
T6SS-3D-Animation/
├── animations/
│   ├── full/                         # Full animation guide (1..7700, polar flagellum + T6SS)
│   ├── short/                        # Short animation guide + patch_short_no_flagellum.py (--variant short)
│   └── newyear_2027/                 # Standalone T6SS_NewYear_2027.blend (6.4 MB), scripts, SFX & GIF
├── scripts/                          # Shared scene, look-dev, PiP, microscopy, parallel & verification pipeline
├── data/                             # PDB/AlphaFold fetchers, v4_scene_timeline.json, LUTs, bundled fonts & licenses
├── docs/
│   ├── TECHNICAL_REPORT.md           # Full GitHub-rendered biophysics & microscopy specification
│   ├── DEVELOPMENT_HISTORY.md        # Full GitHub-rendered chronicle (v0.1 -> v5.0)
│   ├── RENDERING_GUIDE.md            # All 7 presets, Vulkan dual-GPU, surgical re-renders & troubleshooting
│   ├── images/                       # v4, v4.2, v4.3 & v5.0 showcase figures
│   └── history/                      # v0.1..v1.1 historical development snapshots
├── hpc/                              # sciCORE SLURM array (16x RTX 4090), finalize, New Year & README
├── subtitles/                        # High-School & BSc3 calm-pace .srt + _VO.txt scripts (Full 1..7700)
├── skills/                           # Local WSL2 headless bpy & Cryo-ET Blender skill guides
├── T6SS_Animation_unbaked.blend      # Tracked ~9.6 MB unbaked source .blend (baked ~5.5 GB .blend gitignored)
├── pixi.toml                         # Python 3.13 + numpy + bpy==5.3.0 task runner
├── AGENTS.md                         # Coding-agent invariants & hybrid WSL2/Windows/HPC workflow
├── LICENSE                           # MIT + third-party data & font license references
└── index.html / Development_History.html / T6SS_Technical_Report.html   # Local / GitHub Pages HTML portals
```

---

## 6. Quickstart

### A. Fresh-Clone Build & Verification (WSL2 / Linux `pixi`)

```bash
# 0. Clone the repository
git clone https://github.com/BaslerLab/T6SS-3D-Animation.git
cd T6SS-3D-Animation

# 1. Build gitignored intermediates (mmCIFs -> pdb_templates.blend -> baked T6SS_Animation.blend)
pixi run download-pdb
pixi run build-templates
pixi run build-scene          # creates ~5.5 GB baked T6SS_Animation.blend (gitignored)

# 2. Run pure-NumPy microscopy self-tests & offline scene verification
pixi run selftest-physics
pixi run verify-scene

# 3. Optional variants
pixi run build-short          # zero-rebake patch from T6SS_Animation.blend -> animations/short/
pixi run build-newyear        # optional: T6SS_NewYear_2027.blend is already included
pixi run generate-newyear-audio
```

### B. Render on Windows 11 Dual-GPU (Blender `5.3+`)

```powershell
# Full animation — 1080p EEVEE_Cinema (dual-GPU Vulkan pinning; use --eevee-workers 4 for stability)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 `
  --python "scripts\render_parallel.py" -- --variant full --preset EEVEE_Cinema --eevee-workers 4 --fluor-workers 16 --overwrite

# Short animation — 4K EEVEE_Cinema (starts at frame 765, flagellum-free)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 `
  --python "scripts\render_parallel.py" -- --variant short --preset EEVEE_Cinema --res 4k --eevee-workers 4 --fluor-workers 16 --overwrite

# New Year 2027 — 4K Cycles dark v2 fireworks
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 `
  --python "animations\newyear_2027\render_newyear.py" -- --engine cycles --preset cinema --sheath-flash v2 --res 4k --workers 4 --overwrite
```

### C. Render on sciCORE HPC (`16× RTX 4090` SLURM Array)

```bash
# Full 4K RTHigh (~1 h 25 m array + ~15 m finalize)
ARRAY_ID=$(sbatch --parsable hpc/scicore_rtx4090_array16.sbatch)
FIN_ID=$(sbatch --parsable --dependency=afterok:${ARRAY_ID} hpc/scicore_rtx4090_finalize.sbatch)

# New Year 2027 4K Cycles v2
sbatch hpc/scicore_newyear_4090.sbatch
```

---

## 7. Milestone Summary (`v0.1 → v5.0`)

This public repository is published as a clean single-commit **`v5.0`** snapshot (see [`docs/DEVELOPMENT_HISTORY.md`](./docs/DEVELOPMENT_HISTORY.md) for the full visual chronicle across all 18 milestones):

| Tag | UTC Timestamp | Summary |
|---|---|---|
| `v0.1` | `2026-11-18 13:35` | Day 1 *E. coli* rod, 8 peritrichous flagella & longitudinal cutaway via Windows Blender MCP |
| `v0.2` | `2026-11-18 17:17` | Metric `1 BU = 1 nm` scale, non-degradative `ClpV` & switch to curved *Vibrio cholerae* |
| `v0.3` | `2026-11-18 20:21` | Headless WSL2 `bpy` scripts, continuous ring-by-ring polymerization & contraction soliton |
| `v0.4` | `2026-11-19 00:35` | Cryo-EM PDB templates, 22-part polar motor v2, `Simulation Zone` diffusion (`LOGARITHM` base `e` fix) |
| `v0.5` | `2026-11-19 16:48` | Heavy-atom 6-start `5MXN`/`3J9G` fix (`0.139 nm` RMSD), 7-Act HUDs & `MANIFOLD` (`>60×` eval speedup) |
| `v0.6` | `2026-11-19 18:25` | Full-3D cell & 13-stator motor sliced live (`Keep_Sliced_For_GI`) + Act 8/9 `100×/1.45 NA` PSF reveal |
| `v0.7` | `2026-11-19 23:43` | `5,200`-frame `GN_Bio_Clock` (`1×→5×`, 21 sites), 2×2 grayscale quad & Python `render_parallel.py` |
| `v0.8` | `2026-11-20 02:37` | Strict copy-number conservation (`N_Free_Count`), 1:1 EXR-calibrated emission & Kinetix 12-bit sCMOS |
| `v0.9` | `2026-11-20 09:26` | 5-ramp slow-motion (`0.2 Hz` motor, `5,000×` Hero wave), 1-frame fluor contractions & Option B soft-knee |
| `v1.0` | `2026-11-20 14:04` | `7,050`-frame DeltaVision OMX Flex `2D-SIM` & 7-slice `3D-SIM` extension (`30` sites) |
| `v1.1` | `2026-11-20 20:18` | Real `1 Hz` acquisition cadence (`6×` hold = `5×` playback), `20 ms` vs `100 ms` walks & `pco.edge 4.2` |
| `v4.0` | `2026-11-22 01:22` | Complete v4 (`7,250 f`, `42` sites, `TssJ₁₅L₁₀M₁₀`, `TagX` PG cleavage, 8 3D PiPs, Confocal+RL & 9-slice SIM) |
| `v4.1` | `2026-11-22 16:02` | Dual-engine Cycles/EEVEE look-dev, redesigned PiPs + bundled `DejaVuSans` fonts, `~34 nm` PG & `1.0 s` MC |
| `v4.2` | `2026-11-23 00:38` | `7,700 f`, `47` sites, TIRF (`100/500 ms`) & `2D TIRF-SIM`, Large-Cell PSF transition, tiered presets + `4K` |
| `v4.3` | `2026-11-24 08:23` | Windows `Scene_HUD` crash fix, calibrated `k = 0.013` DOF, `RTLow` `48`s, `EEVEE_HQ` & split workers |
| `v4.4` | `2026-11-25 10:57` | Tile 0 `3D model` crossfade (`render_model3d_tile_worker.py`, orange `TssG` pill) & dual-audience `subtitles/` |
| `v4.5` | `2026-11-30 20:08` | Dedicated `AGENTS.md` invariants & clean repository scope |
| **`v5.0`** | **`2026-12-31`** | **Monorepo (`Full`/`Short`/`New Year 2027`), Blender `5.3.0`, `EEVEE_Cinema` Vulkan multi-GPU, uniform PG + `EXACT` liner + `Act8 v1`, SFX & GIF tools, sciCORE `hpc/` SLURM templates, `docs/*.md` & font licenses** |

---

## 8. Data, Literature & Font Attribution

- **Experimental Structures:** [RCSB PDB](https://www.rcsb.org/) (`5MXN`, `3J9G`, `6IXH`, `6GIY`, `4MTK`, `4JIV`, `6DJU`, `4UQX`, `6HS5`, `4YBB`, `EMD-8802`), [RCSB PDB Usage Policy](https://www.rcsb.org/pages/usage-policy) (CC0 1.0).
- **AlphaFold Models & UniProt:** Predicted structures `Q9KN45` (`TssM`), `Q9KN50` (`TssL`), `Q9KN52` (`TssJ`, tracked reference model), `Q6F913` (`TagX`) via [AlphaFold Protein Structure Database](https://alphafold.ebi.ac.uk/) (CC BY 4.0) and sequences via [UniProt](https://www.uniprot.org/) ([license](https://www.uniprot.org/help/license), CC BY 4.0).
- **Bundled Fonts:** `DejaVuSans*.ttf` ([`data/fonts/LICENSE_DejaVu.txt`](./data/fonts/LICENSE_DejaVu.txt), Bitstream Vera / DejaVu license) and `LiberationSerif-Italic.ttf` ([`data/fonts/OFL_Liberation.txt`](./data/fonts/OFL_Liberation.txt), SIL Open Font License 1.1).
- **Biophysical & Proteomic Literature:** Queried via [Europe PMC](https://europepmc.org/) (Lin et al., *Nat. Commun.* 2019 `PMC6565705`, CC BY 4.0; Wang et al., *Nat. Microbiol.* 2017; Kudryashev et al., *Cell* 2015; Rapisarda et al., *EMBO J.* 2019; Gan et al., *PNAS* 2008; Dey et al., 2006; Gustafsson et al., 2008; Bellotto et al., *eLife* 2022) plus Teledyne Photometrics Kinetix (`GSENSE6510`) and PCO `pco.edge 4.2` datasheets.

---

Developed with Google Antigravity by Marek Basler — [Biozentrum, University of Basel](https://www.biozentrum.unibas.ch/basler) · [GitHub (`BaslerLab/T6SS-3D-Animation`)](https://github.com/BaslerLab/T6SS-3D-Animation) · Licensed under the [MIT License](./LICENSE).
