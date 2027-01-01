> **Navigation:** [README](../README.md) · [Technical Report](./TECHNICAL_REPORT.md) · [Rendering Guide](./RENDERING_GUIDE.md) · [sciCORE HPC Guide](../hpc/README.md) · *(Interactive HTML version: [`Development_History.html`](../Development_History.html))*

# T6SS-3D-Animation: Quantitative 3D Molecular Modeling & Virtual Live-Cell Microscopy of the Type 6 Secretion System — Development Chronicle (v0.1 → v5.0)

A chronological engineering and biophysics record spanning **44 days** (`2026-11-18` → `2026-12-31`), continuous scientific & look-dev refinements, and **18 development milestones** (`v0.1` → `v5.0`) from first Blender MCP test shapes to a unified **Blender 5.3** monorepo powering the **Full**, **Short**, and **New Year 2027** animations with dual-GPU Vulkan `EEVEE_Cinema`, **sciCORE HPC SLURM** arrays, and pure-NumPy 5-channel virtual microscopy.

| Development Span | Render & Res | Chronicle Milestones | Animations | T6SS Assemblies | Optical Modalities |
| --- | --- | --- | --- | --- | --- |
| **Nov 18 → Dec 31, 2026** | **7 Presets • 4K • HPC** | **v0.1 → v5.0 (18)** | **Full / Short / NY 2027** | **1 → 47 Sites (+10 NY)** | **WF/TIRF/SDCM/SIM** |

<a id="sec-overview"></a>

## Master Architecture & Capability Evolution

Every major architectural pivot across the 18 development milestones was driven by direct visual or quantitative audits: catching false post-contraction tube elongation on Day 1, moving complex Geometry Nodes offline from inline MCP calls to headless WSL2 `bpy 5.2.2`, catching Blender 5.2's `LOGARITHM` base default, fixing a `12-start` Cα sheath artifact back to authentic `6-start` cryo-EM geometry, enforcing exact whole-cell proteomic conservation, moving all 5-channel optical imaging into a transparent pure-NumPy physics engine, adding `1.49 NA` TIRF / `2D TIRF-SIM` alongside smoothed `EEVEE_HQ` and metric-calibrated `RTHigh` DOF look-dev, introducing the translucent-IM Tile 0 `3D model` crossfade + dual-audience calm subtitles, and formalizing dedicated `AGENTS.md` invariants and repository hygiene.

| Tag & Date (UTC) | Organism & Envelope | Structural Templates | Timeline & Sites | Diffusion Physics | Optical Simulation & Output |
| --- | --- | --- | --- | --- | --- |
| `v0.1` Nov 18 13:35 | Generic *E. coli* rod + 8 flagella + nucleoid | Procedural capsules & tubes | Prototype cutaway (Windows MCP) | Static spheres | Blender GUI viewport via `blender-mcp` |
| `v0.2` Nov 18 17:17 | Metric *E. coli* → curved *Vibrio* + 1 polar flagellum | `1 BU = 1 nm` geometric T6SS | 1 site; fixed Hcp halt & ClpV recycling | Manual wiggling keyframes | Viewport OpenGL screenshots |
| `v0.3` Nov 18 20:21 | Curved *Vibrio cholerae* (`750 × 2500 nm`), DNA removed | PDB Cα early protomers (headless WSL2) | Continuous ring-by-ring + soliton contraction | Procedural GN noise displacement | First headless script build + Windows OpenGL MP4 |
| `v0.4` Nov 19 00:35 | Curved spherocylinder (`840 × 2333 nm`), 22-part Motor v2 | Cryo-EM PDBs (`5MXN, 3J9G, 6GIY, 6IXH, 6DJU, 6HS5, 4MTK`) | 9 T6SS sites + LPS & 3D PG meshwork | `Simulation Zone` Box-Muller (base `e` fix) | Portable `T6SS_Animation/` repo layout + docs |
| `v0.5` Nov 19 16:48 | Evenly spaced 9 sites across `[-860, +850] nm` | Heavy-atom `6-start` `5MXN/3J9G` (`0.139 nm` RMSD) | `2,550 f` (7 Acts), camera-parented HUDs | Uniform `100×` step / `1,000×` rotation | `MANIFOLD` boolean + GPU LODs (`>60×` eval speedup) |
| `v0.6` Nov 19 18:25 | 100% full-3D cell & 13-stator motor sliced live | High-detail meshes restored (`832`-face VipAB) | `4,200 f` (`140 s`), 14 sites, Act 8/9 reveal | Full-3D trajectories (`Keep_Sliced_For_GI`) | First `100×/1.45 NA` 2D/4-band PSF fluorescence |
| `v0.7` Nov 19 23:43 | Gray OM, magenta `TssJLM` pool, 4 diffusing Hcp chunks | Sub-nm templates (`~1,228` faces VipAB) | `5,200 f`, 21 sites, `GN_Bio_Clock` `1×→5×` | `74` → `110` per-object `PACKED` bakes | 2×2 grayscale quad + Python `render_parallel.py` |
| `v0.8` Nov 20 02:37 | Conserved pools via `N_Free_Count` + `after_retire` | Doubled `ClpV₆` (`10.7:1`VipAB:ClpV₆) | `5,200 f`, 1-decimal clock, `1.45 NA` PSF | Tapered-pole reflection + exact conservation | 32-bit EXR calibrated 1:1 emission + Kinetix 12-bit sCMOS |
| `v0.9` Nov 20 09:26 | 5-ramp `GN_Bio_Clock`, CCW motor @ `0.2 Hz` slow-mo | Unchanged PDBs; Hero `Site_05` `5,000×` wave | `6,000 f` (`200 s`), `0.01 f` fluor contractions | `√Speed_Mult` scaling per ramp | Option B soft-knee (`C=0.82`) + `0.5 s` 65 nm ramp |
| `v1.0` Nov 20 14:04 | Appended 9 oblique/mid-plane OMX sites (`Site_22..30`) | Frozen `orig_sites[:21]` parity | `7,050 f` (`235 s`), 30 sites, compact HUDs | Vectorized `render_sim_worker.py` | DeltaVision OMX Flex `2D-SIM` & 7-slice `3D-SIM` |
| `v1.1` Nov 20 20:18 | Kinetix `20 ms` vs `100 ms` + `pco.edge 4.2` OMX | Oligomer noise sensitivity tests | Real `1 Hz` camera cadence (`6 f` hold = `5×`) | Multi-frame Brownian walks during exposure | Separated `render_kinetix_worker.py` (3-ch NumPy) |
| `v4.0` Nov 22 01:22 | Full `TssJ₁₅L₁₀M₁₀` + `5.5 nm` PG & dynamic `TagX` hole | `6IXH + AF Q9KN45/Q9KN50/Q6F913`, `TssBC` rename | `7,250 f` (`241.7 s`), 42 sites, 8 rotating 3D PiPs | `TssBC/G/ClpV₆/TssA₁₂` + 2D `TssM` walks (`0.000%` err) | 5-ch Pure-NumPy WF + CrestOptics SDCM/5-slice 3D-RL + 9-slice SIM |
| `v4.1` Nov 22 17:00 | `~34 nm` PG portal & `1.0 s` MC initiation | Redesigned PiPs + bundled `DejaVuSans` fonts | `7,250 f`, Act 4 transparency window | `PHI_0 = 1.50 e⁻/FP/20 ms` (~`85%` WF100 well) | Dual-engine Cycles Option 3 (`1..3420` + 30f seam) & LUT calibrations |
| `v4.2` Nov 23 01:30 | `171 nm` Act 4 zoom, HUD/scalebar/copyright polish, `2.67×` Baseplate PiP | Tiered `RTHigh` all-molecule `SUBSURF`, Random Walk SSS & micro-bump | `7,700 f` (`256.7 s`), **47 sites** (coverslip TIRF), `1080p / 4K` | `TssB 3.80, ClpV₆ 1.20, TssG 1.50, TssA₁₂ 1.15, TssM 0.05` μm²/s | Seamless Large-Cell PSF (`3726..3890`), `1.49 NA` TIRF + `2D TIRF-SIM`, isolated `Scene_HUD` bokeh & `render_overnight_all.py` |
| `v4.3` Nov 24 08:20 | Windows `Scene_HUD` ViewLayer sync & `BKE_view_layer_copy_data` crash fix | Added `EEVEE_HQ` smoothed preset (+ lvl-2 3D PiPs) & bumped `RTLow` to `48`s | 5 presets × `1080p / 4K` (10 overnight batch jobs); standard `EEVEE` unchanged | Preserved identical Brownian diffusion physics; accelerated CPU `3726..7700` fan-out | Metric-calibrated `RTHigh` DOF (`k = 0.013` + pre-seam ramp) & split `--eevee-workers` / `--cycles-workers` / `--fluor-workers` |
| `v4.4` Nov 25 11:45 | Tile 0 translucent distal `Inner_Plasma_Membrane` (`Y ≥ 0`) | Cycles `3D model` Tile 0 worker + orange `TssG` HUD pill (`#FF7A00`) | `Merge → 3D model` crossfade (`f=3960..3990`) + dual-audience `subtitles/` | Preserved identical Brownian diffusion physics; rebaked 1080p/4K HUD LUT assets | `--tile0-mode {model3d,merge}` in `render_parallel.py` & calm-pace `.srt`/`_VO.txt` |
| `v4.5` Nov 30 21:05 | Focused movie repository scope retaining *Vibrio* polar flagellum | Dedicated `AGENTS.md` invariants & clean staging hygiene | Pure movie pipeline (`1..7700`, `47` sites, `subtitles/`) | Pure Blender `Simulation Zone` + NumPy optical pipeline | Clean documentation portals (`README.md`, `index.html`, chronicle & report) |
| `v5.0` Dec 31 | Unified monorepo (`Full`, `Short` flagellum-free & `New Year 2027`); uniform `5.5 nm` PG & `EXACT` liner | Blender `5.3.0`, `EEVEE_Cinema`/`Ultra`, `Act8_Liner_Fade v1`, `Keep_Assembled_Rim=1.0`, `v2` NY sheath flashes | `Full 1..7700`, `Short 765..7700` (`--variant short`), `NY 2027 1..750` (`6.4 MB` cache-free) | Added `+1.0 s` willow firework cascade, pure-NumPy 48 kHz SFX synthesizer & LZW GIF89a encoder | Dual-GPU Vulkan EEVEE pinning, `14`-job overnight runner, **sciCORE `16× RTX 4090` SLURM** (`~1 h 25 m` 4K `RTHigh`) & `RENDERING_GUIDE.md` |

<a id="sec-compare"></a>

## Visual Progression: Four Key Before & After Milestones

#### 1. Day 1 E. coli MCP Prototype (v0.1) → v4 Vibrio & Facts HUD (v4.0)

| ![Day 1 E. coli rod with 8 flagella](./history/s01a_ecoli_rod.jpg) | ![v4 Vibrio cholerae Act 1 exterior facts](./images/v4_fig01_act1_facts_f160.png) |
| --- | --- |
| **v0.1 (Nov 18 13:26 UTC):** Initial grey cylinder+hemispheres with 8 peritrichous flagella in Windows Blender GUI. | **v4.0 (Nov 22):** Curved cryo-ET envelope, dense LPS carpet, Na+ polar flagellar sheath & clean facts panel. |

#### 2. Curvature Pinch Bug → Authentic Cryo-ET Curved Spherocylinder (v0.4)

| ![Pre-fix almond-shaped pole pinch bug](./history/s04a_almond_curvature_bug.jpg) | ![Fixed true curved spherocylinder with 22-part polar motor](./history/s04b_pdb_motor_simzone.jpg) |
| --- | --- |
| **Pre-v0.4 Bug (step 1469):** Analytic profile radius tapered unevenly at the curve, pinching the cell into a sharp almond silhouette. | **v0.4 Fixed (step 1655):** True circular-cross-section swept spherocylinder, flush baseplates, 22-part motor v2 & PDB templates. |

#### 3. 12-Start Cα Sheath Artifact → True 6-Start Cryo-EM Helix (v0.5)

| ![12-start C-alpha artifact vs 6-start heavy-atom sheath](./history/s05a_sheath_12start_vs_6start.png) | ![Extended 5MXN vs contracted 3J9G sheath grooves](./history/s05b_sheath_5mxn_vs_3j9g.png) |
| --- | --- |
| **v0.5 Audit (`sheath_comparison.png`):** `44`-residue sequence ID mismatch split Domain 3 into 12 starts (left/center); heavy-atom `auth_seq_id` Kabsch restored 6-start grooves. | **v0.5 Verification:** Extended `5MXN` vs contracted `3J9G` grafted Domain 3 (`0.139 nm` RMSD, `-42°` hinge tilt, continuous outer groove). |

#### 4. Early 3-Ch Widefield PSF (v0.6) → 5-Ch Confocal+RL & 9-Slice 3D-SIM (v4.0)

| ![Early Stage 12 EEVEE PSF fluorescence blur](./history/s06b_early_psf_reveal.jpg) | ![v4 pure-NumPy 5-channel 9-slice 3D-SIM Z-MIP](./history/s12b_v4_9slice_3dsim.png) |
| --- | --- |
| **v0.6 Early PSF (step 2960):** First EEVEE Compositor blur experiment on closed 3D cell prior to EXR calibration & Lin et al. copy conservation. | **v4.0 Pure-NumPy (step 6231):** 5-channel (`TssB, ClpV, TssG, TssM, TssA`) oligomer diffusion + 9-slice OMX 3D-SIM Z-MIP (`int_rat=0.0379`). |

<a id="sec-timeline"></a>

## Chronological Milestone Cards (`v0.1` → `v5.0`)

<a id="m-v01"></a>

---

### Milestone 1 — Windows 11 Blender MCP Bridge & Day 1 *E. coli* Proof of Concept

`v0.1` · `milestone` · *2026-11-18 13:35 UTC (Steps 0–220)*

**Topics:** `Blender / GPU` · `Structural Biology`

**Goal:** Connect Antigravity running inside WSL2 Linux to the user's live GPU-accelerated Blender 5.2 GUI on Windows 11 via `localhost:9876`, build an initial rod-shaped bacterium with multiple helical flagella, and cut a window to show rotating motors and nucleoid DNA.

**Implementation:** Configured Blender Lab's `blender-mcp` bridge (via `pixi`) and authored inline `execute_blender_code` scripts (archived in `prototypes/stage01_ecoli_mcp.py`) to build a teal spherocylinder envelope, 8 peritrichous sinusoidal flagella, pink nucleoid strands, and an animated rectangular cutaway.

> [!TIP]
> **Setup & Early Iteration:** Established reliable TCP/MCP bridging across the WSL2↔Windows boundary and confirmed hardware OpenGL viewport previews via live MCP screenshots.

| ![Day 1 E. coli rod and 8 peritrichous flagella](./history/s01a_ecoli_rod.jpg) | ![Teal E. coli longitudinal window cutaway](./history/s01b_ecoli_cutaway.jpg) |
| --- | --- |
| `s01a` (Nov 18 13:26 UTC, step 189): Very first bacterial cell — unshaded grey rod with 8 flagella. | `s01b` (Nov 18 13:35 UTC, step 220): Teal envelope, amber/gold cell wall rim, nucleoid curves & animated cutaway window. |

<a id="m-v02"></a>

---

### Milestone 2 — Metric `1 BU = 1 nm` Calibration, Non-Degradative ClpV & Switch to *Vibrio cholerae*

`v0.2` · `milestone` · *2026-11-18 17:17 UTC (Steps 229–468)*

**Topics:** `Structural Biology` · `Physics & Diffusion`

**Goal:** Rescale the scene so every Blender unit equals `1 nm` (`scale_length = 1e-9`) matching real bacterial dimensions, then prototype T6SS assembly, sheath contraction, Hcp firing, and ClpV-mediated recycling in curved *Vibrio cholerae*.

**Implementation:** Authored metric `step255/step277/step318/step433` builders (archived in `prototypes/stage02_metric_ecoli_t6ss.py` and `stage02b_vibrio_clpv_proto.py`) with baseplate, contractile sheath, internal Hcp tube, hexameric ClpV rings, and a curved bean-shaped cell with a single polar flagellum.

> [!WARNING]
> **Biophysical Bugs Caught Immediately by User:** Early prototypes (1) kept translating the Hcp needle forward while shortening the contracted sheath downward (falsely suggesting disassembly pushes the tube), and (2) "degraded" disassembled subunits instead of recycling them into free cytoplasmic pools. Fixed both by locking axial Hcp displacement at contraction completion and seeding cytoplasmic monomer pools.

| ![First 1 BU = 1 nm T6SS assembly inside E. coli](./history/s02a_t6ss_metric.jpg) | ![Curved Vibrio cholerae with single polar flagellum](./history/s02b_vibrio_curved_proto.jpg) |
| --- | --- |
| `s02a` (Nov 18 13:59 UTC, step 282): First biologically scaled (`1 BU = 1 nm`) green sheath spanning cytoplasm. | `s02b` (Nov 18 17:16 UTC, step 442): Switch to curved *Vibrio cholerae* with single polar flagellum & cytoplasm wiggling. |

<a id="m-v03"></a>

---

### Milestone 3 — Headless WSL2 `bpy 5.2.2` Migration, Continuous Polymerization & Soliton Wave

`v0.3` · `milestone` · *2026-11-18 20:21 UTC (Steps 503–1114)*

**Topics:** `Blender / GPU` · `Structural Biology` · `Physics & Diffusion`

**Goal:** Abandon fragile inline MCP code blocks for maintainable local Python modules (`scripts/` + `skills/blender-headless-wsl2/`), replace chunked sheath assembly with continuous ring-by-ring recruitment directly beneath `TssA`, implement a traveling contraction wave, remove DNA distraction, and adopt `0.75 × 2.5 μm` *Vibrio* sizing.

> [!TIP]
> **Engineering Problems Solved:** (1) Headless WSL2 Software-GL renders ran at **512.5 s/frame** (~179 h est. for 1,260 f) — solved via hybrid workflow: build `.blend` offline in WSL2 `bpy 5.2.2`, then trigger Windows GPU OpenGL viewport/EEVEE export (~45–75 ms/f). (2) Unsubdivided Boolean cutters generated concave 632-vertex N-gon "curtains" bridging across the cytoplasm — fixed with cutter subdivision, `TRIANGULATE(CLIP)`, and hiding stray axis overlays.

| ![Headless WSL2 Vibrio with continuous assembly and LPS](./history/s03a_headless_vibrio_dna.jpg) | ![DNA removed with full pole-to-pole cross section](./history/s03b_dna_removed_full_section.jpg) |
| --- | --- |
| `s03a` (Nov 18 18:06 UTC, step 684): First headless WSL2 `bpy 5.2.2` modular build with LPS hair carpet & continuous ring growth. | `s03b` (Nov 18 20:20 UTC, step 1035): Nucleoid DNA removed, `TssA` cap seated directly atop sheath, full pole-to-pole section & first Hcp disassembly. |

<a id="m-v04"></a>

---

### Milestone 4 — Authentic Cryo-EM PDB Templates, 22-Part Polar Motor v2 & `Simulation Zone` Diffusion

`v0.4` · `milestone` · *2026-11-19 00:35 UTC (Steps 1279–1712)*

**Topics:** `Structural Biology` · `Physics & Diffusion` · `Blender / GPU`

**Goal:** Ground every complex in experimental structural biology and real diffusion physics: import PDB/cryo-EM structures (`5MXN, 3J9G, 6GIY, 6IXH, 4MTK, 4JIV, 6DJU, 6HS5, 4YBB`), construct a detailed 22-part *Vibrio* polar flagellar motor (`EMD-8802`, H/T/basal disk rings), implement native Blender 5.2 `Simulation Zone` Brownian diffusion, and organize `T6SS_Animation/` into a portable Pixi repository (step 1698).

> [!WARNING]
> **Multiple Silent Trap Bugs Discovered & Fixed:**
>
> - **Blender 5.2 `LOGARITHM` Default Base:** `ShaderNodeMath('LOGARITHM')` silently defaults Base to `0.5` instead of `math.e`, turning Box-Muller Gaussian diffusion radii into `NaN` (`0.0 nm` displacement)! Fixed by explicitly wiring Base = `math.e`.
> - **Detached Baseplate & Inverted Domain 3:** Confinement margin `36` bounced baseplate points inward by `+72 nm`, while `5MXN` flip negated chirality. Fixed COMs in `pdb_templates.blend` for flush `TssJLM → Baseplate → Hcp/Sheath` docking and applied proper `SO(3)` `M_FLIP_5MXN` (`det = +1`).
> - **Shared SimCache & 31-Min Bake:** Giving 71 objects one cache folder caused pools to load wrong meshes; per-object directories + pausing Booleans cut bake time from **31 min to 38 s**. Also eliminated the pinched "almond" cell profile via true curved spherocylinder sweeping.

| ![Pre-fix almond-shaped pole pinch bug](./history/s04a_almond_curvature_bug.jpg) | ![True curved Vibrio spherocylinder with 22-part polar motor and PDB templates](./history/s04b_pdb_motor_simzone.jpg) |
| --- | --- |
| `s04a` (Nov 18 23:02 UTC, step 1469): Pre-fix "almond" cell pinch and pre-COM-docking layout. | `s04b` (Nov 19 00:23 UTC, step 1655): True curved cryo-ET spherocylinder, flush baseplates, 22-part polar motor v2 & verified Box-Muller diffusion. |

<a id="m-v05"></a>

---

### Milestone 5 — 6-Start Heavy-Atom `5MXN/3J9G` Fix (`0.139 nm` RMSD), 7-Act HUDs & `>60×` GPU Speedup

`v0.5` · `milestone` · *2026-11-19 16:48 UTC (Steps 1836–2696)*

**Topics:** `Structural Biology` · `Blender / GPU` · `HUDs, PiPs & Framing`

**Goal:** Respond to the user's biophysical audit: speed up protein diffusion realistically (`100×` translational slowdown / `1,000×` rotational slowdown), zoom in on the polar motor with 7-Act scientific HUDs (`hud_builders.py`), fix the sheath helix symmetry, spread sites evenly across `s ∈ [-860, +850] nm`, and eliminate GPU bottlenecks on Windows RTX PRO 6000 (96 GB VRAM).

> [!WARNING]
> **Breakthrough Diagnosis — The 12-Start Cα Sheath Artifact:** Sparse Cα-only surface generation plus a **44-residue offset** between `label_seq_id` and `auth_seq_id` during `5MXN → 3J9G` Kabsch fitting (`RMSD = 2.724 nm`) visually split Domain 1/2 from Domain 3, turning the canonical 6-start sheath into an apparent **12-start helix** with gaps exposing Hcp inside. Rebuilding from **all non-H heavy atoms** with exact `auth_seq_id` Kabsch alignment dropped RMSD to `0.139 nm` and restored continuous 6-start outer ridges. Simultaneously switching Booleans to `MANIFOLD` and stripping CPU `RealizeInstances` accelerated per-frame scene evaluation from **823.2 ms to 11.6–13.1 ms/frame (>60× faster)**.

| ![Comparison of 12-start C-alpha artifact vs 6-start heavy-atom sheath](./history/s05a_sheath_12start_vs_6start.png) | ![Extended 5MXN vs contracted 3J9G side-by-side](./history/s05b_sheath_5mxn_vs_3j9g.png) |
| --- | --- |
| `s05a` (`sheath_comparison.png`): Heavy-atom 6-start extended `5MXN` & contracted `3J9G` vs broken sparse Cα / 12-start intermediate. | `s05b` (`sheath_fixed_vs_old.png`): Continuous 6-start helical cleft check comparing extended vs contracted heavy-atom templates. |

<a id="m-v06"></a>

---

### Milestone 6 — 100% Full-3D Live Slicing (`Keep_Sliced_For_GI`) & First 3D PSF Fluorescence Finale

`v0.6` · `milestone` · *2026-11-19 18:25 UTC (Steps 2700–2960)*

**Topics:** `Blender / GPU` · `Fluorescence & Camera Noise` · `HUDs, PiPs & Framing`

**Goal:** Prove every organelle and rotating stator ring exists in full 360° 3D (testable at arbitrary oblique cutaway angles), relocate HUD cards cleanly into open water margins away from cell edges, restore full heavy-atom mesh fidelity, and extend to `4,200 frames (140 s)` with Act 8/9 fluorescence microscopy transition.

**Implementation:** Replaced static half-shells with a movable/rotatable `Cutaway_PoleToPole` driving `GN_Eval_Slice_Plane` + `Keep_Sliced_For_GI = True` (keeping full-3D emitters in indirect GI), replaced 14 rotating stator CPU Booleans with GPU `Hard_Clip_Alpha` (`6.57 fps` Windows GPU render), and built Blender 5.2's first dual-ViewLayer Compositor PSF pipeline (`HUD_Overlay` unblurred over AgX-calibrated green/red fluorescence).

| ![Oblique live 3D slice proving full 360-degree geometry](./history/s06a_oblique_full3d_slice.jpg) | ![First closed-cell Act 8/9 3D PSF fluorescence reveal](./history/s06b_early_psf_reveal.jpg) |
| --- | --- |
| `s06a` (Nov 19 17:35 UTC): Arbitrary oblique live slice proving true 360° cell walls, PG, ribosomes & cytoplasmic pools. | `s06b` (Nov 19 18:25 UTC): First closed-cell `100×/1.45 NA` Compositor PSF reveal (green sheath, red ClpV, faint membrane phase rim). |

<a id="m-v07"></a>

---

### Milestone 7 — `5,200`-Frame `GN_Bio_Clock` (`1×→5×`), 2×2 Grayscale Quad & Pure-Python Parallel Runner

`v0.7` · `milestone` · *2026-11-19 23:43 UTC (Steps 2988–3692)*

**Topics:** `Blender / GPU` · `HUDs, PiPs & Framing` · `Fluorescence & Camera Noise`

**Goal:** Extend to `5,200 frames` (`21` full-chord T6SS sites, ramping biological speed `1× → 5×` via `GN_Bio_Clock`), upgrade templates to sub-nm meshes, color OM gray and add a magenta `940`-monomer `Pool_TssJLM_Membrane`, break extruded Hcp into 4 diffusing chunks, tighten near-opaque HUD typography, and display pure-grayscale single channels (`Merge | VipA | TssM | ClpV`) in a 2×2 quad split-screen.

> [!NOTE]
> **IT Constraint & Provenance Note:** Corporate Windows PowerShell GPO (`AllSigned`) blocked unsigned `render_parallel.ps1`, prompting creation of pure-Python `scripts/render_parallel.py` to orchestrate 4 parallel Windows GPU Blender workers. Also note for full historical transparency: between step 3546 and step 3547, a brief side thread updated HUD opacity/typography and switched baking to single-file `PACKED` (`6.1 GiB`) + saved compressed `T6SS_Animation_unbaked.blend`; this staged commit is synced exactly to that verified post-3547 state.

![Compositor 2x2 grayscale quad split-screen](./history/s07_quad_splitscreen.jpg)

`s07` (`fig10a_quad_splitscreen_f4280.png`): Zero-geometry Compositor 2×2 split-screen (Merge + 3 pure grayscale channels) & box-free GN corner timer.

<a id="m-v08"></a>

---

### Milestone 8 — Strict Copy-Number Conservation, `1:1` EXR-Calibrated Emission & Kinetix 12-Bit sCMOS

`v0.8` · `milestone` · *2026-11-20 02:37 UTC (Steps 3695–4075)*

**Topics:** `Physics & Diffusion` · `Fluorescence & Camera Noise`

**Goal:** Answer the user's strict physical critique: enforce exact molecule conservation as subunits assemble from free pools and return after disassembly, make every identical molecule emit identically whether bound or free, compute quantitative SNR, and simulate a real Teledyne Photometrics Kinetix camera (`65 nm/px`, `12-bit` Sensitivity mode, shot + read noise).

> [!WARNING]
> **Two Fundamental Quantitative Bugs Exposed & Fixed:**
>
> - **Non-Conserving Pools:** Free pools previously held static counts while active structures materialized from zero. Added bit-exact `np.float32` `N_Free_Count` tail-culling and `after_retire` post-disassembly recycling across every subunit pool, plus doubled ClpV₆ occupancy (`10.7:1` VipAB:ClpV₆).
> - **100× Free-vs-Bound Shader Mismatch:** Auditing 32-bit unclamped `OPEN_EXR` renders (since 8-bit PNGs clamp at `1.0` and pass through AgX) revealed `Mat_Pool_ClpV` had a ~100× lower shader yield per hexamer than bound `ClpV₆`! Recalibrated all 8 materials to uniform `p_vol = 0.05` (1:1 per subunit; exact `10.00×` per membrane complex) with Fiji linear LUT and widened `1.45 NA` axial PSF bands.

![Strict copy conservation and Kinetix 12-bit sCMOS simulation](./history/s08_kinetix_12bit_conserved.jpg)

`s08` (`fig10c_kinetix12b_disassembly_f5020.png`): Conserved free+bound signal, uniform 1:1 emission, Fiji linear LUT & Kinetix 12-bit `65 nm` sCMOS readout.

<a id="m-v09"></a>

---

### Milestone 9 — 5-Ramp `GN_Bio_Clock` Slow-Motion, 1-Frame Fluor Contractions & Option B Soft-Knee

`v0.9` · `milestone` · *2026-11-20 09:26 UTC (Steps 4078–4435)*

**Topics:** `Blender / GPU` · `Physics & Diffusion` · `Fluorescence & Camera Noise` · `HUDs, PiPs & Framing`

**Goal:** Slow down structural playback `5×` during the polar flagellar motor close-up (`0.2 Hz`, ~7,500× vs in vivo) and Hero `Site_05` contraction wave (`75 f` = `5,000×` slowdown + `+15 s` unfolding hold) using reversible `5× SLOW MOTION` badges, snap late fluorescence contractions to real-time `1` frame (`Dur_Con = 0.01 f`), eliminate pure-white clipping on unpixelated `5×` channels, and replace the abrupt `65 nm` pixelation jump with a smooth `0.5 s` ramp.

**Implementation:** Replaced the single ramp in `GN_Bio_Clock` with 5 `C¹` cubic-Hermite ramps coupled consistently to `flagellar_motor_builder.py` and `√Speed_Mult` diffusion scaling; enabled user-chosen **Option B highlight soft-knee** (`C = 0.82`, `0` pixels ≥ 250) relaxing back to exact `1.0×` linear photoelectrons during the `0.5 s` pixelation + noise ramp (`f = 5095..5110`), extending the movie to `6,000 frames (200.0 s)`.

| ![Hero Site_05 5,000x contraction soliton wave with slow-motion badge](./history/s09a_hero_soliton_5000x.jpg) | ![Kinetix 12-bit clean fluorescence under Option B calibration](./history/s09b_optB_kinetix_clean.jpg) |
| --- | --- |
| `s09a` (`fig05_hero_contraction_wave_f2158.png`): Hero `Site_05` contraction soliton wave caught mid-propagation at `5,000×` slowdown. | `s09b` (`fig10g_kinetix_clean_f5800.png`): `65 nm` Kinetix 12-bit Sensitivity imaging after smooth `0.5 s` ramp and Option B anti-saturation. |

<a id="m-v10"></a>

---

### Milestone 10 — DeltaVision OMX Flex `2D-SIM` & `3D-SIM` Pure-NumPy Reconstruction (`7,050 f`)

`v1.0` · `milestone` · *2026-11-20 14:04 UTC (Steps 4439–4775)*

**Topics:** `Confocal, RL Deconv & OMX SIM` · `Fluorescence & Camera Noise`

**Goal:** Append `35 s` (`1,050 frames`, `6001..7050`) simulating the lab's Cytiva/GE DeltaVision OMX Flex microscope (`60×/1.42 NA`, `80 nm` raw stripes → `40 nm` Wiener-filtered `2D-SIM`, single-slice `3D-SIM`, and `3D-SIM Z-MIP`) without altering or re-rendering frames `1..6000`.

**Implementation:** Authored `scripts/reconstruct_sim.py` and `scripts/render_sim_worker.py` implementing coherent-pupil 3D vector/Born PSFs, `box4_mtf`-compensated shifted OTFs, Fourier Wiener reconstruction across 3 orientations × 3/5 phases, appended `Site_22..30` with frozen `orig_sites[:21]` exclusions, and vectorized initial NumPy loops when the user reported slow per-frame SIM compute.

| ![OMX Flex SIM PoC 5-row comparison matrix](./history/s10a_omx_sim_poc_matrix.png) | ![OMX 3D-SIM Z-MIP 3-channel finale v1](./history/s10b_omx_3dsim_v1.png) |
| --- | --- |
| `s10a` (`compare_f5960.png`): Proof-of-concept matrix comparing Kinetix WF, Raw 0° SIM stripes, `2D-SIM`, `3D-SIM` Mid-Slice & Z-MIP. | `s10b` (`omx_3dsim_mip_f6910.png`): First 3-channel OMX `3D-SIM Z-MIP` showing sub-diffraction hollow `TssM` envelope rim and assembled foci. |

<a id="m-v11"></a>

---

### Milestone 11 — Real `1 Hz` Camera Cadence, `20 ms` vs `100 ms` Kinetix Walks & `pco.edge 4.2` OMX

`v1.1` · `milestone` · *2026-11-20 20:18 UTC (Steps 4783–4995)*

**Topics:** `Fluorescence & Camera Noise` · `Physics & Diffusion` · `Confocal, RL Deconv & OMX SIM`

**Goal:** Clarify and align every time-lapse exposure interval physically (also fixing polar flagellar CW/CCW rotation convention after user audit): acquire simulated exposures at real `1 Hz` biological intervals held for `6` video frames (yielding exact `5×` playback at `30 fps`), integrate true cytoplasmic/membrane diffusion walks over the exposure duration, contrast noisy `20 ms` (~12% well) vs higher-SNR `100 ms` Kinetix exposures, and model OMX's real `pco.edge 4.2` camera (`10 ms`, `0.8–1.3 e⁻` read noise).

**Implementation:** Created `scripts/render_kinetix_worker.py` to step diffusing monomer pools across physical sub-exposures (`3` sub-steps for `20 ms`; `15` sub-steps for `100 ms`) rather than freezing a single snapshot, visually demonstrating both shot-noise reduction and diffusive motion blurring at longer exposures.

![Side-by-side 20 ms vs 100 ms 1 Hz Kinetix comparison](./history/s11_kinetix_20ms_vs_100ms.png)

`s11` (`kinetix_20ms_vs_100ms_f5800.png`): Direct comparison at `1 Hz` cadence — noisy photon-starved `20 ms` (left) vs smooth diffusive `100 ms` (right).

<a id="m-v40"></a>

---

### Milestone 12 — Full `TssJ₁₅L₁₀M₁₀` & `TagX` PG Cleavage, 8 Rotating PiPs, 5-Ch Confocal+RL & 9-Slice SIM

`v4.0` · `milestone` · *2026-11-22 01:22 UTC (Steps 4996–6231)*

**Topics:** `Structural Biology` · `Physics & Diffusion` · `Confocal, RL Deconv & OMX SIM` · `HUDs, PiPs & Framing`

**Goal:** Execute the comprehensive v4 structural + optical overhaul requested in turns 75–78: assemble the full membrane complex, add dynamic `TagX-like` PG hole cleavage, add rotating 3D molecular legend PiPs, rename sheaths to `TssB/TssC/TssBC`, fix Act 4/6/8/10 camera choreography, upgrade fluorescence to **5 conserved Lin et al. (2019) channels** (adding `TssG` & `TssA`), integrate CrestOptics spinning-disk confocal + 3D deconvolution, double OMX Raw stripe holds, enforce realistic `PHI_0` with zero free-vs-bound cheats, and guarantee ≥2 in-focus mid-plane `TssM` foci per modality.

> [!WARNING]
> **v4 Deep Scientific & Optical Breakthroughs:**
>
> - **Complete `TssJ₁₅L₁₀M₁₀` & Dynamic `5.5 nm` PG Portal:** Grafted cryo-EM `6IXH` with AlphaFold `Q9KN45` (`TssM`) + `Q9KN50` (`TssL`) into the `~1.71 MDa` spanning assembly; added a high-res `5.5 nm` cryo-ET PG patch at Hero `Site_08` carved live (`1.0 → 11.1 nm` radius) by IM-anchored `TagX-like` peptidase (AlphaFold `Q6F913`).
> - **Why `TssA` Had False Dots (Diffusive Oligomer Fix):** Modeling free `TssA` as isolated slow points over `100 ms` left artificial cytosolic speckles. Grouping cytosolic pools into true hydrodynamic oligomers (`TssA₁₂` @ `1.78 μm²/s`, `ClpV₆` @ `1.40 μm²/s`) integrated over continuous Brownian walks produced authentic smooth haze (`max/med = 1.30–1.81×`).
> - **Eliminating the 3D-SIM `TssM` Double-Ring Artifact:** On the old 7-slice (`±375 nm`) grid, the `392.5 nm` curved membrane cylinder clipped Z boundaries and wrapped vertically, creating an illusory inner ring! Expanding OMX `3D-SIM` to **9 slices (`±500 nm`)** gave clean hollow membrane rims (`interior/rim = 0.0379`, `center = 0.0000`).
> - **Unified Pure-NumPy 5-Channel Pipeline:** Moved ALL fluorescence (`4305..7250`, `42` sites, `PHI_0 = 1.20 e⁻/FP/20 ms`, `sfGFP 515 nm` vs `mScarlet 610 nm`) into pure-NumPy `simulate_fluor_physics.py` + `simulate_confocal.py` + `reconstruct_sim.py` + `render_fluor_v4_worker.py`, eliminating Blender GPU EEVEE/compositor approximations cleanly!

| ![v4 full TssJ15L10M10 complex and TagX peptidoglycan hydrolase anatomy](./history/s12a_v4_tssjlm_tagx.jpg) | ![Act 4 ultra-close TagX PG cleavage with rotating 3D PiP](./images/v4_fig04a_act4_tagx_pg_f1505.png) |
| --- | --- |
| `s12a` (`v4_fig00_tssjlm_tagx_anatomy.png`): Complete `6IXH + AlphaFold Q9KN45/Q9KN50` `TssJ₁₅L₁₀M₁₀` complex alongside IM-anchored `TagX-like` hydrolase (`Q6F913`) and cleaved `5.5 nm` PG. | `v4_fig04a`: Act 4 stepwise `155 nm` close-up — `TagX` cleaving the `5.5 nm` PG mesh with rotating 3D legend PiP. |

| ![v4 5-channel Kinetix 12-bit Widefield 20 ms](./images/v4_fig08_wf_20ms_f4880.png) | ![v4 CrestOptics spinning-disk confocal + 5-slice 3D RL deconvolution](./images/v4_fig11_confocal_deconv_f5900.png) |
| --- | --- |
| `v4_fig08`: `3×2` 5-channel pure-NumPy Kinetix Widefield `20 ms` (`12%` well capacity, shot noise visible across conserved pools). | `v4_fig11`: CrestOptics `16-bit` Spinning-Disk Confocal + 5-slice 3D Richardson–Lucy TV Deconvolution resolving in-focus mid-plane `TssM` foci. |

![v4 9-slice OMX Flex 3D-SIM Z-MIP finale](./history/s12b_v4_9slice_3dsim.png)

`s12b` (`v4_fig15_omx_3dsim_mip_f7140.png`): Final 5-channel 9-slice OMX Flex `3D-SIM Z-MIP` with zero inner-ring artifact & conserved Lin et al. copy counts.

<a id="m-v41"></a>

---

### Milestone 13 — Dual-Engine Cycles Option 3 Look-Dev, Bundled Fonts, `~34 nm` PG Cleavage & v5 Roadmap

`v4.1` · `milestone` · *2026-11-22 17:00 UTC*

**Topics:** `Blender / GPU` · `Structural Biology` · `Fluorescence & Camera Noise` · `HUDs, PiPs & Framing`

**Goal:** Add optional Cycles path tracing cleanly without altering downstream fluorescence calibration, enlarge Act 4 portal clearance and Act 4 transparency, fix Windows vs. Linux Unicode font drift on PiPs, and raise widefield photon yield toward realistic 12-bit Kinetix fill.

**Implementation:** Authored `scripts/cycles_lookdev_override.py` to switch `1..3420` to GPU Cycles OptiX/CUDA + OpenImageDenoise followed by a `30`-frame cosine cross-fade seam back to calibrated EEVEE; widened Act 4 PG cleavage to `min_r: 1.0 → 16.3 nm` (`~34 nm` portal) with `1.0 s` membrane-complex initiation; bundled `DejaVuSans` fonts inside `data/fonts/` for identical PiP subscripts across OSes; updated `PHI_0 = 1.50 e⁻ / FP / 20 ms` (~`85%` 100 ms well); and captured next-generation biological & pipeline goals in `FUTURE_PLAN_V5.md`.

<a id="m-v42"></a>

---

### Milestone 14 — `1.49 NA` TIRF & `2D TIRF-SIM`, Large-Cell NumPy PSF, `RTHigh` Bokeh + `4K` & Overnight Runner

`v4.2` · `milestone` · *2026-11-23 01:30 UTC*

**Topics:** `Fluorescence & Camera Noise` · `Confocal, RL Deconv & OMX SIM` · `Blender / GPU` · `HUDs, PiPs & Framing`

**Goal:** Add evanescent-wave TIRF (`100 / 500 ms`) and `2D TIRF-SIM` (`9×25 / 9×100 ms` @ `32.5 nm/px`), replace the Act 8/9 transition with a seamless full-frame pure-NumPy PSF shrink into the `3×2` layout, support native `4K` (`3840×2160`), introduce tiered `EEVEE / RTLow / RTMed / RTHigh` presets plus an unattended overnight batch script (`render_overnight_all.py`), and polish every HUD, PiP, scale bar, and copyright badge.

> [!WARNING]
> **Three Key Diagnostic Fixes in v4.2:**
>
> - **Baseplate PiP Framing (`2.67×` Scale Fix):** Uninitialized `depsgraph` bounds in `_build_complex_hierarchy()` caused `pip_05_baseplate` to frame at empty margin before object transforms updated; inserting `depsgraph.update()` before bounding-sphere projection centered and enlarged the complex `2.67×` (`r_bound = 18.34 nm`).
> - **Razor-Sharp HUDs Under Heavy Optical Bokeh (`Scene_HUD`):** Applying `f/1.4` optical DOF directly to the main camera blurred HUD cards and copyright text; moving `Annotations_HUD*` into an isolated zero-DOF EEVEE `Scene_HUD` synced via `frame_change_pre` and `render_pre` handlers keeps HUD vector typography razor-sharp over heavy foreground/background bokeh.
> - **Why Cycles Motion Blur Was Removed from `RTHigh`:** Visual inspection of test renders caught cyan and green spiderweb streaks across ejected `Hcp` hexamers and cytoplasmic pools; because Cycles pairs Geometry Nodes instances by array index across subframes, instances culled or recycled by `Cutaway_PoleToPole` shift indices and streak across hundreds of nanometers. Removing motion blur eliminated 100% of streaks and accelerated per-frame Cycles rendering.

| ![v4.2 RTHigh polar flagellum with optical bokeh, smooth surfaces, and sharp HUD](./images/v42_fig16_rthigh_motor_f550.png) | ![v4.2 RTHigh sheath contraction with clean Hcp bokeh and raised HUD_04](./images/v42_fig17_rthigh_contraction_f2350.png) |
| --- | --- |
| `v42_fig16` (`f = 550`): `RTHigh` Cycles look-dev with all-molecule `SUBSURF`, Random Walk SSS, optical bokeh, zero streaks, and crisp `Polar Flagellum` + copyright HUD. | `v42_fig17` (`f = 2350`): Clean `RTHigh` contraction frame showing clean out-of-focus `Hcp` bokeh (motion-blur streaks eliminated) and raised `HUD_04`. |

| ![v4.2 redesigned 5-channel method HUD_05A](./images/v42_fig18_fluor_method_f3405.png) | ![v4.2 2D TIRF-SIM 9x100 ms finale](./images/v42_fig19_tirfsim_100ms_f7580.png) |
| --- | --- |
| `v42_fig18` (`f = 3405`): Redesigned `HUD_05A` with single-line subtitle, channel-colored complexes (`TssB, ClpV, TssG₆, TssM₁₀, TssA₁₂`), white monomer counts, and persistent copyright badge. | `v42_fig19` (`f = 7580`): Pure-NumPy `2D TIRF-SIM` (`9×100 ms, 1.49 NA, 32.5 nm/px`) isolating coverslip-proximal assemblies with consistent `200 nm` scalebar and darker non-merged `TssG` bar. |

<a id="m-v43"></a>

---

### Milestone 15 — Windows Crash Fix, Metric `k=0.013` DOF, `RTLow` `48`s, `EEVEE_HQ` & Split Workers

`v4.3` · `milestone` · *2026-11-24 08:20 UTC*

**Topics:** `Blender / GPU` · `HUDs, PiPs & Framing`

**Goal:** Resolve the Windows 11 `RTMed`/`RTHigh` animation crash before frame 1, recalibrate `RTHigh` thin-lens DOF bokeh for `1 BU = 1 nm` metric coordinates, eliminate `RTLow` Cycles denoiser flicker, introduce smoothed `EEVEE_HQ` without disturbing standard `EEVEE`, and split worker pools independently across EEVEE, Cycles, and pure-NumPy fluorescence.

> [!WARNING]
> **Three Key Diagnostic Root Fixes in v4.3:**
>
> - **Windows `BKE_view_layer_copy_data` (`0xC0000005`) Crash Fix:** Inspection of `T6SS_Animation.crash.txt` showed `setup_isolated_eevee_hud_scene()` created `Scene_HUD` with an unsynced view layer (`0` bases), segfaulting Windows `RE_RenderAnim` before frame 1 on both `RTMed` and `RTHigh`. Gated `Scene_HUD` creation strictly on `enable_dof` and explicitly updated every scene's view layers, frame, and depsgraph immediately upon creation.
> - **Metric-Scale Thin-Lens DOF Calibration (`DOF_BASE_K = 0.013`):** Because `scene.unit_settings.scale_length = 1e-9` (`1 BU = 1 nm`) while `Camera_Narrative` uses `lens = 45.0 mm`, Cycles computes aperture radius directly in nm (`R_ap = 0.0225 / aperture_fstop`), making nominal `f/1.4` only `0.016 nm` (`< 0.2 px` blur). Calibrated `configure_cinematic_dof()` across a 4-tier angular-aperture sweep to `k = 0.013` (midpoint between subtle `0.008` and balanced `0.018`, `aperture_fstop = 0.0225 / (k_eff * focus_distance)`), smoothly fading to `f/16.0` by frame `3380` before the Cycles→EEVEE seam.
> - **`RTLow` Flicker Bump (`16 → 48`s), `EEVEE_HQ` Preset & Independent Worker Pools:** Tripled `RTLow` Cycles samples (`48`s, `adaptive=0.025`, bounces `4/2/2/3/T24`, `8`s AO, `32`s PiPs); added `EEVEE_HQ` applying in-memory `high` `SUBSURF` across both main templates (`13` heroes + Ribosome lvl `2`, `15` pool lvl `1`) and lvl-`2` 3D PiPs while keeping standard `EEVEE` untouched; and added independent `--eevee-workers`, `--cycles-workers`, and `--fluor-workers` across all 14 batch call sites plus all 10 jobs in `render_overnight_all.py`.

| ![v4.3 EEVEE_HQ smoothed TssJLM portal at frame 1590](./images/v43_fig20_eevee_hq_portal_f1590.png) | ![v4.3 RTHigh calibrated k=0.013 optical DOF bokeh at frame 1590](./images/v43_fig21_rthigh_k013_portal_f1590.png) |
| --- | --- |
| `v43_fig20` (`f = 1590`): Native `EEVEE_HQ` (`24`s) with in-memory Catmull-Clark `SUBSURF` eliminating polygonal faceting across `TssJLM`, `TagX`, `TssBC`, and `70S` ribosomes. | `v43_fig21` (`f = 1590`): Cycles `RTHigh` with calibrated `k = 0.013` thin-lens bokeh (`f/0.008097` in `1 nm = 1 BU`), crisp portal focus, and automatic `Scene_HUD` handler sync. |

<a id="m-v44"></a>

---

### Milestone 16 — Tile 0 `3D model` Crossfade, Orange `TssG` Pill & Calm Narration Subtitles

`v4.4` · `milestone` · *2026-11-25 11:45 UTC*

**Topics:** `Blender / GPU` · `Fluorescence & Camera Noise` · `HUDs, PiPs & Framing`

**Goal:** Bake the translucent-IM `3D model` Tile 0 transition cleanly into the main movie pipeline with consistent orange `TssG` branding, and add relaxed-pace subtitles and narration scripts tailored for two distinct audiences.

> [!NOTE]
> **Key Additions in v4.4:**
>
> - **Production Tile 0 `“3D model”` Crossfade (`f = 3960..3990`) & Orange `TssG` Label:** Added `scripts/render_model3d_tile_worker.py` rendering semi-transparent distal `Inner_Plasma_Membrane` (`Y ≥ 0`) with uniform directional `SUN` shadows and Y-depth attenuation; updated `scripts/render_fluor_v4_worker.py`, `scripts/render_fluor_hud_assets.py`, `data/fluor_hud_assets*.npz`, and `scripts/render_parallel.py` (`--tile0-mode {model3d,merge}`) for a smooth `1.0 s` `Merge → 3D model` crossfade plus orange `TssG` (`#FF7A00`) HUD pills.
> - **Dual-Audience Calm Narration & Subtitles (`subtitles/`):** Timing-verified `.srt` subtitles and `_VO.txt` scripts tuned for unhurried delivery (~115–118 active WPM, 53–56 s natural breathing pauses) in both High-School (`394` words) and 3rd-Year BSc (`390` words) editions.

<a id="m-v45"></a>

---

### Milestone 17 — Dedicated `AGENTS.md` Specifications & Repository Hygiene

`v4.5` · `milestone` · *2026-11-30 20:05 UTC*

**Topics:** `Blender / GPU` · `Structural Biology`

**Goal:** Establish clear repository scope, reproducible engineering invariants, and dedicated AI coding agent documentation for the Blender + NumPy movie pipeline.

> [!NOTE]
> **Updates in v4.5:**
>
> - **Repository Agent Instructions ([`AGENTS.md`](../AGENTS.md)):** Documented metric `1 BU = 1 nm` invariants, heavy-atom 6-start sheath symmetry, calibrated `DOF_BASE_K = 0.013`, Windows `Scene_HUD` sync, WSL2 + Windows hybrid execution rules, and offline verification checks.
> - **Clean Scope & Portals:** Streamlined the repository strictly to the 3D molecular modeling and virtual live-cell microscopy movie pipeline, updating `README.md`, `index.html`, and this chronicle with zero dangling links.

<a id="m-v50"></a>

---

### Milestone 18 (Current Release) — Unified Monorepo, Blender `5.3`, `EEVEE_Cinema` Dual-GPU, New Year 2027 & sciCORE HPC

`v5.0` · `release` · *2026-12-31*

**Topics:** `Blender / GPU` · `Structural Biology` · `Physics & Diffusion` · `HUDs, PiPs & Framing`

**Goal:** Consolidate the **Full**, **Short** (flagellum-free), and **New Year 2027** animations into a single clean, zero-duplication Blender `5.3.0` repository with dual-GPU Vulkan `EEVEE_Cinema` rendering, uniform PG & Act 8 fixes, realistic SFX/GIF tooling, and production sciCORE HPC SLURM templates.

> [!NOTE]
> **Key Highlights in v5.0:**
>
> - **Unified `--variant {full,short}` Pipeline:** Shared `scripts/` and `data/` drive both Full (`1..7700`) and Short (`765..7700`, closed-pole patch via `animations/short/patch_short_no_flagellum.py`, Option 2 DOF & aligned PiP windows).
> - **`EEVEE_Cinema` & Dual-GPU Vulkan Pinning:** Added `EEVEE_Cinema` (`32`s, fast RT, DOF bokeh, EEVEE-matched PiPs) and `EEVEE_CinemaUltra` (`64`s, full RT, `12`s AO) — 7 presets total (`14` overnight jobs) with automatic Blender 5.3 Vulkan multi-GPU worker pinning (`--eevee-workers 4`).
> - **PG Continuity, `EXACT` Liner & `Act8_Liner_Fade v1`:** Fixed dark cutaway caps (`Cytoplasmic_Lining` Boolean → `EXACT`), prevented `TssJLM` pop-in (`Keep_Assembled_Rim = 1.0`), kept uniform `~5.5 nm` PG continuity around poles and portal, and eliminated Act 8 bright edge flashes (`Act8_Liner_Fade v1`).
> - **New Year 2027 Fireworks Edition (`animations/newyear_2027/`):** Cache-free `6.4 MB` `T6SS_NewYear_2027.blend` featuring 10 dorsal assemblies firing two staggered waves with dark Cycles sky, `v2` color-matched sheath flashes, `+1.0 s` willow cascade, pure-NumPy 48 kHz SFX synthesizer (`v1/v2/v3`), VSE audio muxer, and roundtrip-verified GIF89a encoder (`preview_2027_400p.gif`).
> - **sciCORE HPC SLURM Templates (`hpc/`):** `16× RTX 4090` array + finalize jobs cut 4K `RTHigh` wall time from `~12 h` (local 2× RTX PRO 6000) to `~1 h 25 m` + `~15 m` finalize, with `--mem=64G` OOM protection, QoS notes, and safe resume. Documented alongside all Windows workflows in [`docs/RENDERING_GUIDE.md`](./RENDERING_GUIDE.md).

| ![EEVEE_Cinema TssJLM portal at frame 1590](./images/v50_fig22_eevee_cinema_portal_f1590.png) | ![EEVEE_Cinema contracted sheaths and ClpV6 unfolding at frame 2350](./images/v50_fig23_eevee_cinema_contraction_f2350.png) |
| --- | --- |
| `v50_fig22` (`f = 1590`): `EEVEE_Cinema` with uniform PG, `TagX`, `TssJ₁₅L₁₀M₁₀` portal, DOF bokeh, and EEVEE-matched PiP. | `v50_fig23` (`f = 2350`): `EEVEE_Cinema` contracted sheaths, `ClpV₆` unfolding, raised `HUD_04`, and EEVEE-matched PiP. |

| ![New Year 2027 Wave 2 v2 sheath flashes at frame 346](./images/v50_fig24_newyear_2027_firing_v2_f346.png) | ![New Year 2027 finale at frame 630](./images/v50_fig25_newyear_2027_finale_f630.png) |
| --- | --- |
| `v50_fig24` (`f = 346`): New Year 2027 dark Cycles sky with Wave 2 yellow/cyan `v2` color-matched sheath fuse flashes illuminating cytoplasm. | `v50_fig25` (`f = 630`): `"HAPPY NEW YEAR"`, `"2027"`, `"Best wishes from the Basler Lab!"` above disassembling sheaths. |

| ![Short T6SS 27-frame 480p animated preview GIF](../animations/short/preview_t6ss_short_480p.gif) | ![New Year 2027 15-frame animated preview GIF](../animations/newyear_2027/preview_2027_400p.gif) |
|---|---|
| `preview_t6ss_short_480p.gif`: 27-frame (`854×480`, `25.1 s`, `4.00 MiB`) Short T6SS + 5-channel microscopy preview loop. | `preview_2027_400p.gif`: 15-frame (`712×400`, `0.75 MB`) chronological animated preview loop. |

<a id="sec-git"></a>

## Public Release Snapshot & GitHub Pages

This public repository is published as a clean single-commit **`v5.0`** snapshot; multi-gigabyte baked scenes, caches, renders, and movies (`T6SS_Animation.blend`, `animations/short/T6SS_Animation_Short.blend`, `*.blend1`, `*.mp4`, `*.wav`, `renders/`, `*_Standalone.html`) and regenerable binaries are excluded via `.gitignore`. All 18 historical development milestones (`v0.1 → v5.0`) are preserved visually above.

```bash
# Inspect the clean v5.0 release tag
cd /path/to/T6SS-3D-Animation
git log --oneline --decorate
git tag -l -n1
      
```

> [!NOTE]
> **GitHub Pages Ready:** Enable **Settings → Pages → Deploy from branch `main` / `(root)`** to host `index.html`, this interactive `Development_History.html` chronicle, and `T6SS_Technical_Report.html` directly on the web with zero broken links.

<a id="sec-attr"></a>

## Database & Scientific Attribution Notices

- **RCSB Protein Data Bank:** Experimental macromolecular coordinates (`5MXN, 3J9G, 6IXH, 6GIY, 4MTK, 4JIV, 6DJU, 4UQX, 6HS5, 4YBB, 8Z60, 8Z5N, 8Z5V, 8UOX, 8BRD, 8ZYV, 9GO6, 9N8M`) retrieved from [RCSB PDB](https://www.rcsb.org/) under the [RCSB PDB Usage Policy](https://www.rcsb.org/pages/usage-policy) (CC0 1.0 Public Domain Dedication).
- **Bundled Fonts:** `DejaVuSans*.ttf` ([`data/fonts/LICENSE_DejaVu.txt`](../data/fonts/LICENSE_DejaVu.txt), Bitstream Vera / DejaVu license) and `LiberationSerif-Italic.ttf` ([`data/fonts/OFL_Liberation.txt`](../data/fonts/OFL_Liberation.txt), SIL Open Font License 1.1).
- **AlphaFold Protein Structure Database:** Predicted models (`Q9KN45` TssM, `Q9KN50` TssL, `Q9KN52` TssJ reference model, `Q6F913` TagX) retrieved from [AlphaFold DB](https://alphafold.ebi.ac.uk/) (EMBL-EBI / Google DeepMind, CC BY 4.0); verify individual model usage terms at [alphafold.ebi.ac.uk](https://alphafold.ebi.ac.uk/).
- **UniProt Knowledgebase:** Sequence & locus mappings from [UniProt](https://www.uniprot.org/) ([CC BY 4.0](https://www.uniprot.org/help/license)).
- **Europe PMC Literature:** Proteomic & biophysical references (including Lin et al. 2019 *Nat. Commun.* 10:2584, `PMC6565705`, CC BY 4.0; Wang et al. 2017; Kudryashev et al. 2015; Rapisarda et al. 2019; Gan et al. 2008; Bellotto et al. 2022; Dey et al. 2006; Gustafsson et al. 2008) queried via [Europe PMC](https://europepmc.org/).

---

Developed with Google Antigravity by Marek Basler — [Biozentrum, University of Basel](https://www.biozentrum.unibas.ch/basler) · Code & documentation licensed under the [MIT License](../LICENSE).
