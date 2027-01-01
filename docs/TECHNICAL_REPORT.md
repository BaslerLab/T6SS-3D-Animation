> **Navigation:** [README](../README.md) · [Development History](./DEVELOPMENT_HISTORY.md) · [Rendering Guide](./RENDERING_GUIDE.md) · [sciCORE HPC Guide](../hpc/README.md) · *(Interactive HTML version: [`T6SS_Technical_Report.html`](../T6SS_Technical_Report.html))*

# T6SS-3D-Animation: Quantitative 3D Molecular Modeling & Virtual Live-Cell Microscopy of the Type 6 Secretion System (Technical Report, v5.0)

A quantitative, cryo-EM/cryo-ET/AlphaFold-scaled (`1 BU = 1 nm`) Blender 5.3 & pure-NumPy physics simulation (`7,700 frames • 256.7 s @ 30 fps • 1080p / 4K`) featuring full `TssJ₁₅L₁₀M₁₀` membrane complexes (`6IXH + AF`), IM-anchored `TagX` PG cleavage (`~34 nm` portal) across a uniform `5.5 nm` sacculus mesh, **`EEVEE_HQ` smoothing, `EEVEE_Cinema` / `EEVEE_CinemaUltra` dual-GPU Vulkan look-dev & tiered Cycles `RTMed/RTHigh` with metric-calibrated optical DOF bokeh (`k = 0.013`)**, **independent per-stage worker pools**, **8 rotating 3D molecular legend PiP panels**, unified `TssB/TssC/TssBC` nomenclature across **47 T6SS sites** with exact Lin et al. (2019) conservation, seamless **Large-Cell PSF transition**, and a **3×2 6-panel 5-channel first-principles fluorescence pipeline** spanning **12-bit Kinetix Widefield (20/100 ms)**, **1.49 NA TIRF (100/500 ms)**, **16-bit CrestOptics Spinning-Disk Confocal + 5-slice 3D RL Deconvolution**, **9-slice DeltaVision OMX Flex 2D/3D-SIM**, and **`2D TIRF-SIM` (9×25/9×100 ms)** driven by universal photon yield `PHI_0 = 1.50 e⁻/FP/20 ms` and true confined Brownian trajectories.

| Scale & Cell Envelope | Timeline & Output | Stoichiometry & Sites | Look-Dev Presets | Pure-NumPy Microscopy | Packaging & Blender |
| --- | --- | --- | --- | --- | --- |
| **0.84 × 2.35 μm • 5.5 nm PG** | **7,700 f (256.7 s) • 1080p / 4K** | **47 Sites • Lin et al. 5-Ch** | **7 Presets: EEVEE / Cinema / RT*** | **WF + TIRF + Confocal + SIM + TIRF-SIM** | **~5.5 GB PACKED • 9.6 MB Unbaked** |

<a id="sec1"></a>

## 1. Project Overview, Exported Video, Visual Gallery & v5.0 Timeline

Across v4 → v5.0, both structural cell biology and live-cell fluorescence simulation are modeled from first principles at `1 BU = 1 nm`. Structurally, **Act 1** introduces *Vibrio cholerae* (italic title, 3 concise biology facts); **Act 2** renders the `Polar Flagellum`; **Act 3A**, **Act 4**, and **Act 6** overlay **8 real rotating 3D molecular turntable PiPs** (`SCHEMA_VERSION = 4`, bundled `DejaVuSans` fonts, enlarged `2.67×` Baseplate PiP); **Act 3B** relocates its narrative banner to top-left; **Act 4** adds a stepwise two-stage basal zoom (`171 nm → 345 nm`) showing IM-anchored `PG Hydrolase` (`IM-anchored peptidase (similar to TagX)`, `AF Q6F913`) cleaving a `~34 nm` portal (`min_r 0.3 → 16.4 nm`) through an authentic uniform `5.5 nm` peptidoglycan meshwork before full **`TssJ₁₅L₁₀M₁₀`** (`6IXH` + AlphaFold `Q9KN45`/`Q9KN50`), **`TssEFGK` baseplate + `VgrG₃–PAAR`**, and **`TssBC` sheath + `TssA₁₂`** assembly; and **Act 6** zooms/shifts up so the full ~315 nm extruded needle remains inside frame with raised `HUD_04` (`Tube and Needle Ejection & ClpV₆ Disassembly`). All structural frames support 7 presets (`EEVEE`, `EEVEE_HQ` smoothed, `EEVEE_Cinema` / `EEVEE_CinemaUltra` dual-GPU Vulkan RT+DOF, `RTLow` `48`s, `RTMed`, and `RTHigh` with all-molecule `SUBSURF`, Random Walk SSS, Fresnel rim, Fog Glow, and metric-calibrated `k = 0.013` optical bokeh DOF paired with Windows ViewLayer-synced zero-DOF `Scene_HUD`), plus persistent bottom-right attribution (`© Marek Basler · Biozentrum, University of Basel · 2026`).

Starting at **`f = 3726`**, v4.2 replaces approximate Blender EEVEE AOV compositing with a seamless full-frame **Large-Cell NumPy PSF transition (`3726..3890`)** that shrinks into a **pure-NumPy, conservation-exact 3D photon simulator** across the **3×2 6-panel display** (`Merge`, `TssB`, `ClpV` / darker-bar non-merged `TssG`, `TssM`, `TssA`) driven directly by the **47-site biological timeline** (`data/v4_scene_timeline.json`). Every modality uses one universal photoelectron emission rate (`PHI_0 = 1.50 e⁻ / FP / 20 ms`), exact whole-cell Lin et al. (2019) copy-number conservation (`N_free = N_total - N_bound`), true 3D cytosolic & 2D inner-membrane confined Brownian walks, silent spectral PSFs (`sfGFP 488/515 nm` vs. `mScarlet 561/610 nm`), and physical sensor/optics simulation across **Kinetix 12-bit Widefield (20 & 100 ms)**, **1.49 NA TIRF (100 & 500 ms)**, **CrestOptics 16-bit Spinning-Disk Confocal Raw & 5-slice 3D RL Deconvolution**, **9-slice DeltaVision OMX Flex 2D-SIM & 3D-SIM**, and **`2D TIRF-SIM` (9×25 & 9×100 ms @ 32.5 nm/px)**.

![v4 Master Movie Preview Frame (Act 6, f=2215)](./images/v4_fig05_act6_zoomout_needle_f2215.png)

**Figure 0 (Master Movie Still, `f = 2215`):** Rendered MP4 outputs (`7,700 frames / 256.7 s @ 30 fps` in `1080p` and `4K` across `EEVEE/EEVEE_HQ/EEVEE_Cinema/EEVEE_CinemaUltra/RTLow/RTMed/RTHigh`) are excluded from GitHub due to file-size limits; regenerate locally via `scripts/render_parallel.py` or `scripts/render_overnight_all.py`.

### 1.1 v4 – v5.0 Visual Reference Gallery (Structural Look-Dev, PiPs & Pure-NumPy 5-Channel Microscopy)

| ![Full 6IXH+AlphaFold TssJ15L10M10 Membrane Complex and TagX PG cleavage cutaway](./images/v4_fig00_tssjlm_tagx_anatomy.png) | ![Act 1 Vibrio cholerae italic exterior card at frame 160](./images/v4_fig01_act1_facts_f160.png) |
| --- | --- |
| **Fig 0 (Anatomy Study):** Complete `~1.71 MDa` `TssJ₁₅L₁₀M₁₀` trans-envelope portal assembled from cryo-EM `6IXH` + AlphaFold `Q9KN45` (`TssM`) and `Q9KN50` (`TssL`) spanning OM → `5.5 nm` PG cleavage portal (hydrolase `TagX Q6F913`) → IM → `~22 nm` cytoplasmic hooks gripping the `6GIY` baseplate. | **Fig 1 (f = 160, Act 1 Exterior Facts):** Intact gray-OM *Vibrio cholerae* curved rod (`0.84 × 2.33 μm`) with top-left staggered card `HUD_00_Vibrio_Facts` (italic title *Vibrio cholerae*, subtitle *"Gram-negative pathogen"*, 3 concise biology facts). |

| ![Act 2 polar flagellar motor at 0.2 Hz 5x slow-motion frame 600](./images/v4_fig02_act2_motor_f600.png) | ![Act 3A cytoplasmic diffusion cutaway with top-left rotating 70S Ribosome PiP at frame 900](./images/v4_fig03a_act3a_diff_pip_f900.png) |
| --- | --- |
| **Fig 2 (f = 600, Act 2 `5×` Slow-Mo Polar Motor):** 28-part Na⁺-driven motor (`13 PomA₅PomB₂ + FliL₁₀` stators at `-6.8×` planetary gear ratio, `0.20 Hz / ~7,500×` slowed) paired with upper-left `HUD_01_Flagellum` and amber `5× SLOW MOTION` badge. | **Fig 3A (f = 900, Act 3A Diffusion + Rotating 3D PiP):** Pole-to-pole live cutaway pairing top-right `HUD_02A_Protein_Diffusion` (updated `15,500 TssBC`, `1,905 TssM`) with the top-left rotating `70S Ribosome (4YBB)` 3D turntable PiP clear of the cell. |

| ![Act 3B T6SS action card relocated to top-left corner at frame 1280](./images/v4_fig03b_act3b_topleft_f1280.png) | ![Act 4 ultra-close TagX peptidoglycan cleavage with rotating TagX PiP at frame 1505](./images/v4_fig04a_act4_tagx_pg_f1505.png) |
| --- | --- |
| **Fig 3B (f = 1280, Act 3B Relocated Top-Left HUD):** Focused T6SS polymerization view hiding the flagellum with `HUD_02B_T6SS_Action` cleanly anchored in the top-left corner and standardized `TssBC` terminology. | **Fig 4A (f = 1505, Act 4 Step 1 — TagX Cleaves 5.5 nm PG):** Stepwise Act 4 ultra-close zoom (`155 nm` span) capturing IM-anchored `TagX-like` hydrolases carving a ~34 nm portal (`min_r: 0.3 → 16.4 nm`) through the uniform `5.5 nm` `Peptidoglycan_Sacculus` meshwork alongside its rotating `AF Q6F913` PiP. |

| ![Act 4 ultra-close TssJ15L10M10 assembly through PG portal at frame 1585](./images/v4_fig04b_act4_tssjlm_f1585.png) | ![Act 4 baseplate TssEFGK and VgrG3-PAAR assembly with PiP at frame 1645](./images/v4_fig04c_act4_baseplate_f1645.png) |
| --- | --- |
| **Fig 4B (f = 1585, Act 4 Step 2 — Full `TssJ₁₅L₁₀M₁₀` Docking):** Magenta `TssJ₁₅L₁₀M₁₀` spans OM → PG cleavage hole → IM → cytoplasm while its rotating `1.7 MDa` 3D PiP sits cleanly at bottom-left, never obstructing Hero `Site_08`. | **Fig 4C (f = 1645, Act 4 Step 3 — Baseplate & `VgrG₃–PAAR`):** Six `TssEFGK` (`6GIY`) wedges clasp cytoplasmic `TssL/TssM_N` around the central `VgrG₃–PAAR` puncturing spike alongside `pip_05_baseplate`. |

| ![Act 4 zoomed out sheath and TssA12 cap elongation with PiP at frame 1770](./images/v4_fig04d_act4_sheath_zoomout_f1770.png) | ![Act 6 zoomed-out Hero Site_05 showing full extruded needle in frame at frame 2215](./images/v4_fig05_act6_zoomout_needle_f2215.png) |
| --- | --- |
| **Fig 4D (f = 1770, Act 4 Step 4 — Sheath Zoom-Out & `TssA₁₂`):** Camera smoothly widens to `345 nm` as the orange `TssA₁₂` dodecamer cap guides 6-start `TssBC` sheath & `Hcp₆` tube polymerization alongside `pip_06_tssa_hcp`. | **Fig 5 (f = 2215, Act 6 Unclipped Extruded Needle):** Widened `1,840 nm` Act 6 framing shifted upward so the entire extruded `~315 nm` `Hcp–VgrG–PAAR` projectile fits cleanly inside the viewport post-firing. |

| ![Act 6 ClpV6 unfolding contracted TssBC sheath with rotating ClpV6 PiP at frame 2600](./images/v4_fig06_act6_clpv_pip_f2600.png) | ![Act 8 early fluorescence transition and 5-channel method card at frame 3860](./images/v4_fig07_act8_transition_f3860.png) |
| --- | --- |
| **Fig 6 (f = 2600, Act 6 `ClpV₆` Recycling + Rotating PiP):** Compact `480×392 px` bottom-left rotating `ClpV₆ AAA+` turntable accompanies live unfolding of the contracted `3J9G` `TssBC` sheath alongside bottom-right `HUD_04`. | **Fig 7 (f = 3860, Act 8 Earlier Structural → Fluorescence Reveal):** Closed full-3D cell during early Act 8 transition (starts `1m 45s / f=3150`) showing `HUD_05A` (5-channel Lin et al. copy counts & confined diffusion summary). |

| ![Widefield Kinetix 12-bit 20 ms 3x2 6-panel simulation at frame 4880](./images/v4_fig08_wf_20ms_f4880.png) | ![Widefield Kinetix 12-bit 100 ms 3x2 6-panel simulation at frame 5260](./images/v4_fig09_wf_100ms_f5260.png) |
| --- | --- |
| **Fig 8 (f = 4880, Widefield Kinetix 12-bit • `20 ms` • `135 s (5×)`):** 3×2 pure-NumPy 6-panel view (`Merge, TssB, ClpV / TssG, TssM, TssA`) at `65 nm/px` (~12% well capacity): strong shot+read noise challenges dim `TssM`/`TssG`/`TssA` above diffusing background. | **Fig 9 (f = 5260, Widefield Kinetix 12-bit • `100 ms` • `198 s (5×)`):** 5× longer exposure (~65% well) boosts Poisson SNR and motion-blurs fast cytoplasmic diffusers into smoother haze, clarifying in-focus `TssG`, `TssA` & mid-plane `TssM` foci. |

| ![CrestOptics spinning-disk confocal raw 16-bit 100 ms at frame 5600](./images/v4_fig10_confocal_raw_f5600.png) | ![CrestOptics confocal 5-slice 3D Richardson-Lucy deconvolution at frame 5900](./images/v4_fig11_confocal_deconv_f5900.png) |
| --- | --- |
| **Fig 10 (f = 5600, CrestOptics Confocal Raw • `16-bit 100 ms 5× illum` • `255 s (5×)`):** `50 μm / 250 μm` spinning disk rejects out-of-focus Z planes (`5.20×` sectioning), sharply cutting cytoplasmic haze in all 5 channels inside Kinetix's `15,000 e⁻` well. | **Fig 11 (f = 5900, Confocal + 5-Slice 3D RL Deconvolution • `305 s (5×)`):** Boundary-normalized 3D Richardson–Lucy + TV deconvolution across `5 × 200 nm` Z planes tightens sheaths, isolates mid-plane `TssM` rims, and snaps `TssG`/`TssA` puncta into high-contrast relief. |

| ![OMX Flex Raw 3D-SIM 80 nm 10 ms illumination stripes at frame 6165](./images/v4_fig12_omx_raw_f6165.png) | ![OMX Flex 2D-SIM 40 nm reconstruction at frame 6560](./images/v4_fig13_omx_2dsim_f6560.png) |
| --- | --- |
| **Fig 12 (f = 6165, OMX Flex Raw 3D-SIM • `80 nm, 10 ms` • `349 s (5×)`):** Extended `10 s` raw structured illumination stage holding each grating angle/phase stripe for `20` video frames so 3-beam excitation patterns are clearly visible. | **Fig 13 (f = 6560, OMX Flex `2D-SIM` • `40 nm, ~100 nm XY` • `415 s (5×)`):** `3×3` Gustafsson Wiener 2D-SIM halves lateral FWHM to `~100 nm`, clearly resolving central parallel sheaths, `ClpV₆` remodeling, and mid-plane `TssM/G/A` clusters with realistic out-of-focus Z haze. |

| ![OMX Flex 9-slice 3D-SIM single mid-plane slice at frame 6910](./images/v4_fig14_omx_3dsim_mid_f6910.png) | ![OMX Flex 9-slice 3D-SIM 9x125 nm Z-MIP at frame 7140](./images/v4_fig15_omx_3dsim_mip_f7140.png) |
| --- | --- |
| **Fig 14 (f = 6910, OMX Flex 9-Slice `3D-SIM` Mid Slice • `473 s (5×)`):** True `9 × 125 nm` (`-500..+500 nm`) 3D-SIM axial sectioning eliminates the prior 7-slice boundary double-ring artifact on `TssM` (interior/rim `0.0379`, center `0.0000`), cleanly isolating the outer membrane ring. | **Fig 15 (f = 7140, OMX Flex 9-Slice `3D-SIM` Z-MIP):** Maximum intensity projection across all 9 reconstructed optical sections reveals full 3D depth of assembled sheaths, baseplate `TssG`, distal `TssA₁₂`, and mid-cell `TssM` foci. |

| ![v4.2 RTHigh polar flagellum with bokeh DOF, all-molecule SUBSURF and sharp HUD at frame 550](./images/v42_fig16_rthigh_motor_f550.png) | ![v4.2 RTHigh sheath contraction with clean Hcp bokeh at frame 2350](./images/v42_fig17_rthigh_contraction_f2350.png) |
| --- | --- |
| **Fig 16 (f = 550, v4.2 `RTHigh` Cycles Look-Dev + Bokeh):** All-molecule `SUBSURF`, Random Walk SSS, Disk lighting, optical bokeh DOF with isolated razor-sharp `Scene_HUD` (`Polar Flagellum` & copyright), and zero motion-blur streaking. | **Fig 17 (f = 2350, v4.2 `RTHigh` Contraction & Raised `HUD_04`):** Clean ejected `Hcp` bokeh at bottom-left without index-shift streaks alongside updated `Tube and Needle Ejection & ClpV₆ Disassembly` copy. |

| ![v4.2 redesigned 5-channel fluorescence method HUD at frame 3405](./images/v42_fig18_fluor_method_f3405.png) | ![v4.2 Pure-NumPy 2D TIRF-SIM 9x100 ms finale at frame 7580](./images/v42_fig19_tirfsim_100ms_f7580.png) |
| --- | --- |
| **Fig 18 (f = 3405, v4.2 Redesigned `HUD_05A`):** Single-line biophysical method subtitle, channel-colored complex names (`TssB, ClpV, TssG₆, TssM₁₀, TssA₁₂`), white monomer counts, and persistent copyright badge. | **Fig 19 (f = 7580, Act 13B `2D TIRF-SIM` `9×100 ms` Finale):** `1.49 NA` evanescent-wave SIM (`32.5 nm/px`, `~90 nm` XY) isolating coverslip-proximal assemblies, darker non-merged `TssG` bar, enlarged BL banner & `200 nm` scalebar. |

| ![v4.3 EEVEE_HQ smoothed TssJLM assembly portal at frame 1590](./images/v43_fig20_eevee_hq_portal_f1590.png) | ![v4.3 RTHigh calibrated k=0.013 optical DOF bokeh at frame 1590](./images/v43_fig21_rthigh_k013_portal_f1590.png) |
| --- | --- |
| **Fig 20 (f = 1590, v4.3 `EEVEE_HQ` Surface Smoothing):** Native `BLENDER_EEVEE` (`24`s) with in-memory Catmull-Clark `SUBSURF` (`13` heroes & `Mol_Ribosome_70S` lvl `2`, `15` pool templates lvl `1`) removing faceting while keeping standard `EEVEE` unchanged. | **Fig 21 (f = 1590, v4.3 `RTHigh` Metric DOF `k = 0.013`):** Cycles `RTHigh` with calibrated constant-angular-aperture bokeh (`f/0.008097` in `1 BU = 1 nm`), crisp `TssJ₁₅L₁₀M₁₀` & PG portal, and razor-sharp handler-synced `Scene_HUD`. |

#### `v5.0` Showcase (Unified Monorepo, `EEVEE_Cinema` & New Year 2027)

| ![EEVEE_Cinema TssJ15L10M10 portal, uniform PG, TagX and DOF bokeh at f=1590](./images/v50_fig22_eevee_cinema_portal_f1590.png) | ![EEVEE_Cinema contracted sheaths, ClpV6 unfolding and EEVEE-matched PiP at f=2350](./images/v50_fig23_eevee_cinema_contraction_f2350.png) |
|---|---|
| **`v50_fig22` (`f = 1590`, `EEVEE_Cinema` Portal):** Uniform `5.5 nm` PG, `TagX`, `TssJ₁₅L₁₀M₁₀`, optical bokeh DOF, and EEVEE-matched PiP. | **`v50_fig23` (`f = 2350`, `EEVEE_Cinema` Contraction):** Contracted sheaths, `ClpV₆` unfolding, raised `HUD_04`, and EEVEE-matched PiP. |

| ![New Year 2027 dark sky with Wave 2 yellow and cyan v2 sheath flashes at f=346](./images/v50_fig24_newyear_2027_firing_v2_f346.png) | ![New Year 2027 HAPPY NEW YEAR 2027 Best wishes from the Basler Lab finale at f=630](./images/v50_fig25_newyear_2027_finale_f630.png) |
|---|---|
| **`v50_fig24` (`f = 346`, New Year 2027 Firing):** Dark Cycles sky with Wave 2 yellow/cyan `v2` color-matched sheath fuse flashes illuminating cytoplasm. | **`v50_fig25` (`f = 630`, New Year 2027 Finale):** `"HAPPY NEW YEAR"`, `"2027"`, `"Best wishes from the Basler Lab!"` above disassembling sheaths. |

| ![Short T6SS 27-frame 480p animated preview GIF](../animations/short/preview_t6ss_short_480p.gif) | ![New Year 2027 15-frame chronological preview GIF](../animations/newyear_2027/preview_2027_400p.gif) |
|---|---|
| **`preview_t6ss_short_480p.gif`:** 27-frame (`854×480`, `25.1 s`, `4.00 MiB`) chronological preview of the T6SS Short animation (22 structural + 5 fluorescence microscopy modalities). | **`preview_2027_400p.gif`:** 15-frame (`712×400`, `0.75 MB`) chronological animated preview loop of the standalone cache-free `T6SS_NewYear_2027.blend` celebration edition. |

### 1.2 Multi-Act Choreography & 47-Site Live-Cell Schedule (7,700 Frames / 256.7 s)

| Act | Frames (Duration @ 30 fps) | Engine & Cadence | Camera / Display Layout | Overlays / Rotating 3D PiPs | Biophysical Narrative & Key Measurements |
| --- | --- | --- | --- | --- | --- |
| **Act 1** | `1 .. 425` (14.2 s) | EEVEE / Cycles 30 fps | Wide `7,800` → `3,350 nm` | `HUD_00_Vibrio_Facts` (TL, `25..215`) | Gray-OM exterior with italic *Vibrio cholerae* facts card; `Site_01..02` fire outdoors; cutaway sweeps `240..365`; `Site_03` fires at `392`. |
| **Act 2** | `425 .. 735` (10.3 s) | EEVEE / Cycles 30 fps | Polar Motor `285 nm` | `HUD_01` (TL, `480..735`) + amber `5× SLOW MOTION` (`458..758`) | 28-part Na⁺ motor slowed **`5×`** (`0.20 Hz`, `~7,500×`); `13 PomA₅B₂ + FliL₁₀` stators (`-6.8×`); 500× slowed Brownian motion (`0.445×`); title standardized to `Polar Flagellum`. |
| **Act 3A** | `735 .. 1085` (11.7 s) | EEVEE / Cycles + PiP | Wide Cutaway `3,450 nm` | `HUD_02A` (TR, `805..1085`) + `pip_01_ribosome` (`820..945`), `pip_02_tssbc_ext` (`945..1075`) | Return to `1.0×` base; top-left rotating `70S` & `TssBC` PiPs sit in open water; conserved `15,500 TssBC` & `1,905 TssM` pools. |
| **Act 3B** | `1085 .. 1415` (11.0 s) | EEVEE / Cycles 30 fps | T6SS Zoom `2,180 nm` | `HUD_02B_T6SS_Action` (TL, `1125..1405`) | Hides flagellum; spotlights actively elongating 6-start `TssBC` sheaths alongside top-left mode-of-action card. |
| **Act 4** | `1415 .. 1835` (14.0 s) | EEVEE / Cycles + PiPs | `Site_08` `171 nm` → `345 nm` | `HUD_03` (TL, `1465..1835`) + `pip_03..06` (BL, `1465..1830`) | `171 nm` close-up of **PG Hydrolase** (`AF Q6F913`, `~34 nm` PG portal) → `TssJ₁₅L₁₀M₁₀` (`1.0 s` init) → enlarged `2.67×` Baseplate PiP → zoom-out to `345 nm` for `TssBC`/`TssA₁₂`. |
| **Act 5** | `1835 .. 2005` (5.7 s) | EEVEE / Cycles 30 fps | Centered `3,350 nm` | — | Full-chord lateral sheaths spanning opposite IM (`4.76 nm` clearance); anterior pole `Site_06` fires at `1890`. |
| **Act 6** | `2005 .. 2885` (29.3 s) | EEVEE / Cycles + PiPs | `Site_05` `1,840 nm` (shifted up) | Raised `HUD_04` (BR, `2075..2885`) + `HUD_SlowMo_Contraction` + `pip_07..08` (`2230..2860`) | Zoomed-out `Site_05` keeps full ~315 nm needle unclipped; `75 f` (`2.5 s`) `5,000×` wave (`2120..2195`); `111 ClpV₆` unfolding hold; `Sheath shrinks to 57% in less than 1 ms`. |
| **Act 7** | `2885 .. 3150` (8.8 s) | EEVEE / Cycles 30 fps | Centered `3,350 nm` | — | Open-cell post-hold firing: back-wall `Site_07` (`2915`) and `Site_08` (`3000`, `313.6 nm` stroke). |
| **Act 8** | `3150 .. 3770` (20.7 s) | Cycles → EEVEE seam @ `3420` → EEVEE/NumPy fade | Closed Cell `3,350 nm` | Redesigned `HUD_05A_Fluor_Method` (TL, `3320..3725`) | Early glow reveal (`3150..3340`), `Act8_Liner_Fade v1` lights out + cosine Cycles→EEVEE seam (`3391..3420`), re-close (`3380..3620`), sharp emitters (`3620..3725`), cross-fade to Large-Cell NumPy PSF (`3726..3770`). |
| **Act 9** | `3771 .. 3890` (4.0 s) | **Pure NumPy 30 fps** | Large-Cell WF (`3350 nm`) → Shrink to `3×2` | `HUD_05_Fluorescence` (`TssB, ClpV, TssM, TssA`) + clock + `200 nm` bar | Noiseless full-cell 3D WF PSF (`3771..3860`) seamlessly shrinks over `30` frames (`3861..3890`) into the `Merge` tile of the `3×2` grid. |
| **Act 10A** | `3891 .. 4250` (12.0 s) | **Pure NumPy 30 fps** (`16.25 nm` + 15f ramp) | `3×2` 6-panel (`2795 nm`) | `base_3x2` tiles (darker `TssG` bar) + clock + `200 nm` bar | Tile 0 `Merge → 3D model` crossfade (`3960..3990`), unpixelated `16.25 nm` noiseless 3D WF PSF (`3891..4235`) & `15`-frame pixelation/noise ramp (`4236..4250`). |
| **Act 10B** | `4251 .. 4622` (12.4 s) | **NumPy 1 Hz** (6-f hold) | `3×2` (`65 nm/px`) | Enlarged BL Banner: `Wide-field - Kinetix sCMOS - 20ms` | 12-bit Kinetix WF at `20 ms` (`~17%` well; `TssG 10×/0.333×, TssA 4×/0.333×, TssM 1×/0.35×`). |
| **Act 10C** | `4623 .. 4994` (12.4 s) | **NumPy 1 Hz** (6-f hold) | `3×2` (`65 nm/px`) | Banner: `Wide-field - Kinetix sCMOS - 100ms` | `100 ms` 12-bit WF (`~85%` well): `5×` photon yield reduces Poisson shot noise & blurs free cytosolic diffusers over 5× longer walk. |
| **Act 10D** | `4995 .. 5216` (7.4 s) | **NumPy 1 Hz** (6-f hold) | `3×2` (`65 nm/px`) | Banner: `TIRF - Kinetix 16-bit - 100ms` | `100×/1.49 NA` evanescent TIRF (`d_p = 100 nm @ 488 nm`, `y_focus = -385 nm`, `4×` illum, `15,000 e⁻` well) highlighting coverslip-proximal assemblies. |
| **Act 10E** | `5217 .. 5444` (7.6 s) | **NumPy 1 Hz** (6-f hold) | `3×2` (`65 nm/px`) | Banner: `TIRF - Kinetix 16-bit - 500ms` | `500 ms` 16-bit TIRF with matched `100/500` linear LUT scaling, cutting shot/read noise on coverslip-proximal baseplates & sheaths. |
| **Act 11A** | `5445 .. 5744` (10.0 s) | **NumPy 1 Hz** (6-f hold) | `3×2` (`65 nm/px`) | Banner: `Spinning-disk confocal - CrestOptics - 100ms` | 16-bit Kinetix (`15,000 e⁻` well) with `50 μm / 250 μm` spinning-disk pinhole rejection & `TssG 5×, TssA 2×, TssM 1×/0.5×`. |
| **Act 11B** | `5745 .. 6044` (10.0 s) | **NumPy 1 Hz** (6-f hold) | `3×2` (`65 nm/px`) | Banner: `Confocal + 3D deconvolution - 5 Z-stacks` | Boundary-normalized 3D Richardson–Lucy + TV deconvolution across `5 × 200 nm` Z slices with `≥2` in-focus mid-plane `TssM` foci. |
| **Act 12A** | `6045 .. 6344` (10.0 s) | **NumPy 1 Hz** + `20 f` stripe | `3×2` (`80 nm/px`) | Banner: `OMX Flex - Raw 3D-SIM` | Extended `10 s` raw SIM reveal: each of the 15 structured illumination stripes (`3 angles × 5 phases`) holds cleanly for `20 frames`. |
| **Act 12B** | `6345 .. 6794` (15.0 s) | **NumPy 1 Hz** (9-f walk) | `3×2` (`40 nm/px`) | Banner: `OMX Flex - 2D-SIM` | `~100 nm` XY super-resolution with `TssG 10×`, `TssA 4×`, `TssM 5×/0.5×`; mid-plane assemblies & `1`-f snaps stay crisp against un-sectioned Z haze. |
| **Act 12C** | `6795 .. 7022` (7.6 s) | **NumPy 1 Hz** (135-f walk) | `3×2` (`40 nm/px`) | Banner: `OMX Flex - 3D-SIM (Mid Slice)` | **9-slice** (`-500..+500 nm`) 3D-SIM isolates `y=0` optical plane with zero interior double-ring artifact on the `TssM` outer rim. |
| **Act 12D** | `7023 .. 7250` (7.6 s) | **NumPy 1 Hz** (135-f walk) | `3×2` (`40 nm/px`) | Banner: `OMX Flex - 3D-SIM (Z-MIP)` | Z-MIP across all `9 × 125 nm` reconstructed planes captures full cell-depth `TssB`, `ClpV₆`, `TssG`, `TssM`, & `TssA` dynamics. |
| **Act 13A** | `7251 .. 7472` (7.4 s) | **NumPy 1 Hz** (9-f walk) | `3×2` (`32.5 nm/px`) | Banner: `2D TIRF-SIM - 9x25ms` | True sequential 9-frame (`3 angles × 3 phases`) Brownian walk under `1.49 NA` TIRF reconstructed via Gustafsson `3×3` Wiener deconvolution (`~90 nm` XY). |
| **Act 13B** | `7473 .. 7700` (7.6 s) | **NumPy 1 Hz** (9-f walk) | `3×2` (`32.5 nm/px`) | Banner: `2D TIRF-SIM - 9x100ms` | High-SNR `9×100 ms` `2D TIRF-SIM` finale with matched exposure-scaled LUTs, resolving coverslip-proximal baseplate `TssG`, sheath `TssB`, `ClpV₆`, and `TssM`. |

> [!TIP]
> **47-Site Choreography Guarantee (`data/v4_scene_timeline.json`):** `Site_01..09` occupy open-cell structural Acts 1–7 (with Hero `Site_05` at `s=-80 nm, ψ=265°, 198 rings` and Hero `Site_08` at `s=+240 nm, ψ=266°, 197 rings` including dynamic `TagX` PG cleavage). `Site_10..47` (`fluor_only = True`) tile Acts 8–13B through `bio = 21,780` (`f=7700`), rigorously maintaining **3–6 simultaneous active assemblies** across all fluorescence windows, **at least 2–3 in-focus mid-plane (`|y| ≤ 35 nm`, `ψ ∈ {90°, 270°}`) `TssM` complexes** in WF/Confocal/OMX windows, AND **coverslip-proximal (`|y + 385| ≤ 90 nm`)** active structures in TIRF / 2D TIRF-SIM windows. All microscopy contractions snap in `Dur_Con = 0.01` bio-frames (1 video frame).

<a id="sec2"></a>

## 2. Scientific Literature, Cryo-EM/AlphaFold Structures & Quantitative Proteomics

### 2.1 Macromolecular Structures (RCSB PDB Cryo-EM/X-Ray + AlphaFold Models)

Every template mesh is built directly from atomic coordinates at `1 BU = 1 nm` in `scripts/inspect_and_build_pdb_meshes.py` (`data/pdb_templates.blend`, `data/pdb_metrics.json`). Where full experimental structures lacked flexible periplasmic/cytoplasmic domains or peptidase geometry, experimental cores were combined with published **AlphaFold DB** models (**never re-folded locally**) matching cryo-ET tomogram spans:

| Source IDs | Complex / Role | MW / Stoichiometry | Extracted Span (nm) | Tri Faces (Act / Pool) | Biological & Structural Grounding |
| --- | --- | --- | --- | --- | --- |
| [`5MXN`](https://www.rcsb.org/structure/5MXN) | Extended `TssBC` sheath + `Hcp₆` tube (*V. cholerae*) | `TssBC` 71.0 kDa; `Hcp₆` 113.3 kDa | `TssBC` 9.61×10.19×10.80; `Hcp₆` 8.96×5.47×8.93 | 1,228 / 314; `Hcp₆` 644 / 370 | Wang et al. (*Nat. Microbiol.* 2017): 6-start RH helix (`r=7.318 nm`, `OD=23.68 nm`, `ID=7.78 nm`, `rise=3.78 nm`, `+23.5°/ring`); middle ring sliced & flipped (`ΔY=-3.466 nm` toward baseplate). |
| [`3J9G`](https://www.rcsb.org/structure/3J9G) | Contracted `TssBC` sheath (*V. cholerae*) | Heterodimer 71.0 kDa | 9.13×10.77×8.89 (`OD=26.96`, `ID=10.23 nm`) | 1,225 / 319 | Kudryashev et al. (*Cell* 2015): `3J9G` core + grafted `5MXN` Domain 3 (`-42°` hinge, `auth_seq_id` Kabsch `RMSD=0.139 nm`, `r=9.155 nm`, `rise=2.18 nm`, `+29.4°/ring`). |
| [`6IXH`](https://www.rcsb.org/structure/6IXH) + [`AF-Q9KN45`](https://alphafold.ebi.ac.uk/entry/Q9KN45) + [`AF-Q9KN50`](https://alphafold.ebi.ac.uk/entry/Q9KN50) | Full `TssJ₁₅L₁₀M₁₀` trans-envelope complex | **`~1,710 kDa`** (5 protomers × `342 kDa`; `15 J : 10 L : 10 M`) | Full: **24.34×38.40×24.78** (`y=2.6..40.05 nm`) | Protomer 1,123 / 458; Full 2,437; Monomer 302 | Rapisarda et al. (*EMBO J.* 2019 `6IXH`) + AlphaFold full-length *V. cholerae* `TssM (Q9KN45)` (periplasmic arches + 3× TM + `TssM_N`) & `TssL (Q9KN50)` (`TM + ~22 nm` cytoplasmic hook ring). Bridges OM → PG → IM → baseplate cleanly. |
| [`AF-Q6F913`](https://alphafold.ebi.ac.uk/entry/Q6F913) | `TagX-like` IM-anchored PG hydrolase | `33.8 kDa` monomer | 5.14×18.61×5.03 (`y=15.58..33.5 nm`) | 884 / 323 | Weber et al. (2016) VanY/M15C L,D-endopeptidase (*Acinetobacter* TagX structural analog in Act 4): cleaves ~34 nm local portal hole through uniform `5.5 nm` PG mesh before complex docking. |
| [`6GIY`](https://www.rcsb.org/structure/6GIY) | Baseplate wedge (`TssE₁F₂G₁K₃`) | `C₆` hexamer `2,840 kDa`; wedge `473.3 kDa` | Ring 35.04×18.74×34.56 (`y=35.0..53.2 nm`) | Wedge 712 / 335; Full 1,177 | Cherrak et al. / Nazarov et al. (2018): 6 wedges clasp cytoplasmic `TssL/M_N` around `VgrG–PAAR` and scatter rapidly upon firing. |
| [`4MTK`](https://www.rcsb.org/structure/4MTK) + [`4JIV`](https://www.rcsb.org/structure/4JIV) | `VgrG₁` trimer + `VCA0105` PAAR spike | `225.4 kDa` | 8.52×21.62×8.11 (`y=32.26..53.0 nm`) | 1,075 / 518 | Shneider et al. (*Nature* 2013): central puncturing tip riding extracellularly locked atop Hcp Fragment 0. |
| [`6DJU`](https://www.rcsb.org/structure/6DJU) + [`4UQX`](https://www.rcsb.org/structure/4UQX) | `ClpV₆` AAA+ ATPase + N-domain | Hexamer `570.0 kDa` | 17.04×11.71×15.92 | 1,168 / 515 | Unfolds contracted `TssC` subunits (Pietrosiuk / Gates); binds ~108–111 hexamers/sheath (`18.69 nm` spacing) without degradation. |
| [`6HS5`](https://www.rcsb.org/structure/6HS5) | `TssA₁₂` distal cap star complex | Dodecamer `370.0 kDa` | 30.31×5.72×27.91 | 1,021 / 533 | Dix / Schneider et al. (*Nat. Commun.* 2019): 6 outer star arms clasp distal sheath tip during polymerization; disperses upon firing. |
| [`4YBB`](https://www.rcsb.org/structure/4YBB) | 70S Ribosome cytoplasmic crowders | `2,300 kDa` | 22.10×25.42×27.74 | 2,053 | Noeske et al. (*NSMB* 2015): asymmetric two-tone crowders (`1,800` copies, glassy `D=0.04 μm²/s`). |

### 2.2 Realistic 5.5 nm Peptidoglycan Architecture & Exact Lin et al. (2019) Proteomics

Auditing Gram-negative cryo-ET measurements (Gan, Chen & Jensen, *PNAS* 2008): real sacculi feature circumferential ~1 nm glycan strands bridged at ~2–5 nm intervals (effective pore diameter `~4–7 nm`, strictly impermeable to the ~22 nm T6SS membrane complex). In v5.0, the entire pole-to-pole peptidoglycan sacculus at `y = PG_DEPTH = 16.8 nm` uses a single continuous **uniform `5.5 nm` cryo-ET resolution meshwork** (`Peptidoglycan_Sacculus` with dynamic `PG_Site08_Cleavage_GN`: `972,343` evaluated faces intact → `971,893` faces cleaved, opening `min_r: 0.3 → 16.4 nm`, `~34 nm` portal) actively severed by `TagX` in Act 4 before `TssJ₁₅L₁₀M₁₀` insertion.

All 5 fluorescence channels (and all Blender structural pools) now use the exact targeted proteomics copy numbers reported by **Lin, Lezan, Schmidt & Basler (*Nat. Commun.* 2019, `PMC6565705`)** for *Vibrio cholerae* strain 2740-80 (`data/lin2019_abundances.json`):

| Channel / Protein | UniProt & Locus | Lin et al. (2019) Whole-Cell Copies | Oligomerization State | Hydrodynamic `D` (μm²/s @ 37 °C) | Bound Count per Complex | Fluorescence & Conservation Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **`TssB` / `TssBC`** (Sheath) | `Q9KN58` (`VCA0107`) | **`25,318`** (Blender pool `15,500` `TssC`-limited dimers) | Heterodimer (71 kDa) | `3.80` (cyto 3D, sfGFP dimer) | `6 × N_rings` (~1,100–1,188) | Full `25,318` FPs modeled in NumPy (`PHI_0=1.50`, sfGFP 488/515 nm). |
| **`ClpV`** (AAA+ ATPase) | `Q9KN49` (`VCA0116`) | **`3,164`** (**`527`** `ClpV₆` hexamers) | Hexamer (570 kDa) | `1.20` (cyto 3D, hexamer walkers) | `~48–111` hexamers (`288–666` FPs) | Diffuses as 6-FP hexamers; mScarlet 561/610 nm; unfolds contracted sheaths. |
| **`TssM`** (Membrane Complex) | `Q9KN45` (`VCA0120`) | **`1,905`** (`~190` potential 10-mer rings) | 2D Inner Membrane | `0.050` (2D curved IM) | **`10`** copies per docked complex | 2D Brownian walk at `IM_DEPTH=27.5 nm`; sfGFP 488/515 nm; ≥2 mid-plane foci/window. |
| **`TssG`** (Baseplate Wedge) | `Q9KN54` (`VCA0111`) | **`154`** (`~25` potential 6-wedge baseplates) | `TssEFGK` (473 kDa) | `1.50` (cyto 3D) | **`6`** copies per baseplate | Low-copy bottleneck component; rapid cytosolic diffusion until docking; darker indicator bar in `3×2`. |
| **`TssA`** (Distal Cap) | `Q9KN46` (`VCA0119`) | **`455`** (**`38`** `TssA₁₂` dodecamers) | Dodecamer (370 kDa) | `1.15` (cyto 3D, 12-mer walkers) | **`12`** copies per growing tip | Diffuses as 12-FP oligomers (explains zero spurious stationary cytoplasmic dots!). |
| Structural Pools (Acts 1–8) | `H9L4Q3, Q9KNE7, Q9KN42, Q6F913, 4YBB` | `2,320 Hcp₆`, `96 VgrG–PAAR`, `340 TagX`, `1,800 70S` | Oligomers / monomers | `0.04..3.45` (`100×` slowed in Blender) | Exact `N_free + N_bound == N_tot` | Non-fluorescent structures cleanly culled via `hide_render=True` for `f ≥ 3435`. |

<a id="sec3"></a>

## 3. Biophysical Kinematics, Brownian Motion & Pure-NumPy Live-Cell Fluorescence Pipeline

```mermaid
flowchart LR
  S1["1. Structural Assembly & PG<br/>TagX (Q6F913) cleaves ~34 nm portal<br/>Full TssJ15L10M10 (6IXH + AF)<br/>6GIY Baseplate + VgrG-PAAR<br/>TssBC (5MXN -> 3J9G) + TssA12<br/>ClpV6 unfolds contracted sheath<br/>v4_scene_timeline.json (47 sites)<br/>+ 8 Rotating 3D PiPs (f=820..2860)"]
  S2["2. Discrete Photon Physics (NumPy)<br/>PHI_0 = 1.50 e- / FP / 20 ms<br/>(identical bound & free emitters)<br/>Lin et al. conservation (0.000% err)<br/>Confined 3D/2D Brownian walk<br/>ClpV6 & TssA12 move as oligomers<br/>Trilinear voxel splat (5 channels)<br/>488/515 nm (sfGFP) & 561/610 nm"]
  S3["3. Forward Optics & Sensor<br/>WF Kinetix 12-bit (20 & 100 ms)<br/>TIRF Kinetix 16-bit (100 & 500 ms)<br/>CrestOptics Confocal + 3D RL-TV<br/>OMX 9-Slice 2D/3D-SIM<br/>2D TIRF-SIM (9x25 / 9x100 ms)<br/>Poisson shot + read + dark + ADC"]
  S4["4. 3x2 LUT & HUD<br/>Fixed calibrated scales<br/>(wf_20ms = wf_100ms / 5)<br/>Uniform linear disp_mult<br/>Pixel-registered Merge<br/>+ 5 grayscale channels<br/>Pre-rendered HUD + clock + 200 nm"]
  S1 --> S2 --> S3 --> S4
```

### 3.1 Multi-Rate Contraction Soliton & Cellular Rheology

Sheath polymerization (`660–690` bio-frames), `15.0`-frame open-cell contraction soliton (`5,000×` slowed across `75` frames on Hero `Site_05`; `1,000×` on other open sites; **`0.01` bio-frames = `1`-frame real-time snap** in all live-cell fluorescence acts), extruded 4-fragment `Hcp₆` + `VgrG₃–PAAR` rotary ejection, and `ClpV₆` unfolding run on the 5-ramp `C¹` `GN_Bio_Clock` (`bio_clock_ramps = ((450,30,-0.8), (735,30,+0.8), (2085,20,-0.8), (2200,20,+0.8), (3950,300,+4.0))`), advancing bio-time from `3,406` at `f = 3726` to `21,780` at `f = 7700` (`591 s` displayed at `f = 7580`).

<a id="sec32"></a>

### 3.2 How v4.2 Calculates & Renders Fluorescence (Pure-NumPy First-Principles Pipeline)

In earlier prototypes, fluorescence frames (`3726+`) were rendered via Blender EEVEE Shader AOVs with `0 ms` frozen particle snapshots and continuous Gaussian sensor noise approximations. **Version 4.2 replaces Blender EEVEE completely for `f = 3726..7700`** (starting cleanly with the Large-Cell PSF fade/shrink) using five pure-NumPy physics and optics engines (`simulate_fluor_physics.py`, `simulate_tirf.py`, `simulate_confocal.py`, `reconstruct_sim.py`, and `render_fluor_v4_worker.py`) paired with `1080p` and `4K` Blender-matched HUD vector sprites (`render_fluor_hud_assets.py`):

- **Single Universal Photon Yield & Exact Lin et al. Conservation (`simulate_fluor_physics.py`):** Every fluorophore—whether freely diffusing in cytoplasm/membrane or bound in a T6SS complex—emits with **zero artificial bound-vs-free modifiers** from one physical constant: Whole-cell abundances are conserved strictly per frame: for each channel, `collect_bound_fluorophores_from_timeline(bio_frame, timeline)` places exact 3D tag coordinates on all active sites (`TssM`: 2×5 rings @ `32.5/38.5 nm`, `r=8.5 nm`; `TssG`: 6 baseplate subunits @ `44.1 nm, r=11.4 nm`; `TssB`: 6-start sheath rings @ `53+k·rise`; `TssA`: distal 12-mer cap; `ClpV`: 6-FP hexamers around contracted sheaths), and the remaining **`N_free = N_total - N_bound`** molecules enter the diffusing pool (verified **`0.000%` photon error** across all 5 channels and all 9 timeline checkpoints).
  ```text
  photons_per_FP(ch) = PHI_0_PER_FP_20MS * (t_base_s / 0.020) * exp_mult[ch] * illum_mult    # PHI_0_PER_FP_20MS = 1.50 e- / FP / 20 ms
  ```
- **True Confined 3D/2D Brownian Integration During Camera Exposures (Why TssA/ClpV Don't Freeze Into Dots):** During an exposure of physical duration `t_diff_s = t_base_s * exp_mult[ch] * n_diff_frames` (where `n_diff_frames = 1` for single WF/TIRF/Confocal frames, `9` for `2D-SIM` and `2D TIRF-SIM` raw sequences, and `135` for 9-slice 3D-SIM stacks), free proteins do **not** remain frozen at `0 ms`:
  - *Free cytoplasmic monomers & oligomers* (`TssBC` `3.80`, `TssG` `1.50`, `ClpV₆` `1.20`, `TssA₁₂` `1.15 μm²/s` at 37 °C with FP tags) are initialized by detailed-balance volume acceptance (eliminating curved-pole pileup—verified `pole/trunk = 0.99×` at `1.35 s`) and execute confined 3D rejection-reflecting Brownian steps inside `is_inside_cyto()`. **Crucially, `ClpV₆` (6 FPs) and `TssA₁₂` (12 FPs) walk as intact hydrodynamic oligomers** rather than independent single fluorophores, depositing their integrated path weight via trilinear splatting (`splat_trilinear`). Across a `40 ms` (WF20 × `2×`) or `200 ms` (WF100 × `2×`) walk + optical PSF, `TssA₁₂` blurs smoothly into a gentle cytosolic haze (`max/med = 1.72× @ 40 ms`, `1.66× @ 200 ms`), matching live-cell imaging without spurious bright dots!
  - *Free `TssM` membrane proteins* (`D = 0.050 μm²/s`) execute 2D geodesic Brownian walks in intrinsic curved inner-membrane coordinates `(s, ψ)` at `IM_DEPTH = 27.5 nm` (verified geodesic MSD/(4Dt) = `1.004`, `pole/mid = 0.983`).
- **Silent Wavelength-Accurate Optics (`sfGFP` vs. `mScarlet`):** Without changing display false colors, all PSF/OTF diffraction calculations treat **`TssB, TssM, TssG, TssA` as sfGFP (488/515 nm)** for realistic brightness/photostability of low-copy complexes, and **`ClpV` as mScarlet/mCherry (561/610 nm)**.
- **Large-Cell Transition, 3D Widefield PSF, Pixelation Ramp & Kinetix 12-Bit Sensor (`3726..4994`):** Frames `3726..3770` cross-fade from EEVEE to a noiseless `16.25 nm` full-cell 3D WF PSF (`3771..3860`, `3350 nm` FOV) that smoothly shrinks over `3861..3890` into the `Merge` tile of the `3×2` panel, followed by Act 10A noiseless 6-panel WF (`3891..4235`) and a `15`-frame pixelation & noise ramp (`4236..4250`: `16.25 → 32.5 → 65 nm`) into 1 Hz Kinetix 12-bit widefield (`1,000 e⁻` well, discrete `Poisson(μ) + Normal(0, σ_r)`): at `20 ms` (`4251..4622`) extended sheaths peak at `169.6 e⁻` (~**17.0% well**), rising 5× at `100 ms` (`4623..4994`) to `848.0 e⁻` (~**84.8% well**).
- **Exact Exposure & Linear Display LUT Calibration (No Arbitrary Visibility Weights):** Physical camera exposures and linear display LUT ceilings (`data/v4_fluor_scales.json`, with paired exposure scaling such as `wf_20ms == wf_100ms / 5.0`, `tirf_100ms == tirf_500ms / 5.0`, and `tirf_sim_25ms == tirf_sim_100ms / 4.0`) apply identically to both grayscale panels and the `Merge` RGB composite:

| Modality (Frames / Cadence) | Physical Exposure & Camera | `ExpMult` (`TssB, ClpV, TssM, TssG, TssA`) | `DispMult` (Contrast LUT) | Calibrated Scale Ceilings (`e⁻`/px or rec units) |
| --- | --- | --- | --- | --- |
| **Act 10A WF 16.25 nm** (`3891..4235`, 30 fps) | 20 ms, noiseless 3D WF PSF | `1, 1, 1, 10, 4` | `0.8, 0.8, 0.35, 0.333, 0.333` | `10.90, 1.15, 0.52, 0.72, 0.99` (fine) |
| **WF Kinetix 20 ms** (`4251..4622`, 1 Hz) | 20 ms, 12-bit, 65 nm, 1k well | `1, 1, 1, 10, 4` | `0.8, 0.8, 0.35, 0.333, 0.333` | `195.58, 40.37, 10.20, 12.17, 14.47` (`1/5` of 100 ms) |
| **WF Kinetix 100 ms** (`4623..4994`, 1 Hz) | 100 ms, 12-bit, 65 nm, 1k well | `1, 1, 1, 10, 4` | `0.8, 0.8, 0.35, 0.333, 0.333` | `977.92, 201.83, 50.99, 60.87, 72.36` |
| **TIRF 100 ms** (`4995..5216`, 1 Hz) | 100 ms, 1.49 NA, 4× illum, 16-bit | `1, 1, 1, 5, 2` | `0.8, 0.8, 0.85, 0.85, 0.55` | `411.49, 175.37, 47.03, 53.60, 32.89` (`1/5` of 500 ms) |
| **TIRF 500 ms** (`5217..5444`, 1 Hz) | 500 ms, 1.49 NA, 4× illum, 16-bit | `1, 1, 1, 5, 2` | `0.8, 0.8, 0.85, 0.85, 0.55` | `2057.46, 876.87, 235.16, 268.02, 164.47` |
| **Confocal Raw** (`5445..5744`, 1 Hz) | 100 ms, 5× illum, 16-bit (15k well) | `1, 1, 1, 5, 2` | `0.8, 0.8, 0.5, 0.38, 0.40` | `3365.60, 897.34, 143.83, 119.11, 120.86` |
| **Confocal 5-Slice Deconv** (`5745..6044`, 1 Hz) | 100 ms, 5× illum, 3D RL + TV | `1, 1, 1, 5, 2` | `0.8, 0.8, 0.5, 1, 1` | `10645.52, 3823.06, 498.85, 707.31, 542.27` |
| **OMX Flex Raw** (`6045..6344`, 20f stripe) | 10 ms, 80 nm, pco.edge 4.2 | `1, 1, 5, 10, 4` | `0.8, 0.8, 0.5, 1, 1` | `154.24, 35.93, 46.10, 22.49, 18.62` |
| **OMX Flex 2D-SIM** (`6345..6794`, 1 Hz) | 9×10 ms, 40 nm, ~100 nm XY | `1, 1, 5, 10, 4` | `0.8, 0.8, 0.5, 1, 1` | `250.96, 64.72, 44.92, 26.40, 21.36` |
| **OMX Flex 3D-SIM Mid** (`6795..7022`, 1 Hz) | 135×10 ms, 40 nm, slice `y=0` | `1, 1, 5, 10, 4` | `0.8, 0.8, 0.5, 1, 1` | `59.51, 24.89, 13.67, 7.06, 5.83` |
| **OMX Flex 3D-SIM MIP** (`7023..7250`, 1 Hz) | 135×10 ms, 40 nm, 9-slice MIP | `1, 1, 5, 10, 4` | `0.8, 0.8, 0.5, 1, 1` | `77.71, 18.56, 13.17, 6.56, 6.35` |
| **2D TIRF-SIM 9×25 ms** (`7251..7472`, 1 Hz) | 9×25 ms, 32.5 nm, 1.49 NA | `1, 1, 1, 5, 2` | `0.8, 0.8, 0.9, 0.9, 0.55` | `333.20, 174.06, 36.41, 59.63, 42.85` (`1/4` of 100 ms) |
| **2D TIRF-SIM 9×100 ms** (`7473..7700`, 1 Hz) | 9×100 ms, 32.5 nm, 1.49 NA | `1, 1, 1, 5, 2` | `0.8, 0.8, 0.9, 0.9, 0.55` | `1332.80, 696.23, 145.65, 238.52, 171.41` |

<a id="sec33"></a>

### 3.3 TIRF / 2D TIRF-SIM, CrestOptics Confocal + 3D RL Deconvolution & 9-Slice OMX Flex SIM

- **Evanescent-Wave TIRF & 2D TIRF-SIM (`scripts/simulate_tirf.py`):** Models a `100× / 1.49 NA` Oil TIRF objective (`n_imm = 1.518`, `n_cell = 1.38`) with coverslip interface at `y_glass = -425.0 nm`, focal plane locked to the coverslip-proximal inner membrane (`y_focus = -385.0 nm`), wavelength-scaled evanescent penetration depth `d_p = 100 nm × (λ_ex / 488)`, and `4.0×` laser illumination on Kinetix 16-bit (`15,000 e⁻` well, `1.60 e⁻` RMS read noise, `1.03 e⁻/px/s` dark current). `Act 10D/10E` acquire diffraction-limited `65 nm/px` frames at `100 ms` vs. `500 ms`, while `Act 13A/13B` integrate 9 sequential Brownian frames (`3 angles × 3 phases` at `25 ms` vs. `100 ms`) followed by Gustafsson `3×3` Fourier Wiener reconstruction onto a `32.5 nm/px` grid (`~90 nm` XY resolution).
- **CrestOptics X-Light Spinning Disk + Kinetix 16-bit (`scripts/simulate_confocal.py`):** Models `50 μm` pinholes on a `250 μm` grid at `100× / 1.45 NA` (`r_pin = 250 nm` at sample, `4.0%` geometric pinhole cross-talk, `eta_pin = 0.734`, `FWHM_xy = 174.4 nm`, `FWHM_z_sheet = 527.1 nm`, **`5.20×`** `z=0 / z=500 nm` sectioning), acquiring a **5-slice Z-stack** (`dz = 200 nm`: `[-400..+400 nm]`) at `100 ms × 5×` illumination into Kinetix **16-bit Dynamic Range Mode** (`15,000 e⁻` well, `1.60 e⁻` read noise, `1.03 e⁻/px/s` dark current, `0.23 e⁻/ADU` integer quantization). `Act 11B` runs **Bertero–Boccacci boundary-normalized 3D Richardson–Lucy deconvolution** with Dey et al. (2006) TV damping (`n_iter = 15, lambda_tv = 0.0025`) over a reconstructed 7-slice padded box, sharpening a `244 nm` test pair dip ratio from `1.86` (raw) to **`5.29`** (deconvolved) and resolving single 10-copy `TssM` foci at `120.5 e⁻` peak (`SNR = 10.9`).
- **9-Slice DeltaVision OMX Flex 2D-SIM & 3D-SIM (`OMXSimV4Engine` in `scripts/reconstruct_sim.py`):** User inspection of earlier 7-slice `[-375..+375 nm]` 3D-SIM spotted a subtle inner double-ring artifact on the `TssM` outer membrane channel! Root cause: the cylindrical membrane wall spans `y = ±392.5 nm`, so Z-clamping `[-392.5, +392.5]` emitters onto the boundary slices `±375 nm` created artificial `2×` Z-boundary rims whose axial sidelobes leaked weakly into `y = 0`. Expanding v4 to **9 axial object slices spanning `[-500..+500 nm]`** (`DZ_SIM = 125 nm`, slices `[3..11]` in `NZ_PAD = 16`) eliminated the clamping artifact cleanly (verified **`interior/rim = 0.0379, center = 0.0000`**). `Act 12A` holds each of `3×5 = 15` raw illumination stripes (`80 nm/px, 10 ms` on `pco.edge 4.2`: `82%` QE, `1.05 e⁻` read noise) for `20` frames (`10 s` total); `Act 12B..12D` reconstruct `40 nm/px` `2D-SIM` (`99.9 × 100.5 nm` XY) and `3D-SIM` Mid-Slice / Z-MIP (`114.4 × 115.3 nm` XY, `372.7 nm` Z) with per-channel Brownian integration (`9` and `135` exposure steps).

#### 3.3.1 Updated Honest Realism Audit (v4.2)

| Aspect | v4.2 Status | Exact Implementation or Scope Boundary | Quantitative Impact / Reason |
| --- | --- | --- | --- |
| Photon yield & subunit stoichiometry | `Physically Modeled` | Single universal `PHI_0 = 1.50 e⁻/FP/20 ms` across ALL free & bound fluorophores; exact Lin et al. (2019) totals (`25,318 TssB`, `3,164 ClpV`, `1,905 TssM`, `154 TssG`, `455 TssA`). | `0.000%` conservation error; contrast arises strictly from sub-complex assembly & PSF/sectioning. |
| Diffusional blurring during exposure | `Physically Modeled` | Integrates genuine 3D cyto & 2D geodesic IM Brownian walks over `t_base × exp_mult × n_diff_frames` with oligomer grouping (`ClpV₆, TssA₁₂`). | Eliminates frozen cytosolic spots; accurately compares `20 ms` vs `100 ms` WF, `100/500 ms` TIRF, and `9/135`-frame SIM blurring. |
| Shot noise, read/dark noise & ADC bits | `Physically Modeled` | True discrete `rng.poisson(μ) + Normal(0, σ_r)`, Kinetix 12-bit (`1,000 e⁻`) & 16-bit (`15,000 e⁻, 0.23 e⁻/ADU`), plus OMX `pco.edge 4.2` (`82%` QE, `1.05 e⁻`). | Realistic SNR regimes across low-copy `TssM`/`TssG`/`TssA` and bright `TssB` sheaths. |
| Optical sectioning, TIRF, RL deconv & SIM | `Physically Modeled` | 3D coherent-pupil WF, `1.49 NA` evanescent TIRF (`d_p=100 nm`) + `2D TIRF-SIM` (`32.5 nm/px`), CrestOptics 5-slice RL+TV deconv, and 9-slice `[-500..+500 nm]` OMX 2D/3D-SIM. | Cleanly contrasts evanescent surface isolation, confocal sectioning, and 2D/3D SIM super-resolution. |
| Excitation exposure multiplexing & display LUTs | `Channel-Scaled` | Physical exposures scale per channel (e.g. WF `TssG 10×, TssA 4×`; TIRF/Confocal `TssG 5×, TssA 2×`; OMX `TssM 5×`) alongside uniform linear `disp_mult` so dim complexes remain visible without saturation. | Models multi-laser power balancing; LUT ceilings are fixed per modality (never pumped per-frame). |
| Photobleaching, slide autofluorescence & simultaneous multi-channel timing | `Not Simulated` | Constant excitation intensity (no exponential bleaching), uniform `0.24 e⁻` pedestal (zero uneven pad debris), and 1 Hz synchronized channels. | Real multi-channel live acquisitions experience photobleaching and sequential filter/camera delays. |

<a id="sec4"></a>

## 4. Codebase Architecture & Module-by-Module Reference (v5.0)

| Script / Module | Role in v5.0 Pipeline | Key Symbols & Entry Points | Inputs / Outputs |
| --- | --- | --- | --- |
| `scripts/inspect_and_build_pdb_meshes.py` | Cryo-EM/PDB + AlphaFold (`Q9KN45, Q9KN50, Q6F913`) sub-nm mesh builder; assembled `TssJ₁₅L₁₀M₁₀` & `TssBC` naming | `load_cif_detailed()`, `kabsch_align()`, `Mol_Membrane_TssJLM`, `Mol_Active_TagX` | Reads `data/pdb/*.cif.gz` & `data/alphafold/*.cif`; writes `data/pdb_templates.blend` & `data/pdb_metrics.json` |
| `scripts/gn_builders.py` | Cryo-ET envelope/PG math, 5-ramp `GN_Bio_Clock`, dynamic `TagX` PG hole cleavage (`~34 nm`), conservation culling | `eval_bio_clock()`, `build_gn_sheath_event()`, `build_gn_mc_event()`, `build_gn_tagx_event()` | Used by `build_vibrio_scene.py` & `verify_vibrio_offline.py` |
| `scripts/hud_builders.py` | Act 1 italic facts, `Polar Flagellum`, Act 3B TL `HUD_02B`, raised `HUD_04`, redesigned `HUD_05A` (colored complexes + single-line subtitle), `200 nm` bar & shared copyright badge | `HUD_00_Vibrio_Facts`, `HUD_04_Contraction_ClpV`, `HUD_05A_Fluor_Method`, `build_copyright_badge()` | Populates `Annotations_HUD` & `Annotations_HUD_FluorOverlay` |
| `scripts/build_vibrio_scene.py` | `7,700`-f 47-site v5.0 assembler: uniform `5.5 nm` `Peptidoglycan_Sacculus` via `patch_pg_and_cyto.py` (`171 nm` Act 4 zoom), coverslip-proximal TIRF sites, earlier Act 8 (`3150`), timeline export | `site_configs` (47), `Peptidoglycan_Sacculus`, `v4_scene_timeline.json` | Writes `T6SS_Animation_unbaked.blend` (`9.6 MB`), `T6SS_Animation.blend` (`~5.5 GB`) & `data/v4_scene_timeline.json` |
| `scripts/render_legend_pips.py` & `composite_legend_pips.py` | Renders 8 rotating 3D molecular turntable NPZs (`SCHEMA_VERSION=4`, `1080p/4K`, standard/med/high/cinema look incl. `EEVEE_Cinema` engine-matched PiPs, lvl-2 `SUBSURF`, enlarged Baseplate PiP) & overlays idempotently | `PIP_SPECS`, `_build_complex_hierarchy()`, `composite_pip_on_rgb()` | Writes/reads `data/legend_pips*/*.npz` + `manifest.json` |
| `scripts/cycles_lookdev_override.py` | In-memory Cycles/EEVEE look-dev override: `standard/med/high/cinema` tiers, `EEVEE_HQ` / `EEVEE_Cinema` / `EEVEE_CinemaUltra`, `Act8_Liner_Fade v1`, Random Walk SSS, Fresnel rim, Fog Glow, metric-calibrated `DOF_BASE_K = 0.013` with `variant=` support, ViewLayer-synced `Scene_HUD` & cosine seam | `apply_molecular_subsurf()`, `setup_isolated_eevee_hud_scene()`, `configure_cinematic_dof()`, `blend_seam_sequence()` | Invoked automatically by `render_parallel.py` per worker |
| `scripts/simulate_fluor_physics.py` | Pure-NumPy 5-ch Lin et al. copy conservation, confined 3D/2D geodesic Brownian walker (37 °C oligomer `D`) & universal `PHI_0=1.50` voxelizer | `PHI_0_PER_FP_20MS`, `EXP_MULT_*`, `DISP_MULT_*`, `simulate_diffusing_pool()`, `run_selftest()` | Reads `data/lin2019_abundances.json` & `data/v4_scene_timeline.json` |
| `scripts/simulate_tirf.py` | First-principles `100×/1.49 NA` evanescent-wave TIRF (`d_p=100 nm`) & 9-frame sequential `2D TIRF-SIM` (`32.5 nm/px`) with Kinetix 16-bit sensor model | `tirf_weight()`, `build_tirf_focal_propagator()`, `simulate_tirf_5ch()`, `run_selftest()` | Standalone self-test or imported by `render_fluor_v4_worker.py` |
| `scripts/simulate_confocal.py` | CrestOptics X-Light 50/250 μm pinhole 3D confocal forward engine + 5-slice Bertero–Boccacci 3D RL+TV deconvolution | `ConfocalSimulatorEngine`, `acquire_stack_and_deconv()`, `deconvolve_confocal_rl_3d()` | Standalone or imported by `render_fluor_v4_worker.py` |
| `scripts/reconstruct_sim.py` | Legacy 7-slice `OMXSimEngine` + v4 9-slice 5-channel `OMXSimV4Engine` (`[-500..+500 nm]`) + TIRF-SIM solver | `OMXSimV4Engine`, `run_single_modality()`, `run_self_test()` | Self-tests FWHM, 9-slice TssM rim ratio (`0.0379`), & speed |
| `scripts/render_fluor_hud_assets.py` | Pre-renders `1080p` & `4K` `3×2` tile pills, darker `TssG` indicator bar, `200 nm` bar, enlarged BL modality banners, copyright badge & clock glyph sprites | `BANNER_SPECS`, `hud_builders.build_copyright_badge()` | Writes `data/fluor_hud_assets.npz` (`1.0 MB` / `1,013 KB`) & `fluor_hud_assets_4k.npz` (`3.4 MB` / `3,542 KB`) |
| `scripts/render_fluor_v4_worker.py` | Production pure-NumPy `3726..7700` worker: Large-Cell PSF fade/shrink (`3726..3890`), WF, TIRF, Confocal+RL, OMX SIM & TIRF-SIM + LUT calibration | `calibrate_all_scales()`, `simulate_widefield_5ch()`, `compose_3x2_image()`, `_stamp_copyright()` | Reads `data/v4_fluor_scales.json` & `fluor_hud_assets*.npz`; writes `frame_03726..07700.png` |
| `scripts/render_model3d_tile_worker.py` | Renders Tile 0 `3D model` translucent cutaway view for the `Merge → 3D model` crossfade (`f=3960..3990`) | `--tile0-mode {model3d,merge}` | Outputs Tile 0 RGB overlay frames for `render_fluor_v4_worker.py` |
| `scripts/render_parallel.py` & `render_overnight_all.py` | Windows SSD stager & 3-stage parallel runner supporting 7 presets (`EEVEE/EEVEE_HQ/EEVEE_Cinema/EEVEE_CinemaUltra/RTLow/RTMed/RTHigh`), `--variant {full,short}`, `1080p/4K`, Vulkan multi-GPU pinning, independent `--eevee-workers` / `--cycles-workers` / `--fluor-workers`, `--frames`, `--skip-encode`; plus 14-movie overnight batch script | `QUALITY_PRESETS`, `MODALITY_BUCKET_WINDOWS`, `JOBS`, `sync_blend_once()` | Produces `1..7700.png` (or Short `765..7700`), validated `1080p/4K` MP4s & overnight JSON summary |
| `animations/short/patch_short_no_flagellum.py` | Builds the flagellum-free Short edition (`765..7700`) with healed posterior pole & T6SS-only HUD text | `--variant short` consumer | Writes `animations/short/T6SS_Animation_Short.blend` |
| `animations/newyear_2027/` | Standalone cache-free celebration edition (`6.4 MB` `T6SS_NewYear_2027.blend`), dark-sky Cycles/EEVEE renderer, pure-NumPy 48 kHz SFX synth (`v1/v2/v3`), VSE audio muxer & GIF89a preview tool | `render_newyear.py`, SFX & GIF scripts | Produces New Year MP4s, WAVs & `preview_2027_400p.gif` |
| `hpc/` | sciCORE SLURM cluster templates (`16× RTX 4090` array, finalize, New Year, `--mem=64G`, safe resume) | `submit_*.sbatch` | Distributed HPC frame rendering & MP4 finalization |
| `scripts/encode_pngs_to_mp4.py`, `verify_mp4.py`, `verify_vibrio_offline.py`, `build_standalone_report.py` | Blender VSE H.264 muxer, ISO BMFF validator, `7,700`-f / `47`-site depsgraph QA suite, & base64 standalone report bundler | `verify_mp4()`, `verify_vibrio_offline.py` quantitative suite | Produces validated MP4s + portable HTML report |

<a id="sec5"></a>

## 5. Stages of Development, Engineering Issues Encountered & Exact Fixes

#### Stages 1–18 (Legacy Foundation — Consolidated Summary) `Verified Archive`

Established the `1 BU = 1 nm` Blender 5.2 headless WSL2 + Windows GPU pipeline; corrected 6-start right-handed `5MXN → 3J9G` sheath chirality & `auth_seq_id` Kabsch alignment (`0.139 nm` RMSD); docked baseplate/spike flush; built live `Cutaway_PoleToPole` with `Keep_Sliced_For_GI`; eliminated 14 CPU Booleans for GPU clipping; added the 28-part `13`-stator Na⁺ polar motor + 5-ramp `GN_Bio_Clock`; created near-opaque tight HUDs and compact 3D OMX cards; and established automated quantitative verification (`verify_vibrio_offline.py`). Note: legacy stages originally used `VipA/VipB` sheath nomenclature before v4 standardization to `TssB/TssC`.

#### Stage 19 (v4) — Full `6IXH + AF` Membrane Complex, `5.5 nm` PG + `TagX` Cleavage, 8 Rotating 3D PiPs, Camera Framing & `TssBC` Rename `Verified`

**Biophysical & Narrative Upgrades:** (1) Combined cryo-EM `6IXH` with AlphaFold `Q9KN45` (`TssM`) and `Q9KN50` (`TssL`) into the complete `~1.71 MDa` `TssJ₁₅L₁₀M₁₀` structure (`24.34×38.40×24.78 nm`) spanning OM→PG→IM→cytoplasm; (2) tightened peptidoglycan mesh globally and added a dedicated `5.5 nm` cryo-ET PG patch at Hero `Site_08` cleaved dynamically by IM-anchored `TagX-like` peptidase (AlphaFold `Q6F913`); (3) added Act 1 italic *Vibrio cholerae* facts card (`HUD_00`), moved Act 3B `HUD_02B` to top-left, built two-stage stepwise Act 4 camera framing, zoomed/shifted Act 6 (`1,840 nm`) so the full extruded needle never clips, and moved Act 8/9 transitions earlier; (4) rendered 8 seamless rotating 3D molecular turntable PiPs (`render_legend_pips.py`) composited idempotently across Acts 3A, 4, & 6; (5) renamed `VipA/VipB/VipAB` to `TssB/TssC/TssBC` everywhere.

#### Stage 20 (v4) — Pure-NumPy 5-Channel First-Principles Fluorescence, Confined Oligomer Brownian Walks, CrestOptics Confocal+RL & 9-Slice OMX SIM `Verified`

**Root Issues Found & Solved:** (1) Implemented Lin et al. (2019) abundances across all 5 channels (`25,318 TssB`, `3,164 ClpV`, `1,905 TssM`, `154 TssG`, `455 TssA`), genuine confined Brownian motion during every camera exposure, CrestOptics spinning-disk confocal + 5-slice 3D RL deconvolution, doubled 10 s OMX Raw stripe holds, and fixed a 3D-SIM inner double-ring artifact on `TssM`; (2) grouping diffusing pools into authentic oligomers (`ClpV₆, TssA₁₂`) produced smooth cytoplasmic haze rather than artificial dots; (3) expanding OMX `3D-SIM` from 7 slices (`±375 nm`) to **9 slices (`±500 nm`)** eliminated Z-clamping double rings (`interior/rim = 0.0379, center = 0.0000`).

#### Stage 21 (v4.1) — Dual-Engine Cycles Option 3 Look-Dev, Bundled Fonts, `~34 nm` PG Clearance & WF Well Calibrations `Verified`

**Key Updates:** Added `cycles_lookdev_override.py` for GPU Cycles Option 3 (`1..3420` + `30`-frame cosine seam to EEVEE) with engine-matched PiPs; widened Act 4 `TagX` portal to `min_r: 1.0 → 16.3 nm` (`~34 nm`) with `1.0 s` membrane-complex initiation and local Act 4 membrane transparency; bundled cross-platform `DejaVuSans` fonts in `data/fonts/` for consistent Unicode subscripts on Windows & Linux; calibrated `PHI_0 = 1.50 e⁻/FP/20 ms`; and authored `FUTURE_PLAN_V5.md`.

#### Stage 22 (v4.2) — `1.49 NA` TIRF & `2D TIRF-SIM`, Large-Cell NumPy PSF Transition, Tiered `RTHigh` + Bokeh `Scene_HUD`, `4K` & Overnight Runner `Verified`

**Major Upgrades & Root Fixes:** (1) Extended timeline to `7,700 frames (256.7 s)` and `47 sites` adding coverslip-proximal `100 / 500 ms` TIRF and sequential 9-frame `2D TIRF-SIM` (`32.5 nm/px`) in `scripts/simulate_tirf.py`; (2) replaced Act 8/9 transition with seamless full-frame pure-NumPy 3D WF PSF fade & shrink (`3726..3890`); (3) upgraded `render_parallel.py` & `cycles_lookdev_override.py` with quality presets (`EEVEE`, `RTLow`, `RTMed`, `RTHigh`), `--res 4k`, `--frames`, `--skip-encode`, and created `render_overnight_all.py` (`1080p + 4K` runner); (4) fixed `pip_05_baseplate` `2.67×` framing via `depsgraph.update()`, isolated HUD cards into zero-DOF `Scene_HUD` so optical bokeh leaves text razor-sharp, and removed Cycles motion blur after diagnosing Geometry Nodes instance-index streaking across culled/dynamic particles; (5) polished HUDs (`Polar Flagellum`, `PG Hydrolase`, raised `HUD_04`, redesigned `HUD_05A`, consistent `200 nm` scalebar, darker `TssG` bar, enlarged BL banners, persistent copyright badge).

#### Stage 23 (v4.3) — Windows ViewLayer Crash Fix, Metric `k=0.013` DOF, `RTLow` `48`s, `EEVEE_HQ` & Split Worker Pools `Verified`

**Root Fixes & Pipeline Polish:** (1) Fixed Windows `BKE_view_layer_copy_data` (`0xC0000005`) segfault in `cycles_lookdev_override.py` by gating `Scene_HUD` strictly on `enable_dof` (fixing `RTMed`) and calling immediate `vl_sync.update()` + `sc_hud.frame_set()` + `evaluated_depsgraph_get()` (fixing `RTHigh`); (2) diagnosed why nominal `f/1.4` yielded `0.016 nm` (`<0.2 px`) blur at `scale_length = 1e-9` and calibrated `configure_cinematic_dof()` via `DOF_BASE_K = 0.013` (`aperture_fstop = 0.0225 / (k_eff * focus_distance)`, ramping to `f/16.0` at frame `3380`); (3) bumped `RTLow` Cycles preset to `48`s (`adaptive=0.025`, bounces `4/2/2/3/T24`, `8`s AO, `32`s PiPs); (4) added `EEVEE_HQ` (`24`s native EEVEE + in-memory `high` `SUBSURF` across main templates and lvl-2 `16`s 3D PiPs) while leaving standard `EEVEE` unchanged; (5) split worker configuration cleanly into `--eevee-workers`, `--cycles-workers`, and `--fluor-workers` across all 14 batch sites in `render_parallel.py` and updated `render_overnight_all.py` to 10 jobs.

#### Stage 24 (`v4.4 → v5.0`) — Tile 0 `3D model`, Unified Monorepo, `EEVEE_Cinema`, New Year 2027 & sciCORE HPC `Verified`

- **Tile 0 `"3D model"` Crossfade & Calm Subtitles (`v4.4`):** Added `scripts/render_model3d_tile_worker.py` (translucent distal `Inner_Plasma_Membrane` `Y ≥ 0` + directional `SUN` shadows), `Merge → 3D model` crossfade (`f = 3960..3990`), orange `TssG` (`#FF7A00`) pill, `--tile0-mode {model3d,merge}`, and High-School / BSc3 `.srt` + `_VO.txt` tracks (`subtitles/`).
- **Repository Invariants (`v4.5`):** Formalized non-negotiable biophysics, optics, and Blender invariants in `AGENTS.md`.
- **Unified `v5.0` Monorepo (`Full` / `Short` / `New Year 2027`):** Shared `scripts/` and `data/` drive both Full (`1..7700`) and flagellum-free Short (`765..7700`, `animations/short/patch_short_no_flagellum.py`) via `--variant {full,short}`; added standalone cache-free `animations/newyear_2027/T6SS_NewYear_2027.blend` (`6.4 MB`) with dark Cycles sky, `v2` color-matched sheath flashes, `+1.0 s` willow cascade, pure-NumPy 48 kHz SFX synthesizer (`v1/v2/v3`), VSE audio muxer, and roundtrip-verified GIF89a encoder.
- **Blender `5.3`, `EEVEE_Cinema` Dual-GPU Vulkan & PG/Act 8 Fixes:** Added `EEVEE_Cinema` (`32`s fast RT + DOF) and `EEVEE_CinemaUltra` (`64`s full RT + `12`s AO) — 7 presets / 14 overnight jobs with automatic Vulkan multi-GPU pinning (`--eevee-workers 4`); fixed `Cytoplasmic_Lining` Boolean (`EXACT`), `Keep_Assembled_Rim = 1.0`, uniform `5.5 nm` PG continuity, and `Act8_Liner_Fade v1` default.
- **sciCORE HPC SLURM Templates & Public-Release Hygiene:** Added `hpc/` (`16× RTX 4090` array, finalize, New Year, `--mem=64G`, safe resume), scrubbed `.blend`/image metadata, relativized packed font paths, and added DejaVu/Liberation font license texts under `data/fonts/`.

<a id="sec6"></a>

## 6. Quantitative Verification Suite & Measured Benchmarks (v5.0)

| Verification Suite / Script | Measured v5.0 Output | Assertion Threshold | Status |
| --- | --- | --- | --- |
| `verify_vibrio_offline.py`: Scene, PG & 47-Site Schedule | Full `7,700`-f / `47`-site scene passes structural, uniform `5.5 nm` PG cleavage (`972,343 → 971,893` faces, `min_r: 0.3 → 16.4 nm`), conservation, and coverslip-proximal TIRF assertions (`ALL_QUANTITATIVE_ASSERTIONS_PASSED`) | Hole cleared; exact conservation; `47`-site TIRF/WF/SIM coverage | `PASS` |
| `simulate_fluor_physics.py --selftest` | `err = 0.000%` across all 5 channels & 9 timeline checkpoints; `TssA` pool `max/med = 1.72× (40ms), 1.66× (200ms)`; `TssB` peak `17.0%` (20 ms) & `84.8%` (100 ms); `pole/trunk = 0.99×`; IM geodesic MSD `1.004` | Conservation `<1%`; no pole pileup; geodesic parity | `PASS` |
| `simulate_tirf.py --selftest` | `TIRF_100ms` max `{'TssB': 399.2, 'ClpV': 38.0, 'TssM': 62.7, 'TssG': 71.0, 'TssA': 15.5}`; `TIRF_500ms` max `{'TssB': 1913.9, ...}`; `TIRF_SIM_9x100ms` max `{'TssB': 2093.5, 'ClpV': 664.2, 'TssM': 162.4, 'TssG': 256.6, 'TssA': 32.6}` (`SIMULATE_TIRF_SELFTEST_OK`) | Evanescent focal peak & 9-frame SIM reconstruction valid | `PASS` |
| `simulate_confocal.py --selftest` & `reconstruct_sim.py --self-test` | Confocal: `eta_pin = 0.734`, `FWHM_xy = 174.4 nm`, sectioning `5.20×`, `244 nm` dip `1.86 → 5.29`. OMX 9-slice `3D-SIM`: `114.4×115.3 nm` XY / `372.7 nm` Z, **`TssM` interior/rim = `0.0379` (`center = 0.0000`)** | Dip >`3×`; `int_rat < 0.08` | `PASS` |
| `sciCORE HPC 16× RTX 4090` (4K `RTHigh`) | **`~1 h 25 m`** array (`1 h 17 m – 1 h 31 m`/task, `--mem=64G`) + `~15 m` finalize (vs. **`~12 h`** local 2× RTX PRO 6000) | Zero OOM; safe resume | `PASS` |
| `v5.0` Look-Dev, `EEVEE_Cinema`, DOF & Split-Worker Runner | 7 presets (`EEVEE`/`EEVEE_HQ`/`EEVEE_Cinema`/`EEVEE_CinemaUltra`/`RTLow`/`RTMed`/`RTHigh`) with Vulkan multi-GPU pinning; `RTHigh k=0.013` GPU renders (`persistent_data=True`, auto-synced `Scene_HUD`); worker routing verified & 14-job `render_overnight_all.py --dry-run` | `0` syntax errors; `0` ViewLayer/streak bugs; all 14 jobs valid | `PASS` |

<a id="sec7"></a>

## 7. Tooling Setup, Reproducible Workflow & Windows Parallel Pipeline

```bash
# 1. Verify offline scene & pure-NumPy physics engines inside WSL2 pixi environment
cd /path/to/T6SS-3D-Animation
pixi run verify-scene
pixi run python scripts/simulate_fluor_physics.py --selftest
pixi run python scripts/simulate_tirf.py --selftest
pixi run python scripts/simulate_confocal.py --selftest
pixi run python scripts/reconstruct_sim.py --self-test

# 2. Optional rebuild of 1080p/4K HUD assets or LUT scale calibration
pixi run python scripts/render_fluor_hud_assets.py --scale 1
pixi run python scripts/render_fluor_hud_assets.py --scale 2
pixi run python scripts/render_fluor_v4_worker.py --calibrate-only

# 3. Single-preset Windows render (EEVEE, EEVEE_HQ, EEVEE_Cinema, EEVEE_CinemaUltra, RTLow, RTMed, RTHigh; add --res 4k or --skip-encode)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 --python "\\wsl.localhost\Ubuntu\<path-to-T6SS-3D-Animation>\scripts\render_parallel.py" -- --preset RTHigh --res 4k --eevee-workers 4 --cycles-workers 4 --fluor-workers 16 --overwrite

# 4. Overnight 14-movie runner (syncs .blend once, renders 1080p EEVEE..RTHigh then 4K EEVEE..RTHigh; add --only or --cleanup-pngs)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --factory-startup --python-exit-code 1 --python "\\wsl.localhost\Ubuntu\<path-to-T6SS-3D-Animation>\scripts\render_overnight_all.py" -- --eevee-workers 4 --cycles-workers 4 --fluor-workers 16
```

<a id="sec8"></a>

## 8. Complete Bibliography, Databases & Required Attribution Notices

1. Basler M., Pilhofer M., Henderson G.P., Jensen G.J., Mekalanos J.J. (2012). Type VI secretion requires a dynamic contractile phage tail-like structure. *Nature* 483:182–186; Basler M. & Mekalanos J.J. (2012). Type 6 secretion dynamics within and between bacterial cells. *Science* 337:815.
2. Lin L., Lezan E., Schmidt A., Basler M. (2019). Abundance of bacterial Type VI secretion system components measured by targeted proteomics. *Nature Communications* 10:2584 (`PMC6565705`, CC BY 4.0).
3. Wang J., Brackmann M., et al., Basler M. (2017). Cryo-EM structure of the extended type VI secretion system sheath-tube complex (`PDB 5MXN`). *Nature Microbiology* 2:1507–1512.
4. Kudryashev M., Wang R.Y.-R., Brackmann M., et al., Basler M. (2015). Structure of the type VI secretion system contractile sheath (`PDB 3J9G`). *Cell* 160:952–962.
5. Rapisarda C., Cherrak Y., et al., Fronzes R. (2019). In situ and high-resolution cryo-EM structure of the T6SS membrane complex (`PDB 6IXH`). *EMBO J.* 38:e100886.
6. Nazarov S., Schneider J.P., et al., Basler M. (2018); Cherrak Y. et al. (2018). T6SS baseplate structure (`PDB 6GIY / 6GJ1`). *EMBO J.* / *Nat. Microbiol.*
7. Dix S.R., Owen H.J., et al.; Schneider J.P., Nazarov S., et al. (2019). Structure and mechanism of the TssA dodecameric cap (`PDB 6HS5`). *Nat. Commun.*
8. Shneider M.M., et al. (2013) PAAR-repeat spike (`PDB 4MTK / 4JIV`); Pietrosiuk A. / Gates S.N. et al. (`PDB 4UQX / 6DJU` ClpV); Weber B.S. et al. (2016) TagX PG hydrolase; Gan L., Chen S., Jensen G.J. (2008) *PNAS* sacculus organization.
9. Magariyama Y., et al. (1994); Son K., et al. (2013); Tan J., et al. (2021–2025). *Vibrio* polar flagellar motor cryo-ET & motility (`EMD-8802`, `EMD-7924`, `PDB 8Z60, 8Z5N, 8Z5V, 8UOX, 8BRD, 8ZYV, 9GO6, 9N8M`).
10. Bellotto N., Sourjik V., et al. (2022) *eLife* size-dependent cytoplasmic diffusion; Bakshi S. et al. (2012) 70S ribosome caging; Dey N. et al. (2006) *Microsc. Res. Tech.* TV-regularized 3D Richardson–Lucy deconvolution; Gustafsson M.G.L. et al. (2008) *Biophys. J.* 3D-SIM; Teledyne Photometrics Kinetix (GSENSE6510) & PCO `pco.edge 4.2` sCMOS datasheets.

> [!NOTE]
> **Required Database & Literature Attribution Notices:**
>
> - **RCSB Protein Data Bank:** Experimental coordinates (`5MXN, 3J9G, 6IXH, 6GIY, 4MTK, 4JIV, 6DJU, 4UQX, 6HS5, 4YBB`, etc.) retrieved from [RCSB PDB](https://www.rcsb.org/) under the [RCSB PDB Usage Policy](https://www.rcsb.org/pages/usage-policy) (CC0 1.0 Public Domain Dedication).
> - **Bundled Fonts:** `DejaVuSans*.ttf` ([`data/fonts/LICENSE_DejaVu.txt`](../data/fonts/LICENSE_DejaVu.txt), Bitstream Vera / DejaVu license) and `LiberationSerif-Italic.ttf` ([`data/fonts/OFL_Liberation.txt`](../data/fonts/OFL_Liberation.txt), SIL Open Font License 1.1).
> - **AlphaFold Protein Structure Database:** Predicted structures (`Q9KN45` TssM, `Q9KN50` TssL, `Q9KN52` TssJ reference model, `Q6F913` TagX) retrieved from [AlphaFold DB](https://alphafold.ebi.ac.uk/) (EMBL-EBI / Google DeepMind, CC BY 4.0) — always cite Varadi et al. / Jumper et al. and verify license terms at [https://alphafold.ebi.ac.uk/](https://alphafold.ebi.ac.uk/).
> - **UniProt Knowledgebase:** Sequence metadata & locus mappings retrieved from [UniProt](https://www.uniprot.org/) under [CC BY 4.0](https://www.uniprot.org/help/license).
> - **Europe PMC Literature:** Articles queried via [Europe PMC](https://europepmc.org/) (including Lin et al. 2019 `PMC6565705`, CC BY 4.0); verify individual open-access publisher licenses on retrieved works.

---

Developed with Google Antigravity by Marek Basler — [Biozentrum, University of Basel](https://www.biozentrum.unibas.ch/basler) · Code & documentation licensed under the [MIT License](../LICENSE).
