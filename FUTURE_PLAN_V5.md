# T6SS Animation — Future Plan & Next-Generation Ideas (v5 Roadmap / v6 Backlog)

> **Status note (`v5.0`):** Monorepo unification (`Full`, `Short`, `New Year 2027`), Blender `5.3.0`, `EEVEE_Cinema` dual-GPU Vulkan pinning, uniform `5.5 nm` PG / `EXACT` liner / `Act8 v1`, and sciCORE HPC SLURM arrays shipped in **`v5.0`**. The prey-cell, separate TssJ/M/L pools, unified PSF, phase-contrast, and Alembic/USD items below remain candidate upgrades for **`v6+`**.

This document captures candidate scientific, imaging, storytelling, and pipeline-architecture upgrades for a future iteration (v5) of the *Vibrio cholerae* T6SS animation, building on the current v4 implementation (`T6SS_Animation.blend`, `scripts/build_vibrio_scene.py`, and `scripts/simulate_fluor_physics.py`).

---

## 1. Mechanistic & Structural Biology

### Add a Target (Prey) Cell & Effector Delivery
- **Context:** Currently, every T6SS fires into empty water and the ejected Hcp tube fragments in solution.
- **Upgrade:** Place a neighboring Gram-negative prey cell adjacent to the hero firing site to illustrate the core biological function of the apparatus:
  - Physical puncture of the prey outer membrane, peptidoglycan, and inner membrane by the VgrG–PAAR spike.
  - Effector delivery (lumen-loaded inside Hcp hexamers and/or tethered to VgrG3/PAAR) into the prey periplasm or cytoplasm.
  - Optional follow-up beat showing prey envelope damage, lysis, or T6SS counter-attack / retaliation.

### Separate OM TssJ and IM TssM / TssL Membrane Pools
- **Context:** Currently, `Pool_TssJLM_Membrane` diffuses as `1,905` pre-formed `1:1:1` TssJ–TssL–TssM subcomplexes anchored across both membranes (`1,905` corresponds to *V. cholerae* TssM abundance in Lin et al., 2019; TssL is `~1,192` and TssJ is `~1,568`).
- **Upgrade:** Model compartment-specific diffusing pools separately:
  - Outer-membrane-anchored **TssJ (`~1,568` copies)** in the OM.
  - Inner-membrane-diffusing **TssM (`~1,905` copies)** and **TssL (`~1,192` copies)** in the IM.
  - Show nucleation where TssM extends across the locally remodeled PG layer to capture OM TssJ and oligomerize step-by-step into the C5-symmetric `TssJ₁₅L₁₀M₁₀` membrane complex.

### Species-Accurate Peptidoglycan (PG) Remodeling
- **Context:** The current PG cleavage step uses *Acinetobacter* TagX (`AF Q6F913`) cutting a circular `~34 nm` hole. *Vibrio cholerae* lacks a TagX ortholog.
- **Upgrade:** Either model local PG strand cleavage/parting mediated by an endogenous *V. cholerae* lytic transglycosylase / PG hydrolase, or explicitly annotate the TagX clip as a conserved Gram-negative PG-remodeling exemplar.

### Conformational Gating During Contraction & ClpV Recognition
- **Baseplate & TssJLM iris gating:** During the 5,000× slow-motion firing shot, hinge the 6 baseplate wedges outward and flex the 10 TssM arches open as the Hcp–VgrG–PAAR needle shoots through.
- **Exposed ClpV-binding motif:** Highlight the conformational exposure of the TssC N-terminal ClpV-recognition helix upon sheath contraction (buried in the extended sheath, surface-exposed in the contracted state) to explain visually why ClpV selectively targets only contracted sheaths.
- **Active ClpV threading:** Animate ClpV hexamers actively pulling individual TssBC dimers out of contracted sheath rings rather than having disassembled rings fade out.

### Richer Intracellular & Membrane Context
- **Translucent chromosomal nucleoid:** Add a subtle, supercoiled nucleoid occupying the cell center with ribosomes enriched toward the poles and periphery (consistent with bacterial cryo-ET), grounding the intracellular space.
- **Molecular lipid bilayers at the hero site:** For the Act 4 ultra-close initiation cutaway (`Site_08`) only, replace the smooth OM/IM shells in a `~150 nm` local patch with instanced phospholipid bilayers that part/flex smoothly around the assembling `TssJ₁₅L₁₀M₁₀` complex.

---

## 2. Live-Cell Fluorescence Microscopy & Optics

### Unified Physical 3D PSF Transition (Eliminate EEVEE Fake-Fluorescence Split)
- **Context:** Frames `3421..3725` (Act 8B fade) currently use standalone Blender EEVEE emissive AOVs + compositor blur, followed by the 45-frame EEVEE-to-NumPy cross-fade overlap (`3726..3770`), whereas frames `3726..7700` (Large-Cell WF transition through Act 13B) use the pure-NumPy 3D PSF + camera noise simulator (`scripts/simulate_fluor_physics.py`, `scripts/simulate_tirf.py`). *(v4.2 progress: large-cell `3726..3890` pure-NumPy PSF transition is now live; eliminating the remaining `3421..3725` EEVEE glow frames and `3726..3770` cross-fade would unify the entire transition).*
- **Upgrade:** Drive the entire 3D-to-fluorescence transition (`3421+`) directly from the NumPy 3D PSF engine so brightness, saturation, well capacity, and cytosolic background remain 100% continuous from the transition onward.

### Add a Phase-Contrast / Brightfield Channel Overlay
- Render a physically realistic **phase-contrast backdrop** (dark cell interior + bright phase halo) beneath the fluorescence channels so cell boundaries are always legible alongside membrane TssM foci and cytosolic signal.

### Authentic Motion Artifacts During 3D-SIM Acquisition
- **Context:** Each 1 Hz microscopy bucket currently evaluates molecules at a single biological timestamp.
- **Upgrade:** Integrate molecular motion continuously across the 15 raw 3D-SIM phase/angle sub-frames (`>1 s` total acquisition window):
  - Slow/anchored **TssM** foci reconstruct cleanly.
  - Rapidly polymerizing or contracting sheaths shift between illumination angles, producing **authentic SIM reconstruction ghosting/striping**—a realistic and instructive imaging teaching point.

### Multi-Cell Microcolony Instead of a Single Isolated Cell
- Replace the single bacterium with a small dividing **3–5 cell microcolony** spanning multiple Z planes, including an active cell-to-cell T6SS firing event. This makes widefield out-of-focus haze vs. spinning-disk confocal optical sectioning vs. 3D-SIM Z-MIP comparisons substantially clearer.

### Fluorophore Maturation & Photobleaching Realism
- Model incomplete fluorescent-protein maturation (e.g., ~70% active emitters causing stochastic intensity variation across 6-copy TssG baseplate clusters) and progressive photobleaching across sequential acquisitions.

---

## 3. Storytelling & Time-Scale Intuition

### True-Speed "Reality Check" Beat
- Because sheath contraction is slowed `1,000×–5,000×` and diffusion `100×–1,000×` for visual clarity, viewers can lose intuition for actual physiological speeds.
- **Idea:** Show one contraction event at **true real time (`<2 ms` — essentially instantaneous between consecutive frames)**, immediately followed by a rewind and `5,000×` slow-motion replay.

### Native Cycles Look-Dev Throughout All Structural Acts
- *(v4.2/v4.3 progress: `EEVEE_HQ` surface smoothing, tiered `RTMed` & `RTHigh` Cycles look-dev with `SUBSURF`, Random Walk SSS, Fresnel rim, Disk lights, Fog Glow, and metric-calibrated `k = 0.013` optical DOF paired with Windows ViewLayer-synced zero-DOF `Scene_HUD` are now live on `1..3420`.)*
- Author the entire structural sequence natively for **Cycles** (true ambient occlusion, soft membrane translucency, depth-of-field on hero close-ups) rather than maintaining a hybrid Cycles (`1..3420`) + cosine seam + EEVEE (`3421..3725`, cross-fading to NumPy across `3726..3770`) setup.

---

## 4. Technical & Pipeline Architecture

### Decouple Physics into NumPy/SciPy → Alembic/USD Point Caches
- **Context:** `T6SS_Animation.blend` is currently `~5.5 GB` because 94 Geometry Nodes Simulation Zones are baked inside the `.blend` file, causing ~15-minute rebuilds and ~20 s worker load times, and separating the 3D scene trajectories (`1..3770`) from the NumPy microscopy simulator (`3726..7700`).
- **Upgrade:** Compute all molecular Brownian walks and reaction/assembly trajectories once in a fast vectorized Python (NumPy/SciPy) simulation and export compact `.abc` / `.usdc` point-cloud caches:
  1. **Lightweight `.blend` (`~20 MB` instead of `5.5 GB`):** Sub-second worker startup and straightforward Git versioning.
  2. **Single Source of Truth:** Every diffusing TssM, TssB, ClpV, TssG, and TssA copy follows the *exact* same 3D trajectory in both the 3D structural render and the simulated fluorescence microscopy modalities.
  3. **Steric Exclusion & Collision Avoidance:** Prevent diffusing ribosomes and cytosolic complexes from passing through polymerized sheaths, baseplates, or each other—something isolated per-point Geometry Nodes Simulation Zones cannot easily enforce.

---

## 5. Highest-ROI Priorities (If Scoped Incrementally)

1. **Add a target prey cell + effector injection** *(highest scientific and narrative payoff)*.
2. **Phase-contrast overlay + unified PSF transition** *(highest fluorescence microscopy fidelity upgrade)*.
3. **Decouple physics into NumPy → Alembic/USD caches** *(highest iteration-speed and maintainability improvement)*.
