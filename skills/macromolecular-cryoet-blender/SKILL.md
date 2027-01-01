---
name: macromolecular-cryoet-blender
description: Best practices for building quantitative, PDB/cryo-ET-accurate macromolecular animations in Blender 5.3 (`bpy`), covering `1 BU = 1 nm` scaling, mmCIF chain polarity & chirality checks, `Simulation Zone` Brownian walks, non-convex Boolean cutaway stability, and `DITHERED` depth fading.
---

# Macromolecular & Cryo-ET Scientific Animation in Blender 5.3

Lessons and proven engineering patterns distilled from simulating *Vibrio cholerae* T6SS assembly, contraction, ClpV remodeling, and its $\text{Na}^+$ polar flagellar motor.

## 1. Metric Scaling (`1 BU = 1 nm`)
Set scene units cleanly so PDB Ångström coordinates (`× 0.1`) match Blender units (`1 BU = 1 nm`):
```python
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 1e-9
scene.unit_settings.length_unit = "MICROMETERS"
```
Set camera clipping (`clip_start = 1.0`, `clip_end = 100000.0`) so both `~5 nm` subunits and `~5 µm` flagellar filaments render without Z-fighting.

## 2. Structural Template Hygiene from mmCIF / PDB
- **Inspect Polymer Concatenation:** Helical PDB entries (e.g., extended T6SS sheath `5MXN`) sometimes concatenate 3 consecutive rings into one chain (`510 = 3 × 170` residues). Slice only the central single ring before `PointsToVolume` baking, or single subunits will span 3 rings simultaneously!
- **Verify Biological Polarity & Handedness Numerically:**
  - Check `delta_Z = mean_Z(outer Domain 3) - mean_Z(inner Domain 1)` in raw PDB coordinates before choosing an axis transform.
  - Use **proper `SO(3)` matrices** (`det(R) == +1.0`) when flipping filament polarity (`M_flip = diag(-1, -1, 1)` followed by Z→Y axis permutation) so chirality (e.g., right-handed 6-start sheath `+23.5° -> +29.4°`, left-handed `L-type` flagellar filament) is **never mirrored**.
  - Match radial placement sign conventions with axis-angle rotation: in a right-handed basis where `lx × ly = +lz`, positive right-handed twist `+phi` around `+ly` maps radius via `rad_pt = r*(cos(phi)*lx - sin(phi)*lz)` and `RotateRotation(q, AxisAngle(ly, +phi), GLOBAL)`.

## 3. Blender 5.3 Geometry Nodes `Simulation Zone` Diffusion
For Markovian cytoplasmic/membrane Brownian walks without pre-computing Python keyframe tables:
1. **Gaussian Kicks (Beware `LOGARITHM` Base `0.5`):** Blender's `ShaderNodeMath` `LOGARITHM` node defaults `inputs[1]` (`Base`) to **`0.5`**, making `sqrt(-2 * log_0.5(u))` evaluate to `NaN`! Always pass `math.e` as the second operand.
2. **Zero Step on Frame 1:** Multiply per-frame Gaussian steps by `dt_scale = sqrt(clamp(Delta_Time * fps, 0.0, 4.0))` so `frame == 1` (`Delta_Time == 0`) initializes without jumping and 30 fps playback steps smoothly.
3. **Never Cross Field Wires Out of `Simulation Output`:** Instance transformations (e.g., `rot_surf` computed from membrane `(S_Cur, Psi_Cur)`) must either be stored in a `ROTATION` state item (`so.state_items.new("ROTATION", "Rot")`) or recomputed outside `Simulation Output` from `so.outputs[...]`.
4. **Keep `InstanceOnPoints` Outside `Simulation Zone` + Per-Object `DISK` Cache:** Storing points + quaternions (`so`) instead of realized mesh geometry keeps caches compact, and setting **unique per-object** `b.directory = f"//SimCache/{ob.name}"` avoids silent cross-object cache collisions.
5. **Fast Cache Baking (`30 min -> ~38 s`):** Temporarily set `m.show_viewport = False` on unrelated heavy `EXACT` Boolean / CurveToMesh modifiers, select all simulation objects, run `bpy.ops.object.simulation_nodes_cache_bake(selected=True)` in one pass, and restore `m.show_viewport = True` before saving.

## 4. Cutaway Stability, Depth Fading & Depsgraph Verification
- **Eliminate Concave Boolean N-gon Curtains:** Subdivide cutter cuboids (`bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=48, use_grid_fill=True)`) and append `TRIANGULATE(ngon_method="CLIP", min_vertices=5)` before `EDGE_SPLIT` so OpenGL viewport tessellation never bridges concave U-shaped cutaway rims.
- **Evaluate Cut Planes After Motion:** In Geometry Nodes, place a fresh `GeometryNodeInputPosition` node *after* `SetPosition` (or `Simulation Output`) before feeding `y < y_cut` into `DeleteGeometry` so Blender tests final displaced coordinates.
- **`>100 nm` Crowding Solvers Without Losing Physiological Counts:** Sample the true 3D volume stoichiometrically, give pool materials a `ShaderNodeNewGeometry.Position.Y` `SMOOTHSTEP(100, 230)` fade into `DITHERED` (`taa_samples >= 32`), and give assembled apparatuses opaque `Alpha = 1.0` materials so interior complexes read clearly.
- **Verify Off-Screen Before Reloading:** Assert shell portal clearances (`blk == 0`), basal subassembly overlap gaps (`< 1 nm`), symmetry, helical twist, membrane-only diffusion error (`0.0 nm`), and diffusion `RMSD_100f` scaling headless via `evaluated_get(depsgraph)` on every rebuild.

---

Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler) · Licensed under the [MIT License](../../LICENSE).
