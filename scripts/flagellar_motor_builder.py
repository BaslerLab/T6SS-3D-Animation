# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Cryo-EM/cryo-ET-scaled Vibrio cholerae Na+-driven polar sheathed flagellar motor builder (v2).

All dimensions are in nanometers (1 Blender Unit = 1 nm), modeled after cryo-EM / cryo-ET
structures:
- 8Z5N / 8Z60 / 8Z5V / 8Z5S / 8Z5X (LPHT rings, MS-ring, Rod + FlrP, Export Gate)
- 8Z5Y / 8Z5Z / 9GO6 / 9N8M / 9GNZ (FlgE curved hook, FlgKL junction, FlaA L-type filament, FliD5 cap)
- 8UOX / 8UCS / 8BRD / 8ZYV / 3WPW / 6AHQ (C34 C-ring, C13 PomA5-PomB2-FliL10 stators)
- 7AMY / 2DPY / 3AJW / 5B0O (FlhA9 nonamer torus, FliI6-FliJ1 ATPase hub, 6x FliH2 spokes)
- EMD-8802 (OM-to-sheath 90-deg flare, O-ring cuff, basal bulge, LPS O-antigen brush)
"""

import math
import random
import bpy
import bmesh
from mathutils import Matrix, Vector

from gn_builders import BIO_CLOCK_RAMPS, eval_bio_clock, get_or_create_bio_clock


# ---------------------------------------------------------------------------
# Master Cryo-EM Geometric & Kinematic Constants (1 BU = 1 nm)
# ---------------------------------------------------------------------------

HELIX_PITCH = 2100.0
HELIX_K_WAVE = 2.0 * math.pi / HELIX_PITCH
HELIX_AMP_MAX = 195.0
HELIX_U_START = 10.0
HELIX_U_RAMP = 440.0

# Target angular speed = 1.00 Hz (60 rpm) at 30 fps -> ~1,000-1,700x slowed down vs live Vibrio (~1,000-1,700 Hz).
# Functions compute rotor_turns = float(total_frames) / 30.0 dynamically.
ROTOR_TURNS_PER_SEC = 1.0
N_CRING_TEETH = 34
N_POMA_LOBES = 5
N_STATOR_SLOTS = 13
STATOR_RADIUS = 24.15
COLLAR_END_U = 72.0
FILAMENT_END_U = 4800.0


# ---------------------------------------------------------------------------
# Color & Material Helpers
# ---------------------------------------------------------------------------

def _srgb_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    s = hex_str.lstrip("#")
    r = _srgb_to_linear(int(s[0:2], 16) / 255.0)
    g = _srgb_to_linear(int(s[2:4], 16) / 255.0)
    b = _srgb_to_linear(int(s[4:6], 16) / 255.0)
    return (r, g, b, alpha)


def get_or_create_material(
    name: str,
    hex_color: str,
    roughness: float = 0.34,
    metallic: float = 0.0,
    subsurface: float = 0.0,
    coat: float = 0.05,
    alpha: float = 1.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        nt.nodes.clear()
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    rgba = hex_to_linear_rgba(hex_color, alpha=1.0)
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = subsurface
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = alpha

    ng_fluor = bpy.data.node_groups.get("NG_Fluorescence_Master")
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if ng_fluor is not None and out is not None and "Dark_Cytosol_Mix" not in nt.nodes:
        surf_in = out.inputs["Surface"]
        prev_soc = surf_in.links[0].from_socket if surf_in.is_linked else bsdf.outputs["BSDF"]
        grp_dc = nt.nodes.new("ShaderNodeGroup")
        grp_dc.node_tree = ng_fluor
        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix_dc = nt.nodes.new("ShaderNodeMixShader")
        mix_dc.name = "Dark_Cytosol_Mix"
        nt.links.new(grp_dc.outputs["Dark_Cytosol_Mode"], mix_dc.inputs["Fac"])
        nt.links.new(prev_soc, mix_dc.inputs[1])
        nt.links.new(transp.outputs["BSDF"], mix_dc.inputs[2])
        nt.links.new(mix_dc.outputs["Shader"], surf_in)

    if alpha < 0.99:
        mat.surface_render_method = "BLENDED"
        mat.use_backface_culling = False
    else:
        mat.use_backface_culling = True
    if hasattr(mat, "use_transparency_overlap"):
        mat.use_transparency_overlap = False
    return mat


# ---------------------------------------------------------------------------
# Animation, Mesh & Modifier Helpers
# ---------------------------------------------------------------------------

def _iter_fcurves(action):
    if action is None:
        return
    if hasattr(action, "layers") and action.layers:
        for layer in action.layers:
            for strip in layer.strips:
                for cb in strip.channelbags:
                    for fc in cb.fcurves:
                        yield fc
    elif hasattr(action, "fcurves"):
        for fc in action.fcurves:
            yield fc


def _keyframe_linear_rot_x(obj: bpy.types.Object, start_rad: float, end_rad: float, total_frames: int) -> None:
    rate_per_bio = (end_rad - start_rad) / float(max(1, total_frames))
    kframes = {0, int(total_frames)}
    for f0, dur, _ in BIO_CLOCK_RAMPS:
        i0 = max(0, int(math.floor(f0)) - 1)
        i1 = min(int(total_frames), int(math.ceil(f0 + dur)) + 1)
        kframes.update(range(i0, i1 + 1))
    sorted_kf = sorted(kframes)

    obj.rotation_mode = "XYZ"
    bio0, _ = eval_bio_clock(sorted_kf[0])
    obj.rotation_euler = (start_rad + rate_per_bio * bio0, 0.0, 0.0)
    obj.keyframe_insert(data_path="rotation_euler", index=0, frame=sorted_kf[0])
    if obj.animation_data and obj.animation_data.action:
        for fc in _iter_fcurves(obj.animation_data.action):
            if fc.data_path == "rotation_euler" and fc.array_index == 0:
                if len(fc.keyframe_points) < len(sorted_kf):
                    fc.keyframe_points.add(len(sorted_kf) - len(fc.keyframe_points))
                for idx_k, kf in enumerate(sorted_kf):
                    bio_f, _ = eval_bio_clock(kf)
                    kp = fc.keyframe_points[idx_k]
                    kp.co = (float(kf), start_rad + rate_per_bio * bio_f)
                    kp.interpolation = "LINEAR"
                fc.update()


def _create_mesh_object(
    name: str,
    col: bpy.types.Collection,
    parent: bpy.types.Object,
    material: bpy.types.Material | list[bpy.types.Material] | None,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.parent = parent
    if isinstance(material, list):
        for m in material:
            if m is not None:
                obj.data.materials.append(m)
    elif material is not None:
        obj.data.materials.append(material)
    return obj


def _finalize_bmesh(bm: bmesh.types.BMesh, mesh: bpy.types.Mesh, smooth: bool = True) -> None:
    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = smooth
    mesh.update()


def _add_cutaway_modifiers(
    obj: bpy.types.Object,
    cutaway_obj: bpy.types.Object,
    split_angle_deg: float = 38.0,
    use_self: bool = False,
) -> None:
    bmod = obj.modifiers.new(name="Cutaway", type="BOOLEAN")
    bmod.operation = "DIFFERENCE"
    bmod.solver = "MANIFOLD"
    bmod.object = cutaway_obj
    if hasattr(bmod, "use_self"):
        bmod.use_self = use_self

    tmod = obj.modifiers.new(name="TriangulateRim", type="TRIANGULATE")
    tmod.ngon_method = "CLIP"
    tmod.min_vertices = 5

    emod = obj.modifiers.new(name="CrispEdge", type="EDGE_SPLIT")
    emod.split_angle = math.radians(split_angle_deg)
    emod.use_edge_angle = True
    emod.use_edge_sharp = True


# ---------------------------------------------------------------------------
# Parametric Manifold Mesh Primitives
# ---------------------------------------------------------------------------

def _build_revolved_manifold(
    bm: bmesh.types.BMesh,
    profile_xr: list[tuple[float, float]],
    n_seg: int,
    modulate_fn=None,
    material_index: int = 0,
) -> list[list[bmesh.types.BMVert]]:
    """Sweep a closed CCW cross-section loop of (x, r) around local X."""
    n_prof = len(profile_xr)
    rings: list[list[bmesh.types.BMVert]] = []
    for j in range(n_seg):
        theta = 2.0 * math.pi * j / n_seg
        ct = math.cos(theta)
        st = math.sin(theta)
        ring: list[bmesh.types.BMVert] = []
        for p_idx, (x0, r0) in enumerate(profile_xr):
            if modulate_fn is not None:
                x, r = modulate_fn(p_idx, theta, x0, r0)
            else:
                x, r = x0, r0
            ring.append(bm.verts.new((x, r * ct, r * st)))
        rings.append(ring)

    for j in range(n_seg):
        jn = (j + 1) % n_seg
        r0 = rings[j]
        r1 = rings[jn]
        for p in range(n_prof):
            pn = (p + 1) % n_prof
            f = bm.faces.new((r0[p], r1[p], r1[pn], r0[pn]))
            f.material_index = material_index
    return rings


def _add_closed_loft(
    bm: bmesh.types.BMesh,
    sections: list[list[Vector]],
    material_index: int = 0,
) -> None:
    """Create a watertight manifold mesh from ordered closed vertex loops + end caps."""
    n_sec = len(sections)
    n_pts = len(sections[0])
    vert_rings = [[bm.verts.new(pt) for pt in sec] for sec in sections]

    for i in range(n_sec - 1):
        r0 = vert_rings[i]
        r1 = vert_rings[i + 1]
        for j in range(n_pts):
            jn = (j + 1) % n_pts
            f = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
            f.material_index = material_index

    f_start = bm.faces.new(list(reversed(vert_rings[0])))
    f_start.material_index = material_index
    f_end = bm.faces.new(vert_rings[-1])
    f_end.material_index = material_index


def _add_cylinder_x(
    bm: bmesh.types.BMesh,
    center_yz: tuple[float, float],
    x_start: float,
    x_end: float,
    r_start: float,
    r_end: float,
    n_seg: int = 14,
    material_index: int = 0,
) -> None:
    cy, cz = center_yz
    sec0 = []
    sec1 = []
    for j in range(n_seg):
        a = 2.0 * math.pi * j / n_seg
        ca, sa = math.cos(a), math.sin(a)
        sec0.append(Vector((x_start, cy + r_start * ca, cz + r_start * sa)))
        sec1.append(Vector((x_end, cy + r_end * ca, cz + r_end * sa)))
    _add_closed_loft(bm, [sec0, sec1], material_index=material_index)


def _add_strut_between(
    bm: bmesh.types.BMesh,
    p0: Vector,
    p1: Vector,
    r0: float,
    r1: float,
    n_seg: int = 12,
    material_index: int = 0,
) -> None:
    axis = (p1 - p0).normalized()
    ref = Vector((1.0, 0.0, 0.0)) if abs(axis.x) < 0.9 else Vector((0.0, 1.0, 0.0))
    u = axis.cross(ref).normalized()
    v = axis.cross(u).normalized()
    sec0 = []
    sec1 = []
    for j in range(n_seg):
        a = 2.0 * math.pi * j / n_seg
        offset = u * math.cos(a) + v * math.sin(a)
        sec0.append(p0 + offset * r0)
        sec1.append(p1 + offset * r1)
    _add_closed_loft(bm, [sec0, sec1], material_index=material_index)


def _add_hollow_barrel_x(
    bm: bmesh.types.BMesh,
    center_yz: tuple[float, float],
    x_stations: list[float],
    r_in: float,
    r_out_fn,
    n_seg: int = 40,
    material_index: int = 0,
) -> None:
    """Create a watertight hollow barrel aligned along X centered at center_yz."""
    cy, cz = center_yz
    outer_rings: list[list[bmesh.types.BMVert]] = []
    inner_rings: list[list[bmesh.types.BMVert]] = []
    for idx_s, xs in enumerate(x_stations):
        o_ring = []
        i_ring = []
        for j in range(n_seg):
            th = 2.0 * math.pi * j / n_seg
            ct, st = math.cos(th), math.sin(th)
            ro = r_out_fn(idx_s, xs, th)
            o_ring.append(bm.verts.new((xs, cy + ro * ct, cz + ro * st)))
            i_ring.append(bm.verts.new((xs, cy + r_in * ct, cz + r_in * st)))
        outer_rings.append(o_ring)
        inner_rings.append(i_ring)

    for s_i in range(len(x_stations) - 1):
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            fo = bm.faces.new((
                outer_rings[s_i][j], outer_rings[s_i][jn],
                outer_rings[s_i + 1][jn], outer_rings[s_i + 1][j],
            ))
            fo.material_index = material_index
            fi = bm.faces.new((
                inner_rings[s_i][jn], inner_rings[s_i][j],
                inner_rings[s_i + 1][j], inner_rings[s_i + 1][jn],
            ))
            fi.material_index = material_index

    for j in range(n_seg):
        jn = (j + 1) % n_seg
        f0 = bm.faces.new((inner_rings[0][j], inner_rings[0][jn], outer_rings[0][jn], outer_rings[0][j]))
        f0.material_index = material_index
        f1 = bm.faces.new((outer_rings[-1][j], outer_rings[-1][jn], inner_rings[-1][jn], inner_rings[-1][j]))
        f1.material_index = material_index


# ---------------------------------------------------------------------------
# Helical Wave Math (Left-Handed Helix -> Outward +X Propagation on +X Spin)
# ---------------------------------------------------------------------------

def _helix_amp(u: float) -> float:
    """Smooth centerline amplitude: 0 inside O-ring/proximal hook (u<=10), ramping to 195 nm."""
    t = min(max((u - HELIX_U_START) / HELIX_U_RAMP, 0.0), 1.0)
    return HELIX_AMP_MAX * (math.sin(0.5 * math.pi * t) ** 2)


def _helix_amp_deriv(u: float) -> float:
    """Exact analytic d(amp)/du."""
    if u <= HELIX_U_START or u >= HELIX_U_START + HELIX_U_RAMP:
        return 0.0
    t = (u - HELIX_U_START) / HELIX_U_RAMP
    return HELIX_AMP_MAX * (math.pi / HELIX_U_RAMP) * 0.5 * math.sin(math.pi * t)


def _stator_angles_rad() -> list[float]:
    """All 13 C13 stator angles around the full 360-deg ring (psi_k = -90 deg + k * 360/13)."""
    return [math.radians(-90.0 + k * (360.0 / N_STATOR_SLOTS)) for k in range(N_STATOR_SLOTS)]


# ---------------------------------------------------------------------------
# Individual Motor Subassembly Builders
# ---------------------------------------------------------------------------

def _build_cutaway_box(
    col_cutters: bpy.types.Collection,
    motor_root: bpy.types.Object,
    total_frames: int,
    cut_start: int,
    cut_end: int,
) -> bpy.types.Object:
    """Build manifold Cutaway_Motor_Front covering x in [-65.0, +77.5], y in [-55.0, 0.0]."""
    mesh = bpy.data.meshes.new("Cutaway_Motor_Front")
    obj = bpy.data.objects.new("Cutaway_Motor_Front", mesh)
    col_cutters.objects.link(obj)
    obj.parent = motor_root

    bm = bmesh.new()
    x0, x1 = -65.0, 77.5
    y0, y1 = -55.0, 0.0
    z0, z1 = -65.0, 65.0
    corners = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    vs = [bm.verts.new(c) for c in corners]
    faces_idx = [
        (0, 3, 2, 1), (4, 5, 6, 7),
        (0, 1, 5, 4), (2, 3, 7, 6),
        (1, 2, 6, 5), (3, 0, 4, 7),
    ]
    for fi in faces_idx:
        bm.faces.new([vs[i] for i in fi])
    _finalize_bmesh(bm, mesh, smooth=False)

    obj.hide_viewport = True
    obj.hide_render = True
    obj.display_type = "WIRE"
    obj.visible_camera = False
    obj.visible_shadow = False

    obj.location = (0.0, -420.0, 0.0)
    obj.keyframe_insert(data_path="location", index=1, frame=0)
    obj.keyframe_insert(data_path="location", index=1, frame=cut_start)
    obj.location = (0.0, 0.0, 0.0)
    obj.keyframe_insert(data_path="location", index=1, frame=cut_end)
    obj.keyframe_insert(data_path="location", index=1, frame=total_frames)

    if obj.animation_data and obj.animation_data.action:
        for fc in _iter_fcurves(obj.animation_data.action):
            if fc.data_path == "location" and fc.array_index == 1:
                for kp in fc.keyframe_points:
                    kp.interpolation = "BEZIER"
                    kp.handle_left_type = "AUTO_CLAMPED"
                    kp.handle_right_type = "AUTO_CLAMPED"
                fc.update()

    return obj


def _build_o_ring(col, motor_root, cutaway_obj) -> bpy.types.Object:
    """Motor_O_Ring: extracellular cuff (OD=33.0, ID=26.0 nm, x in [0.0, +4.5]) at OM-sheath crease."""
    mat = get_or_create_material("Mat_M_ORing", "#67E8F9", roughness=0.28, subsurface=0.08, coat=0.14)
    obj = _create_mesh_object("Motor_O_Ring", col, motor_root, mat)
    bm = bmesh.new()

    profile = [
        (0.0, 13.0),
        (4.5, 13.0),
        (4.5, 15.2),
        (3.8, 16.2),
        (2.4, 16.5),
        (0.8, 16.5),
        (0.0, 15.8),
    ]

    def mod(p_idx, theta, x0, r0):
        if p_idx in (3, 4, 5):
            scallop = 0.5 * (1.0 - math.cos(26.0 * theta))
            return x0, r0 - 0.55 * scallop
        return x0, r0

    _build_revolved_manifold(bm, profile, n_seg=26 * 3, modulate_fn=mod)
    _finalize_bmesh(bm, obj.data, smooth=True)
    _add_cutaway_modifiers(obj, cutaway_obj, split_angle_deg=38.0)
    return obj


def _build_h_ring(col, motor_root, cutaway_obj) -> bpy.types.Object:
    """Motor_H_Ring_FlgOPT: 3 concentric C26 subrings under OM (x in [-14.8, -6.6]): FlgT, FlgP, FlgO."""
    mat_t = get_or_create_material("Mat_M_Hring_FlgT", "#0284C7", roughness=0.30, subsurface=0.08, coat=0.12)
    mat_p = get_or_create_material("Mat_M_Hring_FlgP", "#38BDF8", roughness=0.28, subsurface=0.08, coat=0.14)
    mat_o = get_or_create_material("Mat_M_Hring_FlgO", "#BAE6FD", roughness=0.26, subsurface=0.10, coat=0.16)
    obj = _create_mesh_object("Motor_H_Ring_FlgOPT", col, motor_root, [mat_t, mat_p, mat_o])
    bm = bmesh.new()

    n_seg = 26 * 4

    # 1. FlgT26 inner collar: r_in=10.6..10.82 (hugs LP-ring), r_out=15.18, x in [-14.8, -7.2]
    prof_flgt = [
        (-14.8, 10.62),
        (-10.5, 10.62),
        (-10.4, 10.82),
        (-7.2,  10.82),
        (-7.2,  14.76),
        (-11.3, 14.76),
        (-11.5, 15.18),
        (-13.8, 15.18),
        (-14.8, 13.90),
    ]

    def mod_t(p_idx, theta, x0, r0):
        if p_idx in (4, 5, 6, 7):
            scallop = 0.5 * (1.0 - math.cos(26.0 * theta))
            return x0, r0 - 0.55 * scallop
        return x0, r0

    _build_revolved_manifold(bm, prof_flgt, n_seg=n_seg, modulate_fn=mod_t, material_index=0)

    # 2. FlgP26 middle disk: r_in=14.80, r_out=19.48 (OD ~ 39.0 nm), x in [-11.2, -6.8]
    prof_flgp = [
        (-11.2, 14.80),
        (-6.8,  14.80),
        (-6.8,  19.16),
        (-8.0,  19.48),
        (-10.2, 19.48),
        (-11.2, 18.70),
    ]

    def mod_p(p_idx, theta, x0, r0):
        if p_idx >= 2:
            scallop = 0.5 * (1.0 - math.cos(26.0 * theta))
            return x0, r0 - 0.85 * scallop
        return x0, r0

    _build_revolved_manifold(bm, prof_flgp, n_seg=n_seg, modulate_fn=mod_p, material_index=1)

    # 3. FlgO26 outer OM-anchored rim: r_in=19.20..19.50, r_out=24.20 (OD = 48.4 nm), x in [-10.2, -6.6]
    prof_flgo = [
        (-10.2, 19.52),
        (-6.8,  19.52),
        (-6.6,  21.40),
        (-6.6,  23.60),
        (-7.6,  24.20),
        (-9.4,  24.20),
        (-10.2, 23.10),
    ]

    def mod_o(p_idx, theta, x0, r0):
        if p_idx >= 2:
            scallop = 0.5 * (1.0 - math.cos(26.0 * theta))
            x_bump = 0.35 * math.cos(26.0 * theta) if p_idx in (2, 3) else 0.0
            return x0 + x_bump, r0 - 1.15 * (scallop ** 0.85)
        return x0, r0

    _build_revolved_manifold(bm, prof_flgo, n_seg=n_seg, modulate_fn=mod_o, material_index=2)

    _finalize_bmesh(bm, obj.data, smooth=True)
    _add_cutaway_modifiers(obj, cutaway_obj, split_angle_deg=38.0)
    return obj


def _build_t_ring(col, motor_root, cutaway_obj) -> bpy.types.Object:
    """Motor_T_Ring_MotXY: 39.0 nm OD (r_in=10.62 flush w/ P-ring, r_out=19.5), C13 paired MotX arms."""
    mat = get_or_create_material("Mat_M_Tring", "#0EA5E9", roughness=0.32, subsurface=0.08, coat=0.08)
    obj = _create_mesh_object("Motor_T_Ring_MotXY", col, motor_root, mat)
    bm = bmesh.new()

    n_seg = N_STATOR_SLOTS * 16  # 208 segments: 16 per 27.69 deg stator slot
    profile = [
        (-20.5, 10.62),
        (-13.4, 10.62),
        (-13.4, 13.60),
        (-13.8, 14.20),
        (-14.6, 14.50),
        (-18.2, 14.50),
        (-19.8, 14.10),
        (-20.5, 13.30),
    ]

    def mod(p_idx, theta, x0, r0):
        # Phase aligned to psi_k = -90 deg + k * 360/13
        phi_s = ((theta + 0.5 * math.pi) * N_STATOR_SLOTS) % (2.0 * math.pi)
        dphi = ((phi_s + math.pi) % (2.0 * math.pi)) - math.pi
        arm_env = math.exp(-((dphi / 0.92) ** 2))
        twin_lobe = 0.82 + 0.18 * math.cos(2.0 * dphi)
        arm = arm_env * twin_lobe

        if p_idx == 2:
            return x0 + 0.90 * arm, r0 + 1.80 * arm
        if p_idx == 3:
            return x0 + 1.25 * arm, r0 + 4.30 * arm
        if p_idx == 4:
            return x0 + 0.85 * arm, r0 + 5.00 * arm  # reaches r = 19.50 nm (OD = 39.0 nm)
        if p_idx == 5:
            return x0 + 0.25 * arm, r0 + 4.85 * arm
        if p_idx == 6:
            return x0, r0 + 3.40 * arm
        if p_idx == 7:
            return x0, r0 + 1.50 * arm
        return x0, r0

    _build_revolved_manifold(bm, profile, n_seg=n_seg, modulate_fn=mod)
    _finalize_bmesh(bm, obj.data, smooth=True)
    _add_cutaway_modifiers(obj, cutaway_obj, split_angle_deg=38.0)
    return obj


def _build_lp_ring(col, motor_root, cutaway_obj) -> bpy.types.Object:
    """Motor_LP_Ring_FlgHI: C26 molecular bushing (ID=13.4, OD=21.6 nm), x in [-21.0, -0.5]."""
    mat = get_or_create_material("Mat_M_LPring", "#5EEAD4", roughness=0.28, subsurface=0.10, coat=0.12)
    obj = _create_mesh_object("Motor_LP_Ring_FlgHI", col, motor_root, mat)
    bm = bmesh.new()

    profile = [
        (-21.0, 6.70),
        (-0.5,  6.70),
        (-0.5,  10.30),
        (-1.6,  10.80),
        (-8.8,  10.80),
        (-10.2, 9.85),
        (-11.8, 9.85),
        (-13.2, 10.60),
        (-19.8, 10.60),
        (-21.0, 9.80),
    ]

    def mod(p_idx, theta, x0, r0):
        if p_idx in (3, 4, 7, 8):
            flute = 0.5 * (1.0 - math.cos(26.0 * theta))
            return x0, r0 - 0.22 * flute
        return x0, r0

    _build_revolved_manifold(bm, profile, n_seg=26 * 3, modulate_fn=mod)
    _finalize_bmesh(bm, obj.data, smooth=True)
    _add_cutaway_modifiers(obj, cutaway_obj, split_angle_deg=38.0)
    return obj


def _collar_radii(u: float) -> tuple[float, float]:
    """Return (r_in, r_out) for the OM-to-sheath neck & basal bulge across u in [-1.5, 72.0]."""
    if u <= 0.0:
        # Smooth 90-deg flare from OM portal edge (r_in=14.5, r_out=18.2 at u=-1.5) into O-ring bore
        t = (u + 1.5) / 1.5
        s = t * t * (3.0 - 2.0 * t)
        r_in = 14.5 - (14.5 - 10.2) * s
        r_out = 18.2 - (18.2 - 13.0) * s
        return r_in, r_out
    if u <= 4.5:
        # Cuffed inside Motor_O_Ring (ID=26.0 / r_in=13.0)
        t = u / 4.5
        r_in = 10.2 - 0.85 * math.sin(0.5 * math.pi * t)
        return r_in, 13.0
    if u <= 7.5:
        # Smooth flare out above O-ring into hollow basal sheath bulge (OD=31.0, ID=18.6)
        t = (u - 4.5) / 3.0
        s = t * t * (3.0 - 2.0 * t)
        r_in = 9.35 - 0.05 * s
        r_out = 13.0 + (15.5 - 13.0) * s
        return r_in, r_out
    if u <= 58.0:
        # Basal sheath bulge around curved 18-nm FlgE hook: ID=18.6 (r_in=9.3), OD=31.0 (r_out=15.5)
        return 9.3, 15.5
    if u <= 70.0:
        # Smooth necking from bulge (18.6/31.0) into distal shaft (16.6/27.0)
        t = (u - 58.0) / 12.0
        s = 0.5 * (1.0 - math.cos(math.pi * t))
        r_in = 9.3 - (9.3 - 8.3) * s
        r_out = 15.5 - (15.5 - 13.5) * s
        return r_in, r_out
    return 8.3, 13.5


def _keyframe_helical_shape_keys(
    obj: bpy.types.Object,
    kb_cos: bpy.types.ShapeKey,
    kb_sin: bpy.types.ShapeKey,
    total_frames: int,
) -> None:
    """Keyframe non-spinning left-handed traveling wave shape keys synced to 1.0 Hz rotor turns."""
    kb_cos.slider_min = -1.5
    kb_cos.slider_max = 1.5
    kb_sin.slider_min = -1.5
    kb_sin.slider_max = 1.5

    omega_per_bio_frame = (2.0 * math.pi * ROTOR_TURNS_PER_SEC) / 30.0
    n_frames = total_frames + 1
    cos_vals = []
    sin_vals = []
    for f in range(n_frames):
        bio_f, _ = eval_bio_clock(f)
        theta = omega_per_bio_frame * bio_f
        cos_vals.append(math.cos(theta))
        sin_vals.append(math.sin(theta))

    kb_cos.value = cos_vals[0]
    kb_cos.keyframe_insert(data_path="value", frame=0)
    kb_sin.value = sin_vals[0]
    kb_sin.keyframe_insert(data_path="value", frame=0)

    act = obj.data.shape_keys.animation_data.action
    for fc in _iter_fcurves(act):
        vals = cos_vals if '"Rot_Cos"' in fc.data_path else sin_vals
        if len(fc.keyframe_points) < n_frames:
            fc.keyframe_points.add(n_frames - len(fc.keyframe_points))
        for f, val in enumerate(vals):
            kp = fc.keyframe_points[f]
            kp.co = (float(f), val)
            kp.interpolation = "BEZIER"
            kp.handle_left_type = "AUTO_CLAMPED"
            kp.handle_right_type = "AUTO_CLAMPED"
        fc.update()


def _build_sheath_collar(col, motor_root, cutaway_obj, mat_om, total_frames: int) -> bpy.types.Object:
    """Flagellum_Sheath_Collar: true hollow 2-leaflet OM-to-sheath neck & basal bulge (x in [-1.5, +72.0])."""
    obj = _create_mesh_object("Flagellum_Sheath_Collar", col, motor_root, mat_om)
    bm = bmesh.new()

    u_stations = [
        -1.5, -1.0, -0.5, 0.0, 1.2, 2.5, 3.8, 4.5, 5.2, 6.2, 7.5,
        10.0, 14.0, 18.0, 23.0, 28.0, 34.0, 40.0, 46.0, 52.0, 56.5, 58.0,
        60.0, 62.0, 64.0, 66.0, 68.0, 70.0, 72.0,
    ]
    n_ax = len(u_stations)
    n_seg = 48

    outer_pts = []
    inner_pts = []
    for u in u_stations:
        ri, ro = _collar_radii(u)
        outer_pts.append((u, ro))
        inner_pts.append((u, ri))

    # Closed CCW loop in (x, r): inner forward -> outer backward
    profile = inner_pts + list(reversed(outer_pts))
    n_prof = len(profile)
    _build_revolved_manifold(bm, profile, n_seg=n_seg)
    _finalize_bmesh(bm, obj.data, smooth=True)

    # Shape keys: Basis (straight cylinder), Rot_Cos & Rot_Sin (left-handed traveling wave w/ tangent tilt)
    kb_basis = obj.shape_key_add(name="Basis", from_mix=False)
    kb_cos = obj.shape_key_add(name="Rot_Cos", from_mix=False)
    kb_sin = obj.shape_key_add(name="Rot_Sin", from_mix=False)
    kb_cos.relative_key = kb_basis
    kb_sin.relative_key = kb_basis

    for j in range(n_seg):
        th = 2.0 * math.pi * j / n_seg
        ct, st = math.cos(th), math.sin(th)
        for p_idx, (u, r) in enumerate(profile):
            v_idx = j * n_prof + p_idx
            yr = r * ct
            zr = r * st

            amp = _helix_amp(u)
            damp = _helix_amp_deriv(u)
            ku = HELIX_K_WAVE * u
            ck, sk = math.cos(ku), math.sin(ku)

            # Left-handed centerline at theta=0: (u, amp*cos(ku), -amp*sin(ku))
            y0 = amp * ck
            z0 = -amp * sk
            # Derivatives wrt u for cos-basis and sin-basis
            cyp = damp * ck - HELIX_K_WAVE * amp * sk
            czp = -damp * sk - HELIX_K_WAVE * amp * ck
            syp = damp * sk + HELIX_K_WAVE * amp * ck
            szp = damp * ck - HELIX_K_WAVE * amp * sk

            dx_cos = -(yr * cyp + zr * czp)
            dx_sin = -(yr * syp + zr * szp)

            kb_cos.data[v_idx].co = (u + dx_cos, yr + y0, zr + z0)
            kb_sin.data[v_idx].co = (u + dx_sin, yr - z0, zr + y0)

    _keyframe_helical_shape_keys(obj, kb_cos, kb_sin, total_frames)
    _add_cutaway_modifiers(obj, cutaway_obj, split_angle_deg=38.0)
    return obj


def _build_drive_rod(col, motor_root, total_frames: int) -> bpy.types.Object:
    """Motor_Drive_Rod_FlgBCFG: proximal rod (OD=10.2 + 5 FlrP ribs, x in [-30.5,-19.5]) + distal FlgG (OD=13.0, x in [-19.5,+1.55])."""
    mat_rod = get_or_create_material("Mat_M_Rod", "#CBD5E1", roughness=0.28, metallic=0.0, subsurface=0.05, coat=0.10)
    mat_flrp = get_or_create_material("Mat_M_FlrP", "#94A3B8", roughness=0.32, metallic=0.0, subsurface=0.08, coat=0.12)
    obj = _create_mesh_object("Motor_Drive_Rod_FlgBCFG", col, motor_root, [mat_rod, mat_flrp])
    bm = bmesh.new()

    xs = [
        -30.5, -29.2, -28.0, -25.5, -22.5, -20.2, -19.5,
        -18.8, -16.0, -12.5, -9.0, -5.5, -2.0, 0.5, 1.55,
    ]
    n_ax = len(xs)
    n_seg = 66  # 11-start compatible (66 = 11 * 6)
    inner_pts = [(x, 1.0) for x in xs]
    outer_pts = []
    for x in reversed(xs):
        if x <= -28.0:
            t = (x + 30.5) / 2.5
            r = 4.35 + (5.10 - 4.35) * t
        elif x <= -19.8:
            r = 5.10  # 10.2 nm OD proximal rod (FliE6-FlgB5-FlgC6-FlgF5)
        elif x <= -19.0:
            t = (x + 19.8) / 0.8
            s = t * t * (3.0 - 2.0 * t)
            r = 5.10 + (6.50 - 5.10) * s
        else:
            r = 6.50  # 13.0 nm OD smooth 11-start distal rod (FlgG27)
        outer_pts.append((x, r))

    profile = inner_pts + outer_pts

    def mod(p_idx, theta, x0, r0):
        if p_idx < n_ax:
            return x0, r0
        if x0 >= -19.0:
            # Subtle 11-start helical FlgG grooves (r in [6.32, 6.50] -> clears 6.70 LP-ring)
            twist = 2.0 * math.pi * 0.45 * ((x0 + 19.5) / 21.0)
            groove = 0.5 * (1.0 - math.cos(11.0 * (theta - twist)))
            return x0, r0 - 0.18 * groove
        elif x0 >= -28.0:
            # Proximal rod 6-start subtle groove
            twist = 2.0 * math.pi * 0.35 * ((x0 + 28.0) / 8.5)
            groove = 0.5 * (1.0 - math.cos(6.0 * (theta - twist)))
            return x0, r0 - 0.22 * groove
        return x0, r0

    _build_revolved_manifold(bm, profile, n_seg=n_seg, modulate_fn=mod, material_index=0)

    # 5 FlrP LRR stabilizer ribs tucked around proximal rod inside MS-ring beta-collar (x in [-27.8, -21.2])
    for k in range(5):
        th_base = 2.0 * math.pi * k / 5.0
        secs = []
        rib_stations = [
            (-27.8, 4.92, 5.16, 0.22),
            (-26.4, 5.05, 5.22, 0.36),
            (-24.5, 5.05, 5.22, 0.38),
            (-22.6, 5.05, 5.22, 0.36),
            (-21.2, 4.92, 5.16, 0.22),
        ]
        for x_s, ri, ro, hw_ang in rib_stations:
            twist_off = 0.28 * ((x_s + 27.8) / 6.6)
            th = th_base + twist_off
            pts = []
            for a_step, r_val in (
                (th - hw_ang, ri), (th, ri), (th + hw_ang, ri),
                (th + hw_ang * 0.85, ro), (th, ro + 0.04), (th - hw_ang * 0.85, ro),
            ):
                pts.append(Vector((x_s, r_val * math.cos(a_step), r_val * math.sin(a_step))))
            secs.append(pts)
        _add_closed_loft(bm, secs, material_index=1)

    _finalize_bmesh(bm, obj.data, smooth=True)
    rotor_turns = ROTOR_TURNS_PER_SEC * (float(total_frames) / 30.0)
    _keyframe_linear_rot_x(obj, 0.0, 2.0 * math.pi * rotor_turns, total_frames)
    return obj


def _build_ms_ring(col, motor_root, cutaway_obj, total_frames: int) -> bpy.types.Object:
    """Motor_MS_Ring_FliF: full height x in [-34.8, -20.0] w/ IM collar, C34 RBM3, & tall beta-collar."""
    mat = get_or_create_material("Mat_M_MSring", "#94A3B8", roughness=0.30, metallic=0.0, subsurface=0.06, coat=0.10)
    obj = _create_mesh_object("Motor_MS_Ring_FliF", col, motor_root, mat)
    bm = bmesh.new()

    profile = [
        (-34.8, 7.00),   # 0: IM TM bore (ID=14.0, clears FlhA TM collar r=6.8)
        (-29.2, 7.25),   # 1: RBM1/2 housing (ID=14.5)
        (-25.4, 7.25),   # 2: top of RBM2 cavity
        (-24.8, 5.25),   # 3: beta-collar bore (ID=10.5)
        (-20.0, 5.25),   # 4: beta-collar top
        (-20.0, 6.50),   # 5: beta-collar top bevel (clears P-ring r_in=6.70)
        (-21.2, 6.58),   # 6: transition below P-ring
        (-21.4, 6.80),   # 7: beta-collar outer wall (OD=13.6)
        (-24.6, 6.80),   # 8: beta-collar base
        (-25.2, 11.00),  # 9: RBM3 upper shelf
        (-26.0, 11.70),  # 10: RBM3 outer ring (OD=23.4, C34 lobes)
        (-28.4, 11.70),  # 11: RBM3 lower rim
        (-29.2, 10.75),  # 12: IM TM collar (OD=21.5, fits IM portal r=11.0)
        (-33.8, 10.75),  # 13: IM TM base
        (-34.8, 10.15),  # 14: cytoplasmic base where FliF_C linkers emerge
    ]

    def mod(p_idx, theta, x0, r0):
        flute = 0.5 * (1.0 - math.cos(34.0 * theta))
        if p_idx in (10, 11):
            return x0, r0 - 0.95 * flute
        if p_idx in (9, 12, 13, 14):
            return x0, r0 - 0.35 * flute
        if p_idx in (7, 8):
            return x0, r0 - 0.18 * flute
        return x0, r0

    _build_revolved_manifold(bm, profile, n_seg=34 * 4, modulate_fn=mod)
    _finalize_bmesh(bm, obj.data, smooth=True)
    rotor_turns = ROTOR_TURNS_PER_SEC * (float(total_frames) / 30.0)
    _keyframe_linear_rot_x(obj, 0.0, 2.0 * math.pi * rotor_turns, total_frames)
    _add_cutaway_modifiers(obj, cutaway_obj, split_angle_deg=38.0)
    return obj


def _build_c_ring(col, motor_root, cutaway_obj, total_frames: int) -> bpy.types.Object:
    """Motor_C_Ring_FliGMN: Y-topped C34 (FliG34 bi-lobed + FliM34 + FliN102 braided torus + 34 diagonal FliF_C)."""
    mat = get_or_create_material("Mat_M_Cring", "#A855F7", roughness=0.32, subsurface=0.10, coat=0.08)
    obj = _create_mesh_object("Motor_C_Ring_FliGMN", col, motor_root, mat)
    bm = bmesh.new()

    # 1. Continuous FliM_C34-FliN102 braided bottom torus (x in [-51.8, -46.8], ID=41.0 / OD=49.0 nm)
    n_seg_torus = N_CRING_TEETH * 4  # 136 segments for fast MANIFOLD cutaway evaluation
    torus_prof = [
        (-51.8, 21.0),
        (-50.6, 20.5),
        (-48.0, 20.5),
        (-46.8, 20.8),
        (-46.8, 23.5),
        (-48.2, 24.5),
        (-50.4, 24.5),
        (-51.8, 23.7),
    ]

    def mod_flin(p_idx, theta, x0, r0):
        bead = 0.5 * (1.0 - math.cos(102.0 * theta))
        if p_idx in (5, 6):
            return x0, r0 - 0.52 * bead
        if p_idx in (4, 7):
            return x0, r0 - 0.30 * bead
        if p_idx in (1, 2):
            return x0, r0 + 0.25 * bead
        return x0, r0

    _build_revolved_manifold(bm, torus_prof, n_seg=n_seg_torus, modulate_fn=mod_flin)

    # 2. 34 C-ring FliM34 + bi-lobed Y-profile FliG34 + diagonal FliF_C linkers (NO horizontal spokes!)
    d_theta = 2.0 * math.pi / N_CRING_TEETH
    for k in range(N_CRING_TEETH):
        th = k * d_theta
        e_r = Vector((0.0, math.cos(th), math.sin(th)))
        e_t = Vector((0.0, -math.sin(th), math.cos(th)))

        m_stations = [
            (-47.0, 20.55, 23.30, 0.88),  # embeds cleanly 0.2 nm into FliN102 base
            (-44.0, 20.30, 23.10, 0.78),
            (-41.0, 20.05, 22.85, 0.74),
            (-39.0, 19.85, 22.40, 0.78),
            (-37.4, 19.35, 21.15, 0.80),  # Y-neck sloping into FliG_N
            (-35.6, 19.15, 20.55, 0.76),  # FliG_N inner lobe (center r ~ 19.6)
            (-34.7, 19.30, 20.35, 0.65),
        ]
        m_secs = []
        for x_s, ri, ro, hw in m_stations:
            m_secs.append([
                Vector((x_s, 0.0, 0.0)) + e_r * ri - e_t * (hw * 0.84),
                Vector((x_s, 0.0, 0.0)) + e_r * ri + e_t * (hw * 0.84),
                Vector((x_s, 0.0, 0.0)) + e_r * (0.5 * (ri + ro)) + e_t * hw,
                Vector((x_s, 0.0, 0.0)) + e_r * ro + e_t * (hw * 0.84),
                Vector((x_s, 0.0, 0.0)) + e_r * ro - e_t * (hw * 0.84),
                Vector((x_s, 0.0, 0.0)) + e_r * (0.5 * (ri + ro)) - e_t * hw,
            ])
        _add_closed_loft(bm, m_secs)

        # Outer FliG_C torque gear crest branching outward from Y-neck to r=23.10 (OD = 46.2 nm)
        tooth_stations = [
            (-38.6, 20.75, 22.25, 0.72, 0.58),
            (-36.9, 20.95, 23.10, 0.74, 0.50),
            (-35.5, 21.10, 23.10, 0.70, 0.46),
            (-34.5, 21.25, 22.75, 0.60, 0.42),
        ]
        t_secs = []
        for x_s, ri, ro, hw_in, hw_out in tooth_stations:
            t_secs.append([
                Vector((x_s, 0.0, 0.0)) + e_r * ri - e_t * hw_in,
                Vector((x_s, 0.0, 0.0)) + e_r * ri + e_t * hw_in,
                Vector((x_s, 0.0, 0.0)) + e_r * ro + e_t * hw_out,
                Vector((x_s, 0.0, 0.0)) + e_r * ro - e_t * hw_out,
            ])
        _add_closed_loft(bm, t_secs)

        # Diagonal FliF_C cytoplasmic linker ribbon: MS-ring base (x=-34.5, r=10.65) -> FliG_N (x=-36.0, r=19.6)
        p_start = Vector((-34.5, 0.0, 0.0)) + e_r * 10.65
        p_mid = Vector((-35.3, 0.0, 0.0)) + e_r * 15.20
        p_end = Vector((-36.0, 0.0, 0.0)) + e_r * 19.60
        ribbon_pts = [
            (p_start, 0.24, 0.52),
            (p_mid,   0.22, 0.48),
            (p_end,   0.26, 0.54),
        ]
        r_secs = []
        e_x = Vector((1.0, 0.0, 0.0))
        for ctr, hx, ht in ribbon_pts:
            r_secs.append([
                ctr - e_x * hx - e_t * ht,
                ctr + e_x * hx - e_t * ht,
                ctr + e_x * hx + e_t * ht,
                ctr - e_x * hx + e_t * ht,
            ])
        _add_closed_loft(bm, r_secs)

    _finalize_bmesh(bm, obj.data, smooth=True)
    rotor_turns = ROTOR_TURNS_PER_SEC * (float(total_frames) / 30.0)
    _keyframe_linear_rot_x(obj, 0.0, 2.0 * math.pi * rotor_turns, total_frames)
    _add_cutaway_modifiers(obj, cutaway_obj, split_angle_deg=38.0, use_self=True)
    return obj


def _build_export_apparatus(
    col,
    motor_root,
    cutaway_obj,
    total_frames: int,
) -> tuple[bpy.types.Object, bpy.types.Object]:
    """Build co-rotating (+2pi*42) Motor_Export_Apparatus + sliced Motor_FliH12_Spokes."""
    mat_gate = get_or_create_material("Mat_M_ExportGate", "#7DD3FC", roughness=0.26, subsurface=0.12, coat=0.16)
    mat_flha = get_or_create_material("Mat_M_FlhA9", "#22D3EE", roughness=0.28, subsurface=0.10, coat=0.14)
    mat_flii = get_or_create_material("Mat_M_FliI6_J", "#60A5FA", roughness=0.28, subsurface=0.10, coat=0.14)
    mat_flih = get_or_create_material("Mat_M_FliH12", "#A5B4FC", roughness=0.32, subsurface=0.08, coat=0.10)

    app_obj = _create_mesh_object("Motor_Export_Apparatus", col, motor_root, [mat_gate, mat_flha, mat_flii])
    bm = bmesh.new()

    # 1. FliP5Q4R1-FlhB1 helical export dome inside MS-ring (OD=8.8, ID=2.0, x in [-36.5, -28.0])
    dome_prof = [
        (-36.5, 1.00),
        (-28.0, 1.00),
        (-28.0, 2.90),
        (-30.0, 3.60),
        (-32.2, 4.15),
        (-34.6, 4.40),
        (-36.5, 4.40),
    ]
    _build_revolved_manifold(bm, dome_prof, n_seg=36, material_index=0)

    # 2. FlhA9 TM collar pegs (r=6.8, clearing MS-ring r_in=7.0) + FlhA_L linkers + 9-lobed FlhA_C9 torus
    flha_prof = [
        (-45.0, 2.80),
        (-43.2, 2.40),  # ID = 4.8 nm
        (-40.8, 2.40),
        (-39.2, 2.95),
        (-39.2, 6.80),
        (-40.6, 8.10),  # OD = 16.2 nm
        (-43.6, 8.10),
        (-45.0, 6.80),
    ]

    def mod_flha(p_idx, theta, x0, r0):
        lobe = 0.5 * (1.0 - math.cos(9.0 * theta))
        if p_idx in (5, 6):
            return x0, r0 - 1.45 * lobe
        if p_idx in (4, 7):
            return x0, r0 - 0.90 * lobe
        if p_idx in (1, 2):
            return x0, r0 + 0.45 * lobe
        return x0, r0

    _build_revolved_manifold(bm, flha_prof, n_seg=9 * 6, modulate_fn=mod_flha, material_index=1)

    for k in range(9):
        th = 2.0 * math.pi * k / 9.0
        ct, st = math.cos(th), math.sin(th)
        # FlhA TM helical bundle inside MS-ring wall
        _add_cylinder_x(bm, (6.2 * ct, 6.2 * st), -34.5, -28.8, 0.72, 0.65, n_seg=10, material_index=0)
        # FlhA_L cytoplasmic tether from IM collar down into FlhA_C9 lobe
        _add_strut_between(
            bm,
            Vector((-34.2, 6.2 * ct, 6.2 * st)),
            Vector((-40.0, 6.4 * ct, 6.4 * st)),
            r0=0.52,
            r1=0.62,
            n_seg=10,
            material_index=1,
        )

    # 3. FliI6 AAA+ ATPase hexamer rosette (x in [-55.2, -49.2], OD=10.2, ID=2.2)
    flii_prof = [
        (-55.2, 1.35),
        (-54.0, 1.10),  # ID = 2.2 nm
        (-50.4, 1.10),
        (-49.2, 1.40),
        (-49.2, 4.40),
        (-50.6, 5.10),  # OD = 10.2 nm
        (-53.8, 5.10),
        (-55.2, 4.40),
    ]

    def mod_flii(p_idx, theta, x0, r0):
        lobe = 0.5 * (1.0 - math.cos(6.0 * theta))
        if p_idx in (5, 6):
            return x0, r0 - 1.15 * lobe
        if p_idx in (4, 7):
            return x0, r0 - 0.75 * lobe
        return x0, r0

    _build_revolved_manifold(bm, flii_prof, n_seg=6 * 8, modulate_fn=mod_flii, material_index=2)

    # 4. Central FliJ1 coiled-coil stalk (x in [-50.5, -44.5], OD=2.0 -> r=1.0)
    _add_cylinder_x(bm, (0.0, 0.0), -50.5, -44.5, 1.00, 0.85, n_seg=16, material_index=2)

    _finalize_bmesh(bm, app_obj.data, smooth=True)
    rotor_turns = ROTOR_TURNS_PER_SEC * (float(total_frames) / 30.0)
    _keyframe_linear_rot_x(app_obj, 0.0, 2.0 * math.pi * rotor_turns, total_frames)

    # 5. 6 radial FliH2 spokes (FliH12): co-rotating +2pi*rotor_turns AND cleanly sliced by Cutaway_Motor_Front
    spokes_obj = _create_mesh_object("Motor_FliH12_Spokes", col, motor_root, mat_flih)
    bm_sp = bmesh.new()
    for k in range(6):
        th = 2.0 * math.pi * k / 6.0
        e_r = Vector((0.0, math.cos(th), math.sin(th)))
        _add_strut_between(
            bm_sp,
            Vector((-51.8, 0.0, 0.0)) + e_r * 4.95,
            Vector((-49.5, 0.0, 0.0)) + e_r * 20.65,
            r0=0.92,
            r1=0.88,
            n_seg=12,
        )
    _finalize_bmesh(bm_sp, spokes_obj.data, smooth=True)
    _keyframe_linear_rot_x(spokes_obj, 0.0, 2.0 * math.pi * rotor_turns, total_frames)
    _add_cutaway_modifiers(spokes_obj, cutaway_obj, split_angle_deg=38.0)

    return app_obj, spokes_obj


def _build_stators(
    col,
    motor_root,
    cutaway_obj,
    total_frames: int,
) -> tuple[bpy.types.Object, bpy.types.Object, list[bpy.types.Object]]:
    """Build C13 stator assembly (7 rear stators): PomB2 anchors, FliL10 cuffs, and PomA5 gears."""
    mat_pomb = get_or_create_material("Mat_M_PomB2", "#F59E0B", roughness=0.34, subsurface=0.08, coat=0.08)
    mat_flil = get_or_create_material("Mat_M_FliL10", "#FACC15", roughness=0.30, subsurface=0.08, coat=0.12)
    mat_poma = get_or_create_material("Mat_M_PomA5", "#FB923C", roughness=0.30, subsurface=0.10, coat=0.12)

    stator_angles = _stator_angles_rad()  # 7 rear stators at k*360/13 - 90 deg

    # 1. Stationary Motor_PomB2_StatorAnchors (TM stalks + PG-embedded PomB_C dimer clasping MotX tip)
    anchors_obj = _create_mesh_object("Motor_PomB2_StatorAnchors", col, motor_root, mat_pomb)
    bm_b = bmesh.new()

    for psi in stator_angles:
        c_p, s_p = math.cos(psi), math.sin(psi)
        e_r = Vector((0.0, c_p, s_p))
        e_t = Vector((0.0, -s_p, c_p))
        cy, cz = STATOR_RADIUS * c_p, STATOR_RADIUS * s_p

        # 2 parallel PomB TM/periplasmic stalk helices fitting inside PomA5 bore (r_in=1.65)
        for side in (-1.0, 1.0):
            off = e_t * (0.72 * side)
            _add_cylinder_x(
                bm_b,
                (cy + off.y, cz + off.z),
                -34.0,
                -19.6,
                0.62,
                0.70,
                n_seg=12,
            )

        # PG-embedded dimeric PomB_C OmpA-like head (x in [-20.2, -14.8]) clasping MotX arm tip (r=19.5)
        head_stations = [
            (-20.2, 22.0, 25.0, 1.55),
            (-18.8, 19.35, 25.6, 1.85),  # inward clasp wrapping MotX arm tip at r=19.5
            (-16.8, 19.35, 25.6, 1.85),
            (-14.8, 21.8, 24.8, 1.40),
        ]
        h_secs = []
        for x_s, ri, ro, hw in head_stations:
            rm = 0.5 * (ri + ro)
            h_secs.append([
                Vector((x_s, 0.0, 0.0)) + e_r * ri - e_t * (hw * 0.72),
                Vector((x_s, 0.0, 0.0)) + e_r * ri + e_t * (hw * 0.72),
                Vector((x_s, 0.0, 0.0)) + e_r * rm + e_t * hw,
                Vector((x_s, 0.0, 0.0)) + e_r * ro + e_t * (hw * 0.72),
                Vector((x_s, 0.0, 0.0)) + e_r * ro - e_t * (hw * 0.72),
                Vector((x_s, 0.0, 0.0)) + e_r * rm - e_t * hw,
            ])
        _add_closed_loft(bm_b, h_secs)

    _finalize_bmesh(bm_b, anchors_obj.data, smooth=True)
    _add_cutaway_modifiers(anchors_obj, cutaway_obj, split_angle_deg=38.0, use_self=True)

    # 2. Stationary Motor_FliL10_StatorRings (C10 decameric cuff, OD=10.6, ID=7.8, x in [-28.2, -22.4])
    flil_obj = _create_mesh_object("Motor_FliL10_StatorRings", col, motor_root, mat_flil)
    bm_l = bmesh.new()
    flil_x = [-28.2, -27.4, -25.3, -23.2, -22.4]
    flil_scale = [0.94, 1.00, 1.00, 0.98, 0.92]

    for psi in stator_angles:
        cy, cz = STATOR_RADIUS * math.cos(psi), STATOR_RADIUS * math.sin(psi)

        def r_flil(idx_s, _xs, th):
            lobe = 0.5 * (1.0 - math.cos(10.0 * th))
            return (5.30 - 0.62 * lobe) * flil_scale[idx_s]

        _add_hollow_barrel_x(bm_l, (cy, cz), flil_x, r_in=3.90, r_out_fn=r_flil, n_seg=40)

    _finalize_bmesh(bm_l, flil_obj.data, smooth=True)
    _add_cutaway_modifiers(flil_obj, cutaway_obj, split_angle_deg=38.0)

    # Wire GPU slice-plane shader clip on spinning PomA5 gears (zero per-frame CPU Boolean overhead)
    ng_sl = bpy.data.node_groups.get("NG_Live_Slice_Depth")
    if ng_sl is not None and mat_poma.node_tree is not None:
        nt_p = mat_poma.node_tree
        bsdf_p = nt_p.nodes.get("Principled BSDF")
        if bsdf_p is not None and "Alpha" in bsdf_p.inputs:
            grp_sl = nt_p.nodes.new("ShaderNodeGroup")
            grp_sl.node_tree = ng_sl
            nt_p.links.new(grp_sl.outputs["Hard_Clip_Alpha"], bsdf_p.inputs["Alpha"])
            mat_poma.surface_render_method = "DITHERED"
            mat_poma.use_backface_culling = False

    # 3. All 13 CW-spinning PomA5 pentamers around 360 deg (-85 * 34 / 5 = -578 turns over 2,550f)
    gears: list[bpy.types.Object] = []
    n_seg = N_POMA_LOBES * 6  # 30 segments per gear: crisp 5-fold petals @ half polygon count
    # Local x relative to g_obj.location.x = -34.0:
    # [-4.8, 0.0] -> x_local in [-38.8, -34.0] (9.2 nm OD flared cytoplasmic bell)
    # [ 0.0, +5.8] -> x_local in [-34.0, -28.2] (7.6 nm OD IM 20-TM cylinder)
    x_stations = [-4.8, -3.5, -1.6, -0.2, 0.6, 3.2, 5.8]
    r_base_prof = [3.55, 3.72, 3.70, 3.48, 3.40, 3.42, 3.25]
    r_amp_prof = [0.75, 0.88, 0.85, 0.55, 0.40, 0.38, 0.30]

    for idx, psi in enumerate(stator_angles):
        g_name = f"Motor_PomA5_StatorGear_{idx:02d}"
        g_obj = _create_mesh_object(g_name, col, motor_root, mat_poma)
        g_obj.location = (-34.0, STATOR_RADIUS * math.cos(psi), STATOR_RADIUS * math.sin(psi))

        # Exact planetary gear phase matching 34-tooth FliG_C
        alpha_0 = (39.0 * psi + 4.0 * math.pi) / 5.0

        bm_g = bmesh.new()

        def r_poma(idx_s, _xs, th, _a0=alpha_0):
            return r_base_prof[idx_s] + r_amp_prof[idx_s] * math.cos(N_POMA_LOBES * (th - _a0))

        _add_hollow_barrel_x(bm_g, (0.0, 0.0), x_stations, r_in=1.65, r_out_fn=r_poma, n_seg=n_seg)
        _finalize_bmesh(bm_g, g_obj.data, smooth=True)
        rotor_turns = ROTOR_TURNS_PER_SEC * (float(total_frames) / 30.0)
        _keyframe_linear_rot_x(
            g_obj,
            0.0,
            -2.0 * math.pi * (rotor_turns * N_CRING_TEETH / N_POMA_LOBES),
            total_frames,
        )
        gears.append(g_obj)

    return anchors_obj, flil_obj, gears


# ---------------------------------------------------------------------------
# Stepped Core Hook (FlgE) -> Junction (FlgKL) -> Filament (FlaA) + Sheath + LPS
# ---------------------------------------------------------------------------

def _core_u_samples() -> list[float]:
    us = [1.5 + 1.5 * i for i in range(47)]  # 1.5 .. 70.5
    us.append(72.0)
    n_tail = 640
    us.extend(72.0 + (FILAMENT_END_U - 72.0) * (i / n_tail) for i in range(1, n_tail + 1))
    return us


def _core_outer_radius(u: float) -> float:
    """FlgE hook (18 nm OD) -> FlgK11-FlgL11 junction (18->16 nm) -> FlaA filament (16 nm OD) -> FliD5 cap."""
    if u <= 56.5:
        return 9.0
    if u <= 68.0:
        t = (u - 56.5) / 11.5
        s = 0.5 * (1.0 - math.cos(math.pi * t))
        return 9.0 - 1.0 * s
    if u <= 4792.0:
        return 8.0
    t_cap = min(max((u - 4792.0) / 8.0, 0.0), 1.0)
    return 8.0 - 0.5 * t_cap


def _build_core_hook_filament(col, motor_root, total_frames: int) -> bpy.types.Object:
    """Flagellum_Core_Hook_FlaA: rigid spinning (+2pi*42) stepped L-handed core (FlgE -> FlgKL -> FlaA + FliD5)."""
    mat_flaa = get_or_create_material("Mat_Flagellin_Core", "#F3E8D2", roughness=0.36, subsurface=0.15, coat=0.0)
    mat_flge = get_or_create_material("Mat_FlgE_Hook", "#E2C799", roughness=0.32, subsurface=0.12, coat=0.06)
    obj = _create_mesh_object("Flagellum_Core_Hook_FlaA", col, motor_root, [mat_flge, mat_flaa])
    bm = bmesh.new()

    u_samples = _core_u_samples()
    n_seg = 22  # 11-start compatible
    outer_rings: list[list[bmesh.types.BMVert]] = []
    inner_rings: list[list[bmesh.types.BMVert]] = []

    t_prev = Vector((1.0, 0.0, 0.0))
    n_prev = Vector((0.0, 1.0, 0.0))
    s_arc = 0.0
    c_prev = None

    for idx_u, u in enumerate(u_samples):
        amp = _helix_amp(u)
        damp = _helix_amp_deriv(u)
        ku = HELIX_K_WAVE * u
        ck, sk = math.cos(ku), math.sin(ku)

        center = Vector((u, amp * ck, -amp * sk))
        if c_prev is not None:
            s_arc += (center - c_prev).length
        c_prev = center

        t_vec = Vector((
            1.0,
            damp * ck - HELIX_K_WAVE * amp * sk,
            -damp * sk - HELIX_K_WAVE * amp * ck,
        )).normalized()

        if idx_u == 0:
            n_vec = n_prev.copy()
        else:
            q_rot = t_prev.rotation_difference(t_vec)
            n_vec = (q_rot @ n_prev)
            n_vec = (n_vec - t_vec * n_vec.dot(t_vec)).normalized()
        b_vec = t_vec.cross(n_vec).normalized()
        t_prev = t_vec
        n_prev = n_vec

        r_nom = _core_outer_radius(u)
        r_in = 1.0  # 2.0 nm ID central export lumen
        o_ring = []
        i_ring = []
        for j in range(n_seg):
            phi = 2.0 * math.pi * j / n_seg
            if u <= 56.5:
                # 11-start FlgE hook groove (max r <= 9.00)
                groove = 0.5 * (1.0 - math.cos(11.0 * (phi - 0.14 * s_arc)))
                ro = r_nom - 0.24 * groove
            elif u <= 68.0:
                # FlgK11-FlgL11 junction ring relief
                groove = 0.5 * (1.0 - math.cos(11.0 * (phi - 0.08 * s_arc)))
                step = 0.18 * math.sin(math.pi * (u - 56.5) / 11.5)
                ro = r_nom - 0.16 * groove + step * 0.0
            elif u <= 4792.0:
                # 11-start FlaA-E protofilaments (max r <= 8.00)
                groove = 0.5 * (1.0 - math.cos(11.0 * (phi - 0.05 * s_arc)))
                ro = r_nom - 0.18 * groove
            else:
                # FliD5 pentameric distal tip cap
                lobe5 = 0.5 * (1.0 - math.cos(5.0 * phi))
                ro = r_nom - 0.45 * lobe5

            dir_rad = math.cos(phi) * n_vec + math.sin(phi) * b_vec
            o_ring.append(bm.verts.new(center + dir_rad * ro))
            i_ring.append(bm.verts.new(center + dir_rad * r_in))

        outer_rings.append(o_ring)
        inner_rings.append(i_ring)

    for s_i in range(len(u_samples) - 1):
        mat_idx = 0 if u_samples[s_i] < 68.0 else 1
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            fo = bm.faces.new((
                outer_rings[s_i][j], outer_rings[s_i][jn],
                outer_rings[s_i + 1][jn], outer_rings[s_i + 1][j],
            ))
            fo.material_index = mat_idx
            fi = bm.faces.new((
                inner_rings[s_i][jn], inner_rings[s_i][j],
                inner_rings[s_i + 1][j], inner_rings[s_i + 1][jn],
            ))
            fi.material_index = mat_idx

    for j in range(n_seg):
        jn = (j + 1) % n_seg
        f0 = bm.faces.new((inner_rings[0][j], inner_rings[0][jn], outer_rings[0][jn], outer_rings[0][j]))
        f0.material_index = 0
        f1 = bm.faces.new((outer_rings[-1][j], outer_rings[-1][jn], inner_rings[-1][jn], inner_rings[-1][j]))
        f1.material_index = 1

    _finalize_bmesh(bm, obj.data, smooth=True)
    rotor_turns = ROTOR_TURNS_PER_SEC * (float(total_frames) / 30.0)
    _keyframe_linear_rot_x(obj, 0.0, 2.0 * math.pi * rotor_turns, total_frames)
    return obj


def _build_gn_sheath_tube(mat_sheath: bpy.types.Material) -> bpy.types.NodeTree:
    """Build GN_Flagellum_Sheath_Tube sweeping an exact perpendicular circular tube along the curve."""
    ng_name = "GN_Flagellum_Sheath_Tube"
    ng = bpy.data.node_groups.get(ng_name)
    if ng is None:
        ng = bpy.data.node_groups.new(ng_name, "GeometryNodeTree")
    else:
        ng.nodes.clear()
        ng.links.clear()
        ng.interface.clear()

    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    n_in = ng.nodes.new("NodeGroupInput")
    n_out = ng.nodes.new("NodeGroupOutput")

    n_circ = ng.nodes.new("GeometryNodeCurvePrimitiveCircle")
    n_circ.mode = "RADIUS"
    n_circ.inputs["Resolution"].default_value = 24
    n_circ.inputs["Radius"].default_value = 13.5  # 27.0 nm OD

    n_c2m = ng.nodes.new("GeometryNodeCurveToMesh")
    n_c2m.inputs["Fill Caps"].default_value = False

    n_smooth = ng.nodes.new("GeometryNodeSetShadeSmooth")
    n_smooth.domain = "FACE"
    n_smooth.inputs["Shade Smooth"].default_value = True

    n_setmat = ng.nodes.new("GeometryNodeSetMaterial")
    n_setmat.inputs["Material"].default_value = mat_sheath

    ng.links.new(n_in.outputs["Geometry"], n_c2m.inputs["Curve"])
    ng.links.new(n_circ.outputs["Curve"], n_c2m.inputs["Profile Curve"])
    ng.links.new(n_c2m.outputs["Mesh"], n_smooth.inputs["Geometry"])
    ng.links.new(n_smooth.outputs["Geometry"], n_setmat.inputs["Geometry"])
    ng.links.new(n_setmat.outputs["Geometry"], n_out.inputs["Geometry"])
    return ng


def _build_distal_om_sheath(
    col,
    motor_root,
    mat_sheath: bpy.types.Material,
    total_frames: int,
) -> bpy.types.Object:
    """Flagellum_OM_Sheath: non-spinning shape-keyed distal bilayer (27.0 OD / 16.6 ID, u in [72, 4800])."""
    cdata = bpy.data.curves.new(name="Flagellum_OM_Sheath", type="CURVE")
    cdata.dimensions = "3D"
    cdata.resolution_u = 4
    cdata.twist_mode = "Z_UP"
    cdata.bevel_depth = 0.0

    n_tail = 640
    u_samples = [COLLAR_END_U + (FILAMENT_END_U - COLLAR_END_U) * (i / n_tail) for i in range(n_tail + 1)]

    sp = cdata.splines.new("NURBS")
    sp.points.add(len(u_samples) - 1)
    sp.use_endpoint_u = True
    sp.order_u = 4
    for idx, u in enumerate(u_samples):
        sp.points[idx].co = (u, 0.0, 0.0, 1.0)
        sp.points[idx].radius = 1.0

    obj = bpy.data.objects.new("Flagellum_OM_Sheath", cdata)
    col.objects.link(obj)
    obj.parent = motor_root
    obj.data.materials.append(mat_sheath)

    kb_basis = obj.shape_key_add(name="Basis", from_mix=False)
    kb_cos = obj.shape_key_add(name="Rot_Cos", from_mix=False)
    kb_sin = obj.shape_key_add(name="Rot_Sin", from_mix=False)
    kb_cos.relative_key = kb_basis
    kb_sin.relative_key = kb_basis

    for idx, u in enumerate(u_samples):
        amp = _helix_amp(u)
        ku = HELIX_K_WAVE * u
        y0 = amp * math.cos(ku)
        z0 = -amp * math.sin(ku)
        kb_cos.data[idx].co = (u, y0, z0)
        kb_sin.data[idx].co = (u, -z0, y0)

    _keyframe_helical_shape_keys(obj, kb_cos, kb_sin, total_frames)

    gn_mod = obj.modifiers.new(name="Sheath_Tube", type="NODES")
    gn_mod.node_group = _build_gn_sheath_tube(mat_sheath)

    return obj


def _make_fallback_lps_template(col_cutters) -> bpy.types.Object:
    """Create a lightweight fallback LPS chain template if mol_lps is None."""
    me = bpy.data.meshes.new("Mol_LPS_Fallback_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=6, radius1=1.2, radius2=0.5, depth=18.0,
        matrix=Matrix.Translation((0.0, 9.0, 0.0)) @ Matrix.Rotation(-0.5 * math.pi, 4, "X"),
    )
    bm.to_mesh(me)
    bm.free()
    at = me.attributes.new("u_tip", "FLOAT", "POINT")
    for idx, v in enumerate(me.vertices):
        at.data[idx].value = min(max(v.co.y / 18.0, 0.0), 1.0)
    obj = bpy.data.objects.new("Mol_LPS_Fallback", me)
    col_cutters.objects.link(obj)
    obj.hide_viewport = True
    obj.hide_render = True
    return obj


def _build_gn_flagellum_om_lps(
    mol_lps: bpy.types.Object,
    cutaway_obj: bpy.types.Object,
    total_frames: int,
) -> bpy.types.NodeTree:
    """Flicker-free GN node tree placing flexible LPS O-antigen along u in [3.5, 4800] w/ non-spinning wave."""
    ng_name = "GN_Flagellum_OM_LPS"
    ng = bpy.data.node_groups.get(ng_name)
    if ng is None:
        ng = bpy.data.node_groups.new(ng_name, "GeometryNodeTree")
    else:
        ng.nodes.clear()
        ng.links.clear()
        ng.interface.clear()

    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    n_in = ng.nodes.new("NodeGroupInput")
    n_out = ng.nodes.new("NodeGroupOutput")

    def _attr(name, dtype="FLOAT"):
        n = ng.nodes.new("GeometryNodeInputNamedAttribute")
        n.data_type = dtype
        n.inputs[0].default_value = name
        return n.outputs[0]

    def _math(op, a=None, b=None):
        n = ng.nodes.new("ShaderNodeMath")
        n.operation = op
        if a is not None:
            if isinstance(a, (int, float)):
                n.inputs[0].default_value = float(a)
            else:
                ng.links.new(a, n.inputs[0])
        if b is not None:
            if isinstance(b, (int, float)):
                n.inputs[1].default_value = float(b)
            else:
                ng.links.new(b, n.inputs[1])
        return n.outputs[0]

    def _vmath(op, a=None, b=None, scale=None):
        n = ng.nodes.new("ShaderNodeVectorMath")
        n.operation = op
        if a is not None:
            if isinstance(a, tuple):
                n.inputs[0].default_value = a
            else:
                ng.links.new(a, n.inputs[0])
        if b is not None:
            if isinstance(b, tuple):
                n.inputs[1].default_value = b
            else:
                ng.links.new(b, n.inputs[1])
        if scale is not None:
            if isinstance(scale, (int, float)):
                n.inputs[3].default_value = float(scale)
            else:
                ng.links.new(scale, n.inputs[3])
        return n.outputs[1] if op in ("LENGTH", "DISTANCE", "DOT_PRODUCT") else n.outputs[0]

    def _cxyz(x=0.0, y=0.0, z=0.0):
        n = ng.nodes.new("ShaderNodeCombineXYZ")
        for idx, val in ((0, x), (1, y), (2, z)):
            if isinstance(val, (int, float)):
                n.inputs[idx].default_value = float(val)
            else:
                ng.links.new(val, n.inputs[idx])
        return n.outputs[0]

    u_ax = _attr("u_ax")
    phi = _attr("phi")
    r_surf = _attr("r_surf")
    amp_u = _attr("amp_u")
    damp_u = _attr("damp_u")

    n_clk = ng.nodes.new("GeometryNodeGroup")
    n_clk.node_tree = get_or_create_bio_clock()
    frame = n_clk.outputs["Bio_Frame"]

    # theta = 2*pi * rotor_turns * frame / total_frames = (2*pi / 30) * frame (1.0 Hz)
    rotor_turns = ROTOR_TURNS_PER_SEC * (float(total_frames) / 30.0)
    theta = _math("MULTIPLY", frame, (2.0 * math.pi * rotor_turns) / float(total_frames))
    phase = _math("SUBTRACT", _math("MULTIPLY", u_ax, HELIX_K_WAVE), theta)
    cp = _math("COSINE", phase)
    sp = _math("SINE", phase)

    # Left-handed centerline: (u, amp*cos(ku - theta), -amp*sin(ku - theta))
    cy = _math("MULTIPLY", amp_u, cp)
    cz = _math("MULTIPLY", _math("MULTIPLY", amp_u, sp), -1.0)
    center = _cxyz(u_ax, cy, cz)

    # Tangent vector T = normalize((1, damp*cp - k*amp*sp, -damp*sp - k*amp*cp))
    ka = _math("MULTIPLY", amp_u, HELIX_K_WAVE)
    ty = _math("SUBTRACT", _math("MULTIPLY", damp_u, cp), _math("MULTIPLY", ka, sp))
    tz = _math("SUBTRACT", _math("MULTIPLY", _math("MULTIPLY", damp_u, sp), -1.0), _math("MULTIPLY", ka, cp))
    t_vec = _vmath("NORMALIZE", _cxyz(1.0, ty, tz))

    # Non-spinning Z-Up orthonormal frame around T
    n1 = _vmath("NORMALIZE", _vmath("CROSS_PRODUCT", (0.0, 0.0, 1.0), t_vec))
    n2 = _vmath("NORMALIZE", _vmath("CROSS_PRODUCT", t_vec, n1))
    n_out_surf = _vmath(
        "NORMALIZE",
        _vmath("ADD", _vmath("SCALE", n1, scale=_math("COSINE", phi)), _vmath("SCALE", n2, scale=_math("SINE", phi))),
    )
    pos_surf = _vmath("ADD", center, _vmath("SCALE", n_out_surf, scale=r_surf))

    # Live 3D cutaway mask using RELATIVE transform of Cutaway_PoleToPole on basal sheath (u < 72.5)
    n_cutinfo = ng.nodes.new("GeometryNodeObjectInfo")
    n_cutinfo.transform_space = "RELATIVE"
    n_cutinfo.inputs["Object"].default_value = cutaway_obj

    rv_cut = ng.nodes.new("FunctionNodeRotateVector")
    rv_cut.inputs["Vector"].default_value = (0.0, 1.0, 0.0)
    ng.links.new(n_cutinfo.outputs["Rotation"], rv_cut.inputs["Rotation"])

    d_slice_rel = _vmath("DOT_PRODUCT", _vmath("SUBTRACT", pos_surf, n_cutinfo.outputs["Location"]), rv_cut.outputs["Vector"])

    is_basal = _math("LESS_THAN", u_ax, COLLAR_END_U + 0.5)
    in_front = _math("LESS_THAN", d_slice_rel, 2.5)
    del_sel = _math("MULTIPLY", is_basal, in_front)
    if "GN_Eval_Slice_Plane" in bpy.data.node_groups:
        grp_sl = ng.nodes.new("GeometryNodeGroup")
        grp_sl.node_tree = bpy.data.node_groups["GN_Eval_Slice_Plane"]
        b_not = ng.nodes.new("FunctionNodeBooleanMath")
        b_not.operation = "NOT"
        ng.links.new(grp_sl.outputs["Keep_For_GI"], b_not.inputs[0])
        b_and1 = ng.nodes.new("FunctionNodeBooleanMath")
        b_and1.operation = "AND"
        ng.links.new(b_not.outputs[0], b_and1.inputs[0])
        ng.links.new(is_basal, b_and1.inputs[1])
        b_and2 = ng.nodes.new("FunctionNodeBooleanMath")
        b_and2.operation = "AND"
        ng.links.new(b_and1.outputs[0], b_and2.inputs[0])
        ng.links.new(in_front, b_and2.inputs[1])
        del_sel = b_and2.outputs[0]

    n_setp = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(n_in.outputs["Geometry"], n_setp.inputs["Geometry"])
    ng.links.new(pos_surf, n_setp.inputs["Position"])

    n_del = ng.nodes.new("GeometryNodeDeleteGeometry")
    ng.links.new(n_setp.outputs["Geometry"], n_del.inputs["Geometry"])
    ng.links.new(del_sel, n_del.inputs["Selection"])

    align_axis = "Y"
    if mol_lps is not None and mol_lps.type == "MESH" and len(mol_lps.data.vertices) > 0:
        xs = [v.co.x for v in mol_lps.data.vertices]
        ys = [v.co.y for v in mol_lps.data.vertices]
        zs = [v.co.z for v in mol_lps.data.vertices]
        spans = {"X": max(xs) - min(xs), "Y": max(ys) - min(ys), "Z": max(zs) - min(zs)}
        align_axis = max(spans, key=spans.get)

    n_align = ng.nodes.new("FunctionNodeAlignRotationToVector")
    n_align.axis = align_axis
    n_align.pivot_axis = "AUTO"
    ng.links.new(n_out_surf, n_align.inputs["Vector"])

    # Pure GPU-instanced O-antigen angular sway (zero RealizeInstances)
    n_pos_p = ng.nodes.new("GeometryNodeInputPosition")
    n_noise = ng.nodes.new("ShaderNodeTexNoise")
    n_noise.noise_dimensions = "4D"
    n_noise.noise_type = "FBM"
    n_noise.normalize = True
    n_noise.inputs["Scale"].default_value = 0.05
    n_noise.inputs["Detail"].default_value = 2.0
    n_noise.inputs["Roughness"].default_value = 0.5
    ng.links.new(n_pos_p.outputs["Position"], n_noise.inputs["Vector"])
    ng.links.new(_math("MULTIPLY", frame, 0.09), n_noise.inputs["W"])

    n_sep_n = ng.nodes.new("ShaderNodeSeparateXYZ")
    ng.links.new(n_noise.outputs["Color"], n_sep_n.inputs["Vector"])
    tilt_ax = _vmath(
        "NORMALIZE",
        _cxyz(
            _math("ADD", _math("SUBTRACT", n_sep_n.outputs["X"], 0.5), 0.001),
            0.0,
            _math("SUBTRACT", n_sep_n.outputs["Z"], 0.5),
        ),
    )
    tilt_ang = _math("MULTIPLY", _math("SUBTRACT", n_sep_n.outputs["Y"], 0.5), 0.44)

    n_aa = ng.nodes.new("FunctionNodeAxisAngleToRotation")
    ng.links.new(tilt_ax, n_aa.inputs["Axis"])
    ng.links.new(tilt_ang, n_aa.inputs["Angle"])

    n_rot_comb = ng.nodes.new("FunctionNodeRotateRotation")
    n_rot_comb.rotation_space = "LOCAL"
    ng.links.new(n_align.outputs["Rotation"], n_rot_comb.inputs[0])
    ng.links.new(n_aa.outputs["Rotation"], n_rot_comb.inputs[1])

    n_objinfo = ng.nodes.new("GeometryNodeObjectInfo")
    n_objinfo.inputs["Object"].default_value = mol_lps
    n_objinfo.inputs["As Instance"].default_value = False

    n_inst = ng.nodes.new("GeometryNodeInstanceOnPoints")
    n_inst.inputs["Scale"].default_value = (0.85, 0.85, 0.85)
    ng.links.new(n_del.outputs["Geometry"], n_inst.inputs["Points"])
    ng.links.new(n_objinfo.outputs["Geometry"], n_inst.inputs["Instance"])
    ng.links.new(n_rot_comb.outputs["Rotation"], n_inst.inputs["Rotation"])
    ng.links.new(n_inst.outputs["Instances"], n_out.inputs["Geometry"])
    return ng


def _build_sheath_lps_layer(
    col,
    col_cutters,
    motor_root,
    mol_lps,
    cutaway_obj,
    total_frames: int,
) -> bpy.types.Object:
    """Flagellum_Sheath_LPS: deterministic O-antigen brush down to x_local = +3.5 nm."""
    lps_template = mol_lps if mol_lps is not None else _make_fallback_lps_template(col_cutters)
    rng = random.Random(20261120)

    u_list: list[float] = []
    phi_list: list[float] = []
    r_list: list[float] = []
    amp_list: list[float] = []
    damp_list: list[float] = []

    # Dense collar/bulge coverage from x_local = +3.5 to +72.0 nm
    for i in range(130):
        u = 3.5 + (COLLAR_END_U - 3.5) * (i / 129.0) + rng.uniform(-0.2, 0.2)
        u = min(max(u, 3.5), COLLAR_END_U)
        phi = rng.uniform(0.0, 2.0 * math.pi)
        if u <= 4.5:
            # Outer lip of O-ring cuff (r=16.5 -> 15.0)
            r_surf = 16.5 - 1.5 * ((u - 3.5) / 1.0)
        else:
            _, r_surf = _collar_radii(u)
        u_list.append(u)
        phi_list.append(phi)
        r_list.append(r_surf)
        amp_list.append(_helix_amp(u))
        damp_list.append(_helix_amp_deriv(u))

    # Distal sheath coverage from +72.0 to +4800.0 nm
    n_distal = 1150
    for i in range(n_distal):
        u = COLLAR_END_U + (FILAMENT_END_U - COLLAR_END_U) * ((i + rng.random()) / n_distal)
        u_list.append(u)
        phi_list.append(rng.uniform(0.0, 2.0 * math.pi))
        r_list.append(13.5)
        amp_list.append(_helix_amp(u))
        damp_list.append(_helix_amp_deriv(u))

    me = bpy.data.meshes.new("Flagellum_Sheath_LPS_Mesh")
    me.from_pydata([(u, 0.0, 0.0) for u in u_list], [], [])

    for aname, vals in (
        ("u_ax", u_list),
        ("phi", phi_list),
        ("r_surf", r_list),
        ("amp_u", amp_list),
        ("damp_u", damp_list),
    ):
        at = me.attributes.new(aname, "FLOAT", "POINT")
        for idx, v in enumerate(vals):
            at.data[idx].value = float(v)

    obj = bpy.data.objects.new("Flagellum_Sheath_LPS", me)
    col.objects.link(obj)
    obj.parent = motor_root

    gn_lps = _build_gn_flagellum_om_lps(lps_template, cutaway_obj, total_frames)
    gn_mod = obj.modifiers.new(name="Flagellum_LPS", type="NODES")
    gn_mod.node_group = gn_lps
    return obj


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def build_vibrio_polar_flagellar_motor(
    scene,
    col_flagellum,
    col_cutters,
    p_pole_om,
    u_out,
    mol_lps,
    mat_om,
    total_frames=1260,
    cut_start=355,
    cut_end=415,
    cutaway_obj=None,
):
    """Build a full-360-deg cryo-EM-scaled Vibrio cholerae Na+ polar flagellar motor (1 BU = 1 nm)."""
    fl_lx = Vector(u_out).normalized()
    fl_ly_seed = Vector((0.0, 1.0, 0.0))
    if abs(fl_lx.dot(fl_ly_seed)) > 0.999:
        fl_ly_seed = Vector((0.0, 0.0, 1.0))
    fl_lz = fl_lx.cross(fl_ly_seed).normalized()
    fl_ly = fl_lz.cross(fl_lx).normalized()
    rot_mat3 = Matrix((fl_lx, fl_ly, fl_lz)).transposed()

    motor_root = bpy.data.objects.new("Motor_Polar_Root", None)
    motor_root.empty_display_type = "PLAIN_AXES"
    motor_root.empty_display_size = 20.0
    col_flagellum.objects.link(motor_root)
    motor_root.location = Vector(p_pole_om)
    motor_root.rotation_mode = "XYZ"
    motor_root.rotation_euler = rot_mat3.to_euler("XYZ")

    if cutaway_obj is None:
        cutaway_obj = _build_cutaway_box(col_cutters, motor_root, total_frames, cut_start, cut_end)
    o_ring = _build_o_ring(col_flagellum, motor_root, cutaway_obj)
    h_ring = _build_h_ring(col_flagellum, motor_root, cutaway_obj)
    t_ring = _build_t_ring(col_flagellum, motor_root, cutaway_obj)
    lp_ring = _build_lp_ring(col_flagellum, motor_root, cutaway_obj)
    sheath_collar = _build_sheath_collar(col_flagellum, motor_root, cutaway_obj, mat_om, total_frames)

    drive_rod = _build_drive_rod(col_flagellum, motor_root, total_frames)
    ms_ring = _build_ms_ring(col_flagellum, motor_root, cutaway_obj, total_frames)
    c_ring = _build_c_ring(col_flagellum, motor_root, cutaway_obj, total_frames)
    export_app, flih_spokes = _build_export_apparatus(col_flagellum, motor_root, cutaway_obj, total_frames)

    pom_b2, flil_10, pom_a5_gears = _build_stators(col_flagellum, motor_root, cutaway_obj, total_frames)

    core_hook = _build_core_hook_filament(col_flagellum, motor_root, total_frames)
    mat_sheath = get_or_create_material(
        "Mat_Flagellar_OM_Sheath", "#7A8798", roughness=0.26, subsurface=0.0, coat=0.22, alpha=0.45
    )
    om_sheath = _build_distal_om_sheath(col_flagellum, motor_root, mat_sheath, total_frames)
    sheath_lps = _build_sheath_lps_layer(
        col_flagellum, col_cutters, motor_root, mol_lps, cutaway_obj, total_frames
    )

    objects = [
        o_ring,
        h_ring,
        t_ring,
        lp_ring,
        sheath_collar,
        drive_rod,
        ms_ring,
        c_ring,
        export_app,
        flih_spokes,
        pom_b2,
        flil_10,
        *pom_a5_gears,
        core_hook,
        om_sheath,
        sheath_lps,
    ]

    return {
        "root_obj": motor_root,
        "cutter_obj": cutaway_obj,
        "motor_root": motor_root,
        "cutter": cutaway_obj,
        "objects": objects,
        "portal_radii": {
            "OM": 14.5,
            "PG": 12.5,
            "IM": 11.0,
            "CYTO": 11.0,
        },
    }
