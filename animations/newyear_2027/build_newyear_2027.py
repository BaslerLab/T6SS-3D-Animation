# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Build standalone T6SS_NewYear_2027.blend — Two-Wave Bioluminescent T6SS Fireworks.

Reads the cutaway Vibrio cholerae geometry and real PDB templates read-only from
T6SS_Animation_Short/T6SS_Animation.blend, purges old baked simulation caches, and
constructs a completely self-contained, cache-free 750-frame (25 s @ 30 fps) 3D scene:
  - 10 real-scale full-cell-width dorsal T6SS assemblies (~5x staggered assembly)
  - Style 2 lighting: studio-lit cell during assembly -> dims for fireworks
  - Wave 1 (6 staggered outer/mid sites): organic firing -> effector fireworks -> "HAPPY NEW YEAR"
  - Wave 2 (4 central hero sites): tight finale volley -> starburst -> "2027"
  - Ongoing red ClpV6 disassembly & recycling inside the darkened cell through full completion before frame 750
  - Off-center italic serif sign-off under 2027: "Best wishes from the Basler Lab!"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Quaternion, Vector

NY_DIR = Path(__file__).resolve().parent
REPO_ROOT = NY_DIR.parents[1]
DATA_DIR = REPO_ROOT / "data"
FONTS_DIR = DATA_DIR / "fonts"
METRICS_JSON = DATA_DIR / "pdb_metrics.json"
_CAND_SOURCES = (
    REPO_ROOT / "animations" / "short" / "T6SS_Animation_Short.blend",
    REPO_ROOT / "T6SS_Animation.blend",
    REPO_ROOT / "T6SS_Animation_unbaked.blend",
)
SOURCE_BLEND = next((p for p in _CAND_SOURCES if p.is_file()), _CAND_SOURCES[-1])
OUT_BLEND = NY_DIR / "T6SS_NewYear_2027.blend"

# Exact Vibrio spine geometry from gn_builders.py (1 BU = 1 nm)
BEND_DEG = 40.0
L_ARC = 2350.0
L_HALF = 1175.0
R_OM_MID = 420.0
OM_THICK = 7.5
PG_DEPTH = 16.8
IM_DEPTH = 27.5
CYTO_DEPTH = 33.5
R_CURVE = L_ARC / math.radians(BEND_DEG)
Z_OFFSET = 100.0
Z_ARC_CENTER = Z_OFFSET - R_CURVE

TOTAL_FRAMES = 750
FPS = 30

# Pure 6-color fluorescence spectrum: Red, Cyan, Blue, Yellow, Magenta, Green
FLUOR_SPECTRUM = ("#FF1020", "#00E8FF", "#1855FF", "#FFE600", "#FF00C8", "#00F048")

# Wave 1 (6 outer/mid dorsal sites -> HAPPY NEW YEAR) & Wave 2 (4 central sites -> 2027)
# Tight left/right alternating volley so firework explosions & text assembly stay balanced across X
SITE_CONFIGS = [
    # idx, s_arc, psi_deg, wave, f_init, dur_asm, f_fire, dur_fly, f_lock, burst_xyz, hex_color
    (0, -800.0, 95.0, 1, 10, 78, 162, 36, 355, (-1760.0, -35.0, 1950.0), "#00E8FF"),  # Cyan
    (8, +595.0, 96.0, 1, 20, 88, 170, 37, 362, (+1080.0, -25.0, 2030.0), "#FF1020"),  # Red
    (2, -395.0, 94.5, 1, 16, 74, 178, 36, 368, (-380.0, -20.0, 1910.0), "#FFE600"),   # Yellow
    (9, +800.0, 95.0, 1, 42, 76, 185, 38, 374, (+1760.0, +30.0, 1950.0), "#1855FF"),  # Blue
    (1, -595.0, 96.5, 1, 26, 86, 192, 37, 380, (-1060.0, +25.0, 2040.0), "#00F048"),  # Green
    (7, +395.0, 95.5, 1, 34, 82, 199, 38, 386, (+380.0, +20.0, 1920.0), "#FF00C8"),   # Magenta
    # Wave 2 — 4 central hero sites mapping across '2', '0', '2', '7' (starts 1.5s / 45f earlier -> 0.5s closer to Wave 1)
    (3, -210.0, 95.0, 2, 30, 86, 341, 36, 503, (-650.0, -25.0, 1340.0), "#FFE600"),   # Yellow
    (5, +70.0, 94.5, 2, 38, 84, 344, 36, 508, (+215.0, -20.0, 1380.0), "#00E8FF"),    # Cyan
    (4, -70.0, 96.5, 2, 46, 90, 348, 37, 513, (-215.0, +20.0, 1380.0), "#FF00C8"),    # Magenta
    (6, +210.0, 96.0, 2, 54, 88, 353, 37, 519, (+650.0, +25.0, 1340.0), "#00F048"),   # Green
]

WAVE1_SUB_PALETTE = FLUOR_SPECTRUM
WAVE2_SUB_PALETTE = FLUOR_SPECTRUM


# ---------------------------------------------------------------------------
# Color & curve helpers
# ---------------------------------------------------------------------------
def _hex_lin(hex_rgb: str) -> tuple[float, float, float]:
    h = hex_rgb.lstrip("#")
    r, g, b = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    s2l = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (s2l(r), s2l(g), s2l(b))


def _set_smooth_clamped_handles(id_data) -> None:
    ad = getattr(id_data, "animation_data", None)
    if ad is None or ad.action is None:
        return
    for layer in getattr(ad.action, "layers", ()):
        for strip in getattr(layer, "strips", ()):
            for bag in getattr(strip, "channelbags", ()):
                for fc in bag.fcurves:
                    for kp in fc.keyframe_points:
                        kp.interpolation = "BEZIER"
                        kp.handle_left_type = "AUTO_CLAMPED"
                        kp.handle_right_type = "AUTO_CLAMPED"


def _clear_all_anim(id_data) -> None:
    ad = getattr(id_data, "animation_data", None)
    if ad is not None:
        id_data.animation_data_clear()


# ---------------------------------------------------------------------------
# Geometry Node shorthand helpers
# ---------------------------------------------------------------------------
def _math(ng, op, a=None, b=None, clamp=False):
    n = ng.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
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


def _bmath(ng, op, a=None, b=None):
    n = ng.nodes.new("FunctionNodeBooleanMath")
    n.operation = op
    if a is not None:
        ng.links.new(a, n.inputs[0])
    if b is not None and op != "NOT":
        ng.links.new(b, n.inputs[1])
    return n.outputs[0]


def _vmath(ng, op, a=None, b=None, scale=None):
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


def _map(ng, val, fmin, fmax, tmin, tmax, interp="LINEAR", clamp=True):
    n = ng.nodes.new("ShaderNodeMapRange")
    n.interpolation_type = interp
    n.clamp = clamp
    if isinstance(val, (int, float)):
        n.inputs[0].default_value = float(val)
    else:
        ng.links.new(val, n.inputs[0])
    for idx, x in ((1, fmin), (2, fmax), (3, tmin), (4, tmax)):
        if isinstance(x, (int, float)):
            n.inputs[idx].default_value = float(x)
        else:
            ng.links.new(x, n.inputs[idx])
    return n.outputs[0]


def _mix_vec(ng, fac, a, b):
    n = ng.nodes.new("ShaderNodeMix")
    n.data_type = "VECTOR"
    if isinstance(fac, (int, float)):
        n.inputs[0].default_value = float(fac)
    else:
        ng.links.new(fac, n.inputs[0])
    for idx, x in ((4, a), (5, b)):
        if isinstance(x, tuple):
            n.inputs[idx].default_value = x
        else:
            ng.links.new(x, n.inputs[idx])
    return n.outputs[1]


def _mix_rot(ng, fac, a, b):
    n = ng.nodes.new("ShaderNodeMix")
    n.data_type = "ROTATION"
    if isinstance(fac, (int, float)):
        n.inputs[0].default_value = float(fac)
    else:
        ng.links.new(fac, n.inputs[0])
    ng.links.new(a, n.inputs[8])
    ng.links.new(b, n.inputs[9])
    return n.outputs[3]


def _attr(ng, name, dtype="FLOAT"):
    n = ng.nodes.new("GeometryNodeInputNamedAttribute")
    n.data_type = dtype
    n.inputs[0].default_value = name
    return n.outputs[0]


def _combine_xyz(ng, x=0.0, y=0.0, z=0.0):
    n = ng.nodes.new("ShaderNodeCombineXYZ")
    for idx, v in ((0, x), (1, y), (2, z)):
        if isinstance(v, (int, float)):
            n.inputs[idx].default_value = float(v)
        else:
            ng.links.new(v, n.inputs[idx])
    return n.outputs[0]


def _sep_xyz(ng, vec):
    n = ng.nodes.new("ShaderNodeSeparateXYZ")
    ng.links.new(vec, n.inputs[0])
    return n.outputs[0], n.outputs[1], n.outputs[2]


def _rot_combine(ng, r_base, r_by, space="GLOBAL"):
    rr = ng.nodes.new("FunctionNodeRotateRotation")
    rr.rotation_space = space
    ng.links.new(r_base, rr.inputs[0])
    ng.links.new(r_by, rr.inputs[1])
    return rr.outputs[0]


def _aa_rot(ng, axis_vec, angle_soc):
    aa = ng.nodes.new("FunctionNodeAxisAngleToRotation")
    if isinstance(axis_vec, tuple):
        aa.inputs["Axis"].default_value = axis_vec
    else:
        ng.links.new(axis_vec, aa.inputs["Axis"])
    if isinstance(angle_soc, (int, float)):
        aa.inputs["Angle"].default_value = float(angle_soc)
    else:
        ng.links.new(angle_soc, aa.inputs["Angle"])
    return aa.outputs["Rotation"]


def _smooth_antideriv(ng, a):
    a2 = _math(ng, "MULTIPLY", a, a)
    a3 = _math(ng, "MULTIPLY", a2, a)
    a4 = _math(ng, "MULTIPLY", a2, a2)
    return _math(ng, "SUBTRACT", a3, _math(ng, "MULTIPLY", a4, 0.5))


def _contraction_wave_for_r(ng, r_val, r_wave, hw=6.0):
    w2 = 2.0 * hw
    arg_r = _math(ng, "ADD", _math(ng, "SUBTRACT", r_wave, r_val), hw)
    c_r = _map(ng, arg_r, 0.0, w2, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    rw_m = _math(ng, "SUBTRACT", r_wave, hw)
    u0 = _math(ng, "MINIMUM", _math(ng, "MAXIMUM", rw_m, 0.0), r_val)
    arg_u0 = _math(ng, "ADD", _math(ng, "SUBTRACT", r_wave, u0), hw)
    a_u0 = _math(ng, "DIVIDE", arg_u0, w2, clamp=True)
    a_r = _math(ng, "DIVIDE", arg_r, w2, clamp=True)
    dS = _math(ng, "SUBTRACT", _smooth_antideriv(ng, a_u0), _smooth_antideriv(ng, a_r))
    I_raw = _math(ng, "ADD", u0, _math(ng, "MULTIPLY", dS, w2))
    I_r = _math(ng, "MINIMUM", _math(ng, "MAXIMUM", I_raw, 0.0), r_val)
    return c_r, I_r


def _scene_frame(ng):
    return ng.nodes.new("GeometryNodeInputSceneTime").outputs["Frame"]


def _instance_pts(ng, pts_geo, rot_soc, mol_obj, scale_soc=1.0, selection=None):
    oi = ng.nodes.new("GeometryNodeObjectInfo")
    oi.inputs["Object"].default_value = mol_obj
    iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
    ng.links.new(pts_geo, iop.inputs["Points"])
    ng.links.new(oi.outputs["Geometry"], iop.inputs["Instance"])
    if rot_soc is not None:
        ng.links.new(rot_soc, iop.inputs["Rotation"])
    if isinstance(scale_soc, (int, float)):
        iop.inputs["Scale"].default_value = (float(scale_soc), float(scale_soc), float(scale_soc))
    else:
        ng.links.new(scale_soc, iop.inputs["Scale"])
    if selection is not None:
        ng.links.new(selection, iop.inputs["Selection"])
    return iop.outputs["Instances"]


# ---------------------------------------------------------------------------
# Analytical Vibrio cryo-ET geometry math helpers (exact match to gn_builders.py)
# ---------------------------------------------------------------------------
def vibrio_radius_and_slope(s: float) -> tuple[float, float]:
    """Smooth C-inf cryo-ET curved spherocylinder R_OM(s) and dR/ds."""
    u_raw = max(-0.9992, min(0.9992, s / L_HALF))
    u2 = u_raw * u_raw
    u3 = u2 * u_raw
    u4 = u2 * u2
    om4 = max(1e-6, 1.0 - u4)
    sq4 = math.sqrt(om4)
    tap = 1.0 - 0.08 * u2
    r_om = R_OM_MID * sq4 * tap
    dr_du = R_OM_MID * (((-2.0 * u3) / sq4) * tap - 0.16 * u_raw * sq4)
    return r_om, dr_du / L_HALF


def spine_frame(s: float) -> tuple[Vector, Vector, Vector, Vector]:
    th = s / R_CURVE
    c = Vector((R_CURVE * math.sin(th), 0.0, R_CURVE * (math.cos(th) - 1.0) + Z_OFFSET))
    T = Vector((math.cos(th), 0.0, -math.sin(th))).normalized()
    N = Vector((math.sin(th), 0.0, math.cos(th))).normalized()
    B_front = Vector((0.0, -1.0, 0.0))
    return c, T, N, B_front


def vibrio_surface_point_normal(s: float, psi_rad: float, depth_inward: float = 0.0) -> tuple[Vector, Vector]:
    """Point and exact outward unit normal on the curved cryo-ET Vibrio outer membrane."""
    c, T, N, B_front = spine_frame(s)
    r_om, dr_ds = vibrio_radius_and_slope(s)
    e_rad = (math.cos(psi_rad) * B_front + math.sin(psi_rad) * N).normalized()
    n_out = (e_rad - dr_ds * T).normalized()
    p_om = c + r_om * e_rad
    return p_om - depth_inward * n_out, n_out


def vibrio_r_om(s: float) -> float:
    return vibrio_radius_and_slope(s)[0]


def vibrio_spine_pos(s: float) -> tuple[Vector, Vector, Vector]:
    c, T, N, _ = spine_frame(s)
    return c, T, N


def closest_spine_s(pt: Vector) -> tuple[float, float, Vector]:
    th_raw = math.atan2(pt.x, pt.z - Z_ARC_CENTER)
    s_raw = R_CURVE * th_raw
    s_cl = max(-L_HALF, min(L_HALF, s_raw))
    c, _, _, _ = spine_frame(s_cl)
    return s_raw, s_cl, pt - c


def compute_full_chord_rings(p_om: Vector, ly: Vector, y_base: float, rise_ext: float) -> int:
    """Ray-march inward from p_om along ly to opposite Inner Membrane inner leaflet (CYTO_DEPTH=33.5 nm)."""
    d_hit = 650.0
    for k in range(1, 2201):
        d_test = 200.0 + 0.5 * k
        pt = p_om + d_test * ly
        _, s_cl, v_perp = closest_spine_s(pt)
        r_om_t, _ = vibrio_radius_and_slope(s_cl)
        if v_perp.length >= (r_om_t - CYTO_DEPTH - 2.5):
            d_hit = d_test - 0.5
            break
    return max(120, int((d_hit - y_base) / rise_ext))


def _orthonormal_frame_from_ly(ly_w: Vector) -> tuple[Vector, Vector, Vector, Quaternion]:
    ref = Vector((0.0, 1.0, 0.0)) if abs(ly_w.y) < 0.9 else Vector((1.0, 0.0, 0.0))
    lx_w = ref.cross(ly_w).normalized()
    lz_w = lx_w.cross(ly_w).normalized()
    mat3 = Matrix((lx_w, ly_w, lz_w)).transposed()
    q_base = mat3.to_quaternion()
    return lx_w, ly_w, lz_w, q_base


# ---------------------------------------------------------------------------
# Stage 1: Clean cutaway cell + cache-free membrane layers
# ---------------------------------------------------------------------------
def _freeze_static_membrane_instancer(ob_name: str, mol_name: str) -> None:
    """Replace simulation-zone membrane porin modifier with zero-cache static sliced instancer."""
    ob = bpy.data.objects.get(ob_name)
    mol_ob = bpy.data.objects.get(mol_name)
    if ob is None or mol_ob is None:
        return
    # Remove any old simulation modifiers cleanly
    for m in list(ob.modifiers):
        ob.modifiers.remove(m)

    # Filter vertices to Y >= 2 nm (cutaway intact back half) and store outward surface quaternion
    me = ob.data
    keep_pts = []
    quats = []
    rng = random.Random(hash(ob_name) & 0xFFFF)
    for v in me.vertices:
        p = Vector(v.co)
        if p.y < 2.0:
            continue
        th = math.atan2(p.x, p.z - (Z_OFFSET - R_CURVE))
        s = max(-L_HALF, min(L_HALF, R_CURVE * th))
        c, _, _ = vibrio_spine_pos(s)
        n_out = (p - c)
        if n_out.length < 1e-3:
            n_out = Vector((0.0, 1.0, 0.0))
        else:
            n_out.normalize()
        _, _, _, qb = _orthonormal_frame_from_ly(-n_out)
        q_spin = Quaternion(n_out, rng.uniform(0.0, 2.0 * math.pi)) @ qb
        keep_pts.append(p)
        quats.append(q_spin)

    new_me = bpy.data.meshes.new(ob_name + "_StaticMesh")
    new_me.from_pydata([tuple(p) for p in keep_pts], [], [])
    q_attr = new_me.attributes.new("m_rot", "QUATERNION", "POINT")
    for idx, q in enumerate(quats):
        q_attr.data[idx].value = (q.w, q.x, q.y, q.z)
    ob.data = new_me

    ng_name = f"GN_NY_Static_{ob_name}"
    ng = bpy.data.node_groups.new(ng_name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    q_in = _attr(ng, "m_rot", "QUATERNION")
    inst = _instance_pts(ng, gin.outputs["Geometry"], q_in, mol_ob, scale_soc=1.0)
    ng.links.new(inst, gout.inputs["Geometry"])
    mod = ob.modifiers.new("Static_Mem_GN", "NODES")
    mod.node_group = ng


def _cleanup_materials_for_cinema_and_fireworks() -> None:
    """Lock Cell_Envelope and templates to solid dielectric shaders (never switching into PSF channels) + glow."""
    fm = bpy.data.node_groups.get("NG_Fluorescence_Master")
    if fm is not None:
        _clear_all_anim(fm)
        for n in fm.nodes:
            _clear_all_anim(n)
            if n.name == "Dark_Cytosol_Mode" and hasattr(n, "outputs"):
                n.outputs[0].default_value = 0.0
            elif n.name == "Fluorescence_Master_Gain" and hasattr(n, "outputs"):
                n.outputs[0].default_value = 0.0

    sw = bpy.data.node_groups.get("NG_Site08_Membrane_Window")
    if sw is not None:
        _clear_all_anim(sw)
        for n in sw.nodes:
            _clear_all_anim(n)
            if n.name == "Site08_Window_Mix" and hasattr(n, "outputs"):
                n.outputs[0].default_value = 0.0

    for mat in bpy.data.materials:
        if not mat.node_tree:
            continue
        _clear_all_anim(mat)
        _clear_all_anim(mat.node_tree)
        for n in mat.node_tree.nodes:
            _clear_all_anim(n)

    # Give active T6SS sheaths a gentle emerald luminescence & active ClpV a vivid red glow once lights dim
    glow_specs = (
        ("Mat_Active_Sheath_TssBC", (0.16, 0.92, 0.42, 1.0), ((1, 0.0), (95, 0.0), (160, 0.24), (TOTAL_FRAMES, 0.24))),
        ("Mat_Active_Sheath_DarkStrand", (0.04, 0.55, 0.22, 1.0), ((1, 0.0), (95, 0.0), (160, 0.16), (TOTAL_FRAMES, 0.16))),
        ("Mat_Active_ClpV", (1.0, 0.14, 0.10, 1.0), ((1, 0.0), (95, 0.0), (160, 2.10), (TOTAL_FRAMES, 2.10))),
        ("Mat_Active_TssA", (1.0, 0.42, 0.04, 1.0), ((1, 0.0), (95, 0.0), (160, 0.45), (TOTAL_FRAMES, 0.45))),
        ("Mat_Active_Hcp_Tube", (0.24, 0.65, 1.0, 1.0), ((1, 0.0), (95, 0.0), (160, 1.45), (TOTAL_FRAMES, 1.45))),
        ("Mat_Active_Hcp_Seam", (0.12, 0.38, 0.95, 1.0), ((1, 0.0), (95, 0.0), (160, 1.15), (TOTAL_FRAMES, 1.15))),
        ("Mat_Active_VgrG", (1.0, 0.82, 0.12, 1.0), ((1, 0.0), (95, 0.0), (160, 2.40), (TOTAL_FRAMES, 2.40))),
        ("Mat_Active_PAAR", (1.0, 0.90, 0.28, 1.0), ((1, 0.0), (95, 0.0), (160, 2.80), (TOTAL_FRAMES, 2.80))),
    )
    for mname, e_col, keys in glow_specs:
        mat = bpy.data.materials.get(mname)
        if mat is None or not mat.node_tree:
            continue
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None or "Emission Strength" not in bsdf.inputs:
            continue
        em_in = bsdf.inputs["Emission Strength"]
        for lnk in list(em_in.links):
            mat.node_tree.links.remove(lnk)
        ec_in = bsdf.inputs["Emission Color"]
        for lnk in list(ec_in.links):
            mat.node_tree.links.remove(lnk)
        ec_in.default_value = e_col
        for f, sv in keys:
            em_in.default_value = sv
            em_in.keyframe_insert(data_path="default_value", frame=f)
        _set_smooth_clamped_handles(mat.node_tree)

    # Clear keyframed alpha/fresnel tricks inside Mat_Outer_Membrane / Mat_Inner_Membrane / Mat_PG if any
    # and apply clean CinemaFast dielectric polish (AO + Coat + Distal depth)
    for mat in bpy.data.materials:
        if not mat.node_tree:
            continue
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        is_active = mat.name.startswith("Mat_Active_")
        is_pool = mat.name.startswith("Mat_Pool_")
        if is_active or is_pool:
            bsdf.inputs["Roughness"].default_value = 0.22 if is_active else 0.42
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 0.34 if is_active else 0.04
            if "Subsurface Weight" in bsdf.inputs:
                bsdf.inputs["Subsurface Weight"].default_value = 0.0
        elif mat.name in ("Mat_Outer_Membrane", "Mat_Inner_Membrane"):
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 0.20


def load_clean_cutaway_base() -> tuple[bpy.types.Scene, dict]:
    bpy.ops.wm.open_mainfile(filepath=str(SOURCE_BLEND))
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = TOTAL_FRAMES
    scene.render.fps = FPS
    scene.frame_set(795)

    # Freeze cutter open permanently at f=795 transform and slice Lpp front half cleanly
    cut = bpy.data.objects.get("Cutaway_PoleToPole")
    if cut is not None:
        _clear_all_anim(cut)
        cut.location = (0.0, 0.0, 0.0)
        cut.rotation_euler = (0.0, 0.0, 0.0)

    ev_slice = bpy.data.node_groups.get("GN_Eval_Slice_Plane")
    if ev_slice is not None:
        oi_s = ev_slice.nodes.get("Slice_Object_Info")
        if oi_s is not None and cut is not None:
            oi_s.inputs["Object"].default_value = cut
        b_gi = ev_slice.nodes.get("Keep_Sliced_For_GI")
        if b_gi is not None and hasattr(b_gi, "boolean"):
            b_gi.boolean = False

    lpp = bpy.data.objects.get("Lpp_Lipoprotein_Tethers")
    # PG and Lpp will be rebuilt uniformly pole-to-pole in rebuild_uniform_pg_and_lpp(sites) once sites are computed.

    # Replace simulation-baked membrane layers with cache-free sliced instancers before purging
    _freeze_static_membrane_instancer("OM_OmpU_Porins", "Mol_OmpU_Trimer")
    _freeze_static_membrane_instancer("IM_Integral_Transporters", "Mol_IM_Transporter")
    _freeze_static_membrane_instancer("IM_ATP_Synthase_F1Fo", "Mol_ATP_Synthase_F1Fo")

    # Remove unneeded objects & collections from T6SS_Animation_Short
    drop_cols = (
        "T6SS_Apparatus",
        "T6SS_Pools",
        "Cell_Interior",
        "Annotations_HUD",
        "Annotations_HUD_FluorOverlay",
        "Collection",
        "Lighting",
    )
    for cname in drop_cols:
        col = bpy.data.collections.get(cname)
        if col is None:
            continue
        for ob in list(col.objects):
            if ob.name.startswith("Mol_"):
                col.objects.unlink(ob)
            else:
                bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.collections.remove(col)

    for ob_name in ("Peptidoglycan_Site08_UltraRes", "Camera_Narrative", "Camera_Flagellar_Motor_CloseUp"):
        ob = bpy.data.objects.get(ob_name)
        if ob is not None:
            bpy.data.objects.remove(ob, do_unlink=True)
    pg_base = bpy.data.objects.get("Peptidoglycan_Sacculus")
    if pg_base is not None:
        m_cl = pg_base.modifiers.get("PG_Site08_Cleavage_GN")
        if m_cl is not None:
            pg_base.modifiers.remove(m_cl)

    # Remove unused HUD view layer & PSF compositor
    vl_hud = scene.view_layers.get("HUD_Overlay")
    if vl_hud is not None and len(scene.view_layers) > 1:
        scene.view_layers.remove(vl_hud)
    for sc in list(bpy.data.scenes):
        if sc != scene:
            bpy.data.scenes.remove(sc)

    old_comp = scene.compositing_node_group
    if old_comp is not None:
        scene.compositing_node_group = None
        bpy.data.node_groups.remove(old_comp)

    # Remove old simulation GN trees while preserving live cutaway slice evaluators
    keep_gn_prefixes = ("GN_Porous_PG_Sacculus", "GN_SurfaceBrush_LPS", "GN_Eval_Slice_Plane", "GN_NY_")
    for ng in list(bpy.data.node_groups):
        if ng.type == "GEOMETRY" and not ng.name.startswith(keep_gn_prefixes):
            ng.use_fake_user = False
            bpy.data.node_groups.remove(ng)

    for ob in bpy.data.objects:
        if ob.name.startswith("Mol_"):
            ob.hide_viewport = True
            ob.hide_render = True
            if ob.name == "Mol_LPS_Chain":
                continue
            if not any(m.type == "SUBSURF" for m in ob.modifiers):
                lvl = 2 if ob.name.startswith(("Mol_Active_", "Mol_Baseplate_TssEFGK", "Mol_Membrane_TssJLM")) else 1
                mod = ob.modifiers.new("NY_Subsurf", "SUBSURF")
                mod.levels = lvl
                mod.render_levels = lvl

    _cleanup_materials_for_cinema_and_fireworks()
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    with open(METRICS_JSON, "r", encoding="utf-8") as fh:
        metrics = json.load(fh)
    return scene, metrics


def build_uniform_pg_mesh(
    spacing_nm: float = 5.5,
    exclude_spheres: list[tuple[Vector, float]] | None = None,
    mesh_name: str = "Peptidoglycan_Sacculus_WireMesh",
) -> bpy.types.Mesh:
    """Build continuous uniform (~5.5 nm) pole-to-pole PG sacculus mesh along meridional arc length."""
    exclude_spheres = exclude_spheres or []

    def _is_blocked(pt: Vector) -> bool:
        return any((pt - ctr).length < rad for ctr, rad in exclude_spheres)

    n_prof = 2000
    ths = np.linspace(0.0, math.pi, n_prof)
    s_prof = -L_HALF * np.cos(ths)
    pts_mer: list[Vector] = []
    ax_mer: list[float] = []
    r_mer: list[float] = []
    for i, sv_np in enumerate(s_prof):
        sv = float(sv_np)
        if i == 0:
            c0, T0, _, _ = spine_frame(-L_HALF)
            pt = c0 + PG_DEPTH * T0
            pts_mer.append(pt)
            ax_mer.append(+PG_DEPTH)
            r_mer.append(0.0)
        elif i == n_prof - 1:
            c1, T1, _, _ = spine_frame(+L_HALF)
            pt = c1 - PG_DEPTH * T1
            pts_mer.append(pt)
            ax_mer.append(-PG_DEPTH)
            r_mer.append(0.0)
        else:
            pt, _ = vibrio_surface_point_normal(sv, 0.5 * math.pi, depth_inward=PG_DEPTH)
            c_i, T_i, _, _ = spine_frame(sv)
            d = pt - c_i
            ax_i = d.dot(T_i)
            r_i = (d - ax_i * T_i).length
            pts_mer.append(pt)
            ax_mer.append(ax_i)
            r_mer.append(r_i)

    seg_lens = [0.0] + [(pts_mer[i] - pts_mer[i - 1]).length for i in range(1, n_prof)]
    cum_l = np.cumsum(seg_lens)
    total_l = float(cum_l[-1])
    n_rings = max(120, int(round(total_l / spacing_nm)) - 1)
    ls = np.linspace(spacing_nm, total_l - spacing_nm, n_rings)

    pg_verts: list[tuple[float, float, float]] = []
    pg_edges: list[tuple[int, int]] = []
    pg_rads: list[float] = []
    pg_rings: list[tuple[int, list[int], float]] = []

    c_l, T_l, _, _ = spine_frame(-L_HALF)
    p_pole_l = c_l + PG_DEPTH * T_l
    v_pole_l = -1
    if not _is_blocked(p_pole_l):
        v_pole_l = len(pg_verts)
        pg_verts.append(tuple(p_pole_l))
        pg_rads.append(0.95)

    for ri, lv in enumerate(ls):
        idx = int(np.searchsorted(cum_l, lv))
        idx = max(1, min(n_prof - 1, idx))
        denom = max(1e-9, float(cum_l[idx] - cum_l[idx - 1]))
        t = (float(lv) - float(cum_l[idx - 1])) / denom
        s_v = float(s_prof[idx - 1]) * (1.0 - t) + float(s_prof[idx]) * t
        ax_v = ax_mer[idx - 1] * (1.0 - t) + ax_mer[idx] * t
        r_v = r_mer[idx - 1] * (1.0 - t) + r_mer[idx] * t

        c_v, T_v, N_v, B_front = spine_frame(s_v)
        n_circ = max(6, int(round(2.0 * math.pi * r_v / spacing_nm)))
        damp = math.sin(math.pi * float(lv) / total_l)
        phase_off = 0.5 * (ri % 2)
        ring_vs: list[int] = []
        for ci in range(n_circ):
            psi = 2.0 * math.pi * (ci + phase_off) / n_circ
            ds_w = damp * 0.55 * math.sin(7.0 * psi + 0.40 * ri)
            dr_w = damp * 0.35 * math.sin(5.0 * psi + 0.30 * ri)
            e_rad = math.cos(psi) * B_front + math.sin(psi) * N_v
            pt = c_v + (ax_v + ds_w) * T_v + max(1.0, r_v + dr_w) * e_rad
            if _is_blocked(pt):
                ring_vs.append(-1)
            else:
                vi = len(pg_verts)
                pg_verts.append(tuple(pt))
                pg_rads.append(0.95 if (ri % 2 == 0) else 0.62)
                ring_vs.append(vi)
        pg_rings.append((n_circ, ring_vs, phase_off))

    c_r, T_r, _, _ = spine_frame(+L_HALF)
    p_pole_r = c_r - PG_DEPTH * T_r
    v_pole_r = -1
    if not _is_blocked(p_pole_r):
        v_pole_r = len(pg_verts)
        pg_verts.append(tuple(p_pole_r))
        pg_rads.append(0.95)

    # Polar apex connections
    if v_pole_l >= 0 and pg_rings:
        n0, r0, _ = pg_rings[0]
        for ci in range(0, n0, 2):
            if r0[ci] >= 0:
                pg_edges.append((v_pole_l, r0[ci]))
    if v_pole_r >= 0 and pg_rings:
        nl, rl, _ = pg_rings[-1]
        for ci in range(0, nl, 2):
            if rl[ci] >= 0:
                pg_edges.append((rl[ci], v_pole_r))

    # Circumferential glycan hoops + uniform peptide cross-bridges
    for ri, (n0, r0, ph0) in enumerate(pg_rings):
        for ci in range(n0):
            v0 = r0[ci]
            v1 = r0[(ci + 1) % n0]
            if v0 >= 0 and v1 >= 0:
                pg_edges.append((v0, v1))
        if ri + 1 < len(pg_rings):
            n1, r1, ph1 = pg_rings[ri + 1]
            if n0 <= n1:
                for ci1 in range(n1):
                    if (ri + ci1) % 2 == 0 and r1[ci1] >= 0:
                        u_az = ((ci1 + ph1) / n1) * n0 - ph0
                        ci0 = int(round(u_az)) % n0
                        if r0[ci0] >= 0:
                            pg_edges.append((r0[ci0], r1[ci1]))
            else:
                for ci0 in range(n0):
                    if (ri + ci0) % 2 == 0 and r0[ci0] >= 0:
                        u_az = ((ci0 + ph0) / n0) * n1 - ph1
                        ci1 = int(round(u_az)) % n1
                        if r1[ci1] >= 0:
                            pg_edges.append((r0[ci0], r1[ci1]))

    me = bpy.data.meshes.new(mesh_name)
    me.from_pydata(pg_verts, pg_edges, [])
    at_pgr = me.attributes.new("pg_rad", "FLOAT", "POINT")
    at_pgr.data.foreach_set("value", np.asarray(pg_rads, dtype=np.float32))
    return me


def build_uniform_lpp_tethers_mesh(
    exclude_spheres: list[tuple[Vector, float]] | None = None,
    cut_front_half: bool = False,
    mesh_name: str = "Lpp_Lipoprotein_Tethers_Mesh",
    seed: int = 202709,
) -> bpy.types.Mesh:
    """Build uniform Lpp lipoprotein tethers bridging PG <-> OM inner leaflet continuously around poles."""
    exclude_spheres = exclude_spheres or []
    rng_lpp = random.Random(seed)

    def _is_blocked(pt: Vector) -> bool:
        return any((pt - ctr).length < rad for ctr, rad in exclude_spheres)

    n_prof = 1000
    ths = np.linspace(0.0, math.pi, n_prof)
    s_prof = -L_HALF * np.cos(ths)
    pts_mer: list[Vector] = []
    r_mer: list[float] = []
    for i, sv_np in enumerate(s_prof):
        sv = float(sv_np)
        if i == 0:
            c0, T0, _, _ = spine_frame(-L_HALF)
            pts_mer.append(c0 + PG_DEPTH * T0)
            r_mer.append(0.0)
        elif i == n_prof - 1:
            c1, T1, _, _ = spine_frame(+L_HALF)
            pts_mer.append(c1 - PG_DEPTH * T1)
            r_mer.append(0.0)
        else:
            pt, _ = vibrio_surface_point_normal(sv, 0.5 * math.pi, depth_inward=PG_DEPTH)
            c_i, T_i, _, _ = spine_frame(sv)
            d = pt - c_i
            pts_mer.append(pt)
            r_mer.append((d - d.dot(T_i) * T_i).length)
    seg_lens = [0.0] + [(pts_mer[i] - pts_mer[i - 1]).length for i in range(1, n_prof)]
    cum_l = np.cumsum(seg_lens)
    total_l = float(cum_l[-1])

    bm_lpp = bmesh.new()
    lpp_mids: list[Vector] = []

    def _add_tether(pa: Vector, pb: Vector, rad: float, segs: int) -> None:
        mid = 0.5 * (pa + pb)
        if cut_front_half and mid.y < -1.0:
            return
        if _is_blocked(pa) or _is_blocked(pb):
            return
        if any((mid - m0).length < 3.0 for m0 in lpp_mids[-60:]):
            return
        dvec = pb - pa
        if dvec.length < 2.0:
            return
        lpp_mids.append(mid)
        rot = dvec.normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()
        bmesh.ops.create_cone(
            bm_lpp,
            cap_ends=True,
            cap_tris=False,
            segments=segs,
            radius1=rad,
            radius2=rad,
            depth=dvec.length,
            matrix=Matrix.Translation(mid) @ rot,
        )

    # Rim tethers along uniform meridional arc length (18 nm .. total_l-18 nm, every ~26 nm)
    n_rim = 110
    for lv in np.linspace(18.0, total_l - 18.0, n_rim):
        idx = max(1, min(n_prof - 1, int(np.searchsorted(cum_l, lv))))
        t = (float(lv) - float(cum_l[idx - 1])) / max(1e-9, float(cum_l[idx] - cum_l[idx - 1]))
        sv = float(s_prof[idx - 1]) * (1.0 - t) + float(s_prof[idx]) * t
        rv = r_mer[idx - 1] * (1.0 - t) + r_mer[idx] * t
        # Both dorsal (90 deg) and ventral (270 deg) cutaway rims: back half (Y > 0) requires +d_psi at 90 and -d_psi at 270
        for psi_deg in (90.0, 270.0):
            psi_base = math.radians(psi_deg)
            y_offs = (-14.0, -3.0, 3.0, 14.0) if not cut_front_half else (2.5, 11.0, 20.0)
            sign_y = 1.0 if (not cut_front_half or psi_deg == 90.0) else -1.0
            for y_off in y_offs:
                d_psi = sign_y * y_off / max(16.0, rv)
                pa, _ = vibrio_surface_point_normal(sv, psi_base + d_psi, depth_inward=PG_DEPTH)
                pb, _ = vibrio_surface_point_normal(sv, psi_base + d_psi, depth_inward=OM_THICK)
                _add_tether(pa, pb, rad=0.80, segs=6)

    # Uniform-area random interior/polar surface tethers
    n_rand = 0
    tries = 0
    while n_rand < 440 and tries < 4000:
        tries += 1
        lv = rng_lpp.uniform(8.0, total_l - 8.0)
        idx = max(1, min(n_prof - 1, int(np.searchsorted(cum_l, lv))))
        t = (lv - float(cum_l[idx - 1])) / max(1e-9, float(cum_l[idx] - cum_l[idx - 1]))
        sv = float(s_prof[idx - 1]) * (1.0 - t) + float(s_prof[idx]) * t
        rv = r_mer[idx - 1] * (1.0 - t) + r_mer[idx] * t
        if rng_lpp.random() > min(1.0, rv / R_OM_MID + 0.03):
            continue
        psi_l = rng_lpp.uniform(0.5 * math.pi, 1.5 * math.pi) if cut_front_half else rng_lpp.uniform(0.0, 2.0 * math.pi)
        pa, _ = vibrio_surface_point_normal(sv, psi_l, depth_inward=PG_DEPTH)
        pb, _ = vibrio_surface_point_normal(sv, psi_l, depth_inward=OM_THICK)
        n_before = len(lpp_mids)
        _add_tether(pa, pb, rad=0.72, segs=5)
        if len(lpp_mids) > n_before:
            n_rand += 1

    bmesh.ops.recalc_face_normals(bm_lpp, faces=bm_lpp.faces)
    me = bpy.data.meshes.new(mesh_name)
    bm_lpp.to_mesh(me)
    bm_lpp.free()
    return me


def rebuild_uniform_pg_and_lpp(sites: list[dict]) -> None:
    """Replace Peptidoglycan_Sacculus & Lpp_Lipoprotein_Tethers with continuous 5.5 nm pole-to-pole meshes."""
    excl = [(s["p_om"], 16.5) for s in sites]

    pg_ob = bpy.data.objects.get("Peptidoglycan_Sacculus")
    if pg_ob is not None:
        old_me = pg_ob.data
        new_me = build_uniform_pg_mesh(spacing_nm=5.5, exclude_spheres=excl, mesh_name="Peptidoglycan_Sacculus_Uniform")
        pg_ob.data = new_me
        if old_me and old_me.users == 0:
            bpy.data.meshes.remove(old_me)

    lpp_ob = bpy.data.objects.get("Lpp_Lipoprotein_Tethers")
    if lpp_ob is not None:
        old_lpp = lpp_ob.data
        mats = list(old_lpp.materials) if old_lpp is not None else []
        new_lpp = build_uniform_lpp_tethers_mesh(exclude_spheres=excl, cut_front_half=True, mesh_name="Lpp_Uniform_Half")
        for m in mats:
            new_lpp.materials.append(m)
        lpp_ob.data = new_lpp
        if old_lpp and old_lpp.users == 0:
            bpy.data.meshes.remove(old_lpp)


# ---------------------------------------------------------------------------
# Stage 2: Realistic Lin et al. (2019) Cytoplasmic Pools + 4D Noise Brownian Motion
# ---------------------------------------------------------------------------
def build_cyto_interior(col_ny: bpy.types.Collection) -> None:
    """Create physiological copy-number cytoplasmic pools (no ribosomes) with normal-safe 4D Noise roaming."""
    m_ax = 58.0
    m_rad = 48.0

    def _confine_vibrio_back_half(ng, pos_soc):
        x, y, z = _sep_xyz(ng, pos_soc)
        dz_arc = _math(ng, "SUBTRACT", z, Z_ARC_CENTER)
        th_raw = _math(ng, "ARCTAN2", x, dz_arc)
        s_raw = _math(ng, "MULTIPLY", R_CURVE, th_raw)
        s_lim = L_HALF - m_ax - 2.0
        s_cl = _math(ng, "MINIMUM", _math(ng, "MAXIMUM", s_raw, -s_lim), s_lim)

        th = _math(ng, "DIVIDE", s_cl, R_CURVE)
        sth = _math(ng, "SINE", th)
        cth = _math(ng, "COSINE", th)
        c_sp = _combine_xyz(
            ng,
            _math(ng, "MULTIPLY", R_CURVE, sth),
            0.0,
            _math(ng, "ADD", _math(ng, "MULTIPLY", R_CURVE, _math(ng, "SUBTRACT", cth, 1.0)), Z_OFFSET),
        )
        T_vec = _combine_xyz(ng, cth, 0.0, _math(ng, "MULTIPLY", sth, -1.0))

        # Project onto perpendicular cross-section & confine Y >= 14 nm and |d_perp| <= r_max
        d_raw = _vmath(ng, "SUBTRACT", pos_soc, c_sp)
        d_ax = _vmath(ng, "DOT_PRODUCT", d_raw, T_vec)
        d_perp = _vmath(ng, "SUBTRACT", d_raw, _vmath(ng, "SCALE", T_vec, scale=d_ax))
        dx, dy, dz = _sep_xyz(ng, d_perp)
        dy_back = _math(ng, "MAXIMUM", 14.0, dy)
        d_back = _combine_xyz(ng, dx, dy_back, dz)

        u_c = _math(ng, "MAXIMUM", -0.992, _math(ng, "MINIMUM", 0.992, _math(ng, "DIVIDE", s_cl, L_HALF - m_ax)))
        u2 = _math(ng, "MULTIPLY", u_c, u_c)
        u4 = _math(ng, "MULTIPLY", u2, u2)
        om4 = _math(ng, "MAXIMUM", 1e-4, _math(ng, "SUBTRACT", 1.0, u4))
        tap = _math(ng, "SUBTRACT", 1.0, _math(ng, "MULTIPLY", 0.08, u2))
        r_max = _math(ng, "MAXIMUM", _math(ng, "MULTIPLY", R_OM_MID - m_rad, _math(ng, "MULTIPLY", _math(ng, "SQRT", om4), tap)), 8.0)

        dist = _vmath(ng, "LENGTH", d_back)
        c_fac = _math(ng, "MINIMUM", 1.0, _math(ng, "DIVIDE", r_max, _math(ng, "MAXIMUM", dist, 1e-4)))
        d_cl = _vmath(ng, "SCALE", d_back, scale=c_fac)
        p_cl = _vmath(ng, "ADD", c_sp, d_cl)
        px, py, pz = _sep_xyz(ng, p_cl)
        return _combine_xyz(ng, px, _math(ng, "MAXIMUM", 14.0, py), pz)

    def _build_cyto_gn(ng_name: str, mol_ob: bpy.types.Object, roam_amp: float) -> bpy.types.NodeTree:
        ng = bpy.data.node_groups.new(ng_name, "GeometryNodeTree")
        ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

        gin = ng.nodes.new("NodeGroupInput")
        gout = ng.nodes.new("NodeGroupOutput")
        frame = _scene_frame(ng)
        pos0 = ng.nodes.new("GeometryNodeInputPosition").outputs[0]
        p_rot0 = _attr(ng, "rot0", "QUATERNION")

        # Coarse independent roaming walk + rapid Brownian jitter (Scale=1.0 so W is unattenuated!)
        vec_roam = _vmath(ng, "SCALE", pos0, scale=0.045)
        nz_roam = ng.nodes.new("ShaderNodeTexNoise")
        nz_roam.noise_dimensions = "4D"
        nz_roam.inputs["Scale"].default_value = 1.0
        nz_roam.inputs["Detail"].default_value = 1.0
        nz_roam.inputs["Roughness"].default_value = 0.5
        ng.links.new(vec_roam, nz_roam.inputs["Vector"])
        ng.links.new(_math(ng, "MULTIPLY", frame, 0.028), nz_roam.inputs["W"])
        d_roam = _vmath(ng, "SCALE", _vmath(ng, "SUBTRACT", nz_roam.outputs["Color"], (0.5, 0.5, 0.5)), scale=2.0 * roam_amp)

        vec_fast = _vmath(ng, "SCALE", pos0, scale=0.095)
        nz_fast = ng.nodes.new("ShaderNodeTexNoise")
        nz_fast.noise_dimensions = "4D"
        nz_fast.inputs["Scale"].default_value = 1.0
        nz_fast.inputs["Detail"].default_value = 1.0
        ng.links.new(vec_fast, nz_fast.inputs["Vector"])
        ng.links.new(_math(ng, "MULTIPLY", frame, 0.14), nz_fast.inputs["W"])
        d_fast = _vmath(ng, "SCALE", _vmath(ng, "SUBTRACT", nz_fast.outputs["Color"], (0.5, 0.5, 0.5)), scale=2.0 * 22.0)

        pos_raw = _vmath(ng, "ADD", pos0, _vmath(ng, "ADD", d_roam, d_fast))
        pos_live = _confine_vibrio_back_half(ng, pos_raw)

        sp = ng.nodes.new("GeometryNodeSetPosition")
        ng.links.new(gin.outputs["Geometry"], sp.inputs["Geometry"])
        ng.links.new(pos_live, sp.inputs["Position"])

        # Rapid rotational Brownian tumbling
        ax_raw = _vmath(ng, "SUBTRACT", nz_roam.outputs["Color"], (0.5, 0.5, 0.5))
        ax_n = _vmath(ng, "NORMALIZE", _vmath(ng, "ADD", ax_raw, (0.01, 0.02, 0.03)))
        ang_rot = _math(ng, "MULTIPLY", _math(ng, "SUBTRACT", nz_fast.outputs["Fac"], 0.3), _math(ng, "MULTIPLY", frame, 0.075))
        tumble = _aa_rot(ng, ax_n, ang_rot)
        rot_live = _rot_combine(ng, p_rot0, tumble, space="LOCAL")

        iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
        oi = ng.nodes.new("GeometryNodeObjectInfo")
        oi.inputs["Object"].default_value = mol_ob
        ng.links.new(sp.outputs["Geometry"], iop.inputs["Points"])
        ng.links.new(oi.outputs["Geometry"], iop.inputs["Instance"])
        ng.links.new(rot_live, iop.inputs["Rotation"])
        iop.inputs["Scale"].default_value = (1.0, 1.0, 1.0)
        ng.links.new(iop.outputs["Instances"], gout.inputs["Geometry"])
        return ng

    # Physiological half-cell copy numbers matching Lin et al. (2019) / T6SS_Animation_Short (ribosomes removed)
    pools = (
        ("NY_Pool_TssBC", "Mol_TssBC", 6250, 95.0, 202),
        ("NY_Pool_TssBC_Dark", "Mol_TssBC_DarkGreen", 1250, 95.0, 203),
        ("NY_Pool_Hcp", "Mol_Hcp_Hexamer", 1200, 95.0, 303),
        ("NY_Pool_ClpV", "Mol_ClpV_Hexamer", 260, 85.0, 404),
        ("NY_Pool_VgrG", "Mol_VgrG_PAAR", 160, 80.0, 455),
        ("NY_Pool_Baseplate", "Mol_Baseplate_Wedge", 140, 75.0, 475),
        ("NY_Pool_TssA", "Mol_TssA_Cap", 38, 70.0, 505),
    )
    for name, mol_name, count, amp, seed in pools:
        rng = random.Random(seed)
        pts = []
        rots = []
        s_lim = L_HALF - m_ax - 2.0
        while len(pts) < count:
            s = rng.uniform(-s_lim, s_lim)
            u_c = max(-0.992, min(0.992, s / (L_HALF - m_ax)))
            r_in = (R_OM_MID - m_rad) * math.sqrt(max(1e-4, 1.0 - u_c ** 4)) * (1.0 - 0.08 * u_c * u_c)
            if r_in <= 14.0:
                continue
            rad = r_in * math.sqrt(rng.uniform(0.0, 1.0))
            ang = rng.uniform(0.0, math.pi)  # back half: y >= 0
            y_local = rad * math.sin(ang)
            if y_local < 16.0:
                continue
            z_local = rad * math.cos(ang)
            c, _, n_vec = vibrio_spine_pos(s)
            p = c + Vector((0.0, y_local, 0.0)) + z_local * n_vec
            pts.append((p.x, p.y, p.z))
            q = Quaternion(Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))).normalized(), rng.uniform(0, 6.283))
            rots.append((q.w, q.x, q.y, q.z))

        me = bpy.data.meshes.new(name + "_Mesh")
        me.from_pydata(pts, [], [])
        ra = me.attributes.new("rot0", "QUATERNION", "POINT")
        for i in range(count):
            ra.data[i].value = rots[i]
        ob = bpy.data.objects.new(name, me)
        col_ny.objects.link(ob)
        mod = ob.modifiers.new("CytoDrift", "NODES")
        mod.node_group = _build_cyto_gn(f"GN_NY_Cyto_{name}", bpy.data.objects[mol_name], amp)


# ---------------------------------------------------------------------------
# Stage 3: 10 Real-Scale Dorsal T6SS Sites (Assembly -> Fire -> ClpV Disassembly)
# ---------------------------------------------------------------------------
def compute_dorsal_sites(scene: bpy.types.Scene, metrics: dict) -> list[dict]:
    rise_ext = float(metrics["sheath"]["rise_ext_nm"])
    y_base = float(metrics["vgrg_paar"]["y_base_sheath_hcp"])
    sites = []
    for idx, s_arc, psi_deg, wave, f_init, dur_asm, f_fire, dur_fly, f_lock, burst_xyz, hex_col in SITE_CONFIGS:
        _, T, _, _ = spine_frame(s_arc)
        p_om, n_out = vibrio_surface_point_normal(s_arc, math.radians(psi_deg))
        ly_w = (-n_out).normalized()
        lx_w = T - T.dot(ly_w) * ly_w
        if lx_w.length < 1e-5:
            lx_w = Vector((1.0, 0.0, 0.0))
        lx_w.normalize()
        lz_w = lx_w.cross(ly_w).normalized()
        lx_w = ly_w.cross(lz_w).normalized()
        m4 = Matrix.Translation(p_om) @ Matrix((
            (lx_w.x, ly_w.x, lz_w.x, 0.0),
            (lx_w.y, ly_w.y, lz_w.y, 0.0),
            (lx_w.z, ly_w.z, lz_w.z, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ))
        q_base = m4.to_quaternion()

        n_rings = compute_full_chord_rings(p_om, ly_w, y_base, rise_ext)
        max_d = y_base + n_rings * rise_ext + 5.0
        p_tip = p_om + max_d * ly_w
        _, s_tip_cl, vec_tip = closest_spine_s(p_tip)
        r_om_tip, _ = vibrio_radius_and_slope(s_tip_cl)
        assert vec_tip.length <= r_om_tip - 24.0, f"Site {idx} tip exits cytoplasm: {vec_tip.length:.1f} > {r_om_tip - 24.0:.1f}"

        t_burst = f_fire + dur_fly
        dur_dis = 265.0 if wave == 2 else 195.0
        sites.append({
            "idx": idx,
            "s_arc": s_arc,
            "psi_deg": psi_deg,
            "wave": wave,
            "p_om": p_om,
            "n_out": n_out,
            "lx_w": lx_w,
            "ly_w": ly_w,
            "lz_w": lz_w,
            "q_base": q_base,
            "span_nm": max_d,
            "n_rings": n_rings,
            "f_init": f_init,
            "dur_asm": dur_asm,
            "f_fire": f_fire,
            "dur_fly": dur_fly,
            "t_burst": t_burst,
            "f_lock": f_lock,
            "dur_dis": dur_dis,
            "burst_pos": Vector(burst_xyz),
            "hex_color": hex_col,
        })
    return sites


def _set_point_vec_attr(me, name: str, vecs: list[tuple[float, float, float]]) -> None:
    a = me.attributes.new(name, "FLOAT_VECTOR", "POINT")
    flat = [c for v in vecs for c in v]
    a.data.foreach_set("vector", flat)


def _set_point_float_attr(me, name: str, vals: list[float]) -> None:
    a = me.attributes.new(name, "FLOAT", "POINT")
    a.data.foreach_set("value", vals)


def _set_point_quat_attr(me, name: str, quats: list[tuple[float, float, float, float]]) -> None:
    a = me.attributes.new(name, "QUATERNION", "POINT")
    for i, q in enumerate(quats):
        a.data[i].value = q


def build_t6ss_anchors_and_caps(col_ny: bpy.types.Collection, sites: list[dict], metrics: dict) -> None:
    """Build 10 TssJLM anchors, 10 Baseplates, and 10 Orange TssA caps that track tip growth & undock."""
    rise_ext = float(metrics["sheath"]["rise_ext_nm"])
    y_base = float(metrics["vgrg_paar"]["y_base_sheath_hcp"])

    # Anchors & Baseplates
    pts, rots, t_inits, t_fades = [], [], [], []
    is_bp = []
    for s in sites:
        p = s["p_om"]
        qb = s["q_base"]
        q = (qb.w, qb.x, qb.y, qb.z)
        fade_at = float(s["f_fire"]) + float(s["dur_dis"]) + 25.0
        # TssJLM anchor
        pts.append(tuple(p))
        rots.append(q)
        t_inits.append(float(s["f_init"] - 8))
        t_fades.append(fade_at)
        is_bp.append(0.0)
        # Baseplate docked at y=0 in local site frame
        pts.append(tuple(p))
        rots.append(q)
        t_inits.append(float(s["f_init"] - 4))
        t_fades.append(fade_at)
        is_bp.append(1.0)

    me = bpy.data.meshes.new("NY_T6SS_Anchors_Mesh")
    me.from_pydata(pts, [], [])
    _set_point_quat_attr(me, "q_base", rots)
    _set_point_float_attr(me, "t_init", t_inits)
    _set_point_float_attr(me, "t_fade", t_fades)
    _set_point_float_attr(me, "is_bp", is_bp)
    ob = bpy.data.objects.new("NY_T6SS_Anchors", me)
    col_ny.objects.link(ob)

    ng = bpy.data.node_groups.new("GN_NY_Anchors", "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    frame = _scene_frame(ng)
    q_in = _attr(ng, "q_base", "QUATERNION")
    t_in = _attr(ng, "t_init", "FLOAT")
    t_fd = _attr(ng, "t_fade", "FLOAT")
    bp_f = _attr(ng, "is_bp", "FLOAT")
    sc_in = _map(ng, _math(ng, "SUBTRACT", frame, t_in), 0.0, 10.0, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    sc_out = _map(ng, _math(ng, "SUBTRACT", frame, t_fd), 0.0, 35.0, 1.0, 0.0, interp="SMOOTHSTEP", clamp=True)
    sc = _math(ng, "MULTIPLY", sc_in, sc_out)
    sc_v = _combine_xyz(ng, sc, sc, sc)
    sel_bp = _math(ng, "GREATER_THAN", bp_f, 0.5)
    sel_mc = _bmath(ng, "NOT", sel_bp)
    jg = ng.nodes.new("GeometryNodeJoinGeometry")
    ng.links.new(_instance_pts(ng, gin.outputs["Geometry"], q_in, bpy.data.objects["Mol_Membrane_TssJLM"], sc_v, sel_mc), jg.inputs["Geometry"])
    ng.links.new(_instance_pts(ng, gin.outputs["Geometry"], q_in, bpy.data.objects["Mol_Baseplate_TssEFGK"], sc_v, sel_bp), jg.inputs["Geometry"])
    ng.links.new(jg.outputs["Geometry"], gout.inputs["Geometry"])
    ob.modifiers.new("AnchorsGN", "NODES").node_group = ng

    # Distal TssA12 caps
    cap_pts, cap_ly, cap_q, cap_t0, cap_dur, cap_nr, cap_tf = [], [], [], [], [], [], []
    for s in sites:
        cap_pts.append(tuple(s["p_om"]))
        cap_ly.append(tuple(s["ly_w"]))
        qb = s["q_base"]
        cap_q.append((qb.w, qb.x, qb.y, qb.z))
        cap_t0.append(float(s["f_init"]))
        cap_dur.append(float(s["dur_asm"]))
        cap_nr.append(float(s["n_rings"]))
        cap_tf.append(float(s["f_fire"]))

    me_c = bpy.data.meshes.new("NY_T6SS_Caps_Mesh")
    me_c.from_pydata(cap_pts, [], [])
    _set_point_vec_attr(me_c, "ly_w", cap_ly)
    _set_point_quat_attr(me_c, "q_base", cap_q)
    _set_point_float_attr(me_c, "t_asm0", cap_t0)
    _set_point_float_attr(me_c, "dur_asm", cap_dur)
    _set_point_float_attr(me_c, "n_rings", cap_nr)
    _set_point_float_attr(me_c, "t_fire", cap_tf)
    ob_c = bpy.data.objects.new("NY_T6SS_Caps", me_c)
    col_ny.objects.link(ob_c)

    ng_c = bpy.data.node_groups.new("GN_NY_Caps", "GeometryNodeTree")
    ng_c.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng_c.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng_c.nodes.new("NodeGroupInput")
    gout = ng_c.nodes.new("NodeGroupOutput")
    frame = _scene_frame(ng_c)
    p0 = ng_c.nodes.new("GeometryNodeInputPosition").outputs[0]
    ly_a = _attr(ng_c, "ly_w", "FLOAT_VECTOR")
    q_a = _attr(ng_c, "q_base", "QUATERNION")
    t0_a = _attr(ng_c, "t_asm0", "FLOAT")
    da_a = _attr(ng_c, "dur_asm", "FLOAT")
    nr_a = _attr(ng_c, "n_rings", "FLOAT")
    tf_a = _attr(ng_c, "t_fire", "FLOAT")

    u_asm = _map(ng_c, _math(ng_c, "SUBTRACT", frame, t0_a), 0.0, da_a, 0.0, 1.0, interp="LINEAR", clamp=True)
    r_tip_c = _math(ng_c, "MULTIPLY", nr_a, u_asm)
    y_tip = _math(ng_c, "ADD", y_base + 1.8, _math(ng_c, "MULTIPLY", _math(ng_c, "MAXIMUM", _math(ng_c, "SUBTRACT", r_tip_c, 0.5), 0.0), rise_ext))
    t_det0 = _math(ng_c, "ADD", tf_a, 8.0)
    u_det = _map(ng_c, _math(ng_c, "SUBTRACT", frame, t_det0), 0.0, 22.0, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    y_cap = _math(ng_c, "ADD", y_tip, _math(ng_c, "MULTIPLY", u_det, 22.0))
    pos_cap = _vmath(ng_c, "ADD", p0, _vmath(ng_c, "SCALE", ly_a, scale=y_cap))

    sp = ng_c.nodes.new("GeometryNodeSetPosition")
    ng_c.links.new(gin.outputs["Geometry"], sp.inputs["Geometry"])
    ng_c.links.new(pos_cap, sp.inputs["Position"])

    sc_in = _map(ng_c, _math(ng_c, "SUBTRACT", frame, t0_a), -4.0, 4.0, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    sc_out = _map(ng_c, _math(ng_c, "SUBTRACT", frame, t_det0), 4.0, 26.0, 1.0, 0.0, interp="SMOOTHSTEP", clamp=True)
    sc_c = _math(ng_c, "MULTIPLY", sc_in, sc_out)
    rot_c = _rot_combine(ng_c, q_a, _aa_rot(ng_c, ly_a, _math(ng_c, "MULTIPLY", frame, 0.04)), space="GLOBAL")
    inst = _instance_pts(ng_c, sp.outputs["Geometry"], rot_c, bpy.data.objects["Mol_Active_TssA_Cap"], _combine_xyz(ng_c, sc_c, sc_c, sc_c))
    ng_c.links.new(inst, gout.inputs["Geometry"])
    ob_c.modifiers.new("CapsGN", "NODES").node_group = ng_c


def build_t6ss_sheaths(col_ny: bpy.types.Collection, sites: list[dict], metrics: dict) -> None:
    """Build 10 full-cell-width 6-start TssBC sheaths with ~5x assembly, contraction wave, & uniform ClpV disassembly."""
    rise_ext = float(metrics["sheath"]["rise_ext_nm"])
    rise_con = float(metrics["sheath"]["rise_con_nm"])
    r_ext = float(metrics["sheath"]["R_ext_nm"])
    r_con = float(metrics["sheath"]["R_con_nm"])
    q_tilt_con = Quaternion(metrics["sheath"]["q_tilt_con_wxyz"])
    y_base = float(metrics["vgrg_paar"]["y_base_sheath_hcp"])

    rng = random.Random(202701)
    pts, r_idxs, r_subs, s_idxs, is_darks = [], [], [], [], []
    n_rings_l, t_asm0_l, dur_asm_l, t_fire_l, t_disp_l = [], [], [], [], []
    p_oms, lxs, lys, lzs, q_exts, q_cons, rel_dirs, site_cols = [], [], [], [], [], [], [], []

    for s in sites:
        p_om = s["p_om"]
        lx, ly, lz, qb = s["lx_w"], s["ly_w"], s["lz_w"], s["q_base"]
        qc = qb @ q_tilt_con
        nr = s["n_rings"]
        n_sub = 6 * nr
        jit_s = [(i + rng.random()) / n_sub for i in range(n_sub)]
        rng.shuffle(jit_s)
        site_rgba = (*_hex_lin(s["hex_color"]), 1.0)
        for r in range(nr):
            for st in range(6):
                idx_p = 6 * r + st
                pts.append(tuple(p_om))
                r_idxs.append(float(r))
                r_subs.append(float(r) + float(st) / 6.0)
                s_idxs.append(float(st))
                is_darks.append(1.0 if st == 0 else 0.0)
                n_rings_l.append(float(nr))
                t_asm0_l.append(float(s["f_init"]))
                dur_asm_l.append(float(s["dur_asm"]))
                t_fire_l.append(float(s["f_fire"]))
                # Uniform random ClpV-gated disassembly all along the contracted sheath (no tip-to-base shortening!)
                t_disp_l.append(float(s["f_fire"]) + 24.0 + jit_s[idx_p] * float(s["dur_dis"]))
                p_oms.append(tuple(p_om))
                lxs.append(tuple(lx))
                lys.append(tuple(ly))
                lzs.append(tuple(lz))
                q_exts.append((qb.w, qb.x, qb.y, qb.z))
                q_cons.append((qc.w, qc.x, qc.y, qc.z))
                phi_e = st * (math.pi / 3.0) + r * math.radians(23.5)
                rad_out = (math.cos(phi_e) * lx - math.sin(phi_e) * lz + ly * rng.uniform(-0.25, 0.35)).normalized()
                rel_dirs.append(tuple(rad_out))
                site_cols.append(site_rgba)

    me = bpy.data.meshes.new("NY_T6SS_Sheaths_Mesh")
    me.from_pydata(pts, [], [])
    _set_point_float_attr(me, "r_idx", r_idxs)
    _set_point_float_attr(me, "r_sub", r_subs)
    _set_point_float_attr(me, "s_idx", s_idxs)
    _set_point_float_attr(me, "is_dark", is_darks)
    _set_point_float_attr(me, "n_rings", n_rings_l)
    _set_point_float_attr(me, "t_asm0", t_asm0_l)
    _set_point_float_attr(me, "dur_asm", dur_asm_l)
    _set_point_float_attr(me, "t_fire", t_fire_l)
    _set_point_float_attr(me, "t_dis", t_disp_l)
    _set_point_vec_attr(me, "p_om", p_oms)
    _set_point_vec_attr(me, "lx_w", lxs)
    _set_point_vec_attr(me, "ly_w", lys)
    _set_point_vec_attr(me, "lz_w", lzs)
    _set_point_quat_attr(me, "q_ext", q_exts)
    _set_point_quat_attr(me, "q_con", q_cons)
    _set_point_vec_attr(me, "rel_dir", rel_dirs)
    sc_attr = me.attributes.new("site_col", "FLOAT_COLOR", "POINT")
    for i, c in enumerate(site_cols):
        sc_attr.data[i].color = c

    ob = bpy.data.objects.new("NY_T6SS_Sheaths", me)
    col_ny.objects.link(ob)

    ng = bpy.data.node_groups.new("GN_NY_Sheaths", "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    frame = _scene_frame(ng)

    r_idx = _attr(ng, "r_idx", "FLOAT")
    r_sub = _attr(ng, "r_sub", "FLOAT")
    s_idx = _attr(ng, "s_idx", "FLOAT")
    is_dark = _attr(ng, "is_dark", "FLOAT")
    n_rings = _attr(ng, "n_rings", "FLOAT")
    t_asm0 = _attr(ng, "t_asm0", "FLOAT")
    dur_asm = _attr(ng, "dur_asm", "FLOAT")
    t_fire = _attr(ng, "t_fire", "FLOAT")
    t_dis = _attr(ng, "t_dis", "FLOAT")
    p_om = _attr(ng, "p_om", "FLOAT_VECTOR")
    lx_w = _attr(ng, "lx_w", "FLOAT_VECTOR")
    ly_w = _attr(ng, "ly_w", "FLOAT_VECTOR")
    lz_w = _attr(ng, "lz_w", "FLOAT_VECTOR")
    q_ext = _attr(ng, "q_ext", "QUATERNION")
    q_con = _attr(ng, "q_con", "QUATERNION")
    rel_dir = _attr(ng, "rel_dir", "FLOAT_VECTOR")

    # Fast ~5x helical subunit-by-subunit assembly
    u_poly = _map(ng, _math(ng, "SUBTRACT", frame, t_asm0), 0.0, dur_asm, 0.0, 1.0, interp="LINEAR", clamp=True)
    r_tip = _math(ng, "MULTIPLY", n_rings, u_poly)
    vis_asm = _math(ng, "LESS_THAN", r_sub, _math(ng, "ADD", r_tip, 0.01))
    vis_start = _math(ng, "GREATER_THAN", frame, _math(ng, "SUBTRACT", t_asm0, 1.0))

    # Rapid contraction wave over 5 frames (baseplate -> tip) — exact zero I_r prior to t_fire
    t_w = _map(ng, _math(ng, "SUBTRACT", frame, t_fire), 0.0, 5.0, 0.0, 1.0, interp="LINEAR", clamp=True)
    r_wave = _math(ng, "ADD", _math(ng, "MULTIPLY", t_w, _math(ng, "ADD", n_rings, 12.0)), -6.0)
    c_r, i_r = _contraction_wave_for_r(ng, r_idx, r_wave, hw=6.0)

    d_rise = rise_ext - rise_con
    y_short = _math(ng, "SUBTRACT", _math(ng, "ADD", y_base, _math(ng, "MULTIPLY", r_idx, rise_ext)), _math(ng, "MULTIPLY", i_r, d_rise))
    half_h = _math(ng, "MULTIPLY", 0.5, _math(ng, "ADD", rise_ext, _math(ng, "MULTIPLY", c_r, -d_rise)))
    y_wave = _math(ng, "ADD", y_short, half_h)
    phi_ext = _math(ng, "ADD", _math(ng, "MULTIPLY", s_idx, math.radians(60.0)), _math(ng, "MULTIPLY", r_idx, math.radians(23.5)))
    phi = _math(ng, "ADD", phi_ext, _math(ng, "MULTIPLY", i_r, math.radians(5.9)))
    rad = _math(ng, "ADD", r_ext, _math(ng, "MULTIPLY", c_r, r_con - r_ext))

    ax_pt = _vmath(ng, "ADD", p_om, _vmath(ng, "SCALE", ly_w, scale=y_wave))
    rad_pt = _vmath(ng, "SUBTRACT", _vmath(ng, "SCALE", lx_w, scale=_math(ng, "MULTIPLY", rad, _math(ng, "COSINE", phi))), _vmath(ng, "SCALE", lz_w, scale=_math(ng, "MULTIPLY", rad, _math(ng, "SINE", phi))))
    pos_wave = _vmath(ng, "ADD", ax_pt, rad_pt)
    rot_wave = _rot_combine(ng, _mix_rot(ng, c_r, q_ext, q_con), _aa_rot(ng, ly_w, phi), space="GLOBAL")

    # ClpV unbinding: full-scale radial unbinding outward along rel_dir for first ~28f, smooth dissolve at end
    u_dis = _map(ng, _math(ng, "SUBTRACT", frame, t_dis), 0.0, 36.0, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    pos_out = _vmath(ng, "ADD", pos_wave, _vmath(ng, "SCALE", rel_dir, scale=_math(ng, "MULTIPLY", u_dis, 62.0)))
    rot_out = _rot_combine(ng, rot_wave, _aa_rot(ng, rel_dir, _math(ng, "MULTIPLY", u_dis, 2.2)), space="GLOBAL")

    sp = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(gin.outputs["Geometry"], sp.inputs["Geometry"])
    ng.links.new(pos_out, sp.inputs["Position"])

    # Per-sheath contraction luminescence attributes (s_flash, s_wave) for Cycles/EEVEE shader INSTANCER reads
    dt_f = _math(ng, "SUBTRACT", frame, t_fire)
    up_f = _map(ng, dt_f, -0.5, 2.5, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    dn_f = _map(ng, dt_f, 2.5, 18.0, 1.0, 0.0, interp="SMOOTHSTEP", clamp=True)
    cr_w = _math(ng, "ADD", 0.35, _math(ng, "MULTIPLY", 0.65, c_r))
    s_flash_val = _math(ng, "MULTIPLY", _math(ng, "MULTIPLY", up_f, dn_f), cr_w)
    wave_band = _math(ng, "MULTIPLY", 4.0, _math(ng, "MULTIPLY", c_r, _math(ng, "SUBTRACT", 1.0, c_r)))
    wave_tail = _math(ng, "MULTIPLY", 0.55, _math(ng, "MULTIPLY", c_r, _map(ng, dt_f, 0.0, 10.0, 1.0, 0.0, interp="SMOOTHSTEP", clamp=True)))
    s_wave_val = _math(ng, "ADD", wave_band, wave_tail, clamp=True)

    st_sf = ng.nodes.new("GeometryNodeStoreNamedAttribute")
    st_sf.domain = "POINT"
    st_sf.data_type = "FLOAT"
    st_sf.inputs["Name"].default_value = "s_flash"
    ng.links.new(sp.outputs["Geometry"], st_sf.inputs["Geometry"])
    ng.links.new(s_flash_val, st_sf.inputs["Value"])

    st_sw = ng.nodes.new("GeometryNodeStoreNamedAttribute")
    st_sw.domain = "POINT"
    st_sw.data_type = "FLOAT"
    st_sw.inputs["Name"].default_value = "s_wave"
    ng.links.new(st_sf.outputs["Geometry"], st_sw.inputs["Geometry"])
    ng.links.new(s_wave_val, st_sw.inputs["Value"])

    sc_f = _map(ng, u_dis, 0.78, 1.0, 1.0, 0.0, interp="SMOOTHSTEP", clamp=True)
    sc_v = _combine_xyz(ng, sc_f, sc_f, sc_f)
    vis_alive = _bmath(ng, "AND", _bmath(ng, "AND", vis_asm, vis_start), _math(ng, "LESS_THAN", u_dis, 0.99))
    is_con = _math(ng, "GREATER_THAN", c_r, 0.5)
    is_ext = _bmath(ng, "NOT", is_con)
    sel_dark = _math(ng, "GREATER_THAN", is_dark, 0.5)
    sel_bright = _bmath(ng, "NOT", sel_dark)

    jg = ng.nodes.new("GeometryNodeJoinGeometry")
    for cond, m_name in (
        (_bmath(ng, "AND", vis_alive, _bmath(ng, "AND", is_ext, sel_bright)), "Mol_Active_TssBC"),
        (_bmath(ng, "AND", vis_alive, _bmath(ng, "AND", is_ext, sel_dark)), "Mol_Active_TssBC_DarkGreen"),
        (_bmath(ng, "AND", vis_alive, _bmath(ng, "AND", is_con, sel_bright)), "Mol_Active_TssBC_Con"),
        (_bmath(ng, "AND", vis_alive, _bmath(ng, "AND", is_con, sel_dark)), "Mol_Active_TssBC_Con_DarkGreen"),
    ):
        ng.links.new(_instance_pts(ng, st_sw.outputs["Geometry"], rot_out, bpy.data.objects[m_name], sc_v, cond), jg.inputs["Geometry"])
    ng.links.new(jg.outputs["Geometry"], gout.inputs["Geometry"])
    ob.modifiers.new("SheathsGN", "NODES").node_group = ng


def build_t6ss_clpv(col_ny: bpy.types.Collection, sites: list[dict], metrics: dict) -> None:
    """Build ~100 glowing red ClpV6 hexamers per contracted sheath completing disassembly before frame 750."""
    rise_con = float(metrics["sheath"]["rise_con_nm"])
    y_base = float(metrics["vgrg_paar"]["y_base_sheath_hcp"])
    rng = random.Random(202702)

    p_starts, p_docks, rots, t_arr0, t_arr1, t_rel0, t_rel1 = [], [], [], [], [], [], []
    for s in sites:
        p_om = s["p_om"]
        lx, ly, lz, qb = s["lx_w"], s["ly_w"], s["lz_w"], s["q_base"]
        con_len = s["n_rings"] * rise_con
        n_clpv = max(48, int(round(s["n_rings"] * 0.56)))
        for k in range(n_clpv):
            yd = (y_base + 5.0) + k * ((con_len - 12.0) / max(1, n_clpv - 1))
            phi_d = math.radians(k * 98.0 + 15.0)
            rad_dir = (math.cos(phi_d) * lx - math.sin(phi_d) * lz).normalized()
            p_dock = p_om + ly * yd + rad_dir * 18.2
            p_start = p_dock + rad_dir * rng.uniform(55.0, 115.0) + Vector((rng.uniform(-30, 30), rng.uniform(8, 45), rng.uniform(-30, 30)))
            if p_start.y < 12.0:
                p_start.y = 12.0 + rng.uniform(4.0, 30.0)

            q_face = Vector((-math.cos(phi_d), 0.0, math.sin(phi_d))).to_track_quat("Y", "Z")
            q_dock = qb @ q_face
            p_starts.append(tuple(p_start))
            p_docks.append(tuple(p_dock))
            rots.append((q_dock.w, q_dock.x, q_dock.y, q_dock.z))
            cv_jit = rng.random()
            t_in_start = float(s["f_fire"]) + 6.0 + cv_jit * 10.0
            t_arr0.append(t_in_start)
            t_arr1.append(t_in_start + 12.0)
            t_out_start = float(s["f_fire"]) + 72.0 + cv_jit * (float(s["dur_dis"]) - 25.0)
            t_rel0.append(t_out_start)
            t_rel1.append(t_out_start + 30.0)

    me = bpy.data.meshes.new("NY_T6SS_ClpV_Mesh")
    me.from_pydata(p_starts, [], [])
    _set_point_vec_attr(me, "p_dock", p_docks)
    _set_point_quat_attr(me, "q_dock", rots)
    _set_point_float_attr(me, "t_arr0", t_arr0)
    _set_point_float_attr(me, "t_arr1", t_arr1)
    _set_point_float_attr(me, "t_rel0", t_rel0)
    _set_point_float_attr(me, "t_rel1", t_rel1)
    ob = bpy.data.objects.new("NY_T6SS_ClpV", me)
    col_ny.objects.link(ob)

    ng = bpy.data.node_groups.new("GN_NY_ClpV", "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    frame = _scene_frame(ng)
    p0 = ng.nodes.new("GeometryNodeInputPosition").outputs[0]
    p_dock = _attr(ng, "p_dock", "FLOAT_VECTOR")
    q_dock = _attr(ng, "q_dock", "QUATERNION")
    ta0 = _attr(ng, "t_arr0", "FLOAT")
    ta1 = _attr(ng, "t_arr1", "FLOAT")
    tr0 = _attr(ng, "t_rel0", "FLOAT")
    tr1 = _attr(ng, "t_rel1", "FLOAT")

    u_in = _map(ng, frame, ta0, ta1, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    u_out = _map(ng, frame, tr0, tr1, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    pos_1 = _mix_vec(ng, u_in, p0, p_dock)
    pos_2 = _mix_vec(ng, u_out, pos_1, p0)

    sp = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(gin.outputs["Geometry"], sp.inputs["Geometry"])
    ng.links.new(pos_2, sp.inputs["Position"])

    sc_in = _map(ng, frame, ta0, _math(ng, "ADD", ta0, 6.0), 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    sc_out = _map(ng, frame, tr0, tr1, 1.0, 0.0, interp="SMOOTHSTEP", clamp=True)
    sc_f = _math(ng, "MULTIPLY", sc_in, sc_out)
    rot_live = _rot_combine(ng, q_dock, _aa_rot(ng, (0.0, 1.0, 0.0), _math(ng, "MULTIPLY", frame, 0.06)), space="LOCAL")
    inst = _instance_pts(
        ng,
        sp.outputs["Geometry"],
        rot_live,
        bpy.data.objects["Mol_Active_ClpV_Hexamer"],
        _combine_xyz(ng, sc_f, sc_f, sc_f),
        _math(ng, "GREATER_THAN", sc_f, 0.02),
    )
    ng.links.new(inst, gout.inputs["Geometry"])
    ob.modifiers.new("ClpVGN", "NODES").node_group = ng


def build_t6ss_innertube(col_ny: bpy.types.Collection, sites: list[dict], metrics: dict) -> None:
    """Build internal Hcp6 + VgrG-PAAR inside the cell only; ejects cleanly out OM (0 left behind)."""
    rise_ext = float(metrics["sheath"]["rise_ext_nm"])
    y_base = float(metrics["vgrg_paar"]["y_base_sheath_hcp"])
    vgrg_dock_y = float(metrics["vgrg_paar"]["vgrg_dock_y"])

    pts, p_oms, lys, q_bases = [], [], [], []
    t_asm0s, dur_asms, t_fires, n_rings_l = [], [], [], []
    r_fracs, y_docks, is_vgrg = [], [], []

    for s in sites:
        p_om = s["p_om"]
        ly = s["ly_w"]
        qb = s["q_base"]
        q_tup = (qb.w, qb.x, qb.y, qb.z)
        nr = s["n_rings"]
        nr_hcp = nr - 2

        # VgrG-PAAR spike tip
        pts.append(tuple(p_om))
        p_oms.append(tuple(p_om))
        lys.append(tuple(ly))
        q_bases.append(q_tup)
        t_asm0s.append(float(s["f_init"]))
        dur_asms.append(float(s["dur_asm"]))
        t_fires.append(float(s["f_fire"]))
        n_rings_l.append(float(nr))
        r_fracs.append(0.0)
        y_docks.append(vgrg_dock_y)
        is_vgrg.append(1.0)

        # Stack of real Hcp hexamer rings flush inside the extended sheath
        for r in range(nr_hcp):
            pts.append(tuple(p_om))
            p_oms.append(tuple(p_om))
            lys.append(tuple(ly))
            q_bases.append(q_tup)
            t_asm0s.append(float(s["f_init"]))
            dur_asms.append(float(s["dur_asm"]))
            t_fires.append(float(s["f_fire"]))
            n_rings_l.append(float(nr))
            r_fracs.append(float(r) / max(1.0, float(nr_hcp)))
            y_docks.append(y_base + float(r) * rise_ext)
            is_vgrg.append(0.0)

    me = bpy.data.meshes.new("NY_T6SS_InnerTube_Mesh")
    me.from_pydata(pts, [], [])
    _set_point_vec_attr(me, "p_om", p_oms)
    _set_point_vec_attr(me, "ly_w", lys)
    _set_point_quat_attr(me, "q_base", q_bases)
    _set_point_float_attr(me, "t_asm0", t_asm0s)
    _set_point_float_attr(me, "dur_asm", dur_asms)
    _set_point_float_attr(me, "t_fire", t_fires)
    _set_point_float_attr(me, "n_rings", n_rings_l)
    _set_point_float_attr(me, "r_frac", r_fracs)
    _set_point_float_attr(me, "y_dock", y_docks)
    _set_point_float_attr(me, "is_vgrg", is_vgrg)

    ob = bpy.data.objects.new("NY_T6SS_InnerTube", me)
    col_ny.objects.link(ob)

    ng = bpy.data.node_groups.new("GN_NY_InnerTube", "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    frame = _scene_frame(ng)

    p0 = _attr(ng, "p_om", "FLOAT_VECTOR")
    ly_w = _attr(ng, "ly_w", "FLOAT_VECTOR")
    q_base = _attr(ng, "q_base", "QUATERNION")
    t_asm0 = _attr(ng, "t_asm0", "FLOAT")
    dur_asm = _attr(ng, "dur_asm", "FLOAT")
    t_fire = _attr(ng, "t_fire", "FLOAT")
    n_rings = _attr(ng, "n_rings", "FLOAT")
    r_frac = _attr(ng, "r_frac", "FLOAT")
    y_dock = _attr(ng, "y_dock", "FLOAT")
    v_flag = _attr(ng, "is_vgrg", "FLOAT")

    u_poly = _map(ng, _math(ng, "SUBTRACT", frame, t_asm0), 0.0, dur_asm, 0.0, 1.0, interp="LINEAR", clamp=True)
    vis_asm = _math(ng, "LESS_THAN", r_frac, _math(ng, "ADD", u_poly, 0.002))
    vis_start = _math(ng, "GREATER_THAN", frame, _math(ng, "SUBTRACT", t_asm0, 0.5))

    # Rapid 6-frame ejection flush out of the outer membrane (y_cur drops cleanly <= 2.0 and vanishes)
    u_ej = _map(ng, frame, t_fire, _math(ng, "ADD", t_fire, 6.0), 0.0, 1.0, interp="LINEAR", clamp=True)
    l_travel = _math(ng, "ADD", _math(ng, "MULTIPLY", n_rings, rise_ext), 75.0)
    y_cur = _math(ng, "SUBTRACT", y_dock, _math(ng, "MULTIPLY", u_ej, l_travel))
    pos_cur = _vmath(ng, "ADD", p0, _vmath(ng, "SCALE", ly_w, scale=y_cur))

    sp = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(gin.outputs["Geometry"], sp.inputs["Geometry"])
    ng.links.new(pos_cur, sp.inputs["Position"])

    vis_inside = _math(ng, "GREATER_THAN", y_cur, 2.0)
    vis_all = _bmath(ng, "AND", _bmath(ng, "AND", vis_asm, vis_start), vis_inside)
    sel_v = _math(ng, "GREATER_THAN", v_flag, 0.5)
    sel_h = _bmath(ng, "NOT", sel_v)

    jg = ng.nodes.new("GeometryNodeJoinGeometry")
    ng.links.new(_instance_pts(ng, sp.outputs["Geometry"], q_base, bpy.data.objects["Mol_Active_VgrG_PAAR"], 1.0, _bmath(ng, "AND", vis_all, sel_v)), jg.inputs["Geometry"])
    ng.links.new(_instance_pts(ng, sp.outputs["Geometry"], q_base, bpy.data.objects["Mol_Active_Hcp_Hexamer"], 1.0, _bmath(ng, "AND", vis_all, sel_h)), jg.inputs["Geometry"])
    ng.links.new(jg.outputs["Geometry"], gout.inputs["Geometry"])
    ob.modifiers.new("InnerTubeGN", "NODES").node_group = ng


# ---------------------------------------------------------------------------
# Stage 4: Effector Fireworks, Hybrid-Glow Text, & Fancy Basler Lab Sign-Off
# ---------------------------------------------------------------------------
def _sample_font_surface_points(
    text: str,
    font_path: Path,
    size_nm: float,
    center_xyz: tuple[float, float, float],
    n_samples: int,
    seed: int,
) -> list[Vector]:
    """Sample ~32% crisp boundary-edge + ~68% area-weighted interior target points for pure-particle text."""
    fd = bpy.data.curves.new("TmpSampleFont", "FONT")
    fd.body = text
    fd.font = bpy.data.fonts.load(str(font_path), check_existing=True)
    fd.align_x = "CENTER"
    fd.align_y = "CENTER"
    fd.size = float(size_nm)
    fd.space_character = 1.06
    fd.extrude = 0.0
    fd.bevel_depth = 0.0

    ob = bpy.data.objects.new("TmpSampleFont", fd)
    bpy.context.scene.collection.objects.link(ob)
    ob.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.curves.remove(fd)

    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    cx, cy, cz = center_xyz
    # Compute mesh bbox center in object space after 90 deg X rotation: local (x, y) -> world (x, +y -> z)
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    x_mid = 0.5 * (min(xs) + max(xs))
    y_mid = 0.5 * (min(ys) + max(ys))

    edge_segs = []
    edge_lens = []
    for e in bm.edges:
        if len(e.link_faces) == 1:
            va, vb = e.verts[0].co, e.verts[1].co
            pa = Vector((va.x - x_mid + cx, cy, va.y - y_mid + cz))
            pb = Vector((vb.x - x_mid + cx, cy, vb.y - y_mid + cz))
            elen = (pb - pa).length
            if elen > 1e-6:
                edge_segs.append((pa, pb))
                edge_lens.append(elen)

    tris = []
    areas = []
    for f in bm.faces:
        a = f.calc_area()
        if a > 1e-6:
            tris.append(tuple(Vector((v.co.x - x_mid + cx, cy, v.co.y - y_mid + cz)) for v in f.verts))
            areas.append(a)
    bm.free()
    bpy.data.meshes.remove(me)

    cum_area = np.cumsum(np.asarray(areas, dtype=np.float64))
    cum_area /= cum_area[-1]
    rng = random.Random(seed)
    pts: list[Vector] = []

    n_edge = int(round(0.34 * n_samples)) if edge_segs else 0
    if n_edge > 0:
        cum_edge = np.cumsum(np.asarray(edge_lens, dtype=np.float64))
        cum_edge /= cum_edge[-1]
        for _ in range(n_edge):
            ei = int(np.searchsorted(cum_edge, rng.random(), side="right"))
            ei = min(ei, len(edge_segs) - 1)
            pa, pb = edge_segs[ei]
            pt = pa.lerp(pb, rng.random())
            pt.x += rng.uniform(-2.0, 2.0)
            pt.y += rng.uniform(-6.0, 6.0)
            pt.z += rng.uniform(-2.0, 2.0)
            pts.append(pt)

    for _ in range(n_samples - len(pts)):
        u_tri = rng.random()
        ti = int(np.searchsorted(cum_area, u_tri, side="right"))
        ti = min(ti, len(tris) - 1)
        p0, p1, p2 = tris[ti]
        r1 = math.sqrt(rng.random())
        r2 = rng.random()
        pt = (1.0 - r1) * p0 + (r1 * (1.0 - r2)) * p1 + (r1 * r2) * p2
        pt.y += rng.uniform(-7.0, 7.0)
        pts.append(pt)
    return pts


def _make_firework_instance_templates(col_ny: bpy.types.Collection) -> tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    """Create 3 crisp faceted firework sparkle meshes reading INSTANCER p_color & p_glow attributes."""
    def _build_fw_mat(name: str, rough: float, coat: float) -> bpy.types.Material:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf.inputs["Roughness"].default_value = rough
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = coat
        at_col = nt.nodes.new("ShaderNodeAttribute")
        at_col.attribute_type = "INSTANCER"
        at_col.attribute_name = "p_color"
        at_glow = nt.nodes.new("ShaderNodeAttribute")
        at_glow.attribute_type = "INSTANCER"
        at_glow.attribute_name = "p_glow"
        nt.links.new(at_col.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(at_col.outputs["Color"], bsdf.inputs["Emission Color"])
        nt.links.new(at_glow.outputs["Fac"], bsdf.inputs["Emission Strength"])
        return mat

    mat_ring = _build_fw_mat("Mat_NY_FW_SparkleRing", 0.25, 0.15)
    mat_diamond = _build_fw_mat("Mat_NY_FW_SparkleDiamond", 0.25, 0.15)
    mat_star = _build_fw_mat("Mat_NY_FW_SparkleStar", 0.25, 0.15)

    def _finish_sparkle(bm: bmesh.types.BMesh, name: str, mat: bpy.types.Material, smooth: bool) -> bpy.types.Object:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new(name + "_Mesh")
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = smooth
        me.materials.append(mat)
        ob = bpy.data.objects.new(name, me)
        ob.hide_viewport = True
        ob.hide_render = True
        col_ny.objects.link(ob)
        return ob

    # 1. FW_Sparkle_Ring (luminous Hcp-inspired micro-ring torus, R=4.0 nm, r=1.35 nm)
    bm_r = bmesh.new()
    n_maj, n_min = 12, 8
    r_maj, r_min = 4.0, 1.35
    ring_verts = []
    for i in range(n_maj):
        th = 2.0 * math.pi * i / n_maj
        ct, st = math.cos(th), math.sin(th)
        tube = []
        for j in range(n_min):
            ph = 2.0 * math.pi * j / n_min
            rad = r_maj + r_min * math.cos(ph)
            tube.append(bm_r.verts.new((rad * ct, r_min * math.sin(ph), rad * st)))
        ring_verts.append(tube)
    for i in range(n_maj):
        i1 = (i + 1) % n_maj
        for j in range(n_min):
            j1 = (j + 1) % n_min
            bm_r.faces.new((ring_verts[i][j], ring_verts[i1][j], ring_verts[i1][j1], ring_verts[i][j1]))
    ob_ring = _finish_sparkle(bm_r, "FW_Sparkle_Ring", mat_ring, smooth=True)

    # 2. FW_Sparkle_Diamond (faceted gem octahedron sparkle, radius 4.4 nm)
    bm_d = bmesh.new()
    bmesh.ops.create_icosphere(bm_d, subdivisions=1, radius=4.4)
    for v in bm_d.verts:
        v.co.z *= 1.25
    ob_diamond = _finish_sparkle(bm_d, "FW_Sparkle_Diamond", mat_diamond, smooth=False)

    # 3. FW_Sparkle_Star (6-point faceted firework starburst crystal, tip radius 5.2 nm)
    bm_s = bmesh.new()
    c_r = 1.65
    corners = [
        bm_s.verts.new((sx * c_r, sy * c_r, sz * c_r))
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
        for sz in (-1.0, 1.0)
    ]
    def _ci(sx, sy, sz):
        return (4 if sx > 0 else 0) + (2 if sy > 0 else 0) + (1 if sz > 0 else 0)

    tip_r = 5.2
    face_quads = (
        ((+tip_r, 0, 0), (_ci(1, -1, -1), _ci(1, 1, -1), _ci(1, 1, 1), _ci(1, -1, 1))),
        ((-tip_r, 0, 0), (_ci(-1, -1, 1), _ci(-1, 1, 1), _ci(-1, 1, -1), _ci(-1, -1, -1))),
        ((0, +tip_r, 0), (_ci(-1, 1, -1), _ci(-1, 1, 1), _ci(1, 1, 1), _ci(1, 1, -1))),
        ((0, -tip_r, 0), (_ci(-1, -1, 1), _ci(-1, -1, -1), _ci(1, -1, -1), _ci(1, -1, 1))),
        ((0, 0, +tip_r), (_ci(-1, -1, 1), _ci(1, -1, 1), _ci(1, 1, 1), _ci(-1, 1, 1))),
        ((0, 0, -tip_r), (_ci(-1, 1, -1), _ci(1, 1, -1), _ci(1, -1, -1), _ci(-1, -1, -1))),
    )
    for tip_xyz, q_idxs in face_quads:
        vt = bm_s.verts.new(tip_xyz)
        for k in range(4):
            bm_s.faces.new((corners[q_idxs[k]], corners[q_idxs[(k + 1) % 4]], vt))
    ob_star = _finish_sparkle(bm_s, "FW_Sparkle_Star", mat_star, smooth=False)
    return ob_ring, ob_diamond, ob_star


def build_typography_and_fireworks(col_ny: bpy.types.Collection, sites: list[dict]) -> None:
    """Build all self-assembling pure-particle multicolored firework sparkles and centered Basler Lab sign-off."""
    bold_font = FONTS_DIR / "DejaVuSans-Bold.ttf"
    italic_font = FONTS_DIR / "LiberationSerif-Italic.ttf"

    # Sample 3D letter targets for pure-particle HAPPY NEW YEAR & 2027
    pts_hny = _sample_font_surface_points("HAPPY NEW YEAR", bold_font, 560.0, (0.0, 0.0, 1970.0), 3600, seed=2701)
    pts_2027 = _sample_font_surface_points("2027", bold_font, 920.0, (0.0, 0.0, 1360.0), 2400, seed=2702)

    wave1_sites = [s for s in sites if s["wave"] == 1]
    wave2_sites = [s for s in sites if s["wave"] == 2]
    wave2_palette = WAVE2_SUB_PALETTE

    rng = random.Random(202703)
    p_launches, p_ctrl1, p_ctrl2, p_bursts, p_vels, p_targets = [], [], [], [], [], []
    t_fires, t_bursts, t_locks = [], [], []
    p_colors, p_types, p_seeds, is_embers = [], [], [], []

    # Trail tap storage (~30% of letter sparkles + 100% of embers -> 4 time-lagged comet taps)
    tr_launches, tr_c1, tr_c2, tr_bursts, tr_vels, tr_targets = [], [], [], [], [], []
    tr_tf, tr_tb, tr_tl, tr_cols, tr_seeds, tr_em, tr_lags, tr_taps = [], [], [], [], [], [], [], []

    def _add_particle(site: dict, tgt: Vector, color_hex: str, ptype: float, ember: bool) -> None:
        r_l = _hex_lin(color_hex)
        # Tight multiplicative jitter preserves pure fluorescence channels (zero stays zero -> no white wash)
        r = max(0.0, min(1.0, r_l[0] * rng.uniform(0.92, 1.04)))
        g = max(0.0, min(1.0, r_l[1] * rng.uniform(0.92, 1.04)))
        b = max(0.0, min(1.0, r_l[2] * rng.uniform(0.92, 1.04)))

        pb = site["burst_pos"] + Vector((rng.uniform(-35, 35), rng.uniform(-25, 25), rng.uniform(-35, 35)))
        # Collimated launch tangent strictly out of p_om along n_out before fanning to sky burst apex
        fan_exit = Vector((rng.uniform(-0.07, 0.07), rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04)))
        dir_exit = (site["n_out"] + fan_exit).normalized()
        dist_sky = (pb - site["p_om"]).length
        c1 = site["p_om"] + dir_exit * (0.34 * dist_sky + rng.uniform(-45.0, 55.0))
        c2 = pb - (pb - site["p_om"]).normalized() * (0.20 * dist_sky) + Vector((rng.uniform(-145.0, 145.0), rng.uniform(-45.0, 45.0), rng.uniform(-65.0, 65.0)))

        # Spherical Fibonacci-like burst velocity for wide radial firework shell expansion
        theta = rng.uniform(0.0, 2.0 * math.pi)
        cos_phi = rng.uniform(-0.92, 0.92)
        sin_phi = math.sqrt(max(0.0, 1.0 - cos_phi * cos_phi))
        speed = rng.uniform(280.0, 580.0) if not ember else rng.uniform(320.0, 680.0)
        vel = Vector((sin_phi * math.cos(theta), sin_phi * math.sin(theta) * 0.45, cos_phi)) * speed

        tf_v = float(site["f_fire"]) + rng.uniform(0.0, 5.0)
        tb_v = float(site["t_burst"]) + rng.uniform(-3.0, 3.0)
        tl_v = float(site["f_lock"]) + rng.uniform(-14.0, +18.0)
        sd_v = rng.uniform(0.0, 100.0)
        em_v = 1.0 if ember else 0.0

        p_launches.append(tuple(site["p_om"]))
        p_ctrl1.append(tuple(c1))
        p_ctrl2.append(tuple(c2))
        p_bursts.append(tuple(pb))
        p_vels.append(tuple(vel))
        p_targets.append(tuple(tgt))
        t_fires.append(tf_v)
        t_bursts.append(tb_v)
        t_locks.append(tl_v)
        p_colors.append((r, g, b, 1.0))
        p_types.append(float(ptype))
        p_seeds.append(sd_v)
        is_embers.append(em_v)

        if ember or rng.random() < 0.30:
            for k_tap, (lag_v, sc_tap) in enumerate(((1.5, 0.72), (3.1, 0.52), (4.9, 0.36), (7.0, 0.22))):
                fade_col = 1.0 - 0.14 * k_tap
                rc = r * fade_col
                gc = g * fade_col
                bc = b * fade_col
                tr_launches.append(tuple(site["p_om"]))
                tr_c1.append(tuple(c1))
                tr_c2.append(tuple(c2))
                tr_bursts.append(tuple(pb))
                tr_vels.append(tuple(vel))
                tr_targets.append(tuple(tgt))
                tr_tf.append(tf_v)
                tr_tb.append(tb_v)
                tr_tl.append(tl_v)
                tr_cols.append((rc, gc, bc, 1.0))
                tr_seeds.append(sd_v)
                tr_em.append(em_v)
                tr_lags.append(lag_v)
                tr_taps.append(sc_tap)

    # Wave 1 & Wave 2 shuffled evenly across all respective burst sites (zero left-vs-right imbalance!)
    rng.shuffle(pts_hny)
    for idx_p, tgt in enumerate(pts_hny):
        best_s = wave1_sites[idx_p % len(wave1_sites)]
        col_h = best_s["hex_color"] if rng.random() < 0.45 else rng.choice(WAVE1_SUB_PALETTE)
        rv = rng.random()
        pt = 0.0 if rv < 0.34 else (1.0 if rv < 0.68 else 2.0)
        _add_particle(best_s, tgt, col_h, pt, ember=False)

    rng.shuffle(pts_2027)
    for idx_p, tgt in enumerate(pts_2027):
        best_s = wave2_sites[idx_p % len(wave2_sites)]
        col_h = best_s["hex_color"] if rng.random() < 0.45 else rng.choice(wave2_palette)
        rv = rng.random()
        pt = 0.0 if rv < 0.34 else (1.0 if rv < 0.68 else 2.0)
        _add_particle(best_s, tgt, col_h, pt, ember=False)

    # Ambient multicolored weeping-willow embers from all 10 bursts
    for s in sites:
        n_em = 45 if s["wave"] == 1 else 75
        pal = WAVE1_SUB_PALETTE if s["wave"] == 1 else wave2_palette
        for _ in range(n_em):
            col_h = s["hex_color"] if rng.random() < 0.45 else rng.choice(pal)
            _add_particle(s, s["burst_pos"], col_h, 1.0 if rng.random() < 0.5 else 2.0, ember=True)

    me_fw = bpy.data.meshes.new("NY_Firework_Particles_Mesh")
    me_fw.from_pydata(p_launches, [], [])
    _set_point_vec_attr(me_fw, "p_ctrl1", p_ctrl1)
    _set_point_vec_attr(me_fw, "p_ctrl2", p_ctrl2)
    _set_point_vec_attr(me_fw, "p_burst", p_bursts)
    _set_point_vec_attr(me_fw, "p_vel", p_vels)
    _set_point_vec_attr(me_fw, "p_target", p_targets)
    _set_point_float_attr(me_fw, "t_fire", t_fires)
    _set_point_float_attr(me_fw, "t_burst", t_bursts)
    _set_point_float_attr(me_fw, "t_lock", t_locks)
    c_attr = me_fw.attributes.new("p_color", "FLOAT_COLOR", "POINT")
    for i, c in enumerate(p_colors):
        c_attr.data[i].color = c
    _set_point_float_attr(me_fw, "p_type", p_types)
    _set_point_float_attr(me_fw, "p_seed", p_seeds)
    _set_point_float_attr(me_fw, "is_ember", is_embers)

    ob_fw = bpy.data.objects.new("NY_Firework_Particles", me_fw)
    col_ny.objects.link(ob_fw)

    ob_hcp, ob_eff, ob_vgrg = _make_firework_instance_templates(col_ny)

    def _eval_firework_motion(ng, eval_frame, p_launch, p_c1, p_c2, p_burst, p_vel, p_target, t_fire, t_burst, t_lock, p_seed, ember_f):
        # 1. Individual fanned cubic Bezier trajectory with high exit velocity at t_fire (1 - (1 - u)^2)
        u_lin = _map(ng, eval_frame, t_fire, t_burst, 0.0, 1.0, interp="LINEAR", clamp=True)
        one_m = _math(ng, "SUBTRACT", 1.0, u_lin)
        u_fly = _math(ng, "SUBTRACT", 1.0, _math(ng, "MULTIPLY", one_m, one_m))
        b01 = _mix_vec(ng, u_fly, p_launch, p_c1)
        b12 = _mix_vec(ng, u_fly, p_c1, p_c2)
        b23 = _mix_vec(ng, u_fly, p_c2, p_burst)
        c01 = _mix_vec(ng, u_fly, b01, b12)
        c12 = _mix_vec(ng, u_fly, b12, b23)
        pos_trail = _mix_vec(ng, u_fly, c01, c12)

        # 2. Post-burst radial firework expansion & downward cascade over +1s (+30f) before rearranging
        dt_b = _math(ng, "MAXIMUM", 0.0, _math(ng, "SUBTRACT", eval_frame, t_burst))
        drag_u = _math(ng, "MULTIPLY", 1.22, _math(ng, "SUBTRACT", 1.0, _math(ng, "EXPONENT", _math(ng, "DIVIDE", dt_b, -28.0))))
        dt_shell = _math(ng, "MULTIPLY", 46.0, _math(ng, "SUBTRACT", 1.0, _math(ng, "EXPONENT", _math(ng, "DIVIDE", dt_b, -34.0))))
        grav_z_ne = _math(ng, "MULTIPLY", -0.16, _math(ng, "MULTIPLY", dt_shell, dt_shell))
        dt_em = _math(ng, "MULTIPLY", 65.0, _math(ng, "SUBTRACT", 1.0, _math(ng, "EXPONENT", _math(ng, "DIVIDE", dt_b, -45.0))))
        grav_z_em = _math(ng, "MULTIPLY", -0.17, _math(ng, "MULTIPLY", dt_em, dt_em))
        is_ember_b = _math(ng, "GREATER_THAN", ember_f, 0.5)
        grav_z = _math(ng, "ADD", _math(ng, "MULTIPLY", _math(ng, "SUBTRACT", 1.0, ember_f), grav_z_ne), _math(ng, "MULTIPLY", ember_f, grav_z_em))
        pos_shell = _vmath(ng, "ADD", _vmath(ng, "ADD", p_burst, _vmath(ng, "SCALE", p_vel, scale=drag_u)), _combine_xyz(ng, 0.0, 0.0, grav_z))

        # 3. Smooth rearrangement from outward+downward firework shell -> typography target [t_burst+52 .. t_lock]
        t_conv0 = _math(ng, "ADD", t_burst, 52.0)
        u_conv = _map(ng, eval_frame, t_conv0, t_lock, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
        swirl_amp = _math(ng, "MULTIPLY", _math(ng, "MULTIPLY", u_conv, _math(ng, "SUBTRACT", 1.0, u_conv)), 42.0)
        sw_ang = _math(ng, "ADD", p_seed, _math(ng, "MULTIPLY", u_conv, 2.2))
        swirl_vec = _combine_xyz(
            ng,
            _math(ng, "MULTIPLY", _math(ng, "COSINE", sw_ang), swirl_amp),
            _math(ng, "MULTIPLY", _math(ng, "SINE", sw_ang), _math(ng, "MULTIPLY", swirl_amp, 0.35)),
            _math(ng, "MULTIPLY", _math(ng, "SINE", _math(ng, "ADD", sw_ang, 1.5)), _math(ng, "MULTIPLY", swirl_amp, 0.55)),
        )
        pos_conv_raw = _vmath(ng, "ADD", _mix_vec(ng, u_conv, pos_shell, p_target), swirl_vec)

        # Gentle living micro-drift after locking into letters
        u_locked = _map(ng, eval_frame, t_lock, _math(ng, "ADD", t_lock, 18.0), 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
        ph_hold = _math(ng, "ADD", _math(ng, "MULTIPLY", eval_frame, 0.07), p_seed)
        hold_wob = _combine_xyz(
            ng,
            _math(ng, "MULTIPLY", _math(ng, "SINE", ph_hold), 3.2),
            _math(ng, "MULTIPLY", _math(ng, "COSINE", _math(ng, "MULTIPLY", ph_hold, 0.8)), 3.2),
            _math(ng, "MULTIPLY", _math(ng, "SINE", _math(ng, "MULTIPLY", ph_hold, 1.2)), 3.2),
        )
        pos_text = _vmath(ng, "ADD", pos_conv_raw, _vmath(ng, "SCALE", hold_wob, scale=u_locked))

        is_post_burst = _math(ng, "GREATER_THAN", eval_frame, _math(ng, "SUBTRACT", t_burst, 0.01))
        pos_non_ember = _mix_vec(ng, is_post_burst, pos_trail, pos_text)
        pos_final = _mix_vec(ng, is_ember_b, pos_non_ember, _mix_vec(ng, is_post_burst, pos_trail, pos_shell))
        return pos_final, u_fly, dt_b, u_conv, u_locked, is_post_burst

    def _apply_cell_exclusion(ng, pos_in, dt_b_in, margin: float = 40.0):
        """Push post-burst particles radially outside the curved Vibrio OM envelope."""
        px_e, py_e, pz_e = _sep_xyz(ng, pos_in)
        th_raw_e = _math(ng, "ARCTAN2", px_e, _math(ng, "SUBTRACT", pz_e, Z_ARC_CENTER))
        s_cl_e = _math(ng, "MINIMUM", _math(ng, "MAXIMUM", _math(ng, "MULTIPLY", R_CURVE, th_raw_e), -L_HALF), L_HALF)
        th_e = _math(ng, "DIVIDE", s_cl_e, R_CURVE)
        c_sp_e = _combine_xyz(
            ng,
            _math(ng, "MULTIPLY", R_CURVE, _math(ng, "SINE", th_e)),
            0.0,
            _math(ng, "ADD", _math(ng, "MULTIPLY", R_CURVE, _math(ng, "SUBTRACT", _math(ng, "COSINE", th_e), 1.0)), Z_OFFSET),
        )
        v_rel_e = _vmath(ng, "SUBTRACT", pos_in, c_sp_e)
        dist_e = _vmath(ng, "LENGTH", v_rel_e)
        u_c_e = _math(ng, "MAXIMUM", -0.9992, _math(ng, "MINIMUM", 0.9992, _math(ng, "DIVIDE", s_cl_e, L_HALF)))
        u2_e = _math(ng, "MULTIPLY", u_c_e, u_c_e)
        om4_e = _math(ng, "MAXIMUM", 1e-6, _math(ng, "SUBTRACT", 1.0, _math(ng, "MULTIPLY", u2_e, u2_e)))
        r_om_e = _math(ng, "MULTIPLY", R_OM_MID, _math(ng, "MULTIPLY", _math(ng, "SQRT", om4_e), _math(ng, "SUBTRACT", 1.0, _math(ng, "MULTIPLY", 0.08, u2_e))))
        r_min_e = _math(ng, "ADD", r_om_e, margin)
        sc_out_e = _math(ng, "MAXIMUM", 1.0, _math(ng, "DIVIDE", r_min_e, _math(ng, "MAXIMUM", dist_e, 1e-4)))
        pos_pushed = _vmath(ng, "ADD", c_sp_e, _vmath(ng, "SCALE", v_rel_e, scale=sc_out_e))
        u_excl = _map(ng, dt_b_in, 1.0, 10.0, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
        return _mix_vec(ng, u_excl, pos_in, pos_pushed)

    ng = bpy.data.node_groups.new("GN_NY_Fireworks", "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    frame = _scene_frame(ng)

    p_launch = ng.nodes.new("GeometryNodeInputPosition").outputs[0]
    p_c1 = _attr(ng, "p_ctrl1", "FLOAT_VECTOR")
    p_c2 = _attr(ng, "p_ctrl2", "FLOAT_VECTOR")
    p_burst = _attr(ng, "p_burst", "FLOAT_VECTOR")
    p_vel = _attr(ng, "p_vel", "FLOAT_VECTOR")
    p_target = _attr(ng, "p_target", "FLOAT_VECTOR")
    t_fire = _attr(ng, "t_fire", "FLOAT")
    t_burst = _attr(ng, "t_burst", "FLOAT")
    t_lock = _attr(ng, "t_lock", "FLOAT")
    p_type = _attr(ng, "p_type", "FLOAT")
    p_seed = _attr(ng, "p_seed", "FLOAT")
    ember_f = _attr(ng, "is_ember", "FLOAT")

    pos_final, u_fly, dt_b, u_conv, u_locked, is_post_burst = _eval_firework_motion(
        ng, frame, p_launch, p_c1, p_c2, p_burst, p_vel, p_target, t_fire, t_burst, t_lock, p_seed, ember_f
    )
    pos_safe_fw = _apply_cell_exclusion(ng, pos_final, dt_b, margin=40.0)

    sp = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(gin.outputs["Geometry"], sp.inputs["Geometry"])
    ng.links.new(pos_safe_fw, sp.inputs["Position"])

    # Scale choreography: crisp ~0.85x exit -> ~2.0x gleaming sparkles on locked sky letters
    is_vis = _math(ng, "GREATER_THAN", frame, _math(ng, "SUBTRACT", t_fire, 0.01))
    sc_base = _map(ng, u_fly, 0.0, 1.0, 0.85, 1.35, interp="SMOOTHSTEP", clamp=True)
    sc_text = _math(ng, "ADD", sc_base, _math(ng, "MULTIPLY", u_conv, 0.65))
    # Embers expand briefly then fade away over ~74 frames across the extended cascade
    sc_ember = _math(ng, "MULTIPLY", is_post_burst, _map(ng, dt_b, 18.0, 92.0, 1.50, 0.0, interp="SMOOTHSTEP", clamp=True))
    sc_non_em = _math(ng, "MULTIPLY", is_vis, sc_text)
    sc_eff = _math(ng, "ADD", _math(ng, "MULTIPLY", _math(ng, "SUBTRACT", 1.0, ember_f), sc_non_em), _math(ng, "MULTIPLY", ember_f, sc_ember))

    # Saturated fluorescence burst flash & twinkling shimmer on locked letters (preserves pure colors under AgX)
    twinkle = _math(ng, "ADD", 0.72, _math(ng, "MULTIPLY", 0.28, _math(ng, "SINE", _math(ng, "ADD", _math(ng, "MULTIPLY", frame, 0.16), p_seed))))
    burst_flash = _map(ng, dt_b, 0.0, 34.0, 4.80, 0.90, interp="SMOOTHSTEP", clamp=True)
    glow_val = _math(ng, "ADD", _math(ng, "MULTIPLY", _math(ng, "SUBTRACT", 1.0, u_locked), burst_flash), _math(ng, "MULTIPLY", u_locked, twinkle))

    rot_spin = _aa_rot(
        ng,
        _vmath(ng, "NORMALIZE", _combine_xyz(ng, _math(ng, "COSINE", p_seed), 0.7, _math(ng, "SINE", p_seed))),
        _math(ng, "ADD", p_seed, _math(ng, "MULTIPLY", frame, 0.035)),
    )
    sc_v = _combine_xyz(ng, sc_eff, sc_eff, sc_eff)
    vis_nz = _math(ng, "GREATER_THAN", sc_eff, 0.05)

    sel_hcp = _bmath(ng, "AND", vis_nz, _math(ng, "LESS_THAN", p_type, 0.5))
    sel_eff = _bmath(ng, "AND", vis_nz, _bmath(ng, "AND", _math(ng, "GREATER_THAN", p_type, 0.5), _math(ng, "LESS_THAN", p_type, 1.5)))
    sel_vgrg = _bmath(ng, "AND", vis_nz, _math(ng, "GREATER_THAN", p_type, 1.5))

    st_glow_pt = ng.nodes.new("GeometryNodeStoreNamedAttribute")
    st_glow_pt.domain = "POINT"
    st_glow_pt.data_type = "FLOAT"
    st_glow_pt.inputs["Name"].default_value = "p_glow"
    ng.links.new(sp.outputs["Geometry"], st_glow_pt.inputs["Geometry"])
    ng.links.new(glow_val, st_glow_pt.inputs["Value"])

    jg = ng.nodes.new("GeometryNodeJoinGeometry")
    for sel_cond, tmpl in ((sel_hcp, ob_hcp), (sel_eff, ob_eff), (sel_vgrg, ob_vgrg)):
        ng.links.new(_instance_pts(ng, st_glow_pt.outputs["Geometry"], rot_spin, tmpl, sc_v, sel_cond), jg.inputs["Geometry"])

    ng.links.new(jg.outputs["Geometry"], gout.inputs["Geometry"])
    ob_fw.modifiers.new("FireworksGN", "NODES").node_group = ng

    # Silky Firework Comet Trails (NY_Firework_Trails): 4 time-lagged warm-gold taps while streaking/exploding
    me_tr = bpy.data.meshes.new("NY_Firework_Trails_Mesh")
    me_tr.from_pydata(tr_launches, [], [])
    _set_point_vec_attr(me_tr, "p_ctrl1", tr_c1)
    _set_point_vec_attr(me_tr, "p_ctrl2", tr_c2)
    _set_point_vec_attr(me_tr, "p_burst", tr_bursts)
    _set_point_vec_attr(me_tr, "p_vel", tr_vels)
    _set_point_vec_attr(me_tr, "p_target", tr_targets)
    _set_point_float_attr(me_tr, "t_fire", tr_tf)
    _set_point_float_attr(me_tr, "t_burst", tr_tb)
    _set_point_float_attr(me_tr, "t_lock", tr_tl)
    c_tr_attr = me_tr.attributes.new("p_color", "FLOAT_COLOR", "POINT")
    for i, c in enumerate(tr_cols):
        c_tr_attr.data[i].color = c
    _set_point_float_attr(me_tr, "p_seed", tr_seeds)
    _set_point_float_attr(me_tr, "is_ember", tr_em)
    _set_point_float_attr(me_tr, "t_lag", tr_lags)
    _set_point_float_attr(me_tr, "tap_sc", tr_taps)
    ob_tr = bpy.data.objects.new("NY_Firework_Trails", me_tr)
    col_ny.objects.link(ob_tr)

    ng_tr = bpy.data.node_groups.new("GN_NY_Firework_Trails", "GeometryNodeTree")
    ng_tr.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng_tr.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin_tr = ng_tr.nodes.new("NodeGroupInput")
    gout_tr = ng_tr.nodes.new("NodeGroupOutput")
    frame_tr = _scene_frame(ng_tr)
    lag_a = _attr(ng_tr, "t_lag", "FLOAT")
    tap_a = _attr(ng_tr, "tap_sc", "FLOAT")
    tf_a = _attr(ng_tr, "t_fire", "FLOAT")
    tb_a = _attr(ng_tr, "t_burst", "FLOAT")
    tl_a = _attr(ng_tr, "t_lock", "FLOAT")
    sd_a = _attr(ng_tr, "p_seed", "FLOAT")
    em_a = _attr(ng_tr, "is_ember", "FLOAT")

    f_eval_tr = _math(ng_tr, "SUBTRACT", frame_tr, lag_a)
    pos_tr, u_fly_tr, dt_b_tr, u_conv_tr, _, is_pb_tr = _eval_firework_motion(
        ng_tr,
        f_eval_tr,
        ng_tr.nodes.new("GeometryNodeInputPosition").outputs[0],
        _attr(ng_tr, "p_ctrl1", "FLOAT_VECTOR"),
        _attr(ng_tr, "p_ctrl2", "FLOAT_VECTOR"),
        _attr(ng_tr, "p_burst", "FLOAT_VECTOR"),
        _attr(ng_tr, "p_vel", "FLOAT_VECTOR"),
        _attr(ng_tr, "p_target", "FLOAT_VECTOR"),
        tf_a,
        tb_a,
        tl_a,
        sd_a,
        em_a,
    )
    pos_safe_tr = _apply_cell_exclusion(ng_tr, pos_tr, dt_b_tr, margin=40.0)
    sp_tr = ng_tr.nodes.new("GeometryNodeSetPosition")
    ng_tr.links.new(gin_tr.outputs["Geometry"], sp_tr.inputs["Geometry"])
    ng_tr.links.new(pos_safe_tr, sp_tr.inputs["Position"])

    vis_start_tr = _math(ng_tr, "GREATER_THAN", f_eval_tr, _math(ng_tr, "SUBTRACT", tf_a, 0.01))
    sc_base_tr = _map(ng_tr, u_fly_tr, 0.0, 1.0, 0.85, 1.35, interp="SMOOTHSTEP", clamp=True)
    fade_non_em = _map(ng_tr, u_conv_tr, 0.10, 0.72, 1.0, 0.0, interp="SMOOTHSTEP", clamp=True)
    fade_em = _math(ng_tr, "ADD", _math(ng_tr, "SUBTRACT", 1.0, is_pb_tr), _math(ng_tr, "MULTIPLY", is_pb_tr, _map(ng_tr, dt_b_tr, 14.0, 84.0, 1.0, 0.0, interp="SMOOTHSTEP", clamp=True)))
    fade_tr = _math(ng_tr, "ADD", _math(ng_tr, "MULTIPLY", _math(ng_tr, "SUBTRACT", 1.0, em_a), fade_non_em), _math(ng_tr, "MULTIPLY", em_a, fade_em))
    sc_tr = _math(ng_tr, "MULTIPLY", _math(ng_tr, "MULTIPLY", tap_a, sc_base_tr), _math(ng_tr, "MULTIPLY", vis_start_tr, fade_tr))

    # Glow diminishes cleanly along older tail taps: (1.45 -> 0.65) * tap_att (saturated fluorescence trails)
    tap_att = _map(ng_tr, tap_a, 0.22, 0.72, 0.46, 0.90, interp="LINEAR", clamp=True)
    glow_tr = _math(ng_tr, "MULTIPLY", _map(ng_tr, dt_b_tr, 0.0, 28.0, 1.45, 0.65, interp="SMOOTHSTEP", clamp=True), tap_att)
    st_gl_tr = ng_tr.nodes.new("GeometryNodeStoreNamedAttribute")
    st_gl_tr.domain = "POINT"
    st_gl_tr.data_type = "FLOAT"
    st_gl_tr.inputs["Name"].default_value = "p_glow"
    ng_tr.links.new(sp_tr.outputs["Geometry"], st_gl_tr.inputs["Geometry"])
    ng_tr.links.new(glow_tr, st_gl_tr.inputs["Value"])

    rot_tr = _aa_rot(ng_tr, _vmath(ng_tr, "NORMALIZE", _combine_xyz(ng_tr, _math(ng_tr, "COSINE", sd_a), 0.7, _math(ng_tr, "SINE", sd_a))), _math(ng_tr, "ADD", sd_a, _math(ng_tr, "MULTIPLY", frame_tr, 0.05)))
    inst_tr = _instance_pts(ng_tr, st_gl_tr.outputs["Geometry"], rot_tr, ob_eff, _combine_xyz(ng_tr, sc_tr, sc_tr, sc_tr), _math(ng_tr, "GREATER_THAN", sc_tr, 0.04))
    ng_tr.links.new(inst_tr, gout_tr.inputs["Geometry"])
    ob_tr.modifiers.new("TrailsGN", "NODES").node_group = ng_tr

    # Wide-Sky Continuously Diffusing Extracellular Particles (NY_Firework_Glitter): 1,800 particles across whole frame
    gl_launches, gl_c1, gl_c2, gl_bursts, gl_vels, gl_targets = [], [], [], [], [], []
    gl_tf, gl_tb, gl_tl, gl_cols, gl_seeds, gl_scales, gl_types = [], [], [], [], [], [], []

    def _sample_wide_sky_target(burst_origin: Vector) -> Vector:
        for _ in range(250):
            tgt_cand = Vector((rng.uniform(-2950.0, +2950.0), rng.uniform(-360.0, +360.0), rng.uniform(-520.0, +2650.0)))
            _, s_cl, v_perp = closest_spine_s(tgt_cand)
            r_om_c = vibrio_r_om(s_cl)
            if v_perp.length < (r_om_c + 260.0):
                continue
            if abs(tgt_cand.x) < 1050.0 and 760.0 < tgt_cand.z < 940.0 and abs(tgt_cand.y) < 140.0:
                continue
            if any(
                (v_m.length < (vibrio_r_om(s_m) + 120.0))
                for frac in (0.25, 0.45, 0.65, 0.85)
                for _, s_m, v_m in (closest_spine_s(burst_origin.lerp(tgt_cand, frac)),)
            ):
                continue
            return tgt_cand
        return Vector((rng.uniform(1650.0, 2850.0) * (1.0 if rng.random() < 0.5 else -1.0), rng.uniform(-250.0, 250.0), rng.uniform(500.0, 2500.0)))

    for site in sites:
        for k_s in range(180):
            pal = WAVE1_SUB_PALETTE if site["wave"] == 1 else wave2_palette
            col_h = site["hex_color"] if rng.random() < 0.35 else rng.choice(pal)
            rl = _hex_lin(col_h)
            tgt = _sample_wide_sky_target(site["burst_pos"])

            pb = site["burst_pos"] + Vector((rng.uniform(-45, 45), rng.uniform(-30, 30), rng.uniform(-45, 45)))
            fan_e = Vector((rng.uniform(-0.08, 0.08), rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05)))
            d_ex = (site["n_out"] + fan_e).normalized()
            d_s = (pb - site["p_om"]).length
            c1 = site["p_om"] + d_ex * (0.34 * d_s + rng.uniform(-40.0, 50.0))
            c2 = pb - (pb - site["p_om"]).normalized() * (0.20 * d_s) + Vector((rng.uniform(-160.0, 160.0), rng.uniform(-50.0, 50.0), rng.uniform(-70.0, 70.0)))
            th = rng.uniform(0.0, 2.0 * math.pi)
            cp = rng.uniform(-0.92, 0.92)
            sp_h = math.sqrt(max(0.0, 1.0 - cp * cp))
            spd = rng.uniform(320.0, 680.0)
            vel = Vector((sp_h * math.cos(th), sp_h * math.sin(th) * 0.45, cp)) * spd

            gl_launches.append(tuple(site["p_om"]))
            gl_c1.append(tuple(c1))
            gl_c2.append(tuple(c2))
            gl_bursts.append(tuple(pb))
            gl_vels.append(tuple(vel))
            gl_targets.append(tuple(tgt))
            gl_tf.append(float(site["f_fire"]) + rng.uniform(0.0, 5.0))
            gl_tb.append(float(site["t_burst"]) + rng.uniform(-3.0, 3.0))
            gl_tl.append(float(site["f_lock"]) + rng.uniform(-10.0, +85.0))
            gl_cols.append((rl[0], rl[1], rl[2], 1.0))
            gl_seeds.append(rng.uniform(0.0, 100.0))
            gl_scales.append(rng.uniform(0.52, 0.90))
            gl_types.append(float(k_s % 3))

    me_gl = bpy.data.meshes.new("NY_Firework_Glitter_Mesh")
    me_gl.from_pydata(gl_launches, [], [])
    _set_point_vec_attr(me_gl, "p_ctrl1", gl_c1)
    _set_point_vec_attr(me_gl, "p_ctrl2", gl_c2)
    _set_point_vec_attr(me_gl, "p_burst", gl_bursts)
    _set_point_vec_attr(me_gl, "p_vel", gl_vels)
    _set_point_vec_attr(me_gl, "p_target", gl_targets)
    _set_point_float_attr(me_gl, "t_fire", gl_tf)
    _set_point_float_attr(me_gl, "t_burst", gl_tb)
    _set_point_float_attr(me_gl, "t_lock", gl_tl)
    c_gl_attr = me_gl.attributes.new("p_color", "FLOAT_COLOR", "POINT")
    for i, c in enumerate(gl_cols):
        c_gl_attr.data[i].color = c
    _set_point_float_attr(me_gl, "p_seed", gl_seeds)
    _set_point_float_attr(me_gl, "gl_scale", gl_scales)
    _set_point_float_attr(me_gl, "p_type", gl_types)
    ob_gl = bpy.data.objects.new("NY_Firework_Glitter", me_gl)
    col_ny.objects.link(ob_gl)

    ng_gl = bpy.data.node_groups.new("GN_NY_Glitter", "GeometryNodeTree")
    ng_gl.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng_gl.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin_gl = ng_gl.nodes.new("NodeGroupInput")
    gout_gl = ng_gl.nodes.new("NodeGroupOutput")
    frame_gl = _scene_frame(ng_gl)
    tf_g = _attr(ng_gl, "t_fire", "FLOAT")
    sd_g = _attr(ng_gl, "p_seed", "FLOAT")
    gs_g = _attr(ng_gl, "gl_scale", "FLOAT")
    pt_g = _attr(ng_gl, "p_type", "FLOAT")
    tgt_g = _attr(ng_gl, "p_target", "FLOAT_VECTOR")
    zero_em = _math(ng_gl, "MULTIPLY", gs_g, 0.0)
    pos_gl, _, dt_b_gl, _, _, _ = _eval_firework_motion(
        ng_gl,
        frame_gl,
        ng_gl.nodes.new("GeometryNodeInputPosition").outputs[0],
        _attr(ng_gl, "p_ctrl1", "FLOAT_VECTOR"),
        _attr(ng_gl, "p_ctrl2", "FLOAT_VECTOR"),
        _attr(ng_gl, "p_burst", "FLOAT_VECTOR"),
        _attr(ng_gl, "p_vel", "FLOAT_VECTOR"),
        tgt_g,
        tf_g,
        _attr(ng_gl, "t_burst", "FLOAT"),
        _attr(ng_gl, "t_lock", "FLOAT"),
        sd_g,
        zero_em,
    )

    # Continuous 4D-Noise 3D Brownian diffusion seeded from p_target + p_seed (Scale=1.0 so W is unattenuated!)
    seed_vec = _vmath(
        ng_gl,
        "ADD",
        _vmath(ng_gl, "SCALE", tgt_g, scale=0.015),
        _combine_xyz(
            ng_gl,
            sd_g,
            _math(ng_gl, "MULTIPLY", sd_g, 1.73),
            _math(ng_gl, "MULTIPLY", sd_g, 2.31),
        ),
    )
    nz_diff_slow = ng_gl.nodes.new("ShaderNodeTexNoise")
    nz_diff_slow.noise_dimensions = "4D"
    nz_diff_slow.inputs["Scale"].default_value = 1.0
    nz_diff_slow.inputs["Detail"].default_value = 1.0
    nz_diff_slow.inputs["Roughness"].default_value = 0.5
    ng_gl.links.new(seed_vec, nz_diff_slow.inputs["Vector"])
    ng_gl.links.new(_math(ng_gl, "MULTIPLY", frame_gl, 0.012), nz_diff_slow.inputs["W"])
    d_diff_slow = _vmath(
        ng_gl,
        "MULTIPLY",
        _vmath(ng_gl, "SUBTRACT", nz_diff_slow.outputs["Color"], (0.5, 0.5, 0.5)),
        (270.0, 150.0, 270.0),
    )

    nz_diff_fast = ng_gl.nodes.new("ShaderNodeTexNoise")
    nz_diff_fast.noise_dimensions = "4D"
    nz_diff_fast.inputs["Scale"].default_value = 1.0
    nz_diff_fast.inputs["Detail"].default_value = 1.0
    ng_gl.links.new(_vmath(ng_gl, "ADD", _vmath(ng_gl, "SCALE", seed_vec, scale=2.3), (37.1, 19.3, 53.7)), nz_diff_fast.inputs["Vector"])
    ng_gl.links.new(_math(ng_gl, "MULTIPLY", frame_gl, 0.075), nz_diff_fast.inputs["W"])
    d_diff_fast = _vmath(
        ng_gl,
        "SCALE",
        _vmath(ng_gl, "SUBTRACT", nz_diff_fast.outputs["Color"], (0.5, 0.5, 0.5)),
        scale=44.0,
    )

    u_diff = _map(ng_gl, dt_b_gl, 24.0, 84.0, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    pos_diff = _vmath(ng_gl, "ADD", pos_gl, _vmath(ng_gl, "SCALE", _vmath(ng_gl, "ADD", d_diff_slow, d_diff_fast), scale=u_diff))
    pos_safe = _apply_cell_exclusion(ng_gl, pos_diff, dt_b_gl, margin=40.0)

    sp_gl = ng_gl.nodes.new("GeometryNodeSetPosition")
    ng_gl.links.new(gin_gl.outputs["Geometry"], sp_gl.inputs["Geometry"])
    ng_gl.links.new(pos_safe, sp_gl.inputs["Position"])

    # Saturated fluorescence twinkle + brief detonation flare on glitter particles
    s_raw = _math(ng_gl, "MAXIMUM", 0.0, _math(ng_gl, "SINE", _math(ng_gl, "ADD", _math(ng_gl, "MULTIPLY", frame_gl, 0.36), sd_g)))
    s2 = _math(ng_gl, "MULTIPLY", s_raw, s_raw)
    s4 = _math(ng_gl, "MULTIPLY", s2, s2)
    twinkle_gl = _math(ng_gl, "ADD", 0.48, _math(ng_gl, "MULTIPLY", 0.85, s4))
    burst_gl = _map(ng_gl, dt_b_gl, 0.0, 24.0, 3.20, 0.0, interp="SMOOTHSTEP", clamp=True)
    glow_gl = _math(ng_gl, "ADD", twinkle_gl, burst_gl)
    st_gl_g = ng_gl.nodes.new("GeometryNodeStoreNamedAttribute")
    st_gl_g.domain = "POINT"
    st_gl_g.data_type = "FLOAT"
    st_gl_g.inputs["Name"].default_value = "p_glow"
    ng_gl.links.new(sp_gl.outputs["Geometry"], st_gl_g.inputs["Geometry"])
    ng_gl.links.new(glow_gl, st_gl_g.inputs["Value"])

    is_vis_gl = _math(ng_gl, "GREATER_THAN", frame_gl, _math(ng_gl, "SUBTRACT", tf_g, 0.01))
    sc_gl = _math(ng_gl, "MULTIPLY", gs_g, is_vis_gl)
    sc_gl_v = _combine_xyz(ng_gl, sc_gl, sc_gl, sc_gl)
    rot_gl = _aa_rot(ng_gl, _vmath(ng_gl, "NORMALIZE", _combine_xyz(ng_gl, _math(ng_gl, "SINE", sd_g), 0.5, _math(ng_gl, "COSINE", sd_g))), _math(ng_gl, "ADD", sd_g, _math(ng_gl, "MULTIPLY", frame_gl, 0.08)))

    sel_gl_hcp = _bmath(ng_gl, "AND", is_vis_gl, _math(ng_gl, "LESS_THAN", pt_g, 0.5))
    sel_gl_eff = _bmath(ng_gl, "AND", is_vis_gl, _bmath(ng_gl, "AND", _math(ng_gl, "GREATER_THAN", pt_g, 0.5), _math(ng_gl, "LESS_THAN", pt_g, 1.5)))
    sel_gl_vgrg = _bmath(ng_gl, "AND", is_vis_gl, _math(ng_gl, "GREATER_THAN", pt_g, 1.5))

    jg_gl = ng_gl.nodes.new("GeometryNodeJoinGeometry")
    for sel_cond, tmpl in ((sel_gl_hcp, ob_hcp), (sel_gl_eff, ob_eff), (sel_gl_vgrg, ob_vgrg)):
        ng_gl.links.new(_instance_pts(ng_gl, st_gl_g.outputs["Geometry"], rot_gl, tmpl, sc_gl_v, sel_cond), jg_gl.inputs["Geometry"])
    ng_gl.links.new(jg_gl.outputs["Geometry"], gout_gl.inputs["Geometry"])
    ob_gl.modifiers.new("GlitterGN", "NODES").node_group = ng_gl

    # Fancy italic serif sign-off under "2027", positioned slightly right of center
    fd_lab = bpy.data.curves.new("NY_SignOff_BaslerLab_Font", "FONT")
    fd_lab.body = "Best wishes from the Basler Lab!"
    fd_lab.font = bpy.data.fonts.load(str(italic_font), check_existing=True)
    fd_lab.align_x = "CENTER"
    fd_lab.align_y = "CENTER"
    fd_lab.size = 170.0
    fd_lab.space_character = 1.03
    fd_lab.extrude = 3.5
    fd_lab.bevel_depth = 2.0

    mat_lab = bpy.data.materials.new("Mat_NY_SignOff_BaslerLab")
    mat_lab.use_nodes = True
    mat_lab.surface_render_method = "BLENDED"
    nt_l = mat_lab.node_tree
    nt_l.nodes.clear()
    out_l = nt_l.nodes.new("ShaderNodeOutputMaterial")
    tr_l = nt_l.nodes.new("ShaderNodeBsdfTransparent")
    em_l = nt_l.nodes.new("ShaderNodeEmission")
    em_l.inputs["Color"].default_value = (*_hex_lin("#FEF3C7"), 1.0)
    em_l.inputs["Strength"].default_value = 2.2
    ms_l = nt_l.nodes.new("ShaderNodeMixShader")
    for f, av in ((1, 0.0), (525, 0.0), (580, 1.0), (TOTAL_FRAMES, 1.0)):
        ms_l.inputs["Fac"].default_value = av
        ms_l.inputs["Fac"].keyframe_insert(data_path="default_value", frame=f)
    _set_smooth_clamped_handles(nt_l)
    nt_l.links.new(tr_l.outputs["BSDF"], ms_l.inputs[1])
    nt_l.links.new(em_l.outputs["Emission"], ms_l.inputs[2])
    nt_l.links.new(ms_l.outputs["Shader"], out_l.inputs["Surface"])

    fd_lab.materials.append(mat_lab)
    ob_lab = bpy.data.objects.new("NY_SignOff_BaslerLab", fd_lab)
    ob_lab.location = (1290.0, -8.0, 835.0)
    ob_lab.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    ob_lab.hide_render = True
    ob_lab.keyframe_insert(data_path="hide_render", frame=1)
    ob_lab.hide_render = False
    ob_lab.keyframe_insert(data_path="hide_render", frame=525)
    col_ny.objects.link(ob_lab)


# ---------------------------------------------------------------------------
# Stage 5: Style 2 Lighting, Burst Flash Lights, Camera, Compositor, EEVEE CinemaFast
# ---------------------------------------------------------------------------
def setup_lighting_camera_and_render(scene: bpy.types.Scene, col_ny: bpy.types.Collection, sites: list[dict]) -> None:
    # Dark aqueous sky background (dims gently further as fireworks begin)
    world = scene.world or bpy.data.worlds.new("NY_World")
    scene.world = world
    world.use_nodes = True
    nt_w = world.node_tree
    _clear_all_anim(nt_w)
    nt_w.nodes.clear()
    out_w = nt_w.nodes.new("ShaderNodeOutputWorld")
    bg_w = nt_w.nodes.new("ShaderNodeBackground")
    bg_w.inputs["Color"].default_value = (*_hex_lin("#0A162D"), 1.0)
    for f, sv in ((1, 0.28), (90, 0.28), (160, 0.11), (TOTAL_FRAMES, 0.11)):
        bg_w.inputs["Strength"].default_value = sv
        bg_w.inputs["Strength"].keyframe_insert(data_path="default_value", frame=f)
    _set_smooth_clamped_handles(nt_w)
    nt_w.links.new(bg_w.outputs["Background"], out_w.inputs["Surface"])

    # Studio 4-light rig -> Style 2 dim down so cell becomes a moody rim-lit launchpad for fireworks
    col_light = bpy.data.collections.new("NY_Lighting")
    scene.collection.children.link(col_light)
    cell_ctr = Vector((0.0, 0.0, 40.0))

    studio_specs = (
        ("NY_Key_Light", (-1600.0, -3200.0, +2300.0), 3.1e8, 0.22, 1100.0, (1.0, 0.94, 0.85), True),
        ("NY_Fill_Light", (+2400.0, -3400.0, -900.0), 4.2e7, 0.20, 2400.0, (0.50, 0.74, 1.0), False),
        ("NY_Rim_Light", (-300.0, +2900.0, +2100.0), 2.1e8, 0.55, 1800.0, (0.68, 0.90, 1.0), False),
    )
    for name, loc, e_hi, dim_mult, sz, col_rgb, shad in studio_specs:
        ld = bpy.data.lights.new(name + "_Data", type="AREA")
        ld.shape = "DISK"
        ld.size = sz
        ld.color = col_rgb
        ld.use_shadow = shad
        if hasattr(ld, "shadow_buffer_clip_start"):
            ld.shadow_buffer_clip_start = 10.0
        lo = bpy.data.objects.new(name, ld)
        lo.location = Vector(loc)
        lo.rotation_euler = (cell_ctr - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()
        col_light.objects.link(lo)
        for f, ev in ((1, e_hi), (95, e_hi), (160, e_hi * dim_mult), (TOTAL_FRAMES, e_hi * dim_mult)):
            ld.energy = ev
            ld.keyframe_insert(data_path="energy", frame=f)
        _set_smooth_clamped_handles(ld)

    pt_int = bpy.data.lights.new("NY_Interior_Glow_Data", type="POINT")
    pt_int.shadow_soft_size = 260.0
    pt_int.color = (0.95, 0.96, 1.0)
    pt_int.use_shadow = False
    o_int = bpy.data.objects.new("NY_Interior_Glow", pt_int)
    o_int.location = (0.0, -30.0, 80.0)
    col_light.objects.link(o_int)
    for f, ev in ((1, 2.5e6), (95, 2.5e6), (160, 7.0e5), (TOTAL_FRAMES, 7.0e5)):
        pt_int.energy = ev
        pt_int.keyframe_insert(data_path="energy", frame=f)
    _set_smooth_clamped_handles(pt_int)

    # Dynamic colored firework flash lights, additive explosion cores, & dorsal pore muzzle flashes
    bm_bc = bmesh.new()
    bmesh.ops.create_uvsphere(bm_bc, u_segments=32, v_segments=16, radius=1.0)
    bmesh.ops.recalc_face_normals(bm_bc, faces=bm_bc.faces)
    me_bc = bpy.data.meshes.new("NY_BurstCore_Mesh")
    bm_bc.to_mesh(me_bc)
    bm_bc.free()
    for p_bc in me_bc.polygons:
        p_bc.use_smooth = True
    me_bc.materials.append(None)

    for s in sites:
        site_rgb = _hex_lin(s["hex_color"])
        fd = bpy.data.lights.new(f"NY_BurstLight_{s['idx']:02d}", type="POINT")
        fd.color = site_rgb
        fd.shadow_soft_size = 280.0
        fd.use_shadow = False
        fo = bpy.data.objects.new(f"NY_BurstLight_{s['idx']:02d}", fd)
        fo.location = s["burst_pos"] + Vector((0.0, -120.0, -180.0))
        col_light.objects.link(fo)
        tb = float(s["t_burst"])
        peak_e = 3.2e8 if s["wave"] == 1 else 3.6e8
        for f, ev in ((1, 0.0), (tb - 1, 0.0), (tb + 2, peak_e), (tb + 10, 0.55 * peak_e), (tb + 28, 0.22 * peak_e), (tb + 68, 0.0), (TOTAL_FRAMES, 0.0)):
            fd.energy = ev
            fd.keyframe_insert(data_path="energy", frame=f)
        _set_smooth_clamped_handles(fd)

        # Additive radial-falloff luminous flash sphere at burst_pos (EEVEE + Cycles compatible)
        mat_bc = bpy.data.materials.new(f"Mat_NY_BurstCore_{s['idx']:02d}")
        mat_bc.use_nodes = True
        mat_bc.surface_render_method = "BLENDED"
        nt_bc = mat_bc.node_tree
        nt_bc.nodes.clear()
        out_bc = nt_bc.nodes.new("ShaderNodeOutputMaterial")
        lw_bc = nt_bc.nodes.new("ShaderNodeLayerWeight")
        lw_bc.inputs["Blend"].default_value = 0.50

        inv_facing = nt_bc.nodes.new("ShaderNodeMath")
        inv_facing.name = "BurstCore_InvFacing"
        inv_facing.operation = "SUBTRACT"
        inv_facing.use_clamp = True
        inv_facing.inputs[0].default_value = 1.0
        nt_bc.links.new(lw_bc.outputs["Facing"], inv_facing.inputs[1])

        pw_core = nt_bc.nodes.new("ShaderNodeMath")
        pw_core.name = "BurstCore_PowCore"
        pw_core.operation = "POWER"
        pw_core.use_clamp = True
        pw_core.inputs[1].default_value = 3.2
        nt_bc.links.new(inv_facing.outputs["Value"], pw_core.inputs[0])

        pw_halo = nt_bc.nodes.new("ShaderNodeMath")
        pw_halo.name = "BurstCore_PowHalo"
        pw_halo.operation = "POWER"
        pw_halo.use_clamp = True
        pw_halo.inputs[1].default_value = 1.4
        nt_bc.links.new(inv_facing.outputs["Value"], pw_halo.inputs[0])

        mul_halo = nt_bc.nodes.new("ShaderNodeMath")
        mul_halo.operation = "MULTIPLY"
        mul_halo.inputs[1].default_value = 0.35
        nt_bc.links.new(pw_halo.outputs["Value"], mul_halo.inputs[0])

        falloff = nt_bc.nodes.new("ShaderNodeMath")
        falloff.operation = "ADD"
        falloff.use_clamp = True
        nt_bc.links.new(pw_core.outputs["Value"], falloff.inputs[0])
        nt_bc.links.new(mul_halo.outputs["Value"], falloff.inputs[1])

        core_whiten = nt_bc.nodes.new("ShaderNodeMath")
        core_whiten.operation = "MULTIPLY"
        core_whiten.use_clamp = True
        core_whiten.inputs[1].default_value = 0.55
        nt_bc.links.new(pw_core.outputs["Value"], core_whiten.inputs[0])

        mix_col = nt_bc.nodes.new("ShaderNodeMix")
        mix_col.data_type = "RGBA"
        mix_col.clamp_factor = True
        mix_col.inputs[6].default_value = (*site_rgb, 1.0)
        mix_col.inputs[7].default_value = (1.0, 0.97, 0.92, 1.0)
        nt_bc.links.new(core_whiten.outputs["Value"], mix_col.inputs["Factor"])

        en_val = nt_bc.nodes.new("ShaderNodeValue")
        en_val.name = "BurstCore_Energy"
        for f, ev in ((1, 0.0), (tb - 1, 0.0), (tb + 1, 14.0), (tb + 5, 8.5), (tb + 14, 2.2), (tb + 28, 0.0), (TOTAL_FRAMES, 0.0)):
            en_val.outputs[0].default_value = ev
            en_val.outputs[0].keyframe_insert(data_path="default_value", frame=f)
        _set_smooth_clamped_handles(nt_bc)

        mul_str = nt_bc.nodes.new("ShaderNodeMath")
        mul_str.operation = "MULTIPLY"
        nt_bc.links.new(en_val.outputs[0], mul_str.inputs[0])
        nt_bc.links.new(falloff.outputs["Value"], mul_str.inputs[1])

        em_bc = nt_bc.nodes.new("ShaderNodeEmission")
        nt_bc.links.new(mix_col.outputs[2], em_bc.inputs["Color"])
        nt_bc.links.new(mul_str.outputs["Value"], em_bc.inputs["Strength"])

        tr_bc = nt_bc.nodes.new("ShaderNodeBsdfTransparent")
        add_bc = nt_bc.nodes.new("ShaderNodeAddShader")
        nt_bc.links.new(tr_bc.outputs["BSDF"], add_bc.inputs[0])
        nt_bc.links.new(em_bc.outputs["Emission"], add_bc.inputs[1])
        nt_bc.links.new(add_bc.outputs["Shader"], out_bc.inputs["Surface"])

        bo = bpy.data.objects.new(f"NY_BurstCore_{s['idx']:02d}", me_bc)
        bo.location = s["burst_pos"]
        bo.visible_shadow = False
        col_ny.objects.link(bo)
        bo.material_slots[0].link = "OBJECT"
        bo.material_slots[0].material = mat_bc

        for f, sc_r in ((1, 1.0), (tb - 1, 1.0), (tb, 55.0), (tb + 4, 185.0), (tb + 14, 340.0), (tb + 28, 440.0), (TOTAL_FRAMES, 440.0)):
            bo.scale = (sc_r, sc_r, sc_r)
            bo.keyframe_insert(data_path="scale", frame=f)
        _set_smooth_clamped_handles(bo)

        for dp in ("hide_render", "hide_viewport"):
            setattr(bo, dp, True)
            bo.keyframe_insert(data_path=dp, frame=1)
            setattr(bo, dp, False)
            bo.keyframe_insert(data_path=dp, frame=int(tb) - 1)
            setattr(bo, dp, True)
            bo.keyframe_insert(data_path=dp, frame=int(tb) + 30)
        if bo.animation_data and bo.animation_data.action:
            for ly in getattr(bo.animation_data.action, "layers", ()):
                for st in getattr(ly, "strips", ()):
                    for cb in getattr(st, "channelbags", ()):
                        for fc in cb.fcurves:
                            if fc.data_path in ("hide_render", "hide_viewport"):
                                for kp in fc.keyframe_points:
                                    kp.interpolation = "CONSTANT"
                                fc.update()

        md = bpy.data.lights.new(f"NY_MuzzleLight_{s['idx']:02d}", type="POINT")
        md.color = site_rgb
        md.shadow_soft_size = 35.0
        md.use_shadow = False
        mo = bpy.data.objects.new(f"NY_MuzzleLight_{s['idx']:02d}", md)
        mo.location = s["p_om"] + s["n_out"] * 38.0
        col_light.objects.link(mo)
        tf_s = float(s["f_fire"])
        for f, ev in ((1, 0.0), (tf_s - 1, 0.0), (tf_s + 2, 6.5e7), (tf_s + 9, 0.0), (TOTAL_FRAMES, 0.0)):
            md.energy = ev
            md.keyframe_insert(data_path="energy", frame=f)
        _set_smooth_clamped_handles(md)

        # Interior cytoplasm sheath contraction flash light (zero by default in EEVEE; driven by Cycles variants)
        sd = bpy.data.lights.new(f"NY_SheathLight_{s['idx']:02d}", type="POINT")
        sd.color = (0.18, 1.0, 0.48)
        sd.shadow_soft_size = 65.0
        sd.use_shadow = False
        sd.energy = 0.0
        so = bpy.data.objects.new(f"NY_SheathLight_{s['idx']:02d}", sd)
        so.location = s["p_om"] + s["ly_w"] * 175.0
        so["t_fire"] = tf_s
        so["site_rgb"] = list(site_rgb)
        col_light.objects.link(so)

    # Camera_NY_2027 (lens=45 mm): Cell closeup 1..90 -> Wide Fireworks 165..385 -> Gentle Hold Push-In 575..750
    cd = bpy.data.cameras.new("Camera_NY_2027")
    cd.lens = 45.0
    cd.sensor_width = 36.0
    cd.sensor_fit = "HORIZONTAL"
    cd.clip_start = 10.0
    cd.clip_end = 50000.0
    cd.dof.use_dof = True
    cd.dof.aperture_blades = 7
    cam = bpy.data.objects.new("Camera_NY_2027", cd)
    cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    col_ny.objects.link(cam)
    scene.camera = cam

    for f, loc, fd_dist, fstop in (
        (1, (0.0, -3950.0, +100.0), 3950.0, 4.8),
        (90, (0.0, -3950.0, +100.0), 3950.0, 4.8),
        (165, (0.0, -6800.0, +1050.0), 6800.0, 11.0),
        (385, (0.0, -6800.0, +1050.0), 6800.0, 11.0),
        (575, (0.0, -6450.0, +1060.0), 6450.0, 11.0),
        (TOTAL_FRAMES, (0.0, -6450.0, +1060.0), 6450.0, 11.0),
    ):
        cam.location = loc
        cam.keyframe_insert(data_path="location", frame=f)
        cd.dof.focus_distance = fd_dist
        cd.dof.aperture_fstop = fstop
        cd.dof.keyframe_insert(data_path="focus_distance", frame=f)
        cd.dof.keyframe_insert(data_path="aperture_fstop", frame=f)
    _set_smooth_clamped_handles(cam)
    _set_smooth_clamped_handles(cd)

    # EEVEE CinemaFast render configuration + Compositor Fog Glow
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.use_motion_blur = False
    scene.render.resolution_x = 3840
    scene.render.resolution_y = 2160
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"

    ev = scene.eevee
    ev.taa_render_samples = 32
    if hasattr(ev, "use_raytracing"):
        ev.use_raytracing = True
    if hasattr(ev, "ray_tracing_method"):
        ev.ray_tracing_method = "SCREEN"
    if hasattr(ev, "ray_tracing_options"):
        rto = ev.ray_tracing_options
        if hasattr(rto, "resolution_scale"):
            rto.resolution_scale = "2"
        if hasattr(rto, "screen_trace_quality"):
            rto.screen_trace_quality = 0.25
        if hasattr(rto, "use_denoise"):
            rto.use_denoise = True
    if hasattr(ev, "use_fast_gi"):
        ev.use_fast_gi = False
    if hasattr(ev, "use_shadows"):
        ev.use_shadows = True
    if hasattr(ev, "shadow_ray_count"):
        ev.shadow_ray_count = 2
    if hasattr(ev, "shadow_step_count"):
        ev.shadow_step_count = 6
    if hasattr(ev, "shadow_pool_size"):
        ev.shadow_pool_size = "512"
    if hasattr(ev, "use_bokeh_jittered"):
        ev.use_bokeh_jittered = True
    if hasattr(ev, "bokeh_max_size"):
        ev.bokeh_max_size = 120.0
    if hasattr(ev, "bokeh_overblur"):
        ev.bokeh_overblur = 8.0

    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.10

    # Clean Fog Glow compositor
    nt_c = bpy.data.node_groups.new("Comp_NewYear_2027", "CompositorNodeTree")
    nt_c.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = nt_c.nodes.new("CompositorNodeRLayers")
    gl = nt_c.nodes.new("CompositorNodeGlare")
    gl.name = "NY_Glare"
    gl.inputs["Type"].default_value = "Fog Glow"
    gl.inputs["Quality"].default_value = "High"
    gl.inputs["Threshold"].default_value = 0.75
    gl.inputs["Size"].default_value = 0.62
    for f, sv in ((1, 0.10), (95, 0.10), (185, 0.34), (450, 0.34), (515, 0.22), (TOTAL_FRAMES, 0.22)):
        gl.inputs["Strength"].default_value = sv
        gl.inputs["Strength"].keyframe_insert(data_path="default_value", frame=f)
    _set_smooth_clamped_handles(nt_c)
    gout_c = nt_c.nodes.new("NodeGroupOutput")
    nt_c.links.new(rl.outputs["Image"], gl.inputs["Image"])
    nt_c.links.new(gl.outputs["Image"], gout_c.inputs["Image"])
    scene.compositing_node_group = nt_c


def main(argv: list[str] | None = None) -> int:
    global SOURCE_BLEND, OUT_BLEND
    raw = sys.argv[1:] if argv is None else argv
    if "--" in raw:
        raw = raw[raw.index("--") + 1 :]
    ap = argparse.ArgumentParser(description="Build standalone T6SS_NewYear_2027.blend fireworks scene.")
    ap.add_argument("--source-blend", default=str(SOURCE_BLEND), help="Source Vibrio cutaway .blend (Short, Full, or unbaked)")
    ap.add_argument("--out-blend", default=str(OUT_BLEND), help="Output path for T6SS_NewYear_2027.blend")
    args = ap.parse_args(raw)
    SOURCE_BLEND = Path(args.source_blend).resolve()
    OUT_BLEND = Path(args.out_blend).resolve()

    scene, metrics = load_clean_cutaway_base()
    col_ny = bpy.data.collections.new("NY_2027_Show")
    scene.collection.children.link(col_ny)

    build_cyto_interior(col_ny)
    sites = compute_dorsal_sites(scene, metrics)
    rebuild_uniform_pg_and_lpp(sites)
    build_t6ss_anchors_and_caps(col_ny, sites, metrics)
    build_t6ss_sheaths(col_ny, sites, metrics)
    build_t6ss_clpv(col_ny, sites, metrics)
    build_t6ss_innertube(col_ny, sites, metrics)
    build_typography_and_fireworks(col_ny, sites)
    setup_lighting_camera_and_render(scene, col_ny, sites)

    bpy.ops.file.pack_all()
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND), compress=True)
    sz_mb = OUT_BLEND.stat().st_size / (1024.0 * 1024.0)
    print(f"BUILD_NEWYEAR_2027_OK -> {OUT_BLEND} ({sz_mb:.2f} MB), sites={len(sites)}, frames=1..{TOTAL_FRAMES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
