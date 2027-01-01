# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
import math
import bpy
import numpy as np
from mathutils import Vector, Matrix, Quaternion

# =========================================================================
# Cryo-ET Curved-Rod Vibrio cholerae Surface & Spine Constants (1 BU = 1 nm)
# =========================================================================
BEND_DEG = 40.0
L_ARC = 2350.0
L_HALF = 1175.0
R_OM_MID = 420.0      # 0.84 um cryo-ET mid-cell outer diameter (~0.94 um^3 cyto volume)
OM_THICK = 7.5        # 7.5 nm Outer Membrane bilayer (2 leaflets + hydrophobic core)
PG_DEPTH = 16.8       # 3D open-pore peptidoglycan glycan/peptide meshwork in periplasm
IM_DEPTH = 27.5       # Inner Plasma Membrane outer leaflet offset (6.0 nm thick -> 33.5 nm)
CYTO_DEPTH = 33.5     # Cytoplasm inner boundary inward offset
R_CURVE = L_ARC / math.radians(BEND_DEG)  # 3366.13 nm
THETA_MAX = 0.5 * math.radians(BEND_DEG)
Z_OFFSET = 100.0
Z_ARC_CENTER = Z_OFFSET - R_CURVE

CUT_START = 320.0
CUT_END = 380.0


def vibrio_radius_and_slope(s: float) -> tuple[float, float]:
    """Smooth C-inf cryo-ET curved spherocylinder R_OM(s) and dR/ds (plump trunk, rounded ovoid poles)."""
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


def spine_frame(s: float):
    th = s / R_CURVE
    c = Vector((R_CURVE * math.sin(th), 0.0, R_CURVE * (math.cos(th) - 1.0) + Z_OFFSET))
    T = Vector((math.cos(th), 0.0, -math.sin(th))).normalized()
    N = Vector((math.sin(th), 0.0, math.cos(th))).normalized()
    B_front = Vector((0.0, -1.0, 0.0))
    return c, T, N, B_front


def vibrio_surface_point_normal(s: float, psi_rad: float, depth_inward: float = 0.0) -> tuple[Vector, Vector]:
    """Point and exact outward unit normal on the curved cryo-ET Vibrio surface."""
    c, T, N, B_front = spine_frame(s)
    r_om, dr_ds = vibrio_radius_and_slope(s)
    e_rad = (math.cos(psi_rad) * B_front + math.sin(psi_rad) * N).normalized()
    n_out = (e_rad - dr_ds * T).normalized()
    p_om = c + r_om * e_rad
    return p_om - depth_inward * n_out, n_out


def closest_spine_s(pt: Vector) -> tuple[float, float, Vector]:
    th_raw = math.atan2(pt.x, pt.z - Z_ARC_CENTER)
    s_raw = R_CURVE * th_raw
    s_cl = max(-L_HALF, min(L_HALF, s_raw))
    c, _, _, _ = spine_frame(s_cl)
    return s_raw, s_cl, pt - c


# =========================================================================
# Node Graph Shorthand Helpers
# =========================================================================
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


def _mix_float(ng, fac, a, b):
    n = ng.nodes.new("ShaderNodeMix")
    n.data_type = "FLOAT"
    if isinstance(fac, (int, float)):
        n.inputs[0].default_value = float(fac)
    else:
        ng.links.new(fac, n.inputs[0])
    for idx, x in ((2, a), (3, b)):
        if isinstance(x, (int, float)):
            n.inputs[idx].default_value = float(x)
        else:
            ng.links.new(x, n.inputs[idx])
    return n.outputs[0]


def _mix_rot(ng, fac, a, b):
    n = ng.nodes.new("ShaderNodeMix")
    n.data_type = "ROTATION"
    if isinstance(fac, (int, float)):
        n.inputs[0].default_value = float(fac)
    else:
        ng.links.new(fac, n.inputs[0])
    ng.links.new(a.outputs[0] if hasattr(a, "outputs") else a, n.inputs[8])
    ng.links.new(b.outputs[0] if hasattr(b, "outputs") else b, n.inputs[9])
    return n.outputs[3]


def _switch(ng, dtype, cond, v_false, v_true):
    sw = ng.nodes.new("GeometryNodeSwitch")
    sw.input_type = dtype
    ng.links.new(cond, sw.inputs[0])
    ng.links.new(v_false.outputs[0] if hasattr(v_false, "outputs") else v_false, sw.inputs[1])
    ng.links.new(v_true.outputs[0] if hasattr(v_true, "outputs") else v_true, sw.inputs[2])
    return sw.outputs[0]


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
    ng.links.new(r_base.outputs[0] if hasattr(r_base, "outputs") else r_base, rr.inputs[0])
    ng.links.new(r_by.outputs[0] if hasattr(r_by, "outputs") else r_by, rr.inputs[1])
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


_MASTER_CUTTER_OBJ = None


def set_master_cutter(cutter_obj):
    global _MASTER_CUTTER_OBJ
    _MASTER_CUTTER_OBJ = cutter_obj
    if "GN_Eval_Slice_Plane" in bpy.data.node_groups:
        oi = bpy.data.node_groups["GN_Eval_Slice_Plane"].nodes.get("Slice_Object_Info")
        if oi is not None and cutter_obj is not None:
            oi.inputs["Object"].default_value = cutter_obj


def _get_or_create_gn_slice_plane(cutter_obj=None):
    """Shared live 3D slice-plane evaluator using Cutaway_PoleToPole position, rotation, & Keep_Sliced_For_GI toggle."""
    ng_name = "GN_Eval_Slice_Plane"
    use_obj = cutter_obj if cutter_obj is not None else _MASTER_CUTTER_OBJ
    ng = bpy.data.node_groups.get(ng_name)
    if ng is not None:
        if use_obj is not None:
            oi = ng.nodes.get("Slice_Object_Info")
            if oi is not None:
                oi.inputs["Object"].default_value = use_obj
        return ng
    ng = bpy.data.node_groups.new(ng_name, "GeometryNodeTree")
    ng.use_fake_user = True
    ng.interface.new_socket(name="Point", in_out="INPUT", socket_type="NodeSocketVector")
    ng.interface.new_socket(name="D_Slice", in_out="OUTPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket(name="Keep_For_GI", in_out="OUTPUT", socket_type="NodeSocketBool")

    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    oi = ng.nodes.new("GeometryNodeObjectInfo")
    oi.name = "Slice_Object_Info"
    oi.label = "Slice_Object_Info"
    oi.transform_space = "ORIGINAL"
    if use_obj is not None:
        oi.inputs["Object"].default_value = use_obj

    rv = ng.nodes.new("FunctionNodeRotateVector")
    rv.inputs["Vector"].default_value = (0.0, 1.0, 0.0)
    ng.links.new(oi.outputs["Rotation"], rv.inputs["Rotation"])

    diff = _vmath(ng, "SUBTRACT", gin.outputs["Point"], oi.outputs["Location"])
    d_slice = _vmath(ng, "DOT_PRODUCT", diff, rv.outputs["Vector"])

    b_gi = ng.nodes.new("FunctionNodeInputBool")
    b_gi.name = "Keep_Sliced_For_GI"
    b_gi.label = "Keep_Sliced_For_GI"
    b_gi.boolean = False

    ng.links.new(d_slice, gout.inputs["D_Slice"])
    ng.links.new(b_gi.outputs["Boolean"], gout.inputs["Keep_For_GI"])
    return ng


def _eval_d_slice(ng, pos_soc):
    grp = ng.nodes.new("GeometryNodeGroup")
    grp.node_tree = _get_or_create_gn_slice_plane(_MASTER_CUTTER_OBJ)
    ng.links.new(pos_soc, grp.inputs["Point"])
    return grp.outputs["D_Slice"], grp.outputs["Keep_For_GI"]


def _scene_frame(ng):
    return ng.nodes.new("GeometryNodeInputSceneTime").outputs["Frame"]


BIO_FLAG_SLOW_IN = (450.0, 30.0, -0.8)
BIO_FLAG_SLOW_OUT = (735.0, 30.0, +0.8)
BIO_HERO_SLOW_IN = (2085.0, 20.0, -0.8)
BIO_HERO_SLOW_OUT = (2200.0, 20.0, +0.8)
BIO_RAMP_START = 3950.0
BIO_RAMP_DUR = 300.0
BIO_MAX_SPEED = 5.0
BIO_CLOCK_RAMPS = (
    BIO_FLAG_SLOW_IN,
    BIO_FLAG_SLOW_OUT,
    BIO_HERO_SLOW_IN,
    BIO_HERO_SLOW_OUT,
    (BIO_RAMP_START, BIO_RAMP_DUR, BIO_MAX_SPEED - 1.0),
)


def eval_bio_clock(frame: float) -> tuple[float, float]:
    """Return analytic (bio_frame, speed_mult) for video frame f across all C1-smooth slow-mo and speed-up ramps."""
    f = float(frame)
    speed = 1.0
    bio = f
    for f0, dur, dv in BIO_CLOCK_RAMPS:
        if f > f0:
            df = f - f0
            if df < dur:
                u = df / dur
                u2 = u * u
                speed += dv * (3.0 * u2 - 2.0 * u2 * u)
                bio += dv * dur * (u2 * u - 0.5 * u2 * u2)
            else:
                speed += dv
                bio += dv * dur * 0.5 + dv * (df - dur)
    return bio, speed


def eval_bio_clock_f32(f_arr: np.ndarray) -> np.ndarray:
    """Match Blender 5.3 GN_Bio_Clock 32-bit float evaluation bit-for-bit across all frames."""
    f = f_arr.astype(np.float32)
    bio = f.copy()
    for f0, dur, dv in BIO_CLOCK_RAMPS:
        f0_32, dur_32, dv_32 = np.float32(f0), np.float32(dur), np.float32(dv)
        f1_32 = f0_32 + dur_32
        df_ramp = np.minimum(np.maximum(f - f0_32, np.float32(0.0)), dur_32)
        u = df_ramp / dur_32
        u2 = u * u
        u3 = u2 * u
        u4 = u2 * u2
        ramp_int = np.float32(dv * dur) * (u3 - np.float32(0.5) * u4)
        post_int = dv_32 * np.maximum(f - f1_32, np.float32(0.0))
        bio = bio + (ramp_int + post_int)
    return bio


def get_or_create_bio_clock():
    """Shared C1-smooth biological time warp (5x slow-mo dips at Flagella & Hero Contraction + 1x->5x fluorescence)."""
    ng_name = "GN_Bio_Clock"
    ng = bpy.data.node_groups.get(ng_name)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(ng_name, "GeometryNodeTree")
    ng.use_fake_user = True
    ng.interface.new_socket(name="Bio_Frame", in_out="OUTPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket(name="Speed_Mult", in_out="OUTPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket(name="Raw_Frame", in_out="OUTPUT", socket_type="NodeSocketFloat")
    gout = ng.nodes.new("NodeGroupOutput")

    f = _scene_frame(ng)
    speed_mult = None
    bio_frame = f
    for f0, dur, dv in BIO_CLOCK_RAMPS:
        f1 = f0 + dur
        df_ramp = _math(ng, "MINIMUM", _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", f, f0), 0.0), dur)
        u = _math(ng, "DIVIDE", df_ramp, dur)
        u2 = _math(ng, "MULTIPLY", u, u)
        u3 = _math(ng, "MULTIPLY", u2, u)
        u4 = _math(ng, "MULTIPLY", u2, u2)

        d_spd = _math(ng, "MULTIPLY", dv, _math(ng, "SUBTRACT", _math(ng, "MULTIPLY", 3.0, u2), _math(ng, "MULTIPLY", 2.0, u3)))
        speed_mult = _math(ng, "ADD", 1.0, d_spd) if speed_mult is None else _math(ng, "ADD", speed_mult, d_spd)

        ramp_int = _math(ng, "MULTIPLY", dv * dur, _math(ng, "SUBTRACT", u3, _math(ng, "MULTIPLY", 0.5, u4)))
        post_int = _math(ng, "MULTIPLY", dv, _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", f, f1), 0.0))
        bio_frame = _math(ng, "ADD", bio_frame, _math(ng, "ADD", ramp_int, post_int))

    ng.links.new(bio_frame, gout.inputs["Bio_Frame"])
    ng.links.new(speed_mult, gout.inputs["Speed_Mult"])
    ng.links.new(f, gout.inputs["Raw_Frame"])
    return ng


def _bio_clock(ng):
    grp = ng.nodes.new("GeometryNodeGroup")
    grp.node_tree = get_or_create_bio_clock()
    return grp.outputs["Bio_Frame"], grp.outputs["Speed_Mult"], grp.outputs["Raw_Frame"]


# =========================================================================
# Box-Muller 3D Gaussian Thermal Noise + Cryo-ET Rod Confinement
# =========================================================================
def _gaussian_pair(ng, u1_soc, u2_soc):
    u1_safe = _math(ng, "MAXIMUM", u1_soc, 1e-4)
    ln_u1 = _math(ng, "LOGARITHM", u1_safe, math.e)
    rad = _math(ng, "SQRT", _math(ng, "MULTIPLY", -2.0, ln_u1))
    ang = _math(ng, "MULTIPLY", 2.0 * math.pi, u2_soc)
    g1 = _math(ng, "MULTIPLY", rad, _math(ng, "COSINE", ang))
    g2 = _math(ng, "MULTIPLY", rad, _math(ng, "SINE", ang))
    return g1, g2


def _gaussian_kicks(ng, id_soc, frame_soc, seed_offset=0.0):
    """Return isotropic 3D Gaussian vector xi_trans ~ N(0, I_3) + independent 3D rot axis & normal scalar g_rot."""
    wn1 = ng.nodes.new("ShaderNodeTexWhiteNoise")
    wn1.noise_dimensions = "4D"
    ng.links.new(_combine_xyz(ng, _math(ng, "ADD", _math(ng, "MULTIPLY", id_soc, 1.37), seed_offset), _math(ng, "MULTIPLY", frame_soc, 0.73), 11.3 + seed_offset * 0.19), wn1.inputs["Vector"])
    ng.links.new(_math(ng, "ADD", _math(ng, "MULTIPLY", frame_soc, 1.13), _math(ng, "MULTIPLY", id_soc, 0.29)), wn1.inputs["W"])

    wn2 = ng.nodes.new("ShaderNodeTexWhiteNoise")
    wn2.noise_dimensions = "4D"
    ng.links.new(_combine_xyz(ng, _math(ng, "ADD", _math(ng, "MULTIPLY", id_soc, 2.11), seed_offset * 1.7), _math(ng, "MULTIPLY", frame_soc, 0.91), 29.7 + seed_offset * 0.53), wn2.inputs["Vector"])
    ng.links.new(_math(ng, "ADD", _math(ng, "MULTIPLY", frame_soc, 1.41), _math(ng, "MULTIPLY", id_soc, 0.43)), wn2.inputs["W"])

    wn3 = ng.nodes.new("ShaderNodeTexWhiteNoise")
    wn3.noise_dimensions = "4D"
    ng.links.new(_combine_xyz(ng, _math(ng, "ADD", _math(ng, "MULTIPLY", id_soc, 3.07), seed_offset * 2.3), _math(ng, "MULTIPLY", frame_soc, 1.09), 47.1 + seed_offset * 0.89), wn3.inputs["Vector"])
    ng.links.new(_math(ng, "ADD", _math(ng, "MULTIPLY", frame_soc, 1.79), _math(ng, "MULTIPLY", id_soc, 0.61)), wn3.inputs["W"])

    u1x, u1y, u1z = _sep_xyz(ng, wn1.outputs["Color"])
    u2x, u2y, u2z = _sep_xyz(ng, wn2.outputs["Color"])
    gx, gy = _gaussian_pair(ng, u1x, u2x)
    gz, g_rot = _gaussian_pair(ng, u1y, u2y)
    # Use z-components & wn3 for completely independent rotational axis in S^2
    rot_axis = _vmath(ng, "NORMALIZE", _vmath(ng, "SUBTRACT", wn3.outputs["Color"], (0.5, 0.5, 0.5)))
    return _combine_xyz(ng, gx, gy, gz), rot_axis, g_rot, wn1.outputs["Value"], wn2.outputs["Value"]


def _brownian_jitter_3d(ng, seed_vec, id_seed, frame_soc, amp=12.0, rot_amp=0.6):
    """Smooth bounded local thermal jitter for pre-docked approaching subunits (zero at u_pre==0)."""
    base_coord = _vmath(ng, "SCALE", seed_vec, scale=0.015)
    nz = ng.nodes.new("ShaderNodeTexNoise")
    nz.noise_dimensions = "4D"
    nz.inputs["Scale"].default_value = 2.6
    nz.inputs["Detail"].default_value = 2.0
    nz.inputs["Roughness"].default_value = 0.60
    ng.links.new(base_coord, nz.inputs["Vector"])
    ng.links.new(_math(ng, "ADD", _math(ng, "MULTIPLY", id_seed, 23.17), _math(ng, "MULTIPLY", frame_soc, 0.045)), nz.inputs["W"])
    off = _vmath(ng, "SCALE", _vmath(ng, "SUBTRACT", nz.outputs["Color"], (0.5, 0.5, 0.5)), scale=2.0 * amp)
    if rot_amp <= 0.0:
        return off, None
    nz_r = ng.nodes.new("ShaderNodeTexNoise")
    nz_r.noise_dimensions = "4D"
    nz_r.inputs["Scale"].default_value = 2.1
    ng.links.new(_vmath(ng, "ADD", base_coord, (17.3, 9.1, 5.7)), nz_r.inputs["Vector"])
    ng.links.new(_math(ng, "ADD", _math(ng, "MULTIPLY", id_seed, 11.73), _math(ng, "MULTIPLY", frame_soc, 0.035)), nz_r.inputs["W"])
    rax = _vmath(ng, "NORMALIZE", _vmath(ng, "SUBTRACT", nz_r.outputs["Color"], (0.5, 0.5, 0.5)))
    rang = _math(ng, "MULTIPLY", _math(ng, "SUBTRACT", nz_r.outputs["Fac"], 0.5), 2.0 * rot_amp)
    return off, _aa_rot(ng, rax, rang)


def _gn_tapered_spine_data(ng, pos_vec):
    """Evaluate clamped spine position, tangent, normal, cryo-ET rod R_OM(s), and dR/ds at any 3D point."""
    px, _, pz = _sep_xyz(ng, pos_vec)
    dz = _math(ng, "SUBTRACT", pz, Z_ARC_CENTER)
    th_raw = _math(ng, "ARCTAN2", px, dz)
    th = _math(ng, "MINIMUM", _math(ng, "MAXIMUM", th_raw, -THETA_MAX * 0.996), THETA_MAX * 0.996)
    s_cl = _math(ng, "MULTIPLY", R_CURVE, th)
    sth = _math(ng, "SINE", th)
    cth = _math(ng, "COSINE", th)
    c_sp = _combine_xyz(ng, _math(ng, "MULTIPLY", R_CURVE, sth), 0.0, _math(ng, "ADD", _math(ng, "MULTIPLY", R_CURVE, _math(ng, "SUBTRACT", cth, 1.0)), Z_OFFSET))
    T_vec = _combine_xyz(ng, cth, 0.0, _math(ng, "MULTIPLY", sth, -1.0))
    N_vec = _combine_xyz(ng, sth, 0.0, cth)

    u_raw = _math(ng, "MINIMUM", _math(ng, "MAXIMUM", _math(ng, "DIVIDE", s_cl, L_HALF), -0.985), 0.985)
    u2 = _math(ng, "MULTIPLY", u_raw, u_raw)
    u3 = _math(ng, "MULTIPLY", u2, u_raw)
    u4 = _math(ng, "MULTIPLY", u2, u2)
    sq4 = _math(ng, "SQRT", _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", 1.0, u4), 1e-4))
    tap = _math(ng, "SUBTRACT", 1.0, _math(ng, "MULTIPLY", 0.08, u2))
    r_om = _math(ng, "MULTIPLY", R_OM_MID, _math(ng, "MULTIPLY", sq4, tap))

    term1 = _math(ng, "MULTIPLY", _math(ng, "DIVIDE", _math(ng, "MULTIPLY", -2.0, u3), sq4), tap)
    term2 = _math(ng, "MULTIPLY", -0.16, _math(ng, "MULTIPLY", u_raw, sq4))
    dr_du = _math(ng, "MULTIPLY", R_OM_MID, _math(ng, "ADD", term1, term2))
    dr_ds = _math(ng, "DIVIDE", dr_du, L_HALF)
    return c_sp, T_vec, N_vec, r_om, dr_ds


def _confine_inside_tapered_vibrio_3d(ng, world_pos, margin=40.0):
    """Reflectively confine molecules axially and radially inside FULL 3D cryo-ET cytoplasm (zero polar leaks!)."""
    px, _, pz = _sep_xyz(ng, world_pos)
    dz = _math(ng, "SUBTRACT", pz, Z_ARC_CENTER)
    th_raw = _math(ng, "ARCTAN2", px, dz)
    s_raw = _math(ng, "MULTIPLY", R_CURVE, th_raw)

    m_ax = 62.0 if margin >= 44.0 else 58.0
    m_rad = 52.0 if margin >= 44.0 else 48.0
    s_min = -(L_HALF - m_ax - 2.0)
    s_max = +(L_HALF - m_ax - 2.0)
    s_hi = _math(ng, "MINIMUM", s_raw, _math(ng, "SUBTRACT", 2.0 * s_max, s_raw))
    s_ref = _math(ng, "MAXIMUM", s_hi, _math(ng, "SUBTRACT", 2.0 * s_min, s_hi))
    s_cl = _math(ng, "MINIMUM", _math(ng, "MAXIMUM", s_ref, s_min), s_max)

    th = _math(ng, "DIVIDE", s_cl, R_CURVE)
    sth = _math(ng, "SINE", th)
    cth = _math(ng, "COSINE", th)
    c_sp = _combine_xyz(ng, _math(ng, "MULTIPLY", R_CURVE, sth), 0.0, _math(ng, "ADD", _math(ng, "MULTIPLY", R_CURVE, _math(ng, "SUBTRACT", cth, 1.0)), Z_OFFSET))
    T_vec = _combine_xyz(ng, cth, 0.0, _math(ng, "MULTIPLY", sth, -1.0))

    d_raw = _vmath(ng, "SUBTRACT", world_pos, c_sp)
    d_ax = _vmath(ng, "DOT_PRODUCT", d_raw, T_vec)
    d_perp = _vmath(ng, "SUBTRACT", d_raw, _vmath(ng, "SCALE", T_vec, scale=d_ax))
    dist = _vmath(ng, "LENGTH", d_perp)
    d_unit = _vmath(ng, "NORMALIZE", d_perp)

    u_c = _math(ng, "MINIMUM", _math(ng, "MAXIMUM", _math(ng, "DIVIDE", s_cl, max(1.0, L_HALF - m_ax)), -0.992), 0.992)
    u2 = _math(ng, "MULTIPLY", u_c, u_c)
    u4 = _math(ng, "MULTIPLY", u2, u2)
    sq4 = _math(ng, "SQRT", _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", 1.0, u4), 1e-4))
    tap = _math(ng, "SUBTRACT", 1.0, _math(ng, "MULTIPLY", 0.08, u2))
    r_max = _math(ng, "MAXIMUM", _math(ng, "MULTIPLY", R_OM_MID - m_rad, _math(ng, "MULTIPLY", sq4, tap)), 8.0)

    r_refl = _math(ng, "MAXIMUM", 4.0, _math(ng, "SUBTRACT", _math(ng, "MULTIPLY", 2.0, r_max), dist))
    r_target = _math(ng, "MINIMUM", dist, r_refl)
    return _vmath(ng, "ADD", c_sp, _vmath(ng, "SCALE", d_unit, scale=r_target))


def _clamp_outside_tapered_vibrio_3d(ng, world_pos, extra_margin=10.0):
    c_sp, _, _, r_om, _ = _gn_tapered_spine_data(ng, world_pos)
    r_min = _math(ng, "ADD", r_om, extra_margin)
    d = _vmath(ng, "SUBTRACT", world_pos, c_sp)
    dist = _vmath(ng, "LENGTH", d)
    d_unit = _vmath(ng, "NORMALIZE", d)
    r_target = _math(ng, "MAXIMUM", dist, r_min)
    return _vmath(ng, "ADD", c_sp, _vmath(ng, "SCALE", d_unit, scale=r_target))


def _membrane_pos_rot_gn(ng, s_soc, psi_soc, spin_soc, depth_inward=0.0, align_inward=True):
    """Exact cryo-ET curved-rod membrane position (at depth_inward) and local surface orientation."""
    s_cl = _math(ng, "MINIMUM", _math(ng, "MAXIMUM", s_soc, -0.96 * L_HALF), 0.96 * L_HALF)
    th = _math(ng, "DIVIDE", s_cl, R_CURVE)
    sth = _math(ng, "SINE", th)
    cth = _math(ng, "COSINE", th)
    c_sp = _combine_xyz(ng, _math(ng, "MULTIPLY", R_CURVE, sth), 0.0, _math(ng, "ADD", _math(ng, "MULTIPLY", R_CURVE, _math(ng, "SUBTRACT", cth, 1.0)), Z_OFFSET))
    T_vec = _combine_xyz(ng, cth, 0.0, _math(ng, "MULTIPLY", sth, -1.0))
    N_vec = _combine_xyz(ng, sth, 0.0, cth)

    u_raw = _math(ng, "DIVIDE", s_cl, L_HALF)
    u2 = _math(ng, "MULTIPLY", u_raw, u_raw)
    u3 = _math(ng, "MULTIPLY", u2, u_raw)
    u4 = _math(ng, "MULTIPLY", u2, u2)
    sq4 = _math(ng, "SQRT", _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", 1.0, u4), 1e-4))
    tap = _math(ng, "SUBTRACT", 1.0, _math(ng, "MULTIPLY", 0.08, u2))
    r_om = _math(ng, "MULTIPLY", R_OM_MID, _math(ng, "MULTIPLY", sq4, tap))

    term1 = _math(ng, "MULTIPLY", _math(ng, "DIVIDE", _math(ng, "MULTIPLY", -2.0, u3), sq4), tap)
    term2 = _math(ng, "MULTIPLY", -0.16, _math(ng, "MULTIPLY", u_raw, sq4))
    dr_ds = _math(ng, "DIVIDE", _math(ng, "MULTIPLY", R_OM_MID, _math(ng, "ADD", term1, term2)), L_HALF)

    e_rad = _vmath(ng, "ADD", _vmath(ng, "SCALE", (0.0, -1.0, 0.0), scale=_math(ng, "COSINE", psi_soc)), _vmath(ng, "SCALE", N_vec, scale=_math(ng, "SINE", psi_soc)))
    n_out = _vmath(ng, "NORMALIZE", _vmath(ng, "SUBTRACT", e_rad, _vmath(ng, "SCALE", T_vec, scale=dr_ds)))
    align_vec = _vmath(ng, "SCALE", n_out, scale=-1.0) if align_inward else n_out
    pos_surf = _vmath(ng, "ADD", c_sp, _vmath(ng, "SCALE", e_rad, scale=r_om))
    if depth_inward != 0.0:
        pos_surf = _vmath(ng, "SUBTRACT", pos_surf, _vmath(ng, "SCALE", n_out, scale=depth_inward))

    align = ng.nodes.new("FunctionNodeAlignRotationToVector")
    align.axis = "Y"
    ng.links.new(align_vec, align.inputs["Vector"])
    rot_surf = _rot_combine(ng, align.outputs["Rotation"], _aa_rot(ng, align_vec, spin_soc), space="GLOBAL")
    return pos_surf, rot_surf


def _slice_geom(ng, geom_pts, extra_del_sel=None):
    pos_after = ng.nodes.new("GeometryNodeInputPosition").outputs[0]
    d_slice, keep_for_gi = _eval_d_slice(ng, pos_after)
    del_cut = _bmath(ng, "AND", _bmath(ng, "NOT", keep_for_gi), _math(ng, "LESS_THAN", d_slice, 0.0))
    del_sel = _bmath(ng, "OR", del_cut, extra_del_sel) if extra_del_sel is not None else del_cut
    del_g = ng.nodes.new("GeometryNodeDeleteGeometry")
    ng.links.new(geom_pts, del_g.inputs["Geometry"])
    ng.links.new(del_sel, del_g.inputs["Selection"])
    return del_g.outputs["Geometry"]


def _slice_geom_rim(ng, geom_pts, keep_rim_soc, frame_soc, t_rel_soc, extra_del_sel=None):
    """Protect rim overhang (keep_rim>0.5) only if basal anchor p_om is near/inside kept side (d_anchor>-24 nm)."""
    pos_after = ng.nodes.new("GeometryNodeInputPosition").outputs[0]
    d_slice, keep_for_gi = _eval_d_slice(ng, pos_after)
    d_anchor, _ = _eval_d_slice(ng, _attr(ng, "p_om", "FLOAT_VECTOR"))
    anchor_kept = _math(ng, "GREATER_THAN", d_anchor, -24.0)
    keep_rim = _bmath(ng, "AND", _math(ng, "GREATER_THAN", keep_rim_soc, 0.5), anchor_kept)
    is_faded_rel = _math(ng, "GREATER_THAN", frame_soc, _math(ng, "ADD", t_rel_soc, 45.0))
    cut_thresh = _mix_float(ng, keep_rim, 0.0, -75.0)
    allow_cut = _bmath(ng, "AND", _bmath(ng, "NOT", keep_for_gi), _bmath(ng, "OR", _bmath(ng, "NOT", keep_rim), is_faded_rel))
    del_cut = _bmath(ng, "AND", allow_cut, _math(ng, "LESS_THAN", d_slice, cut_thresh))
    del_sel = _bmath(ng, "OR", del_cut, extra_del_sel) if extra_del_sel is not None else del_cut
    del_g = ng.nodes.new("GeometryNodeDeleteGeometry")
    ng.links.new(geom_pts, del_g.inputs["Geometry"])
    ng.links.new(del_sel, del_g.inputs["Selection"])
    return del_g.outputs["Geometry"]


def _instance_simple(ng, pts_geom, rot_soc, mol_obj, selection=None):
    oi = ng.nodes.new("GeometryNodeObjectInfo")
    oi.inputs[0].default_value = mol_obj
    iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
    ng.links.new(pts_geom, iop.inputs["Points"])
    if selection is not None:
        ng.links.new(selection, iop.inputs["Selection"])
    ng.links.new(oi.outputs["Geometry"], iop.inputs["Instance"])
    ng.links.new(rot_soc, iop.inputs["Rotation"])
    return iop.outputs["Instances"]


def _instance_active_or_pool(ng, pts_geom, rot_soc, mol_active, mol_pool, is_pool_sel):
    """Render opaque crisp Mat_Active_* while assembled/unbinding, and dithered depth-fading Mat_Pool_* once released!"""
    sel_act = _bmath(ng, "NOT", is_pool_sel)
    inst_act = _instance_simple(ng, pts_geom, rot_soc, mol_active, selection=sel_act)
    inst_pool = _instance_simple(ng, pts_geom, rot_soc, mol_pool, selection=is_pool_sel)
    jg = ng.nodes.new("GeometryNodeJoinGeometry")
    ng.links.new(inst_act, jg.inputs["Geometry"])
    ng.links.new(inst_pool, jg.inputs["Geometry"])
    return jg.outputs["Geometry"]


def _dt_scale_node(ng, delta_time_soc):
    # At frame == 1, Delta_Time == 0 -> 0 step; at 30 fps playback, Delta_Time == 1/30 -> 1.0
    return _math(ng, "SQRT", _math(ng, "MINIMUM", _math(ng, "MAXIMUM", _math(ng, "MULTIPLY", delta_time_soc, 30.0), 0.0), 4.0))


def _smooth_antideriv(ng, a):
    a2 = _math(ng, "MULTIPLY", a, a)
    a3 = _math(ng, "MULTIPLY", a2, a)
    a4 = _math(ng, "MULTIPLY", a2, a2)
    return _math(ng, "SUBTRACT", a3, _math(ng, "MULTIPLY", a4, 0.5))


def _contraction_wave_for_r(ng, r_val, r_wave, hw=7.0):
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


# =========================================================================
# 1. Background 3D Volumetric Pools via Geometry Nodes Simulation Zone
# =========================================================================
def build_gn_cytoplasmic_diffusion(mol_obj, sigma_1d_nm=5.47, sigma_rot_rad=0.322, margin=40.0):
    """True frame-by-frame Markovian 3D Brownian walk calculated natively by Blender Simulation Zone."""
    name = f"GN_SimDiff_{mol_obj.name}"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    bio_frame, speed_mult, frame = _bio_clock(ng)
    q_init = _attr(ng, "quat_init", "QUATERNION")

    val_nfree = ng.nodes.new("ShaderNodeValue")
    val_nfree.name = "N_Free_Count"
    val_nfree.label = "N_Free_Count"
    val_nfree.outputs[0].default_value = 1e9

    si = ng.nodes.new("GeometryNodeSimulationInput")
    so = ng.nodes.new("GeometryNodeSimulationOutput")
    si.pair_with_output(so)
    so.state_items.new("ROTATION", "Rot")
    ng.links.new(gin.outputs["Geometry"], si.inputs["Geometry"])
    ng.links.new(q_init, si.inputs["Rot"])

    idx = ng.nodes.new("GeometryNodeInputIndex").outputs[0]
    pos_sim = ng.nodes.new("GeometryNodeInputPosition").outputs[0]
    dt_sc = _dt_scale_node(ng, si.outputs["Delta Time"])
    dt_bio = _math(ng, "MULTIPLY", dt_sc, _math(ng, "SQRT", speed_mult))
    xi_vec, rot_ax, g_rot, _, _ = _gaussian_kicks(ng, idx, frame, seed_offset=3.1)

    step_vec = _vmath(ng, "SCALE", xi_vec, scale=_math(ng, "MULTIPLY", sigma_1d_nm, dt_bio))
    pos_next = _confine_inside_tapered_vibrio_3d(ng, _vmath(ng, "ADD", pos_sim, step_vec), margin=margin)
    rot_step = _aa_rot(ng, rot_ax, _math(ng, "MULTIPLY", g_rot, _math(ng, "MULTIPLY", sigma_rot_rad, dt_bio)))
    rot_next = _rot_combine(ng, si.outputs["Rot"], rot_step, space="GLOBAL")

    sp = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(si.outputs["Geometry"], sp.inputs["Geometry"])
    ng.links.new(pos_next, sp.inputs["Position"])
    ng.links.new(sp.outputs["Geometry"], so.inputs["Geometry"])
    ng.links.new(rot_next, so.inputs["Rot"])

    idx_out = ng.nodes.new("GeometryNodeInputIndex").outputs[0]
    del_recruited = _math(ng, "GREATER_THAN", idx_out, _math(ng, "SUBTRACT", val_nfree.outputs[0], 0.5))
    pts_sliced = _slice_geom(ng, so.outputs["Geometry"], extra_del_sel=del_recruited)
    inst = _instance_simple(ng, pts_sliced, so.outputs["Rot"], mol_obj)
    ng.links.new(inst, gout.inputs["Geometry"])
    return ng


def build_gn_membrane_pool_diffusion(
    mol_obj,
    name_suffix="TssJLM",
    sigma_s=0.58,
    sigma_psi=0.0014,
    depth_inward=0.0,
    align_inward=True,
    spin_speed=0.0,
    seed_offset=17.5,
):
    """True 2D lateral Brownian random walk confined strictly inside the curved cryo-ET OM or IM envelope."""
    name = f"GN_SimDiff_Membrane_{name_suffix}"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    bio_frame, speed_mult, frame = _bio_clock(ng)
    s0 = _attr(ng, "s0", "FLOAT")
    psi0 = _attr(ng, "psi0", "FLOAT")
    spin0 = _attr(ng, "spin0", "FLOAT")

    val_nfree = ng.nodes.new("ShaderNodeValue")
    val_nfree.name = "N_Free_Count"
    val_nfree.label = "N_Free_Count"
    val_nfree.outputs[0].default_value = 1e9

    si = ng.nodes.new("GeometryNodeSimulationInput")
    so = ng.nodes.new("GeometryNodeSimulationOutput")
    si.pair_with_output(so)
    so.state_items.new("FLOAT", "S_Cur")
    so.state_items.new("FLOAT", "Psi_Cur")
    so.state_items.new("FLOAT", "Spin_Cur")
    ng.links.new(gin.outputs["Geometry"], si.inputs["Geometry"])
    ng.links.new(s0, si.inputs["S_Cur"])
    ng.links.new(psi0, si.inputs["Psi_Cur"])
    ng.links.new(spin0, si.inputs["Spin_Cur"])

    idx = ng.nodes.new("GeometryNodeInputIndex").outputs[0]
    dt_sc = _dt_scale_node(ng, si.outputs["Delta Time"])
    dt_bio = _math(ng, "MULTIPLY", dt_sc, _math(ng, "SQRT", speed_mult))
    xi_vec, _, g_rot, _, _ = _gaussian_kicks(ng, idx, frame, seed_offset=seed_offset)
    gx, gy, _ = _sep_xyz(ng, xi_vec)

    s_cur = si.outputs["S_Cur"]
    u_raw = _math(ng, "MINIMUM", _math(ng, "MAXIMUM", _math(ng, "DIVIDE", s_cur, L_HALF), -0.985), 0.985)
    u2 = _math(ng, "MULTIPLY", u_raw, u_raw)
    u3 = _math(ng, "MULTIPLY", u2, u_raw)
    u4 = _math(ng, "MULTIPLY", u2, u2)
    sq4 = _math(ng, "SQRT", _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", 1.0, u4), 1e-4))
    tap = _math(ng, "SUBTRACT", 1.0, _math(ng, "MULTIPLY", 0.08, u2))
    r_om = _math(ng, "MULTIPLY", R_OM_MID, _math(ng, "MULTIPLY", sq4, tap))
    r_eff = _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", r_om, depth_inward), 18.0)

    term1 = _math(ng, "MULTIPLY", _math(ng, "DIVIDE", _math(ng, "MULTIPLY", -2.0, u3), sq4), tap)
    term2 = _math(ng, "MULTIPLY", -0.16, _math(ng, "MULTIPLY", u_raw, sq4))
    dr_ds = _math(ng, "DIVIDE", _math(ng, "MULTIPLY", R_OM_MID, _math(ng, "ADD", term1, term2)), L_HALF)
    g_ss = _math(ng, "ADD", 1.0, _math(ng, "MULTIPLY", dr_ds, dr_ds))
    inv_sqrt_gss = _math(ng, "DIVIDE", 1.0, _math(ng, "SQRT", g_ss))

    # Metric-corrected curved-manifold diffusion + Ito area-preservation drift (zero pole pileup)
    sig_s_dt = _math(ng, "MULTIPLY", sigma_s, dt_bio)
    s_drift = _math(
        ng,
        "MULTIPLY",
        _math(ng, "MULTIPLY", 0.5, _math(ng, "MULTIPLY", sig_s_dt, sig_s_dt)),
        _math(ng, "DIVIDE", dr_ds, _math(ng, "MULTIPLY", r_eff, g_ss)),
    )
    s_step = _math(ng, "ADD", _math(ng, "MULTIPLY", gx, _math(ng, "MULTIPLY", sig_s_dt, inv_sqrt_gss)), s_drift)
    s_raw = _math(ng, "ADD", s_cur, s_step)
    s_lim = 0.95 * L_HALF
    s_hi_ref = _math(ng, "MINIMUM", s_raw, _math(ng, "SUBTRACT", 2.0 * s_lim, s_raw))
    s_next = _math(ng, "MAXIMUM", s_hi_ref, _math(ng, "SUBTRACT", -2.0 * s_lim, s_hi_ref))
    sig_psi_eff = _math(ng, "MULTIPLY", sigma_psi, _math(ng, "DIVIDE", R_OM_MID, r_eff))
    psi_next = _math(ng, "ADD", si.outputs["Psi_Cur"], _math(ng, "MULTIPLY", gy, _math(ng, "MULTIPLY", sig_psi_eff, dt_bio)))
    spin_next = _math(ng, "ADD", si.outputs["Spin_Cur"], _math(ng, "MULTIPLY", g_rot, _math(ng, "MULTIPLY", 0.045, dt_bio)))

    ng.links.new(si.outputs["Geometry"], so.inputs["Geometry"])
    ng.links.new(s_next, so.inputs["S_Cur"])
    ng.links.new(psi_next, so.inputs["Psi_Cur"])
    ng.links.new(spin_next, so.inputs["Spin_Cur"])

    spin_eval = so.outputs["Spin_Cur"]
    if spin_speed != 0.0:
        spin_eval = _math(ng, "ADD", spin_eval, _math(ng, "MULTIPLY", bio_frame, spin_speed))

    # Compute world membrane pos & rot cleanly OUTSIDE Simulation Zone from evolved (S_Cur, Psi_Cur, Spin_Cur)
    pos_surf, rot_surf = _membrane_pos_rot_gn(
        ng, so.outputs["S_Cur"], so.outputs["Psi_Cur"], spin_eval, depth_inward=depth_inward, align_inward=align_inward
    )
    sp = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(so.outputs["Geometry"], sp.inputs["Geometry"])
    ng.links.new(pos_surf, sp.inputs["Position"])

    idx_out = ng.nodes.new("GeometryNodeInputIndex").outputs[0]
    del_recruited = _math(ng, "GREATER_THAN", idx_out, _math(ng, "SUBTRACT", val_nfree.outputs[0], 0.5))
    pts_sliced = _slice_geom(ng, sp.outputs["Geometry"], extra_del_sel=del_recruited)
    inst = _instance_simple(ng, pts_sliced, rot_surf, mol_obj)
    ng.links.new(inst, gout.inputs["Geometry"])
    return ng


def build_gn_surface_ompu(mol_ompu):
    name = "GN_SurfaceBrush_OmpU"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    q_surf = _attr(ng, "quat_surf", "QUATERNION")
    pts_sliced = _slice_geom(ng, gin.outputs["Geometry"])
    inst = _instance_simple(ng, pts_sliced, q_surf, mol_ompu)
    ng.links.new(inst, gout.inputs["Geometry"])
    return ng


def build_gn_surface_im_protein(mol_obj, spin_speed=0.0):
    name = f"GN_IM_Embedded_{mol_obj.name}"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    bio_frame, _, _ = _bio_clock(ng)
    q_surf = _attr(ng, "quat_surf", "QUATERNION")
    inward = _attr(ng, "inward_vec", "FLOAT_VECTOR")
    if spin_speed != 0.0:
        idx = ng.nodes.new("GeometryNodeInputIndex").outputs[0]
        ang = _math(ng, "ADD", _math(ng, "MULTIPLY", idx, 1.37), _math(ng, "MULTIPLY", bio_frame, spin_speed))
        rot_use = _rot_combine(ng, q_surf, _aa_rot(ng, inward, ang), space="GLOBAL")
    else:
        rot_use = q_surf
    pts_sliced = _slice_geom(ng, gin.outputs["Geometry"])
    inst = _instance_simple(ng, pts_sliced, rot_use, mol_obj)
    ng.links.new(inst, gout.inputs["Geometry"])
    return ng


def build_gn_flexible_lps(mol_lps, sway_amp=14.0):
    """Pure GPU-instanced O-antigen brush with 4D noise angular sway (zero RealizeInstances!)."""
    name = "GN_SurfaceBrush_LPS"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    bio_frame, _, _ = _bio_clock(ng)
    q_surf = _attr(ng, "quat_surf", "QUATERNION")
    pts_sliced = _slice_geom(ng, gin.outputs["Geometry"])

    pos_p = ng.nodes.new("GeometryNodeInputPosition").outputs[0]
    nz = ng.nodes.new("ShaderNodeTexNoise")
    nz.noise_dimensions = "4D"
    nz.inputs["Scale"].default_value = 0.06
    nz.inputs["Detail"].default_value = 2.0
    ng.links.new(pos_p, nz.inputs["Vector"])
    ng.links.new(_math(ng, "MULTIPLY", bio_frame, 0.09), nz.inputs["W"])

    nx, ny, nz_c = _sep_xyz(ng, nz.outputs["Color"])
    tilt_ax = _vmath(
        ng,
        "NORMALIZE",
        _combine_xyz(
            ng,
            _math(ng, "ADD", _math(ng, "SUBTRACT", nx, 0.5), 0.001),
            0.0,
            _math(ng, "SUBTRACT", nz_c, 0.5),
        ),
    )
    max_tilt = min(0.28, 0.24 * (sway_amp / 14.0))
    tilt_ang = _math(ng, "MULTIPLY", _math(ng, "SUBTRACT", ny, 0.5), 2.0 * max_tilt)
    rot_sway = _rot_combine(ng, q_surf, _aa_rot(ng, tilt_ax, tilt_ang), space="LOCAL")

    inst = _instance_simple(ng, pts_sliced, rot_sway, mol_lps)
    ng.links.new(inst, gout.inputs["Geometry"])
    return ng


def build_gn_porous_pg_sacculus(mat_pg):
    """Turn 3D glycan hoops + axial peptide cross-bridges into a tubular open-pore peptidoglycan meshwork."""
    name = "GN_Porous_PG_Sacculus"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    pos = ng.nodes.new("GeometryNodeInputPosition").outputs[0]
    d_slice, keep_for_gi = _eval_d_slice(ng, pos)
    del_sel = _bmath(ng, "AND", _bmath(ng, "NOT", keep_for_gi), _math(ng, "LESS_THAN", d_slice, 0.0))
    del_g = ng.nodes.new("GeometryNodeDeleteGeometry")
    del_g.domain = "EDGE"
    ng.links.new(gin.outputs["Geometry"], del_g.inputs["Geometry"])
    ng.links.new(del_sel, del_g.inputs["Selection"])

    m2c = ng.nodes.new("GeometryNodeMeshToCurve")
    ng.links.new(del_g.outputs["Geometry"], m2c.inputs["Mesh"])

    scr = ng.nodes.new("GeometryNodeSetCurveRadius")
    ng.links.new(m2c.outputs["Curve"], scr.inputs["Curve"])
    ng.links.new(_attr(ng, "pg_rad", "FLOAT"), scr.inputs["Radius"])

    prof = ng.nodes.new("GeometryNodeCurvePrimitiveCircle")
    prof.inputs["Resolution"].default_value = 5
    prof.inputs["Radius"].default_value = 1.0

    c2m = ng.nodes.new("GeometryNodeCurveToMesh")
    c2m.inputs["Fill Caps"].default_value = True
    ng.links.new(scr.outputs["Curve"], c2m.inputs["Curve"])
    ng.links.new(prof.outputs["Curve"], c2m.inputs["Profile Curve"])

    sm = ng.nodes.new("GeometryNodeSetShadeSmooth")
    sm.inputs["Shade Smooth"].default_value = True
    ng.links.new(c2m.outputs["Mesh"], sm.inputs["Geometry"])

    smat = ng.nodes.new("GeometryNodeSetMaterial")
    smat.inputs["Material"].default_value = mat_pg
    ng.links.new(sm.outputs["Geometry"], smat.inputs["Geometry"])
    ng.links.new(smat.outputs["Geometry"], gout.inputs["Geometry"])
    return ng


def build_gn_pg_site08_cleavage(mat_pg, site_pg_pos: tuple[float, float, float]):
    """High-resolution 5.5 nm PG patch at Site_08 dynamically cleaved into a ~34 nm portal by TagX."""
    name = "GN_Porous_PG_Site08_Cleavage"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for k, dv in (("T_Cleave0", 1260.0), ("T_Cleave1", 1295.0), ("R_Hole_Max", 17.0)):
        s = ng.interface.new_socket(name=k, in_out="INPUT", socket_type="NodeSocketFloat")
        s.default_value = dv
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    bio_frame, _, _ = _bio_clock(ng)
    r_hole = _map(
        ng,
        bio_frame,
        gin.outputs["T_Cleave0"],
        gin.outputs["T_Cleave1"],
        0.0,
        gin.outputs["R_Hole_Max"],
        interp="SMOOTHSTEP",
        clamp=True,
    )

    pos = ng.nodes.new("GeometryNodeInputPosition").outputs[0]
    d_slice, keep_for_gi = _eval_d_slice(ng, pos)
    del_slice = _bmath(ng, "AND", _bmath(ng, "NOT", keep_for_gi), _math(ng, "LESS_THAN", d_slice, 0.0))

    del_e = ng.nodes.new("GeometryNodeDeleteGeometry")
    del_e.domain = "EDGE"
    ng.links.new(gin.outputs["Geometry"], del_e.inputs["Geometry"])
    ng.links.new(del_slice, del_e.inputs["Selection"])

    pos2 = ng.nodes.new("GeometryNodeInputPosition").outputs[0]
    dist_site = _vmath(ng, "DISTANCE", pos2, tuple(float(v) for v in site_pg_pos))
    in_hole = _math(ng, "LESS_THAN", dist_site, r_hole)

    del_p = ng.nodes.new("GeometryNodeDeleteGeometry")
    del_p.domain = "POINT"
    ng.links.new(del_e.outputs["Geometry"], del_p.inputs["Geometry"])
    ng.links.new(in_hole, del_p.inputs["Selection"])

    m2c = ng.nodes.new("GeometryNodeMeshToCurve")
    ng.links.new(del_p.outputs["Geometry"], m2c.inputs["Mesh"])

    scr = ng.nodes.new("GeometryNodeSetCurveRadius")
    ng.links.new(m2c.outputs["Curve"], scr.inputs["Curve"])
    ng.links.new(_attr(ng, "pg_rad", "FLOAT"), scr.inputs["Radius"])

    prof = ng.nodes.new("GeometryNodeCurvePrimitiveCircle")
    prof.inputs["Resolution"].default_value = 5
    prof.inputs["Radius"].default_value = 1.0

    c2m = ng.nodes.new("GeometryNodeCurveToMesh")
    c2m.inputs["Fill Caps"].default_value = True
    ng.links.new(scr.outputs["Curve"], c2m.inputs["Curve"])
    ng.links.new(prof.outputs["Curve"], c2m.inputs["Profile Curve"])

    sm = ng.nodes.new("GeometryNodeSetShadeSmooth")
    sm.inputs["Shade Smooth"].default_value = True
    ng.links.new(c2m.outputs["Mesh"], sm.inputs["Geometry"])

    smat = ng.nodes.new("GeometryNodeSetMaterial")
    smat.inputs["Material"].default_value = mat_pg
    ng.links.new(sm.outputs["Geometry"], smat.inputs["Geometry"])
    ng.links.new(smat.outputs["Geometry"], gout.inputs["Geometry"])
    return ng


# =========================================================================
# 2. Single-Event T6SS Lifecycle Builders (Flush Basal Stack + Simulation Zone!)
# =========================================================================
def _add_mc_bp_sockets(ng):
    for k, dv in (("T_On0", 445.0), ("Dur_On", 45.0), ("T_Off0", 1100.0), ("Keep_Assembled_Rim", 0.0)):
        s = ng.interface.new_socket(name=k, in_out="INPUT", socket_type="NodeSocketFloat")
        s.default_value = dv


def build_gn_mc_event(mol_active, mol_pool, sigma_s=0.58, sigma_psi=0.0014):
    """5 TssJLM protomers assembling and disassembling via 2D Simulation Zone STRICTLY inside curved OM."""
    name = "GN_T6SS_TssJLM_Event"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    _add_mc_bp_sockets(ng)
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    bio_frame, speed_mult, frame = _bio_clock(ng)
    idx = ng.nodes.new("GeometryNodeInputIndex").outputs[0]
    t_on0 = gin.outputs["T_On0"]
    dur_on = gin.outputs["Dur_On"]
    t_off0 = gin.outputs["T_Off0"]

    s_site = _attr(ng, "s_site", "FLOAT")
    psi_site = _attr(ng, "psi_site", "FLOAT")
    ds_pre = _attr(ng, "ds_pre", "FLOAT")
    dpsi_pre = _attr(ng, "dpsi_pre", "FLOAT")
    ds_post = _attr(ng, "ds_post", "FLOAT")
    dpsi_post = _attr(ng, "dpsi_post", "FLOAT")
    spin_site = _attr(ng, "spin_site", "FLOAT")

    u_pre = _map(ng, _math(ng, "SUBTRACT", _math(ng, "ADD", t_on0, dur_on), bio_frame), 0.0, dur_on, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    off_jit, _ = _brownian_jitter_3d(ng, _combine_xyz(ng, s_site, psi_site, idx), idx, bio_frame, amp=22.0, rot_amp=0.0)
    jx, jy, _ = _sep_xyz(ng, off_jit)
    s_det = _math(ng, "ADD", s_site, _math(ng, "MULTIPLY", u_pre, _math(ng, "ADD", ds_pre, jx)))
    psi_det = _math(ng, "ADD", psi_site, _math(ng, "MULTIPLY", u_pre, _math(ng, "ADD", dpsi_pre, _math(ng, "MULTIPLY", jy, 0.002))))
    spin_det = _math(ng, "ADD", spin_site, _math(ng, "MULTIPLY", u_pre, 1.2))

    si = ng.nodes.new("GeometryNodeSimulationInput")
    so = ng.nodes.new("GeometryNodeSimulationOutput")
    si.pair_with_output(so)
    so.state_items.new("FLOAT", "S_Cur")
    so.state_items.new("FLOAT", "Psi_Cur")
    so.state_items.new("FLOAT", "Spin_Cur")
    ng.links.new(gin.outputs["Geometry"], si.inputs["Geometry"])
    ng.links.new(s_det, si.inputs["S_Cur"])
    ng.links.new(psi_det, si.inputs["Psi_Cur"])
    ng.links.new(spin_det, si.inputs["Spin_Cur"])

    is_dis = _math(ng, "GREATER_THAN", bio_frame, t_off0)
    dt_sc = _dt_scale_node(ng, si.outputs["Delta Time"])
    dt_bio = _math(ng, "MULTIPLY", dt_sc, _math(ng, "SQRT", speed_mult))
    drift_dt = _math(ng, "MULTIPLY", speed_mult, dt_sc)
    xi_vec, _, g_rot, _, _ = _gaussian_kicks(ng, idx, frame, seed_offset=201.0)
    gx, gy, _ = _sep_xyz(ng, xi_vec)
    dt_rel = _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", bio_frame, t_off0), 0.0)
    unbind_w = _math(ng, "MULTIPLY", _math(ng, "EXPONENT", _math(ng, "DIVIDE", dt_rel, -10.0)), drift_dt)

    s_step = _math(ng, "ADD", _math(ng, "MULTIPLY", ds_post, _math(ng, "MULTIPLY", unbind_w, 0.095)), _math(ng, "MULTIPLY", gx, _math(ng, "MULTIPLY", sigma_s, dt_bio)))
    psi_step = _math(ng, "ADD", _math(ng, "MULTIPLY", dpsi_post, _math(ng, "MULTIPLY", unbind_w, 0.095)), _math(ng, "MULTIPLY", gy, _math(ng, "MULTIPLY", sigma_psi, dt_bio)))
    s_raw = _math(ng, "ADD", si.outputs["S_Cur"], s_step)
    s_lim = 0.95 * L_HALF
    s_sim = _math(ng, "MAXIMUM", _math(ng, "MINIMUM", s_raw, _math(ng, "SUBTRACT", 2.0 * s_lim, s_raw)), _math(ng, "SUBTRACT", -2.0 * s_lim, s_raw))
    psi_sim = _math(ng, "ADD", si.outputs["Psi_Cur"], psi_step)
    spin_sim = _math(ng, "ADD", si.outputs["Spin_Cur"], _math(ng, "MULTIPLY", g_rot, _math(ng, "MULTIPLY", 0.045, dt_bio)))

    s_out = _mix_float(ng, is_dis, s_det, s_sim)
    psi_out = _mix_float(ng, is_dis, psi_det, psi_sim)
    spin_out = _mix_float(ng, is_dis, spin_det, spin_sim)

    ng.links.new(si.outputs["Geometry"], so.inputs["Geometry"])
    ng.links.new(s_out, so.inputs["S_Cur"])
    ng.links.new(psi_out, so.inputs["Psi_Cur"])
    ng.links.new(spin_out, so.inputs["Spin_Cur"])

    # Compute exact world membrane pose OUTSIDE Simulation Zone from evolved (S_Cur, Psi_Cur, Spin_Cur)
    pos_surf, rot_surf = _membrane_pos_rot_gn(ng, so.outputs["S_Cur"], so.outputs["Psi_Cur"], so.outputs["Spin_Cur"], depth_inward=0.0)
    sp = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(so.outputs["Geometry"], sp.inputs["Geometry"])
    ng.links.new(pos_surf, sp.inputs["Position"])

    before_mc = _math(ng, "LESS_THAN", bio_frame, _math(ng, "SUBTRACT", t_on0, 2.0))
    after_retire = _math(ng, "GREATER_THAN", bio_frame, _math(ng, "ADD", t_off0, 120.0))
    pts_sliced = _slice_geom_rim(ng, sp.outputs["Geometry"], gin.outputs["Keep_Assembled_Rim"], bio_frame, t_off0, extra_del_sel=_bmath(ng, "OR", before_mc, after_retire))
    is_pool = _math(ng, "GREATER_THAN", bio_frame, _math(ng, "ADD", t_off0, 12.0))
    inst = _instance_active_or_pool(ng, pts_sliced, rot_surf, mol_active, mol_pool, is_pool)
    ng.links.new(inst, gout.inputs["Geometry"])
    return ng


def build_gn_tagx_event(mol_active, mol_pool, sigma_s=0.62, sigma_psi=0.0015):
    """TagX-like IM-anchored PG hydrolase arriving to cleave ~34 nm PG hole, stepping aside, & dispersing."""
    name = "GN_T6SS_TagX_Event"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for k, dv in (
        ("T_On0", 1235.0),
        ("T_Cleave0", 1260.0),
        ("T_Cleave1", 1295.0),
        ("T_Off0", 1355.0),
        ("Keep_Assembled_Rim", 1.0),
    ):
        s = ng.interface.new_socket(name=k, in_out="INPUT", socket_type="NodeSocketFloat")
        s.default_value = dv
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    bio_frame, speed_mult, frame = _bio_clock(ng)
    idx = ng.nodes.new("GeometryNodeInputIndex").outputs[0]
    t_on0 = gin.outputs["T_On0"]
    t_cl0 = gin.outputs["T_Cleave0"]
    t_cl1 = gin.outputs["T_Cleave1"]
    t_off0 = gin.outputs["T_Off0"]

    s_site = _attr(ng, "s_site", "FLOAT")
    psi_site = _attr(ng, "psi_site", "FLOAT")
    ang0 = _attr(ng, "ang0", "FLOAT")
    ds_pre = _attr(ng, "ds_pre", "FLOAT")
    dpsi_pre = _attr(ng, "dpsi_pre", "FLOAT")

    u_pre = _map(ng, _math(ng, "SUBTRACT", t_cl0, bio_frame), 0.0, _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", t_cl0, t_on0), 1.0), 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    r_cleave = _map(ng, bio_frame, t_cl0, t_cl1, 7.0, 17.5, interp="SMOOTHSTEP", clamp=True)
    r_step = _map(ng, bio_frame, t_cl1, _math(ng, "ADD", t_cl1, 25.0), 0.0, 3.5, interp="SMOOTHSTEP", clamp=True)
    r_orb = _math(ng, "ADD", r_cleave, r_step)

    dt_cl = _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", bio_frame, t_cl0), 0.0)
    ang_orb = _math(ng, "ADD", ang0, _math(ng, "MULTIPLY", _math(ng, "MINIMUM", dt_cl, 40.0), 0.14))
    ds_orb = _math(ng, "MULTIPLY", r_orb, _math(ng, "COSINE", ang_orb))
    dpsi_orb = _math(ng, "DIVIDE", _math(ng, "MULTIPLY", r_orb, _math(ng, "SINE", ang_orb)), R_OM_MID - IM_DEPTH)

    s_det = _math(ng, "ADD", _math(ng, "ADD", s_site, ds_orb), _math(ng, "MULTIPLY", u_pre, ds_pre))
    psi_det = _math(ng, "ADD", _math(ng, "ADD", psi_site, dpsi_orb), _math(ng, "MULTIPLY", u_pre, dpsi_pre))
    spin_det = _math(ng, "ADD", ang_orb, _math(ng, "MULTIPLY", bio_frame, 0.08))

    si = ng.nodes.new("GeometryNodeSimulationInput")
    so = ng.nodes.new("GeometryNodeSimulationOutput")
    si.pair_with_output(so)
    so.state_items.new("FLOAT", "S_Cur")
    so.state_items.new("FLOAT", "Psi_Cur")
    so.state_items.new("FLOAT", "Spin_Cur")
    ng.links.new(gin.outputs["Geometry"], si.inputs["Geometry"])
    ng.links.new(s_det, si.inputs["S_Cur"])
    ng.links.new(psi_det, si.inputs["Psi_Cur"])
    ng.links.new(spin_det, si.inputs["Spin_Cur"])

    is_dis = _math(ng, "GREATER_THAN", bio_frame, t_off0)
    dt_sc = _dt_scale_node(ng, si.outputs["Delta Time"])
    dt_bio = _math(ng, "MULTIPLY", dt_sc, _math(ng, "SQRT", speed_mult))
    drift_dt = _math(ng, "MULTIPLY", speed_mult, dt_sc)
    xi_vec, _, g_rot, _, _ = _gaussian_kicks(ng, idx, frame, seed_offset=901.0)
    gx, gy, _ = _sep_xyz(ng, xi_vec)
    dt_rel = _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", bio_frame, t_off0), 0.0)
    unbind_w = _math(ng, "MULTIPLY", _math(ng, "EXPONENT", _math(ng, "DIVIDE", dt_rel, -12.0)), drift_dt)

    s_step = _math(ng, "ADD", _math(ng, "MULTIPLY", ds_pre, _math(ng, "MULTIPLY", unbind_w, 0.055)), _math(ng, "MULTIPLY", gx, _math(ng, "MULTIPLY", sigma_s, dt_bio)))
    psi_step = _math(ng, "ADD", _math(ng, "MULTIPLY", dpsi_pre, _math(ng, "MULTIPLY", unbind_w, 0.055)), _math(ng, "MULTIPLY", gy, _math(ng, "MULTIPLY", sigma_psi, dt_bio)))
    s_raw = _math(ng, "ADD", si.outputs["S_Cur"], s_step)
    s_lim = 0.95 * L_HALF
    s_sim = _math(ng, "MAXIMUM", _math(ng, "MINIMUM", s_raw, _math(ng, "SUBTRACT", 2.0 * s_lim, s_raw)), _math(ng, "SUBTRACT", -2.0 * s_lim, s_raw))
    psi_sim = _math(ng, "ADD", si.outputs["Psi_Cur"], psi_step)
    spin_sim = _math(ng, "ADD", si.outputs["Spin_Cur"], _math(ng, "MULTIPLY", g_rot, _math(ng, "MULTIPLY", 0.05, dt_bio)))

    s_out = _mix_float(ng, is_dis, s_det, s_sim)
    psi_out = _mix_float(ng, is_dis, psi_det, psi_sim)
    spin_out = _mix_float(ng, is_dis, spin_det, spin_sim)

    ng.links.new(si.outputs["Geometry"], so.inputs["Geometry"])
    ng.links.new(s_out, so.inputs["S_Cur"])
    ng.links.new(psi_out, so.inputs["Psi_Cur"])
    ng.links.new(spin_out, so.inputs["Spin_Cur"])

    pos_surf, rot_surf = _membrane_pos_rot_gn(ng, so.outputs["S_Cur"], so.outputs["Psi_Cur"], so.outputs["Spin_Cur"], depth_inward=0.0)
    sp = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(so.outputs["Geometry"], sp.inputs["Geometry"])
    ng.links.new(pos_surf, sp.inputs["Position"])

    before_tx = _math(ng, "LESS_THAN", bio_frame, _math(ng, "SUBTRACT", t_on0, 2.0))
    after_retire = _math(ng, "GREATER_THAN", bio_frame, _math(ng, "ADD", t_off0, 180.0))
    pts_sliced = _slice_geom_rim(ng, sp.outputs["Geometry"], gin.outputs["Keep_Assembled_Rim"], bio_frame, t_off0, extra_del_sel=_bmath(ng, "OR", before_tx, after_retire))
    is_pool = _math(ng, "GREATER_THAN", bio_frame, _math(ng, "ADD", t_off0, 12.0))
    inst = _instance_active_or_pool(ng, pts_sliced, rot_surf, mol_active, mol_pool, is_pool)
    ng.links.new(inst, gout.inputs["Geometry"])
    return ng


def build_gn_bp_event(mol_active, mol_pool, sigma_1d_nm=3.21, sigma_rot_rad=0.103):
    """6 equal Baseplate wedges (6GIY): dock FLUSH on TssJLM (y_local=[35.0,53.2]), then split cleanly via Sim Zone."""
    name = "GN_T6SS_Baseplate_Event"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    _add_mc_bp_sockets(ng)
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    bio_frame, speed_mult, frame = _bio_clock(ng)
    idx = ng.nodes.new("GeometryNodeInputIndex").outputs[0]
    t_on0 = gin.outputs["T_On0"]
    dur_on = gin.outputs["Dur_On"]
    t_off0 = gin.outputs["T_Off0"]

    pos_dock = _attr(ng, "pos_dock_w", "FLOAT_VECTOR")
    q_dock = _attr(ng, "quat_dock_w", "QUATERNION")
    pre_dir = _attr(ng, "pre_dir_w", "FLOAT_VECTOR")
    sep_dir = _attr(ng, "sep_dir_w", "FLOAT_VECTOR")
    spin_dir = _attr(ng, "spin_dir_w", "FLOAT_VECTOR")

    u_pre = _map(ng, _math(ng, "SUBTRACT", _math(ng, "ADD", t_on0, dur_on), bio_frame), 0.0, dur_on, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    jit_pre, rot_jit = _brownian_jitter_3d(ng, pos_dock, _math(ng, "ADD", idx, 90.0), bio_frame, amp=9.0, rot_amp=0.55)
    # Pos_dock ALREADY sits inside IM at y_local ~ 44.1 nm! Confine pre-approach only gently inside IM margin=34
    pos_pre_raw = _vmath(ng, "ADD", pos_dock, _vmath(ng, "SCALE", _vmath(ng, "ADD", _vmath(ng, "SCALE", pre_dir, scale=22.0), jit_pre), scale=u_pre))
    pos_det = _mix_vec(ng, u_pre, pos_dock, _confine_inside_tapered_vibrio_3d(ng, pos_pre_raw, margin=34.0))
    rot_det = _rot_combine(ng, q_dock, _mix_rot(ng, u_pre, _aa_rot(ng, (0.0, 1.0, 0.0), 0.0), _rot_combine(ng, rot_jit, _aa_rot(ng, spin_dir, 1.1))), space="GLOBAL")

    si = ng.nodes.new("GeometryNodeSimulationInput")
    so = ng.nodes.new("GeometryNodeSimulationOutput")
    si.pair_with_output(so)
    so.state_items.new("ROTATION", "Rot")
    ng.links.new(gin.outputs["Geometry"], si.inputs["Geometry"])
    ng.links.new(rot_det, si.inputs["Rot"])

    is_dis = _math(ng, "GREATER_THAN", bio_frame, t_off0)
    pos_sim = ng.nodes.new("GeometryNodeInputPosition").outputs[0]
    dt_sc = _dt_scale_node(ng, si.outputs["Delta Time"])
    dt_bio = _math(ng, "MULTIPLY", dt_sc, _math(ng, "SQRT", speed_mult))
    drift_dt = _math(ng, "MULTIPLY", speed_mult, dt_sc)
    xi_vec, rot_ax, g_rot, _, _ = _gaussian_kicks(ng, idx, frame, seed_offset=301.0)

    dt_rel = _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", bio_frame, t_off0), 0.0)
    unbind = _math(ng, "MULTIPLY", 1.15, _math(ng, "MULTIPLY", _math(ng, "EXPONENT", _math(ng, "DIVIDE", dt_rel, -22.0)), drift_dt))
    step_sim = _vmath(ng, "ADD", _vmath(ng, "SCALE", sep_dir, scale=unbind), _vmath(ng, "SCALE", xi_vec, scale=_math(ng, "MULTIPLY", sigma_1d_nm, dt_bio)))
    pos_sim_next = _confine_inside_tapered_vibrio_3d(ng, _vmath(ng, "ADD", pos_sim, step_sim), margin=38.0)
    rot_sim_next = _rot_combine(ng, si.outputs["Rot"], _aa_rot(ng, rot_ax, _math(ng, "MULTIPLY", g_rot, _math(ng, "MULTIPLY", sigma_rot_rad, dt_bio))), space="GLOBAL")

    pos_out = _mix_vec(ng, is_dis, pos_det, pos_sim_next)
    rot_out = _mix_rot(ng, is_dis, rot_det, rot_sim_next)

    sp = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(si.outputs["Geometry"], sp.inputs["Geometry"])
    ng.links.new(pos_out, sp.inputs["Position"])
    ng.links.new(sp.outputs["Geometry"], so.inputs["Geometry"])
    ng.links.new(rot_out, so.inputs["Rot"])

    before_bp = _math(ng, "LESS_THAN", bio_frame, _math(ng, "SUBTRACT", t_on0, 2.0))
    after_retire = _math(ng, "GREATER_THAN", bio_frame, _math(ng, "ADD", t_off0, 180.0))
    pts_sliced = _slice_geom_rim(ng, so.outputs["Geometry"], gin.outputs["Keep_Assembled_Rim"], bio_frame, t_off0, extra_del_sel=_bmath(ng, "OR", before_bp, after_retire))
    is_pool = _math(ng, "GREATER_THAN", bio_frame, _math(ng, "ADD", t_off0, 18.0))
    inst = _instance_active_or_pool(ng, pts_sliced, so.outputs["Rot"], mol_active, mol_pool, is_pool)
    ng.links.new(inst, gout.inputs["Geometry"])
    return ng


def _add_sheath_sockets(ng):
    for k, dv in (("N_Rings", 184.0), ("T_Asm0", 715.0), ("Dur_Asm", 690.0), ("T_Fire0", 1900.0), ("Keep_Assembled_Rim", 0.0), ("Speed_Scale", 1.0), ("Dur_Con", 15.0)):
        s = ng.interface.new_socket(name=k, in_out="INPUT", socket_type="NodeSocketFloat")
        s.default_value = dv


def build_gn_sheath_event(
    mol_b_ext_act,
    mol_d_ext_act,
    mol_b_con_act,
    mol_d_con_act,
    mol_b_pool,
    mol_d_pool,
    rise_ext=3.78,
    rise_con=2.18,
    r_ext_nm=7.318,
    r_con_nm=9.155,
    y_base=53.0,
    sigma_1d_nm=5.47,
    sigma_rot_rad=0.322,
):
    """Right-handed 6-start sheath (5MXN -> 3J9G+Dom3), 15f contraction (0.5 s), TssA cap & 1x ClpV-gated disassembly."""
    name = "GN_T6SS_Sheath_Event"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    _add_sheath_sockets(ng)
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    bio_frame, speed_mult, frame = _bio_clock(ng)
    idx = ng.nodes.new("GeometryNodeInputIndex").outputs[0]
    n_rings = gin.outputs["N_Rings"]
    t_asm0 = gin.outputs["T_Asm0"]
    dur_asm = gin.outputs["Dur_Asm"]
    t_fire0 = gin.outputs["T_Fire0"]
    dur_con = gin.outputs["Dur_Con"]
    inv_sp = _math(ng, "DIVIDE", 1.0, _math(ng, "MAXIMUM", gin.outputs["Speed_Scale"], 0.1))

    r_idx = _attr(ng, "r_idx", "FLOAT")
    r_sub = _attr(ng, "r_sub", "FLOAT")
    s_idx = _attr(ng, "s_idx", "FLOAT")
    dis_jit = _attr(ng, "dis_jit", "FLOAT")
    is_dark = _attr(ng, "is_dark_strand", "FLOAT")
    rel_dir = _attr(ng, "rel_dir_w", "FLOAT_VECTOR")
    pre_dir = _attr(ng, "pre_dir_w", "FLOAT_VECTOR")
    p_om = _attr(ng, "p_om", "FLOAT_VECTOR")
    lx_w = _attr(ng, "lx_w", "FLOAT_VECTOR")
    ly_w = _attr(ng, "ly_w", "FLOAT_VECTOR")
    lz_w = _attr(ng, "lz_w", "FLOAT_VECTOR")
    q_ext0 = _attr(ng, "q_ext0", "QUATERNION")
    q_con0 = _attr(ng, "q_con0", "QUATERNION")

    t_w = _map(ng, _math(ng, "SUBTRACT", bio_frame, t_fire0), 0.0, _math(ng, "MULTIPLY", dur_con, inv_sp), 0.0, 1.0, interp="LINEAR", clamp=True)
    r_wave = _math(ng, "ADD", _math(ng, "MULTIPLY", t_w, _math(ng, "ADD", n_rings, 14.0)), -7.0)
    c_r, I_r = _contraction_wave_for_r(ng, r_idx, r_wave, hw=7.0)

    d_rise = rise_ext - rise_con
    y_short = _math(ng, "SUBTRACT", _math(ng, "ADD", y_base, _math(ng, "MULTIPLY", r_idx, rise_ext)), _math(ng, "MULTIPLY", I_r, d_rise))
    half_h = _math(ng, "MULTIPLY", 0.5, _math(ng, "ADD", rise_ext, _math(ng, "MULTIPLY", c_r, -d_rise)))
    y_wave = _math(ng, "ADD", y_short, half_h)

    phi_ext = _math(ng, "ADD", _math(ng, "MULTIPLY", s_idx, math.radians(60.0)), _math(ng, "MULTIPLY", r_idx, math.radians(23.5)))
    phi = _math(ng, "ADD", phi_ext, _math(ng, "MULTIPLY", I_r, math.radians(5.9)))
    rad = _math(ng, "ADD", r_ext_nm, _math(ng, "MULTIPLY", c_r, r_con_nm - r_ext_nm))

    ax_pt = _vmath(ng, "ADD", p_om, _vmath(ng, "SCALE", ly_w, scale=y_wave))
    rad_pt = _vmath(ng, "SUBTRACT", _vmath(ng, "SCALE", lx_w, scale=_math(ng, "MULTIPLY", rad, _math(ng, "COSINE", phi))), _vmath(ng, "SCALE", lz_w, scale=_math(ng, "MULTIPLY", rad, _math(ng, "SINE", phi))))
    pos_wave = _vmath(ng, "ADD", ax_pt, rad_pt)
    rot_wave = _rot_combine(ng, _mix_rot(ng, c_r, q_ext0, q_con0), _aa_rot(ng, ly_w, phi), space="GLOBAL")

    # Local docking right beneath TssA
    u_poly = _map(ng, _math(ng, "SUBTRACT", bio_frame, t_asm0), 0.0, dur_asm, 0.0, 1.0, interp="LINEAR", clamp=True)
    r_tip = _math(ng, "MULTIPLY", _math(ng, "ADD", n_rings, 2.45), u_poly)
    u_pre = _map(ng, _math(ng, "SUBTRACT", r_sub, _math(ng, "SUBTRACT", r_tip, 2.45)), 0.0, 2.45, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    jit_pre, rot_jit = _brownian_jitter_3d(ng, pos_wave, idx, bio_frame, amp=5.5, rot_amp=0.45)
    off_pre = _vmath(ng, "SCALE", _vmath(ng, "ADD", _vmath(ng, "SCALE", pre_dir, scale=13.0), jit_pre), scale=u_pre)
    pos_det = _vmath(ng, "ADD", pos_wave, off_pre)
    rot_det = _rot_combine(ng, rot_wave, _mix_rot(ng, u_pre, _aa_rot(ng, (0.0, 1.0, 0.0), 0.0), _rot_combine(ng, rot_jit, _aa_rot(ng, pre_dir, 0.8))), space="GLOBAL")

    # ClpV-gated real-time 1x disassembly: release strictly AFTER ClpV finishes docking [T_Fire0+58 .. +628] (19 s at Speed_Scale=1)
    t_rel = _math(ng, "ADD", _math(ng, "ADD", t_fire0, _math(ng, "MULTIPLY", 58.0, inv_sp)), _math(ng, "MULTIPLY", dis_jit, _math(ng, "MULTIPLY", 570.0, inv_sp)))

    si = ng.nodes.new("GeometryNodeSimulationInput")
    so = ng.nodes.new("GeometryNodeSimulationOutput")
    si.pair_with_output(so)
    so.state_items.new("ROTATION", "Rot")
    ng.links.new(gin.outputs["Geometry"], si.inputs["Geometry"])
    ng.links.new(rot_det, si.inputs["Rot"])

    is_dis = _math(ng, "GREATER_THAN", bio_frame, t_rel)
    pos_sim = ng.nodes.new("GeometryNodeInputPosition").outputs[0]
    dt_sc = _dt_scale_node(ng, si.outputs["Delta Time"])
    dt_bio = _math(ng, "MULTIPLY", dt_sc, _math(ng, "SQRT", speed_mult))
    drift_dt = _math(ng, "MULTIPLY", speed_mult, dt_sc)
    xi_vec, rot_ax, g_rot, _, _ = _gaussian_kicks(ng, idx, frame, seed_offset=401.0)
    dt_rel = _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", bio_frame, t_rel), 0.0)
    unbind = _math(ng, "MULTIPLY", 1.05, _math(ng, "MULTIPLY", _math(ng, "EXPONENT", _math(ng, "DIVIDE", dt_rel, -18.0)), drift_dt))
    step_sim = _vmath(ng, "ADD", _vmath(ng, "SCALE", rel_dir, scale=unbind), _vmath(ng, "SCALE", xi_vec, scale=_math(ng, "MULTIPLY", sigma_1d_nm, dt_bio)))
    pos_sim_next = _confine_inside_tapered_vibrio_3d(ng, _vmath(ng, "ADD", pos_sim, step_sim), margin=38.0)
    rot_sim_next = _rot_combine(ng, si.outputs["Rot"], _aa_rot(ng, rot_ax, _math(ng, "MULTIPLY", g_rot, _math(ng, "MULTIPLY", sigma_rot_rad, dt_bio))), space="GLOBAL")

    pos_out = _mix_vec(ng, is_dis, pos_det, pos_sim_next)
    rot_out = _mix_rot(ng, is_dis, rot_det, rot_sim_next)

    sp = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(si.outputs["Geometry"], sp.inputs["Geometry"])
    ng.links.new(pos_out, sp.inputs["Position"])
    ng.links.new(sp.outputs["Geometry"], so.inputs["Geometry"])
    ng.links.new(rot_out, so.inputs["Rot"])

    not_yet = _math(ng, "GREATER_THAN", r_sub, r_tip)
    before_start = _math(ng, "LESS_THAN", bio_frame, _math(ng, "SUBTRACT", t_asm0, 2.0))
    after_retire = _math(ng, "GREATER_THAN", bio_frame, _math(ng, "ADD", t_rel, _math(ng, "MULTIPLY", 120.0, inv_sp)))
    pts_sliced = _slice_geom_rim(ng, so.outputs["Geometry"], gin.outputs["Keep_Assembled_Rim"], bio_frame, t_rel, extra_del_sel=_bmath(ng, "OR", _bmath(ng, "OR", not_yet, before_start), after_retire))

    is_pool = _math(ng, "GREATER_THAN", bio_frame, _math(ng, "ADD", t_rel, _math(ng, "MULTIPLY", 18.0, inv_sp)))
    sel_act = _bmath(ng, "NOT", is_pool)
    is_con = _math(ng, "GREATER_THAN", c_r, 0.5)
    sel_ext = _bmath(ng, "NOT", is_con)
    sel_dark = _math(ng, "GREATER_THAN", is_dark, 0.5)
    sel_bright = _bmath(ng, "NOT", sel_dark)

    jg = ng.nodes.new("GeometryNodeJoinGeometry")
    for sel_cond, m_obj in (
        (_bmath(ng, "AND", sel_bright, _bmath(ng, "AND", sel_act, sel_ext)), mol_b_ext_act),
        (_bmath(ng, "AND", sel_dark, _bmath(ng, "AND", sel_act, sel_ext)), mol_d_ext_act),
        (_bmath(ng, "AND", sel_bright, _bmath(ng, "AND", sel_act, is_con)), mol_b_con_act),
        (_bmath(ng, "AND", sel_dark, _bmath(ng, "AND", sel_act, is_con)), mol_d_con_act),
        (_bmath(ng, "AND", sel_bright, is_pool), mol_b_pool),
        (_bmath(ng, "AND", sel_dark, is_pool), mol_d_pool),
    ):
        ng.links.new(_instance_simple(ng, pts_sliced, so.outputs["Rot"], m_obj, selection=sel_cond), jg.inputs["Geometry"])
    ng.links.new(jg.outputs["Geometry"], gout.inputs["Geometry"])
    return ng


def build_gn_tssa_event(mol_active, mol_pool, rise_ext=3.78, y_base=53.0, sigma_1d_nm=3.44, sigma_rot_rad=0.121):
    """Orange TssA cap touching growing sheath tip (0-4 nm), stays distal during contraction, then Brownian release."""
    name = "GN_T6SS_TssA_Event"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    _add_sheath_sockets(ng)
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    bio_frame, speed_mult, frame = _bio_clock(ng)
    idx = ng.nodes.new("GeometryNodeInputIndex").outputs[0]
    n_rings = gin.outputs["N_Rings"]
    t_asm0 = gin.outputs["T_Asm0"]
    dur_asm = gin.outputs["Dur_Asm"]
    t_fire0 = gin.outputs["T_Fire0"]
    inv_sp = _math(ng, "DIVIDE", 1.0, _math(ng, "MAXIMUM", gin.outputs["Speed_Scale"], 0.1))

    p_om = _attr(ng, "p_om", "FLOAT_VECTOR")
    ly_w = _attr(ng, "ly_w", "FLOAT_VECTOR")
    q_root = _attr(ng, "quat_root_w", "QUATERNION")
    pre_dir = _attr(ng, "pre_dir_w", "FLOAT_VECTOR")
    rel_dir = _attr(ng, "rel_dir_w", "FLOAT_VECTOR")

    u_poly = _map(ng, _math(ng, "SUBTRACT", bio_frame, t_asm0), 0.0, dur_asm, 0.0, 1.0, interp="LINEAR", clamp=True)
    r_tip = _math(ng, "MINIMUM", _math(ng, "MULTIPLY", _math(ng, "ADD", n_rings, 2.45), u_poly), n_rings)
    # TssA sits directly clasping the active distal ring (y_base + (r_tip - 0.5)*rise_ext)
    y_cap = _math(ng, "ADD", y_base + 1.8, _math(ng, "MULTIPLY", _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", r_tip, 0.5), 0.0), rise_ext))
    pos_cap = _vmath(ng, "ADD", p_om, _vmath(ng, "SCALE", ly_w, scale=y_cap))
    rot_cap = _rot_combine(ng, q_root, _aa_rot(ng, ly_w, _math(ng, "MULTIPLY", bio_frame, math.radians(2.8))), space="GLOBAL")

    win_pre = _math(ng, "MULTIPLY", 18.0, inv_sp)
    u_pre = _map(ng, _math(ng, "SUBTRACT", t_asm0, bio_frame), 0.0, win_pre, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    jit_pre, rot_jit = _brownian_jitter_3d(ng, pos_cap, _math(ng, "ADD", idx, 333.0), bio_frame, amp=8.0, rot_amp=0.35)
    pos_pre_raw = _vmath(ng, "ADD", pos_cap, _vmath(ng, "ADD", _vmath(ng, "SCALE", pre_dir, scale=22.0), jit_pre))
    pos_det = _mix_vec(ng, u_pre, pos_cap, _confine_inside_tapered_vibrio_3d(ng, pos_pre_raw, margin=33.0))
    rot_det = _rot_combine(ng, rot_cap, _mix_rot(ng, u_pre, _aa_rot(ng, (0.0, 1.0, 0.0), 0.0), rot_jit), space="GLOBAL")

    t_rel = _math(ng, "ADD", t_fire0, _math(ng, "MULTIPLY", 12.0, inv_sp))
    si = ng.nodes.new("GeometryNodeSimulationInput")
    so = ng.nodes.new("GeometryNodeSimulationOutput")
    si.pair_with_output(so)
    so.state_items.new("ROTATION", "Rot")
    ng.links.new(gin.outputs["Geometry"], si.inputs["Geometry"])
    ng.links.new(rot_det, si.inputs["Rot"])

    is_dis = _math(ng, "GREATER_THAN", bio_frame, t_rel)
    pos_sim = ng.nodes.new("GeometryNodeInputPosition").outputs[0]
    dt_sc = _dt_scale_node(ng, si.outputs["Delta Time"])
    dt_bio = _math(ng, "MULTIPLY", dt_sc, _math(ng, "SQRT", speed_mult))
    drift_dt = _math(ng, "MULTIPLY", speed_mult, dt_sc)
    xi_vec, rot_ax, g_rot, _, _ = _gaussian_kicks(ng, idx, frame, seed_offset=501.0)
    dt_rel = _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", bio_frame, t_rel), 0.0)
    unbind = _math(ng, "MULTIPLY", 0.90, _math(ng, "MULTIPLY", _math(ng, "EXPONENT", _math(ng, "DIVIDE", dt_rel, -18.0)), drift_dt))
    step_sim = _vmath(ng, "ADD", _vmath(ng, "SCALE", rel_dir, scale=unbind), _vmath(ng, "SCALE", xi_vec, scale=_math(ng, "MULTIPLY", sigma_1d_nm, dt_bio)))
    pos_sim_next = _confine_inside_tapered_vibrio_3d(ng, _vmath(ng, "ADD", pos_sim, step_sim), margin=38.0)
    rot_sim_next = _rot_combine(ng, si.outputs["Rot"], _aa_rot(ng, rot_ax, _math(ng, "MULTIPLY", g_rot, _math(ng, "MULTIPLY", sigma_rot_rad, dt_bio))), space="GLOBAL")

    pos_out = _mix_vec(ng, is_dis, pos_det, pos_sim_next)
    rot_out = _mix_rot(ng, is_dis, rot_det, rot_sim_next)

    sp = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(si.outputs["Geometry"], sp.inputs["Geometry"])
    ng.links.new(pos_out, sp.inputs["Position"])
    ng.links.new(sp.outputs["Geometry"], so.inputs["Geometry"])
    ng.links.new(rot_out, so.inputs["Rot"])

    before_on = _math(ng, "LESS_THAN", bio_frame, _math(ng, "SUBTRACT", t_asm0, win_pre))
    after_retire = _math(ng, "GREATER_THAN", bio_frame, _math(ng, "ADD", t_rel, _math(ng, "MULTIPLY", 120.0, inv_sp)))
    pts_sliced = _slice_geom_rim(ng, so.outputs["Geometry"], gin.outputs["Keep_Assembled_Rim"], bio_frame, _math(ng, "ADD", t_rel, _math(ng, "MULTIPLY", 6.0, inv_sp)), extra_del_sel=_bmath(ng, "OR", before_on, after_retire))
    is_pool = _math(ng, "GREATER_THAN", bio_frame, _math(ng, "ADD", t_rel, win_pre))
    inst = _instance_active_or_pool(ng, pts_sliced, so.outputs["Rot"], mol_active, mol_pool, is_pool)
    ng.links.new(inst, gout.inputs["Geometry"])
    return ng


def build_gn_clpv_event(mol_active, mol_pool, sigma_1d_nm=3.05, sigma_rot_rad=0.088):
    """Red ClpV hexamers dock onto contracted sheath [T_Fire0+16..+52] BEFORE TssBC release, then Sim Zone unbind."""
    name = "GN_T6SS_ClpV_Event"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    _add_sheath_sockets(ng)
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    bio_frame, speed_mult, frame = _bio_clock(ng)
    idx = ng.nodes.new("GeometryNodeInputIndex").outputs[0]
    t_fire0 = gin.outputs["T_Fire0"]
    inv_sp = _math(ng, "DIVIDE", 1.0, _math(ng, "MAXIMUM", gin.outputs["Speed_Scale"], 0.1))

    dock_w = _attr(ng, "dock_w", "FLOAT_VECTOR")
    q_dock = _attr(ng, "qd_w", "QUATERNION")
    jit = _attr(ng, "jit", "FLOAT")
    rel_dir = _attr(ng, "rel_dir_w", "FLOAT_VECTOR")

    win_pre = _math(ng, "MULTIPLY", 18.0, inv_sp)
    t_in0 = _math(ng, "ADD", t_fire0, _math(ng, "MULTIPLY", _math(ng, "ADD", 16.0, _math(ng, "MULTIPLY", jit, 18.0)), inv_sp))
    u_pre = _map(ng, _math(ng, "SUBTRACT", _math(ng, "ADD", t_in0, win_pre), bio_frame), 0.0, win_pre, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    jit_pre, rot_jit = _brownian_jitter_3d(ng, dock_w, idx, bio_frame, amp=6.5, rot_amp=0.35)
    pos_pre = _confine_inside_tapered_vibrio_3d(ng, _vmath(ng, "ADD", dock_w, _vmath(ng, "SCALE", _vmath(ng, "ADD", _vmath(ng, "SCALE", rel_dir, scale=22.0), jit_pre), scale=u_pre)), margin=36.0)
    w_cat, r_cat = _brownian_jitter_3d(ng, dock_w, idx, _math(ng, "MULTIPLY", bio_frame, 2.0), amp=1.3, rot_amp=0.14)
    pos_det = _vmath(ng, "ADD", pos_pre, _vmath(ng, "SCALE", w_cat, scale=_math(ng, "SUBTRACT", 1.0, u_pre)))
    rot_det = _rot_combine(ng, q_dock, _mix_rot(ng, u_pre, r_cat, rot_jit), space="GLOBAL")

    t_out0 = _math(ng, "ADD", t_fire0, _math(ng, "MULTIPLY", _math(ng, "ADD", 180.0, _math(ng, "MULTIPLY", jit, 455.0)), inv_sp))
    si = ng.nodes.new("GeometryNodeSimulationInput")
    so = ng.nodes.new("GeometryNodeSimulationOutput")
    si.pair_with_output(so)
    so.state_items.new("ROTATION", "Rot")
    ng.links.new(gin.outputs["Geometry"], si.inputs["Geometry"])
    ng.links.new(rot_det, si.inputs["Rot"])

    is_dis = _math(ng, "GREATER_THAN", bio_frame, t_out0)
    pos_sim = ng.nodes.new("GeometryNodeInputPosition").outputs[0]
    dt_sc = _dt_scale_node(ng, si.outputs["Delta Time"])
    dt_bio = _math(ng, "MULTIPLY", dt_sc, _math(ng, "SQRT", speed_mult))
    drift_dt = _math(ng, "MULTIPLY", speed_mult, dt_sc)
    xi_vec, rot_ax, g_rot, _, _ = _gaussian_kicks(ng, idx, frame, seed_offset=601.0)
    dt_rel = _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", bio_frame, t_out0), 0.0)
    unbind = _math(ng, "MULTIPLY", 0.95, _math(ng, "MULTIPLY", _math(ng, "EXPONENT", _math(ng, "DIVIDE", dt_rel, -18.0)), drift_dt))
    step_sim = _vmath(ng, "ADD", _vmath(ng, "SCALE", rel_dir, scale=unbind), _vmath(ng, "SCALE", xi_vec, scale=_math(ng, "MULTIPLY", sigma_1d_nm, dt_bio)))
    pos_sim_next = _confine_inside_tapered_vibrio_3d(ng, _vmath(ng, "ADD", pos_sim, step_sim), margin=38.0)
    rot_sim_next = _rot_combine(ng, si.outputs["Rot"], _aa_rot(ng, rot_ax, _math(ng, "MULTIPLY", g_rot, _math(ng, "MULTIPLY", sigma_rot_rad, dt_bio))), space="GLOBAL")

    pos_out = _mix_vec(ng, is_dis, pos_det, pos_sim_next)
    rot_out = _mix_rot(ng, is_dis, rot_det, rot_sim_next)

    sp = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(si.outputs["Geometry"], sp.inputs["Geometry"])
    ng.links.new(pos_out, sp.inputs["Position"])
    ng.links.new(sp.outputs["Geometry"], so.inputs["Geometry"])
    ng.links.new(rot_out, so.inputs["Rot"])

    before_recruit = _math(ng, "LESS_THAN", bio_frame, t_in0)
    after_retire = _math(ng, "GREATER_THAN", bio_frame, _math(ng, "ADD", t_out0, _math(ng, "MULTIPLY", 90.0, inv_sp)))
    pts_sliced = _slice_geom_rim(ng, so.outputs["Geometry"], gin.outputs["Keep_Assembled_Rim"], bio_frame, t_out0, extra_del_sel=_bmath(ng, "OR", before_recruit, after_retire))
    is_pool = _math(ng, "GREATER_THAN", bio_frame, _math(ng, "ADD", t_out0, win_pre))
    inst = _instance_active_or_pool(ng, pts_sliced, so.outputs["Rot"], mol_active, mol_pool, is_pool)
    ng.links.new(inst, gout.inputs["Geometry"])
    return ng


def build_gn_hcp_event(
    mol_active,
    mol_pool,
    rise_ext=3.78,
    rise_con=2.18,
    sigma_in_nm=4.80,
    sigma_ext_nm=20.60,
    sigma_rot_rad=0.254,
    sigma_ext_rot_rad=0.435,
):
    """Hcp inner tube drills out over 15f (0.5 s), diffuses/tumbles as 4 rigid fragments, then disassembles into free rings."""
    name = "GN_T6SS_Hcp_Event"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    _add_sheath_sockets(ng)
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    bio_frame, speed_mult, frame = _bio_clock(ng)
    idx = ng.nodes.new("GeometryNodeInputIndex").outputs[0]
    n_rings = gin.outputs["N_Rings"]
    t_asm0 = gin.outputs["T_Asm0"]
    dur_asm = gin.outputs["Dur_Asm"]
    t_fire0 = gin.outputs["T_Fire0"]
    dur_con = gin.outputs["Dur_Con"]
    inv_sp = _math(ng, "DIVIDE", 1.0, _math(ng, "MAXIMUM", gin.outputs["Speed_Scale"], 0.1))

    r_idx = _attr(ng, "r_idx", "FLOAT")
    dis_jit = _attr(ng, "dis_jit", "FLOAT")
    is_ext = _attr(ng, "is_extracellular", "FLOAT")
    ax_w = _attr(ng, "ax_w", "FLOAT_VECTOR")
    pos_ext_w = _attr(ng, "pos_ext_w", "FLOAT_VECTOR")
    quat_ext_w = _attr(ng, "quat_ext_w", "QUATERNION")
    pre_dir = _attr(ng, "pre_dir_w", "FLOAT_VECTOR")
    rel_dir = _attr(ng, "rel_dir_w", "FLOAT_VECTOR")
    frag_id = _attr(ng, "frag_id", "FLOAT")
    frag_ctr_w = _attr(ng, "frag_ctr_w", "FLOAT_VECTOR")
    frag_off_w = _attr(ng, "frag_off_w", "FLOAT_VECTOR")
    frag_sig_t = _attr(ng, "frag_sig_t", "FLOAT")
    frag_sig_r = _attr(ng, "frag_sig_r", "FLOAT")
    frag_sep_dir = _attr(ng, "frag_sep_dir", "FLOAT_VECTOR")

    t_w = _map(ng, _math(ng, "SUBTRACT", bio_frame, t_fire0), 0.0, _math(ng, "MULTIPLY", dur_con, inv_sp), 0.0, 1.0, interp="LINEAR", clamp=True)
    r_wave = _math(ng, "ADD", _math(ng, "MULTIPLY", t_w, _math(ng, "ADD", n_rings, 14.0)), -7.0)
    _, I_tot = _contraction_wave_for_r(ng, n_rings, r_wave, hw=7.0)

    dy_fire = _math(ng, "MULTIPLY", I_tot, -(rise_ext - rise_con))
    pos_fired_w = _vmath(ng, "ADD", pos_ext_w, _vmath(ng, "SCALE", ax_w, scale=dy_fire))
    rot_drill = _rot_combine(ng, quat_ext_w, _aa_rot(ng, ax_w, _math(ng, "MULTIPLY", I_tot, +math.radians(5.9))), space="GLOBAL")

    u_poly = _map(ng, _math(ng, "SUBTRACT", bio_frame, t_asm0), 0.0, dur_asm, 0.0, 1.0, interp="LINEAR", clamp=True)
    r_tip = _math(ng, "MULTIPLY", _math(ng, "ADD", n_rings, 2.45), u_poly)
    u_pre = _map(ng, _math(ng, "SUBTRACT", r_idx, _math(ng, "SUBTRACT", r_tip, 2.45)), 0.0, 2.45, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    jit_pre, rot_jit = _brownian_jitter_3d(ng, pos_fired_w, _math(ng, "ADD", idx, 55.0), bio_frame, amp=5.0, rot_amp=0.40)
    off_pre = _vmath(ng, "SCALE", _vmath(ng, "ADD", _vmath(ng, "SCALE", pre_dir, scale=13.0), jit_pre), scale=u_pre)
    pos_det = _vmath(ng, "ADD", pos_fired_w, off_pre)
    rot_det = _rot_combine(ng, rot_drill, _mix_rot(ng, u_pre, _aa_rot(ng, (0.0, 1.0, 0.0), 0.0), rot_jit), space="GLOBAL")

    t_fire_end = _math(ng, "ADD", t_fire0, _math(ng, "MULTIPLY", dur_con, inv_sp))
    in_frag = _bmath(ng, "AND", _math(ng, "GREATER_THAN", is_ext, 0.5), _math(ng, "GREATER_THAN", bio_frame, t_fire_end))

    frac_from_tip = _math(ng, "DIVIDE", r_idx, n_rings, clamp=True)
    # Extracellular fragments diffuse & tumble coherently before breaking up into individual hexamers
    t_h0_ext = _math(ng, "ADD", t_fire0, _math(ng, "MULTIPLY", _math(ng, "ADD", 52.0, _math(ng, "MULTIPLY", _math(ng, "ADD", _math(ng, "MULTIPLY", frac_from_tip, 0.45), _math(ng, "MULTIPLY", dis_jit, 0.55)), 118.0)), inv_sp))
    t_h0_int = _math(ng, "ADD", t_fire0, _math(ng, "MULTIPLY", _math(ng, "ADD", 66.0, _math(ng, "MULTIPLY", dis_jit, 130.0)), inv_sp))
    t_h0 = _math(ng, "ADD", t_h0_int, _math(ng, "MULTIPLY", is_ext, _math(ng, "SUBTRACT", t_h0_ext, t_h0_int)))

    id_rot_init = _aa_rot(ng, (0.0, 1.0, 0.0), 0.0)
    si = ng.nodes.new("GeometryNodeSimulationInput")
    so = ng.nodes.new("GeometryNodeSimulationOutput")
    si.pair_with_output(so)
    so.state_items.new("ROTATION", "Rot")
    so.state_items.new("VECTOR", "Frag_Pos")
    so.state_items.new("ROTATION", "Frag_Rot")
    ng.links.new(gin.outputs["Geometry"], si.inputs["Geometry"])
    ng.links.new(rot_det, si.inputs["Rot"])
    ng.links.new(frag_ctr_w, si.inputs["Frag_Pos"])
    ng.links.new(id_rot_init, si.inputs["Frag_Rot"])

    is_dis = _math(ng, "GREATER_THAN", bio_frame, t_h0)
    pos_sim = ng.nodes.new("GeometryNodeInputPosition").outputs[0]
    dt_sc = _dt_scale_node(ng, si.outputs["Delta Time"])
    dt_bio = _math(ng, "MULTIPLY", dt_sc, _math(ng, "SQRT", speed_mult))
    drift_dt = _math(ng, "MULTIPLY", speed_mult, dt_sc)

    # Phase 2A: Rigid-body Brownian translation + rotational tumbling shared identically within each fragment
    xi_frag, rot_ax_frag, g_rot_frag, _, _ = _gaussian_kicks(ng, frag_id, frame, seed_offset=751.0)
    dt_frag = _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", bio_frame, t_fire_end), 0.0)
    sep_kick = _math(ng, "MULTIPLY", 1.65, _math(ng, "MULTIPLY", _math(ng, "EXPONENT", _math(ng, "DIVIDE", dt_frag, -14.0)), drift_dt))
    frag_step = _vmath(ng, "ADD", _vmath(ng, "SCALE", frag_sep_dir, scale=sep_kick), _vmath(ng, "SCALE", xi_frag, scale=_math(ng, "MULTIPLY", frag_sig_t, dt_bio)))
    frag_pos_cand = _clamp_outside_tapered_vibrio_3d(ng, _vmath(ng, "ADD", si.outputs["Frag_Pos"], frag_step), extra_margin=26.0)
    frag_pos_next = _mix_vec(ng, in_frag, frag_ctr_w, frag_pos_cand)

    frag_rot_cand = _rot_combine(ng, si.outputs["Frag_Rot"], _aa_rot(ng, rot_ax_frag, _math(ng, "MULTIPLY", g_rot_frag, _math(ng, "MULTIPLY", frag_sig_r, dt_bio))), space="GLOBAL")
    frag_rot_next = _mix_rot(ng, in_frag, id_rot_init, frag_rot_cand)

    rv_off = ng.nodes.new("FunctionNodeRotateVector")
    ng.links.new(frag_off_w, rv_off.inputs["Vector"])
    ng.links.new(frag_rot_next, rv_off.inputs["Rotation"])
    pos_frag = _vmath(ng, "ADD", frag_pos_next, rv_off.outputs["Vector"])
    rot_frag = _rot_combine(ng, rot_det, frag_rot_next, space="GLOBAL")

    pos_pre_dis = _mix_vec(ng, in_frag, pos_det, pos_frag)
    rot_pre_dis = _mix_rot(ng, in_frag, rot_det, rot_frag)

    # Phase 2B: Individual ring release and free monomer diffusion
    xi_vec, rot_ax, g_rot, _, _ = _gaussian_kicks(ng, idx, frame, seed_offset=701.0)
    sig_use = _mix_float(ng, is_ext, sigma_in_nm, sigma_ext_nm)
    sig_rot_use = _mix_float(ng, is_ext, sigma_rot_rad, sigma_ext_rot_rad)
    dt_rel = _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", bio_frame, t_h0), 0.0)
    unbind = _math(ng, "MULTIPLY", 1.10, _math(ng, "MULTIPLY", _math(ng, "EXPONENT", _math(ng, "DIVIDE", dt_rel, -18.0)), drift_dt))
    step_sim = _vmath(ng, "ADD", _vmath(ng, "SCALE", rel_dir, scale=unbind), _vmath(ng, "SCALE", xi_vec, scale=_math(ng, "MULTIPLY", sig_use, dt_bio)))
    pos_next_raw = _vmath(ng, "ADD", pos_sim, step_sim)
    pos_sim_next = _mix_vec(ng, is_ext, _confine_inside_tapered_vibrio_3d(ng, pos_next_raw, margin=38.0), _clamp_outside_tapered_vibrio_3d(ng, pos_next_raw, extra_margin=10.0))
    rot_sim_next = _rot_combine(ng, si.outputs["Rot"], _aa_rot(ng, rot_ax, _math(ng, "MULTIPLY", g_rot, _math(ng, "MULTIPLY", sig_rot_use, dt_bio))), space="GLOBAL")

    pos_out = _mix_vec(ng, is_dis, pos_pre_dis, pos_sim_next)
    rot_out = _mix_rot(ng, is_dis, rot_pre_dis, rot_sim_next)

    sp = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(si.outputs["Geometry"], sp.inputs["Geometry"])
    ng.links.new(pos_out, sp.inputs["Position"])
    ng.links.new(sp.outputs["Geometry"], so.inputs["Geometry"])
    ng.links.new(rot_out, so.inputs["Rot"])
    ng.links.new(frag_pos_next, so.inputs["Frag_Pos"])
    ng.links.new(frag_rot_next, so.inputs["Frag_Rot"])

    not_yet = _math(ng, "GREATER_THAN", r_idx, r_tip)
    before_start = _math(ng, "LESS_THAN", bio_frame, _math(ng, "SUBTRACT", t_asm0, 2.0))
    after_retire = _bmath(ng, "AND", _math(ng, "LESS_THAN", is_ext, 0.5), _math(ng, "GREATER_THAN", bio_frame, _math(ng, "ADD", t_h0, _math(ng, "MULTIPLY", 120.0, inv_sp))))
    pts_sliced = _slice_geom_rim(ng, so.outputs["Geometry"], gin.outputs["Keep_Assembled_Rim"], bio_frame, t_h0, extra_del_sel=_bmath(ng, "OR", _bmath(ng, "OR", not_yet, before_start), after_retire))
    is_pool = _bmath(ng, "AND", _math(ng, "GREATER_THAN", bio_frame, _math(ng, "ADD", t_h0, _math(ng, "MULTIPLY", 18.0, inv_sp))), _math(ng, "LESS_THAN", is_ext, 0.5))
    inst = _instance_active_or_pool(ng, pts_sliced, so.outputs["Rot"], mol_active, mol_pool, is_pool)
    ng.links.new(inst, gout.inputs["Geometry"])
    return ng


def build_gn_spike_event(mol_active, mol_pool, rise_ext=3.78, rise_con=2.18, sigma_ext_nm=18.29, sigma_rot_rad=0.305):
    """VgrG3-PAAR tip drills out over 15f, rides locked onto Fragment 0 as it diffuses/tumbles, then detaches."""
    name = "GN_T6SS_Spike_Event"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    _add_sheath_sockets(ng)
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    bio_frame, speed_mult, frame = _bio_clock(ng)
    idx = ng.nodes.new("GeometryNodeInputIndex").outputs[0]
    n_rings = gin.outputs["N_Rings"]
    t_asm0 = gin.outputs["T_Asm0"]
    t_fire0 = gin.outputs["T_Fire0"]
    dur_con = gin.outputs["Dur_Con"]
    inv_sp = _math(ng, "DIVIDE", 1.0, _math(ng, "MAXIMUM", gin.outputs["Speed_Scale"], 0.1))

    pos_dock = _attr(ng, "pos_dock_w", "FLOAT_VECTOR")
    ax_w = _attr(ng, "ax_w", "FLOAT_VECTOR")
    q_root = _attr(ng, "quat_root_w", "QUATERNION")
    pre_dir = _attr(ng, "pre_dir_w", "FLOAT_VECTOR")
    rel_dir = _attr(ng, "rel_dir_w", "FLOAT_VECTOR")
    frag_id = _attr(ng, "frag_id", "FLOAT")
    frag_ctr_w = _attr(ng, "frag_ctr_w", "FLOAT_VECTOR")
    frag_off_w = _attr(ng, "frag_off_w", "FLOAT_VECTOR")
    frag_sig_t = _attr(ng, "frag_sig_t", "FLOAT")
    frag_sig_r = _attr(ng, "frag_sig_r", "FLOAT")
    frag_sep_dir = _attr(ng, "frag_sep_dir", "FLOAT_VECTOR")

    t_w = _map(ng, _math(ng, "SUBTRACT", bio_frame, t_fire0), 0.0, _math(ng, "MULTIPLY", dur_con, inv_sp), 0.0, 1.0, interp="LINEAR", clamp=True)
    r_wave = _math(ng, "ADD", _math(ng, "MULTIPLY", t_w, _math(ng, "ADD", n_rings, 14.0)), -7.0)
    _, I_tot = _contraction_wave_for_r(ng, n_rings, r_wave, hw=7.0)

    dy_fire = _math(ng, "MULTIPLY", I_tot, -(rise_ext - rise_con))
    pos_fired_w = _vmath(ng, "ADD", pos_dock, _vmath(ng, "SCALE", ax_w, scale=dy_fire))
    rot_drill = _rot_combine(ng, q_root, _aa_rot(ng, ax_w, _math(ng, "MULTIPLY", I_tot, +math.radians(5.9))), space="GLOBAL")

    win_pre = _math(ng, "MULTIPLY", 18.0, inv_sp)
    u_pre = _map(ng, _math(ng, "SUBTRACT", t_asm0, bio_frame), 0.0, win_pre, 0.0, 1.0, interp="SMOOTHSTEP", clamp=True)
    jit_pre, rot_jit = _brownian_jitter_3d(ng, pos_dock, _math(ng, "ADD", idx, 777.0), bio_frame, amp=7.5, rot_amp=0.35)
    pos_det = _vmath(ng, "ADD", pos_fired_w, _vmath(ng, "SCALE", _vmath(ng, "ADD", _vmath(ng, "SCALE", pre_dir, scale=18.0), jit_pre), scale=u_pre))
    rot_det = _rot_combine(ng, rot_drill, _mix_rot(ng, u_pre, _aa_rot(ng, (0.0, 1.0, 0.0), 0.0), rot_jit), space="GLOBAL")

    t_fire_end = _math(ng, "ADD", t_fire0, _math(ng, "MULTIPLY", dur_con, inv_sp))
    in_frag = _math(ng, "GREATER_THAN", bio_frame, t_fire_end)
    t_rel = _math(ng, "ADD", t_fire0, _math(ng, "MULTIPLY", 78.0, inv_sp))

    id_rot_init = _aa_rot(ng, (0.0, 1.0, 0.0), 0.0)
    si = ng.nodes.new("GeometryNodeSimulationInput")
    so = ng.nodes.new("GeometryNodeSimulationOutput")
    si.pair_with_output(so)
    so.state_items.new("ROTATION", "Rot")
    so.state_items.new("VECTOR", "Frag_Pos")
    so.state_items.new("ROTATION", "Frag_Rot")
    ng.links.new(gin.outputs["Geometry"], si.inputs["Geometry"])
    ng.links.new(rot_det, si.inputs["Rot"])
    ng.links.new(frag_ctr_w, si.inputs["Frag_Pos"])
    ng.links.new(id_rot_init, si.inputs["Frag_Rot"])

    is_dis = _math(ng, "GREATER_THAN", bio_frame, t_rel)
    pos_sim = ng.nodes.new("GeometryNodeInputPosition").outputs[0]
    dt_sc = _dt_scale_node(ng, si.outputs["Delta Time"])
    dt_bio = _math(ng, "MULTIPLY", dt_sc, _math(ng, "SQRT", speed_mult))
    drift_dt = _math(ng, "MULTIPLY", speed_mult, dt_sc)

    # Exact lockstep motion with Fragment 0 of Hcp_Tube (same frag_id=0, seed_offset=751.0, margin=26.0!)
    xi_frag, rot_ax_frag, g_rot_frag, _, _ = _gaussian_kicks(ng, frag_id, frame, seed_offset=751.0)
    dt_frag = _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", bio_frame, t_fire_end), 0.0)
    sep_kick = _math(ng, "MULTIPLY", 1.65, _math(ng, "MULTIPLY", _math(ng, "EXPONENT", _math(ng, "DIVIDE", dt_frag, -14.0)), drift_dt))
    frag_step = _vmath(ng, "ADD", _vmath(ng, "SCALE", frag_sep_dir, scale=sep_kick), _vmath(ng, "SCALE", xi_frag, scale=_math(ng, "MULTIPLY", frag_sig_t, dt_bio)))
    frag_pos_cand = _clamp_outside_tapered_vibrio_3d(ng, _vmath(ng, "ADD", si.outputs["Frag_Pos"], frag_step), extra_margin=26.0)
    frag_pos_next = _mix_vec(ng, in_frag, frag_ctr_w, frag_pos_cand)

    frag_rot_cand = _rot_combine(ng, si.outputs["Frag_Rot"], _aa_rot(ng, rot_ax_frag, _math(ng, "MULTIPLY", g_rot_frag, _math(ng, "MULTIPLY", frag_sig_r, dt_bio))), space="GLOBAL")
    frag_rot_next = _mix_rot(ng, in_frag, id_rot_init, frag_rot_cand)

    rv_off = ng.nodes.new("FunctionNodeRotateVector")
    ng.links.new(frag_off_w, rv_off.inputs["Vector"])
    ng.links.new(frag_rot_next, rv_off.inputs["Rotation"])
    pos_frag = _vmath(ng, "ADD", frag_pos_next, rv_off.outputs["Vector"])
    rot_frag = _rot_combine(ng, rot_det, frag_rot_next, space="GLOBAL")

    pos_pre_dis = _mix_vec(ng, in_frag, pos_det, pos_frag)
    rot_pre_dis = _mix_rot(ng, in_frag, rot_det, rot_frag)

    xi_vec, rot_ax, g_rot, _, _ = _gaussian_kicks(ng, idx, frame, seed_offset=801.0)
    dt_rel = _math(ng, "MAXIMUM", _math(ng, "SUBTRACT", bio_frame, t_rel), 0.0)
    unbind = _math(ng, "MULTIPLY", 1.15, _math(ng, "MULTIPLY", _math(ng, "EXPONENT", _math(ng, "DIVIDE", dt_rel, -18.0)), drift_dt))
    step_sim = _vmath(ng, "ADD", _vmath(ng, "SCALE", rel_dir, scale=unbind), _vmath(ng, "SCALE", xi_vec, scale=_math(ng, "MULTIPLY", sigma_ext_nm, dt_bio)))
    pos_sim_next = _clamp_outside_tapered_vibrio_3d(ng, _vmath(ng, "ADD", pos_sim, step_sim), extra_margin=10.0)
    rot_sim_next = _rot_combine(ng, si.outputs["Rot"], _aa_rot(ng, rot_ax, _math(ng, "MULTIPLY", g_rot, _math(ng, "MULTIPLY", sigma_rot_rad, dt_bio))), space="GLOBAL")

    pos_out = _mix_vec(ng, is_dis, pos_pre_dis, pos_sim_next)
    rot_out = _mix_rot(ng, is_dis, rot_pre_dis, rot_sim_next)

    sp = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(si.outputs["Geometry"], sp.inputs["Geometry"])
    ng.links.new(pos_out, sp.inputs["Position"])
    ng.links.new(sp.outputs["Geometry"], so.inputs["Geometry"])
    ng.links.new(rot_out, so.inputs["Rot"])
    ng.links.new(frag_pos_next, so.inputs["Frag_Pos"])
    ng.links.new(frag_rot_next, so.inputs["Frag_Rot"])

    before_on = _math(ng, "LESS_THAN", bio_frame, _math(ng, "SUBTRACT", t_asm0, win_pre))
    pts_sliced = _slice_geom_rim(ng, so.outputs["Geometry"], gin.outputs["Keep_Assembled_Rim"], bio_frame, t_rel, extra_del_sel=before_on)
    # Keep Spike opaque extracellularly so ejected spikes never vanish visually!
    inst = _instance_simple(ng, pts_sliced, so.outputs["Rot"], mol_active)
    ng.links.new(inst, gout.inputs["Geometry"])
    return ng
