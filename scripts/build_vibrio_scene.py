# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
import os
import sys
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
DATA_DIR = os.path.join(REPO_ROOT, "data")
sys.path.insert(0, SCRIPTS_DIR)
import bpy
import bmesh
import json
import math
import random
import shutil
import numpy as np
from mathutils import Vector, Matrix, Quaternion

from gn_builders import (
    BEND_DEG,
    L_ARC,
    L_HALF,
    R_OM_MID,
    OM_THICK,
    PG_DEPTH,
    IM_DEPTH,
    CYTO_DEPTH,
    R_CURVE,
    THETA_MAX,
    Z_OFFSET,
    Z_ARC_CENTER,
    CUT_START,
    CUT_END,
    vibrio_radius_and_slope,
    spine_frame,
    vibrio_surface_point_normal,
    closest_spine_s,
    set_master_cutter,
    build_gn_cytoplasmic_diffusion,
    build_gn_membrane_pool_diffusion,
    build_gn_surface_ompu,
    build_gn_surface_im_protein,
    build_gn_flexible_lps,
    build_gn_porous_pg_sacculus,
    build_gn_pg_site08_cleavage,
    build_gn_mc_event,
    build_gn_tagx_event,
    build_gn_bp_event,
    build_gn_sheath_event,
    build_gn_tssa_event,
    build_gn_clpv_event,
    build_gn_hcp_event,
    build_gn_spike_event,
    eval_bio_clock,
    eval_bio_clock_f32,
    get_or_create_bio_clock,
)
from flagellar_motor_builder import build_vibrio_polar_flagellar_motor
from hud_builders import build_hud_annotations

TOTAL_FRAMES = 7700
EEVEE_END_FRAME = 3770
SIM_BAKE_END = 4350
TIMELINE_JSON = os.path.join(DATA_DIR, "v4_scene_timeline.json")
BLEND_PATH = os.environ.get("T6SS_BLEND_PATH", os.path.join(REPO_ROOT, "T6SS_Animation.blend"))
UNBAKED_BLEND_PATH = os.environ.get("T6SS_UNBAKED_BLEND_PATH", os.path.join(REPO_ROOT, "T6SS_Animation_unbaked.blend"))
BAKE_TARGET = os.environ.get("T6SS_BAKE_TARGET", "PACKED").upper()
SIM_CACHE_DIR = os.environ.get("T6SS_SIM_CACHE_DIR", os.path.join(REPO_ROOT, "T6SS_SimCache"))
TEMPLATES_BLEND = os.path.join(DATA_DIR, "pdb_templates.blend")
METRICS_JSON = os.path.join(DATA_DIR, "pdb_metrics.json")

rng = random.Random(20261121)
with open(METRICS_JSON, "r") as f:
    PDB_METRICS = json.load(f)

RISE_EXT = PDB_METRICS["sheath"]["rise_ext_nm"]       # 3.78
RISE_CON = PDB_METRICS["sheath"]["rise_con_nm"]       # 2.18
R_EXT_NM = float(PDB_METRICS["sheath"]["R_ext_nm"])   # 7.318
R_CON_NM = float(PDB_METRICS["sheath"]["R_con_nm"])   # 9.155
TWIST_EXT = PDB_METRICS["sheath"]["twist_ext_deg"]    # 23.5
Q_TILT_CON = Quaternion(PDB_METRICS["sheath"]["q_tilt_con_wxyz"])
BP_WEDGE_DOCK_LOCAL = Vector(PDB_METRICS["baseplate"]["bp_wedge_dock_local"])
VGRG_DOCK_Y = float(PDB_METRICS["vgrg_paar"]["vgrg_dock_y"])
Y_BASE = float(PDB_METRICS["vgrg_paar"]["y_base_sheath_hcp"])  # 53.0 nm (top of VgrG & Baseplate)

# Remove legacy external disk cache when using single-file PACKED bake (or clean on full DISK rebuilds)
if BAKE_TARGET == "PACKED":
    if os.environ.get("T6SS_KEEP_DISK_CACHE", "0") != "1" and os.path.isdir(SIM_CACHE_DIR):
        shutil.rmtree(SIM_CACHE_DIR, ignore_errors=True)
else:
    if os.environ.get("T6SS_SKIP_BAKE", "0") != "1" and os.path.isdir(SIM_CACHE_DIR):
        shutil.rmtree(SIM_CACHE_DIR, ignore_errors=True)
    os.makedirs(SIM_CACHE_DIR, exist_ok=True)

# =========================================================================
# 1. Clean Reset (Load small unbaked template if present; strip stale View Layers & AOVs)
# =========================================================================
if os.environ.get("T6SS_TIMELINE_ONLY", "0") == "1":
    bpy.ops.wm.read_factory_settings(use_empty=True)
elif os.path.exists(UNBAKED_BLEND_PATH):
    bpy.ops.wm.open_mainfile(filepath=UNBAKED_BLEND_PATH)
elif os.path.exists(BLEND_PATH) and os.path.getsize(BLEND_PATH) < 200 * 1024 * 1024:
    bpy.ops.wm.open_mainfile(filepath=BLEND_PATH)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.compositing_node_group = None
for _vl in list(scene.view_layers)[1:]:
    scene.view_layers.remove(_vl)
scene.view_layers[0].name = "ViewLayer"
while len(scene.view_layers[0].aovs) > 0:
    scene.view_layers[0].aovs.remove(scene.view_layers[0].aovs[0])


def remove_collection_tree(col_name):
    col = bpy.data.collections.get(col_name)
    if not col:
        return
    for obj in list(col.all_objects):
        if obj.name in ("Cube", "Light"):
            continue
        bpy.data.objects.remove(obj, do_unlink=True)
    def unlink_rec(c):
        for ch in list(c.children):
            unlink_rec(ch)
        bpy.data.collections.remove(c)
    unlink_rec(col)


for old_c in ("Bacterial_Cell", "Vibrio_cholerae", "Molecular_Templates"):
    remove_collection_tree(old_c)

for obj in list(bpy.data.objects):
    if obj.name in ("Cube", "Light"):
        obj.hide_viewport = True
        obj.hide_render = True
        continue
    bpy.data.objects.remove(obj, do_unlink=True)

for _ng in list(bpy.data.node_groups):
    bpy.data.node_groups.remove(_ng, do_unlink=True)
for _mat in list(bpy.data.materials):
    bpy.data.materials.remove(_mat, do_unlink=True)
bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 1e-9
scene.unit_settings.length_unit = "MICROMETERS"
scene.frame_start = 1
scene.frame_end = TOTAL_FRAMES
scene.render.fps = 30
scene.render.engine = "BLENDER_EEVEE"
scene.eevee.taa_render_samples = 24
scene.eevee.taa_samples = 16
if hasattr(scene.eevee, "use_raytracing"):
    scene.eevee.use_raytracing = True
if hasattr(scene.eevee, "use_fast_gi"):
    scene.eevee.use_fast_gi = False
if hasattr(scene.eevee, "shadow_step_count"):
    scene.eevee.shadow_step_count = 6
if hasattr(scene.eevee, "shadow_ray_count"):
    scene.eevee.shadow_ray_count = 2
if hasattr(scene.eevee, "shadow_resolution_scale"):
    scene.eevee.shadow_resolution_scale = 1.0
if hasattr(scene.eevee, "use_gtao"):
    scene.eevee.use_gtao = True
if hasattr(scene.eevee, "gtao_distance"):
    scene.eevee.gtao_distance = 140.0
scene.render.resolution_x = 1920
scene.render.resolution_y = 1080
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.use_compositing = True
scene.render.image_settings.media_type = "IMAGE"
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.image_settings.color_depth = "8"
scene.render.image_settings.compression = 15
scene.render.use_file_extension = True
scene.render.use_overwrite = True
scene.render.filepath = "//frames/frame_#####.png"
scene.frame_set(1)

root_col = bpy.data.collections.new("Vibrio_cholerae")
scene.collection.children.link(root_col)
cols = {}
for cname in (
    "Cell_Envelope", "Cell_Interior", "Flagellum_Polar",
    "T6SS_Apparatus", "T6SS_Pools", "Lighting",
    "Annotations_HUD", "Annotations_HUD_FluorOverlay",
    "Cutters", "Molecular_Templates",
):
    c = bpy.data.collections.new(cname)
    root_col.children.link(c)
    cols[cname] = c
cols["Cutters"].hide_viewport = False
cols["Cutters"].hide_render = True
cols["Molecular_Templates"].hide_viewport = True
cols["Molecular_Templates"].hide_render = True

with bpy.data.libraries.load(TEMPLATES_BLEND, link=False) as (data_from, data_to):
    data_to.objects = [n for n in data_from.objects if n.startswith("Mol_")]

if "NG_Fluorescence_Master" in bpy.data.node_groups:
    bpy.data.node_groups["NG_Fluorescence_Master"].use_fake_user = True
if "NG_3D_PSF_DepthBands" in bpy.data.node_groups:
    bpy.data.node_groups["NG_3D_PSF_DepthBands"].use_fake_user = True
if "NG_Live_Slice_Depth" in bpy.data.node_groups:
    bpy.data.node_groups["NG_Live_Slice_Depth"].use_fake_user = True
get_or_create_bio_clock().use_fake_user = True

mol = {}
for obj in data_to.objects:
    if obj is not None:
        cols["Molecular_Templates"].objects.link(obj)
        obj.hide_viewport = True
        obj.hide_render = True
        mol[obj.name] = obj

# Strict 1:1 equal-photon per-molecule emission (10.00x per 10-monomer TssM complex)
_fluor_mat_cal = {
    "Mat_Pool_Sheath_TssBC": ("G_In", 1.0),
    "Mat_Pool_Sheath_DarkStrand": ("G_In", 1.0),
    "Mat_Active_Sheath_TssBC": ("G_In", 1.0318),
    "Mat_Active_Sheath_DarkStrand": ("G_In", 1.0318),
    "Mat_Pool_ClpV": ("R_In", 1.0),
    "Mat_Active_ClpV": ("R_In", 0.9454),
    "Mat_Pool_TssJLM": ("B_In", 1.0),
    "Mat_Active_TssJLM": ("B_In", 0.9481),
}
for _mn, (_sock_n, _aov_v) in _fluor_mat_cal.items():
    _mat = bpy.data.materials[_mn]
    for _nd in _mat.node_tree.nodes:
        if _nd.type == "MIX_SHADER" and not _nd.inputs["Fac"].is_linked:
            _nd.inputs["Fac"].default_value = 0.05
        elif _nd.type == "GROUP" and _nd.node_tree and _nd.node_tree.name == "NG_3D_PSF_DepthBands":
            _nd.inputs[_sock_n].default_value = float(_aov_v)


def _hex_lin(hex_rgb):
    h = hex_rgb.lstrip("#")
    r, g, b = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    def s2l(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (s2l(r), s2l(g), s2l(b), 1.0)


def _wire_dark_cytosol_shader(mat, phase_contrast_rim=False):
    """Fade non-fluorescent structures to transparent (or faint ~3-5% OM phase-contrast rim) via Dark_Cytosol_Mode."""
    ng_fluor = bpy.data.node_groups.get("NG_Fluorescence_Master")
    if ng_fluor is None or mat.node_tree is None:
        return
    nt = mat.node_tree
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if out is None or "Dark_Cytosol_Mix" in nt.nodes:
        return
    surf_in = out.inputs["Surface"]
    prev_soc = surf_in.links[0].from_socket if surf_in.is_linked else None
    if prev_soc is None:
        return

    grp_dc = nt.nodes.new("ShaderNodeGroup")
    grp_dc.node_tree = ng_fluor
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")

    if phase_contrast_rim:
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.35
        pw = nt.nodes.new("ShaderNodeMath")
        pw.operation = "POWER"
        pw.inputs[1].default_value = 2.4
        nt.links.new(lw.outputs["Facing"], pw.inputs[0])

        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.clamp = True
        mr.inputs["From Min"].default_value = 0.08
        mr.inputs["From Max"].default_value = 0.85
        mr.inputs["To Min"].default_value = 0.0
        mr.inputs["To Max"].default_value = 1.0
        nt.links.new(pw.outputs["Value"], mr.inputs["Value"])

        fac_rim = nt.nodes.new("ShaderNodeMath")
        fac_rim.operation = "MULTIPLY"
        fac_rim.inputs[1].default_value = 0.22
        nt.links.new(mr.outputs["Result"], fac_rim.inputs[0])

        em_rim = nt.nodes.new("ShaderNodeEmission")
        em_rim.inputs["Color"].default_value = (0.74, 0.80, 0.88, 1.0)
        em_rim.inputs["Strength"].default_value = 0.24

        mix_rim = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(fac_rim.outputs["Value"], mix_rim.inputs["Fac"])
        nt.links.new(transp.outputs["BSDF"], mix_rim.inputs[1])
        nt.links.new(em_rim.outputs["Emission"], mix_rim.inputs[2])
        dark_target = mix_rim.outputs["Shader"]

        # Route clean phase-contrast rim flux * Dark_Cytosol_Mode to Fl_Phase AOV for PSF compositor
        fac_rim_dc = nt.nodes.new("ShaderNodeMath")
        fac_rim_dc.operation = "MULTIPLY"
        nt.links.new(fac_rim.outputs["Value"], fac_rim_dc.inputs[0])
        nt.links.new(grp_dc.outputs["Dark_Cytosol_Mode"], fac_rim_dc.inputs[1])

        v_ph = nt.nodes.new("ShaderNodeVectorMath")
        v_ph.operation = "SCALE"
        v_ph.inputs[0].default_value = (0.76 * 0.28, 0.82 * 0.28, 0.90 * 0.28)
        nt.links.new(fac_rim_dc.outputs["Value"], v_ph.inputs["Scale"])

        aov_ph = nt.nodes.new("ShaderNodeOutputAOV")
        aov_ph.aov_name = "Fl_Phase"
        nt.links.new(v_ph.outputs["Vector"], aov_ph.inputs["Color"])
    else:
        dark_target = transp.outputs["BSDF"]

    mix_dc = nt.nodes.new("ShaderNodeMixShader")
    mix_dc.name = "Dark_Cytosol_Mix"
    nt.links.new(grp_dc.outputs["Dark_Cytosol_Mode"], mix_dc.inputs["Fac"])
    nt.links.new(prev_soc, mix_dc.inputs[1])
    nt.links.new(dark_target, mix_dc.inputs[2])
    nt.links.new(mix_dc.outputs["Shader"], surf_in)
    mat.surface_render_method = "DITHERED"


def _get_or_create_site08_window_group():
    """Shared shader node group keyframed to open a semitransparent Act 4 window around Site_08."""
    ng_w = bpy.data.node_groups.get("NG_Site08_Membrane_Window")
    if ng_w is not None:
        return ng_w
    ng_w = bpy.data.node_groups.new("NG_Site08_Membrane_Window", "ShaderNodeTree")
    ng_w.use_fake_user = True
    ng_w.interface.new_socket(name="Window_Mix", in_out="OUTPUT", socket_type="NodeSocketFloat")
    val_w = ng_w.nodes.new("ShaderNodeValue")
    val_w.name = "Site08_Window_Mix"
    for f, wv in ((1, 0.0), (1420, 0.0), (1460, 1.0), (1795, 1.0), (1855, 0.0), (TOTAL_FRAMES, 0.0)):
        val_w.outputs[0].default_value = wv
        val_w.outputs[0].keyframe_insert(data_path="default_value", frame=f)
    if val_w.outputs[0].node.id_data.animation_data and val_w.outputs[0].node.id_data.animation_data.action:
        for ly in ng_w.animation_data.action.layers:
            for st_a in ly.strips:
                for cb in st_a.channelbags:
                    for fc in cb.fcurves:
                        for kp in fc.keyframe_points:
                            kp.interpolation = "BEZIER"
                            kp.handle_left_type = "AUTO_CLAMPED"
                            kp.handle_right_type = "AUTO_CLAMPED"
                        fc.update()
    gout = ng_w.nodes.new("NodeGroupOutput")
    ng_w.links.new(val_w.outputs[0], gout.inputs["Window_Mix"])
    return ng_w


def _wire_site08_transparency_window(
    mat,
    center_xyz: tuple[float, float, float],
    r_inner: float = 78.0,
    r_outer: float = 112.0,
    min_alpha: float = 0.28,
):
    """Mix a localized semitransparent window in Site_08 envelope materials during Act 4 zoom-in."""
    if mat.node_tree is None:
        return
    nt = mat.node_tree
    mix_dc = nt.nodes.get("Dark_Cytosol_Mix")
    if mix_dc is None or nt.nodes.get("Site08_Window_Mix") is not None:
        return
    if not mix_dc.inputs[1].is_linked:
        return
    prev_soc = mix_dc.inputs[1].links[0].from_socket

    ng_w = _get_or_create_site08_window_group()
    grp_w = nt.nodes.new("ShaderNodeGroup")
    grp_w.node_tree = ng_w

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    v_dist = nt.nodes.new("ShaderNodeVectorMath")
    v_dist.operation = "DISTANCE"
    v_dist.inputs[1].default_value = tuple(float(v) for v in center_xyz)
    nt.links.new(geom.outputs["Position"], v_dist.inputs[0])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.interpolation_type = "SMOOTHSTEP"
    mr.clamp = True
    mr.inputs["From Min"].default_value = float(r_inner)
    mr.inputs["From Max"].default_value = float(r_outer)
    mr.inputs["To Min"].default_value = float(1.0 - min_alpha)
    mr.inputs["To Max"].default_value = 0.0
    nt.links.new(v_dist.outputs["Value"], mr.inputs["Value"])

    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.use_clamp = True
    nt.links.new(grp_w.outputs["Window_Mix"], mul.inputs[0])
    nt.links.new(mr.outputs["Result"], mul.inputs[1])

    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix_w = nt.nodes.new("ShaderNodeMixShader")
    mix_w.name = "Site08_Window_Mix"
    nt.links.new(mul.outputs["Value"], mix_w.inputs["Fac"])
    nt.links.new(prev_soc, mix_w.inputs[1])
    nt.links.new(tr.outputs["BSDF"], mix_w.inputs[2])
    nt.links.new(mix_w.outputs["Shader"], mix_dc.inputs[1])
    mat.surface_render_method = "DITHERED"


def make_pbr_mat(name, hex_rgb, roughness=0.38, metallic=0.0, subsurface=0.0, coat=0.0, backface_cull=False, fade_dark_cytosol=True):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = _hex_lin(hex_rgb)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = subsurface
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    mat.use_backface_culling = backface_cull
    if hasattr(mat, "use_transparency_overlap"):
        mat.use_transparency_overlap = False
    if fade_dark_cytosol:
        _wire_dark_cytosol_shader(mat, phase_contrast_rim=False)
    return mat


def make_bilayer_membrane_material(name, r_outer_offset, thickness, head_outer_hex, core_hex, head_inner_hex, phase_contrast_rim=False):
    """3-zone bilayer cross-section shader (2 polar headgroup leaflets + hydrophobic acyl core + lipid Voronoi bump)."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    def s_math(op, a=None, b=None, clamp=False):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = op
        n.use_clamp = clamp
        if a is not None:
            if isinstance(a, (int, float)): n.inputs[0].default_value = float(a)
            else: nt.links.new(a, n.inputs[0])
        if b is not None:
            if isinstance(b, (int, float)): n.inputs[1].default_value = float(b)
            else: nt.links.new(b, n.inputs[1])
        return n.outputs[0]

    def s_vmath(op, a=None, b=None, scale=None):
        n = nt.nodes.new("ShaderNodeVectorMath")
        n.operation = op
        if a is not None:
            if isinstance(a, tuple): n.inputs[0].default_value = a
            else: nt.links.new(a, n.inputs[0])
        if b is not None:
            if isinstance(b, tuple): n.inputs[1].default_value = b
            else: nt.links.new(b, n.inputs[1])
        if scale is not None:
            if isinstance(scale, (int, float)): n.inputs[3].default_value = float(scale)
            else: nt.links.new(scale, n.inputs[3])
        return n.outputs[1] if op in ("LENGTH", "DISTANCE") else n.outputs[0]

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])

    # Exact local spine distance -> exact inward normal depth d_in
    dz = s_math("SUBTRACT", sep.outputs["Z"], Z_ARC_CENTER)
    th_raw = s_math("ARCTAN2", sep.outputs["X"], dz)
    th = s_math("MINIMUM", s_math("MAXIMUM", th_raw, -0.996 * THETA_MAX), 0.996 * THETA_MAX)
    sth = s_math("SINE", th)
    cth = s_math("COSINE", th)
    comb_c = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(s_math("MULTIPLY", R_CURVE, sth), comb_c.inputs[0])
    comb_c.inputs[1].default_value = 0.0
    nt.links.new(s_math("ADD", s_math("MULTIPLY", R_CURVE, s_math("SUBTRACT", cth, 1.0)), Z_OFFSET), comb_c.inputs[2])

    dist = s_vmath("LENGTH", s_vmath("SUBTRACT", geom.outputs["Position"], comb_c.outputs[0]))
    s_cl = s_math("MULTIPLY", R_CURVE, th)
    u_raw = s_math("MINIMUM", s_math("MAXIMUM", s_math("DIVIDE", s_cl, L_HALF), -0.985), 0.985)
    u2 = s_math("MULTIPLY", u_raw, u_raw)
    u3 = s_math("MULTIPLY", u2, u_raw)
    u4 = s_math("MULTIPLY", u2, u2)
    sq4 = s_math("SQRT", s_math("MAXIMUM", s_math("SUBTRACT", 1.0, u4), 1e-4))
    tap = s_math("SUBTRACT", 1.0, s_math("MULTIPLY", 0.08, u2))
    r_om = s_math("MULTIPLY", R_OM_MID, s_math("MULTIPLY", sq4, tap))
    dr_du = s_math("MULTIPLY", R_OM_MID, s_math("ADD", s_math("MULTIPLY", s_math("DIVIDE", s_math("MULTIPLY", -2.0, u3), sq4), tap), s_math("MULTIPLY", -0.16, s_math("MULTIPLY", u_raw, sq4))))
    dr_ds = s_math("DIVIDE", dr_du, L_HALF)
    fac_n = s_math("SQRT", s_math("ADD", 1.0, s_math("MULTIPLY", dr_ds, dr_ds)))
    d_in = s_math("MULTIPLY", s_math("SUBTRACT", r_om, dist), fac_n)

    u_bi = s_math("DIVIDE", s_math("SUBTRACT", d_in, r_outer_offset), thickness, clamp=True)

    # 3-zone ColorRamp: [0..0.24 outer leaflet] -> [0.27..0.73 acyl core] -> [0.76..1.0 inner leaflet]
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    elems = ramp.color_ramp.elements
    elems[0].position = 0.0
    elems[0].color = _hex_lin(head_outer_hex)
    elems[1].position = 1.0
    elems[1].color = _hex_lin(head_inner_hex)
    for pos_stop, col_hex in ((0.22, head_outer_hex), (0.29, core_hex), (0.71, core_hex), (0.78, head_inner_hex)):
        e = ramp.color_ramp.elements.new(pos_stop)
        e.color = _hex_lin(col_hex)
    nt.links.new(u_bi, ramp.inputs["Fac"])

    # Gentle depth darkening past y=110 nm for concave interior readability
    mr_y = nt.nodes.new("ShaderNodeMapRange")
    mr_y.interpolation_type = "SMOOTHSTEP"
    mr_y.clamp = True
    mr_y.inputs["From Min"].default_value = 110.0
    mr_y.inputs["From Max"].default_value = 410.0
    mr_y.inputs["To Min"].default_value = 0.0
    mr_y.inputs["To Max"].default_value = 0.35
    nt.links.new(sep.outputs["Y"], mr_y.inputs["Value"])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs[7].default_value = (0.008, 0.006, 0.010, 1.0)
    nt.links.new(mr_y.outputs["Result"], mix_col.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], mix_col.inputs[6])
    nt.links.new(mix_col.outputs[2], bsdf.inputs["Base Color"])

    # Coarse Voronoi lipid headgroups + fine fatty-acyl core striation normal bump
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "F1"
    vor.inputs["Scale"].default_value = 0.58  # ~1.7 nm phospholipid headgroup cobbles
    nt.links.new(geom.outputs["Position"], vor.inputs["Vector"])

    nz_tail = nt.nodes.new("ShaderNodeTexNoise")
    nz_tail.inputs["Scale"].default_value = 1.55
    nz_tail.inputs["Detail"].default_value = 3.0
    nt.links.new(geom.outputs["Position"], nz_tail.inputs["Vector"])

    bump_h = s_math("ADD", s_math("MULTIPLY", vor.outputs["Distance"], 0.65), s_math("MULTIPLY", nz_tail.outputs["Fac"], 0.35))
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.42
    bmp.inputs["Distance"].default_value = 1.1
    nt.links.new(bump_h, bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Roughness"].default_value = 0.34
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.14
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.08
    _wire_dark_cytosol_shader(mat, phase_contrast_rim=phase_contrast_rim)
    return mat


def make_pg_mesh_mat():
    mat = bpy.data.materials.get("Mat_PG_Glycan_Mesh") or bpy.data.materials.new("Mat_PG_Glycan_Mesh")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = _hex_lin("#C89646")
    bsdf.inputs["Roughness"].default_value = 0.40
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.08
    mat.use_backface_culling = True
    if hasattr(mat, "use_transparency_overlap"):
        mat.use_transparency_overlap = False
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 1.1
    nz.inputs["Detail"].default_value = 2.5
    nt.links.new(geom.outputs["Position"], nz.inputs["Vector"])
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.35
    bmp.inputs["Distance"].default_value = 0.8
    nt.links.new(nz.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    _wire_dark_cytosol_shader(mat, phase_contrast_rim=False)
    return mat


def set_smooth_clamped_handles(action_owner):
    if not action_owner.animation_data or not action_owner.animation_data.action:
        return
    for ly in action_owner.animation_data.action.layers:
        for st in ly.strips:
            for cb in st.channelbags:
                for fc in cb.fcurves:
                    for kp in fc.keyframe_points:
                        kp.interpolation = "BEZIER"
                        kp.handle_left_type = "AUTO_CLAMPED"
                        kp.handle_right_type = "AUTO_CLAMPED"


def set_gn_input(mod, ng, sock_name, value):
    sock = ng.interface.items_tree[sock_name]
    mod.properties.inputs[sock.identifier]["value"] = value


# =========================================================================
# 2. Nine 3D-Oriented Strictly Perpendicular T6SS Sites on 0.84 x 2.35 um Rod
# =========================================================================
def compute_full_chord_rings(p_om: Vector, ly: Vector, y_base: float = Y_BASE, rise_ext: float = RISE_EXT) -> int:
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


def build_site_dict(name, s_val, psi_deg, timings, keep_rim=0.0, speed_scale=1.0, fluor_only=False):
    psi_rad = math.radians(psi_deg)
    _, T, _, _ = spine_frame(s_val)
    p_om, n_out = vibrio_surface_point_normal(s_val, psi_rad, depth_inward=0.0)
    ly = (-n_out).normalized()
    lx = T - T.dot(ly) * ly
    if lx.length < 1e-5:
        lx = Vector((1.0, 0.0, 0.0))
    lx.normalize()
    lz = lx.cross(ly).normalized()
    lx = ly.cross(lz).normalized()
    assert ly.dot(-n_out) > 0.99999 and abs(lx.dot(ly)) < 1e-5 and abs(lz.dot(ly)) < 1e-5

    n_rings = compute_full_chord_rings(p_om, ly)
    max_d = Y_BASE + n_rings * RISE_EXT + 5.0
    p_tip = p_om + max_d * ly
    _, s_tip_cl, vec_tip = closest_spine_s(p_tip)
    r_om_tip, _ = vibrio_radius_and_slope(s_tip_cl)
    assert vec_tip.length <= r_om_tip - 24.0, f"{name} tip exits cytoplasm: {vec_tip.length:.1f} > {r_om_tip-24.0:.1f}"

    m4 = Matrix.Translation(p_om) @ Matrix(((lx.x, ly.x, lz.x, 0), (lx.y, ly.y, lz.y, 0), (lx.z, ly.z, lz.z, 0), (0, 0, 0, 1)))
    q_root = m4.to_quaternion()
    return {
        "name": name, "s_val": s_val, "psi_deg": psi_deg, "psi_rad": psi_rad,
        "n_rings": n_rings, "p_om": p_om, "n_out": n_out,
        "lx": lx, "ly": ly, "lz": lz, "matrix": m4,
        "q_root": q_root, "q_con0": q_root @ Q_TILT_CON,
        "timings": timings, "keep_rim": keep_rim, "speed_scale": float(speed_scale),
        "fluor_only": bool(fluor_only),
    }


site_configs = [
    # Open-cell structural acts (1.0 s MC initiation + real-time assembly & ClpV; 1000x contractions, Site_05 5000x)
    ("Site_01", +540.0,  98.0, {"T_MC0": -730.0, "T_BP0": -705.0, "T_Asm0": -690.0, "Dur_Asm": 660.0, "T_Fire0":   45.0}, 1.0, 1.0, False),
    ("Site_02", -720.0, 216.0, {"T_MC0": -610.0, "T_BP0": -585.0, "T_Asm0": -570.0, "Dur_Asm": 660.0, "T_Fire0":  165.0}, 0.0, 1.0, False),
    ("Site_03", -390.0, 264.0, {"T_MC0": -390.0, "T_BP0": -365.0, "T_Asm0": -350.0, "Dur_Asm": 660.0, "T_Fire0":  392.0}, 1.0, 1.0, False),
    ("Site_04", -640.0, 136.0, {"T_MC0":  125.0, "T_BP0":  150.0, "T_Asm0":  165.0, "Dur_Asm": 690.0, "T_Fire0":  985.0}, 0.0, 1.0, False),
    ("Site_05",  -80.0, 265.0, {"T_MC0":  845.0, "T_BP0":  870.0, "T_Asm0":  885.0, "Dur_Asm": 690.0, "T_Fire0": 1872.0}, 1.0, 1.0, False),
    ("Site_06", +850.0, 102.0, {"T_MC0":  720.0, "T_BP0":  745.0, "T_Asm0":  760.0, "Dur_Asm": 660.0, "T_Fire0": 1662.0}, 1.0, 1.0, False),
    ("Site_07", +580.0, 218.0, {"T_MC0": 1675.0, "T_BP0": 1700.0, "T_Asm0": 1715.0, "Dur_Asm": 680.0, "T_Fire0": 2595.0}, 0.0, 1.0, False),
    ("Site_08", +240.0, 266.0, {"T_MC0": 1307.0, "T_BP0": 1377.0, "T_Asm0": 1427.0, "Dur_Asm": 690.0, "T_Fire0": 2680.0}, 1.0, 1.0, False),
    ("Site_09", -860.0, 142.0, {"T_MC0": 2070.0, "T_BP0": 2095.0, "T_Asm0": 2110.0, "Dur_Asm": 680.0, "T_Fire0": 2880.0}, 0.0, 1.0, False),
    # Full-volume 5-channel fluorescence cycles (Act 8/9/10A: bio 3450..6780)
    ("Site_10", -480.0, 270.0, {"T_MC0":  2865.0, "T_BP0":  2890.0, "T_Asm0":  2905.0, "Dur_Asm": 680.0, "T_Fire0":  4650.0}, 1.0, 1.0, True),
    ("Site_11", +420.0,  90.0, {"T_MC0":  3135.0, "T_BP0":  3160.0, "T_Asm0":  3175.0, "Dur_Asm": 680.0, "T_Fire0":  5250.0}, 1.0, 1.0, True),
    ("Site_12", -120.0, 160.0, {"T_MC0":  3425.0, "T_BP0":  3450.0, "T_Asm0":  3465.0, "Dur_Asm": 680.0, "T_Fire0":  5850.0}, 0.0, 1.0, True),
    ("Site_13", +740.0, 270.0, {"T_MC0":  4535.0, "T_BP0":  4560.0, "T_Asm0":  4575.0, "Dur_Asm": 680.0, "T_Fire0":  6450.0}, 1.0, 1.0, True),
    ("Site_14", -760.0,  90.0, {"T_MC0":  5135.0, "T_BP0":  5160.0, "T_Asm0":  5175.0, "Dur_Asm": 680.0, "T_Fire0":  7150.0}, 1.0, 1.0, True),
    ("Site_15", +160.0,  35.0, {"T_MC0":  5735.0, "T_BP0":  5760.0, "T_Asm0":  5775.0, "Dur_Asm": 680.0, "T_Fire0":  7650.0}, 0.0, 1.0, True),
    # Act 10B WF 20 ms (bio 4535..6390) & Act 10C WF 100 ms (bio 6395..8250)
    ("Site_16", -560.0,  90.0, {"T_MC0":  6335.0, "T_BP0":  6360.0, "T_Asm0":  6375.0, "Dur_Asm": 680.0, "T_Fire0":  8250.0}, 0.0, 1.0, True),
    ("Site_17", +240.0, 270.0, {"T_MC0":  6735.0, "T_BP0":  6760.0, "T_Asm0":  6775.0, "Dur_Asm": 680.0, "T_Fire0":  8650.0}, 0.0, 1.0, True),
    # Act 10D TIRF 100 ms (bio 8255..9360) & Act 10E TIRF 500 ms (bio 9365..10500) — coverslip-proximal sites
    ("Site_18", +420.0, -15.0, {"T_MC0":  7235.0, "T_BP0":  7260.0, "T_Asm0":  7275.0, "Dur_Asm": 680.0, "T_Fire0":  9100.0}, 0.0, 1.0, True),
    ("Site_19", -240.0,  +3.0, {"T_MC0":  7835.0, "T_BP0":  7860.0, "T_Asm0":  7875.0, "Dur_Asm": 680.0, "T_Fire0":  9650.0}, 0.0, 1.0, True),
    ("Site_20", +140.0, -12.0, {"T_MC0":  8250.0, "T_BP0":  8275.0, "T_Asm0":  8290.0, "Dur_Asm": 680.0, "T_Fire0": 10480.0}, 0.0, 1.0, True),
    ("Site_21", -560.0, +14.0, {"T_MC0":  8850.0, "T_BP0":  8875.0, "T_Asm0":  8890.0, "Dur_Asm": 680.0, "T_Fire0": 10700.0}, 0.0, 1.0, True),
    ("Site_22", -180.0,  90.0, {"T_MC0":  9435.0, "T_BP0":  9460.0, "T_Asm0":  9475.0, "Dur_Asm": 680.0, "T_Fire0": 11250.0}, 0.0, 1.0, True),
    ("Site_23", +320.0, 270.0, {"T_MC0":  9985.0, "T_BP0": 10010.0, "T_Asm0": 10025.0, "Dur_Asm": 680.0, "T_Fire0": 11800.0}, 0.0, 1.0, True),
    # Act 11A Confocal Raw (bio 10505..12000)
    ("Site_24", -560.0, 270.0, {"T_MC0": 10485.0, "T_BP0": 10510.0, "T_Asm0": 10525.0, "Dur_Asm": 680.0, "T_Fire0": 12150.0}, 0.0, 1.0, True),
    ("Site_25", +640.0,  42.0, {"T_MC0": 10935.0, "T_BP0": 10960.0, "T_Asm0": 10975.0, "Dur_Asm": 680.0, "T_Fire0": 12650.0}, 0.0, 1.0, True),
    ("Site_26", +120.0,  90.0, {"T_MC0": 11385.0, "T_BP0": 11410.0, "T_Asm0": 11425.0, "Dur_Asm": 680.0, "T_Fire0": 13100.0}, 0.0, 1.0, True),
    # Act 11B Confocal 3D Deconv (bio 12005..13500)
    ("Site_27", -480.0,  90.0, {"T_MC0": 11935.0, "T_BP0": 11960.0, "T_Asm0": 11975.0, "Dur_Asm": 680.0, "T_Fire0": 13650.0}, 0.0, 1.0, True),
    ("Site_28", +520.0, 270.0, {"T_MC0": 12535.0, "T_BP0": 12560.0, "T_Asm0": 12575.0, "Dur_Asm": 680.0, "T_Fire0": 14250.0}, 0.0, 1.0, True),
    ("Site_29", -220.0, 320.0, {"T_MC0": 12985.0, "T_BP0": 13010.0, "T_Asm0": 13025.0, "Dur_Asm": 680.0, "T_Fire0": 14700.0}, 0.0, 1.0, True),
    # Act 12A OMX Raw 3D-SIM (bio 13505..15000)
    ("Site_30", -640.0,  90.0, {"T_MC0": 13485.0, "T_BP0": 13510.0, "T_Asm0": 13525.0, "Dur_Asm": 680.0, "T_Fire0": 15250.0}, 0.0, 1.0, True),
    ("Site_31", +140.0, 270.0, {"T_MC0": 14135.0, "T_BP0": 14160.0, "T_Asm0": 14175.0, "Dur_Asm": 680.0, "T_Fire0": 15890.0}, 0.0, 1.0, True),
    ("Site_32", +720.0,  45.0, {"T_MC0": 14635.0, "T_BP0": 14660.0, "T_Asm0": 14675.0, "Dur_Asm": 680.0, "T_Fire0": 16350.0}, 0.0, 1.0, True),
    # Act 12B OMX 2D-SIM (bio 15005..17250)
    ("Site_33", -160.0,  90.0, {"T_MC0": 14985.0, "T_BP0": 15010.0, "T_Asm0": 15025.0, "Dur_Asm": 680.0, "T_Fire0": 16650.0}, 0.0, 1.0, True),
    ("Site_34", -560.0,   0.0, {"T_MC0": 15435.0, "T_BP0": 15460.0, "T_Asm0": 15475.0, "Dur_Asm": 680.0, "T_Fire0": 17150.0}, 0.0, 1.0, True),
    ("Site_35", +540.0, 270.0, {"T_MC0": 15785.0, "T_BP0": 15810.0, "T_Asm0": 15825.0, "Dur_Asm": 680.0, "T_Fire0": 17750.0}, 0.0, 1.0, True),
    ("Site_36", -760.0, 135.0, {"T_MC0": 16235.0, "T_BP0": 16260.0, "T_Asm0": 16275.0, "Dur_Asm": 680.0, "T_Fire0": 18050.0}, 0.0, 1.0, True),
    # Act 12C & 12D OMX 3D-SIM Mid (17255..18390) & Z-MIP (18395..19530)
    ("Site_37", +100.0, 270.0, {"T_MC0": 16535.0, "T_BP0": 16560.0, "T_Asm0": 16575.0, "Dur_Asm": 680.0, "T_Fire0": 18500.0}, 0.0, 1.0, True),
    ("Site_38", -480.0,  90.0, {"T_MC0": 17435.0, "T_BP0": 17460.0, "T_Asm0": 17475.0, "Dur_Asm": 680.0, "T_Fire0": 19150.0}, 0.0, 1.0, True),
    ("Site_39", +580.0, 180.0, {"T_MC0": 17835.0, "T_BP0": 17860.0, "T_Asm0": 17875.0, "Dur_Asm": 680.0, "T_Fire0": 19650.0}, 0.0, 1.0, True),
    ("Site_40", -320.0, 315.0, {"T_MC0": 18235.0, "T_BP0": 18260.0, "T_Asm0": 18275.0, "Dur_Asm": 680.0, "T_Fire0": 20050.0}, 0.0, 1.0, True),
    ("Site_41", +760.0,  90.0, {"T_MC0": 18405.0, "T_BP0": 18430.0, "T_Asm0": 18445.0, "Dur_Asm": 680.0, "T_Fire0": 20300.0}, 0.0, 1.0, True),
    ("Site_42", -120.0, 270.0, {"T_MC0": 19035.0, "T_BP0": 19060.0, "T_Asm0": 19075.0, "Dur_Asm": 680.0, "T_Fire0": 20800.0}, 0.0, 1.0, True),
    # Act 13A & 13B 2D TIRF-SIM (bio 19535..21780) — coverslip-proximal TssM/G/B/ClpV + far-wall sheath tip
    ("Site_43", -440.0,  +2.0, {"T_MC0": 19380.0, "T_BP0": 19405.0, "T_Asm0": 19420.0, "Dur_Asm": 680.0, "T_Fire0": 20450.0}, 0.0, 1.0, True),
    ("Site_44", +220.0, -14.0, {"T_MC0": 19790.0, "T_BP0": 19815.0, "T_Asm0": 19830.0, "Dur_Asm": 680.0, "T_Fire0": 21150.0}, 0.0, 1.0, True),
    ("Site_45", -120.0, +12.0, {"T_MC0": 20290.0, "T_BP0": 20315.0, "T_Asm0": 20330.0, "Dur_Asm": 680.0, "T_Fire0": 21950.0}, 0.0, 1.0, True),
    ("Site_46", +520.0,  -4.0, {"T_MC0": 20690.0, "T_BP0": 20715.0, "T_Asm0": 20730.0, "Dur_Asm": 680.0, "T_Fire0": 22450.0}, 0.0, 1.0, True),
    ("Site_47", -640.0, 180.0, {"T_MC0": 20940.0, "T_BP0": 20965.0, "T_Asm0": 20980.0, "Dur_Asm": 680.0, "T_Fire0": 22700.0}, 0.0, 1.0, True),
]
all_sites = [build_site_dict(*cfg) for cfg in site_configs]
open_sites = [st for st in all_sites if not st["fluor_only"]]
blender_sites = [st for st in all_sites if st["timings"]["T_MC0"] <= 5800.0]

MODALITY_WINDOWS = [
    {"name": "Act8_LargeFade", "f_start": 3726, "f_end": 3770},
    {"name": "Act9_LargeWF", "f_start": 3771, "f_end": 3860},
    {"name": "Act9_Shrink", "f_start": 3861, "f_end": 3890},
    {"name": "Act10A_Unpix", "f_start": 3891, "f_end": 4235},
    {"name": "Act10B_PixRamp", "f_start": 4236, "f_end": 4250},
    {"name": "Act10B_WF20", "f_start": 4251, "f_end": 4622},
    {"name": "Act10C_WF100", "f_start": 4623, "f_end": 4994},
    {"name": "Act10D_TIRF100", "f_start": 4995, "f_end": 5216},
    {"name": "Act10E_TIRF500", "f_start": 5217, "f_end": 5444},
    {"name": "Act11A_ConfRaw", "f_start": 5445, "f_end": 5744},
    {"name": "Act11B_ConfDec", "f_start": 5745, "f_end": 6044},
    {"name": "Act12A_OMXRaw", "f_start": 6045, "f_end": 6344},
    {"name": "Act12B_2DSIM", "f_start": 6345, "f_end": 6794},
    {"name": "Act12C_3DMid", "f_start": 6795, "f_end": 7022},
    {"name": "Act12D_3DMIP", "f_start": 7023, "f_end": 7250},
    {"name": "Act13A_TIRFSIM25", "f_start": 7251, "f_end": 7472},
    {"name": "Act13B_TIRFSIM100", "f_start": 7473, "f_end": 7700},
]

# Verify >= 2 assembled in-focus mid-plane (or coverslip-proximal for TIRF) TssM foci & 3-6 active sites
y_glass_ref = -(R_OM_MID + 5.0)
for w in MODALITY_WINDOWS:
    if w["name"] in ("Act10B_PixRamp", "Act9_Shrink"):
        continue
    acts = []
    infocs = []
    tirfs = []
    for f_chk in range(w["f_start"], w["f_end"] + 1, 6):
        b_chk, _ = eval_bio_clock(f_chk)
        acts.append(sum(1 for st in all_sites if st["timings"]["T_MC0"] <= b_chk <= st["timings"]["T_Fire0"] + 635.0))
        infocs.append(sum(1 for st in all_sites if abs(st["p_om"].y) <= 35.0 and st["timings"]["T_MC0"] <= b_chk <= st["timings"]["T_Fire0"] + 30.0))
        tirfs.append(sum(1 for st in all_sites if ((st["p_om"] + IM_DEPTH * st["ly"]).y - y_glass_ref) <= 85.0 and st["timings"]["T_MC0"] <= b_chk <= st["timings"]["T_Fire0"] + 30.0))
    assert min(acts) >= 3 and max(acts) <= 6, f"{w['name']} active out of [3..6]: {min(acts)}..{max(acts)}"
    if "TIRF" in w["name"]:
        min_req = 1 if w["name"] == "Act13A_TIRFSIM25" else 2
        assert min(tirfs) >= min_req, f"{w['name']} coverslip TssM < {min_req}: {min(tirfs)}..{max(tirfs)}"
    else:
        assert min(infocs) >= 2, f"{w['name']} in-focus mid-plane TssM < 2: {min(infocs)}..{max(infocs)}"

timeline_payload = {
    "fps": 30,
    "total_frames": TOTAL_FRAMES,
    "eevee_end_frame": EEVEE_END_FRAME,
    "sim_bake_end": SIM_BAKE_END,
    "bio_clock_ramps": [list(r) for r in ((450.0, 30.0, -0.8), (735.0, 30.0, +0.8), (2085.0, 20.0, -0.8), (2200.0, 20.0, +0.8), (3950.0, 300.0, +4.0))],
    "pools": {
        "TssBC": 15500,
        "ClpV_hex": 527,
        "TssM": 1905,
        "TssG": 154,
        "TssA_dod": 38,
        "Hcp_hex": 2320,
        "VgrG": 96,
        "TagX": 340,
    },
    "modality_windows": MODALITY_WINDOWS,
    "sites": [
        {
            "name": st["name"],
            "s_val": float(st["s_val"]),
            "psi_deg": float(st["psi_deg"]),
            "psi_rad": float(st["psi_rad"]),
            "n_rings": int(st["n_rings"]),
            "p_om": [float(v) for v in st["p_om"]],
            "lx": [float(v) for v in st["lx"]],
            "ly": [float(v) for v in st["ly"]],
            "lz": [float(v) for v in st["lz"]],
            "T_MC0": float(st["timings"]["T_MC0"]),
            "Dur_MC": 45.0 if st["name"] == "Site_08" else 15.0,
            "T_BP0": float(st["timings"]["T_BP0"]),
            "T_Asm0": float(st["timings"]["T_Asm0"]),
            "Dur_Asm": float(st["timings"]["Dur_Asm"]),
            "T_Fire0": float(st["timings"]["T_Fire0"]),
            "keep_rim": float(st["keep_rim"]),
            "speed_scale": float(st["speed_scale"]),
            "fluor_only": bool(st["fluor_only"]),
        }
        for st in all_sites
    ],
}
with open(TIMELINE_JSON, "w") as _ft:
    json.dump(timeline_payload, _ft, indent=2)
print(f"SAVED {TIMELINE_JSON}: {len(all_sites)} sites ({len(blender_sites)} in Blender)")
if os.environ.get("T6SS_TIMELINE_ONLY", "0") == "1":
    raise SystemExit(0)

p_pole_om, T_pole, _, _ = spine_frame(-L_HALF)
u_out = (-T_pole).normalized()

mat_om = make_bilayer_membrane_material("Mat_Outer_Membrane", 0.0, OM_THICK, "#6E7B8B", "#B0B8C2", "#5A6675", phase_contrast_rim=True)
mat_flagellum_om = make_bilayer_membrane_material("Mat_Flagellum_Collar_OM", 0.0, OM_THICK, "#6E7B8B", "#B0B8C2", "#5A6675", phase_contrast_rim=False)
mat_im = make_bilayer_membrane_material("Mat_Inner_Membrane", IM_DEPTH, 6.0, "#B86B52", "#D8B888", "#9E4B40", phase_contrast_rim=False)
mat_pg = make_pg_mesh_mat()
mat_lining = make_pbr_mat("Mat_Cytoplasm_Lining", "#120F15", roughness=0.88)
_site08_win_ctr = tuple(all_sites[7]["p_om"] + 16.0 * all_sites[7]["ly"])
for _mat_win in (mat_om, mat_im, mat_lining):
    _wire_site08_transparency_window(_mat_win, _site08_win_ctr, r_inner=78.0, r_outer=112.0, min_alpha=0.28)
for _mat_liner in (mat_im, mat_lining):
    if _mat_liner.node_tree and _mat_liner.node_tree.nodes.get("Dark_Cytosol_Mix") is not None:
        _nt_l = _mat_liner.node_tree
        _val_l = _nt_l.nodes.new("ShaderNodeValue")
        _val_l.name = "Act8_Liner_Fade"
        for _f_l, _v_l in ((1, 0.0), (3365, 0.0), (3420, 1.0), (TOTAL_FRAMES, 1.0)):
            _val_l.outputs[0].default_value = _v_l
            _val_l.outputs[0].keyframe_insert(data_path="default_value", frame=_f_l)
        if _nt_l.animation_data and _nt_l.animation_data.action:
            for _ly in _nt_l.animation_data.action.layers:
                for _st in _ly.strips:
                    for _cb in _st.channelbags:
                        for _fc in _cb.fcurves:
                            for _kp in _fc.keyframe_points:
                                _kp.interpolation = "BEZIER"
                                _kp.handle_left_type = "AUTO_CLAMPED"
                                _kp.handle_right_type = "AUTO_CLAMPED"
                            _fc.update()
        _nt_l.links.new(_val_l.outputs[0], _nt_l.nodes["Dark_Cytosol_Mix"].inputs["Fac"])
mat_lpp = make_pbr_mat("Mat_Lpp_Lipoprotein", "#D4A359", roughness=0.40, subsurface=0.08, backface_cull=True)


def make_vibrio_shell(name, depth_inward, n_s=116, n_circ=72):
    bm = bmesh.new()
    c0, T0, _, _ = spine_frame(-L_HALF)
    vp0 = bm.verts.new(c0 + depth_inward * T0)
    rings = []
    for j in range(1, n_s):
        s_val = -L_HALF * math.cos(math.pi * j / n_s)
        ring = []
        for k in range(n_circ):
            psi = 2.0 * math.pi * k / n_circ
            pt, _ = vibrio_surface_point_normal(s_val, psi, depth_inward=depth_inward)
            ring.append(bm.verts.new(pt))
        rings.append(ring)
    c1, T1, _, _ = spine_frame(+L_HALF)
    vp1 = bm.verts.new(c1 - depth_inward * T1)

    for k in range(n_circ):
        bm.faces.new((vp0, rings[0][k], rings[0][(k + 1) % n_circ]))
    for idx in range(len(rings) - 1):
        ra, rb = rings[idx], rings[idx + 1]
        for k in range(n_circ):
            k1 = (k + 1) % n_circ
            bm.faces.new((ra[k], rb[k], rb[k1], ra[k1]))
    for k in range(n_circ):
        bm.faces.new((rings[-1][k], vp1, rings[-1][(k + 1) % n_circ]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        f.smooth = True
    mesh = bpy.data.meshes.new(name + "_RawMesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    cols["Cell_Envelope"].objects.link(obj)
    return obj


def make_pole_to_pole_cutter(name="Cutaway_PoleToPole"):
    """Live 3D visibility slice box: local y=0 is the slice plane (deletes local y<0, keeps local y>=0)."""
    bm = bmesh.new()
    verts = [
        bm.verts.new((-2600.0, -2600.0, -2600.0)), bm.verts.new((2600.0, -2600.0, -2600.0)),
        bm.verts.new((2600.0, -2600.0,  2600.0)), bm.verts.new((-2600.0, -2600.0,  2600.0)),
        bm.verts.new((-2600.0,     0.0, -2600.0)), bm.verts.new((2600.0,     0.0, -2600.0)),
        bm.verts.new((2600.0,     0.0,  2600.0)), bm.verts.new((-2600.0,     0.0,  2600.0)),
    ]
    faces = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    for f in faces:
        bm.faces.new([verts[i] for i in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    cols["Cutters"].objects.link(obj)
    obj.display_type = "WIRE"
    obj.hide_viewport = True
    obj.hide_render = True
    # Open cell cleanly at f=240..365, hold sliced through open-cell T6SS acts, then close at f=3380..3620
    for f, v in ((1, -460.0), (240, -460.0), (365, 0.0), (3380, 0.0), (3620, -460.0), (TOTAL_FRAMES, -460.0)):
        obj.location.y = v
        obj.keyframe_insert(data_path="location", index=1, frame=f)
    set_smooth_clamped_handles(obj)
    return obj


def make_portal_cutter(name, portals):
    bm = bmesh.new()
    for p_ctr, axis_out, rad, d_center, depth in portals:
        rot = axis_out.normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()
        m = Matrix.Translation(p_ctr - d_center * axis_out.normalized()) @ rot
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=28, radius1=rad, radius2=rad, depth=depth, matrix=m)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    cols["Cutters"].objects.link(obj)
    obj.hide_viewport = True
    obj.hide_render = True
    return obj


cut_pole_to_pole = make_pole_to_pole_cutter()
set_master_cutter(cut_pole_to_pole)
if "NG_Live_Slice_Depth" in bpy.data.node_groups:
    _sl_tc = bpy.data.node_groups["NG_Live_Slice_Depth"].nodes.get("Slice_TexCoord")
    if _sl_tc is not None:
        _sl_tc.object = cut_pole_to_pole

motor_info = build_vibrio_polar_flagellar_motor(
    scene, cols["Flagellum_Polar"], cols["Cutters"],
    p_pole_om, u_out, mol["Mol_LPS_Chain"], mat_flagellum_om,
    total_frames=TOTAL_FRAMES, cut_start=240, cut_end=365,
    cutaway_obj=cut_pole_to_pole,
)
_fl_lps_obj = bpy.data.objects.get("Flagellum_Sheath_LPS")
if _fl_lps_obj is not None:
    _fl_lps_obj.visible_shadow = False
pr = motor_info.get("portal_radii", {"OM": 14.5, "PG": 12.5, "IM": 11.0, "CYTO": 11.0})
cut_om_portal = make_portal_cutter("Cutaway_OM_Portal", [(p_pole_om, u_out, pr["OM"], 4.0, 26.0)])
cut_im_portal = make_portal_cutter("Cutaway_IM_Portal", [(p_pole_om, u_out, pr["IM"], 30.5, 22.0)])
cut_cyto_portal = make_portal_cutter("Cutaway_Cyto_Portal", [(p_pole_om, u_out, pr["CYTO"], 34.0, 22.0)])

shell_defs = [
    ("Outer_Membrane",        0.0,        OM_THICK, mat_om,     cut_om_portal),
    ("Inner_Plasma_Membrane", IM_DEPTH,   6.0,      mat_im,     cut_im_portal),
    ("Cytoplasmic_Lining",    CYTO_DEPTH, 1.5,      mat_lining, cut_cyto_portal),
]
def _set_constant_fcurves(ob):
    if not ob.animation_data or not ob.animation_data.action:
        return
    for ly in ob.animation_data.action.layers:
        for st in ly.strips:
            for cb in st.channelbags:
                for fc in cb.fcurves:
                    if ("hide_viewport" in fc.data_path) or ("hide_render" in fc.data_path) or ("modifiers" in fc.data_path):
                        for kp in fc.keyframe_points:
                            kp.interpolation = "CONSTANT"
                        fc.update()


def _keyframe_const_vis(ob, vis_pairs):
    for f, hv in vis_pairs:
        ob.hide_viewport = hv
        ob.hide_render = hv
        ob.keyframe_insert(data_path="hide_viewport", frame=f)
        ob.keyframe_insert(data_path="hide_render", frame=f)
    _set_constant_fcurves(ob)


shell_objs = []
for name, depth_in, thick, mat, portal_obj in shell_defs:
    obj = make_vibrio_shell(name, depth_inward=depth_in)
    obj.data.materials.append(mat)
    sol = obj.modifiers.new("Shell", "SOLIDIFY")
    sol.thickness = thick
    sol.offset = -1.0
    sol.use_even_offset = True
    sol.use_rim = True
    bp = obj.modifiers.new("Portals", "BOOLEAN")
    bp.operation = "DIFFERENCE"
    bp.object = portal_obj
    bp.solver = "MANIFOLD"
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    baked_me = bpy.data.meshes.new_from_object(obj.evaluated_get(dg))
    baked_me.name = name + "_Mesh"
    baked_me.materials.clear()
    baked_me.materials.append(mat)
    for p in baked_me.polygons:
        p.use_smooth = True
        p.material_index = 0
    old_me = obj.data
    obj.modifiers.clear()
    obj.data = baked_me
    bpy.data.meshes.remove(old_me)

    bm_mod = obj.modifiers.new("Cutaway", "BOOLEAN")
    bm_mod.operation = "DIFFERENCE"
    bm_mod.object = cut_pole_to_pole
    bm_mod.solver = "EXACT" if name == "Cytoplasmic_Lining" else "MANIFOLD"
    tri = obj.modifiers.new("TriangulateRim", "TRIANGULATE")
    tri.ngon_method = "CLIP"
    tri.min_vertices = 5
    es = obj.modifiers.new("CrispEdge", "EDGE_SPLIT")
    es.split_angle = math.radians(38.0)
    shell_objs.append(obj)

# True 3D Open-Pore Circumferential Glycan + Peptide Cross-Bridge Peptidoglycan Meshwork (uniform 5.5 nm pole-to-pole!)
from patch_pg_and_cyto import (  # noqa: E402
    build_gn_pg_site08_cleavage_points,
    build_uniform_lpp_tethers_mesh,
    build_uniform_pg_mesh,
)
import gn_builders as _gb  # noqa: E402

p_pg_8, _ = vibrio_surface_point_normal(+240.0, math.radians(266.0), depth_inward=PG_DEPTH)
p_pole_pg = p_pole_om + PG_DEPTH * T_pole
open_static_sites = [st for st in open_sites if st["name"] != "Site_08"]
pg_excl = [(p_pole_pg, pr["PG"] + 4.0)] + [(st["p_om"], 17.0) for st in open_static_sites]
m_pg = build_uniform_pg_mesh(_gb, spacing_nm=5.5, exclude_spheres=pg_excl, mesh_name="Peptidoglycan_Sacculus_WireMesh")
o_pg = bpy.data.objects.new("Peptidoglycan_Sacculus", m_pg)
cols["Cell_Envelope"].objects.link(o_pg)
o_pg.modifiers.new("PG_Site08_Cleavage_GN", "NODES").node_group = build_gn_pg_site08_cleavage_points(_gb, tuple(p_pg_8))
o_pg.modifiers.new("PG_Network_GN", "NODES").node_group = build_gn_porous_pg_sacculus(mat_pg)

# Braun's Lpp lipoprotein tethers bridging 3D PG <-> OM inner leaflet continuously around poles + live MANIFOLD slice
lpp_excl = [(p_pole_pg, 26.0)] + [(st["p_om"], 24.0) for st in open_sites]
m_lpp = build_uniform_lpp_tethers_mesh(_gb, exclude_spheres=lpp_excl, cut_front_half=False, mesh_name="Lpp_Lipoprotein_Tethers_Mesh")
o_lpp = bpy.data.objects.new("Lpp_Lipoprotein_Tethers", m_lpp)
o_lpp.data.materials.append(mat_lpp)
cols["Cell_Envelope"].objects.link(o_lpp)
ng_sl_lpp = bpy.data.node_groups.get("NG_Live_Slice_Depth")
if ng_sl_lpp is not None and mat_lpp.node_tree is not None:
    nt_l = mat_lpp.node_tree
    bsdf_l = nt_l.nodes.get("Principled BSDF")
    if bsdf_l is not None and "Alpha" in bsdf_l.inputs:
        grp_sl_l = nt_l.nodes.new("ShaderNodeGroup")
        grp_sl_l.node_tree = ng_sl_lpp
        nt_l.links.new(grp_sl_l.outputs["Hard_Clip_Alpha"], bsdf_l.inputs["Alpha"])
        mat_lpp.surface_render_method = "DITHERED"
        mat_lpp.use_backface_culling = False


# =========================================================================
# 3. Point Cloud Helpers & Surface / Envelope Proteins (OM Porins, LPS, IM Transporters & F1Fo ATP Synthases)
# =========================================================================
def make_point_cloud_obj(name, points, attrs, col):
    m = bpy.data.meshes.new(name + "_Mesh")
    m.from_pydata(points, [], [])
    for aname, (dtype, vals) in attrs.items():
        at = m.attributes.new(aname, dtype, "POINT")
        if dtype == "FLOAT_VECTOR":
            at.data.foreach_set("vector", np.asarray(vals, dtype=np.float32).ravel())
        elif dtype == "FLOAT":
            at.data.foreach_set("value", np.asarray(vals, dtype=np.float32))
        elif dtype == "QUATERNION":
            flat = []
            for q in vals:
                flat.extend((float(q.w), float(q.x), float(q.y), float(q.z)))
            at.data.foreach_set("value", np.asarray(flat, dtype=np.float32))
    obj = bpy.data.objects.new(name, m)
    col.objects.link(obj)
    return obj


def rand_unit_vec():
    v = Vector((rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)))
    return v.normalized() if v.length > 1e-4 else Vector((1.0, 0.0, 0.0))


def sample_membrane_surface(count, depth_inward=0.0, bias_silhouette=False, min_pole_dist=22.0, align_inward=False):
    pts, quats, in_vecs, s_list, psi_list = [], [], [], [], []
    tries = 0
    while len(pts) < count and tries < count * 50:
        tries += 1
        s = rng.uniform(-L_HALF + 16.0, L_HALF - 16.0)
        r_om, dr_ds = vibrio_radius_and_slope(s)
        w_area = (r_om / R_OM_MID) * math.sqrt(1.0 + dr_ds * dr_ds)
        if rng.random() > min(1.0, w_area):
            continue
        if bias_silhouette and rng.random() < 0.34:
            psi = math.radians(rng.uniform(76.0, 114.0)) if rng.random() < 0.5 else math.radians(rng.uniform(246.0, 284.0))
        else:
            psi = rng.uniform(0.0, 2.0 * math.pi)
        pt, n_out = vibrio_surface_point_normal(s, psi, depth_inward=depth_inward)
        if (pt - p_pole_om).length < min_pole_dist or any((pt - st["p_om"]).length < 18.0 for st in open_sites):
            continue
        pts.append(tuple(pt))
        s_list.append(float(s))
        psi_list.append(float(psi))
        axis_ref = (-n_out) if align_inward else n_out
        in_vecs.append(tuple(axis_ref))
        q_n = axis_ref.to_track_quat("Y", "Z")
        tilt = Quaternion(rand_unit_vec(), rng.uniform(-0.14, 0.14)) if not align_inward else Quaternion((1, 0, 0, 0))
        spin = Quaternion(axis_ref, rng.uniform(0.0, 2.0 * math.pi))
        quats.append(spin @ tilt @ q_n)
    return pts, quats, in_vecs, s_list, psi_list


# Membrane-embedded envelope proteins with lateral 2D Simulation Zone diffusion (100x step slowdown)
_, _, _, ompu_s0, ompu_psi0 = sample_membrane_surface(820, depth_inward=0.5 * OM_THICK, bias_silhouette=False, min_pole_dist=25.0)
ompu_spin0 = [rng.uniform(0.0, 2.0 * math.pi) for _ in ompu_s0]
ompu_pts = [tuple(vibrio_surface_point_normal(s, p, depth_inward=0.5 * OM_THICK)[0]) for s, p in zip(ompu_s0, ompu_psi0)]
ompu_obj = make_point_cloud_obj("OM_OmpU_Porins", ompu_pts, {
    "s0": ("FLOAT", ompu_s0), "psi0": ("FLOAT", ompu_psi0), "spin0": ("FLOAT", ompu_spin0),
}, cols["Cell_Envelope"])
ompu_obj.modifiers.new("OmpU_GN", "NODES").node_group = build_gn_membrane_pool_diffusion(
    mol["Mol_OmpU_Trimer"], name_suffix="OmpU_Porin", sigma_s=0.12, sigma_psi=0.00028,
    depth_inward=0.5 * OM_THICK, align_inward=False, spin_speed=0.0, seed_offset=11.1,
)
ompu_obj.visible_shadow = False

lps_pts, lps_quats, _, _, _ = sample_membrane_surface(4600, depth_inward=0.2, bias_silhouette=True, min_pole_dist=18.5)
lps_obj = make_point_cloud_obj("OM_LPS_O_Antigen_Layer", lps_pts, {"quat_surf": ("QUATERNION", lps_quats)}, cols["Cell_Envelope"])
lps_obj.modifiers.new("LPS_GN", "NODES").node_group = build_gn_flexible_lps(mol["Mol_LPS_Chain"], sway_amp=14.0)
lps_obj.visible_shadow = False

_, _, _, imtr_s0, imtr_psi0 = sample_membrane_surface(420, depth_inward=IM_DEPTH + 3.0, min_pole_dist=36.0, align_inward=True)
imtr_spin0 = [rng.uniform(0.0, 2.0 * math.pi) for _ in imtr_s0]
im_tr_pts = [tuple(vibrio_surface_point_normal(s, p, depth_inward=IM_DEPTH + 3.0)[0]) for s, p in zip(imtr_s0, imtr_psi0)]
im_tr_obj = make_point_cloud_obj("IM_Integral_Transporters", im_tr_pts, {
    "s0": ("FLOAT", imtr_s0), "psi0": ("FLOAT", imtr_psi0), "spin0": ("FLOAT", imtr_spin0),
}, cols["Cell_Envelope"])
im_tr_obj.modifiers.new("IM_Tr_GN", "NODES").node_group = build_gn_membrane_pool_diffusion(
    mol["Mol_IM_Transporter"], name_suffix="IM_Transporter", sigma_s=0.82, sigma_psi=0.0021,
    depth_inward=IM_DEPTH + 3.0, align_inward=True, spin_speed=0.0, seed_offset=13.7,
)
im_tr_obj.visible_shadow = False

_, _, _, atp_s0, atp_psi0 = sample_membrane_surface(55, depth_inward=IM_DEPTH + 3.0, min_pole_dist=42.0, align_inward=True)
atp_spin0 = [rng.uniform(0.0, 2.0 * math.pi) for _ in atp_s0]
atp_pts = [tuple(vibrio_surface_point_normal(s, p, depth_inward=IM_DEPTH + 3.0)[0]) for s, p in zip(atp_s0, atp_psi0)]
atp_obj = make_point_cloud_obj("IM_ATP_Synthase_F1Fo", atp_pts, {
    "s0": ("FLOAT", atp_s0), "psi0": ("FLOAT", atp_psi0), "spin0": ("FLOAT", atp_spin0),
}, cols["Cell_Envelope"])
atp_obj.modifiers.new("IM_ATP_GN", "NODES").node_group = build_gn_membrane_pool_diffusion(
    mol["Mol_ATP_Synthase_F1Fo"], name_suffix="IM_ATP_Synthase", sigma_s=0.52, sigma_psi=0.00134,
    depth_inward=IM_DEPTH + 3.0, align_inward=True, spin_speed=0.14, seed_offset=15.3,
)
atp_obj.visible_shadow = False


def sample_3d_cyto(count, margin_r=40.0):
    """Uniform 3D volumetric sampling throughout the polar-confined cryo-ET cytoplasm (~0.94 um^3)."""
    pts = []
    tries = 0
    m_ax = 62.0 if margin_r >= 44.0 else 58.0
    m_rad = 52.0 if margin_r >= 44.0 else 48.0
    r_ref = R_OM_MID - m_rad
    s_lo = -(L_HALF - m_ax - 2.0)
    s_hi = +(L_HALF - m_ax - 2.0)
    while len(pts) < count and tries < count * 80:
        tries += 1
        s = rng.uniform(s_lo, s_hi)
        u_c = max(-0.992, min(0.992, s / max(1.0, L_HALF - m_ax)))
        r_max = r_ref * math.sqrt(max(1e-4, 1.0 - u_c ** 4)) * (1.0 - 0.08 * u_c * u_c)
        if r_max < 12.0:
            continue
        if rng.random() > (r_max / r_ref) ** 2:
            continue
        c, _, N, B_front = spine_frame(s)
        psi = rng.uniform(0.0, 2.0 * math.pi)
        rad = math.sqrt(rng.random()) * r_max
        pt = c + rad * (math.cos(psi) * B_front + math.sin(psi) * N)
        if (pt - p_pole_om).length < 62.0:
            continue
        pts.append(tuple(pt))
    return pts


# Ribosomes: D ~ 0.04 um^2/s -> 100x step slowdown = 0.52 nm/f, 1,000x rot slowdown = 0.022 rad/f
ribo_pts = sample_3d_cyto(1800, margin_r=44.0)
ribo_quats = [Quaternion(rand_unit_vec(), rng.uniform(0.0, 6.283)) for _ in ribo_pts]
ribo_obj = make_point_cloud_obj("Ribosomes_70S", ribo_pts, {"quat_init": ("QUATERNION", ribo_quats)}, cols["Cell_Interior"])
ribo_obj.modifiers.new("Ribo_Diff", "NODES").node_group = build_gn_cytoplasmic_diffusion(mol["Mol_Ribosome_70S"], sigma_1d_nm=0.52, sigma_rot_rad=0.022, margin=44.0)

# Whole-cell conserved protein pools (Pool + Cycling == Exact Total on every frame 1..TOTAL_FRAMES)
_, _, _, mc_s0, mc_psi0 = sample_membrane_surface(1905, depth_inward=0.0, bias_silhouette=False, min_pole_dist=28.0)
mc_spin0 = [rng.uniform(0.0, 2.0 * math.pi) for _ in mc_s0]
mc_pool_pts = [tuple(vibrio_surface_point_normal(s, p, 0.0)[0]) for s, p in zip(mc_s0, mc_psi0)]
o_mc_pool = make_point_cloud_obj("Pool_TssJLM_Membrane", mc_pool_pts, {
    "s0": ("FLOAT", mc_s0), "psi0": ("FLOAT", mc_psi0), "spin0": ("FLOAT", mc_spin0),
}, cols["T6SS_Pools"])
o_mc_pool.modifiers.new("MC_Pool_GN", "NODES").node_group = build_gn_membrane_pool_diffusion(
    mol["Mol_TssJLM_Monomer"], name_suffix="TssJLM", sigma_s=0.58, sigma_psi=0.00148, depth_inward=0.0, align_inward=True, seed_offset=17.5
)
o_mc_pool.visible_shadow = False

_, _, _, tx_s0, tx_psi0 = sample_membrane_surface(340, depth_inward=0.0, bias_silhouette=False, min_pole_dist=28.0)
tx_spin0 = [rng.uniform(0.0, 2.0 * math.pi) for _ in tx_s0]
tx_pool_pts = [tuple(vibrio_surface_point_normal(s, p, 0.0)[0]) for s, p in zip(tx_s0, tx_psi0)]
o_tx_pool = make_point_cloud_obj("Pool_TagX_IM", tx_pool_pts, {
    "s0": ("FLOAT", tx_s0), "psi0": ("FLOAT", tx_psi0), "spin0": ("FLOAT", tx_spin0),
}, cols["T6SS_Pools"])
o_tx_pool.modifiers.new("TagX_Pool_GN", "NODES").node_group = build_gn_membrane_pool_diffusion(
    mol["Mol_TagX"], name_suffix="TagX", sigma_s=0.72, sigma_psi=0.00175, depth_inward=0.0, align_inward=True, seed_offset=23.9
)
o_tx_pool.visible_shadow = False

# Uniformly scaled: D_T(MW) for tagged proteins/oligomers, 100x step slowdown (10,000x in D), 1,000x rotational slowdown
pool_specs = [
    ("Pool_TssBC_Diffusing",  "Mol_TssBC",           15500, 5.03, 0.300),  # ~98 kDa  (D~3.80 um^2/s)
    ("Pool_Hcp_Diffusing",    "Mol_Hcp_Hexamer",      2320, 4.80, 0.254),  # 113.3 kDa (D~3.45 um^2/s)
    ("Pool_ClpV_Diffusing",   "Mol_ClpV_Hexamer",      527, 2.83, 0.082),  # ~732 kDa (D~1.20 um^2/s)
    ("Pool_Baseplate_Wedges", "Mol_Baseplate_Wedge",   154, 3.16, 0.100),  # ~500 kDa (D~1.50 um^2/s)
    ("Pool_VgrG_Diffusing",   "Mol_VgrG_PAAR",          96, 3.96, 0.168),  # 225.4 kDa (D~2.35 um^2/s)
    ("Pool_TssA_Diffusing",   "Mol_TssA_Cap",           38, 2.77, 0.098),  # ~790 kDa (D~1.15 um^2/s)
]
pool_objs = {}
for pname, mol_key, count, sig_t, sig_r in pool_specs:
    p_pts = sample_3d_cyto(count, margin_r=40.0)
    p_quats = [Quaternion(rand_unit_vec(), rng.uniform(0.0, 6.283)) for _ in p_pts]
    p_obj = make_point_cloud_obj(pname, p_pts, {"quat_init": ("QUATERNION", p_quats)}, cols["T6SS_Pools"])
    p_obj.modifiers.new("Diff_GN", "NODES").node_group = build_gn_cytoplasmic_diffusion(mol[mol_key], sigma_1d_nm=sig_t, sigma_rot_rad=sig_r, margin=40.0)
    p_obj.visible_shadow = False
    pool_objs[pname] = p_obj

# =========================================================================
# 5. Dynamic 3D-Oriented T6SS Events (Site_01..15 in Blender + 47 sites in v4_scene_timeline.json)
# =========================================================================
gn_mc = build_gn_mc_event(mol["Mol_Active_TssJLM_Protomer"], mol["Mol_TssJLM_Protomer"])
gn_tx = build_gn_tagx_event(mol["Mol_Active_TagX"], mol["Mol_TagX"])
gn_bp = build_gn_bp_event(mol["Mol_Active_Baseplate_Wedge"], mol["Mol_Baseplate_Wedge"])
gn_sh = build_gn_sheath_event(
    mol["Mol_Active_TssBC"], mol["Mol_Active_TssBC_DarkGreen"],
    mol["Mol_Active_TssBC_Con"], mol["Mol_Active_TssBC_Con_DarkGreen"],
    mol["Mol_TssBC_Con"], mol["Mol_TssBC_Con_DarkGreen"],
    RISE_EXT, RISE_CON, r_ext_nm=R_EXT_NM, r_con_nm=R_CON_NM, y_base=Y_BASE,
)
gn_ta = build_gn_tssa_event(mol["Mol_Active_TssA_Cap"], mol["Mol_TssA_Cap"], RISE_EXT, y_base=Y_BASE)
gn_cv = build_gn_clpv_event(mol["Mol_Active_ClpV_Hexamer"], mol["Mol_ClpV_Hexamer"])
gn_hcp = build_gn_hcp_event(mol["Mol_Active_Hcp_Hexamer"], mol["Mol_Hcp_Hexamer"], RISE_EXT, RISE_CON)
gn_sp = build_gn_spike_event(mol["Mol_Active_VgrG_PAAR"], mol["Mol_VgrG_PAAR"], RISE_EXT, RISE_CON)

# Act 4 TagX-like IM-anchored PG hydrolase at Site_08 (2 molecules cleaving ~23 nm PG portal)
_s8 = all_sites[7]
_tx_pts = [tuple(_s8["p_om"]), tuple(_s8["p_om"])]
_o_tx8 = make_point_cloud_obj("T6SS_Site_08_TagX", _tx_pts, {
    "s_site": ("FLOAT", [float(_s8["s_val"]), float(_s8["s_val"])]),
    "psi_site": ("FLOAT", [float(_s8["psi_rad"]), float(_s8["psi_rad"])]),
    "ang0": ("FLOAT", [0.0, math.pi]),
    "ds_pre": ("FLOAT", [+24.0, -24.0]),
    "dpsi_pre": ("FLOAT", [+0.04, -0.04]),
}, cols["T6SS_Apparatus"])
_m_tx8 = _o_tx8.modifiers.new("TagX_GN", "NODES")
_m_tx8.node_group = gn_tx
set_gn_input(_m_tx8, gn_tx, "T_On0", 1235.0)
set_gn_input(_m_tx8, gn_tx, "T_Cleave0", 1260.0)
set_gn_input(_m_tx8, gn_tx, "T_Cleave1", 1295.0)
set_gn_input(_m_tx8, gn_tx, "T_Off0", 1355.0)
set_gn_input(_m_tx8, gn_tx, "Keep_Assembled_Rim", 1.0)


def rand_radial_prox_dir(st):
    ang = rng.uniform(0.0, 2.0 * math.pi)
    v = math.cos(ang) * st["lx"] + math.sin(ang) * st["lz"] - rng.uniform(0.05, 0.35) * st["ly"]
    return v.normalized()


def _set_constant_ng_fcurves(ng):
    if not ng.animation_data or not ng.animation_data.action:
        return
    for ly in ng.animation_data.action.layers:
        for st_a in ly.strips:
            for cb in st_a.channelbags:
                for fc in cb.fcurves:
                    for kp in fc.keyframe_points:
                        kp.interpolation = "CONSTANT"
                    fc.update()


frames_arr = np.arange(1, TOTAL_FRAMES + 1, dtype=np.int32)
bio_f32 = eval_bio_clock_f32(frames_arr)
alive_counts = {
    "mc_monomers": np.zeros(TOTAL_FRAMES, dtype=np.int32),
    "bp": np.zeros(TOTAL_FRAMES, dtype=np.int32),
    "tssbc": np.zeros(TOTAL_FRAMES, dtype=np.int32),
    "tssa": np.zeros(TOTAL_FRAMES, dtype=np.int32),
    "clpv": np.zeros(TOTAL_FRAMES, dtype=np.int32),
    "hcp": np.zeros(TOTAL_FRAMES, dtype=np.int32),
    "vgrg": np.zeros(TOTAL_FRAMES, dtype=np.int32),
    "tagx": np.zeros(TOTAL_FRAMES, dtype=np.int32),
}

# Active TagX at Site_08 (2 IM-anchored molecules active bio 1233..1535)
_tx_alive = ~(bio_f32 < np.float32(1233.0)) & ~(bio_f32 > np.float32(1535.0))
alive_counts["tagx"] += np.int32(2) * _tx_alive.astype(np.int32)

blender_site_names = {st["name"] for st in blender_sites}

for st in all_sites:
    sname = st["name"]
    in_blender = sname in blender_site_names
    nr = st["n_rings"]
    tm = st["timings"]
    keep_rim = st["keep_rim"]
    sp_sc = st["speed_scale"]
    p_omt = tuple(st["p_om"])
    lxt, lyt, lzt = tuple(st["lx"]), tuple(st["ly"]), tuple(st["lz"])
    M_s = st["matrix"]
    R3s = M_s.to_3x3()
    qs = st["q_root"]
    qct = st["q_con0"]
    dur_con_site = 0.01 if st["fluor_only"] else 15.0
    t_mc0, t_bp0, t_asm0, dur_asm, t_fire0 = tm["T_MC0"], tm["T_BP0"], tm["T_Asm0"], tm["Dur_Asm"], tm["T_Fire0"]

    inv_sp_f32 = np.float32(1.0 / max(sp_sc, 0.1))
    t_a0_f = np.float32(t_asm0)
    d_a_f = np.float32(dur_asm)
    t_f0_f = np.float32(t_fire0)
    nr_f32 = np.float32(nr)
    u_poly_b = np.clip((bio_f32 - t_a0_f) / d_a_f, np.float32(0.0), np.float32(1.0))
    r_tip_b = (nr_f32 + np.float32(2.45)) * u_poly_b

    # A. 5 TssJLM Protomers (= 10 TssM monomers per assembled complex)
    t_off0_mc_f32 = t_f0_f + np.float32(30.0) * inv_sp_f32
    mc_alive_arr = ~(bio_f32 < (np.float32(t_mc0) - np.float32(2.0))) & ~(bio_f32 > (t_off0_mc_f32 + np.float32(120.0)))
    alive_counts["mc_monomers"] += np.int32(5 * 2) * mc_alive_arr.astype(np.int32)
    if in_blender:
        mc_pts, mc_s, mc_psi, mc_dsp, mc_dpp, mc_dso, mc_dpo, mc_spin = [], [], [], [], [], [], [], []
        for k in range(5):
            mc_pts.append(p_omt)
            mc_s.append(float(st["s_val"]))
            mc_psi.append(float(st["psi_rad"]))
            mc_dsp.append(rng.uniform(-75.0, +75.0))
            mc_dpp.append(rng.uniform(-0.22, +0.22))
            ang_post = (2.0 * math.pi * k / 5.0) + rng.uniform(-0.25, +0.25)
            mc_dso.append(50.0 * math.cos(ang_post))
            mc_dpo.append(0.16 * math.sin(ang_post))
            mc_spin.append(float(k * 2.0 * math.pi / 5.0))
        o_mc = make_point_cloud_obj(f"T6SS_{sname}_Membrane_TssJLM", mc_pts, {
            "p_om": ("FLOAT_VECTOR", [p_omt] * 5),
            "s_site": ("FLOAT", mc_s), "psi_site": ("FLOAT", mc_psi),
            "ds_pre": ("FLOAT", mc_dsp), "dpsi_pre": ("FLOAT", mc_dpp),
            "ds_post": ("FLOAT", mc_dso), "dpsi_post": ("FLOAT", mc_dpo),
            "spin_site": ("FLOAT", mc_spin),
        }, cols["T6SS_Apparatus"])
        m_mc = o_mc.modifiers.new("MC_GN", "NODES")
        m_mc.node_group = gn_mc
        set_gn_input(m_mc, gn_mc, "T_On0", t_mc0)
        set_gn_input(m_mc, gn_mc, "Dur_On", (45.0 if sname == "Site_08" else 30.0) / sp_sc)
        set_gn_input(m_mc, gn_mc, "T_Off0", t_fire0 + 30.0 / sp_sc)
        set_gn_input(m_mc, gn_mc, "Keep_Assembled_Rim", float(keep_rim))

    if in_blender and (not st["fluor_only"]):
        # B. 6 Equal Baseplate Wedges (6GIY): pos_dock_w = M_s @ RotY(k*60) @ BP_WEDGE_DOCK_LOCAL ([35.0, 53.2] nm directly ON TssJLM!)
        bp_pts, bp_qd, bp_pre, bp_sep, bp_spn = [], [], [], [], []
        for k in range(6):
            ang6 = k * 2.0 * math.pi / 6.0
            q_rot6 = Quaternion(Vector((0.0, 1.0, 0.0)), ang6)
            p_wk = M_s @ (q_rot6.to_matrix() @ BP_WEDGE_DOCK_LOCAL)
            bp_pts.append(tuple(p_wk))
            bp_qd.append(qs @ q_rot6)
            rad_k = (R3s @ Vector((math.cos(ang6), 0.35, -math.sin(ang6)))).normalized()
            bp_sep.append(tuple(rad_k))
            bp_pre.append(tuple((rad_k + 0.45 * rand_unit_vec()).normalized()))
            bp_spn.append(tuple(rand_unit_vec()))
        o_bp = make_point_cloud_obj(f"T6SS_{sname}_Baseplate_TssEFGK", bp_pts, {
            "p_om": ("FLOAT_VECTOR", [p_omt] * 6),
            "pos_dock_w": ("FLOAT_VECTOR", bp_pts), "quat_dock_w": ("QUATERNION", bp_qd),
            "pre_dir_w": ("FLOAT_VECTOR", bp_pre), "sep_dir_w": ("FLOAT_VECTOR", bp_sep), "spin_dir_w": ("FLOAT_VECTOR", bp_spn),
        }, cols["T6SS_Apparatus"])
        m_bp = o_bp.modifiers.new("BP_GN", "NODES")
        m_bp.node_group = gn_bp
        set_gn_input(m_bp, gn_bp, "T_On0", t_bp0)
        set_gn_input(m_bp, gn_bp, "Dur_On", 40.0 / sp_sc)
        set_gn_input(m_bp, gn_bp, "T_Off0", t_fire0 + 615.0 / sp_sc)
        set_gn_input(m_bp, gn_bp, "Keep_Assembled_Rim", float(keep_rim))
        t_off0_bp_f32 = t_f0_f + np.float32(615.0) * inv_sp_f32
        bp_alive_arr = ~(bio_f32 < (np.float32(t_bp0) - np.float32(2.0))) & ~(bio_f32 > (t_off0_bp_f32 + np.float32(180.0)))
        alive_counts["bp"] += np.int32(6) * bp_alive_arr.astype(np.int32)

    # C. Right-Handed 6-Start TssBC Sheath (Domain 3 facing -Y toward baseplate; starts at Y_BASE=53.0 nm)
    n_sub = 6 * nr
    jit_s = [(i + rng.random()) / n_sub for i in range(n_sub)]
    rng.shuffle(jit_s)
    sh_r, sh_rsub, sh_s, sh_dark, sh_jit, sh_pre, sh_rel = [], [], [], [], [], [], []
    for r in range(nr):
        for s in range(6):
            idx_p = 6 * r + s
            sh_r.append(float(r))
            sh_rsub.append(float(r) + s / 6.0)
            sh_s.append(float(s))
            sh_dark.append(1.0 if s == 0 else 0.0)
            sh_jit.append(float(jit_s[idx_p]))
            if in_blender:
                sh_pre.append(tuple(rand_radial_prox_dir(st)))
                sh_rel.append(tuple(rand_unit_vec()))
    rsub_a = np.asarray(sh_rsub, dtype=np.float32)
    sh_jit_a = np.asarray(sh_jit, dtype=np.float32)
    t_ret_sh = (t_f0_f + np.float32(58.0) * inv_sp_f32) + sh_jit_a * (np.float32(570.0) * inv_sp_f32) + np.float32(120.0) * inv_sp_f32
    sh_alive_arr = (
        ~(rsub_a[None, :] > r_tip_b[:, None])
        & ~(bio_f32[:, None] < (t_a0_f - np.float32(2.0)))
        & ~(bio_f32[:, None] > t_ret_sh[None, :])
    )
    alive_counts["tssbc"] += np.sum(sh_alive_arr, axis=1, dtype=np.int32)
    if in_blender:
        sh_pts = [p_omt] * n_sub
        sh_p, sh_lx, sh_ly, sh_lz, sh_qe, sh_qc = [p_omt] * n_sub, [lxt] * n_sub, [lyt] * n_sub, [lzt] * n_sub, [qs] * n_sub, [qct] * n_sub
        o_sh = make_point_cloud_obj(f"T6SS_{sname}_Sheath_TssBC", sh_pts, {
            "r_idx": ("FLOAT", sh_r), "r_sub": ("FLOAT", sh_rsub), "s_idx": ("FLOAT", sh_s),
            "is_dark_strand": ("FLOAT", sh_dark), "dis_jit": ("FLOAT", sh_jit),
            "pre_dir_w": ("FLOAT_VECTOR", sh_pre), "rel_dir_w": ("FLOAT_VECTOR", sh_rel),
            "p_om": ("FLOAT_VECTOR", sh_p), "lx_w": ("FLOAT_VECTOR", sh_lx), "ly_w": ("FLOAT_VECTOR", sh_ly), "lz_w": ("FLOAT_VECTOR", sh_lz),
            "q_ext0": ("QUATERNION", sh_qe), "q_con0": ("QUATERNION", sh_qc),
        }, cols["T6SS_Apparatus"])
        m_sh = o_sh.modifiers.new("Sheath_GN", "NODES")
        m_sh.node_group = gn_sh
        for k, v in (("N_Rings", nr), ("T_Asm0", t_asm0), ("Dur_Asm", dur_asm), ("T_Fire0", t_fire0), ("Keep_Assembled_Rim", keep_rim), ("Speed_Scale", sp_sc), ("Dur_Con", dur_con_site)):
            set_gn_input(m_sh, gn_sh, k, float(v))

    if in_blender and (not st["fluor_only"]):
        # D. Orange TssA Cap
        o_ta = make_point_cloud_obj(f"T6SS_{sname}_Cap_TssA", [p_omt], {
            "p_om": ("FLOAT_VECTOR", [p_omt]), "ly_w": ("FLOAT_VECTOR", [lyt]),
            "quat_root_w": ("QUATERNION", [qs]),
            "pre_dir_w": ("FLOAT_VECTOR", [tuple(rand_unit_vec())]),
            "rel_dir_w": ("FLOAT_VECTOR", [tuple(rand_unit_vec())]),
        }, cols["T6SS_Apparatus"])
        m_ta = o_ta.modifiers.new("TssA_GN", "NODES")
        m_ta.node_group = gn_ta
        for k, v in (("N_Rings", nr), ("T_Asm0", t_asm0), ("Dur_Asm", dur_asm), ("T_Fire0", t_fire0), ("Keep_Assembled_Rim", keep_rim), ("Speed_Scale", sp_sc), ("Dur_Con", dur_con_site)):
            set_gn_input(m_ta, gn_ta, k, float(v))
        win_pre_f32 = np.float32(18.0) * inv_sp_f32
        t_ret_ta = t_f0_f + np.float32(12.0) * inv_sp_f32 + np.float32(120.0) * inv_sp_f32
        ta_alive_arr = ~(bio_f32 < (t_a0_f - win_pre_f32)) & ~(bio_f32 > t_ret_ta)
        alive_counts["tssa"] += ta_alive_arr.astype(np.int32)

    # E. ClpV Swarm (docked at Y_BASE + 5 .. con_len; doubled stoichiometry ~110 ClpV6 / sheath)
    n_clpv = max(48, int(round(nr * 0.56)))
    con_len = nr * RISE_CON
    cv_dock, cv_qd, cv_jit, cv_rel = [], [], [], []
    for i in range(n_clpv):
        cv_jit.append(rng.random())
        if in_blender:
            yd = (Y_BASE + 5.0) + i * ((con_len - 12.0) / max(1, n_clpv - 1))
            phi_d = math.radians(i * 98.0 + 15.0)
            q_face = Vector((-math.cos(phi_d), 0.0, +math.sin(phi_d))).to_track_quat("Y", "Z")
            cv_dock.append(tuple(M_s @ Vector((18.2 * math.cos(phi_d), yd, -18.2 * math.sin(phi_d)))))
            cv_qd.append(qs @ q_face)
            cv_rel.append(tuple(rand_unit_vec()))
    cv_jit_a = np.asarray(cv_jit, dtype=np.float32)
    t_in0_cv = t_f0_f + (np.float32(16.0) + cv_jit_a * np.float32(18.0)) * inv_sp_f32
    t_out0_cv = t_f0_f + (np.float32(180.0) + cv_jit_a * np.float32(455.0)) * inv_sp_f32
    t_ret_cv = t_out0_cv + np.float32(90.0) * inv_sp_f32
    cv_alive_arr = ~(bio_f32[:, None] < t_in0_cv[None, :]) & ~(bio_f32[:, None] > t_ret_cv[None, :])
    alive_counts["clpv"] += np.sum(cv_alive_arr, axis=1, dtype=np.int32)
    if in_blender:
        o_cv = make_point_cloud_obj(f"T6SS_{sname}_ClpV_Swarm", cv_dock, {
            "p_om": ("FLOAT_VECTOR", [p_omt] * n_clpv),
            "dock_w": ("FLOAT_VECTOR", cv_dock), "qd_w": ("QUATERNION", cv_qd),
            "jit": ("FLOAT", cv_jit), "rel_dir_w": ("FLOAT_VECTOR", cv_rel),
        }, cols["T6SS_Apparatus"])
        m_cv = o_cv.modifiers.new("ClpV_GN", "NODES")
        m_cv.node_group = gn_cv
        for k, v in (("N_Rings", nr), ("T_Asm0", t_asm0), ("Dur_Asm", dur_asm), ("T_Fire0", t_fire0), ("Keep_Assembled_Rim", keep_rim), ("Speed_Scale", sp_sc), ("Dur_Con", dur_con_site)):
            set_gn_input(m_cv, gn_cv, k, float(v))

    if in_blender and (not st["fluor_only"]):
        # F. Hcp Tube (starts straight from top of VgrG at Y_BASE = 53.0 nm; 4 diffusing fragments!)
        stroke = nr * (RISE_EXT - RISE_CON)
        jit_h = [(k + rng.random()) / nr for k in range(nr)]
        rng.shuffle(jit_h)
        h_r, h_jit, h_ext, h_ax, h_pe, h_qe, h_pre, h_rel = [], [], [], [], [], [], [], []
        h_pos_fired = []
        for r in range(nr):
            y_ext = Y_BASE + (r + 0.5) * RISE_EXT
            is_ext = 1.0 if (y_ext - stroke) < 4.0 else 0.0
            pe_w = M_s @ Vector((0.0, y_ext, 0.0))
            qe_w = qs @ Quaternion(Vector((0.0, 1.0, 0.0)), +math.radians(TWIST_EXT * r))
            h_r.append(float(r))
            h_jit.append(float(jit_h[r]))
            h_ext.append(is_ext)
            h_ax.append(lyt)
            h_pe.append(tuple(pe_w))
            h_qe.append(qe_w)
            h_pre.append(tuple(rand_radial_prox_dir(st)))
            h_rel.append(tuple(rand_unit_vec()))
            h_pos_fired.append(pe_w - stroke * st["ly"])

        n_ext_r = sum(1 for v in h_ext if v > 0.5)
        b1 = min(14, max(4, n_ext_r // 5))
        b2 = min(38, max(b1 + 6, (n_ext_r * 1) // 2))
        b3 = min(56, max(b2 + 6, (n_ext_r * 3) // 4))
        frag_params = {
            0: (10.5, 0.045, (-st["ly"] + 0.16 * st["lx"]).normalized()),
            1: ( 8.4, 0.022, (-0.55 * st["ly"] + 0.45 * st["lx"] + 0.12 * st["lz"]).normalized()),
            2: ( 9.5, 0.032, (-0.30 * st["ly"] - 0.45 * st["lx"] - 0.12 * st["lz"]).normalized()),
            3: ( 8.4, 0.022, (-0.25 * st["ly"] + 0.25 * st["lx"] + 0.35 * st["lz"]).normalized()),
        }
        def _frag_for_r(r_i):
            if r_i >= n_ext_r:
                return -1
            if r_i < b1:
                return 0
            if r_i < b2:
                return 1
            if r_i < b3:
                return 2
            return 3

        p_vgrg_dock_v = M_s @ Vector((0.0, VGRG_DOCK_Y, 0.0))
        p_vgrg_dock = tuple(p_vgrg_dock_v)
        p_vgrg_fired_v = p_vgrg_dock_v - stroke * st["ly"]
        frag_ctrs = {}
        for fid in (0, 1, 2, 3):
            idxs = [i for i in range(n_ext_r) if _frag_for_r(i) == fid]
            if not idxs:
                frag_ctrs[fid] = Vector(p_omt) - stroke * st["ly"]
            elif fid == 0:
                pts_f0 = [h_pos_fired[i] for i in idxs] + [p_vgrg_fired_v]
                frag_ctrs[0] = sum(pts_f0, Vector()) / len(pts_f0)
            else:
                pts_fk = [h_pos_fired[i] for i in idxs]
                frag_ctrs[fid] = sum(pts_fk, Vector()) / len(pts_fk)

        h_fid, h_fctr, h_foff, h_fsigt, h_fsigr, h_fsep = [], [], [], [], [], []
        for r in range(nr):
            fid = _frag_for_r(r)
            if fid < 0:
                h_fid.append(-1.0)
                h_fctr.append(h_pe[r])
                h_foff.append((0.0, 0.0, 0.0))
                h_fsigt.append(0.0)
                h_fsigr.append(0.0)
                h_fsep.append((0.0, 0.0, 0.0))
            else:
                fc = frag_ctrs[fid]
                st_p, sr_p, sdir = frag_params[fid]
                h_fid.append(float(fid))
                h_fctr.append(tuple(fc))
                h_foff.append(tuple(h_pos_fired[r] - fc))
                h_fsigt.append(float(st_p))
                h_fsigr.append(float(sr_p))
                h_fsep.append(tuple(sdir))

        o_h = make_point_cloud_obj(f"T6SS_{sname}_Hcp_Tube", h_pe, {
            "p_om": ("FLOAT_VECTOR", [p_omt] * nr),
            "r_idx": ("FLOAT", h_r), "dis_jit": ("FLOAT", h_jit), "is_extracellular": ("FLOAT", h_ext),
            "ax_w": ("FLOAT_VECTOR", h_ax), "pos_ext_w": ("FLOAT_VECTOR", h_pe), "quat_ext_w": ("QUATERNION", h_qe),
            "pre_dir_w": ("FLOAT_VECTOR", h_pre), "rel_dir_w": ("FLOAT_VECTOR", h_rel),
            "frag_id": ("FLOAT", h_fid), "frag_ctr_w": ("FLOAT_VECTOR", h_fctr), "frag_off_w": ("FLOAT_VECTOR", h_foff),
            "frag_sig_t": ("FLOAT", h_fsigt), "frag_sig_r": ("FLOAT", h_fsigr), "frag_sep_dir": ("FLOAT_VECTOR", h_fsep),
        }, cols["T6SS_Apparatus"])
        mh = o_h.modifiers.new("Hcp_GN", "NODES")
        mh.node_group = gn_hcp
        for k, v in (("N_Rings", nr), ("T_Asm0", t_asm0), ("Dur_Asm", dur_asm), ("T_Fire0", t_fire0), ("Keep_Assembled_Rim", keep_rim), ("Speed_Scale", sp_sc), ("Dur_Con", dur_con_site)):
            set_gn_input(mh, gn_hcp, k, float(v))

        # G. Central VgrG3-PAAR Tip Spike (rides locked onto Fragment 0 as it diffuses/tumbles, then detaches!)
        fc0 = frag_ctrs[0]
        st0, sr0, sdir0 = frag_params[0]
        o_sp = make_point_cloud_obj(f"T6SS_{sname}_Spike_VgrG_PAAR", [p_vgrg_dock], {
            "p_om": ("FLOAT_VECTOR", [p_omt]),
            "pos_dock_w": ("FLOAT_VECTOR", [p_vgrg_dock]), "ax_w": ("FLOAT_VECTOR", [lyt]), "quat_root_w": ("QUATERNION", [qs]),
            "pre_dir_w": ("FLOAT_VECTOR", [tuple(rand_unit_vec())]), "rel_dir_w": ("FLOAT_VECTOR", [tuple(rand_unit_vec())]),
            "frag_id": ("FLOAT", [0.0]), "frag_ctr_w": ("FLOAT_VECTOR", [tuple(fc0)]),
            "frag_off_w": ("FLOAT_VECTOR", [tuple(p_vgrg_fired_v - fc0)]),
            "frag_sig_t": ("FLOAT", [float(st0)]), "frag_sig_r": ("FLOAT", [float(sr0)]),
            "frag_sep_dir": ("FLOAT_VECTOR", [tuple(sdir0)]),
        }, cols["T6SS_Apparatus"])
        msp = o_sp.modifiers.new("Spike_GN", "NODES")
        msp.node_group = gn_sp
        for k, v in (("N_Rings", nr), ("T_Asm0", t_asm0), ("Dur_Asm", dur_asm), ("T_Fire0", t_fire0), ("Keep_Assembled_Rim", keep_rim), ("Speed_Scale", sp_sc), ("Dur_Con", dur_con_site)):
            set_gn_input(msp, gn_sp, k, float(v))

        hr_a = np.asarray(h_r, dtype=np.float32)
        hjit_a = np.asarray(h_jit, dtype=np.float32)
        hext_a = np.asarray(h_ext, dtype=np.float32)
        t_h0_int = t_f0_f + (np.float32(66.0) + hjit_a * np.float32(130.0)) * inv_sp_f32
        is_int_a = (hext_a < np.float32(0.5))[None, :]
        after_ret_h = is_int_a & (bio_f32[:, None] > (t_h0_int + np.float32(120.0) * inv_sp_f32)[None, :])
        h_alive_arr = (
            ~(hr_a[None, :] > r_tip_b[:, None])
            & ~(bio_f32[:, None] < (t_a0_f - np.float32(2.0)))
            & ~after_ret_h
        )
        alive_counts["hcp"] += np.sum(h_alive_arr, axis=1, dtype=np.int32)

        win_pre_sp = np.float32(18.0) * inv_sp_f32
        sp_alive_arr = ~(bio_f32 < (t_a0_f - win_pre_sp))
        alive_counts["vgrg"] += sp_alive_arr.astype(np.int32)

pool_conserve_map = [
    (o_mc_pool.modifiers["MC_Pool_GN"].node_group, 1905, alive_counts["mc_monomers"], "Pool_TssJLM_Membrane"),
    (o_tx_pool.modifiers["TagX_Pool_GN"].node_group, 340, alive_counts["tagx"], "Pool_TagX_IM"),
    (pool_objs["Pool_TssBC_Diffusing"].modifiers["Diff_GN"].node_group, 15500, alive_counts["tssbc"], "Pool_TssBC_Diffusing"),
    (pool_objs["Pool_Hcp_Diffusing"].modifiers["Diff_GN"].node_group, 2320, alive_counts["hcp"], "Pool_Hcp_Diffusing"),
    (pool_objs["Pool_ClpV_Diffusing"].modifiers["Diff_GN"].node_group, 527, alive_counts["clpv"], "Pool_ClpV_Diffusing"),
    (pool_objs["Pool_Baseplate_Wedges"].modifiers["Diff_GN"].node_group, 154, alive_counts["bp"], "Pool_Baseplate_Wedges"),
    (pool_objs["Pool_VgrG_Diffusing"].modifiers["Diff_GN"].node_group, 96, alive_counts["vgrg"], "Pool_VgrG_Diffusing"),
    (pool_objs["Pool_TssA_Diffusing"].modifiers["Diff_GN"].node_group, 38, alive_counts["tssa"], "Pool_TssA_Diffusing"),
]
conserve_summary = {}
for ng_p, n_tot, n_act_arr, label_p in pool_conserve_map:
    max_act = int(n_act_arr.max())
    min_act = int(n_act_arr.min())
    assert max_act <= n_tot, f"Over-recruited {label_p}: max_act={max_act} > n_tot={n_tot}"
    n_free_arr = n_tot - n_act_arr
    val_nf = ng_p.nodes["N_Free_Count"]
    for idx_f in range(SIM_BAKE_END):
        f_num = idx_f + 1
        if f_num == 1 or f_num == SIM_BAKE_END or n_free_arr[idx_f] != n_free_arr[idx_f - 1]:
            val_nf.outputs[0].default_value = float(n_free_arr[idx_f])
            val_nf.outputs[0].keyframe_insert(data_path="default_value", frame=f_num)
    _set_constant_ng_fcurves(ng_p)
    conserve_summary[label_p] = (n_tot, min_act, max_act)
print("CONSERVATION_RANGE:", conserve_summary)

# =========================================================================
# 6. Lighting, Fluorescence Transition, Cameras & 100x / 1.45 NA PSF Compositor
# =========================================================================
world = scene.world or bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs["Color"].default_value = (0.010, 0.018, 0.032, 1.0)
    for f, s_val in ((1, 0.80), (3170, 0.80), (3350, 0.14), (3420, 0.0), (TOTAL_FRAMES, 0.0)):
        bg.inputs["Strength"].default_value = s_val
        bg.inputs["Strength"].keyframe_insert(data_path="default_value", frame=f)
    set_smooth_clamped_handles(world.node_tree)


def add_area(name, loc, target, energy, size, col=(1, 1, 1), use_shadow=True):
    ld = bpy.data.lights.new(name + "_Data", type="AREA")
    ld.energy = energy
    ld.size = size
    ld.color = col
    ld.use_shadow = use_shadow
    if hasattr(ld, "shadow_buffer_clip_start"):
        ld.shadow_buffer_clip_start = 10.0
    lo = bpy.data.objects.new(name, ld)
    lo.location = loc
    lo.rotation_euler = (Vector(target) - Vector(loc)).normalized().to_track_quat("-Z", "Y").to_euler()
    cols["Lighting"].objects.link(lo)
    return lo


studio_lights = [
    (add_area("Key_Light",      ( 1100.0, -4500.0, 2600.0), (0, +80, 0),    2.8e8, 3400.0, (1.0, 0.98, 0.95), use_shadow=True), 2.8e8),
    (add_area("Fill_Light",     (-2400.0, -3600.0, -900.0), (0, +60, 0),    1.1e8, 3600.0, (0.80, 0.90, 1.0), use_shadow=False), 1.1e8),
    (add_area("Flagellum_Fill", (-4000.0, -3400.0,  800.0), (-3500, 0, -250), 1.4e8, 4000.0, (0.86, 0.95, 1.0), use_shadow=False), 1.4e8),
    (add_area("Rim_Light",      ( -600.0,  3200.0, 2400.0), (-150, 0, 0),   1.8e8, 3000.0, (0.88, 0.96, 1.0), use_shadow=False), 1.8e8),
]

pt_d = bpy.data.lights.new("Cutaway_Interior_Data", type="POINT")
pt_d.energy = 3.2e6
pt_d.shadow_soft_size = 240.0
pt_d.color = (1.0, 0.95, 0.88)
pt_d.use_shadow = False
pt_o = bpy.data.objects.new("Cutaway_Interior_Glow", pt_d)
pt_o.location = (0.0, -20.0, 60.0)
cols["Lighting"].objects.link(pt_o)
studio_lights.append((pt_o, 3.2e6))

for lobj, base_e in studio_lights:
    for f, e_val in ((1, base_e), (3170, base_e), (3350, 0.18 * base_e), (3420, 0.0), (TOTAL_FRAMES, 0.0)):
        lobj.data.energy = e_val
        lobj.data.keyframe_insert(data_path="energy", frame=f)
    set_smooth_clamped_handles(lobj.data)

_def_l = bpy.data.objects.get("Light")
if _def_l is not None and _def_l.type == "LIGHT":
    _def_l.data.use_shadow = False

# Early Act 8 glow ramp at 1m45s (f=3150..3340) overlaps dimming (f=3170..3420) so cell never goes dark
ng_fluor = bpy.data.node_groups.get("NG_Fluorescence_Master")
if ng_fluor is not None:
    n_gain = ng_fluor.nodes.get("Fluorescence_Master_Gain")
    if n_gain is not None:
        for f, gv in ((1, 0.0), (3150, 0.0), (3340, 1.0), (TOTAL_FRAMES, 1.0)):
            n_gain.outputs[0].default_value = gv
            n_gain.outputs[0].keyframe_insert(data_path="default_value", frame=f)
    n_dark = ng_fluor.nodes.get("Dark_Cytosol_Mode")
    if n_dark is not None:
        for f, dv in ((1, 0.0), (3260, 0.0), (3410, 1.0), (TOTAL_FRAMES, 1.0)):
            n_dark.outputs[0].default_value = dv
            n_dark.outputs[0].keyframe_insert(data_path="default_value", frame=f)
    set_smooth_clamped_handles(ng_fluor)

# Lossless optimization: hide 100%-transparent non-fluorescent geometry once Dark_Cytosol_Mode==1 & lights==0 (f>=3435)
_nonfluor_objs = []
for cname_nf in ("Cell_Interior", "Flagellum_Polar"):
    _nonfluor_objs.extend(cols[cname_nf].objects)
for oname_nf in (
    "Inner_Plasma_Membrane", "Cytoplasmic_Lining", "Peptidoglycan_Sacculus",
    "Lpp_Lipoprotein_Tethers", "OM_OmpU_Porins", "OM_LPS_O_Antigen_Layer",
    "IM_Integral_Transporters", "IM_ATP_Synthase_F1Fo", "Pool_TagX_IM",
    "Pool_Hcp_Diffusing", "Pool_Baseplate_Wedges", "Pool_VgrG_Diffusing", "Pool_TssA_Diffusing",
):
    ob_nf = bpy.data.objects.get(oname_nf)
    if ob_nf is not None:
        _nonfluor_objs.append(ob_nf)
for ob_t6 in cols["T6SS_Apparatus"].objects:
    if any(k in ob_t6.name for k in ("Baseplate_TssEFGK", "Cap_TssA", "Hcp_Tube", "Spike_VgrG_PAAR", "TagX")):
        _nonfluor_objs.append(ob_t6)
for ob_nf in set(_nonfluor_objs):
    if not ob_nf.hide_render:
        _keyframe_const_vis(ob_nf, ((1, False), (3435, True)))


def add_side_camera(name, target_xz, width_span_nm, lens=45.0):
    cd = bpy.data.cameras.new(name + "_Data")
    cd.lens = lens
    cd.sensor_width = 36.0
    cd.clip_start = 2.0
    cd.clip_end = 100000.0
    cd.dof.use_dof = False
    dist = width_span_nm * (lens / 36.0)
    co = bpy.data.objects.new(name, cd)
    co.location = (target_xz[0], -dist, target_xz[1])
    co.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    cols["Lighting"].objects.link(co)
    return co


p_om_5 = all_sites[4]["p_om"]
p_om_8 = all_sites[7]["p_om"]

cam_narrative = add_side_camera("Camera_Narrative", (-1450.0, -10.0), 7800.0, lens=45.0)
root_col.objects.link(cam_narrative)
wide_intact_loc = (-1450.0, -(7800.0 * 45.0 / 36.0), -10.0)
center_cell_loc = (-20.0, -(3350.0 * 45.0 / 36.0), +20.0)
motor_hud_loc = (p_pole_om.x - 30.0, p_pole_om.y - (285.0 * 45.0 / 36.0), p_pole_om.z + 22.0)
diff_hud_cell_loc = (-180.0, -(3450.0 * 45.0 / 36.0), +135.0)
t6ss_hud_cell_loc = (+255.0, -(2180.0 * 45.0 / 36.0), +80.0)
site8_ultra_loc = (p_om_8.x - 35.0, p_om_8.y - (171.0 * 45.0 / 36.0), p_om_8.z + 34.0)
site8_hud_loc = (p_om_8.x - 70.0, p_om_8.y - (345.0 * 45.0 / 36.0), p_om_8.z + 75.0)
site5_hud_loc = (p_om_5.x + 360.0, p_om_5.y - (1840.0 * 45.0 / 36.0), -250.0)

cam_keyframes = (
    (1, wide_intact_loc),
    (210, wide_intact_loc),
    (315, center_cell_loc),
    (425, center_cell_loc),
    (480, motor_hud_loc),
    (735, motor_hud_loc),
    (795, diff_hud_cell_loc),
    (1085, diff_hud_cell_loc),
    (1125, t6ss_hud_cell_loc),
    (1415, t6ss_hud_cell_loc),
    (1465, site8_ultra_loc),
    (1665, site8_ultra_loc),
    (1725, site8_hud_loc),
    (1835, site8_hud_loc),
    (1880, center_cell_loc),
    (2005, center_cell_loc),
    (2065, site5_hud_loc),
    (2885, site5_hud_loc),
    (2950, center_cell_loc),
    (TOTAL_FRAMES, center_cell_loc),
)
for f, loc in cam_keyframes:
    cam_narrative.location = loc
    cam_narrative.keyframe_insert(data_path="location", frame=f)
set_smooth_clamped_handles(cam_narrative)

hud_cards = build_hud_annotations(
    scene, cam_narrative, cols, total_frames=TOTAL_FRAMES, fluo_in_frame=3930, fluor_view_width_nm=3350.0, split_in_frame=4305,
)

cam_motor = add_side_camera("Camera_Flagellar_Motor_CloseUp", (p_pole_om.x - 10.0, p_pole_om.z - 2.0), 210.0, lens=90.0)
cam_side = add_side_camera("Camera_Vibrio_SideView", (-20.0, +20.0), 3350.0, lens=45.0)
cam_t6 = add_side_camera("Camera_T6SS_CloseUp", (-10.0, -40.0), 1900.0, lens=90.0)
scene.camera = cam_narrative


def _find_lc(lc, cname):
    if lc.collection.name == cname:
        return lc
    for ch in lc.children:
        res = _find_lc(ch, cname)
        if res is not None:
            return res
    return None


# Multi-ViewLayer separation + 5 Shader AOVs for true 3D depth-dependent widefield PSF
vl_main = scene.view_layers[0]
lc_main_fluor_hud = _find_lc(vl_main.layer_collection, "Annotations_HUD_FluorOverlay")
if lc_main_fluor_hud is not None:
    lc_main_fluor_hud.exclude = True

for aov_name in ("Fl_Z0", "Fl_Z1", "Fl_Z2", "Fl_Z3", "Fl_Phase"):
    av = vl_main.aovs.add()
    av.name = aov_name
    av.type = "COLOR"

vl_hud = scene.view_layers.new("HUD_Overlay")
lc_vib_hud = _find_lc(vl_hud.layer_collection, "Vibrio_cholerae")
if lc_vib_hud is not None:
    lc_vib_hud.exclude = False
    for ch in lc_vib_hud.children:
        ch.exclude = (ch.collection.name != "Annotations_HUD_FluorOverlay")

# Blender 5.3 GPU Compositor: 4-band 3D depth-dependent 100x / 1.45 NA PSF (510 nm G, 610 nm R, 660 nm Magenta)
comp_nt = bpy.data.node_groups.new("Comp_Fluorescence_PSF", "CompositorNodeTree")
scene.compositing_node_group = comp_nt
comp_nt.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")

rl_main = comp_nt.nodes.new("CompositorNodeRLayers")
rl_main.scene = scene
rl_main.layer = vl_main.name
rl_hud = comp_nt.nodes.new("CompositorNodeRLayers")
rl_hud.scene = scene
rl_hud.layer = vl_hud.name

# Keep closed full-3D light sources crisp & unblurred for Act 8B (f=3620..3770) before Act 9 PSF ramp (3770..3950)
val_psf = comp_nt.nodes.new("ShaderNodeValue")
val_psf.name = "PSF_Mix"
val_psf.label = "PSF_Mix"
for f, pv in ((1, 0.0), (3770, 0.0), (3950, 1.0), (TOTAL_FRAMES, 1.0)):
    val_psf.outputs[0].default_value = pv
    val_psf.outputs[0].keyframe_insert(data_path="default_value", frame=f)

val_dark_bg = comp_nt.nodes.new("ShaderNodeValue")
val_dark_bg.name = "Dark_BG_Mix"
val_dark_bg.label = "Dark_BG_Mix"
for f, bv in ((1, 0.0), (3260, 0.0), (3410, 1.0), (TOTAL_FRAMES, 1.0)):
    val_dark_bg.outputs[0].default_value = bv
    val_dark_bg.outputs[0].keyframe_insert(data_path="default_value", frame=f)

mix_bg = comp_nt.nodes.new("ShaderNodeMix")
mix_bg.data_type = "RGBA"
mix_bg.inputs[6].default_value = (0.008, 0.0144, 0.0256, 1.0)
mix_bg.inputs[7].default_value = (0.0, 0.0, 0.0, 1.0)
comp_nt.links.new(val_dark_bg.outputs[0], mix_bg.inputs["Factor"])

ao_bg = comp_nt.nodes.new("CompositorNodeAlphaOver")
ao_bg.inputs["Factor"].default_value = 1.0
ao_bg.inputs["Straight Alpha"].default_value = False
comp_nt.links.new(mix_bg.outputs[2], ao_bg.inputs["Background"])
comp_nt.links.new(rl_main.outputs["Image"], ao_bg.inputs["Foreground"])


def _c_math(op, a=None, b=None):
    n = comp_nt.nodes.new("ShaderNodeMath")
    n.operation = op
    if a is not None:
        if isinstance(a, (int, float)): n.inputs[0].default_value = float(a)
        else: comp_nt.links.new(a, n.inputs[0])
    if b is not None:
        if isinstance(b, (int, float)): n.inputs[1].default_value = float(b)
        else: comp_nt.links.new(b, n.inputs[1])
    return n.outputs["Value"]


def _make_exp_node(name, val):
    v = comp_nt.nodes.new("ShaderNodeValue")
    v.name = name
    v.label = name
    v.outputs[0].default_value = float(val)
    return v.outputs[0]


exp_r = _make_exp_node("Exp_Red", 38.6958)
exp_g = _make_exp_node("Exp_Green", 13.3909)
exp_m = _make_exp_node("Exp_Magenta", 74.0417)
exp_ph = _make_exp_node("Exp_Phase", 1.65)

betas = (1.00, 1.57, 2.63, 3.79)
base_sizes = {"Red": 100.0, "Green": 84.0, "Blue": 108.0}
sum_ch = {"Red": None, "Green": None, "Blue": None}

for k_band, beta_k in enumerate(betas):
    sep_k = comp_nt.nodes.new("CompositorNodeSeparateColor")
    comp_nt.links.new(rl_main.outputs[f"Fl_Z{k_band}"], sep_k.inputs["Image"])
    for cname, sz0 in base_sizes.items():
        sz = round(sz0 * beta_k, 1)
        bl = comp_nt.nodes.new("CompositorNodeBlur")
        bl.name = f"PSF_Z{k_band}_{cname}"
        bl.inputs["Size"].default_value = (sz, sz)
        bl.inputs["Type"].default_value = "Gaussian"
        bl.inputs["Extend Bounds"].default_value = False
        bl.inputs["Separable"].default_value = True
        comp_nt.links.new(sep_k.outputs[cname], bl.inputs["Image"])
        cur_s = bl.outputs["Image"]
        sum_ch[cname] = cur_s if sum_ch[cname] is None else _c_math("ADD", sum_ch[cname], cur_s)

r_flux = _c_math("MULTIPLY", sum_ch["Red"], exp_r)
g_flux = _c_math("MULTIPLY", sum_ch["Green"], exp_g)
m_flux = _c_math("MULTIPLY", sum_ch["Blue"], exp_m)

bl_ph = comp_nt.nodes.new("CompositorNodeBlur")
bl_ph.name = "PSF_Phase_Blur"
bl_ph.inputs["Size"].default_value = (28.0, 28.0)
bl_ph.inputs["Type"].default_value = "Gaussian"
bl_ph.inputs["Extend Bounds"].default_value = False
bl_ph.inputs["Separable"].default_value = True
comp_nt.links.new(rl_main.outputs["Fl_Phase"], bl_ph.inputs["Image"])
sep_ph = comp_nt.nodes.new("CompositorNodeSeparateColor")
comp_nt.links.new(bl_ph.outputs["Image"], sep_ph.inputs["Image"])

ph_r = _c_math("MULTIPLY", sep_ph.outputs["Red"], exp_ph)
ph_g = _c_math("MULTIPLY", sep_ph.outputs["Green"], exp_ph)
ph_b = _c_math("MULTIPLY", sep_ph.outputs["Blue"], exp_ph)

# Unpixelated Act 9 anti-saturation Option B soft-knee highlight rolloff
val_unpix_scale = _make_exp_node("Unpix_Lin_Scale", 0.62)
val_unpix_knee = _make_exp_node("Unpix_Knee_Ceiling", 0.82)
val_unpix_use_knee = _make_exp_node("Unpix_Use_Knee", 1.0)


def _apply_unpix_tone(flux_sock):
    x_a = _c_math("MULTIPLY", flux_sock, val_unpix_scale)
    x_pos = _c_math("MAXIMUM", flux_sock, 0.0)
    c_sq = _c_math("MULTIPLY", val_unpix_knee, val_unpix_knee)
    x_sq = _c_math("MULTIPLY", x_pos, x_pos)
    x_b = _c_math("DIVIDE", _c_math("MULTIPLY", val_unpix_knee, x_pos), _c_math("SQRT", _c_math("ADD", c_sq, x_sq)))
    return _c_math("ADD", x_a, _c_math("MULTIPLY", val_unpix_use_knee, _c_math("SUBTRACT", x_b, x_a)))


lut_clpv = _make_exp_node("LUT_Scale_ClpV", 0.80)
lut_tssb = _make_exp_node("LUT_Scale_TssB", 0.80)
lut_tssm = _make_exp_node("LUT_Scale_TssM", 0.70)

r_disp = _c_math("MULTIPLY", _apply_unpix_tone(r_flux), lut_clpv)
g_disp = _c_math("MULTIPLY", _apply_unpix_tone(g_flux), lut_tssb)
m_disp = _c_math("MULTIPLY", _apply_unpix_tone(m_flux), lut_tssm)

# Convert isolated Blue AOV channel -> vivid Magenta (0.95, 0.08, 1.0) + Red (ClpV) + Green (TssBC) + neutral Phase
out_r = _c_math("ADD", _c_math("ADD", r_disp, _c_math("MULTIPLY", m_disp, 0.95)), ph_r)
out_g = _c_math("ADD", _c_math("ADD", g_disp, _c_math("MULTIPLY", m_disp, 0.08)), ph_g)
out_b = _c_math("ADD", m_disp, ph_b)

comb_3d = comp_nt.nodes.new("CompositorNodeCombineColor")
comb_3d.inputs["Alpha"].default_value = 1.0
comp_nt.links.new(out_r, comb_3d.inputs["Red"])
comp_nt.links.new(out_g, comb_3d.inputs["Green"])
comp_nt.links.new(out_b, comb_3d.inputs["Blue"])

# Compositor-only Fiji linear LUT (inverse-AgX) on fluorescence branch while keeping global AgX for cryo-ET & HUD
val_fiji_lut = _make_exp_node("Fiji_LUT_Mix", 1.0)
sep_fiji = comp_nt.nodes.new("CompositorNodeSeparateColor")
comp_nt.links.new(comb_3d.outputs["Image"], sep_fiji.inputs["Image"])
comb_fiji = comp_nt.nodes.new("CompositorNodeCombineColor")
for _ch_f in ("Red", "Green", "Blue"):
    _xc = _c_math("MAXIMUM", sep_fiji.outputs[_ch_f], 0.0)
    _num = _c_math("MULTIPLY", 0.292187, _c_math("POWER", _xc, 1.288281))
    _den = _c_math("MAXIMUM", _c_math("SUBTRACT", 1.0, _c_math("MULTIPLY", 1.059375, _c_math("POWER", _xc, 1.199609))), 0.04)
    comp_nt.links.new(_c_math("DIVIDE", _num, _den), comb_fiji.inputs[_ch_f])
comp_nt.links.new(sep_fiji.outputs["Alpha"], comb_fiji.inputs["Alpha"])

mix_fiji = comp_nt.nodes.new("ShaderNodeMix")
mix_fiji.data_type = "RGBA"
comp_nt.links.new(val_fiji_lut, mix_fiji.inputs["Factor"])
comp_nt.links.new(comb_3d.outputs["Image"], mix_fiji.inputs[6])
comp_nt.links.new(comb_fiji.outputs["Image"], mix_fiji.inputs[7])

mix_psf = comp_nt.nodes.new("ShaderNodeMix")
mix_psf.data_type = "RGBA"
comp_nt.links.new(val_psf.outputs[0], mix_psf.inputs["Factor"])
comp_nt.links.new(ao_bg.outputs["Image"], mix_psf.inputs[6])
comp_nt.links.new(mix_fiji.outputs[2], mix_psf.inputs[7])

ao_hud = comp_nt.nodes.new("CompositorNodeAlphaOver")
ao_hud.inputs["Factor"].default_value = 1.0
ao_hud.inputs["Straight Alpha"].default_value = False
comp_nt.links.new(mix_psf.outputs[2], ao_hud.inputs["Background"])
comp_nt.links.new(rl_hud.outputs["Image"], ao_hud.inputs["Foreground"])

comp_out = comp_nt.nodes.new("NodeGroupOutput")
comp_nt.links.new(ao_hud.outputs["Image"], comp_out.inputs["Image"])
set_smooth_clamped_handles(comp_nt)

for ws in bpy.data.workspaces:
    for scr in ws.screens:
        for area in scr.areas:
            if area.type == "VIEW_3D":
                for sp in area.spaces:
                    if sp.type == "VIEW_3D":
                        sp.clip_start = 2.0
                        sp.clip_end = 100000.0
                        sp.shading.type = "RENDERED"
                        if hasattr(sp.shading, "use_compositor"):
                            sp.shading.use_compositor = "CAMERA"
                        sp.overlay.show_extras = False
                        sp.overlay.show_floor = False
                        sp.overlay.show_axis_x = False
                        sp.overlay.show_axis_y = False
                        sp.overlay.show_axis_z = False
                        sp.overlay.show_ortho_grid = False
                        sp.overlay.show_relationship_lines = False
                        sp.overlay.show_cursor = False
                        sp.overlay.show_object_origins = False
                        if sp.region_3d:
                            sp.region_3d.view_perspective = "CAMERA"
                            sp.region_3d.view_camera_offset = (0.0, 0.0)
                            sp.region_3d.view_camera_zoom = 26.0

# =========================================================================
# 7. Save Lightweight GitHub Unbaked Blend & Bake All Simulation Zones (PACKED single-file by default)
# =========================================================================
sim_count = 0
sim_objs = []
for ob in bpy.data.objects:
    has_sim = False
    for m in ob.modifiers:
        if m.type == "NODES" and len(m.bakes) > 0:
            has_sim = True
            for b in m.bakes:
                b.bake_target = BAKE_TARGET
                if BAKE_TARGET == "DISK":
                    b.use_custom_path = True
                    b.directory = f"//T6SS_SimCache/{ob.name}"
                else:
                    b.use_custom_path = False
                    b.directory = ""
                b.use_custom_simulation_frame_range = True
                b.frame_start = 1
                b.frame_end = SIM_BAKE_END
                sim_count += 1
    if has_sim:
        sim_objs.append(ob)

scene.frame_set(1)
bpy.ops.object.select_all(action="DESELECT")
bpy.ops.wm.save_as_mainfile(filepath=UNBAKED_BLEND_PATH, compress=True)

# Temporarily hide heavy non-simulation Booleans / PG / Flagellum modifiers during 1..5200 bake!
paused_mods = []
for ob in bpy.data.objects:
    for m in ob.modifiers:
        if not (m.type == "NODES" and len(m.bakes) > 0):
            if m.show_viewport:
                paused_mods.append((m, True))
                m.show_viewport = False

skip_bake = os.environ.get("T6SS_SKIP_BAKE", "0") == "1"
if not skip_bake:
    bpy.ops.object.select_all(action="DESELECT")
    for ob in sim_objs:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = sim_objs[0]
    bpy.ops.object.simulation_nodes_cache_bake(selected=True)

for m, prev in paused_mods:
    m.show_viewport = prev
scene.frame_set(1)
bpy.ops.object.select_all(action="DESELECT")
bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH, compress=False)

cache_bytes = (
    sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(SIM_CACHE_DIR) for fn in fns)
    if BAKE_TARGET == "DISK" and os.path.isdir(SIM_CACHE_DIR)
    else 0
)
print("BUILD_VIBRIO_SCENE_OK", {
    "blend": BLEND_PATH,
    "blend_mb": round(os.path.getsize(BLEND_PATH) / (1024.0 * 1024.0), 2),
    "unbaked_blend": UNBAKED_BLEND_PATH,
    "unbaked_mb": round(os.path.getsize(UNBAKED_BLEND_PATH) / (1024.0 * 1024.0), 2),
    "bake_target": BAKE_TARGET,
    "frame_end": scene.frame_end,
    "fps": scene.render.fps,
    "view_layers": len(scene.view_layers),
    "aovs": len(scene.view_layers[0].aovs),
    "pole_motor": tuple(round(x, 1) for x in p_pole_om),
    "sites": len(all_sites),
    "site_n_rings": [(st["name"], round(st["s_val"], 1), st["n_rings"], st["keep_rim"]) for st in all_sites],
    "motor_parts": len(motor_info.get("objects", [])),
    "hud_cards": [(c["id"], c["card_bounds_y"]) for c in hud_cards],
    "sim_bakes": sim_count,
    "sim_cache_mb": round(cache_bytes / (1024.0 * 1024.0), 2),
    "camera": scene.camera.name,
})
