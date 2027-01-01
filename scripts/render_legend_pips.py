# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Render 8 seamless rotating 3D molecular legend PiP turntables from data/pdb_templates.blend.

Supports both EEVEE and Cycles Option 3 look-dev (--engine, --samples) so PiP molecules match
the active cell render style and quality settings cleanly. Zero external dependencies beyond
Blender bpy + numpy.

Outputs into <out-dir>/ (default data/legend_pips/):
  - pip_01_ribosome.npz .. pip_08_clpv.npz (card_rgba, mol_frames_rgba, scalebar_rgba)
  - manifest.json
  - previews/pip_01_ribosome.png .. previews/pip_08_clpv.png

Usage:
    pixi run python \
        scripts/render_legend_pips.py --engine cycles --samples 36 --out-dir data/legend_pips_cycles
"""

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
DATA_DIR = os.path.join(REPO_ROOT, "data")
TEMPLATES_BLEND = os.path.join(DATA_DIR, "pdb_templates.blend")
METRICS_JSON = os.path.join(DATA_DIR, "pdb_metrics.json")
OUT_DIR = os.path.join(DATA_DIR, "legend_pips")

if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import cycles_lookdev_override as clo
import hud_builders
from render_sim_worker import load_into_buffer, save_png_u8

SCHEMA_VERSION = 4
N_TURNTABLE_FRAMES = 120
ROT_STEP_PER_VIDEO_FRAME = 0.5  # 1.5 deg / video frame (~8 s per 360 deg revolution @ 30 fps)

# Exact studio dielectric hex palette matching inspect_and_build_pdb_meshes.py (no SSS halo, no Dark_Cytosol)
STUDIO_MAT_COLORS = {
    "Mat_Pool_Ribo_50S": ("#7C879B", 0.40, 0.12),
    "Mat_Pool_Ribo_30S": ("#A6B1C4", 0.38, 0.12),
    "Mat_Active_Sheath_TssBC": ("#4ADE80", 0.28, 0.18),
    "Mat_Active_Sheath_DarkStrand": ("#0B6E32", 0.26, 0.20),
    "Mat_Active_TagX": ("#14B8A6", 0.26, 0.22),
    "Mat_Active_TssJ": ("#F472B6", 0.28, 0.20),
    "Mat_Active_TssJLM": ("#E040FB", 0.28, 0.20),
    "Mat_Active_TssL": ("#8B5CF6", 0.30, 0.18),
    "Mat_Active_Baseplate": ("#B08968", 0.34, 0.14),
    "Mat_Active_VgrG": ("#FACC15", 0.26, 0.18),
    "Mat_Active_PAAR": ("#FDE047", 0.24, 0.18),
    "Mat_Active_TssA": ("#FF6B00", 0.26, 0.18),
    "Mat_Active_Hcp_Tube": ("#60A5FA", 0.28, 0.16),
    "Mat_Active_Hcp_Seam": ("#1D4ED8", 0.26, 0.18),
    "Mat_Active_ClpV": ("#EF4444", 0.28, 0.18),
}

PIP_SPECS = [
    # Act 3A: Top-Left over water above cell (below Act 3A cell margin)
    {
        "name": "pip_01_ribosome",
        "act": "Act 3A",
        "f_start": 820,
        "f_end": 945,
        "x0": 28,
        "y0": 28,
        "w": 580,
        "h": 368,
        "title": "70S Ribosome",
        "bullets": [
            "• 50S + 30S subunits (2.3 MDa)",
            "• Crowded cytoplasm · PDB 4YBB",
        ],
        "accent": "#94A3B8",
        "builder": "ribosome",
        "tilt_deg": 18.0,
    },
    {
        "name": "pip_02_tssbc_ext",
        "act": "Act 3A",
        "f_start": 945,
        "f_end": 1075,
        "x0": 28,
        "y0": 28,
        "w": 580,
        "h": 368,
        "title": "TssBC Sheath Dimer",
        "bullets": [
            "• Extended helical subunit (71 kDa)",
            "• Forms 6-start sheath · PDB 5MXN",
        ],
        "accent": "#4ADE80",
        "builder": "tssbc_ext",
        "tilt_deg": 20.0,
    },
    # Act 4: Bottom-Left clear of TL HUD_03 and Right-Side Site_08
    {
        "name": "pip_03_tagx",
        "act": "Act 4",
        "f_start": 1465,
        "f_end": 1540,
        "x0": 36,
        "y0": 536,
        "w": 660,
        "h": 508,
        "title": "PG Hydrolase",
        "bullets": [
            "• IM-anchored peptidase (similar to TagX)",
            "• Cleaves ~34 nm PG hole · AF Q6F913",
        ],
        "accent": "#14B8A6",
        "builder": "tagx",
        "tilt_deg": 14.0,
    },
    {
        "name": "pip_04_tssjlm",
        "act": "Act 4",
        "f_start": 1540,
        "f_end": 1615,
        "x0": 36,
        "y0": 536,
        "w": 660,
        "h": 508,
        "title": "TssJ₁₅L₁₀M₁₀ Complex",
        "bullets": [
            "• Envelope anchor (~1.7 MDa)",
            "• Spans OM → PG → IM · 6IXH + AF",
        ],
        "accent": "#E040FB",
        "builder": "tssjlm",
        "tilt_deg": 16.0,
    },
    {
        "name": "pip_05_baseplate",
        "act": "Act 4",
        "f_start": 1615,
        "f_end": 1695,
        "x0": 36,
        "y0": 536,
        "w": 660,
        "h": 508,
        "title": "Baseplate & VgrG₃–PAAR",
        "bullets": [
            "• 6× TssEFGK + spike (~3.1 MDa)",
            "• Initiation platform · 6GIY / 4MTK",
        ],
        "accent": "#FACC15",
        "builder": "baseplate",
        "tilt_deg": 18.0,
    },
    {
        "name": "pip_06_tssa_hcp",
        "act": "Act 4",
        "f_start": 1695,
        "f_end": 1830,
        "x0": 36,
        "y0": 536,
        "w": 660,
        "h": 508,
        "title": "TssA₁₂ Cap & Hcp₆ Tube",
        "bullets": [
            "• Distal cap guides assembly",
            "• Inner tube rings · 6HS5 / 5MXN",
        ],
        "accent": "#FF6B00",
        "builder": "tssa_hcp",
        "tilt_deg": 20.0,
    },
    # Act 6: Bottom-Left left of extruded Site_05 needle & clear of BR HUD_04
    {
        "name": "pip_07_tssbc_con",
        "act": "Act 6",
        "f_start": 2230,
        "f_end": 2510,
        "x0": 28,
        "y0": 592,
        "w": 560,
        "h": 456,
        "title": "Contracted TssBC Sheath",
        "bullets": [
            "• 6-ring helix exposes TssC",
            "• Compacts 3.78 → 2.18 nm · 3J9G",
        ],
        "accent": "#4ADE80",
        "builder": "tssbc_con",
        "tilt_deg": 22.0,
    },
    {
        "name": "pip_08_clpv",
        "act": "Act 6",
        "f_start": 2510,
        "f_end": 2860,
        "x0": 28,
        "y0": 592,
        "w": 560,
        "h": 456,
        "title": "ClpV₆ AAA+ ATPase",
        "bullets": [
            "• Unfolds contracted sheath (570 kDa)",
            "• Recycles TssBC · 6DJU / 4UQX",
        ],
        "accent": "#F87171",
        "builder": "clpv",
        "tilt_deg": 24.0,
    },
]


def _hex_lin(hex_rgb: str) -> tuple[float, float, float, float]:
    h = hex_rgb.lstrip("#")
    r, g, b = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    s2l = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (s2l(r), s2l(g), s2l(b), 1.0)


def _get_studio_mat(orig_name: str, studio_cache: dict[str, bpy.types.Material]) -> bpy.types.Material:
    if orig_name in studio_cache:
        return studio_cache[orig_name]
    hex_c, rough, coat = STUDIO_MAT_COLORS.get(orig_name, ("#CBD5E1", 0.30, 0.16))
    mat = bpy.data.materials.new("StudioPip_" + orig_name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = _hex_lin(hex_c)
    bsdf.inputs["Roughness"].default_value = rough
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.0
    studio_cache[orig_name] = mat
    return mat


def _convert_obj_to_studio(ob: bpy.types.Object, studio_cache: dict[str, bpy.types.Material]) -> None:
    if ob.data is None:
        return
    for idx, m in enumerate(list(ob.data.materials)):
        mname = m.name if m else "Default"
        ob.data.materials[idx] = _get_studio_mat(mname, studio_cache)


def _load_template(name: str, col: bpy.types.Collection, studio_cache: dict[str, bpy.types.Material]) -> bpy.types.Object:
    with bpy.data.libraries.load(TEMPLATES_BLEND, link=False) as (df, dt):
        dt.objects = [name]
    ob = dt.objects[0]
    assert ob is not None, f"Missing template {name} in {TEMPLATES_BLEND}"
    col.objects.link(ob)
    ob.hide_viewport = False
    ob.hide_render = False
    ob.rotation_mode = "QUATERNION"
    _convert_obj_to_studio(ob, studio_cache)
    return ob


def _build_complex_hierarchy(
    builder: str,
    col: bpy.types.Collection,
    metrics: dict,
    studio_cache: dict[str, bpy.types.Material],
) -> tuple[bpy.types.Object, list[bpy.types.Object], float]:
    """Assemble and center biological complex under `Pivot`, return (pivot, parts, bound_rad)."""
    pivot = bpy.data.objects.new("Pip_Pivot", None)
    col.objects.link(pivot)
    pivot.location = (0.0, 0.0, 0.0)
    pivot.rotation_mode = "XYZ"

    orient = bpy.data.objects.new("Pip_Orient", None)
    col.objects.link(orient)
    orient.parent = pivot
    orient.rotation_euler = (math.radians(90.0), 0.0, 0.0)

    parts: list[bpy.types.Object] = []

    if builder == "ribosome":
        parts.append(_load_template("Mol_Ribosome_70S", col, studio_cache))
    elif builder == "tssbc_ext":
        parts.append(_load_template("Mol_Active_TssBC", col, studio_cache))
    elif builder == "tagx":
        parts.append(_load_template("Mol_Active_TagX", col, studio_cache))
    elif builder == "tssjlm":
        parts.append(_load_template("Mol_Membrane_TssJLM", col, studio_cache))
    elif builder == "baseplate":
        ob_bp = _load_template("Mol_Baseplate_TssEFGK", col, studio_cache)
        ob_sp = _load_template("Mol_Active_VgrG_PAAR", col, studio_cache)
        ob_sp.location = (0.0, float(metrics["vgrg_paar"]["vgrg_dock_y"]), 0.0)
        parts.extend([ob_bp, ob_sp])
    elif builder == "tssa_hcp":
        ob_ta = _load_template("Mol_Active_TssA_Cap", col, studio_cache)
        ob_ta.location = (0.0, 5.2, 0.0)
        parts.append(ob_ta)
        ob_h0 = _load_template("Mol_Active_Hcp_Hexamer", col, studio_cache)
        twist_h = math.radians(metrics["sheath"]["twist_ext_deg"])
        rise_h = float(metrics["sheath"]["rise_ext_nm"])
        for ir, y_h in enumerate((2.2, 2.2 - rise_h, 2.2 - 2.0 * rise_h)):
            ho = ob_h0 if ir == 0 else ob_h0.copy()
            if ir > 0:
                col.objects.link(ho)
            ho.location = (0.0, y_h, 0.0)
            ho.rotation_quaternion = Quaternion(Vector((0.0, 1.0, 0.0)), ir * twist_h)
            parts.append(ho)
    elif builder == "tssbc_con":
        # 6-ring contracted 6-start mini-helix clearly showing TssC surface & helical seams
        ob_b0 = _load_template("Mol_Active_TssBC_Con", col, studio_cache)
        ob_d0 = _load_template("Mol_Active_TssBC_Con_DarkGreen", col, studio_cache)
        r_con = float(metrics["sheath"]["R_con_nm"])
        rise_con = float(metrics["sheath"]["rise_con_nm"])
        twist_con = math.radians(metrics["sheath"]["twist_con_deg"])
        q_tilt = Quaternion(metrics["sheath"]["q_tilt_con_wxyz"])
        first_b, first_d = True, True
        for ir in range(6):
            for s in range(6):
                if s == 0:
                    o_sub = ob_d0 if first_d else ob_d0.copy()
                    if not first_d:
                        col.objects.link(o_sub)
                    first_d = False
                else:
                    o_sub = ob_b0 if first_b else ob_b0.copy()
                    if not first_b:
                        col.objects.link(o_sub)
                    first_b = False
                phi = s * (math.pi / 3.0) + ir * twist_con
                o_sub.location = (r_con * math.cos(phi), (ir - 2.5) * rise_con, -r_con * math.sin(phi))
                o_sub.rotation_quaternion = Quaternion(Vector((0.0, 1.0, 0.0)), phi) @ q_tilt
                parts.append(o_sub)
    elif builder == "clpv":
        parts.append(_load_template("Mol_Active_ClpV_Hexamer", col, studio_cache))
    else:
        raise ValueError(f"Unknown PiP builder: {builder}")

    bpy.context.evaluated_depsgraph_get().update()
    all_pts = []
    for ob in parts:
        m4 = ob.matrix_world
        for v in ob.data.vertices:
            all_pts.append(m4 @ v.co)
    c_bio = Vector((
        0.5 * (min(p.x for p in all_pts) + max(p.x for p in all_pts)),
        0.5 * (min(p.y for p in all_pts) + max(p.y for p in all_pts)),
        0.5 * (min(p.z for p in all_pts) + max(p.z for p in all_pts)),
    ))
    for ob in parts:
        ob.location = ob.location - c_bio
        ob.parent = orient

    bpy.context.evaluated_depsgraph_get().update()
    r_max = 0.0
    for ob in parts:
        mw = ob.matrix_world
        for v in ob.data.vertices:
            d = (mw @ v.co).length
            if d > r_max:
                r_max = d
    return pivot, parts, max(r_max, 2.0)


def _setup_ortho_overlay_scene(scene: bpy.types.Scene, col: bpy.types.Collection, w: int, h: int, cname: str):
    half_x = 3.0
    half_y = half_x * (float(h) / float(w))
    cd = bpy.data.cameras.new(cname)
    cd.type = "ORTHO"
    cd.ortho_scale = 2.0 * half_x
    cam = bpy.data.objects.new(cname, cd)
    cam.location = (0.0, -10.0, 0.0)
    cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    col.objects.link(cam)
    scene.camera = cam

    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 4
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.0
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 0
    return cam, half_x, half_y


def _render_card_backdrop(
    spec: dict,
    scene: bpy.types.Scene,
    tmp_dir: str,
    scale: int = 1,
) -> tuple[np.ndarray, int]:
    """Render PiP dark rounded backdrop + accent bar + title + 2 bullets (no divider line, no ROTATING 3D)."""
    s = float(scale)
    w, h = int(spec["w"]), int(spec["h"])
    col_card = bpy.data.collections.new("PipCardCol")
    scene.collection.children.link(col_card)
    cam, half_x, half_y = _setup_ortho_overlay_scene(scene, col_card, w, h, "Cam_PipCard")

    fb, fr = hud_builders._load_hud_fonts()
    mat_txt = hud_builders._make_hud_material("PipCardTxt", emit_strength=1.18, base_alpha=1.0)
    mat_bg = hud_builders._make_hud_material("PipCardBg", emit_strength=1.0, base_alpha=0.88)

    acc_rgba = hud_builders._hex_lin_rgba(spec["accent"], 1.0)
    tit_rgba = hud_builders._hex_lin_rgba("#F8FAFC", 1.0)
    sub_rgba = hud_builders._hex_lin_rgba("#CBD5E1", 1.0)
    pan_rgba = hud_builders._hex_lin_rgba("#070D19", 1.0)

    px_per_u = float(w) / (2.0 * half_x)
    py_per_u = float(h) / (2.0 * half_y)

    bar_w = (8.0 * s) / px_per_u
    rad = (10.0 * s) / px_per_u
    pad_x = (22.0 * s) / px_per_u
    pad_right = (18.0 * s) / px_per_u
    pad_top = (16.0 * s) / py_per_u

    me_bg = hud_builders._make_rounded_rect_mesh("Pip_CardBg", -half_x, +half_x, -half_y, +half_y, radius=rad, segs=6)
    ob_bg = bpy.data.objects.new("Pip_CardBg", me_bg)
    col_card.objects.link(ob_bg)
    ob_bg.parent = cam
    ob_bg.location = (0.0, 0.0, -5.04)
    ob_bg.color = pan_rgba
    ob_bg.data.materials.append(mat_bg)
    hud_builders._configure_hud_flags(ob_bg)

    me_bar = hud_builders._make_rounded_rect_mesh("Pip_CardBar", -half_x, -half_x + bar_w, -half_y, +half_y, radius=0.35 * bar_w, segs=4)
    ob_bar = bpy.data.objects.new("Pip_CardBar", me_bar)
    col_card.objects.link(ob_bar)
    ob_bar.parent = cam
    ob_bar.location = (0.0, 0.0, -5.02)
    ob_bar.color = acc_rgba
    ob_bar.data.materials.append(mat_txt)
    hud_builders._configure_hud_flags(ob_bar)

    tx = -half_x + bar_w + pad_x
    max_txt_w = (+half_x - pad_right) - tx

    # Title at ~42 px * scale (~30% smaller than main HUD titles; auto-fit width cleanly)
    tit_sz = (42.0 * s) / px_per_u
    t_obj, _, tx1, ty0, ty1 = hud_builders._make_text_obj(
        "Pip_Txt_Tit", spec["title"], fb, tit_sz, 0.0, tit_rgba, mat_txt, col_card, cam, tx, 0.0, z=-5.00, space_line=1.08
    )
    if tx1 > max_txt_w and tx1 > 1e-6:
        fit_sc = max_txt_w / tx1
        bpy.data.objects.remove(t_obj, do_unlink=True)
        tit_sz *= fit_sc * 0.985
        t_obj, _, tx1, ty0, ty1 = hud_builders._make_text_obj(
            "Pip_Txt_Tit", spec["title"], fb, tit_sz, 0.0, tit_rgba, mat_txt, col_card, cam, tx, 0.0, z=-5.00, space_line=1.08
        )
    assert tx + tx1 <= half_x - 0.04, f"Title overflow in {spec['name']}: {tx + tx1:.3f} vs {half_x}"
    t_obj.location.y = (half_y - pad_top) - ty1
    y_cur = t_obj.location.y + ty0 - ((11.0 * s) / py_per_u)

    # Two concise bullets (~29 px * scale regular font) directly below title
    sub_sz_base = (29.0 * s) / px_per_u
    y_bot_u = y_cur
    for bi, b_txt in enumerate(spec["bullets"]):
        bsz = sub_sz_base
        b_obj, _, bx1, by0, by1 = hud_builders._make_text_obj(
            f"Pip_Txt_B{bi}", b_txt, fr, bsz, 0.0, sub_rgba, mat_txt, col_card, cam, tx, 0.0, z=-5.00, space_line=1.10
        )
        if bx1 > max_txt_w and bx1 > 1e-6:
            fit_b = max_txt_w / bx1
            bpy.data.objects.remove(b_obj, do_unlink=True)
            bsz *= fit_b * 0.985
            b_obj, _, bx1, by0, by1 = hud_builders._make_text_obj(
                f"Pip_Txt_B{bi}", b_txt, fr, bsz, 0.0, sub_rgba, mat_txt, col_card, cam, tx, 0.0, z=-5.00, space_line=1.10
            )
        assert tx + bx1 <= half_x - 0.04, f"Bullet {bi} overflow in {spec['name']}: {tx + bx1:.3f} vs {half_x}"
        b_obj.location.y = y_cur - by1
        y_bot_u = b_obj.location.y + by0
        y_cur = y_bot_u - ((8.0 * s) / py_per_u)

    # Tight cap_h ends 2 px * scale below bullet 2 so molecule sits directly below the text with zero wasted void
    cap_h = int(math.ceil((half_y - y_bot_u) * py_per_u)) + int(2 * scale)

    out_png = os.path.join(tmp_dir, f"{spec['name']}_card.png")
    scene.render.filepath = out_png
    bpy.ops.render.render(write_still=True)

    buf = np.empty(w * h * 4, dtype=np.float32)
    load_into_buffer(out_png, buf, w, h)
    rgba_u8 = np.clip(np.rint(buf.reshape(h, w, 4)[::-1] * 255.0), 0, 255).astype(np.uint8)
    return rgba_u8, cap_h


def _render_scalebar_overlay(
    w: int,
    h: int,
    sb_px: float,
    scene: bpy.types.Scene,
    tmp_dir: str,
    name: str,
    scale: int = 1,
) -> np.ndarray:
    """Render transparent crisp physical 10 nm scale bar + label anchored bottom-right of card."""
    s = float(scale)
    col_sb = bpy.data.collections.new("PipSBCol")
    scene.collection.children.link(col_sb)
    cam, half_x, half_y = _setup_ortho_overlay_scene(scene, col_sb, w, h, "Cam_PipSB")

    fb, _ = hud_builders._load_hud_fonts()
    mat_txt = hud_builders._make_hud_material("PipSBTxt", emit_strength=1.18, base_alpha=1.0)
    sb_rgba = hud_builders._hex_lin_rgba("#F8FAFC", 1.0)

    px_per_u = float(w) / (2.0 * half_x)
    py_per_u = float(h) / (2.0 * half_y)

    bar_len_u = max(sb_px / px_per_u, (10.0 * s) / px_per_u)
    bar_h_u = (6.0 * s) / py_per_u
    pad_r = (18.0 * s) / px_per_u
    pad_b = (14.0 * s) / py_per_u

    bx1 = +half_x - pad_r
    bx0 = bx1 - bar_len_u
    by0 = -half_y + pad_b
    by1 = by0 + bar_h_u

    me_sb = hud_builders._make_rounded_rect_mesh("Pip_SB10", bx0, bx1, by0, by1, radius=0.45 * bar_h_u, segs=4)
    o_sb = bpy.data.objects.new("Pip_SB10", me_sb)
    col_sb.objects.link(o_sb)
    o_sb.parent = cam
    o_sb.location = (0.0, 0.0, -5.00)
    o_sb.color = sb_rgba
    o_sb.data.materials.append(mat_txt)
    hud_builders._configure_hud_flags(o_sb)

    lbl_sz = (22.0 * s) / px_per_u
    tmp_lbl, lx0, lx1, ly0, _ = hud_builders._make_text_obj(
        "Pip_SB10_Probe", "10 nm", fb, lbl_sz, 0.0, sb_rgba, mat_txt, col_sb, cam, 0.0, 0.0, z=-5.00, space_line=1.05
    )
    lbl_w = lx1 - lx0
    bpy.data.objects.remove(tmp_lbl, do_unlink=True)

    # Center text above the bar, clamping right edge inside card padding if bar is narrower than text
    lbl_cx = 0.5 * (bx0 + bx1)
    max_lbl_cx = (+half_x - pad_r) - 0.5 * lbl_w
    lbl_cx = min(lbl_cx, max_lbl_cx)
    lbl_y = by1 + ((6.0 * s) / py_per_u) - ly0
    hud_builders._make_text_obj(
        "Pip_SB10_Txt", "10 nm", fb, lbl_sz, 0.0, sb_rgba, mat_txt, col_sb, cam,
        lbl_cx, lbl_y, z=-5.00, space_line=1.05, align_x="CENTER", align_y="TOP_BASELINE",
    )

    out_png = os.path.join(tmp_dir, f"{name}_sb.png")
    scene.render.filepath = out_png
    bpy.ops.render.render(write_still=True)

    buf = np.empty(w * h * 4, dtype=np.float32)
    load_into_buffer(out_png, buf, w, h)
    return np.clip(np.rint(buf.reshape(h, w, 4)[::-1] * 255.0), 0, 255).astype(np.uint8)


def _compute_tight_cam_distance(
    parts: list[bpy.types.Object],
    w: int,
    mol_h: int,
    tilt_rad: float,
    lens: float = 55.0,
    sensor_w: float = 36.0,
    fill_frac: float = 0.93,
    scale: int = 1,
) -> tuple[float, float]:
    """Solve exact camera distance so 3D rotating molecule fills ~93% of (w x mol_h) without clipping."""
    bpy.context.evaluated_depsgraph_get().update()
    pts_world = []
    for ob in parts:
        mw = ob.matrix_world
        pts_world.extend(np.asarray([tuple(mw @ v.co) for v in ob.data.vertices], dtype=np.float64))
    pts = np.asarray(pts_world, dtype=np.float64)
    # Sample extreme convex directions cleanly (fast exact check across 24 yaw angles)
    if len(pts) > 2500:
        stride = max(1, len(pts) // 2500)
        pts = pts[::stride]

    ct, st = math.cos(tilt_rad), math.sin(tilt_rad)
    # Camera looks along fwd = (0, +ct, -st); right = (1, 0, 0); up = (0, +st, +ct)
    half_sw = 0.5 * sensor_w
    half_sh = half_sw * (float(mol_h) / float(w))
    target_nx = fill_frac * (float(w - 20 * scale) / float(w))
    target_ny = fill_frac * (float(mol_h - 8 * scale) / float(mol_h))

    angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    r_est = float(np.linalg.norm(pts, axis=1).max())
    dist = max(r_est * (lens / min(half_sw, half_sh)), r_est * 2.2)

    for _ in range(5):
        max_nx = 0.0
        max_ny = 0.0
        for c_a, s_a in zip(ca, sa):
            xr = pts[:, 0] * c_a - pts[:, 1] * s_a
            yr = pts[:, 0] * s_a + pts[:, 1] * c_a
            zr = pts[:, 2]
            depth = np.maximum(dist + yr * ct - zr * st, 1.0)
            y_cam = yr * st + zr * ct
            nx = float(np.abs(xr / depth).max()) * (lens / half_sw)
            ny = float(np.abs(y_cam / depth).max()) * (lens / half_sh)
            if nx > max_nx:
                max_nx = nx
            if ny > max_ny:
                max_ny = ny
        dist_scale = max(max_nx / target_nx, max_ny / target_ny)
        dist *= max(dist_scale, 0.25)

    # Ensure physical 10 nm bar stays comfortably inside <= 40% of card width
    min_dist_sb = 10.0 * lens / (sensor_w * 0.40)
    dist = max(dist, min_dist_sb)
    sb_px = 10.0 * (float(w) * lens) / (sensor_w * dist)
    return float(dist), float(sb_px)


def _bake_unique_subsurf(parts: list[bpy.types.Object], col: bpy.types.Collection, lvl: int) -> None:
    """Bake Catmull-Clark SUBSURF once per unique mesh datablock so 120 turntable frames incur zero CPU subdivision."""
    if lvl <= 0:
        return
    seen_meshes: dict[bpy.types.Mesh, bpy.types.Mesh] = {}
    old_meshes: list[bpy.types.Mesh] = []
    for ob in parts:
        if ob.type != "MESH" or ob.data is None:
            continue
        src_me = ob.data
        if src_me not in seen_meshes:
            tmp_ob = bpy.data.objects.new(src_me.name + "_TmpBake", src_me)
            col.objects.link(tmp_ob)
            mod = tmp_ob.modifiers.new("HQ_Subsurf", "SUBSURF")
            mod.levels = int(lvl)
            mod.render_levels = int(lvl)
            if hasattr(mod, "uv_smooth"):
                mod.uv_smooth = "NONE"
            if hasattr(mod, "boundary_smooth"):
                mod.boundary_smooth = "PRESERVE_CORNERS"
            dg = bpy.context.evaluated_depsgraph_get()
            dg.update()
            baked_me = bpy.data.meshes.new_from_object(tmp_ob.evaluated_get(dg))
            baked_me.name = src_me.name + f"_Sub{lvl}"
            if len(baked_me.materials) == 0:
                for mat in src_me.materials:
                    baked_me.materials.append(mat)
            for p in baked_me.polygons:
                p.use_smooth = True
            bpy.data.objects.remove(tmp_ob, do_unlink=True)
            seen_meshes[src_me] = baked_me
            old_meshes.append(src_me)
        ob.data = seen_meshes[src_me]
    for old_me in old_meshes:
        if old_me.users == 0:
            bpy.data.meshes.remove(old_me)


def render_single_pip(
    spec: dict,
    metrics: dict,
    tmp_root: str,
    out_dir: str,
    prev_dir: str,
    engine: str,
    samples: int,
    scale: int = 1,
    look: str = "standard",
    gpu_index: str | int | None = None,
) -> dict:
    spec = dict(spec)
    spec["x0"] = int(spec["x0"]) * int(scale)
    spec["y0"] = int(spec["y0"]) * int(scale)
    spec["w"] = int(spec["w"]) * int(scale)
    spec["h"] = int(spec["h"]) * int(scale)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    for attr in ("use_raytracing", "use_gtao"):
        if hasattr(scene.eevee, attr):
            setattr(scene.eevee, attr, False)
    if hasattr(scene.eevee, "use_shadows"):
        scene.eevee.use_shadows = True

    world = bpy.data.worlds.new("PipWorld")
    scene.world = world
    world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    if engine == "cycles" and look == "high":
        bg.inputs["Color"].default_value = _hex_lin("#040812")
        bg.inputs["Strength"].default_value = 0.12
    elif engine == "cycles":
        bg.inputs["Color"].default_value = _hex_lin("#060B16")
        bg.inputs["Strength"].default_value = 0.16
    else:
        bg.inputs["Color"].default_value = _hex_lin("#0E182B")
        bg.inputs["Strength"].default_value = 0.24

    t_dir = os.path.join(tmp_root, spec["name"])
    os.makedirs(t_dir, exist_ok=True)
    w, h = int(spec["w"]), int(spec["h"])

    # 1. Card backdrop + tight dynamic text caption height (rendered crisp @ exposure=0.0)
    card_rgba, cap_h = _render_card_backdrop(spec, scene, t_dir, scale=scale)
    mol_h = h - cap_h
    assert mol_h >= 180 * scale, f"Molecule region too short for {spec['name']}: cap_h={cap_h}, h={h}"

    # Clear card objects before setting up 3D rotating molecule render
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    # 2. Build molecule complex + compute exact perspective distance + 10 nm scale bar
    col_mol = bpy.data.collections.new("PipMol")
    scene.collection.children.link(col_mol)
    studio_cache: dict[str, bpy.types.Material] = {}
    pivot, parts, r_bound = _build_complex_hierarchy(spec["builder"], col_mol, metrics, studio_cache)
    if look in ("med", "high", "cinema"):
        sub_lvl = 1 if spec["builder"] == "tssbc_con" else 2
        _bake_unique_subsurf(parts, col_mol, sub_lvl)

    lens = 55.0
    tilt = math.radians(spec["tilt_deg"])
    dist, sb_10nm_px = _compute_tight_cam_distance(parts, w, mol_h, tilt, lens=lens, scale=scale)

    # Temporarily hide 3D molecule collection while rendering transparent 10 nm scale bar @ exposure=0.0
    col_mol.hide_render = True
    try:
        sb_rgba = _render_scalebar_overlay(w, h, sb_10nm_px, scene, t_dir, spec["name"], scale=scale)
    finally:
        col_mol.hide_render = False
    for c_old in [bpy.data.collections.get("PipSBCol")]:
        if c_old is not None:
            for o in list(c_old.objects):
                bpy.data.objects.remove(o, do_unlink=True)
            bpy.data.collections.remove(c_old)

    # 3. Configure camera & cell-matched lighting / engine settings for 3D molecule turntable
    cam_pos = Vector((0.0, -dist * math.cos(tilt), dist * math.sin(tilt)))
    cd = bpy.data.cameras.new("Cam_PipMol")
    cd.lens = lens
    cd.sensor_width = 36.0
    cd.sensor_fit = "HORIZONTAL"
    cd.clip_start = 0.5
    cd.clip_end = 5000.0
    cam = bpy.data.objects.new("Cam_PipMol", cd)
    cam.location = cam_pos
    fwd = (-cam_pos).normalized()
    right = fwd.cross(Vector((0.0, 0.0, 1.0))).normalized()
    up = right.cross(fwd).normalized()
    cam.rotation_euler = Matrix((right, up, -fwd)).transposed().to_euler()
    col_mol.objects.link(cam)
    scene.camera = cam

    scale_d = (dist / 90.0) ** 2
    if engine == "cycles":
        if look == "high":
            light_rig = (
                ("PipKey", Vector((-0.55, -0.75, +0.65)).normalized(), 58000.0, 1.1 * r_bound, (1.0, 0.96, 0.90), True),
                ("PipFill", Vector((+0.70, -0.50, -0.25)).normalized(), 14000.0, 1.4 * r_bound, (0.50, 0.74, 1.0), False),
                ("PipRim", Vector((+0.15, +0.85, +0.45)).normalized(), 38000.0, 1.1 * r_bound, (0.74, 0.92, 1.0), False),
            )
        else:
            light_rig = (
                ("PipKey", Vector((-0.55, -0.75, +0.65)).normalized(), 52000.0, 1.1 * r_bound, (1.0, 0.96, 0.90), True),
                ("PipFill", Vector((+0.70, -0.50, -0.25)).normalized(), 16000.0, 1.4 * r_bound, (0.50, 0.74, 1.0), False),
                ("PipRim", Vector((+0.15, +0.85, +0.45)).normalized(), 30000.0, 1.1 * r_bound, (0.84, 0.95, 1.0), False),
            )
    else:
        if look == "cinema":
            light_rig = (
                ("PipKey", Vector((-0.50, -0.80, +0.55)).normalized(), 115000.0, 1.6 * r_bound, (1.0, 0.96, 0.90), True),
                ("PipFill", Vector((+0.65, -0.70, -0.35)).normalized(), 44000.0, 2.0 * r_bound, (0.76, 0.88, 1.0), False),
                ("PipRim", Vector((+0.15, +0.85, +0.45)).normalized(), 74000.0, 1.4 * r_bound, (0.80, 0.94, 1.0), False),
            )
        else:
            light_rig = (
                ("PipKey", Vector((-0.50, -0.80, +0.55)).normalized(), 110000.0, 1.6 * r_bound, (1.0, 0.96, 0.92), True),
                ("PipFill", Vector((+0.65, -0.70, -0.35)).normalized(), 44000.0, 2.0 * r_bound, (0.78, 0.89, 1.0), False),
                ("PipRim", Vector((+0.15, +0.85, +0.45)).normalized(), 65000.0, 1.4 * r_bound, (0.84, 0.95, 1.0), False),
            )

    for lname, off_dir, en_base, sz, col_rgb, use_shad in light_rig:
        ld = bpy.data.lights.new(lname, "AREA")
        if look in ("med", "high", "cinema"):
            ld.shape = "DISK"
        ld.energy = en_base * scale_d
        ld.size = max(sz, 10.0)
        ld.color = col_rgb
        ld.use_shadow = use_shad
        lo = bpy.data.objects.new(lname, ld)
        lo.location = off_dir * (1.25 * dist)
        lo.rotation_euler = (-off_dir).to_track_quat("-Z", "Y").to_euler()
        col_mol.objects.link(lo)

    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"

    if engine == "cycles":
        clo.configure_cycles_device(scene, device_pref="auto", gpu_index=gpu_index)
        if look == "high":
            clo.apply_cycles_material_lookdev(bpy.data.materials, prefixes=("StudioPip_",), ao_factor=0.36, ao_samples=16)
            clo.apply_tiered_biological_shaders(bpy.data.materials, look_tier="high", ao_samples=16)
            scene.cycles.adaptive_threshold = 0.010
            scene.cycles.max_bounces = 6
            scene.cycles.diffuse_bounces = 3
            scene.cycles.glossy_bounces = 3
        elif look == "med":
            clo.apply_cycles_material_lookdev(bpy.data.materials, prefixes=("StudioPip_",), ao_factor=0.32, ao_samples=12)
            clo.apply_tiered_biological_shaders(bpy.data.materials, look_tier="med", ao_samples=12)
            scene.cycles.adaptive_threshold = 0.015
            scene.cycles.max_bounces = 6
            scene.cycles.diffuse_bounces = 3
            scene.cycles.glossy_bounces = 3
        else:
            clo.apply_cycles_material_lookdev(bpy.data.materials, prefixes=("StudioPip_",), ao_factor=0.25)
            scene.cycles.adaptive_threshold = 0.025
            scene.cycles.max_bounces = 4
            scene.cycles.diffuse_bounces = 2
            scene.cycles.glossy_bounces = 2
        scene.view_settings.exposure = 0.25
        scene.cycles.samples = int(samples)
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.use_denoising = True
        if hasattr(scene.cycles, "denoiser"):
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
        if hasattr(scene.cycles, "denoising_use_gpu"):
            scene.cycles.denoising_use_gpu = scene.cycles.device == "GPU"
        scene.cycles.transmission_bounces = 2
        scene.cycles.transparent_max_bounces = 16
        scene.render.use_persistent_data = True
    else:
        scene.render.engine = "BLENDER_EEVEE"
        scene.eevee.taa_render_samples = int(samples)
        if hasattr(scene.eevee, "use_raytracing"):
            scene.eevee.use_raytracing = True
        if hasattr(scene.eevee, "ray_tracing_method"):
            scene.eevee.ray_tracing_method = "SCREEN"
        if hasattr(scene.eevee, "ray_tracing_options"):
            rto = scene.eevee.ray_tracing_options
            if hasattr(rto, "resolution_scale"):
                rto.resolution_scale = "2"
            if hasattr(rto, "screen_trace_quality"):
                rto.screen_trace_quality = 0.25
            if hasattr(rto, "use_denoise"):
                rto.use_denoise = True
        if hasattr(scene.eevee, "use_fast_gi"):
            scene.eevee.use_fast_gi = False
        if hasattr(scene.eevee, "use_gtao"):
            scene.eevee.use_gtao = True
        if hasattr(scene.eevee, "gtao_distance"):
            scene.eevee.gtao_distance = 140.0
        if hasattr(scene.eevee, "shadow_step_count"):
            scene.eevee.shadow_step_count = 6
        if hasattr(scene.eevee, "shadow_ray_count"):
            scene.eevee.shadow_ray_count = 2
        if hasattr(scene.eevee, "shadow_pool_size"):
            scene.eevee.shadow_pool_size = "512"
        if hasattr(scene.eevee, "shadow_resolution_scale"):
            scene.eevee.shadow_resolution_scale = 1.0
        if look == "cinema":
            clo.apply_cycles_material_lookdev(bpy.data.materials, prefixes=("StudioPip_",), ao_factor=0.25, ao_samples=8)
            clo.apply_tiered_biological_shaders(bpy.data.materials, look_tier="cinema", ao_samples=8)
            for mat in bpy.data.materials:
                if not mat.name.startswith("StudioPip_") or not mat.node_tree:
                    continue
                ao_mix = mat.node_tree.nodes.get("LD_AO_Mix")
                if ao_mix is not None:
                    ao_mix.inputs["Factor"].default_value = 0.25
                if mat.name.startswith("StudioPip_Mat_Active_"):
                    bsdf_p = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                    if bsdf_p is not None:
                        bsdf_p.inputs["Roughness"].default_value = 0.26
            scene.view_settings.exposure = 0.0
        else:
            scene.view_settings.exposure = 0.0

    scene.render.resolution_x = w
    scene.render.resolution_y = mol_h
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 0

    mol_frames = np.empty((N_TURNTABLE_FRAMES, mol_h, w, 4), dtype=np.uint8)
    buf = np.empty(w * mol_h * 4, dtype=np.float32)
    tmp_png = os.path.join(t_dir, "mol_step.png")
    scene.render.filepath = tmp_png

    for k in range(N_TURNTABLE_FRAMES):
        pivot.rotation_euler.z = 2.0 * math.pi * (float(k) / float(N_TURNTABLE_FRAMES))
        bpy.ops.render.render(write_still=True)
        load_into_buffer(tmp_png, buf, w, mol_h)
        mol_frames[k] = np.clip(np.rint(buf.reshape(mol_h, w, 4)[::-1] * 255.0), 0, 255).astype(np.uint8)

    # Save preview PNG of card + frame 0 + 10 nm scale bar onto #0A1120 water backdrop
    prev_bg = np.full((h, w, 3), (10, 17, 32), dtype=np.float32) / 255.0
    c_a = card_rgba[..., 3:4].astype(np.float32) / 255.0
    comp = (card_rgba[..., :3].astype(np.float32) / 255.0) * c_a + prev_bg * (1.0 - c_a)
    m_a = mol_frames[0, ..., 3:4].astype(np.float32) / 255.0
    comp[cap_h:, :, :] = (mol_frames[0, ..., :3].astype(np.float32) / 255.0) * m_a + comp[cap_h:, :, :] * (1.0 - m_a)
    s_a = sb_rgba[..., 3:4].astype(np.float32) / 255.0
    comp = (sb_rgba[..., :3].astype(np.float32) / 255.0) * s_a + comp * (1.0 - s_a)
    prev_png = os.path.join(prev_dir, f"{spec['name']}.png")
    save_png_u8(np.clip(np.rint(comp * 255.0), 0, 255).astype(np.uint8), prev_png)

    npz_path = os.path.join(out_dir, f"{spec['name']}.npz")
    np.savez_compressed(npz_path, card_rgba=card_rgba, mol_frames_rgba=mol_frames, scalebar_rgba=sb_rgba)

    meta = {
        "schema_version": SCHEMA_VERSION,
        "scale": int(scale),
        "res_w": 1920 * int(scale),
        "res_h": 1080 * int(scale),
        "engine": engine,
        "samples": int(samples),
        "look": look,
        "name": spec["name"],
        "act": spec["act"],
        "f_start": int(spec["f_start"]),
        "f_end": int(spec["f_end"]),
        "x0": int(spec["x0"]),
        "y0": int(spec["y0"]),
        "w": w,
        "h": h,
        "cap_h": cap_h,
        "mol_h": mol_h,
        "n_rot": N_TURNTABLE_FRAMES,
        "rot_step": ROT_STEP_PER_VIDEO_FRAME,
        "npz": f"{spec['name']}.npz",
        "r_bound_nm": round(r_bound, 2),
        "dist_nm": round(dist, 1),
        "sb_10nm_px": round(sb_10nm_px, 1),
    }
    meta_path = os.path.join(out_dir, f"{spec['name']}.meta.json")
    with open(meta_path, "w") as fm:
        json.dump(meta, fm, indent=2)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Render 8 rotating 3D molecular legend PiP turntables.")
    ap.add_argument("--only", default="", help="Comma-separated PiP names to render")
    ap.add_argument("--engine", choices=("eevee", "cycles"), default="eevee", help="Render engine matching main cell (default: eevee)")
    ap.add_argument("--samples", type=int, default=None, help="Samples per pixel (default: 24 eevee / 36 cycles)")
    ap.add_argument("--scale", type=int, choices=(1, 2), default=1, help="Resolution scale factor: 1 for 1080p, 2 for 4K (default: 1)")
    ap.add_argument("--look", choices=("standard", "med", "high", "cinema"), default="standard", help="Look-dev upgrade tier (default: standard)")
    ap.add_argument("--gpu-index", default=os.environ.get("T6SS_GPU_INDEX", "all"), help="GPU index selector for Cycles ('all', '0', '1', ...)")
    ap.add_argument("--variant", choices=("full", "short"), default=os.environ.get("T6SS_VARIANT", "full"), help="Animation variant: full or short (default: full)")
    ap.add_argument("--out-dir", default=OUT_DIR, help="Output directory for PiP NPZs, manifest.json & previews")
    ap.add_argument("--merge-manifest", action="store_true", help="Assemble manifest.json from *.meta.json files and exit")
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:])

    pip_specs = [dict(sp) for sp in PIP_SPECS]
    if args.variant == "short":
        short_windows = {"pip_01_ribosome": (910, 995), "pip_02_tssbc_ext": (995, 1080)}
        for sp in pip_specs:
            if sp["name"] in short_windows:
                sp["f_start"], sp["f_end"] = short_windows[sp["name"]]

    out_dir = os.path.abspath(args.out_dir)
    prev_dir = os.path.join(out_dir, "previews")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(prev_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.json")
    samples = int(args.samples) if args.samples is not None else (36 if args.engine == "cycles" else 24)
    fb_path, fr_path = hud_builders.resolve_hud_font_paths()
    font_bold_name = os.path.basename(fb_path) if fb_path else ""
    font_reg_name = os.path.basename(fr_path) if fr_path else ""
    print(f"[legend_pips] scale={args.scale} ({1920*args.scale}x{1080*args.scale}) look={args.look} | Fonts: bold={fb_path or 'Bfont'}, reg={fr_path or 'Bfont'}", flush=True)

    if args.merge_manifest:
        entries = []
        for spec in pip_specs:
            mp = os.path.join(out_dir, f"{spec['name']}.meta.json")
            if os.path.isfile(mp):
                with open(mp, "r") as fm:
                    entries.append(json.load(fm))
        merge_scale = int(entries[0].get("scale", args.scale)) if entries else int(args.scale)
        merge_look = entries[0].get("look", args.look) if entries else args.look
        with open(manifest_path, "w") as f_man:
            json.dump(
                {
                    "schema_version": SCHEMA_VERSION,
                    "scale": merge_scale,
                    "res_w": 1920 * merge_scale,
                    "res_h": 1080 * merge_scale,
                    "engine": args.engine,
                    "samples": samples,
                    "look": merge_look,
                    "font_bold": font_bold_name,
                    "font_reg": font_reg_name,
                    "n_rot_default": N_TURNTABLE_FRAMES,
                    "pips": entries,
                },
                f_man,
                indent=2,
            )
        print(f"MERGED_MANIFEST_OK ({len(entries)}/{len(pip_specs)} pips)")
        return 0

    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only.strip() else None
    with open(METRICS_JSON, "r") as fm:
        metrics = json.load(fm)

    t0 = time.perf_counter()
    tmp_root = tempfile.mkdtemp(prefix="v4_pips_")
    entries = []
    try:
        for spec in pip_specs:
            if only is not None and spec["name"] not in only:
                continue
            ts = time.perf_counter()
            meta = render_single_pip(
                spec, metrics, tmp_root, out_dir, prev_dir, args.engine, samples, scale=args.scale, look=args.look, gpu_index=args.gpu_index
            )
            entries.append(meta)
            sz_mb = os.path.getsize(os.path.join(out_dir, meta["npz"])) / (1024.0 * 1024.0)
            print(
                f"PIPS_OK {meta['name']:18s} [{args.engine}:{samples} look={args.look} @ scale={args.scale}]: cap_h={meta['cap_h']} "
                f"dist={meta['dist_nm']:.1f}nm sb10={meta['sb_10nm_px']:.1f}px size={sz_mb:.2f}MB "
                f"elapsed={time.perf_counter()-ts:.1f}s",
                flush=True,
            )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    if only is None:
        all_entries = []
        for spec in pip_specs:
            mp = os.path.join(out_dir, f"{spec['name']}.meta.json")
            if os.path.isfile(mp):
                with open(mp, "r") as fm:
                    all_entries.append(json.load(fm))
        with open(manifest_path, "w") as f_man:
            json.dump(
                {
                    "schema_version": SCHEMA_VERSION,
                    "scale": int(args.scale),
                    "res_w": 1920 * int(args.scale),
                    "res_h": 1080 * int(args.scale),
                    "engine": args.engine,
                    "samples": samples,
                    "look": args.look,
                    "font_bold": font_bold_name,
                    "font_reg": font_reg_name,
                    "n_rot_default": N_TURNTABLE_FRAMES,
                    "pips": all_entries,
                },
                f_man,
                indent=2,
            )

    print(
        f"RENDER_LEGEND_PIPS_DONE ({len(entries)} pips, {args.engine}@{samples}, look={args.look}, "
        f"{1920*args.scale}x{1080*args.scale}) in {time.perf_counter()-t0:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
