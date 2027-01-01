# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Offline zero-rebake patcher: create independent flagellum-free T6SS_Animation_Short.blend.

Reads T6SS_Animation.blend read-only,
removes all flagellar motor objects/cutters/lights/HUDs, closes the left pole openings in
Outer_Membrane / Inner_Plasma_Membrane / Cytoplasmic_Lining / Peptidoglycan_Sacculus /
OM_LPS_O_Antigen_Layer without touching any packed Geometry Nodes simulation caches,
shortens the intro timeline to frames 765..7700 (centered outside view -> cell opening ->
aligned with Full f=925..7700 T6SS + fluorescence movie), rebuilds HUD_00_Vibrio_Facts without
flagella references, saves animations/short/T6SS_Animation_Short.blend, and reloads to verify.
"""

import argparse
import json
import math
import os
import random
import sys
import numpy as np
import bpy
import bmesh
from mathutils import Quaternion, Vector

SHORT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SHORT_DIR))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
DATA_DIR = os.path.join(REPO_ROOT, "data")
ORIG_BLEND = os.path.join(REPO_ROOT, "T6SS_Animation.blend")
OUT_BLEND = os.path.join(SHORT_DIR, "T6SS_Animation_Short.blend")
TIMELINE_JSON = os.path.join(DATA_DIR, "v4_scene_timeline.json")

if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from gn_builders import (  # noqa: E402
    CYTO_DEPTH,
    IM_DEPTH,
    L_HALF,
    OM_THICK,
    PG_DEPTH,
    R_OM_MID,
    spine_frame,
    vibrio_radius_and_slope,
    vibrio_surface_point_normal,
)
import hud_builders  # noqa: E402

NEW_FRAME_START = 765
NEW_TOTAL_FRAMES = 7700
INTRO_CELL_LOC = Vector((-20.0, -(3900.0 * 45.0 / 36.0), 165.0))


def _set_smooth_clamped_handles(action_owner) -> None:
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
                    fc.update()


def _remove_collection_recursive(col_name: str) -> int:
    col = bpy.data.collections.get(col_name)
    if col is None:
        return 0
    removed = 0
    objs = list(col.all_objects)
    for ob in objs:
        bpy.data.objects.remove(ob, do_unlink=True)
        removed += 1

    def _unlink_col(c):
        for ch in list(c.children):
            _unlink_col(ch)
        bpy.data.collections.remove(c)

    _unlink_col(col)
    return removed


def _make_closed_shell_mesh(name: str, depth_inward: float, thick: float, mat, env_col) -> bpy.types.Mesh:
    """Build closed vibrio shell mesh matching build_vibrio_scene.py without pole portal cutouts."""
    n_s, n_circ = 116, 72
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

    raw_me = bpy.data.meshes.new(name + "_TmpRaw")
    bm.to_mesh(raw_me)
    bm.free()

    tmp_ob = bpy.data.objects.new(name + "_TmpBuild", raw_me)
    env_col.objects.link(tmp_ob)
    if mat is not None:
        tmp_ob.data.materials.append(mat)
    sol = tmp_ob.modifiers.new("Shell", "SOLIDIFY")
    sol.thickness = thick
    sol.offset = -1.0
    sol.use_even_offset = True
    sol.use_rim = True

    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    baked_me = bpy.data.meshes.new_from_object(tmp_ob.evaluated_get(dg))
    baked_me.name = name + "_Mesh_Closed"
    baked_me.materials.clear()
    if mat is not None:
        baked_me.materials.append(mat)
    for p in baked_me.polygons:
        p.use_smooth = True
        p.material_index = 0

    bpy.data.objects.remove(tmp_ob, do_unlink=True)
    bpy.data.meshes.remove(raw_me)
    return baked_me


def _rebuild_closed_pg_mesh(open_static_sites: list[dict], mats) -> bpy.types.Mesh:
    """Rebuild continuous uniform 5.5 nm Peptidoglycan_Sacculus wire mesh across both closed poles."""
    import gn_builders as gb
    from patch_pg_and_cyto import build_uniform_pg_mesh

    pg_excl = [(Vector(st["p_om"]), 17.0) for st in open_static_sites]
    m_pg = build_uniform_pg_mesh(gb, spacing_nm=5.5, exclude_spheres=pg_excl, mesh_name="Peptidoglycan_Sacculus_WireMesh_Closed")
    for mat in mats:
        m_pg.materials.append(mat)
    return m_pg


def _patch_lps_pole_cap(lps_obj: bpy.types.Object, p_pole_om: Vector) -> int:
    """Append ~14 deterministic LPS points over the left pole cap (s in [-L_HALF+1, -L_HALF+16])."""
    old_me = lps_obj.data
    n_old = len(old_me.vertices)
    coords = np.empty(n_old * 3, dtype=np.float32)
    old_me.vertices.foreach_get("co", coords)
    old_pts = coords.reshape(n_old, 3).tolist()

    old_quats_arr = np.empty(n_old * 4, dtype=np.float32)
    old_me.attributes["quat_surf"].data.foreach_get("value", old_quats_arr)
    old_quats = old_quats_arr.reshape(n_old, 4).tolist()

    rng = random.Random(20261212)

    def _rand_unit() -> Vector:
        v = Vector((rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)))
        return v.normalized() if v.length > 1e-4 else Vector((1.0, 0.0, 0.0))

    new_pts = []
    new_quats = []
    tries = 0
    while len(new_pts) < 14 and tries < 2000:
        tries += 1
        s = rng.uniform(-L_HALF + 1.0, -L_HALF + 16.0)
        r_om, dr_ds = vibrio_radius_and_slope(s)
        w_area = (r_om / R_OM_MID) * math.sqrt(1.0 + dr_ds * dr_ds)
        if rng.random() > min(1.0, w_area):
            continue
        psi = rng.uniform(0.0, 2.0 * math.pi)
        pt, n_out = vibrio_surface_point_normal(s, psi, depth_inward=0.2)
        if (pt - p_pole_om).length > 95.0:
            continue
        q_n = n_out.to_track_quat("Y", "Z")
        tilt = Quaternion(_rand_unit(), rng.uniform(-0.14, 0.14))
        spin = Quaternion(n_out, rng.uniform(0.0, 2.0 * math.pi))
        q = spin @ tilt @ q_n
        new_pts.append(tuple(pt))
        new_quats.append((float(q.w), float(q.x), float(q.y), float(q.z)))

    all_pts = old_pts + new_pts
    all_quats = old_quats + new_quats
    new_me = bpy.data.meshes.new("OM_LPS_O_Antigen_Layer_Mesh_Closed")
    new_me.from_pydata(all_pts, [], [])
    for mat in old_me.materials:
        new_me.materials.append(mat)
    at_q = new_me.attributes.new("quat_surf", "QUATERNION", "POINT")
    at_q.data.foreach_set("value", np.asarray(all_quats, dtype=np.float32).ravel())

    lps_obj.data = new_me
    bpy.data.meshes.remove(old_me)
    return len(new_pts)


def _rebuild_vibrio_facts_hud(cam_narrative: bpy.types.Object) -> None:
    """Build shortened T6SS-focused HUD_00_Vibrio_Facts reusing packed HUD materials and fonts."""
    col_hud = bpy.data.collections.get("Annotations_HUD") or bpy.context.scene.collection
    mat_text = bpy.data.materials.get("Mat_HUD_Text") or hud_builders._make_hud_material(
        "Mat_HUD_Text", emit_strength=1.18, base_alpha=1.0
    )
    mat_card = bpy.data.materials.get("Mat_HUD_Card") or hud_builders._make_hud_material(
        "Mat_HUD_Card", emit_strength=1.0, base_alpha=0.95
    )
    font_bold, font_reg = hud_builders._load_hud_fonts()
    font_bold_italic = hud_builders._load_hud_italic_font()

    spec = {
        "id": "HUD_00_Vibrio_Facts",
        "target_col": col_hud,
        "mat_card": mat_card,
        "title": "Vibrio cholerae",
        "title_italic": True,
        "subtitle": "Gram-negative pathogen",
        "accent": "#38BDF8",
        "f_in": 770,
        "f_out": 860,
        "stagger": 10,
        "fade_in_f": 8,
        "fade_out_f": 12,
        "anchor_x": "LEFT",
        "x_anchor": -3.08,
        "anchor_mode": "TOP",
        "y_anchor": 1.70,
        "title_size": 0.220,
        "sub_size": 0.136,
        "body_size": 0.156,
        "gap_after_title": 0.056,
        "gap_after_sub": 0.084,
        "gap_bullet": 0.066,
        "pad_left": 0.14,
        "pad_right": 0.13,
        "pad_top": 0.11,
        "pad_bot": 0.11,
        "bullets": [
            "• Gram-negative curved rod — 0.7–1.0 µm wide, 1.8–3.0 µm long.",
            "• Type VI Secretion System (T6SS) injects toxins into bacteria & eukaryotes.",
        ],
    }

    cid = spec["id"]
    f_in = spec["f_in"]
    f_out = spec["f_out"]
    accent_rgba = hud_builders._hex_lin_rgba(spec["accent"], 1.0)
    title_rgba = hud_builders._hex_lin_rgba(spec["accent"], 1.0)
    sub_rgba = hud_builders._hex_lin_rgba("#94A3B8", 1.0)
    body_rgba = hud_builders._hex_lin_rgba("#EAF2FF", 1.0)
    panel_rgba = hud_builders._hex_lin_rgba("#070D19", 1.0)

    placed = []
    t_obj, t_xmin, t_xmax, t_ymin, t_ymax = hud_builders._make_text_obj(
        f"{cid}_Title", spec["title"], font_bold_italic, spec["title_size"], 0.0,
        title_rgba, mat_text, col_hud, cam_narrative, 0.0, 0.0, space_line=1.12,
    )
    placed.append((t_obj, title_rgba, f_in, 0.0, 0.0, 0.0, t_xmin, t_xmax, t_ymin, t_ymax))
    prev_bot = t_ymin

    s_obj, s_xmin, s_xmax, s_ymin, s_ymax = hud_builders._make_text_obj(
        f"{cid}_Subtitle", spec["subtitle"], font_reg, spec["sub_size"], 0.0,
        sub_rgba, mat_text, col_hud, cam_narrative, 0.0, 0.0, space_line=1.12,
    )
    sub_y = prev_bot - spec["gap_after_title"] - s_ymax
    s_obj.location.y = sub_y
    placed.append((s_obj, sub_rgba, f_in + 3, 0.0, 0.0, sub_y, s_xmin, s_xmax, s_ymin, s_ymax))
    prev_bot = sub_y + s_ymin

    for b_idx, b_text in enumerate(spec["bullets"]):
        gap = spec["gap_after_sub"] if b_idx == 0 else spec["gap_bullet"]
        f_start_b = f_in + 7 + b_idx * spec["stagger"]
        b_obj, b_xmin, b_xmax, b_ymin, b_ymax = hud_builders._make_text_obj(
            f"{cid}_B{b_idx + 1}", b_text, font_reg, spec["body_size"], 0.0,
            body_rgba, mat_text, col_hud, cam_narrative, 0.0, 0.0, space_line=1.16,
        )
        b_y = prev_bot - gap - b_ymax
        b_obj.location.y = b_y
        placed.append((b_obj, body_rgba, f_start_b, -0.025, 0.0, b_y, b_xmin, b_xmax, b_ymin, b_ymax))
        prev_bot = b_y + b_ymin

    content_w = max(item[4] + item[7] for item in placed)
    card_w = content_w + spec["pad_left"] + spec["pad_right"]
    card_x0 = float(spec["x_anchor"])
    card_x1 = card_x0 + card_w

    top_world = max(item[5] + item[9] for item in placed)
    bot_world = min(item[5] + item[8] for item in placed)
    card_h = (top_world - bot_world) + spec["pad_top"] + spec["pad_bot"]
    card_y1 = float(spec["y_anchor"])
    card_y0 = card_y1 - card_h

    shift_x = card_x0 + spec["pad_left"]
    shift_y = (card_y1 - spec["pad_top"]) - top_world

    for obj, rgba, fi, sdy, x_rel, y0, _, _, _, _ in placed:
        obj.location.x = x_rel + shift_x
        obj.location.y = y0 + shift_y
        hud_builders._keyframe_hud_lifecycle(
            obj, rgba, fi, f_out, base_y=y0 + shift_y, total_frames=NEW_TOTAL_FRAMES,
            slide_dy=sdy, fade_in_f=spec["fade_in_f"], fade_out_f=spec["fade_out_f"],
        )

    me_bg = hud_builders._make_rounded_rect_mesh(f"{cid}_Panel", card_x0, card_x1, card_y0, card_y1, radius=0.052, segs=6)
    bg_obj = bpy.data.objects.new(f"{cid}_Panel", me_bg)
    col_hud.objects.link(bg_obj)
    bg_obj.parent = cam_narrative
    bg_obj.location = (0.0, 0.0, -8.02)
    bg_obj.data.materials.append(mat_card)
    hud_builders._configure_hud_flags(bg_obj)
    hud_builders._keyframe_hud_lifecycle(
        bg_obj, panel_rgba, f_in, f_out, base_y=0.0, total_frames=NEW_TOTAL_FRAMES,
        slide_dy=0.0, fade_in_f=spec["fade_in_f"], fade_out_f=spec["fade_out_f"],
    )

    me_bar = hud_builders._make_rounded_rect_mesh(f"{cid}_AccentBar", card_x0, card_x0 + 0.032, card_y0, card_y1, radius=0.016, segs=4)
    bar_obj = bpy.data.objects.new(f"{cid}_AccentBar", me_bar)
    col_hud.objects.link(bar_obj)
    bar_obj.parent = cam_narrative
    bar_obj.location = (0.0, 0.0, -8.01)
    bar_obj.data.materials.append(mat_text)
    hud_builders._configure_hud_flags(bar_obj)
    hud_builders._keyframe_hud_lifecycle(
        bar_obj, accent_rgba, f_in, f_out, base_y=0.0, total_frames=NEW_TOTAL_FRAMES,
        slide_dy=0.0, fade_in_f=spec["fade_in_f"], fade_out_f=spec["fade_out_f"],
    )

    assert -3.15 <= card_x0 < card_x1 <= 3.15, f"{cid} horizontal overflow: {(card_x0, card_x1)}"
    assert -1.75 <= card_y0 < card_y1 <= 1.75, f"{cid} vertical overflow: {(card_y0, card_y1)}"


def _sample_eval_counts(frames: tuple[int, ...]) -> dict[int, dict[str, tuple[int, int]]]:
    """Measure evaluated instance/vertex counts to verify packed GN caches survive intact."""
    targets = ("Ribosomes_70S", "Pool_TssBC_Diffusing", "T6SS_Site_05_Sheath_TssBC", "T6SS_Site_08_Sheath_TssBC")
    sc = bpy.context.scene
    res = {}
    for f in frames:
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        row = {}
        inst_counts = {t: 0 for t in targets}
        for inst in dg.object_instances:
            par = getattr(inst, "parent", None)
            if par is not None and par.name in inst_counts:
                inst_counts[par.name] += 1
        for t in targets:
            ob = bpy.data.objects.get(t)
            if ob is not None:
                ev = ob.evaluated_get(dg)
                tmp_m = ev.to_mesh()
                nv = len(tmp_m.vertices) if tmp_m is not None else 0
                ev.to_mesh_clear()
            else:
                nv = -1
            row[t] = (inst_counts[t], nv)
        res[f] = row
    return res


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else argv
    if "--" in raw:
        raw = raw[raw.index("--") + 1 :]
    ap = argparse.ArgumentParser(description="Create independent flagellum-free T6SS_Animation_Short.blend without rebaking Simulation Zones.")
    ap.add_argument("--source-blend", default=ORIG_BLEND, help="Path to baked Full T6SS_Animation.blend")
    ap.add_argument("--out-blend", default=OUT_BLEND, help="Output path for T6SS_Animation_Short.blend")
    args = ap.parse_args(raw)
    src_blend = os.path.abspath(args.source_blend)
    out_blend = os.path.abspath(args.out_blend)
    if not os.path.isfile(src_blend):
        raise FileNotFoundError(
            f"Source blend not found: {src_blend}. Build the baked Full scene first with: pixi run build-scene "
            f"(or pass --source-blend explicitly)."
        )

    with open(TIMELINE_JSON, "r", encoding="utf-8") as fh:
        tl = json.load(fh)
    open_sites = [st for st in tl["sites"] if not st.get("fluor_only", False)]
    open_static_sites = [st for st in open_sites if st["name"] != "Site_08"]

    print(f"[patch] Opening source blend read-only: {src_blend}", flush=True)
    bpy.ops.wm.open_mainfile(filepath=src_blend)

    check_frames = (765, 860, 925, 1590, 2350)
    baseline_counts = _sample_eval_counts(check_frames)
    print(f"[patch] Baseline GN counts: {baseline_counts}", flush=True)

    # 1. Remove flagellum collection, portal cutters, light, camera, and old HUD cards (NO orphans_purge)
    n_flag = _remove_collection_recursive("Flagellum_Polar")
    for obj_name in (
        "Cutaway_OM_Portal",
        "Cutaway_IM_Portal",
        "Cutaway_Cyto_Portal",
        "Flagellum_Fill",
        "Camera_Flagellar_Motor_CloseUp",
    ):
        ob = bpy.data.objects.get(obj_name)
        if ob is not None:
            bpy.data.objects.remove(ob, do_unlink=True)

    removed_huds = 0
    for ob in list(bpy.data.objects):
        if ob.name.startswith(("HUD_01_Flagellum", "HUD_SlowMo_Flagellum", "HUD_00_Vibrio_Facts")):
            bpy.data.objects.remove(ob, do_unlink=True)
            removed_huds += 1
    print(f"[patch] Removed Flagellum_Polar objs={n_flag}, HUD objs={removed_huds}", flush=True)

    # 2. Rebuild closed shells & PG mesh cleanly without pole portal holes
    env_col = bpy.data.collections.get("Cell_Envelope") or bpy.context.scene.collection
    for shell_name, depth_in, thick in (
        ("Outer_Membrane", 0.0, OM_THICK),
        ("Inner_Plasma_Membrane", IM_DEPTH, 6.0),
        ("Cytoplasmic_Lining", CYTO_DEPTH, 1.5),
    ):
        ob = bpy.data.objects[shell_name]
        old_me = ob.data
        mat0 = old_me.materials[0] if len(old_me.materials) > 0 else None
        new_me = _make_closed_shell_mesh(shell_name, depth_in, thick, mat0, env_col)
        ob.data = new_me
        bpy.data.meshes.remove(old_me)

    o_pg = bpy.data.objects["Peptidoglycan_Sacculus"]
    old_pg_me = o_pg.data
    new_pg_me = _rebuild_closed_pg_mesh(open_static_sites, list(old_pg_me.materials))
    o_pg.data = new_pg_me
    bpy.data.meshes.remove(old_pg_me)

    p_pole_om, _, _, _ = spine_frame(-L_HALF)
    lps_obj = bpy.data.objects["OM_LPS_O_Antigen_Layer"]
    n_lps_added = _patch_lps_pole_cap(lps_obj, p_pole_om)
    print(f"[patch] Rebuilt closed shells & PG; added {n_lps_added} pole-cap LPS points.", flush=True)

    # 3. Shorten timeline: frame_start=765, cutaway 820..900, camera 830..925, preserve Camera_Narrative >= 1085 identically
    scene = bpy.context.scene
    scene.frame_start = NEW_FRAME_START
    scene.frame_end = NEW_TOTAL_FRAMES

    cutter = bpy.data.objects["Cutaway_PoleToPole"]
    if cutter.animation_data:
        cutter.animation_data_clear()
    for f, yv in ((1, -460.0), (765, -460.0), (820, -460.0), (900, 0.0), (3380, 0.0), (3620, -460.0), (NEW_TOTAL_FRAMES, -460.0)):
        cutter.location.y = yv
        cutter.keyframe_insert(data_path="location", index=1, frame=f)
    _set_smooth_clamped_handles(cutter)

    cam = bpy.data.objects["Camera_Narrative"]
    preserved_cam_kfs: dict[int, list[float]] = {}
    if cam.animation_data and cam.animation_data.action:
        for ly in cam.animation_data.action.layers:
            for st in ly.strips:
                for cb in st.channelbags:
                    for fc in cb.fcurves:
                        if fc.data_path == "location" and 0 <= fc.array_index < 3:
                            for kp in fc.keyframe_points:
                                f_int = int(round(kp.co.x))
                                if f_int >= 1085:
                                    preserved_cam_kfs.setdefault(f_int, [0.0, 0.0, 0.0])[fc.array_index] = float(kp.co.y)
        cam.animation_data_clear()

    assert 1085 in preserved_cam_kfs, "Expected Camera_Narrative keyframe at frame 1085!"
    for f_init in (1, 765, 830):
        cam.location = INTRO_CELL_LOC.copy()
        cam.keyframe_insert(data_path="location", frame=f_init)
    cam.location = Vector((-180.0, -4312.5, 135.0))
    cam.keyframe_insert(data_path="location", frame=925)
    for f_keep in sorted(preserved_cam_kfs):
        cam.location = Vector(preserved_cam_kfs[f_keep])
        cam.keyframe_insert(data_path="location", frame=f_keep)
    _set_smooth_clamped_handles(cam)
    print(f"[patch] Preserved {len(preserved_cam_kfs)} Camera_Narrative keyframes >= 1085.", flush=True)

    # Shift HUD_02A_Protein_Diffusion entry keyframes (<= 900) by +100 frames
    for ob_h in bpy.data.objects:
        if ob_h.name.startswith("HUD_02A_Protein_Diffusion") and ob_h.animation_data and ob_h.animation_data.action:
            for ly in ob_h.animation_data.action.layers:
                for st in ly.strips:
                    for cb in st.channelbags:
                        for fc in cb.fcurves:
                            for kp in fc.keyframe_points:
                                if 10.0 <= kp.co.x <= 900.0:
                                    kp.co.x += 100.0
                                    kp.handle_left.x += 100.0
                                    kp.handle_right.x += 100.0
                            fc.update()

    # 4. Build shortened T6SS-focused HUD_00_Vibrio_Facts
    _rebuild_vibrio_facts_hud(cam)

    scene.frame_set(NEW_FRAME_START)
    os.makedirs(os.path.dirname(out_blend), exist_ok=True)
    print(f"[patch] Saving independent blend -> {out_blend}", flush=True)
    bpy.ops.wm.save_as_mainfile(filepath=out_blend, check_existing=False)

    # 5. Reload and verify
    src_size = os.path.getsize(src_blend)
    size_bytes = os.path.getsize(out_blend)
    min_expected = 5_000_000_000 if src_size >= 5_000_000_000 else 1_000_000
    assert size_bytes >= min_expected, f"Unexpectedly small saved .blend ({size_bytes} bytes vs source {src_size} bytes); packed caches may be lost!"
    bpy.ops.wm.open_mainfile(filepath=out_blend)

    assert bpy.data.collections.get("Flagellum_Polar") is None, "Flagellum_Polar still present!"
    assert not any(
        o.name.startswith(("HUD_01_Flagellum", "HUD_SlowMo_Flagellum")) for o in bpy.data.objects
    ), "Flagellum HUD objects still present!"

    expected_pole_x = float(p_pole_om.x)
    for sname in ("Outer_Membrane", "Inner_Plasma_Membrane", "Cytoplasmic_Lining"):
        xs = [v.co.x for v in bpy.data.objects[sname].data.vertices]
        min_x = min(xs)
        assert abs(min_x - expected_pole_x) < 40.0, f"{sname} left pole min_x={min_x:.2f} vs expected ~{expected_pole_x:.2f}"
        print(f"[verify] {sname} pole min_x={min_x:.2f} nm (expected pole outer ~{expected_pole_x:.2f} nm)", flush=True)

    reloaded_counts = _sample_eval_counts(check_frames)
    print(f"[verify] Reloaded GN counts: {reloaded_counts}", flush=True)
    if src_size >= 5_000_000_000:
        # At 765 and 860, Cutaway_PoleToPole is closed/opening in Short (unlike baseline which was already open)
        assert reloaded_counts[765]["Ribosomes_70S"][0] == 1800, f"Expected full 1800 intact ribosomes at f=765, got {reloaded_counts[765]}"
        assert reloaded_counts[860]["Ribosomes_70S"][0] > baseline_counts[860]["Ribosomes_70S"][0], (
            f"Expected mid-cutaway ribosome count > open half at f=860, got {reloaded_counts[860]}"
        )
        # From f >= 925 onward, T6SS counts must match baseline identically
        for f in (925, 1590, 2350):
            assert reloaded_counts[f] == baseline_counts[f], (
                f"GN count mismatch at frame {f}: reloaded={reloaded_counts[f]} vs baseline={baseline_counts[f]}"
            )
            assert reloaded_counts[f]["Ribosomes_70S"][0] > 0, f"Zero ribosomes evaluated at frame {f}"
    else:
        print(
            "[verify] Note: unbaked --source-blend passed; skipping baked Simulation Zone cache count assertions.",
            flush=True,
        )
    print(f"[verify] PASSED! Size={size_bytes / (1024**3):.2f} GiB; GN counts verified across {check_frames}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
