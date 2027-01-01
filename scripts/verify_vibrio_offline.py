# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Headless quantitative depsgraph verification suite for the 7,700-frame Vibrio T6SS scene."""

import json
import os
import re
import sys
import time

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
DATA_DIR = os.path.join(REPO_ROOT, "data")
sys.path.insert(0, SCRIPTS_DIR)
import bpy
import math
import numpy as np
from mathutils import Vector

from gn_builders import CYTO_DEPTH, IM_DEPTH, R_OM_MID, vibrio_radius_and_slope, closest_spine_s, spine_frame, L_HALF, eval_bio_clock, BIO_RAMP_START

BLEND_PATH = os.environ.get("T6SS_BLEND_PATH", os.path.join(REPO_ROOT, "T6SS_Animation.blend"))
METRICS_JSON = os.path.join(DATA_DIR, "pdb_metrics.json")
TIMELINE_JSON = os.path.join(DATA_DIR, "v4_scene_timeline.json")
with open(METRICS_JSON, "r") as f_m:
    PDB_METRICS = json.load(f_m)
with open(TIMELINE_JSON, "r") as f_tl:
    V4_TIMELINE = json.load(f_tl)

bpy.ops.wm.open_mainfile(filepath=BLEND_PATH)
scene = bpy.context.scene
dg = bpy.context.evaluated_depsgraph_get()


def get_instances(parent_name):
    dg.update()
    res = []
    for inst in dg.object_instances:
        if inst.is_instance and inst.parent and inst.parent.name == parent_name:
            mw = inst.matrix_world.copy()
            dname = inst.object.data.name if inst.object.data else inst.object.name
            mat_names = [m.name for m in inst.object.data.materials if m] if inst.object.data else []
            res.append((dname, mw.translation.copy(), mw.to_quaternion(), mw, mat_names))
    return res


def visible_env_obj(base_name):
    for cand in (base_name + "_Open", base_name + "_Closed", base_name):
        ob = bpy.data.objects.get(cand)
        if ob is not None and not ob.hide_render:
            return ob
    return bpy.data.objects[base_name]


def site_geom(site_tag):
    ob = bpy.data.objects[f"T6SS_{site_tag}_Sheath_TssBC"]
    me = ob.data
    nr = len(me.vertices) // 6
    p_om = Vector(me.attributes["p_om"].data[0].vector)
    ly = Vector(me.attributes["ly_w"].data[0].vector).normalized()
    _, s_cl, _ = closest_spine_s(p_om)
    mod = ob.modifiers[0]
    inps = {
        it.name: float(mod.properties.inputs[it.identifier]["value"])
        for it in mod.node_group.interface.items_tree
        if it.item_type == "SOCKET" and it.in_out == "INPUT" and it.socket_type != "NodeSocketGeometry"
    }
    return {"name": site_tag, "nr": nr, "p_om": p_om, "ly": ly, "s_val": s_cl, **inps}


SITES = {f"Site_{i:02d}": site_geom(f"Site_{i:02d}") for i in range(1, 16)}

# 1. Cryo-ET Rod Shape, 3D PG Meshwork, Zero DNA & Clean Portals (checking active static/dynamic env swap)
dna_objs = [o.name for o in bpy.data.objects if any(k in o.name.lower() for k in ("dna", "nucleoid", "chr_"))]
env_check = {}
for f_chk in (180, 500):
    scene.frame_set(f_chk)
    dg.update()
    row = {}
    for oname in ("Outer_Membrane", "Peptidoglycan_Sacculus", "Inner_Plasma_Membrane", "Cytoplasmic_Lining"):
        vis_ob = visible_env_obj(oname)
        ev = vis_ob.evaluated_get(dg)
        me = ev.to_mesh()
        xs = [v.co.x for v in me.vertices]
        ys = [v.co.y for v in me.vertices]
        zs = [v.co.z for v in me.vertices]
        trunk_zs = [v.co.z for v in me.vertices if 430.0 <= abs(v.co.x) <= 470.0]
        row[oname] = {
            "active_obj": vis_ob.name,
            "faces": len(me.polygons),
            "min_y": round(min(ys), 2),
            "span_xyz": (round(max(xs) - min(xs), 1), round(max(ys) - min(ys), 1), round(max(zs) - min(zs), 1)),
            "max_verts": max(len(p.vertices) for p in me.polygons),
            "trunk_z_span": round(max(trunk_zs) - min(trunk_zs), 1) if trunk_zs else 0.0,
        }
        ev.to_mesh_clear()
    env_check[f_chk] = row

p_pole_om, T_pole, _, _ = spine_frame(-L_HALF)
u_out = (-T_pole).normalized()
scene.frame_set(500)
dg.update()
portal_blockers = {}
for oname in ("Outer_Membrane", "Peptidoglycan_Sacculus", "Inner_Plasma_Membrane", "Cytoplasmic_Lining"):
    vis_ob = visible_env_obj(oname)
    ev = vis_ob.evaluated_get(dg)
    me = ev.to_mesh()
    blk = 0
    for v in me.vertices:
        dv = v.co - p_pole_om
        ax_d = dv.dot(u_out)
        if -40.0 < ax_d < 4.0:
            r_perp = (dv - ax_d * u_out).length
            if r_perp < 9.5:
                blk += 1
    portal_blockers[oname] = blk
    ev.to_mesh_clear()

# 1b. Polar confinement leak check at f=600 and f=1680
polar_leaks = {}
for f_pl in (600, 1680):
    scene.frame_set(f_pl)
    dg.update()
    leaks = 0
    for oname in ("Pool_TssBC_Diffusing", "Ribosomes_70S"):
        for _, p_chk, _, _, _ in get_instances(oname):
            if p_chk.x < p_pole_om.x + 30.0 or p_chk.x > 1145.0:
                leaks += 1
    polar_leaks[f_pl] = leaks
print("1_CRYOET_SHAPE_PG_PORTALS:", env_check, "DNA:", dna_objs, "PORTAL_BLOCKERS:", portal_blockers, "POLAR_LEAKS:", polar_leaks)

# 2. 3D Volumetric Slicing & Exact 1f / 5f Simulation Zone Diffusion (100x Step Slowdown + 2D Membrane Diffusion)
slice_stats = {}
pts_180, pts_181, pts_185 = {}, {}, {}
ng_sl_chk = bpy.data.node_groups["GN_Eval_Slice_Plane"]
for oname in ("Ribosomes_70S", "Pool_TssBC_Diffusing", "Pool_ClpV_Diffusing", "IM_Integral_Transporters"):
    scene.frame_set(180)
    pts_180[oname] = [p for _, p, _, _, _ in get_instances(oname)]
    scene.frame_set(181)
    pts_181[oname] = [p for _, p, _, _, _ in get_instances(oname)]
    scene.frame_set(185)
    pts_185[oname] = [p for _, p, _, _, _ in get_instances(oname)]
    if oname != "IM_Integral_Transporters":
        scene.frame_set(500)
        p500 = [p for _, p, _, _, _ in get_instances(oname)]
        ng_sl_chk.nodes["Keep_Sliced_For_GI"].boolean = True
        dg.update()
        n500_tot = len(get_instances(oname))
        ng_sl_chk.nodes["Keep_Sliced_For_GI"].boolean = False
        dg.update()
        slice_stats[oname] = {
            "n_180": len(pts_180[oname]),
            "n_500_unsliced": n500_tot,
            "n_500": len(p500),
            "ratio_500": round(len(p500) / max(1, n500_tot), 3),
            "min_y_500": round(min(p.y for p in p500), 1),
            "max_y_500": round(max(p.y for p in p500), 1),
        }


def exact_rmsd(a_pts, b_pts):
    return math.sqrt(sum((a - b).length_squared for a, b in zip(a_pts, b_pts)) / len(a_pts))


rmsd_1f_ribo = exact_rmsd(pts_180["Ribosomes_70S"], pts_181["Ribosomes_70S"])
rmsd_5f_ribo = exact_rmsd(pts_180["Ribosomes_70S"], pts_185["Ribosomes_70S"])
rmsd_1f_vip = exact_rmsd(pts_180["Pool_TssBC_Diffusing"], pts_181["Pool_TssBC_Diffusing"])
rmsd_5f_vip = exact_rmsd(pts_180["Pool_TssBC_Diffusing"], pts_185["Pool_TssBC_Diffusing"])
rmsd_1f_imtr = exact_rmsd(pts_180["IM_Integral_Transporters"], pts_181["IM_Integral_Transporters"])
rmsd_5f_imtr = exact_rmsd(pts_180["IM_Integral_Transporters"], pts_185["IM_Integral_Transporters"])

ng_sl_chk.nodes["Keep_Sliced_For_GI"].boolean = True
scene.frame_set(600); pts_vip_600 = [p for _, p, _, _, _ in get_instances("Pool_TssBC_Diffusing")]
scene.frame_set(601); pts_vip_601 = [p for _, p, _, _, _ in get_instances("Pool_TssBC_Diffusing")]
ng_sl_chk.nodes["Keep_Sliced_For_GI"].boolean = False
dg.update()
n_common_600 = min(len(pts_vip_600), len(pts_vip_601))
rmsd_1f_vip_slowmo = exact_rmsd(pts_vip_600[:n_common_600], pts_vip_601[:n_common_600])
rmsd_slowmo_ratio = rmsd_1f_vip_slowmo / max(1e-4, rmsd_1f_vip)

scene.frame_set(620)
ompu_insts = get_instances("OM_OmpU_Porins")
ompu_front = sum(1 for _, p, _, _, _ in ompu_insts if p.y < -0.5)
n_atp_f620 = len(get_instances("IM_ATP_Synthase_F1Fo"))
n_tr_f620 = len(get_instances("IM_Integral_Transporters"))
slice_ng = bpy.data.node_groups.get("NG_Live_Slice_Depth")
slice_tc_ok = slice_ng is not None and slice_ng.nodes.get("Slice_TexCoord") is not None and slice_ng.nodes["Slice_TexCoord"].object == bpy.data.objects.get("Cutaway_PoleToPole")
dither_ok = (
    slice_tc_ok
    and bpy.data.materials["Mat_Pool_Sheath_TssBC"].surface_render_method == "DITHERED"
    and any(n.type == "GROUP" and n.node_tree == slice_ng for n in bpy.data.materials["Mat_Pool_Sheath_TssBC"].node_tree.nodes)
    and bpy.data.materials["Mat_Active_Sheath_TssBC"].node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value == 1.0
)
print("2_SIM_DIFFUSION_AND_FADE:", {
    "slice_stats": slice_stats,
    "rmsd_1f_ribo": round(rmsd_1f_ribo, 2),
    "rmsd_5f_ribo": round(rmsd_5f_ribo, 2),
    "rmsd_1f_vip": round(rmsd_1f_vip, 2),
    "rmsd_5f_vip": round(rmsd_5f_vip, 2),
    "rmsd_1f_vip_slowmo_600": round(rmsd_1f_vip_slowmo, 2),
    "rmsd_slowmo_ratio": round(rmsd_slowmo_ratio, 3),
    "vip_to_ribo_1f": round(rmsd_1f_vip / max(1e-3, rmsd_1f_ribo), 2),
    "rmsd_1f_imtr": round(rmsd_1f_imtr, 2),
    "rmsd_5f_imtr": round(rmsd_5f_imtr, 2),
    "ompu_front_f620": ompu_front,
    "im_atp_f620": n_atp_f620,
    "im_tr_f620": n_tr_f620,
    "dither_fade_ok": dither_ok,
})

# 3. 6-Start Sheath Fidelity (5MXN/3J9G), Even Site Spread, Full-Chord Reach & Basal T6SS Stack
sheath_metrics = PDB_METRICS["sheath"]
n_faces_vip_ext = len(bpy.data.objects["Mol_Active_TssBC"].data.polygons)
n_faces_vip_con = len(bpy.data.objects["Mol_Active_TssBC_Con"].data.polygons)
n_faces_vip_pool = len(bpy.data.objects["Mol_TssBC"].data.polygons)

sorted_s = sorted(SITES[f"Site_{i:02d}"]["s_val"] for i in range(1, 10))
mean_site_spacing = (sorted_s[-1] - sorted_s[0]) / max(1, len(sorted_s) - 1)
lat_s_dist_3_5 = abs(SITES["Site_05"]["s_val"] - SITES["Site_03"]["s_val"])
lat_s_dist_5_8 = abs(SITES["Site_08"]["s_val"] - SITES["Site_05"]["s_val"])

# Back-wall Site_04 and Site_07: TssA visible before crossing y=0, hidden after crossing y=0 while sheath keeps growing to full chord!
scene.frame_set(360)
ta4_f360 = len(get_instances("T6SS_Site_04_Cap_TssA"))
scene.frame_set(978)
ta4_f978 = len(get_instances("T6SS_Site_04_Cap_TssA"))
sh4_f978 = [p for _, p, _, _, _ in get_instances("T6SS_Site_04_Sheath_TssBC")]
scene.frame_set(1233)
sh4_f1233 = [p for _, p, _, _, _ in get_instances("T6SS_Site_04_Sheath_TssBC")]

scene.frame_set(2098)
ta7_f2098 = len(get_instances("T6SS_Site_07_Cap_TssA"))
scene.frame_set(2647)
ta7_f2647 = len(get_instances("T6SS_Site_07_Cap_TssA"))
sh7_f2647 = [p for _, p, _, _, _ in get_instances("T6SS_Site_07_Sheath_TssBC")]
scene.frame_set(2935)
sh7_f3005 = [p for _, p, _, _, _ in get_instances("T6SS_Site_07_Sheath_TssBC")]

# Lateral Site_05 full-chord reach to opposite Inner Membrane inner leaflet (CYTO_DEPTH = 33.5 nm)
s5 = SITES["Site_05"]
nr_5 = s5["nr"]
p_om_5, ly_5 = s5["p_om"], s5["ly"]
p_tip5_ext = p_om_5 + (53.0 + nr_5 * 3.78) * ly_5
_, s5_opp_cl, vec5_opp = closest_spine_s(p_tip5_ext)
r_om5_opp, _ = vibrio_radius_and_slope(s5_opp_cl)
tip5_to_opp_im_nm = (r_om5_opp - CYTO_DEPTH) - vec5_opp.length

scene.frame_set(1650)
basal_bounds = {}
for comp in ("Membrane_TssJLM", "Baseplate_TssEFGK", "Spike_VgrG_PAAR", "Hcp_Tube", "Sheath_TssBC"):
    ii = get_instances(f"T6SS_Site_05_{comp}")
    if comp in ("Hcp_Tube", "Sheath_TssBC"):
        ii = sorted(ii, key=lambda x: (x[1] - p_om_5).dot(ly_5))[:6]
    ys_c, rs_c = [], []
    ctr_sum = Vector()
    cnt_p = 0
    for mname, p_i, _, mw, _ in ii:
        ctr_sum += (p_i - p_om_5) - ((p_i - p_om_5).dot(ly_5)) * ly_5
        cnt_p += 1
        me_t = bpy.data.meshes[mname]
        for v in me_t.vertices:
            vw = mw @ v.co
            yv = (vw - p_om_5).dot(ly_5)
            rv = ((vw - p_om_5) - yv * ly_5).length
            ys_c.append(yv)
            rs_c.append(rv)
    basal_bounds[comp] = {
        "n": len(ii),
        "y_min": round(min(ys_c), 2),
        "y_max": round(max(ys_c), 2),
        "r_min": round(min(rs_c), 2),
        "r_max": round(max(rs_c), 2),
        "radial_ctr_off": round((ctr_sum / max(1, cnt_p)).length, 2),
    }

me_vip_act = bpy.data.meshes["Mol_Active_TssBC_Mesh"]
dom3_ys = [v.co.y for v in me_vip_act.vertices if v.co.x > 1.5]
dom1_ys = [v.co.y for v in me_vip_act.vertices if v.co.x < -1.0]
vip_dom3_dy_mesh = round(sum(dom3_ys) / len(dom3_ys) - sum(dom1_ys) / len(dom1_ys), 2)


def measure_strand_twist(sh_insts, p_om_ref, ly_ref):
    dark = [p for nm, p, _, _, _ in sh_insts if "DarkGreen" in nm]
    dark.sort(key=lambda p: (p - p_om_ref).dot(ly_ref))
    tw = []
    for i in range(len(dark) - 1):
        d0 = dark[i] - (p_om_ref + ((dark[i] - p_om_ref).dot(ly_ref)) * ly_ref)
        d1 = dark[i + 1] - (p_om_ref + ((dark[i + 1] - p_om_ref).dot(ly_ref)) * ly_ref)
        tw.append(math.degrees(math.atan2(d0.cross(d1).dot(ly_ref) / (d0.length * d1.length), d0.dot(d1) / (d0.length * d1.length))))
    return sum(tw) / len(tw), len(dark)


scene.frame_set(1900)
sh5_ext = get_instances("T6SS_Site_05_Sheath_TssBC")
bright_5_n = sum(1 for nm, _, _, _, _ in sh5_ext if "DarkGreen" not in nm)
mean_ext_twist, dark_5_n = measure_strand_twist(sh5_ext, p_om_5, ly_5)

scene.frame_set(2200)
sh5_con = get_instances("T6SS_Site_05_Sheath_TssBC")
mean_con_twist, _ = measure_strand_twist(sh5_con, p_om_5, ly_5)
con_mesh_ok = all("Mol_Active_TssBC_Con" in nm for nm, _, _, _, _ in sh5_con)

scene.frame_set(1678)
sh6 = get_instances("T6SS_Site_06_Sheath_TssBC")
sh6_pts = [p for _, p, _, _, _ in sh6]
pole_dir = (max(sh6_pts, key=lambda v: v.x) - min(sh6_pts, key=lambda v: v.x)).normalized()
pole_angle_deg = math.degrees(math.acos(abs(pole_dir.x)))
print("3_6START_SPREAD_FULLCHORD:", {
    "kabsch_rmsd_nm": sheath_metrics["kabsch_rmsd_nm"],
    "vip_faces_ext_con": (n_faces_vip_ext, n_faces_vip_con),
    "vip_faces_pool": n_faces_vip_pool,
    "ribo_faces": len(bpy.data.objects["Mol_Ribosome_70S"].data.polygons),
    "od_ext_con_nm": (sheath_metrics["od_ext_nm"], sheath_metrics["od_con_nm"]),
    "sorted_s_range_nm": (round(sorted_s[0], 1), round(sorted_s[-1], 1), round(mean_site_spacing, 1)),
    "lat_spacings_nm": (round(lat_s_dist_3_5, 1), round(lat_s_dist_5_8, 1)),
    "site_rings": {k: v["nr"] for k, v in SITES.items()},
    "Site04_tssa_360_978": (ta4_f360, ta4_f978, len(sh4_f978), round(min(p.y for p in sh4_f978), 1), len(sh4_f1233)),
    "Site07_tssa_2098_2647": (ta7_f2098, ta7_f2647, len(sh7_f2647), round(min(p.y for p in sh7_f2647), 1), len(sh7_f3005)),
    "Site05_tip_to_opp_IM_nm": round(tip5_to_opp_im_nm, 2),
    "basal_bounds": basal_bounds,
    "vip_dom3_dy_mesh": vip_dom3_dy_mesh,
    "Site_05_ext_twist": (bright_5_n, dark_5_n, round(mean_ext_twist, 2)),
    "Site_05_con_twist": (round(mean_con_twist, 2), con_mesh_ok),
    "Site_06_pole_n": len(sh6),
    "Site_06_angle_to_X_deg": round(pole_angle_deg, 1),
})

# 4. Frame-360 Cutaway Stability, TssA Cap Proximity, 15f (0.50 s) Rotary Drill & Post-Fire Stability
s1 = SITES["Site_01"]
s1_spans = {}
for f_s1 in (320, 340, 360, 380):
    scene.frame_set(f_s1)
    ds1 = [(p - s1["p_om"]).dot(s1["ly"]) for _, p, _, _, mats in get_instances("T6SS_Site_01_Sheath_TssBC") if any("Active" in m for m in mats)]
    s1_spans[f_s1] = (len(ds1), round(min(ds1), 1), round(max(ds1), 1))

s3 = SITES["Site_03"]
nr_3 = s3["nr"]
scene.frame_set(410)
s3_410 = [p for _, p, _, _, mats in get_instances("T6SS_Site_03_Sheath_TssBC") if any("Active" in m for m in mats)]
scene.frame_set(445)
s3_445 = [p for _, p, _, _, mats in get_instances("T6SS_Site_03_Sheath_TssBC") if any("Active" in m for m in mats)]
s3_len_410 = max((p - s3["p_om"]).dot(s3["ly"]) for p in s3_410) - min((p - s3["p_om"]).dot(s3["ly"]) for p in s3_410)
s3_len_445 = max((p - s3["p_om"]).dot(s3["ly"]) for p in s3_445) - min((p - s3["p_om"]).dot(s3["ly"]) for p in s3_445)

scene.frame_set(1700)
_, p_ta_8, _, _, _ = get_instances("T6SS_Site_08_Cap_TssA")[0]
sh8_pts = [p for _, p, _, _, _ in get_instances("T6SS_Site_08_Sheath_TssBC")]
gap_8_1700 = round((p_ta_8 - SITES["Site_08"]["p_om"]).dot(SITES["Site_08"]["ly"]) - max((p - SITES["Site_08"]["p_om"]).dot(SITES["Site_08"]["ly"]) for p in sh8_pts), 2)

scene.frame_set(360)
_, p_ta_4, _, _, _ = get_instances("T6SS_Site_04_Cap_TssA")[0]
sh4_pts_360 = [p for _, p, _, _, _ in get_instances("T6SS_Site_04_Sheath_TssBC")]
gap_4_360 = round((p_ta_4 - SITES["Site_04"]["p_om"]).dot(SITES["Site_04"]["ly"]) - max((p - SITES["Site_04"]["p_om"]).dot(SITES["Site_04"]["ly"]) for p in sh4_pts_360), 2)

cum_spin_deg = 0.0
prev_q = None
for f in range(2120, 2196):
    scene.frame_set(f)
    _, _, q0, _, _ = get_instances("T6SS_Site_05_Spike_VgrG_PAAR")[0]
    if prev_q is not None:
        dq = q0 @ prev_q.inverted()
        ang = 2.0 * math.acos(max(-1.0, min(1.0, dq.w)))
        axis_s = Vector((dq.x, dq.y, dq.z))
        if axis_s.length > 1e-6:
            sign = 1.0 if axis_s.dot(ly_5) >= 0.0 else -1.0
            if dq.w < 0.0:
                ang = 2.0 * math.pi - ang
                sign = -sign
            cum_spin_deg += sign * math.degrees(ang)
    prev_q = q0

scene.frame_set(2158)
sh5_mid = get_instances("T6SS_Site_05_Sheath_TssBC")
sh5_mid_con = [(p - p_om_5).dot(ly_5) for nm, p, _, _, _ in sh5_mid if "Mol_Active_TssBC_Con" in nm]
sh5_mid_ext = [(p - p_om_5).dot(ly_5) for nm, p, _, _, _ in sh5_mid if "Mol_Active_TssBC_Con" not in nm]

scene.frame_set(2120); _, p_ta_2120, _, _, _ = get_instances("T6SS_Site_05_Cap_TssA")[0]
scene.frame_set(2195); _, p_ta_2195, _, _, _ = get_instances("T6SS_Site_05_Cap_TssA")[0]
scene.frame_set(2195); _, p_sp_2195, _, _, _ = get_instances("T6SS_Site_05_Spike_VgrG_PAAR")[0]
h5_2195 = sorted([p for _, p, _, _, _ in get_instances("T6SS_Site_05_Hcp_Tube")], key=lambda p: (p - p_sp_2195).length)
dist_sp_hcp_2195 = (h5_2195[0] - p_sp_2195).length

scene.frame_set(2235); _, p_sp_2235, _, _, _ = get_instances("T6SS_Site_05_Spike_VgrG_PAAR")[0]
h5_2235 = sorted([p for _, p, _, _, _ in get_instances("T6SS_Site_05_Hcp_Tube")], key=lambda p: (p - p_sp_2235).length)
dist_sp_hcp_2235 = (h5_2235[0] - p_sp_2235).length
frag0_2235_dir = (h5_2235[10] - p_sp_2235).normalized()
frag0_tumble_deg = math.degrees(math.acos(max(-1.0, min(1.0, abs(frag0_2235_dir.dot(ly_5))))))

sp_stroke = (p_sp_2195 - (p_om_5 + 45.9541 * ly_5)).dot(ly_5)
sp_frag_drift = (p_sp_2235 - p_sp_2195).length

print("4_F360_TSSA_ROTARY_75F_DRILL:", {
    "Site01_spans_320_380": s1_spans,
    "Site03_clpv_dock_stability": (nr_3, len(s3_410), len(s3_445), round(s3_len_410, 1), round(s3_len_445, 1)),
    "gap_Site08_1700_nm": gap_8_1700,
    "gap_Site04_360_nm": gap_4_360,
    "cum_spin_deg": round(cum_spin_deg, 1),
    "Site05_midwave_f2158": (len(sh5_mid_con), len(sh5_mid_ext), round(sum(sh5_mid_con)/max(1,len(sh5_mid_con)),1), round(sum(sh5_mid_ext)/max(1,len(sh5_mid_ext)),1)),
    "spike_stroke_75f_nm": round(sp_stroke, 1),
    "frag0_drift_2195_2235_nm": round(sp_frag_drift, 2),
    "frag0_tip_gap_err_nm": round(abs(dist_sp_hcp_2235 - dist_sp_hcp_2195), 2),
    "frag0_tumble_deg": round(frag0_tumble_deg, 1),
    "tssa_drop_2120_2195_nm": round((p_ta_2120 - p_ta_2195).dot(ly_5), 1),
})

# 5. ClpV-Gated Sheath Disassembly (1x Real-Time) + Membrane-Only TssJLM + 6-Wedge Baseplate Split
def sheath_radial_stats(f):
    scene.frame_set(f)
    pts = [p for _, p, _, _, _ in get_instances("T6SS_Site_05_Sheath_TssBC")]
    rads = [(p - (p_om_5 + ((p - p_om_5).dot(ly_5)) * ly_5)).length for p in pts]
    return len(pts), max(rads), sum(rads) / len(rads)


n_2246, max_r_2246, mean_r_2246 = sheath_radial_stats(2246)
n_2472, max_r_2472, mean_r_2472 = sheath_radial_stats(2472)
n_2760, max_r_2760, mean_r_2760 = sheath_radial_stats(2760)
scene.frame_set(2246)
cv_pts_2246 = [p for _, p, _, _, _ in get_instances("T6SS_Site_05_ClpV_Swarm")]
cv_max_r_2246 = max((p - (p_om_5 + ((p - p_om_5).dot(ly_5)) * ly_5)).length for p in cv_pts_2246)

scene.frame_set(2472); p2472 = [p.copy() for _, p, _, _, _ in get_instances("T6SS_Site_05_Sheath_TssBC")]
scene.frame_set(2473); p2473 = [p.copy() for _, p, _, _, _ in get_instances("T6SS_Site_05_Sheath_TssBC")]
steps_1f_s5 = [min((a - b).length for a in p2472) for b in p2473] if (p2472 and p2473) else [999.0]
steps_mov_s5 = [d for d in steps_1f_s5 if d > 0.1]
mean_step_1f_s5 = float(np.mean(steps_mov_s5)) if steps_mov_s5 else 0.0
p99_step_1f_s5 = float(np.percentile(steps_mov_s5, 99)) if steps_mov_s5 else 999.0

# TssJLM whole-cell membrane pool (1905 total - active cycling) OM alignment check
scene.frame_set(180)
mc_pool_pts_180 = [p for _, p, _, _, _ in get_instances("Pool_TssJLM_Membrane")]
scene.frame_set(620)
mc_pool_pts = [p for _, p, _, _, _ in get_instances("Pool_TssJLM_Membrane")]
ng_sl_chk.nodes["Keep_Sliced_For_GI"].boolean = True
dg.update()
mc_pool_620_tot = len(get_instances("Pool_TssJLM_Membrane"))
ng_sl_chk.nodes["Keep_Sliced_For_GI"].boolean = False
dg.update()
mc_pool_errs = []
for p in mc_pool_pts[:150]:
    _, s_cl, vec = closest_spine_s(p)
    r_om_l, _ = vibrio_radius_and_slope(s_cl)
    mc_pool_errs.append(abs(vec.length - r_om_l))

mc_errs = {}
for f_mc in (1098, 2232, 2292, 2332):
    scene.frame_set(f_mc)
    mc_pts = [p for _, p, _, _, _ in get_instances("T6SS_Site_05_Membrane_TssJLM")]
    errs = []
    for p in mc_pts:
        _, s_cl, vec = closest_spine_s(p)
        r_om_l, _ = vibrio_radius_and_slope(s_cl)
        errs.append(abs(vec.length - r_om_l))
    mc_errs[f_mc] = round(max(errs), 2) if errs else 999.0
scene.frame_set(3000)
mc5_retired = len(get_instances("T6SS_Site_05_Membrane_TssJLM"))
assert mc5_retired == 0, f"Site_05 MC did not retire by f=3000: {mc5_retired}"

scene.frame_set(2637)
bp_pts_2637 = [p for _, p, _, _, _ in get_instances("T6SS_Site_06_Baseplate_TssEFGK")]
bp_c = sum(bp_pts_2637, Vector()) / len(bp_pts_2637)
bp_pairs = [(bp_pts_2637[i] - bp_pts_2637[j]).length for i in range(6) for j in range(i + 1, 6)]
bp_min_pair = min(bp_pairs)
bp_mean_pair = sum(bp_pairs) / len(bp_pairs)
bp_max_rad = max((p - bp_c).length for p in bp_pts_2637)
print("5_CLPV_MC_BP:", {
    "sheath_f2246": (n_2246, round(max_r_2246, 2), round(mean_r_2246, 2)),
    "clpv_bound_f2246": (len(cv_pts_2246), round(cv_max_r_2246, 2)),
    "sheath_f2472": (n_2472, round(max_r_2472, 1), round(mean_r_2472, 1)),
    "sheath_f2760": (n_2760, round(max_r_2760, 1), round(mean_r_2760, 1)),
    "moving_tssbc_f2472": len(steps_mov_s5),
    "mean_1f_mov_s5_nm": round(mean_step_1f_s5, 2),
    "p99_1f_mov_s5_nm": round(p99_step_1f_s5, 2),
    "mc_om_err_nm": mc_errs,
    "Site_06_bp_6wedge_f2637": (len(bp_pts_2637), round(bp_min_pair, 1), round(bp_mean_pair, 1), round(bp_max_rad, 1)),
})

# 6. Shader Control, HUD Purity, Motor V2, MANIFOLD & Zero-Realize Frame Step Performance
has_master = "NG_Fluorescence_Master" in bpy.data.node_groups and "NG_3D_PSF_DepthBands" in bpy.data.node_groups
vip_act_bsdf = bpy.data.materials["Mat_Active_Sheath_TssBC"].node_tree.nodes["Principled BSDF"]
clpv_act_bsdf = bpy.data.materials["Mat_Active_ClpV"].node_tree.nodes["Principled BSDF"]
tssjlm_act_bsdf = bpy.data.materials["Mat_Active_TssJLM"].node_tree.nodes["Principled BSDF"]
tssjlm_pool_bsdf = bpy.data.materials["Mat_Pool_TssJLM"].node_tree.nodes["Principled BSDF"]
tj_bc = tssjlm_act_bsdf.inputs["Base Color"]
tj_col = tuple(tj_bc.links[0].from_node.inputs[6].default_value) if tj_bc.is_linked else tuple(tj_bc.default_value)
fluor_ok = (
    vip_act_bsdf.inputs["Emission Strength"].is_linked
    and clpv_act_bsdf.inputs["Emission Strength"].is_linked
    and tssjlm_act_bsdf.inputs["Emission Strength"].is_linked
    and tssjlm_pool_bsdf.inputs["Emission Strength"].is_linked
    and tj_col[0] > 0.30 and tj_col[2] > 0.35 and tj_col[1] < 0.15
)
non_fluor_ok = True
for mname in (
    "Mat_Active_Hcp_Tube", "Mat_Active_VgrG", "Mat_Active_PAAR",
    "Mat_Active_TssA", "Mat_Active_Baseplate", "Mat_Pool_Ribo_50S", "Mat_Active_TagX", "Mat_Pool_TagX",
):
    bs = bpy.data.materials[mname].node_tree.nodes["Principled BSDF"]
    if bs.inputs["Emission Strength"].is_linked or bs.inputs["Emission Strength"].default_value != 0.0:
        non_fluor_ok = False
    if bs.inputs["Metallic"].default_value != 0.0:
        non_fluor_ok = False

hud_col = bpy.data.collections.get("Annotations_HUD")
hud_vis = {}
for f_h in (10, 150, 180, 600, 960, 1280, 1650, 2158, 2500, 2850, 3000):
    scene.frame_set(f_h)
    dg.update()
    vis_cards = sorted(
        ob.name.replace("_Panel", "")
        for ob in hud_col.objects
        if ob.name.endswith("_Panel") and not ob.hide_render and ob.color[3] > 0.5
    )
    hud_vis[f_h] = vis_cards

banned_hud_re = re.compile(r"\b(?:glow\w*|fluorescen\w*|sfgfp|mcherry|mscarlet|fusions?|vipa|vipb|vipab)\b")
hud_text_bad = []
hud_bullet_counts = {}
for ob in hud_col.objects:
    if ob.type == "FONT":
        body = ob.data.body.lower()
        for m_bad in banned_hud_re.findall(body):
            hud_text_bad.append((ob.name, m_bad))
        m_b = re.match(r"^(HUD_\d+[A-Z]?_.+)_B\d+$", ob.name)
        if m_b:
            cid = m_b.group(1)
            hud_bullet_counts[cid] = hud_bullet_counts.get(cid, 0) + 1

pom_objs = [o for o in bpy.data.objects if o.name.startswith("Motor_PomA5_StatorGear_")]
has_flil = "Motor_FliL10_StatorRings" in bpy.data.objects and len(bpy.data.objects["Motor_FliL10_StatorRings"].data.polygons) > 500
scene.frame_set(180); dg.update()
c180 = bpy.data.objects["Motor_C_Ring_FliGMN"].rotation_euler.x
e180 = bpy.data.objects["Motor_Export_Apparatus"].rotation_euler.x
p180 = pom_objs[0].rotation_euler.x
scene.frame_set(185); dg.update()
dc_180 = math.degrees(bpy.data.objects["Motor_C_Ring_FliGMN"].rotation_euler.x - c180)
de_180 = math.degrees(bpy.data.objects["Motor_Export_Apparatus"].rotation_euler.x - e180)
dp_180 = math.degrees(pom_objs[0].rotation_euler.x - p180)

scene.frame_set(500); dg.update()
c500 = bpy.data.objects["Motor_C_Ring_FliGMN"].rotation_euler.x
e500 = bpy.data.objects["Motor_Export_Apparatus"].rotation_euler.x
p500 = pom_objs[0].rotation_euler.x
scene.frame_set(505); dg.update()
dc_deg = math.degrees(bpy.data.objects["Motor_C_Ring_FliGMN"].rotation_euler.x - c500)
de_deg = math.degrees(bpy.data.objects["Motor_Export_Apparatus"].rotation_euler.x - e500)
dp_deg = math.degrees(pom_objs[0].rotation_euler.x - p500)

scene.frame_set(180); dg.update()
ev_c180 = bpy.data.objects["Motor_C_Ring_FliGMN"].evaluated_get(dg).to_mesh()
min_y_c180 = min((bpy.data.objects["Motor_C_Ring_FliGMN"].matrix_world @ v.co).y for v in ev_c180.vertices)
bpy.data.objects["Motor_C_Ring_FliGMN"].evaluated_get(dg).to_mesh_clear()

fil_me = bpy.data.objects["Flagellum_Core_Hook_FlaA"].data
z_45 = [v.co.z for v in fil_me.vertices if 40.0 <= v.co.x <= 50.0]
z_90 = [v.co.z for v in fil_me.vertices if 85.0 <= v.co.x <= 95.0]
dz_du_base = ((sum(z_90) / len(z_90)) - (sum(z_45) / len(z_45))) / 45.0

scene.frame_set(500); dg.update()
ev_c500 = bpy.data.objects["Motor_C_Ring_FliGMN"].evaluated_get(dg).to_mesh()
min_y_c500 = min((bpy.data.objects["Motor_C_Ring_FliGMN"].matrix_world @ v.co).y for v in ev_c500.vertices)
bpy.data.objects["Motor_C_Ring_FliGMN"].evaluated_get(dg).to_mesh_clear()

non_manifold = [
    f"{ob.name}.{m.name}:{m.solver}"
    for ob in bpy.data.objects for m in ob.modifiers
    if m.type == "BOOLEAN" and m.solver != "MANIFOLD"
]
realize_nodes = [
    f"{ng.name}.{n.name}"
    for ng in bpy.data.node_groups
    for n in ng.nodes
    if n.bl_idname == "GeometryNodeRealizeInstances"
]
step_ms = {}
for f_bench in (600, 1425):
    scene.frame_set(f_bench); dg.update()
    t0 = time.perf_counter()
    scene.frame_set(f_bench + 1); dg.update()
    step_ms[f_bench] = round((time.perf_counter() - t0) * 1000.0, 2)

print("6_HUD_MOTOR_MANIFOLD_PERF:", {
    "has_fluor_master": has_master, "fluor_ok": fluor_ok, "non_fluor_ok": non_fluor_ok,
    "hud_vis": hud_vis, "hud_text_bad": hud_text_bad, "hud_bullet_counts": hud_bullet_counts,
    "n_pomA_gears": len(pom_objs), "has_flil": has_flil, "has_o_ring": "Motor_O_Ring" in bpy.data.objects,
    "c_ring_y180": round(min_y_c180, 1), "c_ring_y500": round(min_y_c500, 1),
    "c_ring_5f_1x_deg": round(dc_180, 1), "export_5f_1x_deg": round(de_180, 1), "pomA_5f_1x_deg": round(dp_180, 1),
    "c_ring_5f_slow_deg": round(dc_deg, 1), "export_5f_slow_deg": round(de_deg, 1), "pomA_5f_slow_deg": round(dp_deg, 1),
    "fil_dz_du": round(dz_du_base, 4),
    "non_manifold": non_manifold, "realize_nodes": realize_nodes, "step_ms": step_ms,
})

# =========================================================================
# Hard Quantitative Assertions
# =========================================================================
assert scene.frame_end == 7700
assert scene.render.image_settings.file_format == "PNG"
assert dna_objs == []
assert all(v == 0 for v in polar_leaks.values()), f"Polar leak detected: {polar_leaks}"
om180 = env_check[180]["Outer_Membrane"]
assert 2310.0 <= om180["span_xyz"][0] <= 2360.0 and 835.0 <= om180["span_xyz"][1] <= 845.0
assert om180["trunk_z_span"] > 780.0
for sh in ("Outer_Membrane", "Inner_Plasma_Membrane", "Cytoplasmic_Lining"):
    assert env_check[500][sh]["active_obj"] == sh
    assert env_check[500][sh]["min_y"] >= -0.05 and env_check[500][sh]["max_verts"] <= 4
    assert portal_blockers[sh] == 0
pg500 = env_check[500]["Peptidoglycan_Sacculus"]
assert pg500["active_obj"] == "Peptidoglycan_Sacculus" and pg500["min_y"] >= -3.5 and pg500["faces"] > 15000 and pg500["max_verts"] <= 5
assert env_check[180]["Peptidoglycan_Sacculus"]["active_obj"] == "Peptidoglycan_Sacculus" and env_check[180]["Peptidoglycan_Sacculus"]["min_y"] < -390.0
assert portal_blockers["Peptidoglycan_Sacculus"] == 0

for oname, st in slice_stats.items():
    tol = 0.09 if oname == "Pool_ClpV_Diffusing" else 0.06
    assert (0.50 - tol) <= st["ratio_500"] <= (0.50 + tol) and st["min_y_500"] >= -0.5 and st["max_y_500"] > 300.0
assert 8.0 <= rmsd_1f_vip <= 11.2 and 0.70 <= rmsd_1f_ribo <= 1.15 and (rmsd_1f_vip / rmsd_1f_ribo) > 8.0
assert 0.36 <= rmsd_slowmo_ratio <= 0.54, f"5x slow-mo diffusion ratio off (~0.447): {rmsd_slowmo_ratio:.3f}"
assert 0.8 <= rmsd_1f_imtr <= 1.7 and rmsd_5f_imtr > 1.8
assert ompu_front == 0 and n_atp_f620 >= 20 and n_tr_f620 >= 150 and dither_ok
assert 1855 <= len(mc_pool_pts_180) <= 1905 and 0.42 <= (len(mc_pool_pts) / max(1, mc_pool_620_tot)) <= 0.58 and max(mc_pool_errs) < 2.5, (
    f"TssJLM pool count/OM error: {len(mc_pool_pts_180)}, {len(mc_pool_pts)}/{mc_pool_620_tot}, {max(mc_pool_errs)}"
)

# 6-start sheath PDB accuracy & <1 nm sub-nm template resolution
assert sheath_metrics["kabsch_rmsd_nm"] < 0.20
assert n_faces_vip_ext >= 1150 and n_faces_vip_con >= 1150 and 280 <= n_faces_vip_pool <= 380
assert len(bpy.data.objects["Mol_Ribosome_70S"].data.polygons) >= 1800
assert len(bpy.data.objects["Mol_Active_Baseplate_Wedge"].data.polygons) >= 620
assert len(bpy.data.objects["Mol_Active_TssJLM_Protomer"].data.polygons) >= 600
assert "Mol_TssJLM_Monomer" in bpy.data.objects and "Mol_Active_TagX" in bpy.data.objects
assert 22.0 <= sheath_metrics["od_ext_nm"] <= 24.8
assert 25.2 <= sheath_metrics["od_con_nm"] <= 27.6

# Site_08 dynamic PG cleavage (f=1480 intact -> f=1530 ~34 nm hole) & TagX IM hydrolase
scene.frame_set(1500); dg.update()
assert len(get_instances("T6SS_Site_08_TagX")) == 2, f"Expected 2 active TagX at f=1500, got {len(get_instances('T6SS_Site_08_TagX'))}"
scene.frame_set(1850); dg.update()
assert len(get_instances("T6SS_Site_08_TagX")) == 0, f"TagX failed to retire by f=1850: {len(get_instances('T6SS_Site_08_TagX'))}"

pg8_obj = bpy.data.objects["Peptidoglycan_Sacculus"]
s8_geom = SITES["Site_08"]
from gn_builders import PG_DEPTH
p_pg8_ctr = s8_geom["p_om"] + PG_DEPTH * s8_geom["ly"]
_p_pg8_np = np.array([p_pg8_ctr.x, p_pg8_ctr.y, p_pg8_ctr.z], dtype=np.float32)
scene.frame_set(1480); dg.update()
ev_pg8_pre = pg8_obj.evaluated_get(dg).to_mesh()
pg8_faces_pre = len(ev_pg8_pre.polygons)
_co_pre = np.empty(len(ev_pg8_pre.vertices) * 3, dtype=np.float32)
ev_pg8_pre.vertices.foreach_get("co", _co_pre)
pg8_minr_pre = float(np.linalg.norm(_co_pre.reshape(-1, 3) - _p_pg8_np, axis=1).min())
pg8_obj.evaluated_get(dg).to_mesh_clear()

scene.frame_set(1530); dg.update()
ev_pg8_post = pg8_obj.evaluated_get(dg).to_mesh()
pg8_faces_post = len(ev_pg8_post.polygons)
_co_post = np.empty(len(ev_pg8_post.vertices) * 3, dtype=np.float32)
ev_pg8_post.vertices.foreach_get("co", _co_post)
pg8_minr_post = float(np.linalg.norm(_co_post.reshape(-1, 3) - _p_pg8_np, axis=1).min())
pg8_obj.evaluated_get(dg).to_mesh_clear()
assert pg8_faces_post < pg8_faces_pre and pg8_minr_pre < 4.5 and 15.5 <= pg8_minr_post <= 22.0, (
    f"Site_08 PG cleavage check failed: faces {pg8_faces_pre}->{pg8_faces_post}, min_r {pg8_minr_pre:.1f}->{pg8_minr_post:.1f} nm"
)

# Even site spread & back-wall TssA disappearing behind y=0 while sheath continues to full chord
assert sorted_s[0] <= -800.0 and sorted_s[-1] >= 800.0 and mean_site_spacing >= 120.0
assert lat_s_dist_3_5 >= 220.0 and lat_s_dist_5_8 >= 220.0
assert nr_5 >= 195 and tip5_to_opp_im_nm <= 8.0
assert ta4_f360 == 1 and ta4_f978 == 0 and len(sh4_f978) >= 450 and min(p.y for p in sh4_f978) >= -0.05 and len(sh4_f1233) >= 900
assert ta7_f2098 == 1 and ta7_f2647 == 0 and len(sh7_f2647) >= 450 and min(p.y for p in sh7_f2647) >= -0.05 and len(sh7_f3005) >= 900

assert basal_bounds["Membrane_TssJLM"]["y_min"] < 5.0 and 38.0 <= basal_bounds["Membrane_TssJLM"]["y_max"] <= 41.5
assert 33.5 <= basal_bounds["Baseplate_TssEFGK"]["y_min"] <= 36.5 and 52.0 <= basal_bounds["Baseplate_TssEFGK"]["y_max"] <= 55.0
assert basal_bounds["Baseplate_TssEFGK"]["r_min"] > 3.5
assert basal_bounds["Spike_VgrG_PAAR"]["radial_ctr_off"] < 0.35 and 30.5 <= basal_bounds["Spike_VgrG_PAAR"]["y_min"] <= 33.5 and 52.0 <= basal_bounds["Spike_VgrG_PAAR"]["y_max"] <= 54.5
assert 51.0 <= basal_bounds["Hcp_Tube"]["y_min"] <= 54.0 and 48.5 <= basal_bounds["Sheath_TssBC"]["y_min"] <= 52.0
assert vip_dom3_dy_mesh < -1.5

assert bright_5_n == 5 * nr_5 and dark_5_n == nr_5
assert abs(mean_ext_twist - 23.5) < 0.6 and abs(mean_con_twist - 29.4) < 0.8 and con_mesh_ok

# Frame-360 cutaway stability, TssA cap proximity, & coherent diffusing/tumbling Fragment 0 + VgrG-PAAR tip
assert s1_spans[360][0] >= 400 and s1_spans[360][1] <= 70.0 and (s1_spans[360][2] - s1_spans[360][1]) > 380.0
assert len(s3_410) == 6 * nr_3 and len(s3_445) == 6 * nr_3 and abs(s3_len_410 - s3_len_445) < 1.0

assert -3.0 <= gap_8_1700 <= 6.5 and -3.0 <= gap_4_360 <= 6.5
assert abs(cum_spin_deg - nr_5 * 5.9) < 22.0
assert len(sh5_mid_con) >= 200 and len(sh5_mid_ext) >= 200, f"Site_05 mid-wave should show both contracted & extended: {(len(sh5_mid_con), len(sh5_mid_ext))}"
assert (sum(sh5_mid_con) / len(sh5_mid_con)) < (sum(sh5_mid_ext) / len(sh5_mid_ext)), "Contraction wave did not progress baseplate -> tip!"
assert abs(sp_stroke + nr_5 * 1.60) < 4.5
assert 12.0 <= sp_frag_drift <= 180.0, f"Fragment 0 did not diffuse cleanly: {sp_frag_drift}"
assert abs(dist_sp_hcp_2235 - dist_sp_hcp_2195) < 1.5, f"VgrG-PAAR detached prematurely from Fragment 0: {dist_sp_hcp_2195} -> {dist_sp_hcp_2235}"
assert frag0_tumble_deg >= 3.0, f"Fragment 0 failed to tumble: {frag0_tumble_deg}"
assert abs((p_ta_2120 - p_ta_2195).dot(ly_5)) < 15.0

assert n_2246 == nr_5 * 6 and max_r_2246 < 11.5 and len(cv_pts_2246) >= 100 and cv_max_r_2246 < 24.5
assert mean_r_2472 > 12.0 and 120 <= len(steps_mov_s5) <= 560 and mean_step_1f_s5 > 5.0 and p99_step_1f_s5 < 24.0
assert mean_r_2760 > 25.0, f"Site_05 late unfolding stalled at f=2760: mean_r={mean_r_2760:.1f}"
assert all(e < 2.5 for e in mc_errs.values())
assert len(bp_pts_2637) == 6 and bp_mean_pair > 35.0 and 28.0 < bp_max_rad < 95.0

assert has_master and fluor_ok and non_fluor_ok
assert hud_vis[10] == [] and hud_vis[180] == ["HUD_00_Vibrio_Facts"] and hud_vis[3000] == []
assert hud_vis[600] == ["HUD_01_Flagellum", "HUD_SlowMo_Flagellum"]
assert hud_vis[960] == ["HUD_02A_Protein_Diffusion"]
assert hud_vis[1280] == ["HUD_02B_T6SS_Action"]
assert hud_vis[1650] == ["HUD_03_Basal_Nucleation"]
assert hud_vis[2158] == ["HUD_04_Contraction_ClpV", "HUD_SlowMo_Contraction"]
assert hud_vis[2500] == ["HUD_04_Contraction_ClpV"] and hud_vis[2850] == ["HUD_04_Contraction_ClpV"]
_vf_font = bpy.data.objects["HUD_00_Vibrio_Facts_Title"].data.font.name.lower()
assert ("oblique" in _vf_font or "italic" in _vf_font), f"Vibrio cholerae title not italic: {_vf_font}"
assert bpy.data.objects["HUD_00_Vibrio_Facts_Subtitle"].data.body == "Gram-negative pathogen"
assert hud_text_bad == [], f"Banned HUD text: {hud_text_bad}"
assert hud_bullet_counts["HUD_02A_Protein_Diffusion"] == 3
assert all(cnt <= 4 for cnt in hud_bullet_counts.values()), f"Too many bullets: {hud_bullet_counts}"
for ob_hud in hud_col.objects:
    if ob_hud.name.endswith("_Panel"):
        xs_h = [v.co.x for v in ob_hud.data.vertices]
        assert min(xs_h) >= -3.15 and max(xs_h) <= 3.15, f"HUD horizontal overflow on {ob_hud.name}: {(min(xs_h), max(xs_h))}"
        if any(k in ob_hud.name for k in ("HUD_00", "HUD_01", "HUD_02B", "HUD_03")):
            assert max(xs_h) <= 1.35, f"Expected left-compact panel on {ob_hud.name}: max_x={max(xs_h):.3f}"
        if any(k in ob_hud.name for k in ("HUD_02A", "HUD_04")):
            assert min(xs_h) >= -1.35, f"Expected right-compact panel on {ob_hud.name}: min_x={min(xs_h):.3f}"
    if re.search(r"_B\d+$", ob_hud.name):
        assert ob_hud.data.size >= 0.15, f"HUD bullet font too small on {ob_hud.name}: {ob_hud.data.size}"

assert bpy.data.objects["HUD_01_Flagellum_Title"].data.body == "Polar Flagellum"
assert bpy.data.objects["HUD_03_Basal_Nucleation_Title"].data.body == "T6SS Assembly Initiation"
assert "0.2 hz" in bpy.data.objects["HUD_01_Flagellum_B4"].data.body.lower() and "7,500" in bpy.data.objects["HUD_01_Flagellum_B4"].data.body
assert "tube and needle" in bpy.data.objects["HUD_04_Contraction_ClpV_Subtitle"].data.body.lower()
assert "baseplate" in bpy.data.objects["HUD_04_Contraction_ClpV_B1"].data.body.lower()
assert "57%" in bpy.data.objects["HUD_04_Contraction_ClpV_B2"].data.body and "1 ms" in bpy.data.objects["HUD_04_Contraction_ClpV_B2"].data.body
assert "clpv₆" not in bpy.data.objects["HUD_04_Contraction_ClpV_B3"].data.body.lower()
b4_body = bpy.data.objects["HUD_04_Contraction_ClpV_B4"].data.body.lower()
assert "membrane complex" in b4_body and "wedges" not in b4_body

# No color names in any bullet point text; 'tumbling' instead of 'motor slowed'; 'unfold(s)' instead of 'strip(s)'
color_words_re = re.compile(r"\b(?:magenta|green|red|blue|yellow|orange|purple|gray|grey|cyan|pink)\b")
for ob_b in list(hud_col.objects) + list(bpy.data.collections["Annotations_HUD_FluorOverlay"].objects):
    if ob_b.type == "FONT" and re.search(r"_B\d+(?:_S\d+)?$", ob_b.name):
        bl = ob_b.data.body.lower()
        assert not color_words_re.findall(bl), f"Forbidden color word in bullet {ob_b.name}: {ob_b.data.body}"
        assert "strip" not in bl, f"Replace 'strip' with 'unfold' in {ob_b.name}: {ob_b.data.body}"

assert "tumbling" in bpy.data.objects["HUD_02A_Protein_Diffusion_B3"].data.body.lower()
assert "motor" not in bpy.data.objects["HUD_02A_Protein_Diffusion_B3"].data.body.lower()
assert "15,500" in bpy.data.objects["HUD_02A_Protein_Diffusion_B1"].data.body
assert "2,320" in bpy.data.objects["HUD_02A_Protein_Diffusion_B1"].data.body
assert "unfold" in bpy.data.objects["HUD_02B_T6SS_Action_B4"].data.body.lower()
assert "unfold" in bpy.data.objects["HUD_04_Contraction_ClpV_B3"].data.body.lower()

_hud_card_alphas = [n.inputs[1].default_value for n in bpy.data.materials["Mat_HUD_Card"].node_tree.nodes if n.type == "MATH"]
assert _hud_card_alphas and _hud_card_alphas[0] >= 0.93, f"HUD panel alpha too low: {_hud_card_alphas}"

scene.frame_set(600); dg.update()
_b1_ev = bpy.data.objects["HUD_01_Flagellum_B1"].evaluated_get(dg)
_b2_ev = bpy.data.objects["HUD_01_Flagellum_B2"].evaluated_get(dg)
_m_b1 = bpy.data.meshes.new_from_object(_b1_ev)
_m_b2 = bpy.data.meshes.new_from_object(_b2_ev)
_b1_bot = bpy.data.objects["HUD_01_Flagellum_B1"].location.y + min(v.co.y for v in _m_b1.vertices)
_b2_top = bpy.data.objects["HUD_01_Flagellum_B2"].location.y + max(v.co.y for v in _m_b2.vertices)
bpy.data.meshes.remove(_m_b1); bpy.data.meshes.remove(_m_b2)
assert (_b1_bot - _b2_top) >= 0.055, f"Bullet visual gap too tight: {_b1_bot - _b2_top:.4f}"

for ob_f in list(hud_col.objects) + list(bpy.data.collections["Annotations_HUD_FluorOverlay"].objects):
    if ob_f.type == "FONT":
        txt_l = ob_f.data.body.lower()
        assert not any(fn in txt_l for fn in ("msfgfp", "sfgfp", "mcherry", "mscarlet", "jf646")), f"Forbidden fusion name in {ob_f.name}: {ob_f.data.body}"

for ob_f in bpy.data.collections["Annotations_HUD_FluorOverlay"].objects:
    if ob_f.type == "FONT":
        txt_l = ob_f.data.body.lower()
        assert not any(wl in txt_l for wl in ("510 nm", "515 nm", "610 nm", "660 nm")), f"Forbidden wavelength in {ob_f.name}: {ob_f.data.body}"

assert "protein abundance" in bpy.data.objects["HUD_05A_Fluor_Method_Subtitle"].data.body.lower()
assert "diffusion in cytoplasm or membranes" in bpy.data.objects["HUD_05A_Fluor_Method_Subtitle"].data.body.lower()
assert bpy.data.objects.get("HUD_05A_Fluor_Method_B4") is None
def _join_spans(prefix: str) -> str:
    sp_obs = []
    for ob in bpy.data.collections["Annotations_HUD_FluorOverlay"].objects:
        m = re.match(rf"^{re.escape(prefix)}_S(\d+)$", ob.name)
        if m:
            sp_obs.append((int(m.group(1)), ob.data.body))
    sp_obs.sort()
    return "".join(b for _, b in sp_obs)
m_b1 = _join_spans("HUD_05A_Fluor_Method_B1")
m_b2 = _join_spans("HUD_05A_Fluor_Method_B2")
m_b3 = bpy.data.objects["HUD_05A_Fluor_Method_B3"].data.body
assert all(k in m_b1 for k in ("TssB", "25,318", "ClpV", "3,164", "monomers/cell"))
assert all(k in m_b2 for k in ("TssG₆", "154", "TssM₁₀", "1,905", "TssA₁₂", "455", "monomers/cell"))
assert "equal photon yield" in m_b3.lower() and "3d psf" in m_b3.lower()

assert len(pom_objs) == 13 and has_flil and "Motor_O_Ring" in bpy.data.objects
assert min_y_c180 <= -20.0 and min_y_c500 >= -0.5
assert abs(dc_180 - 60.0) < 2.0 and abs(de_180 - 60.0) < 2.0 and abs(dp_180 + 408.0) < 5.0
assert abs(dc_deg - 12.0) < 0.8 and abs(de_deg - 12.0) < 0.8 and abs(dp_deg + 81.6) < 1.5
assert dz_du_base < 0.0

assert set(non_manifold) <= {"Cytoplasmic_Lining.Cutaway:EXACT"}, f"Unexpected non-MANIFOLD booleans: {non_manifold}"
assert realize_nodes == [], f"Remaining RealizeInstances: {realize_nodes}"
assert step_ms[600] < 800.0 and step_ms[1425] < 800.0, f"Frame step too slow: {step_ms}"

# 7. Dynamic 3D Slice Rotation (RotZ -90 deg -> keeps X >= 0 including FULL Y in [-420, +420]) + Keep_Sliced_For_GI Toggle
scene.frame_set(1000)
cutter = bpy.data.objects["Cutaway_PoleToPole"]
cutter.rotation_euler = (0.0, 0.0, -0.5 * math.pi)
dg.update()

rot_slice_stats = {}
for m_name in ("Outer_Membrane", "Peptidoglycan_Sacculus"):
    me_s = bpy.data.objects[m_name].evaluated_get(dg).to_mesh()
    xs_s = [v.co.x for v in me_s.vertices]
    ys_s = [v.co.y for v in me_s.vertices]
    rot_slice_stats[m_name] = (round(min(xs_s), 1), round(min(ys_s), 1), round(max(ys_s), 1))
    bpy.data.objects[m_name].evaluated_get(dg).to_mesh_clear()
assert rot_slice_stats["Outer_Membrane"][0] >= -2.0 and rot_slice_stats["Outer_Membrane"][1] < -380.0 and rot_slice_stats["Outer_Membrane"][2] > 380.0
assert rot_slice_stats["Peptidoglycan_Sacculus"][0] >= -15.0 and rot_slice_stats["Peptidoglycan_Sacculus"][1] < -360.0 and rot_slice_stats["Peptidoglycan_Sacculus"][2] > 360.0

for pname in ("Ribosomes_70S", "Pool_TssBC_Diffusing"):
    p_s = [p for _, p, _, _, _ in get_instances(pname)]
    s_tuple = (len(p_s), round(min(p.x for p in p_s), 1), round(min(p.y for p in p_s), 1), round(max(p.y for p in p_s), 1))
    rot_slice_stats[pname] = s_tuple
    assert s_tuple[1] >= -1.0 and s_tuple[2] < -300.0 and s_tuple[3] > 300.0, f"{pname} failed 90-deg slice check: {s_tuple}"

scene.frame_set(1010)
cutter.rotation_euler = (math.radians(-18.0), 0.0, math.radians(38.0))
dg.update()
n_site6_obl = len(get_instances("T6SS_Site_06_Sheath_TssBC"))
assert n_site6_obl == 0, f"Site_06 floated on oblique slice! n={n_site6_obl}"

bpy.data.node_groups["GN_Eval_Slice_Plane"].nodes["Keep_Sliced_For_GI"].boolean = True
dg.update()
n_vip_gi = len(get_instances("Pool_TssBC_Diffusing"))
n_vip_gi_tot = n_vip_gi + sum(len(get_instances(f"T6SS_Site_{i:02d}_Sheath_TssBC")) for i in range(1, 16))
n_ribo_gi = len(get_instances("Ribosomes_70S"))
assert n_vip_gi_tot == 15500 and n_ribo_gi == 1800, f"Keep_Sliced_For_GI failed: {(n_vip_gi, n_vip_gi_tot, n_ribo_gi)}"
cutter.rotation_euler = (0.0, 0.0, 0.0)
bpy.data.node_groups["GN_Eval_Slice_Plane"].nodes["Keep_Sliced_For_GI"].boolean = False
dg.update()
print("7_LIVE_3D_SLICE_AND_GI:", {"rot_neg90x_stats": rot_slice_stats, "site6_obl_f1010": n_site6_obl, "gi_keep_counts": (n_vip_gi, n_vip_gi_tot, n_ribo_gi)})

# 8. Extended Open-Cell Firing, Re-Closure & PSF Reveal, 1-Frame Fluor Contraction, & Timeline Conservation
def _sheath_len(stag, f):
    st = SITES[stag]
    scene.frame_set(f)
    pts = [p for _, p, _, _, _ in get_instances(f"T6SS_{stag}_Sheath_TssBC")]
    if not pts:
        return 0, 0.0
    ds = [(p - st["p_om"]).dot(st["ly"]) for p in pts]
    return len(pts), round(max(ds) - min(ds), 1)

# Site_07 (T_Fire0=2595 -> f=2915) & Site_08 (T_Fire0=2680 -> f=3000)
n7_2905, len7_2905 = _sheath_len("Site_07", 2905)
n7_2935, len7_2935 = _sheath_len("Site_07", 2935)
sh7_con_2935 = all("Mol_Active_TssBC_Con" in nm for nm, _, _, _, _ in get_instances("T6SS_Site_07_Sheath_TssBC"))
n8_2990, len8_2990 = _sheath_len("Site_08", 2990)
n8_3020, len8_3020 = _sheath_len("Site_08", 3020)
assert n7_2935 > n7_2905 + 300 and sh7_con_2935 and (len8_2990 - len8_3020) > 250.0, (
    f"Site_07/08 contraction check failed: {(n7_2905, len7_2905, n7_2935, len7_2935, sh7_con_2935, len8_2990, len8_3020)}"
)

scene.frame_set(3650); dg.update()
assert abs(cutter.location.y + 460.0) < 0.5, f"Cell failed to re-close by f=3650: cutter y={cutter.location.y}"
ev_om3650 = bpy.data.objects["Outer_Membrane"].evaluated_get(dg).to_mesh()
om3650_miny = min(v.co.y for v in ev_om3650.vertices)
bpy.data.objects["Outer_Membrane"].evaluated_get(dg).to_mesh_clear()
tssbc3650 = [p for _, p, _, _, _ in get_instances("Pool_TssBC_Diffusing")]
tssbc3650_sites = sum(len(get_instances(f"T6SS_Site_{i:02d}_Sheath_TssBC")) for i in range(1, 16))
assert om3650_miny < -400.0 and (len(tssbc3650) + tssbc3650_sites) == 15500 and min(p.y for p in tssbc3650) < -320.0 and max(p.y for p in tssbc3650) > 320.0

# 8b. Strict copy-number conservation across closed-cell & EEVEE fluorescence frames (180 + 3650..4250)
conserve_checks = {}
for f_c in (180, 3650, 3850, 4050, 4250):
    scene.frame_set(f_c)
    v_pool = len(get_instances("Pool_TssBC_Diffusing"))
    v_sites = sum(len(get_instances(f"T6SS_Site_{i:02d}_Sheath_TssBC")) for i in range(1, 16))
    c_pool = len(get_instances("Pool_ClpV_Diffusing"))
    c_sites = sum(len(get_instances(f"T6SS_Site_{i:02d}_ClpV_Swarm")) for i in range(1, 16))
    m_pool = len(get_instances("Pool_TssJLM_Membrane"))
    m_sites = sum(len(get_instances(f"T6SS_Site_{i:02d}_Membrane_TssJLM")) for i in range(1, 16))
    assert v_pool + v_sites == 15500, f"TssBC non-conserved at f={f_c}: {v_pool}+{v_sites}!={15500}"
    assert c_pool + c_sites == 527, f"ClpV6 non-conserved at f={f_c}: {c_pool}+{c_sites}!={527}"
    assert m_pool + 2 * m_sites == 1905, f"TssM non-conserved at f={f_c}: {m_pool}+2*{m_sites}!={1905}"
    row_c = {"tssbc": (v_pool, v_sites), "clpv": (c_pool, c_sites), "tssm": (m_pool, 2 * m_sites)}
    if f_c == 180:
        h_pool = len(get_instances("Pool_Hcp_Diffusing"))
        h_sites = sum(len(get_instances(f"T6SS_Site_{i:02d}_Hcp_Tube")) for i in range(1, 10))
        b_pool = len(get_instances("Pool_Baseplate_Wedges"))
        b_sites = sum(len(get_instances(f"T6SS_Site_{i:02d}_Baseplate_TssEFGK")) for i in range(1, 10))
        sp_pool = len(get_instances("Pool_VgrG_Diffusing"))
        sp_sites = sum(len(get_instances(f"T6SS_Site_{i:02d}_Spike_VgrG_PAAR")) for i in range(1, 10))
        ta_pool = len(get_instances("Pool_TssA_Diffusing"))
        ta_sites = sum(len(get_instances(f"T6SS_Site_{i:02d}_Cap_TssA")) for i in range(1, 10))
        tx_pool = len(get_instances("Pool_TagX_IM"))
        tx_sites = len(get_instances("T6SS_Site_08_TagX"))
        assert h_pool + h_sites == 2320, f"Hcp non-conserved @ 180: {h_pool}+{h_sites}"
        assert b_pool + b_sites == 154, f"BP non-conserved @ 180: {b_pool}+{b_sites}"
        assert sp_pool + sp_sites == 96, f"VgrG non-conserved @ 180: {sp_pool}+{sp_sites}"
        assert ta_pool + ta_sites == 38, f"TssA non-conserved @ 180: {ta_pool}+{ta_sites}"
        assert tx_pool + tx_sites == 340, f"TagX non-conserved @ 180: {tx_pool}+{tx_sites}"
        row_c.update({"hcp": (h_pool, h_sites), "bp": (b_pool, b_sites), "vgrg": (sp_pool, sp_sites), "tssa": (ta_pool, ta_sites), "tagx": (tx_pool, tx_sites)})
    conserve_checks[f_c] = row_c
print("8B_CONSERVATION:", conserve_checks)

# Check Site_10 1-frame real-time contraction inside Act 9 (T_Fire0=4650 -> f=4274)
fluor_cycles = {}
n_e10, l_e10 = _sheath_len("Site_10", 4273)
s10_all_ext = all("Mol_Active_TssBC_Con" not in nm for nm, _, _, _, _ in get_instances("T6SS_Site_10_Sheath_TssBC"))
n_c10, l_c10 = _sheath_len("Site_10", 4275)
s10_all_con = all("Mol_Active_TssBC_Con" in nm for nm, _, _, _, _ in get_instances("T6SS_Site_10_Sheath_TssBC"))
scene.frame_set(4282)
n_cv10 = len(get_instances("T6SS_Site_10_ClpV_Swarm"))
assert s10_all_ext and s10_all_con, f"Site_10 1-frame contraction snap failed: ext={s10_all_ext}, con={s10_all_con}"
assert n_e10 == 6 * SITES["Site_10"]["nr"] and (l_e10 - l_c10) > 250.0 and n_cv10 >= 90, (
    f"Site_10 failed Act 9 fluorescence check: {(n_e10, l_e10, n_c10, l_c10, n_cv10)}"
)
fluor_cycles["Site_10"] = (round(SITES["Site_10"]["p_om"].y, 1), n_e10, round(l_e10 - l_c10, 1), n_cv10)

# Verify fast TssJLM post-contraction membrane dispersal on Site_09 (T_Fire0=2880 -> f=3200, T_Off0=2910 -> f=3230)
scene.frame_set(3215)
mc9_dock = [p for _, p, _, _, _ in get_instances("T6SS_Site_09_Membrane_TssJLM")]
mc9_rad_dock = max((p - SITES["Site_09"]["p_om"] - (p - SITES["Site_09"]["p_om"]).dot(SITES["Site_09"]["ly"]) * SITES["Site_09"]["ly"]).length for p in mc9_dock)
scene.frame_set(3280)
mc9_disp = [p for _, p, _, _, _ in get_instances("T6SS_Site_09_Membrane_TssJLM")]
mc9_rad_disp = max((p - SITES["Site_09"]["p_om"] - (p - SITES["Site_09"]["p_om"]).dot(SITES["Site_09"]["ly"]) * SITES["Site_09"]["ly"]).length for p in mc9_disp)
assert mc9_rad_dock < 12.0 and mc9_rad_disp > 18.0, f"Site_09 MC fast dispersal failed: dock={mc9_rad_dock:.1f}, disp={mc9_rad_disp:.1f}"

# Verify continuous 3-6 active structures in Blender across f=3650..4335 (Act 8-9) & across all 12 modality windows in v4_scene_timeline.json
occ_samples = {}
for f_occ in (3650, 3850, 4050, 4250, 4330):
    scene.frame_set(f_occ)
    act_names = []
    for stag_o in sorted(k for k in SITES if int(k.split("_")[1]) >= 9):
        pts_sh = [p for _, p, _, _, _ in get_instances(f"T6SS_{stag_o}_Sheath_TssBC")]
        if len(pts_sh) > 0:
            sto = SITES[stag_o]
            n_bound = sum(1 for p in pts_sh if (p - (sto["p_om"] + (p - sto["p_om"]).dot(sto["ly"]) * sto["ly"])).length <= 18.0)
            if n_bound >= 12:
                act_names.append(stag_o)
                continue
        pts_mc = [p for _, p, _, _, _ in get_instances(f"T6SS_{stag_o}_Membrane_TssJLM")]
        if len(pts_mc) > 0:
            sto = SITES[stag_o]
            r_mc = sum((p - (sto["p_om"] + (p - sto["p_om"]).dot(sto["ly"]) * sto["ly"])).length for p in pts_mc) / len(pts_mc)
            if r_mc <= 12.0:
                act_names.append(stag_o)
    assert 3 <= len(act_names) <= 6, f"Active structure count out of [3,6] at f={f_occ}: {len(act_names)} {act_names}"
    occ_samples[f_occ] = (len(act_names), act_names)

assert V4_TIMELINE["total_frames"] == 7700 and len(V4_TIMELINE["sites"]) == 47
timeline_occ = {}
y_glass_ref = -(R_OM_MID + 5.0)
for mw in V4_TIMELINE["modality_windows"]:
    if mw["name"] in ("Act10B_PixRamp", "Act9_Shrink"):
        continue
    acts_mw, infoc_mw, tirf_mw = [], [], []
    for f_mw in range(mw["f_start"], mw["f_end"] + 1, 6):
        b_mw, _ = eval_bio_clock(f_mw)
        acts_mw.append(sum(1 for st_t in V4_TIMELINE["sites"] if st_t["T_MC0"] <= b_mw <= st_t["T_Fire0"] + 635.0))
        infoc_mw.append(sum(1 for st_t in V4_TIMELINE["sites"] if abs(st_t["p_om"][1]) <= 35.0 and st_t["T_MC0"] <= b_mw <= st_t["T_Fire0"] + 30.0))
        tirf_mw.append(sum(1 for st_t in V4_TIMELINE["sites"] if ((st_t["p_om"][1] + IM_DEPTH * st_t["ly"][1]) - y_glass_ref) <= 85.0 and st_t["T_MC0"] <= b_mw <= st_t["T_Fire0"] + 30.0))
    assert min(acts_mw) >= 3 and max(acts_mw) <= 6, f"{mw['name']} active out of [3,6]: {min(acts_mw)}..{max(acts_mw)}"
    if "TIRF" in mw["name"]:
        min_req = 1 if mw["name"] == "Act13A_TIRFSIM25" else 2
        assert min(tirf_mw) >= min_req, f"{mw['name']} coverslip TssM < {min_req}: {min(tirf_mw)}..{max(tirf_mw)}"
        timeline_occ[mw["name"]] = ((min(acts_mw), max(acts_mw)), (min(tirf_mw), max(tirf_mw)))
    else:
        assert min(infoc_mw) >= 2, f"{mw['name']} in-focus mid-plane TssM < 2: {min(infoc_mw)}..{max(infoc_mw)}"
        timeline_occ[mw["name"]] = ((min(acts_mw), max(acts_mw)), (min(infoc_mw), max(infoc_mw)))

ng_fm = bpy.data.node_groups["NG_Fluorescence_Master"]
comp_nt = scene.compositing_node_group
assert comp_nt is not None and comp_nt.name == "Comp_Fluorescence_PSF"
scene.frame_set(1000); dg.update()
assert abs(ng_fm.nodes["Fluorescence_Master_Gain"].outputs[0].default_value) < 0.01
assert abs(ng_fm.nodes["Dark_Cytosol_Mode"].outputs[0].default_value) < 0.01
assert abs(comp_nt.nodes["PSF_Mix"].outputs[0].default_value) < 0.01
assert bpy.data.objects["Key_Light"].data.energy > 1e8 and scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value > 0.5

# Early Act 8 glow at f=3340 + lights=0 & dark cytosol at f=3420 + nonfluor hidden at f=3435
scene.frame_set(3340); dg.update()
assert abs(ng_fm.nodes["Fluorescence_Master_Gain"].outputs[0].default_value - 1.0) < 0.01

scene.frame_set(3420); dg.update()
assert abs(ng_fm.nodes["Dark_Cytosol_Mode"].outputs[0].default_value - 1.0) < 0.01
for ln in ("Key_Light", "Fill_Light", "Flagellum_Fill", "Rim_Light", "Cutaway_Interior_Glow"):
    assert bpy.data.objects[ln].data.energy == 0.0, f"{ln} not dimmed at f=3420"
assert scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value == 0.0

scene.frame_set(3435); dg.update()
for nf_name in ("Ribosomes_70S", "Peptidoglycan_Sacculus", "Pool_TagX_IM", "T6SS_Site_05_Hcp_Tube"):
    assert bpy.data.objects[nf_name].hide_render is True, f"{nf_name} not hidden at f=3435"

for f_sharp in (3650, 3765):
    scene.frame_set(f_sharp); dg.update()
    assert abs(cutter.location.y + 460.0) < 0.5, f"Cell not closed at f={f_sharp}"
    assert abs(comp_nt.nodes["PSF_Mix"].outputs[0].default_value) < 0.01, f"PSF blur started too early at f={f_sharp}"

for f_psf in (3950, 4150):
    scene.frame_set(f_psf); dg.update()
    assert abs(comp_nt.nodes["PSF_Mix"].outputs[0].default_value - 1.0) < 0.01, f"PSF_Mix != 1 at f={f_psf}"

for cn in ("Unpix_Lin_Scale", "Unpix_Knee_Ceiling", "Unpix_Use_Knee", "Fiji_LUT_Mix", "Exp_Magenta", "PSF_Phase_Blur"):
    assert cn in comp_nt.nodes, f"Missing compositor node {cn}"
assert abs(comp_nt.nodes["Unpix_Use_Knee"].outputs[0].default_value - 1.0) < 0.01
assert abs(comp_nt.nodes["Fiji_LUT_Mix"].outputs[0].default_value - 1.0) < 0.01
for k_b in range(4):
    assert f"PSF_Z{k_b}_Red" in comp_nt.nodes and f"PSF_Z{k_b}_Green" in comp_nt.nodes and f"PSF_Z{k_b}_Blue" in comp_nt.nodes

for _mn in ("Mat_Pool_Sheath_TssBC", "Mat_Pool_Sheath_DarkStrand", "Mat_Active_Sheath_TssBC", "Mat_Active_Sheath_DarkStrand",
            "Mat_Pool_ClpV", "Mat_Active_ClpV", "Mat_Pool_TssJLM", "Mat_Active_TssJLM"):
    _pvols = [n.inputs["Fac"].default_value for n in bpy.data.materials[_mn].node_tree.nodes if n.type == "MIX_SHADER" and not n.inputs["Fac"].is_linked]
    assert len(_pvols) == 1 and abs(_pvols[0] - 0.05) < 1e-5, f"{_mn} p_vol != 0.05: {_pvols}"

vl0_aovs = {a.name for a in scene.view_layers[0].aovs}
assert len(scene.view_layers) == 2 and [vl.name for vl in scene.view_layers] == ["ViewLayer", "HUD_Overlay"], (
    f"Stale view layers: {[vl.name for vl in scene.view_layers]}"
)
assert len(scene.view_layers[0].aovs) == 5 and vl0_aovs == {"Fl_Z0", "Fl_Z1", "Fl_Z2", "Fl_Z3", "Fl_Phase"}, (
    f"Duplicate AOVs: {[a.name for a in scene.view_layers[0].aovs]}"
)
bad_bake_targets = [
    f"{ob.name}:{b.bake_target}"
    for ob in bpy.data.objects
    for m in ob.modifiers if m.type == "NODES"
    for b in m.bakes if b.bake_target != "PACKED"
]
assert bad_bake_targets == [], f"Expected PACKED bakes, found: {bad_bake_targets[:10]}"
assert "T6SS_Site_10_Hcp_Tube" not in bpy.data.objects
assert bpy.data.objects["Outer_Membrane"].hide_render is False and bpy.data.objects["Pool_TssJLM_Membrane"].hide_render is False

# 9. HUD_Overlay Verification (HUD_05A method card, integer TimeClock, HUD_05_Fluorescence + 100 nm bar)
assert "HUD_Overlay" in [vl.name for vl in scene.view_layers]
bpy.context.window.view_layer = scene.view_layers["HUD_Overlay"]
dg_hud = bpy.context.evaluated_depsgraph_get()

scene.frame_set(3550); dg_hud.update()
ev_m_p = bpy.data.objects["HUD_05A_Fluor_Method_Panel"].evaluated_get(dg_hud)
assert not ev_m_p.hide_render and ev_m_p.color[3] > 0.9

scene.frame_set(3940); dg_hud.update()
assert bpy.data.objects["HUD_05A_Fluor_Method_Panel"].evaluated_get(dg_hud).hide_render

assert "HUD_05_TimeClock_Panel" not in bpy.data.objects and "HUD_05_TimeClock_AccentBar" not in bpy.data.objects
ng_clk = bpy.data.node_groups["GN_HUD_TimeClock"]
_clk_stc = [n for n in ng_clk.nodes if n.bl_idname == "GeometryNodeStringToCurves"]
assert _clk_stc and _clk_stc[0].inputs["Size"].default_value >= 0.15
assert ng_clk.nodes["TimeClock_SecStr"].inputs["Decimals"].default_value == 0
assert ng_clk.nodes["TimeClock_SpdStr"].inputs["Decimals"].default_value == 0
_clk_t0_subs = [n.inputs[1].default_value for n in ng_clk.nodes if n.type == "MATH" and n.operation == "SUBTRACT"]
assert _clk_t0_subs and abs(_clk_t0_subs[0] - eval_bio_clock(BIO_RAMP_START)[0]) < 0.05

clock_counts = {}
for f_fl in (3950, 4150, 4280):
    scene.frame_set(f_fl); dg_hud.update()
    ev_fl_p = bpy.data.objects["HUD_05_Fluorescence_Panel"].evaluated_get(dg_hud)
    ev_fl_sb = bpy.data.objects["HUD_05_ScaleBar_200nm"].evaluated_get(dg_hud)
    ev_sb_200 = bpy.data.objects["HUD_05_ScaleBar_Label"].evaluated_get(dg_hud)
    ev_clk = bpy.data.objects["HUD_05_TimeClock"].evaluated_get(dg_hud)
    assert not ev_fl_p.hide_render and ev_fl_p.color[3] > 0.9
    assert not ev_fl_sb.hide_render and ev_fl_sb.color[3] > 0.9
    assert not ev_sb_200.hide_render and ev_sb_200.color[3] > 0.9
    assert not ev_clk.hide_render and ev_clk.color[3] > 0.9
    clk_glyphs = [i for i in dg_hud.object_instances if i.is_instance and i.parent and i.parent.original.name == "HUD_05_TimeClock"]
    assert len(clk_glyphs) >= 6, f"TimeClock empty at f={f_fl}: {len(clk_glyphs)}"
    clock_counts[f_fl] = len(clk_glyphs)

scene.frame_set(4320); dg_hud.update()
for h_off in ("HUD_05_Fluorescence_Panel", "HUD_05_ScaleBar_200nm", "HUD_05_ScaleBar_Label", "HUD_05_TimeClock"):
    assert bpy.data.objects[h_off].evaluated_get(dg_hud).hide_render, f"{h_off} still visible at f=4320"

copy_txt_ob = bpy.data.objects["HUD_Copyright_Text"]
copy_bg_ob = bpy.data.objects["HUD_Copyright_Bg"]
assert "Marek Basler" in copy_txt_ob.data.body and "2026" in copy_txt_ob.data.body
for f_cp in (180, 4320):
    scene.frame_set(f_cp); dg_hud.update()
    assert not copy_txt_ob.evaluated_get(dg_hud).hide_render
    assert not copy_bg_ob.evaluated_get(dg_hud).hide_render

sb_xs = [v.co.x for v in bpy.data.objects["HUD_05_ScaleBar_200nm"].data.vertices]
sb_len_meas = max(sb_xs) - min(sb_xs)
assert abs(sb_len_meas - (200.0 / 3350.0) * 6.40) < 0.005, f"200nm bar wrong length: {sb_len_meas}"
assert bpy.data.objects["HUD_05_ScaleBar_Label"].data.body == "200 nm"
assert "tssb" in bpy.data.objects["HUD_05_Fluorescence_SubSpan_1"].data.body.lower()
assert "clpv" in bpy.data.objects["HUD_05_Fluorescence_SubSpan_3"].data.body.lower()
assert "tssm" in bpy.data.objects["HUD_05_Fluorescence_SubSpan_5"].data.body.lower()
assert "tssa" in bpy.data.objects["HUD_05_Fluorescence_SubSpan_7"].data.body.lower()
assert bpy.data.objects["HUD_05_Fluorescence_Title"].data.size >= 0.19
bpy.context.window.view_layer = scene.view_layers[0]

print("8_EXTENDED_FLUOR_PSF:", {
    "Site07_backwall_n_ext_con": (n7_2905, len7_2905, n7_2935, len7_2935, sh7_con_2935),
    "Site08_stroke_nm": round(len8_2990 - len8_3020, 1),
    "Site08_pg_cleavage": (pg8_faces_pre, pg8_faces_post, round(pg8_minr_pre, 1), round(pg8_minr_post, 1)),
    "closed_om3650_miny": round(om3650_miny, 1),
    "tssbc3650_count_yrange": (len(tssbc3650), round(min(p.y for p in tssbc3650), 1), round(max(p.y for p in tssbc3650), 1)),
    "fluor_cycles_eevee": fluor_cycles,
    "mc9_fast_dispersal_nm": (round(mc9_rad_dock, 1), round(mc9_rad_disp, 1)),
    "occupancy_samples_blender": occ_samples,
    "timeline_47site_windows": timeline_occ,
    "clock_glyph_counts": clock_counts,
    "scalebar_200nm_camlen": round(sb_len_meas, 4),
    "aovs": sorted(vl0_aovs),
})

print("ALL_QUANTITATIVE_ASSERTIONS_PASSED")
