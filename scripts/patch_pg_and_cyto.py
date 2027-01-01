# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Offline zero-rebake patcher for Peptidoglycan_Sacculus, Lpp_Lipoprotein_Tethers,
and post-simulation cytoplasmic confinement across T6SS_Animation and T6SS_Animation_Short.

Usage:
  /path/to/bpy/python patch_pg_and_cyto.py --blend /path/to/T6SS_Animation.blend --mode main
  /path/to/bpy/python patch_pg_and_cyto.py --blend /path/to/T6SS_Animation.blend --mode short
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector


def _ensure_gn_imports(blend_path: Path):
    cand_dirs = [
        blend_path.parent / "scripts",
        Path(__file__).resolve().parent,
    ]
    for d in cand_dirs:
        if (d / "gn_builders.py").is_file() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
    import gn_builders as gb
    return gb


def build_uniform_pg_mesh(
    gb,
    spacing_nm: float = 5.5,
    exclude_spheres: list[tuple[Vector, float]] | None = None,
    mesh_name: str = "Peptidoglycan_Sacculus_UniformMesh",
) -> bpy.types.Mesh:
    """Build continuous uniform (~5.5 nm) pole-to-pole PG sacculus mesh along meridional arc length."""
    exclude_spheres = exclude_spheres or []

    def _is_blocked(pt: Vector) -> bool:
        return any((pt - ctr).length < rad for ctr, rad in exclude_spheres)

    n_prof = 2000
    ths = np.linspace(0.0, math.pi, n_prof)
    s_prof = -gb.L_HALF * np.cos(ths)
    pts_mer: list[Vector] = []
    ax_mer: list[float] = []
    r_mer: list[float] = []
    for i, sv_np in enumerate(s_prof):
        sv = float(sv_np)
        if i == 0:
            c0, T0, _, _ = gb.spine_frame(-gb.L_HALF)
            pt = c0 + gb.PG_DEPTH * T0
            pts_mer.append(pt)
            ax_mer.append(+gb.PG_DEPTH)
            r_mer.append(0.0)
        elif i == n_prof - 1:
            c1, T1, _, _ = gb.spine_frame(+gb.L_HALF)
            pt = c1 - gb.PG_DEPTH * T1
            pts_mer.append(pt)
            ax_mer.append(-gb.PG_DEPTH)
            r_mer.append(0.0)
        else:
            pt, _ = gb.vibrio_surface_point_normal(sv, 0.5 * math.pi, depth_inward=gb.PG_DEPTH)
            c_i, T_i, _, _ = gb.spine_frame(sv)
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

    c_l, T_l, _, _ = gb.spine_frame(-gb.L_HALF)
    p_pole_l = c_l + gb.PG_DEPTH * T_l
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

        c_v, T_v, N_v, B_front = gb.spine_frame(s_v)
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

    c_r, T_r, _, _ = gb.spine_frame(+gb.L_HALF)
    p_pole_r = c_r - gb.PG_DEPTH * T_r
    v_pole_r = -1
    if not _is_blocked(p_pole_r):
        v_pole_r = len(pg_verts)
        pg_verts.append(tuple(p_pole_r))
        pg_rads.append(0.95)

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
    gb,
    exclude_spheres: list[tuple[Vector, float]] | None = None,
    cut_front_half: bool = False,
    mesh_name: str = "Lpp_Lipoprotein_Tethers_UniformMesh",
    seed: int = 202711,
) -> bpy.types.Mesh:
    """Build uniform Lpp lipoprotein tethers bridging PG <-> OM inner leaflet continuously around poles."""
    exclude_spheres = exclude_spheres or []
    rng_lpp = random.Random(seed)

    def _is_blocked(pt: Vector) -> bool:
        return any((pt - ctr).length < rad for ctr, rad in exclude_spheres)

    n_prof = 1000
    ths = np.linspace(0.0, math.pi, n_prof)
    s_prof = -gb.L_HALF * np.cos(ths)
    pts_mer: list[Vector] = []
    r_mer: list[float] = []
    for i, sv_np in enumerate(s_prof):
        sv = float(sv_np)
        if i == 0:
            c0, T0, _, _ = gb.spine_frame(-gb.L_HALF)
            pts_mer.append(c0 + gb.PG_DEPTH * T0)
            r_mer.append(0.0)
        elif i == n_prof - 1:
            c1, T1, _, _ = gb.spine_frame(+gb.L_HALF)
            pts_mer.append(c1 - gb.PG_DEPTH * T1)
            r_mer.append(0.0)
        else:
            pt, _ = gb.vibrio_surface_point_normal(sv, 0.5 * math.pi, depth_inward=gb.PG_DEPTH)
            c_i, T_i, _, _ = gb.spine_frame(sv)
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

    n_rim = 110
    for lv in np.linspace(18.0, total_l - 18.0, n_rim):
        idx = max(1, min(n_prof - 1, int(np.searchsorted(cum_l, lv))))
        t = (float(lv) - float(cum_l[idx - 1])) / max(1e-9, float(cum_l[idx] - cum_l[idx - 1]))
        sv = float(s_prof[idx - 1]) * (1.0 - t) + float(s_prof[idx]) * t
        rv = r_mer[idx - 1] * (1.0 - t) + r_mer[idx] * t
        for psi_deg in (90.0, 270.0):
            psi_base = math.radians(psi_deg)
            for y_off in (-14.0, -3.0, 3.0, 14.0):
                d_psi = y_off / max(16.0, rv)
                pa, _ = gb.vibrio_surface_point_normal(sv, psi_base + d_psi, depth_inward=gb.PG_DEPTH)
                pb, _ = gb.vibrio_surface_point_normal(sv, psi_base + d_psi, depth_inward=gb.OM_THICK)
                _add_tether(pa, pb, rad=0.80, segs=6)

    n_rand = 0
    tries = 0
    while n_rand < 440 and tries < 4000:
        tries += 1
        lv = rng_lpp.uniform(8.0, total_l - 8.0)
        idx = max(1, min(n_prof - 1, int(np.searchsorted(cum_l, lv))))
        t = (lv - float(cum_l[idx - 1])) / max(1e-9, float(cum_l[idx] - cum_l[idx - 1]))
        sv = float(s_prof[idx - 1]) * (1.0 - t) + float(s_prof[idx]) * t
        rv = r_mer[idx - 1] * (1.0 - t) + r_mer[idx] * t
        if rng_lpp.random() > min(1.0, rv / gb.R_OM_MID + 0.03):
            continue
        psi_l = rng_lpp.uniform(0.0, 2.0 * math.pi)
        pa, _ = gb.vibrio_surface_point_normal(sv, psi_l, depth_inward=gb.PG_DEPTH)
        pb, _ = gb.vibrio_surface_point_normal(sv, psi_l, depth_inward=gb.OM_THICK)
        n_before = len(lpp_mids)
        _add_tether(pa, pb, rad=0.72, segs=5)
        if len(lpp_mids) > n_before:
            n_rand += 1

    bmesh.ops.recalc_face_normals(bm_lpp, faces=bm_lpp.faces)
    me = bpy.data.meshes.new(mesh_name)
    bm_lpp.to_mesh(me)
    bm_lpp.free()
    return me


def build_gn_pg_site08_cleavage_points(gb, site_pg_pos: tuple[float, float, float]) -> bpy.types.NodeTree:
    """Point-deletion TagX cleavage modifier placed strictly before PG_Network_GN on unified Peptidoglycan_Sacculus."""
    name = "GN_PG_Site08_Cleavage_Points"
    old_ng = bpy.data.node_groups.get(name)
    if old_ng is not None:
        bpy.data.node_groups.remove(old_ng)

    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for k, dv in (("T_Cleave0", 1260.0), ("T_Cleave1", 1295.0), ("R_Hole_Max", 17.0)):
        s = ng.interface.new_socket(name=k, in_out="INPUT", socket_type="NodeSocketFloat")
        s.default_value = dv
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    bio_frame, _, _ = gb._bio_clock(ng)
    r_hole = gb._map(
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
    dist_site = gb._vmath(ng, "DISTANCE", pos, tuple(float(v) for v in site_pg_pos))
    in_hole = gb._math(ng, "LESS_THAN", dist_site, r_hole)

    del_p = ng.nodes.new("GeometryNodeDeleteGeometry")
    del_p.domain = "POINT"
    ng.links.new(gin.outputs["Geometry"], del_p.inputs["Geometry"])
    ng.links.new(in_hole, del_p.inputs["Selection"])
    ng.links.new(del_p.outputs["Geometry"], gout.inputs["Geometry"])
    return ng


def _inject_post_sim_cyto_clamp(gb, ng: bpy.types.NodeTree, m_ax: float, m_rad: float) -> bool:
    """Insert a zero-rebake normal-safe SetPosition clamp right AFTER Simulation Output."""
    so = next((n for n in ng.nodes if n.bl_idname == "GeometryNodeSimulationOutput"), None)
    if so is None:
        return False

    # If already patched, clean any stray label from earlier wrapper-id bug and keep intact without touching Simulation Zone
    old_sp = next((n for n in ng.nodes if n.name == "PostSim_CytoClamp_SetPos"), None)
    if old_sp is not None:
        for n in ng.nodes:
            if n.label == "PostSim_CytoClamp":
                n.label = ""
        return False

    out_links = [lnk for lnk in ng.links if lnk.from_node == so and lnk.from_socket.name == "Geometry"]
    if not out_links:
        return False
    targets = [(lnk.to_node, lnk.to_socket) for lnk in out_links]
    for lnk in out_links:
        ng.links.remove(lnk)

    before_names = {n.name for n in ng.nodes}
    pos_raw = ng.nodes.new("GeometryNodeInputPosition").outputs[0]
    px, _, pz = gb._sep_xyz(ng, pos_raw)
    dz = gb._math(ng, "SUBTRACT", pz, gb.Z_ARC_CENTER)
    th_raw = gb._math(ng, "ARCTAN2", px, dz)
    s_raw = gb._math(ng, "MULTIPLY", gb.R_CURVE, th_raw)

    s_lim = gb.L_HALF - m_ax - 2.0
    s_cl = gb._math(ng, "MINIMUM", gb._math(ng, "MAXIMUM", s_raw, -s_lim), s_lim)

    th = gb._math(ng, "DIVIDE", s_cl, gb.R_CURVE)
    sth = gb._math(ng, "SINE", th)
    cth = gb._math(ng, "COSINE", th)
    c_sp = gb._combine_xyz(
        ng,
        gb._math(ng, "MULTIPLY", gb.R_CURVE, sth),
        0.0,
        gb._math(ng, "ADD", gb._math(ng, "MULTIPLY", gb.R_CURVE, gb._math(ng, "SUBTRACT", cth, 1.0)), gb.Z_OFFSET),
    )
    T_vec = gb._combine_xyz(ng, cth, 0.0, gb._math(ng, "MULTIPLY", sth, -1.0))

    d_raw = gb._vmath(ng, "SUBTRACT", pos_raw, c_sp)
    d_ax = gb._vmath(ng, "DOT_PRODUCT", d_raw, T_vec)
    d_perp = gb._vmath(ng, "SUBTRACT", d_raw, gb._vmath(ng, "SCALE", T_vec, scale=d_ax))
    dist = gb._vmath(ng, "LENGTH", d_perp)
    d_unit = gb._vmath(ng, "NORMALIZE", d_perp)

    u_c = gb._math(ng, "MINIMUM", gb._math(ng, "MAXIMUM", gb._math(ng, "DIVIDE", s_cl, max(1.0, gb.L_HALF - m_ax)), -0.992), 0.992)
    u2 = gb._math(ng, "MULTIPLY", u_c, u_c)
    u4 = gb._math(ng, "MULTIPLY", u2, u2)
    sq4 = gb._math(ng, "SQRT", gb._math(ng, "MAXIMUM", gb._math(ng, "SUBTRACT", 1.0, u4), 1e-4))
    tap = gb._math(ng, "SUBTRACT", 1.0, gb._math(ng, "MULTIPLY", 0.08, u2))
    r_max = gb._math(ng, "MAXIMUM", gb._math(ng, "MULTIPLY", gb.R_OM_MID - m_rad, gb._math(ng, "MULTIPLY", sq4, tap)), 8.0)

    r_target = gb._math(ng, "MINIMUM", dist, r_max)
    pos_clamped = gb._vmath(ng, "ADD", c_sp, gb._vmath(ng, "SCALE", d_unit, scale=r_target))

    sp = ng.nodes.new("GeometryNodeSetPosition")
    sp.name = "PostSim_CytoClamp_SetPos"
    ng.links.new(so.outputs["Geometry"], sp.inputs["Geometry"])
    ng.links.new(pos_clamped, sp.inputs["Position"])
    for _, to_s in targets:
        ng.links.new(sp.outputs["Geometry"], to_s)

    for n in ng.nodes:
        if n.name not in before_names and not n.name.startswith("PostSim_CytoClamp_"):
            n.name = f"PostSim_CytoClamp_{n.name}"
    return True


def patch_blend(blend_path: Path, mode: str) -> None:
    gb = _ensure_gn_imports(blend_path)
    timeline_path = blend_path.parent / "data" / "v4_scene_timeline.json"
    with open(timeline_path, "r", encoding="utf-8") as fh:
        timeline = json.load(fh)

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))

    open_sites = [st for st in timeline["sites"] if not st.get("fluor_only", False)]
    open_static_sites = [st for st in open_sites if st["name"] != "Site_08"]
    p_pg_8, _ = gb.vibrio_surface_point_normal(+240.0, math.radians(266.0), depth_inward=gb.PG_DEPTH)

    pg_excl: list[tuple[Vector, float]] = [(Vector(st["p_om"]), 17.0) for st in open_static_sites]
    lpp_excl: list[tuple[Vector, float]] = [(Vector(st["p_om"]), 24.0) for st in open_sites]

    if mode == "main":
        c_l, T_l, _, _ = gb.spine_frame(-gb.L_HALF)
        p_pole_pg = c_l + gb.PG_DEPTH * T_l
        pg_excl.append((p_pole_pg, 16.5))
        lpp_excl.append((p_pole_pg, 26.0))

    pg_ob = bpy.data.objects.get("Peptidoglycan_Sacculus")
    if pg_ob is not None:
        old_pg = pg_ob.data
        pg_mats = list(old_pg.materials) if old_pg is not None else []
        new_pg = build_uniform_pg_mesh(gb, spacing_nm=5.5, exclude_spheres=pg_excl)
        for m in pg_mats:
            new_pg.materials.append(m)
        pg_ob.data = new_pg
        if old_pg is not None and old_pg.users == 0:
            bpy.data.meshes.remove(old_pg)

        cl_mod = pg_ob.modifiers.get("PG_Site08_Cleavage_GN") or pg_ob.modifiers.new("PG_Site08_Cleavage_GN", "NODES")
        cl_mod.node_group = build_gn_pg_site08_cleavage_points(gb, tuple(p_pg_8))
        cl_idx = pg_ob.modifiers.find("PG_Site08_Cleavage_GN")
        if cl_idx > 0:
            pg_ob.modifiers.move(cl_idx, 0)

    pg8_ob = bpy.data.objects.get("Peptidoglycan_Site08_UltraRes")
    if pg8_ob is not None:
        pg8_me = pg8_ob.data
        bpy.data.objects.remove(pg8_ob, do_unlink=True)
        if pg8_me is not None and pg8_me.users == 0:
            bpy.data.meshes.remove(pg8_me)
    old_pg8_ng = bpy.data.node_groups.get("GN_Porous_PG_Site08_Cleavage")
    if old_pg8_ng is not None and old_pg8_ng.users == 0:
        bpy.data.node_groups.remove(old_pg8_ng)

    lpp_ob = bpy.data.objects.get("Lpp_Lipoprotein_Tethers")
    if lpp_ob is not None:
        old_lpp = lpp_ob.data
        mats = list(old_lpp.materials) if old_lpp is not None else []
        new_lpp = build_uniform_lpp_tethers_mesh(gb, exclude_spheres=lpp_excl, cut_front_half=False)
        for m in mats:
            new_lpp.materials.append(m)
        lpp_ob.data = new_lpp
        if old_lpp is not None and old_lpp.users == 0:
            bpy.data.meshes.remove(old_lpp)

    patched_gns = []
    cyto_specs = (
        ("GN_SimDiff_Mol_Ribosome_70S", 62.0, 52.0),
        ("GN_SimDiff_Mol_TssBC", 58.0, 48.0),
        ("GN_SimDiff_Mol_Hcp_Hexamer", 58.0, 48.0),
        ("GN_SimDiff_Mol_ClpV_Hexamer", 58.0, 48.0),
        ("GN_SimDiff_Mol_Baseplate_Wedge", 58.0, 48.0),
        ("GN_SimDiff_Mol_VgrG_PAAR", 58.0, 48.0),
        ("GN_SimDiff_Mol_TssA_Cap", 58.0, 48.0),
    )
    for gn_name, m_ax, m_rad in cyto_specs:
        ng = bpy.data.node_groups.get(gn_name)
        if ng is not None and _inject_post_sim_cyto_clamp(gb, ng, m_ax=m_ax, m_rad=m_rad):
            patched_gns.append(gn_name)

    bpy.ops.wm.save_mainfile()
    print(
        f"PATCH_PG_AND_CYTO_OK -> {blend_path} (mode={mode}) | pg_verts={len(pg_ob.data.vertices)}, "
        f"pg_edges={len(pg_ob.data.edges)}, lpp_verts={len(lpp_ob.data.vertices)}, clamped_gns={len(patched_gns)}",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Patch uniform 5.5 nm PG, Lpp, and zero-rebake cyto clamp.")
    ap.add_argument("--blend", required=True, help="Target .blend file path")
    ap.add_argument("--mode", choices=("main", "short"), required=True, help="main (flagellar portal) or short (closed poles)")
    args = ap.parse_args()
    patch_blend(Path(args.blend), args.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
