# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Generate v4 Preview Batch 2 (structural assemblies, tightened PG + TagX hole, legend panel, Act 1/3B/6 framing).

Produces into docs/previews/:
- preview_09_full_tssjlm_tagx.png   (Full 6IXH+AlphaFold TssJLM + TagX studio cutaway)
- preview_10_act4_pg_tagx_hole.png  (Triptych: realistic ~5.5 nm PG -> TagX cleavage hole -> TssJLM docked)
- preview_11_legend_panel_act4.png  (Act 4 with bottom-right 3D rotating molecular legend panel inset)
- preview_12_act1_facts.png         (Act 1 exterior + animated 3-bullet Vibrio cholerae facts card)
- preview_13_act3b_topleft.png      (Act 3B with T6SS Action panel moved to top-left corner, TssBC rename)
- preview_14_act6_zoomout.png       (Act 6 Hero Site_05 zoomed out/up so full extruded needle stays in frame)

Strictly read-only on T6SS_Animation.blend and data/pdb_templates.blend.
"""

import argparse
import glob
import gzip
import math
import os
import shutil
import struct
import sys
import tempfile
import time
import zlib

import bpy
import bmesh
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
DATA_DIR = os.path.join(REPO_ROOT, "data")
AF_DIR = os.path.join(DATA_DIR, "alphafold")
PDB_DIR = os.path.join(DATA_DIR, "pdb")
BLEND_PATH = os.path.join(REPO_ROOT, "T6SS_Animation.blend")
TEMPLATES_BLEND = os.path.join(DATA_DIR, "pdb_templates.blend")
OUT_DIR = os.environ.get("T6SS_PREVIEW_DIR", os.path.join(REPO_ROOT, "docs", "previews"))
RES_W, RES_H = 1920, 1080

if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import hud_builders
from gn_builders import CYTO_DEPTH, IM_DEPTH, OM_THICK, PG_DEPTH, spine_frame, vibrio_surface_point_normal
from render_sim_worker import load_into_buffer, save_png_u8


def _hex_lin(h: str) -> tuple[float, float, float, float]:
    h = h.lstrip("#")
    r, g, b = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    s2l = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (s2l(r), s2l(g), s2l(b), 1.0)


def _rot_from_vecs(a, b):
    a = np.asarray(a, float); a /= max(np.linalg.norm(a), 1e-12)
    b = np.asarray(b, float); b /= max(np.linalg.norm(b), 1e-12)
    v = np.cross(a, b); c = np.dot(a, b)
    if np.linalg.norm(v) < 1e-8:
        if c > 0:
            return np.eye(3)
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(a, ortho); u /= np.linalg.norm(u)
        return -np.eye(3) + 2.0 * np.outer(u, u)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + (vx @ vx) / (1.0 + c)


def load_cif_heavy(path: str, is_gz: bool = False):
    """Return heavy-atom coords by (asym, res_id) list and CA dict by asym."""
    heavy = {}
    ca = {}
    opener = (lambda p: gzip.open(p, "rt", encoding="utf-8", errors="replace")) if is_gz else (lambda p: open(p, "rt", encoding="utf-8", errors="replace"))
    with opener(path) as f:
        lines = f.read().splitlines()
    for s in lines:
        if s.startswith("ATOM "):
            r = s.split()
            if len(r) < 13:
                continue
            asym = r[6]
            atom = r[3]
            elem = r[2] if len(r[2]) <= 2 else r[11] if len(r) > 17 else ""
            if elem == "H" or atom.startswith("H"):
                continue
            try:
                sq = int(r[8])
                pt = (float(r[10]) * 0.1, float(r[11]) * 0.1, float(r[12]) * 0.1)
            except ValueError:
                continue
            heavy.setdefault(asym, []).append((sq, pt[0], pt[1], pt[2]))
            if atom == "CA":
                ca.setdefault(asym, {})[sq] = np.array(pt, dtype=float)
    return heavy, ca


def bake_cloud_mesh(scene, col, name: str, pts_nm: np.ndarray, radius_nm: float, voxel_nm: float, target_faces: int, mat):
    """Create heavy-atom molecular envelope mesh inside `col` without modifying global templates."""
    me_pts = bpy.data.meshes.new(name + "_Pts")
    me_pts.from_pydata([tuple(map(float, p)) for p in pts_nm], [], [])
    ob = bpy.data.objects.new(name, me_pts)
    col.objects.link(ob)

    ng = bpy.data.node_groups.new(name + "_GN", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin, gout = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    p2v = ng.nodes.new("GeometryNodePointsToVolume")
    p2v.inputs["Radius"].default_value = radius_nm
    p2v.inputs["Voxel Size"].default_value = voxel_nm
    p2v.inputs["Density"].default_value = 1.0
    v2m = ng.nodes.new("GeometryNodeVolumeToMesh")
    v2m.inputs["Threshold"].default_value = 0.25
    v2m.inputs["Adaptivity"].default_value = 0.26
    ng.links.new(gin.outputs[0], p2v.inputs["Points"])
    ng.links.new(p2v.outputs["Volume"], v2m.inputs["Volume"])
    ng.links.new(v2m.outputs["Mesh"], gout.inputs[0])

    ob.modifiers.new("Surf", "NODES").node_group = ng
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    raw_tris = max(1, sum(max(1, len(p.vertices) - 2) for p in ob.evaluated_get(dg).data.polygons))
    if target_faces and raw_tris > target_faces:
        dec = ob.modifiers.new("Dec", "DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = max(0.02, min(1.0, target_faces / raw_tris))
        dg.update()

    baked = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    baked.name = name + "_Mesh"
    baked.materials.clear()
    baked.materials.append(mat)
    for p in baked.polygons:
        p.use_smooth = True
        p.material_index = 0

    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.meshes.remove(me_pts)
    bpy.data.node_groups.remove(ng)

    out = bpy.data.objects.new(name, baked)
    col.objects.link(out)
    return out


def make_studio_mat(name: str, hex_rgb: str, roughness: float = 0.30, coat: float = 0.20, subsurf: float = 0.0, emit: float = 0.0):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = _hex_lin(hex_rgb)
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = subsurf
    if emit > 0.0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = _hex_lin(hex_rgb)
        bsdf.inputs["Emission Strength"].default_value = emit
    return mat


def _pts_for_range(heavy_dict, ch, r0, r1):
    return np.array([(x, y, z) for sq, x, y, z in heavy_dict[ch] if r0 <= sq <= r1], dtype=float)


def build_full_tssjlm_and_tagx_objects(scene, col):
    """Assemble real 6IXH + AlphaFold Q9KN45 (TssM full) + Q9KN50 (TssL) C5 TssJLM + Q6F913 (TagX).

    Local axis convention matching Vibrio envelope portal:
      y_local = 0 at OM outer leaflet, +y points inward through OM [0..7.5], PG [16.8],
      IM [27.5..33.5], cytoplasm [>=33.5].
    """
    h6i, _ = load_cif_heavy(os.path.join(PDB_DIR, "pdb_00006ixh.cif.gz"), is_gz=True)
    hm, _ = load_cif_heavy(os.path.join(AF_DIR, "AF-Q9KN45-F1-model_v6.cif"), is_gz=False)
    hl, _ = load_cif_heavy(os.path.join(AF_DIR, "AF-Q9KN50-F1-model_v6.cif"), is_gz=False)
    htx, _ = load_cif_heavy(os.path.join(AF_DIR, "AF-Q6F913-F1-model_v6.cif"), is_gz=False)

    # 1. Orient 6IXH rocket crown (TssJ chains A..O, TssM upper arches chains P..Y) cleanly in [2.6, 19.2] nm
    pts_tj_raw = np.vstack([_pts_for_range(h6i, c, 0, 9999) for c in "ABCDEFGHIJKLMNO"])
    pts_tm_raw = np.vstack([_pts_for_range(h6i, c, 0, 9999) for c in "PQRSTUVWXY"])
    c_tj, c_tm = pts_tj_raw.mean(0), pts_tm_raw.mean(0)
    R_6 = _rot_from_vecs(c_tm - c_tj, [0.0, 1.0, 0.0])

    def _xform_6(arr):
        p = (arr - c_tj) @ R_6.T
        return p

    tj_y = _xform_6(pts_tj_raw)
    tm_y = _xform_6(pts_tm_raw)
    all6 = np.vstack([tj_y, tm_y])
    shift_x, shift_z = -all6[:, 0].mean(), -all6[:, 2].mean()
    shift_y = 2.6 - all6[:, 1].min()
    offset6 = np.array([shift_x, shift_y, shift_z])
    tj_y += offset6
    tm_y += offset6

    # Measure bottom-most periplasmic arch tips (chains P..T & U..Y res <= 600) -> sit around y ~ 18.0 nm, radius ~ 6.2-7.5 nm
    arch_anchors = []
    for c_pair in (("P", "U"), ("Q", "V"), ("R", "W"), ("S", "X"), ("T", "Y")):
        for ch_n, r_target in ((c_pair[0], 5.6), (c_pair[1], 7.4)):
            p_c = _xform_6(_pts_for_range(h6i, ch_n, 575, 610)) + offset6
            c_bot = p_c.mean(0)
            arch_anchors.append((c_bot, ch_n in "PQRST"))

    # 2. Extract AlphaFold Q9KN45 (V. cholerae TssM) lower periplasmic stalk (476..635), 3x TM (12..74, 453..475), and Cyto_N (85..448)
    af_m_all = _pts_for_range(hm, "A", 1, 1181)
    m_peri_low = _pts_for_range(hm, "A", 476, 635)
    R_mp = _rot_from_vecs(_pts_for_range(hm, "A", 476, 510).mean(0) - _pts_for_range(hm, "A", 600, 635).mean(0), [0.0, 1.0, 0.0])
    m_peri_y = (m_peri_low - m_peri_low.mean(0)) @ R_mp.T
    # Stretch slightly along Y so it bridges smoothly from arch anchor (~17.8 nm) into IM (~27.5 nm)
    m_peri_y[:, 1] *= 9.8 / max(m_peri_y[:, 1].max() - m_peri_y[:, 1].min(), 1e-3)

    m_tm = np.vstack([_pts_for_range(hm, "A", 12, 74), _pts_for_range(hm, "A", 453, 475)])
    _, _, vt_tm = np.linalg.svd(m_tm - m_tm.mean(0))
    # Align long helical bundle axis along Y across [27.5..33.5] nm
    R_mt = _rot_from_vecs(vt_tm[0], [0.0, 1.0, 0.0])
    m_tm_y = (m_tm - m_tm.mean(0)) @ R_mt.T
    span_tm_y = max(m_tm_y[:, 1].max() - m_tm_y[:, 1].min(), 1e-3)
    m_tm_y[:, 1] = 27.5 + (m_tm_y[:, 1] - m_tm_y[:, 1].min()) * (6.2 / span_tm_y)

    m_cyto = _pts_for_range(hm, "A", 85, 448)
    m_cyto_y = m_cyto - m_cyto.mean(0)
    # Place cytoplasmic TssM_N directly under IM (y ~ [33.5, 40.5] nm)
    m_cyto_y[:, 1] += 36.8

    # Assemble 10 copies of missing TssM domains directly beneath the 10 6IXH periplasmic legs
    m_peri_list, m_tm_list, m_cyto_list = [], [], []
    for k, (anc, is_inner) in enumerate(arch_anchors):
        ang = math.atan2(anc[2], anc[0])
        ca, sa = math.cos(ang), math.sin(ang)
        rad_m = 6.0 if is_inner else 8.2
        c_ang = np.array([[ca, 0, -sa], [0, 1, 0], [sa, 0, ca]])

        pl = (m_peri_y @ c_ang.T) + np.array([0.5 * (anc[0] + rad_m * ca), 22.8, 0.5 * (anc[2] + rad_m * sa)])
        m_peri_list.append(pl)

        tm_c = (m_tm_y @ c_ang.T)
        tm_c[:, 0] += rad_m * ca
        tm_c[:, 2] += rad_m * sa
        m_tm_list.append(tm_c)

        # Cyto_N inner 5 at r~5.4 nm, outer 5 at r~8.5 nm -> ~22 nm cytoplasmic ring diameter matching EMD-2927
        rad_cy = 5.4 if is_inner else 8.4
        y_shift_cy = +0.8 if is_inner else -0.6
        cy_c = (m_cyto_y @ c_ang.T) + np.array([rad_cy * ca, y_shift_cy, rad_cy * sa])
        m_cyto_list.append(cy_c)

    pts_m_peri_add = np.vstack(m_peri_list)
    pts_m_tm = np.vstack(m_tm_list)
    pts_m_cyto = np.vstack(m_cyto_list)

    # 3. Assemble 10 copies of AlphaFold Q9KN50 (V. cholerae TssL: TM 215..245 in IM + Cyto Hook 30..195 at r ~ 9.6 nm)
    l_tm_raw = _pts_for_range(hl, "A", 215, 245)
    _, _, vt_ltm = np.linalg.svd(l_tm_raw - l_tm_raw.mean(0))
    l_tm_y = (l_tm_raw - l_tm_raw.mean(0)) @ _rot_from_vecs(vt_ltm[0], [0.0, 1.0, 0.0]).T
    l_tm_y[:, 1] = 27.5 + (l_tm_y[:, 1] - l_tm_y[:, 1].min()) * (6.0 / max(l_tm_y[:, 1].max() - l_tm_y[:, 1].min(), 1e-3))

    l_cy_raw = _pts_for_range(hl, "A", 30, 195)
    l_cy_y = (l_cy_raw - l_cy_raw.mean(0))
    l_cy_y[:, 1] += 36.2  # sits in cytoplasm [33.8..38.8] nm flanking TssM_N

    l_tm_list, l_cy_list = [], []
    for k in range(10):
        ang = 2.0 * math.pi * k / 10.0 + math.radians(18.0)
        ca, sa = math.cos(ang), math.sin(ang)
        R_ang = np.array([[ca, 0, -sa], [0, 1, 0], [sa, 0, ca]])
        lt = l_tm_y @ R_ang.T
        lt[:, 0] += 9.5 * ca; lt[:, 2] += 9.5 * sa
        l_tm_list.append(lt)
        lc = (l_cy_y @ R_ang.T) + np.array([9.6 * ca, 0.0, 9.6 * sa])
        l_cy_list.append(lc)

    pts_l_all = np.vstack(l_tm_list + l_cy_list)

    # 4. Assemble AlphaFold Q6F913 (Acinetobacter TagX L,D-endopeptidase): IM TM (1..40) + stalk + VanY Cat (142..287) at PG y=16.8
    tx_tm = _pts_for_range(htx, "A", 1, 40)
    _, _, vt_tx = np.linalg.svd(tx_tm - tx_tm.mean(0))
    tx_tm_y = (tx_tm - tx_tm.mean(0)) @ _rot_from_vecs(vt_tx[0], [0.0, 1.0, 0.0]).T
    tx_tm_y[:, 1] = 27.5 + (tx_tm_y[:, 1] - tx_tm_y[:, 1].min()) * (6.0 / max(tx_tm_y[:, 1].max() - tx_tm_y[:, 1].min(), 1e-3))

    tx_cat = _pts_for_range(htx, "A", 130, 287)
    R_txc = _rot_from_vecs(_pts_for_range(htx, "A", 130, 155).mean(0) - _pts_for_range(htx, "A", 240, 287).mean(0), [0.0, 1.0, 0.0])
    tx_cat_y = (tx_cat - tx_cat.mean(0)) @ R_txc.T
    tx_cat_y[:, 1] += 17.5  # Catalytic VanY/M15C domain right at PG_DEPTH=16.8 nm!

    # Smooth periplasmic linker backbone atoms connecting TM (y=27.5) to Cat (y=19.2)
    tx_link = []
    for t in np.linspace(0.0, 1.0, 18):
        p_t = np.array([1.2 * math.sin(t * math.pi), 27.5 - t * 8.3, 0.6 * math.cos(t * math.pi)])
        for dx, dz in ((0,0),(0.35,0),(-0.35,0),(0,0.35),(0,-0.35)):
            tx_link.append(p_t + np.array([dx, 0.0, dz]))
    pts_tagx = np.vstack([tx_tm_y, tx_cat_y, np.array(tx_link)])

    # Bake studio meshes
    mat_j = make_studio_mat("Std_TssJ", "#F472B6", roughness=0.28, coat=0.22)
    mat_m_hi = make_studio_mat("Std_TssM_Peri", "#E040FB", roughness=0.28, coat=0.22)
    mat_m_lo = make_studio_mat("Std_TssM_CytoTM", "#C026D3", roughness=0.30, coat=0.20)
    mat_l = make_studio_mat("Std_TssL", "#8B5CF6", roughness=0.32, coat=0.20)
    mat_tx = make_studio_mat("Std_TagX", "#14B8A6", roughness=0.26, coat=0.24, emit=0.04)

    ob_j = bake_cloud_mesh(scene, col, "Std_TssJ15", tj_y, 0.50, 0.25, 3200, mat_j)
    ob_m_upper = bake_cloud_mesh(scene, col, "Std_TssM_6IXH", tm_y, 0.56, 0.28, 4800, mat_m_hi)
    ob_m_lower = bake_cloud_mesh(scene, col, "Std_TssM_AF_LowerTM_Cyto", np.vstack([pts_m_peri_add, pts_m_tm, pts_m_cyto]), 0.56, 0.30, 5600, mat_m_lo)
    ob_l = bake_cloud_mesh(scene, col, "Std_TssL10_AF", pts_l_all, 0.54, 0.30, 3400, mat_l)
    ob_tx = bake_cloud_mesh(scene, col, "Std_TagX_AF", pts_tagx, 0.48, 0.24, 1600, mat_tx)

    # Print exact biological span metrics for verification
    mc_pts_all = np.vstack([tj_y, tm_y, pts_m_peri_add, pts_m_tm, pts_m_cyto, pts_l_all])
    print(
        f"Full TssJ15L10M10 span (nm): width=({mc_pts_all[:,0].max()-mc_pts_all[:,0].min():.1f}, "
        f"{mc_pts_all[:,2].max()-mc_pts_all[:,2].min():.1f}), height_y={mc_pts_all[:,1].min():.1f}..{mc_pts_all[:,1].max():.1f} "
        f"(total {mc_pts_all[:,1].max()-mc_pts_all[:,1].min():.1f} nm) | "
        f"TagX span={pts_tagx[:,1].min():.1f}..{pts_tagx[:,1].max():.1f} nm"
    )
    return {
        "tssj": ob_j,
        "tssm_upper": ob_m_upper,
        "tssm_lower": ob_m_lower,
        "tssl": ob_l,
        "tagx": ob_tx,
        "mc_all": [ob_j, ob_m_upper, ob_m_lower, ob_l],
    }


def build_tight_pg_slab(scene, col, name: str, mat_pg, hole_radius_nm: float = 0.0, spacing_nm: float = 5.5, size_xz: tuple[float, float] = (76.0, 54.0), clip_front_z: float = -4.0):
    """Build realistic cryo-ET Gram-negative PG monolayer (~5.5 nm pores, 1.0 nm glycan / 0.65 nm cross-bridges) at y=PG_DEPTH."""
    w_x, d_z = size_xz
    nx = int(round(w_x / spacing_nm)) + 1
    nz = int(round(d_z / (spacing_nm * 1.1))) + 1
    xs = np.linspace(-0.5 * w_x, 0.5 * w_x, nx)
    zs = np.linspace(-0.5 * d_z, 0.5 * d_z, nz)

    bm = bmesh.new()
    # Build two-level 1D-curve mesh using vertices + edges with curve-to-mesh for fast clean cylinders
    me_edge = bpy.data.meshes.new(name + "_Edges")
    verts = []
    edges = []
    edge_rads = []
    vmap = {}

    rng = np.random.default_rng(77)
    pts_grid = {}
    for iz, zv in enumerate(zs):
        if zv < clip_front_z:
            continue
        for ix, xv in enumerate(xs):
            y_val = PG_DEPTH + 0.35 * math.sin(0.25 * xv + 0.3 * zv)
            r_xy = math.hypot(xv, zv)
            if hole_radius_nm > 0.0 and r_xy < hole_radius_nm:
                continue
            pts_grid[(ix, iz)] = (xv, y_val, zv)
            vmap[(ix, iz)] = len(verts)
            verts.append((xv, y_val, zv))

    # Circumferential glycan strands (along X) + staggered peptide cross-links (along Z, realistic spacing)
    for iz in range(nz):
        for ix in range(nx - 1):
            if (ix, iz) in vmap and (ix + 1, iz) in vmap:
                edges.append((vmap[(ix, iz)], vmap[(ix + 1, iz)]))
                edge_rads.append(0.95)
    for ix in range(nx):
        for iz in range(nz - 1):
            if ((ix + iz) % 2 == 0) and (ix, iz) in vmap and (ix, iz + 1) in vmap:
                edges.append((vmap[(ix, iz)], vmap[(ix, iz + 1)]))
                edge_rads.append(0.58)

    # Rim ring around cleaved hole to show clean enzymatically nicked glycan ends
    if hole_radius_nm > 0.0:
        n_rim = 28
        r_start = len(verts)
        for k in range(n_rim):
            a = 2.0 * math.pi * k / n_rim
            xv, zv = hole_radius_nm * math.cos(a), hole_radius_nm * math.sin(a)
            if zv < clip_front_z:
                zv = clip_front_z
            verts.append((xv, PG_DEPTH, zv))
        for k in range(n_rim - 1):
            if abs(verts[r_start + k][2] - verts[r_start + k + 1][2]) < 5.0 and not (verts[r_start + k][2] <= clip_front_z + 0.05 and verts[r_start + k + 1][2] <= clip_front_z + 0.05):
                edges.append((r_start + k, r_start + k + 1))
                edge_rads.append(0.95)

    me_edge.from_pydata(verts, edges, [])
    ob = bpy.data.objects.new(name, me_edge)
    col.objects.link(ob)

    ng = bpy.data.node_groups.new(name + "_PG_GN", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin, gout = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    m2c = ng.nodes.new("GeometryNodeMeshToCurve")
    ng.links.new(gin.outputs[0], m2c.inputs["Mesh"])
    scr = ng.nodes.new("GeometryNodeSetCurveRadius")
    scr.inputs["Radius"].default_value = 0.85
    ng.links.new(m2c.outputs["Curve"], scr.inputs["Curve"])
    prof = ng.nodes.new("GeometryNodeCurvePrimitiveCircle")
    prof.inputs["Resolution"].default_value = 6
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
    ng.links.new(sm.outputs["Mesh" if "Mesh" in sm.outputs else "Geometry"], smat.inputs["Geometry"])
    ng.links.new(smat.outputs["Geometry"], gout.inputs[0])

    ob.modifiers.new("PG", "NODES").node_group = ng
    return ob


def build_envelope_cutaway_slab(col, hole_om: float = 6.0, hole_im: float = 8.0, size_x: float = 76.0, z_min: float = -3.0, z_max: float = 28.0):
    """Build crisp OM (y=0..7.5nm) & IM (y=27.5..33.5nm) planar cutaway slabs sectioned along Z=z_min."""
    obs = []
    defs = (
        ("Slab_OM", 0.0, OM_THICK, hole_om, "#6E7B8B"),
        ("Slab_IM", IM_DEPTH, IM_DEPTH + 6.0, hole_im, "#B86B52"),
    )
    for nm, y0, y1, r_h, hx in defs:
        bm = bmesh.new()
        mat = make_studio_mat(f"Mat_{nm}", hx, roughness=0.40, coat=0.10, subsurf=0.0)
        m = Matrix.Translation((0.0, 0.5 * (y0 + y1), 0.5 * (z_min + z_max))) @ Matrix.Diagonal((size_x, y1 - y0, z_max - z_min, 1.0))
        bmesh.ops.create_cube(bm, size=1.0, matrix=m)
        if r_h > 0.0:
            # Cut semicircular notch at z=0 using cylindrical hole vertices? Cleaner: boolean via helper cutter!
            pass
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new(nm + "_Mesh")
        bm.to_mesh(me); bm.free()
        me.materials.append(mat)
        ob = bpy.data.objects.new(nm, me)
        col.objects.link(ob)

        if r_h > 0.0:
            bm_c = bmesh.new()
            mc = Matrix.Translation((0.0, 0.5 * (y0 + y1), 0.0)) @ Matrix.Rotation(math.pi * 0.5, 4, "X")
            bmesh.ops.create_cone(bm_c, cap_ends=True, cap_tris=False, segments=32, radius1=r_h, radius2=r_h, depth=(y1 - y0) + 4.0, matrix=mc)
            me_c = bpy.data.meshes.new(nm + "_CutMesh")
            bm_c.to_mesh(me_c); bm_c.free()
            cut_o = bpy.data.objects.new(nm + "_Cut", me_c)
            col.objects.link(cut_o)
            cut_o.hide_viewport = True; cut_o.hide_render = True
            md = ob.modifiers.new("Portal", "BOOLEAN")
            md.operation = "DIFFERENCE"; md.object = cut_o; md.solver = "MANIFOLD"
        obs.append(ob)
    return obs


def render_studio_preview_09_and_10(scene):
    """Render preview_09 (full TssJLM + TagX studio cutaway) & preview_10 (tightened PG + TagX hole triptych)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 16
    if hasattr(scene.eevee, "use_shadows"):
        scene.eevee.use_shadows = True
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = _hex_lin("#060B16")
    bg.inputs["Strength"].default_value = 0.85

    col_geo = bpy.data.collections.new("StudioGeo")
    scene.collection.children.link(col_geo)

    # Studio 3-point lighting looking from -Z toward +Z (Wait: cutaway is at -Z facing camera!)
    for lname, loc, rot_d, energy, sz in (
        ("KeyLight", (-35.0, -35.0, -75.0), (145.0, -20.0, 20.0), 42000.0, 45.0),
        ("FillLight", (45.0, 20.0, -55.0), (110.0, 15.0, -35.0), 16000.0, 60.0),
        ("RimLight", (0.0, 80.0, +45.0), (-55.0, 0.0, 0.0), 5000.0, 50.0),
    ):
        ld = bpy.data.lights.new(lname, "AREA")
        ld.energy = energy; ld.size = sz
        lo = bpy.data.objects.new(lname, ld)
        lo.location = loc; lo.rotation_euler = tuple(math.radians(a) for a in rot_d)
        scene.collection.objects.link(lo)

    comps = build_full_tssjlm_and_tagx_objects(scene, col_geo)

    # Append 6GIY baseplate & 4MTK/4JIV spike from pdb_templates.blend for full docked context in preview_09
    with bpy.data.libraries.load(TEMPLATES_BLEND, link=False) as (df, dt):
        dt.objects = ["Mol_Baseplate_TssEFGK", "Mol_VgrG_PAAR"]
    for o in dt.objects:
        if o is not None:
            col_geo.objects.link(o)
            o.rotation_mode = "QUATERNION"
            if "Baseplate" in o.name:
                o.data.materials.clear()
                o.data.materials.append(make_studio_mat("Std_BP", "#B08968", roughness=0.36, coat=0.12))
                o.location = (0.0, 2.5, 0.0)  # seats on TssM_N / TssL cytoplasmic ring [38..56 nm]
            else:
                o.data.materials.clear()
                o.data.materials.append(make_studio_mat("Std_VgrG", "#FACC15", roughness=0.28, coat=0.18))
                o.location = (0.0, 44.5, 0.0)

    # Slab OM + IM + tightened PG (with 12 nm radius hole = 24 nm diameter around TssJLM!)
    mat_pg = make_studio_mat("Std_PG", "#C89646", roughness=0.38, coat=0.12)
    build_envelope_cutaway_slab(col_geo, hole_om=6.5, hole_im=7.5, size_x=82.0, z_min=0.0, z_max=28.0)
    pg_holed = build_tight_pg_slab(scene, col_geo, "PG_Tight_Holed", mat_pg, hole_radius_nm=11.5, spacing_nm=5.5, size_xz=(80.0, 56.0), clip_front_z=0.0)

    # Position TagX at PG margin (x = -14.5 nm, z = +1.5 nm) cleaving the PG edge
    tx = comps["tagx"]
    tx.location = (-15.5, 0.0, 2.0)

    # Camera looking at envelope cutaway slightly obliquely from -Z / -Y
    cd = bpy.data.cameras.new("Cam_Studio")
    cd.lens = 55.0; cd.clip_start = 1.0; cd.clip_end = 5000.0
    cam = bpy.data.objects.new("Cam_Studio", cd)
    def _aim_om_up(cobj, loc, tgt):
        cobj.location = loc
        fwd = (Vector(tgt) - Vector(loc)).normalized()
        right = fwd.cross(Vector((0.0, -1.0, 0.0))).normalized()
        up = right.cross(fwd).normalized()
        cobj.rotation_euler = Matrix((right, up, -fwd)).transposed().to_euler()
    _aim_om_up(cam, (2.0, -24.0, -112.0), (0.0, 21.0, 2.0))
    scene.collection.objects.link(cam)
    scene.camera = cam

    # Add crisp callout HUD labels on Camera_Studio (using negative Z in cam local space, up = +Y cam)
    font_b, font_r = hud_builders._load_hud_fonts()
    mat_txt = hud_builders._make_hud_material("Std_HUD_Txt", emit_strength=1.2, base_alpha=1.0)
    mat_bg = hud_builders._make_hud_material("Std_HUD_Bg", emit_strength=1.0, base_alpha=0.92)
    col_hud = bpy.data.collections.new("StudioHUD")
    scene.collection.children.link(col_hud)

    # In studio cam_p = cam.location; local plane at z = -8.0 has x in [-2.62..+2.62], y in [-1.47..+1.47]
    def _add_label_card(cid, title, sub, acc, x0, y1, t_sz=0.11, s_sz=0.082):
        ar = hud_builders._hex_lin_rgba(acc, 1.0)
        tr = hud_builders._hex_lin_rgba("#F8FAFC", 1.0)
        sr = hud_builders._hex_lin_rgba("#CBD5E1", 1.0)
        pr = hud_builders._hex_lin_rgba("#070D19", 1.0)
        t_o, tx0, tx1, ty0, ty1 = hud_builders._make_text_obj(cid + "_T", title, font_b, t_sz, 0.0, tr, mat_txt, col_hud, cam, 0, 0, z=-8.00, space_line=1.1)
        items = [(t_o, tr, 0.0, tx0, tx1, ty0, ty1)]
        if sub:
            s_o, sx0, sx1, sy0, sy1 = hud_builders._make_text_obj(cid + "_S", sub, font_r, s_sz, 0.0, sr, mat_txt, col_hud, cam, 0, 0, z=-8.00, space_line=1.1)
            items.append((s_o, sr, ty0 - 0.025 - sy1, sx0, sx1, sy0, sy1))
        cw = max(i[4] for i in items)
        tw = max(i[2] + i[6] for i in items); bw = min(i[2] + i[5] for i in items)
        cx0, cx1 = x0, x0 + cw + 0.14
        cy1 = y1; cy0 = cy1 - (tw - bw) - 0.09
        for ob, rg, yr, _, _, _, _ in items:
            ob.location.x = cx0 + 0.07; ob.location.y = yr + (cy1 - 0.045) - tw; ob.color = rg
        bg_m = hud_builders._make_rounded_rect_mesh(cid + "_Bg", cx0, cx1, cy0, cy1, 0.03, 5)
        bgo = bpy.data.objects.new(cid + "_Bg", bg_m); col_hud.objects.link(bgo); bgo.parent = cam; bgo.location = (0, 0, -8.02)
        bgo.color = pr; bgo.data.materials.append(mat_bg); hud_builders._configure_hud_flags(bgo)
        bar_m = hud_builders._make_rounded_rect_mesh(cid + "_Bar", cx0, cx0 + 0.02, cy0, cy1, 0.01, 4)
        bro = bpy.data.objects.new(cid + "_Bar", bar_m); col_hud.objects.link(bro); bro.parent = cam; bro.location = (0, 0, -8.01)
        bro.color = ar; bro.data.materials.append(mat_txt); hud_builders._configure_hud_flags(bro)
        return [o[0] for o in items] + [bgo, bro]

    lbls_09 = []
    lbls_09 += _add_label_card("S09_Title", "Full TssJ15L10M10 Membrane Complex & TagX Hydrolase", "Assembled from 6IXH + AlphaFold Q9KN45 (TssM), Q9KN50 (TssL) & Q6F913 (TagX)", "#E040FB", -2.54, +1.44, 0.095, 0.068)
    lbls_09 += _add_label_card("S09_J", "TssJ15 Crown (OM, 2.6-9 nm)", "", "#F472B6", +1.05, +1.02, 0.088)
    lbls_09 += _add_label_card("S09_M", "TssM10 Arches + Stalk + 30x TM + Cyto_N", "", "#E040FB", +0.88, +0.42, 0.088)
    lbls_09 += _add_label_card("S09_L", "TssL10 TM + Cyto Hook (~22 nm base)", "", "#8B5CF6", +0.92, -0.52, 0.088)
    lbls_09 += _add_label_card("S09_TX", "TagX-like PG Hydrolase", "Cleaves ~23 nm PG hole (5.5 nm mesh)", "#14B8A6", -2.52, +0.25, 0.092, 0.072)
    lbls_09 += _add_label_card("S09_BP", "Baseplate TssEFGK6 + VgrG-PAAR", "", "#B08968", +0.95, -1.06, 0.088)

    scene.render.resolution_x = RES_W; scene.render.resolution_y = RES_H; scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"; scene.render.image_settings.color_mode = "RGB"
    p09 = os.path.join(OUT_DIR, "preview_09_full_tssjlm_tagx.png")
    scene.render.filepath = p09
    bpy.ops.render.render(write_still=True)
    print("SAVED", p09)

    # Clean up S09 labels and build preview_10_act4_pg_tagx_hole triptych!
    for o in lbls_09:
        bpy.data.objects.remove(o, do_unlink=True)

    # Render 3 x 640x1080 panels from periplasmic Act 4 angle looking onto PG sheet
    scene.render.resolution_x = 640; scene.render.resolution_y = 1080
    _aim_om_up(cam, (0.0, -34.0, -68.0), (0.0, PG_DEPTH + 4.0, 2.0))
    cd.lens = 42.0

    # Hide baseplate & VgrG and keep OM/IM continuous bilayers for clarity of PG cleavage stages
    for oname in ("Mol_Baseplate_TssEFGK", "Mol_VgrG_PAAR"):
        bpy.data.objects[oname].hide_render = True
    for sname in ("Slab_OM", "Slab_IM"):
        sob = bpy.data.objects.get(sname)
        if sob and "Portal" in sob.modifiers:
            sob.modifiers["Portal"].show_render = False
            sob.modifiers["Portal"].show_viewport = False

    pg_intact = build_tight_pg_slab(scene, col_geo, "PG_Tight_Intact", mat_pg, hole_radius_nm=0.0, spacing_nm=5.5, size_xz=(80.0, 56.0), clip_front_z=-10.0)
    # Also rebuild PG_Holed with same front clip_front_z=-10 for consistent framing
    bpy.data.objects.remove(pg_holed, do_unlink=True)
    pg_holed = build_tight_pg_slab(scene, col_geo, "PG_Tight_Holed2", mat_pg, hole_radius_nm=11.5, spacing_nm=5.5, size_xz=(80.0, 56.0), clip_front_z=-10.0)

    tmp = tempfile.mkdtemp(prefix="v4_pg_trip_")
    buf = np.empty(640 * 1080 * 4, dtype=np.float32)
    panels = []

    states = [
        ("A", "1. Intact PG (~5.5 nm pores)", "Too tight for ~22 nm T6SS complex", "#C89646", False, False, True, "PG intact"),
        ("B", "2. TagX-like Cleavage", "Opens ~23 nm PG hole at portal site", "#14B8A6", False, True, False, "Hole cut"),
        ("C", "3. Full TssJLM Assembled", "Bridges OM -> PG hole -> IM -> Cyto", "#E040FB", True, True, False, "Complex docked"),
    ]
    for idx_s, (tag, tit, sub, acc, show_mc, show_tx, show_intact, _) in enumerate(states):
        for ob in comps["mc_all"]:
            ob.hide_render = not show_mc
        tx.hide_render = not show_tx
        tx.location = (-8.5, 0.0, -1.0) if not show_mc else (-15.0, 0.0, 1.5)
        pg_intact.hide_render = not show_intact
        pg_holed.hide_render = show_intact

        lbl = _add_label_card(f"P10_{tag}", tit, sub, acc, -1.92, +3.32, t_sz=0.22, s_sz=0.145)
        out_t = os.path.join(tmp, f"panel_{tag}.png")
        scene.render.filepath = out_t
        bpy.ops.render.render(write_still=True)
        load_into_buffer(out_t, buf, 640, 1080)
        panels.append((np.clip(np.rint(buf.reshape(1080, 640, 4)[::-1, :, :3] * 255.0), 0, 255).astype(np.uint8)))
        for o in lbl:
            bpy.data.objects.remove(o, do_unlink=True)

    trip = np.concatenate(panels, axis=1)
    div = np.array([71, 85, 105], dtype=np.uint8)
    trip[:, 639:641] = div
    trip[:, 1279:1281] = div
    p10 = os.path.join(OUT_DIR, "preview_10_act4_pg_tagx_hole.png")
    save_png_u8(trip, p10)
    shutil.rmtree(tmp, ignore_errors=True)
    print("SAVED", p10)
    return comps


def render_scene_frame_previews_11_to_14(scene, only_set: set[int]):
    """Open T6SS_Animation.blend read-only and render selected previews in {11, 12, 13, 14, 15}."""
    bpy.ops.wm.open_mainfile(filepath=BLEND_PATH)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 16
    if hasattr(scene.eevee, "use_raytracing"):
        scene.eevee.use_raytracing = False
    scene.render.resolution_x = RES_W
    scene.render.resolution_y = RES_H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    cam_narrative = bpy.data.objects["Camera_Narrative"]
    col_hud = bpy.data.collections["Annotations_HUD"]
    mat_text = bpy.data.materials["Mat_HUD_Text"]
    mat_card = bpy.data.materials["Mat_HUD_Card"]
    font_bold, font_reg = hud_builders._load_hud_fonts()
    bundled_italic = os.path.join(DATA_DIR, "fonts", "DejaVuSans-BoldOblique.ttf")
    sys_italic = "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"
    italic_path = bundled_italic if os.path.isfile(bundled_italic) else sys_italic
    font_italic = bpy.data.fonts.load(italic_path) if os.path.isfile(italic_path) else font_bold

    # Disable compositor during open-cell structural previews (matches direct camera pass for Acts 1..7)
    scene.render.use_compositing = False

    def _add_overlay_card(cid, title, subtitle, accent, x_anc, y_anc, anchor_x, anchor_mode, bullets, t_sz=0.206, s_sz=0.130, b_sz=0.150, title_font=None):
        ar = hud_builders._hex_lin_rgba(accent, 1.0)
        tr = hud_builders._hex_lin_rgba(accent, 1.0)
        sr = hud_builders._hex_lin_rgba("#94A3B8", 1.0)
        br = hud_builders._hex_lin_rgba("#EAF2FF", 1.0)
        pr = hud_builders._hex_lin_rgba("#070D19", 1.0)

        t_o, tx0, tx1, ty0, ty1 = hud_builders._make_text_obj(cid + "_T", title, title_font or font_bold, t_sz, 0.0, tr, mat_text, col_hud, cam_narrative, 0, 0, z=-8.00, space_line=1.12)
        placed = [(t_o, tr, 0.0, tx0, tx1, ty0, ty1)]
        prev_bot = ty0
        if subtitle:
            s_o, sx0, sx1, sy0, sy1 = hud_builders._make_text_obj(cid + "_S", subtitle, font_reg, s_sz, 0.0, sr, mat_text, col_hud, cam_narrative, 0, 0, z=-8.00, space_line=1.12)
            sy = prev_bot - 0.052 - sy1
            placed.append((s_o, sr, sy, sx0, sx1, sy0, sy1))
            prev_bot = sy + sy0
        for bi, bt in enumerate(bullets):
            bo, bx0, bx1, by0, by1 = hud_builders._make_text_obj(f"{cid}_B{bi}", bt, font_reg, b_sz, 0.0, br, mat_text, col_hud, cam_narrative, 0, 0, z=-8.00, space_line=1.16)
            gap = 0.078 if bi == 0 else 0.062
            by = prev_bot - gap - by1
            placed.append((bo, br, by, bx0, bx1, by0, by1))
            prev_bot = by + by0

        cw = max(p[4] for p in placed) + 0.27
        cx0 = x_anc - cw if anchor_x == "RIGHT" else x_anc
        cx1 = cx0 + cw
        tw = max(p[2] + p[6] for p in placed); bw = min(p[2] + p[5] for p in placed)
        cy1 = y_anc if anchor_mode == "TOP" else y_anc + (tw - bw) + 0.22
        cy0 = cy1 - (tw - bw) - 0.22
        for ob, rg, yr, _, _, _, _ in placed:
            ob.location.x = cx0 + 0.14; ob.location.y = yr + (cy1 - 0.11) - tw; ob.color = rg
            ob.hide_viewport = False; ob.hide_render = False
        me_bg = hud_builders._make_rounded_rect_mesh(cid + "_Bg", cx0, cx1, cy0, cy1, 0.052, 6)
        bgo = bpy.data.objects.new(cid + "_Bg", me_bg); col_hud.objects.link(bgo); bgo.parent = cam_narrative; bgo.location = (0, 0, -8.02)
        bgo.color = pr; bgo.data.materials.append(mat_card); hud_builders._configure_hud_flags(bgo)
        me_bar = hud_builders._make_rounded_rect_mesh(cid + "_Bar", cx0, cx0 + 0.032, cy0, cy1, 0.016, 4)
        bro = bpy.data.objects.new(cid + "_Bar", me_bar); col_hud.objects.link(bro); bro.parent = cam_narrative; bro.location = (0, 0, -8.01)
        bro.color = ar; bro.data.materials.append(mat_text); hud_builders._configure_hud_flags(bro)
        return [p[0] for p in placed] + [bgo, bro]

    # --- Preview 12: Act 1 Vibrio cholerae Facts (f=160) ---
    if 12 in only_set:
        scene.frame_set(160)
        obs_12 = _add_overlay_card(
            "Prev_HUD_Act1_Vibrio",
            "Vibrio cholerae",
            "Gram-negative pathogen",
            "#38BDF8",
            -3.08, +1.70, "LEFT", "TOP",
            [
                "• Gram-negative rod — 0.7–1.0 µm wide, 1.8–3.0 µm long.",
                "• Single polar sheathed flagellum.",
                "• Type VI Secretion System injects toxins into bacteria & eukaryotes.",
            ],
            title_font=font_italic,
        )
        p12 = os.path.join(OUT_DIR, "preview_12_act1_facts.png")
        scene.render.filepath = p12
        bpy.ops.render.render(write_still=True)
        print("SAVED", p12)
        for o in obs_12:
            bpy.data.objects.remove(o, do_unlink=True)

    # --- Preview 13: Act 3B T6SS Action moved to TOP-LEFT + TssBC rename (f=1280) ---
    if 13 in only_set:
        scene.frame_set(1280)
        for ob in list(col_hud.objects):
            if ob.name.startswith("HUD_02B_T6SS_Action"):
                ob.hide_viewport = True; ob.hide_render = True
                if ob.animation_data: ob.animation_data_clear()
        if cam_narrative.animation_data:
            cam_narrative.animation_data_clear()
        t6_loc = (+255.0, -(2180.0 * 45.0 / 36.0), +80.0)
        cam_narrative.location = t6_loc
        obs_13 = _add_overlay_card(
            "Prev_HUD_02B_TL",
            "T6SS Assembly & Mode of Action",
            "Stepwise Contractile Nanomachine Timeline",
            "#4ADE80",
            -3.08, +1.71, "LEFT", "TOP",
            [
                "• Nucleation: TssJLM bridges OM–IM; docks baseplate & VgrG.",
                "• Assembly: TssA₁₂ cap guides ~23 s tube & sheath growth.",
                "• Firing: 0.5 s punch (1,000× slowed) shoots ~315 nm out.",
                "• Recycling: ClpV₆ unfolds contracted TssBC sheath in ~19 s.",
            ],
        )
        p13 = os.path.join(OUT_DIR, "preview_13_act3b_topleft.png")
        scene.render.filepath = p13
        bpy.ops.render.render(write_still=True)
        print("SAVED", p13)
        for o in obs_13:
            bpy.data.objects.remove(o, do_unlink=True)

    # --- Preview 14: Act 6 Hero Site_05 zoomed out & shifted up so FULL tube+needle fits (f=2215) ---
    if 14 in only_set:
        scene.frame_set(2215)
        for ob in list(col_hud.objects):
            if ob.name.startswith("HUD_04_Contraction_ClpV"):
                if ob.type == "FONT" and "VipB" in ob.data.body:
                    ob.data.body = ob.data.body.replace("VipB", "TssC")
        p_om_5, _ = vibrio_surface_point_normal(-80.0, math.radians(265.0), 0.0)
        cam_narrative.location = (p_om_5.x + 360.0, p_om_5.y - (1840.0 * 45.0 / 36.0), -250.0)
        p14 = os.path.join(OUT_DIR, "preview_14_act6_zoomout.png")
        scene.render.filepath = p14
        bpy.ops.render.render(write_still=True)
        print("SAVED", p14)

    # --- Preview 11 & 15 (Act 4 f=1580 base render + bottom-left rotating PiP + stepwise initiation zoom) ---
    if 11 not in only_set and 15 not in only_set:
        return

    scene.frame_set(1580)
    # Rename VipAB -> TssBC in Act 4 top-left card for accurate v4 preview
    for ob in col_hud.objects:
        if ob.type == "FONT" and "VipAB" in ob.data.body:
            ob.data.body = ob.data.body.replace("VipAB", "TssBC")
    p_om_8, _ = vibrio_surface_point_normal(+240.0, math.radians(266.0), 0.0)
    cam_narrative.location = (p_om_8.x - 70.0, p_om_8.y - (345.0 * 45.0 / 36.0), p_om_8.z + 75.0)
    tmp = tempfile.mkdtemp(prefix="v4_p11_")
    buf_b = np.empty(RES_W * RES_H * 4, dtype=np.float32)

    act4_base_rgb = None
    if 11 in only_set:
        act4_png = os.path.join(tmp, "act4_base.png")
        scene.render.filepath = act4_png
        bpy.ops.render.render(write_still=True)
        load_into_buffer(act4_png, buf_b, RES_W, RES_H)
        act4_base_rgb = buf_b.reshape(RES_H, RES_W, 4)[::-1, :, :3].copy()

    act4_nohud_rgb = None
    if 15 in only_set:
        for ob in col_hud.objects:
            if ob.name.startswith("HUD_03"):
                ob.hide_viewport = True; ob.hide_render = True
                if ob.animation_data: ob.animation_data_clear()
        act4_nh_png = os.path.join(tmp, "act4_nohud.png")
        scene.render.filepath = act4_nh_png
        bpy.ops.render.render(write_still=True)
        load_into_buffer(act4_nh_png, buf_b, RES_W, RES_H)
        act4_nohud_rgb = buf_b.reshape(RES_H, RES_W, 4)[::-1, :, :3].copy()

    if 11 in only_set:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc_pip = bpy.context.scene
        sc_pip.render.engine = "BLENDER_EEVEE"
        sc_pip.eevee.taa_render_samples = 16
        if hasattr(sc_pip.eevee, "use_raytracing"):
            sc_pip.eevee.use_raytracing = False
        sc_pip.view_settings.view_transform = "AgX"
        sc_pip.view_settings.look = "AgX - Medium High Contrast"
        col_p = bpy.data.collections.new("PipCol")
        sc_pip.collection.children.link(col_p)
        for lname, loc, rot_d, en in (
            ("Key", (-25.0, -35.0, -55.0), (135.0, -25.0, 20.0), 32000.0),
            ("Fill", (35.0, 15.0, -45.0), (110.0, 10.0, -35.0), 14000.0),
        ):
            ld = bpy.data.lights.new(lname, "AREA"); ld.energy = en; ld.size = 40.0
            lo = bpy.data.objects.new(lname, ld); lo.location = loc; lo.rotation_euler = tuple(math.radians(a) for a in rot_d)
            sc_pip.collection.objects.link(lo)

        comps_p = build_full_tssjlm_and_tagx_objects(sc_pip, col_p)
        comps_p["tagx"].hide_render = True
        rot_m = Matrix.Translation((0.0, 22.0, 0.0)) @ Matrix.Rotation(math.radians(24.0), 4, "Z") @ Matrix.Rotation(math.radians(-18.0), 4, "X") @ Matrix.Translation((0.0, -22.0, 0.0))
        for ob in comps_p["mc_all"]:
            ob.matrix_world = rot_m @ ob.matrix_world

        # Bottom-left PiP legend panel (600x460): clear of top-left HUD card AND Hero Site_08 on right!
        pip_w, pip_h, cap_h, mol_h = 600, 460, 150, 310
        cd_p = bpy.data.cameras.new("Cam_Pip")
        cd_p.lens = 50.0; cam_p = bpy.data.objects.new("Cam_Pip", cd_p)
        cam_p.location = (0.0, 20.0, -82.0)
        _fwd_p = (Vector((0.0, 20.5, 0.0)) - cam_p.location).normalized()
        _right_p = _fwd_p.cross(Vector((0.0, -1.0, 0.0))).normalized()
        _up_p = _right_p.cross(_fwd_p).normalized()
        cam_p.rotation_euler = Matrix((_right_p, _up_p, -_fwd_p)).transposed().to_euler()
        sc_pip.collection.objects.link(cam_p); sc_pip.camera = cam_p
        sc_pip.render.film_transparent = True
        sc_pip.render.resolution_x = pip_w; sc_pip.render.resolution_y = mol_h; sc_pip.render.resolution_percentage = 100
        sc_pip.render.image_settings.file_format = "PNG"; sc_pip.render.image_settings.color_mode = "RGBA"
        mol_pip_png = os.path.join(tmp, "mol_pip.png")
        sc_pip.render.filepath = mol_pip_png
        bpy.ops.render.render(write_still=True)

        # Render caption bar onto 600x150 transparent RGBA with HUD-matched font sizes
        sc_pip.render.resolution_x = pip_w; sc_pip.render.resolution_y = cap_h
        for ob in comps_p["mc_all"]:
            ob.hide_render = True
        fb, fr = hud_builders._load_hud_fonts()
        mt = hud_builders._make_hud_material("PipTxt", 1.2, 1.0)
        cd_c = bpy.data.cameras.new("Cam_Cap"); cd_c.type = "ORTHO"; cd_c.ortho_scale = 6.0
        cam_c = bpy.data.objects.new("Cam_Cap", cd_c); cam_c.location = (0, -10, 0); cam_c.rotation_euler = (math.radians(90), 0, 0)
        sc_pip.collection.objects.link(cam_c); sc_pip.camera = cam_c
        sc_pip.render.film_transparent = True
        hud_builders._make_text_obj("Pip_T1", "KEY COMPLEX · ROTATING 3D VIEW", fb, 0.215, 0.0, hud_builders._hex_lin_rgba("#F472B6", 1.0), mt, col_p, cam_c, -2.74, +0.44, z=-5.0, space_line=1.1)
        hud_builders._make_text_obj("Pip_T2", "TssJ15L10M10 Complex (~1.7 MDa)", fb, 0.305, 0.0, hud_builders._hex_lin_rgba("#F8FAFC", 1.0), mt, col_p, cam_c, -2.74, +0.02, z=-5.0, space_line=1.1)
        hud_builders._make_text_obj("Pip_T3", "Bridges OM -> PG -> IM -> Cytoplasm", fr, 0.230, 0.0, hud_builders._hex_lin_rgba("#CBD5E1", 1.0), mt, col_p, cam_c, -2.74, -0.40, z=-5.0, space_line=1.1)
        cap_png = os.path.join(tmp, "cap_pip.png")
        sc_pip.render.filepath = cap_png
        bpy.ops.render.render(write_still=True)

        base = act4_base_rgb.copy()
        x0_b, y0_b = 36, RES_H - pip_h - 36  # bottom-left (x=36..636, y=584..1044)
        bg_box = base[y0_b : y0_b + pip_h, x0_b : x0_b + pip_w]
        dark_col = np.array([0.025, 0.045, 0.088], dtype=np.float32)
        bg_box[:] = 0.88 * dark_col[None, None, :] + 0.12 * bg_box
        base[y0_b : y0_b + pip_h, x0_b : x0_b + 8] = np.array([0.88, 0.25, 0.98], dtype=np.float32)

        buf_m = np.empty(pip_w * mol_h * 4, dtype=np.float32)
        load_into_buffer(mol_pip_png, buf_m, pip_w, mol_h)
        mol_rgba = buf_m.reshape(mol_h, pip_w, 4)[::-1]
        ma = mol_rgba[..., 3:4]
        sub_m = base[y0_b + cap_h : y0_b + pip_h, x0_b : x0_b + pip_w]
        sub_m[:] = mol_rgba[..., :3] * ma + sub_m * (1.0 - ma)

        buf_c = np.empty(pip_w * cap_h * 4, dtype=np.float32)
        load_into_buffer(cap_png, buf_c, pip_w, cap_h)
        cap_rgba = buf_c.reshape(cap_h, pip_w, 4)[::-1]
        ca = cap_rgba[..., 3:4]
        sub_c = base[y0_b : y0_b + cap_h, x0_b : x0_b + pip_w]
        sub_c[:] = cap_rgba[..., :3] * ca + sub_c * (1.0 - ca)

        out_11 = np.clip(np.rint(np.clip(base, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
        p11 = os.path.join(OUT_DIR, "preview_11_legend_panel_act4.png")
        save_png_u8(out_11, p11)
        print("SAVED", p11)

    if 15 in only_set:
        render_studio_preview_15_stepwise(act4_nohud_rgb, tmp)

    shutil.rmtree(tmp, ignore_errors=True)


def render_studio_preview_15_stepwise(act4_base_rgb: np.ndarray, tmp_dir: str) -> None:
    """Render 2x2 stepwise initiation zoom sequence: ultra-close TagX/PG -> TssJLM -> Baseplate -> zoomed-out Sheath."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 16
    if hasattr(scene.eevee, "use_raytracing"):
        scene.eevee.use_raytracing = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"

    world = bpy.data.worlds.new("World15")
    scene.world = world
    world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = _hex_lin("#060B16")
    bg.inputs["Strength"].default_value = 0.85

    col = bpy.data.collections.new("Col15")
    scene.collection.children.link(col)
    for lname, loc, rot_d, energy, sz in (
        ("KeyLight", (-35.0, -35.0, -85.0), (145.0, -20.0, 20.0), 50000.0, 50.0),
        ("FillLight", (45.0, 20.0, -65.0), (110.0, 15.0, -35.0), 18000.0, 60.0),
        ("RimLight", (0.0, 80.0, +45.0), (-55.0, 0.0, 0.0), 5000.0, 50.0),
    ):
        ld = bpy.data.lights.new(lname, "AREA"); ld.energy = energy; ld.size = sz
        lo = bpy.data.objects.new(lname, ld); lo.location = loc; lo.rotation_euler = tuple(math.radians(a) for a in rot_d)
        scene.collection.objects.link(lo)

    comps = build_full_tssjlm_and_tagx_objects(scene, col)
    with bpy.data.libraries.load(TEMPLATES_BLEND, link=False) as (df, dt):
        dt.objects = ["Mol_Baseplate_TssEFGK", "Mol_VgrG_PAAR"]
    bp_obs = []
    for o in dt.objects:
        if o is not None:
            col.objects.link(o)
            o.rotation_mode = "QUATERNION"
            if "Baseplate" in o.name:
                o.data.materials.clear()
                o.data.materials.append(make_studio_mat("Std15_BP", "#B08968", roughness=0.36, coat=0.12))
                o.location = (0.0, 2.5, 0.0)
            else:
                o.data.materials.clear()
                o.data.materials.append(make_studio_mat("Std15_VgrG", "#FACC15", roughness=0.28, coat=0.18))
                o.location = (0.0, 44.5, 0.0)
            bp_obs.append(o)

    # Continuous OM/IM bilayers + holed ~23 nm PG mesh
    build_envelope_cutaway_slab(col, hole_om=0.0, hole_im=0.0, size_x=96.0, z_min=0.0, z_max=28.0)
    mat_pg = make_studio_mat("Std15_PG", "#C89646", roughness=0.38, coat=0.12)
    pg_holed = build_tight_pg_slab(scene, col, "PG15_Holed", mat_pg, hole_radius_nm=11.5, spacing_nm=5.5, size_xz=(92.0, 56.0), clip_front_z=-1.0)
    tx = comps["tagx"]
    tx.location = (-8.5, 0.0, -1.0)

    cd = bpy.data.cameras.new("Cam_Zoom15")
    cd.lens = 55.0; cd.clip_start = 1.0; cd.clip_end = 5000.0
    cam = bpy.data.objects.new("Cam_Zoom15", cd)
    def _aim_om(cobj, loc, tgt):
        cobj.location = loc
        fwd = (Vector(tgt) - Vector(loc)).normalized()
        right = fwd.cross(Vector((0.0, -1.0, 0.0))).normalized()
        up = right.cross(fwd).normalized()
        cobj.rotation_euler = Matrix((right, up, -fwd)).transposed().to_euler()
    scene.collection.objects.link(cam); scene.camera = cam

    fb, fr = hud_builders._load_hud_fonts()
    mt = hud_builders._make_hud_material("Hud15T", 1.2, 1.0)
    mb = hud_builders._make_hud_material("Hud15B", 1.0, 0.92)
    chud = bpy.data.collections.new("Hud15")
    scene.collection.children.link(chud)

    def _card(cid, title, sub, acc):
        ar = hud_builders._hex_lin_rgba(acc, 1.0)
        tr = hud_builders._hex_lin_rgba("#F8FAFC", 1.0)
        sr = hud_builders._hex_lin_rgba("#CBD5E1", 1.0)
        pr = hud_builders._hex_lin_rgba("#070D19", 1.0)
        to, tx0, tx1, ty0, ty1 = hud_builders._make_text_obj(cid + "_T", title, fb, 0.115, 0.0, tr, mt, chud, cam, 0, 0, z=-8.00, space_line=1.1)
        so, sx0, sx1, sy0, sy1 = hud_builders._make_text_obj(cid + "_S", sub, fr, 0.080, 0.0, sr, mt, chud, cam, 0, 0, z=-8.00, space_line=1.1)
        items = [(to, tr, 0.0, tx0, tx1, ty0, ty1), (so, sr, ty0 - 0.025 - sy1, sx0, sx1, sy0, sy1)]
        cw = max(i[4] for i in items)
        tw = max(i[2] + i[6] for i in items); bw = min(i[2] + i[5] for i in items)
        cx0, cx1 = -2.52, -2.52 + cw + 0.14
        cy1 = +1.42; cy0 = cy1 - (tw - bw) - 0.09
        for ob, rg, yr, _, _, _, _ in items:
            ob.location.x = cx0 + 0.07; ob.location.y = yr + (cy1 - 0.045) - tw; ob.color = rg
        bgo = bpy.data.objects.new(cid + "_Bg", hud_builders._make_rounded_rect_mesh(cid + "_Bg", cx0, cx1, cy0, cy1, 0.03, 5))
        chud.objects.link(bgo); bgo.parent = cam; bgo.location = (0, 0, -8.02); bgo.color = pr; bgo.data.materials.append(mb); hud_builders._configure_hud_flags(bgo)
        bro = bpy.data.objects.new(cid + "_Bar", hud_builders._make_rounded_rect_mesh(cid + "_Bar", cx0, cx0 + 0.02, cy0, cy1, 0.01, 4))
        chud.objects.link(bro); bro.parent = cam; bro.location = (0, 0, -8.01); bro.color = ar; bro.data.materials.append(mt); hud_builders._configure_hud_flags(bro)
        return [to, so, bgo, bro]

    pw, ph = RES_W // 2, RES_H // 2
    scene.render.resolution_x = pw; scene.render.resolution_y = ph; scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"; scene.render.image_settings.color_mode = "RGBA"
    buf_p = np.empty(pw * ph * 4, dtype=np.float32)

    panels = []
    specs = [
        ("1", "1. Ultra-Close: TagX-like PG Cleavage", "Opens ~23 nm portal through 5.5 nm PG mesh", "#14B8A6", False, False, True, (0.0, -16.0, -120.0), (0.0, 17.5, 2.0), (-8.5, 0.0, -1.0)),
        ("2", "2. Ultra-Close: TssJ15L10M10 Complex", "Anchors across OM -> PG hole -> IM -> cytoplasm", "#E040FB", True, False, True, (2.0, -18.0, -148.0), (0.0, 22.0, 2.0), (-15.5, 0.0, 1.5)),
        ("3", "3. Ultra-Close: VgrG-PAAR & Baseplate Dock", "6x TssEFGK wedges clasp TssL/M_N cytoplasmic ring", "#FACC15", True, True, True, (2.0, -10.0, -188.0), (0.0, 27.5, 2.0), (-15.5, 0.0, 1.5)),
    ]
    for tag, tit, sub, acc, show_mc, show_bp, show_tx, cloc, ctgt, txloc in specs:
        for ob in comps["mc_all"]:
            ob.hide_render = not show_mc
        for ob in bp_obs:
            ob.hide_render = not show_bp
        tx.hide_render = not show_tx
        tx.location = txloc
        _aim_om(cam, cloc, ctgt)
        lbl = _card(f"P15_{tag}", tit, sub, acc)
        scene.render.film_transparent = False
        f_out = os.path.join(tmp_dir, f"p15_{tag}.png")
        scene.render.filepath = f_out
        bpy.ops.render.render(write_still=True)
        load_into_buffer(f_out, buf_p, pw, ph)
        panels.append(np.clip(buf_p.reshape(ph, pw, 4)[::-1, :, :3], 0.0, 1.0).copy())
        for o in lbl:
            bpy.data.objects.remove(o, do_unlink=True)

    # Panel 4: downsampled 2x2 Act 4 zoomed-out render + matching corner card overlay
    p4_bg = act4_base_rgb.reshape(ph, 2, pw, 2, 3).mean(axis=(1, 3))
    for ob in list(bpy.data.objects):
        if ob.type != "CAMERA":
            ob.hide_render = True
    scene.render.film_transparent = True
    lbl4 = _card("P15_4", "4. Zoom Out: Sheath, Tube & TssA12 Cap", "Act 4 wider view as TssBC helical polymer grows", "#4ADE80")
    f4_hud = os.path.join(tmp_dir, "p15_4_hud.png")
    scene.render.filepath = f4_hud
    bpy.ops.render.render(write_still=True)
    load_into_buffer(f4_hud, buf_p, pw, ph)
    h4 = buf_p.reshape(ph, pw, 4)[::-1]
    a4 = h4[..., 3:4]
    p4_comp = np.clip(h4[..., :3] * a4 + p4_bg * (1.0 - a4), 0.0, 1.0)
    for o in lbl4:
        bpy.data.objects.remove(o, do_unlink=True)

    canvas = np.zeros((RES_H, RES_W, 3), dtype=np.float32)
    canvas[0:ph, 0:pw] = panels[0]
    canvas[0:ph, pw:RES_W] = panels[1]
    canvas[ph:RES_H, 0:pw] = panels[2]
    canvas[ph:RES_H, pw:RES_W] = p4_comp
    u8 = np.clip(np.rint(canvas * 255.0), 0, 255).astype(np.uint8)
    div = np.array([71, 85, 105], dtype=np.uint8)
    u8[ph - 1 : ph + 1, :] = div
    u8[:, pw - 1 : pw + 1] = div
    p15 = os.path.join(OUT_DIR, "preview_15_act4_stepwise_zoom.png")
    save_png_u8(u8, p15)
    print("SAVED", p15)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="Comma-separated preview numbers, e.g. 11,12,15")
    args = ap.parse_args()
    only_set = {int(x.strip()) for x in args.only.split(",") if x.strip()} if args.only.strip() else {9, 10, 11, 12, 13, 14, 15}

    t0 = time.perf_counter()
    os.makedirs(OUT_DIR, exist_ok=True)
    if 9 in only_set or 10 in only_set:
        render_studio_preview_09_and_10(bpy.context.scene)
    if any(k in only_set for k in (11, 12, 13, 14, 15)):
        render_scene_frame_previews_11_to_14(bpy.context.scene, only_set)
    print(f"PREVIEW_V4_STRUCTURAL_DONE in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
    raise SystemExit(main())
