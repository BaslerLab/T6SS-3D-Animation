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
import gzip
import json
import math
import numpy as np
from mathutils import Vector, Matrix, Quaternion

PDB_DIR = os.environ.get("T6SS_PDB_DIR", os.path.join(DATA_DIR, "pdb"))
AF_DIR = os.environ.get("T6SS_AF_DIR", os.path.join(DATA_DIR, "alphafold"))
OUT_BLEND = os.path.join(DATA_DIR, "pdb_templates.blend")
OUT_JSON = os.path.join(DATA_DIR, "pdb_metrics.json")

CYTO_BG_LINEAR = (0.008, 0.006, 0.010, 1.0)


def load_cif_detailed(pid):
    path = os.path.join(PDB_DIR, f"pdb_0000{pid.lower()}.cif.gz")
    entities = {}
    asyms = {}
    chains = {}
    asm1_asyms = set()

    def tok_line(s):
        out = []
        i = 0
        n = len(s)
        while i < n:
            while i < n and s[i].isspace():
                i += 1
            if i >= n:
                break
            c = s[i]
            if c in ("'", '"'):
                q = c
                i += 1
                st = i
                while i < n and not (s[i] == q and (i + 1 >= n or s[i + 1].isspace())):
                    i += 1
                out.append(s[st:i])
                i += 1
            else:
                st = i
                while i < n and not s[i].isspace():
                    i += 1
                out.append(s[st:i])
        return out

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    i = 0
    n_lines = len(lines)
    while i < n_lines:
        ln = lines[i].strip()
        if ln == "loop_":
            i += 1
            cols = []
            while i < n_lines and lines[i].lstrip().startswith("_"):
                cols.append(lines[i].strip())
                i += 1
            rows = []
            while i < n_lines:
                s = lines[i].strip()
                if s == "" or s.startswith("#"):
                    i += 1
                    continue
                if s == "loop_" or s.startswith("_") or s.startswith("data_"):
                    break
                if s.startswith(";"):
                    buf = [s[1:]]
                    i += 1
                    while i < n_lines and not lines[i].startswith(";"):
                        buf.append(lines[i])
                        i += 1
                    i += 1
                    if rows:
                        rows[-1].append("\n".join(buf).strip())
                    continue
                toks = tok_line(s)
                while len(toks) < len(cols) and i + 1 < n_lines:
                    ns = lines[i + 1].strip()
                    if ns.startswith(";"):
                        i += 1
                        buf = [ns[1:]]
                        while i + 1 < n_lines and not lines[i + 1].startswith(";"):
                            i += 1
                            buf.append(lines[i])
                        i += 1
                        toks.append("\n".join(buf).strip())
                    elif ns == "loop_" or ns.startswith("_") or ns.startswith("#"):
                        break
                    else:
                        i += 1
                        toks.extend(tok_line(ns))
                rows.append(toks[: len(cols)])
                i += 1
            cat = cols[0].split(".")[0] if cols else ""
            cidx = {c.split(".")[1]: k for k, c in enumerate(cols) if "." in c}
            if cat == "_entity":
                for r in rows:
                    if r[cidx.get("type", 0)] == "polymer":
                        fw = r[cidx["formula_weight"]]
                        entities[r[cidx["id"]]] = (
                            r[cidx.get("pdbx_description", 0)],
                            float(fw) if fw not in ("?", ".") else 0.0,
                        )
            elif cat == "_struct_asym":
                for r in rows:
                    asyms[r[cidx["id"]]] = r[cidx["entity_id"]]
            elif cat == "_pdbx_struct_assembly_gen":
                for r in rows:
                    if r[cidx["assembly_id"]] == "1":
                        for a in r[cidx["asym_id_list"]].split(","):
                            asm1_asyms.add(a.strip())
            elif cat == "_atom_site":
                gi = cidx.get("group_PDB")
                ai = cidx.get("label_atom_id")
                la = cidx.get("label_asym_id")
                aa = cidx.get("auth_asym_id")
                ei = cidx.get("label_entity_id")
                ri = cidx.get("auth_seq_id", cidx.get("label_seq_id"))
                xi, yi, zi = cidx["Cartn_x"], cidx["Cartn_y"], cidx["Cartn_z"]
                mi = cidx.get("pdbx_PDB_model_num")
                for r in rows:
                    if mi is not None and r[mi] != "1":
                        continue
                    if gi is not None and r[gi] != "ATOM":
                        continue
                    if r[ai] not in ("CA", "P"):
                        continue
                    seq = int(r[ri]) if ri is not None and r[ri].lstrip("-").isdigit() else 0
                    chains.setdefault((r[la], r[aa], r[ei]), []).append(
                        (seq, float(r[xi]) * 0.1, float(r[yi]) * 0.1, float(r[zi]) * 0.1)
                    )
            continue
        i += 1
    return entities, asyms, asm1_asyms, chains


def load_cif_heavy_and_ca(pid):
    """Parse all non-H heavy atoms and CA traces keyed by (label_asym, auth_asym, entity_id) using auth_seq_id."""
    path = os.path.join(PDB_DIR, f"pdb_0000{pid.lower()}.cif.gz")
    heavy = {}
    ca = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    i = 0
    n_lines = len(lines)
    while i < n_lines:
        if lines[i].strip() == "loop_":
            i += 1
            cols = []
            while i < n_lines and lines[i].lstrip().startswith("_"):
                cols.append(lines[i].strip())
                i += 1
            if cols and cols[0].startswith("_atom_site."):
                cidx = {c.split(".")[1]: k for k, c in enumerate(cols)}
                gi = cidx.get("group_PDB")
                ai = cidx.get("label_atom_id")
                la = cidx.get("label_asym_id")
                aa = cidx.get("auth_asym_id")
                ei = cidx.get("label_entity_id")
                ri = cidx.get("auth_seq_id", cidx.get("label_seq_id"))
                ti = cidx.get("type_symbol")
                mi = cidx.get("pdbx_PDB_model_num")
                xi, yi, zi = cidx["Cartn_x"], cidx["Cartn_y"], cidx["Cartn_z"]
                while i < n_lines:
                    s = lines[i].strip()
                    if not s or s.startswith("#"):
                        i += 1
                        continue
                    if s == "loop_" or s.startswith("_") or s.startswith("data_"):
                        break
                    r = s.split()
                    if mi is not None and r[mi] != "1":
                        i += 1
                        continue
                    if gi is not None and r[gi] != "ATOM":
                        i += 1
                        continue
                    if ti is not None and r[ti] == "H":
                        i += 1
                        continue
                    seq = int(r[ri]) if ri is not None and r[ri].lstrip("-").isdigit() else 0
                    pt = (float(r[xi]) * 0.1, float(r[yi]) * 0.1, float(r[zi]) * 0.1)
                    key = (r[la], r[aa], r[ei])
                    heavy.setdefault(key, []).append((seq, pt[0], pt[1], pt[2]))
                    if ai is not None and r[ai] == "CA":
                        ca.setdefault(key, {})[seq] = pt
                    i += 1
                continue
        i += 1
    return heavy, ca


def kabsch_align(P, Q):
    """Find proper SO(3) rotation R (det=+1) and translation t minimizing ||R P^T + t - Q^T||."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    P0 = P - cP
    Q0 = Q - cQ
    H = P0.T @ Q0
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = cQ - R @ cP
    return R, t


def rot_from_vecs(a, b):
    a = np.asarray(a, float)
    a /= np.linalg.norm(a)
    b = np.asarray(b, float)
    b /= np.linalg.norm(b)
    v = np.cross(a, b)
    c = np.dot(a, b)
    if np.linalg.norm(v) < 1e-8:
        if c > 0:
            return np.eye(3)
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(a, ortho)
        u /= np.linalg.norm(u)
        return -np.eye(3) + 2.0 * np.outer(u, u)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + (vx @ vx) / (1.0 + c)


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 1e-9
scene.unit_settings.length_unit = "MICROMETERS"


def _hex_to_lin(hex_rgb):
    h = hex_rgb.lstrip("#")
    r, g, b = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    def s2l(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (s2l(r), s2l(g), s2l(b), 1.0)


def _get_or_create_fluorescence_master():
    """Shared 3-fluorophore master node group (TssBC green, ClpV red, TssJLM magenta)."""
    ng_name = "NG_Fluorescence_Master"
    ng = bpy.data.node_groups.get(ng_name)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(ng_name, "ShaderNodeTree")
    ng.use_fake_user = True
    ng.interface.new_socket(name="Base_Strength", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.0
    ng.interface.new_socket(name="Is_ClpV", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.0
    ng.interface.new_socket(name="Is_TssJLM", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.0
    ng.interface.new_socket(name="Depth_Atten", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 1.0
    ng.interface.new_socket(name="Emission_Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    ng.interface.new_socket(name="Emission_Strength", in_out="OUTPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket(name="Dark_Cytosol_Mode", in_out="OUTPUT", socket_type="NodeSocketFloat")

    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    val_gain = ng.nodes.new("ShaderNodeValue")
    val_gain.name = "Fluorescence_Master_Gain"
    val_gain.label = "Fluorescence_Master_Gain"
    val_gain.outputs[0].default_value = 0.0

    val_dark = ng.nodes.new("ShaderNodeValue")
    val_dark.name = "Dark_Cytosol_Mode"
    val_dark.label = "Dark_Cytosol_Mode"
    val_dark.outputs[0].default_value = 0.0
    ng.links.new(val_dark.outputs[0], gout.inputs["Dark_Cytosol_Mode"])

    rgb_vip = ng.nodes.new("ShaderNodeRGB")
    rgb_vip.name = "TssBC_Green"
    rgb_vip.label = "TssBC_Green"
    rgb_vip.outputs[0].default_value = (0.005, 1.0, 0.025, 1.0)

    rgb_clpv = ng.nodes.new("ShaderNodeRGB")
    rgb_clpv.name = "ClpV_Red"
    rgb_clpv.label = "ClpV_Red"
    rgb_clpv.outputs[0].default_value = (1.0, 0.004, 0.015, 1.0)

    rgb_tssjlm = ng.nodes.new("ShaderNodeRGB")
    rgb_tssjlm.name = "TssJLM_Magenta"
    rgb_tssjlm.label = "TssJLM_Magenta"
    rgb_tssjlm.outputs[0].default_value = (0.95, 0.08, 1.0, 1.0)

    mix_col = ng.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    ng.links.new(gin.outputs["Is_ClpV"], mix_col.inputs["Factor"])
    ng.links.new(rgb_vip.outputs[0], mix_col.inputs[6])
    ng.links.new(rgb_clpv.outputs[0], mix_col.inputs[7])

    mix_col2 = ng.nodes.new("ShaderNodeMix")
    mix_col2.data_type = "RGBA"
    ng.links.new(gin.outputs["Is_TssJLM"], mix_col2.inputs["Factor"])
    ng.links.new(mix_col.outputs[2], mix_col2.inputs[6])
    ng.links.new(rgb_tssjlm.outputs[0], mix_col2.inputs[7])
    ng.links.new(mix_col2.outputs[2], gout.inputs["Emission_Color"])

    mul1 = ng.nodes.new("ShaderNodeMath")
    mul1.operation = "MULTIPLY"
    ng.links.new(gin.outputs["Base_Strength"], mul1.inputs[0])
    ng.links.new(gin.outputs["Depth_Atten"], mul1.inputs[1])

    mul2 = ng.nodes.new("ShaderNodeMath")
    mul2.operation = "MULTIPLY"
    ng.links.new(mul1.outputs["Value"], mul2.inputs[0])
    ng.links.new(val_gain.outputs[0], mul2.inputs[1])
    ng.links.new(mul2.outputs["Value"], gout.inputs["Emission_Strength"])
    return ng


def _get_or_create_psf_depth_bands():
    """Shared partition-of-unity 4-depth-band shader group outputting Fl_Z0..Fl_Z3 AOVs from |y| defocus."""
    ng_name = "NG_3D_PSF_DepthBands"
    ng = bpy.data.node_groups.get(ng_name)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(ng_name, "ShaderNodeTree")
    ng.use_fake_user = True
    for sname in ("R_In", "G_In", "B_In", "Enable"):
        ng.interface.new_socket(name=sname, in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.0

    gin = ng.nodes.new("NodeGroupInput")
    geom = ng.nodes.new("ShaderNodeNewGeometry")
    sep = ng.nodes.new("ShaderNodeSeparateXYZ")
    ng.links.new(geom.outputs["Position"], sep.inputs["Vector"])

    def _sm(op, a=None, b=None, clamp=False):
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

    ay = _sm("ABSOLUTE", sep.outputs["Y"])
    # 4 hat-function partition-of-unity weights at |y| = 0, 140, 280, 420 nm (sum == 1.0 everywhere)
    w0 = _sm("SUBTRACT", 1.0, _sm("DIVIDE", ay, 140.0), clamp=True)
    w1 = _sm("SUBTRACT", 1.0, _sm("DIVIDE", _sm("ABSOLUTE", _sm("SUBTRACT", ay, 140.0)), 140.0), clamp=True)
    w2 = _sm("SUBTRACT", 1.0, _sm("DIVIDE", _sm("ABSOLUTE", _sm("SUBTRACT", ay, 280.0)), 140.0), clamp=True)
    w3 = _sm("DIVIDE", _sm("SUBTRACT", ay, 280.0), 140.0, clamp=True)

    en = gin.outputs["Enable"]
    for idx_b, w_soc in enumerate((w0, w1, w2, w3)):
        we = _sm("MULTIPLY", w_soc, en)
        comb = ng.nodes.new("ShaderNodeCombineColor")
        ng.links.new(_sm("MULTIPLY", gin.outputs["R_In"], we), comb.inputs["Red"])
        ng.links.new(_sm("MULTIPLY", gin.outputs["G_In"], we), comb.inputs["Green"])
        ng.links.new(_sm("MULTIPLY", gin.outputs["B_In"], we), comb.inputs["Blue"])
        aov = ng.nodes.new("ShaderNodeOutputAOV")
        aov.aov_name = f"Fl_Z{idx_b}"
        ng.links.new(comb.outputs["Color"], aov.inputs["Color"])
    return ng


def _get_or_create_slice_shader_group():
    """Shared live 3D slice-plane depth & camera-only GI fade group (driven by Cutaway_PoleToPole)."""
    ng_name = "NG_Live_Slice_Depth"
    ng = bpy.data.node_groups.get(ng_name)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(ng_name, "ShaderNodeTree")
    ng.use_fake_user = True
    ng.interface.new_socket(name="Fade_Start", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 100.0
    ng.interface.new_socket(name="Fade_End", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 230.0
    ng.interface.new_socket(name="Depth_Factor", in_out="OUTPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket(name="Front_Alpha", in_out="OUTPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket(name="Hard_Clip_Alpha", in_out="OUTPUT", socket_type="NodeSocketFloat")

    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    def _sm(op, a=None, b=None, clamp=False):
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

    tc = ng.nodes.new("ShaderNodeTexCoord")
    tc.name = "Slice_TexCoord"
    tc.label = "Slice_TexCoord"
    sep_s = ng.nodes.new("ShaderNodeSeparateXYZ")
    ng.links.new(tc.outputs["Object"], sep_s.inputs["Vector"])
    d_slice = sep_s.outputs["Y"]

    geom = ng.nodes.new("ShaderNodeNewGeometry")
    sep_w = ng.nodes.new("ShaderNodeSeparateXYZ")
    ng.links.new(geom.outputs["Position"], sep_w.inputs["Vector"])
    px, py, pz = sep_w.outputs["X"], sep_w.outputs["Y"], sep_w.outputs["Z"]

    # Curved cell spine test (R_CURVE=3366.13, Z_ARC_CENTER=-3266.13): do not depth-fade extracellular molecules
    dz = _sm("SUBTRACT", pz, -3266.13)
    rad_xz = _sm("SQRT", _sm("ADD", _sm("MULTIPLY", px, px), _sm("MULTIPLY", dz, dz)))
    d_sp = _sm("SUBTRACT", rad_xz, 3366.13)
    r_sp = _sm("SQRT", _sm("ADD", _sm("MULTIPLY", py, py), _sm("MULTIPLY", d_sp, d_sp)))
    in_r = _sm("LESS_THAN", r_sp, 425.0)
    in_x = _sm("LESS_THAN", _sm("ABSOLUTE", px), 1185.0)
    in_cell = _sm("MULTIPLY", in_r, in_x)

    mr_d = ng.nodes.new("ShaderNodeMapRange")
    mr_d.interpolation_type = "SMOOTHSTEP"
    mr_d.clamp = True
    ng.links.new(d_slice, mr_d.inputs["Value"])
    ng.links.new(gin.outputs["Fade_Start"], mr_d.inputs["From Min"])
    ng.links.new(gin.outputs["Fade_End"], mr_d.inputs["From Max"])
    mr_d.inputs["To Min"].default_value = 0.0
    mr_d.inputs["To Max"].default_value = 1.0

    lp = ng.nodes.new("ShaderNodeLightPath")
    is_cam = lp.outputs["Is Camera Ray"]

    # Depth_Factor: active only inside cell for camera rays (indirect GI bounce rays see un-dimmed emission)
    df_cam = _sm("MULTIPLY", in_cell, mr_d.outputs["Result"])
    ng.links.new(_sm("MULTIPLY", df_cam, is_cam), gout.inputs["Depth_Factor"])

    # Front_Alpha: fade out on sliced side (d_slice < -5..-75) ONLY for primary Camera Rays
    mr_f = ng.nodes.new("ShaderNodeMapRange")
    mr_f.interpolation_type = "SMOOTHSTEP"
    mr_f.clamp = True
    mr_f.inputs["From Min"].default_value = -75.0
    mr_f.inputs["From Max"].default_value = -5.0
    mr_f.inputs["To Min"].default_value = 0.0
    mr_f.inputs["To Max"].default_value = 1.0
    ng.links.new(d_slice, mr_f.inputs["Value"])

    mix_fa = ng.nodes.new("ShaderNodeMix")
    mix_fa.data_type = "FLOAT"
    ng.links.new(is_cam, mix_fa.inputs["Factor"])
    mix_fa.inputs[2].default_value = 1.0
    ng.links.new(mr_f.outputs["Result"], mix_fa.inputs[3])
    ng.links.new(mix_fa.outputs[0], gout.inputs["Front_Alpha"])

    # Hard_Clip_Alpha: 1.0 for d_slice > 0 or non-camera rays (Cycles GI), 0.0 for sliced-away side
    keep_side = _sm("GREATER_THAN", d_slice, 0.0)
    mix_hc = ng.nodes.new("ShaderNodeMix")
    mix_hc.data_type = "FLOAT"
    ng.links.new(is_cam, mix_hc.inputs["Factor"])
    mix_hc.inputs[2].default_value = 1.0
    ng.links.new(keep_side, mix_hc.inputs[3])
    ng.links.new(mix_hc.outputs[0], gout.inputs["Hard_Clip_Alpha"])
    return ng


def make_depth_cued_mat(
    name,
    hex_rgb,
    is_pool=False,
    fade_start=100.0,
    fade_end=230.0,
    roughness=0.34,
    metallic=0.0,
    subsurface=0.06,
    coat=0.10,
    emission=0.0,
    fluor_mode=None,
    color_mix_depth=None,
    alpha_min=0.05,
):
    """Live slice-plane depth fade, full SSS/Coat shading, & Dark_Cytosol_Mode fluorescence blend."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    col = _hex_to_lin(hex_rgb)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = subsurface
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = (0.5 * coat) if is_pool else coat

    grp_slice = nt.nodes.new("ShaderNodeGroup")
    grp_slice.node_tree = _get_or_create_slice_shader_group()
    grp_slice.inputs["Fade_Start"].default_value = float(fade_start)
    grp_slice.inputs["Fade_End"].default_value = float(fade_end)

    # Gentle depth color attenuation
    col_factor_strength = color_mix_depth if color_mix_depth is not None else (0.85 if is_pool else 0.30)
    mul_cf = nt.nodes.new("ShaderNodeMath")
    mul_cf.operation = "MULTIPLY"
    mul_cf.inputs[1].default_value = col_factor_strength
    nt.links.new(grp_slice.outputs["Depth_Factor"], mul_cf.inputs[0])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs[6].default_value = col
    mix_col.inputs[7].default_value = CYTO_BG_LINEAR
    nt.links.new(mul_cf.outputs["Value"], mix_col.inputs["Factor"])
    nt.links.new(mix_col.outputs[2], bsdf.inputs["Base Color"])

    ng_fluor = _get_or_create_fluorescence_master()
    grp = nt.nodes.new("ShaderNodeGroup")
    grp.node_tree = ng_fluor
    grp.inputs["Is_ClpV"].default_value = 1.0 if fluor_mode == "clpv" else 0.0
    grp.inputs["Is_TssJLM"].default_value = 1.0 if fluor_mode == "tssjlm" else 0.0

    if "Emission Color" in bsdf.inputs:
        if fluor_mode in ("tssbc", "vipab", "clpv", "tssjlm") and emission > 0.0:
            mr_em = nt.nodes.new("ShaderNodeMapRange")
            mr_em.clamp = True
            mr_em.inputs["To Min"].default_value = 1.0
            mr_em.inputs["To Max"].default_value = 0.05 if is_pool else 0.55
            nt.links.new(grp_slice.outputs["Depth_Factor"], mr_em.inputs["Value"])

            grp.inputs["Base_Strength"].default_value = float(emission)
            nt.links.new(mr_em.outputs["Result"], grp.inputs["Depth_Atten"])
            nt.links.new(grp.outputs["Emission_Color"], bsdf.inputs["Emission Color"])
            nt.links.new(grp.outputs["Emission_Strength"], bsdf.inputs["Emission Strength"])
        else:
            bsdf.inputs["Emission Strength"].default_value = 0.0

    if is_pool:
        mr_al = nt.nodes.new("ShaderNodeMapRange")
        mr_al.clamp = True
        mr_al.inputs["To Min"].default_value = 1.0
        mr_al.inputs["To Max"].default_value = alpha_min
        nt.links.new(grp_slice.outputs["Depth_Factor"], mr_al.inputs["Value"])

        mul_al = nt.nodes.new("ShaderNodeMath")
        mul_al.operation = "MULTIPLY"
        nt.links.new(mr_al.outputs["Result"], mul_al.inputs[0])
        nt.links.new(grp_slice.outputs["Front_Alpha"], mul_al.inputs[1])
        nt.links.new(mul_al.outputs["Value"], bsdf.inputs["Alpha"])
    else:
        bsdf.inputs["Alpha"].default_value = 1.0

    transp_dark = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix_dark = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(grp.outputs["Dark_Cytosol_Mode"], mix_dark.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix_dark.inputs[1])

    if fluor_mode in ("tssbc", "vipab", "clpv", "tssjlm") and emission > 0.0:
        if fluor_mode == "clpv":
            p_vol, vol_emit, aov_emit = (0.05, 1.0, 1.0) if is_pool else (0.05, 1.0, 0.9454)
        elif fluor_mode == "tssjlm":
            # 10 monomers per 5-protomer complex normalized to exact 10.00x free monomer emission
            p_vol, vol_emit, aov_emit = (0.05, 1.0, 1.0) if is_pool else (0.05, 1.0, 0.9481)
        else:
            p_vol, vol_emit, aov_emit = (0.05, 1.0, 1.0) if is_pool else (0.05, 1.0, 1.0318)

        em_vol = nt.nodes.new("ShaderNodeEmission")
        em_vol.inputs["Strength"].default_value = float(vol_emit)
        nt.links.new(grp.outputs["Emission_Color"], em_vol.inputs["Color"])
        mix_vol = nt.nodes.new("ShaderNodeMixShader")
        mix_vol.inputs["Fac"].default_value = float(p_vol)
        nt.links.new(transp_dark.outputs["BSDF"], mix_vol.inputs[1])
        nt.links.new(em_vol.outputs["Emission"], mix_vol.inputs[2])
        nt.links.new(mix_vol.outputs["Shader"], mix_dark.inputs[2])

        ng_psf = _get_or_create_psf_depth_bands()
        grp_psf = nt.nodes.new("ShaderNodeGroup")
        grp_psf.node_tree = ng_psf
        grp_psf.inputs["R_In"].default_value = float(aov_emit) if fluor_mode == "clpv" else 0.0
        grp_psf.inputs["G_In"].default_value = float(aov_emit) if fluor_mode in ("tssbc", "vipab") else 0.0
        grp_psf.inputs["B_In"].default_value = float(aov_emit) if fluor_mode == "tssjlm" else 0.0
        nt.links.new(grp.outputs["Dark_Cytosol_Mode"], grp_psf.inputs["Enable"])
    else:
        nt.links.new(transp_dark.outputs["BSDF"], mix_dark.inputs[2])

    nt.links.new(mix_dark.outputs["Shader"], out.inputs["Surface"])
    mat.surface_render_method = "DITHERED"
    mat.use_backface_culling = True
    if hasattr(mat, "use_transparency_overlap"):
        mat.use_transparency_overlap = False

    return mat


def bake_point_cloud_surface(name, pts_nm, radius_nm, voxel_nm, target_faces, mat):
    mesh_pts = bpy.data.meshes.new(name + "_Pts")
    mesh_pts.from_pydata([tuple(p) for p in pts_nm], [], [])
    obj = bpy.data.objects.new(name, mesh_pts)
    scene.collection.objects.link(obj)

    ng = bpy.data.node_groups.new(name + "_SurfGN", "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    p2v = ng.nodes.new("GeometryNodePointsToVolume")
    p2v.inputs["Radius"].default_value = radius_nm
    p2v.inputs["Voxel Size"].default_value = voxel_nm
    p2v.inputs["Density"].default_value = 1.0
    v2m = ng.nodes.new("GeometryNodeVolumeToMesh")
    v2m.inputs["Threshold"].default_value = 0.25
    v2m.inputs["Adaptivity"].default_value = 0.28
    ng.links.new(gin.outputs["Geometry"], p2v.inputs["Points"])
    ng.links.new(p2v.outputs["Volume"], v2m.inputs["Volume"])
    if mat is not None:
        smat = ng.nodes.new("GeometryNodeSetMaterial")
        smat.inputs["Material"].default_value = mat
        ng.links.new(v2m.outputs["Mesh"], smat.inputs["Geometry"])
        ng.links.new(smat.outputs["Geometry"], gout.inputs["Geometry"])
    else:
        ng.links.new(v2m.outputs["Mesh"], gout.inputs["Geometry"])

    obj.modifiers.new("Surf", "NODES").node_group = ng
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    raw_tris = max(1, sum(max(1, len(p.vertices) - 2) for p in obj.evaluated_get(dg).data.polygons))
    if target_faces and raw_tris > target_faces:
        dec = obj.modifiers.new("Dec", "DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = max(0.01, min(1.0, target_faces / raw_tris))
        dg.update()

    ev = obj.evaluated_get(dg)
    baked_mesh = bpy.data.meshes.new_from_object(ev)
    baked_mesh.name = name + "_Mesh"
    baked_mesh.materials.clear()
    if mat is not None:
        baked_mesh.materials.append(mat)
    for p in baked_mesh.polygons:
        p.use_smooth = True
        p.material_index = 0

    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(mesh_pts)
    bpy.data.node_groups.remove(ng)

    out_obj = bpy.data.objects.new(name, baked_mesh)
    scene.collection.objects.link(out_obj)
    return out_obj


def make_active_variant(pool_obj, active_name, active_mats):
    me = pool_obj.data.copy()
    me.name = active_name + "_Mesh"
    old_mats = list(me.materials)
    me.materials.clear()
    for am in active_mats:
        me.materials.append(am)
    obj = bpy.data.objects.new(active_name, me)
    scene.collection.objects.link(obj)
    return obj


def pts_arr(rows):
    return np.array([(x, y, z) for _, x, y, z in rows], dtype=float)


metrics = {}

# Proper SO(3) rotations (det = +1):
# 5MXN +Z points toward the baseplate (delta_Z(Domain3 - Domain1) = +4.01 nm), so M_flip puts +Z_5mxn -> -Y (baseplate)!
M_FLIP_5MXN = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
# 3J9G already has -Z pointing toward baseplate (delta_Z = -1.73 nm), so M_STD maps +Z_3j9g -> +Y (distal)!
M_STD_3J9G = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
assert round(float(np.linalg.det(M_FLIP_5MXN)), 6) == 1.0 and round(float(np.linalg.det(M_STD_3J9G)), 6) == 1.0

# =========================================================================
# 1. 5MXN (Extended VipAB + Hcp) & 3J9G (Contracted VipAB) w/ Domain 3 -> Baseplate (-Y)
# =========================================================================
_, _, _, ch5 = load_cif_detailed("5mxn")
h5, ca5 = load_cif_heavy_and_ca("5mxn")
h3, ca3 = load_cif_heavy_and_ca("3j9g")

hcp5_list = [pts_arr(v) @ M_FLIP_5MXN.T for (la, aa, e), v in ch5.items() if e == "1"]
hcp5_all = np.vstack(hcp5_list)
hcp5_ctr = hcp5_all.mean(axis=0)
hcp5_seam = hcp5_list[0] - hcp5_ctr
hcp5_bulk = np.vstack(hcp5_list[1:]) - hcp5_ctr

mat_hcp_b_pool = make_depth_cued_mat("Mat_Pool_Hcp_Tube", "#60A5FA", is_pool=True, roughness=0.28, coat=0.14, emission=0.0)
mat_hcp_s_pool = make_depth_cued_mat("Mat_Pool_Hcp_Seam", "#1D4ED8", is_pool=True, roughness=0.26, coat=0.16, emission=0.0)
mat_hcp_b_act = make_depth_cued_mat("Mat_Active_Hcp_Tube", "#60A5FA", is_pool=False, roughness=0.28, coat=0.14, emission=0.0)
mat_hcp_s_act = make_depth_cued_mat("Mat_Active_Hcp_Seam", "#1D4ED8", is_pool=False, roughness=0.26, coat=0.16, emission=0.0)

obj_hcp_bulk = bake_point_cloud_surface("Mol_Hcp_Bulk", hcp5_bulk, radius_nm=0.52, voxel_nm=0.30, target_faces=280, mat=mat_hcp_b_pool)
obj_hcp_seam = bake_point_cloud_surface("Mol_Hcp_Seam", hcp5_seam, radius_nm=0.52, voxel_nm=0.30, target_faces=70, mat=mat_hcp_s_pool)
bpy.ops.object.select_all(action="DESELECT")
obj_hcp_bulk.select_set(True)
obj_hcp_seam.select_set(True)
bpy.context.view_layer.objects.active = obj_hcp_bulk
bpy.ops.object.join()
obj_hcp = obj_hcp_bulk
obj_hcp.name = "Mol_Hcp_Hexamer"
obj_hcp.data.name = "Mol_Hcp_Hexamer_Mesh"

obj_hcp_bulk_act = bake_point_cloud_surface("Mol_Act_Hcp_Bulk", hcp5_bulk, radius_nm=0.48, voxel_nm=0.24, target_faces=520, mat=mat_hcp_b_act)
obj_hcp_seam_act = bake_point_cloud_surface("Mol_Act_Hcp_Seam", hcp5_seam, radius_nm=0.48, voxel_nm=0.24, target_faces=130, mat=mat_hcp_s_act)
bpy.ops.object.select_all(action="DESELECT")
obj_hcp_bulk_act.select_set(True)
obj_hcp_seam_act.select_set(True)
bpy.context.view_layer.objects.active = obj_hcp_bulk_act
bpy.ops.object.join()
obj_hcp_act = obj_hcp_bulk_act
obj_hcp_act.name = "Mol_Active_Hcp_Hexamer"
obj_hcp_act.data.name = "Mol_Active_Hcp_Hexamer_Mesh"

# Extract single-ring 5MXN VipA+VipB heavy-atom heterodimer (B=VipB 17..489, C=VipA 2..159) in M_FLIP_5MXN frame
vip5_b_rows = h5[("B", "A", "2")]
vip5_c_rows = h5[("C", "a", "3")]
vip5_b_y = pts_arr(vip5_b_rows) @ M_FLIP_5MXN.T
vip5_c_y = pts_arr(vip5_c_rows) @ M_FLIP_5MXN.T
vip5_bc_y = np.vstack([vip5_b_y, vip5_c_y]) - hcp5_ctr
c_ext_mean = vip5_bc_y.mean(axis=0)
phi_ext0 = -math.atan2(c_ext_mean[2], c_ext_mean[0])
R_ext_nm = math.hypot(c_ext_mean[0], c_ext_mean[2])


def cyl_basis(phi):
    rx, rz = math.cos(phi), -math.sin(phi)
    ex = np.array([rx, 0.0, rz])
    ey = np.array([0.0, 1.0, 0.0])
    ez = np.cross(ex, ey)
    return np.column_stack([ex, ey, ez])


B0_ext = cyl_basis(phi_ext0)
vip_ext_local = (vip5_bc_y - c_ext_mean) @ B0_ext

# Verify outer Domain 3 (high +X in local cyl coords, i.e., outer radius) faces -Y (toward baseplate)!
r_in_ring = np.hypot(vip5_bc_y[:, 0], vip5_bc_y[:, 2])
dom1_y = vip_ext_local[r_in_ring < np.percentile(r_in_ring, 35), 1].mean()
dom3_y = vip_ext_local[r_in_ring > np.percentile(r_in_ring, 75), 1].mean()
vipab_dom3_dy = float(dom3_y - dom1_y)
print(f"5MXN M_FLIP heavy Domain3 - Domain1 delta_Y = {vipab_dom3_dy:.3f} nm (must be < -3.0 nm -> toward baseplate!)")
assert vipab_dom3_dy < -3.0

mat_vip_pool = make_depth_cued_mat("Mat_Pool_Sheath_TssBC", "#4ADE80", is_pool=True, roughness=0.30, coat=0.14, emission=0.14, fluor_mode="tssbc")
mat_vip_act = make_depth_cued_mat("Mat_Active_Sheath_TssBC", "#4ADE80", is_pool=False, roughness=0.30, coat=0.14, emission=0.42, fluor_mode="tssbc")
mat_vipd_pool = make_depth_cued_mat("Mat_Pool_Sheath_DarkStrand", "#0B6E32", is_pool=True, roughness=0.28, coat=0.18, emission=0.06, fluor_mode="tssbc")
mat_vipd_act = make_depth_cued_mat("Mat_Active_Sheath_DarkStrand", "#0B6E32", is_pool=False, roughness=0.28, coat=0.18, emission=0.16, fluor_mode="tssbc")

# Sub-1 nm heavy-atom active TssBC monomers (~1,280 faces -> crisp cohesive 6-start sheath, zero Hcp gap)
# plus upgraded pool LODs (~320 target faces)
obj_vip_act = bake_point_cloud_surface("Mol_Active_TssBC", vip_ext_local, radius_nm=0.38, voxel_nm=0.22, target_faces=1280, mat=mat_vip_act)
make_active_variant(obj_vip_act, "Mol_Active_TssBC_DarkGreen", [mat_vipd_act])

obj_vip = bake_point_cloud_surface("Mol_TssBC", vip_ext_local, radius_nm=0.44, voxel_nm=0.30, target_faces=320, mat=mat_vip_pool)
make_active_variant(obj_vip, "Mol_TssBC_DarkGreen", [mat_vipd_pool])

# Contracted 3J9G heavy-atom heterodimer (VipA 2..126 + VipB 61..492) + neck-hinged 5MXN Domain 3 (OD ~ 26.8 nm)
pts3_all = np.vstack([pts_arr(v) @ M_STD_3J9G.T for v in h3.values()])
c3_xz = np.array([pts3_all[:, 0].mean(), 0.0, pts3_all[:, 2].mean()])
vip3_core = np.vstack([
    pts_arr(h3[("A", "A", "1")]) @ M_STD_3J9G.T,
    pts_arr(h3[("B", "B", "2")]) @ M_STD_3J9G.T,
]) - c3_xz

dom3_5_raw = np.vstack([
    np.array([r[1:] for r in vip5_b_rows if r[0] < 61]),
    np.array([r[1:] for r in vip5_c_rows if r[0] > 126]),
])
dom3_5_y = (dom3_5_raw @ M_FLIP_5MXN.T) - hcp5_ctr
Pn, Qn = [], []
ca5_b, ca5_c = ca5[("B", "A", "2")], ca5[("C", "a", "3")]
ca3_a, ca3_b = ca3[("A", "A", "1")], ca3[("B", "B", "2")]
for seq in range(90, 127):
    if seq in ca5_c and seq in ca3_a:
        Pn.append((np.array(ca5_c[seq]) @ M_FLIP_5MXN.T) - hcp5_ctr)
        Qn.append((np.array(ca3_a[seq]) @ M_STD_3J9G.T) - c3_xz)
for seq in range(61, 96):
    if seq in ca5_b and seq in ca3_b:
        Pn.append((np.array(ca5_b[seq]) @ M_FLIP_5MXN.T) - hcp5_ctr)
        Qn.append((np.array(ca3_b[seq]) @ M_STD_3J9G.T) - c3_xz)
Pn, Qn = np.array(Pn), np.array(Qn)
R_nk, t_nk = kabsch_align(Pn, Qn)
dom3_3 = (dom3_5_y @ R_nk.T) + t_nk
piv = Qn.mean(axis=0)
phi_p = -math.atan2(piv[2], piv[0])
e_r_p = np.array([math.cos(phi_p), 0.0, -math.sin(phi_p)])
e_t_p = np.cross(e_r_p, np.array([0.0, 1.0, 0.0]))
th_h = math.radians(-42.0)
v_arm = dom3_3 - piv
dom3_hinged = piv + (v_arm * math.cos(th_h) + np.cross(e_t_p, v_arm) * math.sin(th_h) + np.outer(v_arm @ e_t_p, e_t_p) * (1.0 - math.cos(th_h)))

vip3_full_y = np.vstack([vip3_core, dom3_hinged])
con_ctr_y = vip3_full_y.mean(axis=0)
phi_con0 = -math.atan2(con_ctr_y[2], con_ctr_y[0])
R_con_nm = math.hypot(con_ctr_y[0], con_ctr_y[2])
B0_con = cyl_basis(phi_con0)

# Exact auth_seq_id Kabsch on common VipB core (residues 61..489 -> RMSD ~ 0.14 nm!)
common_b = sorted(set(ca5_b) & set(ca3_b))
P_ext_ref = np.array([(np.array(ca5_b[s]) @ M_FLIP_5MXN.T) - hcp5_ctr for s in common_b])
Q_con_ref = np.array([(np.array(ca3_b[s]) @ M_STD_3J9G.T) - c3_xz for s in common_b])
R_5to3, _ = kabsch_align(P_ext_ref, Q_con_ref)
rmsd = float(np.sqrt((((P_ext_ref - P_ext_ref.mean(axis=0)) @ R_5to3.T - (Q_con_ref - Q_con_ref.mean(axis=0))) ** 2).sum(axis=1).mean()))
assert rmsd < 0.25, f"Expected sub-2.5A rigid-core RMSD on VipB 61..489, got {rmsd:.3f} nm"

R_tilt = B0_con.T @ R_5to3 @ B0_ext
mt = Matrix((
    (R_tilt[0, 0], R_tilt[0, 1], R_tilt[0, 2], 0),
    (R_tilt[1, 0], R_tilt[1, 1], R_tilt[1, 2], 0),
    (R_tilt[2, 0], R_tilt[2, 1], R_tilt[2, 2], 0),
    (0, 0, 0, 1),
))
q_tilt_con = mt.to_quaternion()

# Pre-rotate contracted mesh into extended-tilt reference so RotY(phi) @ R_tilt lands on exact 3J9G world pose
vip_con_local_untilt = ((vip3_full_y - con_ctr_y) @ B0_con) @ R_tilt
obj_vip_con_act = bake_point_cloud_surface("Mol_Active_TssBC_Con", vip_con_local_untilt, radius_nm=0.38, voxel_nm=0.22, target_faces=1280, mat=mat_vip_act)
make_active_variant(obj_vip_con_act, "Mol_Active_TssBC_Con_DarkGreen", [mat_vipd_act])

obj_vip_con = bake_point_cloud_surface("Mol_TssBC_Con", vip_con_local_untilt, radius_nm=0.44, voxel_nm=0.30, target_faces=320, mat=mat_vip_pool)
make_active_variant(obj_vip_con, "Mol_TssBC_Con_DarkGreen", [mat_vipd_pool])

r3_con = np.hypot(vip3_full_y[:, 0], vip3_full_y[:, 2])
dom3_con_dy = float(vip3_full_y[r3_con > np.percentile(r3_con, 75), 1].mean() - vip3_full_y[r3_con < np.percentile(r3_con, 35), 1].mean())
print(f"5MXN->3J9G TssC(61..489) Kabsch RMSD={rmsd:.3f} nm, R_ext={R_ext_nm:.3f}->R_con={R_con_nm:.3f}, 3J9G+Dom3 delta_Y={dom3_con_dy:.3f} nm")

metrics["sheath"] = {
    "mw_tssbc_kda": 71.0,
    "mw_hcp_hex_kda": 113.3,
    "R_ext_nm": round(float(R_ext_nm), 3),
    "R_con_nm": round(float(R_con_nm), 3),
    "od_ext_nm": round(float(2.0 * np.hypot(vip5_bc_y[:, 0], vip5_bc_y[:, 2]).max()), 2),
    "id_ext_nm": round(float(2.0 * np.hypot(vip5_bc_y[:, 0], vip5_bc_y[:, 2]).min()), 2),
    "od_con_nm": round(float(2.0 * r3_con.max()), 2),
    "id_con_nm": round(float(2.0 * r3_con.min()), 2),
    "rise_ext_nm": 3.78,
    "twist_ext_deg": 23.5,
    "rise_con_nm": 2.18,
    "twist_con_deg": 29.4,
    "tssbc_dom3_dy_nm": round(vipab_dom3_dy, 3),
    "tssbc_con_dom3_dy_nm": round(dom3_con_dy, 3),
    "kabsch_rmsd_nm": round(rmsd, 3),
    "q_tilt_con_wxyz": [round(float(x), 5) for x in (q_tilt_con.w, q_tilt_con.x, q_tilt_con.y, q_tilt_con.z)],
    "hcp_span_nm": [round(float(x), 2) for x in obj_hcp.dimensions],
    "tssbc_span_nm": [round(float(x), 2) for x in obj_vip.dimensions],
    "tssbc_con_span_nm": [round(float(x), 2) for x in obj_vip_con.dimensions],
}

# =========================================================================
# 2. Full TssJ15L10M10 (6IXH + AlphaFold Q9KN45/Q9KN50) & TagX Hydrolase (AF Q6F913)
# =========================================================================
def _load_cif_heavy_by_chain(cif_path, is_gz=False):
    by_chain = {}
    opener = (lambda p: gzip.open(p, "rt", encoding="utf-8", errors="replace")) if is_gz else (lambda p: open(p, "rt", encoding="utf-8", errors="replace"))
    with opener(cif_path) as fh:
        for ln in fh:
            if not ln.startswith("ATOM "):
                continue
            r = ln.split()
            if len(r) < 13:
                continue
            atom = r[3]
            elem = r[2] if len(r[2]) <= 2 else (r[11] if len(r) > 17 else "")
            if elem == "H" or atom.startswith("H"):
                continue
            try:
                sq = int(r[8])
                pt = (float(r[10]) * 0.1, float(r[11]) * 0.1, float(r[12]) * 0.1)
            except ValueError:
                continue
            by_chain.setdefault(r[6], []).append((sq, pt[0], pt[1], pt[2]))
    return by_chain


def _join_objs(objs, new_name):
    assert len(objs) >= 1
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    res = objs[0]
    res.name = new_name
    res.data.name = new_name + "_Mesh"
    return res


h6i = _load_cif_heavy_by_chain(os.path.join(PDB_DIR, "pdb_00006ixh.cif.gz"), is_gz=True)
hm_af = _load_cif_heavy_by_chain(os.path.join(AF_DIR, "AF-Q9KN45-F1-model_v6.cif"), is_gz=False)
hl_af = _load_cif_heavy_by_chain(os.path.join(AF_DIR, "AF-Q9KN50-F1-model_v6.cif"), is_gz=False)
htx_af = _load_cif_heavy_by_chain(os.path.join(AF_DIR, "AF-Q6F913-F1-model_v6.cif"), is_gz=False)

_pts_r = lambda d, ch, r0=0, r1=9999: np.array([(x, y, z) for sq, x, y, z in d[ch] if r0 <= sq <= r1], dtype=float)
pts6_tj_all = np.vstack([_pts_r(h6i, c) for c in "ABCDEFGHIJKLMNO"])
pts6_tm_all = np.vstack([_pts_r(h6i, c) for c in "PQRSTUVWXY"])
c6_tj, c6_tm = pts6_tj_all.mean(0), pts6_tm_all.mean(0)
R_ixh = rot_from_vecs(c6_tm - c6_tj, [0.0, 1.0, 0.0])
all6_rot = (np.vstack([pts6_tj_all, pts6_tm_all]) - c6_tj) @ R_ixh.T
off6 = np.array([-all6_rot[:, 0].mean(), 2.6 - all6_rot[:, 1].min(), -all6_rot[:, 2].mean()])


def _xform6(ch_list):
    return np.vstack([((_pts_r(h6i, c) - c6_tj) @ R_ixh.T) + off6 for c in ch_list])


def _anchor6(ch_n):
    return (((_pts_r(h6i, ch_n, 575, 610) - c6_tj) @ R_ixh.T) + off6).mean(0)


# AlphaFold Q9KN45 (V. cholerae TssM): lower periplasmic stalk (476..635), 3x TM (12..74, 453..475), Cyto_N (85..448)
m_peri_low = _pts_r(hm_af, "A", 476, 635)
R_mp = rot_from_vecs(_pts_r(hm_af, "A", 476, 510).mean(0) - _pts_r(hm_af, "A", 600, 635).mean(0), [0.0, 1.0, 0.0])
m_peri_y = (m_peri_low - m_peri_low.mean(0)) @ R_mp.T
m_peri_y[:, 1] *= 9.8 / max(m_peri_y[:, 1].max() - m_peri_y[:, 1].min(), 1e-3)

m_tm = np.vstack([_pts_r(hm_af, "A", 12, 74), _pts_r(hm_af, "A", 453, 475)])
_, _, vt_mtm = np.linalg.svd(m_tm - m_tm.mean(0))
m_tm_y = (m_tm - m_tm.mean(0)) @ rot_from_vecs(vt_mtm[0], [0.0, 1.0, 0.0]).T
m_tm_y[:, 1] = 27.5 + (m_tm_y[:, 1] - m_tm_y[:, 1].min()) * (6.2 / max(m_tm_y[:, 1].max() - m_tm_y[:, 1].min(), 1e-3))

m_cyto_raw = _pts_r(hm_af, "A", 85, 448)
m_cyto_y = m_cyto_raw - m_cyto_raw.mean(0)
m_cyto_y[:, 1] += 36.8

# AlphaFold Q9KN50 (V. cholerae TssL): IM TM (215..245) + cytoplasmic hook (30..195)
l_tm_raw = _pts_r(hl_af, "A", 215, 245)
_, _, vt_ltm = np.linalg.svd(l_tm_raw - l_tm_raw.mean(0))
l_tm_y = (l_tm_raw - l_tm_raw.mean(0)) @ rot_from_vecs(vt_ltm[0], [0.0, 1.0, 0.0]).T
l_tm_y[:, 1] = 27.5 + (l_tm_y[:, 1] - l_tm_y[:, 1].min()) * (6.0 / max(l_tm_y[:, 1].max() - l_tm_y[:, 1].min(), 1e-3))

l_cy_raw = _pts_r(hl_af, "A", 30, 195)
l_cy_y = l_cy_raw - l_cy_raw.mean(0)
l_cy_y[:, 1] += 36.2


def _build_tssM_ext(anc, is_inner):
    ang = math.atan2(anc[2], anc[0])
    ca, sa = math.cos(ang), math.sin(ang)
    R_ang = np.array([[ca, 0, -sa], [0, 1, 0], [sa, 0, ca]])
    rad_m = 6.0 if is_inner else 8.2
    pl = (m_peri_y @ R_ang.T) + np.array([0.5 * (anc[0] + rad_m * ca), 22.8, 0.5 * (anc[2] + rad_m * sa)])
    tm_c = (m_tm_y @ R_ang.T) + np.array([rad_m * ca, 0.0, rad_m * sa])
    rad_cy = 5.4 if is_inner else 8.4
    y_sh = +0.8 if is_inner else -0.6
    cy_c = (m_cyto_y @ R_ang.T) + np.array([rad_cy * ca, y_sh, rad_cy * sa])
    return np.vstack([pl, tm_c, cy_c])


def _build_tssL_copy(ang_rad):
    ca, sa = math.cos(ang_rad), math.sin(ang_rad)
    R_ang = np.array([[ca, 0, -sa], [0, 1, 0], [sa, 0, ca]])
    lt = (l_tm_y @ R_ang.T) + np.array([9.5 * ca, 0.0, 9.5 * sa])
    lc = (l_cy_y @ R_ang.T) + np.array([9.6 * ca, 0.0, 9.6 * sa])
    return np.vstack([lt, lc])


# Full C5 TssJ15L10M10 (all 15 TssJ + all 10 TssM + all 10 TssL)
pts_full_tj = _xform6("ABCDEFGHIJKLMNO")
pts_full_tm = np.vstack(
    [_xform6("PQRSTUVWXY")]
    + [_build_tssM_ext(_anchor6(c), True) for c in "PQRST"]
    + [_build_tssM_ext(_anchor6(c), False) for c in "UVWXY"]
)
pts_full_tl = np.vstack([_build_tssL_copy(2.0 * math.pi * k / 10.0 + math.radians(18.0)) for k in range(10)])

# Exact 1/5 C5 asymmetric protomer TssJ3-L2-M2: chains (C, H, M) + (R, W) + 2 TssL (-36 deg, 0 deg? Use R=-4.9 deg, W=-38.8 deg -> TssL at -54 & -18 deg)
pts_prot_tj = _xform6("CHM")
pts_prot_tm = np.vstack([_xform6("RW"), _build_tssM_ext(_anchor6("R"), True), _build_tssM_ext(_anchor6("W"), False)])
pts_prot_tl = np.vstack([_build_tssL_copy(math.radians(-54.0)), _build_tssL_copy(math.radians(-18.0))])

# Single transmembrane monomer/subcomplex (1 TssM + 1 TssJ + 1 TssL) centered laterally at (0, y, 0) for Pool_TssJLM_Membrane
pts_mono_m_raw = np.vstack([_xform6("R"), _build_tssM_ext(_anchor6("R"), True)])
mono_cx = float(pts_mono_m_raw[:, 0].mean())
mono_cz = float(pts_mono_m_raw[:, 2].mean())
pts_mono_tm = pts_mono_m_raw - np.array([mono_cx, 0.0, mono_cz])
pts_mono_tj = _xform6("C") - np.array([mono_cx, 0.0, mono_cz])
pts_mono_tl = _build_tssL_copy(math.radians(-18.0)) - np.array([mono_cx, 0.0, mono_cz])

# AlphaFold Q6F913 (TagX-like PG Hydrolase): IM TM (1..40) at y=[27.5..33.5] + linker + VanY catalytic head (130..287) at PG y=17.5
tx_tm = _pts_r(htx_af, "A", 1, 40)
_, _, vt_tx = np.linalg.svd(tx_tm - tx_tm.mean(0))
tx_tm_y = (tx_tm - tx_tm.mean(0)) @ rot_from_vecs(vt_tx[0], [0.0, 1.0, 0.0]).T
tx_tm_y[:, 1] = 27.5 + (tx_tm_y[:, 1] - tx_tm_y[:, 1].min()) * (6.0 / max(tx_tm_y[:, 1].max() - tx_tm_y[:, 1].min(), 1e-3))

tx_cat = _pts_r(htx_af, "A", 130, 287)
R_txc = rot_from_vecs(_pts_r(htx_af, "A", 130, 155).mean(0) - _pts_r(htx_af, "A", 240, 287).mean(0), [0.0, 1.0, 0.0])
tx_cat_y = (tx_cat - tx_cat.mean(0)) @ R_txc.T
tx_cat_y[:, 1] += 17.5

tx_link = []
for t in np.linspace(0.0, 1.0, 18):
    p_t = np.array([1.2 * math.sin(t * math.pi), 27.5 - t * 8.3, 0.6 * math.cos(t * math.pi)])
    for dx, dz in ((0, 0), (0.35, 0), (-0.35, 0), (0, 0.35), (0, -0.35)):
        tx_link.append(p_t + np.array([dx, 0.0, dz]))
pts_tagx = np.vstack([tx_tm_y, tx_cat_y, np.array(tx_link)])
pts_tagx[:, 0] -= pts_tagx[:, 0].mean()
pts_tagx[:, 2] -= pts_tagx[:, 2].mean()

mat_tj_pool = make_depth_cued_mat("Mat_Pool_TssJ", "#DB2777", is_pool=True, fade_start=105.0, fade_end=245.0, roughness=0.30, metallic=0.0, coat=0.16, emission=0.0)
mat_tj_act = make_depth_cued_mat("Mat_Active_TssJ", "#F472B6", is_pool=False, roughness=0.28, metallic=0.0, coat=0.18, emission=0.0)
mat_mc_pool = make_depth_cued_mat("Mat_Pool_TssJLM", "#C026D3", is_pool=True, fade_start=105.0, fade_end=245.0, roughness=0.28, metallic=0.0, coat=0.18, emission=0.14, fluor_mode="tssjlm")
mat_mc_act = make_depth_cued_mat("Mat_Active_TssJLM", "#E040FB", is_pool=False, roughness=0.28, metallic=0.0, coat=0.18, emission=0.45, fluor_mode="tssjlm")
mat_tl_pool = make_depth_cued_mat("Mat_Pool_TssL", "#7C3AED", is_pool=True, fade_start=105.0, fade_end=245.0, roughness=0.32, metallic=0.0, coat=0.16, emission=0.0)
mat_tl_act = make_depth_cued_mat("Mat_Active_TssL", "#8B5CF6", is_pool=False, roughness=0.30, metallic=0.0, coat=0.18, emission=0.0)
mat_tx_pool = make_depth_cued_mat("Mat_Pool_TagX", "#0D9488", is_pool=True, fade_start=105.0, fade_end=245.0, roughness=0.28, metallic=0.0, coat=0.18, emission=0.0)
mat_tx_act = make_depth_cued_mat("Mat_Active_TagX", "#14B8A6", is_pool=False, roughness=0.26, metallic=0.0, coat=0.20, emission=0.0)

obj_tssjlm = _join_objs([
    bake_point_cloud_surface("_MC_M_Full", pts_full_tm, radius_nm=0.56, voxel_nm=0.30, target_faces=1400, mat=mat_mc_act),
    bake_point_cloud_surface("_MC_J_Full", pts_full_tj, radius_nm=0.50, voxel_nm=0.28, target_faces=480, mat=mat_tj_act),
    bake_point_cloud_surface("_MC_L_Full", pts_full_tl, radius_nm=0.54, voxel_nm=0.30, target_faces=620, mat=mat_tl_act),
], "Mol_Membrane_TssJLM")
metrics["tssjlm"] = {
    "mw_kda": 1710.0,
    "stoichiometry": "TssJ15-TssL10-TssM10",
    "span_nm": [round(float(x), 2) for x in obj_tssjlm.dimensions],
    "y_range_nm": [round(float(np.vstack([pts_full_tj, pts_full_tm, pts_full_tl])[:, 1].min()), 2), round(float(np.vstack([pts_full_tj, pts_full_tm, pts_full_tl])[:, 1].max()), 2)],
}

obj_tssjlm_prot = _join_objs([
    bake_point_cloud_surface("_MCP_M_Pool", pts_prot_tm, radius_nm=0.58, voxel_nm=0.34, target_faces=240, mat=mat_mc_pool),
    bake_point_cloud_surface("_MCP_J_Pool", pts_prot_tj, radius_nm=0.54, voxel_nm=0.32, target_faces=85, mat=mat_tj_pool),
    bake_point_cloud_surface("_MCP_L_Pool", pts_prot_tl, radius_nm=0.56, voxel_nm=0.34, target_faces=110, mat=mat_tl_pool),
], "Mol_TssJLM_Protomer")
obj_tssjlm_prot_act = _join_objs([
    bake_point_cloud_surface("_MCP_M_Act", pts_prot_tm, radius_nm=0.54, voxel_nm=0.26, target_faces=680, mat=mat_mc_act),
    bake_point_cloud_surface("_MCP_J_Act", pts_prot_tj, radius_nm=0.48, voxel_nm=0.25, target_faces=220, mat=mat_tj_act),
    bake_point_cloud_surface("_MCP_L_Act", pts_prot_tl, radius_nm=0.52, voxel_nm=0.28, target_faces=260, mat=mat_tl_act),
], "Mol_Active_TssJLM_Protomer")
metrics["tssjlm_protomer"] = {"mw_kda": 342.0, "span_nm": [round(float(x), 2) for x in obj_tssjlm_prot.dimensions]}

obj_tssjlm_mono = _join_objs([
    bake_point_cloud_surface("_MCM_M_Pool", pts_mono_tm, radius_nm=0.56, voxel_nm=0.30, target_faces=160, mat=mat_mc_pool),
    bake_point_cloud_surface("_MCM_J_Pool", pts_mono_tj, radius_nm=0.52, voxel_nm=0.30, target_faces=50, mat=mat_tj_pool),
    bake_point_cloud_surface("_MCM_L_Pool", pts_mono_tl, radius_nm=0.54, voxel_nm=0.30, target_faces=70, mat=mat_tl_pool),
], "Mol_TssJLM_Monomer")
metrics["tssjlm_monomer"] = {"mw_kda": 130.0, "span_nm": [round(float(x), 2) for x in obj_tssjlm_mono.dimensions]}

obj_tagx = bake_point_cloud_surface("Mol_TagX", pts_tagx, radius_nm=0.52, voxel_nm=0.28, target_faces=340, mat=mat_tx_pool)
obj_tagx_act = bake_point_cloud_surface("Mol_Active_TagX", pts_tagx, radius_nm=0.46, voxel_nm=0.22, target_faces=960, mat=mat_tx_act)
metrics["tagx"] = {
    "mw_kda": 33.8,
    "source": "AlphaFold Q6F913 (Acinetobacter TagX-like VanY/M15C PG endopeptidase)",
    "span_nm": [round(float(x), 2) for x in obj_tagx_act.dimensions],
    "y_range_nm": [round(float(pts_tagx[:, 1].min()), 2), round(float(pts_tagx[:, 1].max()), 2)],
}

# =========================================================================
# 3. 6GIY (C6 Baseplate Wedges): docked directly on TssJLM at y_local in [35.0, 53.2] nm!
# =========================================================================
_, _, _, ch6g = load_cif_detailed("6giy")
pts6g_f = np.vstack([pts_arr(v) for (la, aa, e), v in ch6g.items() if e == "1"])
pts6g_g = np.vstack([pts_arr(v) for (la, aa, e), v in ch6g.items() if e == "2"])
pts6g_k = np.vstack([pts_arr(v) for (la, aa, e), v in ch6g.items() if e == "3"])
c_fg = 0.5 * (pts6g_f.mean(axis=0) + pts6g_g.mean(axis=0))
c_k = pts6g_k.mean(axis=0)
pts6g_all = np.vstack([pts6g_f, pts6g_g, pts6g_k])
R_6g = rot_from_vecs(c_fg - c_k, [0.0, 1.0, 0.0])
wedge_rot = (pts6g_all - pts6g_all.mean(axis=0)) @ R_6g.T
xz = wedge_rot[:, [0, 2]]
_, _, vtx = np.linalg.svd(xz, full_matrices=False)
ang_xz = math.atan2(vtx[0, 1], vtx[0, 0])
c_a, s_a = math.cos(-ang_xz), math.sin(-ang_xz)
Rz = np.array([[c_a, 0, -s_a], [0, 1, 0], [s_a, 0, c_a]])
wedge_aligned = wedge_rot @ Rz.T

# Fit radially into [4.55, 17.4] nm and axially into [35.0, 53.2] nm so it clasps TssJLM & holds VgrG!
w_r_span = wedge_aligned[:, 0].max() - wedge_aligned[:, 0].min()
if w_r_span > 12.6:
    wedge_aligned[:, 0] *= (12.6 / w_r_span)
shift_x = 17.3 - wedge_aligned[:, 0].max()
if wedge_aligned[:, 0].min() + shift_x < 4.55:
    shift_x = 4.55 - wedge_aligned[:, 0].min()
wedge_placed = wedge_aligned + np.array([shift_x, 0.0, 0.0])
y_lo_w, y_hi_w = wedge_placed[:, 1].min(), wedge_placed[:, 1].max()
wedge_placed[:, 1] = 35.0 + (wedge_placed[:, 1] - y_lo_w) * (18.2 / max(1e-3, y_hi_w - y_lo_w))

w_ang0 = np.arctan2(wedge_placed[:, 2], wedge_placed[:, 0]).mean()
cw0, sw0 = math.cos(-w_ang0), math.sin(-w_ang0)
Rw0 = np.array([[cw0, 0.0, -sw0], [0.0, 1.0, 0.0], [sw0, 0.0, cw0]])
wedge_placed = wedge_placed @ Rw0.T
ang_w = np.arctan2(wedge_placed[:, 2], wedge_placed[:, 0])
wedge_placed = wedge_placed[np.abs(ang_w) <= math.radians(27.5)]

bp_pts = []
for k in range(6):
    th = 2.0 * math.pi * k / 6.0
    Rm = np.array([[math.cos(th), 0, -math.sin(th)], [0, 1, 0], [math.sin(th), 0, math.cos(th)]])
    bp_pts.append(wedge_placed @ Rm.T)
bp_all = np.vstack(bp_pts)

# Center the single wedge mesh on its COM and export exact docked local offset for gn/build_vibrio_scene!
bp_wedge_ctr = wedge_placed.mean(axis=0)
wedge_centered = wedge_placed - bp_wedge_ctr

mat_bp_pool = make_depth_cued_mat("Mat_Pool_Baseplate", "#B08968", is_pool=True, roughness=0.38, metallic=0.0, coat=0.10)
mat_bp_act = make_depth_cued_mat("Mat_Active_Baseplate", "#B08968", is_pool=False, roughness=0.38, metallic=0.0, coat=0.10)
obj_bp = bake_point_cloud_surface("Mol_Baseplate_TssEFGK", bp_all, radius_nm=0.62, voxel_nm=0.36, target_faces=1200, mat=mat_bp_act)
obj_bp_wedge = bake_point_cloud_surface("Mol_Baseplate_Wedge", wedge_centered, radius_nm=0.60, voxel_nm=0.32, target_faces=340, mat=mat_bp_pool)
obj_bp_wedge_act = bake_point_cloud_surface("Mol_Active_Baseplate_Wedge", wedge_centered, radius_nm=0.56, voxel_nm=0.26, target_faces=720, mat=mat_bp_act)

metrics["baseplate"] = {
    "mw_kda": 2840.0,
    "span_nm": [round(float(x), 2) for x in obj_bp.dimensions],
    "y_range_docked_nm": [round(float(wedge_placed[:, 1].min()), 2), round(float(wedge_placed[:, 1].max()), 2)],
    "bp_wedge_dock_local": [round(float(c), 4) for c in bp_wedge_ctr],
}
metrics["baseplate_wedge"] = {"mw_kda": 473.3, "span_nm": [round(float(x), 2) for x in obj_bp_wedge.dimensions]}

# =========================================================================
# 4. 4MTK (VgrG1 Trimer) + 4JIV (PAAR Tip): Centered Inside Baseplate y in [32.0, 53.0] nm!
# =========================================================================
_, _, _, ch4m = load_cif_detailed("4mtk")
_, _, _, ch4j = load_cif_detailed("4jiv")
v4m_abc = np.vstack([pts_arr(ch4m[(c, c, "1")]) for c in ("A", "B", "C")])
v4m_0 = v4m_abc - v4m_abc.mean(axis=0)
_, _, vt_m = np.linalg.svd(v4m_0, full_matrices=False)
ax_m = vt_m[0]
pr_m = v4m_0 @ ax_m
r_neg = np.linalg.norm(v4m_0[pr_m < np.percentile(pr_m, 20)] - np.outer(pr_m[pr_m < np.percentile(pr_m, 20)], ax_m), axis=1).mean()
r_pos = np.linalg.norm(v4m_0[pr_m > np.percentile(pr_m, 80)] - np.outer(pr_m[pr_m > np.percentile(pr_m, 80)], ax_m), axis=1).mean()
if r_pos > r_neg:
    ax_m = -ax_m
R_4m = rot_from_vecs(ax_m, [0.0, -1.0, 0.0])
v4m_y = v4m_0 @ R_4m.T
v4m_y[:, 0] -= v4m_y[:, 0].mean()
v4m_y[:, 2] -= v4m_y[:, 2].mean()

j_gp5 = np.vstack([pts_arr(ch4j[k]) for k in ch4j if k[2] == "1"])
j_paar = pts_arr(ch4j[("D", "D", "2")])
R_4j = rot_from_vecs(j_paar.mean(axis=0) - j_gp5.mean(axis=0), [0.0, -1.0, 0.0])
paar_y = (j_paar - j_paar.mean(axis=0)) @ R_4j.T
paar_y[:, 0] -= paar_y[:, 0].mean()
paar_y[:, 2] -= paar_y[:, 2].mean()

# Stack PAAR flush at bottom of VgrG and place top of VgrG at Y_BASE_SHEATH_HCP = 53.0 nm!
v4m_y[:, 1] += 53.0 - v4m_y[:, 1].max()
paar_y[:, 1] += (v4m_y[:, 1].min() - 0.3) - paar_y[:, 1].max()
vgrg_all = np.vstack([v4m_y, paar_y])
vgrg_dock_y = float(vgrg_all[:, 1].mean())
v4m_centered = v4m_y - np.array([0.0, vgrg_dock_y, 0.0])
paar_centered = paar_y - np.array([0.0, vgrg_dock_y, 0.0])

mat_vgrg_pool = make_depth_cued_mat("Mat_Pool_VgrG", "#FACC15", is_pool=True, roughness=0.28, coat=0.15, emission=0.0)
mat_paar_pool = make_depth_cued_mat("Mat_Pool_PAAR", "#FDE047", is_pool=True, roughness=0.25, metallic=0.0, emission=0.0)
mat_vgrg_act = make_depth_cued_mat("Mat_Active_VgrG", "#FACC15", is_pool=False, roughness=0.28, coat=0.15, emission=0.0)
mat_paar_act = make_depth_cued_mat("Mat_Active_PAAR", "#FDE047", is_pool=False, roughness=0.25, metallic=0.0, emission=0.0)

obj_vgrg = bake_point_cloud_surface("Mol_VgrG_Part", v4m_centered, radius_nm=0.56, voxel_nm=0.30, target_faces=380, mat=mat_vgrg_pool)
obj_paar = bake_point_cloud_surface("Mol_PAAR_Part", paar_centered, radius_nm=0.50, voxel_nm=0.28, target_faces=140, mat=mat_paar_pool)
bpy.ops.object.select_all(action="DESELECT")
obj_vgrg.select_set(True)
obj_paar.select_set(True)
bpy.context.view_layer.objects.active = obj_vgrg
bpy.ops.object.join()
obj_vgrg.name = "Mol_VgrG_PAAR"
obj_vgrg.data.name = "Mol_VgrG_PAAR_Mesh"

obj_vgrg_act = bake_point_cloud_surface("Mol_Act_VgrG_Part", v4m_centered, radius_nm=0.52, voxel_nm=0.24, target_faces=820, mat=mat_vgrg_act)
obj_paar_act = bake_point_cloud_surface("Mol_Act_PAAR_Part", paar_centered, radius_nm=0.48, voxel_nm=0.22, target_faces=280, mat=mat_paar_act)
bpy.ops.object.select_all(action="DESELECT")
obj_vgrg_act.select_set(True)
obj_paar_act.select_set(True)
bpy.context.view_layer.objects.active = obj_vgrg_act
bpy.ops.object.join()
obj_vgrg_act.name = "Mol_Active_VgrG_PAAR"
obj_vgrg_act.data.name = "Mol_Active_VgrG_PAAR_Mesh"

metrics["vgrg_paar"] = {
    "mw_kda": 225.4,
    "span_nm": [round(float(x), 2) for x in obj_vgrg.dimensions],
    "vgrg_dock_y": round(vgrg_dock_y, 4),
    "y_base_sheath_hcp": 53.0,
    "y_range_docked_nm": [round(float(vgrg_all[:, 1].min()), 2), round(float(vgrg_all[:, 1].max()), 2)],
}

# =========================================================================
# 5. ClpV Hexamer (6DJU + 6x 4UQX) & TssA Cap (6HS5)
# =========================================================================
_, _, _, ch6d = load_cif_detailed("6dju")
_, _, _, ch4u = load_cif_detailed("4uqx")
clpb_pts = np.vstack([pts_arr(v) for (la, aa, e), v in ch6d.items() if e == "1"])
c_clpb = clpb_pts.mean(axis=0)
_, _, vt_d = np.linalg.svd(clpb_pts - c_clpb, full_matrices=False)
R_clpv = rot_from_vecs(vt_d[2], [0.0, 1.0, 0.0])
clpv_y = (clpb_pts - c_clpb) @ R_clpv.T
u_4u = pts_arr(ch4u[("A", "A", "1")])
u_4u_0 = (u_4u - u_4u.mean(axis=0)) * 0.85
ndoms = []
for k in range(6):
    th = 2.0 * math.pi * k / 6.0
    Rm = np.array([[math.cos(th), 0, -math.sin(th)], [0, 1, 0], [math.sin(th), 0, math.cos(th)]])
    ndoms.append((u_4u_0 @ Rm.T) + np.array([5.8 * math.cos(th), 3.6, 5.8 * math.sin(th)]))
clpv_full = np.vstack([clpv_y] + ndoms)
clpv_full -= clpv_full.mean(axis=0)
mat_clpv_pool = make_depth_cued_mat("Mat_Pool_ClpV", "#EF4444", is_pool=True, roughness=0.28, metallic=0.0, emission=0.18, fluor_mode="clpv", coat=0.18)
mat_clpv_act = make_depth_cued_mat("Mat_Active_ClpV", "#EF4444", is_pool=False, roughness=0.28, metallic=0.0, emission=0.55, fluor_mode="clpv", coat=0.18)
obj_clpv = bake_point_cloud_surface("Mol_ClpV_Hexamer", clpv_full, radius_nm=0.62, voxel_nm=0.34, target_faces=520, mat=mat_clpv_pool)
obj_clpv_act = bake_point_cloud_surface("Mol_Active_ClpV_Hexamer", clpv_full, radius_nm=0.56, voxel_nm=0.26, target_faces=1200, mat=mat_clpv_act)
metrics["clpv"] = {"mw_kda": 570.0, "span_nm": [round(float(x), 2) for x in obj_clpv.dimensions]}

_, _, _, ch6h = load_cif_detailed("6hs5")
tssa_au = pts_arr(list(ch6h.values())[0])
tssa_centered = tssa_au - tssa_au.mean(axis=0)
tssa_pts = []
for k in range(6):
    th = 2.0 * math.pi * k / 6.0
    Rm = np.array([[math.cos(th), 0, -math.sin(th)], [0, 1, 0], [math.sin(th), 0, math.cos(th)]])
    tssa_pts.append((tssa_centered @ Rm.T) + np.array([11.8 * math.cos(th), 0.0, 11.8 * math.sin(th)]))
    tssa_pts.append((tssa_centered * 0.70 @ Rm.T) + np.array([7.2 * math.cos(th + 0.25), 0.0, 7.2 * math.sin(th + 0.25)]))
tssa_all = np.vstack(tssa_pts)
tssa_all -= tssa_all.mean(axis=0)
mat_tssa_pool = make_depth_cued_mat("Mat_Pool_TssA", "#FF6B00", is_pool=True, roughness=0.28, emission=0.0, coat=0.16)
mat_tssa_act = make_depth_cued_mat("Mat_Active_TssA", "#FF6B00", is_pool=False, roughness=0.28, emission=0.0, coat=0.16)
obj_tssa = bake_point_cloud_surface("Mol_TssA_Cap", tssa_all, radius_nm=0.78, voxel_nm=0.38, target_faces=560, mat=mat_tssa_pool)
obj_tssa_act = bake_point_cloud_surface("Mol_Active_TssA_Cap", tssa_all, radius_nm=0.68, voxel_nm=0.28, target_faces=1100, mat=mat_tssa_act)
metrics["tssa"] = {"mw_kda": 370.0, "span_nm": [round(float(x), 2) for x in obj_tssa.dimensions]}

# =========================================================================
# 6. 4YBB (70S Ribosome): Sub-1 nm Cryo-EM Resolution (~2,100 faces) w/ >100 nm Dithered Depth Fade
# =========================================================================
_, _, asm1_4y, ch4y = load_cif_detailed("4ybb")
pts_30s, pts_50s = [], []
for (la, aa, ent), v in ch4y.items():
    if la not in asm1_4y:
        continue
    arr = pts_arr(v)
    (pts_30s if 1 <= int(ent) <= 21 else pts_50s).append(arr)
all_30 = np.vstack(pts_30s)
all_50 = np.vstack(pts_50s)
ctr_70 = np.vstack([all_30, all_50]).mean(axis=0)
all_30 -= ctr_70
all_50 -= ctr_70

mat_50s = make_depth_cued_mat("Mat_Pool_Ribo_50S", "#7C879B", is_pool=True, fade_start=100.0, fade_end=225.0, roughness=0.45, subsurface=0.06)
mat_30s = make_depth_cued_mat("Mat_Pool_Ribo_30S", "#A6B1C4", is_pool=True, fade_start=100.0, fade_end=225.0, roughness=0.43, subsurface=0.06)
obj_50s = bake_point_cloud_surface("Mol_Ribo_50S", all_50, radius_nm=0.80, voxel_nm=0.36, target_faces=1320, mat=mat_50s)
obj_30s = bake_point_cloud_surface("Mol_Ribo_30S", all_30, radius_nm=0.80, voxel_nm=0.36, target_faces=780, mat=mat_30s)
bpy.ops.object.select_all(action="DESELECT")
obj_50s.select_set(True)
obj_30s.select_set(True)
bpy.context.view_layer.objects.active = obj_50s
bpy.ops.object.join()
obj_50s.name = "Mol_Ribosome_70S"
obj_50s.data.name = "Mol_Ribosome_70S_Mesh"
metrics["ribosome_70s"] = {"mw_kda": 2300.0, "span_nm": [round(float(x), 2) for x in obj_50s.dimensions]}

# =========================================================================
# 7. Detailed Envelope Proteins: Hollow OmpU Trimeric Beta-Barrel, Lipid-A+LPS, IM Transporter, F1Fo ATP Synthase
# =========================================================================
def add_hollow_barrel_y(bm, cx, cz, y0, y1, r_in, r_out, n_seg=12):
    o0, o1, i0, i1 = [], [], [], []
    for k in range(n_seg):
        a = 2.0 * math.pi * k / n_seg
        ca, sa = math.cos(a), math.sin(a)
        o0.append(bm.verts.new((cx + r_out * ca, y0, cz + r_out * sa)))
        o1.append(bm.verts.new((cx + r_out * ca, y1, cz + r_out * sa)))
        i0.append(bm.verts.new((cx + r_in * ca, y0, cz + r_in * sa)))
        i1.append(bm.verts.new((cx + r_in * ca, y1, cz + r_in * sa)))
    for k in range(n_seg):
        k1 = (k + 1) % n_seg
        bm.faces.new((o0[k], o0[k1], o1[k1], o1[k]))
        bm.faces.new((i0[k1], i0[k], i1[k], i1[k1]))
        bm.faces.new((i0[k], i0[k1], o0[k1], o0[k]))
        bm.faces.new((o1[k], o1[k1], i1[k1], i1[k]))


bm_omp = bmesh.new()
for k in range(3):
    a = 2.0 * math.pi * k / 3.0
    add_hollow_barrel_y(bm_omp, 2.25 * math.cos(a), 2.25 * math.sin(a), -3.9, +3.9, r_in=1.0, r_out=2.05, n_seg=12)
bmesh.ops.recalc_face_normals(bm_omp, faces=bm_omp.faces)
for f in bm_omp.faces:
    f.smooth = True
m_omp = bpy.data.meshes.new("Mol_OmpU_Trimer_Mesh")
bm_omp.to_mesh(m_omp)
bm_omp.free()
m_omp.materials.append(make_depth_cued_mat("Mat_PDB_OmpU_Porin", "#6488A8", is_pool=False, roughness=0.30, coat=0.18, color_mix_depth=0.20))
o_omp = bpy.data.objects.new("Mol_OmpU_Trimer", m_omp)
scene.collection.objects.link(o_omp)

bm_lps = bmesh.new()
n_seg = 6
n_rad = 5
rings = []
u_tip_vals = []
for i in range(n_seg + 1):
    t = i / n_seg
    yy = t * 21.0
    wx = 1.65 * math.sin(t * math.pi * 1.45) if t > 0.1 else 0.0
    wz = 1.15 * (1.0 - math.cos(t * math.pi * 1.15)) if t > 0.1 else 0.0
    rad = 1.15 if i == 0 else (0.78 if i == 1 else (0.62 - 0.18 * t))
    ring_v = []
    for k in range(n_rad):
        ang = 2.0 * math.pi * k / n_rad
        ring_v.append(bm_lps.verts.new((wx + rad * math.cos(ang), yy, wz + rad * math.sin(ang))))
        u_tip_vals.append(t)
    rings.append(ring_v)
for i in range(n_seg):
    ra, rb = rings[i], rings[i + 1]
    for k in range(n_rad):
        k1 = (k + 1) % n_rad
        bm_lps.faces.new((ra[k], ra[k1], rb[k1], rb[k]))
bm_lps.faces.new(rings[-1])
bm_lps.faces.new(list(reversed(rings[0])))
bmesh.ops.recalc_face_normals(bm_lps, faces=bm_lps.faces)
for f in bm_lps.faces:
    f.smooth = True
m_lps = bpy.data.meshes.new("Mol_LPS_Chain_Mesh")
bm_lps.to_mesh(m_lps)
bm_lps.free()
at_tip = m_lps.attributes.new("u_tip", "FLOAT", "POINT")
at_tip.data.foreach_set("value", np.asarray(u_tip_vals, dtype=np.float32))
m_lps.materials.append(make_depth_cued_mat("Mat_PDB_LPS_Chain", "#94A3B8", is_pool=False, roughness=0.40, subsurface=0.10, color_mix_depth=0.20))
o_lps = bpy.data.objects.new("Mol_LPS_Chain", m_lps)
scene.collection.objects.link(o_lps)

# IM Integral Alpha-Helical Transporter Bundle (spanned across y in [-3.4, +3.4] nm)
bm_tr = bmesh.new()
for k in range(4):
    a = 2.0 * math.pi * k / 4.0 + 0.3
    m = Matrix.Translation((1.35 * math.cos(a), 0.0, 1.35 * math.sin(a))) @ Matrix.Rotation(math.pi * 0.5, 4, "X")
    bmesh.ops.create_cone(bm_tr, cap_ends=True, cap_tris=False, segments=8, radius1=0.95, radius2=1.05, depth=6.8, matrix=m)
bmesh.ops.recalc_face_normals(bm_tr, faces=bm_tr.faces)
for f in bm_tr.faces:
    f.smooth = True
m_tr = bpy.data.meshes.new("Mol_IM_Transporter_Mesh")
bm_tr.to_mesh(m_tr)
bm_tr.free()
m_tr.materials.append(make_depth_cued_mat("Mat_Pool_IM_Transporter", "#FB7185", is_pool=True, fade_start=110.0, fade_end=265.0, roughness=0.36, coat=0.12))
o_tr = bpy.data.objects.new("Mol_IM_Transporter", m_tr)
scene.collection.objects.link(o_tr)

# F1Fo ATP Synthase: Fo c-ring in IM ([-3.0, +3.0]) + gamma stalk ([3.0, 8.2]) + b2 peripheral stalk + F1 alpha3-beta3 hexamer ([8.0, 14.2])
bm_atp = bmesh.new()
m_fo = Matrix.Translation((0.0, 0.0, 0.0)) @ Matrix.Rotation(math.pi * 0.5, 4, "X")
bmesh.ops.create_cone(bm_atp, cap_ends=True, cap_tris=False, segments=14, radius1=2.7, radius2=2.7, depth=6.2, matrix=m_fo)
m_st = Matrix.Translation((0.0, 5.6, 0.0)) @ Matrix.Rotation(math.pi * 0.5, 4, "X")
bmesh.ops.create_cone(bm_atp, cap_ends=True, cap_tris=False, segments=8, radius1=1.05, radius2=0.85, depth=5.6, matrix=m_st)
m_b2 = Matrix.Translation((3.6, 4.5, 0.0)) @ Matrix.Rotation(math.radians(-12.0), 4, "Z") @ Matrix.Rotation(math.pi * 0.5, 4, "X")
bmesh.ops.create_cone(bm_atp, cap_ends=True, cap_tris=False, segments=6, radius1=0.65, radius2=0.55, depth=13.5, matrix=m_b2)
for k in range(6):
    a = 2.0 * math.pi * k / 6.0
    m_lob = Matrix.Translation((2.8 * math.cos(a), 11.2, 2.8 * math.sin(a))) @ Matrix.Rotation(math.pi * 0.5, 4, "X")
    bmesh.ops.create_cone(bm_atp, cap_ends=True, cap_tris=False, segments=8, radius1=1.85, radius2=1.45, depth=6.0, matrix=m_lob)
bmesh.ops.recalc_face_normals(bm_atp, faces=bm_atp.faces)
for f in bm_atp.faces:
    f.smooth = True
m_atp = bpy.data.meshes.new("Mol_ATP_Synthase_F1Fo_Mesh")
bm_atp.to_mesh(m_atp)
bm_atp.free()
m_atp.materials.append(make_depth_cued_mat("Mat_Pool_ATP_Synthase", "#FBBF24", is_pool=True, fade_start=110.0, fade_end=265.0, roughness=0.30, coat=0.16, emission=0.0))
o_atp = bpy.data.objects.new("Mol_ATP_Synthase_F1Fo", m_atp)
scene.collection.objects.link(o_atp)

metrics["face_counts"] = {o.name: len(o.data.polygons) for o in bpy.data.objects}
with open(OUT_JSON, "w") as f:
    json.dump(metrics, f, indent=2)
bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
print("SAVED pdb_templates.blend:", json.dumps(metrics, indent=2))
