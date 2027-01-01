# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Render top-left 3D Structural Model tiles (Tile 0) matching v4 fluorescence coordinates.

Opens T6SS_Animation.blend read-only at locked cutaway (frame 3100), keeps only the faint
semi-transparent distal Inner_Plasma_Membrane and Cytoplasmic_Lining (Y >= 0, visible_shadow=False),
illuminates active T6SS assemblies with a uniform parallel SUN rig + Y-depth attenuation, and writes
frame_#####.png directly at native Tile 0 resolution (640x540 for 1080p, 1280x1080 for 4K).
"""

import argparse
import json
import math
import os
import random
import sys
import time

import bpy
import mathutils
import numpy as np

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_SCRIPTS_DIR)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import simulate_fluor_physics as sfp

FOV_X_NM = 2795.0
CAM_CX = float(sfp.CAM_CX)  # -20.0
CAM_CZ = float(sfp.CAM_CZ)  # +20.0

RISE_EXT = 3.78
RISE_CON = 2.18
R_EXT_NM = 7.318
R_CON_NM = 9.155
Y_BASE = 53.0
Q_TILT_CON = mathutils.Quaternion((0.94719, -0.24232, -0.11437, 0.17616)).normalized()

COLOR_MAP_HEX = {
    "TssB": "#18E848",
    "TssB_Dark": "#097A24",
    "ClpV": "#FF1E2D",
    "TssG": "#FF7A00",
    "TssM": "#E022FF",
    "TssJLM_Sub": "#8E11AB",
    "TssA": "#00E8FF",
}


def _hex_to_lin_rgb(hex_str: str) -> tuple[float, float, float]:
    h = hex_str.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals)


def _parse_gpu_indices(spec: str | int | None, n_gpus: int) -> list[int] | None:
    if n_gpus <= 0 or spec is None:
        return None
    raw = str(spec).strip().lower()
    if not raw or raw == "all":
        return None
    out: list[int] = []
    seen: set[int] = set()
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        idx = int(tok) % n_gpus
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out or None


def _select_cycles_device(scene: bpy.types.Scene, gpu_index: str | int | None = None) -> tuple[str, str]:
    """Auto-select OPTIX/CUDA/HIP/ONEAPI GPU devices cleanly with optional per-worker GPU pinning."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    pref = os.environ.get("CYCLES_DEVICE_PREF", "auto").strip().lower()
    if gpu_index is None:
        gpu_index = os.environ.get("T6SS_GPU_INDEX", "all")
    if pref == "cpu":
        candidates: tuple[str, ...] = ()
    elif pref == "optix":
        candidates = ("OPTIX", "CUDA")
    elif pref == "cuda":
        candidates = ("CUDA",)
    else:
        candidates = ("OPTIX", "CUDA", "HIP", "ONEAPI")

    selected = "CPU"
    desc = "CPU"
    for backend in candidates:
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
        except Exception:
            continue
        gpu_devs = [d for d in prefs.devices if getattr(d, "type", "") == backend]
        if gpu_devs:
            sel_indices = _parse_gpu_indices(gpu_index, len(gpu_devs))
            for d in prefs.devices:
                d.use = False
            chosen = list(range(len(gpu_devs))) if sel_indices is None else sel_indices
            for idx in chosen:
                gpu_devs[idx].use = True
            selected = backend
            desc = f"{backend}[gpus={chosen}/{len(gpu_devs)}]"
            break

    if selected != "CPU":
        scene.cycles.device = "GPU"
    else:
        try:
            prefs.compute_device_type = "NONE"
            prefs.get_devices()
        except Exception:
            pass
        scene.cycles.device = "CPU"
    return selected, desc


def _make_faint_im_material() -> bpy.types.Material:
    """Semi-transparent dark depth-graded inner plasma membrane shader (Y in [0, 392.5] nm) with subtle rim."""
    mat = bpy.data.materials.new("Mat_Model3D_Faint_IM")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    pr = nt.nodes.new("ShaderNodeBsdfPrincipled")
    pr.inputs["Roughness"].default_value = 0.42
    pr.inputs["Specular IOR Level"].default_value = 0.30
    pr.inputs["Alpha"].default_value = 0.72

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep.inputs[0])

    mr_y = nt.nodes.new("ShaderNodeMapRange")
    mr_y.clamp = True
    mr_y.inputs["From Min"].default_value = 0.0
    mr_y.inputs["From Max"].default_value = 392.5
    mr_y.inputs["To Min"].default_value = 0.0
    mr_y.inputs["To Max"].default_value = 1.0
    nt.links.new(sep.outputs["Y"], mr_y.inputs["Value"])

    cr = nt.nodes.new("ShaderNodeValToRGB")
    cr.color_ramp.elements[0].position = 0.0
    cr.color_ramp.elements[0].color = (0.022, 0.030, 0.044, 1.0)
    cr.color_ramp.elements[1].position = 1.0
    cr.color_ramp.elements[1].color = (0.005, 0.007, 0.011, 1.0)
    nt.links.new(mr_y.outputs["Result"], cr.inputs["Fac"])
    nt.links.new(cr.outputs["Color"], pr.inputs["Base Color"])

    mr_rim = nt.nodes.new("ShaderNodeMapRange")
    mr_rim.clamp = True
    mr_rim.inputs["From Min"].default_value = 0.0
    mr_rim.inputs["From Max"].default_value = 12.0
    mr_rim.inputs["To Min"].default_value = 0.038
    mr_rim.inputs["To Max"].default_value = 0.0
    nt.links.new(sep.outputs["Y"], mr_rim.inputs["Value"])
    pr.inputs["Emission Color"].default_value = (0.12, 0.20, 0.30, 1.0)
    nt.links.new(mr_rim.outputs["Result"], pr.inputs["Emission Strength"])

    nt.links.new(pr.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_dark_bowl_material() -> bpy.types.Material:
    """Semi-transparent dark depth-graded matte bowl shader for Cytoplasmic_Lining (Y in [0, 386.5] nm)."""
    mat = bpy.data.materials.new("Mat_Model3D_Dark_Bowl")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    pr = nt.nodes.new("ShaderNodeBsdfPrincipled")
    pr.inputs["Roughness"].default_value = 0.74
    pr.inputs["Specular IOR Level"].default_value = 0.18
    pr.inputs["Emission Strength"].default_value = 0.0
    pr.inputs["Alpha"].default_value = 0.80

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep.inputs[0])

    mr_y = nt.nodes.new("ShaderNodeMapRange")
    mr_y.clamp = True
    mr_y.inputs["From Min"].default_value = 0.0
    mr_y.inputs["From Max"].default_value = 386.5
    mr_y.inputs["To Min"].default_value = 0.0
    mr_y.inputs["To Max"].default_value = 1.0
    nt.links.new(sep.outputs["Y"], mr_y.inputs["Value"])

    cr = nt.nodes.new("ShaderNodeValToRGB")
    cr.color_ramp.elements[0].position = 0.0
    cr.color_ramp.elements[0].color = (0.016, 0.021, 0.029, 1.0)
    cr.color_ramp.elements[1].position = 1.0
    cr.color_ramp.elements[1].color = (0.005, 0.007, 0.011, 1.0)
    nt.links.new(mr_y.outputs["Result"], cr.inputs["Fac"])
    nt.links.new(cr.outputs["Color"], pr.inputs["Base Color"])

    nt.links.new(pr.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_glow_material(name: str, hex_rgb: str, emit_core: float, emit_rim: float, roughness: float = 0.25) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    pr = nt.nodes.new("ShaderNodeBsdfPrincipled")
    lin = _hex_to_lin_rgb(hex_rgb)
    pr.inputs["Roughness"].default_value = roughness
    pr.inputs["Coat Roughness"].default_value = 0.08
    pr.inputs["Emission Color"].default_value = (*lin, 1.0)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep.inputs[0])

    mr_y = nt.nodes.new("ShaderNodeMapRange")
    mr_y.clamp = True
    mr_y.inputs["From Min"].default_value = -420.0
    mr_y.inputs["From Max"].default_value = 400.0
    mr_y.inputs["To Min"].default_value = 1.0
    mr_y.inputs["To Max"].default_value = 0.0
    nt.links.new(sep.outputs["Y"], mr_y.inputs["Value"])

    pw = nt.nodes.new("ShaderNodeMath")
    pw.operation = "POWER"
    pw.inputs[1].default_value = 2.20
    nt.links.new(mr_y.outputs["Result"], pw.inputs[0])

    mr_df = nt.nodes.new("ShaderNodeMapRange")
    mr_df.clamp = True
    mr_df.inputs["From Min"].default_value = 0.0
    mr_df.inputs["From Max"].default_value = 1.0
    mr_df.inputs["To Min"].default_value = 0.015
    mr_df.inputs["To Max"].default_value = 1.0
    nt.links.new(pw.outputs["Value"], mr_df.inputs["Value"])

    cr_base = nt.nodes.new("ShaderNodeValToRGB")
    cr_base.color_ramp.elements[0].position = 0.0
    cr_base.color_ramp.elements[0].color = (0.03 * lin[0], 0.03 * lin[1], 0.03 * lin[2], 1.0)
    cr_base.color_ramp.elements[1].position = 1.0
    cr_base.color_ramp.elements[1].color = (lin[0], lin[1], lin[2], 1.0)
    nt.links.new(pw.outputs["Value"], cr_base.inputs["Fac"])
    nt.links.new(cr_base.outputs["Color"], pr.inputs["Base Color"])

    mr_spec = nt.nodes.new("ShaderNodeMapRange")
    mr_spec.clamp = True
    mr_spec.inputs["From Min"].default_value = 0.0
    mr_spec.inputs["From Max"].default_value = 1.0
    mr_spec.inputs["To Min"].default_value = 0.04
    mr_spec.inputs["To Max"].default_value = 0.50
    nt.links.new(pw.outputs["Value"], mr_spec.inputs["Value"])
    nt.links.new(mr_spec.outputs["Result"], pr.inputs["Specular IOR Level"])

    mr_coat = nt.nodes.new("ShaderNodeMapRange")
    mr_coat.clamp = True
    mr_coat.inputs["From Min"].default_value = 0.0
    mr_coat.inputs["From Max"].default_value = 1.0
    mr_coat.inputs["To Min"].default_value = 0.0
    mr_coat.inputs["To Max"].default_value = 0.22
    nt.links.new(pw.outputs["Value"], mr_coat.inputs["Value"])
    nt.links.new(mr_coat.outputs["Result"], pr.inputs["Coat Weight"])

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    mr_em = nt.nodes.new("ShaderNodeMapRange")
    mr_em.clamp = True
    mr_em.inputs["From Min"].default_value = 0.0
    mr_em.inputs["From Max"].default_value = 1.0
    mr_em.inputs["To Min"].default_value = float(emit_core)
    mr_em.inputs["To Max"].default_value = float(emit_rim)
    nt.links.new(lw.outputs["Facing"], mr_em.inputs["Value"])

    mul_ed = nt.nodes.new("ShaderNodeMath")
    mul_ed.operation = "MULTIPLY"
    nt.links.new(mr_em.outputs["Result"], mul_ed.inputs[0])
    nt.links.new(mr_df.outputs["Result"], mul_ed.inputs[1])

    lp = nt.nodes.new("ShaderNodeLightPath")
    mr_cam = nt.nodes.new("ShaderNodeMapRange")
    mr_cam.clamp = True
    mr_cam.inputs["From Min"].default_value = 0.0
    mr_cam.inputs["From Max"].default_value = 1.0
    mr_cam.inputs["To Min"].default_value = 0.28
    mr_cam.inputs["To Max"].default_value = 1.0
    nt.links.new(lp.outputs["Is Camera Ray"], mr_cam.inputs["Value"])

    mul_final = nt.nodes.new("ShaderNodeMath")
    mul_final.operation = "MULTIPLY"
    nt.links.new(mul_ed.outputs["Value"], mul_final.inputs[0])
    nt.links.new(mr_cam.outputs["Result"], mul_final.inputs[1])
    nt.links.new(mul_final.outputs["Value"], pr.inputs["Emission Strength"])

    nt.links.new(pr.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _clone_mol_with_mat(src_name: str, new_name: str, mats: list[bpy.types.Material]) -> bpy.types.Object:
    src = bpy.data.objects[src_name]
    me = src.data.copy()
    me.materials.clear()
    for m in mats:
        me.materials.append(m)
    if len(mats) == 1:
        for p in me.polygons:
            p.material_index = 0
    return bpy.data.objects.new(new_name, me)


def _build_point_instancer(name: str, mol_obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    me = bpy.data.meshes.new(name + "_Mesh")
    obj = bpy.data.objects.new(name, me)
    col.objects.link(obj)

    ng = bpy.data.node_groups.new(name + "_GN", "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")

    oi = ng.nodes.new("GeometryNodeObjectInfo")
    oi.inputs[0].default_value = mol_obj
    attr_q = ng.nodes.new("GeometryNodeInputNamedAttribute")
    attr_q.data_type = "QUATERNION"
    attr_q.inputs[0].default_value = "rot_q"

    iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
    ng.links.new(gin.outputs["Geometry"], iop.inputs["Points"])
    ng.links.new(oi.outputs["Geometry"], iop.inputs["Instance"])
    ng.links.new(attr_q.outputs["Attribute"], iop.inputs["Rotation"])
    ng.links.new(iop.outputs["Instances"], gout.inputs["Geometry"])

    mod = obj.modifiers.new("M3DInst_GN", "NODES")
    mod.node_group = ng
    return obj


def _update_point_cloud(obj: bpy.types.Object, pts: list, quats_wxyz: list) -> None:
    me = bpy.data.meshes.new(obj.name + "_Tmp")
    if pts:
        me.from_pydata(pts, [], [])
        attr = me.attributes.new("rot_q", "QUATERNION", "POINT")
        attr.data.foreach_set("value", np.asarray(quats_wxyz, dtype=np.float32).ravel())
    old = obj.data
    obj.data = me
    if old and old.users == 0:
        bpy.data.meshes.remove(old)


def _contraction_wave_r(r_idx: float, r_wave: float, hw: float = 7.0) -> tuple[float, float]:
    w2 = 2.0 * hw

    def _ss(x: float) -> float:
        x_c = max(0.0, min(1.0, x))
        return x_c * x_c * (3.0 - 2.0 * x_c)

    def _antideriv(a: float) -> float:
        a_c = max(0.0, min(1.0, a))
        return (a_c ** 3) * (1.0 - 0.5 * a_c)

    c_r = _ss((r_wave - r_idx + hw) / w2)
    u0 = min(max(r_wave - hw, 0.0), r_idx)
    a_u0 = max(0.0, min(1.0, (r_wave - u0 + hw) / w2))
    a_r = max(0.0, min(1.0, (r_wave - r_idx + hw) / w2))
    I_r = min(max(u0 + (_antideriv(a_u0) - _antideriv(a_r)) * w2, 0.0), r_idx)
    return c_r, I_r


def compute_active_instances_at_bio_frame(bf: float, timeline: dict) -> dict[str, tuple[list, list]]:
    """Compute exact 3D positions & wxyz quaternions for active T6SS subunits across all 47 sites."""
    groups = {
        "TssB_Ext_B": ([], []),
        "TssB_Ext_D": ([], []),
        "TssB_Con_B": ([], []),
        "TssB_Con_D": ([], []),
        "ClpV": ([], []),
        "TssG": ([], []),
        "TssM": ([], []),
        "TssA": ([], []),
    }

    for s_i, st in enumerate(timeline["sites"]):
        nr = int(st["n_rings"])
        sp_sc = max(float(st["speed_scale"]), 0.1)
        inv_sp = 1.0 / sp_sc
        t_mc0 = float(st["T_MC0"])
        t_bp0 = float(st["T_BP0"])
        t_asm0 = float(st["T_Asm0"])
        dur_asm = float(st["Dur_Asm"])
        t_fire0 = float(st["T_Fire0"])
        dur_con = 0.01 if bool(st.get("fluor_only", False)) else 15.0

        if bf < (t_mc0 - 2.0) or bf > (t_fire0 + 750.0 * inv_sp):
            continue

        p_om = mathutils.Vector(st["p_om"])
        lx = mathutils.Vector(st["lx"]).normalized()
        ly = mathutils.Vector(st["ly"]).normalized()
        lz = mathutils.Vector(st["lz"]).normalized()
        m4 = mathutils.Matrix((
            (lx.x, ly.x, lz.x, p_om.x),
            (lx.y, ly.y, lz.y, p_om.y),
            (lx.z, ly.z, lz.z, p_om.z),
            (0.0, 0.0, 0.0, 1.0),
        ))
        q_root = m4.to_quaternion().normalized()
        q_con0 = (q_root @ Q_TILT_CON).normalized()

        rng_sh = random.Random(20261121 + s_i * 997)
        rng_clpv = random.Random(20261121 + s_i * 1993)

        # 1. TssM (TssJLM membrane portal anchored at p_om)
        if t_mc0 <= bf <= (t_fire0 + 30.0 * inv_sp):
            groups["TssM"][0].append(tuple(p_om))
            groups["TssM"][1].append(tuple(q_root))

        # 2. TssG (TssEFGK 6-wedge baseplate anchored at p_om)
        if t_bp0 <= bf <= (t_fire0 + 45.0 * inv_sp):
            groups["TssG"][0].append(tuple(p_om))
            groups["TssG"][1].append(tuple(q_root))

        # 3. TssA (12-mer distal cap clasping tip of growing sheath)
        if (t_asm0 - 10.0 * inv_sp) <= bf <= (t_fire0 + 12.0 * inv_sp):
            u_poly = max(0.0, min(1.0, (bf - t_asm0) / max(dur_asm, 1e-3)))
            r_tip = min((nr + 2.45) * u_poly, float(nr))
            y_cap = (Y_BASE + 4.2) + max(r_tip - 0.5, 0.0) * RISE_EXT
            pos_cap = p_om + y_cap * ly
            q_spin = mathutils.Quaternion(ly, bf * math.radians(2.8))
            rot_cap = (q_spin @ q_root).normalized()
            groups["TssA"][0].append(tuple(pos_cap))
            groups["TssA"][1].append(tuple(rot_cap))

        # 4. TssB (6-start right-handed contractile sheath)
        n_sub = 6 * nr
        jit_sh = [(k + rng_sh.random()) / n_sub for k in range(n_sub)]
        rng_sh.shuffle(jit_sh)
        u_poly_sh = max(0.0, min(1.0, (bf - t_asm0) / max(dur_asm, 1e-3)))
        r_tip_sh = (nr + 2.45) * u_poly_sh
        if dur_con <= 0.05:
            t_w = 1.0 if bf >= t_fire0 else 0.0
        else:
            t_w = max(0.0, min(1.0, (bf - t_fire0) / max(dur_con * inv_sp, 1e-4)))
        r_wave = t_w * (nr + 14.0) - 7.0

        if bf >= t_asm0 - 2.0 and bf <= (t_fire0 + 628.0 * inv_sp):
            for r in range(nr):
                c_r, I_r = _contraction_wave_r(float(r), r_wave, hw=7.0)
                d_rise = RISE_EXT - RISE_CON
                y_short = (Y_BASE + r * RISE_EXT) - I_r * d_rise
                half_h = 0.5 * (RISE_EXT - c_r * d_rise)
                y_wave = y_short + half_h
                rad = R_EXT_NM + c_r * (R_CON_NM - R_EXT_NM)
                q_mix = q_root.slerp(q_con0, c_r).normalized()
                is_con = c_r > 0.5
                for s in range(6):
                    idx_p = 6 * r + s
                    r_sub = float(r) + s / 6.0
                    if r_sub > r_tip_sh:
                        continue
                    t_rel = t_fire0 + (58.0 + jit_sh[idx_p] * 570.0) * inv_sp
                    if bf > t_rel:
                        continue
                    phi = math.radians(s * 60.0 + r * 23.5) + I_r * math.radians(5.9)
                    pos = p_om + y_wave * ly + (rad * math.cos(phi)) * lx - (rad * math.sin(phi)) * lz
                    q_phi = mathutils.Quaternion(ly, phi)
                    q_tot = (q_phi @ q_mix).normalized()
                    if is_con:
                        key = "TssB_Con_D" if s == 0 else "TssB_Con_B"
                    else:
                        key = "TssB_Ext_D" if s == 0 else "TssB_Ext_B"
                    groups[key][0].append(tuple(pos))
                    groups[key][1].append(tuple(q_tot))

        # 5. ClpV (ATPase hexamers docking onto contracted sheath for disassembly)
        n_clpv = max(48, int(round(nr * 0.56)))
        con_len = nr * RISE_CON
        if bf >= (t_fire0 + 16.0 * inv_sp):
            for i in range(n_clpv):
                jit_c = rng_clpv.random()
                t_in0 = t_fire0 + (16.0 + jit_c * 18.0) * inv_sp
                t_out0 = t_fire0 + (180.0 + jit_c * 455.0) * inv_sp
                if not (t_in0 <= bf <= t_out0):
                    continue
                yd = (Y_BASE + 5.0) + i * ((con_len - 12.0) / max(1, n_clpv - 1))
                phi_d = math.radians(i * 98.0 + 15.0)
                pos_loc = mathutils.Vector((18.2 * math.cos(phi_d), yd, -18.2 * math.sin(phi_d)))
                pos_w = m4 @ pos_loc
                q_face = mathutils.Vector((-math.cos(phi_d), 0.0, math.sin(phi_d))).to_track_quat("Y", "Z")
                rot_w = (q_root @ q_face).normalized()
                groups["ClpV"][0].append(tuple(pos_w))
                groups["ClpV"][1].append(tuple(rot_w))

    return groups


def setup_model3d_scene(
    blend_path: str,
    tile_w: int,
    tile_h: int,
    samples: int,
    adaptive_threshold: float,
    gpu_index: str | int | None = None,
) -> tuple[bpy.types.Scene, dict, str]:
    """Open T6SS_Animation.blend read-only and configure faint distal IM + parallel SUN rig."""
    bpy.ops.wm.open_mainfile(filepath=blend_path)
    scene = bpy.context.scene
    scene.frame_set(3100)  # Lock Dark_Cytosol_Mode == 0 & Site08_Window_Mix == 0

    cut = bpy.data.objects.get("Cutaway_PoleToPole")
    if cut is not None:
        cut.animation_data_clear()
        cut.location = (0.0, 0.0, 0.0)
        cut.hide_render = True

    for cname in ("Annotations_HUD", "Annotations_HUD_FluorOverlay", "T6SS_Apparatus", "T6SS_Pools", "Cell_Interior", "Flagellum_Polar"):
        c = bpy.data.collections.get(cname)
        if c:
            c.hide_render = True
            for o in c.all_objects:
                if o is not None:
                    o.animation_data_clear()
                    o.hide_render = True

    for oname in (
        "Ribosomes_70S",
        "OM_OmpU_Porins",
        "IM_ATP_Synthase_F1Fo",
        "IM_Integral_Transporters",
        "Pool_TagX_IM",
        "Peptidoglycan_Site08_UltraRes",
        "Outer_Membrane",
        "Peptidoglycan_Sacculus",
        "Lpp_Lipoprotein_Tethers",
        "OM_LPS_O_Antigen_Layer",
    ):
        o = bpy.data.objects.get(oname)
        if o:
            o.animation_data_clear()
            o.hide_render = True

    for obj_name, mat_fn in (
        ("Inner_Plasma_Membrane", _make_faint_im_material),
        ("Cytoplasmic_Lining", _make_dark_bowl_material),
    ):
        obj = bpy.data.objects.get(obj_name)
        if obj is not None:
            obj.animation_data_clear()
            obj.hide_render = False
            obj.visible_shadow = False
            mat_new = mat_fn()
            obj.data.materials.clear()
            obj.data.materials.append(mat_new)

    if scene.world and scene.world.use_nodes:
        bg = scene.world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
            bg.inputs[1].default_value = 0.0

    for lo in bpy.data.objects:
        if lo.type == "LIGHT":
            lo.animation_data_clear()
            lo.data.energy = 0.0

    def _add_sun_light(name: str, direction: tuple, energy: float, angle_deg: float, color: tuple, cast_shadow: bool):
        ld = bpy.data.lights.new(name=name, type="SUN")
        ld.energy = float(energy)
        ld.angle = math.radians(angle_deg)
        ld.color = color
        ld.use_shadow = bool(cast_shadow)
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = (0.0, -3000.0, 0.0)
        lo.rotation_euler = mathutils.Vector(direction).normalized().to_track_quat("-Z", "Y").to_euler()
        return lo

    _add_sun_light("M3D_Shadow_Sun", (+0.24, +0.94, -0.24), 2.6, 4.0, (0.86, 0.92, 1.0), cast_shadow=True)
    _add_sun_light("M3D_Fill_Sun", (0.0, 1.0, 0.0), 0.35, 20.0, (0.62, 0.76, 0.95), cast_shadow=False)
    _add_sun_light("M3D_Rim_Sun", (+0.15, -0.80, -0.58), 0.50, 15.0, (0.72, 0.85, 1.0), cast_shadow=False)

    comp_nt = bpy.data.node_groups.new("M3D_Bloom_Comp", "CompositorNodeTree")
    comp_nt.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = comp_nt.nodes.new("CompositorNodeRLayers")
    gl = comp_nt.nodes.new("CompositorNodeGlare")
    gl.inputs["Type"].default_value = "Bloom"
    gl.inputs["Quality"].default_value = "High"
    gl.inputs["Threshold"].default_value = 1.15
    gl.inputs["Smoothness"].default_value = 0.14
    gl.inputs["Strength"].default_value = 0.12
    gl.inputs["Size"].default_value = 0.26
    cout = comp_nt.nodes.new("NodeGroupOutput")
    comp_nt.links.new(rl.outputs["Image"], gl.inputs["Image"])
    comp_nt.links.new(gl.outputs["Image"], cout.inputs["Image"])
    scene.compositing_node_group = comp_nt

    cam_data = bpy.data.cameras.new("Cam_Model3D_Ortho")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = FOV_X_NM
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.clip_start = 100.0
    cam_data.clip_end = 10000.0
    cam_obj = bpy.data.objects.new("Cam_Model3D_Ortho", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (CAM_CX, -4000.0, CAM_CZ)
    cam_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    scene.camera = cam_obj

    scene.render.engine = "CYCLES"
    _, backend = _select_cycles_device(scene, gpu_index=gpu_index)
    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = float(adaptive_threshold)
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transparent_max_bounces = 8

    scene.render.resolution_x = int(tile_w)
    scene.render.resolution_y = int(tile_h)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = (
        "Medium High Contrast"
        if "Medium High Contrast" in [i.name for i in scene.view_settings.bl_rna.properties["look"].enum_items]
        else "None"
    )
    scene.view_settings.exposure = 0.0

    mat_tssb_b = _make_glow_material("Mat_M3D_TssB_B", COLOR_MAP_HEX["TssB"], 1.80, 3.00)
    mat_tssb_d = _make_glow_material("Mat_M3D_TssB_D", COLOR_MAP_HEX["TssB_Dark"], 0.75, 1.25)
    mat_clpv = _make_glow_material("Mat_M3D_ClpV", COLOR_MAP_HEX["ClpV"], 2.00, 3.30)
    mat_tssg = _make_glow_material("Mat_M3D_TssG", COLOR_MAP_HEX["TssG"], 2.40, 3.80)
    mat_tssm = _make_glow_material("Mat_M3D_TssM", COLOR_MAP_HEX["TssM"], 2.00, 3.30)
    mat_tssm_sub = _make_glow_material("Mat_M3D_TssJLM_Sub", COLOR_MAP_HEX["TssJLM_Sub"], 0.75, 1.35)
    mat_tssa = _make_glow_material("Mat_M3D_TssA", COLOR_MAP_HEX["TssA"], 2.50, 4.00)

    tpl_col = bpy.data.collections.new("M3D_Templates")
    scene.collection.children.link(tpl_col)
    tpl_col.hide_render = True
    tpl_col.hide_viewport = True
    mols = {
        "TssB_Ext_B": _clone_mol_with_mat("Mol_Active_TssBC", "M3D_Mol_TssB_Ext_B", [mat_tssb_b]),
        "TssB_Ext_D": _clone_mol_with_mat("Mol_Active_TssBC", "M3D_Mol_TssB_Ext_D", [mat_tssb_d]),
        "TssB_Con_B": _clone_mol_with_mat("Mol_Active_TssBC_Con", "M3D_Mol_TssB_Con_B", [mat_tssb_b]),
        "TssB_Con_D": _clone_mol_with_mat("Mol_Active_TssBC_Con", "M3D_Mol_TssB_Con_D", [mat_tssb_d]),
        "ClpV": _clone_mol_with_mat("Mol_Active_ClpV_Hexamer", "M3D_Mol_ClpV", [mat_clpv]),
        "TssG": _clone_mol_with_mat("Mol_Baseplate_TssEFGK", "M3D_Mol_TssG", [mat_tssg]),
        "TssM": _clone_mol_with_mat("Mol_Membrane_TssJLM", "M3D_Mol_TssM", [mat_tssm, mat_tssm_sub, mat_tssm_sub]),
        "TssA": _clone_mol_with_mat("Mol_Active_TssA_Cap", "M3D_Mol_TssA", [mat_tssa]),
    }
    for mo in mols.values():
        tpl_col.objects.link(mo)

    act_col = bpy.data.collections.new("M3D_Active_Scene")
    scene.collection.children.link(act_col)
    instancers = {k: _build_point_instancer(f"M3D_Pts_{k}", mo, act_col) for k, mo in mols.items()}
    return scene, instancers, backend


def parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    ap = argparse.ArgumentParser(description="Render 3D structural Model Tile 0 frames via Cycles.")
    ap.add_argument("--blend", default=os.path.join(_REPO_ROOT, "T6SS_Animation.blend"))
    ap.add_argument("--timeline", default=os.path.join(_REPO_ROOT, "data", "v4_scene_timeline.json"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--frames", default="", help="Comma-separated exact frame numbers")
    ap.add_argument("--start", type=int, default=3960)
    ap.add_argument("--end", type=int, default=7700)
    ap.add_argument("--tile-w", type=int, default=640)
    ap.add_argument("--tile-h", type=int, default=540)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--adaptive-threshold", type=float, default=0.025)
    ap.add_argument("--gpu-index", default=os.environ.get("T6SS_GPU_INDEX", "all"))
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args(argv)


def main() -> int:
    args = parse_args(sys.argv[1:])
    os.makedirs(args.out_dir, exist_ok=True)

    if args.frames.strip():
        frames = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
    else:
        frames = list(range(args.start, args.end + 1))

    if args.overwrite:
        todo = frames
    else:
        todo = [
            f
            for f in frames
            if not (
                os.path.isfile(os.path.join(args.out_dir, f"frame_{f:05d}.png"))
                and os.path.getsize(os.path.join(args.out_dir, f"frame_{f:05d}.png")) > 1024
            )
        ]

    if not todo:
        print(f"RENDER_MODEL3D_TILE_OK: all {len(frames)} tiles already exist in {args.out_dir}", flush=True)
        return 0

    with open(args.timeline, "r") as ft:
        timeline = json.load(ft)

    t0 = time.perf_counter()
    scene, instancers, backend = setup_model3d_scene(
        args.blend, args.tile_w, args.tile_h, args.samples, args.adaptive_threshold, gpu_index=args.gpu_index
    )
    print(
        f"[MODEL3D] Rendering {len(todo)}/{len(frames)} tiles ({args.tile_w}x{args.tile_h}, "
        f"{args.samples}s, backend={backend}) -> {args.out_dir}",
        flush=True,
    )

    pid = os.getpid()
    for f in todo:
        bf, _ = sfp.eval_bio_clock_from_timeline(f, timeline)
        act_groups = compute_active_instances_at_bio_frame(bf, timeline)
        for k, (pts, qs) in act_groups.items():
            _update_point_cloud(instancers[k], pts, qs)

        out_p = os.path.join(args.out_dir, f"frame_{f:05d}.png")
        tmp_p = os.path.join(args.out_dir, f".tmp_m3d_{f:05d}_{pid}.png")
        scene.render.filepath = tmp_p
        bpy.ops.render.render(write_still=True)
        os.replace(tmp_p, out_p)

    print(
        f"RENDER_MODEL3D_TILE_OK ({args.tile_w}x{args.tile_h}): rendered={len(todo)} in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
