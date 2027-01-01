# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
r"""In-memory render engine & look-dev override hook for EEVEE / Cycles structural rendering.

Invoked automatically by render_parallel.py before `-s <start> -e <end> -a` (via
environment variables T6SS_RENDER_ENGINE, T6SS_RENDER_SAMPLES, etc.) or directly via
CLI flags after `--`. Never saves or mutates the underlying `.blend` file on disk.

Examples:
    # Overnight HQ Cycles OptiX chunk via env vars
    T6SS_RENDER_ENGINE=cycles T6SS_RENDER_SAMPLES=96 blender -b T6SS_Animation.blend \
        -o frames/frame_#####.png -F PNG --python scripts/cycles_lookdev_override.py -s 1 -e 3420 -a

    # Standalone single-frame check via CLI flags after `--`
    blender -b T6SS_Animation.blend --python scripts/cycles_lookdev_override.py -- \
        --engine cycles --samples 36
"""

import argparse
import os
import sys

import bpy
from mathutils import Vector


def _env_int(name: str, default: int | None = None) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def parse_args(argv: list[str]) -> argparse.Namespace:
    args_list = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser(description="In-memory EEVEE/Cycles & sample count override.")
    ap.add_argument(
        "--engine",
        choices=("eevee", "cycles"),
        default=os.environ.get("T6SS_RENDER_ENGINE", "eevee").strip().lower() or "eevee",
        help="Render engine for structural pass (default: eevee or T6SS_RENDER_ENGINE)",
    )
    ap.add_argument(
        "--samples",
        type=int,
        default=_env_int("T6SS_RENDER_SAMPLES", None),
        help="Override render samples (EEVEE taa_render_samples or Cycles samples)",
    )
    ap.add_argument(
        "--adaptive-threshold",
        type=float,
        default=_env_float("T6SS_ADAPTIVE_THRESHOLD", 0.025),
        help="Cycles adaptive sampling noise threshold (default: 0.025)",
    )
    ap.add_argument(
        "--transparent-bounces",
        type=int,
        default=int(_env_int("T6SS_TRANSPARENT_BOUNCES", 24) or 24),
        help="Cycles transparent_max_bounces (default: 24)",
    )
    ap.add_argument(
        "--max-bounces",
        type=int,
        default=int(_env_int("T6SS_MAX_BOUNCES", 4) or 4),
        help="Cycles max_bounces (default: 4)",
    )
    ap.add_argument(
        "--diffuse-bounces",
        type=int,
        default=int(_env_int("T6SS_DIFFUSE_BOUNCES", 2) or 2),
        help="Cycles diffuse_bounces (default: 2)",
    )
    ap.add_argument(
        "--glossy-bounces",
        type=int,
        default=int(_env_int("T6SS_GLOSSY_BOUNCES", 2) or 2),
        help="Cycles glossy_bounces (default: 2)",
    )
    ap.add_argument(
        "--transmission-bounces",
        type=int,
        default=int(_env_int("T6SS_TRANSMISSION_BOUNCES", 2) or 2),
        help="Cycles transmission_bounces (default: 2)",
    )
    ap.add_argument(
        "--ao-samples",
        type=int,
        default=int(_env_int("T6SS_AO_SAMPLES", 8) or 8),
        help="Crevice ShaderNodeAmbientOcclusion samples (default: 8)",
    )
    ap.add_argument(
        "--look",
        choices=("standard", "med", "high", "cinema"),
        default=os.environ.get("T6SS_LOOK_TIER", "standard").strip().lower() or "standard",
        help="Look-dev upgrade tier: standard, med, high, or cinema (default: standard or T6SS_LOOK_TIER)",
    )
    ap.add_argument(
        "--dof",
        action="store_true",
        default=_env_bool("T6SS_ENABLE_DOF", False),
        help="Enable dynamic per-act optical depth-of-field bokeh (with unblurred Scene_HUD)",
    )
    ap.add_argument(
        "--eevee-fast",
        action="store_true",
        default=_env_bool("T6SS_EEVEE_FAST", False),
        help="Use fast 4K EEVEE Cinema profile (half-res RT, 2x6 shadows, hero L2 / pool L1 subsurf, no SSS pass)",
    )
    ap.add_argument(
        "--act8-variant",
        choices=("old", "v1", "v2", "v3"),
        default=os.environ.get("T6SS_ACT8_VARIANT", "v1").strip().lower() or "v1",
        help="In-memory Act 8 model->fluorescence transition variant (default: v1 or T6SS_ACT8_VARIANT)",
    )
    ap.add_argument(
        "--res-w",
        type=int,
        default=_env_int("T6SS_RES_W", None),
        help="Override render width in px (default: scene baked width or T6SS_RES_W)",
    )
    ap.add_argument(
        "--res-h",
        type=int,
        default=_env_int("T6SS_RES_H", None),
        help="Override render height in px (default: scene baked height or T6SS_RES_H)",
    )
    ap.add_argument(
        "--device",
        choices=("auto", "optix", "cuda", "cpu"),
        default=os.environ.get("T6SS_CYCLES_DEVICE", "auto").strip().lower() or "auto",
        help="Cycles compute backend preference (default: auto)",
    )
    ap.add_argument(
        "--gpu-index",
        default=os.environ.get("T6SS_GPU_INDEX", "all"),
        help="GPU device index selection: 'all', '0', '1', or comma-separated list (default: T6SS_GPU_INDEX or 'all')",
    )
    ap.add_argument(
        "--no-overwrite",
        action="store_true",
        default=_env_bool("T6SS_NO_OVERWRITE", False),
        help="Skip already-rendered PNG frames",
    )
    ap.add_argument(
        "--no-persistent-data",
        action="store_true",
        default=_env_bool("T6SS_NO_PERSISTENT_DATA", False),
        help="Disable Cycles persistent BVH/image caching across frames",
    )
    ap.add_argument(
        "--blend-seam",
        action="store_true",
        help="Utility mode: cosine cross-fade Cycles frames with EEVEE seam frames and write marker JSON",
    )
    ap.add_argument("--frames-dir", default="", help="Cycles frames directory for --blend-seam")
    ap.add_argument("--eevee-dir", default="", help="Temporary EEVEE seam directory for --blend-seam")
    ap.add_argument("--seam-start", type=int, default=0, help="First seam frame for --blend-seam")
    ap.add_argument("--seam-end", type=int, default=0, help="Last seam frame for --blend-seam")
    ap.add_argument("--frames", default="", help="Optional comma-separated seam frame subset for --blend-seam")
    ap.add_argument("--marker-file", default="", help="Optional JSON marker file written after seam blend")
    ap.add_argument("--variant", choices=("full", "short"), default=os.environ.get("T6SS_VARIANT", "full"), help="Animation variant: full or short (default: full)")
    return ap.parse_args(args_list)


def _hex_lin(hex_rgb: str) -> tuple[float, float, float, float]:
    h = hex_rgb.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def s2l(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (s2l(r), s2l(g), s2l(b), 1.0)


def _set_smooth_clamped_handles(id_data) -> None:
    anim = getattr(id_data, "animation_data", None)
    if not anim or not anim.action:
        return
    act = anim.action
    fcurves = []
    if hasattr(act, "layers"):
        for ly in act.layers:
            for st in ly.strips:
                for cb in st.channelbags:
                    fcurves.extend(cb.fcurves)
    elif hasattr(act, "fcurves"):
        fcurves.extend(act.fcurves)
    for fc in fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "BEZIER"
            kp.handle_left_type = "AUTO_CLAMPED"
            kp.handle_right_type = "AUTO_CLAMPED"
        fc.update()


def _parse_gpu_indices(spec: str | int | None, n_gpus: int) -> list[int] | None:
    """Parse GPU index selector ('all', '0', '0,1', etc.) into unique indices modulo n_gpus, or None for all."""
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


def configure_cycles_device(
    scene: bpy.types.Scene,
    device_pref: str = "auto",
    gpu_index: str | int | None = None,
) -> dict:
    """Configure Cycles GPU backend cleanly, supporting per-worker GPU pinning and CPU fallback."""
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    if gpu_index is None:
        gpu_index = os.environ.get("T6SS_GPU_INDEX", "all")

    if device_pref == "cpu":
        candidates: tuple[str, ...] = ()
    elif device_pref == "optix":
        candidates = ("OPTIX", "CUDA")
    elif device_pref == "cuda":
        candidates = ("CUDA",)
    else:
        candidates = ("OPTIX", "CUDA", "HIP", "ONEAPI")

    selected_backend = "CPU"
    active_names: list[str] = []
    active_indices: list[int] = []
    total_gpus = 0
    for backend in candidates:
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
        except Exception:
            continue
        gpu_devs = [d for d in prefs.devices if getattr(d, "type", "") == backend]
        if gpu_devs:
            total_gpus = len(gpu_devs)
            sel_indices = _parse_gpu_indices(gpu_index, total_gpus)
            for d in prefs.devices:
                d.use = False
            if sel_indices is None:
                chosen = list(range(total_gpus))
            else:
                chosen = sel_indices
            for idx in chosen:
                gpu_devs[idx].use = True
            selected_backend = backend
            active_indices = chosen
            active_names = [gpu_devs[idx].name for idx in chosen]
            break

    if selected_backend != "CPU":
        scene.cycles.device = "GPU"
    else:
        try:
            prefs.compute_device_type = "NONE"
            prefs.get_devices()
        except Exception:
            pass
        scene.cycles.device = "CPU"
        active_names = ["CPU"]

    return {
        "backend": selected_backend,
        "device_mode": scene.cycles.device,
        "devices": active_names,
        "gpu_indices": active_indices,
        "total_gpus": total_gpus,
    }


def _configure_world_ambient(scene: bpy.types.Scene, look_tier: str = "standard") -> None:
    world = scene.world or bpy.data.worlds.new("LookDevWorld")
    scene.world = world
    if hasattr(world, "use_nodes") and not world.use_nodes:
        world.use_nodes = True
    nt = world.node_tree
    if nt.animation_data:
        nt.animation_data_clear()
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = _hex_lin("#060B16")
    bg_scale = 0.55 if look_tier == "cinema" else (0.72 if look_tier == "high" else (0.88 if look_tier == "med" else 1.0))
    end_f = max(int(scene.frame_end), 4335)
    for f, s_val in ((1, 0.16 * bg_scale), (3170, 0.16 * bg_scale), (3350, 0.028 * bg_scale), (3420, 0.0), (end_f, 0.0)):
        bg.inputs["Strength"].default_value = s_val
        bg.inputs["Strength"].keyframe_insert(data_path="default_value", frame=f)
    _set_smooth_clamped_handles(nt)
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def _add_studio_area(
    col: bpy.types.Collection,
    name: str,
    loc,
    target,
    energy: float,
    size: float,
    col_rgb,
    shadow: bool,
    shape: str = "SQUARE",
):
    ld = bpy.data.lights.new(name + "_Opt3", type="AREA")
    ld.shape = shape
    ld.energy = float(energy)
    ld.size = float(size)
    ld.color = col_rgb
    ld.use_shadow = bool(shadow)
    if hasattr(ld, "shadow_buffer_clip_start"):
        ld.shadow_buffer_clip_start = 10.0
    lo = bpy.data.objects.new(name, ld)
    lo.location = Vector(loc)
    lo.rotation_euler = (Vector(target) - Vector(loc)).normalized().to_track_quat("-Z", "Y").to_euler()
    col.objects.link(lo)
    return lo


DEFAULT_AO_PREFIXES = (
    "Mat_Active_",
    "Mat_Pool_",
    "Mat_Outer_Membrane",
    "Mat_Inner_Membrane",
    "Mat_Peptidoglycan",
    "Mat_Lpp_",
    "Mat_OmpU",
    "Mat_IM_",
    "Mat_LPS",
)


def apply_cycles_material_lookdev(
    materials,
    prefixes: tuple[str, ...] = DEFAULT_AO_PREFIXES,
    ao_factor: float = 0.25,
    ao_samples: int = 8,
) -> int:
    """Apply dielectric speculars, zero SSS halos, pool recession, and crevice AO to materials."""
    ao_tuned = 0
    for mat in materials:
        if not mat.node_tree or "HUD" in mat.name or "PipCard" in mat.name:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        if mat.name == "Mat_Cytoplasm_Lining":
            bsdf.inputs["Base Color"].default_value = _hex_lin("#05080F")
            bsdf.inputs["Roughness"].default_value = 0.92
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 0.0
            if "Subsurface Weight" in bsdf.inputs:
                bsdf.inputs["Subsurface Weight"].default_value = 0.0
            continue

        is_pool = mat.name.startswith("Mat_Pool_") or mat.name.startswith("StudioPip_Mat_Pool_")
        is_active = mat.name.startswith("Mat_Active_") or mat.name.startswith("StudioPip_Mat_Active_")
        if is_active or is_pool:
            if "Subsurface Weight" in bsdf.inputs:
                bsdf.inputs["Subsurface Weight"].default_value = 0.0
            bsdf.inputs["Roughness"].default_value = 0.34 if is_pool else 0.26
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 0.10 if is_pool else 0.22
            if "Coat Roughness" in bsdf.inputs:
                bsdf.inputs["Coat Roughness"].default_value = 0.08

        if mat.name.startswith(prefixes) and nt.nodes.get("LD_AO_Mix") is None:
            bc_in = bsdf.inputs["Base Color"]
            src_socket = bc_in.links[0].from_socket if bc_in.is_linked else None
            raw_col = tuple(bc_in.default_value)
            if is_pool and mat.name.startswith("Mat_Pool_"):
                hsv = nt.nodes.new("ShaderNodeHueSaturation")
                hsv.name = "LD_Pool_Recede"
                hsv.inputs["Saturation"].default_value = 0.88
                hsv.inputs["Value"].default_value = 0.72
                if src_socket is not None:
                    nt.links.new(src_socket, hsv.inputs["Color"])
                else:
                    hsv.inputs["Color"].default_value = raw_col
                col_socket = hsv.outputs["Color"]
            else:
                col_socket = src_socket

            ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
            ao.name = "LD_AO"
            ao.samples = max(1, int(ao_samples))
            ao.inputs["Distance"].default_value = 45.0

            pw = nt.nodes.new("ShaderNodeMath")
            pw.name = "LD_AO_Power"
            pw.operation = "POWER"
            pw.inputs[1].default_value = 1.55
            nt.links.new(ao.outputs["AO"], pw.inputs[0])

            mix = nt.nodes.new("ShaderNodeMix")
            mix.name = "LD_AO_Mix"
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.clamp_factor = True
            mix.inputs["Factor"].default_value = float(ao_factor)
            if col_socket is not None:
                nt.links.new(col_socket, mix.inputs[6])
            else:
                mix.inputs[6].default_value = raw_col
            nt.links.new(pw.outputs["Value"], mix.inputs[7])
            nt.links.new(mix.outputs[2], bc_in)
            ao_tuned += 1
    return ao_tuned


HERO_SUBSURF_PREFIXES = (
    "Mol_Active_",
    "Mol_Baseplate_TssEFGK",
    "Mol_Membrane_TssJLM",
)


def apply_molecular_subsurf(look_tier: str = "standard", fast_eevee: bool = False) -> dict:
    """Add in-memory Catmull-Clark Subdivision to PDB molecular templates by look-dev tier."""
    if look_tier == "standard":
        return {"hero": 0, "pool": 0}
    hi_sub = look_tier in ("high", "cinema")
    hero_cnt = 0
    pool_cnt = 0
    for ob in bpy.data.objects:
        if ob.type != "MESH" or not ob.name.startswith("Mol_") or ob.name == "Mol_LPS_Chain":
            continue
        if any(m.type == "SUBSURF" for m in ob.modifiers):
            continue
        is_hero = ob.name.startswith(HERO_SUBSURF_PREFIXES)
        if fast_eevee:
            lvl = 2 if is_hero else 1
        elif is_hero:
            lvl = 2
        elif ob.name == "Mol_Ribosome_70S":
            lvl = 2 if hi_sub else 1
        else:
            lvl = 1 if hi_sub else 0
        if lvl <= 0:
            continue
        mod = ob.modifiers.new("HQ_Subsurf", "SUBSURF")
        mod.levels = lvl
        mod.render_levels = lvl
        if hasattr(mod, "uv_smooth"):
            mod.uv_smooth = "NONE"
        if hasattr(mod, "boundary_smooth"):
            mod.boundary_smooth = "PRESERVE_CORNERS"
        if is_hero:
            hero_cnt += 1
        else:
            pool_cnt += 1
    return {"hero": hero_cnt, "pool": pool_cnt}


def _insert_hsv_tweak(nt, bc_in, name: str, sat: float, val: float) -> None:
    """Insert an idempotent Hue/Saturation/Value adjustment node on Principled Base Color."""
    if nt.nodes.get(name) is not None:
        return
    src_soc = bc_in.links[0].from_socket if bc_in.is_linked else None
    raw_col = tuple(bc_in.default_value)
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.name = name
    hsv.inputs["Saturation"].default_value = float(sat)
    hsv.inputs["Value"].default_value = float(val)
    if src_soc is not None:
        nt.links.new(src_soc, hsv.inputs["Color"])
    else:
        hsv.inputs["Color"].default_value = raw_col
    nt.links.new(hsv.outputs["Color"], bc_in)


def _insert_distal_depth(nt, bc_in, min_mult: float = 0.72, max_y: float = 420.0) -> None:
    """Apply subtle distal Y-depth attenuation upstream of Dark_Cytosol_Mix (y>=0 recedes gently)."""
    if nt.nodes.get("HQ_DistalDepth") is not None:
        return
    src_soc = bc_in.links[0].from_socket if bc_in.is_linked else None
    raw_col = tuple(bc_in.default_value)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.name = "HQ_DistalGeom"
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.name = "HQ_DistalSep"
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.name = "HQ_DistalMap"
    mr.clamp = True
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = float(max_y)
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = float(min_mult)

    mix_d = nt.nodes.new("ShaderNodeMix")
    mix_d.name = "HQ_DistalDepth"
    mix_d.data_type = "RGBA"
    mix_d.blend_type = "MULTIPLY"
    mix_d.clamp_factor = True
    mix_d.inputs["Factor"].default_value = 1.0

    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Y"], mr.inputs["Value"])
    if src_soc is not None:
        nt.links.new(src_soc, mix_d.inputs[6])
    else:
        mix_d.inputs[6].default_value = raw_col
    nt.links.new(mr.outputs["Result"], mix_d.inputs[7])
    nt.links.new(mix_d.outputs[2], bc_in)


def apply_tiered_biological_shaders(
    materials,
    look_tier: str = "standard",
    ao_samples: int = 16,
    fast_eevee: bool = False,
) -> dict:
    """Apply tiered Cycles/EEVEE shader enhancements (AO, Fresnel rim, bilayer roughness, SSS/micro-bump, cinema pop)."""
    if look_tier == "standard":
        return {"proteins": 0, "membranes": 0}
    is_high = look_tier in ("high", "cinema")
    is_cinema = look_tier == "cinema"
    tuned_prot = 0
    tuned_mem = 0

    for mat in materials:
        if not mat.node_tree or "HUD" in mat.name or "PipCard" in mat.name:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None or mat.name == "Mat_Cytoplasm_Lining":
            continue

        is_active = mat.name.startswith("Mat_Active_") or mat.name.startswith("StudioPip_Mat_Active_")
        is_pool = mat.name.startswith("Mat_Pool_") or mat.name.startswith("StudioPip_Mat_Pool_")

        if is_active or is_pool:
            ao = nt.nodes.get("LD_AO")
            if ao is not None:
                ao.samples = max(1, int(ao_samples))
                ao.inputs["Distance"].default_value = 35.0 if is_high else 40.0
            ao_pw = nt.nodes.get("LD_AO_Power")
            if ao_pw is not None:
                ao_pw.inputs[1].default_value = 1.75 if is_high else 1.65
            ao_mix = nt.nodes.get("LD_AO_Mix")
            if ao_mix is not None:
                if is_cinema:
                    ao_mix.inputs["Factor"].default_value = 0.34 if is_active else 0.28
                else:
                    ao_mix.inputs["Factor"].default_value = (
                        (0.38 if is_active else 0.30) if is_high else (0.32 if is_active else 0.26)
                    )

            if is_high:
                if hasattr(bsdf, "subsurface_method"):
                    bsdf.subsurface_method = "RANDOM_WALK"
                if "Subsurface Weight" in bsdf.inputs:
                    if is_cinema:
                        bsdf.inputs["Subsurface Weight"].default_value = 0.0 if fast_eevee else (0.10 if is_active else 0.04)
                    else:
                        bsdf.inputs["Subsurface Weight"].default_value = 0.16 if is_active else 0.08
                if "Subsurface Scale" in bsdf.inputs:
                    bsdf.inputs["Subsurface Scale"].default_value = 1.6 if is_cinema else 1.8
                if "Subsurface Radius" in bsdf.inputs:
                    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.85, 0.70)

            if is_cinema:
                bsdf.inputs["Roughness"].default_value = 0.22 if is_active else 0.42
            else:
                bsdf.inputs["Roughness"].default_value = 0.24 if is_active else 0.34
            if "Coat Weight" in bsdf.inputs:
                if is_cinema:
                    bsdf.inputs["Coat Weight"].default_value = 0.34 if is_active else 0.04
                else:
                    bsdf.inputs["Coat Weight"].default_value = (
                        (0.30 if is_active else 0.14) if is_high else (0.25 if is_active else 0.10)
                    )
            if "Coat Roughness" in bsdf.inputs:
                bsdf.inputs["Coat Roughness"].default_value = 0.06

            bc_in = bsdf.inputs["Base Color"]
            if is_cinema:
                if is_active:
                    _insert_hsv_tweak(nt, bc_in, "HQ_HeroBoost", sat=1.08, val=1.06)
                else:
                    _insert_hsv_tweak(nt, bc_in, "HQ_PoolCalm", sat=0.88, val=0.88)
                    if mat.name.startswith("Mat_Pool_"):
                        _insert_distal_depth(nt, bc_in, min_mult=0.72, max_y=420.0)

            if nt.nodes.get("HQ_RimMix") is None:
                src_soc = bc_in.links[0].from_socket if bc_in.is_linked else None
                raw_col = tuple(bc_in.default_value)

                lw = nt.nodes.new("ShaderNodeLayerWeight")
                lw.name = "HQ_LayerWeight"
                lw.inputs["Blend"].default_value = 0.35

                pw_r = nt.nodes.new("ShaderNodeMath")
                pw_r.operation = "POWER"
                pw_r.use_clamp = True
                pw_r.inputs[1].default_value = 2.8
                nt.links.new(lw.outputs["Facing"], pw_r.inputs[0])

                mul_r = nt.nodes.new("ShaderNodeMath")
                mul_r.operation = "MULTIPLY"
                mul_r.use_clamp = True
                if is_cinema:
                    mul_r.inputs[1].default_value = 0.42 if is_active else 0.14
                else:
                    mul_r.inputs[1].default_value = (
                        (0.38 if is_active else 0.24) if is_high else (0.28 if is_active else 0.18)
                    )
                nt.links.new(pw_r.outputs["Value"], mul_r.inputs[0])

                bright_c = nt.nodes.new("ShaderNodeHueSaturation")
                bright_c.inputs["Saturation"].default_value = 0.85
                bright_c.inputs["Value"].default_value = 1.55 if (is_cinema and is_active) else 1.45
                if src_soc is not None:
                    nt.links.new(src_soc, bright_c.inputs["Color"])
                else:
                    bright_c.inputs["Color"].default_value = raw_col

                rmix = nt.nodes.new("ShaderNodeMix")
                rmix.name = "HQ_RimMix"
                rmix.data_type = "RGBA"
                rmix.clamp_factor = True
                nt.links.new(mul_r.outputs["Value"], rmix.inputs["Factor"])
                if src_soc is not None:
                    nt.links.new(src_soc, rmix.inputs[6])
                else:
                    rmix.inputs[6].default_value = raw_col
                nt.links.new(bright_c.outputs["Color"], rmix.inputs[7])
                nt.links.new(rmix.outputs[2], bc_in)

            if is_high and not bsdf.inputs["Normal"].is_linked and nt.nodes.get("HQ_MicroBump") is None:
                tc = nt.nodes.new("ShaderNodeTexCoord")
                nz = nt.nodes.new("ShaderNodeTexNoise")
                nz.inputs["Scale"].default_value = 0.55
                nz.inputs["Detail"].default_value = 4.0
                nz.inputs["Roughness"].default_value = 0.55
                bp = nt.nodes.new("ShaderNodeBump")
                bp.name = "HQ_MicroBump"
                bp.inputs["Strength"].default_value = 0.08 if is_active else 0.05
                bp.inputs["Distance"].default_value = 0.35
                nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
                nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
                nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])

            tuned_prot += 1

        elif mat.name in ("Mat_Outer_Membrane", "Mat_Inner_Membrane", "Mat_Flagellar_OM_Sheath", "Mat_PG_Glycan_Mesh"):
            if not bsdf.inputs["Roughness"].is_linked and nt.nodes.get("HQ_MemRough") is None:
                tc = nt.nodes.new("ShaderNodeTexCoord")
                nz = nt.nodes.new("ShaderNodeTexNoise")
                nz.inputs["Scale"].default_value = 0.14 if ("Membrane" in mat.name or "Sheath" in mat.name) else 0.25
                nz.inputs["Detail"].default_value = 5.0
                nz.inputs["Roughness"].default_value = 0.60
                mr = nt.nodes.new("ShaderNodeMapRange")
                mr.name = "HQ_MemRough"
                mr.inputs["From Min"].default_value = 0.25
                mr.inputs["From Max"].default_value = 0.75
                mr.inputs["To Min"].default_value = 0.16 if "Membrane" in mat.name else 0.24
                mr.inputs["To Max"].default_value = 0.38 if "Membrane" in mat.name else 0.44
                nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
                nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
                nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
                if not bsdf.inputs["Normal"].is_linked:
                    bp = nt.nodes.new("ShaderNodeBump")
                    bp.name = "HQ_MemBump"
                    bp.inputs["Strength"].default_value = 0.12
                    bp.inputs["Distance"].default_value = 0.45
                    nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
                    nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
            if "Coat Weight" in bsdf.inputs and ("Membrane" in mat.name or "Sheath" in mat.name):
                bsdf.inputs["Coat Weight"].default_value = 0.18
                bsdf.inputs["Coat Roughness"].default_value = 0.08
            if is_cinema and mat.name in ("Mat_Inner_Membrane", "Mat_PG_Glycan_Mesh"):
                _insert_distal_depth(nt, bsdf.inputs["Base Color"], min_mult=0.80, max_y=420.0)
            for n in nt.nodes:
                if n.type == "BUMP" and n.name not in ("HQ_MicroBump", "HQ_MemBump") and not n.get("_hq_bump_boosted"):
                    n.inputs["Strength"].default_value = min(0.45, n.inputs["Strength"].default_value * 1.25)
                    n["_hq_bump_boosted"] = True
            tuned_mem += 1

    return {"proteins": tuned_prot, "membranes": tuned_mem}


def _find_layer_collection(lc, cname: str):
    if lc.collection.name == cname:
        return lc
    for ch in lc.children:
        res = _find_layer_collection(ch, cname)
        if res is not None:
            return res
    return None


def _wire_hq_glare(scene: bpy.types.Scene, look_tier: str, keyframed_fade: bool = False) -> None:
    """Wire high-quality Fog Glow upstream of HUD_Overlay (keyframed fade-to-0 before Act 8/9)."""
    nt = scene.compositing_node_group
    if nt is None or look_tier not in ("med", "high", "cinema") or nt.nodes.get("HQ_Glare") is not None:
        return
    out_node = next((n for n in nt.nodes if n.type == "GROUP_OUTPUT"), None)
    ao_hud = None
    if out_node is not None:
        for inp in out_node.inputs:
            if inp.is_linked and inp.links[0].from_node.type == "ALPHAOVER":
                ao_hud = inp.links[0].from_node
                break
    if ao_hud is None or not ao_hud.inputs["Background"].is_linked:
        return
    bg_src = ao_hud.inputs["Background"].links[0].from_socket
    gl = nt.nodes.new("CompositorNodeGlare")
    gl.name = "HQ_Glare"
    gl.inputs["Type"].default_value = "Fog Glow"
    gl.inputs["Quality"].default_value = "High"
    gl.inputs["Threshold"].default_value = 1.15 if look_tier in ("med", "cinema") else 1.05
    gl.inputs["Size"].default_value = 0.50 if look_tier == "cinema" else (0.55 if look_tier == "high" else 0.48)
    base_str = 0.15 if look_tier == "cinema" else (0.22 if look_tier == "high" else 0.14)
    gl.inputs["Strength"].default_value = base_str
    if keyframed_fade:
        end_f = max(int(scene.frame_end), 4335)
        for f, sv in ((1, base_str), (3170, base_str), (3380, 0.0), (end_f, 0.0)):
            gl.inputs["Strength"].default_value = sv
            gl.inputs["Strength"].keyframe_insert(data_path="default_value", frame=f)
        _set_smooth_clamped_handles(nt)
    nt.links.new(bg_src, gl.inputs["Image"])
    nt.links.new(gl.outputs["Image"], ao_hud.inputs["Background"])


def _query_active_gpu_platform() -> str:
    try:
        import gpu  # noqa: PLC0415

        return f"{gpu.platform.device_type_get()} / {gpu.platform.renderer_get()}"
    except Exception:
        return "unknown"


def _set_gn_modifier_float(mod: bpy.types.Modifier, socket_name: str, value: float) -> bool:
    """Set a Geometry Nodes float input socket by display name (Blender 5.3+ & legacy fallback)."""
    ng = getattr(mod, "node_group", None)
    if ng is None:
        return False
    ident = None
    for item in ng.interface.items_tree:
        if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name == socket_name:
            ident = item.identifier
            break
    if ident is None:
        return False
    props = getattr(mod, "properties", None)
    inputs = getattr(props, "inputs", None) if props is not None else None
    sock = getattr(inputs, ident, None) if inputs is not None else None
    if sock is not None and hasattr(sock, "value"):
        sock.value = float(value)
        return True
    try:
        mod[ident] = float(value)
        return True
    except Exception:
        return False


def apply_act8_geometry_fixes() -> dict:
    """Fix Cytoplasmic_Lining Boolean coplanar glitch and rim TssJLM pop-in during Act 8."""
    cyto_solver = None
    cyto_obj = bpy.data.objects.get("Cytoplasmic_Lining")
    if cyto_obj is not None:
        cut_mod = cyto_obj.modifiers.get("Cutaway")
        if cut_mod is not None and cut_mod.type == "BOOLEAN":
            cut_mod.solver = "EXACT"
            cyto_obj.update_tag()
            cyto_solver = cut_mod.solver

    rim_sites_updated = 0
    for site_num in (10, 11, 13, 14):
        for suffix in ("Membrane_TssJLM", "Sheath_TssBC"):
            obj = bpy.data.objects.get(f"T6SS_Site_{site_num:02d}_{suffix}")
            if obj is None:
                continue
            for mod in obj.modifiers:
                if mod.type == "NODES" and _set_gn_modifier_float(mod, "Keep_Assembled_Rim", 1.0):
                    obj.update_tag()
                    rim_sites_updated += 1
                    break

    return {"cyto_solver": cyto_solver, "rim_sites_updated": rim_sites_updated}


def apply_act8_transition_variant(scene: bpy.types.Scene, variant: str = "v1") -> str:
    """Apply Act 8 transition variant (v1 liner fade is default; old restores NG_Fluorescence_Master link)."""
    var = (variant or "v1").strip().lower()
    if var == "old":
        for mname in ("Mat_Cytoplasm_Lining", "Mat_Inner_Membrane"):
            mat = bpy.data.materials.get(mname)
            if mat is None or not mat.node_tree:
                continue
            nt = mat.node_tree
            mix_dc = nt.nodes.get("Dark_Cytosol_Mix")
            if mix_dc is None:
                continue
            grp_dc = next(
                (
                    n
                    for n in nt.nodes
                    if n.type == "GROUP"
                    and getattr(n, "node_tree", None) is not None
                    and n.node_tree.name == "NG_Fluorescence_Master"
                    and "Dark_Cytosol_Mode" in n.outputs
                ),
                None,
            )
            if grp_dc is not None:
                nt.links.new(grp_dc.outputs["Dark_Cytosol_Mode"], mix_dc.inputs["Fac"])
        return "old"
    if var not in ("v1", "v2", "v3"):
        raise ValueError(f"Unsupported Act 8 variant: {variant!r}")

    end_f = max(int(scene.frame_end), 4335)

    # All variants (v1, v2, v3) keep Mat_Cytoplasm_Lining & Mat_Inner_Membrane opaque until lights finish dimming
    for mname in ("Mat_Cytoplasm_Lining", "Mat_Inner_Membrane"):
        mat = bpy.data.materials.get(mname)
        if mat is None or not mat.node_tree:
            continue
        nt = mat.node_tree
        mix_dc = nt.nodes.get("Dark_Cytosol_Mix")
        if mix_dc is None:
            continue
        val_n = nt.nodes.get("Act8_Liner_Fade")
        if val_n is None:
            val_n = nt.nodes.new("ShaderNodeValue")
            val_n.name = "Act8_Liner_Fade"
        # Clear any existing Act8_Liner_Fade keyframes cleanly
        ad = getattr(nt, "animation_data", None)
        dp = 'nodes["Act8_Liner_Fade"].outputs[0].default_value'
        if ad and ad.action:
            if hasattr(ad.action, "layers"):
                for ly in ad.action.layers:
                    for st in ly.strips:
                        for cb in st.channelbags:
                            for fc in [c for c in cb.fcurves if c.data_path == dp]:
                                cb.fcurves.remove(fc)
            elif hasattr(ad.action, "fcurves"):
                for fc in [c for c in ad.action.fcurves if c.data_path == dp]:
                    ad.action.fcurves.remove(fc)
        for f, lv in ((1, 0.0), (3365, 0.0), (3420, 1.0), (end_f, 1.0)):
            val_n.outputs[0].default_value = lv
            val_n.outputs[0].keyframe_insert(data_path="default_value", frame=f)
        _set_smooth_clamped_handles(nt)
        nt.links.new(val_n.outputs[0], mix_dc.inputs["Fac"])

    mat_om = bpy.data.materials.get("Mat_Outer_Membrane")
    if mat_om is not None and mat_om.node_tree:
        nt_om = mat_om.node_tree
        em_rim = next((n for n in nt_om.nodes if n.type == "EMISSION"), None)
        if var == "v2" and em_rim is not None:
            em_rim.inputs["Strength"].default_value = 0.14
            mix_rim = next(
                (
                    n
                    for n in nt_om.nodes
                    if n.type == "MIX_SHADER"
                    and len(n.inputs) > 2
                    and n.inputs[2].is_linked
                    and n.inputs[2].links[0].from_node == em_rim
                ),
                None,
            )
            if mix_rim is not None and mix_rim.inputs["Fac"].is_linked and nt_om.nodes.get("Act8_ExtOnly_Mul") is None:
                orig_fac = mix_rim.inputs["Fac"].links[0].from_socket
                geom = nt_om.nodes.new("ShaderNodeNewGeometry")
                geom.name = "Act8_ExtOnly_Geom"
                sub = nt_om.nodes.new("ShaderNodeMath")
                sub.name = "Act8_ExtOnly_Sub"
                sub.operation = "SUBTRACT"
                sub.use_clamp = True
                sub.inputs[0].default_value = 1.0
                nt_om.links.new(geom.outputs["Backfacing"], sub.inputs[1])
                mul = nt_om.nodes.new("ShaderNodeMath")
                mul.name = "Act8_ExtOnly_Mul"
                mul.operation = "MULTIPLY"
                mul.use_clamp = True
                nt_om.links.new(orig_fac, mul.inputs[0])
                nt_om.links.new(sub.outputs["Value"], mul.inputs[1])
                nt_om.links.new(mul.outputs["Value"], mix_rim.inputs["Fac"])
        elif var == "v3" and em_rim is not None:
            em_rim.inputs["Strength"].default_value = 0.0

    return var


def apply_eevee_cinema_lookdev(scene: bpy.types.Scene, args: argparse.Namespace) -> dict:
    """Apply EEVEE_Cinema look-dev: hero/pool contrast, jittered optical DOF, full-res RT, Fog Glow & crisp HUD."""
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.use_motion_blur = False

    look_tier = getattr(args, "look", "cinema") or "cinema"
    enable_dof = bool(getattr(args, "dof", False))
    fast_eevee = bool(getattr(args, "eevee_fast", False))
    samples = int(args.samples) if args.samples is not None else 64

    ev = scene.eevee
    ev.taa_render_samples = samples
    if hasattr(ev, "use_raytracing"):
        ev.use_raytracing = True
    if hasattr(ev, "ray_tracing_method"):
        ev.ray_tracing_method = "SCREEN"
    if hasattr(ev, "ray_tracing_options"):
        rto = ev.ray_tracing_options
        if hasattr(rto, "resolution_scale"):
            rto.resolution_scale = "2" if fast_eevee else "1"
        if hasattr(rto, "screen_trace_quality"):
            rto.screen_trace_quality = 0.25 if fast_eevee else 0.5
        if hasattr(rto, "use_denoise"):
            rto.use_denoise = True
    if hasattr(ev, "use_fast_gi"):
        ev.use_fast_gi = False
    if hasattr(ev, "use_shadows"):
        ev.use_shadows = True
    if hasattr(ev, "shadow_ray_count"):
        ev.shadow_ray_count = 2 if fast_eevee else 4
    if hasattr(ev, "shadow_step_count"):
        ev.shadow_step_count = 6 if fast_eevee else 8
    if hasattr(ev, "shadow_resolution_scale"):
        ev.shadow_resolution_scale = 1.0
    if hasattr(ev, "shadow_pool_size"):
        ev.shadow_pool_size = "512" if fast_eevee else "1024"
    if hasattr(ev, "use_overscan"):
        ev.use_overscan = True
    if hasattr(ev, "overscan_size"):
        ev.overscan_size = 5.0
    if hasattr(ev, "use_bokeh_jittered"):
        ev.use_bokeh_jittered = True
    if hasattr(ev, "bokeh_max_size"):
        ev.bokeh_max_size = 140.0 if fast_eevee else 100.0
    if hasattr(ev, "bokeh_overblur"):
        ev.bokeh_overblur = 10.0 if fast_eevee else 5.0
    if hasattr(ev, "bokeh_threshold"):
        ev.bokeh_threshold = 1.0

    _configure_world_ambient(scene, look_tier=look_tier)
    col_light = bpy.data.collections.get("Lighting") or scene.collection
    for ob in list(bpy.data.objects):
        if ob.type == "LIGHT":
            if ob.animation_data:
                ob.animation_data_clear()
            if ob.data and ob.data.animation_data:
                ob.data.animation_data_clear()
            bpy.data.objects.remove(ob, do_unlink=True)

    cell_ctr = Vector((0.0, 0.0, -40.0))
    hero_ctr = Vector((40.0, 0.0, -120.0))
    rig_specs = [
        ("LD_Key_Light", (-1600.0, -3200.0, +2300.0), cell_ctr, 2.8e8 * 1.12, 1100.0, (1.0, 0.94, 0.85), True),
        ("LD_Fill_Light", (+2400.0, -3400.0, -900.0), cell_ctr, 5.0e7 * 0.78, 2400.0, (0.50, 0.74, 1.0), False),
        ("LD_Rim_Light", (-300.0, +2900.0, +2100.0), cell_ctr, 1.6e8 * 1.35, 1800.0, (0.74, 0.92, 1.0), False),
        ("LD_Hero_Accent", (-1900.0, -1800.0, +1600.0), hero_ctr, 7.2e7, 900.0, (1.0, 0.96, 0.88), True),
    ]
    variant = (getattr(args, "variant", None) or os.environ.get("T6SS_VARIANT", "full")).strip().lower()
    if variant != "short":
        rig_specs.append(
            ("LD_Flagellum_Fill", (-4000.0, -3400.0, +900.0), (-3500.0, 0.0, -250.0), 1.2e8, 3000.0, (0.84, 0.94, 1.0), False)
        )
    end_f = max(int(scene.frame_end), 4335)
    for name, loc, tgt, base_e, sz, col_rgb, shadow in rig_specs:
        lo = _add_studio_area(col_light, name, loc, tgt, base_e, sz, col_rgb, shadow, shape="DISK")
        for f, e_val in ((1, base_e), (3170, base_e), (3350, 0.18 * base_e), (3420, 0.0), (end_f, 0.0)):
            lo.data.energy = e_val
            lo.data.keyframe_insert(data_path="energy", frame=f)
        _set_smooth_clamped_handles(lo.data)

    pt_d = bpy.data.lights.new("Cutaway_Interior_Data", type="POINT")
    pt_d.energy = 2.4e6
    pt_d.shadow_soft_size = 240.0
    pt_d.color = (1.0, 0.95, 0.88)
    pt_d.use_shadow = False
    pt_o = bpy.data.objects.new("Cutaway_Interior_Glow", pt_d)
    pt_o.location = (0.0, -20.0, 60.0)
    col_light.objects.link(pt_o)
    for f, e_val in ((1, 2.4e6), (3170, 2.4e6), (3350, 0.18 * 2.4e6), (3420, 0.0), (end_f, 0.0)):
        pt_o.data.energy = e_val
        pt_o.data.keyframe_insert(data_path="energy", frame=f)
    _set_smooth_clamped_handles(pt_o.data)

    ao_tuned = apply_cycles_material_lookdev(
        bpy.data.materials, prefixes=DEFAULT_AO_PREFIXES, ao_factor=0.28, ao_samples=int(args.ao_samples)
    )
    subsurf_info = apply_molecular_subsurf(look_tier, fast_eevee=fast_eevee)
    shader_info = apply_tiered_biological_shaders(
        bpy.data.materials, look_tier=look_tier, ao_samples=int(args.ao_samples), fast_eevee=fast_eevee
    )

    _wire_hq_glare(scene, look_tier=look_tier, keyframed_fade=True)

    hud_scene = None
    if enable_dof:
        hud_scene = setup_isolated_eevee_hud_scene(scene)
    variant_ev = (getattr(args, "variant", None) or os.environ.get("T6SS_VARIANT", "full")).strip().lower()
    dof_info = configure_cinematic_dof(scene, enable_dof=enable_dof, dof_k_mult=(1.35 if fast_eevee else 1.0), variant=variant_ev)

    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    for f, ex_val in ((1, 0.15), (3170, 0.15), (3420, 0.0), (end_f, 0.0)):
        scene.view_settings.exposure = ex_val
        scene.view_settings.keyframe_insert(data_path="exposure", frame=f)
    _set_smooth_clamped_handles(scene)

    act8_var = apply_act8_transition_variant(scene, getattr(args, "act8_variant", "v1"))

    for sc_sync in bpy.data.scenes:
        for vl_sync in sc_sync.view_layers:
            vl_sync.update()
    bpy.context.evaluated_depsgraph_get()

    return {
        "engine": "BLENDER_EEVEE",
        "look": look_tier,
        "act8_variant": act8_var,
        "eevee_fast": fast_eevee,
        "dof": dof_info["dof"],
        "dof_k": dof_info["dof_k"],
        "bokeh_jittered": bool(getattr(ev, "use_bokeh_jittered", False)),
        "hud_scene": hud_scene.name if hud_scene is not None else None,
        "subsurf": subsurf_info,
        "shaders": shader_info,
        "taa_render_samples": samples,
        "ao_samples": int(args.ao_samples),
        "ao_tuned": ao_tuned,
        "gpu": _query_active_gpu_platform(),
        "gpu_backend": str(getattr(bpy.context.preferences.system, "gpu_backend", "unknown")),
        "gpu_device": str(getattr(bpy.context.preferences.system, "gpu_preferred_device", "AUTO")),
    }


def setup_isolated_eevee_hud_scene(scene: bpy.types.Scene) -> bpy.types.Scene:
    """Move HUD cards & copyright into a separate zero-DOF EEVEE Scene_HUD for single-pass sharpness."""
    cam = bpy.data.objects.get("Camera_Narrative") or scene.camera
    sc_hud = bpy.data.scenes.get("Scene_HUD") or bpy.data.scenes.new("Scene_HUD")
    sc_hud.render.engine = "BLENDER_EEVEE"
    sc_hud.eevee.taa_render_samples = 8
    for attr in ("use_raytracing", "use_gtao", "use_shadows"):
        if hasattr(sc_hud.eevee, attr):
            setattr(sc_hud.eevee, attr, False)
    sc_hud.render.resolution_x = scene.render.resolution_x
    sc_hud.render.resolution_y = scene.render.resolution_y
    sc_hud.render.resolution_percentage = scene.render.resolution_percentage
    sc_hud.render.film_transparent = True
    sc_hud.render.use_motion_blur = False
    sc_hud.display_settings.display_device = "sRGB"
    sc_hud.view_settings.view_transform = "AgX"
    sc_hud.view_settings.look = "AgX - Medium High Contrast"
    sc_hud.view_settings.exposure = 0.0

    cam_hud = bpy.data.objects.get("Camera_HUD_NoDOF")
    if cam_hud is None:
        cam_hud_d = cam.data.copy()
        cam_hud_d.name = "Camera_HUD_NoDOF"
        cam_hud_d.dof.use_dof = False
        cam_hud = bpy.data.objects.new("Camera_HUD_NoDOF", cam_hud_d)
        cam_hud.parent = cam
        cam_hud.location = (0.0, 0.0, 0.0)
        cam_hud.rotation_euler = (0.0, 0.0, 0.0)
    else:
        cam_hud.data.dof.use_dof = False
    if cam.name not in sc_hud.collection.objects:
        sc_hud.collection.objects.link(cam)
    if cam_hud.name not in sc_hud.collection.objects:
        sc_hud.collection.objects.link(cam_hud)
    sc_hud.camera = cam_hud

    for col_name in ("Annotations_HUD", "Annotations_HUD_FluorOverlay"):
        col_h = bpy.data.collections.get(col_name)
        if col_h is not None and col_h.name not in sc_hud.collection.children:
            sc_hud.collection.children.link(col_h)

    vl_main = scene.view_layers["ViewLayer"]
    for col_name in ("Annotations_HUD", "Annotations_HUD_FluorOverlay"):
        lc = _find_layer_collection(vl_main.layer_collection, col_name)
        if lc is not None:
            lc.exclude = True
    vl_hud = scene.view_layers.get("HUD_Overlay")
    if vl_hud is not None:
        vl_hud.use = False

    nt = scene.compositing_node_group
    if nt is not None:
        for n in nt.nodes:
            if n.type == "R_LAYERS" and (n.layer == "HUD_Overlay" or n.scene == sc_hud):
                n.scene = sc_hud
                n.layer = sc_hud.view_layers[0].name

    main_scene_name = scene.name
    for h_list in (bpy.app.handlers.frame_change_pre, bpy.app.handlers.render_pre):
        for fn in list(h_list):
            if getattr(fn, "_t6ss_sync_hud", False):
                h_list.remove(fn)

    def _sync_hud_frame_fc(sc, depsgraph=None):
        if sc.name != main_scene_name:
            return
        if abs(getattr(sc, "frame_subframe", 0.0)) > 1e-4:
            return
        sc_h = bpy.data.scenes.get("Scene_HUD")
        if sc_h is not None and (sc_h.frame_current != sc.frame_current or abs(sc_h.frame_subframe) > 1e-6):
            sc_h.frame_set(sc.frame_current, subframe=0.0)

    def _sync_hud_frame_rp(sc, depsgraph=None):
        if sc.name != main_scene_name:
            return
        sc_h = bpy.data.scenes.get("Scene_HUD")
        if sc_h is not None:
            sc_h.frame_set(sc.frame_current, subframe=0.0)

    _sync_hud_frame_fc._t6ss_sync_hud = True
    _sync_hud_frame_rp._t6ss_sync_hud = True
    bpy.app.handlers.frame_change_pre.append(_sync_hud_frame_fc)
    bpy.app.handlers.render_pre.append(_sync_hud_frame_rp)

    for sc_sync in (scene, sc_hud):
        for vl_sync in sc_sync.view_layers:
            vl_sync.update()
    sc_hud.frame_set(scene.frame_current, subframe=0.0)
    return sc_hud


DOF_BASE_K = 0.013


def configure_cinematic_dof(
    scene: bpy.types.Scene,
    enable_dof: bool = False,
    dof_k_mult: float = 1.0,
    variant: str | None = None,
) -> dict:
    """Configure keyframed per-act optical bokeh DOF (ramping clean before seam) and keep motion blur off."""
    end_f = max(int(scene.frame_end), 4335)
    cam = bpy.data.objects.get("Camera_Narrative") or scene.camera
    k_base = DOF_BASE_K * float(dof_k_mult)
    var = (variant or os.environ.get("T6SS_VARIANT", "full")).strip().lower()

    if enable_dof and cam is not None:
        cam.data.dof.use_dof = True
        cam.data.dof.aperture_blades = 7
        cam.data.dof.aperture_ratio = 1.0
        if cam.data.animation_data:
            cam.data.animation_data_clear()
        half_lens_m = 0.5 * float(cam.data.lens) * 1e-3
        intro_kfs = (
            (
                (1, 4875.0, 0.55),
                (765, 4875.0, 0.55),
                (830, 4875.0, 0.55),
                (925, 4350.0, 1.00),
            )
            if var == "short"
            else (
                (1, 9600.0, 0.35),
                (210, 9600.0, 0.35),
                (315, 4187.5, 0.70),
                (425, 4187.5, 0.70),
                (480, 360.0, 1.00),
                (735, 360.0, 1.00),
                (795, 4350.0, 1.00),
            )
        )
        dof_keyframes = intro_kfs + (
            (1085, 4350.0, 1.00),
            (1125, 2780.0, 1.00),
            (1415, 2780.0, 1.00),
            (1465, 213.75, 1.00),
            (1665, 213.75, 1.00),
            (1725, 431.25, 0.875),
            (1835, 431.25, 0.875),
            (1880, 4187.5, 0.78),
            (2005, 4187.5, 0.78),
            (2065, 2300.0, 1.00),
            (2885, 2300.0, 1.00),
            (2950, 4187.5, 0.50),
            (3170, 4187.5, 0.50),
            (3250, 4187.5, 0.20),
            (3330, 4187.5, 0.05),
            (3380, 4187.5, 0.00),
            (end_f, 4187.5, 0.00),
        )
        for f, fd, rel_w in dof_keyframes:
            cam.data.dof.focus_distance = float(fd)
            if rel_w > 0.0:
                k_eff = k_base * float(rel_w)
                fs = half_lens_m / (k_eff * float(fd))
            else:
                fs = 16.0
            cam.data.dof.aperture_fstop = float(fs)
            cam.data.dof.keyframe_insert(data_path="focus_distance", frame=f)
            cam.data.dof.keyframe_insert(data_path="aperture_fstop", frame=f)
        _set_smooth_clamped_handles(cam.data)
    elif cam is not None:
        cam.data.dof.use_dof = False

    scene.render.use_motion_blur = False
    return {"dof": bool(enable_dof), "dof_k": (k_base if enable_dof else 0.0)}


def apply_cycles_option3_lookdev(scene: bpy.types.Scene, args: argparse.Namespace) -> dict:
    """Apply Option 3 Cycles path tracing, tiered look-dev shaders/lighting, and optional optical DOF."""
    dev_info = configure_cycles_device(
        scene,
        device_pref=args.device,
        gpu_index=getattr(args, "gpu_index", None),
    )
    look_tier = getattr(args, "look", "standard") or "standard"
    enable_dof = bool(getattr(args, "dof", False))

    _configure_world_ambient(scene, look_tier=look_tier)
    col_light = bpy.data.collections.get("Lighting") or scene.collection
    for ob in list(bpy.data.objects):
        if ob.type == "LIGHT":
            if ob.animation_data:
                ob.animation_data_clear()
            if ob.data and ob.data.animation_data:
                ob.data.animation_data_clear()
            bpy.data.objects.remove(ob, do_unlink=True)

    cell_ctr = Vector((0.0, 0.0, -40.0))
    hero_ctr = Vector((40.0, 0.0, -120.0))
    light_shape = "DISK" if look_tier in ("med", "high") else "SQUARE"
    key_mult = 1.12 if look_tier == "high" else (1.05 if look_tier == "med" else 1.0)
    rim_mult = 1.30 if look_tier == "high" else (1.15 if look_tier == "med" else 1.0)
    fill_mult = 0.85 if look_tier == "high" else 1.0
    rim_col = (0.74, 0.92, 1.0) if look_tier == "high" else (0.84, 0.95, 1.0)

    rig_specs = [
        ("LD_Key_Light", (-1600.0, -3200.0, +2300.0), cell_ctr, 2.8e8 * key_mult, 1100.0, (1.0, 0.93, 0.83), True),
        ("LD_Fill_Light", (+2400.0, -3400.0, -900.0), cell_ctr, 5.0e7 * fill_mult, 2400.0, (0.50, 0.74, 1.0), False),
        ("LD_Rim_Light", (-300.0, +2900.0, +2100.0), cell_ctr, 1.6e8 * rim_mult, 1800.0, rim_col, False),
        ("LD_Hero_Accent", (-1900.0, -1800.0, +1600.0), hero_ctr, 6.5e7, 900.0, (1.0, 0.96, 0.88), True),
    ]
    variant = (getattr(args, "variant", None) or os.environ.get("T6SS_VARIANT", "full")).strip().lower()
    if variant != "short":
        rig_specs.append(
            ("LD_Flagellum_Fill", (-4000.0, -3400.0, +900.0), (-3500.0, 0.0, -250.0), 1.2e8, 3000.0, (0.84, 0.94, 1.0), False)
        )
    end_f = max(int(scene.frame_end), 4335)
    for name, loc, tgt, base_e, sz, col_rgb, shadow in rig_specs:
        lo = _add_studio_area(col_light, name, loc, tgt, base_e, sz, col_rgb, shadow, shape=light_shape)
        for f, e_val in ((1, base_e), (3170, base_e), (3350, 0.18 * base_e), (3420, 0.0), (end_f, 0.0)):
            lo.data.energy = e_val
            lo.data.keyframe_insert(data_path="energy", frame=f)
        _set_smooth_clamped_handles(lo.data)

    ao_tuned = apply_cycles_material_lookdev(
        bpy.data.materials, prefixes=DEFAULT_AO_PREFIXES, ao_factor=0.25, ao_samples=int(args.ao_samples)
    )
    subsurf_info = apply_molecular_subsurf(look_tier)
    shader_info = apply_tiered_biological_shaders(
        bpy.data.materials, look_tier=look_tier, ao_samples=int(args.ao_samples)
    )

    _wire_hq_glare(scene, look_tier=look_tier, keyframed_fade=False)

    hud_scene = None
    if enable_dof:
        hud_scene = setup_isolated_eevee_hud_scene(scene)
    dof_info = configure_cinematic_dof(scene, enable_dof=enable_dof, dof_k_mult=1.0, variant=variant)

    # Preserve transparent film + Comp_Fluorescence_PSF so Act 8/9 transition & HUD_Overlay work identically
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    for f, ex_val in ((1, 0.25), (3170, 0.25), (3420, 0.0), (end_f, 0.0)):
        scene.view_settings.exposure = ex_val
        scene.view_settings.keyframe_insert(data_path="exposure", frame=f)
    _set_smooth_clamped_handles(scene)

    act8_var = apply_act8_transition_variant(scene, getattr(args, "act8_variant", "v1"))

    samples = int(args.samples) if args.samples is not None else 36
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = float(args.adaptive_threshold)
    scene.cycles.use_denoising = True
    if hasattr(scene.cycles, "denoiser"):
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = scene.cycles.device == "GPU"
    scene.cycles.max_bounces = int(args.max_bounces)
    scene.cycles.diffuse_bounces = int(args.diffuse_bounces)
    scene.cycles.glossy_bounces = int(args.glossy_bounces)
    scene.cycles.transmission_bounces = int(args.transmission_bounces)
    scene.cycles.transparent_max_bounces = int(args.transparent_bounces)
    scene.render.use_persistent_data = not bool(args.no_persistent_data)

    for sc_sync in bpy.data.scenes:
        for vl_sync in sc_sync.view_layers:
            vl_sync.update()
    bpy.context.evaluated_depsgraph_get()

    return {
        "engine": "CYCLES",
        "look": look_tier,
        "act8_variant": act8_var,
        "dof": dof_info["dof"],
        "dof_k": dof_info["dof_k"],
        "hud_scene": hud_scene.name if hud_scene is not None else None,
        "subsurf": subsurf_info,
        "shaders": shader_info,
        "device": dev_info,
        "samples": samples,
        "adaptive_threshold": float(args.adaptive_threshold),
        "bounces": (
            int(args.max_bounces),
            int(args.diffuse_bounces),
            int(args.glossy_bounces),
            int(args.transmission_bounces),
            int(args.transparent_bounces),
        ),
        "ao_samples": int(args.ao_samples),
        "ao_tuned": ao_tuned,
        "persistent_data": scene.render.use_persistent_data,
    }


def blend_seam_sequence(
    frames_dir: str,
    eevee_dir: str,
    seam_start: int,
    seam_end: int,
    marker_file: str | None = None,
    frames_subset: list[int] | None = None,
) -> int:
    """Cosine cross-fade Cycles PNGs in frames_dir toward EEVEE PNGs in eevee_dir."""
    import json
    import math
    import numpy as np

    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from render_sim_worker import load_into_buffer, save_png_u8

    n_seam = seam_end - seam_start + 1
    if n_seam <= 0:
        return 0

    iter_frames = (
        sorted({int(f) for f in frames_subset if seam_start <= int(f) <= seam_end})
        if frames_subset is not None
        else list(range(seam_start, seam_end + 1))
    )
    if not iter_frames:
        return 0

    first_cyc = os.path.join(frames_dir, f"frame_{iter_frames[0]:05d}.png")
    if not os.path.isfile(first_cyc):
        raise FileNotFoundError(f"Missing Cycles seam start frame: {first_cyc}")
    probe = bpy.data.images.load(first_cyc)
    w, h = probe.size
    bpy.data.images.remove(probe)

    buf_cyc = np.empty(w * h * 4, dtype=np.float32)
    buf_eev = np.empty(w * h * 4, dtype=np.float32)
    raw_buf = np.zeros((h, 1 + w * 3), dtype=np.uint8)

    blended = 0
    for f in iter_frames:
        p_cyc = os.path.join(frames_dir, f"frame_{f:05d}.png")
        p_eev = os.path.join(eevee_dir, f"frame_{f:05d}.png")
        if not os.path.isfile(p_cyc):
            raise FileNotFoundError(f"Missing Cycles frame for seam blend: {p_cyc}")
        if not os.path.isfile(p_eev):
            raise FileNotFoundError(f"Missing EEVEE frame for seam blend: {p_eev}")

        load_into_buffer(p_cyc, buf_cyc, w, h)
        load_into_buffer(p_eev, buf_eev, w, h)

        # Open-interval normalized step gives zero-slope ease toward u=1.0 at seam_end + 1.
        u = float(f - seam_start + 1) / float(n_seam + 1)
        alpha = 0.5 * (1.0 - math.cos(math.pi * u))

        cyc_rgb = buf_cyc.reshape(h, w, 4)[::-1, :, :3]
        eev_rgb = buf_eev.reshape(h, w, 4)[::-1, :, :3]
        mix_rgb = np.clip((1.0 - alpha) * cyc_rgb + alpha * eev_rgb, 0.0, 1.0)
        out_u8 = np.rint(mix_rgb * 255.0).astype(np.uint8)
        save_png_u8(out_u8, p_cyc, raw_buf=raw_buf)
        blended += 1

    if marker_file:
        os.makedirs(os.path.dirname(os.path.abspath(marker_file)), exist_ok=True)
        with open(marker_file, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "seam_start": int(seam_start),
                    "seam_end": int(seam_end),
                    "frames_blended": blended,
                },
                fh,
                indent=2,
            )
    print(
        f"[render_override] Blended Cycles->EEVEE cosine seam {seam_start}..{seam_end} "
        f"({blended} frames, {w}x{h})",
        flush=True,
    )
    return blended


def main() -> int:
    args = parse_args(sys.argv)
    if args.blend_seam:
        if not args.frames_dir or not args.eevee_dir or args.seam_end < args.seam_start:
            raise ValueError("--blend-seam requires valid --frames-dir, --eevee-dir, --seam-start, --seam-end")
        subset = None
        if args.frames.strip():
            subset = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
        blend_seam_sequence(
            args.frames_dir,
            args.eevee_dir,
            args.seam_start,
            args.seam_end,
            args.marker_file or None,
            frames_subset=subset,
        )
        return 0

    scene = bpy.context.scene
    scene.render.use_overwrite = not bool(args.no_overwrite)

    if args.res_w is not None or args.res_h is not None:
        if args.res_w is None or args.res_h is None or int(args.res_w) <= 0 or int(args.res_h) <= 0:
            raise ValueError(f"Both --res-w and --res-h must be positive integers, got {args.res_w}x{args.res_h}")
        scene.render.resolution_x = int(args.res_w)
        scene.render.resolution_y = int(args.res_h)
        scene.render.resolution_percentage = 100
        if int(args.res_w) != 1920 and scene.compositing_node_group is not None:
            blur_scale = float(args.res_w) / 1920.0
            for node in scene.compositing_node_group.nodes:
                if node.type == "BLUR" and "Size" in node.inputs and not node.get("_t6ss_res_scaled"):
                    sx, sy = node.inputs["Size"].default_value
                    node.inputs["Size"].default_value = (float(sx) * blur_scale, float(sy) * blur_scale)
                    node["_t6ss_res_scaled"] = True

    geom_fixes = apply_act8_geometry_fixes()

    if args.engine == "cycles":
        info = apply_cycles_option3_lookdev(scene, args)
        info["resolution"] = f"{scene.render.resolution_x}x{scene.render.resolution_y}"
        info["geom_fixes"] = geom_fixes
        print(f"[render_override] {info}", flush=True)
    else:
        look_tier = getattr(args, "look", "standard") or "standard"
        enable_dof = bool(getattr(args, "dof", False))
        if look_tier == "cinema" or enable_dof:
            info = apply_eevee_cinema_lookdev(scene, args)
            info["resolution"] = f"{scene.render.resolution_x}x{scene.render.resolution_y}"
            info["overwrite"] = scene.render.use_overwrite
            info["geom_fixes"] = geom_fixes
            print(f"[render_override] {info}", flush=True)
        else:
            scene.render.engine = "BLENDER_EEVEE"
            scene.render.use_motion_blur = False
            if args.samples is not None:
                scene.eevee.taa_render_samples = int(args.samples)
            subsurf_info = apply_molecular_subsurf(look_tier)
            act8_var = apply_act8_transition_variant(scene, getattr(args, "act8_variant", "v1"))
            for sc_sync in bpy.data.scenes:
                for vl_sync in sc_sync.view_layers:
                    vl_sync.update()
            bpy.context.evaluated_depsgraph_get()
            print(
                f"[render_override] engine=BLENDER_EEVEE look={look_tier} act8_variant={act8_var} subsurf={subsurf_info} "
                f"geom_fixes={geom_fixes} taa_render_samples={scene.eevee.taa_render_samples} "
                f"res={scene.render.resolution_x}x{scene.render.resolution_y} overwrite={scene.render.use_overwrite} "
                f"gpu={_query_active_gpu_platform()}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    # Never raise SystemExit(0): when invoked before `-s <ws> -e <we> -a`,
    # SystemExit(0) terminates Blender before the animation render begins.
    _rc = main()
    if _rc:
        raise SystemExit(_rc)
