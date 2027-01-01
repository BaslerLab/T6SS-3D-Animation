# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Cycles OptiX cinema lookdev override for T6SS_NewYear_2027.

Run via Blender worker with `--python cycles_newyear_lookdev.py` before `-f <frames>`.
Configured via environment variables:
  NY_CYCLES_PRESET  : "cinema" (128 samples, default) or "fast" (64 samples)
  NY_CYCLES_SAMPLES : Optional explicit sample count override
  NY_RES_W / NY_RES_H / NY_OVERWRITE : Render resolution and overwrite settings
"""

from __future__ import annotations

import math
import os

import bmesh
import bpy
from mathutils import Vector

TOTAL_FRAMES = 750


def _hex_lin(hex_rgb: str) -> tuple[float, float, float]:
    h = hex_rgb.lstrip("#")
    r, g, b = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    s2l = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (s2l(r), s2l(g), s2l(b))


def _set_smooth_clamped_handles(id_data) -> None:
    ad = getattr(id_data, "animation_data", None)
    if ad is None or ad.action is None:
        return
    for layer in getattr(ad.action, "layers", ()):
        for strip in getattr(layer, "strips", ()):
            for bag in getattr(strip, "channelbags", ()):
                for fc in bag.fcurves:
                    for kp in fc.keyframe_points:
                        kp.interpolation = "BEZIER"
                        kp.handle_left_type = "AUTO_CLAMPED"
                        kp.handle_right_type = "AUTO_CLAMPED"


def _clear_all_anim(id_data) -> None:
    ad = getattr(id_data, "animation_data", None)
    if ad is not None:
        id_data.animation_data_clear()


def _configure_cycles_optix_gpu(scene: bpy.types.Scene, preset: str, samples_override: int | None) -> str:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"

    backend_used = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                gpu_devs = [d for d in prefs.devices if getattr(d, "type", "") == backend]
                if gpu_devs:
                    for d in prefs.devices:
                        d.use = (getattr(d, "type", "") == backend)
                    backend_used = f"{backend}({len(gpu_devs)} GPU)"
                    break
            except Exception:
                continue
    except Exception:
        pass

    cy = scene.cycles
    if preset == "fast":
        cy.samples = 64
        cy.adaptive_threshold = 0.025
        cy.max_bounces = 6
        cy.diffuse_bounces = 3
        cy.glossy_bounces = 3
        cy.transmission_bounces = 2
        cy.transparent_max_bounces = 12
    else:
        cy.samples = 128
        cy.adaptive_threshold = 0.012
        cy.max_bounces = 8
        cy.diffuse_bounces = 4
        cy.glossy_bounces = 4
        cy.transmission_bounces = 4
        cy.transparent_max_bounces = 16

    if samples_override is not None and samples_override > 0:
        cy.samples = int(samples_override)

    cy.use_adaptive_sampling = True
    cy.volume_bounces = 0
    cy.sample_clamp_indirect = 8.0
    if hasattr(cy, "use_denoising"):
        cy.use_denoising = True
    if hasattr(cy, "denoiser"):
        try:
            cy.denoiser = "OPTIX"
        except Exception:
            pass
    if hasattr(cy, "denoising_input_passes"):
        try:
            cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        except Exception:
            pass

    # Disable camera motion blur (dynamic Geometry Nodes Selection changes instance indices across subframes)
    scene.render.use_motion_blur = False
    return backend_used


def _setup_midnight_sapphire_world(scene: bpy.types.Scene) -> None:
    """Match EEVEE's flat deep-dark background (#0A162D, 0.28 -> 0.11) for crisp firework contrast."""
    world = scene.world or bpy.data.worlds.new("NY_World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    _clear_all_anim(nt)
    nt.nodes.clear()

    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*_hex_lin("#0A162D"), 1.0)
    for f, sv in ((1, 0.28), (90, 0.28), (160, 0.11), (TOTAL_FRAMES, 0.11)):
        bg.inputs["Strength"].default_value = sv
        bg.inputs["Strength"].keyframe_insert(data_path="default_value", frame=f)
    _set_smooth_clamped_handles(nt)

    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def _setup_volumetric_skybox(scene: bpy.types.Scene) -> None:
    """Keep sky completely dark (remove any volumetric fog box so studio/burst lights don't haze the background)."""
    old_sky = bpy.data.objects.get("NY_Volumetric_SkyBox")
    if old_sky is not None:
        bpy.data.objects.remove(old_sky, do_unlink=True)


def _upgrade_lights_and_materials() -> None:
    # Enable physical ray-traced shadows on burst, muzzle, fill, and rim lights
    for lo in bpy.data.objects:
        if lo.type != "LIGHT" or lo.data is None:
            continue
        if lo.name.startswith(("NY_BurstLight_", "NY_MuzzleLight_")) or lo.name in ("NY_Fill_Light", "NY_Rim_Light", "NY_Key_Light"):
            lo.data.use_shadow = True

    # Wet glossy dual-layer envelope sheen & crisp specular glints on firework sparkles
    for mname in ("Mat_Outer_Membrane", "Mat_Inner_Membrane"):
        mat = bpy.data.materials.get(mname)
        if mat is None or not mat.node_tree:
            continue
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = 0.20
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.72
        if "Coat Roughness" in bsdf.inputs:
            bsdf.inputs["Coat Roughness"].default_value = 0.07
        if "Subsurface Weight" in bsdf.inputs:
            bsdf.inputs["Subsurface Weight"].default_value = 0.10
        if "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = 6.0

    for mat in bpy.data.materials:
        if not mat.name.startswith("Mat_NY_FW_") or not mat.node_tree:
            continue
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = 0.0
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.15
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = 0.25


def _apply_sheath_flash_variant(variant: str) -> str:
    """Apply contraction-coupled sheath emission & interior cytoplasm lighting variant (off, v1, v2, v3)."""
    v = (variant or "v2").strip().lower()
    if v not in ("off", "v1", "v2", "v3"):
        raise ValueError(f"Unsupported NY_SHEATH_FLASH variant: {variant!r} (expected off, v1, v2, v3)")

    light_specs = {
        "v1": ((0.18, 1.0, 0.48), 65.0, 1.6e7, 1.1e7, 6.0, 16.0),
        "v2": (None, 75.0, 2.6e7, 1.5e7, 7.0, 18.0),
        "v3": ((0.35, 1.0, 0.65), 90.0, 4.5e7, 2.4e7, 7.0, 20.0),
    }
    for lo in bpy.data.objects:
        if lo.type != "LIGHT" or lo.data is None or not lo.name.startswith("NY_SheathLight_"):
            continue
        _clear_all_anim(lo.data)
        if v == "off":
            lo.data.energy = 0.0
            lo.data.use_shadow = False
            continue
        col_fixed, soft_sz, e_peak, e_mid, dt_mid, dt_end = light_specs[v]
        tf = float(lo.get("t_fire", 162.0))
        site_rgb = tuple(float(c) for c in lo.get("site_rgb", (0.18, 1.0, 0.48)))
        lo.data.use_shadow = True
        lo.data.shadow_soft_size = soft_sz
        lo.data.color = col_fixed if col_fixed is not None else site_rgb
        for f, ev in ((1, 0.0), (tf - 1.0, 0.0), (tf + 2.0, e_peak), (tf + dt_mid, e_mid), (tf + dt_end, 0.0), (TOTAL_FRAMES, 0.0)):
            lo.data.energy = ev
            lo.data.keyframe_insert(data_path="energy", frame=f)
        _set_smooth_clamped_handles(lo.data)

    mat_specs = (
        ("Mat_Active_Sheath_TssBC", 0.24, (0.16, 0.92, 0.42, 1.0), 1.0),
        ("Mat_Active_Sheath_DarkStrand", 0.16, (0.04, 0.55, 0.22, 1.0), {"v1": 0.70, "v2": 0.75, "v3": 0.80}.get(v, 0.70)),
    )
    gains = {
        "v1": (10.0, 8.0),
        "v2": (14.0, 10.0),
        "v3": (16.0, 24.0),
    }
    for mname, base_e, base_col, dark_mult in mat_specs:
        mat = bpy.data.materials.get(mname)
        if mat is None or not mat.node_tree:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None or "Emission Strength" not in bsdf.inputs or "Emission Color" not in bsdf.inputs:
            continue
        _clear_all_anim(mat)
        _clear_all_anim(nt)
        for sock_name in ("Emission Strength", "Emission Color"):
            for lnk in list(bsdf.inputs[sock_name].links):
                nt.links.remove(lnk)
        for n in list(nt.nodes):
            if n.name.startswith("NY_SF_"):
                nt.nodes.remove(n)

        if v == "off":
            bsdf.inputs["Emission Color"].default_value = base_col
            for f, sv in ((1, 0.0), (95, 0.0), (160, base_e), (TOTAL_FRAMES, base_e)):
                bsdf.inputs["Emission Strength"].default_value = sv
                bsdf.inputs["Emission Strength"].keyframe_insert(data_path="default_value", frame=f)
            _set_smooth_clamped_handles(nt)
            continue

        val_base = nt.nodes.new("ShaderNodeValue")
        val_base.name = "NY_SF_Base"
        for f, sv in ((1, 0.0), (95, 0.0), (160, base_e), (TOTAL_FRAMES, base_e)):
            val_base.outputs[0].default_value = sv
            val_base.outputs[0].keyframe_insert(data_path="default_value", frame=f)
        _set_smooth_clamped_handles(nt)

        at_f = nt.nodes.new("ShaderNodeAttribute")
        at_f.name = "NY_SF_AttrFlash"
        at_f.attribute_type = "INSTANCER"
        at_f.attribute_name = "s_flash"

        at_w = nt.nodes.new("ShaderNodeAttribute")
        at_w.name = "NY_SF_AttrWave"
        at_w.attribute_type = "INSTANCER"
        at_w.attribute_name = "s_wave"

        f_gain, w_gain = gains[v]
        mul_f = nt.nodes.new("ShaderNodeMath")
        mul_f.name = "NY_SF_MulFlash"
        mul_f.operation = "MULTIPLY"
        mul_f.inputs[1].default_value = f_gain * dark_mult
        nt.links.new(at_f.outputs["Fac"], mul_f.inputs[0])

        mul_w = nt.nodes.new("ShaderNodeMath")
        mul_w.name = "NY_SF_MulWave"
        mul_w.operation = "MULTIPLY"
        mul_w.inputs[1].default_value = w_gain * dark_mult
        nt.links.new(at_w.outputs["Fac"], mul_w.inputs[0])

        add_fw = nt.nodes.new("ShaderNodeMath")
        add_fw.name = "NY_SF_AddPulse"
        add_fw.operation = "ADD"
        nt.links.new(mul_f.outputs["Value"], add_fw.inputs[0])
        nt.links.new(mul_w.outputs["Value"], add_fw.inputs[1])

        add_tot = nt.nodes.new("ShaderNodeMath")
        add_tot.name = "NY_SF_AddBase"
        add_tot.operation = "ADD"
        nt.links.new(val_base.outputs[0], add_tot.inputs[0])
        nt.links.new(add_fw.outputs["Value"], add_tot.inputs[1])
        nt.links.new(add_tot.outputs["Value"], bsdf.inputs["Emission Strength"])

        if v == "v1":
            bsdf.inputs["Emission Color"].default_value = (0.18, 1.0, 0.45, 1.0)
        elif v == "v2":
            at_c = nt.nodes.new("ShaderNodeAttribute")
            at_c.name = "NY_SF_AttrSiteCol"
            at_c.attribute_type = "INSTANCER"
            at_c.attribute_name = "site_col"

            fac_c = nt.nodes.new("ShaderNodeMath")
            fac_c.name = "NY_SF_ColFac"
            fac_c.operation = "MULTIPLY"
            fac_c.use_clamp = True
            fac_c.inputs[1].default_value = 1.4
            nt.links.new(at_f.outputs["Fac"], fac_c.inputs[0])

            mix_c = nt.nodes.new("ShaderNodeMix")
            mix_c.name = "NY_SF_MixCol"
            mix_c.data_type = "RGBA"
            mix_c.clamp_factor = True
            mix_c.inputs[6].default_value = (0.16, 0.92, 0.42, 1.0)
            nt.links.new(fac_c.outputs["Value"], mix_c.inputs["Factor"])
            nt.links.new(at_c.outputs["Color"], mix_c.inputs[7])
            nt.links.new(mix_c.outputs[2], bsdf.inputs["Emission Color"])
        else:
            mix_c = nt.nodes.new("ShaderNodeMix")
            mix_c.name = "NY_SF_MixWaveCol"
            mix_c.data_type = "RGBA"
            mix_c.clamp_factor = True
            mix_c.inputs[6].default_value = (0.16, 1.0, 0.50, 1.0)
            mix_c.inputs[7].default_value = (0.78, 1.0, 0.88, 1.0)
            nt.links.new(at_w.outputs["Fac"], mix_c.inputs["Factor"])
            nt.links.new(mix_c.outputs[2], bsdf.inputs["Emission Color"])

    return v


def _setup_cycles_compositor(scene: bpy.types.Scene) -> None:
    old = getattr(scene, "compositing_node_group", None)
    nt = bpy.data.node_groups.new("Comp_NewYear_2027_Cycles", "CompositorNodeTree")
    nt.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")

    rl = nt.nodes.new("CompositorNodeRLayers")

    gl_fog = nt.nodes.new("CompositorNodeGlare")
    gl_fog.name = "NY_Cycles_FogGlow"
    gl_fog.inputs["Type"].default_value = "Fog Glow"
    gl_fog.inputs["Quality"].default_value = "High"
    gl_fog.inputs["Threshold"].default_value = 0.70
    gl_fog.inputs["Size"].default_value = 0.62
    for f, sv in ((1, 0.10), (95, 0.10), (185, 0.32), (450, 0.32), (515, 0.20), (TOTAL_FRAMES, 0.20)):
        gl_fog.inputs["Strength"].default_value = sv
        gl_fog.inputs["Strength"].keyframe_insert(data_path="default_value", frame=f)
    _set_smooth_clamped_handles(nt)

    ld = nt.nodes.new("CompositorNodeLensdist")
    ld.name = "NY_Cycles_LensDist"
    ld.inputs["Distortion"].default_value = 0.0
    ld.inputs["Dispersion"].default_value = 0.003
    ld.inputs["Fit"].default_value = True

    gout = nt.nodes.new("NodeGroupOutput")
    nt.links.new(rl.outputs["Image"], gl_fog.inputs["Image"])
    nt.links.new(gl_fog.outputs["Image"], ld.inputs["Image"])
    nt.links.new(ld.outputs["Image"], gout.inputs["Image"])

    scene.compositing_node_group = nt
    if old is not None and old != nt:
        bpy.data.node_groups.remove(old)


def apply_cycles_lookdev(
    scene: bpy.types.Scene | None = None,
    preset: str | None = None,
    samples_override: int | None = None,
    sheath_flash: str | None = None,
) -> dict[str, str | int]:
    if scene is None:
        scene = bpy.context.scene
    if preset is None:
        preset = os.environ.get("NY_CYCLES_PRESET", "cinema").strip().lower()
    if samples_override is None and os.environ.get("NY_CYCLES_SAMPLES", "").strip().isdigit():
        samples_override = int(os.environ["NY_CYCLES_SAMPLES"].strip())
    if sheath_flash is None:
        sheath_flash = os.environ.get("NY_SHEATH_FLASH", "v2").strip().lower()

    res_w = os.environ.get("NY_RES_W", "").strip()
    res_h = os.environ.get("NY_RES_H", "").strip()
    if res_w.isdigit() and res_h.isdigit():
        scene.render.resolution_x = int(res_w)
        scene.render.resolution_y = int(res_h)
        scene.render.resolution_percentage = 100
    if "NY_OVERWRITE" in os.environ:
        scene.render.use_overwrite = (os.environ["NY_OVERWRITE"].strip() == "1")

    backend = _configure_cycles_optix_gpu(scene, preset, samples_override)
    _setup_midnight_sapphire_world(scene)
    _setup_volumetric_skybox(scene)
    _upgrade_lights_and_materials()
    sf_used = _apply_sheath_flash_variant(sheath_flash)
    _setup_cycles_compositor(scene)

    info = {"backend": backend, "preset": preset, "samples": int(scene.cycles.samples), "sheath_flash": sf_used}
    print(f"[cycles_lookdev] engine=CYCLES | device={backend} | preset={preset} | samples={scene.cycles.samples} | sheath_flash={sf_used} | volumetric_sky=OFF | bg=dark_eevee_match | streaks=OFF | motion_blur=OFF", flush=True)
    return info


if __name__ == "__main__":
    apply_cycles_lookdev()
