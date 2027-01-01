# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
r"""Non-destructive 100-frame Option 3 Cycles GPU benchmark & H.264 preview generator.

Applies Option 3 (Cycles path tracing + OpenImageDenoise + tight 3-point PiP studio
lighting + crevice AO Fac=0.25 + subtle cytoplasmic pool recession) strictly in memory
without modifying T6SS_Animation.blend, renders the requested hero frame ranges
(default 1590-1629,2130-2189 = 100 frames covering Act 4 Site_08 + PiPs and Act 6 Site_05
contraction wave), composites active rotating 3D legend PiPs at 1920x1080, encodes a
playable H.264 preview MP4, and writes per-frame timing statistics.

Usage (Windows 11 RTX GPU):
    & "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background `
        --factory-startup --python "\\wsl.localhost\Ubuntu\<path-to-T6SS-3D-Animation>\scripts\bench_cycles_gpu.py"
"""

import argparse
import json
import os
import shutil
import statistics
import sys
import tempfile
import time

import bpy
import numpy as np
from mathutils import Vector

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from composite_legend_pips import composite_pip_on_rgb, load_pips_library
from render_sim_worker import load_into_buffer, save_png_u8


def parse_ranges(spec: str) -> list[int]:
    frames = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            a, b = int(a_s.strip()), int(b_s.strip())
            if b < a:
                raise ValueError(f"Invalid descending range: {part}")
            frames.extend(range(a, b + 1))
        else:
            frames.append(int(part))
    seen = set()
    ordered = []
    for f in frames:
        if f not in seen:
            seen.add(f)
            ordered.append(f)
    if not ordered:
        raise ValueError(f"No frames parsed from --ranges={spec!r}")
    return ordered


def parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    default_out = r"C:\Temp\T6SS_CyclesBench" if os.name == "nt" else os.path.join(REPO_ROOT, "cycles_bench")
    default_copy = os.path.join(REPO_ROOT, "cycles_bench") if os.name == "nt" else ""
    ap = argparse.ArgumentParser(description="Option 3 Cycles GPU benchmark & hero preview renderer.")
    ap.add_argument("--ranges", default="1590-1629,2130-2189", help="Comma-separated inclusive frame ranges")
    ap.add_argument("--samples", type=int, default=36, help="Cycles samples (default: 36)")
    ap.add_argument("--adaptive-threshold", type=float, default=0.025, help="Cycles adaptive threshold (default: 0.025)")
    ap.add_argument("--width", type=int, default=1920, help="Output width (default: 1920)")
    ap.add_argument("--height", type=int, default=1080, help="Output height (default: 1080)")
    ap.add_argument("--blend", default="", help="Explicit .blend path (auto-detects Windows NVMe cache if empty)")
    ap.add_argument("--out-dir", default=default_out, help="Directory for rendered PNGs, MP4 & JSON report")
    ap.add_argument("--copy-back-dir", default=default_copy, help="Optional WSL2 copy-back dir on Windows (empty disables)")
    ap.add_argument("--no-persistent-data", action="store_true", help="Disable Cycles use_persistent_data")
    ap.add_argument("--no-encode", action="store_true", help="Skip encoding H.264 preview MP4")
    ap.add_argument("--overwrite", action="store_true", help="Re-render existing frames instead of skipping")
    return ap.parse_args(argv)


def resolve_blend_path(explicit_blend: str) -> str:
    if explicit_blend:
        p = os.path.abspath(explicit_blend)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"--blend not found: {p}")
        return p
    wsl_blend = os.path.join(REPO_ROOT, "T6SS_Animation.blend")
    if not os.path.isfile(wsl_blend):
        raise FileNotFoundError(f"Master blend not found: {wsl_blend}")
    if os.name == "nt":
        nvme_blend = r"C:\Temp\T6SS_Render\T6SS_Animation.blend"
        if os.path.isfile(nvme_blend) and os.path.getsize(nvme_blend) == os.path.getsize(wsl_blend):
            print(f"[blend] Reusing identical Windows NVMe staged blend: {nvme_blend}", flush=True)
            return nvme_blend
    return wsl_blend


def configure_cycles_device(scene: bpy.types.Scene) -> dict:
    """Configure OptiX/CUDA/HIP/ONEAPI GPU if available, otherwise fall back cleanly to CPU."""
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    selected_backend = "CPU"
    active_names: list[str] = []

    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
        except Exception:
            continue
        gpu_devs = [d for d in prefs.devices if getattr(d, "type", "") == backend]
        if gpu_devs:
            for d in prefs.devices:
                d.use = (getattr(d, "type", "") == backend)
            selected_backend = backend
            active_names = [d.name for d in gpu_devs]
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

    return {"backend": selected_backend, "device_mode": scene.cycles.device, "devices": active_names}


def _hex_lin(hex_rgb: str) -> tuple[float, float, float, float]:
    h = hex_rgb.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def s2l(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (s2l(r), s2l(g), s2l(b), 1.0)


def setup_world_camera_split(scene: bpy.types.Scene) -> None:
    world = scene.world or bpy.data.worlds.new("LookDevWorld")
    scene.world = world
    if hasattr(world, "use_nodes") and not world.use_nodes:
        world.use_nodes = True
    nt = world.node_tree
    if nt.animation_data:
        nt.animation_data_clear()
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = _hex_lin("#040811")
    bg_cam.inputs["Strength"].default_value = 1.0
    bg_ill = nt.nodes.new("ShaderNodeBackground")
    bg_ill.inputs["Color"].default_value = _hex_lin("#060B16")
    bg_ill.inputs["Strength"].default_value = 0.16
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg_ill.outputs["Background"], mix.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def add_studio_area(col: bpy.types.Collection, name: str, loc, target, energy: float, size: float, col_rgb, shadow: bool):
    ld = bpy.data.lights.new(name + "_Opt3", type="AREA")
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


def apply_option3_lookdev(scene: bpy.types.Scene, args: argparse.Namespace) -> None:
    """Configure Option 3 sculpted studio lighting, crevice AO, pool recession & Cycles parameters."""
    col_light = bpy.data.collections.get("Lighting") or scene.collection
    for ob in list(bpy.data.objects):
        if ob.type == "LIGHT":
            if ob.animation_data:
                ob.animation_data_clear()
            if ob.data and ob.data.animation_data:
                ob.data.animation_data_clear()
            bpy.data.objects.remove(ob, do_unlink=True)

    setup_world_camera_split(scene)
    cell_ctr = Vector((0.0, 0.0, -40.0))
    hero_ctr = Vector((40.0, 0.0, -120.0))
    add_studio_area(
        col_light, "LD_Key_Light", (-1600.0, -3200.0, +2300.0), cell_ctr,
        energy=2.8e8, size=1100.0, col_rgb=(1.0, 0.93, 0.83), shadow=True,
    )
    add_studio_area(
        col_light, "LD_Fill_Light", (+2400.0, -3400.0, -900.0), cell_ctr,
        energy=5.0e7, size=2400.0, col_rgb=(0.50, 0.74, 1.0), shadow=False,
    )
    add_studio_area(
        col_light, "LD_Rim_Light", (-300.0, +2900.0, +2100.0), cell_ctr,
        energy=1.6e8, size=1800.0, col_rgb=(0.84, 0.95, 1.0), shadow=False,
    )
    add_studio_area(
        col_light, "LD_Hero_Accent", (-1900.0, -1800.0, +1600.0), hero_ctr,
        energy=6.5e7, size=900.0, col_rgb=(1.0, 0.96, 0.88), shadow=True,
    )

    prefixes = (
        "Mat_Active_", "Mat_Pool_", "Mat_Outer_Membrane", "Mat_Inner_Membrane",
        "Mat_Peptidoglycan", "Mat_Lpp_", "Mat_OmpU", "Mat_IM_", "Mat_LPS",
    )
    ao_tuned = 0
    for mat in bpy.data.materials:
        if not mat.node_tree or "HUD" in mat.name:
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

        is_pool = mat.name.startswith("Mat_Pool_")
        is_active = mat.name.startswith("Mat_Active_")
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
            if is_pool:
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
            ao.samples = 8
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
            mix.inputs["Factor"].default_value = 0.25
            if col_socket is not None:
                nt.links.new(col_socket, mix.inputs[6])
            else:
                mix.inputs[6].default_value = raw_col
            nt.links.new(pw.outputs["Value"], mix.inputs[7])
            nt.links.new(mix.outputs[2], bc_in)
            ao_tuned += 1

    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.25

    scene.cycles.samples = int(args.samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = float(args.adaptive_threshold)
    scene.cycles.use_denoising = True
    if hasattr(scene.cycles, "denoiser"):
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = (scene.cycles.device == "GPU")
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 12
    scene.render.use_persistent_data = not bool(args.no_persistent_data)

    scene.render.resolution_x = int(args.width)
    scene.render.resolution_y = int(args.height)
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.use_compositing = False
    if "HUD_Overlay" in scene.view_layers:
        scene.view_layers["HUD_Overlay"].use = False
    scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.render.use_overwrite = True
    print(f"[lookdev] Option 3 ready ({ao_tuned} AO materials, persistent={scene.render.use_persistent_data})", flush=True)


def encode_preview_mp4(frames_dir: str, frame_nums: list[int], out_mp4: str, w: int, h: int, fps: int = 30) -> float:
    files = [f"frame_{f:05d}.png" for f in frame_nums]
    for fn in files:
        fp = os.path.join(frames_dir, fn)
        if not os.path.isfile(fp) or os.path.getsize(fp) < 1024:
            raise FileNotFoundError(f"Missing frame for VSE encoding: {fp}")

    bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
    scene = bpy.context.scene
    scene.render.resolution_x = int(w)
    scene.render.resolution_y = int(h)
    scene.render.resolution_percentage = 100
    scene.render.fps = int(fps)
    scene.frame_start = 1
    scene.frame_end = len(files)

    # Standard sRGB passthrough (rendered PNGs are already AgX tone-mapped)
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.render.use_compositing = False
    scene.render.use_sequencer = True

    se = scene.sequence_editor_create()
    strips = se.strips if hasattr(se, "strips") else se.sequences
    first_path = os.path.join(frames_dir, files[0])
    strip = strips.new_image("CyclesBenchFrames", first_path, channel=1, frame_start=1)
    strip.directory = frames_dir + os.sep
    for fn in files[1:]:
        strip.elements.append(fn)
    strip.blend_type = "REPLACE"

    scene.render.image_settings.media_type = "VIDEO"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.ffmpeg.audio_codec = "NONE"
    scene.render.filepath = out_mp4

    t0 = time.perf_counter()
    bpy.ops.render.render(animation=True)
    dt = time.perf_counter() - t0
    print(
        f"[encode] {out_mp4} ({len(files)} f @ {fps} fps = {len(files)/fps:.2f}s, "
        f"{os.path.getsize(out_mp4)/(1024*1024):.2f} MB) in {dt:.1f}s",
        flush=True,
    )
    return dt


def main() -> int:
    args = parse_args(sys.argv)
    frames = parse_ranges(args.ranges)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    w, h = int(args.width), int(args.height)

    blend_path = resolve_blend_path(args.blend)
    t_load0 = time.perf_counter()
    bpy.ops.wm.open_mainfile(filepath=blend_path)
    load_sec = time.perf_counter() - t_load0
    print(f"[blend] Loaded {blend_path} in {load_sec:.1f}s", flush=True)

    scene = bpy.context.scene
    dev_info = configure_cycles_device(scene)
    print(f"[device] {dev_info}", flush=True)
    apply_option3_lookdev(scene, args)

    can_composite_pips = (w == 1920 and h == 1080)
    pips_meta, loaded_pips = ([], {})
    if can_composite_pips:
        pips_dir = os.path.join(REPO_ROOT, "data", "legend_pips")
        pips_meta, loaded_pips = load_pips_library(pips_dir)
        buf = np.empty(w * h * 4, dtype=np.float32)
        raw_png = np.zeros((h, 1 + w * 3), dtype=np.uint8)
    else:
        print(f"[pip] Skipping 1080p PiP compositing at custom resolution {w}x{h}", flush=True)

    tmp_dir = tempfile.mkdtemp(prefix="cycles_bench_")
    per_frame: list[dict] = []
    skipped = 0
    t_loop0 = time.perf_counter()

    try:
        for idx, f in enumerate(frames):
            out_png = os.path.join(out_dir, f"frame_{f:05d}.png")
            if (not args.overwrite) and os.path.isfile(out_png) and os.path.getsize(out_png) >= 1024:
                skipped += 1
                continue
            tf0 = time.perf_counter()
            scene.frame_set(f)
            if can_composite_pips:
                tmp_png = os.path.join(tmp_dir, f"raw_{f:05d}.png")
                scene.render.filepath = tmp_png
                bpy.ops.render.render(write_still=True)
                load_into_buffer(tmp_png, buf, w, h)
                rgb_u8 = np.clip(np.rint(buf.reshape(h, w, 4)[::-1, :, :3] * 255.0), 0, 255).astype(np.uint8)
                comp_u8 = composite_pip_on_rgb(rgb_u8, f, pips_meta, loaded_pips)
                save_png_u8(comp_u8, out_png, raw_buf=raw_png)
                os.remove(tmp_png)
            else:
                scene.render.filepath = out_png
                bpy.ops.render.render(write_still=True)
            dt = time.perf_counter() - tf0
            per_frame.append({"frame": f, "sec": round(dt, 4)})
            if (idx + 1) % 10 == 0 or idx == 0 or (idx + 1) == len(frames):
                print(
                    f"  [{idx + 1:3d}/{len(frames)}] f={f:05d} in {dt:.2f}s (elapsed {time.perf_counter() - t_loop0:.1f}s)",
                    flush=True,
                )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    render_wall = time.perf_counter() - t_loop0
    encode_sec = 0.0
    out_mp4 = os.path.join(out_dir, "cycles_opt3_100f_preview.mp4")
    if not args.no_encode:
        encode_sec = encode_preview_mp4(out_dir, frames, out_mp4, w, h, fps=30)

    secs_all = [r["sec"] for r in per_frame]
    steady = secs_all[1:] if len(secs_all) > 1 else secs_all
    act4_secs = [r["sec"] for r in per_frame if r["frame"] < 2000]
    act6_secs = [r["sec"] for r in per_frame if r["frame"] >= 2000]
    mean_steady = statistics.mean(steady) if steady else 0.0
    p95_steady = sorted(steady)[min(len(steady) - 1, int(0.95 * len(steady)))] if steady else 0.0

    est_4335_1w_min = (mean_steady * 4335.0) / 60.0
    est_4335_2w_min = est_4335_1w_min / 2.0

    summary = {
        "blend_path": blend_path,
        "load_sec": round(load_sec, 2),
        "device": dev_info,
        "resolution": [w, h],
        "samples": int(args.samples),
        "adaptive_threshold": float(args.adaptive_threshold),
        "persistent_data": not bool(args.no_persistent_data),
        "pips_composited": can_composite_pips,
        "ranges": args.ranges,
        "frames_total": len(frames),
        "frames_rendered": len(per_frame),
        "frames_skipped": skipped,
        "render_wall_sec": round(render_wall, 2),
        "encode_sec": round(encode_sec, 2),
        "warmup_sec": secs_all[0] if secs_all else None,
        "steady_min_sec": round(min(steady), 3) if steady else None,
        "steady_median_sec": round(statistics.median(steady), 3) if steady else None,
        "steady_mean_sec": round(mean_steady, 3) if steady else None,
        "steady_p95_sec": round(p95_steady, 3) if steady else None,
        "act4_mean_sec": round(statistics.mean(act4_secs), 3) if act4_secs else None,
        "act6_mean_sec": round(statistics.mean(act6_secs), 3) if act6_secs else None,
        "est_4335_frames_1_worker_min": round(est_4335_1w_min, 1),
        "est_4335_frames_2_workers_min": round(est_4335_2w_min, 1),
        "per_frame": per_frame,
    }
    report_path = os.path.join(out_dir, "cycles_bench_report.json")
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    if args.copy_back_dir and os.path.abspath(args.copy_back_dir) != out_dir:
        cb = os.path.abspath(args.copy_back_dir)
        os.makedirs(cb, exist_ok=True)
        shutil.copy2(report_path, os.path.join(cb, "cycles_bench_report.json"))
        if os.path.isfile(out_mp4):
            shutil.copy2(out_mp4, os.path.join(cb, "cycles_opt3_100f_preview.mp4"))
        for sample_f in (frames[0], 1605, 1620, frames[len(frames) // 2], 2158, frames[-1]):
            sp = os.path.join(out_dir, f"frame_{sample_f:05d}.png")
            if os.path.isfile(sp):
                shutil.copy2(sp, os.path.join(cb, f"frame_{sample_f:05d}.png"))
        print(f"[copy-back] Copied MP4, report & key stills -> {cb}", flush=True)

    print(
        f"\nBENCH_CYCLES_GPU_OK: rendered={len(per_frame)}/{len(frames)} @ {w}x{h} | "
        f"steady mean={mean_steady:.3f}s/f (median={summary['steady_median_sec']}s) | "
        f"est 4335f: 1w={est_4335_1w_min:.1f} min, 2w={est_4335_2w_min:.1f} min",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
