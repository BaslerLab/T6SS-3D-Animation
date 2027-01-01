# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Blender CLI worker rendering fast split-pass depth-slice AOVs + 1080p HUD overlay and reconstructing OMX Flex SIM frames.

Usage:
    blender -b T6SS_Animation.blend --python scripts/render_sim_worker.py -- \
        --start 6001 --end 7050 --out-dir /path/to/frames [--overwrite] [--tmp-dir /path/to/tmp]
"""

import argparse
import glob
import os
import shutil
import struct
import sys
import tempfile
import time
import zlib

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import bpy
import numpy as np

from reconstruct_sim import (
    NX_SIM,
    NY_SIM,
    OMXSimEngine,
    RAW_END_FRAME,
    RES_H,
    RES_W,
    SIM2D_END_FRAME,
    SIM3D_SLICE_END_FRAME,
    SIM_END_FRAME,
    SIM_START_FRAME,
    build_area_sum_matrices,
)

STEP_FRAMES = 6
AOV_PCT = 50
W_AOV = (RES_W * AOV_PCT) // 100  # 960
H_AOV = (RES_H * AOV_PCT) // 100  # 540
AREA_SCALE_AOV = float((RES_W / float(W_AOV)) * (RES_H / float(H_AOV)))  # 4.0

OMX_HUD_PREFIXES = (
    "HUD_05C_OMX_Raw",
    "HUD_05D_OMX_2DSIM",
    "HUD_05E_OMX_3DSIM_Slice",
    "HUD_05F_OMX_3DSIM_MIP",
)


def parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    parser = argparse.ArgumentParser(description="Render OMX Flex SIM frames (6001..7050) from packed .blend.")
    parser.add_argument("--start", type=int, required=True, help="First frame to render")
    parser.add_argument("--end", type=int, required=True, help="Last frame to render")
    parser.add_argument("--out-dir", required=True, help="Output PNG directory")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing PNG frames")
    parser.add_argument("--tmp-dir", default="", help="Temporary AOV/HUD scratch directory (auto-created if empty)")
    return parser.parse_args(argv)


def add_signed_slice_aovs_in_memory() -> None:
    """Inject Sim_S0..Sim_S6 signed-Y 125nm depth AOVs in memory into NG_3D_PSF_DepthBands."""
    ng = bpy.data.node_groups["NG_3D_PSF_DepthBands"]
    gin = next(n for n in ng.nodes if n.type == "GROUP_INPUT")
    sep = next(n for n in ng.nodes if n.type == "SEPXYZ")
    y_soc = sep.outputs["Y"]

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

    w0 = _sm("DIVIDE", _sm("SUBTRACT", -250.0, y_soc), 125.0, clamp=True)
    ws = [w0]
    for yc in (-250.0, -125.0, 0.0, 125.0, 250.0):
        dist = _sm("ABSOLUTE", _sm("SUBTRACT", y_soc, yc))
        ws.append(_sm("SUBTRACT", 1.0, _sm("DIVIDE", dist, 125.0), clamp=True))
    w6 = _sm("DIVIDE", _sm("SUBTRACT", y_soc, 250.0), 125.0, clamp=True)
    ws.append(w6)

    existing_aov_names = {n.aov_name for n in ng.nodes if n.type == "OUTPUT_AOV"}
    en = gin.outputs["Enable"]
    for idx_s, w_soc in enumerate(ws):
        aname = f"Sim_S{idx_s}"
        if aname in existing_aov_names:
            continue
        we = _sm("MULTIPLY", w_soc, en)
        comb = ng.nodes.new("ShaderNodeCombineColor")
        ng.links.new(_sm("MULTIPLY", gin.outputs["R_In"], we), comb.inputs["Red"])
        ng.links.new(_sm("MULTIPLY", gin.outputs["G_In"], we), comb.inputs["Green"])
        ng.links.new(_sm("MULTIPLY", gin.outputs["B_In"], we), comb.inputs["Blue"])
        aov = ng.nodes.new("ShaderNodeOutputAOV")
        aov.aov_name = aname
        ng.links.new(comb.outputs["Color"], aov.inputs["Color"])


def setup_sim_export_compositor(scene: bpy.types.Scene):
    """Attach lightweight dual-pass compositor (uncompressed 50% EXR AOVs + 100% AgX HUD_Overlay PNG)."""
    vl_main = scene.view_layers["ViewLayer"]
    vl_hud = scene.view_layers["HUD_Overlay"]
    vl_main.use = True
    vl_hud.use = True

    add_signed_slice_aovs_in_memory()
    aov_names = [f"Sim_S{k}" for k in range(7)]
    existing_aovs = {a.name for a in vl_main.aovs}
    for an in aov_names:
        if an not in existing_aovs:
            av = vl_main.aovs.add()
            av.name = an
            av.type = "COLOR"

    comp = bpy.data.node_groups.new("Comp_OMX_SIM_Export", "CompositorNodeTree")
    scene.compositing_node_group = comp
    comp.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")

    rl_main = comp.nodes.new("CompositorNodeRLayers")
    rl_main.scene = scene
    rl_main.layer = vl_main.name

    rl_hud = comp.nodes.new("CompositorNodeRLayers")
    rl_hud.scene = scene
    rl_hud.layer = vl_hud.name

    gout = comp.nodes.new("NodeGroupOutput")
    comp.links.new(rl_hud.outputs["Image"], gout.inputs["Image"])

    fo = comp.nodes.new("CompositorNodeOutputFile")
    fo.file_name = ""
    fo.format.media_type = "IMAGE"
    fo.format.file_format = "OPEN_EXR"
    fo.format.exr_codec = "NONE"
    fo.format.color_depth = "32"
    fo.format.color_mode = "RGBA"
    for an in aov_names:
        fo.file_output_items.new("RGBA", an)
        comp.links.new(rl_main.outputs[an], fo.inputs[an])

    scene.render.engine = "BLENDER_EEVEE"
    # Lights & solid shading are 0 for f>=6001; disable unneeded EEVEE GI/raytracing/shadow passes
    for attr in ("use_raytracing", "use_gtao", "use_shadows"):
        if hasattr(scene.eevee, attr):
            setattr(scene.eevee, attr, False)
    scene.eevee.taa_render_samples = 8

    scene.render.resolution_x = RES_W
    scene.render.resolution_y = RES_H
    scene.render.resolution_percentage = AOV_PCT
    scene.render.film_transparent = True
    scene.render.use_compositing = True
    scene.render.use_sequencer = False
    scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 0
    scene.render.use_file_extension = True
    scene.render.use_overwrite = True
    return fo, vl_main, vl_hud


def prepare_integer_clock_and_omx_cards() -> dict[str, list[bpy.types.Object]]:
    """Set integer-second TimeClock (Decimals=0) and strip fade keyframes on OMX HUD cards for crisp 1 Hz stepping."""
    ng = bpy.data.node_groups.get("GN_HUD_TimeClock")
    if ng is not None:
        for n in ng.nodes:
            if n.bl_idname == "FunctionNodeValueToString" or (hasattr(n, "inputs") and "Decimals" in n.inputs):
                n.inputs["Decimals"].default_value = 0

    col_hud = bpy.data.collections.get("Annotations_HUD_FluorOverlay")
    cards: dict[str, list[bpy.types.Object]] = {p: [] for p in OMX_HUD_PREFIXES}
    if col_hud is not None:
        for ob in col_hud.objects:
            for pfx in OMX_HUD_PREFIXES:
                if ob.name.startswith(pfx):
                    if ob.animation_data is not None:
                        ob.animation_data_clear()
                    c = list(ob.color)
                    c[3] = 1.0
                    ob.color = c
                    ob.hide_viewport = True
                    ob.hide_render = True
                    cards[pfx].append(ob)
                    break
    return cards


def set_active_omx_card(cards: dict[str, list[bpy.types.Object]], active_prefix: str) -> None:
    for pfx, objs in cards.items():
        hide = (pfx != active_prefix)
        for ob in objs:
            ob.hide_viewport = hide
            ob.hide_render = hide


def load_into_buffer(path: str, buf: np.ndarray, exp_w: int, exp_h: int) -> None:
    """Load an EXR or PNG directly into a preallocated flat float32 buffer."""
    img = bpy.data.images.load(path)
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size
    assert w == exp_w and h == exp_h, f"Unexpected image size {(w, h)} != {(exp_w, exp_h)} in {path}"
    img.pixels.foreach_get(buf)
    bpy.data.images.remove(img)


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def save_png_u8(rgb_u8: np.ndarray, path: str, raw_buf: np.ndarray | None = None) -> None:
    """Write top-down uint8 RGB array as a standard 8-bit PNG via stdlib zlib (level=1)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    h, w, _ = rgb_u8.shape
    if raw_buf is None or raw_buf.shape != (h, 1 + w * 3):
        raw_buf = np.zeros((h, 1 + w * 3), dtype=np.uint8)
    raw_buf[:, 0] = 0
    raw_buf[:, 1:] = rgb_u8.reshape(h, w * 3)
    comp = zlib.compress(memoryview(raw_buf), level=1)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", comp) + _png_chunk(b"IEND", b""))


def main() -> int:
    args = parse_args(sys.argv[1:])
    scene = bpy.context.scene
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    fo, vl_main, vl_hud = setup_sim_export_compositor(scene)
    omx_cards = prepare_integer_clock_and_omx_cards()
    My_50, Mx_50 = build_area_sum_matrices(src_w=W_AOV, src_h=H_AOV)
    My_50_botup = (My_50[:, ::-1] * np.float32(AREA_SCALE_AOV)).copy()
    engine = OMXSimEngine()

    buf_aov = np.empty(W_AOV * H_AOV * 4, dtype=np.float32)
    buf_aov_rgb = buf_aov.reshape(H_AOV, W_AOV, 4)[..., :3]
    buf_hud = np.empty(RES_W * RES_H * 4, dtype=np.float32)
    buf_hud_topdown = buf_hud.reshape(RES_H, RES_W, 4)[::-1]
    rebin_slices = np.empty((7, NY_SIM, NX_SIM, 3), dtype=np.float32)
    raw_png_buf = np.zeros((RES_H, 1 + RES_W * 3), dtype=np.uint8)

    auto_tmp = None
    if args.tmp_dir:
        tmp_root = os.path.abspath(args.tmp_dir)
        os.makedirs(tmp_root, exist_ok=True)
    else:
        auto_tmp = tempfile.TemporaryDirectory(prefix="omx_sim_")
        tmp_root = auto_tmp.name

    all_buckets = [
        (b, min(SIM_END_FRAME, b + STEP_FRAMES - 1))
        for b in range(SIM_START_FRAME, SIM_END_FRAME + 1, STEP_FRAMES)
    ]
    buckets = [(b0, b1) for (b0, b1) in all_buckets if b1 >= args.start and b0 <= args.end]

    try:
        rendered_buckets = 0
        frames_written = 0
        skipped_buckets = 0
        t0 = time.perf_counter()
        for b0, b1 in buckets:
            target_fs = list(range(max(b0, args.start), min(b1, args.end) + 1))
            out_paths = [os.path.join(out_dir, f"frame_{f:05d}.png") for f in target_fs]
            if (not args.overwrite) and all(os.path.isfile(p) and os.path.getsize(p) > 1024 for p in out_paths):
                skipped_buckets += 1
                continue

            f_anchor = min(b1, b0 + 3)
            if b0 <= RAW_END_FRAME:
                active_pfx = "HUD_05C_OMX_Raw"
            elif b0 <= SIM2D_END_FRAME:
                active_pfx = "HUD_05D_OMX_2DSIM"
            elif b0 <= SIM3D_SLICE_END_FRAME:
                active_pfx = "HUD_05E_OMX_3DSIM_Slice"
            else:
                active_pfx = "HUD_05F_OMX_3DSIM_MIP"
            set_active_omx_card(omx_cards, active_pfx)

            f_aov_dir = os.path.join(tmp_root, f"aov_f{f_anchor:05d}")
            f_hud_png = os.path.join(tmp_root, f"hud_f{f_anchor:05d}.png")
            shutil.rmtree(f_aov_dir, ignore_errors=True)
            os.makedirs(f_aov_dir, exist_ok=True)

            # Evaluate both ViewLayers cleanly at anchor frame before split-resolution passes
            vl_main.use = True
            vl_hud.use = True
            scene.frame_set(f_anchor)

            # Pass 1: 50% (960x540) uncompressed EXR AOVs (zero write_still PNG overhead)
            vl_main.use = True
            vl_hud.use = False
            fo.mute = False
            fo.directory = f_aov_dir + os.sep
            scene.render.resolution_percentage = AOV_PCT
            scene.eevee.taa_render_samples = 8
            bpy.ops.render.render(write_still=False)

            # Pass 2: Full 1080p HUD_Overlay RGBA PNG (compositor file output muted)
            vl_main.use = False
            vl_hud.use = True
            fo.mute = True
            scene.render.resolution_percentage = 100
            scene.eevee.taa_render_samples = 8
            scene.render.filepath = f_hud_png
            bpy.ops.render.render(write_still=True)

            for k in range(7):
                an = f"Sim_S{k}"
                matches = sorted(glob.glob(os.path.join(f_aov_dir, f"*{an}*.exr")))
                assert len(matches) == 1, f"Expected 1 EXR for {an} at f={f_anchor}, got {matches}"
                load_into_buffer(matches[0], buf_aov, W_AOV, H_AOV)
                np.einsum("yh,hwc,xw->yxc", My_50_botup, buf_aov_rgb, Mx_50, optimize=True, out=rebin_slices[k])

            load_into_buffer(f_hud_png, buf_hud, RES_W, RES_H)

            shutil.rmtree(f_aov_dir, ignore_errors=True)
            if os.path.exists(f_hud_png):
                os.remove(f_hud_png)

            out_u8 = engine.render_frame(f_anchor, rebin_slices, None, buf_hud_topdown)
            save_png_u8(out_u8, out_paths[0], raw_buf=raw_png_buf)
            for dup_p in out_paths[1:]:
                shutil.copyfile(out_paths[0], dup_p)
            rendered_buckets += 1
            frames_written += len(out_paths)

        elapsed = time.perf_counter() - t0
        print(
            f"RENDER_SIM_WORKER_OK: frames={args.start}..{args.end} "
            f"buckets={rendered_buckets} skipped_buckets={skipped_buckets} "
            f"frames_written={frames_written} elapsed={elapsed:.1f}s"
        )
    finally:
        if auto_tmp is not None:
            auto_tmp.cleanup()
        elif args.tmp_dir and os.path.isdir(tmp_root):
            shutil.rmtree(tmp_root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
