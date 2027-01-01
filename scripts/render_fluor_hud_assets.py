# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Pre-render crisp Blender vector fluorescence HUD overlays & clock glyph atlas into data/fluor_hud_assets.npz.

Zero external dependencies (stdlib + numpy + bpy only). Uses Camera_Narrative's exact
3350 nm / lens=45 / z=-8.00 geometry and hud_builders fonts so Act 9 -> Act 10A has zero pixel jump.

Usage:
    pixi run python \
        scripts/render_fluor_hud_assets.py
"""

import argparse
import math
import os
import shutil
import sys
import tempfile
import time

import bpy
import numpy as np

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
DATA_DIR = os.path.join(REPO_ROOT, "data")
OUT_NPZ = os.path.join(DATA_DIR, "fluor_hud_assets.npz")

if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import hud_builders
from render_sim_worker import load_into_buffer

FOV_X_NM = 2795.0

BANNER_SPECS = [
    ("ideal_wf", "Wide-field - 3D PSF (ideal)", "100x / 1.45 NA, unpixelated optical field", "#28FF58"),
    ("wf_20ms", "Wide-field - Kinetix - 20ms", "65nm px, 12bit, 17% well capacity", "#F59E0B"),
    ("wf_100ms", "Wide-field - Kinetix - 100ms", "65nm px, 12bit, 86% well capacity", "#34D399"),
    ("tirf_100ms", "TIRF - Kinetix - 100ms", "65nm px, 16bit, 4x illum, 100nm depth", "#F59E0B"),
    ("tirf_500ms", "TIRF - Kinetix - 500ms", "65nm px, 16bit, 4x illum, 100nm depth", "#34D399"),
    ("conf_raw", "Spinning-disk confocal - 100ms", "CrestOptics, 65nm px, 16bit, 5x, center", "#38BDF8"),
    ("conf_deconv", "Confocal + 3D deconvolution", "5 Z-stacks, 65nm px, 16bit, 100ms, center", "#A78BFA"),
    ("omx_raw", "OMX Flex - Raw 3D-SIM", "80nm px, 10ms, 3 angles x 5 phases", "#F59E0B"),
    ("omx_2dsim", "OMX Flex - 2D-SIM", "40nm px, ~100nm XY (no Z sectioning)", "#38BDF8"),
    ("omx_3dsim_mid", "OMX Flex - 3D-SIM (Mid)", "40nm px, ~115nm XY, ~355nm Z section", "#4ADE80"),
    ("omx_3dsim_mip", "OMX Flex - 3D-SIM (Z-MIP)", "40nm px, 9x125nm Z-stack max proj.", "#E040FB"),
    ("tirf_sim_25ms", "2D TIRF-SIM - 9x25ms", "1.49 NA, 32.5nm px, ~90nm XY, 100nm depth", "#F59E0B"),
    ("tirf_sim_100ms", "2D TIRF-SIM - 9x100ms", "1.49 NA, 32.5nm px, ~90nm XY, 100nm depth", "#E040FB"),
]


def _setup_hud_camera_scene(res_w: int, res_h: int):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 8
    for attr in ("use_raytracing", "use_gtao", "use_shadows"):
        if hasattr(scene.eevee, attr):
            setattr(scene.eevee, attr, False)
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"

    col = bpy.data.collections.new("FluorHUD")
    scene.collection.children.link(col)

    cd = bpy.data.cameras.new("Cam_HUD")
    cd.lens = 45.0
    cd.sensor_width = 36.0
    cd.clip_start = 1.0
    cd.clip_end = 100000.0
    cam = bpy.data.objects.new("Cam_HUD", cd)
    dist = 3350.0 * (45.0 / 36.0)
    cam.location = (-20.0, -dist, 20.0)
    cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    col.objects.link(cam)
    scene.camera = cam

    scene.render.resolution_x = int(res_w)
    scene.render.resolution_y = int(res_h)
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 0
    return scene, col, cam


def _render_rgba(scene, tmp_path: str, buf: np.ndarray, res_w: int, res_h: int) -> np.ndarray:
    scene.render.filepath = tmp_path
    bpy.ops.render.render(write_still=True)
    load_into_buffer(tmp_path, buf, res_w, res_h)
    return np.clip(np.rint(buf.reshape(res_h, res_w, 4)[::-1] * 255.0), 0, 255).astype(np.uint8)


def _crop_nonzero_alpha(rgba_u8: np.ndarray, res_w: int, res_h: int, pad: int = 2) -> tuple[np.ndarray, int, int]:
    ys, xs = np.nonzero(rgba_u8[..., 3] > 0)
    if len(ys) == 0:
        return np.zeros((1, 1, 4), dtype=np.uint8), 0, 0
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(res_h, int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(res_w, int(xs.max()) + 1 + pad)
    return rgba_u8[y0:y1, x0:x1].copy(), x0, y0


def _make_pill(
    cid, title, subtitle, accent_hex, x0, y_anc, anchor_mode, t_sz, s_sz, title_hex,
    font_b, font_r, mat_txt, mat_card, col, cam,
    sub_spans=None, pad_xy=(0.088, 0.088, 0.054, 0.054), radius=0.042, bar_w=0.026, gap_sub=0.032,
):
    acc_r = hud_builders._hex_lin_rgba(accent_hex, 1.0)
    tit_r = hud_builders._hex_lin_rgba(title_hex, 1.0)
    sub_r = hud_builders._hex_lin_rgba("#CBD5E1", 1.0)
    pan_r = hud_builders._hex_lin_rgba("#070D19", 1.0)

    ref_t, _, _, ref_ty0, ref_ty1 = hud_builders._make_text_obj(
        f"{cid}_RefT", "Mgy()", font_b, t_sz, 0.0, tit_r, mat_txt, col, cam, 0.0, 0.0, z=-8.00, space_line=1.08
    )
    bpy.data.objects.remove(ref_t, do_unlink=True)

    t_o, tx0, tx1, ty0, ty1 = hud_builders._make_text_obj(
        f"{cid}_T", title, font_b, t_sz, 0.0, tit_r, mat_txt, col, cam, 0.0, 0.0, z=-8.00, space_line=1.08
    )
    items = [(t_o, tit_r, 0.0, 0.0, tx1)]
    if sub_spans:
        ref_s, _, _, ref_sy0, ref_sy1 = hud_builders._make_text_obj(
            f"{cid}_RefS", "Mgy()", font_b, s_sz, 0.0, sub_r, mat_txt, col, cam, 0.0, 0.0, z=-8.00, space_line=1.10
        )
        bpy.data.objects.remove(ref_s, do_unlink=True)
        sy = ref_ty0 - gap_sub - ref_sy1
        x_cur = 0.0
        for s_idx, (sp_txt, sp_hex) in enumerate(sub_spans):
            sp_r = hud_builders._hex_lin_rgba(sp_hex, 1.0)
            sp_o, sx0, sx1, _, _ = hud_builders._make_text_obj(
                f"{cid}_Sp{s_idx}", sp_txt, font_b, s_sz, 0.0, sp_r, mat_txt, col, cam, x_cur, 0.0, z=-8.00, space_line=1.10
            )
            items.append((sp_o, sp_r, x_cur, sy, x_cur + sx1))
            adv = max(0.015, sx1 - max(0.0, sx0))
            if sp_txt.startswith(" "):
                adv += 0.042
            if sp_txt.endswith(" "):
                adv += 0.042
            x_cur += adv
    elif subtitle:
        ref_s, _, _, ref_sy0, ref_sy1 = hud_builders._make_text_obj(
            f"{cid}_RefS", "Mgy()", font_r, s_sz, 0.0, sub_r, mat_txt, col, cam, 0.0, 0.0, z=-8.00, space_line=1.10
        )
        bpy.data.objects.remove(ref_s, do_unlink=True)
        s_o, sx0, sx1, sy0, sy1 = hud_builders._make_text_obj(
            f"{cid}_S", subtitle, font_r, s_sz, 0.0, sub_r, mat_txt, col, cam, 0.0, 0.0, z=-8.00, space_line=1.10
        )
        sy = ref_ty0 - gap_sub - ref_sy1
        items.append((s_o, sub_r, 0.0, sy, sx1))

    cw = max(it[4] for it in items)
    tw = ref_ty1
    bw = (sy + ref_sy0) if (sub_spans or subtitle) else ref_ty0
    pl, pr, pt, pb = pad_xy
    cx0, cx1 = x0, x0 + cw + pl + pr
    h = (tw - bw) + pt + pb
    cy1 = y_anc if anchor_mode == "TOP" else y_anc + h
    cy0 = cy1 - h

    for ob, rgba, x_rel, y_rel, _ in items:
        ob.location.x = cx0 + pl + x_rel
        ob.location.y = y_rel + (cy1 - pt) - tw
        ob.color = rgba

    me_bg = hud_builders._make_rounded_rect_mesh(f"{cid}_Bg", cx0, cx1, cy0, cy1, radius=radius, segs=6)
    bg = bpy.data.objects.new(f"{cid}_Bg", me_bg)
    col.objects.link(bg)
    bg.parent = cam
    bg.location = (0.0, 0.0, -8.02)
    bg.color = pan_r
    bg.data.materials.append(mat_card)
    hud_builders._configure_hud_flags(bg)

    me_bar = hud_builders._make_rounded_rect_mesh(f"{cid}_Bar", cx0, cx0 + bar_w, cy0, cy1, radius=0.5 * bar_w, segs=4)
    bar = bpy.data.objects.new(f"{cid}_Bar", me_bar)
    col.objects.link(bar)
    bar.parent = cam
    bar.location = (0.0, 0.0, -8.01)
    bar.color = acc_r
    bar.data.materials.append(mat_txt)
    hud_builders._configure_hud_flags(bar)
    return [it[0] for it in items] + [bg, bar]


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description="Pre-render vector fluorescence HUD overlays & clock glyph atlas.")
    ap.add_argument("--scale", type=int, choices=(1, 2), default=1, help="Resolution scale: 1 for 1080p, 2 for 4K (default: 1)")
    ap.add_argument("--out", default="", help="Output NPZ path (default: data/fluor_hud_assets.npz or data/fluor_hud_assets_4k.npz)")
    args = ap.parse_args(argv)

    scale = int(args.scale)
    res_w = 1920 * scale
    res_h = 1080 * scale
    pad = 2 * scale
    out_npz = os.path.abspath(args.out) if args.out else os.path.join(
        DATA_DIR, "fluor_hud_assets_4k.npz" if scale == 2 else "fluor_hud_assets.npz"
    )

    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="v4_fhud_")
    buf = np.empty(res_w * res_h * 4, dtype=np.float32)

    try:
        scene, col, cam = _setup_hud_camera_scene(res_w, res_h)
        font_b, font_r = hud_builders._load_hud_fonts()
        mat_txt = hud_builders._make_hud_material("HUD_Txt", emit_strength=1.18, base_alpha=1.0)
        mat_card = hud_builders._make_hud_material("HUD_Bg", emit_strength=1.0, base_alpha=0.96)

        # 1. Base 3x2 panel labels (without Tile 0 pill) + 200 nm scale bar inside Tile 0
        static_tiles = [
            ("Tile_TssB", "TssB", "#28FF58", "#4ADE80", -1.00, +1.73),
            ("Tile_ClpV", "ClpV", "#FF5468", "#FF6B7B", +1.14, +1.73),
            ("Tile_TssG", "TssG", "#FF8C1A", "#FDBA74", -3.13, -0.07),
            ("Tile_TssM", "TssM", "#E040FB", "#F064FF", -1.00, -0.07),
            ("Tile_TssA", "TssA", "#00E5FF", "#67E8F9", +1.14, -0.07),
        ]
        tile_obs = []
        for cid, tit, acc, thx, x0, y1 in static_tiles:
            tile_obs.extend(
                _make_pill(cid, tit, "", acc, x0, y1, "TOP", 0.132, 0.08, thx, font_b, font_r, mat_txt, mat_card, col, cam)
            )

        sb_len = (200.0 / FOV_X_NM) * (6.40 / 3.0)
        sb_x1 = -1.16
        sb_x0 = sb_x1 - sb_len
        sb_col = hud_builders._hex_lin_rgba("#F8FAFC", 1.0)
        me_sb = hud_builders._make_rounded_rect_mesh("HUD_SB200", sb_x0, sb_x1, +0.10, +0.142, radius=0.012, segs=4)
        o_sb = bpy.data.objects.new("HUD_SB200", me_sb)
        col.objects.link(o_sb)
        o_sb.parent = cam
        o_sb.location = (0.0, 0.0, -8.00)
        o_sb.color = sb_col
        o_sb.data.materials.append(mat_txt)
        hud_builders._configure_hud_flags(o_sb)
        sb_lbl, _, _, _, _ = hud_builders._make_text_obj(
            "HUD_SB200_Txt", "200 nm", font_b, 0.106, 0.0, sb_col, mat_txt, col, cam,
            0.5 * (sb_x0 + sb_x1), +0.175, z=-8.00, space_line=1.10, align_x="CENTER", align_y="BOTTOM"
        )
        tile_obs.extend([o_sb, sb_lbl])

        base_3x2_common_rgba = _render_rgba(scene, os.path.join(tmp_dir, "base_3x2_common.png"), buf, res_w, res_h)
        for o in set(tile_obs):
            bpy.data.objects.remove(o, do_unlink=True)

        # 1a. Separate Tile 0 header pills ('Merge' vs '3D model') for smooth crossfade at f=3960..3990
        def _render_cropped_pill(cid: str, tit: str, acc: str) -> tuple[np.ndarray, int, int]:
            obs_p = _make_pill(
                cid, tit, "", acc, -3.13, +1.73, "TOP", 0.132, 0.08, "#F8FAFC",
                font_b, font_r, mat_txt, mat_card, col, cam,
            )
            full_p = _render_rgba(scene, os.path.join(tmp_dir, f"{cid}.png"), buf, res_w, res_h)
            crop_p, px0, py0 = _crop_nonzero_alpha(full_p, res_w, res_h, pad=pad)
            for o in set(obs_p):
                bpy.data.objects.remove(o, do_unlink=True)
            return crop_p, px0, py0

        crop_merge, mx0, my0 = _render_cropped_pill("Tile_Merge", "Merge", "#28FF58")
        crop_m3d, dx0, dy0 = _render_cropped_pill("Tile_Model3D", "3D model", "#CBD5E1")

        # Keep backward-compatible full base_3x2_rgba with 'Merge' pill baked over base_3x2_common_rgba
        base_3x2_rgba = base_3x2_common_rgba.copy()
        hm, wm = crop_merge.shape[:2]
        dst_m = base_3x2_rgba[my0 : my0 + hm, mx0 : mx0 + wm].astype(np.float32) / 255.0
        src_m = crop_merge.astype(np.float32) / 255.0
        sa = src_m[..., 3:4]
        da = dst_m[..., 3:4]
        out_a = sa + da * (1.0 - sa)
        out_rgb = np.where(
            out_a > 1e-6,
            (src_m[..., :3] * sa + dst_m[..., :3] * da * (1.0 - sa)) / np.maximum(out_a, 1e-6),
            0.0,
        )
        base_3x2_rgba[my0 : my0 + hm, mx0 : mx0 + wm] = np.clip(
            np.rint(np.concatenate([out_rgb, out_a], axis=-1) * 255.0), 0, 255
        ).astype(np.uint8)

        # 1b. Persistent bottom-right copyright badge (exact match with structural HUD_Overlay)
        copy_obs = hud_builders.build_copyright_badge(col, cam, font_r, mat_txt, z_bg=-8.02, z_txt=-8.00)
        full_cp = _render_rgba(scene, os.path.join(tmp_dir, "copyright.png"), buf, res_w, res_h)
        crop_cp, cpx0, cpy0 = _crop_nonzero_alpha(full_cp, res_w, res_h, pad=pad)
        for o in set(copy_obs):
            bpy.data.objects.remove(o, do_unlink=True)

        # 2. Render compact 2-line bottom-left banners (cropped tightly with (x0, y0) anchors)
        assets = {
            "scale": np.int32(scale),
            "res_w": np.int32(res_w),
            "res_h": np.int32(res_h),
            "base_3x2_rgba": base_3x2_rgba,
            "base_3x2_common_rgba": base_3x2_common_rgba,
            "tile0_merge_rgba": crop_merge,
            "tile0_merge_xy": np.array([mx0, my0], dtype=np.int32),
            "tile0_model3d_rgba": crop_m3d,
            "tile0_model3d_xy": np.array([dx0, dy0], dtype=np.int32),
            "copyright_rgba": crop_cp,
            "copyright_xy": np.array([cpx0, cpy0], dtype=np.int32),
        }
        for key, tit, sub, acc in BANNER_SPECS:
            obs_b = _make_pill(
                f"Banner_{key}", tit, sub, acc, -3.13, -1.73, "BOTTOM", 0.132, 0.092, "#F8FAFC",
                font_b, font_r, mat_txt, mat_card, col, cam,
                pad_xy=(0.072, 0.072, 0.044, 0.044), radius=0.038, bar_w=0.024, gap_sub=0.026,
            )
            full_b = _render_rgba(scene, os.path.join(tmp_dir, f"ban_{key}.png"), buf, res_w, res_h)
            crop_b, bx0, by0 = _crop_nonzero_alpha(full_b, res_w, res_h, pad=pad)
            assert by0 >= 900 * scale and (bx0 + crop_b.shape[1]) <= 638 * scale, (
                f"Banner {key} escapes BL cell margin: x={bx0}+{crop_b.shape[1]}, y={by0}"
            )
            print(f"  banner_{key:14s}: x={bx0}, y={by0}, w={crop_b.shape[1]}, h={crop_b.shape[0]}")
            assets[f"banner_{key}_rgba"] = crop_b
            assets[f"banner_{key}_xy"] = np.array([bx0, by0], dtype=np.int32)
            for o in set(obs_b):
                bpy.data.objects.remove(o, do_unlink=True)

        # 2b. Large-cell top-left badge (matches HUD_05_Fluorescence) & 200 nm bottom-right scalebar (3350 nm FOV)
        obs_lc = _make_pill(
            "Large_WF_Card", "Live Fluorescence · 100× / 1.45 NA", "", "#28FF58", -3.08, +1.71, "TOP",
            0.202, 0.132, "#F8FAFC", font_b, font_r, mat_txt, mat_card, col, cam,
            sub_spans=[
                ("TssB", "#28FF58"),
                (" · ", "#CBD5E1"),
                ("ClpV", "#FF5468"),
                (" · ", "#CBD5E1"),
                ("TssM", "#F064FF"),
                (" · ", "#CBD5E1"),
                ("TssA", "#00E5FF"),
            ],
            pad_xy=(0.14, 0.13, 0.10, 0.10), radius=0.052, bar_w=0.032, gap_sub=0.064,
        )
        full_lc = _render_rgba(scene, os.path.join(tmp_dir, "large_wf_card.png"), buf, res_w, res_h)
        crop_lc, lcx0, lcy0 = _crop_nonzero_alpha(full_lc, res_w, res_h, pad=pad)
        assets["large_wf_card_rgba"] = crop_lc
        assets["large_wf_card_xy"] = np.array([lcx0, lcy0], dtype=np.int32)
        for o in set(obs_lc):
            bpy.data.objects.remove(o, do_unlink=True)

        sb200_len = (200.0 / 3350.0) * 6.40
        sb200_x1 = 3.04
        sb200_x0 = sb200_x1 - sb200_len
        me_sb200 = hud_builders._make_rounded_rect_mesh("HUD_SB200_Large", sb200_x0, sb200_x1, -1.46, -1.412, radius=0.014, segs=4)
        o_sb200 = bpy.data.objects.new("HUD_SB200_Large", me_sb200)
        col.objects.link(o_sb200)
        o_sb200.parent = cam
        o_sb200.location = (0.0, 0.0, -8.00)
        o_sb200.color = sb_col
        o_sb200.data.materials.append(mat_txt)
        hud_builders._configure_hud_flags(o_sb200)
        sb200_lbl, _, _, _, _ = hud_builders._make_text_obj(
            "HUD_SB200_Large_Txt", "200 nm", font_b, 0.134, 0.0, sb_col, mat_txt, col, cam,
            0.5 * (sb200_x0 + sb200_x1), -1.375, z=-8.00, space_line=1.10, align_x="CENTER", align_y="BOTTOM"
        )
        full_sb200 = _render_rgba(scene, os.path.join(tmp_dir, "large_wf_sb.png"), buf, res_w, res_h)
        crop_sb200, sbx0, sby0 = _crop_nonzero_alpha(full_sb200, res_w, res_h, pad=pad)
        assets["large_wf_sb_rgba"] = crop_sb200
        assets["large_wf_sb_xy"] = np.array([sbx0, sby0], dtype=np.int32)
        for o in (o_sb200, sb200_lbl):
            bpy.data.objects.remove(o, do_unlink=True)

        # 3. Render Clock Glyph Atlas at exact GN_HUD_TimeClock coordinates (clk_text_x=3.08, clk_y1=1.66, size=0.156)
        clock_size = 0.156
        clk_rgba = hud_builders._hex_lin_rgba("#F8FAFC", 1.0)
        tmp_o, _, _, _, tmp_ymax = hud_builders._make_text_obj(
            "_ClkRef", "540 s (5×)", font_b, clock_size, 0.0, clk_rgba, mat_txt, col, cam,
            0.0, 0.0, z=-8.00, space_line=1.10, align_x="RIGHT", align_y="TOP_BASELINE"
        )
        bpy.data.objects.remove(tmp_o, do_unlink=True)
        clk_text_y = 1.66 - tmp_ymax
        px_per_u = float(res_w) / 6.40

        # Measure exact baseline cursor advance per glyph via "|<g>|" vs "||" bounding width difference
        def _measure_x_span(s_txt):
            to, xmin, xmax, _, _ = hud_builders._make_text_obj(
                "_M", s_txt, font_b, clock_size, 0.0, clk_rgba, mat_txt, col, cam,
                0.0, 0.0, z=-8.00, space_line=1.10, align_x="LEFT", align_y="TOP_BASELINE"
            )
            bpy.data.objects.remove(to, do_unlink=True)
            return float(xmax - xmin)

        w_pipes = _measure_x_span("||")
        px_anchor_right = int(round((3.08 + 3.20) * px_per_u))

        glyph_renders = {}
        glyph_adv_px = {}
        all_rows = []
        # Render digits '0'..'9' + speed suffixes ' s (1×)'..' s (5×)' at exact origin clk_text_y, right-aligned at x=3.08
        tokens = [(str(d), str(d)) for d in range(10)] + [(f"suf_{sp}", f" s ({sp}×)") for sp in range(1, 6)]
        for gkey, gstr in tokens:
            adv_u = _measure_x_span("|" + gstr + "|") - w_pipes
            glyph_adv_px[gkey] = int(round(adv_u * px_per_u))
            go, _, _, _, _ = hud_builders._make_text_obj(
                f"_G_{gkey}", gstr, font_b, clock_size, 0.0, clk_rgba, mat_txt, col, cam,
                3.08, clk_text_y, z=-8.00, space_line=1.10, align_x="RIGHT", align_y="TOP_BASELINE"
            )
            img_g = _render_rgba(scene, os.path.join(tmp_dir, f"g_{gkey}.png"), buf, res_w, res_h)
            ys, xs = np.nonzero(img_g[..., 3] > 0)
            all_rows.extend([int(ys.min()), int(ys.max())])
            glyph_renders[gkey] = (img_g, int(xs.min()), int(xs.max()) + 1)
            bpy.data.objects.remove(go, do_unlink=True)

        # Also render reference full string "45 s (5×)" to verify right-edge & vertical parity
        ref_o, _, _, _, _ = hud_builders._make_text_obj(
            "_Ref45", "45 s (5×)", font_b, clock_size, 0.0, clk_rgba, mat_txt, col, cam,
            3.08, clk_text_y, z=-8.00, space_line=1.10, align_x="RIGHT", align_y="TOP_BASELINE"
        )
        ref_img = _render_rgba(scene, os.path.join(tmp_dir, "ref_45.png"), buf, res_w, res_h)
        ry, rx = np.nonzero(ref_img[..., 3] > 0)
        all_rows.extend([int(ry.min()), int(ry.max())])
        bpy.data.objects.remove(ref_o, do_unlink=True)

        clk_y0 = max(0, min(all_rows) - pad)
        clk_y1 = min(res_h, max(all_rows) + pad + 1)
        assets["clock_y0"] = np.int32(clk_y0)
        assets["clock_right_x"] = np.int32(int(rx.max()) + 1)
        for gkey, (img_g, gx0, gx1) in glyph_renders.items():
            g_crop = img_g[clk_y0:clk_y1, gx0:gx1].copy()
            assets[f"clock_g_{gkey}_rgba"] = g_crop
            assets[f"clock_g_{gkey}_adv"] = np.int32(glyph_adv_px[gkey])
            # right-bearing offset = (px_anchor_right - gx1)
            assets[f"clock_g_{gkey}_rbear"] = np.int32(px_anchor_right - gx1)
        # Keep legacy 5x suffix alias for backward compatibility
        assets["clock_g_suf_rgba"] = assets["clock_g_suf_5_rgba"]
        assets["clock_g_suf_adv"] = assets["clock_g_suf_5_adv"]
        assets["clock_g_suf_rbear"] = assets["clock_g_suf_5_rbear"]

        np.savez_compressed(out_npz, **assets)
        sz_kb = os.path.getsize(out_npz) / 1024.0
        print(
            f"RENDER_FLUOR_HUD_ASSETS_OK: saved {out_npz} ({res_w}x{res_h}, {sz_kb:.1f} KB), "
            f"clock_y0={clk_y0}..{clk_y1}, suf_w={assets['clock_g_suf_rgba'].shape[1]}px in {time.perf_counter()-t0:.1f}s"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
