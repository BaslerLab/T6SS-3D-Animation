# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
r"""Composite rotating 3D molecular legend PiP overlays onto rendered structural PNG frames (Acts 3A, 4, 6).

Zero external dependencies: pure NumPy + Blender bpy.data.images.load (PNG reader) + zlib PNG writer.

Usage:
    blender -b --factory-startup --python scripts/composite_legend_pips.py -- \
        --frames-dir C:\Temp\T6SS_Render\frames --pips-dir C:\Temp\T6SS_Render\data\legend_pips \
        --start 820 --end 2860 [--marker-file C:\Temp\T6SS_Render\frames\.pips_composited.json]
"""

import argparse
import json
import math
import os
import sys
import time

import bpy
import numpy as np

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from render_sim_worker import load_into_buffer, save_png_u8


def load_pips_library(pips_dir: str) -> tuple[list[dict], dict[str, dict]]:
    manifest_path = os.path.join(pips_dir, "manifest.json")
    with open(manifest_path, "r") as f:
        manifest = json.load(f)
    pips = manifest["pips"]
    loaded = {}
    for item in pips:
        d = np.load(os.path.join(pips_dir, item["npz"]))
        sb_rgba = (
            d["scalebar_rgba"].astype(np.float32) / np.float32(255.0)
            if "scalebar_rgba" in d.files
            else None
        )
        loaded[item["name"]] = {
            "card_rgba": d["card_rgba"].astype(np.float32) / np.float32(255.0),
            "mol_frames_rgba": d["mol_frames_rgba"].astype(np.float32) / np.float32(255.0),
            "scalebar_rgba": sb_rgba,
        }
    return pips, loaded


def _cosine_fade(frame: int, f0: int, f1: int, fade_f: int = 10) -> float:
    if frame < f0 or frame > f1:
        return 0.0
    if frame < f0 + fade_f:
        u = float(frame - f0) / float(max(fade_f, 1))
        return 0.5 * (1.0 - math.cos(math.pi * u))
    if frame > f1 - fade_f:
        u = float(f1 - frame) / float(max(fade_f, 1))
        return 0.5 * (1.0 - math.cos(math.pi * u))
    return 1.0


def composite_pip_on_rgb(
    rgb_u8: np.ndarray,
    frame: int,
    pips_meta: list[dict],
    loaded_pips: dict[str, dict],
) -> np.ndarray:
    """Overlay active rotating 3D molecular legend PiP onto a top-down 1080p/4K uint8 RGB frame."""
    f = int(frame)
    active = []
    for item in pips_meta:
        alpha_fade = _cosine_fade(f, int(item["f_start"]), int(item["f_end"]), fade_f=10)
        if alpha_fade > 0.001:
            active.append((item, alpha_fade))
    if not active:
        return rgb_u8

    out = rgb_u8.copy()
    for item, fade in active:
        x0, y0 = int(item["x0"]), int(item["y0"])
        w, h, cap_h = int(item["w"]), int(item["h"]), int(item["cap_h"])
        n_rot = int(item["n_rot"])
        rot_step = float(item.get("rot_step", 0.5))
        idx_k = int((f - int(item["f_start"])) * rot_step) % n_rot

        pdata = loaded_pips[item["name"]]
        card = pdata["card_rgba"]
        mol = pdata["mol_frames_rgba"][idx_k]
        sb = pdata.get("scalebar_rgba")

        dst = out[y0 : y0 + h, x0 : x0 + w].astype(np.float32) / np.float32(255.0)
        ca = card[..., 3:4] * np.float32(fade)
        dst = card[..., :3] * ca + dst * (np.float32(1.0) - ca)

        ma = mol[..., 3:4] * np.float32(fade)
        sub = dst[cap_h:h, :, :]
        dst[cap_h:h, :, :] = mol[..., :3] * ma + sub * (np.float32(1.0) - ma)

        if sb is not None:
            sa = sb[..., 3:4] * np.float32(fade)
            dst = sb[..., :3] * sa + dst * (np.float32(1.0) - sa)

        out[y0 : y0 + h, x0 : x0 + w] = np.clip(np.rint(np.clip(dst, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    return out


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description="Composite rotating 3D molecular legend PiPs onto EEVEE PNG frames.")
    ap.add_argument("--frames-dir", required=True, help="Directory with frame_#####.png")
    ap.add_argument("--pips-dir", default=os.path.join(REPO_ROOT, "data", "legend_pips"), help="Path to legend_pips dir")
    ap.add_argument("--variant", choices=("full", "short"), default=os.environ.get("T6SS_VARIANT", "full"), help="Animation variant: full or short (default: full)")
    ap.add_argument("--start", type=int, default=None, help="First frame to check/composite (default: 820 full / 910 short)")
    ap.add_argument("--end", type=int, default=2860, help="Last frame to check/composite (default: 2860)")
    ap.add_argument("--frames", default="", help="Optional comma-separated explicit frame list or a-b ranges")
    ap.add_argument("--marker-file", default="", help="Optional JSON marker file preventing double-compositing")
    args = ap.parse_args(argv)
    if args.start is None:
        args.start = 910 if args.variant == "short" else 820

    t0 = time.perf_counter()
    pips_dir_abs = os.path.abspath(args.pips_dir)
    with open(os.path.join(pips_dir_abs, "manifest.json"), "r") as f_man:
        pip_manifest = json.load(f_man)
    pip_res_w = int(pip_manifest.get("res_w", 1920))
    pip_res_h = int(pip_manifest.get("res_h", 1080))
    pips_meta, loaded_pips = load_pips_library(pips_dir_abs)
    if args.variant == "short":
        short_pip_window_overrides = {"pip_01_ribosome": (910, 995), "pip_02_tssbc_ext": (995, 1080)}
        for item in pips_meta:
            ov = short_pip_window_overrides.get(item.get("name"))
            if ov is not None:
                item["f_start"], item["f_end"] = int(ov[0]), int(ov[1])
    img_w: int | None = None
    img_h: int | None = None
    buf: np.ndarray | None = None
    raw_png: np.ndarray | None = None

    markers: dict[str, list[int]] = {}
    marker_path = os.path.abspath(args.marker_file) if args.marker_file else ""
    if marker_path and os.path.isfile(marker_path):
        try:
            with open(marker_path, "r") as fm:
                markers = json.load(fm)
        except Exception:
            markers = {}

    if args.frames.strip():
        frame_iter: list[int] = []
        seen: set[int] = set()
        for tok in args.frames.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "-" in tok:
                a_s, b_s = tok.split("-", 1)
                a, b = int(a_s), int(b_s)
                if b < a:
                    raise ValueError(f"Invalid frame range in --frames: {tok}")
                for fv in range(a, b + 1):
                    if fv not in seen:
                        seen.add(fv)
                        frame_iter.append(fv)
            else:
                fv = int(tok)
                if fv not in seen:
                    seen.add(fv)
                    frame_iter.append(fv)
        frame_iter.sort()
    else:
        frame_iter = list(range(int(args.start), int(args.end) + 1))

    updated = 0
    skipped = 0
    for f in frame_iter:
        if not any(_cosine_fade(f, int(it["f_start"]), int(it["f_end"]), 10) > 0.001 for it in pips_meta):
            continue
        p = os.path.join(args.frames_dir, f"frame_{f:05d}.png")
        if not os.path.isfile(p):
            continue
        st = os.stat(p)
        sig = [int(st.st_size), int(st.st_mtime_ns)]
        f_key = f"{f:05d}"
        if marker_path and markers.get(f_key) == sig:
            skipped += 1
            continue

        if buf is None:
            probe = bpy.data.images.load(p)
            img_w, img_h = int(probe.size[0]), int(probe.size[1])
            bpy.data.images.remove(probe)
            if (img_w, img_h) != (pip_res_w, pip_res_h):
                raise ValueError(
                    f"Frame resolution ({img_w}x{img_h}) in {p} does not match PiP library "
                    f"({pip_res_w}x{pip_res_h}) in {args.pips_dir}"
                )
            buf = np.empty(img_w * img_h * 4, dtype=np.float32)
            raw_png = np.zeros((img_h, 1 + img_w * 3), dtype=np.uint8)

        assert img_w is not None and img_h is not None
        load_into_buffer(p, buf, img_w, img_h)
        rgb_u8 = np.clip(np.rint(buf.reshape(img_h, img_w, 4)[::-1, :, :3] * 255.0), 0, 255).astype(np.uint8)
        out_u8 = composite_pip_on_rgb(rgb_u8, f, pips_meta, loaded_pips)
        save_png_u8(out_u8, p, raw_buf=raw_png)

        if marker_path:
            st_after = os.stat(p)
            markers[f_key] = [int(st_after.st_size), int(st_after.st_mtime_ns)]
        updated += 1

    if marker_path and updated > 0:
        os.makedirs(os.path.dirname(marker_path), exist_ok=True)
        with open(marker_path, "w") as fm:
            json.dump(markers, fm)

    print(f"COMPOSITE_LEGEND_PIPS_OK: updated={updated}, skipped={skipped} frames in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
