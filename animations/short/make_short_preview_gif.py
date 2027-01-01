# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Build the 27-frame chronological animated preview GIF from the Short T6SS MP4.

Reuses the Blender 5.3 VSE frame extractor, area downsampling, local 256-color median-cut
quantization, GIF89a LZW writer, and pixel-for-pixel roundtrip verifier from
animations/newyear_2027/make_newyear_gifs.py.

Usage:
    blender --background --factory-startup --python animations/short/make_short_preview_gif.py -- \
        --mp4 animations/short/renders/movie_4k_EEVEE_Cinema/T6SS_Vibrio_Short_4k_EEVEE_Cinema.mp4 \
        --out animations/short/preview_t6ss_short_480p.gif \
        --height 480
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

SHORT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SHORT_DIR.parent.parent
NY_DIR = REPO_ROOT / "animations" / "newyear_2027"
if str(NY_DIR) not in sys.path:
    sys.path.insert(0, str(NY_DIR))
import make_newyear_gifs as ny  # noqa: E402

DEFAULT_MP4 = SHORT_DIR / "renders" / "movie_4k_EEVEE_Cinema" / "T6SS_Vibrio_Short_4k_EEVEE_Cinema.mp4"
DEFAULT_OUT = SHORT_DIR / "preview_t6ss_short_480p.gif"
FRAME_OFFSET = 764  # movie_frame = anim_frame - 764 (Short starts at anim frame 765 -> movie frame 1)

# 27 chronological key beats: 22 structural + 5 key fluorescence microscopy frames
# (anim_frame, delay_cs [centiseconds, 100 = 1.0 s], short_label)
STORY_FRAMES: list[tuple[int, int, str]] = [
    # Structural story (22 frames)
    (815, 110, "f815 Exterior"),
    (848, 70, "f848 Cutaway Sweep"),
    (875, 80, "f875 Cutaway Open"),
    (955, 90, "f955 70S Ribosome PiP"),
    (1025, 90, "f1025 Diffusion TssBC PiP"),
    (1280, 90, "f1280 T6SS Action"),
    (1370, 80, "f1370 Elongating Sheaths"),
    (1505, 90, "f1505 TagX PG Cleave"),
    (1590, 90, "f1590 TssJLM Docking"),
    (1650, 90, "f1650 Baseplate VgrG"),
    (1720, 80, "f1720 Nascent Sheath TssA"),
    (1790, 90, "f1790 Sheath Elongation"),
    (1920, 90, "f1920 Full Cell Sheaths"),
    (2118, 80, "f2118 Poised Site_05"),
    (2148, 80, "f2148 Wave Starts"),
    (2175, 80, "f2175 Spike Puncturing"),
    (2215, 100, "f2215 Extruded Needle"),
    (2350, 90, "f2350 Contracted TssBC PiP"),
    (2540, 90, "f2540 ClpV6 Unfolding"),
    (2760, 80, "f2760 Recycled Pool"),
    (3280, 80, "f3280 Dimming Reveal"),
    (3580, 100, "f3580 Closed Glow HUD"),
    # Key fluorescence microscopy modalities (5 frames)
    (4800, 110, "f4800 WF 100ms"),
    (5330, 110, "f5330 TIRF 500ms"),
    (5900, 110, "f5900 Confocal 3D RL"),
    (7140, 110, "f7140 OMX 3D-SIM MIP"),
    (7580, 150, "f7580 2D TIRF-SIM"),
]


def extract_1080p_frames(mp4_path: Path, anim_frames: list[int], out_dir: Path) -> dict[int, np.ndarray]:
    """Extract exact sRGB frames from the Short MP4 using Blender VSE."""
    out_dir.mkdir(parents=True, exist_ok=True)
    needed = [af for af in sorted(set(anim_frames)) if not (out_dir / f"f_{af:04d}.png").is_file()]
    if needed:
        bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        sc = bpy.context.scene
        sc.render.fps = 30
        sc.render.use_compositing = False
        sc.render.use_sequencer = True
        sc.display_settings.display_device = "sRGB"
        sc.view_settings.view_transform = "Standard"
        sc.view_settings.look = "None"
        sc.view_settings.exposure = 0.0
        sc.view_settings.gamma = 1.0
        sc.render.image_settings.file_format = "PNG"
        sc.render.image_settings.color_mode = "RGB"
        sc.render.image_settings.color_depth = "8"
        sc.render.resolution_x = 1920
        sc.render.resolution_y = 1080
        sc.render.resolution_percentage = 100

        se = sc.sequence_editor_create()
        strips = se.strips if hasattr(se, "strips") else se.sequences
        m = strips.new_movie("SrcShort", str(mp4_path), channel=1, frame_start=1)
        m.blend_type = "REPLACE"
        el = m.elements[0] if getattr(m, "elements", None) else None
        if hasattr(m, "transform") and el is not None:
            m.transform.scale_x = 1920.0 / float(el.orig_width)
            m.transform.scale_y = 1080.0 / float(el.orig_height)
        sc.frame_start = 1
        sc.frame_end = 6936

        for af in needed:
            mf = af - FRAME_OFFSET
            if not (1 <= mf <= 6936):
                raise ValueError(f"Out-of-range movie frame {mf} for animation frame {af}")
            sc.frame_set(mf)
            sc.render.filepath = str(out_dir / f"f_{af:04d}.png")
            bpy.ops.render.render(write_still=True)

    imgs: dict[int, np.ndarray] = {}
    for af in sorted(set(anim_frames)):
        p = out_dir / f"f_{af:04d}.png"
        img = bpy.data.images.load(str(p))
        w, h = int(img.size[0]), int(img.size[1])
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        rgb = (buf.reshape(h, w, 4)[::-1, :, :3] * 255.0 + 0.5).astype(np.uint8)
        bpy.data.images.remove(img)
        imgs[af] = rgb
    return imgs


def _draw_label_box(canvas: np.ndarray, x0: int, y0: int, text: str) -> None:
    """Minimal built-in 5x7 bitmap font banner for optional contact-sheet labels."""
    font = {
        "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
        "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
        "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
        "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
        "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
        "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
        "6": ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
        "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
        "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
        "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
        "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
        "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
        "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
        "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
        "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
        "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
        "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
        "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
        "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
        "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
        "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
        "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
        "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
        "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
        "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
        "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
        "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
        "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
        "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
        "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
        "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
        "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
        "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
        "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
        " ": ["00000"] * 7,
        "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
        "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
        "_": ["00000", "00000", "00000", "00000", "00000", "00000", "11111"],
    }
    s = 2
    txt = text.upper()
    ch, cw, _ = canvas.shape
    bw = len(txt) * 6 * s + 12
    bh = 7 * s + 8
    canvas[y0 : min(ch, y0 + bh), x0 : min(cw, x0 + bw)] = (
        canvas[y0 : min(ch, y0 + bh), x0 : min(cw, x0 + bw)].astype(np.float32) * 0.25
    ).astype(np.uint8)
    cx, cy = x0 + 6, y0 + 4
    for ch_c in txt:
        for ry, row in enumerate(font.get(ch_c, font[" "])):
            for rx, bit in enumerate(row):
                if bit == "1":
                    yy0, xx0 = cy + ry * s, cx + rx * s
                    if yy0 + s <= ch and xx0 + s <= cw:
                        canvas[yy0 : yy0 + s, xx0 : xx0 + s] = (235, 246, 255)
        cx += 6 * s


def save_contact_sheet(frames_rgb: list[np.ndarray], labels: list[str], out_png: Path) -> None:
    cols = 3
    rows = (len(frames_rgb) + cols - 1) // cols
    tw, th, header_h, pad = 640, 360, 26, 8
    cell_h = header_h + th
    w = cols * tw + (cols + 1) * pad
    h = rows * cell_h + (rows + 1) * pad
    canvas = np.full((h, w, 3), 12, dtype=np.uint8)
    for i, (rgb, lbl) in enumerate(zip(frames_rgb, labels)):
        r, c = divmod(i, cols)
        y_hdr = pad + r * (cell_h + pad)
        x0 = pad + c * (tw + pad)
        canvas[y_hdr : y_hdr + header_h, x0 : x0 + tw] = (22, 30, 44)
        _draw_label_box(canvas, x0 + 4, y_hdr + 2, f"{i + 1:02d} {lbl}")
        canvas[y_hdr + header_h : y_hdr + cell_h, x0 : x0 + tw] = ny.downsample_rgb(rgb, tw, th)
    img = bpy.data.images.new("Sheet", width=w, height=h, alpha=False)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = canvas[::-1, :, :].astype(np.float32) / 255.0
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(out_png)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    print(f"[sheet] Saved {out_png} ({w}x{h})")


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else argv
    if "--" in raw:
        raw = raw[raw.index("--") + 1 :]
    ap = argparse.ArgumentParser(description="Build 27-frame Short T6SS animated preview GIF from rendered MP4.")
    ap.add_argument("--mp4", type=Path, default=DEFAULT_MP4, help="Input rendered Short MP4")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output GIF89a path")
    ap.add_argument("--height", type=int, default=480, help="Output GIF height in pixels (16:9 width auto-computed)")
    ap.add_argument("--contact-sheet", type=Path, default=None, help="Optional labeled PNG contact sheet path")
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "t6ss_short_gif_tmp",
        help="Temp frame extraction directory",
    )
    args = ap.parse_args(raw)

    mp4_path = args.mp4.resolve()
    if not mp4_path.is_file():
        raise FileNotFoundError(f"Short MP4 not found: {mp4_path}")

    h_out = int(args.height)
    w_out = int(round(h_out * 16.0 / 9.0 / 2.0) * 2)

    anim_frames = [af for af, _, _ in STORY_FRAMES]
    delays_cs = [d for _, d, _ in STORY_FRAMES]
    labels = [lbl for _, _, lbl in STORY_FRAMES]

    imgs_map = extract_1080p_frames(mp4_path, anim_frames, args.work_dir / "raw_1080p")
    frames_1080 = [imgs_map[af] for af in anim_frames]
    if args.contact_sheet is not None:
        save_contact_sheet(frames_1080, labels, args.contact_sheet.resolve())

    scaled = [ny.downsample_rgb(fr, w_out, h_out) for fr in frames_1080]
    out_path = args.out.resolve()
    quantized = ny.write_gif89a(out_path, scaled, delays_cs)
    ny.verify_gif_roundtrip(out_path, quantized, w_out, h_out)
    tot_s = sum(delays_cs) / 100.0
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"[verify] PIXEL_ROUNDTRIP_OK: {out_path.name} | {w_out}x{h_out} | "
        f"{len(STORY_FRAMES)} frames | {tot_s:.1f} s | {sz_mb:.2f} MiB ({out_path.stat().st_size:,} B)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
