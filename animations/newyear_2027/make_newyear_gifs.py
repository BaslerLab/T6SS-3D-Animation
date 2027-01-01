# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Build 3 crisp animated GIF combinations from the 4K Cycles T6SS_NewYear_2027 MP4.

Uses headless Blender 5.3 VSE to extract exact sRGB frames from the 4K Cycles dark v2 render,
measures & camera-aligns the bacterium across camera push-in frames for seamless encore firing
underneath the final text, encodes local-256-palette GIF89a files via pure NumPy + LZW,
verifies every frame by decoding the written GIFs roundtrip, and writes labeled contact sheets.
"""

from __future__ import annotations

import math
import os
import struct
import sys
from pathlib import Path

import bpy
import numpy as np

NY_DIR = Path(__file__).resolve().parent
DEFAULT_MP4 = NY_DIR / "renders" / "movie_4k_cycles_v2_dark" / "T6SS_NewYear_2027.mp4"
OUT_GIF_DIR = NY_DIR / "renders" / "gifs"
WORK_DIR = NY_DIR / ".gif_tmp"
RAW_FRAMES_DIR = WORK_DIR / "raw_frames"
SHEETS_DIR = WORK_DIR / "sheets"

EXT_W, EXT_H = 1920, 1080  # Crisp 2x2 box average from native 3840x2160


def extract_frames_from_mp4(mp4_path: Path, frame_nums: list[int], out_dir: Path, keep_full: bool = False) -> dict[int, np.ndarray]:
    """Extract exact full-frame 3840x2160 images via Blender VSE (keep native 4K or 2x2 box-average to 1920x1080)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    needed = [f for f in sorted(set(frame_nums)) if not (out_dir / f"f_{f:05d}.png").is_file()]
    if needed:
        bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        scene = bpy.context.scene
        scene.render.fps = 30
        scene.render.use_compositing = False
        scene.render.use_sequencer = True
        scene.display_settings.display_device = "sRGB"
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        scene.view_settings.gamma = 1.0
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"

        se = scene.sequence_editor_create()
        strips = se.strips if hasattr(se, "strips") else se.sequences
        m = strips.new_movie("Src4K", str(mp4_path), channel=1, frame_start=1)
        m.blend_type = "REPLACE"
        orig_w = int(m.elements[0].orig_width) if getattr(m, "elements", None) else 3840
        orig_h = int(m.elements[0].orig_height) if getattr(m, "elements", None) else 2160
        scene.render.resolution_x = orig_w
        scene.render.resolution_y = orig_h
        scene.render.resolution_percentage = 100
        scene.frame_start = 1
        scene.frame_end = 750

        for f in needed:
            scene.frame_set(f)
            scene.render.filepath = str(out_dir / f"f_{f:05d}.png")
            bpy.ops.render.render(write_still=True)

    frames: dict[int, np.ndarray] = {}
    for f in sorted(set(frame_nums)):
        p = out_dir / f"f_{f:05d}.png"
        img = bpy.data.images.load(str(p))
        w, h = int(img.size[0]), int(img.size[1])
        # Flip bottom-up Blender image buffer to top-down RGB uint8, then 2x2 box-downsample to 1920x1080
        arr_flat = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(arr_flat)
        arr_full = (arr_flat.reshape(h, w, 4)[::-1, :, :3] * 255.0 + 0.5).astype(np.uint8)
        bpy.data.images.remove(img)
        if keep_full:
            arr = arr_full
        elif (w, h) == (EXT_W * 2, EXT_H * 2):
            arr = arr_full.reshape(EXT_H, 2, EXT_W, 2, 3).mean(axis=(1, 3)).round().astype(np.uint8)
        else:
            arr = downsample_rgb(arr_full, EXT_W, EXT_H)
        frames[f] = arr
    return frames


def measure_cell_bbox(img: np.ndarray, y_min_frac: float = 0.66) -> tuple[float, float, float, float]:
    """Measure the bacterium bounding box (cx, cy, width, height) in lower portion of frame."""
    h, w, _ = img.shape
    y0 = int(h * y_min_frac)
    sub = img[y0:, :, :]
    bright = sub.max(axis=2) > 18
    ys, xs = np.nonzero(bright)
    if len(xs) < 50:
        return (w * 0.5, h * 0.84, w * 0.42, h * 0.25)
    x_lo, x_hi = float(np.percentile(xs, 1.0)), float(np.percentile(xs, 99.0))
    y_lo, y_hi = float(np.percentile(ys, 1.0) + y0), float(np.percentile(ys, 99.0) + y0)
    return (0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi), x_hi - x_lo, y_hi - y_lo)


def bilinear_resize_shift(img: np.ndarray, scale: float, cx_src: float, cy_src: float, cx_dst: float, cy_dst: float) -> np.ndarray:
    """Scale and shift `img` around cell center so firing cell matches target camera push-in size/position."""
    h, w, _ = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = (xx - cx_dst) / scale + cx_src
    sy = (yy - cy_dst) / scale + cy_src

    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    wx = sx - x0
    wy = sy - y0

    valid = (x0 >= 0) & (x0 < w - 1) & (y0 >= 0) & (y0 < h - 1)
    x0c = np.clip(x0, 0, w - 2)
    y0c = np.clip(y0, 0, h - 2)

    img_f = img.astype(np.float32)
    c00 = img_f[y0c, x0c]
    c10 = img_f[y0c, x0c + 1]
    c01 = img_f[y0c + 1, x0c]
    c11 = img_f[y0c + 1, x0c + 1]
    out = (
        c00 * ((1.0 - wx) * (1.0 - wy))[..., None]
        + c10 * (wx * (1.0 - wy))[..., None]
        + c01 * ((1.0 - wx) * wy)[..., None]
        + c11 * (wx * wy)[..., None]
    )
    out[~valid] = 0.0
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def find_signoff_bottom_y(text_img: np.ndarray) -> int:
    """Locate the bottom row of 'Best wishes from the Basler Lab!' above the cell."""
    h, w, _ = text_img.shape
    # Sign-off text lives around X in [0.52*W .. 0.96*W], Y in [0.46*H .. 0.66*H]
    y_a, y_b = int(0.46 * h), int(0.66 * h)
    x_a, x_b = int(0.52 * w), int(0.96 * w)
    row_max = text_img[y_a:y_b, x_a:x_b].max(axis=(1, 2))
    hits = np.nonzero(row_max > 35)[0]
    if len(hits) == 0:
        return int(0.625 * h)
    return int(y_a + hits[-1] + 6)


def make_encore_composite(
    text_img: np.ndarray,
    fire_img: np.ndarray,
    cell_scale: float,
    fire_c: tuple[float, float],
    text_c: tuple[float, float],
    signoff_bottom_y: int,
    blend_burst_sky: bool = False,
) -> np.ndarray:
    """Place aligned active firing bacterium below finale text with soft feathered transition."""
    h, w, _ = text_img.shape
    fire_aligned = bilinear_resize_shift(fire_img, cell_scale, fire_c[0], fire_c[1], text_c[0], text_c[1])

    # Split safely below "Best wishes from the Basler Lab!" and above top of the aligned firing cell
    cell_top_y = int(text_c[1] - 0.16 * h)
    split_y = max(signoff_bottom_y + 12, min(cell_top_y, signoff_bottom_y + 28))
    feather = 18

    yy = np.arange(h, dtype=np.float32)[:, None]
    alpha_cell = np.clip((yy - split_y) / float(feather), 0.0, 1.0)[..., None]

    # Lower band: replace disassembled cell cleanly with aligned active firing cell
    tf = text_img.astype(np.float32)
    ff = fire_aligned.astype(np.float32)
    comp = tf * (1.0 - alpha_cell) + ff * alpha_cell

    # Above split_y: preserve rockets launching just above OM & optional ambient firework flashes around text
    # Mask out the text core region so HNY / 2027 / Basler Lab remain 100% razor sharp
    text_mask_zone = np.zeros((h, w), dtype=np.float32)
    # Rockets rising strictly out of the cell (between split_y - 0.08*H and split_y)
    yy_rel = np.clip((split_y - yy) / (0.09 * h), 0.0, 1.0)
    rocket_zone = (1.0 - yy_rel) * (yy < split_y)
    # Keep rockets cleanly visible right above the dorsal membrane (below 2027)
    comp = np.where(rocket_zone[..., None] > 0.02, np.maximum(comp, tf + 0.92 * ff * rocket_zone[..., None]), comp)

    if blend_burst_sky:
        # Blend outer firework bursts in upper corners/sides while protecting center text area
        text_bright = (text_img.max(axis=2) > 28).astype(np.float32)
        # Simple 9x9 box dilation around text letters
        pad = 10
        dil = np.zeros_like(text_bright)
        for dy in (-pad, 0, pad):
            for dx in (-pad, 0, pad):
                dil = np.maximum(dil, np.roll(np.roll(text_bright, dy, axis=0), dx, axis=1))
        sky_protect = (1.0 - 0.85 * dil) * (yy < signoff_bottom_y)
        comp = np.maximum(comp, ff * sky_protect[..., None] * 0.78)

    return np.clip(np.round(comp), 0, 255).astype(np.uint8)


def downsample_rgb(img: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Crisp area-averaged downsampling from EXT_W x EXT_H (exact integer ratio or box)."""
    h, w, _ = img.shape
    if w == out_w and h == out_h:
        return img
    # Exact grid resampling via bilinear/area sampling
    yy = (np.arange(out_h, dtype=np.float32) + 0.5) * (h / float(out_h)) - 0.5
    xx = (np.arange(out_w, dtype=np.float32) + 0.5) * (w / float(out_w)) - 0.5
    y0 = np.clip(np.floor(yy).astype(np.int32), 0, h - 2)[:, None]
    x0 = np.clip(np.floor(xx).astype(np.int32), 0, w - 2)[None, :]
    wy = np.clip(yy[:, None] - y0, 0.0, 1.0)[..., None]
    wx = np.clip(xx[None, :] - x0, 0.0, 1.0)[..., None]
    f = img.astype(np.float32)
    out = (
        f[y0, x0] * ((1.0 - wx) * (1.0 - wy))
        + f[y0, x0 + 1] * (wx * (1.0 - wy))
        + f[y0 + 1, x0] * ((1.0 - wx) * wy)
        + f[y0 + 1, x0 + 1] * (wx * wy)
    )
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def quantize_frame_256(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median-cut 255-color local palette + reserved index 0=(0,0,0) for pitch-dark background."""
    h, w, _ = img.shape
    flat = img.reshape(-1, 3)
    dark_mask = flat.max(axis=1) <= 4
    fg = flat[~dark_mask]

    palette = np.zeros((256, 3), dtype=np.uint8)
    if len(fg) == 0:
        return palette, np.zeros((h, w), dtype=np.uint8)

    # Stride-sample up to ~60k foreground pixels for fast median-cut
    step = max(1, len(fg) // 60000)
    pts = fg[::step]
    buckets = [pts]
    while len(buckets) < 255:
        # Split bucket with largest channel range * log(count)
        best_i = -1
        best_score = -1.0
        best_ch = 0
        for i, b in enumerate(buckets):
            if len(b) < 2:
                continue
            ranges = b.max(axis=0).astype(np.int32) - b.min(axis=0).astype(np.int32)
            ch = int(np.argmax(ranges))
            score = float(ranges[ch]) * math.log2(len(b) + 1.0)
            if ranges[ch] > 0 and score > best_score:
                best_score = score
                best_i = i
                best_ch = ch
        if best_i < 0:
            break
        b = buckets.pop(best_i)
        order = np.argsort(b[:, best_ch], kind="mergesort")
        b_sorted = b[order]
        mid = len(b_sorted) // 2
        buckets.append(b_sorted[:mid])
        buckets.append(b_sorted[mid:])

    n_fg = min(255, len(buckets))
    fg_pal = np.zeros((n_fg, 3), dtype=np.float32)
    for i in range(n_fg):
        fg_pal[i] = buckets[i].mean(axis=0)
    palette[1 : 1 + n_fg] = np.clip(np.round(fg_pal), 0, 255).astype(np.uint8)

    # Vectorized nearest-palette mapping in chunks (keep memory small)
    indices = np.zeros(len(flat), dtype=np.uint8)
    fg_idx = np.nonzero(~dark_mask)[0]
    pal_f = palette[1 : 1 + n_fg].astype(np.int32)
    pal_sq = np.sum(pal_f * pal_f, axis=1)  # (K,)
    chunk = 32768
    for s in range(0, len(fg_idx), chunk):
        sl = fg_idx[s : s + chunk]
        px = flat[sl].astype(np.int32)
        # ||px - pal||^2 = ||px||^2 + ||pal||^2 - 2 px . pal^T (skip ||px||^2 for argmin)
        dist2 = pal_sq[None, :] - 2 * (px @ pal_f.T)
        indices[sl] = (np.argmin(dist2, axis=1) + 1).astype(np.uint8)

    return palette, indices.reshape(h, w)


def lzw_encode_gif(indices: np.ndarray, min_code_size: int = 8) -> bytes:
    """Fast standard GIF89a variable-width LSB-first LZW encoder."""
    clear_code = 1 << min_code_size
    eoi_code = clear_code + 1
    out = bytearray()
    out_append = out.append
    bit_buf = 0
    bit_cnt = 0

    flat = indices.ravel().tolist()
    code_size = min_code_size + 1
    max_for_size = 1 << code_size
    next_code = eoi_code + 1
    table: dict[int, int] = {}
    table_get = table.get

    # Emit clear_code
    bit_buf |= clear_code << bit_cnt
    bit_cnt += code_size
    while bit_cnt >= 8:
        out_append(bit_buf & 0xFF)
        bit_buf >>= 8
        bit_cnt -= 8

    if not flat:
        bit_buf |= eoi_code << bit_cnt
        bit_cnt += code_size
        while bit_cnt >= 8:
            out_append(bit_buf & 0xFF)
            bit_buf >>= 8
            bit_cnt -= 8
    else:
        w_code = flat[0]
        for k in flat[1:]:
            key = (w_code << 8) | k
            hit = table_get(key)
            if hit is not None:
                w_code = hit
            else:
                bit_buf |= w_code << bit_cnt
                bit_cnt += code_size
                while bit_cnt >= 8:
                    out_append(bit_buf & 0xFF)
                    bit_buf >>= 8
                    bit_cnt -= 8

                if next_code < 4096:
                    table[key] = next_code
                    if next_code == max_for_size and code_size < 12:
                        code_size += 1
                        max_for_size = 1 << code_size
                    next_code += 1
                else:
                    bit_buf |= clear_code << bit_cnt
                    bit_cnt += code_size
                    while bit_cnt >= 8:
                        out_append(bit_buf & 0xFF)
                        bit_buf >>= 8
                        bit_cnt -= 8
                    table.clear()
                    code_size = min_code_size + 1
                    max_for_size = 1 << code_size
                    next_code = eoi_code + 1
                w_code = k

        bit_buf |= w_code << bit_cnt
        bit_cnt += code_size
        while bit_cnt >= 8:
            out_append(bit_buf & 0xFF)
            bit_buf >>= 8
            bit_cnt -= 8

        bit_buf |= eoi_code << bit_cnt
        bit_cnt += code_size
        while bit_cnt >= 8:
            out_append(bit_buf & 0xFF)
            bit_buf >>= 8
            bit_cnt -= 8

    if bit_cnt > 0:
        out_append(bit_buf & 0xFF)

    # Pack into <=255-byte sub-blocks + terminator
    blocked = bytearray([min_code_size])
    pos = 0
    while pos < len(out):
        sz = min(255, len(out) - pos)
        blocked.append(sz)
        blocked.extend(out[pos : pos + sz])
        pos += sz
    blocked.append(0)
    return bytes(blocked)


def write_gif89a(out_path: Path, frames_rgb: list[np.ndarray], delays_cs: list[int]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Quantize frames with local 256-color palettes and write an infinite-loop GIF89a."""
    h, w, _ = frames_rgb[0].shape
    buf = bytearray(b"GIF89a")
    # Logical Screen Descriptor (no GCT)
    buf.extend(struct.pack("<HHBBB", w, h, 0x70, 0, 0))
    # Netscape 2.0 infinite loop
    buf.extend(b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00")

    quantized: list[tuple[np.ndarray, np.ndarray]] = []
    for img, d_cs in zip(frames_rgb, delays_cs):
        pal, idx_arr = quantize_frame_256(img)
        quantized.append((pal, idx_arr))
        # Graphic Control Extension (Do Not Dispose = 0x04)
        buf.extend(struct.pack("<BBBBHBB", 0x21, 0xF9, 4, 0x04, int(d_cs), 0, 0))
        # Image Descriptor (LCT present, 256 entries -> 0x87)
        buf.extend(struct.pack("<BHHHHB", 0x2C, 0, 0, w, h, 0x87))
        buf.extend(pal.tobytes())
        buf.extend(lzw_encode_gif(idx_arr, min_code_size=8))

    buf.append(0x3B)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(buf))
    return quantized


def verify_gif_roundtrip(gif_path: Path, expected_q: list[tuple[np.ndarray, np.ndarray]], w: int, h: int) -> None:
    """Parse written GIF89a bytes and LZW-decode every frame to assert 100% pixel fidelity."""
    data = gif_path.read_bytes()
    assert data[:6] == b"GIF89a", f"Bad GIF header in {gif_path}"
    gw, gh, packed, _, _ = struct.unpack("<HHBBB", data[6:13])
    assert (gw, gh) == (w, h), f"Dim mismatch: {(gw, gh)} != {(w, h)}"
    pos = 13
    if packed & 0x80:
        pos += 3 * (1 << ((packed & 7) + 1))

    decoded_frames: list[np.ndarray] = []
    while pos < len(data):
        intro = data[pos]
        pos += 1
        if intro == 0x3B:
            break
        if intro == 0x21:
            pos += 1  # label
            while True:
                bsz = data[pos]
                pos += 1
                if bsz == 0:
                    break
                pos += bsz
        elif intro == 0x2C:
            _, _, fw, fh, lp = struct.unpack("<HHHHB", data[pos : pos + 9])
            pos += 9
            if lp & 0x80:
                pos += 3 * (1 << ((lp & 7) + 1))
            min_cs = data[pos]
            pos += 1
            raw_lzw = bytearray()
            while True:
                bsz = data[pos]
                pos += 1
                if bsz == 0:
                    break
                raw_lzw.extend(data[pos : pos + bsz])
                pos += bsz

            # Decode LZW stream with fast byte-buffered bit reader
            clear_c = 1 << min_cs
            eoi_c = clear_c + 1
            bit_buf = 0
            bit_cnt = 0
            bi = 0
            n_bytes = len(raw_lzw)
            cs = min_cs + 1
            mask_cs = (1 << cs) - 1
            next_c = eoi_c + 1
            max_cs_next = 1 << cs
            dct: list[bytes] = [bytes([i]) for i in range(clear_c)] + [b"", b""]
            out_px = bytearray()
            prev = b""
            while True:
                while bit_cnt < cs and bi < n_bytes:
                    bit_buf |= raw_lzw[bi] << bit_cnt
                    bi += 1
                    bit_cnt += 8
                if bit_cnt < cs:
                    break
                c = bit_buf & mask_cs
                bit_buf >>= cs
                bit_cnt -= cs

                if c == clear_c:
                    cs = min_cs + 1
                    mask_cs = (1 << cs) - 1
                    max_cs_next = 1 << cs
                    next_c = eoi_c + 1
                    del dct[eoi_c + 1 :]
                    prev = b""
                    continue
                if c == eoi_c:
                    break
                if c < len(dct):
                    entry = dct[c]
                elif c == len(dct) and prev:
                    entry = prev + prev[:1]
                else:
                    raise AssertionError(f"Corrupt LZW code {c} (dict len {len(dct)}) in {gif_path}")
                out_px.extend(entry)
                if prev:
                    if len(dct) < 4096:
                        dct.append(prev + entry[:1])
                        next_c += 1
                        if next_c == max_cs_next and cs < 12:
                            cs += 1
                            mask_cs = (1 << cs) - 1
                            max_cs_next = 1 << cs
                prev = entry

            arr = np.frombuffer(bytes(out_px), dtype=np.uint8).reshape(fh, fw)
            decoded_frames.append(arr)
        else:
            raise AssertionError(f"Unknown GIF block 0x{intro:02x} at {pos-1}")

    assert len(decoded_frames) == len(expected_q), f"Frame count {len(decoded_frames)} != {len(expected_q)}"
    for i, (dec, (_, exp_idx)) in enumerate(zip(decoded_frames, expected_q)):
        assert np.array_equal(dec, exp_idx), f"Decoded pixel mismatch on frame {i} in {gif_path}"


def save_contact_sheet(frames_rgb: list[np.ndarray], labels: list[str], out_png: Path, cols: int = 5) -> None:
    """Save a crisp labeled contact sheet PNG via Blender Image datablock."""
    h, w, _ = frames_rgb[0].shape
    rows = (len(frames_rgb) + cols - 1) // cols
    pad = 8
    sh_w = cols * w + (cols + 1) * pad
    sh_h = rows * h + (rows + 1) * pad
    sheet = np.full((sh_h, sh_w, 3), 24, dtype=np.uint8)
    for idx, im in enumerate(frames_rgb):
        r, c = divmod(idx, cols)
        y0 = pad + r * (h + pad)
        x0 = pad + c * (w + pad)
        sheet[y0 : y0 + h, x0 : x0 + w] = im
        # Thin cyan border on top-left corner proportional to frame index
        sheet[y0 : y0 + 4, x0 : x0 + min(w, 28 + idx * 14)] = (40, 220, 255)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    # Flip top-down -> bottom-up RGBA float32 for bpy.data.images
    rgba = np.ones((sh_h, sh_w, 4), dtype=np.float32)
    rgba[:, :, :3] = sheet[::-1, :, :] / 255.0
    bimg = bpy.data.images.new("SheetTmp", width=sh_w, height=sh_h, alpha=False)
    bimg.pixels.foreach_set(rgba.ravel())
    bimg.filepath_raw = str(out_png)
    bimg.file_format = "PNG"
    bimg.save()
    bpy.data.images.remove(bimg)


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    if "--" in raw_argv:
        raw_argv = raw_argv[raw_argv.index("--") + 1 :]
    only_v1_15f = "--only-v1-15f" in raw_argv
    mp4_path = DEFAULT_MP4
    if "--mp4" in raw_argv:
        idx_m = raw_argv.index("--mp4")
        if idx_m + 1 < len(raw_argv):
            mp4_path = Path(raw_argv[idx_m + 1]).resolve()
    heights_arg = ""
    if "--v1-15f-heights" in raw_argv:
        idx_h = raw_argv.index("--v1-15f-heights")
        if idx_h + 1 < len(raw_argv):
            heights_arg = raw_argv[idx_h + 1]

    v1_15f_specs = [
        (158, 60),  # 1. All 10 sheaths extended
        (164, 28),  # 2. Wave 1 Site 0 (cyan) contraction
        (172, 28),  # 3. Wave 1 Site 8 (red) contraction
        (180, 28),  # 4. Wave 1 Site 2 (yellow) contraction
        (188, 28),  # 5. Wave 1 Site 9 (blue) contraction
        (196, 28),  # 6. Wave 1 Site 1 (green) contraction
        (204, 30),  # 7. Wave 1 Site 7 (magenta) contraction + first cyan burst
        (226, 36),  # 8. Wave 1 multi-colored explosions
        (252, 38),  # 9. Wave 1 outward+downward cascade
        (343, 32),  # 10. HAPPY NEW YEAR forming + Wave 2 Site 3 (yellow) contraction
        (349, 30),  # 11. Wave 2 Sites 5 (cyan) & 4 (magenta) contractions
        (356, 32),  # 12. Wave 2 Site 6 (green) contraction + all 4 central rockets rising
        (385, 40),  # 13. HAPPY NEW YEAR crisp + Wave 2 central starburst explosions
        (520, 45),  # 14. HAPPY NEW YEAR + 2027 locked
        (630, 160), # 15. Full finale + Best wishes from the Basler Lab! hold
    ]

    if heights_arg.strip():
        target_heights = [int(x.strip()) for x in heights_arg.split(",") if x.strip()]
        req_frames = [f for f, _ in v1_15f_specs]
        need_full_4k = any(h > 1080 for h in target_heights)
        raw_src = extract_frames_from_mp4(mp4_path, req_frames, RAW_FRAMES_DIR, keep_full=need_full_4k)
        delays_15 = [d for _, d in v1_15f_specs]
        dur_s = sum(delays_15) / 100.0
        for gh in target_heights:
            gw = int(round(gh * 16.0 / 9.0 / 2.0)) * 2
            imgs_h = []
            for f, _ in v1_15f_specs:
                src_im = raw_src[f]
                if need_full_4k and gh <= 1080 and src_im.shape[:2] == (2160, 3840):
                    # Crisp 2x2 box prefilter before bilinear downsample
                    src_im = src_im.reshape(1080, 2, 1920, 2, 3).mean(axis=(1, 3)).round().astype(np.uint8)
                imgs_h.append(downsample_rgb(src_im, gw, gh))
            gname = f"gif_v1_chronological_15f_{gh}p.gif"
            gpath = OUT_GIF_DIR / gname
            q = write_gif89a(gpath, imgs_h, delays_15)
            verify_gif_roundtrip(gpath, q, gw, gh)
            sz_mb = gpath.stat().st_size / (1024.0 * 1024.0)
            print(f"GIF_OK: {gpath} | {gw}x{gh} | {len(imgs_h)} frames | loop={dur_s:.2f}s | {sz_mb:.2f} MB | ROUNDTRIP_VERIFIED", flush=True)
            del imgs_h, q
        return 0

    if only_v1_15f:
        req_frames = [f for f, _ in v1_15f_specs]
    else:
        req_frames = sorted(set([160, 164, 180, 187, 194, 226, 230, 250, 346, 350, 355, 385, 386, 520, 620, 630, 650] + [f for f, _ in v1_15f_specs]))
    raw = extract_frames_from_mp4(mp4_path, req_frames, RAW_FRAMES_DIR)

    # Exact analytical perspective alignment from Camera_NY_2027 keyframes:
    # Wide (f=165..385): loc=(0,-6800,+1050) -> Finale (f=575..750): loc=(0,-6450,+1060)
    # Cell center (0,0,+100) at 1920x1080 (f_px = 2400): y_wide=875.3, y_finale=897.2, scale=6800/6450
    scale_align = 6800.0 / 6450.0
    c_fire = (960.0, 540.0 + 2400.0 * (1050.0 - 100.0) / 6800.0)
    c_text = (960.0, 540.0 + 2400.0 * (1060.0 - 100.0) / 6450.0)
    signoff_y = find_signoff_bottom_y(raw[630])
    print(f"CELL_ALIGN: fire_center=({c_fire[0]:.1f},{c_fire[1]:.1f}) -> text_center=({c_text[0]:.1f},{c_text[1]:.1f}) | scale={scale_align:.4f} | signoff_y={signoff_y}")

    def ds(im: np.ndarray, w: int, h: int) -> np.ndarray:
        return downsample_rgb(im, w, h)

    def enc(text_f: int, fire_f: int, w: int, h: int, burst_sky: bool = False) -> np.ndarray:
        comp = make_encore_composite(raw[text_f], raw[fire_f], scale_align, (c_fire[0], c_fire[1]), (c_text[0], c_text[1]), signoff_y, blend_burst_sky=burst_sky)
        return ds(comp, w, h)

    # 1b. gif_v1_chronological_15f.gif (768x432, 15 frames with gradual sequential contractions)
    v1_15f_imgs = [ds(raw[f], 768, 432) for f, _ in v1_15f_specs]
    v1_15f_delays = [d for _, d in v1_15f_specs]

    if only_v1_15f:
        outputs = [
            ("gif_v1_chronological_15f.gif", v1_15f_imgs, v1_15f_delays, 768, 432, "contact_v1_15f.png"),
        ]
    else:
        # 1. gif_v1_chronological_10f.gif (768x432, 10 pure chronological frames from 4K render)
        v1_specs = [
            (160, 70), (164, 35), (187, 35), (226, 40), (250, 40),
            (346, 45), (355, 40), (385, 45), (520, 50), (630, 160),
        ]
        v1_imgs = [ds(raw[f], 768, 432) for f, _ in v1_specs]
        v1_delays = [d for _, d in v1_specs]

        # 2. gif_v2_encore_firing_12f.gif (768x432, 12 frames: story + 5 encore T6SS firing frames under full text)
        v2_imgs = [
            ds(raw[160], 768, 432), ds(raw[164], 768, 432), ds(raw[226], 768, 432),
            ds(raw[346], 768, 432), ds(raw[385], 768, 432), ds(raw[520], 768, 432),
            ds(raw[620], 768, 432), enc(630, 164, 768, 432, False), enc(630, 180, 768, 432, True),
            enc(650, 194, 768, 432, True), enc(630, 346, 768, 432, False), enc(650, 355, 768, 432, False),
        ]
        v2_delays = [65, 34, 38, 36, 40, 44, 52, 34, 34, 34, 36, 95]

        # 3. gif_v3_compact_encore_10f.gif (640x360, compact 10-frame loop with 4 encore firing frames)
        v3_imgs = [
            ds(raw[160], 640, 360), ds(raw[180], 640, 360), ds(raw[230], 640, 360),
            ds(raw[350], 640, 360), ds(raw[386], 640, 360), ds(raw[620], 640, 360),
            enc(630, 164, 640, 360, False), enc(650, 187, 640, 360, True),
            enc(630, 346, 640, 360, False), enc(650, 355, 640, 360, False),
        ]
        v3_delays = [60, 32, 38, 35, 40, 50, 32, 32, 34, 90]

        outputs = [
            ("gif_v1_chronological_10f.gif", v1_imgs, v1_delays, 768, 432, "contact_v1.png"),
            ("gif_v1_chronological_15f.gif", v1_15f_imgs, v1_15f_delays, 768, 432, "contact_v1_15f.png"),
            ("gif_v2_encore_firing_12f.gif", v2_imgs, v2_delays, 768, 432, "contact_v2.png"),
            ("gif_v3_compact_encore_10f.gif", v3_imgs, v3_delays, 640, 360, "contact_v3.png"),
        ]

    for gname, imgs, delays, gw, gh, sheet_name in outputs:
        gpath = OUT_GIF_DIR / gname
        q = write_gif89a(gpath, imgs, delays)
        verify_gif_roundtrip(gpath, q, gw, gh)
        save_contact_sheet(imgs, [str(i + 1) for i in range(len(imgs))], SHEETS_DIR / sheet_name, cols=4 if len(imgs) == 12 else 5)
        sz_mb = gpath.stat().st_size / (1024.0 * 1024.0)
        dur_s = sum(delays) / 100.0
        print(f"GIF_OK: {gpath} | {gw}x{gh} | {len(imgs)} frames | loop={dur_s:.2f}s | {sz_mb:.2f} MB | ROUNDTRIP_VERIFIED")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
