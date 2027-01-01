# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Standalone ISO BMFF binary validator for the exported T6SS Vibrio cholerae MP4 video."""

import argparse
import os
import struct
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MP4_PATH = os.path.join(REPO_ROOT, "T6SS_Vibrio_Animation.mp4")

CONTAINER_BOXES = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"udta", b"edts"}


def verify_mp4(
    mp4_path: str,
    expected_frames: int = 7700,
    fps: int = 30,
    expected_width: int = 1920,
    expected_height: int = 1080,
    expect_audio: bool = False,
) -> dict:
    assert os.path.exists(mp4_path), f"MP4 file not found: {mp4_path}"
    size = os.path.getsize(mp4_path)
    assert size > 1_000_000, f"MP4 file suspiciously small ({size} bytes)"

    top_boxes = []
    info = {
        "path": mp4_path,
        "size_bytes": size,
        "size_mb": round(size / (1024.0 * 1024.0), 2),
    }

    def walk(f, end, depth=0):
        while f.tell() < end:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            sz, btype = struct.unpack(">I4s", hdr)
            hdr_len = 8
            if sz == 1:
                sz = struct.unpack(">Q", f.read(8))[0]
                hdr_len = 16
            elif sz == 0:
                sz = end - (f.tell() - 8)
            box_start = f.tell() - hdr_len
            box_end = box_start + sz
            if depth == 0:
                top_boxes.append(btype.decode("ascii", "replace"))
            if btype == b"mvhd":
                ver = struct.unpack(">B3x", f.read(4))[0]
                if ver == 0:
                    _, _, ts, dur = struct.unpack(">IIII", f.read(16))
                else:
                    _, _, ts, dur = struct.unpack(">QQIQ", f.read(24))
                info["mvhd_timescale"] = ts
                info["mvhd_duration_s"] = round(dur / ts, 3)
            elif btype == b"tkhd":
                ver = struct.unpack(">B3x", f.read(4))[0]
                f.seek(72 if ver == 0 else 84, os.SEEK_CUR)
                w_fx, h_fx = struct.unpack(">II", f.read(8))
                info.setdefault("tkhd_wh", []).append((round(w_fx / 65536.0, 1), round(h_fx / 65536.0, 1)))
            elif btype == b"hdlr":
                hdlr_bytes = f.read(12)
                if len(hdlr_bytes) >= 12:
                    info.setdefault("handlers", []).append(hdlr_bytes[8:12].decode("ascii", "replace"))
            elif btype == b"stsz":
                _, _, sample_count = struct.unpack(">4sII", f.read(12))
                info.setdefault("stsz_all", []).append(sample_count)
                if "stsz_samples" not in info:
                    info["stsz_samples"] = sample_count
            elif btype in CONTAINER_BOXES:
                walk(f, box_end, depth + 1)
            f.seek(box_end)

    with open(mp4_path, "rb") as f:
        walk(f, size, 0)

    expected_dur = expected_frames / float(fps)
    info["top_boxes"] = top_boxes
    info["has_audio"] = ("soun" in info.get("handlers", [])) or (len(info.get("stsz_all", [])) >= 2)
    assert "ftyp" in top_boxes and "moov" in top_boxes, f"Missing MP4 atoms: {top_boxes}"
    assert info.get("stsz_samples") == expected_frames, (
        f"Expected {expected_frames} frames, got {info.get('stsz_samples')}"
    )
    assert abs(info.get("mvhd_duration_s", 0.0) - expected_dur) < 0.10, (
        f"Duration mismatch: expected ~{expected_dur:.3f}s, got {info.get('mvhd_duration_s')}"
    )
    assert (float(expected_width), float(expected_height)) in info.get("tkhd_wh", []), (
        f"Resolution mismatch: expected {(float(expected_width), float(expected_height))}, got {info.get('tkhd_wh')}"
    )
    if expect_audio:
        assert info["has_audio"], f"Expected audio track in MP4, handlers={info.get('handlers')}, stsz_all={info.get('stsz_all')}"
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate T6SS MP4 container metadata and frame count.")
    parser.add_argument("mp4_path", nargs="?", default=DEFAULT_MP4_PATH, help="Path to MP4 file")
    parser.add_argument("--frames", type=int, default=7700, help="Expected frame count (default: 7700)")
    parser.add_argument("--fps", type=int, default=30, help="Expected frame rate (default: 30)")
    parser.add_argument("--width", type=int, default=1920, help="Expected video width in px (default: 1920)")
    parser.add_argument("--height", type=int, default=1080, help="Expected video height in px (default: 1080)")
    parser.add_argument("--expect-audio", action="store_true", help="Assert that an audio track is present")
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)
    res = verify_mp4(
        args.mp4_path,
        expected_frames=args.frames,
        fps=args.fps,
        expected_width=args.width,
        expected_height=args.height,
        expect_audio=args.expect_audio,
    )
    print("MP4_VERIFY:", res)
    print("MP4_VERIFY_PASSED")
