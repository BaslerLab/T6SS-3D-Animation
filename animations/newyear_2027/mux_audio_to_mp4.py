# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Mux an existing MP4 video and stereo WAV soundtrack into an H.264 + AAC MP4 via Blender 5.3 VSE.

Usage:
    python mux_audio_to_mp4.py -- <in_mp4> <audio_wav> <out_mp4> [fps]
"""

from __future__ import annotations

import os
import sys

import bpy


def main() -> int:
    argv = sys.argv
    args = argv[argv.index("--") + 1 :] if "--" in argv else argv[1:]
    if len(args) < 3:
        raise SystemExit("Usage: mux_audio_to_mp4.py -- <in_mp4> <audio_wav> <out_mp4> [fps]")

    in_mp4 = os.path.abspath(args[0])
    audio_wav = os.path.abspath(args[1])
    out_mp4 = os.path.abspath(args[2])
    fps = int(args[3]) if len(args) > 3 else 30

    if not os.path.isfile(in_mp4):
        raise FileNotFoundError(f"Input MP4 not found: {in_mp4}")
    if not os.path.isfile(audio_wav):
        raise FileNotFoundError(f"Audio WAV not found: {audio_wav}")

    bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
    scene = bpy.context.scene
    scene.render.fps = fps
    scene.render.use_compositing = False
    scene.render.use_sequencer = True

    # Strict Standard sRGB passthrough (prevents double AgX tone-mapping on encoded MP4 frames)
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    se = scene.sequence_editor_create()
    strips = se.strips if hasattr(se, "strips") else se.sequences

    m_strip = strips.new_movie("VideoIn", in_mp4, channel=1, frame_start=1)
    m_strip.blend_type = "REPLACE"
    n_frames = int(getattr(m_strip, "duration", 0) or getattr(m_strip, "frame_final_duration", 750))
    img_w = int(m_strip.elements[0].orig_width) if getattr(m_strip, "elements", None) else 3840
    img_h = int(m_strip.elements[0].orig_height) if getattr(m_strip, "elements", None) else 2160

    s_strip = strips.new_sound("Soundtrack", audio_wav, channel=2, frame_start=1)
    s_strip.volume = 1.0

    scene.render.resolution_x = img_w
    scene.render.resolution_y = img_h
    scene.render.resolution_percentage = 100
    scene.frame_start = 1
    scene.frame_end = n_frames

    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    scene.render.image_settings.media_type = "VIDEO"
    ff = scene.render.ffmpeg
    ff.format = "MPEG4"
    ff.codec = "H264"
    ff.constant_rate_factor = "HIGH"
    ff.ffmpeg_preset = "GOOD"
    ff.audio_codec = "AAC"
    if hasattr(ff, "audio_bitrate"):
        ff.audio_bitrate = 192
    if hasattr(ff, "audio_channels"):
        ff.audio_channels = "STEREO"
    if hasattr(ff, "audio_mixrate"):
        ff.audio_mixrate = 48000
    scene.render.filepath = out_mp4

    bpy.ops.render.render(animation=True)
    size_mb = os.path.getsize(out_mp4) / (1024.0 * 1024.0)
    print(f"MUX_AUDIO_OK: {out_mp4} ({img_w}x{img_h}, {n_frames} frames @ {fps} fps + AAC 48kHz stereo, {size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
