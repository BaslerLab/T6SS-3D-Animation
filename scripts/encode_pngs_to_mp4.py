# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Assemble a rendered PNG sequence (frame_00001.png ..) into an H.264 MP4 via Blender 5.3 VSE.

Usage:
    blender -b --python scripts/encode_pngs_to_mp4.py -- <frames_dir> <out_mp4> [start_frame] [end_frame] [fps] [audio_wav]
"""

import os
import sys
import bpy


def main():
    argv = sys.argv
    args = argv[argv.index("--") + 1 :] if "--" in argv else []
    if len(args) < 2:
        raise SystemExit(
            "Usage: blender -b --python encode_pngs_to_mp4.py -- <frames_dir> <out_mp4> [start_frame] [end_frame] [fps] [audio_wav]"
        )

    frames_dir = os.path.abspath(args[0])
    out_mp4 = os.path.abspath(args[1])
    start_f = int(args[2]) if len(args) > 2 else 1
    end_f = int(args[3]) if len(args) > 3 else 7700
    fps = int(args[4]) if len(args) > 4 else 30
    audio_wav = os.path.abspath(args[5]) if len(args) > 5 and args[5].strip() else ""

    missing = []
    files = []
    for f in range(start_f, end_f + 1):
        fname = f"frame_{f:05d}.png"
        fpath = os.path.join(frames_dir, fname)
        if not os.path.isfile(fpath) or os.path.getsize(fpath) < 1024:
            missing.append(fname)
        else:
            files.append(fname)

    if missing:
        raise FileNotFoundError(
            f"Missing or empty PNG frames in {frames_dir} ({len(missing)} total, first 10): {missing[:10]}"
        )

    first_path = os.path.join(frames_dir, files[0])

    bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
    probe = bpy.data.images.load(first_path)
    img_w, img_h = int(probe.size[0]), int(probe.size[1])
    bpy.data.images.remove(probe)

    scene = bpy.context.scene
    scene.render.resolution_x = img_w
    scene.render.resolution_y = img_h
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.frame_start = 1
    scene.frame_end = len(files)

    # Critical: PNGs are already AgX tone-mapped! Prevent double-AgX by forcing Standard sRGB passthrough.
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    scene.render.use_compositing = False
    scene.render.use_sequencer = True

    se = scene.sequence_editor_create()
    strips = se.strips if hasattr(se, "strips") else se.sequences
    strip = strips.new_image("RenderedFrames", first_path, channel=1, frame_start=1)
    strip.directory = frames_dir + os.sep
    for fname in files[1:]:
        strip.elements.append(fname)
    strip.blend_type = "REPLACE"

    if audio_wav and not os.path.isfile(audio_wav):
        raise FileNotFoundError(f"Audio WAV file not found: {audio_wav}")
    has_audio = bool(audio_wav)
    if has_audio:
        snd = strips.new_sound("Soundtrack", audio_wav, channel=2, frame_start=1)
        snd.volume = 1.0

    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    scene.render.image_settings.media_type = "VIDEO"
    ff = scene.render.ffmpeg
    ff.format = "MPEG4"
    ff.codec = "H264"
    ff.constant_rate_factor = "HIGH"
    ff.ffmpeg_preset = "GOOD"
    if has_audio:
        ff.audio_codec = "AAC"
        if hasattr(ff, "audio_bitrate"):
            ff.audio_bitrate = 192
        if hasattr(ff, "audio_channels"):
            ff.audio_channels = "STEREO"
        if hasattr(ff, "audio_mixrate"):
            ff.audio_mixrate = 48000
    else:
        ff.audio_codec = "NONE"
    scene.render.filepath = out_mp4

    bpy.ops.render.render(animation=True)
    size_mb = os.path.getsize(out_mp4) / (1024.0 * 1024.0)
    aud_tag = " + AAC stereo" if has_audio else ""
    print(f"ENCODE_PNGS_OK: {out_mp4} ({img_w}x{img_h}, {len(files)} frames @ {fps} fps = {len(files)/fps:.1f}s{aud_tag}, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
