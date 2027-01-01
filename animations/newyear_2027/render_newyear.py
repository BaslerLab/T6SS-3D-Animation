# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Stage T6SS_NewYear_2027.blend onto local NVMe, render in parallel across Vulkan GPUs, and encode MP4."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

RES_MAP = {
    "1080p": (1920, 1080),
    "4k": (3840, 2160),
}


def _default_blender_exe() -> str:
    if os.name != "nt":
        return "blender"
    for ver in ("5.3", "5.2"):
        cand = rf"C:\Program Files\Blender Foundation\Blender {ver}\blender.exe"
        if os.path.exists(cand):
            return cand
    return r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"


def _parse_frames_spec(spec: str) -> list[int]:
    out: set[int] = set()
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            lo, hi = int(a.strip()), int(b.strip())
            if hi < lo:
                raise ValueError(f"Invalid range '{tok}'")
            out.update(range(lo, hi + 1))
        else:
            out.add(int(tok))
    if not out:
        raise ValueError(f"Empty --frames spec: {spec!r}")
    return sorted(out)


def _detect_gpu_ids(gpus_arg: str) -> list[int]:
    if gpus_arg.strip().lower() != "auto":
        return [int(x.strip()) for x in gpus_arg.split(",") if x.strip()]
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True, timeout=8, check=False)
        if r.returncode == 0 and r.stdout.strip():
            ids = [int(ln.strip()) for ln in r.stdout.splitlines() if ln.strip().isdigit()]
            if ids:
                return ids
    except Exception:
        pass
    return [0]


def _prepare_eevee_vulkan_gpu_configs(blender_exe: str, local_dir: Path, gpu_ids: list[int]) -> tuple[dict[int, Path], list[str]]:
    if len(gpu_ids) < 2:
        return {}, []
    cfg_root = local_dir / "vk_gpu_cfg"
    manifest_path = cfg_root / "manifest.json"
    if manifest_path.is_file():
        try:
            man = json.loads(manifest_path.read_text(encoding="utf-8"))
            vk_devs = [str(x) for x in man.get("vk_devs", []) if str(x) and str(x) != "AUTO"]
            cfgs = {gid: cfg_root / f"gpu_{gid}" for gid in gpu_ids}
            if man.get("blender_exe") == blender_exe and len(vk_devs) >= 2 and all((p / "userpref.blend").is_file() for p in cfgs.values()):
                return cfgs, vk_devs
        except Exception:
            pass

    cfg_root.mkdir(parents=True, exist_ok=True)
    tmp_cfg = cfg_root / "_tmp"
    shutil.rmtree(tmp_cfg, ignore_errors=True)
    tmp_cfg.mkdir(parents=True, exist_ok=True)
    gen_script = cfg_root / "_gen_vk_prefs.py"
    gen_script.write_text(
        f"""import json, re, shutil
from pathlib import Path
import bpy
sp = bpy.context.preferences.system
sp.gpu_backend = "VULKAN"
vk_devs = []
try:
    sp.gpu_preferred_device = "__PROBE__"
except Exception as exc:
    msg = str(exc)
    tail = msg.split("not found in", 1)[1] if "not found in" in msg else msg
    vk_devs = [t for t in re.findall(r"'([^']+)'", tail) if t not in ("AUTO", "__PROBE__", "PROBE")]
if len(vk_devs) >= 2:
    cfg_root = Path({str(cfg_root)!r})
    gpu_ids = {list(gpu_ids)!r}
    saved = Path(bpy.utils.user_resource("CONFIG")) / "userpref.blend"
    for gid in gpu_ids:
        sp.gpu_preferred_device = vk_devs[gid % len(vk_devs)]
        bpy.ops.wm.save_userpref()
        dst = cfg_root / f"gpu_{{gid}}"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(saved, dst / "userpref.blend")
    (cfg_root / "manifest.json").write_text(
        json.dumps({{"blender_exe": {blender_exe!r}, "vk_devs": vk_devs, "gpu_ids": gpu_ids}}, indent=2),
        encoding="utf-8",
    )
bpy.ops.wm.quit_blender()
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["BLENDER_USER_CONFIG"] = str(tmp_cfg)
    has_gui = (os.name == "nt") or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    cmd = [blender_exe] + ([] if has_gui else ["-b"]) + ["--factory-startup", "--gpu-backend", "vulkan", "--python-exit-code", "1", "--python", str(gen_script)]
    try:
        subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=45, check=False)
    except Exception:
        return {}, []
    finally:
        shutil.rmtree(tmp_cfg, ignore_errors=True)
        gen_script.unlink(missing_ok=True)

    if not manifest_path.is_file():
        return {}, []
    try:
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        vk_devs = [str(x) for x in man.get("vk_devs", []) if str(x) and str(x) != "AUTO"]
        cfgs = {gid: cfg_root / f"gpu_{gid}" for gid in gpu_ids}
        if len(vk_devs) >= 2 and all((p / "userpref.blend").is_file() for p in cfgs.values()):
            return cfgs, vk_devs
    except Exception:
        pass
    return {}, []


def _sync_project(src_dir: Path, dst_dir: Path, skip_blend: bool) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    d_scripts = dst_dir / "scripts"
    d_data = dst_dir / "data"
    d_scripts.mkdir(parents=True, exist_ok=True)
    d_data.mkdir(parents=True, exist_ok=True)

    # Support both unified monorepo layout (animations/newyear_2027/*.py) and standalone scripts/ layout
    repo_root = src_dir.parents[1] if (src_dir.parent.name == "animations") else src_dir
    for py_src in (src_dir / "scripts").glob("*.py") if (src_dir / "scripts").is_dir() else src_dir.glob("*.py"):
        shutil.copy2(py_src, d_scripts / py_src.name)
    for shared_name in ("encode_pngs_to_mp4.py", "verify_mp4.py"):
        sp = repo_root / "scripts" / shared_name
        if sp.is_file():
            shutil.copy2(sp, d_scripts / shared_name)

    for sub_name in ("fonts", "pdb_metrics.json"):
        s_item = src_dir / "data" / sub_name
        if not s_item.exists():
            s_item = repo_root / "data" / sub_name
        d_item = d_data / sub_name
        if s_item.is_dir():
            if d_item.exists():
                shutil.rmtree(d_item)
            shutil.copytree(s_item, d_item)
        elif s_item.is_file():
            shutil.copy2(s_item, d_item)
    # Also copy any local soundtrack WAVs under src_dir/data (and data/soundtrack_candidates/)
    if (src_dir / "data").is_dir():
        for wav in (src_dir / "data").glob("*.wav"):
            shutil.copy2(wav, d_data / wav.name)
        cand_dir = src_dir / "data" / "soundtrack_candidates"
        if cand_dir.is_dir():
            dst_cand = d_data / "soundtrack_candidates"
            dst_cand.mkdir(parents=True, exist_ok=True)
            for wav in cand_dir.glob("*.wav"):
                shutil.copy2(wav, dst_cand / wav.name)

    src_b = src_dir / "T6SS_NewYear_2027.blend"
    dst_b = dst_dir / "T6SS_NewYear_2027.blend"
    if not skip_blend or not dst_b.is_file():
        if not dst_b.is_file() or src_b.stat().st_size != dst_b.stat().st_size or int(src_b.stat().st_mtime) != int(dst_b.stat().st_mtime):
            shutil.copy2(src_b, dst_b)


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else argv
    if "--" in raw:
        raw = raw[raw.index("--") + 1 :]

    ap = argparse.ArgumentParser(description="Render T6SS_NewYear_2027 across parallel GPUs (EEVEE or Cycles OptiX) and encode MP4.")
    ap.add_argument("--engine", choices=("eevee", "cycles"), default="eevee", help="Render engine (default: eevee)")
    ap.add_argument("--preset", choices=("fast", "cinema"), default="cinema", help="Cycles quality preset: fast (64s) or cinema (128s)")
    ap.add_argument("--sheath-flash", choices=("off", "v1", "v2", "v3"), default="v2", help="Cycles contraction sheath flash variant (default: v2)")
    ap.add_argument("--res", choices=("1080p", "4k"), default="1080p", help="Output resolution (default: 1080p)")
    ap.add_argument("--samples", type=int, default=None, help="Override render samples (EEVEE TAA or Cycles)")
    ap.add_argument("--start", type=int, default=1, help="First frame (default: 1)")
    ap.add_argument("--end", type=int, default=750, help="Last frame (default: 750)")
    ap.add_argument("--frames", default="", help="Optional comma-separated frames/ranges (e.g. 75,235,365,485,660)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel Blender EEVEE workers (default: 4)")
    ap.add_argument("--gpus", default="auto", help="Comma-separated GPU IDs or 'auto' (default: auto)")
    ap.add_argument("--subdir", default="default", help="Subdirectory isolating PNGs, logs, & MP4")
    ap.add_argument("--video-name", default="T6SS_NewYear_2027.mp4", help="Output MP4 filename")
    ap.add_argument("--fps", type=int, default=30, help="MP4 FPS (default: 30)")
    ap.add_argument("--wsl-dir", default=str(Path(__file__).resolve().parent), help="Source New Year 2027 directory")
    ap.add_argument("--local-dir", default=r"C:\Temp\T6SS_NewYear_2027" if os.name == "nt" else "/tmp/T6SS_NewYear_2027")
    ap.add_argument("--blender-exe", default=_default_blender_exe())
    ap.add_argument("--no-audio", action="store_true", help="Encode silent MP4 without muxing the soundtrack WAV")
    ap.add_argument("--audio-wav", default="", help="Optional WAV soundtrack override (defaults to data/T6SS_NewYear_2027_soundtrack.wav)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing PNG frames")
    ap.add_argument("--skip-sync", action="store_true", help="Reuse cached .blend on local NVMe")
    ap.add_argument("--skip-encode", action="store_true", help="Skip MP4 encoding")
    ap.add_argument("--encode-only", action="store_true", help="Only encode existing PNGs to MP4")
    args = ap.parse_args(raw)

    res_w, res_h = RES_MAP[args.res]
    src_dir = Path(args.wsl_dir)
    local_dir = Path(args.local_dir)
    run_dir = local_dir / "runs" / args.subdir
    frames_dir = run_dir / "frames"
    logs_dir = run_dir / "logs"
    wsl_out_dir = src_dir / "renders" / args.subdir
    for d in (frames_dir, logs_dir, wsl_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    print(f"[1/4] Syncing T6SS_NewYear_2027 -> {local_dir}...", flush=True)
    _sync_project(src_dir, local_dir, skip_blend=args.skip_sync)
    local_blend = local_dir / "T6SS_NewYear_2027.blend"
    local_scripts = local_dir / "scripts"

    if not args.encode_only:
        req_frames = _parse_frames_spec(args.frames) if args.frames.strip() else list(range(args.start, args.end + 1))
        todo = [f for f in req_frames if args.overwrite or not (frames_dir / f"frame_{f:05d}.png").is_file() or (frames_dir / f"frame_{f:05d}.png").stat().st_size < 1024]
        if todo:
            gpu_ids = _detect_gpu_ids(args.gpus)
            if args.engine == "cycles":
                vk_cfgs, vk_devs = {}, []
                print(f"[2/4] Launching Cycles OptiX workers across GPUs={gpu_ids} (preset={args.preset}, sheath_flash={args.sheath_flash})", flush=True)
            else:
                vk_cfgs, vk_devs = _prepare_eevee_vulkan_gpu_configs(args.blender_exe, local_dir, gpu_ids)
                if len(vk_cfgs) >= 2:
                    print(f"[2/4] EEVEE Vulkan multi-GPU pinning active: {vk_devs}", flush=True)
                else:
                    print(f"[2/4] Launching EEVEE workers on GPUs={gpu_ids}", flush=True)

            n_w = min(args.workers, len(todo))
            py_cfg = f"import bpy; s=bpy.context.scene; s.render.resolution_x={res_w}; s.render.resolution_y={res_h}; s.render.use_overwrite={bool(args.overwrite)!r}"
            if args.samples is not None:
                py_cfg += f"; s.eevee.taa_render_samples={int(args.samples)}"

            procs = []
            f_handles = []
            try:
                for wi in range(n_w):
                    w_frames = todo[wi::n_w]
                    wid = wi + 1
                    gid = gpu_ids[wi % len(gpu_ids)]
                    env = os.environ.copy()
                    cmd = [args.blender_exe, "-b"]
                    if args.engine == "cycles":
                        env["CUDA_VISIBLE_DEVICES"] = str(gid)
                        env["NY_CYCLES_PRESET"] = str(args.preset)
                        env["NY_SHEATH_FLASH"] = str(args.sheath_flash)
                        env["NY_RES_W"] = str(res_w)
                        env["NY_RES_H"] = str(res_h)
                        env["NY_OVERWRITE"] = "1" if args.overwrite else "0"
                        if args.samples is not None:
                            env["NY_CYCLES_SAMPLES"] = str(int(args.samples))
                        else:
                            env.pop("NY_CYCLES_SAMPLES", None)
                        cmd.extend([
                            "--factory-startup",
                            str(local_blend),
                            "-o",
                            str(frames_dir / "frame_#####.png"),
                            "-F",
                            "PNG",
                            "--python-exit-code",
                            "1",
                            "--python",
                            str(local_scripts / "cycles_newyear_lookdev.py"),
                            "-f",
                            ",".join(str(x) for x in w_frames),
                        ])
                        eng_tag = " OPTIX"
                    else:
                        if gid in vk_cfgs:
                            cmd.extend(["--gpu-backend", "vulkan"])
                            env["BLENDER_USER_CONFIG"] = str(vk_cfgs[gid])
                        else:
                            cmd.append("--factory-startup")
                        cmd.extend([
                            str(local_blend),
                            "-o",
                            str(frames_dir / "frame_#####.png"),
                            "-F",
                            "PNG",
                            "--python-exit-code",
                            "1",
                            "--python-expr",
                            py_cfg,
                            "-f",
                            ",".join(str(x) for x in w_frames),
                        ])
                        eng_tag = " [VK]" if gid in vk_cfgs else ""

                    fo = open(logs_dir / f"worker_{wid}.out.log", "w", encoding="utf-8", errors="replace")
                    fe = open(logs_dir / f"worker_{wid}.err.log", "w", encoding="utf-8", errors="replace")
                    f_handles.extend((fo, fe))
                    p = subprocess.Popen(cmd, stdout=fo, stderr=fe, env=env)
                    procs.append((p, wid, gid, len(w_frames), logs_dir / f"worker_{wid}.out.log"))
                    print(f"      Worker {wid} [GPU {gid}{eng_tag}]: {len(w_frames)} frames (PID {p.pid})", flush=True)

                last_log = time.monotonic() - 9.0
                while True:
                    alive = sum(1 for p, *_ in procs if p.poll() is None)
                    now = time.monotonic()
                    if now - last_log >= 10.0 or alive == 0:
                        ready = sum(1 for f in todo if (frames_dir / f"frame_{f:05d}.png").is_file())
                        print(f"      [+{int(now-t0)}s] Active workers: {alive}/{n_w} | Ready: {ready}/{len(todo)}", flush=True)
                        last_log = now
                    if alive == 0:
                        break
                    time.sleep(2.0)
            finally:
                for fh in f_handles:
                    fh.close()

            for p, wid, _, _, log_p in procs:
                if p.returncode != 0:
                    raise RuntimeError(f"Worker {wid} failed ({p.returncode}). Check {log_p}")
        else:
            print("[2/4] All requested PNG frames already exist cleanly.", flush=True)

        if args.frames.strip():
            sel_dst = wsl_out_dir / "frames"
            sel_dst.mkdir(parents=True, exist_ok=True)
            for f in req_frames:
                src_p = frames_dir / f"frame_{f:05d}.png"
                if src_p.is_file():
                    shutil.copy2(src_p, sel_dst / src_p.name)
            print(f"[3/4] Copied {len(req_frames)} preview PNGs -> {sel_dst}", flush=True)

    if args.skip_encode or args.frames.strip():
        print(f"DONE in {time.monotonic()-t0:.1f}s -> {frames_dir}", flush=True)
        return 0

    out_mp4 = run_dir / args.video_name
    if args.audio_wav.strip():
        audio_cand = Path(args.audio_wav)
    else:
        audio_primary = local_dir / "data" / "T6SS_NewYear_2027_soundtrack.wav"
        audio_fallback = local_dir / "data" / "soundtrack_candidates" / "soundtrack_v1_ratchet_pyro.wav"
        audio_cand = audio_primary if audio_primary.is_file() else audio_fallback
    use_audio = (not args.no_audio) and (args.start == 1) and audio_cand.is_file()
    enc_cmd = [
        args.blender_exe,
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(local_scripts / "encode_pngs_to_mp4.py"),
        "--",
        str(frames_dir),
        str(out_mp4),
        str(args.start),
        str(args.end),
        str(args.fps),
    ]
    if use_audio:
        enc_cmd.append(str(audio_cand))
    print(f"[3/4] Encoding MP4 ({args.start}..{args.end} @ {args.fps} fps{' + audio' if use_audio else ''}) -> {out_mp4}...", flush=True)
    enc = subprocess.run(enc_cmd, check=False)
    if enc.returncode != 0:
        raise RuntimeError(f"encode_pngs_to_mp4.py failed ({enc.returncode})")

    wsl_mp4 = wsl_out_dir / args.video_name
    shutil.copy2(out_mp4, wsl_mp4)
    n_exp = args.end - args.start + 1
    ver_cmd = [sys.executable, str(local_scripts / "verify_mp4.py"), str(wsl_mp4), "--frames", str(n_exp), "--fps", str(args.fps), "--width", str(res_w), "--height", str(res_h)]
    if use_audio:
        ver_cmd.append("--expect-audio")
    ver = subprocess.run(ver_cmd, check=False)
    if ver.returncode != 0:
        raise RuntimeError(f"verify_mp4.py failed ({ver.returncode})")
    print(f"[4/4] ALL_DONE in {time.monotonic()-t0:.1f}s -> {wsl_mp4}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
