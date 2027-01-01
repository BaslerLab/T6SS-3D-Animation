# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
r"""Stage T6SS_Animation onto local Windows NVMe SSD and execute the v4.2 3-stage parallel pipeline.

Pipeline (7,700 frames @ 30 fps = 256.667 s):
  Stage 1:   Sync T6SS_Animation.blend, Python workers, and v4.2 calibration/PiP data assets -> local NVMe.
  Stage 2a:  Parallel Blender GPU workers for structural frames 1..3770 (EEVEE by default, or
             --engine cycles for Cycles Option 3 on 1..3420 + 30f cosine seam + calibrated EEVEE
             on 3421..3770; frames 3726..3770 isolated in eevee_transition/ for idempotence).
  Stage 2b:  Overlay rotating 3D molecular legend PiP panels onto EEVEE frames 820..2860 (idempotent marker).
  Stage 2c:  Parallel pure-NumPy v4.2 workers (render_fluor_v4_worker.py) across 3726..7700:
             - 3726..4250 continuous 30 fps Large-Cell Python PSF -> 3x2 shrink -> 6-panel WF PSF + pixelation ramp,
             - 4251..7700 1 Hz buckets across WF 20/100 ms, TIRF 100/500 ms, Confocal Raw/Deconv, OMX Flex SIM, and 2D TIRF-SIM 9x25/9x100 ms.
  Stage 3:   Encode contiguous PNGs -> H.264 MP4 via encode_pngs_to_mp4.py.
  Stage 4:   Copy MP4 back to WSL2 repository root and validate binary container via verify_mp4.py.
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

MODALITY_BUCKET_WINDOWS = (
    (4251, 4622),  # WF Kinetix 12-bit 20 ms
    (4623, 4994),  # WF Kinetix 12-bit 100 ms
    (4995, 5216),  # TIRF 100 ms (dp = 100 nm)
    (5217, 5444),  # TIRF 500 ms (dp = 100 nm)
    (5445, 5744),  # Confocal Raw 16-bit 100 ms
    (5745, 6044),  # Confocal 5-slice 3D RL Deconv
    (6045, 6344),  # OMX Flex Raw 3D-SIM (80 nm)
    (6345, 6794),  # OMX Flex 2D-SIM (40 nm)
    (6795, 7022),  # OMX Flex 3D-SIM Mid Slice (40 nm)
    (7023, 7250),  # OMX Flex 3D-SIM 9-Slice Z-MIP (40 nm)
    (7251, 7472),  # 2D TIRF-SIM 9x25 ms (32.5 nm)
    (7473, 7700),  # 2D TIRF-SIM 9x100 ms (32.5 nm)
)

QUALITY_PRESETS = {
    "EEVEE": {
        "engine": "eevee",
        "samples": 24,
        "adaptive_threshold": 0.025,
        "max_bounces": 4,
        "diffuse_bounces": 2,
        "glossy_bounces": 2,
        "transmission_bounces": 2,
        "transparent_bounces": 24,
        "ao_samples": 8,
        "pip_samples": 24,
        "look": "standard",
        "dof": False,
    },
    "EEVEE_HQ": {
        "engine": "eevee",
        "samples": 24,
        "adaptive_threshold": 0.025,
        "max_bounces": 4,
        "diffuse_bounces": 2,
        "glossy_bounces": 2,
        "transmission_bounces": 2,
        "transparent_bounces": 24,
        "ao_samples": 8,
        "pip_samples": 24,
        "look": "high",
        "dof": False,
    },
    "EEVEE_Cinema": {
        "engine": "eevee",
        "samples": 32,
        "adaptive_threshold": 0.025,
        "max_bounces": 4,
        "diffuse_bounces": 2,
        "glossy_bounces": 2,
        "transmission_bounces": 2,
        "transparent_bounces": 24,
        "ao_samples": 4,
        "pip_samples": 24,
        "look": "cinema",
        "dof": True,
        "eevee_fast": True,
    },
    "EEVEE_CinemaUltra": {
        "engine": "eevee",
        "samples": 64,
        "adaptive_threshold": 0.025,
        "max_bounces": 4,
        "diffuse_bounces": 2,
        "glossy_bounces": 2,
        "transmission_bounces": 2,
        "transparent_bounces": 24,
        "ao_samples": 12,
        "pip_samples": 24,
        "look": "cinema",
        "dof": True,
        "eevee_fast": False,
    },
    "RTLow": {
        "engine": "cycles",
        "samples": 48,
        "adaptive_threshold": 0.025,
        "max_bounces": 4,
        "diffuse_bounces": 2,
        "glossy_bounces": 2,
        "transmission_bounces": 3,
        "transparent_bounces": 24,
        "ao_samples": 8,
        "pip_samples": 32,
        "look": "standard",
        "dof": False,
    },
    "RTMed": {
        "engine": "cycles",
        "samples": 192,
        "adaptive_threshold": 0.008,
        "max_bounces": 8,
        "diffuse_bounces": 4,
        "glossy_bounces": 4,
        "transmission_bounces": 6,
        "transparent_bounces": 32,
        "ao_samples": 12,
        "pip_samples": 64,
        "look": "med",
        "dof": False,
    },
    "RTHigh": {
        "engine": "cycles",
        "samples": 256,
        "adaptive_threshold": 0.005,
        "max_bounces": 8,
        "diffuse_bounces": 4,
        "glossy_bounces": 4,
        "transmission_bounces": 6,
        "transparent_bounces": 32,
        "ao_samples": 16,
        "pip_samples": 96,
        "look": "high",
        "dof": True,
    },
}
_PRESET_LOOKUP = {k.lower(): k for k in QUALITY_PRESETS}
_PRESET_LOOKUP["eevee_cinemafast"] = "EEVEE_Cinema"


def _parse_frames_spec(spec: str) -> list[int]:
    """Parse comma-separated frame numbers and inclusive a-b ranges into sorted unique ints."""
    frames: list[int] = []
    seen: set[int] = set()
    for raw_tok in spec.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        if "-" in tok:
            parts = tok.split("-", 1)
            a, b = int(parts[0].strip()), int(parts[1].strip())
            if a < 1 or b < a:
                raise ValueError(f"Invalid frame range '{tok}' in --frames (expected a-b with 1 <= a <= b)")
            for f in range(a, b + 1):
                if f not in seen:
                    seen.add(f)
                    frames.append(f)
        else:
            f = int(tok)
            if f < 1:
                raise ValueError(f"Invalid frame '{tok}' in --frames (must be >= 1)")
            if f not in seen:
                seen.add(f)
                frames.append(f)
    if not frames:
        raise ValueError("--frames was provided but contained no valid frame numbers")
    frames.sort()
    return frames


def _sanitize_subdir(subdir: str) -> Path | None:
    raw = subdir.strip().strip("/\\")
    if not raw:
        return None
    if ":" in raw:
        raise ValueError(f"Invalid --subdir '{subdir}': drive letters/colons are not allowed")
    parts = [p.strip() for p in raw.replace("\\", "/").split("/") if p.strip()]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Invalid --subdir '{subdir}': '.' and '..' path components are not allowed")
    return Path(*parts)


def _sanitize_video_name(video_name: str) -> str:
    clean = video_name.strip()
    if not clean:
        raise ValueError("--video-name cannot be empty")
    if any(sep in clean for sep in ("/", "\\", ":", "..")):
        raise ValueError(f"Invalid --video-name '{video_name}': pass a filename only (use --subdir for folders)")
    if not clean.lower().endswith(".mp4"):
        clean += ".mp4"
    return clean


_RES_ALIASES = {
    "1080p": ("1080p", 1),
    "1080": ("1080p", 1),
    "fhd": ("1080p", 1),
    "4k": ("4k", 2),
    "2160p": ("4k", 2),
    "2160": ("4k", 2),
    "uhd": ("4k", 2),
}


_PIP_NAMES = (
    "pip_01_ribosome",
    "pip_02_tssbc_ext",
    "pip_03_tagx",
    "pip_04_tssjlm",
    "pip_05_baseplate",
    "pip_06_tssa_hcp",
    "pip_07_tssbc_con",
    "pip_08_clpv",
)


def _detect_gpu_ids(gpus_spec: str = "auto") -> list[int]:
    """Parse explicit '--gpus 0,1' or auto-detect CUDA/OptiX GPUs via nvidia-smi (fallback [0])."""
    raw = str(gpus_spec or "auto").strip().lower()
    if raw and raw != "auto":
        ids: list[int] = []
        seen: set[int] = set()
        for tok in raw.split(","):
            tok = tok.strip()
            if not tok:
                continue
            idx = int(tok)
            if idx < 0:
                raise ValueError(f"GPU index in --gpus must be >= 0, got {idx}")
            if idx not in seen:
                seen.add(idx)
                ids.append(idx)
        if not ids:
            raise ValueError(f"--gpus '{gpus_spec}' contained no valid GPU indices")
        return ids

    try:
        res = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            found: list[int] = []
            for line in res.stdout.splitlines():
                line_s = line.strip()
                if line_s.startswith("GPU ") and ":" in line_s:
                    idx_tok = line_s[4 : line_s.index(":")].strip()
                    if idx_tok.isdigit():
                        found.append(int(idx_tok))
            if found:
                return found
    except Exception:
        pass

    if "bpy" in sys.modules:
        try:
            import bpy

            prefs = bpy.context.preferences.addons["cycles"].preferences
            for backend in ("OPTIX", "CUDA"):
                try:
                    prefs.compute_device_type = backend
                    prefs.get_devices()
                    devs = [d for d in prefs.devices if getattr(d, "type", "") == backend]
                    if devs:
                        return list(range(len(devs)))
                except Exception:
                    continue
        except Exception:
            pass

    return [0]


def _default_blender_exe() -> str:
    """Prefer active Blender binary path when invoked via blender -b, else newest Windows Blender 5.x install."""
    if os.path.basename(sys.executable).lower() == "blender.exe" and os.path.exists(sys.executable):
        return sys.executable
    try:
        cand_parent = Path(sys.executable).resolve().parents[3] / "blender.exe"
        if cand_parent.is_file():
            return str(cand_parent)
    except Exception:
        pass
    if "bpy" in sys.modules:
        try:
            import bpy

            bin_p = getattr(getattr(bpy, "app", None), "binary_path", "")
            if bin_p and os.path.basename(bin_p).lower() == "blender.exe" and os.path.exists(bin_p):
                return str(bin_p)
        except Exception:
            pass
    for ver in ("5.3", "5.2"):
        cand = rf"C:\Program Files\Blender Foundation\Blender {ver}\blender.exe"
        if os.path.exists(cand):
            return cand
    return r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"


def _parse_vulkan_device_ids_from_error(msg: str) -> list[str]:
    """Extract Vulkan physical device identifiers from Blender's dynamic RNA enum TypeError."""
    tail = msg.split("not found in", 1)[1] if "not found in" in msg else msg
    return [tok for tok in re.findall(r"'([^']+)'", tail) if tok not in ("AUTO", "__PROBE__", "PROBE")]


def _prepare_eevee_vulkan_gpu_configs(
    blender_exe: str,
    local_dir: Path,
    gpu_ids: list[int],
) -> tuple[dict[int, Path], list[str]]:
    """Probe Blender Vulkan preferred-device enum once and cache per-GPU userpref.blend configs."""
    if not gpu_ids:
        return {}, []

    cfg_root = local_dir / "vk_gpu_cfg"
    manifest_path = cfg_root / "manifest.json"
    if manifest_path.is_file():
        try:
            man = json.loads(manifest_path.read_text(encoding="utf-8"))
            vk_devs_cached = [str(x) for x in man.get("vk_devs", []) if str(x) and str(x) != "AUTO"]
            cached_cfgs = {gid: cfg_root / f"gpu_{gid}" for gid in gpu_ids}
            if (
                man.get("blender_exe") == blender_exe
                and len(vk_devs_cached) >= 2
                and all((p / "userpref.blend").is_file() for p in cached_cfgs.values())
            ):
                return cached_cfgs, vk_devs_cached
        except Exception:
            pass

    cfg_root.mkdir(parents=True, exist_ok=True)
    tmp_cfg = cfg_root / "_tmp"
    shutil.rmtree(tmp_cfg, ignore_errors=True)
    tmp_cfg.mkdir(parents=True, exist_ok=True)
    gen_script = cfg_root / "_gen_vk_prefs.py"

    gen_src = f"""import json, re, shutil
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
    user_cfg_dir = Path(bpy.utils.user_resource("CONFIG"))
    saved_pref = user_cfg_dir / "userpref.blend"
    for gid in gpu_ids:
        sp.gpu_preferred_device = vk_devs[gid % len(vk_devs)]
        bpy.ops.wm.save_userpref()
        dst_dir = cfg_root / f"gpu_{{gid}}"
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(saved_pref, dst_dir / "userpref.blend")
    (cfg_root / "manifest.json").write_text(
        json.dumps({{"blender_exe": {blender_exe!r}, "vk_devs": vk_devs, "gpu_ids": gpu_ids}}, indent=2),
        encoding="utf-8",
    )
bpy.ops.wm.quit_blender()
"""
    gen_script.write_text(gen_src, encoding="utf-8")

    probe_env = os.environ.copy()
    probe_env["BLENDER_USER_CONFIG"] = str(tmp_cfg)
    has_gui_ctx = (os.name == "nt") or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    probe_cmd = [blender_exe]
    if not has_gui_ctx:
        probe_cmd.append("-b")
    probe_cmd.extend(["--factory-startup", "--gpu-backend", "vulkan", "--python-exit-code", "1", "--python", str(gen_script)])

    try:
        subprocess.run(probe_cmd, env=probe_env, capture_output=True, text=True, timeout=45, check=False)
    except Exception:
        return {}, []
    finally:
        shutil.rmtree(tmp_cfg, ignore_errors=True)
        try:
            gen_script.unlink(missing_ok=True)
        except Exception:
            pass

    if not manifest_path.is_file():
        return {}, []
    try:
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        vk_devs = [str(x) for x in man.get("vk_devs", []) if str(x) and str(x) != "AUTO"]
        cfgs = {gid: cfg_root / f"gpu_{gid}" for gid in gpu_ids}
        if len(vk_devs) >= 2 and all((p / "userpref.blend").is_file() for p in cfgs.values()):
            return cfgs, vk_devs
        return {}, vk_devs
    except Exception:
        return {}, []


def _resolve_quality_settings(args: argparse.Namespace) -> argparse.Namespace:
    preset_key = None
    if args.preset is not None:
        preset_key = _PRESET_LOOKUP.get(args.preset.strip().lower())
        if preset_key is None:
            raise ValueError(f"Unknown --preset '{args.preset}'. Valid presets: {', '.join(QUALITY_PRESETS.keys())}")
    args.preset_canonical = preset_key
    args.user_passed_samples = args.samples is not None

    raw_res = "4k" if getattr(args, "use_4k", False) else str(getattr(args, "res", "1080p")).strip().lower()
    if raw_res not in _RES_ALIASES:
        raise ValueError(f"Unknown resolution '{raw_res}'. Valid options: 1080p, 4k")
    args.res_canonical, args.res_scale = _RES_ALIASES[raw_res]
    args.res_w = 1920 * args.res_scale
    args.res_h = 1080 * args.res_scale

    if preset_key is not None:
        cfg = QUALITY_PRESETS[preset_key]
        args.engine = args.engine or cfg["engine"]
        if args.samples is None:
            args.samples = cfg["samples"]
        if args.adaptive_threshold is None:
            args.adaptive_threshold = cfg["adaptive_threshold"]
        args.max_bounces = cfg["max_bounces"]
        args.diffuse_bounces = cfg["diffuse_bounces"]
        args.glossy_bounces = cfg["glossy_bounces"]
        args.transmission_bounces = cfg["transmission_bounces"]
        args.transparent_bounces = cfg["transparent_bounces"]
        args.ao_samples = cfg["ao_samples"]
        args.pip_samples = int(args.samples) if args.user_passed_samples else cfg["pip_samples"]
        args.look = args.look if args.look is not None else cfg["look"]
        args.dof = bool(cfg["dof"]) if args.dof is None else True
        args.eevee_fast = bool(cfg.get("eevee_fast", False))
    else:
        args.engine = args.engine or "eevee"
        if args.adaptive_threshold is None:
            args.adaptive_threshold = 0.025
        args.max_bounces = 4
        args.diffuse_bounces = 2
        args.glossy_bounces = 2
        args.transmission_bounces = 2
        args.transparent_bounces = 24
        args.ao_samples = 8
        args.pip_samples = int(args.samples) if args.user_passed_samples else (36 if args.engine == "cycles" else 8)
        args.look = args.look or "standard"
        args.dof = bool(args.dof) if args.dof is not None else False
        args.eevee_fast = False
    if args.workers < 1:
        raise ValueError(f"--workers must be >= 1, got {args.workers}")
    for flag_name, val in (
        ("--eevee-workers", args.eevee_workers),
        ("--cycles-workers", args.cycles_workers),
        ("--fluor-workers", args.fluor_workers),
    ):
        if val is not None and val < 1:
            raise ValueError(f"{flag_name} must be >= 1, got {val}")
    args.gpu_ids = _detect_gpu_ids(args.gpus)
    args.eevee_workers_eff = args.eevee_workers if args.eevee_workers is not None else args.workers
    if args.cycles_workers is not None:
        args.cycles_workers_eff = args.cycles_workers
    elif len(args.gpu_ids) >= 2:
        args.cycles_workers_eff = max(2, 2 * len(args.gpu_ids))
    else:
        args.cycles_workers_eff = min(args.eevee_workers_eff, 2)
    args.fluor_workers_eff = args.fluor_workers if args.fluor_workers is not None else args.workers
    return args


def parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    parser = argparse.ArgumentParser(
        description="Stage v4.2 T6SS_Animation onto local SSD, run parallel EEVEE + PiP + Fluor/TIRF/SIM workers, and encode MP4."
    )
    parser.add_argument(
        "--variant",
        choices=("full", "short"),
        default="full",
        help="Animation variant: 'full' (Polar Flagellum + T6SS, default 1..7700) or 'short' (flagellum-free T6SS, default 765..7700)",
    )
    parser.add_argument(
        "--preset",
        default=None,
        help="Quality preset (case-insensitive): EEVEE, EEVEE_HQ, EEVEE_Cinema, EEVEE_CinemaUltra, RTLow, RTMed, RTHigh",
    )
    parser.add_argument(
        "--res",
        "--resolution",
        dest="res",
        default="1080p",
        help="Output resolution (case-insensitive): 1080p (1920x1080) or 4k (3840x2160) (default: 1080p)",
    )
    parser.add_argument(
        "--4k",
        dest="use_4k",
        action="store_true",
        help="Shorthand for --res 4k (3840x2160)",
    )
    parser.add_argument("--start", type=int, default=None, help="First frame to render (default: 1 full / 765 short)")
    parser.add_argument("--end", type=int, default=7700, help="Last frame to render (default: 7700)")
    parser.add_argument(
        "--frames",
        default="",
        help="Comma-separated discontinuous frames and/or a-b ranges (e.g. '100,550,1590,2350,3800,5330,7580')",
    )
    parser.add_argument(
        "--subdir",
        default="",
        help="Optional subfolder name isolating PNGs, logs, and MP4 (under <local-dir>/runs/<subdir> and <wsl-dir>/renders/<subdir>)",
    )
    parser.add_argument(
        "--video-name",
        default=None,
        help="Output MP4 filename (default: T6SS_Vibrio_Animation.mp4 full / T6SS_Vibrio_Short.mp4 short)",
    )
    parser.add_argument("--eevee-end", type=int, default=3770, help="Last EEVEE frame (incl. Blender->Python cross-fade overlap, default: 3770)")
    parser.add_argument("--fluor-start", type=int, default=3726, help="First v4.2 pure-NumPy fluorescence frame (default: 3726)")
    parser.add_argument("--encode-start", type=int, default=None, help="First frame passed to MP4 encoder (default: auto 1 or --start)")
    parser.add_argument("--encode-end", type=int, default=None, help="Last frame passed to MP4 encoder (default: --end)")
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Fallback parallel worker count when stage-specific worker flags are omitted (default: 4)",
    )
    parser.add_argument(
        "--eevee-workers",
        type=int,
        default=None,
        help="Parallel Blender GPU workers for EEVEE structural/seam/transition stages (default: --workers)",
    )
    parser.add_argument("--fps", type=int, default=30, help="Output MP4 frame rate (default: 30)")
    parser.add_argument(
        "--wsl-dir",
        default=str(Path(__file__).resolve().parent.parent),
        help="Source repository root directory (default: parent of scripts/)",
    )
    parser.add_argument(
        "--local-dir",
        default=None,
        help="Fast local staging directory (default: C:\\Temp\\T6SS_Render[_Short] on Windows, /tmp/T6SS_Render[_Short] on POSIX)",
    )
    parser.add_argument(
        "--blender-exe",
        default=_default_blender_exe(),
        help="Path to Blender executable (default: running Blender or Blender 5.3)",
    )
    parser.add_argument("--skip-sync", action="store_true", help="Skip staging large .blend and legend_pips NPZs (still syncs scripts & JSON)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing PNG frames")
    parser.add_argument(
        "--engine",
        choices=("eevee", "cycles"),
        default=None,
        help="Structural render engine for frames 1..3770 (default: preset's engine or eevee)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Override per-pixel samples (EEVEE taa_render_samples or Cycles samples)",
    )
    parser.add_argument(
        "--act8-variant",
        choices=("old", "v1", "v2", "v3"),
        default="v1",
        help="Act 8 transition variant passed to lookdev override (default: v1)",
    )
    parser.add_argument(
        "--adaptive-threshold",
        type=float,
        default=None,
        help="Override Cycles adaptive sampling noise threshold (default: preset's threshold or 0.025)",
    )
    parser.add_argument(
        "--look",
        choices=("standard", "med", "high", "cinema"),
        default=None,
        help="Look-dev tier override: standard, med, high, or cinema (default: preset's look or standard)",
    )
    parser.add_argument(
        "--eevee-gpu-backend",
        choices=("auto", "vulkan", "opengl"),
        default="auto",
        help="EEVEE graphics backend: 'auto' uses Vulkan per-GPU pinning when >=2 GPUs are exposed, or forces 'vulkan'/'opengl' (default: auto)",
    )
    parser.add_argument(
        "--dof",
        action="store_true",
        default=None,
        help="Force optical camera depth-of-field bokeh on (default: preset's setting)",
    )
    parser.add_argument(
        "--cycles-workers",
        type=int,
        default=None,
        help="Parallel Blender GPU workers for Cycles stages (default: 2*GPUs on multi-GPU, else min(eevee-workers, 2))",
    )
    parser.add_argument(
        "--gpus",
        default="auto",
        help="Comma-separated GPU indices or 'auto' via nvidia-smi (default: auto)",
    )
    parser.add_argument(
        "--gpu-strategy",
        choices=("pin", "all"),
        default="pin",
        help="Multi-GPU worker assignment: 'pin' assigns 1 dedicated GPU per worker round-robin; 'all' exposes all GPUs to each worker (default: pin)",
    )
    parser.add_argument(
        "--cycles-schedule",
        choices=("interleaved", "contiguous"),
        default="interleaved",
        help="Frame distribution across Cycles workers: 'interleaved' strided load-balancing (default) or 'contiguous' chunks",
    )
    parser.add_argument(
        "--fluor-workers",
        type=int,
        default=None,
        help="Parallel pure-NumPy CPU workers for Stage 2c fluorescence 3726..7700 (default: --workers)",
    )
    parser.add_argument(
        "--cycles-end",
        type=int,
        default=3420,
        help="Last frame rendered with Cycles when --engine cycles before switching back to calibrated EEVEE (default: 3420)",
    )
    parser.add_argument(
        "--seam-frames",
        type=int,
        default=30,
        help="Cosine cross-fade frames ending at --cycles-end when --engine cycles (default: 30, 0 to disable)",
    )
    parser.add_argument(
        "--tile0-mode",
        choices=("model3d", "merge"),
        default="model3d",
        help="Top-left Tile 0 for frames >= 3960 (2:12): 'model3d' (1s smooth crossfade Merge->3D model, default) or 'merge' (legacy)",
    )
    parser.add_argument("--encode-only", action="store_true", help="Skip rendering and encode existing PNGs")
    parser.add_argument("--skip-encode", action="store_true", help="Skip MP4 encoding after rendering")
    parser.add_argument(
        "--overwrite-pips",
        action="store_true",
        help="Force re-rendering 3D legend PiP turntables even if cached manifest matches",
    )
    parsed = parser.parse_args(argv)
    if parsed.start is None:
        parsed.start = 765 if parsed.variant == "short" else 1
    if parsed.video_name is None:
        parsed.video_name = "T6SS_Vibrio_Short.mp4" if parsed.variant == "short" else "T6SS_Vibrio_Animation.mp4"
    if parsed.local_dir is None:
        if os.name == "nt":
            parsed.local_dir = r"C:\Temp\T6SS_Render_Short" if parsed.variant == "short" else r"C:\Temp\T6SS_Render"
        else:
            parsed.local_dir = "/tmp/T6SS_Render_Short" if parsed.variant == "short" else "/tmp/T6SS_Render"
    return _resolve_quality_settings(parsed)


def _sync_dir(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        robo = subprocess.run(
            [
                "robocopy",
                str(src_dir),
                str(dst_dir),
                "/MIR",
                "/MT:16",
                "/R:1",
                "/W:1",
                "/NFL",
                "/NDL",
                "/NJH",
                "/NJS",
            ],
            check=False,
        )
        if robo.returncode > 7:
            raise RuntimeError(f"robocopy {src_dir} -> {dst_dir} failed with exit code {robo.returncode}")
    else:
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(src_dir, dst_dir)


def resolve_run_paths(args: argparse.Namespace) -> dict:
    """Resolve shared staging vs per-run isolated output directories and filenames."""
    local_dir = Path(args.local_dir)
    wsl_dir = Path(args.wsl_dir)
    subdir_rel = _sanitize_subdir(args.subdir)
    video_name = _sanitize_video_name(args.video_name)

    run_local_dir = (local_dir / "runs" / subdir_rel) if subdir_rel is not None else local_dir
    short_dir = wsl_dir / "animations" / "short"
    if args.variant == "short" and short_dir.is_dir():
        wsl_out_dir = (short_dir / "renders" / subdir_rel) if subdir_rel is not None else short_dir
    else:
        wsl_out_dir = (wsl_dir / "renders" / subdir_rel) if subdir_rel is not None else wsl_dir

    # Key PiP cache cleanly by engine, sample count, look tier, and resolution so presets & 1080p/4K never collide
    look_suf = "" if args.look == "standard" else f"_{args.look}"
    res_suf = "_4k" if args.res_scale == 2 else ""
    is_legacy_pip = (args.res_scale == 1 and args.look == "standard") and (
        (args.engine == "eevee" and args.pip_samples == 8)
        or (args.engine == "cycles" and args.pip_samples == 36)
    )
    pip_dir_name = (
        f"legend_pips_{args.engine}"
        if is_legacy_pip
        else f"legend_pips_{args.engine}_{args.pip_samples}s{look_suf}{res_suf}"
    )

    return {
        "local_dir": local_dir,
        "wsl_dir": wsl_dir,
        "subdir_rel": subdir_rel,
        "video_name": video_name,
        "hud_assets_name": "fluor_hud_assets_4k.npz" if args.res_scale == 2 else "fluor_hud_assets.npz",
        "run_local_dir": run_local_dir,
        "frames_dir": run_local_dir / "frames",
        "eevee_trans_dir": run_local_dir / "eevee_transition",
        "model3d_tiles_dir": local_dir / f"model3d_tiles_{args.res_canonical}",
        "logs_dir": run_local_dir / "logs",
        "local_cache": local_dir / "T6SS_SimCache",
        "local_scripts": local_dir / "scripts",
        "local_data": local_dir / "data",
        "local_pips": local_dir / "data" / pip_dir_name,
        "local_blend": local_dir / "T6SS_Animation.blend",
        "local_mp4": run_local_dir / video_name,
        "wsl_out_dir": wsl_out_dir,
        "wsl_mp4": wsl_out_dir / video_name,
    }


def main() -> int:
    args = parse_args(sys.argv[1:])

    if not os.path.exists(args.blender_exe):
        raise FileNotFoundError(f"Blender executable not found at: {args.blender_exe}")

    req_frames = _parse_frames_spec(args.frames) if args.frames.strip() else None
    paths = resolve_run_paths(args)
    local_dir = paths["local_dir"]
    frames_dir = paths["frames_dir"]
    eevee_trans_dir = paths["eevee_trans_dir"]
    logs_dir = paths["logs_dir"]
    local_cache = paths["local_cache"]
    local_scripts = paths["local_scripts"]
    local_data = paths["local_data"]
    local_pips = paths["local_pips"]
    local_blend = paths["local_blend"]
    local_mp4 = paths["local_mp4"]
    wsl_dir = paths["wsl_dir"]
    wsl_out_dir = paths["wsl_out_dir"]
    wsl_mp4 = paths["wsl_mp4"]

    for d in (
        local_dir,
        paths["run_local_dir"],
        frames_dir,
        eevee_trans_dir,
        paths["model3d_tiles_dir"],
        logs_dir,
        local_scripts,
        local_data,
    ):
        d.mkdir(parents=True, exist_ok=True)

    eff_samples = args.samples if args.samples is not None else (36 if args.engine == "cycles" else 24)
    look_disp = f"{args.look} (ultra)" if (args.look == "cinema" and not args.eevee_fast) else args.look
    print(
        f"[0/4] Preset={args.preset_canonical or 'custom'} | Res={args.res_canonical} ({args.res_w}x{args.res_h}) | "
        f"Engine={args.engine} | Look={look_disp} | DOF={args.dof} | "
        f"Samples={eff_samples} (PiPs={args.pip_samples}) | Adaptive={args.adaptive_threshold} | "
        f"Bounces={args.max_bounces}/{args.diffuse_bounces}/{args.glossy_bounces}/{args.transmission_bounces}/"
        f"T{args.transparent_bounces} | AO={args.ao_samples} | "
        f"Workers=EEVEE:{args.eevee_workers_eff}/Cycles:{args.cycles_workers_eff}/Fluor:{args.fluor_workers_eff} | "
        f"GPUs={args.gpu_ids} ({args.gpu_strategy}, {args.cycles_schedule}) | Out={frames_dir}",
        flush=True,
    )

    # Always sync lightweight Python worker/encoder modules & small data configs (even with --skip-sync)
    def _safe_copy2(src_p: Path, dst_p: Path) -> None:
        if dst_p.exists():
            try:
                if os.path.samefile(src_p, dst_p):
                    return
            except OSError:
                pass
        shutil.copy2(src_p, dst_p)

    for sname in (
        "composite_legend_pips.py",
        "cycles_lookdev_override.py",
        "encode_pngs_to_mp4.py",
        "gn_builders.py",
        "hud_builders.py",
        "reconstruct_sim.py",
        "render_fluor_hud_assets.py",
        "render_fluor_v4_worker.py",
        "render_legend_pips.py",
        "render_model3d_tile_worker.py",
        "render_sim_worker.py",
        "simulate_confocal.py",
        "simulate_fluor_physics.py",
        "simulate_tirf.py",
        "verify_mp4.py",
    ):
        _safe_copy2(wsl_dir / "scripts" / sname, local_scripts / sname)

    for dname in (
        "fluor_hud_assets.npz",
        "lin2019_abundances.json",
        "pdb_metrics.json",
        "v4_fluor_scales.json",
        "v4_scene_timeline.json",
    ):
        _safe_copy2(wsl_dir / "data" / dname, local_data / dname)
    src_pdb_tmpl = wsl_dir / "data" / "pdb_templates.blend"
    if src_pdb_tmpl.is_file():
        _safe_copy2(src_pdb_tmpl, local_data / "pdb_templates.blend")
    if (wsl_dir / "data" / "fluor_hud_assets_4k.npz").is_file():
        _safe_copy2(wsl_dir / "data" / "fluor_hud_assets_4k.npz", local_data / "fluor_hud_assets_4k.npz")

    local_fonts = local_data / "fonts"
    local_fonts.mkdir(parents=True, exist_ok=True)
    for fname in (
        "DejaVuSans.ttf",
        "DejaVuSans-Bold.ttf",
        "DejaVuSans-BoldOblique.ttf",
    ):
        _safe_copy2(wsl_dir / "data" / "fonts" / fname, local_fonts / fname)

    src_pips = wsl_dir / "data" / local_pips.name
    if not src_pips.is_dir() and args.res_scale == 1 and args.look == "standard":
        src_pips = wsl_dir / "data" / f"legend_pips_{args.engine}"
    if not src_pips.is_dir() and args.res_scale == 1 and args.look == "standard" and args.engine == "eevee":
        src_pips = wsl_dir / "data" / "legend_pips"
    if (not args.skip_sync or not (local_pips / "manifest.json").is_file()) and src_pips.is_dir():
        try:
            _m = json.loads((src_pips / "manifest.json").read_text(encoding="utf-8"))
            if (
                int(_m.get("schema_version", -1)) == 4
                and _m.get("engine") == args.engine
                and _m.get("look", "standard") == args.look
                and int(_m.get("samples", -1)) == args.pip_samples
                and int(_m.get("scale", 1)) == args.res_scale
            ):
                print(
                    f"[1/4] Syncing legend PiP library ({args.engine} @ {args.pip_samples}s, look={args.look}, {args.res_canonical}) -> {local_pips}...",
                    flush=True,
                )
                _sync_dir(src_pips, local_pips)
        except (OSError, ValueError, TypeError):
            pass

    if not args.skip_sync:
        src_cache = wsl_dir / "T6SS_SimCache"
        print(
            f"[1/4] Syncing single packed .blend from WSL2 -> local NVMe ({local_dir})...",
            flush=True,
        )
        t_sync = time.monotonic()
        src_blend = wsl_dir / "T6SS_Animation.blend"
        if args.variant == "short":
            cand_short = wsl_dir / "animations" / "short" / "T6SS_Animation_Short.blend"
            if not cand_short.is_file():
                raise FileNotFoundError(
                    f"Short blend not found at {cand_short}. Build it first with: pixi run build-short"
                )
            src_blend = cand_short
        with open(src_blend, "rb") as f_src, open(local_blend, "wb") as f_dst:
            shutil.copyfileobj(f_src, f_dst, length=16 * 1024 * 1024)
        if src_cache.is_dir():
            print("      Mirroring optional external T6SS_SimCache...", flush=True)
            _sync_dir(src_cache, local_cache)
        elif local_cache.exists():
            print(f"      Removing obsolete local disk cache ({local_cache})...", flush=True)
            if os.name == "nt":
                subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", str(local_cache)], check=False)
            else:
                shutil.rmtree(local_cache, ignore_errors=True)
        print(f"      Sync complete in {time.monotonic() - t_sync:.1f}s.", flush=True)

    def _run_worker_batch(
        label: str,
        r_start: int,
        r_end: int,
        cmd_builder,
        out_dir_mon: Path,
        env: dict[str, str] | None = None,
        workers_override: int | None = None,
        env_fn=None,
        tag_fn=None,
    ) -> None:
        total_range = r_end - r_start + 1
        if total_range <= 0:
            return
        w_req = workers_override if workers_override is not None else args.workers
        workers_use = max(1, min(w_req, total_range))
        chunk = math.ceil(total_range / workers_use)

        print(
            f"[2/4] Launching {workers_use} parallel Blender workers ({label}) for frames {r_start}..{r_end} -> {out_dir_mon}",
            flush=True,
        )
        procs = []
        open_logs = []
        t0 = time.monotonic()

        try:
            for i in range(workers_use):
                w_start = r_start + i * chunk
                w_end = min(r_end, w_start + chunk - 1)
                if w_start > r_end:
                    break

                wid = i + 1
                log_out_path = logs_dir / f"worker_{label}_{wid}_{w_start}_{w_end}.out.log"
                log_err_path = logs_dir / f"worker_{label}_{wid}_{w_start}_{w_end}.err.log"
                f_out = open(log_out_path, "w", encoding="utf-8", errors="replace")
                f_err = open(log_err_path, "w", encoding="utf-8", errors="replace")
                open_logs.extend((f_out, f_err))

                w_env = env_fn(wid) if env_fn is not None else env
                w_tag = f" [{tag_fn(wid)}]" if tag_fn is not None else ""
                cmd = cmd_builder(wid, w_start, w_end)
                p = subprocess.Popen(cmd, stdout=f_out, stderr=f_err, env=w_env)
                procs.append((p, wid, f"{w_start}..{w_end}", log_out_path))
                print(f"      Worker {wid}{w_tag} ({label}): frames {w_start}..{w_end} (PID {p.pid})", flush=True)

            while True:
                running = sum(1 for p, _, _, _ in procs if p.poll() is None)
                rendered_count = len(list(out_dir_mon.glob("frame_*.png")))
                elapsed = time.monotonic() - t0
                print(
                    f"      [+{elapsed:.0f}s] Active workers ({label}): {running}/{len(procs)} | PNGs in dir: {rendered_count}",
                    flush=True,
                )
                if running == 0:
                    break
                time.sleep(10)
        finally:
            for fh in open_logs:
                fh.close()

        for p, wid, rng_str, log_path in procs:
            if p.returncode != 0:
                raise RuntimeError(
                    f"Worker {wid} ({label} {rng_str}) failed with exit code {p.returncode}. Check log: {log_path}"
                )

        missing = [
            f
            for f in range(r_start, r_end + 1)
            if not (out_dir_mon / f"frame_{f:05d}.png").is_file()
            or (out_dir_mon / f"frame_{f:05d}.png").stat().st_size <= 1024
        ]
        if missing:
            first_log = procs[0][3] if procs else logs_dir
            raise RuntimeError(
                f"{label} finished with {len(missing)}/{total_range} missing or empty PNGs in {out_dir_mon} "
                f"(first 10: {missing[:10]}). Check worker logs in {logs_dir} (e.g. {first_log})."
            )

        total_render_sec = time.monotonic() - t0
        print(
            f"      {label} workers finished cleanly in {total_render_sec:.1f}s ({total_render_sec / max(1, total_range):.2f} s/frame).",
            flush=True,
        )

    def _run_bucket_batch(
        label: str,
        buckets: list[tuple[int, int]],
        range_start: int,
        range_end: int,
        cmd_builder,
        env: dict[str, str] | None = None,
        workers_override: int | None = None,
    ) -> None:
        if not buckets:
            return
        w_req = workers_override if workers_override is not None else args.workers
        workers_use = max(1, min(w_req, len(buckets)))
        chunk_sz = math.ceil(len(buckets) / workers_use)
        print(
            f"[2/4] Launching {workers_use} parallel workers ({label}, {len(buckets)} 1 Hz buckets) "
            f"for frames {range_start}..{range_end} -> {frames_dir}",
            flush=True,
        )
        procs = []
        open_logs = []
        t0 = time.monotonic()

        try:
            for i in range(workers_use):
                w_buckets = buckets[i * chunk_sz : (i + 1) * chunk_sz]
                if not w_buckets:
                    break
                w_start = max(range_start, w_buckets[0][0])
                w_end = min(range_end, w_buckets[-1][1])
                wid = i + 1
                log_out_path = logs_dir / f"worker_{label}_{wid}_{w_start}_{w_end}.out.log"
                log_err_path = logs_dir / f"worker_{label}_{wid}_{w_start}_{w_end}.err.log"
                f_out = open(log_out_path, "w", encoding="utf-8", errors="replace")
                f_err = open(log_err_path, "w", encoding="utf-8", errors="replace")
                open_logs.extend((f_out, f_err))

                cmd = cmd_builder(wid, w_start, w_end)
                p = subprocess.Popen(cmd, stdout=f_out, stderr=f_err, env=env)
                procs.append((p, wid, f"{w_start}..{w_end}", log_out_path))
                print(
                    f"      Worker {wid} ({label}): {len(w_buckets)} buckets, frames {w_start}..{w_end} (PID {p.pid})",
                    flush=True,
                )

            while True:
                running = sum(1 for p, _, _, _ in procs if p.poll() is None)
                rendered_count = len(list(frames_dir.glob("frame_*.png")))
                elapsed = time.monotonic() - t0
                print(
                    f"      [+{elapsed:.0f}s] Active workers ({label}): {running}/{len(procs)} | PNGs on disk: {rendered_count}",
                    flush=True,
                )
                if running == 0:
                    break
                time.sleep(10)
        finally:
            for fh in open_logs:
                fh.close()

        for p, wid, rng_str, log_path in procs:
            if p.returncode != 0:
                raise RuntimeError(
                    f"Worker {wid} ({label} {rng_str}) failed with exit code {p.returncode}. Check log: {log_path}"
                )

        expected_frames = [
            f
            for b0, b1 in buckets
            for f in range(max(range_start, b0), min(range_end, b1) + 1)
        ]
        missing = [
            f
            for f in expected_frames
            if not (frames_dir / f"frame_{f:05d}.png").is_file()
            or (frames_dir / f"frame_{f:05d}.png").stat().st_size <= 1024
        ]
        if missing:
            first_log = procs[0][3] if procs else logs_dir
            raise RuntimeError(
                f"{label} finished with {len(missing)}/{len(expected_frames)} missing or empty PNGs in {frames_dir} "
                f"(first 10: {missing[:10]}). Check worker logs in {logs_dir} (e.g. {first_log})."
            )

        total_render_sec = time.monotonic() - t0
        n_frames = range_end - range_start + 1
        print(
            f"      {label} workers finished cleanly in {total_render_sec:.1f}s "
            f"({total_render_sec / max(1, len(buckets)):.2f} s/bucket, {total_render_sec / max(1, n_frames):.2f} s/frame).",
            flush=True,
        )

    def _run_frame_list_batch(
        label: str,
        frame_list: list[int],
        cmd_builder,
        out_dir_mon: Path,
        env: dict[str, str] | None = None,
        workers_override: int | None = None,
        env_fn=None,
        tag_fn=None,
    ) -> None:
        if not frame_list:
            return
        if not args.overwrite:
            todo = [
                f
                for f in frame_list
                if not (out_dir_mon / f"frame_{f:05d}.png").is_file()
                or (out_dir_mon / f"frame_{f:05d}.png").stat().st_size <= 1024
            ]
        else:
            todo = list(frame_list)

        if not todo:
            print(f"[2/4] {label}: all {len(frame_list)} requested frames already exist in {out_dir_mon}; skipping.", flush=True)
            return

        w_req = workers_override if workers_override is not None else args.workers
        workers_use = max(1, min(w_req, len(todo)))
        poll_sec = 3 if len(todo) <= 40 else 10
        print(
            f"[2/4] Launching {workers_use} parallel worker(s) ({label}, {len(todo)}/{len(frame_list)} frames) -> {out_dir_mon}",
            flush=True,
        )
        procs = []
        open_logs = []
        t0 = time.monotonic()

        try:
            for i in range(workers_use):
                w_frames = sorted(todo[i::workers_use])
                if not w_frames:
                    continue
                wid = i + 1
                log_out_path = logs_dir / f"worker_{label}_{wid}_sel.out.log"
                log_err_path = logs_dir / f"worker_{label}_{wid}_sel.err.log"
                f_out = open(log_out_path, "w", encoding="utf-8", errors="replace")
                f_err = open(log_err_path, "w", encoding="utf-8", errors="replace")
                open_logs.extend((f_out, f_err))

                w_env = env_fn(wid) if env_fn is not None else env
                w_tag = f" [{tag_fn(wid)}]" if tag_fn is not None else ""
                cmd = cmd_builder(wid, w_frames)
                p = subprocess.Popen(cmd, stdout=f_out, stderr=f_err, env=w_env)
                procs.append((p, wid, w_frames, log_out_path))
                preview = ",".join(str(x) for x in w_frames[:6]) + (",..." if len(w_frames) > 6 else "")
                print(f"      Worker {wid}{w_tag} ({label}): {len(w_frames)} frames [{preview}] (PID {p.pid})", flush=True)

            while True:
                running = sum(1 for p, _, _, _ in procs if p.poll() is None)
                rendered_count = sum(
                    1
                    for f in frame_list
                    if (out_dir_mon / f"frame_{f:05d}.png").is_file()
                    and (out_dir_mon / f"frame_{f:05d}.png").stat().st_size > 1024
                )
                elapsed = time.monotonic() - t0
                print(
                    f"      [+{elapsed:.0f}s] Active workers ({label}): {running}/{len(procs)} | Target PNGs ready: {rendered_count}/{len(frame_list)}",
                    flush=True,
                )
                if running == 0:
                    break
                time.sleep(poll_sec)
        finally:
            for fh in open_logs:
                fh.close()

        for p, wid, w_frames, log_path in procs:
            if p.returncode != 0:
                raise RuntimeError(
                    f"Worker {wid} ({label}, {len(w_frames)} frames) failed with exit code {p.returncode}. Check log: {log_path}"
                )

        missing = [
            f
            for f in frame_list
            if not (out_dir_mon / f"frame_{f:05d}.png").is_file()
            or (out_dir_mon / f"frame_{f:05d}.png").stat().st_size <= 1024
        ]
        if missing:
            first_log = procs[0][3] if procs else logs_dir
            raise RuntimeError(
                f"{label} finished with {len(missing)}/{len(frame_list)} missing or empty PNGs in {out_dir_mon} "
                f"(first 10: {missing[:10]}). Check worker logs in {logs_dir} (e.g. {first_log})."
            )

        total_render_sec = time.monotonic() - t0
        print(
            f"      {label} workers finished cleanly in {total_render_sec:.1f}s ({total_render_sec / max(1, len(todo)):.2f} s/frame).",
            flush=True,
        )

    if not args.encode_only:
        if req_frames is None and args.end < args.start:
            raise ValueError(f"Invalid frame range: {args.start}..{args.end}")

        blas_env = os.environ.copy()
        blas_env.update({
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        })

        override_script = local_scripts / "cycles_lookdev_override.py"
        main_pattern = str(frames_dir / "frame_#####.png")
        tr_pattern = str(eevee_trans_dir / "frame_#####.png")
        seam_marker = frames_dir / ".cycles_seam_blended.json"
        if args.overwrite and seam_marker.exists():
            seam_marker.unlink()

        def _make_struct_cmd(pattern: str, use_override: bool, extra_flags: list[str] | None = None):
            def _cmd(wid: int, ws: int, we: int):
                cmd = [args.blender_exe, "-b"]
                if extra_flags:
                    cmd.extend(extra_flags)
                cmd.extend([str(local_blend), "-o", pattern, "-F", "PNG", "--python-exit-code", "1"])
                if use_override:
                    cmd.extend(["--python", str(override_script)])
                elif not args.overwrite:
                    cmd.extend(["--python-expr", "import bpy; bpy.context.scene.render.use_overwrite = False"])
                cmd.extend(["-s", str(ws), "-e", str(we), "-a"])
                return cmd
            return _cmd

        def _make_struct_list_cmd(pattern: str, use_override: bool, extra_flags: list[str] | None = None):
            def _cmd(wid: int, w_frames: list[int]):
                cmd = [args.blender_exe, "-b"]
                if extra_flags:
                    cmd.extend(extra_flags)
                cmd.extend([str(local_blend), "-o", pattern, "-F", "PNG", "--python-exit-code", "1"])
                if use_override:
                    cmd.extend(["--python", str(override_script)])
                elif not args.overwrite:
                    cmd.extend(["--python-expr", "import bpy; bpy.context.scene.render.use_overwrite = False"])
                cmd.extend(["-f", ",".join(str(f) for f in w_frames)])
                return cmd
            return _cmd

        eevee_workers = args.eevee_workers_eff
        cycles_workers = args.cycles_workers_eff
        fluor_workers = args.fluor_workers_eff
        gpu_ids = args.gpu_ids or [0]

        eevee_vk_cfgs: dict[int, Path] = {}
        eevee_backend_flags: list[str] = []
        if args.eevee_gpu_backend == "opengl":
            eevee_backend_flags = ["--gpu-backend", "opengl"]
        elif args.eevee_gpu_backend == "vulkan" or (
            args.eevee_gpu_backend == "auto"
            and args.engine == "eevee"
            and len(gpu_ids) >= 2
            and args.gpu_strategy == "pin"
        ):
            if len(gpu_ids) >= 2 and args.gpu_strategy == "pin":
                eevee_vk_cfgs, vk_devs = _prepare_eevee_vulkan_gpu_configs(args.blender_exe, local_dir, gpu_ids)
                if len(eevee_vk_cfgs) >= 2:
                    eevee_backend_flags = ["--gpu-backend", "vulkan"]
                    print(
                        f"      EEVEE Vulkan multi-GPU pinning active across {len(eevee_vk_cfgs)} GPUs: {vk_devs}",
                        flush=True,
                    )
                elif args.eevee_gpu_backend == "vulkan":
                    eevee_backend_flags = ["--gpu-backend", "vulkan"]
            elif args.eevee_gpu_backend == "vulkan":
                eevee_backend_flags = ["--gpu-backend", "vulkan"]

        def _make_gpu_env_fn(base_env: dict[str, str], vk_cfgs: dict[int, Path] | None = None):
            def _env(wid: int) -> dict[str, str]:
                out_env = base_env.copy()
                if args.gpu_strategy == "pin":
                    gid = gpu_ids[(wid - 1) % len(gpu_ids)]
                    out_env["T6SS_GPU_INDEX"] = str(gid)
                    if vk_cfgs and gid in vk_cfgs:
                        out_env["BLENDER_USER_CONFIG"] = str(vk_cfgs[gid])
                else:
                    out_env["T6SS_GPU_INDEX"] = ",".join(str(g) for g in gpu_ids) if len(gpu_ids) > 1 else "all"
                return out_env

            def _tag(wid: int) -> str:
                if args.gpu_strategy == "pin":
                    gid = gpu_ids[(wid - 1) % len(gpu_ids)]
                    if vk_cfgs and gid in vk_cfgs:
                        return f"GPU {gid} [VK]"
                    return f"GPU {gid}"
                return f"GPUs {','.join(str(g) for g in gpu_ids)}"

            return _env, _tag

        cycles_env = os.environ.copy()
        cycles_env["T6SS_VARIANT"] = str(args.variant)
        cycles_env["T6SS_RENDER_ENGINE"] = "cycles"
        cycles_env["T6SS_RES_W"] = str(args.res_w)
        cycles_env["T6SS_RES_H"] = str(args.res_h)
        cycles_env["T6SS_ADAPTIVE_THRESHOLD"] = str(args.adaptive_threshold)
        cycles_env["T6SS_MAX_BOUNCES"] = str(args.max_bounces)
        cycles_env["T6SS_DIFFUSE_BOUNCES"] = str(args.diffuse_bounces)
        cycles_env["T6SS_GLOSSY_BOUNCES"] = str(args.glossy_bounces)
        cycles_env["T6SS_TRANSMISSION_BOUNCES"] = str(args.transmission_bounces)
        cycles_env["T6SS_TRANSPARENT_BOUNCES"] = str(args.transparent_bounces)
        cycles_env["T6SS_AO_SAMPLES"] = str(args.ao_samples)
        cycles_env["T6SS_LOOK_TIER"] = str(args.look)
        cycles_env["T6SS_ENABLE_DOF"] = "1" if args.dof else "0"
        cycles_env["T6SS_ACT8_VARIANT"] = str(args.act8_variant)
        cycles_env["T6SS_NO_OVERWRITE"] = "0" if args.overwrite else "1"
        if args.samples is not None:
            cycles_env["T6SS_RENDER_SAMPLES"] = str(args.samples)
        else:
            cycles_env.pop("T6SS_RENDER_SAMPLES", None)
        cycles_env_fn, cycles_tag_fn = _make_gpu_env_fn(cycles_env)
        plain_gpu_env_fn, plain_gpu_tag_fn = _make_gpu_env_fn(os.environ.copy())

        use_eevee_override = (
            (args.res_scale != 1)
            or bool(args.dof)
            or (args.act8_variant != "old")
            or (
                args.engine == "eevee"
                and (args.user_passed_samples or args.samples not in (None, 24) or args.look != "standard")
            )
        )
        # Always apply look-dev override on EEVEE subpasses so Keep_Assembled_Rim=1.0 & Act8_Liner_Fade v1 match Cycles at 1080p too
        use_eevee_subpass_override = True
        eevee_env = os.environ.copy()
        eevee_env["T6SS_VARIANT"] = str(args.variant)
        eevee_env["T6SS_RENDER_ENGINE"] = "eevee"
        eevee_env["T6SS_RES_W"] = str(args.res_w)
        eevee_env["T6SS_RES_H"] = str(args.res_h)
        eevee_env["T6SS_LOOK_TIER"] = str(args.look) if args.engine == "eevee" else "standard"
        eevee_env["T6SS_ENABLE_DOF"] = "1" if (args.engine == "eevee" and args.dof) else "0"
        eevee_env["T6SS_EEVEE_FAST"] = "1" if args.eevee_fast else "0"
        eevee_env["T6SS_ACT8_VARIANT"] = str(args.act8_variant)
        eevee_env["T6SS_AO_SAMPLES"] = str(args.ao_samples)
        eevee_env["T6SS_NO_OVERWRITE"] = "0" if args.overwrite else "1"
        if args.engine == "eevee" and args.samples is not None:
            eevee_env["T6SS_RENDER_SAMPLES"] = str(args.samples)
        else:
            eevee_env.pop("T6SS_RENDER_SAMPLES", None)
        eevee_env_fn, eevee_tag_fn = (
            _make_gpu_env_fn(eevee_env, vk_cfgs=eevee_vk_cfgs) if eevee_vk_cfgs else (None, None)
        )

        if req_frames is not None:
            struct_frames = [f for f in req_frames if f < args.fluor_start]
            eevee_tr_frames = [f for f in req_frames if args.fluor_start <= f <= args.eevee_end]

            if args.engine == "cycles":
                cycles_frames = [f for f in struct_frames if f <= args.cycles_end]
                eevee_fluor_frames = [f for f in struct_frames if f > args.cycles_end]

                if cycles_frames:
                    _run_frame_list_batch(
                        "CYCLES_SEL",
                        cycles_frames,
                        _make_struct_list_cmd(main_pattern, use_override=True),
                        frames_dir,
                        workers_override=cycles_workers,
                        env_fn=cycles_env_fn,
                        tag_fn=cycles_tag_fn,
                    )
                    seam_start = max(1, args.cycles_end - args.seam_frames + 1)
                    seam_frames_sel = [f for f in cycles_frames if args.seam_frames > 0 and seam_start <= f <= args.cycles_end]
                    if seam_frames_sel:
                        eevee_seam_dir = paths["run_local_dir"] / "eevee_seam"
                        if args.overwrite and eevee_seam_dir.exists():
                            shutil.rmtree(eevee_seam_dir, ignore_errors=True)
                        eevee_seam_dir.mkdir(parents=True, exist_ok=True)
                        _run_frame_list_batch(
                            "EEVEE_SEAM_SEL",
                            seam_frames_sel,
                            _make_struct_list_cmd(str(eevee_seam_dir / "frame_#####.png"), use_override=use_eevee_subpass_override),
                            eevee_seam_dir,
                            env=(eevee_env if use_eevee_subpass_override else None),
                            workers_override=eevee_workers,
                        )
                        b_res = subprocess.run(
                            [
                                args.blender_exe,
                                "-b",
                                "--factory-startup",
                                "--python-exit-code",
                                "1",
                                "--python",
                                str(override_script),
                                "--",
                                "--blend-seam",
                                "--frames-dir",
                                str(frames_dir),
                                "--eevee-dir",
                                str(eevee_seam_dir),
                                "--seam-start",
                                str(seam_start),
                                "--seam-end",
                                str(args.cycles_end),
                                "--frames",
                                ",".join(str(f) for f in seam_frames_sel),
                            ],
                            check=False,
                        )
                        if b_res.returncode != 0:
                            raise RuntimeError(f"Cycles->EEVEE subset seam blend failed with exit code {b_res.returncode}")
                        shutil.rmtree(eevee_seam_dir, ignore_errors=True)

                if eevee_fluor_frames:
                    _run_frame_list_batch(
                        "EEVEE_FLUOR_SEL",
                        eevee_fluor_frames,
                        _make_struct_list_cmd(main_pattern, use_override=use_eevee_subpass_override),
                        frames_dir,
                        env=(eevee_env if use_eevee_subpass_override else None),
                        workers_override=eevee_workers,
                    )
            else:
                if struct_frames:
                    _run_frame_list_batch(
                        "EEVEE_MAIN_SEL",
                        struct_frames,
                        _make_struct_list_cmd(main_pattern, use_override=use_eevee_override, extra_flags=eevee_backend_flags),
                        frames_dir,
                        env=eevee_env,
                        workers_override=eevee_workers,
                        env_fn=eevee_env_fn,
                        tag_fn=eevee_tag_fn,
                    )

            if eevee_tr_frames:
                tr_use_ov = use_eevee_override if args.engine == "eevee" else use_eevee_subpass_override
                _run_frame_list_batch(
                    "EEVEE_TRANS_SEL",
                    eevee_tr_frames,
                    _make_struct_list_cmd(tr_pattern, use_override=tr_use_ov, extra_flags=eevee_backend_flags),
                    eevee_trans_dir,
                    env=(eevee_env if tr_use_ov else None),
                    workers_override=eevee_workers,
                    env_fn=(eevee_env_fn if tr_use_ov else None),
                    tag_fn=(eevee_tag_fn if tr_use_ov else None),
                )
        else:
            eevee_main_start = args.start
            eevee_main_end = min(args.end, args.fluor_start - 1)
            eevee_tr_start = max(args.start, args.fluor_start)
            eevee_tr_end = min(args.end, args.eevee_end)

            if args.engine == "cycles":
                cycles_start = eevee_main_start
                cycles_end_actual = min(eevee_main_end, args.cycles_end)

                if cycles_end_actual >= cycles_start:
                    n_cycles_range = cycles_end_actual - cycles_start + 1
                    use_interleaved = (
                        args.cycles_schedule == "interleaved"
                        and cycles_workers >= 2
                        and math.ceil(n_cycles_range / cycles_workers) <= 1800
                    )
                    if use_interleaved:
                        _run_frame_list_batch(
                            "CYCLES_MAIN",
                            list(range(cycles_start, cycles_end_actual + 1)),
                            _make_struct_list_cmd(main_pattern, use_override=True),
                            frames_dir,
                            workers_override=cycles_workers,
                            env_fn=cycles_env_fn,
                            tag_fn=cycles_tag_fn,
                        )
                    else:
                        _run_worker_batch(
                            "CYCLES_MAIN",
                            cycles_start,
                            cycles_end_actual,
                            _make_struct_cmd(main_pattern, use_override=True),
                            frames_dir,
                            workers_override=cycles_workers,
                            env_fn=cycles_env_fn,
                            tag_fn=cycles_tag_fn,
                        )

                will_switch_to_eevee = (
                    args.seam_frames > 0
                    and cycles_end_actual >= cycles_start
                    and cycles_end_actual == args.cycles_end
                    and min(args.end, args.eevee_end) > args.cycles_end
                )
                if will_switch_to_eevee:
                    seam_start = max(cycles_start, cycles_end_actual - args.seam_frames + 1)
                    seam_end = cycles_end_actual
                    need_seam = True
                    if seam_marker.is_file() and not args.overwrite:
                        try:
                            prev = json.loads(seam_marker.read_text(encoding="utf-8"))
                            need_seam = (
                                prev.get("seam_start") != seam_start
                                or prev.get("seam_end") != seam_end
                            )
                        except (OSError, ValueError):
                            need_seam = True

                    if need_seam:
                        eevee_seam_dir = paths["run_local_dir"] / "eevee_seam"
                        if args.overwrite and eevee_seam_dir.exists():
                            shutil.rmtree(eevee_seam_dir, ignore_errors=True)
                        eevee_seam_dir.mkdir(parents=True, exist_ok=True)
                        seam_pattern = str(eevee_seam_dir / "frame_#####.png")
                        _run_worker_batch(
                            "EEVEE_SEAM",
                            seam_start,
                            seam_end,
                            _make_struct_cmd(seam_pattern, use_override=use_eevee_subpass_override),
                            eevee_seam_dir,
                            env=(eevee_env if use_eevee_subpass_override else None),
                            workers_override=eevee_workers,
                        )
                        print(
                            f"[2a/4] Blending Cycles->EEVEE cosine seam for frames {seam_start}..{seam_end}...",
                            flush=True,
                        )
                        b_res = subprocess.run(
                            [
                                args.blender_exe,
                                "-b",
                                "--factory-startup",
                                "--python-exit-code",
                                "1",
                                "--python",
                                str(override_script),
                                "--",
                                "--blend-seam",
                                "--frames-dir",
                                str(frames_dir),
                                "--eevee-dir",
                                str(eevee_seam_dir),
                                "--seam-start",
                                str(seam_start),
                                "--seam-end",
                                str(seam_end),
                                "--marker-file",
                                str(seam_marker),
                            ],
                            check=False,
                        )
                        if b_res.returncode != 0:
                            raise RuntimeError(f"Cycles->EEVEE seam blend failed with exit code {b_res.returncode}")
                        shutil.rmtree(eevee_seam_dir, ignore_errors=True)
                    else:
                        print(
                            f"[2a/4] Seam {seam_start}..{seam_end} already blended ({seam_marker.name}); skipping.",
                            flush=True,
                        )

                # Calibrated native EEVEE pass after --cycles-end (Act 8B/9 fluorescence & 3726..3770 overlap)
                eevee_fluor_start = max(eevee_main_start, args.cycles_end + 1)
                if eevee_main_end >= eevee_fluor_start:
                    _run_worker_batch(
                        "EEVEE_FLUOR",
                        eevee_fluor_start,
                        eevee_main_end,
                        _make_struct_cmd(main_pattern, use_override=use_eevee_subpass_override),
                        frames_dir,
                        env=(eevee_env if use_eevee_subpass_override else None),
                        workers_override=eevee_workers,
                    )
                if eevee_tr_end >= eevee_tr_start:
                    _run_worker_batch(
                        "EEVEE_TRANS",
                        eevee_tr_start,
                        eevee_tr_end,
                        _make_struct_cmd(tr_pattern, use_override=use_eevee_subpass_override),
                        eevee_trans_dir,
                        env=(eevee_env if use_eevee_subpass_override else None),
                        workers_override=eevee_workers,
                    )
            else:
                if eevee_main_end >= eevee_main_start:
                    if len(eevee_vk_cfgs) >= 2 and eevee_workers >= 2:
                        _run_frame_list_batch(
                            "EEVEE_MAIN",
                            list(range(eevee_main_start, eevee_main_end + 1)),
                            _make_struct_list_cmd(main_pattern, use_override=use_eevee_override, extra_flags=eevee_backend_flags),
                            frames_dir,
                            env=eevee_env,
                            workers_override=eevee_workers,
                            env_fn=eevee_env_fn,
                            tag_fn=eevee_tag_fn,
                        )
                    else:
                        _run_worker_batch(
                            "EEVEE_MAIN",
                            eevee_main_start,
                            eevee_main_end,
                            _make_struct_cmd(main_pattern, use_override=use_eevee_override, extra_flags=eevee_backend_flags),
                            frames_dir,
                            env=eevee_env,
                            workers_override=eevee_workers,
                            env_fn=eevee_env_fn,
                            tag_fn=eevee_tag_fn,
                        )
                if eevee_tr_end >= eevee_tr_start:
                    _run_worker_batch(
                        "EEVEE_TRANS",
                        eevee_tr_start,
                        eevee_tr_end,
                        _make_struct_cmd(tr_pattern, use_override=use_eevee_override, extra_flags=eevee_backend_flags),
                        eevee_trans_dir,
                        env=eevee_env,
                        workers_override=eevee_workers,
                        env_fn=eevee_env_fn,
                        tag_fn=eevee_tag_fn,
                    )

        # Stage 2b: Ensure engine/samples-matched 3D legend PiPs & composite onto Acts 3A, 4, 6
        pip_floor = 910 if args.variant == "short" else 820
        pip_frames_sel = [f for f in req_frames if pip_floor <= f <= 2860] if req_frames is not None else None
        pip_start = max(args.start, pip_floor)
        pip_end = min(args.end, 2860)
        do_pips = (len(pip_frames_sel) > 0) if pip_frames_sel is not None else (pip_end >= pip_start)
        if do_pips:
            pip_gen_script = local_scripts / "render_legend_pips.py"
            pip_manifest = local_pips / "manifest.json"
            target_pip_samples = int(args.pip_samples)
            need_pip_render = True
            if not args.overwrite_pips and pip_manifest.is_file():
                try:
                    man = json.loads(pip_manifest.read_text(encoding="utf-8"))
                    need_pip_render = not (
                        man.get("schema_version") == 4
                        and man.get("engine") == args.engine
                        and man.get("look", "standard") == args.look
                        and int(man.get("samples", -1)) == target_pip_samples
                        and int(man.get("scale", 1)) == args.res_scale
                        and man.get("font_bold") == "DejaVuSans-Bold.ttf"
                        and man.get("font_reg") == "DejaVuSans.ttf"
                        and len(man.get("pips", [])) == 8
                        and all((local_pips / item["npz"]).is_file() for item in man.get("pips", []))
                    )
                except (OSError, ValueError, TypeError):
                    need_pip_render = True

            if need_pip_render:
                if not (local_data / "pdb_templates.blend").is_file():
                    raise FileNotFoundError(
                        f"Missing {local_data / 'pdb_templates.blend'} required to render 3D legend PiPs. "
                        "Run: pixi run download-pdb && pixi run build-templates"
                    )
                if args.engine == "cycles" and cycles_workers >= 2:
                    n_pip_workers = min(cycles_workers, len(_PIP_NAMES))
                elif args.engine == "eevee" and eevee_workers >= 2:
                    n_pip_workers = min(eevee_workers, len(_PIP_NAMES))
                else:
                    n_pip_workers = 1
                if n_pip_workers >= 2:
                    print(
                        f"[2b/4] Rendering 8 engine-matched 3D legend PiPs across {n_pip_workers} parallel workers "
                        f"({args.engine} @ {target_pip_samples} samples, look={args.look}, {args.res_canonical}) -> {local_pips}...",
                        flush=True,
                    )
                    pip_procs = []
                    pip_logs = []
                    t_pip0 = time.monotonic()
                    try:
                        for i in range(n_pip_workers):
                            sub_pips = list(_PIP_NAMES[i::n_pip_workers])
                            if not sub_pips:
                                continue
                            wid = i + 1
                            gid_num = gpu_ids[(wid - 1) % len(gpu_ids)]
                            gid_spec = (
                                str(gid_num)
                                if args.gpu_strategy == "pin"
                                else (",".join(str(g) for g in gpu_ids) if len(gpu_ids) > 1 else "all")
                            )
                            log_out_p = logs_dir / f"worker_PIPS_{wid}.out.log"
                            log_err_p = logs_dir / f"worker_PIPS_{wid}.err.log"
                            fo = open(log_out_p, "w", encoding="utf-8", errors="replace")
                            fe = open(log_err_p, "w", encoding="utf-8", errors="replace")
                            pip_logs.extend((fo, fe))
                            p_env = os.environ.copy()
                            use_vk_pip = (args.engine == "eevee" and bool(eevee_vk_cfgs) and gid_num in eevee_vk_cfgs)
                            pcmd = [args.blender_exe, "-b"]
                            if use_vk_pip:
                                pcmd.extend(eevee_backend_flags)
                                p_env["BLENDER_USER_CONFIG"] = str(eevee_vk_cfgs[gid_num])
                            else:
                                if args.engine == "eevee" and eevee_backend_flags:
                                    pcmd.extend(eevee_backend_flags)
                                pcmd.append("--factory-startup")
                            pcmd.extend([
                                "--python-exit-code",
                                "1",
                                "--python",
                                str(pip_gen_script),
                                "--",
                                "--engine",
                                args.engine,
                                "--samples",
                                str(target_pip_samples),
                                "--scale",
                                str(args.res_scale),
                                "--look",
                                str(args.look),
                                "--variant",
                                str(args.variant),
                                "--gpu-index",
                                gid_spec,
                                "--only",
                                ",".join(sub_pips),
                                "--out-dir",
                                str(local_pips),
                            ])
                            pp = subprocess.Popen(pcmd, stdout=fo, stderr=fe, env=p_env)
                            pip_procs.append((pp, wid, gid_spec, sub_pips, log_out_p))
                            vk_tag = " [VK]" if use_vk_pip else ""
                            print(f"      PiP Worker {wid} [GPU {gid_spec}{vk_tag}]: {','.join(sub_pips)} (PID {pp.pid})", flush=True)
                        for pp, _, _, _, _ in pip_procs:
                            pp.wait()
                    finally:
                        for fh in pip_logs:
                            fh.close()
                    for pp, wid, gid_spec, sub_pips, log_out_p in pip_procs:
                        if pp.returncode != 0:
                            raise RuntimeError(
                                f"PiP Worker {wid} [GPU {gid_spec}] ({sub_pips}) failed with exit code {pp.returncode}. Check {log_out_p}"
                            )
                    m_res = subprocess.run(
                        [
                            args.blender_exe,
                            "-b",
                            "--factory-startup",
                            "--python-exit-code",
                            "1",
                            "--python",
                            str(pip_gen_script),
                            "--",
                            "--engine",
                            args.engine,
                            "--samples",
                            str(target_pip_samples),
                            "--scale",
                            str(args.res_scale),
                            "--look",
                            str(args.look),
                            "--variant",
                            str(args.variant),
                            "--merge-manifest",
                            "--out-dir",
                            str(local_pips),
                        ],
                        check=False,
                    )
                    if m_res.returncode != 0:
                        raise RuntimeError(f"render_legend_pips.py --merge-manifest failed with exit code {m_res.returncode}")
                    print(f"      Parallel PiP rendering finished in {time.monotonic() - t_pip0:.1f}s.", flush=True)
                else:
                    print(
                        f"[2b/4] Rendering engine-matched 3D legend PiPs ({args.engine} @ {target_pip_samples} samples, look={args.look}, {args.res_canonical}) -> {local_pips}...",
                        flush=True,
                    )
                    g_cmd = [args.blender_exe, "-b"]
                    g_env = os.environ.copy()
                    gid0 = gpu_ids[0]
                    use_vk_single = (args.engine == "eevee" and bool(eevee_vk_cfgs) and gid0 in eevee_vk_cfgs)
                    if use_vk_single:
                        g_cmd.extend(eevee_backend_flags)
                        g_env["BLENDER_USER_CONFIG"] = str(eevee_vk_cfgs[gid0])
                        g_env["CUDA_VISIBLE_DEVICES"] = str(gid0)
                    else:
                        if args.engine == "eevee" and eevee_backend_flags:
                            g_cmd.extend(eevee_backend_flags)
                        g_cmd.append("--factory-startup")
                    g_cmd.extend([
                        "--python-exit-code",
                        "1",
                        "--python",
                        str(pip_gen_script),
                        "--",
                        "--engine",
                        args.engine,
                        "--samples",
                        str(target_pip_samples),
                        "--scale",
                        str(args.res_scale),
                        "--look",
                        str(args.look),
                        "--variant",
                        str(args.variant),
                        "--gpu-index",
                        str(gid0),
                        "--out-dir",
                        str(local_pips),
                    ])
                    g_res = subprocess.run(g_cmd, env=g_env, check=False)
                    if g_res.returncode != 0:
                        raise RuntimeError(f"render_legend_pips.py failed with exit code {g_res.returncode}")

            pip_script = local_scripts / "composite_legend_pips.py"
            marker_file = frames_dir / ".pips_composited.json"
            if (args.overwrite or need_pip_render) and marker_file.exists():
                marker_file.unlink()
            pip_cmd = [
                args.blender_exe,
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(pip_script),
                "--",
                "--frames-dir",
                str(frames_dir),
                "--pips-dir",
                str(local_pips),
                "--variant",
                str(args.variant),
                "--marker-file",
                str(marker_file),
            ]
            if pip_frames_sel is not None:
                print(f"[2b/4] Compositing rotating 3D legend PiP panels for {len(pip_frames_sel)} selected frames...", flush=True)
                pip_cmd.extend(["--frames", ",".join(str(f) for f in pip_frames_sel)])
            else:
                print(f"[2b/4] Compositing rotating 3D legend PiP panels for frames {pip_start}..{pip_end}...", flush=True)
                pip_cmd.extend(["--start", str(pip_start), "--end", str(pip_end)])
            p_res = subprocess.run(pip_cmd, check=False)
            if p_res.returncode != 0:
                raise RuntimeError(f"composite_legend_pips.py failed with exit code {p_res.returncode}")

        # Stage 2c: Pure-NumPy v4.2 Fluorescence, TIRF, Confocal + 3D RL Deconv, OMX Flex SIM & 2D TIRF-SIM (3726..7700)
        import numpy as _np

        fluor_worker = local_scripts / "render_fluor_v4_worker.py"
        model3d_worker = local_scripts / "render_model3d_tile_worker.py"
        model3d_tiles_dir = paths["model3d_tiles_dir"]
        tl_path = local_data / "v4_scene_timeline.json"
        sc_path = local_data / "v4_fluor_scales.json"
        hud_path = local_data / paths["hud_assets_name"]

        need_fluor_stage = (
            any(f >= args.fluor_start for f in req_frames)
            if req_frames is not None
            else (args.end >= args.fluor_start)
        )
        need_hud_gen = False
        if need_fluor_stage:
            if not hud_path.is_file():
                need_hud_gen = True
            else:
                try:
                    with _np.load(hud_path) as _hz:
                        need_hud_gen = "tile0_model3d_rgba" not in _hz.files or "base_3x2_common_rgba" not in _hz.files
                except (OSError, ValueError):
                    need_hud_gen = True

        if need_hud_gen:
            hud_gen_script = local_scripts / "render_fluor_hud_assets.py"
            print(f"[2c/4] Pre-rendering {args.res_canonical} fluorescence HUD & clock atlas -> {hud_path}...", flush=True)
            h_res = subprocess.run(
                [
                    args.blender_exe,
                    "-b",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(hud_gen_script),
                    "--",
                    "--scale",
                    str(args.res_scale),
                    "--out",
                    str(hud_path),
                ],
                check=False,
            )
            if h_res.returncode != 0:
                raise RuntimeError(f"render_fluor_hud_assets.py --scale {args.res_scale} failed with exit code {h_res.returncode}")

        # Stage 2c-0: Pre-render 3D Structural Model Tile 0 frames (f >= 3960) when --tile0-mode model3d
        if need_fluor_stage and args.tile0_mode == "model3d":
            def _m3d_anchor(f_idx: int) -> int:
                if f_idx < 4251:
                    return f_idx
                for w0, w1 in MODALITY_BUCKET_WINDOWS:
                    if w0 <= f_idx <= w1:
                        return w0 + ((f_idx - w0) // 6) * 6
                return f_idx

            if req_frames is not None:
                model3d_frames = sorted({_m3d_anchor(f) for f in req_frames if f >= 3960})
            else:
                m3d_cont = list(range(max(args.start, 3960), min(args.end, 4250) + 1)) if args.end >= 3960 else []
                b_s = max(args.start, 4251)
                m3d_buck = (
                    [
                        b0
                        for w0, w1 in MODALITY_BUCKET_WINDOWS
                        for b0 in range(w0, w1 + 1, 6)
                        if min(w1, b0 + 5) >= b_s and b0 <= args.end
                    ]
                    if args.end >= 4251
                    else []
                )
                model3d_frames = sorted(set(m3d_cont) | set(m3d_buck))

            if model3d_frames:
                m3d_samples = 32 if args.res_scale == 1 else 48
                m3d_w, m3d_h = args.res_w // 3, args.res_h // 2

                def _model3d_list_cmd(wid: int, w_frames: list[int]):
                    cmd = [
                        args.blender_exe,
                        "-b",
                        "--factory-startup",
                        "--python-exit-code",
                        "1",
                        "--python",
                        str(model3d_worker),
                        "--",
                        "--blend",
                        str(local_blend),
                        "--timeline",
                        str(tl_path),
                        "--out-dir",
                        str(model3d_tiles_dir),
                        "--tile-w",
                        str(m3d_w),
                        "--tile-h",
                        str(m3d_h),
                        "--samples",
                        str(m3d_samples),
                        "--frames",
                        ",".join(str(f) for f in w_frames),
                    ]
                    if args.overwrite:
                        cmd.append("--overwrite")
                    return cmd

                _run_frame_list_batch(
                    "MODEL3D_TILE0",
                    model3d_frames,
                    _model3d_list_cmd,
                    model3d_tiles_dir,
                    workers_override=cycles_workers,
                    env_fn=plain_gpu_env_fn,
                    tag_fn=plain_gpu_tag_fn,
                )

        def _fluor_base_cmd() -> list[str]:
            cmd = [
                args.blender_exe,
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(fluor_worker),
                "--",
                "--out-dir",
                str(frames_dir),
                "--eevee-dir",
                str(eevee_trans_dir),
                "--timeline",
                str(tl_path),
                "--scales",
                str(sc_path),
                "--hud-assets",
                str(hud_path),
                "--res-w",
                str(args.res_w),
                "--res-h",
                str(args.res_h),
            ]
            if args.tile0_mode == "model3d":
                cmd.extend(["--model3d-dir", str(model3d_tiles_dir)])
            if args.overwrite:
                cmd.append("--overwrite")
            return cmd

        def _fluor_cmd(wid: int, ws: int, we: int):
            return _fluor_base_cmd() + ["--start", str(ws), "--end", str(we)]

        def _fluor_list_cmd(wid: int, w_frames: list[int]):
            return _fluor_base_cmd() + ["--frames", ",".join(str(f) for f in w_frames)]

        if req_frames is not None:
            fluor_frames_sel = [f for f in req_frames if f >= args.fluor_start]
            if fluor_frames_sel:
                _run_frame_list_batch(
                    "FLUOR_V4_FRAMES",
                    fluor_frames_sel,
                    _fluor_list_cmd,
                    frames_dir,
                    env=blas_env,
                    workers_override=fluor_workers,
                )
        else:
            # 2c-i: Continuous 30 fps segment (3726..4250: Large-Cell PSF -> 3x2 shrink -> 6-panel WF PSF + pixelation ramp)
            cont_start = max(args.start, args.fluor_start)
            cont_end = min(args.end, 4250)
            if cont_end >= cont_start:
                _run_worker_batch(
                    "FLUOR_V4_30FPS",
                    cont_start,
                    cont_end,
                    _fluor_cmd,
                    frames_dir,
                    env=blas_env,
                    workers_override=fluor_workers,
                )

            # 2c-ii: 1 Hz bucketed microscopy modalities (4251..7700) sharded on exact 6-frame boundaries
            buck_start = max(args.start, 4251)
            buck_end = args.end
            if buck_end >= buck_start:
                all_buckets = [
                    (b0, min(w1, b0 + 5))
                    for w0, w1 in MODALITY_BUCKET_WINDOWS
                    for b0 in range(w0, w1 + 1, 6)
                ]
                sel_buckets = [(b0, b1) for (b0, b1) in all_buckets if b1 >= buck_start and b0 <= buck_end]
                _run_bucket_batch(
                    "FLUOR_V4_1HZ",
                    sel_buckets,
                    buck_start,
                    buck_end,
                    _fluor_cmd,
                    env=blas_env,
                    workers_override=fluor_workers,
                )

        if req_frames is not None and paths["subdir_rel"] is not None and len(req_frames) <= 200:
            wsl_frames_dir = wsl_out_dir / "frames"
            wsl_frames_dir.mkdir(parents=True, exist_ok=True)
            for f in req_frames:
                src_p = frames_dir / f"frame_{f:05d}.png"
                if src_p.is_file():
                    shutil.copy2(src_p, wsl_frames_dir / src_p.name)
            print(f"[2d/4] Copied {len(req_frames)} selected PNGs -> {wsl_frames_dir}", flush=True)

    explicit_enc = args.encode_start is not None or args.encode_end is not None
    skip_encode_effective = args.skip_encode or (req_frames is not None and not explicit_enc and not args.encode_only)

    if not skip_encode_effective:
        enc_start = args.encode_start if args.encode_start is not None else (
            args.start if args.variant == "short" else (1 if (frames_dir / "frame_00001.png").exists() else args.start)
        )
        enc_end = args.encode_end if args.encode_end is not None else args.end
        n_enc_frames = enc_end - enc_start + 1

        print(f"[3/4] Encoding PNG sequence ({enc_start}..{enc_end} = {n_enc_frames} f) -> {local_mp4}...", flush=True)
        enc_script = local_scripts / "encode_pngs_to_mp4.py"
        enc = subprocess.run(
            [
                args.blender_exe,
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(enc_script),
                "--",
                str(frames_dir),
                str(local_mp4),
                str(enc_start),
                str(enc_end),
                str(args.fps),
            ],
            check=False,
        )
        if enc.returncode != 0:
            raise RuntimeError(f"encode_pngs_to_mp4.py failed with exit code {enc.returncode}")

        wsl_out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[4/4] Copying {local_mp4} -> {wsl_mp4} & verifying MP4 binary atoms...", flush=True)
        shutil.copy2(local_mp4, wsl_mp4)
        ver_script = local_scripts / "verify_mp4.py"
        ver = subprocess.run(
            [
                args.blender_exe,
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(ver_script),
                "--",
                str(wsl_mp4),
                "--frames",
                str(n_enc_frames),
                "--fps",
                str(args.fps),
                "--width",
                str(args.res_w),
                "--height",
                str(args.res_h),
            ],
            check=False,
        )
        if ver.returncode != 0:
            raise RuntimeError(f"verify_mp4.py failed with exit code {ver.returncode}")
        print(f"DONE! Validated output movie: {wsl_mp4}", flush=True)
    else:
        reason = "--skip-encode" if args.skip_encode else "discontinuous --frames run"
        print(f"Skipped MP4 encoding ({reason}). PNGs available in: {frames_dir}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
