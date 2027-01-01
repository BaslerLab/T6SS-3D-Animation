# Developed with Google Antigravity by Marek Basler -- Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
r"""Overnight batch orchestrator: syncs source .blend once and renders all 14 movies (7 presets x 1080p/4K).

Execution order (1080p first, then 4K; fastest preset to highest preset):
  1.  1080p EEVEE             -> renders/movie_1080p_EEVEE/T6SS_Vibrio_1080p_EEVEE.mp4
  2.  1080p EEVEE_HQ          -> renders/movie_1080p_EEVEE_HQ/T6SS_Vibrio_1080p_EEVEE_HQ.mp4
  3.  1080p EEVEE_Cinema      -> renders/movie_1080p_EEVEE_Cinema/T6SS_Vibrio_1080p_EEVEE_Cinema.mp4
  4.  1080p EEVEE_CinemaUltra -> renders/movie_1080p_EEVEE_CinemaUltra/T6SS_Vibrio_1080p_EEVEE_CinemaUltra.mp4
  5.  1080p RTLow             -> renders/movie_1080p_RTLow/T6SS_Vibrio_1080p_RTLow.mp4
  6.  1080p RTMed             -> renders/movie_1080p_RTMed/T6SS_Vibrio_1080p_RTMed.mp4
  7.  1080p RTHigh            -> renders/movie_1080p_RTHigh/T6SS_Vibrio_1080p_RTHigh.mp4
  8.  4K    EEVEE             -> renders/movie_4k_EEVEE/T6SS_Vibrio_4k_EEVEE.mp4
  9.  4K    EEVEE_HQ          -> renders/movie_4k_EEVEE_HQ/T6SS_Vibrio_4k_EEVEE_HQ.mp4
  10. 4K    EEVEE_Cinema      -> renders/movie_4k_EEVEE_Cinema/T6SS_Vibrio_4k_EEVEE_Cinema.mp4
  11. 4K    EEVEE_CinemaUltra -> renders/movie_4k_EEVEE_CinemaUltra/T6SS_Vibrio_4k_EEVEE_CinemaUltra.mp4
  12. 4K    RTLow             -> renders/movie_4k_RTLow/T6SS_Vibrio_4k_RTLow.mp4
  13. 4K    RTMed             -> renders/movie_4k_RTMed/T6SS_Vibrio_4k_RTMed.mp4
  14. 4K    RTHigh            -> renders/movie_4k_RTHigh/T6SS_Vibrio_4k_RTHigh.mp4

Designed to be launched via Blender embedded Python (no .ps1 signing needed on Windows):
    & "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --factory-startup --python-exit-code 1 --python "\\wsl.localhost\Ubuntu\<path-to-T6SS-3D-Animation>\scripts\render_overnight_all.py" --
"""

import argparse
import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time


JOBS: tuple[tuple[str, str, str, str], ...] = (
    ("1080p", "EEVEE", "movie_1080p_EEVEE", "T6SS_Vibrio_1080p_EEVEE.mp4"),
    ("1080p", "EEVEE_HQ", "movie_1080p_EEVEE_HQ", "T6SS_Vibrio_1080p_EEVEE_HQ.mp4"),
    ("1080p", "EEVEE_Cinema", "movie_1080p_EEVEE_Cinema", "T6SS_Vibrio_1080p_EEVEE_Cinema.mp4"),
    ("1080p", "EEVEE_CinemaUltra", "movie_1080p_EEVEE_CinemaUltra", "T6SS_Vibrio_1080p_EEVEE_CinemaUltra.mp4"),
    ("1080p", "RTLow", "movie_1080p_RTLow", "T6SS_Vibrio_1080p_RTLow.mp4"),
    ("1080p", "RTMed", "movie_1080p_RTMed", "T6SS_Vibrio_1080p_RTMed.mp4"),
    ("1080p", "RTHigh", "movie_1080p_RTHigh", "T6SS_Vibrio_1080p_RTHigh.mp4"),
    ("4k", "EEVEE", "movie_4k_EEVEE", "T6SS_Vibrio_4k_EEVEE.mp4"),
    ("4k", "EEVEE_HQ", "movie_4k_EEVEE_HQ", "T6SS_Vibrio_4k_EEVEE_HQ.mp4"),
    ("4k", "EEVEE_Cinema", "movie_4k_EEVEE_Cinema", "T6SS_Vibrio_4k_EEVEE_Cinema.mp4"),
    ("4k", "EEVEE_CinemaUltra", "movie_4k_EEVEE_CinemaUltra", "T6SS_Vibrio_4k_EEVEE_CinemaUltra.mp4"),
    ("4k", "RTLow", "movie_4k_RTLow", "T6SS_Vibrio_4k_RTLow.mp4"),
    ("4k", "RTMed", "movie_4k_RTMed", "T6SS_Vibrio_4k_RTMed.mp4"),
    ("4k", "RTHigh", "movie_4k_RTHigh", "T6SS_Vibrio_4k_RTHigh.mp4"),
)

_BLENDER_WRAPPER_FLAGS = frozenset(
    ("-b", "--background", "--python", "--factory-startup", "--python-exit-code")
)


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


def _detect_gpu_ids(gpus_spec: str = "auto") -> list[int]:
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
    return [0]


def _extract_cli_argv(raw_argv: list[str]) -> list[str]:
    if "--" in raw_argv:
        return raw_argv[raw_argv.index("--") + 1 :]
    if any(tok in _BLENDER_WRAPPER_FLAGS for tok in raw_argv):
        return []
    return list(raw_argv)


def _job_tag(res: str, preset: str) -> str:
    return f"{res}_{preset}"


def _filter_jobs(only_spec: str) -> list[tuple[str, str, str, str]]:
    if not only_spec.strip():
        return list(JOBS)
    by_lower = {_job_tag(res, preset).lower(): (res, preset, sub, vid) for (res, preset, sub, vid) in JOBS}
    selected: list[tuple[str, str, str, str]] = []
    seen: set[str] = set()
    for raw_tok in only_spec.split(","):
        tok = raw_tok.strip().lower()
        if not tok:
            continue
        if tok not in by_lower:
            valid = ", ".join(_job_tag(r, p) for (r, p, _, _) in JOBS)
            raise ValueError(f"Unknown job tag '{raw_tok.strip()}' in --only. Valid tags: {valid}")
        if tok not in seen:
            seen.add(tok)
            selected.append(by_lower[tok])
    if not selected:
        raise ValueError("--only was provided but contained no valid job tags")
    return selected


def parse_args(argv: list[str]) -> argparse.Namespace:
    cli_argv = _extract_cli_argv(argv)
    parser = argparse.ArgumentParser(
        description="Overnight runner: sync source .blend once and render/encode all 7 presets in 1080p then 4K (14 jobs)."
    )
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
        help="Parallel Blender GPU workers for EEVEE/EEVEE_HQ stages (default: --workers)",
    )
    parser.add_argument(
        "--cycles-workers",
        type=int,
        default=None,
        help="Parallel Blender GPU workers for Cycles stage (default: 2*GPUs on multi-GPU, else min(eevee-workers, 2))",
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
        help="Multi-GPU assignment forwarded to render_parallel.py: 'pin' or 'all' (default: pin)",
    )
    parser.add_argument(
        "--cycles-schedule",
        choices=("interleaved", "contiguous"),
        default="interleaved",
        help="Cycles frame distribution forwarded to render_parallel.py (default: interleaved)",
    )
    parser.add_argument(
        "--fluor-workers",
        type=int,
        default=None,
        help="Parallel pure-NumPy CPU workers for Stage 2c fluorescence 3726..7700 (default: --workers)",
    )
    parser.add_argument(
        "--variant",
        choices=("full", "short"),
        default="full",
        help="Animation variant: 'full' (default 1..7700) or 'short' (flagellum-free, default 765..7700)",
    )
    parser.add_argument("--start", type=int, default=None, help="First frame to render (default: 1 full / 765 short)")
    parser.add_argument("--end", type=int, default=7700, help="Last frame to render (default: 7700)")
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
    parser.add_argument(
        "--skip-sync",
        action="store_true",
        help="Skip initial T6SS_Animation.blend sync (scripts and small assets still sync per job)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Force re-rendering existing PNGs and overwriting already verified MP4s",
    )
    parser.add_argument(
        "--cleanup-pngs",
        action="store_true",
        help="Opt-in: after each job's MP4 is verified in WSL2 renders/, delete its local NVMe frames/ & eevee_transition/",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=5.0,
        help="Abort cleanly before starting a job if free space on --local-dir is below this GiB threshold (default: 5.0)",
    )
    parser.add_argument(
        "--only",
        default="",
        help="Optional comma-separated job filter (e.g. '1080p_EEVEE_Cinema,1080p_RTHigh'; default: all 14 jobs)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate paths, print sync plan and all job commands, and exit without copying or rendering",
    )
    args = parser.parse_args(cli_argv)
    if args.start is None:
        args.start = 765 if args.variant == "short" else 1
    if args.local_dir is None:
        if os.name == "nt":
            args.local_dir = r"C:\Temp\T6SS_Render_Short" if args.variant == "short" else r"C:\Temp\T6SS_Render"
        else:
            args.local_dir = "/tmp/T6SS_Render_Short" if args.variant == "short" else "/tmp/T6SS_Render"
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
    if args.start < 1 or args.end < args.start:
        raise ValueError(f"Invalid frame range {args.start}..{args.end}")
    if args.fps < 1:
        raise ValueError(f"--fps must be >= 1, got {args.fps}")
    if args.min_free_gb < 0.0:
        raise ValueError(f"--min-free-gb must be >= 0, got {args.min_free_gb}")
    args.jobs = _filter_jobs(args.only)
    return args


def _set_windows_keep_awake(enable: bool) -> bool:
    """Prevent Windows idle sleep while overnight batch runs (no-op off Windows)."""
    if os.name != "nt":
        return False
    es_continuous = 0x80000000
    es_system_required = 0x00000001
    flags = (es_continuous | es_system_required) if enable else es_continuous
    try:
        res = ctypes.windll.kernel32.SetThreadExecutionState(flags)
        return bool(res)
    except Exception:
        return False


def _format_cmd(cmd: list[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(cmd)
    return shlex.join(cmd)


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {secs:02d}s"
    if mins > 0:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


def _get_free_gb(target: Path) -> float | None:
    try:
        candidates = [target] + list(target.parents)
        for p in candidates:
            if p.exists():
                usage = shutil.disk_usage(p)
                return float(usage.free) / float(1024 ** 3)
    except OSError:
        return None
    return None


def _dir_size_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    total = 0
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                pass
    return total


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


def sync_blend_once(wsl_dir: Path, local_dir: Path, variant: str = "full") -> dict:
    """Copy source .blend once to local NVMe, verify exact byte size, and stage ready 1080p EEVEE PiPs."""
    src_blend = wsl_dir / "T6SS_Animation.blend"
    if variant == "short":
        cand_short = wsl_dir / "animations" / "short" / "T6SS_Animation_Short.blend"
        if not cand_short.is_file():
            raise FileNotFoundError(
                f"Short blend not found at {cand_short}. Build it first with: pixi run build-short"
            )
        src_blend = cand_short
    dst_blend = local_dir / "T6SS_Animation.blend"
    if not src_blend.is_file():
        raise FileNotFoundError(f"Source .blend not found: {src_blend}")

    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / "data").mkdir(parents=True, exist_ok=True)

    src_size = src_blend.stat().st_size
    print(
        f"[SYNC] Copying {src_blend} ({src_size / (1024 ** 3):.2f} GiB) -> {dst_blend}...",
        flush=True,
    )
    t0 = time.monotonic()
    with open(src_blend, "rb") as f_src, open(dst_blend, "wb") as f_dst:
        shutil.copyfileobj(f_src, f_dst, length=16 * 1024 * 1024)
    dst_size = dst_blend.stat().st_size
    if dst_size != src_size:
        raise RuntimeError(
            f"Synced .blend size mismatch! source={src_size} bytes vs local={dst_size} bytes ({dst_blend})"
        )
    elapsed = time.monotonic() - t0
    print(f"[SYNC] Verified exact byte match ({dst_size} bytes) in {elapsed:.1f}s.", flush=True)

    src_cache = wsl_dir / "T6SS_SimCache"
    local_cache = local_dir / "T6SS_SimCache"
    if src_cache.is_dir():
        print(f"[SYNC] Mirroring external T6SS_SimCache -> {local_cache}...", flush=True)
        _sync_dir(src_cache, local_cache)
    elif local_cache.exists():
        print(f"[SYNC] Removing obsolete local T6SS_SimCache ({local_cache})...", flush=True)
        if os.name == "nt":
            subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", str(local_cache)], check=False)
        else:
            shutil.rmtree(local_cache, ignore_errors=True)

    pips_synced = False
    src_pips_eevee = wsl_dir / "data" / "legend_pips_eevee"
    manifest_p = src_pips_eevee / "manifest.json"
    if src_pips_eevee.is_dir() and manifest_p.is_file():
        try:
            man = json.loads(manifest_p.read_text(encoding="utf-8"))
            if int(man.get("schema_version", -1)) == 4:
                dst_pips_eevee = local_dir / "data" / "legend_pips_eevee"
                print(f"[SYNC] Mirroring ready 1080p EEVEE PiPs (schema v4) -> {dst_pips_eevee}...", flush=True)
                _sync_dir(src_pips_eevee, dst_pips_eevee)
                pips_synced = True
        except (OSError, ValueError, TypeError):
            pips_synced = False

    return {
        "blend_bytes": dst_size,
        "elapsed_s": round(elapsed, 2),
        "pips_eevee_synced": pips_synced,
    }


def _is_verified_existing_mp4(
    wsl_mp4: Path,
    expected_frames: int,
    fps: int,
    res: str,
    wsl_dir: Path,
) -> tuple[bool, str]:
    if not wsl_mp4.is_file():
        return False, "not present"
    try:
        sz = wsl_mp4.stat().st_size
    except OSError as exc:
        return False, str(exc)
    if sz <= 1_000_000:
        return False, f"too small ({sz} bytes)"

    exp_w, exp_h = (3840, 2160) if res == "4k" else (1920, 1080)
    scripts_candidates = [str(wsl_dir / "scripts"), str(Path(__file__).resolve().parent)]
    for sc in scripts_candidates:
        if sc not in sys.path:
            sys.path.insert(0, sc)
    try:
        import verify_mp4 as vmp4

        info = vmp4.verify_mp4(
            str(wsl_mp4),
            expected_frames=expected_frames,
            fps=fps,
            expected_width=exp_w,
            expected_height=exp_h,
        )
        return True, f"{info['size_mb']:.2f} MB, {info.get('stsz_samples')} frames"
    except Exception as exc:
        return False, str(exc)


def _resolve_variant_job(
    args: argparse.Namespace,
    wsl_dir: Path,
    subdir: str,
    video_name: str,
) -> tuple[Path, str, str]:
    if args.variant == "short":
        video_name = video_name.replace("T6SS_Vibrio_", "T6SS_Vibrio_Short_")
        short_dir = wsl_dir / "animations" / "short"
        if short_dir.is_dir():
            return short_dir / "renders", subdir, video_name
        subdir = f"short_{subdir}" if not subdir.startswith("short_") else subdir
    return wsl_dir / "renders", subdir, video_name


def build_job_command(
    args: argparse.Namespace,
    res: str,
    preset: str,
    subdir: str,
    video_name: str,
) -> tuple[list[str], list[str]]:
    wsl_dir = Path(args.wsl_dir)
    _, subdir, video_name = _resolve_variant_job(args, wsl_dir, subdir, video_name)
    rp_script = wsl_dir / "scripts" / "render_parallel.py"
    parallel_args: list[str] = [
        "--variant",
        args.variant,
        "--preset",
        preset,
        "--res",
        res,
        "--subdir",
        subdir,
        "--video-name",
        video_name,
        "--start",
        str(args.start),
        "--end",
        str(args.end),
        "--fps",
        str(args.fps),
        "--workers",
        str(args.workers),
        "--gpus",
        args.gpus,
        "--gpu-strategy",
        args.gpu_strategy,
        "--cycles-schedule",
        args.cycles_schedule,
        "--wsl-dir",
        args.wsl_dir,
        "--local-dir",
        args.local_dir,
        "--blender-exe",
        args.blender_exe,
        "--skip-sync",
    ]
    if args.eevee_workers is not None:
        parallel_args.extend(["--eevee-workers", str(args.eevee_workers)])
    if args.cycles_workers is not None:
        parallel_args.extend(["--cycles-workers", str(args.cycles_workers)])
    if args.fluor_workers is not None:
        parallel_args.extend(["--fluor-workers", str(args.fluor_workers)])
    if args.overwrite:
        parallel_args.append("--overwrite")

    full_cmd = [
        args.blender_exe,
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(rp_script),
        "--",
    ] + parallel_args
    return full_cmd, parallel_args


def _print_summary_table(results: list[dict], total_elapsed_s: float) -> None:
    print("", flush=True)
    print("=" * 102, flush=True)
    print(f"OVERNIGHT BATCH SUMMARY (Total wall time: {_format_duration(total_elapsed_s)})", flush=True)
    print("=" * 102, flush=True)
    print(f"{'#':>2}  {'Job':<16} {'Status':<14} {'Time':>10} {'MP4 Size':>10}  {'Output Path'}", flush=True)
    print("-" * 102, flush=True)
    for idx, row in enumerate(results, 1):
        sz_str = f"{row['mp4_mb']:.1f} MB" if row.get("mp4_mb") is not None else "-"
        t_str = _format_duration(row.get("elapsed_s", 0.0))
        print(
            f"{idx:>2}  {row['tag']:<16} {row['status']:<14} {t_str:>10} {sz_str:>10}  {row['wsl_mp4']}",
            flush=True,
        )
    print("=" * 102, flush=True)


def main() -> int:
    args = parse_args(sys.argv[1:])
    wsl_dir = Path(args.wsl_dir)
    local_dir = Path(args.local_dir)
    rp_script = wsl_dir / "scripts" / "render_parallel.py"

    if not os.path.exists(args.blender_exe):
        raise FileNotFoundError(f"Blender executable not found at: {args.blender_exe}")
    if not rp_script.is_file():
        raise FileNotFoundError(f"render_parallel.py not found at: {rp_script}")
    src_blend_chk = wsl_dir / "T6SS_Animation.blend"
    if args.variant == "short":
        cand_short = wsl_dir / "animations" / "short" / "T6SS_Animation_Short.blend"
        if not args.skip_sync and not cand_short.is_file():
            raise FileNotFoundError(
                f"Short blend not found at {cand_short}. Build it first with: pixi run build-short"
            )
        src_blend_chk = cand_short
    if not args.skip_sync and not src_blend_chk.is_file():
        raise FileNotFoundError(f"Source blend not found at: {src_blend_chk}")

    expected_frames = args.end - args.start + 1
    batch_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    free_gb = _get_free_gb(local_dir)
    free_str = f"{free_gb:.1f} GiB" if free_gb is not None else "unknown"

    print(
        f"[OVERNIGHT] Jobs={len(args.jobs)} | Frames={args.start}..{args.end} ({expected_frames}f @ {args.fps} fps) | "
        f"Workers=EEVEE:{args.eevee_workers_eff}/Cycles:{args.cycles_workers_eff}/Fluor:{args.fluor_workers_eff} | "
        f"GPUs={args.gpu_ids} ({args.gpu_strategy}, {args.cycles_schedule}) | "
        f"SkipSync={args.skip_sync} | Overwrite={args.overwrite} | CleanupPNGs={args.cleanup_pngs}",
        flush=True,
    )
    print(f"[OVERNIGHT] Source WSL2={wsl_dir} | Local NVMe={local_dir} (free={free_str})", flush=True)

    if args.dry_run:
        print("", flush=True)
        step0_blend = "T6SS_Animation_Short.blend" if args.variant == "short" else "T6SS_Animation.blend"
        print(f"[DRY-RUN] Step 0 (Initial Sync): {'SKIP (--skip-sync)' if args.skip_sync else f'SYNC {step0_blend} once + verify byte size + mirror ready 1080p EEVEE PiPs'}", flush=True)
        for idx, (res, preset, subdir, video_name) in enumerate(args.jobs, 1):
            full_cmd, _ = build_job_command(args, res, preset, subdir, video_name)
            job_renders_root, job_subdir, job_video_name = _resolve_variant_job(args, wsl_dir, subdir, video_name)
            wsl_mp4 = job_renders_root / job_subdir / job_video_name
            print(f"[DRY-RUN] Job {idx}/{len(args.jobs)} [{_job_tag(res, preset)}] -> {wsl_mp4}", flush=True)
            print(f"          {_format_cmd(full_cmd)}", flush=True)
        print("[DRY-RUN] Validation complete; no files copied or rendered.", flush=True)
        return 0

    log_dir = local_dir / "overnight_logs" / batch_ts
    log_dir.mkdir(parents=True, exist_ok=True)
    short_dir = wsl_dir / "animations" / "short"
    renders_root = (short_dir / "renders") if (args.variant == "short" and short_dir.is_dir()) else (wsl_dir / "renders")
    renders_root.mkdir(parents=True, exist_ok=True)

    batch_t0 = time.monotonic()
    sync_info: dict | None = None
    results: list[dict] = []
    any_failed = False

    keep_awake_ok = _set_windows_keep_awake(True)
    if os.name == "nt":
        print(f"[OVERNIGHT] Windows keep-awake guard: {'ACTIVE' if keep_awake_ok else 'unavailable'}", flush=True)
    print(f"[OVERNIGHT] Batch logs directory: {log_dir}", flush=True)

    try:
        if not args.skip_sync:
            sync_info = sync_blend_once(wsl_dir, local_dir, variant=args.variant)
        else:
            local_blend = local_dir / "T6SS_Animation.blend"
            if not local_blend.is_file():
                raise FileNotFoundError(
                    f"--skip-sync was requested but staged .blend is missing at {local_blend}"
                )
            print(f"[SYNC] Skipped initial .blend sync (--skip-sync); using {local_blend}", flush=True)

        for idx, (res, preset, subdir, video_name) in enumerate(args.jobs, 1):
            tag = _job_tag(res, preset)
            job_renders_root, job_subdir, job_video_name = _resolve_variant_job(args, wsl_dir, subdir, video_name)
            wsl_mp4 = job_renders_root / job_subdir / job_video_name
            run_local_dir = local_dir / "runs" / job_subdir
            job_t0 = time.monotonic()

            if not args.overwrite:
                ok_prev, detail = _is_verified_existing_mp4(wsl_mp4, expected_frames, args.fps, res, wsl_dir)
                if ok_prev:
                    sz_mb = round(wsl_mp4.stat().st_size / (1024.0 * 1024.0), 2)
                    print(
                        f"\n[JOB {idx}/{len(args.jobs)}] {tag}: SKIP (verified existing MP4: {detail}) -> {wsl_mp4}",
                        flush=True,
                    )
                    results.append(
                        {
                            "index": idx,
                            "tag": tag,
                            "res": res,
                            "preset": preset,
                            "subdir": subdir,
                            "status": "SKIP",
                            "exit_code": 0,
                            "elapsed_s": 0.0,
                            "mp4_mb": sz_mb,
                            "wsl_mp4": str(wsl_mp4),
                            "log_path": None,
                        }
                    )
                    continue

            cur_free = _get_free_gb(local_dir)
            if cur_free is not None:
                warn_floor = 60.0 if res == "4k" else 20.0
                print(
                    f"\n[JOB {idx}/{len(args.jobs)}] {tag}: Starting -> {wsl_mp4} (local NVMe free={cur_free:.1f} GiB)",
                    flush=True,
                )
                if cur_free < args.min_free_gb:
                    msg = (
                        f"Free disk space {cur_free:.2f} GiB < --min-free-gb {args.min_free_gb:.2f} GiB; "
                        "aborting remaining jobs cleanly."
                    )
                    print(f"[JOB {idx}/{len(args.jobs)}] {tag}: ABORT - {msg}", flush=True)
                    any_failed = True
                    results.append(
                        {
                            "index": idx,
                            "tag": tag,
                            "res": res,
                            "preset": preset,
                            "subdir": subdir,
                            "status": "ABORT_DISK",
                            "exit_code": 2,
                            "elapsed_s": 0.0,
                            "mp4_mb": None,
                            "wsl_mp4": str(wsl_mp4),
                            "log_path": None,
                            "error": msg,
                        }
                    )
                    break
                if cur_free < warn_floor:
                    print(
                        f"    [WARN] Low NVMe headroom ({cur_free:.1f} GiB < recommended {warn_floor:.0f} GiB for {res}).",
                        flush=True,
                    )
            else:
                print(f"\n[JOB {idx}/{len(args.jobs)}] {tag}: Starting -> {wsl_mp4}", flush=True)

            full_cmd, _ = build_job_command(args, res, preset, subdir, video_name)
            log_path = log_dir / f"{idx:02d}_{subdir}.log"
            rc = 1
            err_msg = None
            try:
                proc = subprocess.Popen(
                    full_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
                with open(log_path, "w", encoding="utf-8", errors="replace") as log_fh:
                    log_fh.write(f"# Job {idx}/{len(args.jobs)}: {tag}\n")
                    log_fh.write(f"# Command: {_format_cmd(full_cmd)}\n\n")
                    log_fh.flush()
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        sys.stdout.write(f"    {line}")
                        sys.stdout.flush()
                        log_fh.write(line)
                        log_fh.flush()
                rc = proc.wait()
            except Exception as exc:
                err_msg = str(exc)
                rc = 1

            elapsed = time.monotonic() - job_t0
            mp4_mb = (
                round(wsl_mp4.stat().st_size / (1024.0 * 1024.0), 2)
                if wsl_mp4.is_file()
                else None
            )

            if rc == 0:
                status = "OK"
                print(
                    f"[JOB {idx}/{len(args.jobs)}] {tag}: DONE in {_format_duration(elapsed)} "
                    f"({mp4_mb:.1f} MB) -> {wsl_mp4}" if mp4_mb is not None else
                    f"[JOB {idx}/{len(args.jobs)}] {tag}: DONE in {_format_duration(elapsed)}",
                    flush=True,
                )
                if args.cleanup_pngs and wsl_mp4.is_file() and wsl_mp4.stat().st_size > 1_000_000:
                    freed = 0
                    for sub_clean in ("frames", "eevee_transition"):
                        clean_path = run_local_dir / sub_clean
                        if clean_path.exists():
                            freed += _dir_size_bytes(clean_path)
                            shutil.rmtree(clean_path, ignore_errors=True)
                    print(
                        f"    [--cleanup-pngs] Freed {freed / (1024 ** 3):.2f} GiB temporary PNGs from {run_local_dir}",
                        flush=True,
                    )
            else:
                any_failed = True
                status = "FAIL"
                if err_msg is None:
                    err_msg = f"exit code {rc} (see {log_path})"
                print(
                    f"[JOB {idx}/{len(args.jobs)}] {tag}: FAILED after {_format_duration(elapsed)}: {err_msg}",
                    flush=True,
                )

            results.append(
                {
                    "index": idx,
                    "tag": tag,
                    "res": res,
                    "preset": preset,
                    "subdir": subdir,
                    "status": status,
                    "exit_code": rc,
                    "elapsed_s": round(elapsed, 2),
                    "mp4_mb": mp4_mb,
                    "wsl_mp4": str(wsl_mp4),
                    "log_path": str(log_path),
                    **({"error": err_msg} if err_msg else {}),
                }
            )
    finally:
        _set_windows_keep_awake(False)

    total_elapsed = time.monotonic() - batch_t0
    _print_summary_table(results, total_elapsed)

    payload = {
        "timestamp": batch_ts,
        "total_elapsed_s": round(total_elapsed, 2),
        "sync": sync_info,
        "workers": {
            "eevee": args.eevee_workers_eff,
            "cycles": args.cycles_workers_eff,
            "fluor": args.fluor_workers_eff,
        },
        "gpus": args.gpu_ids,
        "gpu_strategy": args.gpu_strategy,
        "cycles_schedule": args.cycles_schedule,
        "cleanup_pngs": bool(args.cleanup_pngs),
        "overwrite": bool(args.overwrite),
        "frames": [args.start, args.end],
        "fps": args.fps,
        "results": results,
    }
    summary_local = log_dir / "summary.json"
    summary_wsl = renders_root / f"overnight_summary_{batch_ts}.json"
    summary_local.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    summary_wsl.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OVERNIGHT] Saved summary: {summary_wsl}", flush=True)

    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
