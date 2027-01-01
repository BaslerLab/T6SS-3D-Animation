# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Synthesize realistic, music-free 48 kHz stereo SFX soundtracks for T6SS_NewYear_2027.

Generates three distinct T6SS "loading-up" + outdoor pyrotechnic variants synced to
SITE_CONFIGS, FPS, and TOTAL_FRAMES from scripts/build_newyear_2027.py:
  - v1: Mechanical crossbow ratchet assembly + crisp outdoor pyrotechnics
  - v2: Hydraulic/pneumatic pressurization + heavy big-caliber shells & rolling thunder
  - v3: Precision coil-winding assembly + lively sputtering tails & rich dragon-egg crackles

Usage:
    python generate_newyear_audio.py [--variant v1|v2|v3|all] [--out-dir <dir>]
"""

from __future__ import annotations

import argparse
import ast
import math
import sys
import wave
from pathlib import Path

import numpy as np

SR = 48000
NY_DIR = Path(__file__).resolve().parent
BUILD_SCRIPT = NY_DIR / "build_newyear_2027.py"
CANDIDATES_DIR = NY_DIR / "data" / "soundtrack_candidates"

DEFAULT_FPS = 30
DEFAULT_TOTAL_FRAMES = 750
DEFAULT_SITE_CONFIGS = [
    (0, -800.0, 95.0, 1, 10, 78, 162, 36, 355, (-1760.0, -35.0, 1950.0), "#00E8FF"),
    (8, +595.0, 96.0, 1, 20, 88, 170, 37, 362, (+1080.0, -25.0, 2030.0), "#FF1020"),
    (2, -395.0, 94.5, 1, 16, 74, 178, 36, 368, (-380.0, -20.0, 1910.0), "#FFE600"),
    (9, +800.0, 95.0, 1, 42, 76, 185, 38, 374, (+1760.0, +30.0, 1950.0), "#1855FF"),
    (1, -595.0, 96.5, 1, 26, 86, 192, 37, 380, (-1060.0, +25.0, 2040.0), "#00F048"),
    (7, +395.0, 95.5, 1, 34, 82, 199, 38, 386, (+380.0, +20.0, 1920.0), "#FF00C8"),
    (3, -210.0, 95.0, 2, 30, 86, 341, 36, 503, (-650.0, -25.0, 1340.0), "#FFE600"),
    (5, +70.0, 94.5, 2, 38, 84, 344, 36, 508, (+215.0, -20.0, 1380.0), "#00E8FF"),
    (4, -70.0, 96.5, 2, 46, 90, 348, 37, 513, (-215.0, +20.0, 1380.0), "#FF00C8"),
    (6, +210.0, 96.0, 2, 54, 88, 353, 37, 519, (+650.0, +25.0, 1340.0), "#00F048"),
]

VARIANT_FILENAMES = {
    "v1": "soundtrack_v1_ratchet_pyro.wav",
    "v2": "soundtrack_v2_hydraulic_heavy.wav",
    "v3": "soundtrack_v3_winding_crackle.wav",
}


def _load_timeline_from_build() -> tuple[int, int, list[tuple]]:
    if not BUILD_SCRIPT.is_file():
        return DEFAULT_FPS, DEFAULT_TOTAL_FRAMES, DEFAULT_SITE_CONFIGS
    tree = ast.parse(BUILD_SCRIPT.read_text(encoding="utf-8"), filename=str(BUILD_SCRIPT))
    fps, total_frames, sites = DEFAULT_FPS, DEFAULT_TOTAL_FRAMES, DEFAULT_SITE_CONFIGS
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == "FPS":
                fps = int(ast.literal_eval(node.value))
            elif name == "TOTAL_FRAMES":
                total_frames = int(ast.literal_eval(node.value))
            elif name == "SITE_CONFIGS":
                sites = list(ast.literal_eval(node.value))
    return fps, total_frames, sites


def pan_gains(pan: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.clip(pan, -0.82, 0.82)
    theta = (p + 1.0) * (0.25 * math.pi)
    return np.cos(theta), np.sin(theta)


def add_mono_panned(buf: np.ndarray, t0: float, mono: np.ndarray, pan: float = 0.0, gain: float = 1.0) -> None:
    i0 = int(round(t0 * SR))
    if i0 >= buf.shape[0] or len(mono) == 0:
        return
    src_start = max(0, -i0)
    dst_start = max(0, i0)
    n_copy = min(len(mono) - src_start, buf.shape[0] - dst_start)
    if n_copy <= 0:
        return
    gl, gr = pan_gains(pan)
    seg = mono[src_start : src_start + n_copy] * gain
    buf[dst_start : dst_start + n_copy, 0] += seg * gl
    buf[dst_start : dst_start + n_copy, 1] += seg * gr


def filter_fft(x: np.ndarray, sr: int = SR, f_lo: float | None = None, f_hi: float | None = None, slope: float = 0.28) -> np.ndarray:
    """Zero-phase cosine-tapered FFT filter (mono or stereo)."""
    n = x.shape[0]
    if n < 16:
        return x
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    mag = np.ones_like(freqs, dtype=np.float64)
    if f_lo is not None and f_lo > 0.0:
        fa, fb = f_lo * (1.0 - slope), f_lo * (1.0 + slope)
        mag[freqs <= fa] = 0.0
        mr = (freqs > fa) & (freqs < fb)
        mag[mr] *= 0.5 * (1.0 - np.cos(math.pi * (freqs[mr] - fa) / max(1e-6, fb - fa)))
    if f_hi is not None and f_hi > 0.0:
        fa, fb = f_hi * (1.0 - slope), f_hi * (1.0 + slope)
        mag[freqs >= fb] = 0.0
        mr = (freqs > fa) & (freqs < fb)
        mag[mr] *= 0.5 * (1.0 + np.cos(math.pi * (freqs[mr] - fa) / max(1e-6, fb - fa)))
    if x.ndim == 1:
        return np.fft.irfft(np.fft.rfft(x) * mag, n=n)
    out = np.empty_like(x)
    for ch in range(x.shape[1]):
        out[:, ch] = np.fft.irfft(np.fft.rfft(x[:, ch]) * mag, n=n)
    return out


def convolve_outdoor_echo(stereo: np.ndarray, rng: np.random.Generator, tail_s: float = 3.2, wet_scale: float = 0.38) -> np.ndarray:
    """Outdoor night-sky rolling thunder impulse response with progressive air absorption."""
    ir_len = int(tail_s * SR)
    ir = np.zeros((ir_len, 2), dtype=np.float64)

    # Staggered distant reflections (treeline/ridge/horizon bounce) with air absorption per band
    bands = [
        (0.11, 0.28, 0.32, 3200.0, -0.35),
        (0.19, 0.42, 0.26, 2200.0, +0.42),
        (0.32, 0.68, 0.22, 1300.0, -0.48),
        (0.54, 1.05, 0.18, 750.0, +0.38),
        (0.85, 1.65, 0.14, 420.0, -0.25),
        (1.30, 2.55, 0.10, 240.0, +0.20),
    ]
    for t_a, t_b, amp, f_cut, bias_pan in bands:
        n_seg = int(round((t_b - t_a) * SR))
        if n_seg < 64:
            continue
        ts = np.arange(n_seg, dtype=np.float64) / SR
        env = np.sin(math.pi * ts / (t_b - t_a)) ** 0.7 * np.exp(-ts / max(0.15, (t_b - t_a) * 0.65))
        nl = filter_fft(rng.standard_normal(n_seg), SR, 32.0, f_cut) * env * amp
        nr = filter_fft(rng.standard_normal(n_seg), SR, 32.0, f_cut) * env * amp
        gl, gr = pan_gains(bias_pan)
        i0 = int(round(t_a * SR))
        i1 = min(ir_len, i0 + n_seg)
        nc = i1 - i0
        if nc > 0:
            ir[i0:i1, 0] += nl[:nc] * (0.75 + 0.50 * gl)
            ir[i0:i1, 1] += nr[:nc] * (0.75 + 0.50 * gr)

    e = math.sqrt(float(np.sum(ir**2)) * 0.5)
    if e > 1e-9:
        ir *= wet_scale / e

    n_sig = stereo.shape[0]
    n_fft = 1 << (n_sig + ir_len - 1).bit_length()
    wet = np.empty_like(stereo)
    for ch in range(2):
        wet[:, ch] = np.fft.irfft(np.fft.rfft(stereo[:, ch], n=n_fft) * np.fft.rfft(ir[:, ch], n=n_fft), n=n_fft)[:n_sig]
    return wet


def _mech_click(rng: np.random.Generator, body_hz: float, hi_lo: float, hi_hi: float, dur: float = 0.028) -> np.ndarray:
    """Short rigid mechanical click/clack without musical ringing."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    atk = np.clip(t / 0.0006, 0.0, 1.0)
    # Damped dual-mode woody/polymer thud + crisp high-freq transient
    body = np.sin(2.0 * math.pi * body_hz * t) * np.exp(-t / 0.0045) + 0.45 * np.sin(2.0 * math.pi * (body_hz * 1.62) * t) * np.exp(-t / 0.0028)
    crisp = filter_fft(rng.standard_normal(n), SR, hi_lo, hi_hi) * np.exp(-t / 0.0032)
    return atk * (0.45 * body + 0.75 * crisp)


def _mech_latch(rng: np.random.Generator, low_hz: float = 135.0, dur: float = 0.075) -> np.ndarray:
    """Heavy mechanical lock-in clunk (two-stage latch hit)."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    hit1 = _mech_click(rng, low_hz, 700.0, 3400.0, dur=dur)
    hit2 = np.zeros(n, dtype=np.float64)
    d2 = int(round(0.013 * SR))
    if d2 < n:
        h2 = _mech_click(rng, low_hz * 1.45, 1100.0, 4800.0, dur=(n - d2) / SR)
        hit2[d2 : d2 + len(h2)] = 0.65 * h2
    sub = np.sin(2.0 * math.pi * (low_hz * 0.58) * t) * np.exp(-t / 0.014) * np.clip(t / 0.001, 0.0, 1.0)
    return 0.70 * hit1 + 0.60 * hit2 + 0.35 * sub


def build_loading_layer(variant: str, n_samples: int, fps: int, sites: list[tuple], rng: np.random.Generator) -> np.ndarray:
    """Generate T6SS mechanical/pneumatic assembly ('loading up') SFX across 0..5.35s."""
    buf = np.zeros((n_samples, 2), dtype=np.float64)

    # Subtle ambient chamber/mechanical tension presence before launch (fades as fireworks begin)
    t_all = np.arange(n_samples, dtype=np.float64) / SR
    env_amb = np.clip(t_all / 0.25, 0.0, 1.0) * (1.0 - np.clip((t_all - 4.9) / 1.2, 0.0, 1.0))
    u_amb = np.clip(t_all / 5.2, 0.0, 1.0)
    amb_lo = filter_fft(rng.standard_normal(n_samples), SR, 38.0, 260.0) * (0.042 + 0.045 * u_amb) * env_amb
    amb_air = filter_fft(rng.standard_normal(n_samples), SR, 350.0, 1450.0) * (0.012 + 0.018 * u_amb) * env_amb
    buf[:, 0] += amb_lo + amb_air
    buf[:, 1] += amb_lo + amb_air

    if variant == "v1":
        # Crossbow / Heavy Ratchet Loading: crisp staggered ratchet teeth + heavy lock latches + spring creak
        for s in sites:
            _, s_arc, _, _, f_init, dur_asm, _, _, _, _, _ = s
            t0 = float(f_init) / fps
            t1 = float(f_init + dur_asm) / fps
            pan_s = max(-0.75, min(0.75, float(s_arc) / 950.0))
            n_teeth = 9
            for k in range(n_teeth):
                frac = k / max(1, n_teeth - 1)
                # Slightly tightening cadence as sheath locks
                tk = t0 + (t1 - t0) * (frac ** 0.88) * 0.92
                body_hz = 290.0 + 170.0 * frac + rng.uniform(-25, 25)
                clk = _mech_click(rng, body_hz, 1100.0, 4800.0, dur=0.028)
                add_mono_panned(buf, tk, clk, pan=pan_s + rng.uniform(-0.04, 0.04), gain=0.14 + 0.08 * frac)
            # Final sheath lock-in clunk at assembly completion
            add_mono_panned(buf, t1, _mech_latch(rng, low_hz=150.0, dur=0.085), pan=pan_s, gain=0.30)

        # Taut spring-tension creak building right before Wave 1 fires (4.35 -> 5.28 s)
        dur_c = 0.95
        nc = int(round(dur_c * SR))
        tc = np.arange(nc, dtype=np.float64) / SR
        creak_tex = filter_fft(rng.standard_normal(nc), SR, 180.0, 1450.0)
        creak_mod = 0.5 + 0.5 * np.sin(2.0 * math.pi * (14.0 + 18.0 * tc) * tc)
        creak = creak_tex * creak_mod * (np.sin(math.pi * tc / dur_c) ** 1.1) * 0.14
        add_mono_panned(buf, 4.35, creak, pan=0.0)

    elif variant == "v2":
        # Hydraulic / Pneumatic Pressurization: rising air/fluid pressure + heavy piston lock-thuds
        dur_p = 5.15
        np_len = int(round(dur_p * SR))
        tp = np.arange(np_len, dtype=np.float64) / SR
        u_p = tp / dur_p
        # Rising pressurized pneumatic hiss (band shifts higher with pressure)
        raw_p = rng.standard_normal(np_len)
        p_lo = filter_fft(raw_p, SR, 80.0, 420.0)
        p_mid = filter_fft(raw_p, SR, 420.0, 1800.0)
        p_hi = filter_fft(raw_p, SR, 1600.0, 5200.0)
        p_env = (u_p**0.85) * np.clip(tp / 0.35, 0.0, 1.0) * (1.0 - np.clip((tp - 4.75) / 0.40, 0.0, 1.0))
        pump_pulse = 0.80 + 0.20 * np.sin(2.0 * math.pi * (3.5 + 4.5 * u_p) * tp)
        press_sig = ((1.0 - u_p) * p_lo * 0.18 + u_p * p_mid * 0.13 + (u_p**1.6) * p_hi * 0.08) * p_env * pump_pulse
        add_mono_panned(buf, 0.10, press_sig, pan=0.0)

        # Heavy pneumatic piston seating + pressure vent hiss on each site completion
        for s in sites:
            _, s_arc, _, _, f_init, dur_asm, _, _, _, _, _ = s
            t0 = float(f_init) / fps
            t1 = float(f_init + dur_asm) / fps
            pan_s = max(-0.75, min(0.75, float(s_arc) / 950.0))
            for k in range(5):
                tk = t0 + (t1 - t0) * (0.15 + 0.72 * k / 4.0)
                th = _mech_click(rng, 115.0 + 25.0 * k, 320.0, 1400.0, dur=0.045)
                add_mono_panned(buf, tk, th, pan=pan_s, gain=0.18)
            # Solid lock thud + crisp pneumatic release hiss
            add_mono_panned(buf, t1, _mech_latch(rng, low_hz=95.0, dur=0.11), pan=pan_s, gain=0.40)
            nv = int(round(0.16 * SR))
            tv = np.arange(nv, dtype=np.float64) / SR
            vent = filter_fft(rng.standard_normal(nv), SR, 1800.0, 6800.0) * np.exp(-tv / 0.045) * np.clip(tv / 0.004, 0.0, 1.0)
            add_mono_panned(buf, t1 + 0.01, vent, pan=pan_s, gain=0.14)

    else:
        # v3: Precision Clockwork / Accelerating Coil Winding across all 10 sites
        for s in sites:
            _, s_arc, _, _, f_init, dur_asm, _, _, _, _, _ = s
            t0 = float(f_init) / fps
            t1 = float(f_init + dur_asm) / fps
            pan_s = max(-0.75, min(0.75, float(s_arc) / 950.0))
            n_wind = 15
            for k in range(n_wind):
                frac = k / max(1, n_wind - 1)
                tk = t0 + (t1 - t0) * (frac**1.12) * 0.95
                body_hz = 380.0 + 280.0 * frac + rng.uniform(-20, 20)
                clk = _mech_click(rng, body_hz, 1600.0, 6400.0, dur=0.018)
                add_mono_panned(buf, tk, clk, pan=pan_s + rng.uniform(-0.05, 0.05), gain=0.10 + 0.08 * frac)
            add_mono_panned(buf, t1, _mech_latch(rng, low_hz=175.0, dur=0.070), pan=pan_s, gain=0.26)

        # Rapid final tension wind-up clicks (4.65 -> 5.25 s)
        for k in range(14):
            tk = 4.65 + 0.58 * (k / 13.0) ** 0.78
            clk = _mech_click(rng, 440.0 + 24.0 * k, 1900.0, 7200.0, dur=0.016)
            add_mono_panned(buf, tk, clk, pan=rng.uniform(-0.45, 0.45), gain=0.12 + 0.09 * (k / 13.0))

    return buf


def build_fireworks_layer(variant: str, n_samples: int, fps: int, sites: list[tuple], rng: np.random.Generator) -> np.ndarray:
    """Physically modeled outdoor T6SS firing -> mortar launch -> sputtering comet -> aerial shell breaks."""
    dry = np.zeros((n_samples, 2), dtype=np.float64)

    # Variant calibration: (mortar_gain, comet_gain, boom_gain, sub_lo, crack_gain, crackle_n_w1, crackle_n_w2, crackle_gain, echo_tail_s, echo_wet)
    cfg = {
        "v1": (0.85, 0.90, 0.95, 34.0, 0.95, 22, 32, 0.90, 3.0, 0.34),
        "v2": (1.05, 0.80, 1.30, 26.0, 1.15, 18, 28, 0.78, 3.8, 0.46),
        "v3": (0.80, 1.15, 0.92, 34.0, 1.00, 34, 48, 1.28, 3.0, 0.34),
    }[variant]
    m_gain, cm_gain, bm_gain, sub_lo, crk_gain, n_cl_w1, n_cl_w2, cl_gain, _, _ = cfg

    for s in sites:
        _, s_arc, _, wave, _, _, f_fire, dur_fly, _, burst_xyz, _ = s
        t_fire = float(f_fire) / fps
        t_fly = float(dur_fly) / fps
        t_burst = t_fire + t_fly
        pan_cell = max(-0.75, min(0.75, float(s_arc) / 950.0))
        pan_burst = max(-0.82, min(0.82, float(burst_xyz[0]) / 2050.0))
        w_mult = 1.0 if int(wave) == 1 else 1.30

        # 1. T6SS release snap + hollow mortar tube thump ("THOOM-ph") at exact f_fire
        dur_m = 0.24
        nm = int(round(dur_m * SR))
        tm = np.arange(nm, dtype=np.float64) / SR
        snap_m = _mech_click(rng, 220.0 if variant != "v2" else 140.0, 1200.0, 5600.0, dur=0.04)
        add_mono_panned(dry, t_fire, snap_m, pan=pan_cell, gain=0.45 * m_gain * w_mult)

        # Hollow tube air-column resonance (damped 125->62 Hz + tube body noise)
        f_tube = 58.0 + 78.0 * np.exp(-tm / 0.024)
        tube_res = np.tanh(1.5 * np.sin(2.0 * math.pi * np.cumsum(f_tube) / SR)) * np.exp(-tm / 0.052)
        tube_air = filter_fft(rng.standard_normal(nm), SR, 120.0, 420.0) * np.exp(-tm / 0.045)
        powder_whoof = filter_fft(rng.standard_normal(nm), SR, 300.0, 2600.0) * np.exp(-tm / 0.055)
        mortar_sig = (0.34 * tube_res + 0.30 * tube_air + 0.28 * powder_whoof) * np.clip(tm / 0.002, 0.0, 1.0)
        add_mono_panned(dry, t_fire, mortar_sig, pan=pan_cell, gain=0.65 * m_gain * w_mult)

        # 2. Turbulent sputtering charcoal comet ascent (f_fire .. t_burst, NO sine whistles!)
        nl = int(round(t_fly * SR))
        tl = np.arange(nl, dtype=np.float64) / SR
        u = tl / max(1e-6, t_fly)
        # Combustion flutter modulation (26-62 Hz smoothed noise)
        flut = 0.65 + 0.55 * np.abs(filter_fft(rng.standard_normal(nl), SR, 18.0, 62.0))
        raw_c = rng.standard_normal(nl)
        c_hi = filter_fft(raw_c, SR, 900.0, 4600.0)
        c_lo = filter_fft(raw_c, SR, 320.0, 1650.0)
        comet_tex = ((1.0 - 0.65 * u) * c_hi + (0.65 * u) * c_lo) * flut
        # Sporadic tiny charcoal tail sputters along trajectory
        sput = np.zeros(nl, dtype=np.float64)
        n_sput = int(18 * cm_gain)
        for _ in range(n_sput):
            ts_p = rng.uniform(0.06, t_fly - 0.08)
            is_p = int(round(ts_p * SR))
            ns_p = int(round(0.003 * SR))
            if is_p + ns_p < nl:
                tk = np.arange(ns_p, dtype=np.float64) / SR
                sput[is_p : is_p + ns_p] += filter_fft(rng.standard_normal(ns_p), SR, 3200.0, 9500.0) * np.exp(-tk / 0.0009) * rng.uniform(0.18, 0.42)
        env_c = (np.clip(u / 0.08, 0.0, 1.0) * (1.0 - 0.55 * u)) * np.clip((t_fly - tl) / 0.04, 0.0, 1.0)
        comet_mono = (0.14 * comet_tex + 0.12 * sput) * env_c * cm_gain * w_mult
        pan_curve = pan_cell + (pan_burst - pan_cell) * u
        gl_c, gr_c = pan_gains(pan_curve)
        i0 = int(round(t_fire * SR))
        i1 = min(n_samples, i0 + nl)
        nc = i1 - i0
        if nc > 0:
            dry[i0:i1, 0] += comet_mono[:nc] * gl_c[:nc]
            dry[i0:i1, 1] += comet_mono[:nc] * gr_c[:nc]

        # 3. Aerial shell detonation at exact t_burst (Friedlander shock + turbulent chest boom)
        dur_b = 1.95
        nb = int(round(dur_b * SR))
        tb = np.arange(nb, dtype=np.float64) / SR

        # A. Asymmetric Friedlander shock transient (0..18 ms)
        t_pos = 0.0055 if variant != "v2" else 0.0075
        u_sh = tb / t_pos
        friedlander = np.where(tb < 0.035, (1.0 - u_sh) * np.exp(-u_sh * 1.15), 0.0) * np.clip(tb / 0.0005, 0.0, 1.0)
        crack_noise = filter_fft(rng.standard_normal(nb), SR, 280.0, 11500.0) * np.exp(-tb / 0.016) * np.clip(tb / 0.0004, 0.0, 1.0)

        # B. Gritty turbulent low-frequency air blast (NOT a clean drum sine!)
        turb_mod = 0.72 + 0.45 * np.abs(filter_fft(rng.standard_normal(nb), SR, 6.0, 26.0))
        sub_rumble = filter_fft(rng.standard_normal(nb), SR, sub_lo, 195.0) * turb_mod * np.exp(-tb / (0.46 if variant != "v2" else 0.65))
        # Subtle initial pressure chest thump
        f_thump = sub_lo + 44.0 * np.exp(-tb / 0.032)
        chest_thump = np.tanh(1.4 * np.sin(2.0 * math.pi * np.cumsum(f_thump) / SR)) * np.exp(-tb / 0.14)
        mid_blast = filter_fft(rng.standard_normal(nb), SR, 160.0, 950.0) * turb_mod * np.exp(-tb / 0.24)

        boom_sig = (
            (0.46 * friedlander + 0.64 * crack_noise) * crk_gain
            + (0.72 * sub_rumble + 0.42 * chest_thump + 0.36 * mid_blast) * bm_gain
        ) * np.clip(tb / 0.0006, 0.0, 1.0)
        add_mono_panned(dry, t_burst, boom_sig, pan=pan_burst, gain=w_mult)

        # 4. Burning star-cloud sizzle & cascading willow/dragon-egg crackle clusters (+1.0s cascade!)
        dur_sc = 2.15
        nsc = int(round(dur_sc * SR))
        tsc = np.arange(nsc, dtype=np.float64) / SR
        env_sizzle = np.clip((tsc - 0.08) / 0.18, 0.0, 1.0) * np.exp(-tsc / 0.68)
        sizzle = filter_fft(rng.standard_normal(nsc), SR, 2000.0, 8200.0) * env_sizzle * 0.075 * cl_gain * w_mult
        add_mono_panned(dry, t_burst, sizzle, pan=pan_burst)

        n_clusters = n_cl_w1 if int(wave) == 1 else n_cl_w2
        for _ in range(n_clusters):
            t_cl = t_burst + rng.beta(1.5, 2.3) * 1.90 + 0.14
            pan_cl = max(-0.82, min(0.82, pan_burst + rng.uniform(-0.28, 0.28)))
            n_pops = int(rng.integers(3, 8))
            t_cur = t_cl
            for _ in range(n_pops):
                npop = int(round(rng.uniform(0.0025, 0.0065) * SR))
                tp_loc = np.arange(npop, dtype=np.float64) / SR
                # Crisp asymmetric broadband micro-pop (dragon-egg crackle)
                spike = filter_fft(rng.standard_normal(npop), SR, 2600.0, 12800.0) * np.exp(-tp_loc / rng.uniform(0.0007, 0.0020))
                spike *= np.clip(tp_loc / 0.0002, 0.0, 1.0)
                fade_lateness = max(0.25, 1.0 - ((t_cur - t_burst) / 2.25))
                pop_amp = rng.uniform(0.08, 0.24) * fade_lateness * cl_gain * w_mult
                add_mono_panned(dry, t_cur, spike, pan=pan_cl + rng.uniform(-0.08, 0.08), gain=pop_amp)
                t_cur += rng.uniform(0.009, 0.036)

    # Very subtle cooling ember ticks as glowing text settles (16.5..21.2s)
    n_embers = 24 if variant != "v3" else 40
    for _ in range(n_embers):
        te = rng.uniform(16.5, 21.2)
        ne = int(round(0.005 * SR))
        tle = np.arange(ne, dtype=np.float64) / SR
        em = filter_fft(rng.standard_normal(ne), SR, 3000.0, 10500.0) * np.exp(-tle / 0.0012)
        fade_e = max(0.10, 1.0 - (te - 16.5) / 5.0)
        add_mono_panned(dry, te, em, pan=rng.uniform(-0.65, 0.65), gain=0.045 * fade_e)

    return dry


def master_and_write_wav(variant: str, loading_buf: np.ndarray, fw_dry: np.ndarray, out_wav: Path, rng: np.random.Generator) -> dict:
    echo_tail, echo_wet = {
        "v1": (3.0, 0.34),
        "v2": (3.8, 0.46),
        "v3": (3.0, 0.34),
    }[variant]

    # Subtle tight echo on mechanical assembly + lush distant sky echo on fireworks
    loading_boosted = loading_buf * 2.45
    fw_echo = convolve_outdoor_echo(fw_dry, rng, tail_s=echo_tail, wet_scale=echo_wet)
    load_echo = convolve_outdoor_echo(loading_boosted, rng, tail_s=1.4, wet_scale=0.14)
    master = loading_boosted + load_echo + fw_dry + fw_echo

    # Clean sub-sonic DC & wind (< 24 Hz)
    master = filter_fft(master, SR, f_lo=24.0, f_hi=19500.0, slope=0.20)

    # Clean fade-in (0.05 s) and natural fade-out (22.8..25.0 s -> exact 0.0)
    n = master.shape[0]
    t = np.arange(n, dtype=np.float64) / SR
    dur = n / float(SR)
    master *= (0.5 * (1.0 - np.cos(math.pi * np.clip(t / 0.05, 0.0, 1.0))))[:, None]
    master *= (0.5 * (1.0 - np.cos(math.pi * np.clip((dur - t) / 2.2, 0.0, 1.0))))[:, None]

    # Preserve realistic firework dynamics: gently soft-limit peaks so bursts hit -1.0 dBFS without squashing intro
    # Target loading assembly around ~ -20 dBFS, firework peaks at -1.0 dBFS
    target_peak = 10.0 ** (-1.0 / 20.0)  # 0.89125
    # Mild soft-knee saturation on stacked explosions only
    scale_pre = 0.72
    master *= scale_pre
    drive = 1.28
    master = np.tanh(master * drive) / math.tanh(drive)
    peak_now = float(np.max(np.abs(master)))
    if peak_now > target_peak:
        master *= target_peak / peak_now

    pcm = np.clip(np.round(master * 32767.0), -32767, 32767).astype(np.int16)
    clipped = int(np.sum(np.abs(pcm) >= 32767))

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    def _seg_stats(t0: float, t1: float) -> tuple[float, float]:
        seg = master[int(t0 * SR) : int(t1 * SR)]
        rms_s = 20.0 * math.log10(max(1e-9, float(np.sqrt(np.mean(seg**2)))))
        pk_s = 20.0 * math.log10(max(1e-9, float(np.max(np.abs(seg)))))
        return round(rms_s, 1), round(pk_s, 1)

    return {
        "variant": variant,
        "path": str(out_wav),
        "duration_s": round(dur, 3),
        "clipped_samples": clipped,
        "size_kb": round(out_wav.stat().st_size / 1024.0, 1),
        "intro_0_5.4s_rms_pk": _seg_stats(0.0, 5.4),
        "wave1_5.4_9.5s_rms_pk": _seg_stats(5.4, 9.5),
        "wave2_11.4_15.5s_rms_pk": _seg_stats(11.4, 15.5),
        "outro_21_25s_rms_pk": _seg_stats(21.0, 25.0),
    }


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else argv
    if "--" in raw:
        raw = raw[raw.index("--") + 1 :]
    ap = argparse.ArgumentParser(description="Generate realistic music-free SFX soundtracks for T6SS_NewYear_2027.")
    ap.add_argument("--variant", choices=("v1", "v2", "v3", "all"), default="all")
    ap.add_argument("--out-dir", default=str(CANDIDATES_DIR))
    args = ap.parse_args(raw)

    fps, total_frames, sites = _load_timeline_from_build()
    n_samples = int(round((total_frames / float(fps)) * SR))
    out_dir = Path(args.out_dir).resolve()
    variants = ("v1", "v2", "v3") if args.variant == "all" else (args.variant,)

    for idx_v, v in enumerate(variants):
        rng = np.random.default_rng(202750 + idx_v * 101)
        loading = build_loading_layer(v, n_samples, fps, sites, rng)
        fireworks = build_fireworks_layer(v, n_samples, fps, sites, rng)
        stats = master_and_write_wav(v, loading, fireworks, out_dir / VARIANT_FILENAMES[v], rng)
        print(f"GENERATE_SFX_OK: {stats}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
