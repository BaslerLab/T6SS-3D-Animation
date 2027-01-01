# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
r"""Production v4.2 Pure-NumPy Fluorescence, TIRF, Confocal+3D-RL Deconv, OMX SIM & TIRF-SIM Worker (3726..7700).

Zero Blender EEVEE AOV artifacts, zero arbitrary brightness weights, exact Lin et al. (2019) conservation:
- Single universal photon yield PHI_0 = 1.50 e- / FP / 20 ms across all bound & diffusing molecules.
- Spectral PSFs/OTFs: sfGFP (488/515 nm) for TssB, TssM, TssG, TssA; mScarlet (561/610 nm) for ClpV.
- Segments across 3726..7700 @ 30 fps:
  * 3726..3770 (30 fps): Smooth cross-fade from crisp Blender glowing cell into Large-Cell Python 3D WF PSF
  * 3771..3860 (30 fps): Large-Cell Unpixelated 3D WF PSF (1920x1080, 3350 nm FOV, 0 noise, 0 pixels)
  * 3861..3890 (30 fps): Smooth shrink from Large-Cell into 3x2 Merge tile
  * 3891..4235 (30 fps): Act 10A Unpixelated 6-panel 3D WF PSF (16.25 nm, 0 noise)
  * 4236..4250 (30 fps): Smooth 15-frame pixelation (16.25 -> 65 nm) & Poisson/read noise ramp
  * 4251..4622 (1 Hz):   Widefield Kinetix 12-bit 20 ms
  * 4623..4994 (1 Hz):   Widefield Kinetix 12-bit 100 ms (matched LUT scaling)
  * 4995..5216 (1 Hz):   TIRF Kinetix 16-bit 100 ms (1.49 NA, d_p = 100 nm @ 488 nm, 4x illum)
  * 5217..5444 (1 Hz):   TIRF Kinetix 16-bit 500 ms (matched LUT scaling -> lower shot/read noise)
  * 5445..5744 (1 Hz):   CrestOptics Spinning-Disk Confocal Raw 16-bit 100 ms
  * 5745..6044 (1 Hz):   CrestOptics Confocal + 5-Slice 3D RL Deconvolution
  * 6045..6344 (1 Hz):   DeltaVision OMX Flex Raw 3D-SIM (80 nm)
  * 6345..6794 (1 Hz):   DeltaVision OMX Flex 2D-SIM (40 nm)
  * 6795..7022 (1 Hz):   DeltaVision OMX Flex 3D-SIM Mid-Plane Slice (40 nm)
  * 7023..7250 (1 Hz):   DeltaVision OMX Flex 3D-SIM 9-Slice Z-MIP (40 nm)
  * 7251..7472 (1 Hz):   2D TIRF-SIM 9x25 ms (1.49 NA, d_p = 100 nm, 32.5 nm/px)
  * 7473..7700 (1 Hz):   2D TIRF-SIM 9x100 ms (matched LUT scaling -> lower Wiener noise)
"""

import argparse
import json
import math
import os
import shutil
import sys
import time

import numpy as np

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
DATA_DIR = os.path.join(REPO_ROOT, "data")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import reconstruct_sim as rsim
import simulate_confocal as sconf
import simulate_fluor_physics as sfp
import simulate_tirf as stirf
from render_sim_worker import RES_H, RES_W, load_into_buffer, save_png_u8

CHANNELS = ("TssB", "ClpV", "TssM", "TssG", "TssA")
TILE_W = 640
TILE_H = 540
FOV_X_NM = 2795.0
FOV_Y_NM = FOV_X_NM * (float(TILE_H) / float(TILE_W))  # 2358.28125 nm

LARGE_FOV_X_NM = 3350.0
LARGE_FOV_Y_NM = LARGE_FOV_X_NM * (float(RES_H) / float(RES_W))  # 1884.375 nm
LARGE_NX_FINE = 208  # 3380 nm
LARGE_NY_FINE = 120  # 1950 nm
SHRINK_NY_FINE = 148  # 2405 nm (covers both 1884 nm large view and 2358 nm 3x2 view)

CYAN_RGB = (0.0, 0.85, 1.0)
MAG_RGB = (0.95, 0.08, 1.0)

LARGE_FADE_START = 3726
LARGE_FADE_END = 3770
LARGE_WF_START = 3771
LARGE_WF_END = 3860
SHRINK_START = 3861
SHRINK_END = 3890
ACT10A_START = 3891
ACT10A_END = 4235
PIX_RAMP_START = 4236
PIX_RAMP_END = 4250
MODEL_FADE_START = 3960  # 2:12.00 @ 30 fps
MODEL_FADE_END = 3990    # 2:13.00 @ 30 fps (1.0 s smooth Merge -> 3D model crossfade)
WF20_START = 4251
WF20_END = 4622
WF100_START = 4623
WF100_END = 4994
TIRF100_START = 4995
TIRF100_END = 5216
TIRF500_START = 5217
TIRF500_END = 5444
CONF_RAW_START = 5445
CONF_RAW_END = 5744
CONF_DEC_START = 5745
CONF_DEC_END = 6044
OMX_RAW_START = 6045
OMX_RAW_END = 6344
OMX_2D_START = 6345
OMX_2D_END = 6794
OMX_3DMID_START = 6795
OMX_3DMID_END = 7022
OMX_3DMIP_START = 7023
OMX_3DMIP_END = 7250
TIRFSIM25_START = 7251
TIRFSIM25_END = 7472
TIRFSIM100_START = 7473
TIRFSIM100_END = 7700

STEP_FRAMES = 6

DEFAULT_TIMELINE = os.path.join(DATA_DIR, "v4_scene_timeline.json")
DEFAULT_SCALES = os.path.join(DATA_DIR, "v4_fluor_scales.json")
DEFAULT_HUD_ASSETS = os.path.join(DATA_DIR, "fluor_hud_assets.npz")


def smoothstep(t: float) -> float:
    x = max(0.0, min(1.0, float(t)))
    return x * x * (3.0 - 2.0 * x)


def simulate_widefield_5ch(
    vols_fine: dict[str, np.ndarray],
    exp_s_base: float,
    exp_mult_map: dict[str, float],
    seed: int,
    psf_fft_cache: dict[float, np.ndarray] | None = None,
    add_sensor_noise: bool = True,
    noise_amp: float = 1.0,
    return_fine_16nm: bool = False,
) -> dict[str, np.ndarray]:
    """3D coherent-pupil Widefield PSF (488/515 nm & 561/610 nm) + Kinetix 12-bit sCMOS noise."""
    rng = np.random.default_rng(seed)
    nz_pad = 24
    z_base = 6
    out = {}
    if psf_fft_cache is None:
        psf_fft_cache = {}
    for ch in CHANNELS:
        vol = vols_fine[ch]
        _, ny_v, nx_v = vol.shape
        lam_em = sconf.CH_SPECTRA[ch]["lam_em"]
        ckey = (round(lam_em, 1), ny_v, nx_v)
        if ckey not in psf_fft_cache:
            h_wf = sconf.build_widefield_psf_3d(
                lam_em, nz=nz_pad, ny=ny_v, nx=nx_v, dz=sconf.DZ_FINE, dx=sconf.DX_FINE
            )
            psf_fft_cache[ckey] = np.fft.rfftn(h_wf)
        pad_v = np.zeros((nz_pad, ny_v, nx_v), dtype=np.float32)
        pad_v[z_base : z_base + sconf.NZ_OBJ_FINE] = vol
        conv = np.fft.irfftn(
            np.fft.rfftn(pad_v) * psf_fft_cache[ckey],
            s=(nz_pad, ny_v, nx_v),
            axes=(0, 1, 2),
        ).real
        mu_fine = np.maximum(conv[z_base + 5], 0.0)
        if return_fine_16nm:
            out[ch] = mu_fine.astype(np.float32)
            continue

        mu_65 = np.maximum(sconf._bin_fine_to_65(mu_fine), 0.0)
        if not add_sensor_noise or noise_amp <= 0.0:
            out[ch] = mu_65.astype(np.float32)
        else:
            exp_s = exp_s_base * float(exp_mult_map[ch])
            sigma_r = math.sqrt(1.20 ** 2 + 1.03 * exp_s)
            pois = rng.poisson(mu_65).astype(np.float64)
            gauss = rng.normal(0.0, sigma_r, size=mu_65.shape)
            noisy_full = np.maximum(np.clip(pois + gauss + 0.24, 0.0, 1000.0) - 0.24, 0.0)
            if noise_amp >= 0.999:
                out[ch] = noisy_full.astype(np.float32)
            else:
                out[ch] = ((1.0 - noise_amp) * mu_65 + noise_amp * noisy_full).astype(np.float32)
    return out


class TileMapperCache:
    """Precomputed tile sample maps for 16.25 nm (bilinear), 65 nm (NN), 40 nm (NN), and 80 nm (NN)."""

    def __init__(self):
        self.nn_cache: dict[tuple[int, int, float, int, int], tuple] = {}
        self.bilin_cache: dict[tuple[int, int, float, int, int, float], tuple] = {}

    def get_nn(
        self,
        ny_g: int,
        nx_g: int,
        dx_nm: float,
        out_w: int = TILE_W,
        out_h: int = TILE_H,
    ):
        key = (ny_g, nx_g, float(dx_nm), int(out_w), int(out_h))
        if key not in self.nn_cache:
            gw, gh = nx_g * dx_nm, ny_g * dx_nm
            x_px = -0.5 * FOV_X_NM + (np.arange(out_w, dtype=np.float64) + 0.5) * (FOV_X_NM / float(out_w))
            y_px = -0.5 * FOV_Y_NM + (np.arange(out_h, dtype=np.float64) + 0.5) * (FOV_Y_NM / float(out_h))
            ix_r = np.floor((x_px + 0.5 * gw) / dx_nm).astype(np.int32)[None, :]
            iy_r = np.floor((y_px + 0.5 * gh) / dx_nm).astype(np.int32)[:, None]
            in_fov = (ix_r >= 0) & (ix_r < nx_g) & (iy_r >= 0) & (iy_r < ny_g)
            self.nn_cache[key] = (in_fov, np.clip(iy_r, 0, ny_g - 1), np.clip(ix_r, 0, nx_g - 1))
        return self.nn_cache[key]

    def get_bilinear(
        self,
        ny_g: int,
        nx_g: int,
        dx_nm: float,
        out_w: int = TILE_W,
        out_h: int = TILE_H,
        fov_x_nm: float = FOV_X_NM,
        fov_y_nm: float = FOV_Y_NM,
    ):
        key = (ny_g, nx_g, float(dx_nm), int(out_w), int(out_h), float(fov_x_nm))
        if key not in self.bilin_cache:
            gw, gh = nx_g * dx_nm, ny_g * dx_nm
            x_px = -0.5 * fov_x_nm + (np.arange(out_w, dtype=np.float64) + 0.5) * (fov_x_nm / float(out_w))
            y_px = -0.5 * fov_y_nm + (np.arange(out_h, dtype=np.float64) + 0.5) * (fov_y_nm / float(out_h))
            fx_c = ((x_px + 0.5 * gw) / dx_nm - 0.5)[None, :]
            fy_c = ((y_px + 0.5 * gh) / dx_nm - 0.5)[:, None]
            in_fov = (fx_c >= -0.5) & (fx_c <= nx_g - 0.5) & (fy_c >= -0.5) & (fy_c <= ny_g - 0.5)
            fx_cl = np.clip(fx_c, 0.0, float(nx_g - 1) - 1e-6)
            fy_cl = np.clip(fy_c, 0.0, float(ny_g - 1) - 1e-6)
            x0 = np.floor(fx_cl).astype(np.int32)
            y0 = np.floor(fy_cl).astype(np.int32)
            wx = (fx_cl - x0).astype(np.float32)
            wy = (fy_cl - y0).astype(np.float32)
            x1 = np.minimum(x0 + 1, nx_g - 1)
            y1 = np.minimum(y0 + 1, ny_g - 1)
            self.bilin_cache[key] = (in_fov, y0, y1, x0, x1, wy, wx)
        return self.bilin_cache[key]


def compose_large_merge_1080(
    ch_maps: dict[str, np.ndarray],
    scales: dict[str, float],
    disp_mult: dict[str, float],
    dx_nm: float,
    mapper: TileMapperCache,
    res_w: int = RES_W,
    res_h: int = RES_H,
) -> np.ndarray:
    """Render full 1080p/4K unpixelated 5-channel Merge view matching Large_WF 3350 nm FOV."""
    ny_g, nx_g = next(iter(ch_maps.values())).shape
    in_fov, y0, y1, x0, x1, wy, wx = mapper.get_bilinear(
        ny_g, nx_g, dx_nm, out_w=res_w, out_h=res_h, fov_x_nm=LARGE_FOV_X_NM, fov_y_nm=LARGE_FOV_Y_NM
    )
    w00 = (np.float32(1.0) - wy) * (np.float32(1.0) - wx)
    w01 = (np.float32(1.0) - wy) * wx
    w10 = wy * (np.float32(1.0) - wx)
    w11 = wy * wx
    tiles = {}
    for ch in CHANNELS:
        arr = np.clip((ch_maps[ch] / np.float32(max(scales[ch], 1e-6))) * np.float32(disp_mult[ch]), 0.0, 1.0)
        samp = arr[y0, x0] * w00 + arr[y0, x1] * w01 + arr[y1, x0] * w10 + arr[y1, x1] * w11
        tiles[ch] = np.where(in_fov, samp, np.float32(0.0))

    canvas = np.empty((res_h, res_w, 3), dtype=np.uint8)
    m_r = np.clip(tiles["ClpV"] + np.float32(MAG_RGB[0]) * tiles["TssM"] + np.float32(CYAN_RGB[0]) * tiles["TssA"], 0.0, 1.0)
    m_g = np.clip(tiles["TssB"] + np.float32(MAG_RGB[1]) * tiles["TssM"] + np.float32(CYAN_RGB[1]) * tiles["TssA"], 0.0, 1.0)
    m_b = np.clip(np.float32(MAG_RGB[2]) * tiles["TssM"] + np.float32(CYAN_RGB[2]) * tiles["TssA"], 0.0, 1.0)
    canvas[..., 0] = np.rint(m_r * 255.0).astype(np.uint8)
    canvas[..., 1] = np.rint(m_g * 255.0).astype(np.uint8)
    canvas[..., 2] = np.rint(m_b * 255.0).astype(np.uint8)
    return canvas


def compose_3x2_image(
    ch_maps: dict[str, np.ndarray],
    scales: dict[str, float],
    disp_mult: dict[str, float],
    pixel_grid_nm: float,
    mapper: TileMapperCache,
    bilinear: bool = False,
    res_w: int = RES_W,
    res_h: int = RES_H,
) -> np.ndarray:
    """Tile Merge/TssB/ClpV (row 0) and TssG/TssM/TssA (row 1) onto 1080p/4K uint8 with uniform disp_mult."""
    tile_w = int(res_w) // 3
    tile_h = int(res_h) // 2
    div_half = max(1, int(res_w) // 1920)
    ny_g, nx_g = next(iter(ch_maps.values())).shape
    norm_s = {
        ch: np.clip(
            (ch_maps[ch] / np.float32(max(scales[ch], 1e-6))) * np.float32(disp_mult[ch]),
            0.0,
            1.0,
        )
        for ch in CHANNELS
    }

    if bilinear:
        in_fov, y0, y1, x0, x1, wy, wx = mapper.get_bilinear(ny_g, nx_g, pixel_grid_nm, out_w=tile_w, out_h=tile_h)
        w00 = (np.float32(1.0) - wy) * (np.float32(1.0) - wx)
        w01 = (np.float32(1.0) - wy) * wx
        w10 = wy * (np.float32(1.0) - wx)
        w11 = wy * wx
        tiles = {}
        for ch, arr in norm_s.items():
            samp = arr[y0, x0] * w00 + arr[y0, x1] * w01 + arr[y1, x0] * w10 + arr[y1, x1] * w11
            tiles[ch] = np.where(in_fov, samp, np.float32(0.0))
    else:
        in_fov, iy, ix = mapper.get_nn(ny_g, nx_g, pixel_grid_nm, out_w=tile_w, out_h=tile_h)
        tiles = {ch: np.where(in_fov, arr[iy, ix], np.float32(0.0)) for ch, arr in norm_s.items()}

    m_r = np.clip(tiles["ClpV"] + np.float32(MAG_RGB[0]) * tiles["TssM"] + np.float32(CYAN_RGB[0]) * tiles["TssA"], 0.0, 1.0)
    m_g = np.clip(tiles["TssB"] + np.float32(MAG_RGB[1]) * tiles["TssM"] + np.float32(CYAN_RGB[1]) * tiles["TssA"], 0.0, 1.0)
    m_b = np.clip(np.float32(MAG_RGB[2]) * tiles["TssM"] + np.float32(CYAN_RGB[2]) * tiles["TssA"], 0.0, 1.0)

    canvas = np.zeros((res_h, res_w, 3), dtype=np.uint8)
    r0_m = canvas[0:tile_h, 0:tile_w]
    r0_m[..., 0] = np.rint(m_r * 255.0).astype(np.uint8)
    r0_m[..., 1] = np.rint(m_g * 255.0).astype(np.uint8)
    r0_m[..., 2] = np.rint(m_b * 255.0).astype(np.uint8)
    canvas[0:tile_h, tile_w : 2 * tile_w, :] = np.rint(tiles["TssB"] * 255.0).astype(np.uint8)[..., None]
    canvas[0:tile_h, 2 * tile_w : res_w, :] = np.rint(tiles["ClpV"] * 255.0).astype(np.uint8)[..., None]
    canvas[tile_h:res_h, 0:tile_w, :] = np.rint(tiles["TssG"] * 255.0).astype(np.uint8)[..., None]
    canvas[tile_h:res_h, tile_w : 2 * tile_w, :] = np.rint(tiles["TssM"] * 255.0).astype(np.uint8)[..., None]
    canvas[tile_h:res_h, 2 * tile_w : res_w, :] = np.rint(tiles["TssA"] * 255.0).astype(np.uint8)[..., None]

    div_col = np.array([71, 85, 105], dtype=np.uint8)
    canvas[tile_h - div_half : tile_h + div_half, :, :] = div_col
    canvas[:, tile_w - div_half : tile_w + div_half, :] = div_col
    canvas[:, 2 * tile_w - div_half : 2 * tile_w + div_half, :] = div_col
    return canvas


def _alpha_over(bg_u8: np.ndarray, overlay_rgba_u8: np.ndarray, x0: int = 0, y0: int = 0, opacity: float = 1.0) -> None:
    """In-place alpha blend of overlay RGBA uint8 onto top-down bg RGB uint8."""
    h, w, _ = overlay_rgba_u8.shape
    a = (overlay_rgba_u8[..., 3:4].astype(np.float32) * np.float32(opacity / 255.0))
    nz = a[..., 0] > 0.001
    if not np.any(nz):
        return
    roi = bg_u8[y0 : y0 + h, x0 : x0 + w]
    bg_f = roi[nz].astype(np.float32) * np.float32(1.0 / 255.0)
    fg_f = overlay_rgba_u8[..., :3][nz].astype(np.float32) * np.float32(1.0 / 255.0)
    an = a[nz]
    roi[nz] = np.clip(np.rint(np.clip(fg_f * an + bg_f * (1.0 - an), 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)


def _stamp_copyright(canvas_u8: np.ndarray, assets: dict) -> None:
    """Stamp persistent bottom-right white-on-black copyright watermark if present in assets."""
    if "copyright_rgba" in assets and "copyright_xy" in assets:
        cxy = assets["copyright_xy"]
        _alpha_over(canvas_u8, assets["copyright_rgba"], x0=int(cxy[0]), y0=int(cxy[1]))


def _bucket_anchor_for_frame(f: int) -> int:
    """Return the exact 6-frame bucket start frame for any f >= WF20_START (or f unchanged if < WF20_START)."""
    if f < WF20_START:
        return f
    for w0, w1 in (
        (WF20_START, WF20_END),
        (WF100_START, WF100_END),
        (TIRF100_START, TIRF100_END),
        (TIRF500_START, TIRF500_END),
        (CONF_RAW_START, CONF_RAW_END),
        (CONF_DEC_START, CONF_DEC_END),
        (OMX_RAW_START, OMX_RAW_END),
        (OMX_2D_START, OMX_2D_END),
        (OMX_3DMID_START, OMX_3DMID_END),
        (OMX_3DMIP_START, OMX_3DMIP_END),
        (TIRFSIM25_START, TIRFSIM25_END),
        (TIRFSIM100_START, TIRFSIM100_END),
    ):
        if w0 <= f <= w1:
            return w0 + ((f - w0) // STEP_FRAMES) * STEP_FRAMES
    return f


def _apply_tile0_and_3x2_hud(
    raw_rgb: np.ndarray,
    f: int,
    assets: dict,
    model3d_dir: str | None,
    buf_tile0: np.ndarray | None,
    res_w: int,
    res_h: int,
    anchor_f: int | None = None,
) -> None:
    """Apply Tile 0 Merge->3D model 1s crossfade (3960..3990) & model3d view (>=3990) plus 3x2 HUD pills."""
    if not model3d_dir or f < MODEL_FADE_START:
        _alpha_over(raw_rgb, assets["base_3x2_rgba"])
        return

    for req_k in ("base_3x2_common_rgba", "tile0_merge_rgba", "tile0_merge_xy", "tile0_model3d_rgba", "tile0_model3d_xy"):
        if req_k not in assets:
            raise KeyError(
                f"HUD assets missing '{req_k}' required for --model3d-dir; re-run render_fluor_hud_assets.py"
            )

    tile_w = int(res_w) // 3
    tile_h = int(res_h) // 2
    div_half = max(1, int(res_w) // 1920)
    f_src = int(anchor_f) if anchor_f is not None else int(f)
    cand = [os.path.join(model3d_dir, f"frame_{f_src:05d}.png")]
    b_anc = _bucket_anchor_for_frame(f)
    if b_anc != f_src:
        cand.append(os.path.join(model3d_dir, f"frame_{b_anc:05d}.png"))

    t0_path = next((p for p in cand if os.path.isfile(p)), "")
    if not t0_path:
        raise FileNotFoundError(
            f"Missing 3D model Tile 0 image for frame {f} in '{model3d_dir}' (tried: {cand})"
        )

    buf = buf_tile0 if (buf_tile0 is not None and buf_tile0.size == tile_w * tile_h * 4) else np.empty(tile_w * tile_h * 4, dtype=np.float32)
    load_into_buffer(t0_path, buf, tile_w, tile_h)
    t0_u8 = np.clip(np.rint(buf.reshape(tile_h, tile_w, 4)[::-1, :, :3] * 255.0), 0, 255).astype(np.uint8)

    u_m = 1.0 if f >= MODEL_FADE_END else smoothstep((float(f) - float(MODEL_FADE_START)) / float(MODEL_FADE_END - MODEL_FADE_START))
    if u_m >= 0.9999:
        raw_rgb[0:tile_h, 0:tile_w] = t0_u8
    elif u_m > 0.0001:
        blend = (1.0 - np.float32(u_m)) * raw_rgb[0:tile_h, 0:tile_w].astype(np.float32) + np.float32(u_m) * t0_u8.astype(np.float32)
        raw_rgb[0:tile_h, 0:tile_w] = np.clip(np.rint(blend), 0, 255).astype(np.uint8)

    # Restore exact 3x2 hairline tile borders along Tile 0's bottom and right edges
    div_col = np.array([71, 85, 105], dtype=np.uint8)
    raw_rgb[tile_h - div_half : tile_h + div_half, 0 : tile_w + div_half] = div_col
    raw_rgb[0 : tile_h + div_half, tile_w - div_half : tile_w + div_half] = div_col

    _alpha_over(raw_rgb, assets["base_3x2_common_rgba"])
    op_merge = max(0.0, 1.0 - u_m / 0.45)
    op_m3d = max(0.0, (u_m - 0.55) / 0.45)
    if op_merge > 0.005:
        mxy = assets["tile0_merge_xy"]
        _alpha_over(raw_rgb, assets["tile0_merge_rgba"], x0=int(mxy[0]), y0=int(mxy[1]), opacity=op_merge)
    if op_m3d > 0.005:
        dxy = assets["tile0_model3d_xy"]
        _alpha_over(raw_rgb, assets["tile0_model3d_rgba"], x0=int(dxy[0]), y0=int(dxy[1]), opacity=op_m3d)


def stamp_clock(canvas_u8: np.ndarray, sec_int: int, assets: dict, opacity: float = 1.0, speed_int: int = 5) -> None:
    """Stamp integer clock '<sec_int> s (<speed_int>x)' right-aligned at exact GN_HUD_TimeClock coordinates."""
    y0 = int(assets["clock_y0"])
    sp_k = f"suf_{max(1, min(5, int(speed_int)))}"
    if f"clock_g_{sp_k}_rgba" not in assets:
        sp_k = "suf"
    suf_rgba = assets[f"clock_g_{sp_k}_rgba"]
    suf_rb = int(assets[f"clock_g_{sp_k}_rbear"])
    suf_adv = int(assets[f"clock_g_{sp_k}_adv"])
    anchor_r = int(assets["clock_right_x"]) + suf_rb

    # Stamp suffix ' s (Nx)' rightmost, then digits right-to-left using measured tabular advances
    cursor = anchor_r
    sx1 = cursor - suf_rb
    sx0 = sx1 - suf_rgba.shape[1]
    _alpha_over(canvas_u8, suf_rgba, x0=sx0, y0=y0, opacity=opacity)
    cursor -= suf_adv

    for d_ch in reversed(str(max(0, int(sec_int)))):
        g_rgba = assets[f"clock_g_{d_ch}_rgba"]
        g_rb = int(assets[f"clock_g_{d_ch}_rbear"])
        g_adv = int(assets[f"clock_g_{d_ch}_adv"])
        dx1 = cursor - g_rb
        dx0 = dx1 - g_rgba.shape[1]
        _alpha_over(canvas_u8, g_rgba, x0=dx0, y0=y0, opacity=opacity)
        cursor -= g_adv


def _blend_large_to_3x2_shrink(
    large_u8: np.ndarray,
    act10a_u8: np.ndarray,
    frame: int,
) -> tuple[np.ndarray, float]:
    """Smoothly shrink Large-Cell 1080p/4K view (3350 nm) into top-left Merge tile over SHRINK_START..SHRINK_END."""
    res_h, res_w = large_u8.shape[:2]
    tile_w = res_w // 3
    tile_h = res_h // 2
    u = smoothstep((float(frame) - float(SHRINK_START)) / float(SHRINK_END - SHRINK_START))
    u_pan = smoothstep((float(frame) - float(SHRINK_START + 7)) / float(SHRINK_END - SHRINK_START - 7))
    if u <= 0.001:
        return large_u8.copy(), 0.0
    if u >= 0.999:
        return act10a_u8, 1.0

    # Fade background 5 grayscale panels + dividers smoothly onto black canvas before compositing Merge inset
    out_f = act10a_u8.astype(np.float32) * np.float32(u_pan)

    # Smoothly interpolate Merge inset viewport [0:box_h, 0:box_w] & nm->px scale
    box_w = int(round((1.0 - u) * res_w + u * tile_w))
    box_h = int(round((1.0 - u) * res_h + u * tile_h))
    sc_9 = float(res_w) / 3350.0
    sc_10 = float(tile_w) / FOV_X_NM
    sc_cur = (1.0 - u) * sc_9 + u * sc_10

    xs_box = np.arange(box_w, dtype=np.float64) - 0.5 * box_w
    ys_box = np.arange(box_h, dtype=np.float64) - 0.5 * box_h
    sx_src = (0.5 * res_w + xs_box * (sc_9 / sc_cur))[None, :]
    sy_src = (0.5 * res_h + ys_box * (sc_9 / sc_cur))[:, None]

    in_s = (sx_src >= 0.0) & (sx_src < res_w - 1.0) & (sy_src >= 0.0) & (sy_src < res_h - 1.0)
    sx0 = np.clip(np.floor(sx_src).astype(np.int32), 0, res_w - 2)
    sy0 = np.clip(np.floor(sy_src).astype(np.int32), 0, res_h - 2)
    fx = (np.clip(sx_src, 0.0, res_w - 2.0) - sx0).astype(np.float32)[..., None]
    fy = (np.clip(sy_src, 0.0, res_h - 2.0) - sy0).astype(np.float32)[..., None]

    e_f = large_u8.astype(np.float32)
    w_eevee = (
        e_f[sy0, sx0] * (1.0 - fx) * (1.0 - fy)
        + e_f[sy0, sx0 + 1] * fx * (1.0 - fy)
        + e_f[sy0 + 1, sx0] * (1.0 - fx) * fy
        + e_f[sy0 + 1, sx0 + 1] * fx * fy
    )
    w_eevee = np.where(in_s[..., None], w_eevee, 0.0)

    # Sample top-left Act 10A Merge at identical sc_cur zoom so both overlap seamlessly!
    tx_src = (0.5 * tile_w + xs_box * (sc_10 / sc_cur))[None, :]
    ty_src = (0.5 * tile_h + ys_box * (sc_10 / sc_cur))[:, None]
    in_t = (tx_src >= 0.0) & (tx_src < tile_w - 1.0) & (ty_src >= 0.0) & (ty_src < tile_h - 1.0)
    tx0 = np.clip(np.floor(tx_src).astype(np.int32), 0, tile_w - 2)
    ty0 = np.clip(np.floor(ty_src).astype(np.int32), 0, tile_h - 2)
    tfx = (np.clip(tx_src, 0.0, tile_w - 2.0) - tx0).astype(np.float32)[..., None]
    tfy = (np.clip(ty_src, 0.0, tile_h - 2.0) - ty0).astype(np.float32)[..., None]

    t_f = act10a_u8[:tile_h, :tile_w].astype(np.float32)
    w_merge = (
        t_f[ty0, tx0] * (1.0 - tfx) * (1.0 - tfy)
        + t_f[ty0, tx0 + 1] * tfx * (1.0 - tfy)
        + t_f[ty0 + 1, tx0] * (1.0 - tfx) * tfy
        + t_f[ty0 + 1, tx0 + 1] * tfx * tfy
    )
    w_merge = np.where(in_t[..., None], w_merge, 0.0)

    u_cross = smoothstep((float(frame) - float(SHRINK_START + 4)) / float(max(1, SHRINK_END - SHRINK_START - 6)))
    out_f[0:box_h, 0:box_w] = (1.0 - u_cross) * w_eevee + u_cross * w_merge
    return np.clip(np.rint(out_f), 0, 255).astype(np.uint8), u_pan


def calibrate_all_scales(
    timeline: dict,
    conf_eng: sconf.ConfocalSimulatorEngine,
    omx_eng: rsim.OMXSimV4Engine,
    tirf_eng: stirf.TirfSimulatorEngine,
    psf_fft_cache: dict,
    out_path: str,
) -> dict:
    """Calibrate fixed linear display ceilings across all v4.2 modalities from 4 reference frames each."""
    t0 = time.perf_counter()
    print("[CALIBRATE] Computing fixed linear LUT ceilings across all v4.2 modalities...", flush=True)

    # Sample 4 frames spaced evenly inside each modality window
    def _samples(a, b):
        return [int(round(a + (b - a) * frac)) for frac in (0.15, 0.40, 0.65, 0.88)]

    mod_acc = {
        "act10a": {ch: [] for ch in CHANNELS},
        "wf_100ms": {ch: [] for ch in CHANNELS},
        "tirf_500ms": {ch: [] for ch in CHANNELS},
        "conf_raw": {ch: [] for ch in CHANNELS},
        "conf_deconv": {ch: [] for ch in CHANNELS},
        "omx_raw": {ch: [] for ch in CHANNELS},
        "omx_2dsim": {ch: [] for ch in CHANNELS},
        "omx_3dsim_mid": {ch: [] for ch in CHANNELS},
        "omx_3dsim_mip": {ch: [] for ch in CHANNELS},
        "tirf_sim_100ms": {ch: [] for ch in CHANNELS},
    }

    # Act 10A (16.25 nm noiseless WF 20 ms)
    for f in _samples(ACT10A_START + 35, ACT10A_END):
        bf, _ = sfp.eval_bio_clock_from_timeline(f, timeline)
        vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
            bf, timeline, nz=sconf.NZ_OBJ_FINE, ny=sconf.NY_FINE, nx=sconf.NX_FINE,
            dx_nm=sconf.DX_FINE, dz_nm=sconf.DZ_FINE, z0_nm=-500.0,
            t_frame_base_s=0.020, n_diff_frames=1, exp_mult_map=sfp.EXP_MULT_WF, illum_mult=1.0, seed=20261121 + f,
        )
        m = simulate_widefield_5ch(vols, 0.020, sfp.EXP_MULT_WF, seed=f, psf_fft_cache=psf_fft_cache, add_sensor_noise=False, return_fine_16nm=True)
        for ch in CHANNELS:
            mod_acc["act10a"][ch].append(m[ch].ravel())

    # WF 100 ms (WF 20 ms is strictly coupled 1/5th of WF 100 ms)
    for f in _samples(WF100_START, WF100_END):
        bf, _ = sfp.eval_bio_clock_from_timeline(f, timeline)
        vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
            bf, timeline, nz=sconf.NZ_OBJ_FINE, ny=sconf.NY_FINE, nx=sconf.NX_FINE,
            dx_nm=sconf.DX_FINE, dz_nm=sconf.DZ_FINE, z0_nm=-500.0,
            t_frame_base_s=0.100, n_diff_frames=1, exp_mult_map=sfp.EXP_MULT_WF, illum_mult=1.0, seed=20261121 + f,
        )
        m = simulate_widefield_5ch(vols, 0.100, sfp.EXP_MULT_WF, seed=20261120 + f, psf_fft_cache=psf_fft_cache)
        for ch in CHANNELS:
            mod_acc["wf_100ms"][ch].append(m[ch].ravel())

    # TIRF 500 ms (TIRF 100 ms is strictly coupled 1/5th of TIRF 500 ms; also include bio=8295 docked coverslip cap for TssA ceiling)
    for f in _samples(TIRF500_START, TIRF500_END):
        bf, _ = sfp.eval_bio_clock_from_timeline(f, timeline)
        m = tirf_eng.simulate_tirf_frame(bf, timeline, t_exp_s=0.500, seed=20261120 + f)
        for ch in CHANNELS:
            mod_acc["tirf_500ms"][ch].append(m[ch].ravel())
    m_tssa_ref = tirf_eng.simulate_tirf_frame(8295.0, timeline, t_exp_s=0.500, seed=20261120 + 8295)
    mod_acc["tirf_500ms"]["TssA"].append(m_tssa_ref["TssA"].ravel())

    # Confocal Raw & 3D Deconv
    for f in _samples(CONF_RAW_START, CONF_DEC_END):
        bf, _ = sfp.eval_bio_clock_from_timeline(f, timeline)
        vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
            bf, timeline, nz=sconf.NZ_OBJ_FINE, ny=sconf.NY_FINE, nx=sconf.NX_FINE,
            dx_nm=sconf.DX_FINE, dz_nm=sconf.DZ_FINE, z0_nm=-500.0,
            t_frame_base_s=0.100, n_diff_frames=1, exp_mult_map=sfp.EXP_MULT_CONF, illum_mult=5.0, seed=20261121 + f,
        )
        c_all = conf_eng.acquire_stack_and_deconv(
            vols,
            photon_mult=1.0,
            exposure_s={ch: 0.100 * float(sfp.EXP_MULT_CONF[ch]) for ch in CHANNELS},
            seed=20261120 + f * 7,
        )
        for ch in CHANNELS:
            mod_acc["conf_raw"][ch].append(c_all[ch]["mid_raw_e"].ravel())
            mod_acc["conf_deconv"][ch].append(c_all[ch]["mid_deconv_e"].ravel())

    # OMX Raw, 2D-SIM, 3D-SIM Mid, 3D-SIM MIP
    for f in _samples(OMX_RAW_START, OMX_RAW_END):
        bf, _ = sfp.eval_bio_clock_from_timeline(f, timeline)
        vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
            bf, timeline, nz=rsim.NZ_OMX, ny=rsim.NY_OMX20, nx=rsim.NX_OMX20,
            dx_nm=rsim.DX_SIM, dz_nm=rsim.DZ_SIM, z0_nm=rsim.Z0_OMX_NM,
            t_frame_base_s=0.010, n_diff_frames=1, exp_mult_map=sfp.EXP_MULT_OMX, illum_mult=1.0, seed=20261121 + f,
        )
        m = omx_eng.run_single_modality("raw", vols, sfp.EXP_MULT_OMX, seed=20261120 + f, raw_angle_idx=0, raw_phase_idx=1)
        for ch in CHANNELS:
            mod_acc["omx_raw"][ch].append(m[ch].ravel())

    for f in _samples(OMX_2D_START, OMX_2D_END):
        bf, _ = sfp.eval_bio_clock_from_timeline(f, timeline)
        vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
            bf, timeline, nz=rsim.NZ_OMX, ny=rsim.NY_OMX20, nx=rsim.NX_OMX20,
            dx_nm=rsim.DX_SIM, dz_nm=rsim.DZ_SIM, z0_nm=rsim.Z0_OMX_NM,
            t_frame_base_s=0.010, n_diff_frames=9, exp_mult_map=sfp.EXP_MULT_OMX, illum_mult=1.0, seed=20261121 + f,
        )
        m = omx_eng.run_single_modality("2dsim", vols, sfp.EXP_MULT_OMX, seed=20261120 + f)
        for ch in CHANNELS:
            mod_acc["omx_2dsim"][ch].append(m[ch].ravel())

    for mode_key, s_rng in (("omx_3dsim_mid", (OMX_3DMID_START, OMX_3DMID_END)), ("omx_3dsim_mip", (OMX_3DMIP_START, OMX_3DMIP_END))):
        for f in _samples(*s_rng):
            bf, _ = sfp.eval_bio_clock_from_timeline(f, timeline)
            vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
                bf, timeline, nz=rsim.NZ_OMX, ny=rsim.NY_OMX20, nx=rsim.NX_OMX20,
                dx_nm=rsim.DX_SIM, dz_nm=rsim.DZ_SIM, z0_nm=rsim.Z0_OMX_NM,
                t_frame_base_s=0.010, n_diff_frames=135, exp_mult_map=sfp.EXP_MULT_OMX, illum_mult=1.0, seed=20261121 + f,
            )
            m = omx_eng.run_single_modality(mode_key.replace("omx_", ""), vols, sfp.EXP_MULT_OMX, seed=20261120 + f)
            for ch in CHANNELS:
                mod_acc[mode_key][ch].append(m[ch].ravel())

    # 2D TIRF-SIM 9x100 ms (9x25 ms is strictly coupled 1/4th so brightness matches & Wiener noise stays honest)
    for f in _samples(TIRFSIM100_START, TIRFSIM100_END):
        bf, _ = sfp.eval_bio_clock_from_timeline(f, timeline)
        m = tirf_eng.simulate_tirf_sim_frame(bf, timeline, t_raw_s=0.100, seed=20261120 + f)
        for ch in CHANNELS:
            mod_acc["tirf_sim_100ms"][ch].append(m[ch].ravel())

    scales: dict[str, dict[str, float]] = {}
    for mkey, ch_lists in mod_acc.items():
        scales[mkey] = {}
        for ch in CHANNELS:
            arr = np.concatenate(ch_lists[ch])
            p999 = float(np.percentile(arr, 99.90))
            pmax = float(arr.max())
            scales[mkey][ch] = round(max(0.88 * pmax, p999, 1e-3), 4)

    # Strictly couple short exposures to matched long-exposure references so brightness & SNR differences stay physical
    scales["wf_20ms"] = {ch: round(v / 5.0, 4) for ch, v in scales["wf_100ms"].items()}
    scales["tirf_100ms"] = {ch: round(v / 5.0, 4) for ch, v in scales["tirf_500ms"].items()}
    scales["tirf_sim_25ms"] = {ch: round(v / 4.0, 4) for ch, v in scales["tirf_sim_100ms"].items()}

    with open(out_path, "w") as fs:
        json.dump(scales, fs, indent=2)
    print(f"[CALIBRATE] Saved {out_path} in {time.perf_counter()-t0:.1f}s:")
    for mk, sc_d in scales.items():
        print(f"  {mk:14s}: {sc_d}")
    return scales


def render_single_frame_data(
    f: int,
    timeline: dict,
    scales: dict,
    assets: dict,
    conf_eng: sconf.ConfocalSimulatorEngine,
    omx_eng: rsim.OMXSimV4Engine,
    tirf_eng: stirf.TirfSimulatorEngine,
    mapper: TileMapperCache,
    psf_fft_cache: dict,
    eevee_dir: str | None = None,
    buf_eevee: np.ndarray | None = None,
    res_w: int | None = None,
    res_h: int | None = None,
    model3d_dir: str | None = None,
    buf_tile0: np.ndarray | None = None,
    anchor_f: int | None = None,
) -> np.ndarray:
    """Compute one exact 1080p/4K uint8 frame across 3726..7700."""
    hud_h, hud_w = assets["base_3x2_rgba"].shape[:2]
    if res_w is None:
        res_w = int(hud_w)
    if res_h is None:
        res_h = int(hud_h)
    bf, spd = sfp.eval_bio_clock_from_timeline(f, timeline)
    t0_bio, _ = sfp.eval_bio_clock_from_timeline(LARGE_WF_START - 1, timeline)
    sec_int = max(0, int(round((bf - t0_bio) / 30.0)))
    spd_int = max(1, min(5, int(round(spd))))

    if LARGE_FADE_START <= f <= LARGE_WF_END:
        vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
            bf, timeline, nz=sconf.NZ_OBJ_FINE, ny=LARGE_NY_FINE, nx=LARGE_NX_FINE,
            dx_nm=sconf.DX_FINE, dz_nm=sconf.DZ_FINE, z0_nm=-500.0,
            t_frame_base_s=0.020, n_diff_frames=1, exp_mult_map=sfp.EXP_MULT_WF, illum_mult=1.0, seed=20261121 + f,
        )
        m_16 = simulate_widefield_5ch(
            vols, 0.020, sfp.EXP_MULT_WF, seed=20261120 + f,
            psf_fft_cache=psf_fft_cache, add_sensor_noise=False, return_fine_16nm=True,
        )
        raw_rgb = compose_large_merge_1080(
            m_16, scales["act10a"], sfp.DISP_MULT_WF, sconf.DX_FINE, mapper, res_w=res_w, res_h=res_h
        )
        lc_xy = assets["large_wf_card_xy"]
        sb_xy = assets["large_wf_sb_xy"]

        if f <= LARGE_FADE_END and eevee_dir:
            e_path = os.path.join(eevee_dir, f"frame_{f:05d}.png")
            if os.path.isfile(e_path):
                if buf_eevee is None or buf_eevee.size != res_w * res_h * 4:
                    buf_eevee = np.empty(res_w * res_h * 4, dtype=np.float32)
                load_into_buffer(e_path, buf_eevee, res_w, res_h)
                e_u8 = np.clip(np.rint(buf_eevee.reshape(res_h, res_w, 4)[::-1, :, :3] * 255.0), 0, 255).astype(np.uint8)
                u_fade = smoothstep((float(f) - float(LARGE_FADE_START)) / float(LARGE_FADE_END - LARGE_FADE_START))
                hud_op = smoothstep((float(f) - 3748.0) / 22.0)
                if hud_op > 0.001:
                    _alpha_over(raw_rgb, assets["large_wf_card_rgba"], x0=int(lc_xy[0]), y0=int(lc_xy[1]), opacity=hud_op)
                raw_rgb = np.clip(
                    np.rint((1.0 - u_fade) * e_u8.astype(np.float32) + u_fade * raw_rgb.astype(np.float32)), 0, 255
                ).astype(np.uint8)
                if hud_op > 0.001:
                    _alpha_over(raw_rgb, assets["large_wf_sb_rgba"], x0=int(sb_xy[0]), y0=int(sb_xy[1]), opacity=hud_op)
                    stamp_clock(raw_rgb, sec_int, assets, opacity=hud_op, speed_int=spd_int)
                _stamp_copyright(raw_rgb, assets)
                return raw_rgb

        _alpha_over(raw_rgb, assets["large_wf_card_rgba"], x0=int(lc_xy[0]), y0=int(lc_xy[1]))
        _alpha_over(raw_rgb, assets["large_wf_sb_rgba"], x0=int(sb_xy[0]), y0=int(sb_xy[1]))
        stamp_clock(raw_rgb, sec_int, assets, speed_int=spd_int)
        _stamp_copyright(raw_rgb, assets)
        return raw_rgb

    if SHRINK_START <= f <= SHRINK_END:
        vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
            bf, timeline, nz=sconf.NZ_OBJ_FINE, ny=SHRINK_NY_FINE, nx=LARGE_NX_FINE,
            dx_nm=sconf.DX_FINE, dz_nm=sconf.DZ_FINE, z0_nm=-500.0,
            t_frame_base_s=0.020, n_diff_frames=1, exp_mult_map=sfp.EXP_MULT_WF, illum_mult=1.0, seed=20261121 + f,
        )
        m_16 = simulate_widefield_5ch(
            vols, 0.020, sfp.EXP_MULT_WF, seed=20261120 + f,
            psf_fft_cache=psf_fft_cache, add_sensor_noise=False, return_fine_16nm=True,
        )
        large_u8 = compose_large_merge_1080(
            m_16, scales["act10a"], sfp.DISP_MULT_WF, sconf.DX_FINE, mapper, res_w=res_w, res_h=res_h
        )
        act10a_u8 = compose_3x2_image(
            m_16, scales["act10a"], sfp.DISP_MULT_WF, sconf.DX_FINE, mapper, bilinear=True, res_w=res_w, res_h=res_h
        )
        raw_rgb, u_pan = _blend_large_to_3x2_shrink(large_u8, act10a_u8, f)

        large_hud_op = 1.0 - smoothstep((float(f) - float(SHRINK_START)) / 12.0)
        panel_hud_op = smoothstep((float(f) - float(SHRINK_START + 15)) / float(max(1, SHRINK_END - SHRINK_START - 15)))
        if large_hud_op > 0.001:
            lc_xy = assets["large_wf_card_xy"]
            sb_xy = assets["large_wf_sb_xy"]
            _alpha_over(raw_rgb, assets["large_wf_card_rgba"], x0=int(lc_xy[0]), y0=int(lc_xy[1]), opacity=large_hud_op)
            _alpha_over(raw_rgb, assets["large_wf_sb_rgba"], x0=int(sb_xy[0]), y0=int(sb_xy[1]), opacity=large_hud_op)
        if panel_hud_op > 0.001:
            _alpha_over(raw_rgb, assets["base_3x2_rgba"], opacity=panel_hud_op)
            bxy = assets["banner_ideal_wf_xy"]
            _alpha_over(raw_rgb, assets["banner_ideal_wf_rgba"], x0=int(bxy[0]), y0=int(bxy[1]), opacity=panel_hud_op)
        stamp_clock(raw_rgb, sec_int, assets, opacity=1.0, speed_int=spd_int)
        _stamp_copyright(raw_rgb, assets)
        return raw_rgb

    if ACT10A_START <= f <= ACT10A_END:
        vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
            bf, timeline, nz=sconf.NZ_OBJ_FINE, ny=sconf.NY_FINE, nx=sconf.NX_FINE,
            dx_nm=sconf.DX_FINE, dz_nm=sconf.DZ_FINE, z0_nm=-500.0,
            t_frame_base_s=0.020, n_diff_frames=1, exp_mult_map=sfp.EXP_MULT_WF, illum_mult=1.0, seed=20261121 + f,
        )
        m_16 = simulate_widefield_5ch(
            vols, 0.020, sfp.EXP_MULT_WF, seed=20261120 + f,
            psf_fft_cache=psf_fft_cache, add_sensor_noise=False, return_fine_16nm=True,
        )
        raw_rgb = compose_3x2_image(
            m_16, scales["act10a"], sfp.DISP_MULT_WF, sconf.DX_FINE, mapper, bilinear=True, res_w=res_w, res_h=res_h
        )
        _apply_tile0_and_3x2_hud(raw_rgb, f, assets, model3d_dir, buf_tile0, res_w, res_h, anchor_f=anchor_f)
        bxy = assets["banner_ideal_wf_xy"]
        _alpha_over(raw_rgb, assets["banner_ideal_wf_rgba"], x0=int(bxy[0]), y0=int(bxy[1]))
        stamp_clock(raw_rgb, sec_int, assets, speed_int=spd_int)
        _stamp_copyright(raw_rgb, assets)
        return raw_rgb

    if PIX_RAMP_START <= f <= PIX_RAMP_END:
        # Smooth 15-frame transition: Act 10A fine 16.25 nm -> WF 20 ms 65 nm pixelated + Poisson/read noise
        u_r = float(f - (PIX_RAMP_START - 1)) / float(PIX_RAMP_END - (PIX_RAMP_START - 1))
        vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
            bf, timeline, nz=sconf.NZ_OBJ_FINE, ny=sconf.NY_FINE, nx=sconf.NX_FINE,
            dx_nm=sconf.DX_FINE, dz_nm=sconf.DZ_FINE, z0_nm=-500.0,
            t_frame_base_s=0.020, n_diff_frames=1, exp_mult_map=sfp.EXP_MULT_WF, illum_mult=1.0, seed=20261121 + f,
        )
        m_16 = simulate_widefield_5ch(
            vols, 0.020, sfp.EXP_MULT_WF, seed=20261120 + f,
            psf_fft_cache=psf_fft_cache, add_sensor_noise=False, return_fine_16nm=True,
        )
        m_65 = simulate_widefield_5ch(
            vols, 0.020, sfp.EXP_MULT_WF, seed=20261120 + f,
            psf_fft_cache=psf_fft_cache, add_sensor_noise=True, noise_amp=u_r, return_fine_16nm=False,
        )
        # Step coarse bin 1x -> 2x (32.5 nm) -> 4x (65 nm) across the 15-frame ramp while ramping noise 0 -> 1
        if u_r < 0.34:
            rgb_a = compose_3x2_image(
                m_16, scales["act10a"], sfp.DISP_MULT_WF, sconf.DX_FINE, mapper, bilinear=True, res_w=res_w, res_h=res_h
            )
            rgb_b = compose_3x2_image(
                m_65, scales["wf_20ms"], sfp.DISP_MULT_WF, sconf.PIXEL_NM_CONF, mapper, bilinear=False, res_w=res_w, res_h=res_h
            )
            w_b = smoothstep(u_r / 0.34) * 0.25
        elif u_r < 0.67:
            m_32 = {ch: arr.reshape(sconf.NY_FINE // 2, 2, sconf.NX_FINE // 2, 2).mean(axis=(1, 3)) for ch, arr in m_16.items()}
            rgb_a = compose_3x2_image(
                m_32, scales["act10a"], sfp.DISP_MULT_WF, 2.0 * sconf.DX_FINE, mapper, bilinear=False, res_w=res_w, res_h=res_h
            )
            rgb_b = compose_3x2_image(
                m_65, scales["wf_20ms"], sfp.DISP_MULT_WF, sconf.PIXEL_NM_CONF, mapper, bilinear=False, res_w=res_w, res_h=res_h
            )
            w_b = 0.25 + 0.45 * smoothstep((u_r - 0.34) / 0.33)
        else:
            m_32 = {ch: arr.reshape(sconf.NY_FINE // 2, 2, sconf.NX_FINE // 2, 2).mean(axis=(1, 3)) for ch, arr in m_16.items()}
            rgb_a = compose_3x2_image(
                m_32, scales["act10a"], sfp.DISP_MULT_WF, 2.0 * sconf.DX_FINE, mapper, bilinear=False, res_w=res_w, res_h=res_h
            )
            rgb_b = compose_3x2_image(
                m_65, scales["wf_20ms"], sfp.DISP_MULT_WF, sconf.PIXEL_NM_CONF, mapper, bilinear=False, res_w=res_w, res_h=res_h
            )
            w_b = 0.70 + 0.30 * smoothstep((u_r - 0.67) / 0.33)
        raw_rgb = np.clip(np.rint((1.0 - w_b) * rgb_a + w_b * rgb_b), 0, 255).astype(np.uint8)
        _apply_tile0_and_3x2_hud(raw_rgb, f, assets, model3d_dir, buf_tile0, res_w, res_h, anchor_f=anchor_f)
        ban_op = smoothstep(u_r)
        ixy = assets["banner_ideal_wf_xy"]
        bxy = assets["banner_wf_20ms_xy"]
        if (1.0 - ban_op) > 0.01:
            _alpha_over(raw_rgb, assets["banner_ideal_wf_rgba"], x0=int(ixy[0]), y0=int(ixy[1]), opacity=1.0 - ban_op)
        if ban_op > 0.01:
            _alpha_over(raw_rgb, assets["banner_wf_20ms_rgba"], x0=int(bxy[0]), y0=int(bxy[1]), opacity=ban_op)
        stamp_clock(raw_rgb, sec_int, assets, speed_int=spd_int)
        _stamp_copyright(raw_rgb, assets)
        return raw_rgb

    # --- 1 Hz Modality Segments (4251..7700) ---
    if f <= WF20_END:
        vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
            bf, timeline, nz=sconf.NZ_OBJ_FINE, ny=sconf.NY_FINE, nx=sconf.NX_FINE,
            dx_nm=sconf.DX_FINE, dz_nm=sconf.DZ_FINE, z0_nm=-500.0,
            t_frame_base_s=0.020, n_diff_frames=1, exp_mult_map=sfp.EXP_MULT_WF, illum_mult=1.0, seed=20261121 + f,
        )
        m = simulate_widefield_5ch(vols, 0.020, sfp.EXP_MULT_WF, seed=20261120 + f, psf_fft_cache=psf_fft_cache)
        sc_k, disp_m, dx_grid, bkey = "wf_20ms", sfp.DISP_MULT_WF, sconf.PIXEL_NM_CONF, "wf_20ms"
    elif f <= WF100_END:
        vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
            bf, timeline, nz=sconf.NZ_OBJ_FINE, ny=sconf.NY_FINE, nx=sconf.NX_FINE,
            dx_nm=sconf.DX_FINE, dz_nm=sconf.DZ_FINE, z0_nm=-500.0,
            t_frame_base_s=0.100, n_diff_frames=1, exp_mult_map=sfp.EXP_MULT_WF, illum_mult=1.0, seed=20261121 + f,
        )
        m = simulate_widefield_5ch(vols, 0.100, sfp.EXP_MULT_WF, seed=20261120 + f, psf_fft_cache=psf_fft_cache)
        sc_k, disp_m, dx_grid, bkey = "wf_100ms", sfp.DISP_MULT_WF, sconf.PIXEL_NM_CONF, "wf_100ms"
    elif f <= TIRF100_END:
        m = tirf_eng.simulate_tirf_frame(bf, timeline, t_exp_s=0.100, seed=20261120 + f)
        sc_k, disp_m, dx_grid, bkey = "tirf_100ms", stirf.DISP_MULT_TIRF, sconf.PIXEL_NM_CONF, "tirf_100ms"
    elif f <= TIRF500_END:
        m = tirf_eng.simulate_tirf_frame(bf, timeline, t_exp_s=0.500, seed=20261120 + f)
        sc_k, disp_m, dx_grid, bkey = "tirf_500ms", stirf.DISP_MULT_TIRF, sconf.PIXEL_NM_CONF, "tirf_500ms"
    elif f <= CONF_DEC_END:
        vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
            bf, timeline, nz=sconf.NZ_OBJ_FINE, ny=sconf.NY_FINE, nx=sconf.NX_FINE,
            dx_nm=sconf.DX_FINE, dz_nm=sconf.DZ_FINE, z0_nm=-500.0,
            t_frame_base_s=0.100, n_diff_frames=1, exp_mult_map=sfp.EXP_MULT_CONF, illum_mult=5.0, seed=20261121 + f,
        )
        is_dec = f >= CONF_DEC_START
        c_all = conf_eng.acquire_stack_and_deconv(
            vols,
            photon_mult=1.0,
            exposure_s={ch: 0.100 * float(sfp.EXP_MULT_CONF[ch]) for ch in CHANNELS},
            seed=20261120 + f * 7,
        )
        m = {ch: (c_all[ch]["mid_deconv_e"] if is_dec else c_all[ch]["mid_raw_e"]) for ch in CHANNELS}
        sc_k = "conf_deconv" if is_dec else "conf_raw"
        disp_m = sfp.DISP_MULT_CONF_DECONV if is_dec else sfp.DISP_MULT_CONF_RAW
        dx_grid, bkey = sconf.PIXEL_NM_CONF, sc_k
    elif f <= OMX_RAW_END:
        # OMX Raw uses bucket-anchored biology (caller handles bucket anchor) + per-20-frame (angle, phase) stripe
        ang_i = ((f - OMX_RAW_START) // 100) % 3
        ph_i = ((f - OMX_RAW_START) // 20) % 5
        vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
            bf, timeline, nz=rsim.NZ_OMX, ny=rsim.NY_OMX20, nx=rsim.NX_OMX20,
            dx_nm=rsim.DX_SIM, dz_nm=rsim.DZ_SIM, z0_nm=rsim.Z0_OMX_NM,
            t_frame_base_s=0.010, n_diff_frames=1, exp_mult_map=sfp.EXP_MULT_OMX, illum_mult=1.0, seed=20261121 + (f - (f - OMX_RAW_START) % STEP_FRAMES),
        )
        m = omx_eng.run_single_modality("raw", vols, sfp.EXP_MULT_OMX, seed=20261120 + f, raw_angle_idx=ang_i, raw_phase_idx=ph_i)
        sc_k, disp_m, dx_grid, bkey = "omx_raw", sfp.DISP_MULT_OMX, 80.0, "omx_raw"
    elif f <= OMX_2D_END:
        vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
            bf, timeline, nz=rsim.NZ_OMX, ny=rsim.NY_OMX20, nx=rsim.NX_OMX20,
            dx_nm=rsim.DX_SIM, dz_nm=rsim.DZ_SIM, z0_nm=rsim.Z0_OMX_NM,
            t_frame_base_s=0.010, n_diff_frames=9, exp_mult_map=sfp.EXP_MULT_OMX, illum_mult=1.0, seed=20261121 + f,
        )
        m = omx_eng.run_single_modality("2dsim", vols, sfp.EXP_MULT_OMX, seed=20261120 + f)
        sc_k, disp_m, dx_grid, bkey = "omx_2dsim", sfp.DISP_MULT_OMX, 40.0, "omx_2dsim"
    elif f <= OMX_3DMID_END:
        vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
            bf, timeline, nz=rsim.NZ_OMX, ny=rsim.NY_OMX20, nx=rsim.NX_OMX20,
            dx_nm=rsim.DX_SIM, dz_nm=rsim.DZ_SIM, z0_nm=rsim.Z0_OMX_NM,
            t_frame_base_s=0.010, n_diff_frames=135, exp_mult_map=sfp.EXP_MULT_OMX, illum_mult=1.0, seed=20261121 + f,
        )
        m = omx_eng.run_single_modality("3dsim_mid", vols, sfp.EXP_MULT_OMX, seed=20261120 + f)
        sc_k, disp_m, dx_grid, bkey = "omx_3dsim_mid", sfp.DISP_MULT_OMX, 40.0, "omx_3dsim_mid"
    elif f <= OMX_3DMIP_END:
        vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
            bf, timeline, nz=rsim.NZ_OMX, ny=rsim.NY_OMX20, nx=rsim.NX_OMX20,
            dx_nm=rsim.DX_SIM, dz_nm=rsim.DZ_SIM, z0_nm=rsim.Z0_OMX_NM,
            t_frame_base_s=0.010, n_diff_frames=135, exp_mult_map=sfp.EXP_MULT_OMX, illum_mult=1.0, seed=20261121 + f,
        )
        m = omx_eng.run_single_modality("3dsim_mip", vols, sfp.EXP_MULT_OMX, seed=20261120 + f)
        sc_k, disp_m, dx_grid, bkey = "omx_3dsim_mip", sfp.DISP_MULT_OMX, 40.0, "omx_3dsim_mip"
    elif f <= TIRFSIM25_END:
        m = tirf_eng.simulate_tirf_sim_frame(bf, timeline, t_raw_s=0.025, seed=20261120 + f)
        sc_k, disp_m, dx_grid, bkey = "tirf_sim_25ms", stirf.DISP_MULT_TIRF_SIM, 32.5, "tirf_sim_25ms"
    else:
        m = tirf_eng.simulate_tirf_sim_frame(bf, timeline, t_raw_s=0.100, seed=20261120 + f)
        sc_k, disp_m, dx_grid, bkey = "tirf_sim_100ms", stirf.DISP_MULT_TIRF_SIM, 32.5, "tirf_sim_100ms"

    raw_rgb = compose_3x2_image(m, scales[sc_k], disp_m, dx_grid, mapper, bilinear=False, res_w=res_w, res_h=res_h)
    _apply_tile0_and_3x2_hud(raw_rgb, f, assets, model3d_dir, buf_tile0, res_w, res_h, anchor_f=anchor_f)
    bxy = assets[f"banner_{bkey}_xy"]
    _alpha_over(raw_rgb, assets[f"banner_{bkey}_rgba"], x0=int(bxy[0]), y0=int(bxy[1]))
    stamp_clock(raw_rgb, sec_int, assets, speed_int=spd_int)
    _stamp_copyright(raw_rgb, assets)
    return raw_rgb


def _build_buckets(start_f: int, end_f: int) -> list[tuple[str, list[int]]]:
    """Partition requested frame range cleanly into exact 30 fps frames and 1 Hz 6-frame buckets."""
    tasks = []
    # Continuous 30 fps segments
    for f in range(max(LARGE_FADE_START, start_f), min(PIX_RAMP_END, end_f) + 1):
        tasks.append(("single", [f]))

    # Exact 6-frame 1 Hz buckets aligned to each modality window
    for w0, w1, is_omx_raw in (
        (WF20_START, WF20_END, False),
        (WF100_START, WF100_END, False),
        (TIRF100_START, TIRF100_END, False),
        (TIRF500_START, TIRF500_END, False),
        (CONF_RAW_START, CONF_RAW_END, False),
        (CONF_DEC_START, CONF_DEC_END, False),
        (OMX_RAW_START, OMX_RAW_END, True),
        (OMX_2D_START, OMX_2D_END, False),
        (OMX_3DMID_START, OMX_3DMID_END, False),
        (OMX_3DMIP_START, OMX_3DMIP_END, False),
        (TIRFSIM25_START, TIRFSIM25_END, False),
        (TIRFSIM100_START, TIRFSIM100_END, False),
    ):
        for b0 in range(w0, w1 + 1, STEP_FRAMES):
            b1 = min(w1, b0 + STEP_FRAMES - 1)
            fs = [f for f in range(b0, b1 + 1) if start_f <= f <= end_f]
            if not fs:
                continue
            tasks.append(("omx_raw_bucket" if is_omx_raw else "bucket", fs))
    return tasks


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description="v4.2 pure-NumPy fluorescence/TIRF/confocal/SIM/TIRF-SIM worker.")
    ap.add_argument("--calibrate-only", action="store_true", help="Calibrate v4_fluor_scales.json and exit")
    ap.add_argument("--frames", default="", help="Comma-separated exact frames to render")
    ap.add_argument("--start", type=int, default=LARGE_FADE_START, help="First frame (default: 3726)")
    ap.add_argument("--end", type=int, default=TIRFSIM100_END, help="Last frame (default: 7700)")
    ap.add_argument("--out-dir", default="", help="Output directory for PNGs")
    ap.add_argument("--eevee-dir", default="", help="Optional directory containing frame_03726..03770.png")
    ap.add_argument("--model3d-dir", default="", help="Optional directory containing Tile 0 3D model frames (>= 3960)")
    ap.add_argument("--timeline", default=DEFAULT_TIMELINE)
    ap.add_argument("--scales", default=DEFAULT_SCALES)
    ap.add_argument("--hud-assets", default=DEFAULT_HUD_ASSETS)
    ap.add_argument("--res-w", type=int, default=0, help="Target width in px (0 = auto from --hud-assets)")
    ap.add_argument("--res-h", type=int, default=0, help="Target height in px (0 = auto from --hud-assets)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    with open(args.timeline, "r") as ft:
        timeline = json.load(ft)

    conf_eng = sconf.ConfocalSimulatorEngine(channels=CHANNELS)
    omx_eng = rsim.OMXSimV4Engine(channels=CHANNELS)
    tirf_eng = stirf.TirfSimulatorEngine(channels=CHANNELS)
    psf_fft_cache: dict = {}

    if args.calibrate_only:
        calibrate_all_scales(timeline, conf_eng, omx_eng, tirf_eng, psf_fft_cache, args.scales)
        return 0

    if not args.out_dir:
        raise ValueError("--out-dir is required unless --calibrate-only is set")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.scales, "r") as fsc:
        scales = json.load(fsc)
    hud_npz = np.load(args.hud_assets)
    assets = {k: hud_npz[k] for k in hud_npz.files}
    hud_h, hud_w = assets["base_3x2_rgba"].shape[:2]
    res_w = int(args.res_w) if args.res_w > 0 else int(hud_w)
    res_h = int(args.res_h) if args.res_h > 0 else int(hud_h)
    if (res_w, res_h) != (int(hud_w), int(hud_h)):
        raise ValueError(
            f"Target resolution ({res_w}x{res_h}) does not match HUD assets ({hud_w}x{hud_h}) in {args.hud_assets}"
        )
    mapper = TileMapperCache()
    raw_png = np.zeros((res_h, 1 + res_w * 3), dtype=np.uint8)
    buf_eevee = np.empty(res_w * res_h * 4, dtype=np.float32)
    buf_tile0 = np.empty((res_h // 2) * (res_w // 3) * 4, dtype=np.float32)
    eevee_dir = args.eevee_dir or args.out_dir
    model3d_dir = args.model3d_dir or ""

    t0 = time.perf_counter()
    written = 0

    if args.frames.strip():
        req_fs = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
        for f in req_fs:
            out_p = os.path.join(args.out_dir, f"frame_{f:05d}.png")
            if (not args.overwrite) and os.path.isfile(out_p) and os.path.getsize(out_p) > 1024:
                continue
            rgb = render_single_frame_data(
                f, timeline, scales, assets, conf_eng, omx_eng, tirf_eng, mapper, psf_fft_cache,
                eevee_dir, buf_eevee, res_w=res_w, res_h=res_h,
                model3d_dir=model3d_dir, buf_tile0=buf_tile0,
            )
            save_png_u8(rgb, out_p, raw_buf=raw_png)
            written += 1
        print(f"RENDER_FLUOR_V4_FRAMES_OK ({res_w}x{res_h}): written={written}/{len(req_fs)} in {time.perf_counter()-t0:.1f}s", flush=True)
        return 0

    tasks = _build_buckets(args.start, args.end)
    for kind, fs in tasks:
        out_paths = [os.path.join(args.out_dir, f"frame_{f:05d}.png") for f in fs]
        if (not args.overwrite) and all(os.path.isfile(p) and os.path.getsize(p) > 1024 for p in out_paths):
            continue

        if kind == "single":
            rgb = render_single_frame_data(
                fs[0], timeline, scales, assets, conf_eng, omx_eng, tirf_eng, mapper, psf_fft_cache,
                eevee_dir, buf_eevee, res_w=res_w, res_h=res_h,
                model3d_dir=model3d_dir, buf_tile0=buf_tile0,
            )
            save_png_u8(rgb, out_paths[0], raw_buf=raw_png)
            written += 1
        elif kind == "bucket":
            f_anchor = _bucket_anchor_for_frame(fs[0])
            rgb = render_single_frame_data(
                f_anchor, timeline, scales, assets, conf_eng, omx_eng, tirf_eng, mapper, psf_fft_cache,
                eevee_dir, buf_eevee, res_w=res_w, res_h=res_h,
                model3d_dir=model3d_dir, buf_tile0=buf_tile0, anchor_f=f_anchor,
            )
            save_png_u8(rgb, out_paths[0], raw_buf=raw_png)
            for op in out_paths[1:]:
                shutil.copyfile(out_paths[0], op)
            written += len(out_paths)
        elif kind == "omx_raw_bucket":
            b0 = OMX_RAW_START + ((fs[0] - OMX_RAW_START) // STEP_FRAMES) * STEP_FRAMES
            bf, spd = sfp.eval_bio_clock_from_timeline(b0, timeline)
            t0_bio, _ = sfp.eval_bio_clock_from_timeline(LARGE_WF_START - 1, timeline)
            sec_int = max(0, int(round((bf - t0_bio) / 30.0)))
            spd_int = max(1, min(5, int(round(spd))))
            vols, _ = sfp.generate_5ch_volumes_at_bio_frame(
                bf, timeline, nz=rsim.NZ_OMX, ny=rsim.NY_OMX20, nx=rsim.NX_OMX20,
                dx_nm=rsim.DX_SIM, dz_nm=rsim.DZ_SIM, z0_nm=rsim.Z0_OMX_NM,
                t_frame_base_s=0.010, n_diff_frames=1, exp_mult_map=sfp.EXP_MULT_OMX, illum_mult=1.0, seed=20261121 + b0,
            )
            stripe_cache = {}
            for f_i, out_p in zip(fs, out_paths):
                ang_i = ((f_i - OMX_RAW_START) // 100) % 3
                ph_i = ((f_i - OMX_RAW_START) // 20) % 5
                sk = (ang_i, ph_i)
                if sk not in stripe_cache:
                    m = omx_eng.run_single_modality("raw", vols, sfp.EXP_MULT_OMX, seed=20261120 + b0 + ang_i * 7 + ph_i, raw_angle_idx=ang_i, raw_phase_idx=ph_i)
                    rgb_s = compose_3x2_image(
                        m, scales["omx_raw"], sfp.DISP_MULT_OMX, 80.0, mapper, bilinear=False, res_w=res_w, res_h=res_h
                    )
                    _apply_tile0_and_3x2_hud(rgb_s, f_i, assets, model3d_dir, buf_tile0, res_w, res_h, anchor_f=b0)
                    bxy = assets["banner_omx_raw_xy"]
                    _alpha_over(rgb_s, assets["banner_omx_raw_rgba"], x0=int(bxy[0]), y0=int(bxy[1]))
                    stamp_clock(rgb_s, sec_int, assets, speed_int=spd_int)
                    _stamp_copyright(rgb_s, assets)
                    stripe_cache[sk] = rgb_s
                save_png_u8(stripe_cache[sk], out_p, raw_buf=raw_png)
                written += 1

    print(f"RENDER_FLUOR_V4_WORKER_OK ({res_w}x{res_h}): range={args.start}..{args.end}, written={written} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
