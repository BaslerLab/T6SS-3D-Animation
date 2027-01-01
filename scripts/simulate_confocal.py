# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""First-principles CrestOptics X-Light Spinning Disk Confocal + 5-slice 3D RL Deconvolution simulator.

Models:
- Objective: 100x / 1.45 NA Oil (n_imm = 1.515)
- Spinning disk: CrestOptics X-Light, 50 um pinholes (250 nm object radius @ 100x, ~1.15 AU @ 515 nm),
  250 um pinhole pitch (4.0% geometric pinhole cross-talk fill factor)
- Detector: Teledyne Photometrics Kinetix 16-bit Dynamic Range mode
  (65 nm object pixel, 95% QE, 15,000 e- full well, 1.6 e- RMS read noise, 1.03 e-/px/s dark current,
   0.23 e-/ADU quantization, 100 ms exposure, 5x illumination boost = 25x baseline 20 ms 1x widefield yield)
- Deconvolution: Bertero-Boccacci boundary-normalized 3D Richardson-Lucy with edge-preserving TV damping
  (Dey et al. 2006) across the 5-slice Z-stack (dz = 200 nm, centered at y_depth = 0).

Pure NumPy + stdlib (compatible with Blender headless Python / pixi environment).
"""

import argparse
import numpy as np

# Optical & Kinetix 16-bit Dynamic Range specifications
NA_CONF = 1.45
N_IMM = 1.515
PINHOLE_UM = 50.0
PITCH_UM = 250.0
MAGNIFICATION = 100.0
PINHOLE_OBJ_RAD_NM = 0.5 * (PINHOLE_UM * 1000.0 / MAGNIFICATION)  # 250.0 nm radius at sample plane
PINHOLE_XTALK = (PINHOLE_UM / PITCH_UM) ** 2  # 0.04 (250 um spacing)

PIXEL_NM_CONF = 65.0
SUB_CONF = 4
DX_FINE = PIXEL_NM_CONF / float(SUB_CONF)  # 16.25 nm fine simulation grid

# 5-slice Z-stack (-400, -200, 0, +200, +400 nm) extracted from 11 x 100 nm object bands (-500..+500 nm)
NZ_OBJ_FINE = 11
DZ_FINE = 100.0
NZ_STACK = 5
DZ_STACK = 200.0
STACK_FINE_INDICES = (1, 3, 5, 7, 9)  # z = -400, -200, 0, +200, +400 nm

# Camera & acquisition defaults (Kinetix 16-bit Dynamic Range Mode @ 100 ms, 5x illumination)
KINETIX_QE = 0.95
FULL_WELL_16BIT_E = 15000.0
READ_NOISE_16BIT_E = 1.60
DARK_CURRENT_E_PER_S = 1.03
CONV_GAIN_16BIT_E_PER_ADU = 0.23
PEDESTAL_E = 1.50
CONF_EXP_MS = 100.0
CONF_ILLUM_MULT = 5.0
CONF_PHOTON_MULT = (CONF_EXP_MS / 20.0) * CONF_ILLUM_MULT  # 25.0x vs 20 ms 1x baseline

# Grid covering exact ~2795 x 2340 nm FOV (~20% smaller cell inside 640x540 tile)
NX_CONF = 43   # 43 * 65 = 2795 nm
NY_CONF = 36   # 36 * 65 = 2340 nm
NX_FINE = NX_CONF * SUB_CONF  # 172
NY_FINE = NY_CONF * SUB_CONF  # 144

CH_SPECTRA = {
    "TssB": {"lam_ex": 488.0, "lam_em": 515.0},
    "ClpV": {"lam_ex": 561.0, "lam_em": 610.0},
    "TssG": {"lam_ex": 488.0, "lam_em": 515.0},
    "TssM": {"lam_ex": 488.0, "lam_em": 515.0},
    "TssA": {"lam_ex": 488.0, "lam_em": 515.0},
}


def build_widefield_psf_3d(
    lam_nm: float,
    nz: int,
    ny: int,
    nx: int,
    dz: float,
    dx: float,
    na: float = NA_CONF,
    n_imm: float = N_IMM,
) -> np.ndarray:
    """Coherent-pupil 3D widefield PSF h[iz, iy, ix] centered at (0,0,0), sum_{y,x} h[iz] == 1."""
    fy = np.fft.fftfreq(ny, dx)
    fx = np.fft.fftfreq(nx, dx)
    Fy, Fx = np.meshgrid(fy, fx, indexing="ij")
    u2 = Fy**2 + Fx**2
    u_max = na / lam_nm
    mask = u2 <= (u_max**2)
    kz_pupil = np.sqrt(np.maximum((n_imm / lam_nm) ** 2 - u2, 0.0))

    iz_idx = (np.arange(nz) + nz // 2) % nz - (nz // 2)
    dz_arr = iz_idx * dz
    phase = 2.0 * np.pi * dz_arr[:, None, None] * kz_pupil[None, :, :]
    pupil = np.where(mask[None, :, :], np.exp(1j * phase), 0.0)
    h = np.abs(np.fft.ifft2(pupil, axes=(1, 2))) ** 2
    h /= float(h[0].sum())
    return h.astype(np.float64)


def build_confocal_psf_3d(
    lam_ex: float,
    lam_em: float,
    nz: int = 24,
    ny: int = NY_FINE,
    nx: int = NX_FINE,
    dz: float = DZ_FINE,
    dx: float = DX_FINE,
    pinhole_rad_nm: float = PINHOLE_OBJ_RAD_NM,
    xtalk: float = PINHOLE_XTALK,
) -> tuple[np.ndarray, float]:
    """First-principles CrestOptics spinning-disk 3D confocal PSF h_conf[iz, iy, ix].

    h_conf(z, r) = h_ex(z, r) * [ (1 - xtalk) * (h_em * P_disk)(z, r) + xtalk ].
    Sum_{y,x} h_conf(0, y, x) equals physical pinhole transmission eta_pin (< 1.0).
    Out-of-focus planes decay naturally in integrated transmission (optical sectioning).
    """
    h_ex = build_widefield_psf_3d(lam_ex, nz=nz, ny=ny, nx=nx, dz=dz, dx=dx)
    h_em = build_widefield_psf_3d(lam_em, nz=nz, ny=ny, nx=nx, dz=dz, dx=dx)

    iy_idx = (np.arange(ny) + ny // 2) % ny - (ny // 2)
    ix_idx = (np.arange(nx) + nx // 2) % nx - (nx // 2)
    Yy, Xx = np.meshgrid(iy_idx * dx, ix_idx * dx, indexing="ij")
    r_nm = np.sqrt(Yy**2 + Xx**2)
    pin_mask = (r_nm <= pinhole_rad_nm).astype(np.float64)

    P_fft = np.fft.rfft2(pin_mask)
    H_em_fft = np.fft.rfft2(h_em, axes=(-2, -1))
    h_pin = np.fft.irfft2(H_em_fft * P_fft[None, :, :], s=(ny, nx), axes=(-2, -1))
    h_pin = np.clip(h_pin, 0.0, 1.0)

    h_det = (1.0 - xtalk) * h_pin + xtalk
    h_conf = np.maximum(h_ex * h_det, 0.0)
    eta_pin = float(h_conf[0].sum())
    return h_conf.astype(np.float32), eta_pin


def _bin_fine_to_65(arr_fine: np.ndarray) -> np.ndarray:
    """Exact 4x4 sum binning (16.25 nm -> 65.0 nm) conserving photoelectrons per pixel."""
    lead = arr_fine.shape[:-2]
    ny, nx = arr_fine.shape[-2], arr_fine.shape[-1]
    return arr_fine.reshape(lead + (ny // SUB_CONF, SUB_CONF, nx // SUB_CONF, SUB_CONF)).sum(axis=(-3, -1))


def deconvolve_confocal_rl_3d(
    stack_obs: np.ndarray,
    h_65_3d: np.ndarray,
    n_iter: int = 15,
    lambda_tv: float = 0.0025,
    bg_floor_e: float = 1.0,
) -> np.ndarray:
    """Boundary-normalized 3D Richardson-Lucy deconvolution with TV damping (Dey et al. 2006).

    Reconstructs a 7-slice volume (z = -600..+600 nm) from 5 observed Z-stack planes
    (z = -400..+400 nm) using zero-padded non-circular FFTs so +/-400 nm Z edges
    never wrap into z = 0, then returns the 5 corresponding slices (index 1..5, center=2).
    """
    nz_obs, ny, nx = stack_obs.shape  # (5, 36, 43)
    nz_rec = nz_obs + 2               # 7 slices (-600..+600 nm) capture +/-200 nm cell tails
    # Zero-padded dimensions guarantee zero circular wraparound across full kernel & object span:
    # ny_p >= ny + ny//2*2 = 72, nx_p >= nx + nx//2*2 = 86 (use 96 -> clean factors & ample margin)
    nz_p, ny_p, nx_p = 16, 72, 96

    # Wrap centered 3D PSF cleanly around (0, 0, 0) into padded FFT buffer
    nz_h = h_65_3d.shape[0]
    hy_pos = ny // 2
    hy_neg = ny - hy_pos
    hx_pos = (nx + 1) // 2
    hx_neg = nx - hx_pos

    def _place_xy_quads(src_2d, dst_2d):
        dst_2d[:hy_pos, :hx_pos] = src_2d[:hy_pos, :hx_pos]
        dst_2d[:hy_pos, -hx_neg:] = src_2d[:hy_pos, -hx_neg:]
        dst_2d[-hy_neg:, :hx_pos] = src_2d[-hy_neg:, :hx_pos]
        dst_2d[-hy_neg:, -hx_neg:] = src_2d[-hy_neg:, -hx_neg:]

    h_pad = np.zeros((nz_p, ny_p, nx_p), dtype=np.float32)
    _place_xy_quads(h_65_3d[0], h_pad[0])
    for k in range(1, min(6, nz_h // 2)):
        _place_xy_quads(h_65_3d[k], h_pad[k])
        _place_xy_quads(h_65_3d[-k], h_pad[-k])
    h_pad /= max(float(h_pad.sum()), 1e-12)

    H_fft = np.fft.rfftn(h_pad).astype(np.complex64)
    H_conj = np.conj(H_fft)

    # Observation mask covering the 5 measured slices inside the 7-slice reconstruction box [1..5]
    mask = np.zeros((nz_p, ny_p, nx_p), dtype=np.float32)
    mask[1 : 1 + nz_obs, :ny, :nx] = 1.0
    g_pad = np.zeros((nz_p, ny_p, nx_p), dtype=np.float32)
    g_pad[1 : 1 + nz_obs, :ny, :nx] = np.maximum(stack_obs, 0.0)

    # Normalization weight W(r) = (H^T * M)(r) prevents edge blowup where slices lie near boundaries
    W_full = np.fft.irfftn(np.fft.rfftn(mask) * H_conj, s=(nz_p, ny_p, nx_p), axes=(0, 1, 2)).real.astype(np.float32)
    w_clip = max(float(W_full[1 : 1 + nz_obs, :ny, :nx].min()), 0.15 * float(W_full.max()))
    W_rec = np.maximum(W_full[:nz_rec, :ny, :nx], w_clip)

    # Smooth initialization from observed stack (pad boundary Z slices gently from neighbors)
    f = np.zeros((nz_p, ny_p, nx_p), dtype=np.float32)
    f[1 : 1 + nz_obs, :ny, :nx] = np.maximum(stack_obs, bg_floor_e)
    f[0, :ny, :nx] = 0.5 * f[1, :ny, :nx]
    f[nz_rec - 1, :ny, :nx] = 0.5 * f[nz_rec - 2, :ny, :nx]

    eps = np.float32(1e-6)
    dz_weight = np.float32(PIXEL_NM_CONF / DZ_STACK)  # isotropic gradient weighting (65/200)

    for _ in range(n_iter):
        pred = np.fft.irfftn(np.fft.rfftn(f) * H_fft, s=(nz_p, ny_p, nx_p), axes=(0, 1, 2)).real + bg_floor_e
        ratio = np.where(mask > 0.5, g_pad / np.maximum(pred, eps), np.float32(0.0))
        corr = np.fft.irfftn(np.fft.rfftn(ratio) * H_conj, s=(nz_p, ny_p, nx_p), axes=(0, 1, 2)).real

        f_sub = f[:nz_rec, :ny, :nx]
        c_sub = corr[:nz_rec, :ny, :nx]

        if lambda_tv > 0.0:
            gz = np.zeros_like(f_sub)
            gy = np.zeros_like(f_sub)
            gx = np.zeros_like(f_sub)
            gz[:-1] = (f_sub[1:] - f_sub[:-1]) * dz_weight
            gy[:, :-1, :] = f_sub[:, 1:, :] - f_sub[:, :-1, :]
            gx[:, :, :-1] = f_sub[:, :, 1:] - f_sub[:, :, :-1]
            gnorm = np.sqrt(gz * gz + gy * gy + gx * gx + np.float32(1e-4))
            nz_g, ny_g, nx_g = gz / gnorm, gy / gnorm, gx / gnorm
            div = np.zeros_like(f_sub)
            div[0] = nz_g[0] * dz_weight
            div[1:] = (nz_g[1:] - nz_g[:-1]) * dz_weight
            div[:, 0, :] += gy[:, 0, :] / gnorm[:, 0, :]
            div[:, 1:, :] += ny_g[:, 1:, :] - ny_g[:, :-1, :]
            div[:, :, 0] += gx[:, :, 0] / gnorm[:, :, 0]
            div[:, :, 1:] += nx_g[:, :, 1:] - nx_g[:, :, :-1]
            denom = np.maximum(W_rec - np.float32(lambda_tv) * div, np.float32(0.15 * w_clip))
        else:
            denom = W_rec

        f_new = np.maximum(f_sub * (c_sub / denom), np.float32(0.0))
        f[:nz_rec, :ny, :nx] = f_new

    return f[1 : 1 + nz_obs, :ny, :nx].copy()


class ConfocalSimulatorEngine:
    """Reusable 5-channel CrestOptics Confocal + 5-slice 3D RL Deconvolution Engine."""

    def __init__(self, channels: tuple[str, ...] = ("ClpV", "TssB", "TssM", "TssG", "TssA")):
        self.channels = tuple(channels)
        self.nz_pad = 24  # covers +/- 1200 nm without Z wrap between z=-500 and z=+500
        self.psfs_fine = {}
        self.psfs_fft = {}
        self.psfs_65 = {}
        self.eta_pin = {}

        for ch in self.channels:
            spec = CH_SPECTRA[ch]
            h_f, eta = build_confocal_psf_3d(spec["lam_ex"], spec["lam_em"], nz=self.nz_pad)
            self.psfs_fine[ch] = h_f
            self.psfs_fft[ch] = np.fft.rfftn(h_f).astype(np.complex64)
            self.eta_pin[ch] = eta

            # Integrate over uniform 4x4 subpixel source offsets in pixel (0,0) -> symmetric 65nm PSF, then take 200nm Z steps
            h_b = np.zeros((self.nz_pad, NY_CONF, NX_CONF), dtype=np.float64)
            for sy in range(SUB_CONF):
                for sx in range(SUB_CONF):
                    h_b += _bin_fine_to_65(np.roll(h_f, shift=(sy, sx), axis=(-2, -1)))
            h_b /= float(SUB_CONF * SUB_CONF)
            self.psfs_65[ch] = h_b[::2].astype(np.float32)  # (12, 36, 43) on exact 200 nm Z steps!

    def acquire_stack_and_deconv(
        self,
        obj_fine_e20ms: dict[str, np.ndarray],
        photon_mult: float = CONF_PHOTON_MULT,
        exposure_s: float | dict[str, float] = CONF_EXP_MS * 1e-3,
        seed: int = 20261121,
        n_rl_iter: int = 15,
        lambda_tv: float = 0.0025,
    ) -> dict[str, dict]:
        """Forward-simulate noisy 5-slice 16-bit Kinetix confocal stacks & 3D RL deconv.

        Args:
            obj_fine_e20ms: dict mapping ch -> float32 array (11, 144, 172) in baseline 20ms-1x photoelectrons
                            (sum over 4x4 fine pixels = expected e-/65nm pixel).
            photon_mult: scalar multiplier for exposure & illumination (25.0 = 100ms * 5x illum).
            exposure_s: scalar exposure time (s) or per-channel dict for accurate dark current noise.
        Returns:
            dict per channel with "stack_raw_e" (5,36,43), "mid_raw_e" (36,43),
            "stack_deconv_e" (5,36,43), "mid_deconv_e" (36,43), and photon/SNR metrics.
        """
        rng = np.random.default_rng(seed)
        out = {}

        for ch in self.channels:
            exp_ch = float(exposure_s[ch]) if isinstance(exposure_s, dict) else float(exposure_s)
            sigma_read = float(np.sqrt(READ_NOISE_16BIT_E**2 + DARK_CURRENT_E_PER_S * exp_ch))
            vol_in = np.asarray(obj_fine_e20ms[ch], dtype=np.float32) * np.float32(photon_mult)
            pad_vol = np.zeros((self.nz_pad, NY_FINE, NX_FINE), dtype=np.float32)
            # Place 11 x 100 nm slices [-500..+500] at indices [6..16], so center z=0 is index 11
            z_base = 6
            pad_vol[z_base : z_base + NZ_OBJ_FINE] = vol_in

            conv_fine = np.fft.irfftn(
                np.fft.rfftn(pad_vol) * self.psfs_fft[ch],
                s=(self.nz_pad, NY_FINE, NX_FINE),
                axes=(0, 1, 2),
            ).real

            # Extract 5 Z-stack planes z = (-400, -200, 0, +200, +400) -> fine offsets (1, 3, 5, 7, 9)
            stack_fine = conv_fine[[z_base + idx for idx in STACK_FINE_INDICES]]
            mu_e = np.maximum(_bin_fine_to_65(stack_fine), 0.0)

            pois_e = rng.poisson(mu_e).astype(np.float64)
            gauss_e = rng.normal(0.0, sigma_read, size=mu_e.shape)
            raw_e = np.clip(pois_e + gauss_e + PEDESTAL_E, 0.0, FULL_WELL_16BIT_E)
            # 16-bit Kinetix ADC quantization (0.23 e-/ADU)
            adu = np.rint(raw_e / CONV_GAIN_16BIT_E_PER_ADU)
            quant_e = np.maximum(adu * CONV_GAIN_16BIT_E_PER_ADU - PEDESTAL_E, 0.0).astype(np.float32)

            deconv_stack = deconvolve_confocal_rl_3d(
                quant_e,
                self.psfs_65[ch],
                n_iter=n_rl_iter,
                lambda_tv=lambda_tv,
                bg_floor_e=max(0.8, 0.5 * sigma_read),
            )

            mu_mid = mu_e[2]
            peak_mu = float(mu_mid.max())
            peak_raw = float(quant_e[2].max())
            peak_deconv = float(deconv_stack[2].max())
            snr_raw = peak_mu / max(np.sqrt(peak_mu + sigma_read**2), 1e-6)
            out[ch] = {
                "mu_mid_e": mu_mid.astype(np.float32),
                "stack_raw_e": quant_e,
                "mid_raw_e": quant_e[2],
                "stack_deconv_e": deconv_stack,
                "mid_deconv_e": deconv_stack[2],
                "peak_mu_e": peak_mu,
                "peak_raw_e": peak_raw,
                "peak_deconv_e": peak_deconv,
                "peak_snr_raw": float(snr_raw),
                "saturated_px": int((raw_e >= FULL_WELL_16BIT_E - 1e-3).sum()),
            }
        return out


def _measure_fwhm_1d(profile: np.ndarray, step: float) -> float:
    p = profile / max(float(profile.max()), 1e-12)
    i0 = int(np.argmax(p))
    # Scan left & right from peak with linear interpolation at 0.5
    def _half(idxs):
        for k in range(len(idxs) - 1):
            a, b = idxs[k], idxs[k + 1]
            if p[a] >= 0.5 > p[b]:
                frac = (p[a] - 0.5) / max(p[a] - p[b], 1e-12)
                return k + frac
        return float(len(idxs))

    left = _half(list(range(i0, -1, -1)))
    right = _half(list(range(i0, len(p))))
    return (left + right) * step


def run_selftest() -> int:
    eng = ConfocalSimulatorEngine(channels=("TssB", "TssM"))
    h_b = eng.psfs_fine["TssB"]
    eta_b = eng.eta_pin["TssB"]
    eta_m = eng.eta_pin["TssM"]

    # Shift center (0,0) to middle of array to measure lateral & axial FWHM
    h_lat = np.fft.fftshift(h_b[0])
    fwhm_xy = _measure_fwhm_1d(h_lat[NY_FINE // 2], DX_FINE)
    h_ax = np.fft.fftshift(h_b[:, 0, 0])
    fwhm_z = _measure_fwhm_1d(h_ax, DZ_FINE)
    h_sheet = np.fft.fftshift(h_b.sum(axis=(1, 2)))
    fwhm_z_sheet = _measure_fwhm_1d(h_sheet, DZ_FINE)

    # Check optical sectioning: uniform infinite plane flux ratio at z=0 vs z=500 nm
    flux_z0 = float(h_b[0].sum())
    flux_z500 = float(h_b[5].sum())
    sec_ratio = flux_z0 / max(flux_z500, 1e-9)

    print(
        f"Confocal PSF TssB (515nm): eta_pin={eta_b:.3f}, FWHM_xy={fwhm_xy:.1f}nm, "
        f"FWHM_z_peak={fwhm_z:.1f}nm, FWHM_z_sheet={fwhm_z_sheet:.1f}nm, sec_z0/z500={sec_ratio:.2f}x"
    )
    print(f"Confocal PSF TssM ({int(CH_SPECTRA['TssM']['lam_em'])}nm): eta_pin={eta_m:.3f}")
    assert 0.55 <= eta_b <= 0.90, f"Unexpected pinhole transmission {eta_b}"
    assert 150.0 <= fwhm_xy <= 240.0, f"Unexpected confocal lateral FWHM {fwhm_xy}"
    assert 350.0 <= fwhm_z <= 750.0, f"Unexpected confocal axial FWHM {fwhm_z}"
    assert 400.0 <= fwhm_z_sheet <= 850.0, f"Unexpected sheet axial FWHM {fwhm_z_sheet}"
    assert sec_ratio > 1.8, f"Expected optical sectioning between z=0 and z=500nm, got {sec_ratio}"

    # Verify RL deconvolution sharpens two 240 nm-separated point sources in z=0 without wrapping to z=+/-400
    vol = {"TssB": np.zeros((NZ_OBJ_FINE, NY_FINE, NX_FINE), dtype=np.float32),
           "TssM": np.zeros((NZ_OBJ_FINE, NY_FINE, NX_FINE), dtype=np.float32)}
    yc, xc = NY_FINE // 2, NX_FINE // 2
    dpx = 15  # 15 * 16.25 = 243.75 nm separation
    vol["TssB"][5, yc, xc - dpx // 2] = 60.0
    vol["TssB"][5, yc, xc + dpx // 2] = 60.0
    vol["TssM"][5, yc, xc] = 55.0  # realistic 10-copy TssM focus baseline (~5.5 e-/FP in 20 ms -> ~1375 e- @ 25x)

    res = eng.acquire_stack_and_deconv(vol, seed=42)
    raw_mid = res["TssB"]["mid_raw_e"]
    dec_mid = res["TssB"]["mid_deconv_e"]
    raw_prof = raw_mid[NY_CONF // 2]
    dec_prof = dec_mid[NY_CONF // 2]
    # Check valley contrast between the two 244nm-apart points
    p_idx_l = (xc - dpx // 2) // SUB_CONF
    p_idx_r = (xc + dpx // 2) // SUB_CONF
    p_idx_c = xc // SUB_CONF
    raw_dip = min(raw_prof[p_idx_l], raw_prof[p_idx_r]) / max(raw_prof[p_idx_c], 1e-6)
    dec_dip = min(dec_prof[p_idx_l], dec_prof[p_idx_r]) / max(dec_prof[p_idx_c], 1e-6)
    m_res = res["TssM"]
    print(f"244nm Pair dip ratio: raw={raw_dip:.2f} -> deconv={dec_dip:.2f} | TssM 10-copy: peak_mu={m_res['peak_mu_e']:.1f}e-, SNR={m_res['peak_snr_raw']:.1f}")
    assert dec_dip > raw_dip * 1.15, f"RL deconv failed to sharpen pair: raw={raw_dip:.2f}, dec={dec_dip:.2f}"
    assert m_res["peak_snr_raw"] > 8.0, f"Low TssM confocal SNR: {m_res['peak_snr_raw']}"

    # Verify shift invariance and absence of FFT wraparound seams on an off-center extended rod
    rod = {"TssB": np.zeros((NZ_OBJ_FINE, NY_FINE, NX_FINE), dtype=np.float32),
           "TssM": np.zeros((NZ_OBJ_FINE, NY_FINE, NX_FINE), dtype=np.float32)}
    rod["TssB"][4:7, 48:96, 24:148] = 10.0
    rod["TssM"][4:7, 48:96:46, 24:148] = 8.0
    rod_res = eng.acquire_stack_and_deconv(rod, seed=77)
    r_raw = rod_res["TssB"]["mid_raw_e"]
    r_dec = rod_res["TssB"]["mid_deconv_e"]
    gx_grid = np.arange(NX_CONF, dtype=np.float64)[None, :]
    cx_raw = float((r_raw * gx_grid).sum() / max(float(r_raw.sum()), 1e-6))
    cx_dec = float((r_dec * gx_grid).sum() / max(float(r_dec.sum()), 1e-6))
    assert abs(cx_dec - cx_raw) < 0.35, f"Centroid shift after RL deconv: raw={cx_raw:.2f}, dec={cx_dec:.2f}"
    mid_stripe = float(r_dec[12:24, 8:35].min() / max(float(r_dec[12:24, 8:35].mean()), 1e-6))
    assert mid_stripe > 0.65, f"Dark vertical/horizontal wrap seam detected in uniform rod deconv: ratio={mid_stripe:.2f}"
    print(f"Extended rod symmetry: centroid shift={cx_dec - cx_raw:+.3f}px, interior uniformity={mid_stripe:.2f}")
    print("SIMULATE_CONFOCAL_SELFTEST_OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="CrestOptics Confocal + 3D RL Deconvolution simulator")
    ap.add_argument("--selftest", action="store_true", help="Run PSF, optical sectioning & RL deconv verification")
    args = ap.parse_args()
    if args.selftest:
        return run_selftest()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
