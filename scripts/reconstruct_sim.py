# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""First-principles Cytiva/GE DeltaVision OMX Flex 2D-SIM & 3D-SIM simulator and Fourier Wiener reconstructor.

Pure NumPy + stdlib implementation (no SciPy/PIL/matplotlib) optimized with single-precision
float32/complex64 transforms, Hermitian symmetry conjugate band reuse, slice-wise 2D-SIM
forward convolution, tiny-grid quad quantization, and sparse HUD alpha blending.
"""

import argparse
import time
import numpy as np

# Scene and Kinetix baseline constants matching build_vibrio_scene.py
DX_SIM = 20.0          # nm (exact common divisor for 40 nm SIM and 80 nm raw OMX)
DZ_SIM = 125.0         # nm (OMX Flex standard 3D-SIM Z step)
NY_SIM, NX_SIM = 96, 168
NY_40, NX_40 = NY_SIM // 2, NX_SIM // 2   # 48 x 84 @ 40.0 nm/px
NY_80, NX_80 = NY_SIM // 4, NX_SIM // 4   # 24 x 42 @ 80.0 nm/px
NZ_OBJ = 7
NZ_PAD = 16
Z_OBJ_START = 4        # embed 7 object slices [-375..+375 nm] at [4..10] inside 16 axial slices

FOV_X_NM = 3350.0
RES_W = 1920
RES_H = 1080
FOV_Y_NM = FOV_X_NM * (float(RES_H) / float(RES_W))  # 1884.375 nm
QUAD_W = RES_W // 2    # 960
QUAD_H = RES_H // 2    # 540

EXP_GAINS = {"ClpV": 38.6958, "VipA": 13.3909, "TssM": 74.0417}  # AOV RGB order: R=ClpV, G=VipA, B=TssM
EXP_PHASE = 1.65
KINETIX_PIX_SIZE = 38.0
G_E = 120.0
NORM_FACTOR = G_E / (KINETIX_PIX_SIZE ** 2)
PHASE_REF_MAX = 0.0028562  # Fixed phase-contrast rim reference ceiling from f=5800

# Cytiva/GE DeltaVision OMX Flex optical + PCO pco.edge 4.2 sCMOS parameters (60x / 1.42 NA Oil)
NA_OMX = 1.42
N_IMM = 1.515
FRAC_NA = 0.82         # 3D-SIM illumination ring fill: sin(alpha) = 0.82 * NA / n
EX_CONTRAST = 0.88
C_3BEAM = 0.85
OMX_RAW_EXP_MS = 10.0
OMX_QE = 0.82
KINETIX_QE = 0.95
SIM_RAW_PHOTON_MULT = (OMX_RAW_EXP_MS / 20.0) * (OMX_QE / KINETIX_QE)  # ~0.4316 (10 ms @ identical laser on pco.edge 4.2)
READ_NOISE_OMX = 1.052  # pco.edge 4.2 rolling-shutter RMS (~1.05 e-) + <=0.5 e-/px/s * 0.010 s dark current
ANGLES_DEG = (0.0, 60.0, 120.0)
CH_NAMES = ("ClpV", "VipA", "TssM")  # AOV index: 0=R(ClpV), 1=G(VipA), 2=B(TssM)
CH_PARAMS = {
    "VipA": {"lam_ex": 488.0, "lam_em": 515.0, "wiener_2d": 0.075, "wiener_3d": 0.065, "att_2d": 0.65, "att_3d": 0.50},
    "ClpV": {"lam_ex": 561.0, "lam_em": 610.0, "wiener_2d": 0.075, "wiener_3d": 0.065, "att_2d": 0.65, "att_3d": 0.50},
    "TssM": {"lam_ex": 642.0, "lam_em": 665.0, "wiener_2d": 0.140, "wiener_3d": 0.115, "att_2d": 0.50, "att_3d": 0.35},
}

# Fixed Fiji linear (gamma = 1.0) display ceilings calibrated against f=5800 POC + Raw80 refinement
DISP_SCALES = {
    "OMX_Raw80":  {"ClpV": 243.0, "VipA": 140.3, "TssM": 58.0},
    "OMX_2D_SIM": {"ClpV": 302.4, "VipA": 321.1, "TssM": 58.7},
    "OMX_3D_Mid": {"ClpV":  66.9, "VipA":  85.6, "TssM":  9.88},
    "OMX_3D_MIP": {"ClpV":  66.9, "VipA":  85.6, "TssM":  9.88},
}

# Timeline boundaries for the 35 s (1,050 frame = 175 x 6f 1 Hz buckets) OMX Flex extension (f = 6001..7050 @ 30 fps)
SIM_START_FRAME = 6001
RAW_END_FRAME = 6150          # 5.0 s Raw 3D-SIM (6001..6150 = 25 buckets @ 1 Hz)
SIM2D_END_FRAME = 6600        # 15.0 s 2D-SIM (6151..6600 = 75 buckets @ 1 Hz)
SIM3D_SLICE_END_FRAME = 6822  # 7.4 s 3D-SIM single mid-plane slice y=0 (6601..6822 = 37 buckets @ 1 Hz)
SIM_END_FRAME = 7050          # 7.6 s 3D-SIM 7x125 nm Z-stack MIP (6823..7050 = 38 buckets @ 1 Hz)


def smoothstep(t: float) -> float:
    x = max(0.0, min(1.0, float(t)))
    return x * x * (3.0 - 2.0 * x)


def make_grid_coords(ny: int, nx: int, dx: float, offset_nm: float = 0.0):
    y = np.arange(ny, dtype=np.float64) * dx + offset_nm
    x = np.arange(nx, dtype=np.float64) * dx + offset_nm
    return np.meshgrid(y, x, indexing="ij")


def box4_mtf(qy: np.ndarray, qx: np.ndarray, dx_fine: float = DX_SIM) -> np.ndarray:
    """Exact discrete 4x4 sum-binning MTF centered at +30 nm (1.5 * dx_fine)."""
    my = np.cos(np.pi * qy * dx_fine) * np.cos(2.0 * np.pi * qy * dx_fine)
    mx = np.cos(np.pi * qx * dx_fine) * np.cos(2.0 * np.pi * qx * dx_fine)
    return my * mx


def build_psf_3d(
    lam_em: float,
    nz: int = NZ_PAD,
    ny: int = NY_SIM,
    nx: int = NX_SIM,
    dz: float = DZ_SIM,
    dx: float = DX_SIM,
    na: float = NA_OMX,
    n_imm: float = N_IMM,
) -> np.ndarray:
    """Coherent-pupil widefield 3D PSF h[iz, iy, ix] centered at (0,0,0), sum_{y,x} h[0] == 1."""
    fy = np.fft.fftfreq(ny, dx)
    fx = np.fft.fftfreq(nx, dx)
    Fy, Fx = np.meshgrid(fy, fx, indexing="ij")
    u2 = Fy**2 + Fx**2
    u_max = na / lam_em
    mask = u2 <= (u_max**2)
    kz_pupil = np.sqrt(np.maximum((n_imm / lam_em) ** 2 - u2, 0.0))

    iz_idx = (np.arange(nz) + nz // 2) % nz - (nz // 2)
    dz_arr = iz_idx * dz
    phase = 2.0 * np.pi * dz_arr[:, None, None] * kz_pupil[None, :, :]
    pupil = np.where(mask[None, :, :], np.exp(1j * phase), 0.0)
    h = np.abs(np.fft.ifft2(pupil, axes=(1, 2))) ** 2
    h /= float(h[0].sum())
    assert abs(float(h.sum(axis=(1, 2)).mean()) - 1.0) < 1e-2, f"PSF sum drift across z: {h.sum(axis=(1, 2))}"
    return h.astype(np.float64)


def build_exact_shifted_2d_otf(lam_em: float, ky_s: float, kx_s: float, ny: int = NY_40, nx: int = NX_40, dx: float = 2.0 * DX_SIM) -> np.ndarray:
    qy = np.fft.fftfreq(ny, dx)[:, None] + ky_s
    qx = np.fft.fftfreq(nx, dx)[None, :] + kx_s
    q_rad = np.sqrt(qy**2 + qx**2)
    fc = 2.0 * NA_OMX / lam_em
    rho = np.clip(q_rad / fc, 0.0, 1.0)
    otf = (2.0 / np.pi) * (np.arccos(rho) - rho * np.sqrt(np.maximum(1.0 - rho**2, 0.0)))
    otf = np.where(q_rad < fc, otf, 0.0)
    return otf * box4_mtf(qy, qx)


def build_shifted_3d_otf(
    h_20: np.ndarray,
    kz_s: float,
    ky_s: float,
    kx_s: float,
    lam_em: float,
    dz: float = DZ_SIM,
    dx_20: float = DX_SIM,
    dx_40: float = 2.0 * DX_SIM,
) -> np.ndarray:
    """Evaluate exact 3D shifted OTF O(q_z + kz_s, q_perp + k_s) * box4_mtf on the 40 nm grid."""
    nz, ny20, nx20 = h_20.shape
    ny40, nx40 = ny20 // 2, nx20 // 2
    iz_idx = (np.arange(nz) + nz // 2) % nz - (nz // 2)
    dz_arr = iz_idx * dz
    Y20, X20 = make_grid_coords(ny20, nx20, dx_20, 0.0)
    carrier = np.exp(-1j * (kz_s * dz_arr[:, None, None] + 2.0 * np.pi * (ky_s * Y20 + kx_s * X20)[None, :, :]))
    O_20_shifted = np.fft.fftn(h_20 * carrier)
    qy = np.fft.fftfreq(ny40, dx_40)[:, None] + ky_s
    qx = np.fft.fftfreq(nx40, dx_40)[None, :] + kx_s
    idx_y = (np.arange(ny40) + ny40 // 2) % ny40 - ny40 // 2
    idx_x = (np.arange(nx40) + nx40 // 2) % nx40 - nx40 // 2
    O_40_shifted = O_20_shifted[:, idx_y, :][:, :, idx_x]
    q_rad = np.sqrt(qy**2 + qx**2)
    fc = 2.0 * NA_OMX / lam_em
    O_40_shifted = np.where(q_rad[None, :, :] < fc, O_40_shifted, 0.0)
    return O_40_shifted * box4_mtf(qy, qx)[None, :, :]


def fourier_zero_pad_80_to_40(img_80: np.ndarray) -> np.ndarray:
    """Single-precision Whittaker-Shannon FFT zero-pad upsampling 80 nm (24x42) -> 40 nm (48x84)."""
    orig_ndim = img_80.ndim
    arr = np.asarray(img_80[None, ...] if orig_ndim == 2 else img_80, dtype=np.float32)
    ny80, nx80 = arr.shape[-2], arr.shape[-1]
    ny40, nx40 = ny80 * 2, nx80 * 2
    lead = arr.shape[:-2]
    F80 = np.fft.fft2(arr, axes=(-2, -1)).astype(np.complex64, copy=False)
    F40 = np.zeros(lead + (ny40, nx40), dtype=np.complex64)
    hy, hx = ny80 // 2, nx80 // 2
    F40[..., :hy, :hx] = F80[..., :hy, :hx]
    F40[..., :hy, -hx:] = F80[..., :hy, -hx:]
    F40[..., -hy:, :hx] = F80[..., -hy:, :hx]
    F40[..., -hy:, -hx:] = F80[..., -hy:, -hx:]
    out = (np.fft.ifft2(F40, axes=(-2, -1)).real * 4.0).astype(np.float32, copy=False)
    return out[0] if orig_ndim == 2 else out


def bin_20_to_80_sum(img_20: np.ndarray) -> np.ndarray:
    """Exact 4x4 sum binning (20 nm -> 80 nm) conserving photoelectrons per 80 nm pixel."""
    lead = img_20.shape[:-2]
    ny20, nx20 = img_20.shape[-2], img_20.shape[-1]
    return img_20.reshape(lead + (ny20 // 4, 4, nx20 // 4, 4)).sum(axis=(-3, -1))


def fair_sim_attenuation(qy: np.ndarray, qx: np.ndarray, a: float = 0.65, fwhm_inv_nm: float = 0.0020) -> np.ndarray:
    if a <= 0.0:
        return np.ones_like(qy)
    q = np.sqrt(qy**2 + qx**2)
    return 1.0 - a * np.exp(-0.5 * (q / (fwhm_inv_nm / 2.355)) ** 2)


def apodization_2d(lam_em: float, ny: int = NY_40, nx: int = NX_40, dx: float = 2.0 * DX_SIM, k_max_sim: float | None = None) -> np.ndarray:
    qy = np.fft.fftfreq(ny, dx)[:, None]
    qx = np.fft.fftfreq(nx, dx)[None, :]
    q = np.sqrt(qy**2 + qx**2)
    if k_max_sim is None:
        k_max_sim = 2.0 * NA_OMX / lam_em + 2.0 * FRAC_NA * NA_OMX / lam_em
    t = np.clip(1.0 - q / k_max_sim, 0.0, 1.0)
    return t * (q < k_max_sim)


def apodization_3d(lam_em: float, lam_ex: float, nz: int = NZ_PAD, ny: int = NY_40, nx: int = NX_40, dz: float = DZ_SIM, dx: float = 2.0 * DX_SIM) -> np.ndarray:
    qz = np.fft.fftfreq(nz, dz)[:, None, None]
    qy = np.fft.fftfreq(ny, dx)[None, :, None]
    qx = np.fft.fftfreq(nx, dx)[None, None, :]
    q_lat = np.sqrt(qy**2 + qx**2)
    p = FRAC_NA * NA_OMX / lam_ex
    k_max_lat = 2.0 * NA_OMX / lam_em + 2.0 * p
    cos_em = np.sqrt(1.0 - (NA_OMX / N_IMM) ** 2)
    cos_ex = np.sqrt(1.0 - (FRAC_NA * NA_OMX / N_IMM) ** 2)
    kz_3d = (N_IMM / lam_em) * (1.0 - cos_em) + (N_IMM / lam_ex) * (1.0 - cos_ex) + 0.0002
    r = np.clip(np.sqrt((q_lat / k_max_lat) ** 2 + (qz / kz_3d) ** 2), 0.0, 1.0)
    return np.cos(0.5 * np.pi * r) * (r < 1.0)


def build_area_sum_matrices(src_w: int = RES_W, src_h: int = RES_H, fov_x_nm: float = FOV_X_NM, bin_nm: float = DX_SIM, dst_w: int = NX_SIM, dst_h: int = NY_SIM):
    """Build exact area-overlap sum matrices M_y (dst_h x src_h) and M_x (dst_w x src_w) in source-pixel units."""
    px_nm = fov_x_nm / float(src_w)
    fov_y_nm = px_nm * float(src_h)

    def _mat_1d(n_src: int, src_span_nm: float, n_dst: int) -> np.ndarray:
        half_s = 0.5 * src_span_nm
        s0 = -half_s + np.arange(n_src, dtype=np.float64) * px_nm
        s1 = s0 + px_nm
        half_d = 0.5 * n_dst * bin_nm
        d0 = -half_d + np.arange(n_dst, dtype=np.float64) * bin_nm
        d1 = d0 + bin_nm
        ov = np.maximum(0.0, np.minimum(s1[None, :], d1[:, None]) - np.maximum(s0[None, :], d0[:, None]))
        return (ov / px_nm).astype(np.float32)

    return _mat_1d(src_h, fov_y_nm, dst_h), _mat_1d(src_w, fov_x_nm, dst_w)


def _build_camera_registered_nn_indices():
    """Map 960x540 quadrant pixel centers via exact physical camera coordinates onto 40nm & 80nm SIM grids and 40nm phase grid."""
    x_nm = -0.5 * FOV_X_NM + (np.arange(QUAD_W, dtype=np.float64) + 0.5) * (FOV_X_NM / float(QUAD_W))
    y_nm = -0.5 * FOV_Y_NM + (np.arange(QUAD_H, dtype=np.float64) + 0.5) * (FOV_Y_NM / float(QUAD_H))

    iy40 = np.clip(np.round((y_nm - (-920.0)) / 40.0).astype(np.int32), 0, NY_40 - 1)[:, None]
    ix40 = np.clip(np.round((x_nm - (-1640.0)) / 40.0).astype(np.int32), 0, NX_40 - 1)[None, :]

    iy80 = np.clip(np.round((y_nm - (-920.0)) / 80.0).astype(np.int32), 0, NY_80 - 1)[:, None]
    ix80 = np.clip(np.round((x_nm - (-1640.0)) / 80.0).astype(np.int32), 0, NX_80 - 1)[None, :]

    iy40_ph = np.clip(np.round((y_nm - (-940.0)) / 40.0).astype(np.int32), 0, NY_40 - 1)[:, None]
    ix40_ph = np.clip(np.round((x_nm - (-1660.0)) / 40.0).astype(np.int32), 0, NX_40 - 1)[None, :]
    return iy40, ix40, iy80, ix80, iy40_ph, ix40_ph


class OMXSimEngine:
    """Reusable DeltaVision OMX Flex SIM simulator (float32/complex64 + Hermitian symmetry)."""

    def __init__(self):
        self.Y20, self.X20 = make_grid_coords(NY_SIM, NX_SIM, DX_SIM, 0.0)
        self.Y40, self.X40 = make_grid_coords(NY_40, NX_40, 2.0 * DX_SIM, 1.5 * DX_SIM)

        # Frequency-reversal index arrays for exact conjugate (-k) band reflection
        self._neg_iz = (-np.arange(NZ_PAD)) % NZ_PAD
        self._neg_iy = (-np.arange(NY_40)) % NY_40
        self._neg_ix = (-np.arange(NX_40)) % NX_40

        # 2D-SIM 3-phase band separation matrix
        m2 = EX_CONTRAST
        M2 = np.array([
            [1.0, 0.5 * m2 * np.exp(1j * (2.0 * np.pi * j / 3.0)), 0.5 * m2 * np.exp(-1j * (2.0 * np.pi * j / 3.0))]
            for j in range(3)
        ], dtype=np.complex128)
        self._m2d_inv = np.linalg.inv(M2).astype(np.complex64)
        self._m2d_phase_factors = [np.complex64(m2 * np.exp(1j * 2.0 * np.pi * j / 3.0)) for j in range(3)]

        # 3D-SIM 5-phase band separation matrix
        norm_3b = 1.0 + 2.0 * (C_3BEAM ** 2)
        m1 = EX_CONTRAST * (4.0 * C_3BEAM) / norm_3b
        m2_3 = EX_CONTRAST * (2.0 * (C_3BEAM ** 2)) / norm_3b
        b_mults = np.array([0, +1, -1, +2, -2], dtype=np.float64)
        a_amps = np.array([1.0, 0.5 * m1, 0.5 * m1, 0.5 * m2_3, 0.5 * m2_3], dtype=np.float64)
        self._m3d_sep = np.array([
            [a_amps[k] * np.exp(1j * b_mults[k] * (2.0 * np.pi * j / 5.0)) for k in range(5)]
            for j in range(5)
        ], dtype=np.complex128).astype(np.complex64)
        self._m3d_inv = np.linalg.inv(np.array([
            [a_amps[k] * np.exp(1j * b_mults[k] * (2.0 * np.pi * j / 5.0)) for k in range(5)]
            for j in range(5)
        ], dtype=np.complex128)).astype(np.complex64)

        iz_idx = (np.arange(NZ_PAD) + NZ_PAD // 2) % NZ_PAD - (NZ_PAD // 2)
        dz_arr = iz_idx * DZ_SIM
        qy40 = np.fft.fftfreq(NY_40, 2.0 * DX_SIM)
        qx40 = np.fft.fftfreq(NX_40, 2.0 * DX_SIM)
        qz40 = np.fft.fftfreq(NZ_PAD, DZ_SIM)

        self.pre = {}
        for ch in CH_NAMES:
            cfg = CH_PARAMS[ch]
            lam_ex, lam_em = cfg["lam_ex"], cfg["lam_em"]
            h_3d = build_psf_3d(lam_em)
            O_h = np.fft.fftn(h_3d).astype(np.complex64)

            # Slice-wise 2D OTFs evaluated at objective focus z_foc = Z_OBJ_START + 3
            h_foc_slices = [h_3d[(Z_OBJ_START + 3 - (Z_OBJ_START + k)) % NZ_PAD] for k in range(NZ_OBJ)]
            H_foc_2d = np.stack([np.fft.fft2(hs) for hs in h_foc_slices], axis=0).astype(np.complex64)
            H_foc_rfft = np.stack([np.fft.rfft2(hs) for hs in h_foc_slices], axis=0).astype(np.complex64)

            # 2D-SIM precomputations
            k0 = 2.0 * FRAC_NA * NA_OMX / lam_ex
            O0_2d = build_exact_shifted_2d_otf(lam_em, 0.0, 0.0)
            att0_2d = fair_sim_attenuation(qy40[:, None], qx40[None, :], a=cfg["att_2d"])
            apo_2d = apodization_2d(lam_em, k_max_sim=2.0 * NA_OMX / lam_em + k0)
            angles_2d = []
            for th_deg in ANGLES_DEG:
                th = np.deg2rad(th_deg)
                kx, ky = k0 * np.cos(th), k0 * np.sin(th)
                e_k2d = np.exp(1j * 2.0 * np.pi * (ky * self.Y20 + kx * self.X20)).astype(np.complex64)
                phase_40 = 2.0 * np.pi * (ky * self.Y40 + kx * self.X40)
                demod_pos = np.exp(-1j * phase_40).astype(np.complex64)
                O_s_2d = (
                    build_exact_shifted_2d_otf(lam_em, +ky, +kx),
                    build_exact_shifted_2d_otf(lam_em, -ky, -kx),
                )
                angles_2d.append({
                    "e_k2d": e_k2d,
                    "demod_pos": demod_pos,
                    "O_s_conj": (np.conj(O_s_2d[0]).astype(np.complex64), np.conj(O_s_2d[1]).astype(np.complex64)),
                    "O_s_abs2": (np.abs(O_s_2d[0]) ** 2, np.abs(O_s_2d[1]) ** 2),
                })

            # 3D-SIM precomputations
            p_freq = FRAC_NA * NA_OMX / lam_ex
            sin_a = FRAC_NA * NA_OMX / N_IMM
            cos_a = np.sqrt(1.0 - sin_a ** 2)
            kz_step = 2.0 * np.pi * (N_IMM / lam_ex) * (1.0 - cos_a)
            cos_kz = np.cos(kz_step * dz_arr)[:, None, None]
            O_m0_rfft = np.fft.rfftn(h_3d, axes=(0, 1, 2)).astype(np.complex64)
            O_m0 = O_h
            O_m1 = np.fft.fftn(h_3d * cos_kz).astype(np.complex64)
            O0_3d = build_shifted_3d_otf(h_3d, 0.0, 0.0, 0.0, lam_em)
            otf_scale_3d = float(np.abs(O0_3d).max())
            att0_3d = 1.0 - cfg["att_3d"] * np.exp(-0.5 * (np.sqrt(qy40[None, :, None]**2 + qx40[None, None, :]**2) / 0.00085) ** 2) * np.exp(-0.5 * (qz40[:, None, None] / 0.0012) ** 2)
            apo_3d = apodization_3d(lam_em, lam_ex)

            angles_3d = []
            for th_deg in ANGLES_DEG:
                th = np.deg2rad(th_deg)
                px, py = p_freq * np.cos(th), p_freq * np.sin(th)
                e_p = np.exp(1j * 2.0 * np.pi * (py * self.Y20 + px * self.X20)).astype(np.complex64)
                e_2p = (e_p * e_p).astype(np.complex64)
                demods = []
                O_s_conj = []
                O_s_abs2 = []
                for m_ord in (+1.0, -1.0, +2.0, -2.0):
                    ky_s, kx_s = m_ord * py, m_ord * px
                    demods.append(np.exp(-1j * 2.0 * np.pi * (ky_s * self.Y40 + kx_s * self.X40))[None, :, :].astype(np.complex64))
                    if abs(m_ord) == 1.0:
                        O_s = 0.5 * (
                            build_shifted_3d_otf(h_3d, +kz_step, ky_s, kx_s, lam_em)
                            + build_shifted_3d_otf(h_3d, -kz_step, ky_s, kx_s, lam_em)
                        )
                    else:
                        O_s = build_shifted_3d_otf(h_3d, 0.0, ky_s, kx_s, lam_em)
                    O_s_conj.append(np.conj(O_s).astype(np.complex64))
                    O_s_abs2.append(np.abs(O_s) ** 2)
                angles_3d.append({"e_p": e_p, "e_2p": e_2p, "demods": demods, "O_s_conj": O_s_conj, "O_s_abs2": O_s_abs2})

            # Precompute constant Wiener inverse filters in float32/complex64
            w2_den = 3.0 * (np.abs(O0_2d) ** 2) * (att0_2d ** 2) + (cfg["wiener_2d"] ** 2)
            for a2 in angles_2d:
                w2_den = w2_den + a2["O_s_abs2"][0] + a2["O_s_abs2"][1]
            w2_inv = (apo_2d / w2_den).astype(np.float32)
            o0_2d_conj_att = (3.0 * np.conj(O0_2d) * att0_2d).astype(np.complex64)

            w3_eff = cfg["wiener_3d"] * otf_scale_3d
            w3_den = 3.0 * (np.abs(O0_3d) ** 2) * (att0_3d ** 2) + (w3_eff ** 2)
            for a3 in angles_3d:
                for abs2 in a3["O_s_abs2"]:
                    w3_den = w3_den + abs2
            w3_inv = (apo_3d / w3_den).astype(np.float32)
            o0_3d_conj_att = (3.0 * np.conj(O0_3d) * att0_3d).astype(np.complex64)

            self.pre[ch] = {
                "h_3d": h_3d,
                "O_h": O_h,
                "H_foc_2d": H_foc_2d,
                "H_foc_rfft": H_foc_rfft,
                "O0_2d_conj_att": o0_2d_conj_att,
                "w2_inv": w2_inv,
                "angles_2d": angles_2d,
                "O_m0_rfft": O_m0_rfft,
                "O_m0": O_m0,
                "O_m1": O_m1,
                "O0_3d_conj_att": o0_3d_conj_att,
                "w3_inv": w3_inv,
                "angles_3d": angles_3d,
            }

        (
            self._iy40, self._ix40,
            self._iy80, self._ix80,
            self._iy40_ph, self._ix40_ph,
        ) = _build_camera_registered_nn_indices()

    def _poisson_noise_80(self, mu: np.ndarray, rng) -> np.ndarray:
        mu_s = np.maximum(mu, 0.0) * SIM_RAW_PHOTON_MULT
        noisy = rng.poisson(mu_s).astype(np.float32) + rng.normal(0.0, READ_NOISE_OMX, size=mu_s.shape).astype(np.float32)
        return (noisy / SIM_RAW_PHOTON_MULT).astype(np.float32, copy=False)

    def simulate_2d_sim(self, obj_in: np.ndarray, ch_name: str, add_noise: bool = True, rng=None) -> np.ndarray:
        """Slice-wise 2D-SIM forward model + Hermitian Wiener reconstruction in single precision."""
        p = self.pre[ch_name]
        obj_7 = np.asarray(obj_in[Z_OBJ_START : Z_OBJ_START + NZ_OBJ] if obj_in.shape[0] == NZ_PAD else obj_in, dtype=np.float32)

        # Unmodulated widefield DC slice C0_20 hoisted once outside orientation loop
        C0_20 = np.fft.irfft2(
            (np.fft.rfft2(obj_7, axes=(1, 2)) * p["H_foc_rfft"]).sum(axis=0),
            s=(NY_SIM, NX_SIM),
            axes=(0, 1),
        ).astype(np.float32, copy=False)

        bands_num = np.zeros((NY_40, NX_40), dtype=np.complex64)
        sum_c0 = np.zeros((NY_40, NX_40), dtype=np.float32)

        for a2 in p["angles_2d"]:
            C1_20 = np.fft.ifft2(
                (np.fft.fft2(obj_7 * a2["e_k2d"][None, :, :], axes=(1, 2)) * p["H_foc_2d"]).sum(axis=0),
                axes=(0, 1),
            ).astype(np.complex64, copy=False)

            ang_raw = np.empty((3, NY_80, NX_80), dtype=np.float32)
            for j in range(3):
                conv_j = C0_20 + np.real(self._m2d_phase_factors[j] * C1_20)
                mu_80 = bin_20_to_80_sum(np.maximum(conv_j, 0.0))
                ang_raw[j] = self._poisson_noise_80(mu_80, rng) if add_noise else mu_80

            up40 = fourier_zero_pad_80_to_40(ang_raw) * 0.25
            comp = np.einsum("bk,kyx->byx", self._m2d_inv, up40)
            sum_c0 += comp[0].real

            F_pos = np.fft.fft2(comp[1] * a2["demod_pos"], axes=(0, 1)).astype(np.complex64, copy=False)
            F_neg = np.conj(F_pos[self._neg_iy[:, None], self._neg_ix[None, :]])
            bands_num += F_pos * a2["O_s_conj"][0] + F_neg * a2["O_s_conj"][1]

        F0 = np.fft.fft2(sum_c0 * (1.0 / 3.0), axes=(0, 1)).astype(np.complex64, copy=False)
        bands_num += F0 * p["O0_2d_conj_att"]
        rec_40 = (np.fft.ifft2(bands_num * p["w2_inv"], axes=(0, 1)).real * 4.0).astype(np.float32, copy=False)
        return np.maximum(rec_40, 0.0)

    def simulate_3d_sim(self, obj_3d: np.ndarray, ch_name: str, add_noise: bool = True, rng=None, return_stack: bool = False):
        """3D-SIM forward model + Hermitian Wiener reconstruction in single precision."""
        p = self.pre[ch_name]
        obj_f32 = np.asarray(obj_3d, dtype=np.float32)
        C0 = np.fft.irfftn(
            np.fft.rfftn(obj_f32, axes=(0, 1, 2)) * p["O_m0_rfft"],
            s=obj_f32.shape,
            axes=(0, 1, 2),
        ).astype(np.float32, copy=False)

        O_m0, O_m1 = p["O_m0"], p["O_m1"]
        bands_num = np.zeros((NZ_PAD, NY_40, NX_40), dtype=np.complex64)
        sum_c0 = np.zeros((NZ_PAD, NY_40, NX_40), dtype=np.float32)
        sl = slice(Z_OBJ_START, Z_OBJ_START + NZ_OBJ)
        c0_sl = C0[sl]

        for a3 in p["angles_3d"]:
            C_p = np.fft.ifftn(np.fft.fftn(obj_f32 * a3["e_p"][None, :, :], axes=(0, 1, 2)) * O_m1, axes=(0, 1, 2)).astype(np.complex64, copy=False)
            C_2p = np.fft.ifftn(np.fft.fftn(obj_f32 * a3["e_2p"][None, :, :], axes=(0, 1, 2)) * O_m0, axes=(0, 1, 2)).astype(np.complex64, copy=False)

            ang_raw = np.zeros((5, NZ_PAD, NY_80, NX_80), dtype=np.float32)
            if add_noise:
                cp_sl, c2p_sl = C_p[sl], C_2p[sl]
                for j in range(5):
                    g_20 = c0_sl + 2.0 * np.real(self._m3d_sep[j, 1] * cp_sl + self._m3d_sep[j, 3] * c2p_sl)
                    mu_act = bin_20_to_80_sum(np.maximum(g_20, 0.0))
                    ang_raw[j, sl] = self._poisson_noise_80(mu_act, rng)
            else:
                for j in range(5):
                    g_20 = C0 + 2.0 * np.real(self._m3d_sep[j, 1] * C_p + self._m3d_sep[j, 3] * C_2p)
                    ang_raw[j] = bin_20_to_80_sum(np.maximum(g_20, 0.0))

            up40 = fourier_zero_pad_80_to_40(ang_raw) * 0.25
            comp = np.einsum("bk,kzyx->bzyx", self._m3d_inv, up40)
            sum_c0 += comp[0].real

            # Reuse Hermitian conjugates for (-1, -2) orders cleanly
            for b_i, b_comp_idx in ((0, 1), (2, 3)):
                F_pos = np.fft.fftn(comp[b_comp_idx] * a3["demods"][b_i], axes=(0, 1, 2)).astype(np.complex64, copy=False)
                F_neg = np.conj(F_pos[self._neg_iz[:, None, None], self._neg_iy[None, :, None], self._neg_ix[None, None, :]])
                bands_num += F_pos * a3["O_s_conj"][b_i] + F_neg * a3["O_s_conj"][b_i + 1]

        F0 = np.fft.fftn(sum_c0 * (1.0 / 3.0), axes=(0, 1, 2)).astype(np.complex64, copy=False)
        bands_num += F0 * p["O0_3d_conj_att"]
        rec_obj = np.maximum((np.fft.ifftn(bands_num * p["w3_inv"], axes=(0, 1, 2)).real[sl] * 4.0).astype(np.float32, copy=False), 0.0)
        if return_stack:
            return rec_obj
        return rec_obj[3], rec_obj.max(axis=0)

    def simulate_3d_raw_single(self, obj_3d: np.ndarray, ch_name: str, angle_idx: int, phase_idx: int, rng, add_noise: bool = True) -> np.ndarray:
        """Simulate a single 80 nm OMX 3D-SIM raw frame at mid-plane y=0 for (angle_idx, phase_idx)."""
        p = self.pre[ch_name]
        a3 = p["angles_3d"][angle_idx]
        obj_f32 = np.asarray(obj_3d, dtype=np.float32)
        O_m0, O_m1 = p["O_m0"], p["O_m1"]
        m_row = self._m3d_sep[phase_idx]

        # Real-valued symmetry collapses 5 FFTs down to 1 rfftn + 2 complex FFTs -> 1 combined ifftn!
        F_sum = (
            np.fft.fftn(obj_f32, axes=(0, 1, 2)) * O_m0
            + (2.0 * m_row[1]) * np.fft.fftn(obj_f32 * a3["e_p"][None, :, :], axes=(0, 1, 2)) * O_m1
            + (2.0 * m_row[3]) * np.fft.fftn(obj_f32 * a3["e_2p"][None, :, :], axes=(0, 1, 2)) * O_m0
        )
        g20_mid = np.fft.ifftn(F_sum, axes=(0, 1, 2))[Z_OBJ_START + 3].real.astype(np.float32, copy=False)
        mu_80 = bin_20_to_80_sum(np.maximum(g20_mid, 0.0))
        return self._poisson_noise_80(mu_80, rng) if add_noise else mu_80

    def _compose_quad_linear(self, ch_dict: dict, disp_key: str, is_raw_80: bool) -> np.ndarray:
        """Assemble full 1920x1080 2x2 quad in linear Fiji [0, 1] scale matching Comp_Fluorescence_PSF (no phase outline)."""
        sc = DISP_SCALES[disp_key]
        iy, ix = (self._iy80, self._ix80) if is_raw_80 else (self._iy40, self._ix40)

        rn_s = np.clip(ch_dict["ClpV"] / np.float32(sc["ClpV"]), 0.0, 1.0)
        gn_s = np.clip(ch_dict["VipA"] / np.float32(sc["VipA"]), 0.0, 1.0)
        mn_s = np.clip(ch_dict["TssM"] / np.float32(sc["TssM"]), 0.0, 1.0)

        rn = rn_s[iy, ix]
        gn = gn_s[iy, ix]
        mn = mn_s[iy, ix]
        m_merge = mn * np.float32(0.65)

        canvas = np.empty((RES_H, RES_W, 3), dtype=np.float32)
        canvas[:QUAD_H, :QUAD_W, 0] = np.clip(rn + np.float32(0.95) * m_merge, 0.0, 1.0)
        canvas[:QUAD_H, :QUAD_W, 1] = np.clip(gn + np.float32(0.08) * m_merge, 0.0, 1.0)
        canvas[:QUAD_H, :QUAD_W, 2] = np.clip(m_merge, 0.0, 1.0)

        canvas[:QUAD_H, QUAD_W:, :] = gn[..., None]
        canvas[QUAD_H:, :QUAD_W, :] = mn[..., None]
        canvas[QUAD_H:, QUAD_W:, :] = rn[..., None]
        return canvas

    def _compose_quad_u8(self, ch_dict: dict, disp_key: str, is_raw_80: bool) -> np.ndarray:
        """Quantize channels on tiny 40/80 nm grid before tiling 960x540 quadrants (pure fluorescence, no phase outline)."""
        sc = DISP_SCALES[disp_key]
        iy, ix = (self._iy80, self._ix80) if is_raw_80 else (self._iy40, self._ix40)

        rn_s = np.clip(ch_dict["ClpV"] / np.float32(sc["ClpV"]), 0.0, 1.0)
        gn_s = np.clip(ch_dict["VipA"] / np.float32(sc["VipA"]), 0.0, 1.0)
        mn_s = np.clip(ch_dict["TssM"] / np.float32(sc["TssM"]), 0.0, 1.0)

        rn = rn_s[iy, ix]
        gn = gn_s[iy, ix]
        mn = mn_s[iy, ix]
        m_merge = mn * np.float32(0.65)

        out = np.empty((RES_H, RES_W, 3), dtype=np.uint8)
        tl = out[:QUAD_H, :QUAD_W]
        tl[..., 0] = np.rint(np.clip(rn + np.float32(0.95) * m_merge, 0.0, 1.0) * 255.0).astype(np.uint8)
        tl[..., 1] = np.rint(np.clip(gn + np.float32(0.08) * m_merge, 0.0, 1.0) * 255.0).astype(np.uint8)
        tl[..., 2] = np.rint(np.clip(m_merge, 0.0, 1.0) * 255.0).astype(np.uint8)

        # Quantize tiny grayscale arrays directly on (24x42) or (48x84) before 540x960 index expansion!
        g_u8 = np.rint(gn_s * 255.0).astype(np.uint8)[iy, ix]
        m_u8 = np.rint(mn_s * 255.0).astype(np.uint8)[iy, ix]
        r_u8 = np.rint(rn_s * 255.0).astype(np.uint8)[iy, ix]
        out[:QUAD_H, QUAD_W:, :] = g_u8[..., None]
        out[QUAD_H:, :QUAD_W, :] = m_u8[..., None]
        out[QUAD_H:, QUAD_W:, :] = r_u8[..., None]
        return out

    def _run_modality_dict(self, obj_by_ch: dict, mode: str, rng, raw_angle: int = 0, raw_phase: int = 0) -> dict:
        if mode == "OMX_Raw80":
            return {ch: self.simulate_3d_raw_single(obj_by_ch[ch], ch, raw_angle, raw_phase, rng) for ch in CH_NAMES}
        if mode == "OMX_2D_SIM":
            return {ch: self.simulate_2d_sim(obj_by_ch[ch], ch, rng=rng) for ch in CH_NAMES}
        raise ValueError(f"Unsupported single mode: {mode}")

    def render_frame(self, frame: int, slices_aov: np.ndarray, phase_20: np.ndarray | None = None, hud_rgba_srgb: np.ndarray | None = None) -> np.ndarray:
        """Render one 1920x1080 uint8 OMX Flex SIM frame (top-down row order) from 20 nm AOV slices & HUD RGBA."""
        f = int(frame)
        rng = np.random.default_rng(20261120 + f)

        obj_by_ch = {}
        for ch_idx, ch in enumerate(CH_NAMES):
            obj_3d = np.zeros((NZ_PAD, NY_SIM, NX_SIM), dtype=np.float32)
            obj_3d[Z_OBJ_START : Z_OBJ_START + NZ_OBJ] = slices_aov[..., ch_idx] * np.float32(EXP_GAINS[ch] * NORM_FACTOR)
            obj_by_ch[ch] = obj_3d

        if f <= RAW_END_FRAME:
            b_idx = max(0, (f - SIM_START_FRAME) // 6)
            ang_i = min(2, b_idx // 8)
            ph_i = (b_idx - 8 * ang_i) % 5
            ch_d = self._run_modality_dict(obj_by_ch, "OMX_Raw80", rng, raw_angle=ang_i, raw_phase=ph_i)
            out_u8 = self._compose_quad_u8(ch_d, "OMX_Raw80", is_raw_80=True)
        elif f <= SIM2D_END_FRAME:
            ch_2d = self._run_modality_dict(obj_by_ch, "OMX_2D_SIM", rng)
            out_u8 = self._compose_quad_u8(ch_2d, "OMX_2D_SIM", is_raw_80=False)
        elif f <= SIM3D_SLICE_END_FRAME:
            ch_mid = {ch: self.simulate_3d_sim(obj_by_ch[ch], ch, rng=rng)[0] for ch in CH_NAMES}
            out_u8 = self._compose_quad_u8(ch_mid, "OMX_3D_Mid", is_raw_80=False)
        else:
            ch_mip = {ch: self.simulate_3d_sim(obj_by_ch[ch], ch, rng=rng)[1] for ch in CH_NAMES}
            out_u8 = self._compose_quad_u8(ch_mip, "OMX_3D_MIP", is_raw_80=False)

        if hud_rgba_srgb is not None:
            hud_a = hud_rgba_srgb[..., 3]
            nz = hud_a > 0.0
            if np.any(nz):
                ha = hud_a[nz, None]
                bg = out_u8[nz].astype(np.float32) * np.float32(1.0 / 255.0)
                blended = hud_rgba_srgb[nz, :3] * ha + bg * (np.float32(1.0) - ha)
                out_u8[nz] = np.clip(np.rint(np.clip(blended, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
        return out_u8


def measure_fwhm_1d(prof: np.ndarray, step_nm: float) -> float:
    pk = float(prof.max())
    idx = int(np.argmax(prof))
    half = 0.5 * pk
    l_idx = idx
    while l_idx > 0 and prof[l_idx - 1] >= half:
        l_idx -= 1
    r_idx = idx
    while r_idx < len(prof) - 1 and prof[r_idx + 1] >= half:
        r_idx += 1
    xl = float(l_idx)
    if l_idx > 0 and prof[l_idx] > prof[l_idx - 1]:
        xl = (l_idx - 1) + (half - prof[l_idx - 1]) / (prof[l_idx] - prof[l_idx - 1])
    xr = float(r_idx)
    if r_idx < len(prof) - 1 and prof[r_idx] > prof[r_idx + 1]:
        xr = r_idx + (prof[r_idx] - half) / (prof[r_idx] - prof[r_idx + 1])
    return (xr - xl) * step_nm


def _ref_2d_3d_noiseless_check(engine: OMXSimEngine) -> None:
    """Verify optimized float32/Hermitian solvers match exact float64 full-FFT formulas to < 1e-3 rel err."""
    ph_obj = np.zeros((NZ_PAD, NY_SIM, NX_SIM), dtype=np.float64)
    ph_obj[Z_OBJ_START + 2 : Z_OBJ_START + 5, 42:54, 70:98] = 25.0
    ph_obj[Z_OBJ_START + 3, 47, 82] = 180.0

    # Full-FFT float64 reference 2D-SIM on VipA
    p = engine.pre["VipA"]
    O_h64 = np.fft.fftn(p["h_3d"])
    k0 = 2.0 * FRAC_NA * NA_OMX / CH_PARAMS["VipA"]["lam_ex"]
    bands_num = np.zeros((NY_40, NX_40), dtype=np.complex128)
    sum_c0 = np.zeros((NY_40, NX_40), dtype=np.float64)
    m2 = EX_CONTRAST
    M2 = np.array([[1.0, 0.5 * m2 * np.exp(1j * 2 * np.pi * j / 3), 0.5 * m2 * np.exp(-1j * 2 * np.pi * j / 3)] for j in range(3)])
    M2_inv = np.linalg.inv(M2)
    for th_deg in ANGLES_DEG:
        th = np.deg2rad(th_deg)
        kx, ky = k0 * np.cos(th), k0 * np.sin(th)
        ang_raw = np.zeros((3, NY_80, NX_80), dtype=np.float64)
        for j in range(3):
            pat = 1.0 + m2 * np.cos(2 * np.pi * (ky * engine.Y20 + kx * engine.X20) + 2 * np.pi * j / 3)
            c3 = np.fft.ifftn(np.fft.fftn(ph_obj * pat[None, :, :]) * O_h64).real[Z_OBJ_START + 3]
            ang_raw[j] = bin_20_to_80_sum(np.maximum(c3, 0.0))
        F80 = np.fft.fft2(ang_raw, axes=(-2, -1))
        F40 = np.zeros((3, NY_40, NX_40), dtype=np.complex128)
        hy, hx = NY_80 // 2, NX_80 // 2
        F40[:, :hy, :hx], F40[:, :hy, -hx:], F40[:, -hy:, :hx], F40[:, -hy:, -hx:] = F80[:, :hy, :hx], F80[:, :hy, -hx:], F80[:, -hy:, :hx], F80[:, -hy:, -hx:]
        up40 = np.fft.ifft2(F40, axes=(-2, -1)).real
        comp = np.einsum("bk,kyx->byx", M2_inv, up40)
        sum_c0 += comp[0].real
        for s_k, cb in ((+1.0, comp[1]), (-1.0, comp[2])):
            sr = cb * np.exp(-1j * s_k * 2 * np.pi * (ky * engine.Y40 + kx * engine.X40))
            Os = build_exact_shifted_2d_otf(CH_PARAMS["VipA"]["lam_em"], s_k * ky, s_k * kx)
            bands_num += np.fft.fft2(sr) * np.conj(Os)
    bands_num += np.fft.fft2(sum_c0 / 3.0) * p["O0_2d_conj_att"].astype(np.complex128)
    ref2d = np.maximum(np.fft.ifft2(bands_num * p["w2_inv"].astype(np.float64)).real * 4.0, 0.0)
    fast2d = engine.simulate_2d_sim(ph_obj, "VipA", add_noise=False)
    rel2d = float(np.max(np.abs(fast2d - ref2d)) / max(float(ref2d.max()), 1e-6))
    assert rel2d < 1e-3, f"2D-SIM parity drift {rel2d:.6e}"

    # Verify raw single frame matches full 3D convolution evaluated around z_foc at angle 1, phase 2
    norm_3b = 1.0 + 2.0 * (C_3BEAM ** 2)
    m1 = EX_CONTRAST * (4.0 * C_3BEAM) / norm_3b
    m2_3 = EX_CONTRAST * (2.0 * (C_3BEAM ** 2)) / norm_3b
    p_f = FRAC_NA * NA_OMX / CH_PARAMS["VipA"]["lam_ex"]
    cos_a = np.sqrt(1.0 - (FRAC_NA * NA_OMX / N_IMM) ** 2)
    kz_step = 2.0 * np.pi * (N_IMM / CH_PARAMS["VipA"]["lam_ex"]) * (1.0 - cos_a)
    cos_kz_foc = np.cos(kz_step * (np.arange(NZ_PAD) - (Z_OBJ_START + 3)) * DZ_SIM)[:, None, None]
    th = np.deg2rad(ANGLES_DEG[1])
    phi = 2.0 * np.pi * 2.0 / 5.0
    pat3 = 1.0 + m1 * np.cos(2 * np.pi * (p_f * np.sin(th) * engine.Y20 + p_f * np.cos(th) * engine.X20) + phi)[None, :, :] * cos_kz_foc + m2_3 * np.cos(4 * np.pi * (p_f * np.sin(th) * engine.Y20 + p_f * np.cos(th) * engine.X20) + 2 * phi)[None, :, :]
    ref_raw = bin_20_to_80_sum(np.maximum(np.fft.ifftn(np.fft.fftn(ph_obj * pat3) * O_h64).real[Z_OBJ_START + 3], 0.0))
    fast_raw = engine.simulate_3d_raw_single(ph_obj, "VipA", 1, 2, rng=None, add_noise=False)
    rel_raw = float(np.max(np.abs(fast_raw - ref_raw)) / max(float(ref_raw.max()), 1e-6))
    assert rel_raw < 1e-3, f"3D-Raw parity drift {rel_raw:.6e}"

    # Verify float32/Hermitian 3D-SIM matches exact complex128 non-Hermitian 3D-SIM
    iz_idx = (np.arange(NZ_PAD) + NZ_PAD // 2) % NZ_PAD - (NZ_PAD // 2)
    O_m1_64 = np.fft.fftn(p["h_3d"] * np.cos(kz_step * iz_idx * DZ_SIM)[:, None, None])
    M3_64 = engine._m3d_sep.astype(np.complex128)
    M3_inv64 = np.linalg.inv(M3_64)
    F_obj64 = np.fft.fftn(ph_obj)
    bn3 = np.zeros((NZ_PAD, NY_40, NX_40), dtype=np.complex128)
    c0_3 = np.zeros((NZ_PAD, NY_40, NX_40), dtype=np.float64)
    lam_em = CH_PARAMS["VipA"]["lam_em"]
    for idx_th, th_deg in enumerate(ANGLES_DEG):
        th_r = np.deg2rad(th_deg)
        px, py = p_f * np.cos(th_r), p_f * np.sin(th_r)
        ep = np.exp(1j * 2 * np.pi * (py * engine.Y20 + px * engine.X20))
        e2p = ep * ep
        Sm = [F_obj64, np.fft.fftn(ph_obj * ep[None]), np.fft.fftn(ph_obj * np.conj(ep)[None]), np.fft.fftn(ph_obj * e2p[None]), np.fft.fftn(ph_obj * np.conj(e2p)[None])]
        Cm = [np.fft.ifftn(Sm[0] * O_h64), np.fft.ifftn(Sm[1] * O_m1_64), np.fft.ifftn(Sm[2] * O_m1_64), np.fft.ifftn(Sm[3] * O_h64), np.fft.ifftn(Sm[4] * O_h64)]
        ar3 = np.zeros((5, NZ_PAD, NY_80, NX_80), dtype=np.float64)
        for jj in range(5):
            g20 = sum(M3_64[jj, kb] * Cm[kb] for kb in range(5))
            ar3[jj] = bin_20_to_80_sum(np.maximum(g20.real, 0.0))
        F80 = np.fft.fft2(ar3, axes=(-2, -1))
        F40 = np.zeros((5, NZ_PAD, NY_40, NX_40), dtype=np.complex128)
        F40[..., :hy, :hx], F40[..., :hy, -hx:], F40[..., -hy:, :hx], F40[..., -hy:, -hx:] = F80[..., :hy, :hx], F80[..., :hy, -hx:], F80[..., -hy:, :hx], F80[..., -hy:, -hx:]
        u40 = np.fft.ifft2(F40, axes=(-2, -1)).real
        cmp3 = np.einsum("bk,kzyx->bzyx", M3_inv64, u40)
        c0_3 += cmp3[0].real
        for bi, (bm, m_ord) in enumerate(((1, +1.0), (2, -1.0), (3, +2.0), (4, -2.0))):
            kys, kxs = m_ord * py, m_ord * px
            sr3 = cmp3[bm] * np.exp(-1j * 2 * np.pi * (kys * engine.Y40 + kxs * engine.X40))[None, :, :]
            Os3 = 0.5 * (build_shifted_3d_otf(p["h_3d"], +kz_step, kys, kxs, lam_em) + build_shifted_3d_otf(p["h_3d"], -kz_step, kys, kxs, lam_em)) if abs(m_ord) == 1.0 else build_shifted_3d_otf(p["h_3d"], 0.0, kys, kxs, lam_em)
            bn3 += np.fft.fftn(sr3) * np.conj(Os3)
    bn3 += np.fft.fftn(c0_3 / 3.0) * p["O0_3d_conj_att"].astype(np.complex128)
    ref3d_stk = np.maximum(np.fft.ifftn(bn3 * p["w3_inv"].astype(np.float64)).real[Z_OBJ_START : Z_OBJ_START + NZ_OBJ] * 4.0, 0.0)
    fast3d_stk = engine.simulate_3d_sim(ph_obj, "VipA", add_noise=False, return_stack=True)
    rel3d = float(np.max(np.abs(fast3d_stk - ref3d_stk)) / max(float(ref3d_stk.max()), 1e-6))
    assert rel3d < 1e-3, f"3D-SIM parity drift {rel3d:.6e}"
    print(f"PARITY_CHECK_OK: rel2d={rel2d:.2e}, rel_raw={rel_raw:.2e}, rel3d={rel3d:.2e}")


def run_self_test() -> None:
    t0 = time.perf_counter()
    engine = OMXSimEngine()
    t_init = (time.perf_counter() - t0) * 1000.0

    _ref_2d_3d_noiseless_check(engine)

    # Point-source FWHM + axial optical sectioning unit test
    ps = np.zeros((NZ_PAD, NY_SIM, NX_SIM), dtype=np.float32)
    z_c, y_c, x_c = Z_OBJ_START + 3, 48, 84
    ps[z_c, y_c, x_c] = 1000.0

    wf_3d = np.fft.ifftn(np.fft.fftn(ps) * engine.pre["VipA"]["O_h"]).real
    wf_40 = wf_3d[z_c].reshape(NY_40, 2, NX_40, 2).sum(axis=(1, 3))
    wf_fwhm_y = measure_fwhm_1d(wf_40[:, x_c // 2], 40.0)
    wf_fwhm_x = measure_fwhm_1d(wf_40[y_c // 2, :], 40.0)

    rec2d = engine.simulate_2d_sim(ps, "VipA", add_noise=False)
    p2_y, p2_x = np.unravel_index(np.argmax(rec2d), rec2d.shape)
    sim2d_fwhm_y = measure_fwhm_1d(rec2d[:, p2_x], 40.0)
    sim2d_fwhm_x = measure_fwhm_1d(rec2d[p2_y, :], 40.0)

    rec3d_stk = engine.simulate_3d_sim(ps, "VipA", add_noise=False, return_stack=True)
    rec3d_mid = rec3d_stk[3]
    p3_y, p3_x = np.unravel_index(np.argmax(rec3d_mid), rec3d_mid.shape)
    sim3d_fwhm_y = measure_fwhm_1d(rec3d_mid[:, p3_x], 40.0)
    sim3d_fwhm_x = measure_fwhm_1d(rec3d_mid[p3_y, :], 40.0)
    ax_fwhm = measure_fwhm_1d(rec3d_stk[:, p3_y, p3_x], DZ_SIM)

    print(
        f"SIM_SELF_TEST (init={t_init:.1f}ms): "
        f"WF=({wf_fwhm_y:.1f}, {wf_fwhm_x:.1f})nm | "
        f"2D_SIM=({sim2d_fwhm_y:.1f}, {sim2d_fwhm_x:.1f})nm | "
        f"3D_SIM=({sim3d_fwhm_y:.1f}, {sim3d_fwhm_x:.1f})nm ax={ax_fwhm:.1f}nm"
    )
    assert abs((p2_y * 40.0 + 30.0) - y_c * 20.0) <= 25.0 and abs((p2_x * 40.0 + 30.0) - x_c * 20.0) <= 25.0
    assert abs((p3_y * 40.0 + 30.0) - y_c * 20.0) <= 25.0 and abs((p3_x * 40.0 + 30.0) - x_c * 20.0) <= 25.0
    assert sim2d_fwhm_x < wf_fwhm_x / 1.55 and sim3d_fwhm_x < wf_fwhm_x / 1.55
    assert ax_fwhm < 420.0

    # Benchmark single-frame execution on synthetic AOV slice array
    fake_slices = np.zeros((NZ_OBJ, NY_SIM, NX_SIM, 3), dtype=np.float32)
    fake_slices[3, 44:52, 70:98, :] = 0.02
    fake_hud = np.zeros((RES_H, RES_W, 4), dtype=np.float32)
    fake_hud[20:80, 20:200, :3] = 0.2
    fake_hud[20:80, 20:200, 3] = 0.96
    # Warm-up FFT plans before timing steady-state per-frame execution
    _ = engine.render_frame(6740, fake_slices, None, fake_hud)
    t1 = time.perf_counter()
    img_raw = engine.render_frame(6035, fake_slices, None, fake_hud)
    dt_raw = (time.perf_counter() - t1) * 1000.0
    t2 = time.perf_counter()
    img_2d = engine.render_frame(6260, fake_slices, None, fake_hud)
    dt_2d = (time.perf_counter() - t2) * 1000.0
    t3 = time.perf_counter()
    img_3d = engine.render_frame(6740, fake_slices, None, fake_hud)
    dt_3d = (time.perf_counter() - t3) * 1000.0
    assert img_raw.shape == (RES_H, RES_W, 3) and img_2d.shape == (RES_H, RES_W, 3) and img_3d.shape == (RES_H, RES_W, 3)
    print(f"SIM_BENCH_MS: raw={dt_raw:.1f}ms, 2d={dt_2d:.1f}ms, 3d={dt_3d:.1f}ms")

    # Verify v4 9-slice 5-channel OMXSimV4Engine single-modality execution & zero double-ring sectioning
    v4_eng = OMXSimV4Engine()
    yg = (np.arange(NY_OMX20) - NY_OMX20 / 2) * DX_SIM
    xg = (np.arange(NX_OMX20) - NX_OMX20 / 2) * DX_SIM
    zg = (np.arange(NZ_OMX) - NZ_OMX // 2) * DZ_SIM
    Zg, Yg, Xg = np.meshgrid(zg, yg, xg, indexing="ij")
    rg = np.sqrt(Zg ** 2 + Yg ** 2)
    cyl = ((np.abs(rg - 392.5) < 12.0) & (np.abs(Xg) < 700.0)).astype(np.float32) * 200.0
    cyl_d = {ch: cyl for ch in V4_CHANNELS}
    exp_m = {"TssB": 1.0, "ClpV": 1.0, "TssM": 5.0, "TssG": 10.0, "TssA": 4.0}
    mid_res = v4_eng.run_single_modality("3dsim_mid", cyl_d, exp_m, seed=77)
    mid_prof = mid_res["TssM"][:, NX_OMX40 // 2]
    int_rat = float(mid_prof[24:36].max() / max(float(mid_prof.max()), 1e-6))
    print(f"OMXSimV4Engine 9-slice TssM interior/rim ratio: {int_rat:.4f} (center={float(mid_prof[30]/max(float(mid_prof.max()),1e-6)):.4f})")
    assert int_rat < 0.08, f"V4 3D-SIM interior double ring regression: {int_rat:.4f}"
    raw_res = v4_eng.run_single_modality("raw", cyl_d, exp_m, seed=77, raw_angle_idx=1, raw_phase_idx=2)
    sim2_res = v4_eng.run_single_modality("2dsim", cyl_d, exp_m, seed=77)
    mip_res = v4_eng.run_single_modality("3dsim_mip", cyl_d, exp_m, seed=77)
    assert raw_res["TssB"].shape == (NY_OMX80, NX_OMX80) and sim2_res["TssB"].shape == (NY_OMX40, NX_OMX40)
    assert mip_res["TssM"].max() >= mid_res["TssM"].max()
    print("RECONSTRUCT_SIM_SELFTEST_OK")


# =========================================================================
# v4 9-Slice 5-Channel OMX Flex Simulator (Single-Modality Fast Path)
# =========================================================================
NZ_OMX = 9
Z_OBJ_START_OMX = 3   # embed [-500..+500] nm @ 125 nm in slices [3..11] of NZ_PAD=16
Z0_OMX_NM = -500.0
NX_OMX80, NY_OMX80 = 36, 30
NX_OMX40, NY_OMX40 = 72, 60
NX_OMX20, NY_OMX20 = 144, 120
V4_CHANNELS = ("TssB", "ClpV", "TssM", "TssG", "TssA")


class OMXSimV4Engine:
    """9-slice OMX Flex SIM simulator (sfGFP 488/515 nm for TssB/M/G/A, mScarlet 561/610 nm for ClpV)."""

    def __init__(self, channels: tuple[str, ...] = V4_CHANNELS):
        self.channels = tuple(channels)
        self.Y20, self.X20 = make_grid_coords(NY_OMX20, NX_OMX20, DX_SIM, 0.0)
        self.Y40, self.X40 = make_grid_coords(NY_OMX40, NX_OMX40, 2.0 * DX_SIM, 1.5 * DX_SIM)
        self._neg_iz = (-np.arange(NZ_PAD)) % NZ_PAD
        self._neg_iy = (-np.arange(NY_OMX40)) % NY_OMX40
        self._neg_ix = (-np.arange(NX_OMX40)) % NX_OMX40

        m2 = EX_CONTRAST
        M2 = np.array(
            [[1.0, 0.5 * m2 * np.exp(1j * 2 * np.pi * j / 3), 0.5 * m2 * np.exp(-1j * 2 * np.pi * j / 3)] for j in range(3)],
            dtype=np.complex128,
        )
        self._m2d_inv = np.linalg.inv(M2).astype(np.complex64)
        self._m2d_pf = [np.complex64(m2 * np.exp(1j * 2 * np.pi * j / 3)) for j in range(3)]

        n3b = 1.0 + 2.0 * (C_3BEAM ** 2)
        m1 = EX_CONTRAST * (4.0 * C_3BEAM) / n3b
        m2_3 = EX_CONTRAST * (2.0 * (C_3BEAM ** 2)) / n3b
        bm = np.array([0, +1, -1, +2, -2], dtype=np.float64)
        aa = np.array([1.0, 0.5 * m1, 0.5 * m1, 0.5 * m2_3, 0.5 * m2_3], dtype=np.float64)
        self._m3d_sep = np.array(
            [[aa[k] * np.exp(1j * bm[k] * (2 * np.pi * j / 5)) for k in range(5)] for j in range(5)],
            dtype=np.complex128,
        ).astype(np.complex64)
        self._m3d_inv = np.linalg.inv(self._m3d_sep.astype(np.complex128)).astype(np.complex64)

        iz_idx = (np.arange(NZ_PAD) + NZ_PAD // 2) % NZ_PAD - (NZ_PAD // 2)
        dz_arr = iz_idx * DZ_SIM
        qy40 = np.fft.fftfreq(NY_OMX40, 40.0)
        qx40 = np.fft.fftfreq(NX_OMX40, 40.0)
        qz40 = np.fft.fftfreq(NZ_PAD, DZ_SIM)

        omx_cfg = {
            "TssB": {"lam_ex": 488.0, "lam_em": 515.0, "wiener_2d": 0.060, "wiener_3d": 0.045, "att_2d": 0.65, "att_3d": 0.55},
            "ClpV": {"lam_ex": 561.0, "lam_em": 610.0, "wiener_2d": 0.060, "wiener_3d": 0.045, "att_2d": 0.65, "att_3d": 0.55},
            "TssG": {"lam_ex": 488.0, "lam_em": 515.0, "wiener_2d": 0.080, "wiener_3d": 0.065, "att_2d": 0.60, "att_3d": 0.55},
            "TssM": {"lam_ex": 488.0, "lam_em": 515.0, "wiener_2d": 0.070, "wiener_3d": 0.055, "att_2d": 0.65, "att_3d": 0.55},
            "TssA": {"lam_ex": 488.0, "lam_em": 515.0, "wiener_2d": 0.080, "wiener_3d": 0.065, "att_2d": 0.60, "att_3d": 0.55},
        }
        self.pre = {}
        for ch in self.channels:
            cfg = omx_cfg[ch]
            lam_ex, lam_em = cfg["lam_ex"], cfg["lam_em"]
            h_3d = build_psf_3d(lam_em, nz=NZ_PAD, ny=NY_OMX20, nx=NX_OMX20, dz=DZ_SIM, dx=20.0)
            O_h = np.fft.fftn(h_3d).astype(np.complex64)
            H_foc = np.stack([np.fft.fft2(h_3d[(4 - k) % NZ_PAD]) for k in range(NZ_OMX)], axis=0).astype(np.complex64)
            H_foc_r = np.stack([np.fft.rfft2(h_3d[(4 - k) % NZ_PAD]) for k in range(NZ_OMX)], axis=0).astype(np.complex64)

            k0 = 2.0 * FRAC_NA * NA_OMX / lam_ex
            O0_2d = build_exact_shifted_2d_otf(lam_em, 0.0, 0.0, ny=NY_OMX40, nx=NX_OMX40, dx=40.0)
            att0_2d = fair_sim_attenuation(qy40[:, None], qx40[None, :], a=cfg["att_2d"])
            apo_2d = apodization_2d(lam_em, ny=NY_OMX40, nx=NX_OMX40, dx=40.0, k_max_sim=2.0 * NA_OMX / lam_em + k0)
            angles_2d = []
            for th_deg in ANGLES_DEG:
                th = np.deg2rad(th_deg)
                kx, ky = k0 * np.cos(th), k0 * np.sin(th)
                e_k2d = np.exp(1j * 2 * np.pi * (ky * self.Y20 + kx * self.X20)).astype(np.complex64)
                dem_pos = np.exp(-1j * 2 * np.pi * (ky * self.Y40 + kx * self.X40)).astype(np.complex64)
                O_s_2d = (
                    build_exact_shifted_2d_otf(lam_em, +ky, +kx, ny=NY_OMX40, nx=NX_OMX40, dx=40.0),
                    build_exact_shifted_2d_otf(lam_em, -ky, -kx, ny=NY_OMX40, nx=NX_OMX40, dx=40.0),
                )
                angles_2d.append({
                    "e_k2d": e_k2d,
                    "demod_pos": dem_pos,
                    "O_s_conj": (np.conj(O_s_2d[0]).astype(np.complex64), np.conj(O_s_2d[1]).astype(np.complex64)),
                    "O_s_abs2": (np.abs(O_s_2d[0]) ** 2, np.abs(O_s_2d[1]) ** 2),
                })

            w2_den = 3.0 * (np.abs(O0_2d) ** 2) + cfg["wiener_2d"] ** 2
            for a2 in angles_2d:
                w2_den = w2_den + a2["O_s_abs2"][0] + a2["O_s_abs2"][1]
            w2_inv = (apo_2d / w2_den).astype(np.float32)

            p_freq = FRAC_NA * NA_OMX / lam_ex
            cos_a = np.sqrt(1.0 - (FRAC_NA * NA_OMX / N_IMM) ** 2)
            kz_step = 2.0 * np.pi * (N_IMM / lam_ex) * (1.0 - cos_a)
            O_m0_r = np.fft.rfftn(h_3d, axes=(0, 1, 2)).astype(np.complex64)
            O_m1 = np.fft.fftn(h_3d * np.cos(kz_step * dz_arr)[:, None, None]).astype(np.complex64)
            O0_3d = build_shifted_3d_otf(h_3d, 0.0, 0.0, 0.0, lam_em, dz=DZ_SIM, dx_20=20.0, dx_40=40.0)
            otf_sc3 = float(np.abs(O0_3d).max())
            att0_3d = (
                1.0
                - cfg["att_3d"]
                * np.exp(-0.5 * (np.sqrt(qy40[None, :, None] ** 2 + qx40[None, None, :] ** 2) / 0.00085) ** 2)
                * np.exp(-0.5 * (qz40[:, None, None] / 0.0012) ** 2)
            )
            apo_3d = apodization_3d(lam_em, lam_ex, nz=NZ_PAD, ny=NY_OMX40, nx=NX_OMX40, dz=DZ_SIM, dx=40.0)
            angles_3d = []
            for th_deg in ANGLES_DEG:
                th = np.deg2rad(th_deg)
                px, py = p_freq * np.cos(th), p_freq * np.sin(th)
                ep = np.exp(1j * 2 * np.pi * (py * self.Y20 + px * self.X20)).astype(np.complex64)
                e2p = (ep * ep).astype(np.complex64)
                dems, oc, oa = [], [], []
                for mo in (+1.0, -1.0, +2.0, -2.0):
                    kys, kxs = mo * py, mo * px
                    dems.append(np.exp(-1j * 2 * np.pi * (kys * self.Y40 + kxs * self.X40))[None, :, :].astype(np.complex64))
                    Os = (
                        0.5 * (build_shifted_3d_otf(h_3d, +kz_step, kys, kxs, lam_em) + build_shifted_3d_otf(h_3d, -kz_step, kys, kxs, lam_em))
                        if abs(mo) == 1.0
                        else build_shifted_3d_otf(h_3d, 0.0, kys, kxs, lam_em)
                    )
                    oc.append(np.conj(Os).astype(np.complex64))
                    oa.append(np.abs(Os) ** 2)
                angles_3d.append({"e_p": ep, "e_2p": e2p, "demods": dems, "O_s_conj": oc, "O_s_abs2": oa})

            w3_den = 3.0 * (np.abs(O0_3d) ** 2) + (cfg["wiener_3d"] * otf_sc3) ** 2
            for a3 in angles_3d:
                for ab in a3["O_s_abs2"]:
                    w3_den = w3_den + ab
            w3_inv = (apo_3d / w3_den).astype(np.float32)

            self.pre[ch] = {
                "O_h": O_h,
                "H_foc": H_foc,
                "H_foc_r": H_foc_r,
                "O0_2d_ca": (3.0 * np.conj(O0_2d) * att0_2d).astype(np.complex64),
                "w2_inv": w2_inv,
                "angles_2d": angles_2d,
                "O_m0_r": O_m0_r,
                "O_m0": O_h,
                "O_m1": O_m1,
                "O0_3d_ca": (3.0 * np.conj(O0_3d) * att0_3d).astype(np.complex64),
                "w3_inv": w3_inv,
                "angles_3d": angles_3d,
            }

    def _noise_80(self, mu_e: np.ndarray, exp_s: float, rng: np.random.Generator) -> np.ndarray:
        """Apply PCO pco.edge 4.2 QE conversion (0.82/0.95), Poisson shot noise, and read+dark noise."""
        qe_ratio = np.float32(OMX_QE / KINETIX_QE)
        mu_det = np.maximum(mu_e, 0.0) * qe_ratio
        sigma_r = float(np.sqrt(1.05 ** 2 + 0.5 * exp_s))
        return rng.poisson(mu_det).astype(np.float32) + rng.normal(0.0, sigma_r, size=mu_det.shape).astype(np.float32)

    def run_single_modality(
        self,
        mode: str,
        vols: dict[str, np.ndarray],
        exp_mult_map: dict[str, float],
        seed: int = 20261121,
        raw_angle_idx: int = 0,
        raw_phase_idx: int = 0,
    ) -> dict[str, np.ndarray]:
        """Compute ONLY the requested OMX modality ('raw', '2dsim', '3dsim_mid', or '3dsim_mip')."""
        rng = np.random.default_rng(seed)
        sl = slice(Z_OBJ_START_OMX, Z_OBJ_START_OMX + NZ_OMX)
        out: dict[str, np.ndarray] = {}

        for ch in self.channels:
            p = self.pre[ch]
            exp_s = 0.010 * float(exp_mult_map[ch])

            if mode == "raw":
                obj_raw = np.zeros((NZ_PAD, NY_OMX20, NX_OMX20), dtype=np.float32)
                obj_raw[sl] = vols[ch]
                a3_0 = p["angles_3d"][int(raw_angle_idx) % 3]
                m_row = self._m3d_sep[int(raw_phase_idx) % 5]
                F_sum = (
                    np.fft.fftn(obj_raw, axes=(0, 1, 2)) * p["O_m0"]
                    + (2.0 * m_row[1]) * np.fft.fftn(obj_raw * a3_0["e_p"][None], axes=(0, 1, 2)) * p["O_m1"]
                    + (2.0 * m_row[3]) * np.fft.fftn(obj_raw * a3_0["e_2p"][None], axes=(0, 1, 2)) * p["O_m0"]
                )
                g20 = np.fft.ifftn(F_sum, axes=(0, 1, 2))[Z_OBJ_START_OMX + 4].real.astype(np.float32)
                out[ch] = self._noise_80(bin_20_to_80_sum(np.maximum(g20, 0.0)), exp_s, rng)
            elif mode == "2dsim":
                v9 = vols[ch]
                C0_20 = np.fft.irfft2(
                    (np.fft.rfft2(v9, axes=(1, 2)) * p["H_foc_r"]).sum(axis=0),
                    s=(NY_OMX20, NX_OMX20),
                    axes=(0, 1),
                ).astype(np.float32)
                bn2 = np.zeros((NY_OMX40, NX_OMX40), dtype=np.complex64)
                sum_c0 = np.zeros((NY_OMX40, NX_OMX40), dtype=np.float32)
                for a2 in p["angles_2d"]:
                    C1_20 = np.fft.ifft2(
                        (np.fft.fft2(v9 * a2["e_k2d"][None], axes=(1, 2)) * p["H_foc"]).sum(axis=0),
                        axes=(0, 1),
                    ).astype(np.complex64)
                    ar = np.empty((3, NY_OMX80, NX_OMX80), dtype=np.float32)
                    for j in range(3):
                        ar[j] = self._noise_80(bin_20_to_80_sum(np.maximum(C0_20 + np.real(self._m2d_pf[j] * C1_20), 0.0)), exp_s, rng)
                    u40 = fourier_zero_pad_80_to_40(ar) * 0.25
                    cmp2 = np.einsum("bk,kyx->byx", self._m2d_inv, u40)
                    sum_c0 += cmp2[0].real
                    Fp = np.fft.fft2(cmp2[1] * a2["demod_pos"], axes=(0, 1)).astype(np.complex64)
                    Fn = np.conj(Fp[self._neg_iy[:, None], self._neg_ix[None, :]])
                    bn2 += Fp * a2["O_s_conj"][0] + Fn * a2["O_s_conj"][1]
                bn2 += np.fft.fft2(sum_c0 / 3.0, axes=(0, 1)) * p["O0_2d_ca"]
                out[ch] = np.maximum((np.fft.ifft2(bn2 * p["w2_inv"], axes=(0, 1)).real * 4.0).astype(np.float32), 0.0)
            elif mode in ("3dsim_mid", "3dsim_mip"):
                obj_3d = np.zeros((NZ_PAD, NY_OMX20, NX_OMX20), dtype=np.float32)
                obj_3d[sl] = vols[ch]
                C0 = np.fft.irfftn(np.fft.rfftn(obj_3d, axes=(0, 1, 2)) * p["O_m0_r"], s=obj_3d.shape, axes=(0, 1, 2)).astype(np.float32)
                c0_sl = C0[sl]
                bn3 = np.zeros((NZ_PAD, NY_OMX40, NX_OMX40), dtype=np.complex64)
                sum_c0_3 = np.zeros((NZ_PAD, NY_OMX40, NX_OMX40), dtype=np.float32)
                for a3 in p["angles_3d"]:
                    Cp = np.fft.ifftn(np.fft.fftn(obj_3d * a3["e_p"][None], axes=(0, 1, 2)) * p["O_m1"], axes=(0, 1, 2)).astype(np.complex64)
                    C2p = np.fft.ifftn(np.fft.fftn(obj_3d * a3["e_2p"][None], axes=(0, 1, 2)) * p["O_m0"], axes=(0, 1, 2)).astype(np.complex64)
                    ar3 = np.zeros((5, NZ_PAD, NY_OMX80, NX_OMX80), dtype=np.float32)
                    for j in range(5):
                        mu_a = bin_20_to_80_sum(np.maximum(c0_sl + 2.0 * np.real(self._m3d_sep[j, 1] * Cp[sl] + self._m3d_sep[j, 3] * C2p[sl]), 0.0))
                        ar3[j, sl] = self._noise_80(mu_a, exp_s, rng)
                    u40_3 = fourier_zero_pad_80_to_40(ar3) * 0.25
                    cmp3 = np.einsum("bk,kzyx->bzyx", self._m3d_inv, u40_3)
                    sum_c0_3 += cmp3[0].real
                    for bi, bci in ((0, 1), (2, 3)):
                        Fp3 = np.fft.fftn(cmp3[bci] * a3["demods"][bi], axes=(0, 1, 2)).astype(np.complex64)
                        Fn3 = np.conj(Fp3[self._neg_iz[:, None, None], self._neg_iy[None, :, None], self._neg_ix[None, None, :]])
                        bn3 += Fp3 * a3["O_s_conj"][bi] + Fn3 * a3["O_s_conj"][bi + 1]
                bn3 += np.fft.fftn(sum_c0_3 / 3.0, axes=(0, 1, 2)) * p["O0_3d_ca"]
                rec3 = np.maximum((np.fft.ifftn(bn3 * p["w3_inv"], axes=(0, 1, 2)).real[sl] * 4.0).astype(np.float32), 0.0)
                out[ch] = rec3[4] if mode == "3dsim_mid" else rec3.max(axis=0)
            else:
                raise ValueError(f"Unknown OMXSimV4Engine mode: {mode}")
        return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OMX Flex SIM self-test and benchmark.")
    parser.add_argument("--self-test", action="store_true", help="Run optical PSF/SIM unit test and timing benchmark.")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
