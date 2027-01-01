# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""First-principles TIRF & 2D TIRF-SIM simulator for Vibrio cholerae T6SS.

Models:
- Evanescent excitation at coverslip glass y_glass = -(R_OM_MID + 5.0) = -425.0 nm,
  focus locked at coverslip-proximal inner membrane y_focus = -385.0 nm.
- Standard 100x / 1.49 NA Oil TIRF objective (n_imm = 1.518, n_cell = 1.38),
  penetration depth d_p = 100 nm @ 488 nm (scaled by lambda_ex / 488.0), 4.0x illumination.
- Detector: Teledyne Photometrics Kinetix 16-bit Dynamic Range mode
  (65 nm object pixel, 15,000 e- full well, 1.60 e- RMS read noise, 1.03 e-/px/s dark current).
- 2D TIRF-SIM: True sequential 9-frame (3 angles x 3 phases) Brownian walk reconstructed via
  Gustafsson 3x3 Fourier Wiener deconvolution onto a 32.5 nm/px grid (~90 nm XY resolution).
- Strictly conserves Lin et al. (2019) copy numbers with single universal PHI_0_PER_FP_20MS.
"""

import argparse
import math
import os
import sys
import time

import numpy as np

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import reconstruct_sim as rsim
import simulate_confocal as sconf
import simulate_fluor_physics as sfp

CHANNELS = ("TssB", "ClpV", "TssM", "TssG", "TssA")

Y_GLASS_NM = -(sfp.R_OM_MID + 5.0)  # -425.0 nm coverslip interface
Y_FOCUS_NM = -385.0                 # Coverslip-proximal inner membrane plane
DP_488_NM = 100.0
NA_TIRF = 1.49
N_IMM_TIRF = 1.518
N_CELL = 1.38
ILLUM_MULT_TIRF = 4.0

FULL_WELL_16 = 15000.0
READ_NOISE_16 = 1.60
EXP_MULT_TIRF = {"TssB": 1.0, "ClpV": 1.0, "TssM": 1.0, "TssG": 5.0, "TssA": 2.0}

DISP_MULT_TIRF = {"TssB": 0.80, "ClpV": 0.80, "TssM": 0.85, "TssG": 0.85, "TssA": 0.55}
DISP_MULT_TIRF_SIM = {"TssB": 0.80, "ClpV": 0.80, "TssM": 0.90, "TssG": 0.90, "TssA": 0.55}

NZ_TIRF = 21
DZ_TIRF = 50.0
Z0_TIRF = -500.0
NX_16, NY_16 = sconf.NX_FINE, sconf.NY_FINE  # 172 x 144 @ 16.25 nm
NX_65, NY_65 = sconf.NX_CONF, sconf.NY_CONF  # 43 x 36 @ 65.0 nm
NX_32, NY_32 = NX_65 * 2, NY_65 * 2          # 86 x 72 @ 32.5 nm


def tirf_weight(y_nm: np.ndarray, dp_nm: float) -> np.ndarray:
    """Evanescent intensity weight I(z) = exp(-max(y - y_glass, 0) / d_p)."""
    return np.exp(-np.maximum(np.asarray(y_nm, dtype=np.float64) - Y_GLASS_NM, 0.0) / float(dp_nm))


def build_tirf_focal_propagator(lam_em: float) -> np.ndarray:
    """Exact coherent-pupil FFT transfer H_foc[k, qy, qx] from each TIRF slice y_k -> Y_FOCUS_NM."""
    fy = np.fft.fftfreq(NY_16, sconf.DX_FINE)
    fx = np.fft.fftfreq(NX_16, sconf.DX_FINE)
    Fy, Fx = np.meshgrid(fy, fx, indexing="ij")
    u2 = Fy ** 2 + Fx ** 2
    mask = u2 <= ((NA_TIRF / lam_em) ** 2)
    kz_pupil = np.sqrt(np.maximum((N_IMM_TIRF / lam_em) ** 2 - u2, 0.0))

    h_list = []
    for k in range(NZ_TIRF):
        y_k = Z0_TIRF + k * DZ_TIRF
        dz_k = Y_FOCUS_NM - y_k
        phase = 2.0 * np.pi * dz_k * kz_pupil
        pupil = np.where(mask, np.exp(1j * phase), 0.0)
        h = np.abs(np.fft.ifft2(pupil)) ** 2
        h /= float(h.sum())
        h_list.append(np.fft.fft2(h).astype(np.complex64))
    return np.stack(h_list, axis=0)


def add_kinetix16_noise(mu_65: np.ndarray, exp_s: float, rng: np.random.Generator) -> np.ndarray:
    """Apply Kinetix 16-bit shot, dark-current (1.03 e-/s), and read noise (1.60 e- RMS)."""
    sigma_r = math.sqrt(READ_NOISE_16 ** 2 + 1.03 * exp_s)
    pois = rng.poisson(np.maximum(mu_65, 0.0)).astype(np.float64)
    gauss = rng.normal(0.0, sigma_r, size=mu_65.shape)
    return np.maximum(np.clip(pois + gauss + 0.24, 0.0, FULL_WELL_16) - 0.24, 0.0).astype(np.float32)


def fourier_zero_pad_65_to_32(arr_65: np.ndarray) -> np.ndarray:
    """Hermitian symmetry-preserving FFT zero-pad (36x43 @ 65 nm -> 72x86 @ 32.5 nm)."""
    arr = np.asarray(arr_65, dtype=np.float32)
    ny, nx = arr.shape[-2], arr.shape[-1]
    lead = arr.shape[:-2]
    F = np.fft.fft2(arr, axes=(-2, -1)).astype(np.complex64, copy=False)
    F2 = np.zeros(lead + (ny * 2, nx * 2), dtype=np.complex64)
    yp, ym = (ny + 1) // 2, ny // 2
    xp, xm = (nx + 1) // 2, nx // 2
    F2[..., :yp, :xp] = F[..., :yp, :xp]
    F2[..., :yp, -xm:] = F[..., :yp, -xm:]
    F2[..., -ym:, :xp] = F[..., -ym:, :xp]
    F2[..., -ym:, -xm:] = F[..., -ym:, -xm:]
    return (np.fft.ifft2(F2, axes=(-2, -1)).real * 4.0).astype(np.float32, copy=False)


def _splat_trilinear_accum(
    acc_flat: np.ndarray,
    pos_xyz: np.ndarray,
    weight: np.ndarray | float,
    nz: int,
    ny: int,
    nx: int,
    dx_nm: float,
    dz_nm: float,
    z0_nm: float,
) -> None:
    """Deposit exact world (X, Y, Z) emitter weights directly in-place onto flattened 3D voxel buffer."""
    if len(pos_xyz) == 0:
        return
    if np.ndim(weight) == 0:
        w = np.full(len(pos_xyz), float(weight), dtype=np.float64)
    else:
        w = np.asarray(weight, dtype=np.float64)

    u_x = np.clip((pos_xyz[:, 0] - sfp.CAM_CX) / dx_nm + 0.5 * nx - 0.5, 0.0, float(nx - 1) - 1e-6)
    u_y = np.clip(-(pos_xyz[:, 2] - sfp.CAM_CZ) / dx_nm + 0.5 * ny - 0.5, 0.0, float(ny - 1) - 1e-6)
    u_z = np.clip((pos_xyz[:, 1] - z0_nm) / dz_nm, 0.0, float(nz - 1) - 1e-6)

    iz0 = np.floor(u_z).astype(np.int32)
    iy0 = np.floor(u_y).astype(np.int32)
    ix0 = np.floor(u_x).astype(np.int32)
    fz = u_z - iz0
    fy = u_y - iy0
    fx = u_x - ix0
    iz1 = np.minimum(iz0 + 1, nz - 1)
    iy1 = np.minimum(iy0 + 1, ny - 1)
    ix1 = np.minimum(ix0 + 1, nx - 1)

    stride_z = ny * nx
    total_bins = nz * stride_z
    for dz_i, wz in ((iz0, 1.0 - fz), (iz1, fz)):
        for dy_i, wy in ((iy0, 1.0 - fy), (iy1, fy)):
            wzy = wz * wy
            for dx_i, wx in ((ix0, 1.0 - fx), (ix1, fx)):
                idx = (dz_i * stride_z + dy_i * nx + dx_i).astype(np.int64)
                acc_flat += np.bincount(idx, weights=w * wzy * wx, minlength=total_bins)


def generate_tirf_segment_volumes(
    bio_frame: float,
    timeline: dict,
    t_seg_s: float,
    n_segments: int,
    seed: int,
    channels: tuple[str, ...] = CHANNELS,
) -> list[dict[str, np.ndarray]]:
    """Simulate continuous 2D/3D random walk across n_segments sequential frames with exact TIRF decay."""
    abund = sfp.load_copy_numbers()
    rng_bound = np.random.default_rng(seed + int(round(bio_frame)) * 13 + 7)
    bound_pts, bound_counts = sfp.collect_bound_fluorophores_from_timeline(bio_frame, timeline, rng_bound)
    seg_vols = [{ch: None for ch in channels} for _ in range(n_segments)]

    for ci, ch in enumerate(channels):
        lam_ex = sconf.CH_SPECTRA[ch]["lam_ex"]
        dp_ex = DP_488_NM * (lam_ex / 488.0)
        y_cut = Y_GLASS_NM + 7.5 * dp_ex
        n_tot = abund[ch]
        n_bnd = bound_counts[ch]
        n_free = max(n_tot - n_bnd, 0)
        exp_m = float(EXP_MULT_TIRF[ch])

        photons_seg = sfp.PHI_0_PER_FP_20MS * (t_seg_s / 0.020) * exp_m * ILLUM_MULT_TIRF
        w_bnd = photons_seg * tirf_weight(bound_pts[ch][:, 1], dp_ex) if len(bound_pts[ch]) else np.zeros((0,))
        v_bnd = sfp.splat_trilinear(
            bound_pts[ch], w_bnd, NZ_TIRF, NY_16, NX_16, sconf.DX_FINE, DZ_TIRF, Z0_TIRF
        )

        if n_free <= 0:
            for si in range(n_segments):
                seg_vols[si][ch] = v_bnd.astype(np.float32)
            continue

        rng = np.random.default_rng(seed * 17 + int(round(bio_frame)) * 31 + ci * 131 + n_segments * 19)
        D = sfp.DIFF_NM2_S[ch]
        t_diff_seg = t_seg_s * exp_m

        if ch == "TssM":
            n_sub = max(16, min(256, int(math.ceil(2.0 * D * t_diff_seg / (16.0 ** 2)))))
            dt = max(t_diff_seg / float(n_sub), 1e-6)
            s, psi = sfp.sample_membrane_s_psi(n_free, rng, depth_inward=sfp.CYTO_DEPTH)
            w_sub = photons_seg / float(n_sub)
            for si in range(n_segments):
                acc = np.zeros((NZ_TIRF, NY_16, NX_16), dtype=np.float64)
                acc_flat = acc.ravel()
                buf_pts, buf_w, buf_n = [], [], 0
                for _ in range(n_sub):
                    s, psi, pos = sfp.step_membrane_manifold(s, psi, D, dt, rng, depth_inward=sfp.CYTO_DEPTH)
                    vis = pos[:, 1] <= y_cut
                    if np.any(vis):
                        p_vis = pos[vis]
                        buf_pts.append(p_vis)
                        buf_w.append(w_sub * tirf_weight(p_vis[:, 1], dp_ex))
                        buf_n += len(p_vis)
                        if buf_n >= 250000:
                            _splat_trilinear_accum(acc_flat, np.vstack(buf_pts), np.concatenate(buf_w), NZ_TIRF, NY_16, NX_16, sconf.DX_FINE, DZ_TIRF, Z0_TIRF)
                            buf_pts.clear()
                            buf_w.clear()
                            buf_n = 0
                if buf_n > 0:
                    _splat_trilinear_accum(acc_flat, np.vstack(buf_pts), np.concatenate(buf_w), NZ_TIRF, NY_16, NX_16, sconf.DX_FINE, DZ_TIRF, Z0_TIRF)
                seg_vols[si][ch] = (v_bnd + acc).astype(np.float32)
        else:
            if n_free > 4000:
                step_tgt = 45.0
                max_sub = 128 if n_segments > 1 else 240
            else:
                step_tgt = 22.0
                max_sub = 480
            n_sub = max(16, min(max_sub, int(math.ceil(2.0 * D * t_diff_seg / (step_tgt ** 2)))))
            dt = max(t_diff_seg / float(n_sub), 1e-6)

            if ch == "ClpV":
                fps_per_walker = 6
                n_w = max(n_free // 6, 1)
            elif ch == "TssA":
                fps_per_walker = 12
                n_w = max(int(round(n_free / 12.0)), 1)
            else:
                fps_per_walker = 1
                n_w = int(n_free)

            pos = sfp.sample_cyto_points(n_w, rng)
            sig_1d = math.sqrt(2.0 * D * dt)
            w_sub = (float(n_free) * photons_seg) / float(n_w * n_sub)
            for si in range(n_segments):
                acc = np.zeros((NZ_TIRF, NY_16, NX_16), dtype=np.float64)
                acc_flat = acc.ravel()
                buf_pts, buf_w, buf_n = [], [], 0
                for _ in range(n_sub):
                    prop = pos + rng.normal(0.0, sig_1d, size=pos.shape)
                    ok = sfp.is_inside_cyto(prop)
                    pos = np.where(ok[:, None], prop, pos)
                    vis = pos[:, 1] <= y_cut
                    if not np.any(vis):
                        continue
                    p_vis = pos[vis]
                    if fps_per_walker >= 6:
                        spread = 5.5 if ch == "TssA" else 3.0
                        sub_pts = np.repeat(p_vis, fps_per_walker, axis=0) + rng.normal(
                            0.0, spread, size=(len(p_vis) * fps_per_walker, 3)
                        )
                        buf_pts.append(sub_pts)
                        buf_w.append((w_sub / float(fps_per_walker)) * tirf_weight(sub_pts[:, 1], dp_ex))
                        buf_n += len(sub_pts)
                    else:
                        buf_pts.append(p_vis)
                        buf_w.append(w_sub * tirf_weight(p_vis[:, 1], dp_ex))
                        buf_n += len(p_vis)
                    if buf_n >= 250000:
                        _splat_trilinear_accum(acc_flat, np.vstack(buf_pts), np.concatenate(buf_w), NZ_TIRF, NY_16, NX_16, sconf.DX_FINE, DZ_TIRF, Z0_TIRF)
                        buf_pts.clear()
                        buf_w.clear()
                        buf_n = 0
                if buf_n > 0:
                    _splat_trilinear_accum(acc_flat, np.vstack(buf_pts), np.concatenate(buf_w), NZ_TIRF, NY_16, NX_16, sconf.DX_FINE, DZ_TIRF, Z0_TIRF)
                seg_vols[si][ch] = (v_bnd + acc).astype(np.float32)

    return seg_vols


class TirfSimulatorEngine:
    """First-principles TIRF (65 nm/px) and 2D TIRF-SIM (32.5 nm/px, NA 1.49, dp=100 nm) engine."""

    def __init__(self, channels: tuple[str, ...] = CHANNELS):
        self.channels = tuple(channels)
        lam_prop_cache: dict[float, np.ndarray] = {}
        self.H_prop: dict[str, np.ndarray] = {}
        for ch in self.channels:
            lam_em = sconf.CH_SPECTRA[ch]["lam_em"]
            if lam_em not in lam_prop_cache:
                lam_prop_cache[lam_em] = build_tirf_focal_propagator(lam_em)
            self.H_prop[ch] = lam_prop_cache[lam_em]

        self.Y16, self.X16 = rsim.make_grid_coords(NY_16, NX_16, sconf.DX_FINE, 0.0)
        self.Y32, self.X32 = rsim.make_grid_coords(NY_32, NX_32, 32.5, 1.5 * sconf.DX_FINE)
        self._neg_iy = (-np.arange(NY_32)) % NY_32
        self._neg_ix = (-np.arange(NX_32)) % NX_32

        m2 = 0.88
        M2 = np.array(
            [
                [1.0, 0.5 * m2 * np.exp(1j * 2.0 * np.pi * j / 3.0), 0.5 * m2 * np.exp(-1j * 2.0 * np.pi * j / 3.0)]
                for j in range(3)
            ],
            dtype=np.complex128,
        )
        self._m2d_inv = np.linalg.inv(M2).astype(np.complex64)
        self._m2d_pf = [np.complex64(m2 * np.exp(1j * 2.0 * np.pi * j / 3.0)) for j in range(3)]

        qy32 = np.fft.fftfreq(NY_32, 32.5)[:, None]
        qx32 = np.fft.fftfreq(NX_32, 32.5)[None, :]

        def otf_2d_tirf(lam_em: float, ky_s: float, kx_s: float) -> np.ndarray:
            qy = qy32 + ky_s
            qx = qx32 + kx_s
            q_rad = np.sqrt(qy ** 2 + qx ** 2)
            fc = 2.0 * NA_TIRF / lam_em
            rho = np.clip(q_rad / fc, 0.0, 1.0)
            otf = (2.0 / np.pi) * (np.arccos(rho) - rho * np.sqrt(np.maximum(1.0 - rho ** 2, 0.0)))
            otf = np.where(q_rad < fc, otf, 0.0)
            return otf * rsim.box4_mtf(qy, qx, dx_fine=sconf.DX_FINE)

        self.pre = {}
        for ch in self.channels:
            lam_ex = sconf.CH_SPECTRA[ch]["lam_ex"]
            lam_em = sconf.CH_SPECTRA[ch]["lam_em"]
            dp_ex = DP_488_NM * (lam_ex / 488.0)
            na_ex = math.sqrt(N_CELL ** 2 + (lam_ex / (4.0 * math.pi * dp_ex)) ** 2)
            k0 = 2.0 * na_ex / lam_ex
            w_p = 0.115 if ch == "TssM" else (0.090 if ch in ("TssG", "TssA") else 0.070)
            att_a = 0.65 if ch in ("TssB", "ClpV", "TssM") else 0.60

            O0 = otf_2d_tirf(lam_em, 0.0, 0.0)
            att0 = rsim.fair_sim_attenuation(qy32, qx32, a=att_a, fwhm_inv_nm=0.0022)
            apo = rsim.apodization_2d(lam_em, ny=NY_32, nx=NX_32, dx=32.5, k_max_sim=2.0 * NA_TIRF / lam_em + k0)

            angles = []
            for th_deg in rsim.ANGLES_DEG:
                th = math.radians(th_deg)
                kx, ky = k0 * math.cos(th), k0 * math.sin(th)
                e_k = np.exp(1j * 2.0 * math.pi * (ky * self.Y16 + kx * self.X16)).astype(np.complex64)
                dem_pos = np.exp(-1j * 2.0 * math.pi * (ky * self.Y32 + kx * self.X32)).astype(np.complex64)
                Os = (otf_2d_tirf(lam_em, +ky, +kx), otf_2d_tirf(lam_em, -ky, -kx))
                angles.append({
                    "e_k": e_k,
                    "dem_pos": dem_pos,
                    "O_s_conj": (np.conj(Os[0]).astype(np.complex64), np.conj(Os[1]).astype(np.complex64)),
                    "O_s_abs2": (np.abs(Os[0]) ** 2, np.abs(Os[1]) ** 2),
                })

            w_den = 3.0 * (np.abs(O0) ** 2) * (att0 ** 2) + (w_p ** 2)
            for a2 in angles:
                w_den = w_den + a2["O_s_abs2"][0] + a2["O_s_abs2"][1]
            self.pre[ch] = {
                "na_ex": na_ex,
                "k0": k0,
                "angles": angles,
                "O0_conj_att": (3.0 * np.conj(O0) * att0).astype(np.complex64),
                "w_inv": (apo / w_den).astype(np.float32),
            }

    def simulate_tirf_frame(
        self,
        bio_frame: float,
        timeline: dict,
        t_exp_s: float,
        seed: int,
    ) -> dict[str, np.ndarray]:
        """Simulate one noisy 65 nm/px 5-channel TIRF frame (36x43)."""
        vols = generate_tirf_segment_volumes(
            bio_frame, timeline, t_seg_s=t_exp_s, n_segments=1, seed=seed, channels=self.channels
        )[0]
        rng = np.random.default_rng(seed + 104729)
        noisy_d = {}
        for ch in self.channels:
            img_16 = np.fft.ifft2((np.fft.fft2(vols[ch], axes=(1, 2)) * self.H_prop[ch]).sum(axis=0)).real
            mu_65 = np.maximum(sconf._bin_fine_to_65(img_16), 0.0).astype(np.float32)
            exp_s = t_exp_s * float(EXP_MULT_TIRF[ch])
            noisy_d[ch] = add_kinetix16_noise(mu_65, exp_s, rng)
        return noisy_d

    def simulate_tirf_sim_frame(
        self,
        bio_frame: float,
        timeline: dict,
        t_raw_s: float,
        seed: int,
    ) -> dict[str, np.ndarray]:
        """Simulate one 32.5 nm/px 5-channel 2D TIRF-SIM reconstruction from 9 sequential frames (72x86)."""
        seq_vols_9 = generate_tirf_segment_volumes(
            bio_frame, timeline, t_seg_s=t_raw_s, n_segments=9, seed=seed, channels=self.channels
        )
        rng = np.random.default_rng(seed + 209441)
        rec_noisy = {}
        for ch in self.channels:
            p = self.pre[ch]
            Hp = self.H_prop[ch]
            exp_s = t_raw_s * float(EXP_MULT_TIRF[ch])

            bands_num = np.zeros((NY_32, NX_32), dtype=np.complex64)
            sum_c0 = np.zeros((NY_32, NX_32), dtype=np.float32)
            f_idx = 0
            for a2 in p["angles"]:
                ang_noisy = np.empty((3, NY_65, NX_65), dtype=np.float32)
                for j in range(3):
                    v_ch = seq_vols_9[f_idx][ch]
                    c0_16 = np.fft.ifft2((np.fft.fft2(v_ch, axes=(1, 2)) * Hp).sum(axis=0)).real
                    c1_16 = np.fft.ifft2((np.fft.fft2(v_ch * a2["e_k"][None, :, :], axes=(1, 2)) * Hp).sum(axis=0))
                    conv_j = c0_16 + np.real(self._m2d_pf[j] * c1_16)
                    mu_65 = np.maximum(sconf._bin_fine_to_65(np.maximum(conv_j, 0.0)), 0.0).astype(np.float32)
                    ang_noisy[j] = add_kinetix16_noise(mu_65, exp_s, rng)
                    f_idx += 1

                up32 = fourier_zero_pad_65_to_32(ang_noisy) * 0.25
                comp = np.einsum("bk,kyx->byx", self._m2d_inv, up32)
                sum_c0 += comp[0].real
                F_pos = np.fft.fft2(comp[1] * a2["dem_pos"], axes=(0, 1)).astype(np.complex64, copy=False)
                F_neg = np.conj(F_pos[self._neg_iy[:, None], self._neg_ix[None, :]])
                bands_num += F_pos * a2["O_s_conj"][0] + F_neg * a2["O_s_conj"][1]

            F0 = np.fft.fft2(sum_c0 * (1.0 / 3.0), axes=(0, 1)).astype(np.complex64, copy=False)
            bands_num = bands_num + F0 * p["O0_conj_att"]
            rec32 = (np.fft.ifft2(bands_num * p["w_inv"], axes=(0, 1)).real * 4.0).astype(np.float32, copy=False)
            rec_noisy[ch] = np.maximum(rec32, 0.0)
        return rec_noisy


def run_selftest() -> int:
    assert abs(float(tirf_weight(np.array([Y_GLASS_NM]), DP_488_NM)[0]) - 1.0) < 1e-12
    assert abs(float(tirf_weight(np.array([Y_GLASS_NM + DP_488_NM]), DP_488_NM)[0]) - math.exp(-1.0)) < 1e-12

    eng = TirfSimulatorEngine()
    for ch in CHANNELS:
        na_ex = eng.pre[ch]["na_ex"]
        assert na_ex < NA_TIRF, f"Invalid na_ex >= NA_TIRF for {ch}: {na_ex}"
        print(f"  {ch:4s}: na_ex={na_ex:.4f}, k0={eng.pre[ch]['k0']:.5f} nm^-1 (period={1.0/eng.pre[ch]['k0']:.1f} nm)")

    if os.path.isfile(sfp.TIMELINE_PATH):
        tl = sfp.load_v4_timeline(sfp.TIMELINE_PATH)
        for label, f_chk, is_sim, t_s in (
            ("TIRF_100ms", 5100, False, 0.100),
            ("TIRF_500ms", 5330, False, 0.500),
            ("TIRF_SIM_9x25ms", 7360, True, 0.025),
            ("TIRF_SIM_9x100ms", 7580, True, 0.100),
        ):
            bf, _ = sfp.eval_bio_clock_from_timeline(f_chk, tl)
            t0 = time.perf_counter()
            if is_sim:
                out = eng.simulate_tirf_sim_frame(bf, tl, t_raw_s=t_s, seed=20261120 + f_chk)
                exp_shape = (NY_32, NX_32)
            else:
                out = eng.simulate_tirf_frame(bf, tl, t_exp_s=t_s, seed=20261120 + f_chk)
                exp_shape = (NY_65, NX_65)
            dt = time.perf_counter() - t0
            for ch, arr in out.items():
                assert arr.shape == exp_shape, f"{label} {ch} wrong shape {arr.shape}"
                assert np.all(np.isfinite(arr)) and float(arr.min()) >= 0.0, f"{label} {ch} non-finite or negative"
            pks = {ch: round(float(out[ch].max()), 1) for ch in CHANNELS}
            print(f"  {label:17s} (f={f_chk}, bio={bf:7.1f}, {dt:5.2f}s): max={pks}")
    print("SIMULATE_TIRF_SELFTEST_OK")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="v4.2 first-principles TIRF & 2D TIRF-SIM simulator.")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(run_selftest())
