# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Generate v4 Preview Batch 1 (all 8 modalities x 3 timepoints on 3x2 6-panel layout + 3-row comparison sheets).

Uses first-principles 3D confined Brownian diffusion and discrete fluorophore emitters from
simulate_fluor_physics.py (zero EEVEE AOV shading distortion, zero artificial brightness factors).
Wavelengths: sfGFP (488/515 nm) for TssB, TssM, TssG, TssA; mScarlet (561/610 nm) for ClpV.
Does not modify T6SS_Animation.blend or data/pdb_templates.blend.

Usage:
    pixi run python \
        scripts/preview_v4_microscopy.py
"""

import math
import os
import shutil
import sys
import tempfile
import time

import bpy
import numpy as np

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import hud_builders
import reconstruct_sim as rsim
import simulate_confocal as sconf
import simulate_fluor_physics as sfp
from render_sim_worker import load_into_buffer, save_png_u8

OUT_DIR = os.environ.get("T6SS_PREVIEW_DIR", os.path.join(REPO_ROOT, "docs", "previews"))
BLEND_PATH = os.path.join(REPO_ROOT, "T6SS_Animation.blend")

RES_W, RES_H = 1920, 1080
TILE_W, TILE_H = 640, 540
FOV_X_NM = 2795.0
FOV_Y_NM = FOV_X_NM * (float(TILE_H) / float(TILE_W))  # 2358.28125 nm

# Merge linear RGB weights: TssB=Green, ClpV=Red, TssM=Magenta (0.5x disp across all), TssA=Cyan, TssG excluded
CYAN_RGB = (0.0, 0.85, 1.0)
MAG_RGB = (0.95, 0.08, 1.0)

# OMX 9-slice volume (z = -500..+500 nm @ 125 nm step inside NZ_PAD=16) eliminates inner-membrane axial edge ring
NZ_OMX = 9
Z_OBJ_START_OMX = 3   # slices [3..11] -> [-500, -375, -250, -125, 0, +125, +250, +375, +500]; center=7 (offset 4)
Z0_OMX_NM = -500.0
NX_OMX80, NY_OMX80 = 36, 30
NX_OMX40, NY_OMX40 = 72, 60
NX_OMX20, NY_OMX20 = 144, 120

TIMEPOINTS = ("t1", "t2", "t3")
TP_LABELS = {
    "t1": ("t1", "Early"),
    "t2": ("t2", "Extended"),
    "t3": ("t3", "Fired"),
}

CHANNELS = ("TssB", "ClpV", "TssM", "TssG", "TssA")


def _ensure_dir(d: str) -> None:
    os.makedirs(d, exist_ok=True)


def simulate_widefield_5ch(
    vols_fine: dict[str, np.ndarray],
    exp_s_base: float,
    exp_mult_map: dict[str, float],
    seed: int,
) -> dict[str, np.ndarray]:
    """First-principles 100x/1.45 NA 3D Widefield PSF + Kinetix 12-bit sCMOS noise across all 5 channels."""
    rng = np.random.default_rng(seed)
    nz_pad = 24
    z_base = 6
    out = {}
    psf_cache = {}
    for ch, vol in vols_fine.items():
        lam_em = sconf.CH_SPECTRA[ch]["lam_em"]
        if lam_em not in psf_cache:
            h_wf = sconf.build_widefield_psf_3d(
                lam_em, nz=nz_pad, ny=sconf.NY_FINE, nx=sconf.NX_FINE, dz=sconf.DZ_FINE, dx=sconf.DX_FINE
            )
            psf_cache[lam_em] = np.fft.rfftn(h_wf)
        exp_s = exp_s_base * float(exp_mult_map[ch])
        sigma_r = math.sqrt(1.20 ** 2 + 1.03 * exp_s)

        pad_v = np.zeros((nz_pad, sconf.NY_FINE, sconf.NX_FINE), dtype=np.float32)
        pad_v[z_base : z_base + sconf.NZ_OBJ_FINE] = vol
        conv = np.fft.irfftn(
            np.fft.rfftn(pad_v) * psf_cache[lam_em],
            s=(nz_pad, sconf.NY_FINE, sconf.NX_FINE),
            axes=(0, 1, 2),
        ).real
        mu_65 = np.maximum(sconf._bin_fine_to_65(conv[z_base + 5]), 0.0)
        noisy = np.clip(
            rng.poisson(mu_65).astype(np.float64) + rng.normal(0.0, sigma_r, size=mu_65.shape) + 0.24,
            0.0,
            1000.0,
        )
        out[ch] = np.maximum(noisy - 0.24, 0.0).astype(np.float32)
    return out


class OMXPreviewEngine:
    """Parameterized 9-slice OMX Flex simulator (sfGFP 488/515 nm for TssB/M/G/A, mScarlet 561/610 nm for ClpV)."""

    def __init__(self):
        self.Y20, self.X20 = rsim.make_grid_coords(NY_OMX20, NX_OMX20, rsim.DX_SIM, 0.0)
        self.Y40, self.X40 = rsim.make_grid_coords(NY_OMX40, NX_OMX40, 2.0 * rsim.DX_SIM, 1.5 * rsim.DX_SIM)
        self._neg_iz = (-np.arange(rsim.NZ_PAD)) % rsim.NZ_PAD
        self._neg_iy = (-np.arange(NY_OMX40)) % NY_OMX40
        self._neg_ix = (-np.arange(NX_OMX40)) % NX_OMX40

        m2 = rsim.EX_CONTRAST
        M2 = np.array(
            [[1.0, 0.5 * m2 * np.exp(1j * 2 * np.pi * j / 3), 0.5 * m2 * np.exp(-1j * 2 * np.pi * j / 3)] for j in range(3)],
            dtype=np.complex128,
        )
        self._m2d_inv = np.linalg.inv(M2).astype(np.complex64)
        self._m2d_pf = [np.complex64(m2 * np.exp(1j * 2 * np.pi * j / 3)) for j in range(3)]

        n3b = 1.0 + 2.0 * (rsim.C_3BEAM ** 2)
        m1 = rsim.EX_CONTRAST * (4.0 * rsim.C_3BEAM) / n3b
        m2_3 = rsim.EX_CONTRAST * (2.0 * (rsim.C_3BEAM ** 2)) / n3b
        bm = np.array([0, +1, -1, +2, -2], dtype=np.float64)
        aa = np.array([1.0, 0.5 * m1, 0.5 * m1, 0.5 * m2_3, 0.5 * m2_3], dtype=np.float64)
        self._m3d_sep = np.array(
            [[aa[k] * np.exp(1j * bm[k] * (2 * np.pi * j / 5)) for k in range(5)] for j in range(5)],
            dtype=np.complex128,
        ).astype(np.complex64)
        self._m3d_inv = np.linalg.inv(self._m3d_sep.astype(np.complex128)).astype(np.complex64)

        iz_idx = (np.arange(rsim.NZ_PAD) + rsim.NZ_PAD // 2) % rsim.NZ_PAD - (rsim.NZ_PAD // 2)
        dz_arr = iz_idx * rsim.DZ_SIM
        qy40 = np.fft.fftfreq(NY_OMX40, 40.0)
        qx40 = np.fft.fftfreq(NX_OMX40, 40.0)
        qz40 = np.fft.fftfreq(rsim.NZ_PAD, rsim.DZ_SIM)

        # Wavelength-accurate optical specs: sfGFP (488/515 nm) for TssB/M/G/A; mScarlet (561/610 nm) for ClpV
        omx_cfg = {
            "TssB": {"lam_ex": 488.0, "lam_em": 515.0, "wiener_2d": 0.060, "wiener_3d": 0.045, "att_2d": 0.65, "att_3d": 0.55},
            "ClpV": {"lam_ex": 561.0, "lam_em": 610.0, "wiener_2d": 0.060, "wiener_3d": 0.045, "att_2d": 0.65, "att_3d": 0.55},
            "TssG": {"lam_ex": 488.0, "lam_em": 515.0, "wiener_2d": 0.080, "wiener_3d": 0.065, "att_2d": 0.60, "att_3d": 0.55},
            "TssM": {"lam_ex": 488.0, "lam_em": 515.0, "wiener_2d": 0.070, "wiener_3d": 0.055, "att_2d": 0.65, "att_3d": 0.55},
            "TssA": {"lam_ex": 488.0, "lam_em": 515.0, "wiener_2d": 0.080, "wiener_3d": 0.065, "att_2d": 0.60, "att_3d": 0.55},
        }
        self.pre = {}
        for ch, cfg in omx_cfg.items():
            lam_ex, lam_em = cfg["lam_ex"], cfg["lam_em"]
            h_3d = rsim.build_psf_3d(lam_em, nz=rsim.NZ_PAD, ny=NY_OMX20, nx=NX_OMX20, dz=rsim.DZ_SIM, dx=20.0)
            O_h = np.fft.fftn(h_3d).astype(np.complex64)
            H_foc = np.stack(
                [np.fft.fft2(h_3d[(4 - k) % rsim.NZ_PAD]) for k in range(NZ_OMX)], axis=0
            ).astype(np.complex64)
            H_foc_r = np.stack(
                [np.fft.rfft2(h_3d[(4 - k) % rsim.NZ_PAD]) for k in range(NZ_OMX)], axis=0
            ).astype(np.complex64)

            k0 = 2.0 * rsim.FRAC_NA * rsim.NA_OMX / lam_ex
            O0_2d = rsim.build_exact_shifted_2d_otf(lam_em, 0.0, 0.0, ny=NY_OMX40, nx=NX_OMX40, dx=40.0)
            att0_2d = rsim.fair_sim_attenuation(qy40[:, None], qx40[None, :], a=cfg["att_2d"])
            apo_2d = rsim.apodization_2d(
                lam_em, ny=NY_OMX40, nx=NX_OMX40, dx=40.0, k_max_sim=2.0 * rsim.NA_OMX / lam_em + k0
            )
            angles_2d = []
            for th_deg in rsim.ANGLES_DEG:
                th = np.deg2rad(th_deg)
                kx, ky = k0 * np.cos(th), k0 * np.sin(th)
                e_k2d = np.exp(1j * 2 * np.pi * (ky * self.Y20 + kx * self.X20)).astype(np.complex64)
                dem_pos = np.exp(-1j * 2 * np.pi * (ky * self.Y40 + kx * self.X40)).astype(np.complex64)
                O_s_2d = (
                    rsim.build_exact_shifted_2d_otf(lam_em, +ky, +kx, ny=NY_OMX40, nx=NX_OMX40, dx=40.0),
                    rsim.build_exact_shifted_2d_otf(lam_em, -ky, -kx, ny=NY_OMX40, nx=NX_OMX40, dx=40.0),
                )
                angles_2d.append(
                    {
                        "e_k2d": e_k2d,
                        "demod_pos": dem_pos,
                        "O_s_conj": (np.conj(O_s_2d[0]).astype(np.complex64), np.conj(O_s_2d[1]).astype(np.complex64)),
                        "O_s_abs2": (np.abs(O_s_2d[0]) ** 2, np.abs(O_s_2d[1]) ** 2),
                    }
                )

            w2_den = 3.0 * (np.abs(O0_2d) ** 2) + cfg["wiener_2d"] ** 2
            for a2 in angles_2d:
                w2_den = w2_den + a2["O_s_abs2"][0] + a2["O_s_abs2"][1]
            w2_inv = (apo_2d / w2_den).astype(np.float32)

            p_freq = rsim.FRAC_NA * rsim.NA_OMX / lam_ex
            cos_a = np.sqrt(1.0 - (rsim.FRAC_NA * rsim.NA_OMX / rsim.N_IMM) ** 2)
            kz_step = 2.0 * np.pi * (rsim.N_IMM / lam_ex) * (1.0 - cos_a)
            O_m0_r = np.fft.rfftn(h_3d, axes=(0, 1, 2)).astype(np.complex64)
            O_m1 = np.fft.fftn(h_3d * np.cos(kz_step * dz_arr)[:, None, None]).astype(np.complex64)
            O0_3d = rsim.build_shifted_3d_otf(h_3d, 0.0, 0.0, 0.0, lam_em, dz=rsim.DZ_SIM, dx_20=20.0, dx_40=40.0)
            otf_sc3 = float(np.abs(O0_3d).max())
            att0_3d = (
                1.0
                - cfg["att_3d"]
                * np.exp(-0.5 * (np.sqrt(qy40[None, :, None] ** 2 + qx40[None, None, :] ** 2) / 0.00085) ** 2)
                * np.exp(-0.5 * (qz40[:, None, None] / 0.0012) ** 2)
            )
            apo_3d = rsim.apodization_3d(lam_em, lam_ex, nz=rsim.NZ_PAD, ny=NY_OMX40, nx=NX_OMX40, dz=rsim.DZ_SIM, dx=40.0)
            angles_3d = []
            for th_deg in rsim.ANGLES_DEG:
                th = np.deg2rad(th_deg)
                px, py = p_freq * np.cos(th), p_freq * np.sin(th)
                ep = np.exp(1j * 2 * np.pi * (py * self.Y20 + px * self.X20)).astype(np.complex64)
                e2p = (ep * ep).astype(np.complex64)
                dems, oc, oa = [], [], []
                for mo in (+1.0, -1.0, +2.0, -2.0):
                    kys, kxs = mo * py, mo * px
                    dems.append(np.exp(-1j * 2 * np.pi * (kys * self.Y40 + kxs * self.X40))[None, :, :].astype(np.complex64))
                    Os = (
                        0.5
                        * (
                            rsim.build_shifted_3d_otf(h_3d, +kz_step, kys, kxs, lam_em)
                            + rsim.build_shifted_3d_otf(h_3d, -kz_step, kys, kxs, lam_em)
                        )
                        if abs(mo) == 1.0
                        else rsim.build_shifted_3d_otf(h_3d, 0.0, kys, kxs, lam_em)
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
        """Apply physical PCO pco.edge 4.2 QE conversion (0.82/0.95), Poisson shot noise, and read+dark noise."""
        qe_ratio = np.float32(rsim.OMX_QE / rsim.KINETIX_QE)
        mu_det = np.maximum(mu_e, 0.0) * qe_ratio
        sigma_r = math.sqrt(1.05 ** 2 + 0.5 * exp_s)
        noisy = rng.poisson(mu_det).astype(np.float32) + rng.normal(0.0, sigma_r, size=mu_det.shape).astype(np.float32)
        return noisy

    def run_all_modalities(
        self,
        vols_raw: dict[str, np.ndarray],
        vols_2d: dict[str, np.ndarray],
        vols_3d: dict[str, np.ndarray],
        exp_mult_map: dict[str, float],
        seed: int = 20261121,
    ) -> dict[str, dict[str, np.ndarray]]:
        """Run Raw 3D-SIM stripe frame, 2D-SIM, 3D-SIM Mid (z=0), and 3D-SIM Z-MIP (9x125 nm)."""
        rng = np.random.default_rng(seed)
        res = {"Raw": {}, "2D_SIM": {}, "3D_Mid": {}, "3D_MIP": {}}
        sl = slice(Z_OBJ_START_OMX, Z_OBJ_START_OMX + NZ_OMX)

        for ch in CHANNELS:
            p = self.pre[ch]
            exp_s = 0.010 * float(exp_mult_map[ch])

            # 1. Raw 3D-SIM stripe frame (1 single frame at angle=0, phase=1, center Z=0 index 7)
            obj_raw = np.zeros((rsim.NZ_PAD, NY_OMX20, NX_OMX20), dtype=np.float32)
            obj_raw[sl] = vols_raw[ch]
            a3_0 = p["angles_3d"][0]
            m_row = self._m3d_sep[1]
            F_sum = (
                np.fft.fftn(obj_raw, axes=(0, 1, 2)) * p["O_m0"]
                + (2.0 * m_row[1]) * np.fft.fftn(obj_raw * a3_0["e_p"][None], axes=(0, 1, 2)) * p["O_m1"]
                + (2.0 * m_row[3]) * np.fft.fftn(obj_raw * a3_0["e_2p"][None], axes=(0, 1, 2)) * p["O_m0"]
            )
            g20 = np.fft.ifftn(F_sum, axes=(0, 1, 2))[Z_OBJ_START_OMX + 4].real.astype(np.float32)
            res["Raw"][ch] = self._noise_80(rsim.bin_20_to_80_sum(np.maximum(g20, 0.0)), exp_s, rng)

            # 2. 2D-SIM (9 raw frames integrated across Brownian walk in vols_2d)
            v9_2d = vols_2d[ch]
            C0_20 = np.fft.irfft2(
                (np.fft.rfft2(v9_2d, axes=(1, 2)) * p["H_foc_r"]).sum(axis=0),
                s=(NY_OMX20, NX_OMX20),
                axes=(0, 1),
            ).astype(np.float32)
            bn2 = np.zeros((NY_OMX40, NX_OMX40), dtype=np.complex64)
            sum_c0_2 = np.zeros((NY_OMX40, NX_OMX40), dtype=np.float32)
            for a2 in p["angles_2d"]:
                C1_20 = np.fft.ifft2((np.fft.fft2(v9_2d * a2["e_k2d"][None], axes=(1, 2)) * p["H_foc"]).sum(axis=0), axes=(0, 1)).astype(np.complex64)
                ar = np.empty((3, NY_OMX80, NX_OMX80), dtype=np.float32)
                for j in range(3):
                    ar[j] = self._noise_80(rsim.bin_20_to_80_sum(np.maximum(C0_20 + np.real(self._m2d_pf[j] * C1_20), 0.0)), exp_s, rng)
                u40 = rsim.fourier_zero_pad_80_to_40(ar) * 0.25
                cmp2 = np.einsum("bk,kyx->byx", self._m2d_inv, u40)
                sum_c0_2 += cmp2[0].real
                Fp = np.fft.fft2(cmp2[1] * a2["demod_pos"], axes=(0, 1)).astype(np.complex64)
                Fn = np.conj(Fp[self._neg_iy[:, None], self._neg_ix[None, :]])
                bn2 += Fp * a2["O_s_conj"][0] + Fn * a2["O_s_conj"][1]
            bn2 += np.fft.fft2(sum_c0_2 / 3.0, axes=(0, 1)) * p["O0_2d_ca"]
            res["2D_SIM"][ch] = np.maximum((np.fft.ifft2(bn2 * p["w2_inv"], axes=(0, 1)).real * 4.0).astype(np.float32), 0.0)

            # 3. 3D-SIM (9 Z-slices x 3 angles x 5 phases = 135 raw frames across vols_3d)
            obj_3d = np.zeros((rsim.NZ_PAD, NY_OMX20, NX_OMX20), dtype=np.float32)
            obj_3d[sl] = vols_3d[ch]
            C0 = np.fft.irfftn(np.fft.rfftn(obj_3d, axes=(0, 1, 2)) * p["O_m0_r"], s=obj_3d.shape, axes=(0, 1, 2)).astype(np.float32)
            c0_sl = C0[sl]
            bn3 = np.zeros((rsim.NZ_PAD, NY_OMX40, NX_OMX40), dtype=np.complex64)
            sum_c0_3 = np.zeros((rsim.NZ_PAD, NY_OMX40, NX_OMX40), dtype=np.float32)
            for a3 in p["angles_3d"]:
                Cp = np.fft.ifftn(np.fft.fftn(obj_3d * a3["e_p"][None], axes=(0, 1, 2)) * p["O_m1"], axes=(0, 1, 2)).astype(np.complex64)
                C2p = np.fft.ifftn(np.fft.fftn(obj_3d * a3["e_2p"][None], axes=(0, 1, 2)) * p["O_m0"], axes=(0, 1, 2)).astype(np.complex64)
                ar3 = np.zeros((5, rsim.NZ_PAD, NY_OMX80, NX_OMX80), dtype=np.float32)
                for j in range(5):
                    mu_a = rsim.bin_20_to_80_sum(
                        np.maximum(c0_sl + 2.0 * np.real(self._m3d_sep[j, 1] * Cp[sl] + self._m3d_sep[j, 3] * C2p[sl]), 0.0)
                    )
                    ar3[j, sl] = self._noise_80(mu_a, exp_s, rng)
                u40_3 = rsim.fourier_zero_pad_80_to_40(ar3) * 0.25
                cmp3 = np.einsum("bk,kzyx->bzyx", self._m3d_inv, u40_3)
                sum_c0_3 += cmp3[0].real
                for bi, bci in ((0, 1), (2, 3)):
                    Fp3 = np.fft.fftn(cmp3[bci] * a3["demods"][bi], axes=(0, 1, 2)).astype(np.complex64)
                    Fn3 = np.conj(Fp3[self._neg_iz[:, None, None], self._neg_iy[None, :, None], self._neg_ix[None, None, :]])
                    bn3 += Fp3 * a3["O_s_conj"][bi] + Fn3 * a3["O_s_conj"][bi + 1]
            bn3 += np.fft.fftn(sum_c0_3 / 3.0, axes=(0, 1, 2)) * p["O0_3d_ca"]
            rec3 = np.maximum((np.fft.ifftn(bn3 * p["w3_inv"], axes=(0, 1, 2)).real[sl] * 4.0).astype(np.float32), 0.0)
            res["3D_Mid"][ch] = rec3[4]        # Exact center z=0 nm slice inside 9-slice [-500..+500] volume!
            res["3D_MIP"][ch] = rec3.max(axis=0)
        return res


def compose_3x2_image(
    ch_maps: dict[str, np.ndarray],
    scales: dict[str, float],
    pixel_grid_nm: float,
    tssm_disp_mult: float = 0.5,
) -> np.ndarray:
    """Tile Merge/TssB/ClpV (row 0) and TssG/TssM/TssA (row 1) onto 1920x1080 uint8 with fixed linear LUTs."""
    ny_g, nx_g = next(iter(ch_maps.values())).shape
    grid_w_nm = nx_g * pixel_grid_nm
    grid_h_nm = ny_g * pixel_grid_nm
    x_px_nm = -0.5 * FOV_X_NM + (np.arange(TILE_W, dtype=np.float64) + 0.5) * (FOV_X_NM / float(TILE_W))
    y_px_nm = -0.5 * FOV_Y_NM + (np.arange(TILE_H, dtype=np.float64) + 0.5) * (FOV_Y_NM / float(TILE_H))
    ix_raw = np.floor((x_px_nm + 0.5 * grid_w_nm) / pixel_grid_nm).astype(np.int32)[None, :]
    iy_raw = np.floor((y_px_nm + 0.5 * grid_h_nm) / pixel_grid_nm).astype(np.int32)[:, None]
    in_fov = (ix_raw >= 0) & (ix_raw < nx_g) & (iy_raw >= 0) & (iy_raw < ny_g)
    ix = np.clip(ix_raw, 0, nx_g - 1)
    iy = np.clip(iy_raw, 0, ny_g - 1)

    norm_s = {ch: np.clip(ch_maps[ch] / np.float32(max(scales[ch], 1e-6)), 0.0, 1.0) for ch in CHANNELS}
    norm_s["TssM"] = np.clip(norm_s["TssM"] * np.float32(tssm_disp_mult), 0.0, 1.0)
    tiles = {ch: np.where(in_fov, norm_s[ch][iy, ix], np.float32(0.0)) for ch in norm_s}

    m_r = np.clip(tiles["ClpV"] + np.float32(MAG_RGB[0]) * tiles["TssM"] + np.float32(CYAN_RGB[0]) * tiles["TssA"], 0.0, 1.0)
    m_g = np.clip(tiles["TssB"] + np.float32(MAG_RGB[1]) * tiles["TssM"] + np.float32(CYAN_RGB[1]) * tiles["TssA"], 0.0, 1.0)
    m_b = np.clip(np.float32(MAG_RGB[2]) * tiles["TssM"] + np.float32(CYAN_RGB[2]) * tiles["TssA"], 0.0, 1.0)

    canvas = np.zeros((RES_H, RES_W, 3), dtype=np.uint8)
    r0_m = canvas[0:TILE_H, 0:TILE_W]
    r0_m[..., 0] = np.rint(m_r * 255.0).astype(np.uint8)
    r0_m[..., 1] = np.rint(m_g * 255.0).astype(np.uint8)
    r0_m[..., 2] = np.rint(m_b * 255.0).astype(np.uint8)
    canvas[0:TILE_H, TILE_W : 2 * TILE_W, :] = np.rint(tiles["TssB"] * 255.0).astype(np.uint8)[..., None]
    canvas[0:TILE_H, 2 * TILE_W : RES_W, :] = np.rint(tiles["ClpV"] * 255.0).astype(np.uint8)[..., None]
    canvas[TILE_H:RES_H, 0:TILE_W, :] = np.rint(tiles["TssG"] * 255.0).astype(np.uint8)[..., None]
    canvas[TILE_H:RES_H, TILE_W : 2 * TILE_W, :] = np.rint(tiles["TssM"] * 255.0).astype(np.uint8)[..., None]
    canvas[TILE_H:RES_H, 2 * TILE_W : RES_W, :] = np.rint(tiles["TssA"] * 255.0).astype(np.uint8)[..., None]

    div_col = np.array([71, 85, 105], dtype=np.uint8)
    canvas[TILE_H - 1 : TILE_H + 1, :, :] = div_col
    canvas[:, TILE_W - 1 : TILE_W + 1, :] = div_col
    canvas[:, 2 * TILE_W - 1 : 2 * TILE_W + 1, :] = div_col
    return canvas


def compose_sheet_3tp(
    tp_maps: dict[str, dict[str, np.ndarray]],
    scales: dict[str, float],
    pixel_grid_nm: float,
    tssm_disp_mult: float = 0.5,
) -> np.ndarray:
    """Compose 3 rows (t1, t2, t3) x 6 columns (Merge, TssB, ClpV, TssG, TssM, TssA) on 1920x1080 canvas."""
    # Geometry: top header y=0..84, left labels x=0..60, 6 cols x 310 px = 1860 px (60..1920), 3 rows x 332 px = 996 px (84..1080)
    hdr_h, left_w = 84, 60
    cw, rh = 310, 332
    fov_s_x = 2620.0
    fov_s_y = fov_s_x * (float(rh) / float(cw))  # ~2805 nm

    first_arr = next(iter(tp_maps["t1"].values()))
    ny_g, nx_g = first_arr.shape
    grid_w_nm = nx_g * pixel_grid_nm
    grid_h_nm = ny_g * pixel_grid_nm
    x_px_nm = -0.5 * fov_s_x + (np.arange(cw, dtype=np.float64) + 0.5) * (fov_s_x / float(cw))
    y_px_nm = -0.5 * fov_s_y + (np.arange(rh, dtype=np.float64) + 0.5) * (fov_s_y / float(rh))
    ix_raw = np.floor((x_px_nm + 0.5 * grid_w_nm) / pixel_grid_nm).astype(np.int32)[None, :]
    iy_raw = np.floor((y_px_nm + 0.5 * grid_h_nm) / pixel_grid_nm).astype(np.int32)[:, None]
    in_fov = (ix_raw >= 0) & (ix_raw < nx_g) & (iy_raw >= 0) & (iy_raw < ny_g)
    ix = np.clip(ix_raw, 0, nx_g - 1)
    iy = np.clip(iy_raw, 0, ny_g - 1)

    canvas = np.zeros((RES_H, RES_W, 3), dtype=np.uint8)
    canvas[:hdr_h, :, :] = np.array([10, 17, 34], dtype=np.uint8)
    canvas[:, :left_w, :] = np.array([10, 17, 34], dtype=np.uint8)

    col_order = ("Merge", "TssB", "ClpV", "TssG", "TssM", "TssA")
    for r_idx, tp in enumerate(TIMEPOINTS):
        cmaps = tp_maps[tp]
        norm_s = {ch: np.clip(cmaps[ch] / np.float32(max(scales[ch], 1e-6)), 0.0, 1.0) for ch in CHANNELS}
        norm_s["TssM"] = np.clip(norm_s["TssM"] * np.float32(tssm_disp_mult), 0.0, 1.0)
        tiles = {ch: np.where(in_fov, norm_s[ch][iy, ix], np.float32(0.0)) for ch in norm_s}

        y0, y1 = hdr_h + r_idx * rh, hdr_h + (r_idx + 1) * rh
        for c_idx, cname in enumerate(col_order):
            x0, x1 = left_w + c_idx * cw, left_w + (c_idx + 1) * cw
            if cname == "Merge":
                m_r = np.clip(tiles["ClpV"] + np.float32(MAG_RGB[0]) * tiles["TssM"] + np.float32(CYAN_RGB[0]) * tiles["TssA"], 0.0, 1.0)
                m_g = np.clip(tiles["TssB"] + np.float32(MAG_RGB[1]) * tiles["TssM"] + np.float32(CYAN_RGB[1]) * tiles["TssA"], 0.0, 1.0)
                m_b = np.clip(np.float32(MAG_RGB[2]) * tiles["TssM"] + np.float32(CYAN_RGB[2]) * tiles["TssA"], 0.0, 1.0)
                blk = canvas[y0:y1, x0:x1]
                blk[..., 0] = np.rint(m_r * 255.0).astype(np.uint8)
                blk[..., 1] = np.rint(m_g * 255.0).astype(np.uint8)
                blk[..., 2] = np.rint(m_b * 255.0).astype(np.uint8)
            else:
                canvas[y0:y1, x0:x1, :] = np.rint(tiles[cname] * 255.0).astype(np.uint8)[..., None]

    div_col = np.array([71, 85, 105], dtype=np.uint8)
    canvas[hdr_h - 1 : hdr_h + 1, :, :] = div_col
    for r_idx in (1, 2):
        yy = hdr_h + r_idx * rh
        canvas[yy - 1 : yy + 1, :, :] = div_col
    canvas[:, left_w - 1 : left_w + 1, :] = div_col
    for c_idx in range(1, 6):
        xx = left_w + c_idx * cw
        canvas[44:, xx - 1 : xx + 1, :] = div_col
    return canvas


def render_hud_overlays(scene: bpy.types.Scene, banner_specs: list[dict]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Render crisp Blender vector HUDs for both the 24 3x2 individual frames and the 8 comparison sheets."""
    vl_main = scene.view_layers["ViewLayer"]
    vl_hud = scene.view_layers["HUD_Overlay"]
    vl_main.use = False
    vl_hud.use = True

    cam_narrative = bpy.data.objects["Camera_Narrative"]
    if cam_narrative.animation_data:
        cam_narrative.animation_data_clear()
    cam_narrative.location = (-20.0, -(3350.0 * 45.0 / 36.0), +20.0)
    cam_narrative.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    scene.camera = cam_narrative

    col_fhud = bpy.data.collections["Annotations_HUD_FluorOverlay"]
    for ob in list(col_fhud.objects):
        ob.hide_viewport = True
        ob.hide_render = True
        if ob.animation_data:
            ob.animation_data_clear()

    mat_text = bpy.data.materials["Mat_HUD_Text"]
    mat_card = bpy.data.materials["Mat_HUD_Fluor_Card"]
    font_bold = bpy.data.objects["HUD_05D_OMX_2DSIM_Title"].data.font
    font_reg = bpy.data.objects["HUD_05D_OMX_2DSIM_Subtitle"].data.font

    def _make_pill(cid, title, subtitle, accent_hex, x0, y_anc, anchor_mode="TOP", t_sz=0.128, s_sz=0.088, title_hex="#F8FAFC"):
        acc_r = hud_builders._hex_lin_rgba(accent_hex, 1.0)
        tit_r = hud_builders._hex_lin_rgba(title_hex, 1.0)
        sub_r = hud_builders._hex_lin_rgba("#CBD5E1", 1.0)
        pan_r = hud_builders._hex_lin_rgba("#070D19", 1.0)

        t_o, tx0, tx1, ty0, ty1 = hud_builders._make_text_obj(
            f"{cid}_T", title, font_bold, t_sz, 0.0, tit_r, mat_text, col_fhud, cam_narrative, 0.0, 0.0, z=-8.00, space_line=1.08
        )
        items = [(t_o, tit_r, 0.0, tx0, tx1, ty0, ty1)]
        if subtitle:
            s_o, sx0, sx1, sy0, sy1 = hud_builders._make_text_obj(
                f"{cid}_S", subtitle, font_reg, s_sz, 0.0, sub_r, mat_text, col_fhud, cam_narrative, 0.0, 0.0, z=-8.00, space_line=1.10
            )
            sy = ty0 - 0.032 - sy1
            items.append((s_o, sub_r, sy, sx0, sx1, sy0, sy1))
        cw = max(it[4] for it in items)
        tw = max(it[2] + it[6] for it in items)
        bw = min(it[2] + it[5] for it in items)
        pl, pr, pt, pb = 0.085, 0.085, 0.052, 0.052
        cx0, cx1 = x0, x0 + cw + pl + pr
        h = (tw - bw) + pt + pb
        cy1 = y_anc if anchor_mode == "TOP" else y_anc + h
        cy0 = cy1 - h
        for ob, rgba, y_rel, _, _, _, _ in items:
            ob.location.x = cx0 + pl
            ob.location.y = y_rel + (cy1 - pt) - tw
            ob.color = rgba
            ob.hide_viewport = False
            ob.hide_render = False
        me_bg = hud_builders._make_rounded_rect_mesh(f"{cid}_Bg", cx0, cx1, cy0, cy1, radius=0.042, segs=6)
        bg = bpy.data.objects.new(f"{cid}_Bg", me_bg)
        col_fhud.objects.link(bg)
        bg.parent = cam_narrative
        bg.location = (0, 0, -8.02)
        bg.color = pan_r
        bg.data.materials.append(mat_card)
        hud_builders._configure_hud_flags(bg)
        bg.hide_viewport = False
        bg.hide_render = False
        me_bar = hud_builders._make_rounded_rect_mesh(f"{cid}_Bar", cx0, cx0 + 0.026, cy0, cy1, radius=0.013, segs=4)
        bar = bpy.data.objects.new(f"{cid}_Bar", me_bar)
        col_fhud.objects.link(bar)
        bar.parent = cam_narrative
        bar.location = (0, 0, -8.01)
        bar.color = acc_r
        bar.data.materials.append(mat_text)
        hud_builders._configure_hud_flags(bar)
        bar.hide_viewport = False
        bar.hide_render = False
        return [it[0] for it in items] + [bg, bar]

    comp_h = bpy.data.node_groups.new("Comp_Prev_HUD", "CompositorNodeTree")
    scene.compositing_node_group = comp_h
    comp_h.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl_h = comp_h.nodes.new("CompositorNodeRLayers")
    rl_h.scene = scene
    rl_h.layer = vl_hud.name
    comp_h.links.new(rl_h.outputs["Image"], comp_h.nodes.new("NodeGroupOutput").inputs["Image"])

    scene.render.resolution_x = RES_W
    scene.render.resolution_y = RES_H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    tmp = tempfile.mkdtemp(prefix="v4_hud_")
    buf_h = np.empty(RES_W * RES_H * 4, dtype=np.float32)

    # ---- PART A: 3x2 Frame HUDs (one per modality x timepoint for crisp tp badge) ----
    grp_3x2 = []
    static_tiles = [
        ("Prev_Lbl_Merge", "Merge", "#28FF58", "#F8FAFC", -3.13, +1.73),
        ("Prev_Lbl_TssB", "TssB", "#28FF58", "#4ADE80", -1.00, +1.73),
        ("Prev_Lbl_ClpV", "ClpV", "#FF5468", "#FF6B7B", +1.14, +1.73),
        ("Prev_Lbl_TssG", "TssG", "#FBBF24", "#FDE68A", -3.13, -0.07),
        ("Prev_Lbl_TssM", "TssM", "#E040FB", "#F064FF", -1.00, -0.07),
        ("Prev_Lbl_TssA", "TssA", "#00E5FF", "#67E8F9", +1.14, -0.07),
    ]
    for cid, tit, acc, thx, x0, y1 in static_tiles:
        grp_3x2.extend(_make_pill(cid, tit, "", acc, x0, y1, anchor_mode="TOP", t_sz=0.132, title_hex=thx))

    sb_len = (200.0 / FOV_X_NM) * (6.40 / 3.0)
    sb_x1 = 3.06
    sb_x0 = sb_x1 - sb_len
    sb_col = hud_builders._hex_lin_rgba("#F8FAFC", 1.0)
    me_sb = hud_builders._make_rounded_rect_mesh("Prev_ScaleBar", sb_x0, sb_x1, -1.67, -1.628, radius=0.012, segs=4)
    o_sb = bpy.data.objects.new("Prev_ScaleBar", me_sb)
    col_fhud.objects.link(o_sb)
    o_sb.parent = cam_narrative
    o_sb.location = (0, 0, -8.00)
    o_sb.color = sb_col
    o_sb.data.materials.append(mat_text)
    hud_builders._configure_hud_flags(o_sb)
    sb_lbl, _, _, _, _ = hud_builders._make_text_obj(
        "Prev_ScaleBar_Txt", "200 nm", font_bold, 0.106, 0.0, sb_col, mat_text, col_fhud, cam_narrative,
        0.5 * (sb_x0 + sb_x1), -1.595, z=-8.00, space_line=1.10, align_x="CENTER", align_y="BOTTOM"
    )
    grp_3x2.extend([o_sb, sb_lbl])

    huds_3x2 = {}
    for bs in banner_specs:
        obs_b = _make_pill(
            f"Prev_Card_{bs['key']}", bs["title"], bs["subtitle"], bs["accent"],
            -3.13, -1.73, anchor_mode="BOTTOM", t_sz=0.088, s_sz=0.070, title_hex="#F8FAFC",
        )
        for tp in TIMEPOINTS:
            tlab, tdesc = TP_LABELS[tp]
            obs_tp = _make_pill(
                f"Prev_TP_{bs['key']}_{tp}", f"{tlab} · {tdesc}", "", bs["accent"],
                -1.76, +1.73, anchor_mode="TOP", t_sz=0.092, title_hex="#F8FAFC",
            )
            p_out = os.path.join(tmp, f"hud_{bs['key']}_{tp}.png")
            scene.render.filepath = p_out
            bpy.ops.render.render(write_still=True)
            load_into_buffer(p_out, buf_h, RES_W, RES_H)
            huds_3x2[f"{bs['key']}_{tp}"] = buf_h.reshape(RES_H, RES_W, 4)[::-1].copy()
            for o in set(obs_tp):
                bpy.data.objects.remove(o, do_unlink=True)
        for o in set(obs_b):
            bpy.data.objects.remove(o, do_unlink=True)

    for o in set(grp_3x2):
        bpy.data.objects.remove(o, do_unlink=True)

    # ---- PART B: 3-Timepoint Comparison Sheet HUDs (sheet_01..08) ----
    # Map pixel x in [0..1920] -> (-3.2..+3.2), y in [0..1080] -> (+1.8..-1.8)
    def px_to_x(px):
        return -3.20 + (float(px) / float(RES_W)) * 6.40

    def px_to_y(py):
        return +1.80 - (float(py) / float(RES_H)) * 3.60

    sh_static = []
    cols_spec = [
        ("Merge", "#F8FAFC"),
        ("TssB", "#4ADE80"),
        ("ClpV", "#FF6B7B"),
        ("TssG", "#FDE68A"),
        ("TssM", "#F064FF"),
        ("TssA", "#67E8F9"),
    ]
    for ci, (cname, chex) in enumerate(cols_spec):
        cx = px_to_x(60 + (ci + 0.5) * 310)
        to_c, _, _, _, _ = hud_builders._make_text_obj(
            f"Sh_Col_{cname}", cname, font_bold, 0.088, 0.0,
            hud_builders._hex_lin_rgba(chex, 1.0), mat_text, col_fhud, cam_narrative,
            cx, px_to_y(63), z=-8.00, space_line=1.0, align_x="CENTER", align_y="CENTER",
        )
        sh_static.append(to_c)

    for ri, tp in enumerate(TIMEPOINTS):
        tlab, tdesc = TP_LABELS[tp]
        ymid = px_to_y(84 + (ri + 0.5) * 332)
        to_r, _, _, _, _ = hud_builders._make_text_obj(
            f"Sh_Row_{tp}", f"{tlab}\n{tdesc}", font_bold, 0.072, 0.0,
            hud_builders._hex_lin_rgba("#E2E8F0", 1.0), mat_text, col_fhud, cam_narrative,
            px_to_x(30), ymid, z=-8.00, space_line=1.15, align_x="CENTER", align_y="CENTER",
        )
        sh_static.append(to_r)

    # 200 nm scale bar inside top-right header (200 / 2620 * 310 px = 23.7 px wide)
    sb_px_w = (200.0 / 2620.0) * 310.0 * (6.40 / float(RES_W))
    s_x1 = px_to_x(1896)
    s_x0 = s_x1 - sb_px_w
    me_sb2 = hud_builders._make_rounded_rect_mesh("Sh_ScaleBar", s_x0, s_x1, px_to_y(30), px_to_y(20), radius=0.008, segs=4)
    o_sb2 = bpy.data.objects.new("Sh_ScaleBar", me_sb2)
    col_fhud.objects.link(o_sb2)
    o_sb2.parent = cam_narrative
    o_sb2.location = (0, 0, -8.00)
    o_sb2.color = sb_col
    o_sb2.data.materials.append(mat_text)
    hud_builders._configure_hud_flags(o_sb2)
    sh_static.append(o_sb2)
    sb2_lbl, _, _, _, _ = hud_builders._make_text_obj(
        "Sh_ScaleBar_Txt", "200 nm", font_bold, 0.070, 0.0, sb_col, mat_text, col_fhud, cam_narrative,
        s_x0 - 0.04, px_to_y(25), z=-8.00, space_line=1.0, align_x="RIGHT", align_y="CENTER",
    )
    sh_static.append(sb2_lbl)

    huds_sheet = {}
    for bs in banner_specs:
        ar = hud_builders._hex_lin_rgba(bs["accent"], 1.0)
        to_h1, _, _, _, _ = hud_builders._make_text_obj(
            f"Sh_T_{bs['key']}", bs["title"], font_bold, 0.095, 0.0,
            hud_builders._hex_lin_rgba("#F8FAFC", 1.0), mat_text, col_fhud, cam_narrative,
            px_to_x(72), px_to_y(24), z=-8.00, space_line=1.0, align_x="LEFT", align_y="CENTER",
        )
        to_h2, _, _, _, _ = hud_builders._make_text_obj(
            f"Sh_S_{bs['key']}", bs["subtitle"], font_reg, 0.068, 0.0,
            hud_builders._hex_lin_rgba("#94A3B8", 1.0), mat_text, col_fhud, cam_narrative,
            px_to_x(1060), px_to_y(24), z=-8.00, space_line=1.0, align_x="LEFT", align_y="CENTER",
        )
        me_bar = hud_builders._make_rounded_rect_mesh(f"Sh_Bar_{bs['key']}", px_to_x(58), px_to_x(65), px_to_y(40), px_to_y(8), radius=0.006, segs=4)
        ob_bar = bpy.data.objects.new(f"Sh_Bar_{bs['key']}", me_bar)
        col_fhud.objects.link(ob_bar)
        ob_bar.parent = cam_narrative
        ob_bar.location = (0, 0, -8.00)
        ob_bar.color = ar
        ob_bar.data.materials.append(mat_text)
        hud_builders._configure_hud_flags(ob_bar)

        p_out = os.path.join(tmp, f"sheet_hud_{bs['key']}.png")
        scene.render.filepath = p_out
        bpy.ops.render.render(write_still=True)
        load_into_buffer(p_out, buf_h, RES_W, RES_H)
        huds_sheet[bs["key"]] = buf_h.reshape(RES_H, RES_W, 4)[::-1].copy()
        for o in (to_h1, to_h2, ob_bar):
            bpy.data.objects.remove(o, do_unlink=True)

    shutil.rmtree(tmp, ignore_errors=True)
    return huds_3x2, huds_sheet


def overlay_hud(rgb_u8: np.ndarray, hud_srgb: np.ndarray) -> np.ndarray:
    a = hud_srgb[..., 3:4]
    fg = hud_srgb[..., :3]
    bg = rgb_u8.astype(np.float32) / 255.0
    comp = fg * a + bg * (1.0 - a)
    return np.clip(np.rint(np.clip(comp, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)


def _measure_tssm_focus_contrast(
    ch_map: dict[str, np.ndarray], grid_dx_nm: float, tp: str, seed_base: int, sim_fn
) -> tuple[float, float, float]:
    """Compare peak TssM focus vs pool-only membrane rim baseline in focus."""
    ny_g, nx_g = ch_map.shape
    cx, cy = nx_g // 2, ny_g // 2
    # Approximate image coordinates of mid-plane sites in pixels
    # Site_A: s=-520, psi=90 -> x ~ -20 + (-500)/dx; z ~ 20 + 392 -> y_row ~ center - 392/dx
    rim_vals = []
    # Measure rim profile away from sites around mid-cell bottom/top walls
    ys_mid = int(round(cy - 372.0 / grid_dx_nm))
    ys_bot = int(round(cy + 372.0 / grid_dx_nm))
    bg_band = np.concatenate([
        ch_map[max(ys_mid - 1, 0) : ys_mid + 2, cx - int(180 / grid_dx_nm) : cx - int(40 / grid_dx_nm)].ravel(),
        ch_map[max(ys_bot - 1, 0) : ys_bot + 2, cx - int(320 / grid_dx_nm) : cx - int(120 / grid_dx_nm)].ravel(),
    ])
    rim_med = float(np.percentile(bg_band, 85)) if len(bg_band) else float(ch_map.max()) * 0.5
    pk_a = float(ch_map[max(ys_mid - 2, 0) : ys_mid + 3, max(0, cx + int((-520 + 20 - 120) / grid_dx_nm)) : cx + int((-520 + 20 + 120) / grid_dx_nm)].max())
    pk_b = float(ch_map[max(ys_bot - 2, 0) : ys_bot + 3, max(0, cx + int((180 + 20 - 120) / grid_dx_nm)) : cx + int((180 + 20 + 120) / grid_dx_nm)].max())
    return max(pk_a, pk_b), rim_med, max(pk_a, pk_b) / max(rim_med, 1e-6)


def main() -> int:
    t0 = time.perf_counter()
    _ensure_dir(OUT_DIR)

    # First verify Confocal & OMX engines initialized cleanly
    conf_eng = sconf.ConfocalSimulatorEngine(channels=CHANNELS)
    omx_eng = OMXPreviewEngine()

    # Check 9-slice 3D-SIM synthetic hollow cylinder double-ring before computing timepoints
    y_g = (np.arange(NY_OMX20) - NY_OMX20 / 2) * 20.0
    x_g = (np.arange(NX_OMX20) - NX_OMX20 / 2) * 20.0
    z_g = (np.arange(NZ_OMX) - NZ_OMX // 2) * rsim.DZ_SIM
    Zg, Yg, Xg = np.meshgrid(z_g, y_g, x_g, indexing="ij")
    rg = np.sqrt(Zg ** 2 + Yg ** 2)
    synth_cyl = ((np.abs(rg - 392.5) < 12.0) & (np.abs(Xg) < 700.0)).astype(np.float32) * 20.0
    synth_d = {ch: synth_cyl for ch in CHANNELS}
    r_synth = omx_eng.run_all_modalities(synth_d, synth_d, synth_d, sfp.EXP_MULT_OMX, seed=77)
    mid_prof = r_synth["3D_Mid"]["TssM"][:, NX_OMX40 // 2]
    interior_ratio = float(mid_prof[24:36].max() / max(mid_prof.max(), 1e-6))
    print(f"9-slice sfGFP 3D-SIM hollow-cylinder interior/rim check: {interior_ratio:.3f} (0.0 = zero double ring)")
    assert interior_ratio < 0.12, f"Unexpected interior ring ratio in 9-slice 3D-SIM: {interior_ratio:.3f}"

    results = {tp: {} for tp in TIMEPOINTS}
    for tp in TIMEPOINTS:
        tp_seed = 20261121 + {"t1": 11, "t2": 22, "t3": 33}[tp]
        # 1. Widefield 20 ms & 100 ms
        v_wf20, bnd = sfp.generate_5ch_volumes(
            tp, nz=sconf.NZ_OBJ_FINE, ny=sconf.NY_FINE, nx=sconf.NX_FINE,
            dx_nm=sconf.DX_FINE, dz_nm=sconf.DZ_FINE, z0_nm=-500.0,
            t_frame_base_s=0.020, n_diff_frames=1, exp_mult_map=sfp.EXP_MULT_WF_CONF, illum_mult=1.0, seed=tp_seed,
        )
        v_wf100, _ = sfp.generate_5ch_volumes(
            tp, nz=sconf.NZ_OBJ_FINE, ny=sconf.NY_FINE, nx=sconf.NX_FINE,
            dx_nm=sconf.DX_FINE, dz_nm=sconf.DZ_FINE, z0_nm=-500.0,
            t_frame_base_s=0.100, n_diff_frames=1, exp_mult_map=sfp.EXP_MULT_WF_CONF, illum_mult=1.0, seed=tp_seed + 100,
        )
        wf20 = simulate_widefield_5ch(v_wf20, 0.020, sfp.EXP_MULT_WF_CONF, seed=tp_seed + 1)
        wf100 = simulate_widefield_5ch(v_wf100, 0.100, sfp.EXP_MULT_WF_CONF, seed=tp_seed + 2)

        # 2. CrestOptics Spinning-Disk Confocal + 5-Slice 3D RL Deconvolution (100 ms, 5x illum)
        v_conf_e, _ = sfp.generate_5ch_volumes(
            tp, nz=sconf.NZ_OBJ_FINE, ny=sconf.NY_FINE, nx=sconf.NX_FINE,
            dx_nm=sconf.DX_FINE, dz_nm=sconf.DZ_FINE, z0_nm=-500.0,
            t_frame_base_s=0.100, n_diff_frames=1, exp_mult_map=sfp.EXP_MULT_WF_CONF, illum_mult=5.0, seed=tp_seed + 200,
        )
        # Call acquire_stack_and_deconv per channel with photon_mult=1.0 (volumes already carry exact expected photoelectrons!)
        # Wait: pass individual per-channel exposure_s so 16-bit dark noise matches 100/200/500 ms cleanly!
        conf_raw, conf_dec, conf_stats = {}, {}, {}
        for ch_i, ch in enumerate(CHANNELS):
            one = sconf.ConfocalSimulatorEngine(channels=(ch,)) if False else conf_eng
            res_ch = conf_eng.acquire_stack_and_deconv(
                {ch: v_conf_e[ch]} if len(conf_eng.channels) == 1 else {k: v_conf_e[k] for k in CHANNELS},
                photon_mult=1.0,
                exposure_s=0.100 * float(sfp.EXP_MULT_WF_CONF[ch]),
                seed=tp_seed + 30 + ch_i,
            )[ch]
            conf_raw[ch] = res_ch["mid_raw_e"]
            conf_dec[ch] = res_ch["mid_deconv_e"]
            conf_stats[ch] = res_ch

        # 3. OMX Flex (10 ms base; TssM 5x, TssG 5x, TssA 2x) with physical multi-frame Brownian walks
        v_omx_raw, _ = sfp.generate_5ch_volumes(
            tp, nz=NZ_OMX, ny=NY_OMX20, nx=NX_OMX20, dx_nm=20.0, dz_nm=rsim.DZ_SIM, z0_nm=Z0_OMX_NM,
            t_frame_base_s=0.010, n_diff_frames=1, exp_mult_map=sfp.EXP_MULT_OMX, illum_mult=1.0, seed=tp_seed + 400,
        )
        v_omx_2d, _ = sfp.generate_5ch_volumes(
            tp, nz=NZ_OMX, ny=NY_OMX20, nx=NX_OMX20, dx_nm=20.0, dz_nm=rsim.DZ_SIM, z0_nm=Z0_OMX_NM,
            t_frame_base_s=0.010, n_diff_frames=9, exp_mult_map=sfp.EXP_MULT_OMX, illum_mult=1.0, seed=tp_seed + 500,
        )
        v_omx_3d, _ = sfp.generate_5ch_volumes(
            tp, nz=NZ_OMX, ny=NY_OMX20, nx=NX_OMX20, dx_nm=20.0, dz_nm=rsim.DZ_SIM, z0_nm=Z0_OMX_NM,
            t_frame_base_s=0.010, n_diff_frames=135, exp_mult_map=sfp.EXP_MULT_OMX, illum_mult=1.0, seed=tp_seed + 600,
        )
        omx_res = omx_eng.run_all_modalities(v_omx_raw, v_omx_2d, v_omx_3d, sfp.EXP_MULT_OMX, seed=tp_seed + 4)

        results[tp] = {
            "01_wf_20ms": wf20,
            "02_wf_100ms": wf100,
            "03_confocal_raw": conf_raw,
            "04_confocal_deconv": conf_dec,
            "05_omx_raw": omx_res["Raw"],
            "06_omx_2dsim": omx_res["2D_SIM"],
            "07_omx_3dsim_mid": omx_res["3D_Mid"],
            "08_omx_3dsim_mip": omx_res["3D_MIP"],
        }

        print(f"\n=== PHOTON & SNR DIAGNOSTICS ({tp}, bound={bnd}) ===")
        for ch in CHANNELS:
            cs = conf_stats[ch]
            print(
                f"  {ch:4s}: WF20_pk={wf20[ch].max():6.1f}e- | WF100_pk={wf100[ch].max():6.1f}e- | "
                f"ConfRaw_pk={cs['peak_mu_e']:7.1f}e- (SNR={cs['peak_snr_raw']:5.1f}, sat={cs['saturated_px']}) | "
                f"Deconv_pk={cs['peak_deconv_e']:7.1f}e- | "
                f"OMX_Raw={omx_res['Raw'][ch].max():6.1f} | 2DSIM={omx_res['2D_SIM'][ch].max():6.1f} | "
                f"3DMid={omx_res['3D_Mid'][ch].max():6.1f} | 3DMIP={omx_res['3D_MIP'][ch].max():6.1f}"
            )
        # Measure mid-plane TssM complex peak vs diffusing rim background
        for mkey, dxn in (("02_wf_100ms", 65.0), ("03_confocal_raw", 65.0), ("04_confocal_deconv", 65.0), ("06_omx_2dsim", 40.0), ("07_omx_3dsim_mid", 40.0)):
            fpk, rim_b, rat = _measure_tssm_focus_contrast(results[tp][mkey]["TssM"], dxn, tp, tp_seed, None)
            print(f"  [TssM mid-plane focus @ {tp} {mkey:18s}]: site_pk={fpk:7.1f}, rim_p85={rim_b:7.1f}, ratio={rat:.2f}x")

    # Compute fixed pooled LUT scaling per modality across t1..t3 (linear LUT, TssM 0.5x disp applied uniformly across ALL 8)
    mod_meta = [
        ("01_wf_20ms", "preview_01_wf_20ms", "sheet_01_wf_20ms.png", 65.0, "Wide-field - Kinetix sCMOS - 20ms", "65nm px, 12bit, ~13% well | TssG 5x, TssA 2x", "#F59E0B"),
        ("02_wf_100ms", "preview_02_wf_100ms", "sheet_02_wf_100ms.png", 65.0, "Wide-field - Kinetix sCMOS - 100ms", "65nm px, 12bit, ~68% well | TssG 5x, TssA 2x", "#34D399"),
        ("03_confocal_raw", "preview_03_confocal_raw", "sheet_03_confocal_raw.png", 65.0, "Spinning-disk confocal - CrestOptics - 100ms", "65nm px, 16bit, 5x illum | TssG 5x, TssA 2x", "#38BDF8"),
        ("04_confocal_deconv", "preview_04_confocal_deconv", "sheet_04_confocal_deconv.png", 65.0, "Confocal + 3D deconvolution - 5 Z-stacks", "65nm px, 16bit, 100ms | TssG 5x, TssA 2x", "#A78BFA"),
        ("05_omx_raw", "preview_05_omx_raw", "sheet_05_omx_raw.png", 80.0, "OMX Flex - Raw 3D-SIM", "80nm px, 10ms | TssG/M 5x exp, TssA 2x exp", "#F59E0B"),
        ("06_omx_2dsim", "preview_06_omx_2dsim", "sheet_06_omx_2dsim.png", 40.0, "OMX Flex - 2D-SIM", "40nm px, ~100nm XY | TssG/M 5x, TssA 2x", "#38BDF8"),
        ("07_omx_3dsim_mid", "preview_07_omx_3dsim_mid", "sheet_07_omx_3dsim_mid.png", 40.0, "OMX Flex - 3D-SIM (Mid Slice)", "40nm px, ~355nm Z section | TssM 0.5x disp", "#4ADE80"),
        ("08_omx_3dsim_mip", "preview_08_omx_3dsim_mip", "sheet_08_omx_3dsim_mip.png", 40.0, "OMX Flex - 3D-SIM (Z-MIP)", "40nm px, 9x125nm Z-stack MIP | TssM 0.5x disp", "#E040FB"),
    ]

    scales_by_mod = {}
    for mkey, _, _, _, _, _, _ in mod_meta:
        sc = {}
        for ch in CHANNELS:
            arrs = np.concatenate([results[tp][mkey][ch].ravel() for tp in TIMEPOINTS])
            p999 = float(np.percentile(arrs, 99.90))
            pmax = float(arrs.max())
            # Pure linear LUT ceiling matching real peak/99.9 percentile; WF20 stays 1:5 coupled to WF100!
            sc[ch] = max(0.88 * pmax, p999, 1e-3)
        scales_by_mod[mkey] = sc
    # Couple WF 20ms LUT strictly to 1/5th of WF 100ms LUT so relative exposure & shot noise stay apples-to-apples
    scales_by_mod["01_wf_20ms"] = {ch: v / 5.0 for ch, v in scales_by_mod["02_wf_100ms"].items()}

    bpy.ops.wm.open_mainfile(filepath=BLEND_PATH)
    scene = bpy.context.scene
    banner_specs = [{"key": k, "title": tit, "subtitle": sub, "accent": acc} for k, _, _, _, tit, sub, acc in mod_meta]
    huds_3x2, huds_sheet = render_hud_overlays(scene, banner_specs)

    raw_png = np.zeros((RES_H, 1 + RES_W * 3), dtype=np.uint8)
    for mkey, prev_pfx, sh_name, dx_nm, _, _, _ in mod_meta:
        sc = scales_by_mod[mkey]
        tp_maps = {tp: results[tp][mkey] for tp in TIMEPOINTS}
        # Save 8 comparison sheets
        sh_u8 = overlay_hud(compose_sheet_3tp(tp_maps, sc, dx_nm, tssm_disp_mult=0.5), huds_sheet[mkey])
        sh_p = os.path.join(OUT_DIR, sh_name)
        save_png_u8(sh_u8, sh_p, raw_buf=raw_png)

        # Save all 24 full-res 3x2 frames (+ canonical t2 overwrite)
        for tp in TIMEPOINTS:
            img_u8 = overlay_hud(compose_3x2_image(tp_maps[tp], sc, dx_nm, tssm_disp_mult=0.5), huds_3x2[f"{mkey}_{tp}"])
            out_tp = os.path.join(OUT_DIR, f"{prev_pfx}_{tp}.png")
            save_png_u8(img_u8, out_tp, raw_buf=raw_png)
            if tp == "t2":
                save_png_u8(img_u8, os.path.join(OUT_DIR, f"{prev_pfx}.png"), raw_buf=raw_png)
        print(f"SAVED {sh_name} + {prev_pfx}_t1..t3 | scales={ {k: round(v,1) for k, v in sc.items()} }")

    print(f"PREVIEW_V4_MICROSCOPY_DONE in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
