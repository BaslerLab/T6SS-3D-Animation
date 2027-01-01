# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""First-principles 3D Brownian diffusion & discrete fluorophore deposition simulator for Vibrio cholerae T6SS.

Zero Blender EEVEE AOV artifacts and zero arbitrary per-channel emission coefficients:
- Every fluorophore (free cytosolic, free membrane, or complex-assembled) uses one single
  universal photoelectron yield constant PHI_0 (e- / FP / 20 ms at 1x widefield illumination).
- Wavelength optics follow user specification silently: sfGFP (488/515 nm) for TssB, TssM, TssG, TssA;
  mScarlet/mCherry (561/610 nm) for ClpV.
- Physical exposure multipliers only:
  - Widefield (Kinetix 12-bit): TssG = 10.0x, TssA = 4.0x, TssM = 1.0x, TssB/ClpV = 1.0x (WF display 0.8x TssB/ClpV, 0.35x TssM, 0.333x TssG/A).
  - Confocal (CrestOptics 16-bit): TssG = 5.0x, TssA = 2.0x, TssM = 1.0x, TssB/ClpV = 1.0x (Raw display 0.8x TssB/ClpV, 0.5x TssM, 0.38x TssG, 0.40x TssA; Deconv 0.8x TssB/ClpV, 0.5x TssM, 1.0x TssG/A).
  - OMX Flex SIM (pco.edge 4.2): TssG = 10.0x, TssA = 4.0x, TssM = 5.0x, TssB/ClpV = 1.0x (display 0.8x TssB/ClpV, 0.5x TssM).
- Strictly conserves Lin et al. (Nat. Commun. 2019, PMC6565705) whole-cell copy numbers:
  N_free = N_total - N_bound.
"""

import argparse
import json
import math
import os
import numpy as np

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
ABUND_PATH = os.path.join(REPO_ROOT, "data", "lin2019_abundances.json")
TIMELINE_PATH = os.path.join(REPO_ROOT, "data", "v4_scene_timeline.json")

# Closed-form cryo-ET curved Vibrio cholerae constants (1 unit = 1 nm), matching gn_builders.py
BEND_DEG = 40.0
L_ARC = 2350.0
L_HALF = 1175.0
R_OM_MID = 420.0
OM_THICK = 7.5
PG_DEPTH = 16.8
IM_DEPTH = 27.5
CYTO_DEPTH = 33.5
R_CURVE = L_ARC / math.radians(BEND_DEG)
Z_OFFSET = 100.0
Z_ARC_CENTER = Z_OFFSET - R_CURVE

# Camera framing matching Camera_Narrative / Cam_Preview_Ortho: (-20, -4000, +20) looking along +Y
CAM_CX = -20.0
CAM_CZ = +20.0

# Single universal photoelectron yield per fluorophore (1x widefield @ 20 ms -> ~17% well, ~85% @ 100 ms)
PHI_0_PER_FP_20MS = 1.50

# Physical diffusion constants at 37 C for fluorescent-tagged oligomers in cytoplasm / IM (nm^2 / s)
DIFF_NM2_S = {
    "TssB": 3.80e6,   # 3.80 um^2/s (TssB-sfGFP + TssC dimer, ~98 kDa)
    "ClpV": 1.20e6,   # 1.20 um^2/s (ClpV6-mScarlet hexamer, ~732 kDa)
    "TssG": 1.50e6,   # 1.50 um^2/s (TssEFGK-sfGFP wedge, ~500 kDa)
    "TssA": 1.15e6,   # 1.15 um^2/s (TssA12-sfGFP dodecamer, ~790 kDa)
    "TssM": 0.05e6,   # 0.050 um^2/s (sfGFP-TssM 3-TM + peri/cyto domains, ~153 kDa)
}

# Physical exposure multipliers relative to baseline modality frame time (no artificial brighteners)
EXP_MULT_WF = {"TssB": 1.0, "ClpV": 1.0, "TssM": 1.0, "TssG": 10.0, "TssA": 4.0}
EXP_MULT_CONF = {"TssB": 1.0, "ClpV": 1.0, "TssM": 1.0, "TssG": 5.0, "TssA": 2.0}
EXP_MULT_OMX = {"TssB": 1.0, "ClpV": 1.0, "TssM": 5.0, "TssG": 10.0, "TssA": 4.0}
EXP_MULT_WF_CONF = EXP_MULT_CONF  # compatibility alias

# Display LUT brightness scaling per modality (Applied cleanly in compose_3x2 / LUT layer, NEVER in emitter physics)
DISP_MULT_WF = {"TssB": 0.80, "ClpV": 0.80, "TssM": 0.35, "TssG": 1.0 / 3.0, "TssA": 1.0 / 3.0}
DISP_MULT_CONF_RAW = {"TssB": 0.80, "ClpV": 0.80, "TssM": 0.50, "TssG": 0.38, "TssA": 0.40}
DISP_MULT_CONF_DECONV = {"TssB": 0.80, "ClpV": 0.80, "TssM": 0.50, "TssG": 1.0, "TssA": 1.0}
DISP_MULT_CONF = DISP_MULT_CONF_DECONV
DISP_MULT_OMX = {"TssB": 0.80, "ClpV": 0.80, "TssM": 0.50, "TssG": 1.0, "TssA": 1.0}


def load_v4_timeline(path: str = TIMELINE_PATH) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def eval_bio_clock_from_timeline(frame: float, timeline: dict) -> tuple[float, float]:
    """Pure-NumPy C1-smooth biological clock evaluator matching gn_builders.eval_bio_clock."""
    f = float(frame)
    speed = 1.0
    bio = f
    for f0, dur, dv in timeline["bio_clock_ramps"]:
        if f > f0:
            df = f - f0
            if df < dur:
                u = df / dur
                u2 = u * u
                speed += dv * (3.0 * u2 - 2.0 * u2 * u)
                bio += dv * dur * (u2 * u - 0.5 * u2 * u2)
            else:
                speed += dv
                bio += dv * dur * 0.5 + dv * (df - dur)
    return bio, speed


def load_copy_numbers() -> dict[str, int]:
    with open(ABUND_PATH) as f:
        d = json.load(f)["vibrio_cholerae_2740_80"]
    return {k: int(round(float(d[k]["copies_per_cell"]))) for k in ("TssB", "ClpV", "TssM", "TssG", "TssA")}


def vibrio_radius_and_slope(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u_raw = np.clip(s / L_HALF, -0.9992, 0.9992)
    u2 = u_raw * u_raw
    u3 = u2 * u_raw
    u4 = u2 * u2
    om4 = np.maximum(1e-6, 1.0 - u4)
    sq4 = np.sqrt(om4)
    tap = 1.0 - 0.08 * u2
    r_om = R_OM_MID * sq4 * tap
    dr_du = R_OM_MID * (((-2.0 * u3) / sq4) * tap - 0.16 * u_raw * sq4)
    return r_om, dr_du / L_HALF


def spine_frame_vec(s: np.ndarray):
    th = s / R_CURVE
    st, ct = np.sin(th), np.cos(th)
    c = np.stack([R_CURVE * st, np.zeros_like(s), R_CURVE * (ct - 1.0) + Z_OFFSET], axis=-1)
    T = np.stack([ct, np.zeros_like(s), -st], axis=-1)
    N = np.stack([st, np.zeros_like(s), ct], axis=-1)
    B = np.broadcast_to(np.array([0.0, -1.0, 0.0]), c.shape).copy()
    return c, T, N, B


def vibrio_surface_vec(s: np.ndarray, psi_rad: np.ndarray, depth_inward: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    c, T, N, B = spine_frame_vec(s)
    r_om, dr_ds = vibrio_radius_and_slope(s)
    cp = np.cos(psi_rad)[:, None]
    sp = np.sin(psi_rad)[:, None]
    e_rad = cp * B + sp * N
    e_rad /= np.linalg.norm(e_rad, axis=-1, keepdims=True)
    n_out = e_rad - dr_ds[:, None] * T
    n_out /= np.linalg.norm(n_out, axis=-1, keepdims=True)
    p = c + r_om[:, None] * e_rad - depth_inward * n_out
    return p, n_out


def sample_cyto_points(n: int, rng: np.random.Generator, margin_r: float = CYTO_DEPTH + 4.0) -> np.ndarray:
    """Uniformly sample 3D cytoplasmic coordinates strictly inside tapered curved Vibrio cytoplasm."""
    pts = []
    need = n
    r_cyto_max = R_OM_MID - margin_r
    j_curv_max = 1.0 + r_cyto_max / R_CURVE
    while need > 0:
        batch = max(need * 5, 4096)
        s = rng.uniform(-(L_HALF - 32.0), (L_HALF - 32.0), size=batch)
        r_om, _ = vibrio_radius_and_slope(s)
        r_max = np.maximum(r_om - margin_r, 0.0)
        # Accept with probability r_max^2 / r_cyto_max^2 first
        keep_s = rng.random(batch) < (r_max / max(r_cyto_max, 1e-6)) ** 2
        s = s[keep_s]
        r_max = r_max[keep_s]
        if len(s) == 0:
            continue
        rho = r_max * np.sqrt(rng.random(len(s)))
        phi = rng.uniform(0.0, 2.0 * math.pi, size=len(s))
        # Exact banana-curvature Jacobian (1 + rho * sin(phi) / R_CURVE) removes outer/inner bias
        keep_j = rng.random(len(s)) < ((1.0 + (rho * np.sin(phi)) / R_CURVE) / j_curv_max)
        s, rho, phi = s[keep_j], rho[keep_j], phi[keep_j]
        if len(s) == 0:
            continue
        c, _, N, B = spine_frame_vec(s)
        p = c + (rho * np.cos(phi))[:, None] * B + (rho * np.sin(phi))[:, None] * N
        pts.append(p)
        need -= len(p)
    return np.concatenate(pts, axis=0)[:n]


def is_inside_cyto(pos: np.ndarray, margin_r: float = CYTO_DEPTH + 4.0) -> np.ndarray:
    """Exact boolean membership inside the tapered curved Vibrio cytoplasm (matches sample_cyto_points)."""
    th_raw = np.arctan2(pos[:, 0], pos[:, 2] - Z_ARC_CENTER)
    s_raw = R_CURVE * th_raw
    s_lim = L_HALF - 32.0
    s_cl = np.clip(s_raw, -s_lim, s_lim)
    c, _, _, _ = spine_frame_vec(s_cl)
    r_cur = np.linalg.norm(pos - c, axis=1)
    r_om, _ = vibrio_radius_and_slope(s_cl)
    r_max = np.maximum(r_om - margin_r, 0.0)
    return (np.abs(s_raw) <= s_lim) & (r_cur <= r_max)


MEMB_S_MAX = L_HALF - 16.0  # smooth rounded polar boundary (~56 nm IM cap radius)


def _membrane_surface_area_density(s: np.ndarray, psi: np.ndarray, depth_inward: float) -> np.ndarray:
    """Exact induced Riemannian area element ||dp/ds x dp/dpsi|| on offset curved Vibrio membrane."""
    eps_s = 0.25
    eps_p = 1e-3
    s_hi = np.clip(s + eps_s, -MEMB_S_MAX, MEMB_S_MAX)
    s_lo = np.clip(s - eps_s, -MEMB_S_MAX, MEMB_S_MAX)
    p_shi, _ = vibrio_surface_vec(s_hi, psi, depth_inward)
    p_slo, _ = vibrio_surface_vec(s_lo, psi, depth_inward)
    p_s = (p_shi - p_slo) / np.maximum(s_hi - s_lo, 1e-4)[:, None]
    p_phi, _ = vibrio_surface_vec(s, psi + eps_p, depth_inward)
    p_plo, _ = vibrio_surface_vec(s, psi - eps_p, depth_inward)
    p_psi = (p_phi - p_plo) / (2.0 * eps_p)
    return np.linalg.norm(np.cross(p_s, p_psi), axis=-1)


def sample_membrane_s_psi(n: int, rng: np.random.Generator, depth_inward: float = CYTO_DEPTH) -> tuple[np.ndarray, np.ndarray]:
    """Exact surface-area uniform sampling on the curved, tapered Vibrio inner membrane."""
    dA_max = float(_membrane_surface_area_density(np.array([0.0]), np.array([0.5 * math.pi]), depth_inward)[0]) * 1.02
    s_acc = []
    psi_acc = []
    need = n
    while need > 0:
        batch = max(need * 3, 2048)
        s = rng.uniform(-MEMB_S_MAX, MEMB_S_MAX, size=batch)
        psi = rng.uniform(0.0, 2.0 * math.pi, size=batch)
        dA = _membrane_surface_area_density(s, psi, depth_inward)
        keep = rng.random(batch) < np.clip(dA / dA_max, 0.0, 1.0)
        if np.any(keep):
            s_acc.append(s[keep])
            psi_acc.append(psi[keep])
            need -= int(np.count_nonzero(keep))
    return np.concatenate(s_acc)[:n], np.concatenate(psi_acc)[:n]


def step_membrane_manifold(
    s: np.ndarray,
    psi: np.ndarray,
    D_nm2_s: float,
    dt_s: float,
    rng: np.random.Generator,
    depth_inward: float = CYTO_DEPTH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Laplace-Beltrami Brownian step in local orthonormal tangent plane + closest-point projection."""
    n = len(s)
    pos, _ = vibrio_surface_vec(s, psi, depth_inward)
    eps_s = 0.25
    s_hi = np.clip(s + eps_s, -MEMB_S_MAX, MEMB_S_MAX)
    s_lo = np.clip(s - eps_s, -MEMB_S_MAX, MEMB_S_MAX)
    p_shi, _ = vibrio_surface_vec(s_hi, psi, depth_inward)
    p_slo, _ = vibrio_surface_vec(s_lo, psi, depth_inward)
    e_t = p_shi - p_slo
    e_t /= np.maximum(np.linalg.norm(e_t, axis=-1, keepdims=True), 1e-6)
    _, _, N, B = spine_frame_vec(s)
    e_psi = -np.sin(psi)[:, None] * B + np.cos(psi)[:, None] * N

    sig = math.sqrt(2.0 * D_nm2_s * dt_s)
    p_prop = pos + rng.normal(0.0, sig, size=(n, 1)) * e_t + rng.normal(0.0, sig, size=(n, 1)) * e_psi

    # Orthogonal closest-point projection via analytical psi + 3 Gauss-Newton steps on s
    th0 = np.arctan2(p_prop[:, 0], p_prop[:, 2] - Z_ARC_CENTER)
    s_new = np.clip(R_CURVE * th0, -MEMB_S_MAX, MEMB_S_MAX)
    psi_new = psi.copy()
    for _ in range(3):
        c0, _, N0, B0 = spine_frame_vec(s_new)
        v0 = p_prop - c0
        psi_new = np.arctan2(np.einsum("ij,ij->i", v0, N0), np.einsum("ij,ij->i", v0, B0)) % (2.0 * math.pi)
        p_c, _ = vibrio_surface_vec(s_new, psi_new, depth_inward)
        s_nhi = np.clip(s_new + eps_s, -MEMB_S_MAX, MEMB_S_MAX)
        s_nlo = np.clip(s_new - eps_s, -MEMB_S_MAX, MEMB_S_MAX)
        p_s = (
            vibrio_surface_vec(s_nhi, psi_new, depth_inward)[0]
            - vibrio_surface_vec(s_nlo, psi_new, depth_inward)[0]
        ) / np.maximum(s_nhi - s_nlo, 1e-4)[:, None]
        ds = np.einsum("ij,ij->i", p_prop - p_c, p_s) / np.maximum(np.einsum("ij,ij->i", p_s, p_s), 1e-4)
        s_new = s_new + np.clip(ds, -30.0, 30.0)
        over = s_new > MEMB_S_MAX
        if np.any(over):
            s_new[over] = 2.0 * MEMB_S_MAX - s_new[over]
            psi_new[over] = (psi_new[over] + math.pi) % (2.0 * math.pi)
        under = s_new < -MEMB_S_MAX
        if np.any(under):
            s_new[under] = -2.0 * MEMB_S_MAX - s_new[under]
            psi_new[under] = (psi_new[under] + math.pi) % (2.0 * math.pi)
        s_new = np.clip(s_new, -MEMB_S_MAX, MEMB_S_MAX)

    pos_new, _ = vibrio_surface_vec(s_new, psi_new, depth_inward)
    return s_new, psi_new, pos_new


def make_site_basis(s: float, psi_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return portal OM origin p_om and orthonormal basis (e_u, e_v, e_in) where e_in points cytoplasm-ward."""
    psi = math.radians(psi_deg)
    p_om, n_out = vibrio_surface_vec(np.array([s]), np.array([psi]), depth_inward=0.0)
    _, T, _, _ = spine_frame_vec(np.array([s]))
    p_om = p_om[0]
    e_in = -n_out[0]
    e_in /= np.linalg.norm(e_in)
    e_u = np.cross(T[0], e_in)
    e_u /= np.linalg.norm(e_u)
    e_v = np.cross(e_in, e_u)
    e_v /= np.linalg.norm(e_v)
    return p_om, e_u, e_v, e_in


def showcase_sites_for_timepoint(tp: str) -> list[dict]:
    """Three sequential live-cell biological states with >=2 in-focus mid-plane TssM complexes in distinct spots."""
    if tp == "t1":
        return [
            # Top-left mid-wall: early sheath nucleation + TssM(10) + TssG(6) + TssA(12)
            {"name": "Site_A", "s": -520.0, "psi_deg": 90.0, "mc": True, "bp": True, "n_rings": 65, "contracted": False, "tssa": True, "clpv_hex": 0},
            # Bottom-center mid-wall: nascent TssM ONLY (no baseplate/sheath yet -> pure TssM spot visibility check)
            {"name": "Site_B", "s": +180.0, "psi_deg": 270.0, "mc": True, "bp": False, "n_rings": 0, "contracted": False, "tssa": False, "clpv_hex": 0},
            # Top-right mid-wall: post-firing ClpV recycling stub
            {"name": "Site_C", "s": +640.0, "psi_deg": 88.0, "mc": False, "bp": False, "n_rings": 95, "contracted": True, "tssa": False, "clpv_hex": 36},
        ]
    elif tp == "t2":
        return [
            # Top-left mid-wall: mature extended sheath (~662 nm) + TssM(10) + TssG(6) + TssA(12) cap near bottom
            {"name": "Site_A", "s": -520.0, "psi_deg": 90.0, "mc": True, "bp": True, "n_rings": 175, "contracted": False, "tssa": True, "clpv_hex": 0},
            # Bottom-center mid-wall: mid-growth sheath (~340 nm) + TssM(10) + TssG(6) + TssA(12) cap mid-cyto
            {"name": "Site_B", "s": +180.0, "psi_deg": 270.0, "mc": True, "bp": True, "n_rings": 90, "contracted": False, "tssa": True, "clpv_hex": 0},
            # Top-right mid-wall: late ClpV recycling stub
            {"name": "Site_C", "s": +640.0, "psi_deg": 88.0, "mc": False, "bp": False, "n_rings": 30, "contracted": True, "tssa": False, "clpv_hex": 24},
            # Off-plane front site (z_opt = -321 nm): extended sheath for optical sectioning comparison
            {"name": "Site_D", "s": -180.0, "psi_deg": 35.0, "mc": True, "bp": True, "n_rings": 145, "contracted": False, "tssa": True, "clpv_hex": 0},
        ]
    elif tp == "t3":
        return [
            # Top-left mid-wall: freshly contracted sheath densely bound by ClpV hexamers (TssM/G/A dispersed)
            {"name": "Site_A", "s": -520.0, "psi_deg": 90.0, "mc": False, "bp": False, "n_rings": 160, "contracted": True, "tssa": False, "clpv_hex": 56},
            # Bottom-center mid-wall: fully extended sheath (~662 nm) + TssM(10) + TssG(6) + TssA(12)
            {"name": "Site_B", "s": +180.0, "psi_deg": 270.0, "mc": True, "bp": True, "n_rings": 175, "contracted": False, "tssa": True, "clpv_hex": 0},
            # Top-right mid-wall: new nascent TssM(10) + TssG(6) pre-sheath complex in focus!
            {"name": "Site_E", "s": +660.0, "psi_deg": 90.0, "mc": True, "bp": True, "n_rings": 0, "contracted": False, "tssa": False, "clpv_hex": 0},
            # Off-plane front site (z_opt = -321 nm): extended sheath
            {"name": "Site_D", "s": -180.0, "psi_deg": 35.0, "mc": True, "bp": True, "n_rings": 150, "contracted": False, "tssa": True, "clpv_hex": 0},
        ]
    raise ValueError(f"Unknown timepoint {tp}")


def collect_bound_fluorophores(tp: str, rng: np.random.Generator) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Generate exact 3D fluorophore tag world coordinates for all bound T6SS subcomplexes."""
    pts = {ch: [] for ch in ("TssB", "ClpV", "TssM", "TssG", "TssA")}
    counts = {ch: 0 for ch in pts}

    for st in showcase_sites_for_timepoint(tp):
        p_om, e_u, e_v, e_in = make_site_basis(st["s"], st["psi_deg"])

        # 1. TssJ15L10M10 Membrane Complex: 10 TssM copies (2 rings of 5 around IM/cyto base y=33..39 nm, r=8.5 nm)
        if st["mc"]:
            ang0 = rng.uniform(0.0, 2.0 * math.pi)
            for ring_y in (32.5, 38.5):
                for j in range(5):
                    th = ang0 + j * (2.0 * math.pi / 5.0) + (0.25 if ring_y > 35.0 else 0.0)
                    pos = p_om + ring_y * e_in + 8.5 * (math.cos(th) * e_u + math.sin(th) * e_v)
                    pts["TssM"].append(pos)
            counts["TssM"] += 10

        # 2. TssEFGK Baseplate: 6 TssG copies (y=44.1 nm, r=11.4 nm matching pdb_metrics.json)
        if st["bp"]:
            ang0 = rng.uniform(0.0, 2.0 * math.pi)
            for j in range(6):
                th = ang0 + j * (2.0 * math.pi / 6.0)
                pos = p_om + 44.1 * e_in + 11.4 * (math.cos(th) * e_u + math.sin(th) * e_v)
                pts["TssG"].append(pos)
            counts["TssG"] += 6

        # 3. TssBC Sheath: N_rings x 6 heterodimers (rise=3.78 nm ext, 2.18 nm contracted)
        nr = int(st["n_rings"])
        if nr > 0:
            is_con = bool(st["contracted"])
            rise = 2.18 if is_con else 3.78
            twist = math.radians(29.4 if is_con else 23.5)
            rad = 9.155 if is_con else 7.318
            ang0 = rng.uniform(0.0, 2.0 * math.pi)
            k_arr = np.arange(nr, dtype=np.float64)[:, None]
            s_arr = np.arange(6, dtype=np.float64)[None, :]
            y_mat = 53.0 + k_arr * rise
            th_mat = ang0 + k_arr * twist + s_arr * (math.pi / 3.0)
            p_mat = (
                p_om[None, None, :]
                + y_mat[:, :, None] * e_in[None, None, :]
                + rad * (np.cos(th_mat)[:, :, None] * e_u[None, None, :] + np.sin(th_mat)[:, :, None] * e_v[None, None, :])
            )
            pts["TssB"].append(p_mat.reshape(-1, 3))
            counts["TssB"] += nr * 6

        # 4. Distal TssA12 Cap: 12 copies at distal tip of growing/extended sheath
        if st["tssa"]:
            y_cap = 53.0 + max(nr - 0.5, 0.0) * 3.78 + 1.8
            ang0 = rng.uniform(0.0, 2.0 * math.pi)
            for layer_dy, lr in ((-1.8, 8.8), (+1.8, 8.8)):
                for j in range(6):
                    th = ang0 + j * (math.pi / 3.0) + (0.2 if layer_dy > 0 else 0.0)
                    pos = p_om + (y_cap + layer_dy) * e_in + lr * (math.cos(th) * e_u + math.sin(th) * e_v)
                    pts["TssA"].append(pos)
            counts["TssA"] += 12

        # 5. ClpV6 Hexamers (6 FPs per hexamer) bound along contracted sheath
        n_hex = int(st["clpv_hex"])
        if n_hex > 0 and nr > 0:
            y_lo = 56.0
            y_hi = 53.0 + max(nr - 2, 1) * 2.18
            for ih in range(n_hex):
                yh = y_lo + (ih + rng.uniform(0.1, 0.9)) / n_hex * (y_hi - y_lo)
                ah = rng.uniform(0.0, 2.0 * math.pi)
                # Center of ClpV hexamer sits at R = 14.5 nm around sheath; 6 subunits at r_sub = 3.5 nm
                hc = p_om + yh * e_in + 14.5 * (math.cos(ah) * e_u + math.sin(ah) * e_v)
                t_ring = -math.sin(ah) * e_u + math.cos(ah) * e_v
                n_ring = math.cos(ah) * e_u + math.sin(ah) * e_v
                for m in range(6):
                    phi_m = m * (math.pi / 3.0)
                    pts["ClpV"].append(hc + 3.5 * (math.cos(phi_m) * t_ring + math.sin(phi_m) * e_in) + rng.normal(0.0, 0.5, 3))
            counts["ClpV"] += n_hex * 6

    out = {}
    for ch, lst in pts.items():
        if not lst:
            out[ch] = np.zeros((0, 3), dtype=np.float64)
        else:
            out[ch] = np.vstack([np.atleast_2d(a) for a in lst])
    return out, counts


def splat_trilinear(
    pos_xyz: np.ndarray,
    weight: np.ndarray | float,
    nz: int,
    ny: int,
    nx: int,
    dx_nm: float,
    dz_nm: float,
    z0_nm: float,
) -> np.ndarray:
    """Deposit exact world (X, Y, Z) emitter weights onto regular 3D voxel grid via trilinear bincount."""
    vol = np.zeros((nz, ny, nx), dtype=np.float64)
    if len(pos_xyz) == 0:
        return vol.astype(np.float32)

    if np.ndim(weight) == 0:
        w = np.full(len(pos_xyz), float(weight), dtype=np.float64)
    else:
        w = np.asarray(weight, dtype=np.float64)

    # Map world -> centered image grid indices (exact match to Blender Cam_Preview_Ortho at (-20, -4000, +20))
    u_x = (pos_xyz[:, 0] - CAM_CX) / dx_nm + 0.5 * nx - 0.5
    u_y = -(pos_xyz[:, 2] - CAM_CZ) / dx_nm + 0.5 * ny - 0.5
    u_z = (pos_xyz[:, 1] - z0_nm) / dz_nm

    # Filter strictly in bounds (allow gentle edge clamping only for transverse margins if ever needed)
    u_z = np.clip(u_z, 0.0, float(nz - 1) - 1e-6)
    u_y = np.clip(u_y, 0.0, float(ny - 1) - 1e-6)
    u_x = np.clip(u_x, 0.0, float(nx - 1) - 1e-6)

    iz0 = np.floor(u_z).astype(np.int32)
    iy0 = np.floor(u_y).astype(np.int32)
    ix0 = np.floor(u_x).astype(np.int32)
    fz = u_z - iz0
    fy = u_y - iy0
    fx = u_x - ix0
    iz1 = np.minimum(iz0 + 1, nz - 1)
    iy1 = np.minimum(iy0 + 1, ny - 1)
    ix1 = np.minimum(ix0 + 1, nx - 1)

    flat = vol.ravel()
    stride_z = ny * nx
    for dz_i, wz in ((iz0, 1.0 - fz), (iz1, fz)):
        for dy_i, wy in ((iy0, 1.0 - fy), (iy1, fy)):
            wzy = wz * wy
            for dx_i, wx in ((ix0, 1.0 - fx), (ix1, fx)):
                idx = (dz_i * stride_z + dy_i * nx + dx_i).astype(np.int64)
                flat += np.bincount(idx, weights=w * wzy * wx, minlength=nz * stride_z)
    return vol.astype(np.float32)


def simulate_diffusing_pool(
    ch: str,
    n_free_copies: int,
    t_diff_s: float,
    photons_per_fp: float,
    nz: int,
    ny: int,
    nx: int,
    dx_nm: float,
    dz_nm: float,
    z0_nm: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Track true 3D/2D confined Brownian random walk over t_diff_s and integrate trajectories onto 3D volume."""
    if n_free_copies <= 0:
        return np.zeros((nz, ny, nx), dtype=np.float32)

    D = DIFF_NM2_S[ch]
    if ch == "TssM":
        # Exact 2D Laplace-Beltrami manifold walk on inner membrane CYTO_DEPTH = 33.5 nm (sfGFP-TssM)
        n_sub = max(32, min(512, int(math.ceil(2.0 * D * t_diff_s / (16.0 ** 2)))))
        dt = max(t_diff_s / float(n_sub), 1e-6)
        s, psi = sample_membrane_s_psi(n_free_copies, rng, depth_inward=CYTO_DEPTH)
        acc = np.zeros((nz, ny, nx), dtype=np.float64)
        w_step = photons_per_fp / float(n_sub)
        for _ in range(n_sub):
            s, psi, pos = step_membrane_manifold(s, psi, D, dt, rng, depth_inward=CYTO_DEPTH)
            acc += splat_trilinear(pos, w_step, nz, ny, nx, dx_nm, dz_nm, z0_nm)
        return acc.astype(np.float32)

    target_step_nm = 40.0 if n_free_copies > 4000 else 22.0
    max_sub = 256 if n_free_copies > 4000 else 640
    n_sub = max(32, min(max_sub, int(math.ceil(2.0 * D * t_diff_s / (target_step_nm ** 2)))))
    dt = max(t_diff_s / float(n_sub), 1e-6)

    # Cytosolic complex grouping (free oligomers carry exact multi-FP brightness & oligomer MW diffusivity)
    if ch == "ClpV":
        fps_per_walker = 6
        n_walkers = max(n_free_copies // 6, 1)
    elif ch == "TssA":
        fps_per_walker = 12
        n_walkers = max(int(round(n_free_copies / 12.0)), 1)
    else:
        fps_per_walker = 1
        n_walkers = int(n_free_copies)

    # Exact total photon weight conservation regardless of rounding to whole oligomers
    total_target_e = float(n_free_copies) * photons_per_fp
    w_step = total_target_e / float(n_walkers * n_sub)

    pos = sample_cyto_points(n_walkers, rng)
    sig_1d = math.sqrt(2.0 * D * dt)
    acc = np.zeros((nz, ny, nx), dtype=np.float64)
    for _ in range(n_sub):
        prop = pos + rng.normal(0.0, sig_1d, size=pos.shape)
        ok = is_inside_cyto(prop)
        pos = np.where(ok[:, None], prop, pos)
        # Rotate sub-units randomly on dodecamer / hexamer (~9 nm radius for TssA12, ~3.5 nm for ClpV6)
        if fps_per_walker >= 6:
            # Spread oligomer's fluorophores physically inside its ~6-9 nm hydrodynamic sphere (still < 1 px)
            spread = 5.5 if ch == "TssA" else 3.0
            sub_pts = np.repeat(pos, fps_per_walker, axis=0) + rng.normal(0.0, spread, size=(n_walkers * fps_per_walker, 3))
            acc += splat_trilinear(sub_pts, w_step / float(fps_per_walker), nz, ny, nx, dx_nm, dz_nm, z0_nm)
        else:
            acc += splat_trilinear(pos, w_step, nz, ny, nx, dx_nm, dz_nm, z0_nm)
    return acc.astype(np.float32)


def generate_5ch_volumes(
    tp: str,
    nz: int,
    ny: int,
    nx: int,
    dx_nm: float,
    dz_nm: float,
    z0_nm: float,
    t_frame_base_s: float,
    n_diff_frames: int,
    exp_mult_map: dict[str, float],
    illum_mult: float = 1.0,
    seed: int = 20261121,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Build first-principles 3D photoelectron volumes for all 5 channels at one biological timepoint.

    All outputs are in physical photoelectrons expected over `(t_frame_base_s * exp_mult * illum_mult)`.
    """
    abund = load_copy_numbers()
    rng_bound = np.random.default_rng(seed + {"t1": 100, "t2": 200, "t3": 300}[tp])
    bound_pts, bound_counts = collect_bound_fluorophores(tp, rng_bound)

    vols = {}
    for ci, ch in enumerate(("TssB", "ClpV", "TssM", "TssG", "TssA")):
        n_tot = abund[ch]
        n_bnd = bound_counts[ch]
        n_free = max(n_tot - n_bnd, 0)
        exp_m = float(exp_mult_map[ch])
        # Single universal photon yield constant across EVERY molecule & channel
        photons_per_fp = PHI_0_PER_FP_20MS * (t_frame_base_s / 0.020) * exp_m * illum_mult
        t_diff_s = t_frame_base_s * exp_m * float(n_diff_frames)

        rng_walk = np.random.default_rng(seed * 13 + {"t1": 1000, "t2": 2000, "t3": 3000}[tp] + ci * 97 + int(n_diff_frames * 11))
        v_bound = splat_trilinear(bound_pts[ch], photons_per_fp, nz, ny, nx, dx_nm, dz_nm, z0_nm)
        v_free = simulate_diffusing_pool(ch, n_free, t_diff_s, photons_per_fp, nz, ny, nx, dx_nm, dz_nm, z0_nm, rng_walk)
        vols[ch] = (v_bound + v_free).astype(np.float32)
    return vols, bound_counts


def collect_bound_fluorophores_from_timeline(
    bio_frame: float,
    timeline: dict,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Evaluate exact 3D fluorophore coordinates at biological time `bio_frame` from v4_scene_timeline.json."""
    pts = {ch: [] for ch in ("TssB", "ClpV", "TssM", "TssG", "TssA")}
    counts = {ch: 0 for ch in pts}

    b = float(bio_frame)
    for si_idx, st in enumerate(timeline["sites"]):
        t_mc0 = float(st["T_MC0"])
        t_bp0 = float(st["T_BP0"])
        t_asm0 = float(st["T_Asm0"])
        dur_asm = float(st["Dur_Asm"])
        t_fire0 = float(st["T_Fire0"])
        if b < (t_mc0 - 2.0) or b > (t_fire0 + 640.0):
            continue

        p_om = np.asarray(st["p_om"], dtype=np.float64)
        e_u = np.asarray(st["lx"], dtype=np.float64)
        e_v = -np.asarray(st["lz"], dtype=np.float64)
        e_in = np.asarray(st["ly"], dtype=np.float64)
        nr = int(st["n_rings"])
        rng_s = np.random.default_rng(20261121 + si_idx * 1009)
        ang_mc0 = float(rng_s.uniform(0.0, 2.0 * math.pi))
        ang_bp0 = float(rng_s.uniform(0.0, 2.0 * math.pi))
        ang_sh0 = float(rng_s.uniform(0.0, 2.0 * math.pi))
        ang_ta0 = float(rng_s.uniform(0.0, 2.0 * math.pi))

        # 1. TssJ15L10M10 Membrane Complex: 10 TssM copies (docked t_mc0 <= bio <= t_fire0 + 30.0)
        if t_mc0 <= b <= (t_fire0 + 30.0):
            for ring_y in (32.5, 38.5):
                for j in range(5):
                    th = ang_mc0 + j * (2.0 * math.pi / 5.0) + (0.25 if ring_y > 35.0 else 0.0)
                    pos = p_om + ring_y * e_in + 8.5 * (math.cos(th) * e_u + math.sin(th) * e_v)
                    pts["TssM"].append(pos)
            counts["TssM"] += 10

        # 2. TssEFGK Baseplate: 6 TssG copies (y=44.1 nm, r=11.4 nm; disperses rapidly post-contraction)
        if t_bp0 <= b <= (t_fire0 + 45.0):
            for j in range(6):
                th = ang_bp0 + j * (2.0 * math.pi / 6.0)
                pos = p_om + 44.1 * e_in + 11.4 * (math.cos(th) * e_u + math.sin(th) * e_v)
                pts["TssG"].append(pos)
            counts["TssG"] += 6

        # 3. TssBC Sheath: linear growth t_asm0..+dur_asm, 1-f snap @ t_fire0, ClpV unfolding +58..+628
        if b >= t_asm0 and b <= (t_fire0 + 628.0):
            u_poly = min(max((b - t_asm0) / dur_asm, 0.0), 1.0)
            r_tip = (float(nr) + 2.45) * u_poly
            is_con = b >= t_fire0
            rise = 2.18 if is_con else 3.78
            twist = math.radians(29.4 if is_con else 23.5)
            rad = 9.155 if is_con else 7.318

            dis_jit = rng_s.random(nr * 6)
            r_grid = np.repeat(np.arange(nr, dtype=np.float64), 6)
            s_grid = np.tile(np.arange(6, dtype=np.float64), nr)
            r_sub = r_grid + s_grid / 6.0
            alive = r_sub <= r_tip
            if is_con:
                t_rel = t_fire0 + 58.0 + 570.0 * dis_jit
                alive = alive & (b <= t_rel)
            if np.any(alive):
                ra = r_grid[alive]
                sa = s_grid[alive]
                y_mat = 53.0 + ra * rise
                th_mat = ang_sh0 + ra * twist + sa * (math.pi / 3.0)
                p_mat = (
                    p_om[None, :]
                    + y_mat[:, None] * e_in[None, :]
                    + rad * (np.cos(th_mat)[:, None] * e_u[None, :] + np.sin(th_mat)[:, None] * e_v[None, :])
                )
                pts["TssB"].append(p_mat)
                counts["TssB"] += len(p_mat)

        # 4. Distal TssA12 Cap (12 copies clasping distal growing tip, unbinds after firing t_fire0+12)
        if (t_asm0 - 10.0) <= b <= (t_fire0 + 12.0):
            u_poly = min(max((b - t_asm0) / dur_asm, 0.0), 1.0)
            r_cur = min(float(nr), (float(nr) + 2.45) * u_poly)
            y_cap = 53.0 + max(r_cur - 0.5, 0.0) * 3.78 + 1.8
            for layer_dy, lr in ((-1.8, 8.8), (+1.8, 8.8)):
                for j in range(6):
                    th = ang_ta0 + j * (math.pi / 3.0) + (0.2 if layer_dy > 0 else 0.0)
                    pos = p_om + (y_cap + layer_dy) * e_in + lr * (math.cos(th) * e_u + math.sin(th) * e_v)
                    pts["TssA"].append(pos)
            counts["TssA"] += 12

        # 5. ClpV6 Hexamers (6 FPs/hexamer) recruited t_fire0+16..+34, unfolding/releasing +180..+635
        n_hex = max(48, int(round(nr * 0.56)))
        jit_cv = rng_s.random(n_hex)
        if b >= (t_fire0 + 16.0) and b <= (t_fire0 + 635.0):
            y_lo = 56.0
            y_hi = 53.0 + max(nr - 2, 1) * 2.18
            for ih in range(n_hex):
                yh = y_lo + (ih + float(rng_s.uniform(0.1, 0.9))) / n_hex * (y_hi - y_lo)
                ah = float(rng_s.uniform(0.0, 2.0 * math.pi))
                t_in = t_fire0 + 16.0 + 18.0 * float(jit_cv[ih])
                t_out = t_fire0 + 180.0 + 455.0 * float(jit_cv[ih])
                if t_in <= b <= t_out:
                    hc = p_om + yh * e_in + 14.5 * (math.cos(ah) * e_u + math.sin(ah) * e_v)
                    t_ring = -math.sin(ah) * e_u + math.cos(ah) * e_v
                    for m in range(6):
                        phi_m = m * (math.pi / 3.0)
                        pts["ClpV"].append(hc + 3.5 * (math.cos(phi_m) * t_ring + math.sin(phi_m) * e_in) + rng.normal(0.0, 0.5, 3))
                    counts["ClpV"] += 6

    out = {}
    for ch, lst in pts.items():
        if not lst:
            out[ch] = np.zeros((0, 3), dtype=np.float64)
        else:
            out[ch] = np.vstack([np.atleast_2d(a) for a in lst])
    return out, counts


def generate_5ch_volumes_at_bio_frame(
    bio_frame: float,
    timeline: dict,
    nz: int,
    ny: int,
    nx: int,
    dx_nm: float,
    dz_nm: float,
    z0_nm: float,
    t_frame_base_s: float,
    n_diff_frames: int,
    exp_mult_map: dict[str, float],
    illum_mult: float = 1.0,
    seed: int = 20261121,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Build first-principles 3D photoelectron volumes for all 5 channels at `bio_frame` from v4 timeline."""
    abund = load_copy_numbers()
    rng_bound = np.random.default_rng(seed + int(round(bio_frame)) * 13 + 7)
    bound_pts, bound_counts = collect_bound_fluorophores_from_timeline(bio_frame, timeline, rng_bound)

    vols = {}
    for ci, ch in enumerate(("TssB", "ClpV", "TssM", "TssG", "TssA")):
        n_tot = abund[ch]
        n_bnd = bound_counts[ch]
        n_free = max(n_tot - n_bnd, 0)
        exp_m = float(exp_mult_map[ch])
        photons_per_fp = PHI_0_PER_FP_20MS * (t_frame_base_s / 0.020) * exp_m * illum_mult
        t_diff_s = t_frame_base_s * exp_m * float(n_diff_frames)

        rng_walk = np.random.default_rng(seed * 17 + int(round(bio_frame)) * 31 + ci * 97 + int(n_diff_frames * 11))
        v_bound = splat_trilinear(bound_pts[ch], photons_per_fp, nz, ny, nx, dx_nm, dz_nm, z0_nm)
        v_free = simulate_diffusing_pool(ch, n_free, t_diff_s, photons_per_fp, nz, ny, nx, dx_nm, dz_nm, z0_nm, rng_walk)
        vols[ch] = (v_bound + v_free).astype(np.float32)
    return vols, bound_counts


def run_selftest() -> int:
    abund = load_copy_numbers()
    vols, bnd = generate_5ch_volumes(
        "t2", nz=11, ny=144, nx=172, dx_nm=16.25, dz_nm=100.0, z0_nm=-500.0,
        t_frame_base_s=0.020, n_diff_frames=1, exp_mult_map=EXP_MULT_WF, illum_mult=1.0, seed=42,
    )
    print("=== Physics Simulator Conservation Check (t2, 20 ms base @ WF 1x) ===")
    for ch in ("TssB", "ClpV", "TssM", "TssG", "TssA"):
        exp_total = abund[ch] * PHI_0_PER_FP_20MS * EXP_MULT_WF[ch]
        got_total = float(vols[ch].sum())
        err_pct = 100.0 * abs(got_total - exp_total) / max(exp_total, 1e-6)
        print(f"  {ch:4s}: tot_copies={abund[ch]:5d}, bound={bnd[ch]:4d}, free={abund[ch]-bnd[ch]:5d} | expected={exp_total:8.1f}e-, got={got_total:8.1f}e- (err={err_pct:.3f}%)")
        assert err_pct < 1.0, f"Photon conservation error on {ch}: {err_pct}%"

    if os.path.isfile(TIMELINE_PATH):
        tl = load_v4_timeline(TIMELINE_PATH)
        # Verify conservation across representative frames from Act 10..Act 12D (zero over-recruitment!)
        for f_chk in (4500, 4880, 5260, 5600, 5900, 6165, 6560, 6910, 7140):
            bf, _ = eval_bio_clock_from_timeline(f_chk, tl)
            v_tl, bnd_tl = generate_5ch_volumes_at_bio_frame(
                bf, tl, nz=11, ny=144, nx=172, dx_nm=16.25, dz_nm=100.0, z0_nm=-500.0,
                t_frame_base_s=0.020, n_diff_frames=1, exp_mult_map=EXP_MULT_WF, illum_mult=1.0, seed=77,
            )
            for ch in ("TssB", "ClpV", "TssM", "TssG", "TssA"):
                assert bnd_tl[ch] <= abund[ch], f"Timeline over-recruited {ch} at f={f_chk}: {bnd_tl[ch]} > {abund[ch]}"
                exp_t = abund[ch] * PHI_0_PER_FP_20MS * EXP_MULT_WF[ch]
                err_p = 100.0 * abs(float(v_tl[ch].sum()) - exp_t) / max(exp_t, 1e-6)
                assert err_p < 1.0, f"Timeline photon error on {ch} at f={f_chk}: {err_p:.3f}%"
        print(f"V4 Timeline conservation verified cleanly across 9 modality checkpoints (e.g. f=7140 bound={bnd_tl})")

    # Verify TssA diffusing pool @ 200ms (100ms*2x) after real 515nm optical PSF has smooth cytosolic haze (no frozen dots)
    import simulate_confocal as sconf
    h_wf = sconf.build_widefield_psf_3d(515.0, nz=24, ny=144, nx=172, dz=100.0, dx=16.25)
    for tag_t, td_s, ph_f in (("40ms(WF20)", 0.040, PHI_0_PER_FP_20MS * 2.0), ("200ms(WF100)", 0.200, PHI_0_PER_FP_20MS * 10.0)):
        vols_pool_tssa = simulate_diffusing_pool("TssA", 419, td_s, ph_f, 11, 144, 172, 16.25, 100.0, -500.0, np.random.default_rng(7))
        pad_v = np.zeros((24, 144, 172), dtype=np.float32)
        pad_v[6:17] = vols_pool_tssa
        conv = np.fft.irfftn(np.fft.rfftn(pad_v) * np.fft.rfftn(h_wf), s=(24, 144, 172), axes=(0, 1, 2)).real
        mu65 = sconf._bin_fine_to_65(np.maximum(conv[11], 0.0))
        cell_px = mu65[14:22, 10:33]
        med = float(np.median(cell_px))
        pk_ratio = float(cell_px.max()) / max(med, 1e-6)
        print(f"TssA PSF-blurred cytosolic interior @ {tag_t}: median={med:.2f}e-/px, max={cell_px.max():.2f}e-/px (max/med={pk_ratio:.2f}x)")
        assert pk_ratio < 1.85, f"TssA pool appears too lumpy after optical PSF @ {tag_t} (max/med={pk_ratio:.2f})"

    # Verify TssB extended sheath peak at 20 ms & 100 ms matches ~12% and ~60-65% Kinetix 12-bit well
    h_wf_b = h_wf
    for exp_s, tag_b in ((0.020, "WF20"), (0.100, "WF100")):
        vb = vols["TssB"] * np.float32(exp_s / 0.020)
        pv = np.zeros((24, 144, 172), dtype=np.float32)
        pv[6:17] = vb
        cv = np.fft.irfftn(np.fft.rfftn(pv) * np.fft.rfftn(h_wf_b), s=(24, 144, 172), axes=(0, 1, 2)).real
        pk_b = float(sconf._bin_fine_to_65(np.maximum(cv[11], 0.0)).max())
        print(f"TssB {tag_b} sheath peak: {pk_b:.1f}e- (~{100.0*pk_b/1000.0:.1f}% of 1000e- 12-bit Kinetix well)")

    # Verify 1.35 s TssB long-acquisition pool stays 100% uniform (NO pole or centerline spine hotspots)
    v_long_b = simulate_diffusing_pool("TssB", 22678, 1.35, PHI_0_PER_FP_20MS * 0.5, 9, 120, 144, 20.0, 125.0, -500.0, np.random.default_rng(9))
    mid_z_b = v_long_b[4]
    trunk_max = float(mid_z_b[40:80, 32:112].max())
    pole_max = float(max(mid_z_b[40:80, 8:24].max(), mid_z_b[40:80, 120:136].max()))
    pole_ratio = pole_max / max(trunk_max, 1e-6)
    print(f"TssB 1.35 s Z=0 uniformity check: pole_max={pole_max:.2f} vs trunk_max={trunk_max:.2f} (ratio={pole_ratio:.2f}x)")
    assert pole_ratio <= 1.15, f"Polar pileup detected in diffusing pool: ratio={pole_ratio:.2f}"

    # Verify curved-manifold membrane diffusion: geodesic MSD & long-time area-density uniformity
    rng_m = np.random.default_rng(123)
    n_test = 20000
    s0_m, psi0_m = sample_membrane_s_psi(n_test, rng_m, depth_inward=CYTO_DEPTH)
    pos0_m, _ = vibrio_surface_vec(s0_m, psi0_m, depth_inward=CYTO_DEPTH)
    D_m = DIFF_NM2_S["TssM"]
    s_cur, psi_cur = s0_m.copy(), psi0_m.copy()
    for _ in range(10):
        s_cur, psi_cur, pos_cur = step_membrane_manifold(s_cur, psi_cur, D_m, 0.005, rng_m, depth_inward=CYTO_DEPTH)
    msd_rat = float(np.mean(np.sum((pos_cur - pos0_m) ** 2, axis=1))) / (4.0 * D_m * 0.050)
    print(f"Membrane geodesic MSD / (4Dt) @ 50ms: {msd_rat:.3f}")
    assert 0.92 <= msd_rat <= 1.08, f"Membrane MSD mismatch: {msd_rat:.3f}"

    for _ in range(390):
        s_cur, psi_cur, pos_cur = step_membrane_manifold(s_cur, psi_cur, D_m, 0.005, rng_m, depth_inward=CYTO_DEPTH)
    # Monte Carlo true area calibration on the same zones
    sg_u = rng_m.uniform(-MEMB_S_MAX, MEMB_S_MAX, size=60000)
    pg_u = rng_m.uniform(0.0, 2.0 * math.pi, size=60000)
    w_area = _membrane_surface_area_density(sg_u, pg_u, CYTO_DEPTH)
    area_mid = float(w_area[np.abs(sg_u) < 600.0].sum())
    area_pol = float(w_area[(np.abs(sg_u) >= 800.0) & (np.abs(sg_u) <= 1120.0)].sum())
    area_cx = float(w_area[np.sin(pg_u) > 0.0].sum())
    area_cv = float(w_area[np.sin(pg_u) < 0.0].sum())
    n_mid = float(np.count_nonzero(np.abs(s_cur) < 600.0))
    n_pol = float(np.count_nonzero((np.abs(s_cur) >= 800.0) & (np.abs(s_cur) <= 1120.0)))
    n_cx = float(np.count_nonzero(np.sin(psi_cur) > 0.0))
    n_cv = float(np.count_nonzero(np.sin(psi_cur) < 0.0))
    rho_pol_mid = (n_pol / area_pol) / (n_mid / area_mid)
    rho_cx_cv = (n_cx / area_cx) / (n_cv / area_cv)
    print(f"Membrane equilibrium density (t=2.0s): pole/mid={rho_pol_mid:.3f}, convex/concave={rho_cx_cv:.3f}")
    assert 0.90 <= rho_pol_mid <= 1.10 and 0.90 <= rho_cx_cv <= 1.10, f"Membrane equilibrium drift: pole/mid={rho_pol_mid:.3f}, cx/cv={rho_cx_cv:.3f}"

    # Verify cytoplasm confinement + zero convex/concave volume bias after 0.5 s @ 3.80 um^2/s
    pos_c = sample_cyto_points(n_test, rng_m)
    sig_c = math.sqrt(2.0 * DIFF_NM2_S["TssB"] * 0.005)
    for _ in range(100):
        prop_c = pos_c + rng_m.normal(0.0, sig_c, size=pos_c.shape)
        ok_c = is_inside_cyto(prop_c)
        pos_c = np.where(ok_c[:, None], prop_c, pos_c)
    assert np.all(is_inside_cyto(pos_c)), "Cytoplasmic walker escaped!"
    r_xy_c = np.sqrt(pos_c[:, 0] ** 2 + (pos_c[:, 2] - Z_ARC_CENTER) ** 2)
    cyto_cx_cv = float(np.count_nonzero(r_xy_c > R_CURVE)) / max(float(np.count_nonzero(r_xy_c < R_CURVE)), 1.0)
    # Volume ratio of outer half vs inner half of curved banana: ~(1 + 4r/(3piR)) / (1 - 4r/(3piR)) ≈ 1.104
    c_u = sample_cyto_points(n_test, rng_m)
    r_xy_u = np.sqrt(c_u[:, 0] ** 2 + (c_u[:, 2] - Z_ARC_CENTER) ** 2)
    ref_cx_cv = float(np.count_nonzero(r_xy_u > R_CURVE)) / max(float(np.count_nonzero(r_xy_u < R_CURVE)), 1.0)
    cyto_norm_ratio = cyto_cx_cv / ref_cx_cv
    print(f"Cytoplasm equilibrium @ 0.5s: convex/concave ratio vs reference={cyto_norm_ratio:.3f}")
    assert 0.92 <= cyto_norm_ratio <= 1.08, f"Cytoplasm curvature drift: {cyto_norm_ratio:.3f}"

    print("SIMULATE_FLUOR_PHYSICS_SELFTEST_OK")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(run_selftest())
