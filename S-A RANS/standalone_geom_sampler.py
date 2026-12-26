#!/usr/bin/env python3
"""Standalone freeAss-independent gap-filling aircraft geometry & CST airfoil sampler.

Zero imports from ``freeAss`` or ``tools.neural.freeass_sampler``!
Uses only NumPy, SciPy, ``panel.universal_mesher``, and ``panel.neural``.

Key capabilities:
  1. ``synthesize_cst18_airfoil``: builds smooth, non-self-intersecting 18D Kulfan CST
     airfoils spanning thickness ``tc in [0.06, 0.22]``, max-thickness position ``x_t``,
     leading-edge radius scale, camber, max-camber location, and aft-loading/reflex.
  2. ``sample_standalone_aircraft``: generates continuous positive-``y`` half-model
     multi-wing/multi-body/actuator-disk assemblies across 9 parametric topologies
     (``canard_wing``, ``three_surface``, ``conventional_tail``, ``t_tail``, ``v_tail``,
     ``tandem_staggered``, ``box_joined_wing``, ``twin_boom_bridge``, ``bwb_blended``)
     plus optional Froude-consistent ``prop_disks`` & ``dpanel_disks``.
  3. ``select_gap_candidates_standalone``:
       - ``mode="physics_maxpro"``: 10D DPanel-projected physical descriptor Conditional
         MaxPro (cold-start / breadth-first default; zero neural dependency).
       - ``mode="hybrid_active"``: 70% Conditional MaxPro + 30% subcritical-gated
         epistemic ensemble disagreement / risk score (avoids boundary-monster collapse).
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any, Sequence

sys.dont_write_bytecode = True

import numpy as np
from scipy.spatial.distance import cdist

SA_DIR = Path(__file__).resolve().parent
REPO_ROOT = SA_DIR.parent
if str(SA_DIR) not in sys.path:
    sys.path.insert(0, str(SA_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from panel.universal_mesher import Geometry3D, LoftedSolid3D, eval_kulfan_cst  # noqa: E402

STANDALONE_FAMILIES: tuple[str, ...] = (
    "canard_wing",
    "three_surface",
    "conventional_tail",
    "t_tail",
    "v_tail",
    "tandem_staggered",
    "box_joined_wing",
    "twin_boom_bridge",
    "bwb_blended",
)

PROP_MODES: tuple[str, ...] = (
    "none",
    "wing_tractor",
    "tip_tractor",
    "center_pusher",
    "multi_prop",
)

_BINOM7 = np.array([math.comb(7, i) for i in range(8)], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Continuous 18D Kulfan CST Airfoil Synthesizer
# ---------------------------------------------------------------------------

def _bernstein_design(xi: np.ndarray) -> np.ndarray:
    x = np.clip(xi, 0.0, 1.0)
    cls = np.sqrt(x) * (1.0 - x)
    powers_i = x[:, None] ** np.arange(8)[None, :]
    powers_d = (1.0 - x[:, None]) ** (7 - np.arange(8))[None, :]
    return cls[:, None] * (_BINOM7[None, :] * powers_i * powers_d)


def synthesize_cst18_airfoil(
    *,
    tc: float = 0.12,
    x_t: float = 0.30,
    r_le_scale: float = 1.0,
    camber: float = 0.02,
    x_camber: float = 0.40,
    aft_loading: float = 0.0,
    te_thick: float = 0.0,
    symmetric: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """Synthesize a smooth, non-self-intersecting 18D Kulfan CST airfoil code.

    Returns ``(cst18, realized_metrics)`` where ``cst18`` is compatible with
    ``panel.universal_mesher.eval_kulfan_cst(..., closed_te=True)``.
    """
    tc_v = float(np.clip(tc, 0.055, 0.24))
    xt_v = float(np.clip(x_t, 0.20, 0.50))
    rle_v = float(np.clip(r_le_scale, 0.60, 1.55))
    cam_v = 0.0 if symmetric else float(np.clip(camber, -0.035, 0.075))
    xc_v = float(np.clip(x_camber, 0.18, 0.68))
    aft_v = 0.0 if symmetric else float(np.clip(aft_loading, -0.030, 0.050))
    te_v = float(np.clip(te_thick, 0.0, 0.02))

    # 33 cosine-spaced chord nodes excluding exact endpoints (class function vanishes there)
    theta = np.linspace(0.0, math.pi, 35)[1:-1]
    xi = 0.5 * (1.0 - np.cos(theta))

    # Smooth warped NACA-like thickness envelope hitting requested max-thickness x_t
    p_warp = math.log(0.30) / math.log(max(min(xt_v, 0.85), 0.10))
    xw = np.clip(xi ** p_warp, 1e-12, 1.0)
    t_naca = 5.0 * tc_v * (
        0.2969 * np.sqrt(xw)
        - 0.1260 * xw
        - 0.3516 * (xw ** 2)
        + 0.2843 * (xw ** 3)
        - 0.1036 * (xw ** 4)
    )
    # Modulate LE nose bluntness gently via sqrt(x) * exp(-4x) without creating necking
    t_half = np.maximum(t_naca * (1.0 + 0.18 * (rle_v - 1.0) * np.exp(-5.0 * xi)), 0.0)
    t_min_floor = np.maximum(0.10 * tc_v * np.sin(math.pi * xi), 3.5e-4)
    t_half = np.maximum(t_half, t_min_floor)

    # Cap trailing-edge boat-tail slope so half-angle stays <= 18 deg (tan(18 deg) = 0.3249)
    max_half_te = 0.3249 * (1.0 - xi) + 0.5 * te_v
    t_half = np.minimum(t_half, np.maximum(max_half_te, t_min_floor))

    # Two-mode camber line: primary arch peaking at x_camber + S-shaped aft-loading/reflex
    zc = np.zeros_like(xi)
    if not symmetric:
        left = xi < xc_v
        zc[left] = cam_v * (2.0 * xc_v * xi[left] - xi[left] ** 2) / max(xc_v * xc_v, 1e-4)
        zc[~left] = cam_v * ((1.0 - 2.0 * xc_v) + 2.0 * xc_v * xi[~left] - xi[~left] ** 2) / max((1.0 - xc_v) ** 2, 1e-4)
        # Smooth cubic aft-loading / reflex mode vanishing at LE and TE
        aft_mode = (xi ** 2) * ((1.0 - xi) ** 1.35) * (xi - 0.55) / 0.10
        zc = zc + aft_v * aft_mode

    zu_tgt = zc + t_half - 0.5 * xi * te_v
    zl_tgt = zc - t_half + 0.5 * xi * te_v

    # Ridge-regularized Bernstein-7 fit (keeps high-order weights well-conditioned and smooth)
    a_mat = _bernstein_design(xi)
    gram = a_mat.T @ a_mat + 1.5e-4 * np.eye(8, dtype=np.float64)
    uw = np.linalg.solve(gram, a_mat.T @ zu_tgt)
    lw = np.linalg.solve(gram, a_mat.T @ zl_tgt)
    if symmetric:
        avg_w = 0.5 * (uw - lw)
        uw = avg_w
        lw = -avg_w

    cst = np.zeros(18, dtype=np.float64)
    cst[:8] = uw
    cst[8:16] = lw
    cst[16] = 0.0
    cst[17] = te_v

    # Verify strict positive interior thickness via the authoritative eval_kulfan_cst
    xi_chk = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, 41)))
    cls_chk = np.sqrt(xi_chk) * (1.0 - xi_chk)
    for _ in range(3):
        zu_c, zl_c = eval_kulfan_cst(cst, xi_chk, closed_te=True)
        th_c = zu_c - zl_c
        min_idx = 1 + int(np.argmin(th_c[1:-1]))
        min_int_th = float(th_c[min_idx])
        if min_int_th >= 3.0e-4:
            break
        bump = (3.6e-4 - min_int_th) / max(float(cls_chk[min_idx]), 0.025)
        cst[:8] += 0.55 * bump
        cst[8:16] -= 0.55 * bump
    zu_c, zl_c = eval_kulfan_cst(cst, xi_chk, closed_te=True)
    th_c = zu_c - zl_c

    zc_c = 0.5 * (zu_c + zl_c)
    idx_tm = int(np.argmax(th_c))
    idx_cm = int(np.argmax(np.abs(zc_c)))
    metrics = {
        "tc_realized": float(th_c[idx_tm]),
        "xt_realized": float(xi_chk[idx_tm]),
        "camber_realized": float(zc_c[idx_cm]),
        "aft_loading_target": float(aft_v),
        "r_le_scale": float(rle_v),
        "min_interior_thick": float(np.min(th_c[1:-1])),
    }
    return cst, metrics


# ---------------------------------------------------------------------------
# 2. Pure-Geometry Loft Builders (Positive-y Half-Model Convention)
# ---------------------------------------------------------------------------

def _make_wing_solid(
    *,
    root_le: np.ndarray,
    tip_le: np.ndarray,
    c_root: float,
    c_tip: float,
    twist_root_deg: float,
    twist_tip_deg: float,
    cst_root: np.ndarray,
    cst_tip: np.ndarray,
    frame_rad: float = 0.0,
    n_sec: int = 4,
    n_xi: int = 21,
    is_center_fin: bool = False,
) -> tuple[LoftedSolid3D, dict[str, Any]]:
    """Build a closed-TE ``LoftedSolid3D`` wing/fin panel matching ``universal_mesher`` rules."""
    xi = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_xi)))
    r0 = np.asarray(root_le, dtype=np.float64).copy()
    r1 = np.asarray(tip_le, dtype=np.float64).copy()
    if is_center_fin:
        r0[1] = 0.0
        r1[1] = 0.0
        c_fr, s_fr = 0.0, 1.0
    else:
        r0[1] = max(0.0, float(r0[1]))
        c_fr, s_fr = math.cos(frame_rad), math.sin(frame_rad)

    rings: list[np.ndarray] = []
    le_pts: list[np.ndarray] = []
    chords: list[float] = []
    for si in range(n_sec):
        t = si / max(n_sec - 1, 1)
        le_pt = (1.0 - t) * r0 + t * r1
        ch = max((1.0 - t) * float(c_root) + t * float(c_tip), 1e-3)
        tw = 0.0 if is_center_fin else math.radians((1.0 - t) * twist_root_deg + t * twist_tip_deg)
        cst_s = (1.0 - t) * cst_root + t * cst_tip
        zu, zl = eval_kulfan_cst(cst_s, xi, closed_te=True)
        zm = 0.5 * (zu + zl)
        ht = 0.5 * (zu - zl)
        if is_center_fin:
            zm = np.zeros_like(zm)
        ht_c = ht.copy()
        ht_c[1:-1] = np.maximum(ht_c[1:-1], 3.0e-4)
        ht_c[0] = 0.0
        ht_c[-1] = 0.0
        zu_c, zl_c = zm + ht_c, zm - ht_c
        ct, st = math.cos(tw), math.sin(tw)
        cf_s, sf_s = (1.0, 0.0) if (si == 0 and not is_center_fin and abs(float(le_pt[1])) < 1e-6) else (c_fr, s_fr)

        def _to_world(xl_v: np.ndarray, zn_v: np.ndarray) -> np.ndarray:
            lx = ct * xl_v + st * zn_v
            ln = -st * xl_v + ct * zn_v
            return np.column_stack((lx, -sf_s * ln, cf_s * ln)) + le_pt

        up = _to_world(ch * xi, ch * zu_c)[::-1]
        lo = _to_world(ch * xi, ch * zl_c)
        rings.append(np.vstack((up, lo[1:-1])))
        le_pts.append(le_pt)
        chords.append(ch)

    solid = LoftedSolid3D(tuple(rings))
    meta = {
        "root_le": r0,
        "tip_le": r1,
        "c_root": float(c_root),
        "c_tip": float(c_tip),
        "frame_rad": float(frame_rad),
        "is_center_fin": bool(is_center_fin),
        "le_world": np.asarray(le_pts, dtype=np.float64),
        "chord": np.asarray(chords, dtype=np.float64),
    }
    return solid, meta


def _make_tube_solid(
    *,
    x_nose: float,
    length: float,
    y_center: float,
    z_center: float,
    r_y_max: float,
    r_z_max: float,
    super_n: float = 2.1,
    n_sec: int = 7,
    n_theta: int = 24,
) -> LoftedSolid3D:
    """Build a closed smooth fuselage/boom super-ellipse solid."""
    u_frac = np.array([0.0, 0.06, 0.18, 0.45, 0.72, 0.90, 1.0], dtype=np.float64)
    if n_sec != 7:
        u_frac = np.linspace(0.0, 1.0, max(n_sec, 4))
    # Smooth cigar/ogive profile keeping non-degenerate nose & tail caps
    prof = np.sin(math.pi * np.clip(u_frac, 0.0, 1.0)) ** 0.48
    prof = np.maximum(prof, 0.14)
    th = np.linspace(0.0, 2.0 * math.pi, n_theta + 1)[:-1]
    ct, st = np.cos(th), np.sin(th)
    p = 2.0 / max(float(super_n), 1.4)
    yr_u = np.sign(ct) * (np.maximum(np.abs(ct), 1e-12) ** p)
    zr_u = np.sign(st) * (np.maximum(np.abs(st), 1e-12) ** p)
    rings = [
        np.column_stack((
            np.full(n_theta, x_nose + float(uf) * length),
            y_center + float(pf) * r_y_max * yr_u,
            z_center + float(pf) * r_z_max * zr_u,
        ))
        for uf, pf in zip(u_frac, prof)
    ]
    return LoftedSolid3D(tuple(rings))


def _build_froude_prop_disk(
    *,
    name: str,
    hub_xyz: list[float],
    slipstream_axis: list[float],
    diameter: float,
    sym: int,
    thrust_share_full: float,
    ct_aircraft: float,
    rho_inf: float,
    u_inf: float,
    s_ref_full: float,
    eta_blade: float = 0.82,
    tip_mach_target: float = 0.72,
    a_inf: float = 340.3,
    clearance_m: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build matched STAR-CCM+ VDM spec and DPanel Conway ActuatorDisk dict."""
    ax = np.asarray(slipstream_axis, dtype=np.float64)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
    n_th = -ax
    d = float(diameter)
    r_out = 0.5 * d
    r_in = 0.20 * r_out
    a_disk = math.pi * r_out * r_out
    q_inf = 0.5 * rho_inf * u_inf * u_inf
    t_full_share = ct_aircraft * q_inf * s_ref_full * thrust_share_full
    # One physical off-axis disk represents half a pair. The center disk
    # is cut by symmetry: use whole-disk KT but report half the force.
    t_disk = t_full_share / 2.0 if sym == 1 else t_full_share
    t_half = 0.5 * t_full_share

    v_tip = min(tip_mach_target * a_inf, max(1.65 * u_inf, 120.0))
    n_rps = max(v_tip / (math.pi * d), 5.0)
    rpm = 60.0 * n_rps
    j_adv = u_inf / max(n_rps * d, 1e-6)
    kt = t_disk / max(rho_inf * n_rps * n_rps * (d ** 4), 1e-12)
    eta = float(eta_blade) if sym == 1 else 0.85
    cp = kt * j_adv / max(eta, 1e-3)
    kq = cp / (2.0 * math.pi) if sym == 1 else 0.0
    q_half = kq * rho_inf * n_rps * n_rps * (d ** 5)
    tc_dp = (8.0 / math.pi) * kt / (j_adv * j_adv)
    qc_dp = (8.0 / (math.pi * math.pi)) * cp / (j_adv * j_adv)
    clear = clearance_m if clearance_m is not None else 0.16 * d
    thick = min(0.14 * d, 0.70 * max(clear, 0.02 * d))

    vdm_spec = {
        "name": name,
        "sym": int(sym),
        "half_factor": 1.0 if sym == 1 else 0.5,
        "hub_xyz": [float(v) for v in hub_xyz],
        "n_thrust": [float(v) for v in n_th],
        "slipstream_axis": [float(v) for v in ax],
        "diameter": d,
        "outer_r": r_out,
        "inner_r": r_in,
        "hub_ratio": r_in / r_out,
        "thickness": float(thick),
        "disk_clearance_m": float(clear),
        "handedness": "RIGHT_HANDED",
        "thrust_share": float(thrust_share_full),
        "n_rps": float(n_rps),
        "rpm": float(rpm),
        "J": float(j_adv),
        "kt": float(kt),
        "kq": float(kq),
        "eta": float(eta),
        "target_thrust_half_n": float(t_half),
        "target_torque_half_nm": float(q_half),
    }
    dp_spec = {
        "name": name,
        "center": [float(v) for v in hub_xyz],
        "axis": [float(v) for v in ax],
        "diameter": d,
        "hub_diameter": 2.0 * r_in,
        "Tc": float(tc_dp),
        "Qc": float(qc_dp if sym == 1 else 0.0),
        "J": float(j_adv),
        "CT": float(kt),
        "CP": float(cp if sym == 1 else 0.0),
        "spin": -1 if sym == 1 else 1,
        "mirror_spin": "counter" if sym == 1 else "none",
        "swirl": bool(sym == 1),
        "loading": "conway_elliptic",
        "coupling": "one_way",
    }
    return vdm_spec, dp_spec


def _compute_ref_from_wings(wing_metas: list[dict[str, Any]]) -> tuple[float, float, list[float]]:
    horiz_s = 0.0
    mac_num = 0.0
    qc_x = 0.0
    qc_z = 0.0
    for wm in wing_metas:
        if wm.get("is_center_fin"):
            continue
        fr = float(wm.get("frame_rad", 0.0))
        if abs(math.cos(fr)) < 0.25:
            continue
        le = wm["le_world"]
        ch = wm["chord"]
        for i in range(len(ch) - 1):
            p0, p1 = le[i], le[i + 1]
            c0, c1 = float(ch[i]), float(ch[i + 1])
            dy = abs(float(p1[1] - p0[1]))
            if dy < 1e-6:
                continue
            csum = max(c0 + c1, 1e-8)
            s_h = 2.0 * 0.5 * csum * dy  # full-aircraft symmetry_factor = 2.0
            cmac = (2.0 / 3.0) * (c0 * c0 + c0 * c1 + c1 * c1) / csum
            w1 = (c0 + 2.0 * c1) / (3.0 * csum)
            w0 = 1.0 - w1
            horiz_s += s_h
            mac_num += s_h * cmac
            qc_x += s_h * (w0 * (p0[0] + 0.25 * c0) + w1 * (p1[0] + 0.25 * c1))
            qc_z += s_h * (w0 * p0[2] + w1 * p1[2])
    s_ref = max(horiz_s, 1e-4)
    c_ref = max(mac_num / s_ref, 1e-3)
    return float(s_ref), float(c_ref), [float(qc_x / s_ref), 0.0, float(qc_z / s_ref)]


def _aft_overlap(wings):
    """Fraction of aft planform behind another surface, discounted by vertical gap.
    Geometric descriptor at zero incidence, not a wake or stall prediction.
    """
    wings = [w for w in wings if not w["is_center_fin"] and np.ptp(w["le_world"][:, 1]) > 1e-8]
    best = 0.0
    for aft in wings:
        a = aft["le_world"]
        y = np.linspace(a[:, 1].min(), a[:, 1].max(), 65)
        def sections(wing):
            line = wing["le_world"]
            order = np.argsort(line[:, 1])
            return [np.interp(y, line[order, 1], v[order]) for v in
                    (line[:, 0], line[:, 2], wing["chord"])]
        xa, za, ca = sections(aft)
        for fore in wings:
            if fore is aft:
                continue
            span = fore["le_world"][:, 1]
            xf, zf, cf = sections(fore)
            behind = (y >= span.min()) & (y <= span.max()) & (xa > xf + cf)
            overlap = np.average(behind / (1 + ((za - zf) / cf)**2), weights=ca)
            best = max(best, float(overlap))
    return best


def sample_standalone_aircraft(
    family: str,
    seed: int,
    *,
    prop_mode: str = "none",
    ct_aircraft: float = 0.0,
    rho_inf: float = 1.225,
    u_inf: float = 80.0,
    a_inf: float = 340.3,
    flow: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Generate a self-contained positive-``y`` multi-component aircraft with rich 18D CST airfoils."""
    fam = str(family)
    if fam not in STANDALONE_FAMILIES:
        raise ValueError(f"Unknown standalone family {fam!r}; expected one of {STANDALONE_FAMILIES}")
    pm = str(prop_mode)
    if pm not in PROP_MODES:
        raise ValueError(f"Unknown prop_mode {pm!r}; expected one of {PROP_MODES}")

    rng = np.random.default_rng(int(seed))

    # Rich airfoil parameter sampling (independent root & tip CST codes)
    tc_root = float(rng.uniform(0.08, 0.20))
    tc_tip = float(np.clip(tc_root * rng.uniform(0.65, 1.02), 0.06, 0.18))
    x_t = float(rng.uniform(0.24, 0.45))
    r_le_scale = float(rng.uniform(0.70, 1.40))
    camber_root = float(rng.uniform(-0.010, 0.055))
    x_camber = float(rng.uniform(0.25, 0.60))
    aft_loading = float(rng.uniform(-0.018, 0.036))

    cst_w_root, af_root_meta = synthesize_cst18_airfoil(
        tc=tc_root, x_t=x_t, r_le_scale=r_le_scale,
        camber=camber_root, x_camber=x_camber, aft_loading=aft_loading,
    )
    cst_w_tip, af_tip_meta = synthesize_cst18_airfoil(
        tc=tc_tip, x_t=min(x_t + 0.03, 0.48), r_le_scale=r_le_scale,
        camber=camber_root * float(rng.uniform(0.65, 1.1)),
        x_camber=x_camber, aft_loading=aft_loading * 0.85,
    )
    cst_sym, _ = synthesize_cst18_airfoil(tc=float(rng.uniform(0.08, 0.13)), x_t=0.30, symmetric=True)
    cst_aux, _ = synthesize_cst18_airfoil(
        tc=float(rng.uniform(0.075, 0.13)), x_t=0.32,
        camber=float(rng.uniform(-0.015, 0.030)), x_camber=0.38,
    )

    # Continuous main wing planform (full span = 2 * half_span)
    c_root = float(rng.uniform(0.22, 0.34))
    taper = float(rng.uniform(0.35, 0.85))
    c_tip = c_root * taper
    ar_main = float(rng.uniform(5.2, 12.8))
    c_mean = 0.5 * (c_root + c_tip)
    half_span = 0.5 * ar_main * c_mean
    sweep_deg = float(rng.uniform(-8.0, 32.0))
    dx_tip = half_span * math.tan(math.radians(sweep_deg))
    dihedral_deg = float(rng.uniform(-2.0, 7.0))
    dz_tip = half_span * math.tan(math.radians(dihedral_deg))
    tw_root = float(rng.uniform(0.0, 3.0))
    tw_tip = tw_root - float(rng.uniform(0.5, 3.8))

    bodies: list[LoftedSolid3D] = []
    wing_metas: list[dict[str, Any]] = []

    if fam == "bwb_blended":
        # Continuous 4-panel cranked blended wing body (thick reflex centerbody -> tapered outer wing)
        cst_cb, _ = synthesize_cst18_airfoil(
            tc=float(rng.uniform(0.14, 0.21)), x_t=0.32, r_le_scale=1.15,
            camber=float(rng.uniform(0.005, 0.030)), aft_loading=float(rng.uniform(-0.025, 0.005)),
        )
        c_cb = c_root * float(rng.uniform(2.1, 3.0))
        y_k = half_span * float(rng.uniform(0.26, 0.38))
        dx_k = y_k * math.tan(math.radians(max(sweep_deg + 16.0, 22.0)))
        inb_s, inb_m = _make_wing_solid(
            root_le=np.array([-0.45 * c_cb, 0.0, 0.0]),
            tip_le=np.array([-0.45 * c_cb + dx_k, y_k, 0.01 * y_k]),
            c_root=c_cb, c_tip=c_root * 1.15,
            twist_root_deg=tw_root, twist_tip_deg=tw_root - 1.0,
            cst_root=cst_cb, cst_tip=cst_w_root, n_sec=4,
        )
        out_s, out_m = _make_wing_solid(
            root_le=inb_m["tip_le"] - np.array([0.0, 0.015 * c_root, 0.0]),
            tip_le=np.array([-0.45 * c_cb + dx_k + (half_span - y_k) * math.tan(math.radians(max(sweep_deg, 14.0))), half_span, dz_tip]),
            c_root=c_root * 1.15, c_tip=c_tip,
            twist_root_deg=tw_root - 1.0, twist_tip_deg=tw_tip,
            cst_root=cst_w_root, cst_tip=cst_w_tip, n_sec=4,
        )
        bodies.extend([inb_s, out_s])
        wing_metas.extend([inb_m, out_m])
        fus_x0, fus_len, fus_ry, fus_rz = -0.45 * c_cb, c_cb, 0.14 * c_cb, 0.09 * c_cb
    else:
        fus_ry = float(rng.uniform(0.20, 0.32)) * c_root
        fus_rz = fus_ry * float(rng.uniform(0.90, 1.25))
        fus_len = float(rng.uniform(3.8, 5.4)) * c_root
        fus_x0 = -0.44 * fus_len
        fus_z = 0.0
        bodies.append(_make_tube_solid(x_nose=fus_x0, length=fus_len, y_center=0.0, z_center=fus_z, r_y_max=fus_ry, r_z_max=fus_rz))

        # Main wing
        x_w = 0.0 if fam != "tandem_staggered" else float(rng.uniform(-0.22, -0.10)) * fus_len
        z_w = float(rng.uniform(-0.25, 0.35)) * fus_rz
        w_s, w_m = _make_wing_solid(
            root_le=np.array([x_w, 0.0, z_w]),
            tip_le=np.array([x_w + dx_tip, half_span, z_w + dz_tip]),
            c_root=c_root, c_tip=c_tip,
            twist_root_deg=tw_root, twist_tip_deg=tw_tip,
            cst_root=cst_w_root, cst_tip=cst_w_tip, n_sec=4,
        )
        bodies.append(w_s)
        wing_metas.append(w_m)

        # Helper to add center vertical fin cleanly embedded in fuselage
        def _add_vfin(x_base: float, c_r: float, h_fin: float, sweep_f: float = 24.0) -> dict[str, Any]:
            vs, vm = _make_wing_solid(
                root_le=np.array([x_base, 0.0, fus_z + 0.50 * fus_rz]),
                tip_le=np.array([x_base + h_fin * math.tan(math.radians(sweep_f)), 0.0, fus_z + 0.50 * fus_rz + h_fin]),
                c_root=c_r, c_tip=0.58 * c_r,
                twist_root_deg=0.0, twist_tip_deg=0.0,
                cst_root=cst_sym, cst_tip=cst_sym, frame_rad=0.5 * math.pi, n_sec=3, is_center_fin=True,
            )
            bodies.append(vs)
            wing_metas.append(vm)
            return vm

        if fam in ("canard_wing", "three_surface"):
            c_cn = c_root * float(rng.uniform(0.45, 0.68))
            y_cn = half_span * float(rng.uniform(0.32, 0.48))
            x_cn = fus_x0 + 0.14 * fus_len
            z_cn = fus_z + float(rng.uniform(-0.1, 0.35)) * fus_rz
            cn_s, cn_m = _make_wing_solid(
                root_le=np.array([x_cn, 0.0, z_cn]),
                tip_le=np.array([x_cn + y_cn * math.tan(math.radians(float(rng.uniform(4.0, 22.0)))), y_cn, z_cn + 0.03 * y_cn]),
                c_root=c_cn, c_tip=0.68 * c_cn,
                twist_root_deg=tw_root + 1.5, twist_tip_deg=tw_root + 0.5,
                cst_root=cst_aux, cst_tip=cst_aux, n_sec=3,
            )
            bodies.append(cn_s)
            wing_metas.append(cn_m)

        if fam in ("conventional_tail", "three_surface"):
            c_ht = c_root * float(rng.uniform(0.46, 0.66))
            y_ht = half_span * float(rng.uniform(0.32, 0.46))
            x_ht = fus_x0 + 0.80 * fus_len
            z_ht = fus_z + float(rng.uniform(-0.08, 0.38)) * fus_rz
            ht_s, ht_m = _make_wing_solid(
                root_le=np.array([x_ht, 0.0, z_ht]),
                tip_le=np.array([x_ht + y_ht * math.tan(math.radians(float(rng.uniform(6.0, 24.0)))), y_ht, z_ht]),
                c_root=c_ht, c_tip=0.64 * c_ht,
                twist_root_deg=-1.5, twist_tip_deg=-1.5,
                cst_root=cst_sym, cst_tip=cst_sym, n_sec=3,
            )
            bodies.append(ht_s)
            wing_metas.append(ht_m)
            _add_vfin(fus_x0 + 0.78 * fus_len, c_ht * 1.15, max(0.34 * half_span, 1.05 * c_root))

        elif fam == "t_tail":
            c_vt = c_root * 0.72
            h_vt = max(0.34 * half_span, 1.10 * c_root)
            vm = _add_vfin(fus_x0 + 0.76 * fus_len, c_vt, h_vt)
            c_ht = c_root * float(rng.uniform(0.48, 0.65))
            y_ht = half_span * float(rng.uniform(0.32, 0.45))
            ht_root = vm["tip_le"] - np.array([0.05 * c_ht, 0.0, 0.02 * h_vt])
            ht_s, ht_m = _make_wing_solid(
                root_le=ht_root,
                tip_le=ht_root + np.array([y_ht * math.tan(math.radians(14.0)), y_ht, 0.0]),
                c_root=c_ht, c_tip=0.65 * c_ht,
                twist_root_deg=-1.0, twist_tip_deg=-1.0,
                cst_root=cst_sym, cst_tip=cst_sym, n_sec=3,
            )
            bodies.append(ht_s)
            wing_metas.append(ht_m)

        elif fam == "v_tail":
            c_vt = c_root * float(rng.uniform(0.50, 0.68))
            s_vt = half_span * float(rng.uniform(0.36, 0.48))
            dih_v = math.radians(float(rng.uniform(28.0, 42.0)))
            x_vt = fus_x0 + 0.79 * fus_len
            z_vt = fus_z + 0.25 * fus_rz
            vt_s, vt_m = _make_wing_solid(
                root_le=np.array([x_vt, 0.0, z_vt]),
                tip_le=np.array([x_vt + s_vt * math.tan(math.radians(18.0)), s_vt * math.cos(dih_v), z_vt + s_vt * math.sin(dih_v)]),
                c_root=c_vt, c_tip=0.62 * c_vt,
                twist_root_deg=-1.0, twist_tip_deg=-1.0,
                cst_root=cst_sym, cst_tip=cst_sym, frame_rad=dih_v, n_sec=3,
            )
            bodies.append(vt_s)
            wing_metas.append(vt_m)

        elif fam == "tandem_staggered":
            c_r2 = c_root * float(rng.uniform(0.78, 1.05))
            y_r2 = half_span * float(rng.uniform(0.80, 1.08))
            x_r2 = x_w + float(rng.uniform(2.2, 3.6)) * c_root
            z_r2 = z_w + float(rng.uniform(0.45, 0.95)) * c_root
            rw_s, rw_m = _make_wing_solid(
                root_le=np.array([x_r2, 0.0, z_r2]),
                tip_le=np.array([x_r2 + y_r2 * math.tan(math.radians(float(rng.uniform(-4.0, 22.0)))), y_r2, z_r2 + 0.02 * y_r2]),
                c_root=c_r2, c_tip=c_r2 * float(rng.uniform(0.45, 0.85)),
                twist_root_deg=tw_root - 1.5, twist_tip_deg=tw_tip - 1.5,
                cst_root=cst_aux, cst_tip=cst_aux, n_sec=4,
            )
            bodies.append(rw_s)
            wing_metas.append(rw_m)
            _add_vfin(fus_x0 + 0.80 * fus_len, 0.65 * c_root, 0.95 * c_root)

        elif fam == "box_joined_wing":
            gap_z = max(float(rng.uniform(0.85, 1.45)) * c_root, 1.5 * fus_rz)
            c_rw = c_root * float(rng.uniform(0.68, 0.88))
            x_rw = fus_x0 + 0.78 * fus_len
            tip_joint = np.array([x_w + dx_tip, half_span, z_w + dz_tip + 0.40 * gap_z])
            rw_s, rw_m = _make_wing_solid(
                root_le=np.array([x_rw, 0.0, z_w + gap_z]),
                tip_le=tip_joint,
                c_root=c_rw, c_tip=c_tip * 0.95,
                twist_root_deg=-1.0, twist_tip_deg=-1.0,
                cst_root=cst_aux, cst_tip=cst_aux, n_sec=4,
            )
            bodies.append(rw_s)
            wing_metas.append(rw_m)
            # Wingtip vertical connector bridging main wing tip & rear wing tip
            con_s, con_m = _make_wing_solid(
                root_le=w_m["tip_le"] - np.array([0.0, 0.02 * c_tip, 0.0]),
                tip_le=tip_joint - np.array([0.0, 0.02 * c_tip, 0.0]),
                c_root=c_tip * 0.95, c_tip=c_tip * 0.95,
                twist_root_deg=0.0, twist_tip_deg=0.0,
                cst_root=cst_sym, cst_tip=cst_sym, frame_rad=0.5 * math.pi, n_sec=3,
            )
            bodies.append(con_s)
            wing_metas.append(con_m)

        elif fam == "twin_boom_bridge":
            y_boom = half_span * float(rng.uniform(0.42, 0.56))
            boom_len = float(rng.uniform(2.8, 3.8)) * c_root
            r_boom = 0.24 * c_root
            x_boom = x_w + 0.20 * c_root - 0.12 * boom_len
            z_boom = z_w + 0.02 * c_root
            bodies.append(_make_tube_solid(x_nose=x_boom, length=boom_len, y_center=y_boom, z_center=z_boom, r_y_max=r_boom, r_z_max=r_boom, n_sec=5, n_theta=18))
            c_br = c_root * float(rng.uniform(0.55, 0.72))
            x_br = x_boom + 0.80 * boom_len
            z_br = z_boom + max(float(rng.uniform(0.55, 1.05)) * c_root, 1.8 * r_boom)
            br_s, br_m = _make_wing_solid(
                root_le=np.array([x_br, 0.0, z_br]),
                tip_le=np.array([x_br, y_boom, z_br]),
                c_root=c_br, c_tip=c_br,
                twist_root_deg=-1.0, twist_tip_deg=-1.0,
                cst_root=cst_sym, cst_tip=cst_sym, n_sec=3,
            )
            bodies.append(br_s)
            wing_metas.append(br_m)
            # Outboard boom vertical fin connecting boom to bridge wing
            vf_s, vf_m = _make_wing_solid(
                root_le=np.array([x_br, y_boom, z_boom]),
                tip_le=np.array([x_br, y_boom, z_br + 0.10 * c_br]),
                c_root=c_br * 1.05, c_tip=c_br * 0.90,
                twist_root_deg=0.0, twist_tip_deg=0.0,
                cst_root=cst_sym, cst_tip=cst_sym, frame_rad=0.5 * math.pi, n_sec=3,
            )
            bodies.append(vf_s)
            wing_metas.append(vf_m)

    geom3d = Geometry3D.from_solids(bodies)
    s_ref, c_ref, ref_point = _compute_ref_from_wings(wing_metas)
    all_pts = np.vstack([b.all_points() for b in bodies])
    airframe_extent = float(np.max(np.ptp(all_pts, axis=0)))

    if flow is not None:
        from sa_freestream import compute_freestream_si
        fs = compute_freestream_si(*flow, c_ref)
        rho_inf, u_inf, a_inf = fs["rho_inf"], fs["U_inf_mps"], fs["a_inf_mps"]

    # Optional Froude-consistent propulsion disks
    prop_disks: list[dict[str, Any]] = []
    dpanel_disks: list[dict[str, Any]] = []
    ct_eff = float(ct_aircraft) if pm != "none" else 0.0
    if pm != "none" and ct_eff <= 0.0:
        ct_eff = float(rng.uniform(0.04, 0.11))

    main_wm = wing_metas[0]
    if pm == "wing_tractor":
        d_prop = max(0.85 * c_ref, 0.22)
        y_p = float(0.42 * half_span)
        t_y = min(max(y_p / max(float(main_wm["tip_le"][1]), 1e-6), 0.15), 0.85)
        le_y = (1.0 - t_y) * main_wm["root_le"] + t_y * main_wm["tip_le"]
        clear = 0.24 * d_prop
        hub = [float(le_y[0] - clear), float(le_y[1]), float(le_y[2])]
        vdm, dp = _build_froude_prop_disk(
            name="prop_0_wing_tractor", hub_xyz=hub, slipstream_axis=[1.0, 0.0, 0.0],
            diameter=d_prop, sym=1, thrust_share_full=1.0, ct_aircraft=ct_eff,
            rho_inf=rho_inf, u_inf=u_inf, s_ref_full=s_ref, a_inf=a_inf, clearance_m=clear,
        )
        prop_disks.append(vdm)
        dpanel_disks.append(dp)
    elif pm == "tip_tractor":
        d_prop = max(0.95 * c_ref, 0.22)
        tip = main_wm["tip_le"]
        clear = 0.22 * d_prop
        hub = [float(tip[0] - clear), float(tip[1]), float(tip[2])]
        vdm, dp = _build_froude_prop_disk(
            name="prop_0_tip_tractor", hub_xyz=hub, slipstream_axis=[1.0, 0.0, 0.0],
            diameter=d_prop, sym=1, thrust_share_full=1.0, ct_aircraft=ct_eff,
            rho_inf=rho_inf, u_inf=u_inf, s_ref_full=s_ref, a_inf=a_inf, clearance_m=clear,
        )
        prop_disks.append(vdm)
        dpanel_disks.append(dp)
    elif pm == "center_pusher":
        d_prop = max(0.90 * c_ref, 0.24)
        clear = 0.26 * d_prop
        hub = [float(all_pts[:, 0].max() + clear), 0.0, 0.0]
        vdm, dp = _build_froude_prop_disk(
            name="prop_0_center_pusher", hub_xyz=hub, slipstream_axis=[1.0, 0.0, 0.0],
            diameter=d_prop, sym=0, thrust_share_full=1.0, ct_aircraft=ct_eff,
            rho_inf=rho_inf, u_inf=u_inf, s_ref_full=s_ref, a_inf=a_inf, clearance_m=clear,
        )
        prop_disks.append(vdm)
        dpanel_disks.append(dp)
    elif pm == "multi_prop":
        d_prop = max(0.75 * c_ref, 0.20)
        clear = 0.24 * d_prop
        for idx_p, (frac_y, sh) in enumerate(((0.34, 0.60), (0.66, 0.40))):
            le_y = (1.0 - frac_y) * main_wm["root_le"] + frac_y * main_wm["tip_le"]
            hub = [float(le_y[0] - clear), float(le_y[1]), float(le_y[2])]
            vdm, dp = _build_froude_prop_disk(
                name=f"prop_{idx_p}_wing_tractor", hub_xyz=hub, slipstream_axis=[1.0, 0.0, 0.0],
                diameter=d_prop, sym=1, thrust_share_full=sh, ct_aircraft=ct_eff,
                rho_inf=rho_inf, u_inf=u_inf, s_ref_full=s_ref, a_inf=a_inf, clearance_m=clear,
            )
            prop_disks.append(vdm)
            dpanel_disks.append(dp)

    # Pure geometric descriptors for Conditional MaxPro
    n_non_fin = sum(1 for wm in wing_metas if not wm.get("is_center_fin"))
    eta_multi = float(min(1.0, max(0.0, (n_non_fin - 1) / 3.0)))
    i_wake = _aft_overlap(wing_metas)
    descriptors = {
        "ar": float(ar_main),
        "sweep_deg": float(sweep_deg),
        "eta_multi": eta_multi,
        "i_wake": i_wake,
        "tc_wing": float(af_root_meta["tc_realized"]),
        "camber_wing": float(af_root_meta["camber_realized"]),
        "aft_loading": float(aft_loading),
        "r_le_scale": float(r_le_scale),
        "taper": float(taper),
        "ct_aircraft": float(ct_eff),
        "n_components": int(len(bodies)),
        "mach": float(u_inf / a_inf),
        **({"log10_re": math.log10(flow[1])} if flow is not None else {}),
    }
    return {
        "geom_id": f"SA_{fam}_s{int(seed)}" + (f"_{pm}" if pm != "none" else ""),
        "family": fam,
        "seed": int(seed),
        "prop_mode": pm,
        "geometry3d": geom3d,
        "ref_area": s_ref,
        "ref_chord": c_ref,
        "ref_point": ref_point,
        "airframe_extent_m": airframe_extent,
        "half_model": True,
        "symmetry": True,
        "symmetry_factor": 2.0,
        "airfoil_root_cst18": cst_w_root.tolist(),
        "airfoil_tip_cst18": cst_w_tip.tolist(),
        "airfoil_metrics": {"root": af_root_meta, "tip": af_tip_meta},
        "descriptors": descriptors,
        "prop_disks": prop_disks,
        "dpanel_disks": dpanel_disks,
    }


# ---------------------------------------------------------------------------
# 3. 10D Physics-Embedded Conditional MaxPro & Hybrid Active Acquisition
# ---------------------------------------------------------------------------

DESCRIPTOR_KEYS_10D: tuple[str, ...] = (
    "ar",
    "sweep_deg",
    "eta_multi",
    "i_wake",
    "tc_wing",
    "camber_wing",
    "aft_loading",
    "mach",
    "ct_aircraft",
    "log10_re",
)

_NORM_BOUNDS: dict[str, tuple[float, float]] = {
    "ar": (3.0, 15.0),
    "sweep_deg": (-10.0, 45.0),
    "eta_multi": (0.0, 1.0),
    "i_wake": (0.0, 1.0),
    "tc_wing": (0.05, 0.22),
    "camber_wing": (-0.03, 0.07),
    "aft_loading": (-0.03, 0.05),
    "mach": (0.05, 0.70),
    "ct_aircraft": (0.0, 0.16),
    "log10_re": (5.5, 7.5),
}


def _vec_10d(desc: dict[str, Any]) -> np.ndarray:
    vals = []
    for k in DESCRIPTOR_KEYS_10D:
        lo, hi = _NORM_BOUNDS[k]
        raw = float(desc.get(k, 0.5 * (lo + hi)))
        vals.append(float(np.clip((raw - lo) / max(hi - lo, 1e-8), 0.0, 1.0)))
    return np.asarray(vals, dtype=np.float64)


def _cmaxpro_score(x_sel: np.ndarray, x_anc: np.ndarray | None, eps: float = 1e-3) -> float:
    """Conditional MaxPro objective (lower is better space-filling coverage)."""
    pts = x_sel if (x_anc is None or len(x_anc) == 0) else np.vstack((x_anc, x_sel))
    n = len(pts)
    if n < 2:
        return 0.0
    d_dim = pts.shape[1]
    n_anc = 0 if x_anc is None else len(x_anc)
    inv_prod_sum = 0.0
    cnt = 0
    for i in range(n_anc, n):
        diff2 = (pts[i : i + 1] - pts[:i]) ** 2 + eps * eps
        inv_prod_sum += float(np.sum(np.exp(-np.mean(np.log(diff2), axis=1))))
        cnt += i
    return inv_prod_sum / max(cnt, 1)


def select_gap_candidates_standalone(
    candidates: Sequence[dict[str, Any]],
    n_select: int,
    *,
    existing_anchors: Sequence[dict[str, Any]] | None = None,
    mode: str = "physics_maxpro",
    lambda_unc: float = 0.30,
    seed: int = 20261226,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select ``n_select`` gap-filling candidates without ``freeAss`` dependency.

    - ``mode="physics_maxpro"``: pure 10D Conditional MaxPro over physical descriptors
      (recommended default for scarce-data breadth-first building).
    - ``mode="hybrid_active"``: ``(1 - lambda_unc) * norm_maxpro + lambda_unc * uncertainty``
      where candidates carry ``uncertainty_score`` (e.g. subcritical-gated ensemble std or
      ``CalibratedRiskMonitor`` score). Always caps uncertainty share to prevent
      boundary-monster collapse.
    """
    if mode not in ("physics_maxpro", "hybrid_active"):
        raise ValueError(f"Unsupported acquisition mode {mode!r}; expected 'physics_maxpro' or 'hybrid_active'")
    n_cand = len(candidates)
    k = min(max(int(n_select), 0), n_cand)
    if k == 0:
        return [], {"mode": mode, "n_selected": 0, "n_candidates": n_cand}

    pool = [c for c in candidates if "q98_local_mach" not in c or float(c["q98_local_mach"]) <= 0.90]
    if len(pool) < k:
        raise ValueError(f"Only {len(pool)} eligible candidates; expand the pool")
    if mode == "hybrid_active" and not all(
        "uncertainty_score" in c and math.isfinite(float(c["uncertainty_score"])) for c in pool
    ):
        raise ValueError("hybrid_active requires a finite uncertainty_score for every candidate")

    x_pool = np.stack([_vec_10d(c.get("descriptors", c)) for c in pool], axis=0)
    x_anc = (
        np.stack([_vec_10d(a.get("descriptors", a)) for a in existing_anchors], axis=0)
        if existing_anchors
        else None
    )
    unc_raw = np.asarray([float(c.get("uncertainty_score", 0.0)) for c in pool], dtype=np.float64)
    if unc_raw.max() > unc_raw.min() + 1e-12:
        unc_norm = (unc_raw - unc_raw.min()) / (unc_raw.max() - unc_raw.min())
    else:
        if mode == "hybrid_active":
            raise ValueError("Constant uncertainty provides no acquisition signal")
        unc_norm = np.zeros_like(unc_raw)

    rng = np.random.default_rng(int(seed))
    sel_idx: list[int] = []
    remaining = set(range(len(pool)))
    # Greedy warm start maximizing minimum distance to anchors + optional bounded uncertainty
    ref_pts = x_anc.copy() if (x_anc is not None and len(x_anc) > 0) else None
    w_u = float(np.clip(lambda_unc, 0.0, 0.50)) if mode == "hybrid_active" else 0.0
    for _ in range(k):
        rem_list = sorted(remaining)
        x_rem = x_pool[rem_list]
        if ref_pts is None:
            min_d = np.full(len(rem_list), 1.0, dtype=np.float64)
        else:
            min_d = cdist(x_rem, ref_pts).min(axis=1)
        if min_d.max() > min_d.min() + 1e-12:
            d_norm = (min_d - min_d.min()) / (min_d.max() - min_d.min())
        else:
            d_norm = np.ones_like(min_d)
        score = (1.0 - w_u) * d_norm + w_u * unc_norm[rem_list]
        pick_local = int(np.argmax(score))
        pick = rem_list[pick_local]
        sel_idx.append(pick)
        remaining.remove(pick)
        ref_pts = x_pool[pick : pick + 1] if ref_pts is None else np.vstack((ref_pts, x_pool[pick : pick + 1]))

    # Normalize the exchange penalty against the coverage of the seed design.
    initial = _cmaxpro_score(x_pool[sel_idx], x_anc)
    scale = max(initial, 1e-12)
    def _obj(idxs: list[int]) -> float:
        base = _cmaxpro_score(x_pool[idxs], x_anc)
        if mode == "hybrid_active" and w_u > 0.0:
            return (1.0 - w_u) * (base / scale) - w_u * float(np.mean(unc_norm[idxs]))
        return base

    best_obj = _obj(sel_idx)
    for _pass in range(6):
        improved = False
        for pos in rng.permutation(k):
            cur = sel_idx[pos]
            for alt in sorted(remaining):
                trial = list(sel_idx)
                trial[pos] = alt
                sc = _obj(trial)
                if sc < best_obj - 1e-6:
                    remaining.remove(alt)
                    remaining.add(cur)
                    sel_idx[pos] = alt
                    cur = alt
                    best_obj = sc
                    improved = True
        if not improved:
            break

    chosen = [pool[i] for i in sel_idx]
    report = {
        "mode": mode,
        "lambda_unc": w_u,
        "n_candidates_input": n_cand,
        "n_eligible": len(pool),
        "n_unscreened": sum("q98_local_mach" not in c for c in pool),
        "n_anchors": len(existing_anchors) if existing_anchors is not None else 0,
        "n_selected": len(chosen),
        "cmaxpro_score": float(_cmaxpro_score(x_pool[sel_idx], x_anc)),
        "mean_uncertainty_selected": float(np.mean(unc_norm[sel_idx])) if sel_idx else 0.0,
    }
    return chosen, report


if __name__ == "__main__":
    import json

    sample = sample_standalone_aircraft("three_surface", seed=20261226, prop_mode="wing_tractor", ct_aircraft=0.075)
    print(json.dumps({
        "geom_id": sample["geom_id"],
        "ref_area": sample["ref_area"],
        "ref_chord": sample["ref_chord"],
        "descriptors": sample["descriptors"],
        "n_bodies": len(sample["geometry3d"].bodies),
        "n_prop_disks": len(sample["prop_disks"]),
    }, indent=2))
