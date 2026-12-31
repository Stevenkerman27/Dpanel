"""DRY geometry lofting, real tap mapping, and external dataset adapters for DPanel P3.

Every external dataset plugs into ``tools.neural.precompute_engine.precompute_cases``
exclusively through ``AeroCaseSpec`` descriptors produced here—zero duplicated DPanel
meshing, wake solving, VJP differentiation, or sharding logic.

Supported datasets:
  - ``optiwing3d``   : Cashen/optiwing3d_engibench (conventional 3D wings, M in [0.40, 0.70],
                       real sparse pressure taps H_tap + integral CL/CD).
  - ``mf_vortexnet`` : yiren6/MF-VortexNet (pure delta wings, sweep 55-75 deg, alpha 0-25 deg,
                       real upper/lower Cp taps H_tap + integral CL/CD/CMy with exact per-geom XBAR).
  - ``double_delta`` : yirens/double-delta-aero (cranked double-delta SU2 RANS, alpha 11-19 deg,
                       full surface Cp + 3D Cf + integral CL/CD/CMy via 6D load-preserving projection).
  - ``prowim``       : TU Delft TUD-PROWIM-CAMB clean wing wind-tunnel polars (Re 450k/640k,
                       alpha -8..+16 deg, pure integral CL/CD-only Virtual Sensor).
"""
from __future__ import annotations

from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import struct
import uuid
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

from panel.loft_mesh import (
    MeshConfig,
    le_fractions,
    loft_sections_symmetric,
    oblique_spanwise,
    section_to_ring,
    slice_tri_surface_to_loft,
    smooth_chord_counts,
)
from panel.universal_mesher import (
    Geometry3D,
    mesh_geometry_universal, surface_geometry_key,
)
from panel.neural import (
    DEFAULT_SHOCK_MACH_THRESHOLD,
    load_rans_mesh_smoothing_config,
)
from panel.naca6_series import naca64a_coordinates
from panel.p1_lifting_g1 import _quad_flip_bd, make_wing
from panel.p1_symmetry import mirror_faces
from tools.neural.precompute_engine import AeroCaseSpec, file_sha256

ADAPTER_VERSION = "external_adapters_v2"


def naca4_section(code: str, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed-TE NACA 4-digit upper and lower z/c evaluated at chord fractions ``xi in [0, 1]``.

    Symmetric airfoils use the exact closed-TE polynomial directly. Cambered airfoils apply the
    exact perpendicular-to-camberline thickness offset ``(x_c ∓ y_t sin θ, y_c ± y_t cos θ)``
    before interpolating back onto ``xi`` along each strictly monotonic surface branch.
    """
    s = str(code).strip().zfill(4)
    m = int(s[0]) / 100.0
    p = int(s[1]) / 10.0
    t = int(s[2:4]) / 100.0
    x = np.clip(np.asarray(xi, dtype=np.float64), 0.0, 1.0)
    at_end = (x <= 1e-12) | (x >= 1.0 - 1e-12)
    if m <= 0.0 or p <= 0.0:
        yt = 5.0 * t * (
            0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4
        )
        yt = np.where(at_end, 0.0, yt)
        return yt.copy(), -yt.copy()

    # Exact perpendicular offset on a dense cosine-clustered camberline parameter grid.
    tau = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, 4097, dtype=np.float64)))
    yt_p = 5.0 * t * (
        0.2969 * np.sqrt(tau) - 0.1260 * tau - 0.3516 * tau**2 + 0.2843 * tau**3 - 0.1036 * tau**4
    )
    yc_p = np.where(
        tau < p,
        m / (p * p) * (2.0 * p * tau - tau * tau),
        m / ((1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * tau - tau * tau),
    )
    dyc_p = np.where(
        tau < p,
        2.0 * m / (p * p) * (p - tau),
        2.0 * m / ((1.0 - p) ** 2) * (p - tau),
    )
    th_p = np.arctan(dyc_p)
    xu_p = tau - yt_p * np.sin(th_p)
    zu_p = yc_p + yt_p * np.cos(th_p)
    xl_p = tau + yt_p * np.sin(th_p)
    zl_p = yc_p - yt_p * np.cos(th_p)
    xu_p[0] = xl_p[0] = 0.0
    zu_p[0] = zl_p[0] = 0.0
    xu_p[-1] = xl_p[-1] = 1.0
    zu_p[-1] = zl_p[-1] = 0.0

    iu0 = int(np.argmin(xu_p))
    il0 = int(np.argmin(xl_p))
    xu_m, zu_m = xu_p[iu0:], zu_p[iu0:]
    xl_m, zl_m = xl_p[il0:], zl_p[il0:]
    if not (np.all(np.diff(xu_m) > 0.0) and np.all(np.diff(xl_m) > 0.0)):
        raise ValueError(f"Non-monotonic NACA {s} surface abscissae after perpendicular offset")

    zu = np.where(at_end, 0.0, np.interp(x, xu_m, zu_m))
    zl = np.where(at_end, 0.0, np.interp(x, xl_m, zl_m))
    return zu, zl


def mirror_half_to_full(
    xyz_half: np.ndarray,
    faces_half: np.ndarray,
    *,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror a +y half-wing mesh (root vertices on y=0) into a closed mirror-symmetric full wall."""
    xyz_h = np.asarray(xyz_half, dtype=np.float64).copy()
    f_h = np.asarray(faces_half, dtype=np.int64)
    n_h = len(xyz_h)
    on_sym = np.abs(xyz_h[:, 1]) <= tol
    xyz_h[on_sym, 1] = 0.0

    partner = np.empty(n_h, dtype=np.int64)
    extra_pts: list[list[float]] = []
    nxt = n_h
    for i in range(n_h):
        if on_sym[i]:
            partner[i] = i
        else:
            partner[i] = nxt
            extra_pts.append([float(xyz_h[i, 0]), float(-xyz_h[i, 1]), float(xyz_h[i, 2])])
            nxt += 1
    xyz_full = np.vstack([xyz_h, np.asarray(extra_pts, dtype=np.float64)]) if extra_pts else xyz_h
    f_left = partner[f_h[:, ::-1]]
    return xyz_full, np.vstack([f_h, f_left])


def loft_symmetric_wing(
    y_stations: np.ndarray,
    x_u: np.ndarray,
    z_u: np.ndarray,
    x_l: np.ndarray,
    z_l: np.ndarray,
    *,
    cap_panels: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight, outward-wound, mirror-symmetric, sharp-TE full-span wing from +y sections.

    Args:
        y_stations: ``[ns+1]`` monotonically increasing spanwise locations starting at ``0.0``.
        x_u, z_u, x_l, z_l: ``[ns+1, nc+1]`` chordwise upper/lower curves from LE (``0``) to TE (``nc``).
        cap_panels: Even integer >= 2 for the semicircular revolved tip cap.
    """
    y_arr = np.asarray(y_stations, dtype=np.float64)
    xu = np.asarray(x_u, dtype=np.float64)
    zu = np.asarray(z_u, dtype=np.float64)
    xl = np.asarray(x_l, dtype=np.float64)
    zl = np.asarray(z_l, dtype=np.float64)
    if abs(float(y_arr[0])) > 1e-12 or np.any(np.diff(y_arr) <= 0.0):
        raise ValueError("y_stations must start at 0.0 and increase strictly")
    if cap_panels < 2 or cap_panels % 2 != 0:
        raise ValueError("cap_panels must be an even integer >= 2")

    ns = len(y_arr) - 1
    nc = xu.shape[1] - 1
    verts: list[list[float]] = []
    ids: dict[tuple[int, int, int], int] = {}

    def add_v(i: int, j: int, bank: int) -> int:
        tag = (i, j, 0) if i in (0, nc) else (i, j, bank)
        if tag not in ids:
            ids[tag] = len(verts)
            if i in (0, nc):
                xv = 0.5 * (float(xu[j, i]) + float(xl[j, i]))
                zv = 0.5 * (float(zu[j, i]) + float(zl[j, i]))
            elif bank == 1:
                xv, zv = float(xu[j, i]), float(zu[j, i])
            else:
                xv, zv = float(xl[j, i]), float(zl[j, i])
            verts.append([xv, float(y_arr[j]), zv])
        return ids[tag]

    up = np.array([[add_v(i, j, 1) for j in range(ns + 1)] for i in range(nc + 1)], dtype=int)
    lo = np.array([[add_v(i, j, -1) for j in range(ns + 1)] for i in range(nc + 1)], dtype=int)

    half_cap = cap_panels // 2
    grid = np.empty((nc + 1, cap_panels + 1), dtype=int)
    grid[0, :] = up[0, ns]
    grid[nc, :] = up[nc, ns]
    grid[1:-1, 0] = up[1:-1, ns]
    grid[1:-1, cap_panels] = lo[1:-1, ns]
    for i in range(1, nc):
        pu = verts[int(up[i, ns])]
        pl = verts[int(lo[i, ns])]
        xi = 0.5 * (pu[0] + pl[0])
        yi = float(y_arr[ns])
        zm = 0.5 * (pu[2] + pl[2])
        ri = max(0.5 * (pu[2] - pl[2]), 1e-6)
        for k in range(1, cap_panels):
            th = math.pi * k / cap_panels
            st = 1.0 if k == half_cap else math.sin(th)
            ct = 0.0 if k == half_cap else math.cos(th)
            grid[i, k] = len(verts)
            verts.append([xi, yi + ri * st, zm + ri * ct])

    xyz_h = np.asarray(verts, dtype=np.float64)
    flip = _quad_flip_bd(xyz_h, up[:-1, :-1], up[1:, :-1], up[1:, 1:], up[:-1, 1:], tie_bd=False)
    faces_h: list[tuple[int, int, int]] = []
    for side, g in ((1, up), (-1, lo)):
        for i in range(nc):
            for j in range(ns):
                a, b, c, d = int(g[i, j]), int(g[i + 1, j]), int(g[i + 1, j + 1]), int(g[i, j + 1])
                pair = ((a, b, d), (b, c, d)) if flip[i, j] else ((a, b, c), (a, c, d))
                if side == -1:
                    pair = tuple((p[2], p[1], p[0]) for p in pair)
                faces_h.extend(pair)

    for b in range(cap_panels):
        faces_h.append((int(grid[1, b + 1]), int(grid[0, 0]), int(grid[1, b])))
    for i in range(1, nc - 1):
        for b in range(cap_panels):
            a, bv, cv, dv = int(grid[i, b]), int(grid[i + 1, b]), int(grid[i + 1, b + 1]), int(grid[i, b + 1])
            faces_h.extend(((a, bv, cv), (a, cv, dv)))
    for b in range(cap_panels):
        faces_h.append((int(grid[nc - 1, b]), int(grid[nc, 0]), int(grid[nc - 1, b + 1])))

    return mirror_half_to_full(xyz_h, np.asarray(faces_h, dtype=np.int64))


def map_taps_to_faces(
    tap_coords: np.ndarray,
    tap_side: np.ndarray,
    tap_cp: np.ndarray,
    xyz: np.ndarray,
    faces: np.ndarray,
    *,
    k: int | None = None,
    use_xy_only: bool = False,
    normal_z_thresh: float | None = None,
    max_dist: float | None = None,
    eps: float | None = None,
) -> dict[str, np.ndarray]:
    """Map real sparse pressure taps onto K nearest same-side DPanel faces with IDW weights.

    Args:
        tap_coords: ``[M, 3]`` (or ``[M, 2]`` when ``use_xy_only=True``) tap positions.
        tap_side: ``[M]`` surface bank indicator (``+1`` upper ``n_z > thresh``, ``-1`` lower ``n_z < -thresh``).
        tap_cp: ``[M]`` measured/CFD pressure coefficients.
        xyz, faces: Compacted DPanel surface mesh.
        max_dist: Optional maximum nearest-face distance; taps farther away (e.g. beyond a clipped
            wingtip) are masked out (``tap_mask=False``) instead of snapping to boundary faces.
    """
    tcfg = load_rans_mesh_smoothing_config().taps
    k = tcfg.k_nearest if k is None else int(k)
    normal_z_thresh = tcfg.normal_z_thresh if normal_z_thresh is None else float(normal_z_thresh)
    eps = tcfg.idw_eps if eps is None else float(eps)
    pts = np.asarray(tap_coords, dtype=np.float64)
    side = np.asarray(tap_side, dtype=np.int64).reshape(-1)
    cp = np.asarray(tap_cp, dtype=np.float64).reshape(-1)
    m = len(cp)
    if m == 0:
        return {
            "tap_face_idx": np.zeros((0, k), dtype=np.int64),
            "tap_weights": np.zeros((0, k), dtype=np.float32),
            "tap_cp": np.zeros((0,), dtype=np.float32),
            "tap_mask": np.zeros((0,), dtype=bool),
        }

    tris = xyz[faces]
    ctrs = tris.mean(axis=1)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrms = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-30)

    # Fold any negative-y taps onto +y when mapping onto a y >= 0 half-model mesh
    scale_m = max(float(np.ptp(tris.reshape(-1, 3), axis=0).max()), 1e-6)
    mesh_is_half = bool(len(ctrs) > 0 and float(ctrs[:, 1].min()) >= -1e-4 * scale_m)
    if mesh_is_half and pts.shape[1] >= 2 and np.any(pts[:, 1] < 0.0):
        pts = pts.copy()
        pts[:, 1] = np.abs(pts[:, 1])

    dim = 2 if use_xy_only else 3
    q_pts = pts[:, :dim]
    f_pts = ctrs[:, :dim]

    up_faces = np.where(nrms[:, 2] > normal_z_thresh)[0]
    lo_faces = np.where(nrms[:, 2] < -normal_z_thresh)[0]
    all_faces = np.arange(len(faces), dtype=np.int64)

    tap_idx = np.zeros((m, k), dtype=np.int64)
    tap_w = np.zeros((m, k), dtype=np.float32)
    tap_m = np.isfinite(cp) & np.all(np.isfinite(q_pts), axis=1)

    for s_val, pool in ((1, up_faces), (-1, lo_faces), (0, all_faces)):
        sel = np.where((side == s_val) & tap_m)[0]
        if len(sel) == 0:
            continue
        use_pool = pool if len(pool) >= k else all_faces
        k_eff = min(k, len(use_pool))
        tree = cKDTree(f_pts[use_pool])
        dists, nn = tree.query(q_pts[sel], k=k_eff)
        if k_eff == 1:
            dists = dists[:, None]
            nn = nn[:, None]
        if max_dist is not None:
            too_far = dists[:, 0] > float(max_dist)
            if np.any(too_far):
                tap_m[sel[too_far]] = False
            keep_local = ~too_far
            sel = sel[keep_local]
            dists = dists[keep_local]
            nn = nn[keep_local]
            if len(sel) == 0:
                continue
        inv_d = 1.0 / np.maximum(dists, eps)
        w = inv_d / np.sum(inv_d, axis=1, keepdims=True)
        tap_idx[sel, :k_eff] = use_pool[nn]
        tap_w[sel, :k_eff] = w.astype(np.float32)

    cp_clean = np.where(tap_m, cp, 0.0).astype(np.float32)
    return {
        "tap_face_idx": tap_idx,
        "tap_weights": tap_w,
        "tap_cp": cp_clean,
        "tap_mask": tap_m.astype(bool),
    }


def _stable_bytes_hash16(*chunks: bytes) -> str:
    h = hashlib.sha256()
    for ch in chunks:
        h.update(ch)
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# 1. OptiWing3D (Cashen/optiwing3d_engibench): High-subsonic + real H_tap
# ---------------------------------------------------------------------------

# CAD wing half-span of Cashen/optiwing3d_engibench (S_ref = 5.0 m^2, c = 1.0 m -> b/2 = 2.5 m).
OPTIWING3D_CAD_HALF_SPAN = 2.5


def apply_optiwing3d_te_shifts(coords_9x192x2: np.ndarray, te_shifts_9: np.ndarray) -> np.ndarray:
    """Restore true 3D ADflow airfoil slice z-coordinates using upstream ``te_shifts``."""
    co = np.asarray(coords_9x192x2, dtype=np.float64)
    te = np.asarray(te_shifts_9, dtype=np.float64)
    if co.ndim != 3 or co.shape[1:] != (192, 2):
        raise ValueError(f"Expected OptiWing3D coords shape [S, 192, 2], got {co.shape}")
    if te.shape != (co.shape[0],):
        raise ValueError(f"Expected OptiWing3D te_shifts shape {(co.shape[0],)}, got {te.shape}")
    if not (np.all(np.isfinite(co)) and np.all(np.isfinite(te))):
        raise ValueError("Non-finite OptiWing3D coords or te_shifts")
    out = co.copy()
    out[:, :, 1] += te[:, None]
    return out


def _build_optiwing3d_mesh(
    coords_9x192x2: np.ndarray,
    span_stations_9: np.ndarray,
    te_shifts_9: np.ndarray,
    *,
    half_span: float | None = None,
    target_faces: int | None = None,
    chord: int | None = None,
    span: int | None = None,
    min_half_thickness: float | None = None,
    nc: int | None = None,
    ns_half: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Mesh watertight symmetric sharp-TE 3D wing via geometry-driven Gmsh 5 ``mesh_sections_universal``."""
    sm = load_rans_mesh_smoothing_config().surface_meshing
    b_half = OPTIWING3D_CAD_HALF_SPAN if half_span is None else float(half_span)
    co = np.asarray(coords_9x192x2, dtype=np.float64)
    c_mean = max(float(np.mean(np.ptp(co[:, :, 0], axis=1))), 1e-6) if co.ndim == 3 and len(co) else 1.0
    eff_c = nc if nc is not None else chord
    eff_s = ns_half if ns_half is not None else span
    if target_faces is not None:
        eff_tf: int | None = int(target_faces)
    elif eff_c is not None or eff_s is not None:
        nc_i = int(eff_c or 18)
        ns_iso = math.ceil(nc_i * (b_half / c_mean) / max(float(sm.span_anisotropy_max), 1.0))
        ns_i = max(int(eff_s or 18), ns_iso)
        eff_tf = min(4000, max(640, 4 * nc_i * ns_i))
    else:
        eff_tf = None
    min_ht = sm.min_half_thickness_ratio if min_half_thickness is None else float(min_half_thickness)

    return mesh_geometry_universal(
        optiwing3d_geometry(coords_9x192x2, span_stations_9, te_shifts_9, half_span=half_span),
        target_faces=eff_tf,
        min_half_thickness_ratio=min_ht,
    )


def optiwing3d_geometry(
    coords_9x192x2: np.ndarray,
    span_stations_9: np.ndarray,
    te_shifts_9: np.ndarray,
    *,
    half_span: float | None = None,
) -> Geometry3D:
    b_half = OPTIWING3D_CAD_HALF_SPAN if half_span is None else float(half_span)
    co_3d = apply_optiwing3d_te_shifts(coords_9x192x2, te_shifts_9)
    ys = np.asarray(span_stations_9, dtype=np.float64)
    if ys.shape != (co_3d.shape[0],) or not np.all(np.isfinite(ys)):
        raise ValueError(f"Invalid OptiWing3D span_stations shape/values: {ys.shape}")
    if ys[0] <= 0.0 or np.any(np.diff(ys) <= 0.0) or b_half <= ys[-1]:
        raise ValueError(f"Expected 0 < span_stations strictly increasing < half_span ({b_half}), got {ys}")

    # Preserve exact ADflow upper (95->0) and lower (96->191) curves without np.interp
    # so FFD-sheared nose wraparound stations remain geometrically exact, while dropping
    # consecutive duplicate / collinear vertical blunt-TE corner seam nodes (x == x_TE)
    # that would otherwise yield zero-area tip-cap end triangles at x = 1.0.
    up_raw = co_3d[:, 95::-1, :]  # [S, 96, 2], LE (0) -> TE midpoint (95)
    lo_raw = co_3d[:, 96:, :]     # [S, 96, 2], LE (0) -> TE midpoint (95)
    keep = np.ones(up_raw.shape[1], dtype=bool)
    for k in range(1, up_raw.shape[1] - 1):
        du = float(np.min(np.linalg.norm(up_raw[:, k, :] - up_raw[:, k - 1, :], axis=1)))
        dl = float(np.min(np.linalg.norm(lo_raw[:, k, :] - lo_raw[:, k - 1, :], axis=1)))
        dxu_te = float(np.max(np.abs(up_raw[:, k, 0] - up_raw[:, -1, 0])))
        dxl_te = float(np.max(np.abs(lo_raw[:, k, 0] - lo_raw[:, -1, 0])))
        if du <= 1e-11 or dl <= 1e-11 or dxu_te <= 1e-11 or dxl_te <= 1e-11:
            keep[k] = False
    xu_9 = up_raw[:, keep, 0]
    zu_9 = up_raw[:, keep, 1]
    xl_9 = lo_raw[:, keep, 0]
    zl_9 = lo_raw[:, keep, 1]

    y_grid = np.concatenate(([0.0], ys, [float(b_half)]))
    xu_all = np.vstack([xu_9[:1], xu_9, xu_9[-1:]])
    zu_all = np.vstack([zu_9[:1], zu_9, zu_9[-1:]])
    xl_all = np.vstack([xl_9[:1], xl_9, xl_9[-1:]])
    zl_all = np.vstack([zl_9[:1], zl_9, zl_9[-1:]])
    return Geometry3D.from_sections(y_grid, xu_all, zu_all, xl_all, zl_all)


def _optiwing3d_tap_arrays(
    coords_9x192x2: np.ndarray,
    span_stations_9: np.ndarray,
    cp_9x192: np.ndarray,
    te_shifts_9: np.ndarray,
    *,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract real interior upper/lower ADflow pressure taps on true 3D shifted coordinates."""
    co = apply_optiwing3d_te_shifts(coords_9x192x2, te_shifts_9)
    ys = np.asarray(span_stations_9, dtype=np.float64)
    cp = np.asarray(cp_9x192, dtype=np.float64)
    u_idx = np.arange(3, 94, max(1, int(stride)), dtype=int)
    l_idx = np.arange(97, 188, max(1, int(stride)), dtype=int)
    pts_list, side_list, cp_list = [], [], []
    for s in range(len(ys)):
        y_val = float(ys[s])
        pu = np.column_stack([co[s, u_idx, 0], np.full(len(u_idx), y_val), co[s, u_idx, 1]])
        pl = np.column_stack([co[s, l_idx, 0], np.full(len(l_idx), y_val), co[s, l_idx, 1]])
        pts_list.extend((pu, pl))
        side_list.extend((np.ones(len(u_idx), dtype=np.int64), -np.ones(len(l_idx), dtype=np.int64)))
        cp_list.extend((cp[s, u_idx], cp[s, l_idx]))
    return np.vstack(pts_list), np.concatenate(side_list), np.concatenate(cp_list)


def optiwing3d_split_npz_path(data_root: Path, split: str) -> Path:
    """Resolve the all-Mach OptiWing3D NPZ for ``split`` (fail fast if not prepared)."""
    file_split = "validation" if split == "val" else split
    ready_dir = Path(data_root) / "dpanel_ready"
    all_mach = ready_dir / f"{file_split}_all_mach.npz"
    if all_mach.is_file():
        return all_mach
    raise FileNotFoundError(
        f"Missing all-Mach OptiWing3D NPZ: {all_mach}. "
        f"Run: python -m tools.neural.external_adapters --prepare-optiwing3d {data_root}"
    )


def _local_isentropic_mach_np(cp: np.ndarray, mach: float) -> np.ndarray:
    from panel.compressibility import GAMMA_AIR, static_pressure_ratio

    m = float(mach)
    if m <= 1e-4:
        return np.zeros_like(cp, dtype=np.float64)
    m2 = m * m
    gm1 = GAMMA_AIR - 1.0
    pr = np.maximum(static_pressure_ratio(cp, m), 1e-6)
    ml2 = (2.0 / gm1) * ((1.0 + 0.5 * gm1 * m2) * (pr ** (-gm1 / GAMMA_AIR)) - 1.0)
    return np.sqrt(np.maximum(ml2, 0.0))


def prepare_optiwing3d_ready(data_root: Path) -> dict[str, object]:
    """Convert raw OptiWing3D Parquet splits into all-Mach NPZ files (no freestream M<=0.70 cutoff)."""
    import pyarrow.parquet as pq

    root = Path(data_root)
    raw_dir = root / "data"
    ready_dir = root / "dpanel_ready"
    ready_dir.mkdir(parents=True, exist_ok=True)
    splits_meta: dict[str, object] = {}

    for sp in ("train", "validation", "test"):
        tbl = pq.read_table(raw_dir / f"{sp}.parquet")
        df = tbl.to_pydict()
        n = tbl.num_rows
        bad_sentinel = 0
        nonfinite = 0
        bad_shape = 0
        bad_thermo = 0

        coords_l, cp_l, span_l, te_l, vel_l = [], [], [], [], []
        cn_l, sn_l, ini_l, fin_l = [], [], [], []
        m_l, a_l, re_l, cl_l, cd_l, mx_l, q995_l = [], [], [], [], [], [], []
        seen_states: set[tuple[int, str, float, float]] = set()
        dup_rows = 0

        for i in range(n):
            cl = float(df["cl_val"][i])
            cd = float(df["cd_val"][i])
            ma = float(df["mach"][i])
            re_v = float(df["reynolds"][i])
            al = float(df["alpha"][i])
            if cl <= -9000.0 or cd <= -9000.0:
                bad_sentinel += 1
                continue
            co = np.asarray(df["coords"][i], dtype=np.float64)
            cp = np.asarray(df["coef_pressure"][i], dtype=np.float64)
            tr = np.asarray(df["transforms"][i], dtype=np.float64)
            te = np.asarray(df["te_shifts"][i], dtype=np.float64)
            vx = np.asarray(df["velocity_x"][i], dtype=np.float64)
            vy = np.asarray(df["velocity_y"][i], dtype=np.float64)
            vz = np.asarray(df["velocity_z"][i], dtype=np.float64)
            if co.shape != (9, 192, 2) or cp.shape != (9, 192) or tr.shape != (9,) or te.shape != (9,):
                bad_shape += 1
                continue
            vel = np.stack((vx, vy, vz), axis=-1)
            if not (
                np.isfinite([cl, cd, ma, re_v, al]).all()
                and np.isfinite(co).all()
                and np.isfinite(cp).all()
                and np.isfinite(tr).all()
                and np.isfinite(te).all()
                and np.isfinite(vel).all()
            ):
                nonfinite += 1
                continue
            from panel.compressibility import static_pressure_ratio

            if cd <= 0.0 or (ma > 0.05 and float(np.min(static_pressure_ratio(cp, ma))) <= 0.0):
                bad_thermo += 1
                continue
            ml = _local_isentropic_mach_np(cp, ma)
            mx = float(ml.max())
            q995 = float(np.quantile(ml, 0.995))

            co32 = co.astype(np.float32)
            te32 = te.astype(np.float32)
            state_key = (
                int(df["case_num"][i]),
                _stable_bytes_hash16(co32.tobytes(), te32.tobytes()),
                round(al, 5),
                round(ma, 6),
            )
            if state_key in seen_states:
                dup_rows += 1
            else:
                seen_states.add(state_key)

            coords_l.append(co32)
            cp_l.append(cp.astype(np.float32))
            span_l.append(tr.astype(np.float32))
            te_l.append(te32)
            vel_l.append(vel.astype(np.float32))
            cn_l.append(int(df["case_num"][i]))
            sn_l.append(int(df["slice_num"][i]))
            ini_l.append(int(df["initial"][i]))
            fin_l.append(int(df["final"][i]))
            m_l.append(ma)
            a_l.append(al)
            re_l.append(re_v)
            cl_l.append(cl)
            cd_l.append(cd)
            mx_l.append(mx)
            q995_l.append(q995)

        out_path = ready_dir / f"{sp}_all_mach.npz"
        tmp_path = ready_dir / f"{sp}_all_mach.{os.getpid()}.tmp.npz"
        m_arr = np.asarray(m_l, dtype=np.float32)
        mx_arr = np.asarray(mx_l, dtype=np.float32)
        q_arr = np.asarray(q995_l, dtype=np.float32)
        np.savez(
            tmp_path,
            coords=np.asarray(coords_l, dtype=np.float32),
            coef_pressure=np.asarray(cp_l, dtype=np.float32),
            span_stations=np.asarray(span_l, dtype=np.float32),
            te_shifts=np.asarray(te_l, dtype=np.float32),
            vel_xyz=np.asarray(vel_l, dtype=np.float32),
            case_num=np.asarray(cn_l, dtype=np.int32),
            slice_num=np.asarray(sn_l, dtype=np.int32),
            initial=np.asarray(ini_l, dtype=np.int8),
            final=np.asarray(fin_l, dtype=np.int8),
            mach=m_arr,
            alpha_deg=np.asarray(a_l, dtype=np.float32),
            reynolds=np.asarray(re_l, dtype=np.float32),
            cl_val=np.asarray(cl_l, dtype=np.float32),
            cd_val_raw=np.asarray(cd_l, dtype=np.float32),
            max_local_mach=mx_arr,
            q995_local_mach=q_arr,
        )
        os.replace(tmp_path, out_path)
        splits_meta[sp] = {
            "file": out_path.name,
            "size_mb": round(out_path.stat().st_size / 1e6, 2),
            "raw_rows": int(n),
            "bad_sentinel": int(bad_sentinel),
            "nonfinite": int(nonfinite),
            "bad_shape": int(bad_shape),
            "bad_thermo": int(bad_thermo),
            "kept_all_mach": int(len(m_arr)),
            "unique_cases": int(len(set(cn_l))),
            "rows_mach_gt_070": int((m_arr > 0.70).sum()),
            "shock_free_max_lt_098": int((mx_arr < DEFAULT_SHOCK_MACH_THRESHOLD).sum()),
            "shock_free_q995_lt_098": int((q_arr < DEFAULT_SHOCK_MACH_THRESHOLD).sum()),
            "shock_free_max_lt_098_mach_gt_070": int(((m_arr > 0.70) & (mx_arr < DEFAULT_SHOCK_MACH_THRESHOLD)).sum()),
            "shock_free_max_lt_095": int((mx_arr < 0.95).sum()),
            "mach_range": [float(m_arr.min()), float(m_arr.max())] if len(m_arr) else [0.0, 0.0],
            "alpha_range": [float(np.min(a_l)), float(np.max(a_l))] if a_l else [0.0, 0.0],
            "re_range": [float(np.min(re_l)), float(np.max(re_l))] if re_l else [0.0, 0.0],
            "cl_range": [float(np.min(cl_l)), float(np.max(cl_l))] if cl_l else [0.0, 0.0],
            "cd_raw_range": [float(np.min(cd_l)), float(np.max(cd_l))] if cd_l else [0.0, 0.0],
            "dedup_unique_states": int(len(seen_states)),
            "duplicate_rows": int(dup_rows),
            "cd_dimless_range": [float(np.min(cd_l) * 0.01), float(np.max(cd_l) * 0.01)] if cd_l else [0.0, 0.0],
        }

    manifest_path = ready_dir / "manifest.json"
    prev = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    manifest = {
        "schema": "dpanel_optiwing3d_ready_v2",
        "source": "Cashen/optiwing3d_engibench",
        "split_key": "case_num",
        "mach_filter": None,
        "local_mach_threshold": float(DEFAULT_SHOCK_MACH_THRESHOLD),
        "splits": splits_meta,
        "verified_units": prev.get("verified_units", {}),
    }
    tmp_m = ready_dir / f"manifest.{os.getpid()}.tmp.json"
    tmp_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_m, manifest_path)
    return manifest


def build_optiwing3d_specs(
    data_root: Path,
    split: str,
    *,
    half_span: float | None = None,
    nc: int | None = None,
    ns_half: int | None = None,
    cap_panels: int | None = None,
    tap_stride: int | None = None,
    tap_k: int | None = None,
    deduplicate: bool = True,
    max_cases: int = 0,
) -> tuple[list[AeroCaseSpec], dict[str, object]]:
    """Build ``AeroCaseSpec`` items for OptiWing3D (all freestream Mach; shock gate applied via local Mach)."""
    rcfg = load_rans_mesh_smoothing_config()
    sm = rcfg.surface_meshing
    tcfg = rcfg.taps
    half_span = OPTIWING3D_CAD_HALF_SPAN if half_span is None else float(half_span)
    del cap_panels
    tap_stride = tcfg.section_tap_stride if tap_stride is None else int(tap_stride)
    tap_k = tcfg.k_nearest if tap_k is None else int(tap_k)
    npz_path = optiwing3d_split_npz_path(data_root, split)
    if not npz_path.exists():
        raise FileNotFoundError(f"OptiWing3D NPZ not found: {npz_path}")

    npz = np.load(npz_path, allow_pickle=True)
    coords = np.asarray(npz["coords"], dtype=np.float32)
    cp_all = np.asarray(npz["coef_pressure"], dtype=np.float32)
    spans = np.asarray(npz["span_stations"], dtype=np.float32)
    te_all = np.asarray(npz["te_shifts"], dtype=np.float32)
    case_nums = np.asarray(npz["case_num"], dtype=np.int64)
    slice_nums = np.asarray(npz["slice_num"], dtype=np.int64)
    initials = np.asarray(npz["initial"], dtype=np.int8)
    finals = np.asarray(npz["final"], dtype=np.int8)
    machs = np.asarray(npz["mach"], dtype=np.float64)
    alphas = np.asarray(npz["alpha_deg"], dtype=np.float64)
    reynolds = np.asarray(npz["reynolds"], dtype=np.float64)
    cl_vals = np.asarray(npz["cl_val"], dtype=np.float64)
    cd_vals = np.asarray(npz["cd_val_raw"], dtype=np.float64) * 0.01
    max_loc_m = np.asarray(npz["max_local_mach"], dtype=np.float64)
    q995_loc_m = np.asarray(npz["q995_local_mach"], dtype=np.float64)

    seen_states: set[tuple[int, str, float, float]] = set()
    specs: list[AeroCaseSpec] = []
    n_dups = 0
    for i in range(len(case_nums)):
        c_arr = coords[i]
        s_arr = spans[i]
        t_arr = te_all[i]
        cp_arr = cp_all[i]
        c_hash = _stable_bytes_hash16(c_arr.tobytes(), t_arr.tobytes())
        state_key = (int(case_nums[i]), c_hash, round(float(alphas[i]), 5), round(float(machs[i]), 6))
        if deduplicate:
            if state_key in seen_states:
                n_dups += 1
                continue
            seen_states.add(state_key)

        cn_i = int(case_nums[i])
        sn_i = int(slice_nums[i])
        # Unique per distinct lofted airfoil shape; case_num stored in meta["geom_entity"] for trajectory isolation.
        gname = f"ow3d_c{cn_i:04d}_s{sn_i:03d}_{c_hash[:6]}"
        cname = f"ow3d_{split}_c{cn_i:04d}_s{sn_i:03d}_r{i:04d}"
        tap_hash = _stable_bytes_hash16(c_arr.tobytes(), t_arr.tobytes(), cp_arr.tobytes())

        def _make_mesh_loader(ca=c_arr, sa=s_arr, ta=t_arr):
            return lambda: _build_optiwing3d_mesh(
                ca, sa, ta, half_span=half_span, nc=nc, ns_half=ns_half
            )

        def _make_tap_loader(ca=c_arr, sa=s_arr, cpa=cp_arr, ta=t_arr):
            def _load(xyz: np.ndarray, faces: np.ndarray) -> dict[str, np.ndarray]:
                t_pts, t_side, t_cp = _optiwing3d_tap_arrays(ca, sa, cpa, ta, stride=tap_stride)
                return map_taps_to_faces(t_pts, t_side, t_cp, xyz, faces, k=tap_k, use_xy_only=False)

            return _load

        specs.append(
            AeroCaseSpec(
                dataset="optiwing3d",
                split=split,
                case_name=cname,
                geom_name=gname,
                alpha_deg=float(alphas[i]),
                mach=float(machs[i]),
                reynolds=float(reynolds[i]),
                ref_area=float(2.0 * half_span * 1.0),
                ref_chord=1.0,
                ref_point=(0.25, 0.0, 0.0),
                symmetry=True,
                loads_rans=(float(cl_vals[i]), float(cd_vals[i]), 0.0),
                integral_mask=(True, True, False),
                mesh_loader=_make_mesh_loader(),
                tap_loader=_make_tap_loader(),
                tap_content_hash=tap_hash,
                extra_meta={
                    "geom_entity": f"ow3d_case_{cn_i:04d}",
                    "shape_key": _stable_bytes_hash16(ADAPTER_VERSION.encode("utf-8"), c_arr.tobytes(), t_arr.tobytes(), s_arr.tobytes()),
                    "case_num": cn_i,
                    "slice_num": sn_i,
                    "initial": int(initials[i]),
                    "final": int(finals[i]),
                    "max_local_mach": float(max_loc_m[i]),
                    "q995_local_mach": float(q995_loc_m[i]),
                    "shock_free_max098": bool(max_loc_m[i] < DEFAULT_SHOCK_MACH_THRESHOLD),
                    "shock_free_q995": bool(q995_loc_m[i] < DEFAULT_SHOCK_MACH_THRESHOLD),
                },
            )
        )
        if max_cases > 0 and len(specs) >= max_cases:
            break

    dataset_config: dict[str, object] = {
        "adapter": ADAPTER_VERSION,
        "dataset": "optiwing3d",
        "half_span": round(float(half_span), 6),
        "mesher_version": sm.mesher_version,
        "meshing_fp": rcfg.meshing_fingerprint(),
        "tap_stride": int(tap_stride),
        "tap_k": int(tap_k),
        "deduplicate": bool(deduplicate),
        "source_manifest_sha16": file_sha256(Path(data_root) / "dpanel_ready" / "manifest.json")[:16],
    }
    print(
        f"[adapter:optiwing3d:{split}] specs={len(specs)} (dropped_dups={n_dups}, "
        f"shock_free_max098={sum(1 for s in specs if s.extra_meta['shock_free_max098'])})",
        flush=True,
    )
    return specs, dataset_config


# ---------------------------------------------------------------------------
# 2. MF-VortexNet (yiren6/MF-VortexNet): Pure Delta Wings + exact XBAR + H_tap
# ---------------------------------------------------------------------------

def _build_delta_wing_mesh(
    sweep_deg: float,
    naca: str,
    c_root: float,
    b_half: float,
    *,
    target_faces: int | None = None,
    chord: int | None = None,
    span: int | None = None,
    tip_clip: float | None = None,
    nc: int | None = None,
    ns_half: int | None = None,
    **_: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Mesh a closed mirror-symmetric sharp-TE NACA 4-digit delta wing via pure-geometry Gmsh 5."""
    sm = load_rans_mesh_smoothing_config().surface_meshing
    c_mean = max(0.5 * float(c_root), 1e-6)
    eff_c = nc if nc is not None else chord
    eff_s = ns_half if ns_half is not None else span
    if target_faces is not None:
        eff_tf: int | None = int(target_faces)
    elif eff_c is not None or eff_s is not None:
        nc_i = int(eff_c or 18)
        ns_iso = math.ceil(nc_i * (float(b_half) / c_mean) / max(float(sm.span_anisotropy_max), 1.0))
        ns_i = max(int(eff_s or 18), ns_iso)
        eff_tf = min(4000, max(640, 4 * nc_i * ns_i))
    else:
        eff_tf = None

    return mesh_geometry_universal(
        delta_wing_geometry(sweep_deg, naca, c_root, b_half),
        target_faces=eff_tf,
    )


def delta_wing_geometry(sweep_deg: float, naca: str, c_root: float, b_half: float) -> Geometry3D:
    tan_sw = math.tan(math.radians(float(sweep_deg)))
    cr = float(c_root)
    y_end = float(b_half)  # tip_clip is a legacy tap-selection option only
    y_probe = np.linspace(0.0, y_end, 201)
    x_le_p = y_probe * tan_sw
    x_te_p = np.full_like(y_probe, cr)
    return Geometry3D.from_planform(y_probe, x_le_p, x_te_p, lambda u: naca4_section(naca, u))


def _mf_vortexnet_pkl_meta(data_root: Path) -> dict[tuple[str, str], dict[str, float]]:
    """Read exact per-geometry (XBAR, c_root, b_half, s_full) from portable PKLs."""
    portable_dir = Path(data_root) / "portable"
    meta: dict[tuple[str, str], dict[str, float]] = {}
    for pkl_path in sorted(portable_dir.glob("*.pkl")):
        with pkl_path.open("rb") as fh:
            obj = pickle.load(fh)
        sw = int(obj["geometry"]["sweep_deg"])
        naca = str(obj["geometry"]["naca"])
        split = "val" if "validation" in pkl_path.name else "train"
        gid = f"delta_sw{sw}_naca{naca}"
        vd = obj["vlm_vd"]
        c_root = float(np.max(vd["X"]))
        b_half = float(np.max(vd["Y"]))
        s_full = float(np.sum(vd["wing_areas"]))
        xbar = float(np.mean(vd["XBAR"]))
        meta[(split, gid)] = {
            "xbar": xbar,
            "c_root": c_root,
            "b_half": b_half,
            "s_full": s_full,
            "c_ref": (2.0 / 3.0) * c_root,
        }
    return meta


def build_mf_vortexnet_specs(
    data_root: Path,
    split: str,
    *,
    chord: int | None = None,
    span: int | None = None,
    clustering: float | None = None,
    taper_bias: float | None = None,
    tip_clip: float | None = None,
    max_count_step: int | None = None,
    tap_y_clip_frac: float | None = None,
    tap_k: int | None = None,
    max_cases: int = 0,
) -> tuple[list[AeroCaseSpec], dict[str, object]]:
    """Build ``AeroCaseSpec`` items for MF-VortexNet delta wings (exact per-geom XBAR + H_tap Cp)."""
    rcfg = load_rans_mesh_smoothing_config()
    sm = rcfg.surface_meshing
    tcfg = rcfg.taps
    del clustering, taper_bias, max_count_step
    eff_tc = 1.0 if tip_clip is None else float(tip_clip)
    tap_y_clip_frac = tcfg.tip_margin_frac if tap_y_clip_frac is None else float(tap_y_clip_frac)
    tap_k = tcfg.k_nearest if tap_k is None else int(tap_k)

    ready_dir = Path(data_root) / "dpanel_ready"
    manifest_path = ready_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if split not in manifest["splits"]:
        raise ValueError(f"MF-VortexNet has no split {split!r}; available={list(manifest['splits'])}")

    pkl_meta = _mf_vortexnet_pkl_meta(data_root)
    specs: list[AeroCaseSpec] = []
    for entry in manifest["splits"][split]:
        gid = str(entry["geom_id"])
        sw = int(entry["sweep_deg"])
        naca = str(entry["naca"])
        npz_path = ready_dir / str(entry["file"])
        d = np.load(npz_path, allow_pickle=True)

        gm = pkl_meta.get((split, gid))
        if gm is None:
            raise RuntimeError(f"Missing portable PKL metadata (XBAR/c_root/b_half) for {(split, gid)}")

        xc = np.asarray(d["xc"], dtype=np.float64)
        yc = np.asarray(d["yc"], dtype=np.float64)
        alphas = np.asarray(d["alpha_deg"], dtype=np.float64)
        machs = np.asarray(d["mach"], dtype=np.float64)
        reynolds = np.asarray(d["reynolds"], dtype=np.float64)
        loads_cfd = np.asarray(d["loads_cfd"], dtype=np.float64)
        cp_u = np.asarray(d["cp_upper"], dtype=np.float32)
        cp_l = np.asarray(d["cp_lower"], dtype=np.float32)

        # Keep strictly interior +y CFD Cp ports inside the clipped wingtip so cosine-clustered
        # tip taps (yc > tip_clip * b_half) never snap onto the clipped tip-cap corner singularity.
        y_tap_max = float(tap_y_clip_frac) * float(eff_tc) * float(gm["b_half"])
        pos = (yc > 0.0) & (yc <= y_tap_max)
        xy_pos = np.column_stack([xc[pos], yc[pos]])
        tap_xy = np.vstack([xy_pos, xy_pos])
        tap_side = np.concatenate([np.ones(len(xy_pos), dtype=np.int64), -np.ones(len(xy_pos), dtype=np.int64)])
        tap_max_dist = float(tcfg.max_dist_chord_frac) * float(gm["c_root"])

        def _make_mesh_loader(s_deg=sw, n_str=naca, cr=gm["c_root"], bh=gm["b_half"]):
            return lambda: _build_delta_wing_mesh(
                s_deg,
                n_str,
                cr,
                bh,
                chord=chord,
                span=span,
                tip_clip=tip_clip,
            )

        mesh_loader = _make_mesh_loader()
        gname = f"mfv_{gid}"

        for i in range(len(alphas)):
            cp_pair = np.concatenate([cp_u[i, pos], cp_l[i, pos]]).astype(np.float32)
            tap_hash = _stable_bytes_hash16(tap_xy.tobytes(), cp_pair.tobytes())

            def _make_tap_loader(txy=tap_xy, ts=tap_side, tcp=cp_pair, md=tap_max_dist):
                return lambda xyz, faces: map_taps_to_faces(
                    txy, ts, tcp, xyz, faces, k=tap_k, use_xy_only=True, max_dist=md
                )

            specs.append(
                AeroCaseSpec(
                    dataset="mf_vortexnet",
                    split=split,
                    case_name=f"mfv_{split}_{gid}_c{i:03d}",
                    geom_name=gname,
                    alpha_deg=float(alphas[i]),
                    mach=float(machs[i]),
                    reynolds=float(reynolds[i]),
                    ref_area=float(gm["s_full"]),
                    ref_chord=float(gm["c_ref"]),
                    ref_point=(float(gm["xbar"]), 0.0, 0.0),
                    symmetry=True,
                    loads_rans=(float(loads_cfd[i, 0]), float(loads_cfd[i, 1]), float(loads_cfd[i, 2])),
                    integral_mask=(True, True, True),
                    mesh_loader=mesh_loader,
                    tap_loader=_make_tap_loader(),
                    tap_content_hash=tap_hash,
                    extra_meta={
                        "geom_entity": gname,
                        "sweep_deg": sw,
                        "shape_key": f"{ADAPTER_VERSION}:{sw}:{naca}:{gm['c_root']}:{gm['b_half']}",
                        "naca": naca,
                        "xbar": float(gm["xbar"]),
                    },
                )
            )
            if max_cases > 0 and len(specs) >= max_cases:
                break
        if max_cases > 0 and len(specs) >= max_cases:
            break

    dataset_config: dict[str, object] = {
        "adapter": ADAPTER_VERSION,
        "dataset": "mf_vortexnet",
        "mesher_version": sm.mesher_version,
        "meshing_fp": rcfg.meshing_fingerprint(),
        "tap_y_clip_frac": round(float(tap_y_clip_frac), 6),
        "tap_k": int(tap_k),
        "source_manifest_sha16": file_sha256(manifest_path)[:16],
    }
    print(f"[adapter:mf_vortexnet:{split}] specs={len(specs)}", flush=True)
    return specs, dataset_config


# ---------------------------------------------------------------------------
# 3. Double-Delta (yirens/double-delta-aero): SU2 RANS VTU + 6D Projection
# ---------------------------------------------------------------------------

def read_su2_surface_vtu(path: str | Path) -> dict[str, np.ndarray]:
    """Pure Python + NumPy parser for SU2 binary-appended triangular ``surface_flow.vtu``."""
    raw = Path(path).read_bytes()
    app_idx = raw.find(b"<AppendedData")
    if app_idx < 0:
        raise ValueError(f"Missing <AppendedData> section in VTU: {path}")
    hdr_xml = raw[:app_idx].decode("utf-8", errors="replace") + "</VTKFile>"
    u_idx = raw.find(b"_", app_idx) + 1
    piece = ET.fromstring(hdr_xml).find(".//Piece")
    if piece is None:
        raise ValueError(f"Missing <Piece> element in VTU: {path}")

    tmap = {
        "Float32": np.float32,
        "Float64": np.float64,
        "Int32": np.int32,
        "Int64": np.int64,
        "UInt8": np.uint8,
    }

    def _read_da(parent, name: str | None = None) -> np.ndarray:
        for da in parent.findall("DataArray"):
            if name is None or da.attrib.get("Name") == name:
                off = int(da.attrib["offset"])
                ncomp = int(da.attrib.get("NumberOfComponents", "1"))
                dt = tmap[da.attrib["type"]]
                nbytes = struct.unpack_from("<Q", raw, u_idx + off)[0]
                arr = np.frombuffer(
                    raw, dtype=dt, count=nbytes // np.dtype(dt).itemsize, offset=u_idx + off + 8
                )
                return arr.reshape(-1, ncomp) if ncomp > 1 else arr
        raise KeyError(f"DataArray {name!r} not found in {path}")

    pts = _read_da(piece.find("Points")).astype(np.float64)
    faces = _read_da(piece.find("Cells"), "connectivity").reshape(-1, 3).astype(np.int64)
    cp_v = _read_da(piece.find("PointData"), "Pressure_Coefficient").astype(np.float64)
    cf_v = _read_da(piece.find("PointData"), "Skin_Friction_Coefficient").astype(np.float64)

    tris = pts[faces]
    face_centers = tris.mean(axis=1)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    face_areas = 0.5 * norm
    face_normals = cross / np.maximum(norm[:, None], 1e-30)
    face_cp = cp_v[faces].mean(axis=1)
    face_cf = cf_v[faces].mean(axis=1)
    return {
        "points": pts,
        "faces": faces,
        "cp": cp_v,
        "cf": cf_v,
        "face_centers": face_centers,
        "face_areas": face_areas,
        "face_normals": face_normals,
        "face_cp": face_cp,
        "face_cf": face_cf,
    }


def _surface_budget(target_faces, chord, span, sm):
    if target_faces is not None:
        return int(target_faces)
    if chord is not None or span is not None:
        return max(120, 4 * int(chord or 18) * int(span or 18))
    return int(sm.base_target_faces)


def extract_double_delta_mesh_from_vtu(
    pts: np.ndarray,
    faces: np.ndarray,
    *,
    bw2_frac: float | None = None,
    target_faces: int | None = None,
    chord: int | None = None,
    span: int | None = None,
    tip_clip: float | None = None,
    min_half_thickness_ratio: float | None = None,
    return_meta: bool = False,
    **_: object,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict]:
    """Extract a watertight symmetric Double-Delta wing via unified pure-geometry ``mesh_geometry_universal``.

    ``bw2_frac`` and ``tip_clip`` are ignored for default ``v9`` meshing; planform kinks are
    detected purely from 3D surface coordinates.
    """
    del bw2_frac, tip_clip
    sm = load_rans_mesh_smoothing_config().surface_meshing
    eff_tf = _surface_budget(target_faces, chord, span, sm)
    eff_mht = sm.min_half_thickness_ratio if min_half_thickness_ratio is None else float(min_half_thickness_ratio)
    return mesh_geometry_universal(
        Geometry3D.from_surface(pts, faces), return_meta=bool(return_meta),
        target_faces=eff_tf,
        min_half_thickness_ratio=eff_mht,
    )


def double_delta_mesh_fingerprint(
    *,
    target_faces: int | None = None,
    chord: int | None = None,
    span: int | None = None,
    tip_clip: float | None = None,
    min_half_thickness_ratio: float | None = None,
    **_: object,
) -> tuple[dict[str, object], str]:
    rcfg = load_rans_mesh_smoothing_config()
    sm = rcfg.surface_meshing
    eff_tf = _surface_budget(target_faces, chord, span, sm)
    eff_mht = sm.min_half_thickness_ratio if min_half_thickness_ratio is None else float(min_half_thickness_ratio)
    mesh_cfg: dict[str, object] = {
        "adapter": ADAPTER_VERSION,
        "dataset": "double_delta",
        "loft_mode": sm.mesher_version,
        "meshing_method": sm.engine,
        "meshing_fp": rcfg.meshing_fingerprint(),
        "target_faces": eff_tf,
        "tip_clip": None if tip_clip is None else round(float(tip_clip), 6),
        "min_half_thickness_ratio": round(float(eff_mht), 8),
    }
    mesh_fp = hashlib.sha256(json.dumps(mesh_cfg, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return mesh_cfg, mesh_fp


def _load_or_extract_dd_mesh(
    cache_path: Path,
    vtu_path: Path,
    _legacy_bw2_frac: float | None = None,
    *,
    mesh_fp: str,
    target_faces: int | None = None,
    chord: int | None = None,
    span: int | None = None,
    tip_clip: float | None = None,
    min_half_thickness_ratio: float | None = None,
    return_meta: bool = False,
    **_: object,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict]:
    surf = read_su2_surface_vtu(vtu_path)
    key = surface_geometry_key(surf["points"], surf["faces"])
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as d:
            if str(d.get("mesh_fp", "")) == mesh_fp and str(d.get("source_key", "")) == key:
                result = d["xyz"], d["faces"]
                if return_meta:
                    return *result, {"face_component_id": d["face_component_id"], "source_key": key}
                return result
    xyz, faces, meta = extract_double_delta_mesh_from_vtu(
        surf["points"], surf["faces"], target_faces=target_faces,
        chord=chord, span=span, tip_clip=tip_clip, min_half_thickness_ratio=min_half_thickness_ratio,
        return_meta=True,
    )
    meta["source_key"] = key
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f"{cache_path.stem}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}.npz")
    np.savez_compressed(tmp_path, xyz=xyz.astype(np.float64), faces=faces.astype(np.int64), mesh_fp=mesh_fp,
                        source_key=key, face_component_id=meta["face_component_id"])
    os.replace(tmp_path, cache_path)
    return (xyz, faces, meta) if return_meta else (xyz, faces)


def double_delta_unique_rows(records):
    """Keep the primary wall result for duplicate upstream AOA reruns."""
    rows = {}
    for row in records:
        name = str(row["case_name"])
        old = rows.get(name)
        if old is None or (Path(old["surface_vtu"]).parent.name.endswith("AOA2")
                           and not Path(row["surface_vtu"]).parent.name.endswith("AOA2")):
            rows[name] = row
    return list(rows.values())


def build_double_delta_specs(
    data_root: Path,
    split: str,
    *,
    mesh_cache_dir: Path,
    chord: int | None = None,
    span: int | None = None,
    clustering: float | None = None,
    taper_bias: float | None = None,
    tip_clip: float | None = None,
    min_half_thickness_ratio: float | None = None,
    max_count_step: int | None = None,
    max_cases: int = 0,
    max_geoms: int = 0,
    case_filter: set[str] | None = None,
) -> tuple[list[AeroCaseSpec], dict[str, object]]:
    """Build ``AeroCaseSpec`` items for Double-Delta SU2 RANS (full Cp + Cf + integral loads).

    Maps manifest ``"holdout"`` to canonical split ``"test"`` so official holdout remains locked by default.
    """
    mesh_cfg, mesh_fp = double_delta_mesh_fingerprint(
        chord=chord,
        span=span,
        clustering=clustering,
        taper_bias=taper_bias,
        tip_clip=tip_clip,
        min_half_thickness_ratio=min_half_thickness_ratio,
        max_count_step=max_count_step,
    )
    src_split = "holdout" if split in ("test", "holdout") else split
    manifest_path = Path(data_root) / "dpanel_ready" / "manifest.json"
    extracted_root = Path(data_root) / "extracted"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if src_split not in manifest["splits"]:
        raise ValueError(f"Double-Delta has no split {src_split!r}; available={list(manifest['splits'])}")

    records = list(manifest["splits"][src_split]["records"])
    if max_geoms > 0:
        keep_g = set(sorted({r["geom_name"] for r in records})[:max_geoms])
        records = [r for r in records if r["geom_name"] in keep_g]
    if max_cases > 0:
        records = records[:max_cases]

    # Pick one representative VTU per geometry for deterministic mesh extraction.
    first_vtu_by_geom: dict[str, Path] = {}
    for r in records:
        gn = str(r["geom_name"])
        if gn not in first_vtu_by_geom:
            first_vtu_by_geom[gn] = extracted_root / str(r["surface_vtu"])

    # Deduplicate any duplicate upstream rerun folders (e.g. '13.0degAOA2' alongside '13.0degAOA'),
    # keeping the primary non-suffixed folder deterministically so every (geom, alpha) has one label.
    dedup_records = double_delta_unique_rows(records)
    n_dups = len(records) - len(dedup_records)
    records = dedup_records

    specs: list[AeroCaseSpec] = []
    loaders = {}
    for r in records:
        name = f"dd_{split}_{r['case_name']}"
        if case_filter is not None and name not in case_filter:
            continue
        raw_gn = str(r["geom_name"])
        gname = f"dd_{raw_gn}"
        vtu_path = extracted_root / str(r["surface_vtu"])
        lr = r["loads_rans"]

        if gname not in loaders:
            loaders[gname] = partial(
                _load_or_extract_dd_mesh, Path(mesh_cache_dir) / split / f"{raw_gn}.npz",
                first_vtu_by_geom[raw_gn],
                mesh_fp=mesh_fp, return_meta=True,
                target_faces=int(mesh_cfg["target_faces"]),
                tip_clip=tip_clip,
                min_half_thickness_ratio=float(mesh_cfg["min_half_thickness_ratio"]),
            )

        def _make_surf_loader(vp=vtu_path):
            return lambda: read_su2_surface_vtu(vp)

        specs.append(
            AeroCaseSpec(
                dataset="double_delta",
                split=split,
                case_name=name,
                geom_name=gname,
                alpha_deg=float(r["alpha_deg"]),
                mach=float(r["mach"]),
                reynolds=float(r["reynolds"]),
                ref_area=float(r["ref_area"]),
                ref_chord=float(r["ref_chord"]),
                ref_point=tuple(float(v) for v in r["ref_point"]),
                symmetry=True,
                loads_rans=(float(lr["CL"]), float(lr["CD"]), float(lr["CMy"])),
                integral_mask=(True, True, True),
                mesh_loader=loaders[gname],
                surface_loader=_make_surf_loader(),
                surface_content_hash=file_sha256(vtu_path),
                extra_meta={
                    "geom_entity": gname,
                    "scheme": str(r.get("scheme", "JST")),
                    "design_vars": {str(k): float(v) for k, v in r.get("design_vars", {}).items()},
                },
            )
        )

    dataset_config: dict[str, object] = {
        **mesh_cfg,
        "mesh_fp": mesh_fp,
        "source_manifest_sha16": file_sha256(manifest_path)[:16],
    }
    print(
        f"[adapter:double_delta:{split}] specs={len(specs)} geoms={len(first_vtu_by_geom)} (dropped_dups={n_dups})",
        flush=True,
    )
    return specs, dataset_config


# ---------------------------------------------------------------------------
# 4. TU Delft PROWIM Clean Wing: Real Wind-Tunnel Pure Integral (CL, CD)
# ---------------------------------------------------------------------------

def _build_legacy_prowim_wing_mesh(
    semi_span: float,
    chord: float,
    *,
    chord_panels: int = 12,
    span_panels: int = 28,
    cap_panels: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Legacy v2/v3 cosine-clustered PROWIM rectangular wing (kept for A/B mesh audits)."""
    wing = make_wing(
        chord_panels=chord_panels,
        span_panels=span_panels,
        span=2.0 * float(semi_span),
        chord=float(chord),
        thickness=0.15,
        camber=0.0332,
        wake_panels=4,
        wake_length=4.0,
        tip_cap="round",
        cap_panels=cap_panels,
    )
    return np.asarray(wing.xyz, dtype=np.float64), np.asarray(mirror_faces(wing.xyz, wing.faces), dtype=np.int64)


def _build_prowim_wing_mesh(
    semi_span: float,
    chord: float,
    *,
    target_faces: int | None = None,
    chord_panels: int | None = None,
    span_panels: int | None = None,
    clustering: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Model II cambered rectangular wing via geometry-driven Gmsh 5 ``mesh_sections_universal``."""
    del clustering
    sm = load_rans_mesh_smoothing_config().surface_meshing
    if target_faces is not None:
        eff_tf: int | None = int(target_faces)
    elif chord_panels is not None or span_panels is not None:
        nc_i = int(chord_panels or 18)
        ns_iso = math.ceil(nc_i * (float(semi_span) / max(float(chord), 1e-6)) / max(float(sm.span_anisotropy_max), 1.0))
        ns_i = max(int(span_panels or 18), ns_iso)
        eff_tf = min(4000, max(640, 4 * nc_i * ns_i))
    else:
        eff_tf = None
    return mesh_geometry_universal(
        prowim_wing_geometry(semi_span, chord),
        target_faces=eff_tf,
        min_half_thickness_ratio=sm.min_half_thickness_ratio,
    )


def prowim_wing_geometry(semi_span: float, chord: float) -> Geometry3D:
    """Build exact NASA TM X-3069 NACA 64_2-A615 untwisted rectangular PROWIM Model II wing."""
    ch = float(chord)
    y_st = np.array([0.0, float(semi_span)], dtype=np.float64)
    xu_u, zu_u, xl_u, zl_u = naca64a_coordinates(toc=0.15, cli=0.60, n_chord_pts=161)
    xu_all = np.vstack([ch * xu_u, ch * xu_u])
    zu_all = np.vstack([ch * zu_u, ch * zu_u])
    xl_all = np.vstack([ch * xl_u, ch * xl_u])
    zl_all = np.vstack([ch * zl_u, ch * zl_u])
    return Geometry3D.from_sections(y_st, xu_all, zu_all, xl_all, zl_all)


def build_prowim_specs(
    data_root: Path,
    split: str,
    *,
    chord_panels: int | None = None,
    span_panels: int | None = None,
    cap_panels: int | None = None,
    max_cases: int = 0,
) -> tuple[list[AeroCaseSpec], dict[str, object]]:
    """Build ``AeroCaseSpec`` items for TU Delft PROWIM clean-wing wind-tunnel polars.

    Geometry-entity disjoint split:
      - ``"train"``: ``conventional`` wing geometry (``b/2 = 0.748 m``, Re 450k & 640k, 38 points)
      - ``"val"``  : ``tip_mounted`` wing geometry (``b/2 = 0.730 m``, Re 450k & 640k, 48 points)
      - ``"all"``  : all 4 configs (86 points)
    """
    del cap_panels
    rcfg = load_rans_mesh_smoothing_config()
    sm = rcfg.surface_meshing
    manifest_path = Path(data_root) / "clean_wing_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    layout_filter = {"train": "conventional", "val": "tip_mounted", "all": None}.get(split)
    if split not in ("train", "val", "all"):
        raise ValueError(f"PROWIM split must be 'train', 'val', or 'all'; got {split!r}")

    specs: list[AeroCaseSpec] = []
    for cfg_name, cfg in sorted(manifest["configs"].items()):
        layout = str(cfg["layout"])
        if layout_filter is not None and layout != layout_filter:
            continue
        chord = float(cfg["chord"])
        semi_span = float(cfg["semi_span"])
        s_full = float(2.0 * semi_span * chord)
        mach = float(cfg["mach_approx"])
        re_val = float(cfg["re_chord_approx"])
        gname = f"prowim_model2_{layout}"

        def _make_mesh_loader(ss=semi_span, ch=chord):
            return lambda: _build_prowim_wing_mesh(
                ss,
                ch,
                chord_panels=chord_panels,
                span_panels=span_panels,
            )

        mesh_loader = _make_mesh_loader()
        for idx, pt in enumerate(cfg["prop_off_polar"]):
            alpha = float(pt["alpha_deg"])
            specs.append(
                AeroCaseSpec(
                    dataset="prowim",
                    split=split,
                    case_name=f"prowim_{split}_{layout}_re{int(cfg['re_d'])//1000}k_p{idx:02d}",
                    geom_name=gname,
                    alpha_deg=alpha,
                    mach=mach,
                    reynolds=re_val,
                    ref_area=s_full,
                    ref_chord=chord,
                    ref_point=(0.25 * chord, 0.0, 0.0),
                    symmetry=True,
                    loads_rans=(float(pt["CL"]), float(pt["CD"]), 0.0),
                    integral_mask=(True, True, False),
                    mesh_loader=mesh_loader,
                    extra_meta={
                        "geom_entity": gname,
                        "shape_key": f"{ADAPTER_VERSION}:{semi_span}:{chord}",
                        "config_name": cfg_name,
                        "layout": layout,
                        "re_d": int(cfg["re_d"]),
                        "vinf_ms": float(pt.get("vinf_ms", 0.0)),
                    },
                )
            )
            if max_cases > 0 and len(specs) >= max_cases:
                break
        if max_cases > 0 and len(specs) >= max_cases:
            break

    dataset_config: dict[str, object] = {
        "adapter": ADAPTER_VERSION,
        "dataset": "prowim",
        "mesher_version": sm.mesher_version,
        "meshing_fp": rcfg.meshing_fingerprint(),
        "source_manifest_sha16": file_sha256(manifest_path)[:16],
    }
    print(f"[adapter:prowim:{split}] specs={len(specs)}", flush=True)
    return specs, dataset_config


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="External dataset adapter utilities.")
    parser.add_argument("--prepare-optiwing3d", type=str, default="", help="Path to data/optiwing3d directory")
    args = parser.parse_args()
    if args.prepare_optiwing3d:
        res = prepare_optiwing3d_ready(Path(args.prepare_optiwing3d))
        print(json.dumps(res, indent=2))
