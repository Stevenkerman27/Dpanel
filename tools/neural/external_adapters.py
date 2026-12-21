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

import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import struct
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

from panel.neural import load_rans_mesh_smoothing_config
from panel.p1_lifting_g1 import _quad_flip_bd, make_wing
from panel.p1_symmetry import mirror_faces
from tools.neural.precompute_engine import AeroCaseSpec, file_sha256

ADAPTER_VERSION = "external_adapters_v1"


def naca4_section(code: str, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed-TE NACA 4-digit upper and lower z/c evaluated at chord fractions ``xi in [0, 1]``."""
    s = str(code).strip().zfill(4)
    m = int(s[0]) / 100.0
    p = int(s[1]) / 10.0
    t = int(s[2:4]) / 100.0
    x = np.clip(np.asarray(xi, dtype=np.float64), 0.0, 1.0)
    yt = 5.0 * t * (
        0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4
    )
    yt[0] = 0.0
    yt[-1] = 0.0
    if m <= 0.0 or p <= 0.0:
        return yt.copy(), -yt.copy()
    yc = np.where(
        x < p,
        m / (p * p) * (2.0 * p * x - x * x),
        m / ((1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * x - x * x),
    )
    dyc = np.where(
        x < p,
        2.0 * m / (p * p) * (p - x),
        2.0 * m / ((1.0 - p) ** 2) * (p - x),
    )
    th = np.arctan(dyc)
    zu = yc + yt * np.cos(th)
    zl = yc - yt * np.cos(th)
    zu[0] = zl[0] = 0.0
    zu[-1] = zl[-1] = 0.0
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

def _build_optiwing3d_mesh(
    coords_9x192x2: np.ndarray,
    span_stations_9: np.ndarray,
    *,
    half_span: float | None = None,
    nc: int | None = None,
    ns_half: int | None = None,
    cap_panels: int | None = None,
    min_half_thickness: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Loft watertight symmetric sharp-TE rectangular 3D wing (b/2=2.5c) from 9 ADflow sections."""
    owcfg = load_rans_mesh_smoothing_config().mesh_extraction.optiwing3d_loft
    half_span = owcfg.half_span if half_span is None else float(half_span)
    nc = owcfg.nc if nc is None else int(nc)
    ns_half = owcfg.ns_half if ns_half is None else int(ns_half)
    cap_panels = owcfg.cap_panels if cap_panels is None else int(cap_panels)
    min_ht = owcfg.min_half_thickness if min_half_thickness is None else float(min_half_thickness)
    co = np.asarray(coords_9x192x2, dtype=np.float64)
    ys = np.asarray(span_stations_9, dtype=np.float64)
    xi = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, nc + 1)))
    y_grid = np.concatenate(([0.0], ys, [float(half_span)]))

    zu_9: list[np.ndarray] = []
    zl_9: list[np.ndarray] = []
    for s in range(len(ys)):
        # ADflow OptiWing3D ordering: idx 0..95 TE->LE upper, idx 96..191 LE->TE lower
        xu_raw = co[s, 95::-1, 0]
        zu_raw = co[s, 95::-1, 1]
        xl_raw = co[s, 96:, 0]
        zl_raw = co[s, 96:, 1]
        zu_s = np.interp(xi, xu_raw, zu_raw)
        zl_s = np.interp(xi, xl_raw, zl_raw)
        z_le = 0.5 * (zu_s[0] + zl_s[0])
        z_te = 0.5 * (zu_s[-1] + zl_s[-1])
        zu_s[0] = zl_s[0] = z_le
        zu_s[-1] = zl_s[-1] = z_te
        zm = 0.5 * (zu_s[1:-1] + zl_s[1:-1])
        ht = np.maximum(0.5 * (zu_s[1:-1] - zl_s[1:-1]), min_ht)
        zu_s[1:-1] = zm + ht
        zl_s[1:-1] = zm - ht
        zu_9.append(zu_s)
        zl_9.append(zl_s)

    zu_all = np.asarray([zu_9[0]] + zu_9 + [zu_9[-1]], dtype=np.float64)
    zl_all = np.asarray([zl_9[0]] + zl_9 + [zl_9[-1]], dtype=np.float64)
    # Mild cosine clustering toward wingtip to resolve tip roll-off cleanly
    theta = np.linspace(0.0, 0.5 * math.pi, ns_half + 1)
    y_dense = float(half_span) * np.sin(theta)
    y_dense[0] = 0.0
    y_dense[-1] = float(half_span)
    zu_d = np.column_stack([np.interp(y_dense, y_grid, zu_all[:, i]) for i in range(nc + 1)])
    zl_d = np.column_stack([np.interp(y_dense, y_grid, zl_all[:, i]) for i in range(nc + 1)])
    x_d = np.broadcast_to(xi[None, :], zu_d.shape).copy()
    return loft_symmetric_wing(y_dense, x_d, zu_d, x_d, zl_d, cap_panels=cap_panels)


def _optiwing3d_tap_arrays(
    coords_9x192x2: np.ndarray,
    span_stations_9: np.ndarray,
    cp_9x192: np.ndarray,
    *,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract real interior upper/lower ADflow pressure taps (excluding duplicate TE/LE nodes)."""
    co = np.asarray(coords_9x192x2, dtype=np.float64)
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
    """Build ``AeroCaseSpec`` items for OptiWing3D subsonic (M <= 0.70) split."""
    rcfg = load_rans_mesh_smoothing_config()
    owcfg = rcfg.mesh_extraction.optiwing3d_loft
    tcfg = rcfg.taps
    half_span = owcfg.half_span if half_span is None else float(half_span)
    nc = owcfg.nc if nc is None else int(nc)
    ns_half = owcfg.ns_half if ns_half is None else int(ns_half)
    cap_panels = owcfg.cap_panels if cap_panels is None else int(cap_panels)
    tap_stride = tcfg.optiwing3d_stride if tap_stride is None else int(tap_stride)
    tap_k = tcfg.k_nearest if tap_k is None else int(tap_k)
    file_split = "validation" if split == "val" else split
    npz_path = Path(data_root) / "dpanel_ready" / f"{file_split}_subsonic_m070.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"OptiWing3D NPZ not found: {npz_path}")

    npz = np.load(npz_path, allow_pickle=True)
    coords = np.asarray(npz["coords"], dtype=np.float32)
    cp_all = np.asarray(npz["coef_pressure"], dtype=np.float32)
    spans = np.asarray(npz["span_stations"], dtype=np.float32)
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
        cp_arr = cp_all[i]
        c_hash = _stable_bytes_hash16(c_arr.tobytes())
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
        tap_hash = _stable_bytes_hash16(c_arr.tobytes(), cp_arr.tobytes())

        def _make_mesh_loader(ca=c_arr, sa=s_arr):
            return lambda: _build_optiwing3d_mesh(
                ca, sa, half_span=half_span, nc=nc, ns_half=ns_half, cap_panels=cap_panels
            )

        def _make_tap_loader(ca=c_arr, sa=s_arr, cpa=cp_arr):
            def _load(xyz: np.ndarray, faces: np.ndarray) -> dict[str, np.ndarray]:
                t_pts, t_side, t_cp = _optiwing3d_tap_arrays(ca, sa, cpa, stride=tap_stride)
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
                    "case_num": cn_i,
                    "slice_num": sn_i,
                    "initial": int(initials[i]),
                    "final": int(finals[i]),
                    "max_local_mach": float(max_loc_m[i]),
                    "q995_local_mach": float(q995_loc_m[i]),
                    "shock_free_max095": bool(max_loc_m[i] < 0.95),
                    "shock_free_q995": bool(q995_loc_m[i] < 0.95),
                },
            )
        )
        if max_cases > 0 and len(specs) >= max_cases:
            break

    dataset_config: dict[str, object] = {
        "adapter": ADAPTER_VERSION,
        "dataset": "optiwing3d",
        "half_span": round(float(half_span), 6),
        "nc": int(nc),
        "ns_half": int(ns_half),
        "cap_panels": int(cap_panels),
        "tap_stride": int(tap_stride),
        "tap_k": int(tap_k),
        "deduplicate": bool(deduplicate),
        "source_manifest_sha16": file_sha256(Path(data_root) / "dpanel_ready" / "manifest.json")[:16],
    }
    print(
        f"[adapter:optiwing3d:{split}] specs={len(specs)} (dropped_dups={n_dups}, "
        f"shock_free_max095={sum(1 for s in specs if s.extra_meta['shock_free_max095'])})",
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
    nc: int = 16,
    ns_half: int = 14,
    cap_panels: int = 2,
    tip_clip: float = 0.95,
    te_beta: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Loft a closed mirror-symmetric sharp-TE NACA 4-digit delta wing.

    Uses LE-clustered cosine spacing with moderated TE spacing (``te_beta=0.75``) and
    ``tip_clip=0.95`` to preserve 99.75% of delta planform area while preventing
    sub-millimeter TE tip-cap slivers that cause inviscid |Cp| spikes and singular VJP Hessians.
    """
    u = np.linspace(0.0, 1.0, nc + 1)
    xi = (1.0 - np.cos(float(te_beta) * math.pi * u)) / (1.0 - math.cos(float(te_beta) * math.pi))
    xi[0] = 0.0
    xi[-1] = 1.0
    eta = np.linspace(0.0, float(tip_clip), ns_half + 1)
    y_st = eta * float(b_half)
    x_le = y_st * math.tan(math.radians(float(sweep_deg)))
    chord_y = np.maximum(float(c_root) - x_le, 1e-4)
    zu_u, zl_u = naca4_section(naca, xi)
    x_mat = x_le[:, None] + chord_y[:, None] * xi[None, :]
    zu_mat = chord_y[:, None] * zu_u[None, :]
    zl_mat = chord_y[:, None] * zl_u[None, :]
    return loft_symmetric_wing(y_st, x_mat, zu_mat, x_mat, zl_mat, cap_panels=cap_panels)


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
    nc: int | None = None,
    ns_half: int | None = None,
    cap_panels: int | None = None,
    tip_clip: float | None = None,
    te_beta: float | None = None,
    tap_y_clip_frac: float | None = None,
    tap_k: int | None = None,
    max_cases: int = 0,
) -> tuple[list[AeroCaseSpec], dict[str, object]]:
    """Build ``AeroCaseSpec`` items for MF-VortexNet delta wings (exact per-geom XBAR + H_tap Cp)."""
    rcfg = load_rans_mesh_smoothing_config()
    mcfg = rcfg.mesh_extraction.mf_vortexnet_delta
    tcfg = rcfg.taps
    nc = mcfg.nc if nc is None else int(nc)
    ns_half = mcfg.ns_half if ns_half is None else int(ns_half)
    cap_panels = mcfg.cap_panels if cap_panels is None else int(cap_panels)
    tip_clip = mcfg.tip_clip if tip_clip is None else float(tip_clip)
    te_beta = mcfg.te_beta if te_beta is None else float(te_beta)
    tap_y_clip_frac = tcfg.mfv_y_clip_frac if tap_y_clip_frac is None else float(tap_y_clip_frac)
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
        y_tap_max = float(tap_y_clip_frac) * float(tip_clip) * float(gm["b_half"])
        pos = (yc > 0.0) & (yc <= y_tap_max)
        xy_pos = np.column_stack([xc[pos], yc[pos]])
        tap_xy = np.vstack([xy_pos, xy_pos])
        tap_side = np.concatenate([np.ones(len(xy_pos), dtype=np.int64), -np.ones(len(xy_pos), dtype=np.int64)])
        tap_max_dist = float(tcfg.mfv_max_dist_chord_frac) * float(gm["c_root"])

        def _make_mesh_loader(s_deg=sw, n_str=naca, cr=gm["c_root"], bh=gm["b_half"]):
            return lambda: _build_delta_wing_mesh(
                s_deg,
                n_str,
                cr,
                bh,
                nc=nc,
                ns_half=ns_half,
                cap_panels=cap_panels,
                tip_clip=tip_clip,
                te_beta=te_beta,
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
        "nc": int(nc),
        "ns_half": int(ns_half),
        "cap_panels": int(cap_panels),
        "tip_clip": round(float(tip_clip), 6),
        "te_beta": round(float(te_beta), 6),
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


def extract_double_delta_mesh_from_vtu(
    pts: np.ndarray,
    faces: np.ndarray,
    *,
    bw2_frac: float = 0.35,
    nc: int = 16,
    ns_in: int = 6,
    ns_out: int = 10,
    cap_panels: int = 2,
    tip_clip: float = 0.990,
    te_beta: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a watertight kink-aligned mirror-symmetric sharp-TE wing from a SU2 Double-Delta VTU."""
    tris = pts[faces]
    ctrs = tris.mean(axis=1)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-30)

    pos = ctrs[:, 1] >= -0.05
    p_tris = tris[pos]
    p_nrm = nrm[pos]
    y_max = float(pts[:, 1].max())
    y_tip = y_max * float(tip_clip)
    y_kink = float(np.clip(float(bw2_frac) * y_max, 0.15 * y_tip, 0.75 * y_tip))
    y_st = np.concatenate([
        np.linspace(0.0, y_kink, ns_in + 1)[:-1],
        np.linspace(y_kink, y_tip, ns_out + 1),
    ])
    u = np.linspace(0.0, 1.0, nc + 1)
    xi = (1.0 - np.cos(float(te_beta) * math.pi * u)) / (1.0 - math.cos(float(te_beta) * math.pi))
    xi[0] = 0.0
    xi[-1] = 1.0
    ns_tot = len(y_st) - 1

    up_tris = p_tris[p_nrm[:, 2] > 0.15]
    lo_tris = p_tris[p_nrm[:, 2] < -0.15]

    def _sample_skin_z(skin_tris: np.ndarray, xq: np.ndarray, yq: np.ndarray) -> np.ndarray:
        tx0, tx1 = skin_tris[:, :, 0].min(axis=1), skin_tris[:, :, 0].max(axis=1)
        ty0, ty1 = skin_tris[:, :, 1].min(axis=1), skin_tris[:, :, 1].max(axis=1)
        v0 = skin_tris[:, 0, :2]
        v1 = skin_tris[:, 1, :2] - v0
        v2 = skin_tris[:, 2, :2] - v0
        det = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
        good = np.abs(det) > 1e-12
        z0 = skin_tris[:, 0, 2]
        dz1 = skin_tris[:, 1, 2] - z0
        dz2 = skin_tris[:, 2, 2] - z0
        g_idx = np.where(good)[0]
        tree_fb = cKDTree(skin_tris[good, :, :2].mean(axis=1))
        out = np.empty(len(xq), dtype=np.float64)
        for k_i in range(len(xq)):
            x0, y0 = float(xq[k_i]), float(yq[k_i])
            cand = np.where(
                good & (tx0 - 1e-4 <= x0) & (x0 <= tx1 + 1e-4) & (ty0 - 1e-4 <= y0) & (y0 <= ty1 + 1e-4)
            )[0]
            hit = False
            if len(cand) > 0:
                px = x0 - v0[cand, 0]
                py = y0 - v0[cand, 1]
                u = (px * v2[cand, 1] - py * v2[cand, 0]) / det[cand]
                v = (v1[cand, 0] * py - v1[cand, 1] * px) / det[cand]
                ins = (u >= -1e-3) & (v >= -1e-3) & (u + v <= 1.0 + 1e-3)
                if np.any(ins):
                    ii = np.where(ins)[0]
                    best = ii[np.argmax(np.minimum(np.minimum(u[ii], v[ii]), 1.0 - u[ii] - v[ii]))]
                    ci = cand[best]
                    out[k_i] = z0[ci] + u[best] * dz1[ci] + v[best] * dz2[ci]
                    hit = True
            if not hit:
                _, nn = tree_fb.query([x0, y0])
                out[k_i] = skin_tris[g_idx[int(nn)], :, 2].mean()
        return out

    ty0_a, ty1_a = p_tris[:, :, 1].min(axis=1), p_tris[:, :, 1].max(axis=1)
    x_le = np.zeros(ns_tot + 1)
    x_te = np.zeros(ns_tot + 1)
    z_le = np.zeros(ns_tot + 1)
    z_te = np.zeros(ns_tot + 1)
    for j, yj in enumerate(y_st):
        sub = p_tris[(ty0_a <= yj + 1e-6) & (ty1_a >= yj - 1e-6)]
        xs_s, zs_s = [], []
        for e0, e1 in ((0, 1), (1, 2), (2, 0)):
            y0, y1 = sub[:, e0, 1], sub[:, e1, 1]
            ce = ((y0 <= yj) & (y1 >= yj)) | ((y1 <= yj) & (y0 >= yj))
            if np.any(ce):
                dy = y1[ce] - y0[ce]
                safe_dy = np.where(np.abs(dy) > 1e-12, dy, 1.0)
                t = np.clip(np.where(np.abs(dy) > 1e-12, (yj - y0[ce]) / safe_dy, 0.5), 0.0, 1.0)
                xs_s.append(sub[ce, e0, 0] + t * (sub[ce, e1, 0] - sub[ce, e0, 0]))
                zs_s.append(sub[ce, e0, 2] + t * (sub[ce, e1, 2] - sub[ce, e0, 2]))
        xa = np.concatenate(xs_s)
        za = np.concatenate(zs_s)
        x_le[j] = float(xa.min())
        x_te[j] = float(xa.max())
        ch_j = max(x_te[j] - x_le[j], 1e-6)
        z_le[j] = float(np.mean(za[xa <= x_le[j] + 0.005 * ch_j]))
        z_te[j] = float(np.mean(za[xa >= x_te[j] - 0.005 * ch_j]))

    x_mat = x_le[:, None] + (x_te - x_le)[:, None] * xi[None, :]
    y_mat = np.broadcast_to(y_st[:, None], x_mat.shape)
    zu_int = _sample_skin_z(up_tris, x_mat[:, 1:-1].ravel(), y_mat[:, 1:-1].ravel()).reshape(ns_tot + 1, nc - 1)
    zl_int = _sample_skin_z(lo_tris, x_mat[:, 1:-1].ravel(), y_mat[:, 1:-1].ravel()).reshape(ns_tot + 1, nc - 1)
    zu_mat = np.column_stack([z_le, zu_int, z_te])
    zl_mat = np.column_stack([z_le, zl_int, z_te])
    zm = 0.5 * (zu_mat[:, 1:-1] + zl_mat[:, 1:-1])
    ht = np.maximum(0.5 * (zu_mat[:, 1:-1] - zl_mat[:, 1:-1]), 1e-4)
    zu_mat[:, 1:-1] = zm + ht
    zl_mat[:, 1:-1] = zm - ht
    return loft_symmetric_wing(y_st, x_mat, zu_mat, x_mat, zl_mat, cap_panels=cap_panels)


def _load_or_extract_dd_mesh(
    cache_path: Path,
    vtu_path: Path,
    bw2_frac: float,
    *,
    mesh_fp: str,
    nc: int,
    ns_in: int,
    ns_out: int,
    cap_panels: int,
    tip_clip: float,
    te_beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    if cache_path.exists():
        d = np.load(cache_path, allow_pickle=True)
        if str(d.get("mesh_fp", "")) == mesh_fp:
            return np.asarray(d["xyz"], dtype=np.float64), np.asarray(d["faces"], dtype=np.int64)
    surf = read_su2_surface_vtu(vtu_path)
    xyz, faces = extract_double_delta_mesh_from_vtu(
        surf["points"],
        surf["faces"],
        bw2_frac=bw2_frac,
        nc=nc,
        ns_in=ns_in,
        ns_out=ns_out,
        cap_panels=cap_panels,
        tip_clip=tip_clip,
        te_beta=te_beta,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(cache_path.stem + ".tmp.npz")
    np.savez_compressed(tmp_path, xyz=xyz.astype(np.float64), faces=faces.astype(np.int64), mesh_fp=mesh_fp)
    os.replace(tmp_path, cache_path)
    return xyz, faces


def build_double_delta_specs(
    data_root: Path,
    split: str,
    *,
    mesh_cache_dir: Path,
    nc: int | None = None,
    ns_in: int | None = None,
    ns_out: int | None = None,
    cap_panels: int | None = None,
    tip_clip: float | None = None,
    te_beta: float | None = None,
    max_cases: int = 0,
    max_geoms: int = 0,
) -> tuple[list[AeroCaseSpec], dict[str, object]]:
    """Build ``AeroCaseSpec`` items for Double-Delta SU2 RANS (full Cp + Cf + integral loads).

    Maps manifest ``"holdout"`` to canonical split ``"test"`` so official holdout remains locked by default.
    """
    dcfg = load_rans_mesh_smoothing_config().mesh_extraction.double_delta_vtu
    nc = dcfg.nc if nc is None else int(nc)
    ns_in = dcfg.ns_in if ns_in is None else int(ns_in)
    ns_out = dcfg.ns_out if ns_out is None else int(ns_out)
    cap_panels = dcfg.cap_panels if cap_panels is None else int(cap_panels)
    tip_clip = dcfg.tip_clip if tip_clip is None else float(tip_clip)
    te_beta = dcfg.te_beta if te_beta is None else float(te_beta)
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

    mesh_cfg = {
        "adapter": ADAPTER_VERSION,
        "dataset": "double_delta",
        "nc": int(nc),
        "ns_in": int(ns_in),
        "ns_out": int(ns_out),
        "cap_panels": int(cap_panels),
        "tip_clip": round(float(tip_clip), 6),
        "te_beta": round(float(te_beta), 6),
    }
    mesh_fp = hashlib.sha256(json.dumps(mesh_cfg, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    # Pick one representative VTU per geometry for deterministic mesh extraction.
    first_vtu_by_geom: dict[str, tuple[Path, float]] = {}
    for r in records:
        gn = str(r["geom_name"])
        if gn not in first_vtu_by_geom:
            first_vtu_by_geom[gn] = (
                extracted_root / str(r["surface_vtu"]),
                float(r.get("design_vars", {}).get("BW2", 0.35)),
            )

    # Deduplicate any duplicate upstream rerun folders (e.g. '13.0degAOA2' alongside '13.0degAOA'),
    # keeping the primary non-suffixed folder deterministically so every (geom, alpha) has one label.
    dedup_records: list[dict] = []
    seen_case_names: dict[str, int] = {}
    n_dups = 0
    for r in records:
        cn_key = str(r["case_name"])
        vtu_parent = Path(str(r["surface_vtu"])).parent.name
        if cn_key not in seen_case_names:
            seen_case_names[cn_key] = len(dedup_records)
            dedup_records.append(r)
        else:
            n_dups += 1
            prev_idx = seen_case_names[cn_key]
            prev_parent = Path(str(dedup_records[prev_idx]["surface_vtu"])).parent.name
            if prev_parent.endswith("AOA2") and not vtu_parent.endswith("AOA2"):
                dedup_records[prev_idx] = r
    records = dedup_records

    specs: list[AeroCaseSpec] = []
    for r in records:
        raw_gn = str(r["geom_name"])
        gname = f"dd_{raw_gn}"
        vtu_path = extracted_root / str(r["surface_vtu"])
        ref_vtu, bw2 = first_vtu_by_geom[raw_gn]
        cache_p = Path(mesh_cache_dir) / split / f"{raw_gn}.npz"
        lr = r["loads_rans"]

        def _make_mesh_loader(cp=cache_p, rv=ref_vtu, bw=bw2):
            return lambda: _load_or_extract_dd_mesh(
                cp,
                rv,
                bw,
                mesh_fp=mesh_fp,
                nc=nc,
                ns_in=ns_in,
                ns_out=ns_out,
                cap_panels=cap_panels,
                tip_clip=tip_clip,
                te_beta=te_beta,
            )

        def _make_surf_loader(vp=vtu_path):
            return lambda: read_su2_surface_vtu(vp)

        # Bind VTU content via fast size+path hash (avoid hashing 18 GB of VTUs on every resume init;
        # full-file SHA-256 of individual 7 MB VTUs takes ~0.01s -> 24s for 2,450 files, which is fast & exact!).
        surf_hash = file_sha256(vtu_path)[:16] if vtu_path.exists() else None
        specs.append(
            AeroCaseSpec(
                dataset="double_delta",
                split=split,
                case_name=f"dd_{split}_{r['case_name']}",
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
                mesh_loader=_make_mesh_loader(),
                surface_loader=_make_surf_loader(),
                surface_content_hash=surf_hash,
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

def _build_prowim_wing_mesh(
    semi_span: float,
    chord: float,
    *,
    chord_panels: int = 12,
    span_panels: int = 28,
    cap_panels: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Model II cambered rectangular wing (NACA 64(2)-A015 equivalent from tools/prowim_validation.py)."""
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


def build_prowim_specs(
    data_root: Path,
    split: str,
    *,
    chord_panels: int = 12,
    span_panels: int = 28,
    cap_panels: int = 4,
    max_cases: int = 0,
) -> tuple[list[AeroCaseSpec], dict[str, object]]:
    """Build ``AeroCaseSpec`` items for TU Delft PROWIM clean-wing wind-tunnel polars.

    Geometry-entity disjoint split:
      - ``"train"``: ``conventional`` wing geometry (``b/2 = 0.748 m``, Re 450k & 640k, 38 points)
      - ``"val"``  : ``tip_mounted`` wing geometry (``b/2 = 0.730 m``, Re 450k & 640k, 48 points)
      - ``"all"``  : all 4 configs (86 points)
    """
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
                ss, ch, chord_panels=chord_panels, span_panels=span_panels, cap_panels=cap_panels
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
        "chord_panels": int(chord_panels),
        "span_panels": int(span_panels),
        "cap_panels": int(cap_panels),
        "source_manifest_sha16": file_sha256(manifest_path)[:16],
    }
    print(f"[adapter:prowim:{split}] specs={len(specs)}", flush=True)
    return specs, dataset_config
