"""Geometry adapters and surface meshing for positive-y symmetric aircraft.

The production boundary is mesh_exposed_skin(points, faces, ...). Section curves
and OCC entity identities exist only during construction of the exposed skin.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import os
import threading
from typing import Any
import uuid

import numpy as np
from scipy.spatial import Delaunay, cKDTree

_GMSH_LOCK = threading.RLock()


@contextmanager
def _gmsh_isolated_model(gmsh_mod, model_prefix: str):
    """Run Gmsh operations in a dedicated temporary model without clearing caller models."""
    with _GMSH_LOCK:
        own_init = not gmsh_mod.isInitialized()
        prev_current: str | None = None
        tmp_name = f"{model_prefix}_{uuid.uuid4().hex[:10]}"
        if own_init:
            gmsh_mod.initialize([], readConfigFiles=False, interruptible=False)
        else:
            existing = list(gmsh_mod.model.list())
            if existing:
                try:
                    prev_current = str(gmsh_mod.model.getCurrent())
                except Exception:
                    prev_current = existing[0]
        options = ("General.Terminal", "Mesh.Algorithm", "Mesh.Optimize",
                   "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature",
                   "Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeMin", "Mesh.MeshSizeMax")
        saved = {} if own_init else {k: gmsh_mod.option.getNumber(k) for k in options}
        try:
            gmsh_mod.option.setNumber("General.Terminal", 0)
            gmsh_mod.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            gmsh_mod.model.add(tmp_name)
            yield tmp_name
        finally:
            try:
                if hasattr(gmsh_mod.model.mesh, "removeSizeCallback"):
                    gmsh_mod.model.mesh.removeSizeCallback()
            except Exception:
                pass
            if own_init:
                try:
                    gmsh_mod.clear()
                except Exception:
                    pass
                if gmsh_mod.isInitialized():
                    gmsh_mod.finalize()
            else:
                try:
                    if tmp_name in gmsh_mod.model.list():
                        gmsh_mod.model.setCurrent(tmp_name)
                        gmsh_mod.model.remove()
                except Exception:
                    pass
                for key, value in saved.items():
                    gmsh_mod.option.setNumber(key, value)
                if prev_current is not None:
                    try:
                        if prev_current in gmsh_mod.model.list():
                            gmsh_mod.model.setCurrent(prev_current)
                    except Exception:
                        pass

from .loft_mesh import (
    MeshConfig,
    le_fractions,
    loft_sections_symmetric,
    mirror_parts,
    section_to_ring,
    smooth_chord_counts,
    triangulate,
)

# ---------------------------------------------------------------------------
# 0. Pure-Geometry Representations (ZERO dataset tags / roles / DAG metadata)
# ---------------------------------------------------------------------------


def _ensure_closed_ring_3d(pts: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 4:
        raise ValueError(f"Expected closed 3D section ring [M>=4, 3], got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Section ring contains non-finite coordinates")
    if float(np.linalg.norm(arr[0] - arr[-1])) <= tol:
        return arr[:-1].copy() if len(arr) > 4 else arr.copy()
    return arr.copy()


@dataclass(frozen=True)
class LoftedSolid3D:
    """Pure 3D solid defined solely by ordered closed cross-section rings ``[M_s, 3]``."""

    sections: tuple[np.ndarray, ...]

    def __post_init__(self) -> None:
        if len(self.sections) < 2:
            raise ValueError("LoftedSolid3D requires at least 2 cross-section rings")
        cleaned = tuple(_ensure_closed_ring_3d(s) for s in self.sections)
        object.__setattr__(self, "sections", cleaned)

    def all_points(self) -> np.ndarray:
        return np.vstack(self.sections)


@dataclass(frozen=True)
class TriSurface3D:
    """Pure 3D boundary surface defined solely by vertex coordinates and triangle indices."""

    points: np.ndarray
    faces: np.ndarray

    def __post_init__(self) -> None:
        p = np.asarray(self.points, dtype=np.float64).copy()
        f = np.asarray(self.faces)
        if f.dtype.kind not in "iu":
            raise ValueError("Triangle indices must be integers")
        f = f.astype(np.int64, copy=True)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 4:
            raise ValueError(f"Invalid TriSurface3D points shape {p.shape}")
        if f.ndim != 2 or f.shape[1] != 3 or len(f) < 4:
            raise ValueError(f"Invalid TriSurface3D faces shape {f.shape}")
        if not np.isfinite(p).all() or f.min() < 0 or f.max() >= len(p):
            raise ValueError("Invalid surface coordinates or connectivity")
        object.__setattr__(self, "points", p)
        object.__setattr__(self, "faces", f)

    def all_points(self) -> np.ndarray:
        return self.points


@dataclass(frozen=True)
class Geometry3D:
    """Dataset-agnostic container of pure 3D geometric bodies (zero labels or DAG tags)."""

    bodies: tuple[LoftedSolid3D | TriSurface3D, ...]

    def __post_init__(self) -> None:
        if not self.bodies:
            raise ValueError("Geometry3D requires at least one solid or surface body")
        object.__setattr__(self, "bodies", tuple(self.bodies))

    @classmethod
    def from_surface(cls, points: np.ndarray, faces: np.ndarray) -> "Geometry3D":
        return cls((TriSurface3D(points=points, faces=faces),))

    @classmethod
    def from_solids(cls, solids: list[LoftedSolid3D] | tuple[LoftedSolid3D, ...]) -> "Geometry3D":
        return cls(tuple(solids))

    @classmethod
    def from_sections(
        cls,
        y_stations: np.ndarray,
        x_u: np.ndarray,
        z_u: np.ndarray,
        x_l: np.ndarray,
        z_l: np.ndarray,
    ) -> "Geometry3D":
        """Build a single ``LoftedSolid3D`` from ordered ``(y, x_u, z_u, x_l, z_l)`` airfoil curves."""
        ys = np.asarray(y_stations, dtype=np.float64)
        xu = np.asarray(x_u, dtype=np.float64)
        zu = np.asarray(z_u, dtype=np.float64)
        xl = np.asarray(x_l, dtype=np.float64)
        zl = np.asarray(z_l, dtype=np.float64)
        ns = len(ys)
        rings: list[np.ndarray] = []
        for j in range(ns):
            yj = float(ys[j])
            x_le_j = 0.5 * (float(xu[j, 0]) + float(xl[j, 0]))
            z_le_j = 0.5 * (float(zu[j, 0]) + float(zl[j, 0]))
            x_te_j = 0.5 * (float(xu[j, -1]) + float(xl[j, -1]))
            z_te_j = 0.5 * (float(zu[j, -1]) + float(zl[j, -1]))
            xuj = xu[j].copy(); zuj = zu[j].copy()
            xlj = xl[j].copy(); zlj = zl[j].copy()
            xuj[0] = xlj[0] = x_le_j
            zuj[0] = zlj[0] = z_le_j
            xuj[-1] = xlj[-1] = x_te_j
            zuj[-1] = zlj[-1] = z_te_j
            up = np.column_stack((xuj, np.full_like(xuj, yj), zuj))
            lo = np.column_stack((xlj, np.full_like(xlj, yj), zlj))
            # Open closed-loop order: TE -> upper -> LE -> lower (no duplicate closing node)
            rings.append(np.vstack((up[::-1], lo[1:-1])))
        return cls((LoftedSolid3D(tuple(rings)),))

    @classmethod
    def from_planform(
        cls,
        y_probe: np.ndarray,
        x_le_probe: np.ndarray,
        x_te_probe: np.ndarray,
        section_fn,
        *,
        n_sections: int = 57,
        n_chord_pts: int = 101,
    ) -> "Geometry3D":
        """Build a pure ``LoftedSolid3D`` from analytical planform curves and section callback."""
        ys_p = np.asarray(y_probe, dtype=np.float64)
        xl_p = np.asarray(x_le_probe, dtype=np.float64)
        xt_p = np.asarray(x_te_probe, dtype=np.float64)
        c_max_p = max(float(np.max(xt_p - xl_p)), 1e-30)
        ch_p = np.maximum(xt_p - xl_p, 1e-6 * c_max_p)
        kinks = detect_planform_kinks(ys_p, xl_p, xt_p)
        ys_u = np.linspace(float(ys_p[0]), float(ys_p[-1]), max(9, int(n_sections)))
        ys_all = np.unique(np.r_[ys_u, kinks])
        u = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, max(17, int(n_chord_pts)))))
        zu_u, zl_u = section_fn(u)
        zu_u = np.asarray(zu_u, dtype=np.float64)
        zl_u = np.asarray(zl_u, dtype=np.float64)
        z_le_u = 0.5 * (zu_u[0] + zl_u[0])
        z_te_u = 0.5 * (zu_u[-1] + zl_u[-1])
        zu_u[0] = zl_u[0] = z_le_u
        zu_u[-1] = zl_u[-1] = z_te_u
        x_le_s = np.interp(ys_all, ys_p, xl_p)
        ch_s = np.maximum(np.interp(ys_all, ys_p, ch_p), 0.0)
        x_all = x_le_s[:, None] + ch_s[:, None] * u[None, :]
        zu_all = ch_s[:, None] * zu_u[None, :]
        zl_all = ch_s[:, None] * zl_u[None, :]
        return cls.from_sections(ys_all, x_all, zu_all, x_all, zl_all)

# ---------------------------------------------------------------------------
# 1. Standalone 18D Kulfan CST evaluator (matches freeAss cst_airfoil_codec.py)
# ---------------------------------------------------------------------------

_BINOM7 = np.array([math.comb(7, i) for i in range(8)], dtype=np.float64)


def eval_kulfan_cst(
    code: np.ndarray,
    xi: np.ndarray,
    *,
    closed_te: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate an 18D Kulfan CST airfoil code at chord fractions ``xi in [0, 1]``.

    Returns ``(z_upper, z_lower)`` in chord-normalized coordinates with zero import
    dependency on ``freeAss``.
    """
    c = np.asarray(code, dtype=np.float64).reshape(-1)
    if c.shape != (18,):
        raise ValueError(f"Expected 18D Kulfan CST code, got shape {c.shape}")
    uw = c[:8]
    lw = c[8:16]
    le_w = float(c[16])
    te_t = float(c[17])
    x = np.clip(np.asarray(xi, dtype=np.float64), 0.0, 1.0)
    cls = np.sqrt(x) * (1.0 - x)
    powers_i = x[:, None] ** np.arange(8)[None, :]
    powers_d = (1.0 - x[:, None]) ** (7 - np.arange(8))[None, :]
    bern = _BINOM7[None, :] * powers_i * powers_d
    le_mod = le_w * x * ((1.0 - x) ** 8.5)
    zu = cls * (bern @ uw) + le_mod + 0.5 * x * te_t
    zl = cls * (bern @ lw) + le_mod - 0.5 * x * te_t
    zu[x <= 0.0] = 0.0
    zl[x <= 0.0] = 0.0
    if closed_te:
        zm_te = 0.5 * (zu[-1] + zl[-1])
        zu[x >= 1.0] = zm_te
        zl[x >= 1.0] = zm_te
    return zu, zl


# ---------------------------------------------------------------------------
# 2. Point-to-triangle projection & manifold diagnostics
# ---------------------------------------------------------------------------


def _fast_geom_torch_device():
    import torch

    if os.environ.get("DPANEL_FORCE_CPU") != "1" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _closest_points_on_triangles(
    pts: np.ndarray,
    tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact closest point from ``pts [M, 3]`` onto corresponding ``tris [M, 3, 3]``.

    Returns ``(closest [M, 3], bary [M, 3])``.
    """
    m = len(pts)
    if m >= 2048:
        import torch

        dev = _fast_geom_torch_device()
        closest_out = np.empty((m, 3), dtype=np.float64)
        bary_out = np.empty((m, 3), dtype=np.float64)
        chunk = 262_144
        with torch.no_grad():
            for s in range(0, m, chunk):
                e = min(m, s + chunk)
                pt_t = torch.as_tensor(pts[s:e], dtype=torch.float64, device=dev)
                tr_t = torch.as_tensor(tris[s:e], dtype=torch.float64, device=dev)
                a = tr_t[:, 0]
                b = tr_t[:, 1]
                c = tr_t[:, 2]
                ab = b - a
                ac = c - a
                ap = pt_t - a
                d1 = (ab * ap).sum(dim=1)
                d2 = (ac * ap).sum(dim=1)
                bp = pt_t - b
                d3 = (ab * bp).sum(dim=1)
                d4 = (ac * bp).sum(dim=1)
                cp = pt_t - c
                d5 = (ab * cp).sum(dim=1)
                d6 = (ac * cp).sum(dim=1)

                mc = e - s
                u = torch.zeros(mc, dtype=torch.float64, device=dev)
                v = torch.zeros(mc, dtype=torch.float64, device=dev)
                w = torch.zeros(mc, dtype=torch.float64, device=dev)

                m_a = (d1 <= 0.0) & (d2 <= 0.0)
                u = torch.where(m_a, torch.ones_like(u), u)
                assigned = m_a

                m_b = (~assigned) & (d3 >= 0.0) & (d4 <= d3)
                v = torch.where(m_b, torch.ones_like(v), v)
                assigned = assigned | m_b

                vc = d1 * d4 - d3 * d2
                m_ab = (~assigned) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
                denom_ab = d1 - d3
                safe_ab = torch.where(denom_ab.abs() > 1e-30, denom_ab, torch.ones_like(denom_ab))
                vv_ab = torch.where(denom_ab.abs() > 1e-30, d1 / safe_ab, torch.full_like(d1, 0.5)).clamp(0.0, 1.0)
                u = torch.where(m_ab, 1.0 - vv_ab, u)
                v = torch.where(m_ab, vv_ab, v)
                assigned = assigned | m_ab

                m_c = (~assigned) & (d6 >= 0.0) & (d5 <= d6)
                w = torch.where(m_c, torch.ones_like(w), w)
                assigned = assigned | m_c

                vb = d5 * d2 - d1 * d6
                m_ac = (~assigned) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
                denom_ac = d2 - d6
                safe_ac = torch.where(denom_ac.abs() > 1e-30, denom_ac, torch.ones_like(denom_ac))
                ww_ac = torch.where(denom_ac.abs() > 1e-30, d2 / safe_ac, torch.full_like(d2, 0.5)).clamp(0.0, 1.0)
                u = torch.where(m_ac, 1.0 - ww_ac, u)
                w = torch.where(m_ac, ww_ac, w)
                assigned = assigned | m_ac

                va = d3 * d6 - d5 * d4
                m_bc = (~assigned) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
                denom_bc = (d4 - d3) + (d5 - d6)
                safe_bc = torch.where(denom_bc.abs() > 1e-30, denom_bc, torch.ones_like(denom_bc))
                ww_bc = torch.where(
                    denom_bc.abs() > 1e-30,
                    (d4 - d3) / safe_bc,
                    torch.full_like(d4, 0.5),
                ).clamp(0.0, 1.0)
                v = torch.where(m_bc, 1.0 - ww_bc, v)
                w = torch.where(m_bc, ww_bc, w)
                assigned = assigned | m_bc

                m_in = ~assigned
                denom = va + vb + vc
                safe_d = torch.where(denom.abs() > 1e-30, denom, torch.ones_like(denom))
                inv = torch.where(denom.abs() > 1e-30, 1.0 / safe_d, torch.zeros_like(denom))
                vv_in = (vb * inv).clamp(0.0, 1.0)
                ww_in = (vc * inv).clamp(0.0, 1.0)
                uu_in = (1.0 - vv_in - ww_in).clamp(0.0, 1.0)
                ss = (uu_in + vv_in + ww_in).clamp_min(1e-30)
                u = torch.where(m_in, uu_in / ss, u)
                v = torch.where(m_in, vv_in / ss, v)
                w = torch.where(m_in, ww_in / ss, w)

                cl_t = u[:, None] * a + v[:, None] * b + w[:, None] * c
                closest_out[s:e] = cl_t.cpu().numpy()
                bary_out[s:e] = torch.stack((u, v, w), dim=1).cpu().numpy()
        return closest_out, bary_out

    a = tris[:, 0]
    b = tris[:, 1]
    c = tris[:, 2]
    ab = b - a
    ac = c - a
    ap = pts - a
    d1 = (ab * ap).sum(axis=1)
    d2 = (ac * ap).sum(axis=1)

    bp = pts - b
    d3 = (ab * bp).sum(axis=1)
    d4 = (ac * bp).sum(axis=1)

    cp = pts - c
    d5 = (ab * cp).sum(axis=1)
    d6 = (ac * cp).sum(axis=1)

    u = np.zeros(m, dtype=np.float64)
    v = np.zeros(m, dtype=np.float64)
    w = np.zeros(m, dtype=np.float64)
    assigned = np.zeros(m, dtype=bool)

    # Region A (vertex a)
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    u[m_a] = 1.0
    assigned |= m_a

    # Region B (vertex b)
    m_b = (~assigned) & (d3 >= 0.0) & (d4 <= d3)
    v[m_b] = 1.0
    assigned |= m_b

    # Region AB (edge ab)
    vc = d1 * d4 - d3 * d2
    m_ab = (~assigned) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    denom_ab = d1[m_ab] - d3[m_ab]
    vv = np.where(np.abs(denom_ab) > 1e-30, d1[m_ab] / np.where(np.abs(denom_ab) > 1e-30, denom_ab, 1.0), 0.5)
    vv = np.clip(vv, 0.0, 1.0)
    u[m_ab] = 1.0 - vv
    v[m_ab] = vv
    assigned |= m_ab

    # Region C (vertex c)
    m_c = (~assigned) & (d6 >= 0.0) & (d5 <= d6)
    w[m_c] = 1.0
    assigned |= m_c

    # Region AC (edge ac)
    vb = d5 * d2 - d1 * d6
    m_ac = (~assigned) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    denom_ac = d2[m_ac] - d6[m_ac]
    ww = np.where(np.abs(denom_ac) > 1e-30, d2[m_ac] / np.where(np.abs(denom_ac) > 1e-30, denom_ac, 1.0), 0.5)
    ww = np.clip(ww, 0.0, 1.0)
    u[m_ac] = 1.0 - ww
    w[m_ac] = ww
    assigned |= m_ac

    # Region BC (edge bc)
    va = d3 * d6 - d5 * d4
    m_bc = (~assigned) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    denom_bc = (d4[m_bc] - d3[m_bc]) + (d5[m_bc] - d6[m_bc])
    ww = np.where(
        np.abs(denom_bc) > 1e-30,
        (d4[m_bc] - d3[m_bc]) / np.where(np.abs(denom_bc) > 1e-30, denom_bc, 1.0),
        0.5,
    )
    ww = np.clip(ww, 0.0, 1.0)
    v[m_bc] = 1.0 - ww
    w[m_bc] = ww
    assigned |= m_bc

    # Interior face region
    m_in = ~assigned
    if np.any(m_in):
        denom = va[m_in] + vb[m_in] + vc[m_in]
        inv = np.where(np.abs(denom) > 1e-30, 1.0 / np.where(np.abs(denom) > 1e-30, denom, 1.0), 0.0)
        vv = np.clip(vb[m_in] * inv, 0.0, 1.0)
        ww = np.clip(vc[m_in] * inv, 0.0, 1.0)
        uu = np.clip(1.0 - vv - ww, 0.0, 1.0)
        ss = np.maximum(uu + vv + ww, 1e-30)
        u[m_in] = uu / ss
        v[m_in] = vv / ss
        w[m_in] = ww / ss

    bary = np.column_stack((u, v, w))
    closest = u[:, None] * a + v[:, None] * b + w[:, None] * c
    return closest, bary


def _surface_projector(ref_pts: np.ndarray, ref_faces: np.ndarray, k_cand: int = 8):
    """Build a fast pure-SciPy closest-point-on-surface projector returning ``(proj_pts, proj_nrm)``."""
    rp = np.asarray(ref_pts, dtype=np.float64)
    rf = np.asarray(ref_faces, dtype=np.int64)
    tris = rp[rf]
    ctrs = tris.mean(axis=1)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm_len = np.linalg.norm(cross, axis=1)
    nrms = cross / np.maximum(nrm_len[:, None], 1e-30)
    tree = cKDTree(ctrs)
    k = max(1, min(int(k_cand), len(rf)))

    def project(q: np.ndarray, hint_nrm: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        qa = np.asarray(q, dtype=np.float64)
        single = qa.ndim == 1
        if single:
            qa = qa[None, :]
        _, idx = tree.query(qa, k=k)
        if k == 1:
            idx = idx[:, None]
        m = len(qa)
        rep_q = np.repeat(qa, k, axis=0)
        flat_idx = idx.ravel()
        cp, _ = _closest_points_on_triangles(rep_q, tris[flat_idx])
        d2 = np.sum((cp - rep_q) ** 2, axis=1).reshape(m, k)
        if hint_nrm is not None:
            hn = np.asarray(hint_nrm, dtype=np.float64)
            if single:
                hn = hn[None, :]
            dots = np.einsum("mki,mi->mk", nrms[idx], hn)
            # Mildly penalize opposite-side triangles on thin wings so nose/TE projections stay same-bank.
            d2 = np.where(dots < -0.1, d2 * 100.0 + 1e-6, d2)
        best = np.argmin(d2, axis=1)
        rows = np.arange(m)
        best_cp = cp.reshape(m, k, 3)[rows, best]
        best_n = nrms[idx[rows, best]]
        if single:
            return best_cp[0], best_n[0]
        return best_cp, best_n

    return project


def _compact_mesh(xyz: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(xyz, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    used, inv = np.unique(f, return_inverse=True)
    if len(used) == len(x) and np.array_equal(used, np.arange(len(x))):
        return x, f
    return x[used].copy(), inv.reshape(f.shape).astype(np.int64)


def _check_manifold_stats(xyz: np.ndarray, faces: np.ndarray, *, allow_y0_boundary: bool = False, tol: float = 1e-6) -> dict[str, Any]:
    """Audit edge manifoldness, winding consistency, degeneracy, and vertex valence."""
    x = np.asarray(xyz, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    ecount: dict[tuple[int, int], list[tuple[int, bool]]] = {}
    for fi, (a, b, c) in enumerate(f):
        ai, bi, ci = int(a), int(b), int(c)
        for u, v in ((ai, bi), (bi, ci), (ci, ai)):
            k = (u, v) if u < v else (v, u)
            ecount.setdefault(k, []).append((fi, u < v))
    non_manifold = sum(1 for v in ecount.values() if len(v) > 2)
    bad_winding = sum(1 for v in ecount.values() if len(v) == 2 and v[0][1] == v[1][1])
    b_edges = [k for k, v in ecount.items() if len(v) == 1]
    bad_boundary = (
        sum(1 for (u, v) in b_edges if abs(float(x[u, 1])) > tol or abs(float(x[v, 1])) > tol)
        if allow_y0_boundary
        else len(b_edges)
    )
    y0_pinch_tol = min(float(tol), 1e-8 * max(float(np.ptp(x, axis=0).max()) if len(x) else 1.0, 1.0))
    y0_pinch_edges = (
        sum(
            1
            for (u, v), fl in ecount.items()
            if len(fl) == 2 and abs(float(x[u, 1])) <= y0_pinch_tol and abs(float(x[v, 1])) <= y0_pinch_tol
        )
        if allow_y0_boundary
        else 0
    )
    tri = x[f]
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    degen = int(np.sum(area2 <= 1e-18))
    val = np.bincount(f.ravel(), minlength=len(x))
    return {
        "n_vertices": int(len(x)),
        "n_faces": int(len(f)),
        "non_manifold_edges": int(non_manifold),
        "bad_winding_edges": int(bad_winding),
        "open_edges": int(len(b_edges)),
        "bad_open_edges": int(bad_boundary),
        "y0_pinch_edges": int(y0_pinch_edges),
        "degenerate_faces": int(degen),
        "max_valence": int(val.max()) if len(val) else 0,
        "watertight": bool(
            non_manifold == 0 and bad_winding == 0 and bad_boundary == 0 and y0_pinch_edges == 0 and degen == 0
        ),
    }


def _flip_y0_interior_pinch_edges(
    xyz: np.ndarray,
    faces: np.ndarray,
    y0_tol: float,
    *,
    comp_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Flip any 2-face interior half-model edge whose both endpoints lie on ``y = 0``."""
    x = np.asarray(xyz, dtype=np.float64)
    f = np.array(faces, dtype=np.int64, copy=True)
    for _ in range(8):
        e2f: dict[tuple[int, int], list[int]] = defaultdict(list)
        for fi, (a, b, c) in enumerate(f):
            for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                e2f[(u, v) if u < v else (v, u)].append(fi)
        flipped = False
        used: set[int] = set()
        for (eu, ev), fl in e2f.items():
            if len(fl) != 2:
                continue
            if abs(float(x[eu, 1])) <= y0_tol and abs(float(x[ev, 1])) <= y0_tol:
                f0, f1 = fl
                if f0 in used or f1 in used:
                    continue
                t0, t1 = list(f[f0]), list(f[f1])
                w0 = next(w for w in t0 if w not in (eu, ev))
                w1 = next(w for w in t1 if w not in (eu, ev))
                if w0 == w1 or (min(w0, w1), max(w0, w1)) in e2f:
                    continue
                i_eu = t0.index(eu)
                ae, be = (eu, ev) if t0[(i_eu + 1) % 3] == ev else (ev, eu)
                f[f0] = [ae, w1, w0]
                f[f1] = [be, w0, w1]
                used.add(f0)
                used.add(f1)
                flipped = True
        if not flipped:
            break
    return f


def _solid_angle_winding_number(
    queries: np.ndarray,
    poly_xyz: np.ndarray,
    poly_faces: np.ndarray,
    *,
    batch_q: int = 256,
) -> np.ndarray:
    """Exact vectorized van Oosterom–Strackee winding number of closed oriented polyhedron."""
    q = np.asarray(queries, dtype=np.float64)
    tris = np.asarray(poly_xyz, dtype=np.float64)[np.asarray(poly_faces, dtype=np.int64)]
    bb_min = tris.min(axis=(0, 1))
    bb_max = tris.max(axis=(0, 1))
    out = np.zeros(len(q), dtype=np.float64)
    inside_bb = np.all((q >= bb_min) & (q <= bb_max), axis=1)
    cand_idx = np.flatnonzero(inside_bb)
    if len(cand_idx) == 0:
        return out
    n_f = len(tris)
    if len(cand_idx) * n_f >= 4096:
        import torch

        dev = _fast_geom_torch_device()
        eff_b = max(16, min(512 if dev.type == "cuda" else batch_q, 2_000_000 // max(n_f, 1)))
        with torch.no_grad():
            tris_t = torch.as_tensor(tris, dtype=torch.float64, device=dev)
            v0, v1, v2 = tris_t[:, 0], tris_t[:, 1], tris_t[:, 2]
            q_cand = torch.as_tensor(q[cand_idx], dtype=torch.float64, device=dev)
            res_c = torch.empty(len(cand_idx), dtype=torch.float64, device=dev)
            inv_2pi = 1.0 / (2.0 * math.pi)
            for s in range(0, len(cand_idx), eff_b):
                e = min(len(cand_idx), s + eff_b)
                qb = q_cand[s:e, None, :]
                a = v0[None, :, :] - qb
                b = v1[None, :, :] - qb
                c = v2[None, :, :] - qb
                la = torch.linalg.vector_norm(a, dim=2)
                lb = torch.linalg.vector_norm(b, dim=2)
                lc = torch.linalg.vector_norm(c, dim=2)
                cx = b[:, :, 1] * c[:, :, 2] - b[:, :, 2] * c[:, :, 1]
                cy = b[:, :, 2] * c[:, :, 0] - b[:, :, 0] * c[:, :, 2]
                cz = b[:, :, 0] * c[:, :, 1] - b[:, :, 1] * c[:, :, 0]
                num = a[:, :, 0] * cx + a[:, :, 1] * cy + a[:, :, 2] * cz
                ab = (a * b).sum(dim=2)
                bc = (b * c).sum(dim=2)
                ca = (c * a).sum(dim=2)
                den = la * lb * lc + ab * lc + bc * la + ca * lb
                res_c[s:e] = torch.atan2(num, den).sum(dim=1) * inv_2pi
            out[cand_idx] = res_c.cpu().numpy()
        return out

    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    for s in range(0, len(cand_idx), batch_q):
        sel = cand_idx[s : s + batch_q]
        qb = q[sel]  # [B, 3]
        a = v0[None, :, :] - qb[:, None, :]
        b = v1[None, :, :] - qb[:, None, :]
        c = v2[None, :, :] - qb[:, None, :]
        la = np.linalg.norm(a, axis=2)
        lb = np.linalg.norm(b, axis=2)
        lc = np.linalg.norm(c, axis=2)
        cx = b[:, :, 1] * c[:, :, 2] - b[:, :, 2] * c[:, :, 1]
        cy = b[:, :, 2] * c[:, :, 0] - b[:, :, 0] * c[:, :, 2]
        cz = b[:, :, 0] * c[:, :, 1] - b[:, :, 1] * c[:, :, 0]
        num = a[:, :, 0] * cx + a[:, :, 1] * cy + a[:, :, 2] * cz
        ab = (a * b).sum(axis=2)
        bc = (b * c).sum(axis=2)
        ca = (c * a).sum(axis=2)
        den = la * lb * lc + ab * lc + bc * la + ca * lb
        out[sel] = np.sum(np.arctan2(num, den), axis=1) / (2.0 * math.pi)
    return out


# ---------------------------------------------------------------------------
# 3. Paradigm 1: Optimal DP Advancing-Ribbon Triangulator & Streamline Loft
# ---------------------------------------------------------------------------

def detect_planform_kinks(
    y_knots: np.ndarray,
    x_le: np.ndarray,
    x_te: np.ndarray,
    *,
    angle_thresh_deg: float = 9.5,
    min_sep_frac: float = 0.08,
    window_frac: float = 0.038,
) -> np.ndarray:
    """Detect spanwise planform break/kink stations using windowed secant slope turning angles."""
    y = np.asarray(y_knots, dtype=np.float64)
    le = np.asarray(x_le, dtype=np.float64)
    te = np.asarray(x_te, dtype=np.float64)
    n = len(y)
    if n < 7:
        return np.zeros(0, dtype=np.float64)
    y_span = max(float(y[-1] - y[0]), 1e-9)
    w = max(2, min(int(round(float(window_frac) * n)), max(2, (n - 3) // 6)))
    turn = np.zeros(n, dtype=np.float64)
    for i in range(w, n - w):
        dy0 = max(float(y[i] - y[i - w]), 1e-12)
        dy1 = max(float(y[i + w] - y[i]), 1e-12)
        tle0 = math.atan2(float(le[i] - le[i - w]), dy0)
        tle1 = math.atan2(float(le[i + w] - le[i]), dy1)
        tte0 = math.atan2(float(te[i] - te[i - w]), dy0)
        tte1 = math.atan2(float(te[i + w] - te[i]), dy1)
        turn[i] = max(abs(tle1 - tle0), abs(tte1 - tte0))
    thresh = math.radians(float(angle_thresh_deg))
    min_sep = float(min_sep_frac) * y_span
    order = np.argsort(-turn)
    picked: list[float] = []
    for idx in order:
        if turn[idx] < thresh:
            break
        yk = float(y[idx])
        if yk - float(y[0]) < 0.06 * y_span or float(y[-1]) - yk < 0.06 * y_span:
            continue
        if all(abs(yk - p) >= min_sep for p in picked):
            picked.append(yk)
    return np.sort(np.asarray(picked, dtype=np.float64))


def build_dual_hex_cells(xyz: np.ndarray, faces: np.ndarray) -> list[np.ndarray]:
    """Build vertex-dual Voronoi/hexagonal polygon cells on a closed triangle manifold."""
    x = np.asarray(xyz, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    ctrs = x[f].mean(axis=1)
    v2f: list[list[int]] = [[] for _ in range(len(x))]
    for fi, (a, b, c) in enumerate(f):
        v2f[int(a)].append(fi)
        v2f[int(b)].append(fi)
        v2f[int(c)].append(fi)
    cells: list[np.ndarray] = []
    for vi, fl in enumerate(v2f):
        if len(fl) < 3:
            continue
        tris_v = f[fl]
        cross = np.cross(x[tris_v[:, 1]] - x[tris_v[:, 0]], x[tris_v[:, 2]] - x[tris_v[:, 0]])
        vn = cross.sum(axis=0)
        vnl = float(np.linalg.norm(vn))
        if vnl <= 1e-18:
            continue
        vn /= vnl
        ref = np.array([1.0, 0.0, 0.0]) if abs(vn[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(vn, ref); t1 /= max(float(np.linalg.norm(t1)), 1e-18)
        t2 = np.cross(vn, t1)
        rel = ctrs[fl] - x[vi]
        ang = np.arctan2(rel @ t2, rel @ t1)
        order = np.argsort(ang)
        cells.append(ctrs[np.asarray(fl)[order]])
    return cells


def mesh_sections_universal(
    y_stations: np.ndarray,
    x_u: np.ndarray,
    z_u: np.ndarray,
    x_l: np.ndarray,
    z_l: np.ndarray,
    *,
    target_faces: int | None = None,
    half_model: bool | None = None,
    min_half_thickness_ratio: float | None = None,
    return_meta: bool = False,
):
    """Unified geometry-driven Gmsh 5.0.0 mesher for section-defined wings (OptiWing3D, PROWIM, etc.)."""
    geom = Geometry3D.from_sections(y_stations, x_u, z_u, x_l, z_l)
    return mesh_geometry_universal(
        geom,
        target_faces=target_faces,
        half_model=half_model,
        min_half_thickness_ratio=min_half_thickness_ratio,
        return_meta=return_meta,
    )


def mesh_analytical_planform_universal(
    y_probe: np.ndarray,
    x_le_probe: np.ndarray,
    x_te_probe: np.ndarray,
    section_fn,
    *,
    method: str = "gmsh5_unified_geom",
    target_faces: int | None = None,
    half_model: bool | None = None,
    chord: int = 22,
    span: int = 26,
    taper_bias: float = 0.44,
    clustering: float = 0.62,
    max_count_step: int = 3,
    kink_y: float | None = None,
    return_meta: bool = False,
):
    """Thin adapter routing analytical planforms into ``mesh_geometry_universal``."""
    del chord, span, taper_bias, clustering, max_count_step, kink_y
    if method not in ("gmsh5_unified_geom", "gmsh5_collar_frontal"):
        raise ValueError(
            f"Retired meshing method {method!r}; use unified 'gmsh5_unified_geom' via mesh_geometry_universal."
        )
    geom = Geometry3D.from_planform(y_probe, x_le_probe, x_te_probe, section_fn)
    return mesh_geometry_universal(
        geom,
        target_faces=target_faces,
        half_model=half_model,
        return_meta=return_meta,
    )


def slice_surface_universal(
    pts: np.ndarray,
    faces: np.ndarray,
    *,
    method: str = "gmsh5_unified_geom",
    target_faces: int | None = None,
    half_model: bool | None = None,
    chord: int = 22,
    span: int = 36,
    clustering: float = 0.64,
    taper_bias: float = 0.42,
    tip_clip: float | None = None,
    min_half_thickness_ratio: float | None = None,
    max_count_step: int = 3,
    kink_y: float | None = None,
    streamline_blend: float = 0.55,
    remesh_iters: int = 2,
    smooth_iters: int = 3,
    protect_le: int = 2,
    protect_te: int = 2,
    return_meta: bool = False,
):
    """Thin adapter routing watertight ``+y`` CFD surfaces into ``mesh_geometry_universal``."""
    del chord, span, clustering, taper_bias, max_count_step, kink_y, streamline_blend, remesh_iters, smooth_iters, protect_le, protect_te
    if method not in ("gmsh5_unified_geom", "gmsh5_collar_frontal"):
        raise ValueError(
            f"Retired meshing method {method!r}; use unified 'gmsh5_unified_geom' via mesh_geometry_universal."
        )
    if tip_clip is not None:
        raise ValueError(
            "Explicit tip_clip slicing is retired; pass unclipped surfaces to mesh_geometry_universal / mesh_exposed_skin."
        )
    return mesh_geometry_universal(
        Geometry3D.from_surface(pts, faces),
        target_faces=target_faces,
        half_model=half_model,
        min_half_thickness_ratio=min_half_thickness_ratio,
        return_meta=return_meta,
    )


def _collapse_half_slivers_safe(
    xh: np.ndarray,
    fh: np.ndarray,
    *,
    h_min_collapse: float,
    y0_tol: float,
    h_base: float | None = None,
    ar_trigger: float = 11.0,
    max_ar_after: float = 16.0,
    max_passes: int = 5,
    comp_ids: np.ndarray | None = None,
):
    """Link-condition and valence-pouch-guarded short-edge & micro-face collapse on an open ``y>=0`` half-wall."""
    pts = [p.copy() for p in np.asarray(xh, dtype=np.float64)]
    tris = [[int(a), int(b), int(c)] for a, b, c in np.asarray(fh, dtype=np.int64)]
    alive = [True] * len(tris)
    comp_arr = np.asarray(comp_ids, dtype=np.int64) if comp_ids is not None else None
    h_base_eff = float(h_base) if h_base is not None else float(h_min_collapse) * 8.0

    def _nrm(t: list[int]) -> np.ndarray:
        cr = np.cross(pts[t[1]] - pts[t[0]], pts[t[2]] - pts[t[0]])
        ln = float(np.linalg.norm(cr))
        return cr / ln if ln > 1e-24 else np.zeros(3, dtype=np.float64)

    def _area(t: list[int]) -> float:
        return 0.5 * float(np.linalg.norm(np.cross(pts[t[1]] - pts[t[0]], pts[t[2]] - pts[t[0]])))

    def _ar(t: list[int]) -> float:
        p0, p1, p2 = pts[t[0]], pts[t[1]], pts[t[2]]
        e0 = float(np.linalg.norm(p1 - p0))
        e1 = float(np.linalg.norm(p2 - p1))
        e2 = float(np.linalg.norm(p0 - p2))
        a2 = float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
        return max(e0, e1, e2) ** 2 / max(a2, 1e-24)

    for _pass in range(max(1, int(max_passes))):
        changed = 0
        v2f: dict[int, set[int]] = defaultdict(set)
        e2f: dict[tuple[int, int], list[int]] = defaultdict(list)
        f_area: dict[int, float] = {}
        for fi, t in enumerate(tris):
            if not alive[fi]:
                continue
            f_area[fi] = _area(t)
            for w in t:
                v2f[w].add(fi)
            for u, v in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                e2f[(u, v) if u < v else (v, u)].append(fi)
        seam_edges: set[tuple[int, int]] = set()
        seam_adj: dict[int, set[int]] = defaultdict(set)
        if comp_arr is not None:
            for (eu, ev), fl in e2f.items():
                if len(fl) == 2 and int(comp_arr[fl[0]]) != int(comp_arr[fl[1]]):
                    seam_edges.add((eu, ev))
                    seam_adj[eu].add(ev)
                    seam_adj[ev].add(eu)

        def _is_collinear_seam_vertex(vid: int, dot_lim: float = -0.96) -> bool:
            nbrs_s = list(seam_adj.get(vid, ()))
            if len(nbrs_s) != 2:
                return False
            d0 = pts[nbrs_s[0]] - pts[vid]
            d1 = pts[nbrs_s[1]] - pts[vid]
            l0, l1 = float(np.linalg.norm(d0)), float(np.linalg.norm(d1))
            if l0 <= 1e-18 or l1 <= 1e-18:
                return False
            return float(np.dot(d0 / l0, d1 / l1)) < dot_lim

        med_area = float(np.median(list(f_area.values()))) if f_area else 0.0

        micro_edges: set[tuple[int, int]] = set()
        if med_area > 0.0:
            for fi, ar_val in f_area.items():
                if ar_val < 0.02 * med_area:
                    t = tris[fi]
                    es = [
                        (float(np.linalg.norm(pts[b] - pts[a])), (a, b) if a < b else (b, a))
                        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))
                    ]
                    es.sort(key=lambda item: item[0])
                    if es[0][0] < 0.85 * h_base_eff:
                        micro_edges.add(es[0][1])

        cands: list[tuple[float, int, int]] = []
        for (u, v), fl in e2f.items():
            el = float(np.linalg.norm(pts[v] - pts[u]))
            max_ar = max(_ar(tris[fi]) for fi in fl)
            if (
                el < h_min_collapse
                or (max_ar > ar_trigger and el < 3.0 * h_min_collapse)
                or (max_ar > 25.0 and el < 3.5 * h_min_collapse)
                or ((u, v) in micro_edges and el < 0.85 * h_base_eff)
                or (comp_arr is not None and (u, v) in seam_edges and max_ar > 25.0)
            ):
                cands.append((el, u, v))
        cands.sort()

        for _, u, v in cands:
            fu = [fi for fi in v2f[u] if alive[fi]]
            fv = [fi for fi in v2f[v] if alive[fi]]
            if not fu or not fv:
                continue
            fv_set = set(fv)
            shared = [fi for fi in fu if fi in fv_set]
            if len(shared) not in (1, 2):
                continue

            def _is_live_b(vid: int) -> bool:
                cnt: dict[tuple[int, int], int] = defaultdict(int)
                for fi in v2f[vid]:
                    if not alive[fi]:
                        continue
                    t = tris[fi]
                    for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                        if a == vid or b == vid:
                            cnt[(a, b) if a < b else (b, a)] += 1
                return any(c == 1 for c in cnt.values())

            bu, bv = _is_live_b(u), _is_live_b(v)
            if len(shared) == 2 and bu and bv:
                continue
            if len(shared) == 1 and not (bu and bv):
                continue

            nu = {w for fi in fu for w in tris[fi] if w not in (u, v)}
            nv = {w for fi in fv for w in tris[fi] if w not in (u, v)}
            common = nu & nv
            if len(common) != len(shared):
                continue
            # Valence pouch guard: boundary vertices remain valid down to valence 2 (-> 1),
            # whereas interior vertices form double-covered pouches if reduced from valence 3 (-> 2).
            if any(
                sum(1 for fi in v2f[w] if alive[fi]) <= (2 if _is_live_b(w) else 3)
                for w in common
            ):
                continue

            def _is_te(vid: int) -> bool:
                ev: dict[tuple[int, int], list[int]] = defaultdict(list)
                for fi in v2f[vid]:
                    if not alive[fi]:
                        continue
                    t = tris[fi]
                    for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                        if a == vid or b == vid:
                            ev[(a, b) if a < b else (b, a)].append(fi)
                return any(
                    len(fl) == 2 and float(np.dot(_nrm(tris[fl[0]]), _nrm(tris[fl[1]]))) < -0.35
                    for fl in ev.values()
                )

            tu, tv = _is_te(u), _is_te(v)
            max_ar_sh = max(_ar(tris[fi]) for fi in shared)
            is_extreme_micro = (med_area > 0.0 and min(f_area[fi] for fi in shared) < 0.005 * med_area) or (max_ar_sh > 25.0)
            su_on = (comp_arr is not None) and bool(seam_adj.get(u))
            sv_on = (comp_arr is not None) and bool(seam_adj.get(v))
            if su_on or sv_on:
                ek_uv = (u, v) if u < v else (v, u)
                if su_on and sv_on:
                    if ek_uv not in seam_edges:
                        continue
                    dot_lim = -0.76 if max_ar_sh > 10.5 else (-0.92 if is_extreme_micro else -0.96)
                    cu_ok = (not bu) and _is_collinear_seam_vertex(u, dot_lim)
                    cv_ok = (not bv) and _is_collinear_seam_vertex(v, dot_lim)
                    candidates = []
                    if cv_ok:
                        candidates.append((u, v, pts[u].copy()))
                    if cu_ok:
                        candidates.append((v, u, pts[v].copy()))
                    if cu_ok and cv_ok:
                        candidates.append((u, v, 0.5 * (pts[u] + pts[v])))
                    if not candidates:
                        continue
                elif su_on:
                    if bv or (tv and not is_extreme_micro):
                        continue
                    candidates = [(u, v, pts[u].copy())]
                else:
                    if bu or (tu and not is_extreme_micro):
                        continue
                    candidates = [(v, u, pts[v].copy())]
            else:
                if not is_extreme_micro and (bu or tu) and (bv or tv) and len(shared) == 2 and not (tu and tv):
                    continue
                if bu and not bv:
                    candidates = [(u, v, pts[u].copy())]
                elif bv and not bu:
                    candidates = [(v, u, pts[v].copy())]
                elif tu and not tv:
                    candidates = [(u, v, pts[u].copy())]
                elif tv and not tu:
                    candidates = [(v, u, pts[v].copy())]
                else:
                    mid_p = 0.5 * (pts[u] + pts[v])
                    if bu and bv and abs(pts[u][1]) <= y0_tol and abs(pts[v][1]) <= y0_tol:
                        mid_p[1] = 0.0
                    candidates = [(u, v, pts[u].copy()), (v, u, pts[v].copy()), (u, v, mid_p)]

            mod_all = [fi for fi in (set(fu) | set(fv)) if fi not in shared]
            old_n = {fi: _nrm(tris[fi]) for fi in mod_all}
            max_ar_eff = max(28.0, max_ar_after) if is_extreme_micro else max_ar_after
            best_choice = None
            best_worst_ar = float("inf")
            for k_c, r_c, p_c in candidates:
                old_pk = pts[k_c].copy()
                pts[k_c] = p_c
                ok_c = True
                worst_ar = 0.0
                seen_sets: set[frozenset[int]] = set()
                for fi in mod_all:
                    nt = [k_c if w == r_c else w for w in tris[fi]]
                    fkey = frozenset(nt)
                    if len(fkey) < 3 or fkey in seen_sets:
                        ok_c = False
                        break
                    seen_sets.add(fkey)
                    if float(np.dot(_nrm(nt), old_n[fi])) < 0.40:
                        ok_c = False
                        break
                    new_ar_f = _ar(nt)
                    if new_ar_f > max(max_ar_eff, _ar(tris[fi]) * 1.05):
                        ok_c = False
                        break
                    if new_ar_f > worst_ar:
                        worst_ar = new_ar_f
                pts[k_c] = old_pk
                if ok_c and worst_ar < best_worst_ar:
                    best_worst_ar = worst_ar
                    best_choice = (k_c, r_c, p_c)
            if best_choice is None:
                continue
            keep, rem, p_new = best_choice
            pts[keep] = p_new
            for fi in shared:
                alive[fi] = False
                for w in tris[fi]:
                    v2f[w].discard(fi)
            if comp_arr is not None:
                ek_uv = (u, v) if u < v else (v, u)
                seam_edges.discard(ek_uv)
                seam_adj[keep].discard(rem)
                for nb_s in list(seam_adj.get(rem, ())):
                    seam_adj[nb_s].discard(rem)
                    if nb_s != keep:
                        seam_adj[nb_s].add(keep)
                        seam_adj[keep].add(nb_s)
                        old_ek = (rem, nb_s) if rem < nb_s else (nb_s, rem)
                        new_ek = (keep, nb_s) if keep < nb_s else (nb_s, keep)
                        seam_edges.discard(old_ek)
                        seam_edges.add(new_ek)
                seam_adj.pop(rem, None)
            for fi in mod_all:
                if rem in tris[fi]:
                    tris[fi] = [keep if w == rem else w for w in tris[fi]]
                    v2f[keep].add(fi)
            v2f[rem].clear()
            changed += 1
        if changed == 0:
            break

    out_f = np.asarray([t for fi, t in enumerate(tris) if alive[fi]], dtype=np.int64)
    out_x = np.asarray(pts, dtype=np.float64)
    xc, fc = _compact_mesh(out_x, out_f)
    if comp_arr is not None:
        out_comp = np.asarray([int(comp_arr[fi]) for fi, _ in enumerate(tris) if alive[fi]], dtype=np.int64)
        return xc, fc, out_comp
    return xc, fc


def _eliminate_obtuse_half_slivers(
    xh: np.ndarray,
    fh: np.ndarray,
    *,
    ar_thresh: float = 11.0,
    obtuse_deg: float = 125.0,
    y0_tol: float = 1e-4,
    h_min_collapse: float = 1e-4,
    h_base: float | None = None,
    smooth_iters: int = 2,
    comp_ids: np.ndarray | None = None,
):
    """Eliminate OCC seam obtuse slivers via longest-edge flip/split + safe re-collapse."""
    pts = [p.copy() for p in np.asarray(xh, dtype=np.float64)]
    tris = [[int(a), int(b), int(c)] for a, b, c in np.asarray(fh, dtype=np.int64)]
    alive = [True] * len(tris)
    comp_list = [int(c) for c in comp_ids] if comp_ids is not None else None
    cos_obt = math.cos(math.radians(float(obtuse_deg)))

    def _nrm(t: list[int]) -> np.ndarray:
        cr = np.cross(pts[t[1]] - pts[t[0]], pts[t[2]] - pts[t[0]])
        ln = float(np.linalg.norm(cr))
        return cr / ln if ln > 1e-24 else np.zeros(3, dtype=np.float64)

    def _ar(t: list[int]) -> float:
        p0, p1, p2 = pts[t[0]], pts[t[1]], pts[t[2]]
        e0 = float(np.linalg.norm(p1 - p0))
        e1 = float(np.linalg.norm(p2 - p1))
        e2 = float(np.linalg.norm(p0 - p2))
        a2 = float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
        return max(e0, e1, e2) ** 2 / max(a2, 1e-24)

    def _longest_edge_and_cos(t: list[int]) -> tuple[int, int, int, float]:
        edges = [(t[0], t[1], t[2]), (t[1], t[2], t[0]), (t[2], t[0], t[1])]
        best_l = -1.0
        best = edges[0]
        for a, b, c in edges:
            el = float(np.linalg.norm(pts[b] - pts[a]))
            if el > best_l:
                best_l = el
                best = (a, b, c)
        a, b, c = best
        va = pts[a] - pts[c]
        vb = pts[b] - pts[c]
        la, lb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
        cos_a = float(np.dot(va, vb) / max(la * lb, 1e-24))
        return a, b, c, cos_a

    # Pass 1: link-safe diagonal flips + longest-edge conformal splits on obtuse slivers,
    # collapsing tiny intermediate altitude edges immediately after each round.
    for _round in range(2):
        e2f: dict[tuple[int, int], list[int]] = defaultdict(list)
        for fi, t in enumerate(tris):
            if not alive[fi]:
                continue
            for u, v in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                e2f[(u, v) if u < v else (v, u)].append(fi)

        bad_faces = [
            (fi, _ar(t)) for fi, t in enumerate(tris)
            if alive[fi] and _ar(t) > float(ar_thresh)
        ]
        bad_faces.sort(key=lambda item: -item[1])
        if not bad_faces:
            break

        any_split_or_flip = False
        for fi, _ in bad_faces:
            if not alive[fi]:
                continue
            t0 = tris[fi]
            if _ar(t0) <= float(ar_thresh):
                continue
            a, b, c0, cos_obt_val = _longest_edge_and_cos(t0)
            ek = (a, b) if a < b else (b, a)
            fl = [x for x in e2f.get(ek, []) if alive[x]]
            if len(fl) == 2:
                f_other = fl[1] if fl[0] == fi else fl[0]
                t1 = tris[f_other]
                if a not in t1 or b not in t1:
                    continue
                c1 = next(w for w in t1 if w not in (a, b))
                if c0 == c1:
                    continue
                # Try flipping (a, b) -> (c0, c1) first if same component, smooth, and improving
                n0, n1 = _nrm(t0), _nrm(t1)
                ek_new = (c0, c1) if c0 < c1 else (c1, c0)
                same_comp = (comp_list is None) or (comp_list[fi] == comp_list[f_other])
                if (
                    same_comp
                    and float(np.dot(n0, n1)) > 0.72
                    and not any(alive[x] for x in e2f.get(ek_new, []))
                ):
                    nt0 = [a, c1, c0]
                    nt1 = [b, c0, c1]
                    if (
                        float(np.dot(_nrm(nt0), n0)) > 0.65
                        and float(np.dot(_nrm(nt1), n1)) > 0.65
                        and max(_ar(nt0), _ar(nt1)) < min(max(_ar(t0), _ar(t1)) * 0.80, 12.0)
                    ):
                        tris[fi] = nt0
                        tris[f_other] = nt1
                        e2f.pop(ek, None)
                        e2f[ek_new] = [fi, f_other]
                        for ek_mod, f_old, f_new in (
                            ((min(a, c1), max(a, c1)), f_other, fi),
                            ((min(b, c0), max(b, c0)), fi, f_other),
                        ):
                            if ek_mod in e2f:
                                e2f[ek_mod] = [f_new if x == f_old else x for x in e2f[ek_mod]]
                        any_split_or_flip = True
                        continue
                # Split obtuse slivers (> 125 deg) or acute isosceles needle fans (e_mid > 2.5 * e_short)
                e_lens_t = sorted((
                    float(np.linalg.norm(pts[t0[1]] - pts[t0[0]])),
                    float(np.linalg.norm(pts[t0[2]] - pts[t0[1]])),
                    float(np.linalg.norm(pts[t0[0]] - pts[t0[2]])),
                ))
                is_acute_needle = (_ar(t0) > float(ar_thresh)) and (e_lens_t[1] > 2.5 * max(e_lens_t[0], 1e-18))
                if cos_obt_val < cos_obt or is_acute_needle:
                    mid = 0.5 * (pts[a] + pts[b])
                    m_id = len(pts)
                    pts.append(mid)
                    alive[fi] = alive[f_other] = False
                    new_ts = ([a, m_id, c0], [m_id, b, c0], [b, m_id, c1], [m_id, a, c1])
                    new_cs = (
                        [comp_list[fi], comp_list[fi], comp_list[f_other], comp_list[f_other]]
                        if comp_list is not None
                        else None
                    )
                    for idx_n, nt in enumerate(new_ts):
                        nfi = len(tris)
                        tris.append(nt)
                        alive.append(True)
                        if new_cs is not None:
                            comp_list.append(new_cs[idx_n])
                        for p0, p1 in ((nt[0], nt[1]), (nt[1], nt[2]), (nt[2], nt[0])):
                            ekk = (p0, p1) if p0 < p1 else (p1, p0)
                            e2f[ekk] = [x for x in e2f.get(ekk, []) if alive[x]] + [nfi]
                    any_split_or_flip = True
            elif len(fl) == 1 and cos_obt_val < cos_obt:
                # 1-to-2 split on y=0 symmetry boundary edge
                mid = 0.5 * (pts[a] + pts[b])
                if abs(pts[a][1]) <= y0_tol and abs(pts[b][1]) <= y0_tol:
                    mid[1] = 0.0
                m_id = len(pts)
                pts.append(mid)
                alive[fi] = False
                for nt in ([a, m_id, c0], [m_id, b, c0]):
                    nfi = len(tris)
                    tris.append(nt)
                    alive.append(True)
                    if comp_list is not None:
                        comp_list.append(comp_list[fi])
                    for p0, p1 in ((nt[0], nt[1]), (nt[1], nt[2]), (nt[2], nt[0])):
                        ekk = (p0, p1) if p0 < p1 else (p1, p0)
                        e2f[ekk] = [x for x in e2f.get(ekk, []) if alive[x]] + [nfi]
                any_split_or_flip = True

        if not any_split_or_flip:
            break
        out_f_r = np.asarray([t for fi, t in enumerate(tris) if alive[fi]], dtype=np.int64)
        out_x_r = np.asarray(pts, dtype=np.float64)
        xr_c, fr_c = _compact_mesh(out_x_r, out_f_r)
        if comp_list is not None:
            comp_r = np.asarray([comp_list[fi] for fi, _ in enumerate(tris) if alive[fi]], dtype=np.int64)
            xr_c, fr_c, comp_r_out = _collapse_half_slivers_safe(
                xr_c, fr_c, h_min_collapse=h_min_collapse * 1.4, y0_tol=y0_tol, h_base=h_base,
                ar_trigger=ar_thresh, max_passes=3, comp_ids=comp_r,
            )
            comp_list = [int(c) for c in comp_r_out]
        else:
            xr_c, fr_c = _collapse_half_slivers_safe(
                xr_c, fr_c, h_min_collapse=h_min_collapse * 1.4, y0_tol=y0_tol, h_base=h_base,
                ar_trigger=ar_thresh, max_passes=3,
            )
        pts = [p_i.copy() for p_i in xr_c]
        tris = [[int(a), int(b), int(c)] for a, b, c in fr_c]
        alive = [True] * len(tris)

    xh2 = np.asarray(pts, dtype=np.float64)
    fh2 = np.asarray(tris, dtype=np.int64)
    out_comp2: np.ndarray | None = np.asarray(comp_list, dtype=np.int64) if comp_list is not None else None

    # Gentle tangential Laplacian smoothing on strictly smooth unlocked interior vertices
    if int(smooth_iters) > 0:
        pts_s = xh2.copy()
        f_s = fh2
        tri_s = pts_s[f_s]
        cr_s = np.cross(tri_s[:, 1] - tri_s[:, 0], tri_s[:, 2] - tri_s[:, 0])
        nrm_s = cr_s / np.maximum(np.linalg.norm(cr_s, axis=1, keepdims=True), 1e-30)
        e2f_s: dict[tuple[int, int], list[int]] = defaultdict(list)
        v2f_s: list[list[int]] = [[] for _ in range(len(pts_s))]
        adj_s: list[set[int]] = [set() for _ in range(len(pts_s))]
        for fi, (a, b, c) in enumerate(f_s):
            ai, bi, ci = int(a), int(b), int(c)
            v2f_s[ai].append(fi); v2f_s[bi].append(fi); v2f_s[ci].append(fi)
            for u, v in ((ai, bi), (bi, ci), (ci, ai)):
                e2f_s[(u, v) if u < v else (v, u)].append(fi)
                adj_s[u].add(v); adj_s[v].add(u)
        locked: set[int] = set()
        for (u, v), fl in e2f_s.items():
            if (
                len(fl) != 2
                or float(np.dot(nrm_s[fl[0]], nrm_s[fl[1]])) < 0.85
                or (out_comp2 is not None and int(out_comp2[fl[0]]) != int(out_comp2[fl[1]]))
            ):
                locked.add(u); locked.add(v)
        free_vs = [vi for vi in range(len(pts_s)) if vi not in locked and adj_s[vi]]
        for _ in range(int(smooth_iters)):
            for vi in free_vs:
                nbrs = list(adj_s[vi])
                fl = v2f_s[vi]
                vn = nrm_s[fl].mean(axis=0)
                vnl = float(np.linalg.norm(vn))
                if vnl <= 1e-18:
                    continue
                vn /= vnl
                avg = pts_s[nbrs].mean(axis=0)
                disp = avg - pts_s[vi]
                disp_tan = disp - float(np.dot(disp, vn)) * vn
                cand = pts_s[vi] + 0.40 * disp_tan
                old_p = pts_s[vi].copy()
                pts_s[vi] = cand
                ok = True
                for fi in fl:
                    a, b, c = f_s[fi]
                    cr_n = np.cross(pts_s[b] - pts_s[a], pts_s[c] - pts_s[a])
                    ln_n = float(np.linalg.norm(cr_n))
                    if ln_n <= 1e-20 or float(np.dot(cr_n / ln_n, nrm_s[fi])) < 0.70:
                        ok = False
                        break
                    e0 = float(np.linalg.norm(pts_s[b] - pts_s[a]))
                    e1 = float(np.linalg.norm(pts_s[c] - pts_s[b]))
                    e2 = float(np.linalg.norm(pts_s[a] - pts_s[c]))
                    if max(e0, e1, e2) ** 2 / ln_n > 15.0:
                        ok = False
                        break
                if not ok:
                    pts_s[vi] = old_p
        xh2 = pts_s
    if out_comp2 is not None:
        return xh2, fh2, out_comp2
    return xh2, fh2


def _ring_is_symmetric_plane_fin(le_arr: np.ndarray) -> bool:
    """Detect a centerline vertical lifting spine purely from 3D leading-edge coordinates."""
    if len(le_arr) < 2:
        return False
    z_span = float(np.ptp(le_arr[:, 2]))
    y_span = float(np.ptp(le_arr[:, 1]))
    max_abs_y = float(np.max(np.abs(le_arr[:, 1])))
    return z_span > 1e-12 and max_abs_y <= 1e-4 * max(z_span, 1e-30) and z_span > 5.0 * y_span


def freeass_spec_to_geometry3d(spec: dict[str, Any]) -> Geometry3D:
    """Convert a ``dpanel.freeass_aircraft.v1`` dict into pure-coordinate ``Geometry3D``.

    Strictly strips ALL non-geometric metadata (``family``, ``role``, ``type``, ``parent``,
    ``tip_parent``, ``sym``, ``geom_id``, ``scale_m``, ``reference_area``, ``reference_chord``,
    ``reference_point``). Evaluates closed sharp-TE section rings (zero artificial ``te_bevel``).
    """
    solids: list[LoftedSolid3D] = []
    for comp in spec["components"]:
        g = comp.get("geometry", {})
        if "half_width" in g and "origin_xyz" in g:
            orig = np.asarray(g["origin_xyz"], dtype=np.float64)
            L = float(g["length"])
            xf = np.asarray(g["x_frac"], dtype=np.float64)
            hw = np.asarray(g["half_width"], dtype=np.float64)
            hu = np.asarray(g["half_height_up"], dtype=np.float64)
            hd = np.asarray(g["half_height_down"], dtype=np.float64)
            cz = np.asarray(g["center_z"], dtype=np.float64)
            sm = np.clip(np.asarray(g["super_m"], dtype=np.float64), 1.2, 8.0)
            sn = np.clip(np.asarray(g["super_n"], dtype=np.float64), 1.2, 8.0)
            th = np.linspace(0.0, 2.0 * math.pi, 37)[:-1]
            ct_a, st_a = np.cos(th), np.sin(th)
            rings_f: list[np.ndarray] = []
            r_peak = max(float(np.max(hw)), float(np.max(0.5 * (hu + hd))))
            r_tip_floor = max(3.5e-3 * L, 0.08 * r_peak)
            for j in range(len(xf)):
                r_floor_j = r_tip_floor if j in (0, len(xf) - 1) else 2e-3 * L
                r_hw = max(float(hw[j]), r_floor_j)
                r_hu = max(float(hu[j]), r_floor_j)
                r_hd = max(float(hd[j]), r_floor_j)
                yr = r_hw * np.sign(ct_a) * np.maximum(np.abs(ct_a), 1e-12) ** (2.0 / float(sm[j]))
                hh = np.where(st_a >= 0.0, r_hu, r_hd)
                zr = float(cz[j]) + hh * np.sign(st_a) * np.maximum(np.abs(st_a), 1e-12) ** (2.0 / float(sn[j]))
                rings_f.append(
                    np.column_stack((np.full_like(yr, orig[0] + float(xf[j]) * L), orig[1] + yr, orig[2] + zr))
                )
            solids.append(LoftedSolid3D(tuple(rings_f)))
        elif "cst" in g and "le_world" in g:
            le_arr = np.asarray(g["le_world"], dtype=np.float64)
            ch_arr = np.asarray(g["chord"], dtype=np.float64)
            tw_arr = np.asarray(g["twist_radians"], dtype=np.float64)
            fr_arr = np.asarray(g["frame_world"], dtype=np.float64)
            cst_arr = np.asarray(g["cst"], dtype=np.float64)
            is_ctr_fin = _ring_is_symmetric_plane_fin(le_arr)
            n_xi = 65
            xi = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_xi)))
            rings_w: list[np.ndarray] = []
            for si in range(len(ch_arr)):
                le_pt = le_arr[si].copy()
                ch = float(ch_arr[si])
                tw = 0.0 if is_ctr_fin else float(tw_arr[si])
                fr = float(fr_arr[si])
                if is_ctr_fin:
                    le_pt[1] = 0.0
                    cf, sf = 0.0, (1.0 if fr >= 0.0 else -1.0)
                elif si in (0, len(ch_arr) - 1) and abs(float(le_pt[1])) <= 1e-5 * max(ch, 1e-30):
                    # Keep symmetry-plane wing root sections strictly in y = 0 (zero tilted overhang crescent)
                    le_pt[1] = 0.0
                    cf, sf = 1.0, 0.0
                else:
                    cf, sf = math.cos(fr), math.sin(fr)
                ct, st = math.cos(tw), math.sin(tw)
                zu, zl = eval_kulfan_cst(cst_arr[si], xi, closed_te=True)
                zm = 0.5 * (zu + zl)
                ht = 0.5 * (zu - zl)
                if is_ctr_fin:
                    # Exact y=0 mirror symmetry on centerline vertical fins
                    zm = np.zeros_like(zm)
                ht_in = np.maximum(ht[1:-1], 2.5e-4)
                ht_clean = ht.copy()
                ht_clean[1:-1] = ht_in
                ht_clean[0] = 0.0
                ht_clean[-1] = 0.0
                zu_c, zl_c = zm + ht_clean, zm - ht_clean

                def _to_w(xl_v: np.ndarray, zn_v: np.ndarray) -> np.ndarray:
                    lx = ct * xl_v + st * zn_v
                    ln = -st * xl_v + ct * zn_v
                    return np.column_stack((lx, -sf * ln, cf * ln)) + le_pt

                up = _to_w(ch * xi, ch * zu_c)[::-1]
                lo = _to_w(ch * xi, ch * zl_c)
                rings_w.append(np.vstack((up, lo[1:-1])))
            solids.append(LoftedSolid3D(tuple(rings_w)))
    if not solids:
        raise ValueError("No valid solid bodies extracted from freeAss spec")
    return Geometry3D.from_solids(solids)


def _classify_lofted_ring_geom(sections: tuple[np.ndarray, ...]) -> dict[str, Any]:
    """Pure-geometry classification of a lofted solid into ``lifting_foil`` vs ``smooth_tube``."""
    n_s = len(sections)
    turn_degs = []
    chords = []
    le_pts = []
    te_pts = []
    thks = []
    up_curves = []
    lo_curves = []
    for ring in sections:
        x_vals = ring[:, 0]
        i_le = int(np.argmin(x_vals))
        i_te = int(np.argmax(x_vals))
        p_le = ring[i_le]
        p_te = ring[i_te]
        ch = max(float(np.linalg.norm(p_te - p_le)), 1e-8)
        m = len(ring)
        p_prev = ring[(i_te - 1) % m]
        p_next = ring[(i_te + 1) % m]
        v1 = p_prev - p_te
        v2 = p_next - p_te
        l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if l1 > 1e-12 and l2 > 1e-12:
            cos_int = float(np.clip(np.dot(v1, v2) / (l1 * l2), -1.0, 1.0))
            turn_deg = 180.0 - math.degrees(math.acos(cos_int))
        else:
            turn_deg = 0.0
        turn_degs.append(turn_deg)
        chords.append(ch)
        le_pts.append(p_le)
        te_pts.append(p_te)
        # Reorder ring starting at i_te -> chain_a -> i_le -> chain_b -> i_te
        n_a = (i_le - i_te) % m
        chain_a = np.asarray([ring[(i_te + k) % m] for k in range(n_a + 1)], dtype=np.float64)[::-1]
        n_b = (i_te - i_le) % m
        chain_b = np.asarray([ring[(i_le + k) % m] for k in range(n_b + 1)], dtype=np.float64)
        # Approximate section thickness as max distance between corresponding normalized stations
        u_q = np.linspace(0.0, 1.0, 17)
        def _interp_c(ch_pts: np.ndarray) -> np.ndarray:
            d = np.linalg.norm(ch_pts - ch_pts[0], axis=1)
            s_c = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ch_pts, axis=0), axis=1))]
            s_c /= max(float(s_c[-1]), 1e-12)
            return np.column_stack([np.interp(u_q, s_c, ch_pts[:, ax]) for ax in range(3)])
        ca_u = _interp_c(chain_a)
        cb_u = _interp_c(chain_b)
        thk = float(np.max(np.linalg.norm(ca_u - cb_u, axis=1)))
        thks.append(thk)
        up_curves.append(chain_a)
        lo_curves.append(chain_b)

    med_turn = float(np.median(turn_degs))
    ch_arr = np.asarray(chords, dtype=np.float64)
    thk_arr = np.asarray(thks, dtype=np.float64)
    tc_med = float(np.median(thk_arr / np.maximum(ch_arr, 1e-8)))
    is_foil = (med_turn > 75.0) and (tc_med < 0.50)

    le_arr = np.asarray(le_pts, dtype=np.float64)
    te_arr = np.asarray(te_pts, dtype=np.float64)
    pts_all = np.vstack(sections)
    y_cent = float(np.mean(pts_all[:, 1]))
    bb_min = pts_all.min(axis=0)
    bb_max = pts_all.max(axis=0)

    if is_foil:
        # Estimate chordwise dimensionless curvature profile |d2(half_t)/dxi2| + |d2(camber)/dxi2|
        xi_p = np.linspace(0.0, 1.0, 33)
        dxi = 1.0 / 32.0
        k_prof = np.zeros(33, dtype=np.float64)
        for j in range(n_s):
            ca, cb = up_curves[j], lo_curves[j]
            sc_a = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ca, axis=0), axis=1))]
            sc_b = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(cb, axis=0), axis=1))]
            sc_a /= max(float(sc_a[-1]), 1e-12)
            sc_b /= max(float(sc_b[-1]), 1e-12)
            pa = np.column_stack([np.interp(xi_p, sc_a, ca[:, ax]) for ax in range(3)])
            pb = np.column_stack([np.interp(xi_p, sc_b, cb[:, ax]) for ax in range(3)])
            d2a = np.linalg.norm(np.diff(pa, 2, axis=0), axis=1) / (dxi * dxi * max(float(ch_arr[j]), 1e-6))
            d2b = np.linalg.norm(np.diff(pb, 2, axis=0), axis=1) / (dxi * dxi * max(float(ch_arr[j]), 1e-6))
            k_j = np.zeros(33, dtype=np.float64)
            k_j[1:-1] = np.maximum(d2a, d2b)
            k_j[0], k_j[-1] = k_j[1], k_j[-2]
            k_prof += k_j / max(n_s, 1)
        is_ctr = _ring_is_symmetric_plane_fin(le_arr)
        is_vert = is_ctr or (float(np.ptp(te_arr[:, 2])) > 2.2 * max(float(np.ptp(te_arr[:, 1])), 1e-9))
        return {
            "is_foil": True,
            "is_ctr_fin": is_ctr,
            "is_vert": is_vert,
            "sections": sections,
            "up_curves": up_curves,
            "lo_curves": lo_curves,
            "le_arr": le_arr,
            "te_arr": te_arr,
            "ch_arr": ch_arr,
            "thk_arr": thk_arr,
            "k_xi_tab": k_prof,
            "xi_probe": xi_p,
            "y_cent": y_cent,
            "bb_min": bb_min,
            "bb_max": bb_max,
        }

    # Smooth tube (fuselage / pod / boom) axial summary
    ctrs = np.asarray([s.mean(axis=0) for s in sections], dtype=np.float64)
    xs_c = ctrs[:, 0]
    order_x = np.argsort(xs_c)
    xs_c = xs_c[order_x]
    ctrs = ctrs[order_x]
    x0_t = float(xs_c[0])
    L_t = max(float(xs_c[-1] - x0_t), 1e-6)
    xf_t = np.clip((xs_c - x0_t) / L_t, 0.0, 1.0)
    r_list = []
    for idx_s in order_x:
        ring = sections[int(idx_s)]
        rel = ring[:, 1:3] - ring[:, 1:3].mean(axis=0)
        r_list.append(float(np.mean(np.hypot(rel[:, 0], rel[:, 1]))))
    r_arr = np.maximum(np.asarray(r_list, dtype=np.float64), 2e-3 * L_t)
    # Deduplicate non-increasing xf_t for np.interp
    xf_u, uniq_idx = np.unique(xf_t, return_index=True)
    r_u = r_arr[uniq_idx]
    yc_u = ctrs[uniq_idx, 1]
    zc_u = ctrs[uniq_idx, 2]
    if len(xf_u) < 2:
        xf_u = np.array([0.0, 1.0], dtype=np.float64)
        r_u = np.array([float(r_arr[0]), float(r_arr[-1])], dtype=np.float64)
        yc_u = np.array([float(ctrs[0, 1]), float(ctrs[-1, 1])], dtype=np.float64)
        zc_u = np.array([float(ctrs[0, 2]), float(ctrs[-1, 2])], dtype=np.float64)
    u_probe = np.linspace(0.0, 1.0, 41)
    du = 1.0 / 40.0
    rt = np.interp(u_probe, xf_u, r_u)
    zt = np.interp(u_probe, xf_u, zc_u)
    d2r = np.zeros_like(u_probe)
    d2z = np.zeros_like(u_probe)
    d2r[1:-1] = np.abs(np.diff(rt, 2)) / (du * du)
    d2r[0], d2r[-1] = d2r[1], d2r[-2]
    d2z[1:-1] = np.abs(np.diff(zt, 2)) / (du * du)
    d2z[0], d2z[-1] = d2z[1], d2z[-2]
    k_ax_tab = np.hypot(d2r, d2z) / max(L_t * L_t, 1e-8)
    return {
        "is_foil": False,
        "sections": sections,
        "x0": x0_t,
        "L": L_t,
        "xf": xf_u,
        "r_eff": r_u,
        "r_max": float(np.max(r_u)),
        "yc": yc_u,
        "zc": zc_u,
        "k_ax_tab": k_ax_tab,
        "u_probe": u_probe,
        "y_cent": y_cent,
        "bb_min": bb_min,
        "bb_max": bb_max,
    }


def _close_loft_solid_poly(sections: tuple[np.ndarray, ...], n_resamp: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Build a fast watertight closed polyhedron from lofted rings for winding-number plug tests."""
    res_rings: list[np.ndarray] = []
    for ring in sections:
        s_c = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(np.vstack([ring, ring[:1]]), axis=0), axis=1))]
        tot = float(s_c[-1])
        if tot <= 1e-12:
            res_rings.append(np.repeat(ring[:1], n_resamp, axis=0))
            continue
        t_q = np.linspace(0.0, tot, n_resamp + 1)[:-1]
        closed = np.vstack([ring, ring[:1]])
        res_rings.append(np.column_stack([np.interp(t_q, s_c, closed[:, ax]) for ax in range(3)]))
    n_s = len(res_rings)
    verts = np.vstack(res_rings)
    c0 = res_rings[0].mean(axis=0, keepdims=True)
    c1 = res_rings[-1].mean(axis=0, keepdims=True)
    id_c0 = len(verts)
    id_c1 = id_c0 + 1
    verts = np.vstack([verts, c0, c1])
    faces_l: list[tuple[int, int, int]] = []
    for s in range(n_s - 1):
        b0 = s * n_resamp
        b1 = (s + 1) * n_resamp
        for k in range(n_resamp):
            kn = (k + 1) % n_resamp
            faces_l.append((b0 + k, b1 + k, b1 + kn))
            faces_l.append((b0 + k, b1 + kn, b0 + kn))
    for k in range(n_resamp):
        kn = (k + 1) % n_resamp
        faces_l.append((id_c0, kn, k))
        b_last = (n_s - 1) * n_resamp
        faces_l.append((id_c1, b_last + k, b_last + kn))
    faces = np.asarray(faces_l, dtype=np.int64)
    tri = verts[faces]
    vol = float(np.sum(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])))) / 6.0
    if vol < 0.0:
        faces = faces[:, [0, 2, 1]]
    return verts, faces


def _occ_exterior(lofted_bodies: tuple[LoftedSolid3D, ...], *, sampling=1.):
    """Resolve intersections in CAD, then sample ONLY the fused exterior.

    This is an input adapter: no panel budget, mesh settings, surface IDs or
    chord-dependent sizing are exchanged with the downstream mesher.
    """
    import gmsh
    from .half_surface_mesh import _orient_open_half_wall

    all_pts_raw = np.vstack([b.all_points() for b in lofted_bodies])
    bb_raw_min = all_pts_raw.min(axis=0)
    bb_raw_max = all_pts_raw.max(axis=0)
    scale_m = max(float(np.max(bb_raw_max - bb_raw_min)), 1e-30)
    tol = 1e-4 * scale_m

    # 1. Pure-geometry classification + automatic y=0 mirror twin detection
    raw_infos = [_classify_lofted_ring_geom(b.sections) for b in lofted_bodies]
    mirror_twin_needed: list[bool] = []
    for i, info_i in enumerate(raw_infos):
        if info_i["y_cent"] > 1e-3 * scale_m:
            # Check if an explicit -y mirror twin already exists in bodies
            has_twin = False
            for j, info_j in enumerate(raw_infos):
                if j == i:
                    continue
                if (
                    abs(info_j["y_cent"] + info_i["y_cent"]) <= 0.03 * scale_m
                    and float(np.linalg.norm(info_j["bb_min"][[0, 2]] - info_i["bb_min"][[0, 2]])) <= 0.05 * scale_m
                    and float(np.linalg.norm(info_j["bb_max"][[0, 2]] - info_i["bb_max"][[0, 2]])) <= 0.05 * scale_m
                ):
                    has_twin = True
                    break
            mirror_twin_needed.append(not has_twin)
        else:
            mirror_twin_needed.append(False)

    # 2. Build fast closed polyhedra for every solid (+ auto-mirrored -y twins) for winding-number socketing
    polys: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
    poly_trees: list[cKDTree] = []
    for idx, info in enumerate(raw_infos):
        vx, vf = _close_loft_solid_poly(info["sections"], n_resamp=16)
        polys.append((vx, vf, vx.min(axis=0), vx.max(axis=0), idx))
        poly_trees.append(cKDTree(vx))
        if mirror_twin_needed[idx]:
            vx_m = vx * np.array([1.0, -1.0, 1.0])
            vf_m = vf[:, [0, 2, 1]]
            polys.append((vx_m, vf_m, vx_m.min(axis=0), vx_m.max(axis=0), idx))
            poly_trees.append(cKDTree(vx_m))

    def _query_host_clearance(pts_q: np.ndarray, owner_idx: int) -> tuple[bool, float, int]:
        """Return ``(all_inside_one_host, best_min_skin_clearance, host_owner_idx)``."""
        best_cl = -1e9
        best_host = -1
        for p_i, (vx, vf, bmin, bmax, own_i) in enumerate(polys):
            if own_i == owner_idx:
                continue
            if np.any(pts_q.min(axis=0) < bmin - 2.0 * tol) or np.any(pts_q.max(axis=0) > bmax + 2.0 * tol):
                continue
            wn = _solid_angle_winding_number(pts_q, vx, vf)
            if np.all(wn > 0.5):
                d_surf, _ = poly_trees[p_i].query(pts_q, k=1)
                cl = float(np.min(d_surf))
                if cl > best_cl:
                    best_cl = cl
                    best_host = own_i
        return (best_host >= 0), best_cl, best_host

    # 3. Pure-geometry lifting end-socketing (FREE tip -> ZERO extension! TOUCHING host -> verified interior plug!)
    foil_end_plugs: dict[tuple[int, int], tuple[np.ndarray, float, float] | None] = {}
    solid_secs: list[list[np.ndarray]] = [list(info["sections"]) for info in raw_infos]

    for idx, info in enumerate(raw_infos):
        if not info["is_foil"]:
            continue
        secs = solid_secs[idx]
        n_s = len(secs)
        le_arr = info["le_arr"]
        te_arr = info["te_arr"]
        ch_arr = info["ch_arr"]
        for end_side in (0, 1):
            si = 0 if end_side == 0 else (n_s - 1)
            si_in = 1 if end_side == 0 else (n_s - 2)
            ring_end = secs[si]
            ch_end = max(float(ch_arr[si]), 1e-5)
            v_out = le_arr[si] - le_arr[si_in]
            l_seg = max(float(np.linalg.norm(v_out)), 1e-8)
            t_out = v_out / l_seg
            foil_end_plugs[(idx, end_side)] = None

            # Case A: right-half solid ending at symmetry plane y=0
            if (
                info["y_cent"] > 1e-3 * scale_m
                and float(np.min(ring_end[:, 1])) <= 0.025 * max(ch_end, scale_m * 0.1)
                and abs(float(np.mean(ring_end[:, 1]))) <= 0.035 * max(ch_end, scale_m * 0.1)
                and float(t_out[1]) < -0.15
            ):
                ring_y0 = ring_end.copy()
                ring_y0[:, 1] = 0.0
                d_min_y0 = 1e9
                for p_i, (vx, vf, bmin, bmax, own_i) in enumerate(polys):
                    if own_i == idx:
                        continue
                    if np.any(ring_y0.min(axis=0) > bmax + 0.08 * ch_end) or np.any(ring_y0.max(axis=0) < bmin - 0.08 * ch_end):
                        continue
                    dd_y0, _ = poly_trees[p_i].query(ring_y0, k=1)
                    d_min_y0 = min(d_min_y0, float(np.min(dd_y0)))
                if d_min_y0 > 0.055 * ch_end:
                    # Exposed y=0 wing root: terminate cleanly on y=0.0 (zero overhang strip)
                    solid_secs[idx][si] = ring_y0
                else:
                    # Touches centerline fuselage / fin: extrapolate end section across y=0 directly (no extra wire!)
                    y_in = max(float(np.mean(solid_secs[idx][si_in][:, 1])), 0.05 * ch_end)
                    delta_ext = (0.025 * ch_end) / y_in
                    ring_ext = solid_secs[idx][si_in] + (1.0 + delta_ext) * (ring_y0 - solid_secs[idx][si_in])
                    ring_ext[:, 1] = -0.025 * ch_end
                    solid_secs[idx][si] = ring_ext
                foil_end_plugs[(idx, end_side)] = None
                continue

            # Compute min distance from end ring to all sibling solids
            d_min_sib = 1e9
            best_host_pi = -1
            for p_i, (vx, vf, bmin, bmax, own_i) in enumerate(polys):
                if own_i == idx:
                    continue
                if np.any(ring_end.min(axis=0) > bmax + 0.08 * ch_end) or np.any(ring_end.max(axis=0) < bmin - 0.08 * ch_end):
                    continue
                dd, _ = poly_trees[p_i].query(ring_end, k=1)
                dm = float(np.min(dd))
                if dm < d_min_sib:
                    d_min_sib = dm
                    best_host_pi = p_i

            if d_min_sib > 0.055 * ch_end or best_host_pi < 0:
                continue


            # Compute centroid of ring_end and test tapered plug extensions strictly buried inside host solid
            c_end = ring_end.mean(axis=0)
            sample_ring = ring_end[:: max(1, len(ring_end) // 12)]
            base_wn = 0
            host_vx, host_vf = polys[best_host_pi][0], polys[best_host_pi][1]
            base_wn = int(np.sum(_solid_angle_winding_number(sample_ring, host_vx, host_vf) > 0.5))

            best_plug = None
            best_score = -1e9
            base_step = min(l_seg, ch_end)
            for frac_d in (0.015, 0.032, 0.055, 0.085, 0.12):
                sh = frac_d * base_step * t_out
                if abs(float(c_end[1])) <= 0.02 * scale_m and sh[2] > 0.0:
                    sh = sh.copy()
                    sh[2] = 0.0
                # Taper plug ring slightly inward around centroid so thin wings never poke out opposite skin
                plug_pts = c_end[None, :] + 0.85 * (sample_ring - c_end[None, :]) + sh[None, :]
                ok_in, min_cl, _ = _query_host_clearance(plug_pts, idx)
                if ok_in and min_cl >= 2.0 * tol:
                    # Ensure intermediate midpoint along plug is also strictly inside (never pierces thin airfoil)
                    mid_pts = c_end[None, :] + 0.90 * (sample_ring - c_end[None, :]) + 0.5 * sh[None, :]
                    ok_mid, mid_cl, _ = _query_host_clearance(mid_pts, idx)
                    if ok_mid and mid_cl >= 1.5 * tol:
                        score = min(min_cl, mid_cl)
                        if score > best_score:
                            best_score = score
                            best_plug = (sh, 0.85, 0.85)
            if best_plug is None and base_wn < len(sample_ring):
                # Fallback: shift along vector toward nearest host interior centroid if touching tangentially
                h_c = host_vx.mean(axis=0)
                v_in = h_c - c_end
                ln_v = float(np.linalg.norm(v_in))
                if ln_v > 1e-8:
                    u_in = v_in / ln_v
                    for frac_d in (0.012, 0.028):
                        sh = frac_d * base_step * u_in
                        if abs(float(c_end[1])) <= 0.02 * scale_m and sh[2] > 0.0:
                            sh[2] = 0.0
                        plug_pts = c_end[None, :] + 0.78 * (sample_ring - c_end[None, :]) + sh[None, :]
                        ok_in, min_cl, _ = _query_host_clearance(plug_pts, idx)
                        if ok_in and min_cl >= 2.0 * tol:
                            best_plug = (sh, 0.78, 0.78)
                            break
            foil_end_plugs[(idx, end_side)] = best_plug

    with _gmsh_isolated_model(gmsh, "dpanel_unified_occ_gmsh5"):
        occ = gmsh.model.occ

        def _make_occ_wire_from_ring(ring: np.ndarray, *, sharp_te: bool, shift=None, scale_t: float = 1.0, scale_c: float = 1.0):
            pts_r = ring.copy()
            if scale_t != 1.0 or scale_c != 1.0:
                ctr = pts_r.mean(axis=0)
                pts_r = ctr[None, :] + float(scale_c) * (pts_r - ctr[None, :])
            if shift is not None:
                pts_r = pts_r + shift[None, :]
            if sharp_te:
                i_te = int(np.argmax(pts_r[:, 0]))
                i_le = int(np.argmin(pts_r[:, 0]))
                m = len(pts_r)
                n_a = (i_le - i_te) % m
                n_b = (i_te - i_le) % m
                if n_a >= 2 and n_b >= 2:
                    up_r = [pts_r[(i_te + k) % m] for k in range(n_a + 1)]
                    lo_r = [pts_r[(i_le + k) % m] for k in range(n_b + 1)]
                    pu = [occ.addPoint(float(p[0]), float(p[1]), float(p[2])) for p in up_r]
                    pl = [pu[-1]] + [occ.addPoint(float(p[0]), float(p[1]), float(p[2])) for p in lo_r[1:-1]] + [pu[0]]
                    return occ.addWire([occ.addSpline(pu), occ.addSpline(pl)])
            pt_tags = [occ.addPoint(float(p[0]), float(p[1]), float(p[2])) for p in pts_r]
            return occ.addWire([occ.addBSpline(pt_tags + [pt_tags[0]])])

        solids = []
        for idx, info in enumerate(raw_infos):
            secs = solid_secs[idx]
            if len(secs) > 10:
                le_s = info["le_arr"]
                te_s = info["te_arr"]
                n_s = len(secs)
                keep_idx: set[int] = {0, n_s - 1}
                # Preserve planform slope breaks > 8 deg
                for j_s in range(1, n_s - 1):
                    v0_l = le_s[j_s] - le_s[j_s - 1]
                    v1_l = le_s[j_s + 1] - le_s[j_s]
                    v0_t = te_s[j_s] - te_s[j_s - 1]
                    v1_t = te_s[j_s + 1] - te_s[j_s]
                    n0_l, n1_l = float(np.linalg.norm(v0_l)), float(np.linalg.norm(v1_l))
                    n0_t, n1_t = float(np.linalg.norm(v0_t)), float(np.linalg.norm(v1_t))
                    ang_l = math.acos(float(np.clip(np.dot(v0_l, v1_l) / max(n0_l * n1_l, 1e-12), -1.0, 1.0)))
                    ang_t = math.acos(float(np.clip(np.dot(v0_t, v1_t) / max(n0_t * n1_t, 1e-12), -1.0, 1.0)))
                    if max(ang_l, ang_t) > math.radians(8.0):
                        keep_idx.add(j_s)
                if len(keep_idx) > 9:
                    mid_sorted = sorted(k for k in keep_idx if k not in (0, n_s - 1))
                    pick = [mid_sorted[int(round(q * (len(mid_sorted) - 1) / 6.0))] for q in range(7)]
                    keep_idx = {0, n_s - 1, *pick}
                else:
                    # Fill remaining slots up to 9 uniformly by arc length along section centroids
                    ctrs_s = np.asarray([s.mean(axis=0) for s in secs], dtype=np.float64)
                    arc_s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ctrs_s, axis=0), axis=1))]
                    tot_s = float(arc_s[-1])
                    if tot_s > 1e-12:
                        need = max(0, 9 - len(keep_idx))
                        for t_q in np.linspace(0.0, tot_s, need + 2)[1:-1]:
                            cand_i = int(np.argmin(np.abs(arc_s - t_q)))
                            if len(keep_idx) < 9:
                                keep_idx.add(cand_i)
                secs = [secs[k_i] for k_i in sorted(keep_idx)]
            wires = []
            if info["is_foil"]:
                p0 = foil_end_plugs.get((idx, 0))
                if p0 is not None:
                    wires.append(_make_occ_wire_from_ring(secs[0], sharp_te=True, shift=p0[0], scale_t=p0[1], scale_c=p0[2]))
                for ring in secs:
                    wires.append(_make_occ_wire_from_ring(ring, sharp_te=True))
                p1 = foil_end_plugs.get((idx, 1))
                if p1 is not None:
                    wires.append(_make_occ_wire_from_ring(secs[-1], sharp_te=True, shift=p1[0], scale_t=p1[1], scale_c=p1[2]))
            else:
                for ring in secs:
                    wires.append(_make_occ_wire_from_ring(ring, sharp_te=False))
            for s in occ.addThruSections(wires, makeSolid=True, makeRuled=True):
                if s[0] == 3:
                    solids.append(s)
                    if info["y_cent"] < -1e-3 * scale_m and mirror_twin_needed[idx]:
                        cp_s = occ.copy([s])
                        occ.mirror(cp_s, 0, 1, 0, 0)
                        solids.extend(cp_s)

        if not solids:
            raise ValueError("No valid OCC solids built from Geometry3D")
        occ.synchronize()
        bbs = [occ.getBoundingBox(d_s, t_s) for d_s, t_s in solids]
        bb = (
            min(b[0] for b in bbs), min(b[1] for b in bbs), min(b[2] for b in bbs),
            max(b[3] for b in bbs), max(b[4] for b in bbs), max(b[5] for b in bbs),
        )
        pad_cut = scale_m
        y_span_neg = max(abs(bb[1]), abs(bb[4])) + 2.0 * pad_cut
        half_solids = []
        for s_ent in solids:
            s_bb = occ.getBoundingBox(s_ent[0], s_ent[1])
            if float(s_bb[4]) <= tol:
                occ.remove([s_ent], recursive=True)
                continue
            if float(s_bb[1]) < -tol:
                nb = occ.addBox(
                    bb[0] - pad_cut, -y_span_neg, bb[2] - pad_cut,
                    (bb[3] - bb[0]) + 2.0 * pad_cut, y_span_neg, (bb[5] - bb[2]) + 2.0 * pad_cut,
                )
                cs, _ = occ.cut([s_ent], [(3, nb)])
                half_solids.extend([c for c in cs if c[0] == 3])
            else:
                half_solids.append(s_ent)
        if not half_solids:
            raise ValueError("No y >= 0 solids remained after symmetry-plane cut")
        occ.synchronize()
        half_vol = half_solids[:1]
        for _nxt_s in half_solids[1:]:
            half_vol, _ = occ.fuse(half_vol, [_nxt_s])
            occ.synchronize()
        occ.synchronize()
        occ.removeAllDuplicates()
        occ.synchronize()

        # A budget-independent tessellation. Gmsh samples curvature on the
        # Boolean exterior, including small appendages at junctions.
        foil_thks = [
            float(np.min(inf["thk_arr"]))
            for inf in raw_infos
            if inf["is_foil"] and len(inf["thk_arr"]) > 0
        ]
        min_foil_t = min(foil_thks) if foil_thks else scale_m
        h = scale_m / (55. * sampling)
        # Keep the CAD sampling floor below a thin nose's curvature size.
        # The solver panel budget is set later by the shared skin remesher.
        h_min = max(min(0.10 * h, 0.30 * min_foil_t / sampling), 5e-4 * scale_m / sampling)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 28 * sampling)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h_min)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.model.mesh.generate(2)

        ntags, ncoords, _ = gmsh.model.mesh.getNodes()
        n_map = {int(t): i for i, t in enumerate(ntags)}
        pts = np.asarray(ncoords, dtype=np.float64).reshape(-1, 3)
        tris_l = []
        for dim, tag in gmsh.model.getBoundary(half_vol, combined=True, oriented=False):
            if dim != 2:
                continue
            etags, enodes = gmsh.model.mesh.getElementsByType(2, abs(tag))
            if len(etags) == 0:
                continue
            arr = np.fromiter((n_map[int(v)] for v in enodes), dtype=np.int64, count=len(enodes)).reshape(-1, 3)
            if np.all(np.abs(pts[arr, 1]) <= tol):
                continue
            tris_l.append(arr)

    x, f = _compact_mesh(pts, np.vstack(tris_l))
    cut_tol = 1.e-7 * scale_m
    x[np.abs(x[:, 1]) <= cut_tol, 1] = 0.
    x, f = _compact_mesh(x, f[~np.all(x[f, 1] == 0., axis=1)])
    f, _, _ = _orient_open_half_wall(x, f, cut_tol)
    return x, f


def surface_geometry_key(points, faces):
    """Hash indexed surface geometry, independent of field data and record order."""
    import hashlib
    from .skin_mesh import canonical_skin
    x, f = canonical_skin(points, faces)
    x[x == 0] = 0.
    x, f = x.astype("<f8", copy=False), f.astype("<i8", copy=False)
    h = hashlib.sha256(f"{x.shape}:{f.shape}".encode())
    h.update(x.tobytes())
    h.update(f.tobytes())
    return h.hexdigest()


def exposed_skin(geometry: Geometry3D, *, sampling=1.) -> tuple[np.ndarray, np.ndarray]:
    """Convert input formats to exterior triangles, independent of panel settings.

    ``sampling`` controls geometric tessellation of CAD and lofts only. An
    existing triangle input has no additional surface samples to recover.
    """
    from .loft_mesh import ring_mesh
    from .skin_mesh import positive_skin

    if not isinstance(geometry, Geometry3D):
        raise TypeError(f"Expected Geometry3D, got {type(geometry).__name__}")
    if not np.isfinite(sampling) or sampling < 1.:
        raise ValueError('Source sampling must be finite and at least 1')
    solids = [b for b in geometry.bodies if isinstance(b, LoftedSolid3D)]
    parts = [(b.points, b.faces) for b in geometry.bodies if isinstance(b, TriSurface3D)]
    if len(solids) + len(parts) != len(geometry.bodies):
        raise TypeError("Unknown surface representation")
    if solids:
        # Aligned, explicitly sampled rings can be triangulated exactly without
        # spline approximation, even at a collapsed apex.
        rings = solids[0].sections
        if (len(solids) == 1 and all(np.ptp(r[:, 1]) == 0 and len(r) % 2 == 0 for r in rings)
                and rings[0][0, 1] == 0 and np.all(np.diff([r[0, 1] for r in rings]) > 0)):
            if len({len(r) for r in rings}) == 1:
                y_vals = [float(r[0, 1]) for r in rings]
                y_span = y_vals[-1] - y_vals[0]
                dy_target = max(y_span / (32.0 * sampling), 1e-30)
                if any(d > dy_target * 1.001 for d in np.diff(y_vals)):
                    sub_rings = [rings[0]]
                    for k in range(len(rings) - 1):
                        n_sub = max(1, int(math.ceil((y_vals[k + 1] - y_vals[k]) / dy_target - 1e-9)))
                        for s_i in range(1, n_sub + 1):
                            t = s_i / n_sub
                            sub_rings.append((1.0 - t) * rings[k] + t * rings[k + 1])
                    rings = tuple(sub_rings)
            x, f = ring_mesh(rings)
            a, b, c = x[f].transpose(1, 0, 2)
            f = f[np.any(np.cross(b-a, c-a) != 0, axis=1)]
        else:
            # Boolean order must not depend on the order in a source file.
            solids.sort(key=lambda body: body.all_points().tobytes())
            x, f = _occ_exterior(tuple(solids), sampling=sampling)
        parts.append((x, f))
    if len(parts) == 1:
        return positive_skin(*parts[0])
    offsets = np.cumsum([0] + [len(x) for x, _ in parts[:-1]])
    return positive_skin(np.vstack([x for x, _ in parts]),
                         np.vstack([f + i for i, (_, f) in zip(offsets, parts)]))


def mesh_exposed_skin(points, faces, **settings):
    """Mesh indexed surface coordinates independently of their source representation."""
    from .skin_mesh import positive_skin
    return _mesh_canonical_skin(*positive_skin(points, faces), **settings)


def _mesh_canonical_skin(
    x, f, *, mesh_scale=1., target_faces=None, half_model=None,
    flat_coarsen_factor=None, curvature_turn_deg=None, min_half_thickness_ratio=None,
    return_meta=False, _remesh=None,
):
    """Only the exposed wall and explicit resolution controls enter mesh decisions."""
    from .contour_skin import remesh_contour_skin
    from .half_surface_mesh import _orient_open_half_wall
    from .neural.rans_config import load_rans_mesh_smoothing_config
    from .skin_mesh import _measures, canonical_skin, estimate_convergence_face_budget, topology

    cfg = load_rans_mesh_smoothing_config().surface_meshing
    half = cfg.half_model if half_model is None else bool(half_model)
    if not np.isfinite(mesh_scale) or mesh_scale <= 0:
        raise ValueError("mesh_scale must be positive")

    # Center (x, z) (keeping y=0 symmetry plane fixed) and normalize bounding-box extent to 1.6
    # so geometry tolerances, curvature integrals, and Gmsh precision are translation- & scale-invariant.
    c_scale = 1.6
    x_raw = np.asarray(x, dtype=np.float64)
    center_xz = np.array(
        [
            0.5 * (float(x_raw[:, 0].min()) + float(x_raw[:, 0].max())),
            0.0,
            0.5 * (float(x_raw[:, 2].min()) + float(x_raw[:, 2].max())),
        ],
        dtype=np.float64,
    )
    scale_L = max(float(np.ptp(x_raw, axis=0).max()), 1e-12)
    x_u = np.round((x_raw - center_xz) * (c_scale / scale_L), decimals=11)
    x_u[x_raw[:, 1] == 0.0, 1] = 0.0

    signature, labels, coherent = topology(x_u, f)
    if not coherent:
        f, _, _ = _orient_open_half_wall(x_u, f, 1e-10 * c_scale)
        x_u, f = canonical_skin(x_u, f)
        signature, labels, _ = topology(x_u, f)
    area, volume = _measures(x_u, f)
    volumes = np.bincount(labels, weights=volume)
    if np.any(area <= 0) or np.any(volumes == 0):
        raise ValueError("Degenerate exposed surface")
    if np.any(volumes < 0):
        reverse = volumes[labels] < 0
        f[reverse] = f[reverse][:, [0, 2, 1]]
        x_u, f = canonical_skin(x_u, f)
        signature, labels, _ = topology(x_u, f)

    del min_half_thickness_ratio
    eff_turn = float(cfg.curvature_turn_deg if curvature_turn_deg is None else curvature_turn_deg)
    eff_flat = float(cfg.flat_coarsen_factor if flat_coarsen_factor is None else flat_coarsen_factor)
    conv_c = 1.0
    if target_faces is None:
        _, conv_c = estimate_convergence_face_budget(
            x_u,
            f,
            base_target=int(cfg.base_target_faces),
            curvature_turn_deg=eff_turn,
            span_anisotropy_max=float(cfg.span_anisotropy_max),
        )
        goal = int(round((float(cfg.base_target_faces) * float(conv_c)) / max(mesh_scale ** 2, 0.09)))
    else:
        goal = int(target_faces) // (1 if half else 2)
    if goal < 4:
        raise ValueError("Invalid half-model panel budget")

    p, g, meta = (remesh_contour_skin if _remesh is None else _remesh)(
        x_u,
        f,
        goal,
        signature,
        base_target=int(cfg.base_target_faces),
        turn_deg=eff_turn,
        flat_coarsen_factor=eff_flat,
        explicit_target=(target_faces is not None),
        apply_auto_floor=(target_faces is None and abs(float(mesh_scale) - 1.0) <= 1e-6),
    )
    if not half:  # explicit legacy full-model comparison only
        p, g = mirror_parts([(p, g)])
        meta.update(half_model=False, face_component_id=np.tile(meta["face_component_id"], 2),
                    full_stats=_check_manifold_stats(p, g))

    inv_scale = scale_L / c_scale
    p = np.asarray(p, dtype=np.float64) * inv_scale + center_xz
    p[np.abs(p[:, 1]) <= 1e-12 * scale_L, 1] = 0.0
    if return_meta:
        assert meta is not None
        meta = dict(meta)
        meta["convergence_complexity"] = round(float(conv_c), 4)
        if "h_base" in meta:
            meta["h_base"] = float(meta["h_base"]) * inv_scale
        return p, g, meta
    return p, g


def mesh_geometry_universal(
    geometry: Geometry3D,
    *,
    mesh_scale: float = 1.0,
    target_faces: int | None = None,
    half_model: bool | None = None,
    flat_coarsen_factor: float | None = None,
    curvature_turn_deg: float | None = None,
    min_half_thickness_ratio: float | None = None,
    return_meta: bool = False,
):
    """Compatibility adapter for all production geometry sources."""
    return _mesh_canonical_skin(
        *exposed_skin(geometry), mesh_scale=mesh_scale, target_faces=target_faces,
        half_model=half_model, flat_coarsen_factor=flat_coarsen_factor,
        curvature_turn_deg=curvature_turn_deg, min_half_thickness_ratio=min_half_thickness_ratio,
        return_meta=return_meta,
    )


def mesh_freeass_aircraft(
    spec: dict[str, Any],
    *,
    chord_panels: int = 12,
    span_panels: int = 12,
    fus_x: int = 16,
    fus_theta: int = 16,
    method: str = "gmsh5_unified_geom",
    mesh_size_factor: float = 1.0,
    target_faces: int | None = None,
    half_model: bool | None = None,
    flat_coarsen_factor: float | None = None,
    curvature_turn_deg: float | None = None,
    remesh_iters: int = 2,
    return_meta: bool = False,
):
    """Thin pure-geometry wrapper converting ``freeAss`` spec to ``Geometry3D`` and calling ``mesh_geometry_universal``."""
    del chord_panels, span_panels, fus_x, fus_theta, method, remesh_iters
    geom = freeass_spec_to_geometry3d(spec)
    return mesh_geometry_universal(
        geom,
        mesh_scale=float(mesh_size_factor),
        target_faces=target_faces,
        half_model=half_model,
        flat_coarsen_factor=flat_coarsen_factor,
        curvature_turn_deg=curvature_turn_deg,
        return_meta=return_meta,
    )
