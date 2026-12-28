"""Geometry adapters and surface meshing for positive-y symmetric aircraft.

The production boundary is mesh_exposed_skin(points, faces, ...). Section curves
and OCC entity identities exist only during construction of the exposed skin.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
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
        n_sections: int = 41,
        n_chord_pts: int = 81,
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
# 2. Triangle quality, point-to-triangle projection & manifold diagnostics
# ---------------------------------------------------------------------------

def _tri_quality_score(xyz: np.ndarray, a: int, b: int, c: int) -> float:
    pa, pb, pc = xyz[a], xyz[b], xyz[c]
    u = pb - pa
    v = pc - pa
    w = pc - pb
    denom = float(np.dot(u, u) + np.dot(v, v) + np.dot(w, w))
    if denom <= 1e-30:
        return 0.0
    area2 = float(np.linalg.norm(np.cross(u, v)))
    return (2.0 * math.sqrt(3.0) * area2) / denom  # equilateral = 1.0


def _tri_ar(xyz: np.ndarray, a: int, b: int, c: int) -> float:
    pa, pb, pc = xyz[a], xyz[b], xyz[c]
    e0 = float(np.linalg.norm(pb - pa))
    e1 = float(np.linalg.norm(pc - pb))
    e2 = float(np.linalg.norm(pa - pc))
    emax = max(e0, e1, e2)
    area2 = float(np.linalg.norm(np.cross(pb - pa, pc - pa)))
    if area2 <= 1e-24:
        return 1e9
    return (emax * emax) / area2


def _closest_points_on_triangles(
    pts: np.ndarray,
    tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact closest point from ``pts [M, 3]`` onto corresponding ``tris [M, 3, 3]``.

    Returns ``(closest [M, 3], bary [M, 3])``.
    """
    a = tris[:, 0]
    b = tris[:, 1]
    c = tris[:, 2]
    ab = b - a
    ac = c - a
    ap = pts - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = pts - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = pts - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    m = len(pts)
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
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    bb_min = tris.min(axis=(0, 1))
    bb_max = tris.max(axis=(0, 1))
    out = np.zeros(len(q), dtype=np.float64)
    inside_bb = np.all((q >= bb_min) & (q <= bb_max), axis=1)
    cand_idx = np.flatnonzero(inside_bb)
    if len(cand_idx) == 0:
        return out
    for s in range(0, len(cand_idx), batch_q):
        sel = cand_idx[s : s + batch_q]
        qb = q[sel]  # [B, 3]
        a = v0[None, :, :] - qb[:, None, :]
        b = v1[None, :, :] - qb[:, None, :]
        c = v2[None, :, :] - qb[:, None, :]
        la = np.linalg.norm(a, axis=2)
        lb = np.linalg.norm(b, axis=2)
        lc = np.linalg.norm(c, axis=2)
        num = np.einsum("bfi,bfi->bf", a, np.cross(b, c))
        den = (
            la * lb * lc
            + np.einsum("bfi,bfi->bf", a, b) * lc
            + np.einsum("bfi,bfi->bf", b, c) * la
            + np.einsum("bfi,bfi->bf", c, a) * lb
        )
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


# ---------------------------------------------------------------------------
# 5. Universal Single-Body / CFD-Surface Mesher (BlendedNet / DD / Delta / OW)
# ---------------------------------------------------------------------------

def _make_fast_xy_skin_evaluator(
    up_tris: np.ndarray,
    lo_tris: np.ndarray,
    c_root: float,
    min_half_thickness_ratio: float,
    *,
    k_cand: int = 18,
):
    """Vectorized 2D (x, y) -> (z_upper, z_lower) barycentric evaluator on CFD skin triangles."""
    min_ht = float(min_half_thickness_ratio) * max(float(c_root), 1e-6)

    def _build_bank(bank_tris: np.ndarray, pick_max: bool):
        bt = np.asarray(bank_tris, dtype=np.float64)
        ctrs2 = bt[:, :, :2].mean(axis=1)
        tree = cKDTree(ctrs2)
        v0 = bt[:, 0, :2]
        v1 = bt[:, 1, :2] - v0
        v2 = bt[:, 2, :2] - v0
        det = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
        good = np.abs(det) > 1e-13
        safe_det = np.where(good, det, 1.0)
        z0 = bt[:, 0, 2]
        dz1 = bt[:, 1, 2] - z0
        dz2 = bt[:, 2, 2] - z0
        kk = max(1, min(int(k_cand), len(bt)))

        def _eval(xq: np.ndarray, yq: np.ndarray) -> np.ndarray:
            q = np.column_stack((np.asarray(xq, dtype=np.float64), np.asarray(yq, dtype=np.float64)))
            _, idx = tree.query(q, k=kk)
            if kk == 1:
                idx = idx[:, None]
            px = q[:, 0:1] - v0[idx, 0]
            py = q[:, 1:2] - v0[idx, 1]
            u = (px * v2[idx, 1] - py * v2[idx, 0]) / safe_det[idx]
            v = (v1[idx, 0] * py - v1[idx, 1] * px) / safe_det[idx]
            ins = good[idx] & (u >= -4e-3) & (v >= -4e-3) & (u + v <= 1.004)
            z_cand = z0[idx] + np.clip(u, 0.0, 1.0) * dz1[idx] + np.clip(v, 0.0, 1.0) * dz2[idx]
            any_hit = np.any(ins, axis=1)
            z_masked = np.where(ins, z_cand, -1e30 if pick_max else 1e30)
            z_hit = np.max(z_masked, axis=1) if pick_max else np.min(z_masked, axis=1)
            if not np.all(any_hit) and len(bt) > kk:
                miss = np.flatnonzero(~any_hit)
                kk2 = min(160, len(bt))
                _, idx2 = tree.query(q[miss], k=kk2)
                if kk2 == 1:
                    idx2 = idx2[:, None]
                px2 = q[miss, 0:1] - v0[idx2, 0]
                py2 = q[miss, 1:2] - v0[idx2, 1]
                u2 = (px2 * v2[idx2, 1] - py2 * v2[idx2, 0]) / safe_det[idx2]
                v2_b = (v1[idx2, 0] * py2 - v1[idx2, 1] * px2) / safe_det[idx2]
                ins2 = good[idx2] & (u2 >= -4e-3) & (v2_b >= -4e-3) & (u2 + v2_b <= 1.004)
                z_cand2 = z0[idx2] + np.clip(u2, 0.0, 1.0) * dz1[idx2] + np.clip(v2_b, 0.0, 1.0) * dz2[idx2]
                hit2 = np.any(ins2, axis=1)
                if np.any(hit2):
                    zm2 = np.where(ins2, z_cand2, -1e30 if pick_max else 1e30)
                    zh2 = np.max(zm2, axis=1) if pick_max else np.min(zm2, axis=1)
                    z_hit[miss[hit2]] = zh2[hit2]
                    any_hit[miss[hit2]] = True
            z_fb = bt[idx[:, 0], :, 2].mean(axis=1)
            return np.where(any_hit, z_hit, z_fb)

        return _eval

    eval_u = _build_bank(up_tris, pick_max=True)
    eval_l = _build_bank(lo_tris, pick_max=False)

    def eval_zu_zl(xq: np.ndarray, yq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        zu = eval_u(xq, yq)
        zl = eval_l(xq, yq)
        zm = 0.5 * (zu + zl)
        ht = np.maximum(0.5 * (zu - zl), min_ht)
        return zm + ht, zm - ht

    return eval_zu_zl


def _triangulate_collar_3d(
    pts: np.ndarray,
    r0: np.ndarray,
    r1: np.ndarray,
    *,
    flip_winding: bool = False,
) -> np.ndarray:
    """Split structured 3D collar quads (r0[j], r1[j], r1[j+1], r0[j+1]) along the minimum-AR/dihedral diagonal."""
    n_q = len(r0) - 1
    out = np.empty((2 * n_q, 3), dtype=np.int64)
    for j in range(n_q):
        a, b, c, d = int(r0[j]), int(r1[j]), int(r1[j + 1]), int(r0[j + 1])
        pa, pb, pc, pd = pts[a], pts[b], pts[c], pts[d]

        # Diagonal AC: (a, b, c) & (a, c, d)
        n_ac1 = np.cross(pb - pa, pc - pa)
        n_ac2 = np.cross(pc - pa, pd - pa)
        l_ac1 = float(np.linalg.norm(n_ac1))
        l_ac2 = float(np.linalg.norm(n_ac2))
        ar_ac = max(_tri_ar(pts, a, b, c), _tri_ar(pts, a, c, d))
        cos_ac = float(np.dot(n_ac1, n_ac2) / max(l_ac1 * l_ac2, 1e-30))

        # Diagonal BD: (a, b, d) & (b, c, d)
        n_bd1 = np.cross(pb - pa, pd - pa)
        n_bd2 = np.cross(pc - pb, pd - pb)
        l_bd1 = float(np.linalg.norm(n_bd1))
        l_bd2 = float(np.linalg.norm(n_bd2))
        ar_bd = max(_tri_ar(pts, a, b, d), _tri_ar(pts, b, c, d))
        cos_bd = float(np.dot(n_bd1, n_bd2) / max(l_bd1 * l_bd2, 1e-30))

        cost_ac = ar_ac + 1.5 * (1.0 - cos_ac)
        cost_bd = ar_bd + 1.5 * (1.0 - cos_bd)
        if cost_bd + 1e-9 < cost_ac and min(l_bd1, l_bd2) > 1e-22:
            t0, t1 = (a, b, d), (b, c, d)
        else:
            t0, t1 = (a, b, c), (a, c, d)
        if flip_winding:
            t0 = (t0[0], t0[2], t0[1])
            t1 = (t1[0], t1[2], t1[1])
        out[2 * j] = t0
        out[2 * j + 1] = t1
    return out


def _auto_trim_planform_tip(
    ys_raw: np.ndarray,
    xl_raw: np.ndarray,
    xt_raw: np.ndarray,
    *,
    sharp_tip_min_chord_ratio: float = 0.028,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Pure-geometry sharp-apex / rounded-CFD-cap trimmer (zero dataset tip_clip needed).

    - Rectangular or finite-tip wings (OptiWing3D, PROWIM): keeps 100% span ``y_tip = y_max``.
    - Singular razor-apex triangles (pure deltas) or rounded 3D CFD tip-cap closures in the
      last ~1.5% of span: trims cleanly to ``c(y) >= sharp_tip_min_chord_ratio * c_root``
      just inside any vertical tip-cap tangency spike so a clean beveled tip cap can close it.
    """
    ys = np.asarray(ys_raw, dtype=np.float64)
    xl = np.asarray(xl_raw, dtype=np.float64)
    xt = np.asarray(xt_raw, dtype=np.float64)
    y_max = float(ys[-1])
    ch = np.maximum(xt - xl, 1e-6)
    c_root = float(ch[0])
    min_c = max(float(sharp_tip_min_chord_ratio) * c_root, 1e-4)

    dy = np.maximum(np.diff(ys), 1e-12)
    sl_le = np.abs(np.diff(xl) / dy)
    sl_te = np.abs(np.diff(xt) / dy)
    sl_max = np.r_[0.0, np.maximum(sl_le, sl_te)]
    med_sl = float(np.median(sl_max[: max(len(ys) * 3 // 4, 4)]))

    # Detect rounded CFD tip-cap closure only in outermost 2% of span where slope explodes > 3.5x interior slope
    slope_thresh = max(5.0, 3.2 * med_sl)
    valid = (ch >= min_c) & ((ys <= 0.980 * y_max) | (sl_max <= slope_thresh))
    if np.all(valid):
        y_tip = y_max
    else:
        bad_after_90 = np.flatnonzero((~valid) & (ys >= 0.90 * y_max))
        if len(bad_after_90):
            first_bad = max(1, int(bad_after_90[0]) - 1)
            # Interpolate exact station where chord hits min_c if chord-limited
            if ch[first_bad] >= min_c and first_bad + 1 < len(ys) and ch[first_bad + 1] < min_c:
                t = (ch[first_bad] - min_c) / max(ch[first_bad] - ch[first_bad + 1], 1e-12)
                y_tip = float(ys[first_bad] + np.clip(t, 0.0, 1.0) * (ys[first_bad + 1] - ys[first_bad]))
            else:
                y_tip = float(ys[first_bad])
        else:
            y_tip = y_max
    y_tip = float(np.clip(y_tip, 0.94 * y_max, y_max))
    if y_tip >= 0.996 * y_max and float(ch[-1]) >= min_c:
        y_tip = y_max
    y_dense = np.linspace(0.0, y_tip, 201)
    return y_dense, np.interp(y_dense, ys, xl), np.interp(y_dense, ys, xt), y_tip


def _stitch_monotonic_strip(
    pts: np.ndarray,
    c0: np.ndarray,
    c1: np.ndarray,
    *,
    u0: np.ndarray | None = None,
    u1: np.ndarray | None = None,
    flip_winding: bool = False,
) -> list[list[int]]:
    """Stitch two open vertex chains ``c0[0..m]`` and ``c1[0..n]`` sharing LE(0)->TE(end) order."""
    m = len(c0) - 1
    n = len(c1) - 1
    u0_a = np.linspace(0.0, 1.0, m + 1) if u0 is None else np.asarray(u0, dtype=np.float64)
    u1_a = np.linspace(0.0, 1.0, n + 1) if u1 is None else np.asarray(u1, dtype=np.float64)
    tris: list[list[int]] = []
    i = j = 0
    while i < m or j < n:
        if i == m:
            tri = [int(c0[i]), int(c1[j + 1]), int(c1[j])]
            j += 1
        elif j == n:
            tri = [int(c0[i]), int(c0[i + 1]), int(c1[j])]
            i += 1
        else:
            # Advance whichever chordwise coordinate lags behind, breaking ties by shorter 3D diagonal.
            t_i = float(u0_a[i + 1])
            t_j = float(u1_a[j + 1])
            d_i = float(np.linalg.norm(pts[int(c0[i + 1])] - pts[int(c1[j])]))
            d_j = float(np.linalg.norm(pts[int(c0[i])] - pts[int(c1[j + 1])]))
            if t_i < t_j - 1e-6 or (abs(t_i - t_j) <= 1e-6 and d_i <= d_j):
                tri = [int(c0[i]), int(c0[i + 1]), int(c1[j])]
                i += 1
            else:
                tri = [int(c0[i]), int(c1[j + 1]), int(c1[j])]
                j += 1
        if flip_winding:
            tri = [tri[0], tri[2], tri[1]]
        tris.append(tri)
    return tris


def _coarsen_chord_u(u_prev: np.ndarray, n_target: int) -> np.ndarray:
    """Gradually coarsen a normalized chordwise array ``u_prev`` in [0, 1] to ``n_target`` intervals."""
    u_list = [float(v) for v in u_prev]
    n_t = max(2, int(n_target))
    while len(u_list) - 1 > n_t and len(u_list) > 3:
        best_k = 1
        best_gap = u_list[2] - u_list[0]
        for k in range(2, len(u_list) - 1):
            gap = u_list[k + 1] - u_list[k - 1]
            if gap < best_gap:
                best_gap = gap
                best_k = k
        u_list.pop(best_k)
    return np.asarray(u_list, dtype=np.float64)


def _build_exact_apex_extension(
    verts: list[np.ndarray],
    tip_up_chain: list[int],
    tip_lo_chain: list[int],
    y_shoulder: float,
    y_max_design: float,
    ys_raw: np.ndarray,
    xl_raw: np.ndarray,
    xt_raw: np.ndarray,
    eval_zu_zl_xy,
    min_ht_base: float,
    c_root_raw: float,
) -> list[list[int]]:
    """Extend an internal collar station at ``y_shoulder`` to exact ``y_max_design`` envelope."""
    ch_end = max(float(xt_raw[-1]) - float(xl_raw[-1]), 0.0)
    ch_sh = max(float(np.interp(y_shoulder, ys_raw, xt_raw - xl_raw)), 1e-6)
    dy_rem = float(y_max_design - y_shoulder)
    if dy_rem <= 1e-12:
        return []

    pts_cur = np.asarray(verts, dtype=np.float64)
    up_pts = pts_cur[np.asarray(tip_up_chain, dtype=np.int64)]
    seg_lens = np.linalg.norm(np.diff(up_pts, axis=0), axis=1) if len(up_pts) >= 2 else np.array([ch_sh], dtype=np.float64)
    ds_tip = float(np.mean(seg_lens)) if len(seg_lens) else ch_sh
    is_point_apex = ch_end <= min(0.008 * max(c_root_raw, 1e-6), 0.55 * ds_tip)

    dx_le_rem = float(xl_raw[-1]) - float(np.interp(y_shoulder, ys_raw, xl_raw))
    dx_te_rem = float(xt_raw[-1]) - float(np.interp(y_shoulder, ys_raw, xt_raw))
    ds_oblique_rem = max(math.hypot(dy_rem, dx_le_rem), math.hypot(dy_rem, dx_te_rem), dy_rem)
    h_step = max(1.25 * float(np.percentile(seg_lens, 25)), 0.55 * ds_tip) if len(seg_lens) else ds_tip
    m_rings = max(2 if is_point_apex else 1, min(4 if is_point_apex else 6, int(round(ds_oblique_rem / max(h_step, 1e-6)))))

    x_span_up = max(float(up_pts[-1, 0] - up_pts[0, 0]), 1e-9)
    u_prev = np.clip((up_pts[:, 0] - float(up_pts[0, 0])) / x_span_up, 0.0, 1.0)
    u_prev[0] = 0.0
    u_prev[-1] = 1.0
    for k in range(1, len(u_prev) - 1):
        u_prev[k] = min(max(u_prev[k], u_prev[k - 1] + 1e-5), 1.0 - 1e-5 * (len(u_prev) - 1 - k))

    prev_up = list(tip_up_chain)
    prev_lo = list(tip_lo_chain)
    nc_0 = len(prev_up) - 1
    out_faces: list[list[int]] = []

    n_mid_rings = m_rings - 1 if is_point_apex else m_rings
    min_n_apex = 2
    for r in range(1, n_mid_rings + 1):
        frac = r / float(m_rings)
        y_r = float(y_shoulder + frac * dy_rem)
        x0_r = float(np.interp(y_r, ys_raw, xl_raw))
        x1_r = float(np.interp(y_r, ys_raw, xt_raw))
        if is_point_apex and (x1_r - x0_r) < 0.65 * h_step:
            break
        ch_r = max(x1_r - x0_r, 1e-7)
        nc_prev = len(prev_up) - 1
        if is_point_apex:
            if r == n_mid_rings:
                n_r = min(nc_prev, min_n_apex)
            else:
                rem_steps = max(n_mid_rings - r + 1, 1)
                n_prop = max(min_n_apex, int(round(nc_0 * (ch_r / ch_sh))))
                max_drop = max(2, (nc_prev - min_n_apex + rem_steps - 1) // rem_steps)
                n_r = max(min_n_apex, min(nc_prev, max(n_prop, nc_prev - max_drop)))
        else:
            n_r = max(2, min(nc_prev, int(round(nc_0 * (ch_r / ch_sh)))))
        if r == n_mid_rings and not is_point_apex:
            y_r = float(y_max_design)
            x0_r = float(xl_raw[-1])
            x1_r = float(xt_raw[-1])
            ch_r = max(x1_r - x0_r, 1e-7)
        u_r = _coarsen_chord_u(u_prev, n_r)
        n_r = len(u_r) - 1
        x_r = x0_r + u_r * ch_r
        y_arr_r = np.full_like(x_r, y_r)
        zu_r, zl_r = eval_zu_zl_xy(x_r, y_arr_r)
        zm_r = 0.5 * (zu_r + zl_r)
        min_ht_r = min_ht_base * max(ch_r / max(c_root_raw, 1e-6), 0.1)
        ht_r = np.maximum(0.5 * (zu_r - zl_r), min_ht_r)
        le_id = len(verts)
        verts.append(np.array([float(x_r[0]), y_r, float(zm_r[0])], dtype=np.float64))
        cur_up = [le_id]
        cur_lo = [le_id]
        for k in range(1, n_r):
            cur_up.append(len(verts))
            verts.append(np.array([float(x_r[k]), y_r, float(zm_r[k] + ht_r[k])], dtype=np.float64))
            cur_lo.append(len(verts))
            verts.append(np.array([float(x_r[k]), y_r, float(zm_r[k] - ht_r[k])], dtype=np.float64))
        te_id = len(verts)
        verts.append(np.array([float(x_r[-1]), y_r, float(zm_r[-1])], dtype=np.float64))
        cur_up.append(te_id)
        cur_lo.append(te_id)

        pts_arr = np.asarray(verts, dtype=np.float64)
        out_faces.extend(_stitch_monotonic_strip(pts_arr, np.asarray(prev_up), np.asarray(cur_up), u0=u_prev, u1=u_r, flip_winding=False))
        out_faces.extend(_stitch_monotonic_strip(pts_arr, np.asarray(prev_lo), np.asarray(cur_lo), u0=u_prev, u1=u_r, flip_winding=True))
        prev_up, prev_lo = cur_up, cur_lo
        u_prev = u_r

    if is_point_apex:
        x_apex = min(0.5 * (float(xl_raw[-1]) + float(xt_raw[-1])), float(xt_raw[-1]))
        zu_ap, zl_ap = eval_zu_zl_xy(np.array([x_apex]), np.array([float(y_max_design)]))
        z_apex = 0.5 * float(zu_ap[0] + zl_ap[0])
        v_apex = len(verts)
        verts.append(np.array([x_apex, float(y_max_design), z_apex], dtype=np.float64))
        for k in range(len(prev_up) - 1):
            out_faces.append([int(prev_up[k]), int(prev_up[k + 1]), v_apex])
        for k in range(len(prev_lo) - 1):
            out_faces.append([int(prev_lo[k + 1]), int(prev_lo[k]), v_apex])
    else:
        # Close finite trimmed-shoulder end flat at y = y_max_design.
        nc_end = len(prev_up) - 1
        if nc_end >= 2:
            out_faces.append([int(prev_lo[1]), int(prev_up[0]), int(prev_up[1])])
            for k in range(1, nc_end - 1):
                out_faces.append([int(prev_lo[k]), int(prev_up[k]), int(prev_lo[k + 1])])
                out_faces.append([int(prev_up[k]), int(prev_up[k + 1]), int(prev_lo[k + 1])])
            out_faces.append([int(prev_lo[nc_end - 1]), int(prev_up[nc_end - 1]), int(prev_up[nc_end])])
    return out_faces


def build_planform_collar_gmsh5_mesh(
    y_probe: np.ndarray,
    x_le_probe: np.ndarray,
    x_te_probe: np.ndarray,
    eval_zu_zl_xy,
    *,
    target_faces: int | None = None,
    half_model: bool | None = None,
    min_panels_per_chord: int | None = None,
    span_anisotropy_max: float | None = None,
    tip_refine_factor: float | None = None,
    n_le: int | None = None,
    n_te: int | None = None,
    collar_depth_h_ratio: float | None = None,
    collar_max_chord_frac: float | None = None,
    sharp_tip_min_chord_ratio: float | None = None,
    min_half_thickness_ratio: float | None = None,
    grow_ratio: float | None = None,
    flat_coarsen_factor: float | None = None,
    curvature_turn_deg: float | None = None,
    kink_y: float | None = None,
    smooth_3d_iters: int = 2,
    cap_bulge: float = 0.0,
    auto_trim_tip: bool = True,
    exact_envelope: bool = True,
    tip_surface_tris: np.ndarray | None = None,
    y_max_target: float | None = None,
    return_meta: bool = False,
):
    """Pure-geometry Gmsh 5.0.0 anisotropic half-model surface mesher with tight LE/TE collars.

    Eliminates dataset-specific ``span``/``chord``/``meshing_method`` hardcoding:
      1. Builds a smooth monotone spanwise anisotropy metric ``y_m(y)`` that compresses
         unswept interior high-AR wing spans up to ``span_anisotropy_max`` (releasing back
         to isotropic near free wingtips, kinks, symmetry root, and swept delta leading edges).
      2. Extracts planform, 3D surface area stretch ``sqrt(1 + |grad z|^2)``, wingtip
         refinement (``tip_refine_factor``), and smoothed 2nd-derivative surface curvature
         ``||grad_s n||`` on a 48x48 grid.
      3. Spaces LE stations by LE curve arc-length and TE stations independently by TE curve
         arc-length in ``(x, y_m)`` metric space, builds orthogonal wedge-safe 3-row LE and
         2-row TE structured collars, and triangulates the interior Jordan polygon via C++
         **Gmsh 5.0.0 Frontal-Delaunay** (``Mesh.Algorithm = 6``).
      4. Maps ``(x, y_m) -> (x, y)`` back to exact physical coordinates before 3D skin lifting
         and exact outer-envelope tip closure.
    """
    import gmsh
    from .neural.rans_config import load_rans_mesh_smoothing_config

    sm_cfg = load_rans_mesh_smoothing_config().surface_meshing
    eff_half = bool(sm_cfg.half_model if half_model is None else half_model)
    eff_flat = max(1.0, float(sm_cfg.flat_coarsen_factor if flat_coarsen_factor is None else flat_coarsen_factor))
    eff_aniso = max(1.0, float(sm_cfg.span_anisotropy_max if span_anisotropy_max is None else span_anisotropy_max))
    eff_tip_ref = min(1.0, max(0.25, float(sm_cfg.tip_refine_factor if tip_refine_factor is None else tip_refine_factor)))
    eff_turn_rad = math.radians(
        max(4.0, float(sm_cfg.curvature_turn_deg if curvature_turn_deg is None else curvature_turn_deg))
    )
    if target_faces is None:
        f_half_target = float(sm_cfg.base_target_faces) if sm_cfg.half_model else 0.5 * float(sm_cfg.base_target_faces)
    else:
        f_half_target = float(target_faces) if eff_half else 0.5 * float(target_faces)
    f_half_target = max(60.0, f_half_target)
    f_fine_equiv = f_half_target * (1.0 + 0.18 * (eff_flat - 1.0))
    scale_n = math.sqrt(max(f_fine_equiv, 60.0) / 1500.0)
    m_ppc_raw = int(sm_cfg.min_panels_per_chord if min_panels_per_chord is None else min_panels_per_chord)
    m_ppc = max(4, min(m_ppc_raw, int(round(m_ppc_raw * min(1.0, scale_n * 1.15)))))
    n_le_raw = int(sm_cfg.collar_le_rows if n_le is None else n_le)
    n_te_raw = int(sm_cfg.collar_te_rows if n_te is None else n_te)
    n_le_i = 2 if (f_half_target < 320 and n_le is None) else max(2, n_le_raw)
    n_te_i = 1 if (f_half_target < 320 and n_te is None) else max(1, n_te_raw)
    d_h_ratio = float(sm_cfg.collar_depth_h_ratio if collar_depth_h_ratio is None else collar_depth_h_ratio)
    max_c_frac = float(sm_cfg.collar_max_chord_frac if collar_max_chord_frac is None else collar_max_chord_frac)
    tip_min_cr = float(
        sm_cfg.sharp_tip_min_chord_ratio if sharp_tip_min_chord_ratio is None else sharp_tip_min_chord_ratio
    )
    min_ht_ratio = float(
        sm_cfg.min_half_thickness_ratio if min_half_thickness_ratio is None else min_half_thickness_ratio
    )
    lip_slope = max(0.08, min(float(sm_cfg.grow_ratio if grow_ratio is None else grow_ratio) - 1.0, 0.45))

    ys_raw_in = np.asarray(y_probe, dtype=np.float64)
    xl_raw_in = np.asarray(x_le_probe, dtype=np.float64)
    xt_raw_in = np.asarray(x_te_probe, dtype=np.float64)
    y_max_design = float(ys_raw_in[-1]) if y_max_target is None else max(float(y_max_target), float(ys_raw_in[-1]))
    ch_raw_in = np.maximum(xt_raw_in - xl_raw_in, 0.0)
    c_root_raw = max(float(ch_raw_in[0]), 1e-6)

    if auto_trim_tip:
        ys_p, xl_p, xt_p, y_tip = _auto_trim_planform_tip(
            ys_raw_in, xl_raw_in, xt_raw_in, sharp_tip_min_chord_ratio=tip_min_cr
        )
    else:
        ys_p = ys_raw_in
        xl_p = xl_raw_in
        xt_p = xt_raw_in
        y_tip = float(ys_p[-1])

    ch_p = np.maximum(xt_p - xl_p, 1e-5)
    c_root = float(ch_p[0])
    min_ht = min_ht_ratio * max(c_root, 1e-6)

    kinks = detect_planform_kinks(ys_p, xl_p, xt_p)
    if kink_y is not None and 0.06 * y_tip < float(kink_y) < 0.92 * y_tip:
        kinks = np.sort(np.r_[kinks, float(kink_y)])

    # 0. Smooth monotone anisotropic spanwise metric coordinate y_m(y)
    #    Compresses unswept interior high-AR wings so chordwise resolution doubles with zero face waste.
    n_met = 513
    y_met_grid = np.linspace(0.0, y_tip, n_met)
    xl_mg = np.interp(y_met_grid, ys_p, xl_p)
    xt_mg = np.interp(y_met_grid, ys_p, xt_p)
    ch_mg = np.maximum(xt_mg - xl_mg, 1e-5)
    eta_mg = y_met_grid / max(y_tip, 1e-12)
    finite_tip_flag = float(ch_p[-1]) > 0.08 * c_root

    w_win = max(4, n_met // 40)
    slope_sw = np.zeros(n_met, dtype=np.float64)
    for ii in range(n_met):
        i0 = max(0, ii - w_win)
        i1 = min(n_met - 1, ii + w_win)
        dy_w = max(float(y_met_grid[i1] - y_met_grid[i0]), 1e-12)
        slope_sw[ii] = max(abs(float(xl_mg[i1] - xl_mg[i0])) / dy_w, abs(float(xt_mg[i1] - xt_mg[i0])) / dy_w)
    w_unswept = 1.0 / np.sqrt(1.0 + (0.65 * slope_sw) ** 2)

    w_span = np.ones(n_met, dtype=np.float64)
    # Root transition [0, 0.07] -> [0.25, 1.0]
    tr_r = np.clip(eta_mg / 0.07, 0.0, 1.0)
    w_span = np.minimum(w_span, 0.25 + 0.75 * tr_r * tr_r * (3.0 - 2.0 * tr_r))
    # Free-tip transition [0.85, 1.0] -> [1.0, 0.0]
    tr_t = np.clip((1.0 - eta_mg) / 0.15, 0.0, 1.0)
    w_span = np.minimum(w_span, tr_t * tr_t * (3.0 - 2.0 * tr_t))
    # Kink protection |y - y_k| < 0.12 * y_tip -> 0.15
    for ky in kinks:
        tk = np.clip(np.abs(y_met_grid - float(ky)) / max(0.12 * y_tip, 1e-9), 0.0, 1.0)
        w_span = np.minimum(w_span, 0.15 + 0.85 * tk * tk * (3.0 - 2.0 * tk))

    slender_fac = np.clip((y_tip / ch_mg - 0.90) / 2.0, 0.0, 1.0)
    alpha_mg = 1.0 + (eff_aniso - 1.0) * w_unswept * w_span * slender_fac
    if eff_aniso > 1.0 + 1e-6:
        inv_a = 1.0 / alpha_mg
        ym_grid = np.r_[0.0, np.cumsum(0.5 * (inv_a[:-1] + inv_a[1:]) * np.diff(y_met_grid))]
    else:
        ym_grid = y_met_grid.copy()
    ym_tip = float(ym_grid[-1])

    def _y_to_ym(y_val):
        return np.interp(np.clip(y_val, 0.0, y_tip), y_met_grid, ym_grid)

    def _ym_to_y(ym_val):
        return np.interp(np.clip(ym_val, 0.0, ym_tip), ym_grid, y_met_grid)

    def _alpha_at_y(y_val):
        return np.interp(np.clip(y_val, 0.0, y_tip), y_met_grid, alpha_mg)

    # 1. Build 48x48 (xi, eta) 3D-metric-weighted Lipschitz continuous sizing grid
    ng = 48
    xi_g = np.linspace(0.0, 1.0, ng)
    eta_g = np.linspace(0.0, 1.0, ng)
    yg_1d = eta_g * y_tip
    ymg_1d = _y_to_ym(yg_1d)
    alpha_g = _alpha_at_y(yg_1d)
    x0_g = np.interp(yg_1d, ys_p, xl_p)
    ch_g = np.maximum(np.interp(yg_1d, ys_p, ch_p), 1e-5)
    xg_2d = x0_g[None, :] + xi_g[:, None] * ch_g[None, :]
    yg_2d = np.broadcast_to(yg_1d[None, :], (ng, ng)).copy()
    ymg_2d = np.broadcast_to(ymg_1d[None, :], (ng, ng)).copy()

    eps_fd = max(1.5e-3 * min(c_root, y_tip), 1e-5)
    fq_x = xg_2d.ravel()
    fq_y = yg_2d.ravel()
    zu0, zl0 = eval_zu_zl_xy(fq_x, fq_y)
    zux, zlx = eval_zu_zl_xy(fq_x + eps_fd, fq_y)
    zuy, zly = eval_zu_zl_xy(fq_x, np.clip(fq_y + eps_fd, 0.0, y_tip))
    gz2 = 0.5 * (
        ((zux - zu0) / eps_fd) ** 2
        + ((zuy - zu0) / eps_fd) ** 2
        + ((zlx - zl0) / eps_fd) ** 2
        + ((zly - zl0) / eps_fd) ** 2
    )
    m3d_grid = np.clip(np.sqrt(1.0 + gz2), 1.0, 2.05).reshape(ng, ng)

    # Integrate half-wing single-skin area in anisotropic metric space (x, y_m)
    dxi = 1.0 / (ng - 1)
    deta = y_tip / (ng - 1)
    w_xi = np.ones(ng); w_xi[0] = w_xi[-1] = 0.5
    w_eta = np.ones(ng); w_eta[0] = w_eta[-1] = 0.5
    da_grid = (w_xi[:, None] * w_eta[None, :]) * m3d_grid * ch_g[None, :] * dxi * deta
    da_met = da_grid / np.maximum(alpha_g[None, :], 1.0)
    area_skin_met = float(np.sum(da_met))
    area_2d_met = float(np.trapezoid(ch_p / np.maximum(_alpha_at_y(ys_p), 1.0), ys_p))

    # Target faces on ONE half-skin (upper + lower = 2 half-skins + small tip cap)
    f_one_skin_fine = max(50.0, 0.484 * f_fine_equiv)
    f_one_skin_budget = max(40.0, 0.484 * f_half_target)
    h_nom = math.sqrt((4.0 / math.sqrt(3.0)) * max(area_skin_met, area_2d_met, 1e-8) / f_one_skin_fine)
    c_p10 = max(float(np.percentile(ch_g, 10)), 1e-5)
    h_floor_abs = min(0.12 * h_nom, c_p10 / float(max(m_ppc, 6)))
    h_chord_1d = np.maximum(ch_g / float(max(m_ppc, 4)), h_floor_abs)
    h_grid = np.minimum(h_nom, h_chord_1d[None, :]) / np.sqrt(m3d_grid)

    # Smooth wingtip vortex-rollup refinement on finite-chord free tips (outer 15% span)
    if finite_tip_flag and eff_tip_ref < 0.999:
        tt_tip = np.clip((1.0 - eta_g) / 0.15, 0.0, 1.0)
        w_tip = eff_tip_ref + (1.0 - eff_tip_ref) * (tt_tip * tt_tip * (3.0 - 2.0 * tt_tip))
        h_grid = h_grid * w_tip[None, :]

    # Mild refinement near detected planform kinks
    kink_protect = np.zeros((ng, ng), dtype=np.float64)
    for ky in kinks:
        dk = np.abs(yg_2d - float(ky))
        band_k = 0.14 * y_tip
        mk = dk < band_k
        if np.any(mk):
            tk = dk[mk] / max(band_k, 1e-9)
            w_sm = tk * tk * (3.0 - 2.0 * tk)
            h_grid[mk] = np.minimum(h_grid[mk], h_grid[mk] * (0.78 + 0.22 * w_sm))
            kink_protect[mk] = np.maximum(kink_protect[mk], 1.0 - w_sm)

    # 2nd-derivative 3D surface curvature ||grad_s n|| -> coarsen flat interior & preserve curved regions
    if eff_flat > 1.0 + 1e-6:
        def _skin_curvature_2d(z_flat: np.ndarray) -> np.ndarray:
            z = z_flat.reshape(ng, ng).copy()
            for _ in range(2):
                z[1:-1, :] = 0.25 * z[:-2, :] + 0.50 * z[1:-1, :] + 0.25 * z[2:, :]
                z[:, 1:-1] = 0.25 * z[:, :-2] + 0.50 * z[:, 1:-1] + 0.25 * z[:, 2:]
            dx_c = np.maximum(dxi * ch_g[None, :], 1e-6)
            zx = np.zeros_like(z)
            zxx = np.zeros_like(z)
            zx[1:-1, :] = (z[2:, :] - z[:-2, :]) / (2.0 * dx_c)
            zx[0, :], zx[-1, :] = zx[1, :], zx[-2, :]
            zxx[1:-1, :] = (z[2:, :] - 2.0 * z[1:-1, :] + z[:-2, :]) / (dx_c * dx_c)
            zxx[0, :], zxx[-1, :] = zxx[1, :], zxx[-2, :]

            ds_eta = np.hypot(np.diff(xg_2d, axis=1), np.diff(yg_2d, axis=1))
            ds_mid = np.maximum(0.5 * (ds_eta[:, :-1] + ds_eta[:, 1:]), 1e-6)
            zs = np.zeros_like(z)
            zss = np.zeros_like(z)
            zs[:, 1:-1] = (z[:, 2:] - z[:, :-2]) / (2.0 * ds_mid)
            zs[:, 0], zs[:, -1] = zs[:, 1], zs[:, -2]
            zss[:, 1:-1] = (z[:, 2:] - 2.0 * z[:, 1:-1] + z[:, :-2]) / (ds_mid * ds_mid)
            zss[:, 0], zss[:, -1] = zss[:, 1], zss[:, -2]

            k_ch = np.abs(zxx) / np.power(1.0 + zx * zx, 1.5)
            k_sp = np.abs(zss) / np.power(1.0 + zs * zs, 1.5)
            return np.hypot(k_ch, k_sp)

        kappa_surf = np.maximum(_skin_curvature_2d(zu0), _skin_curvature_2d(zl0))
        h_base = h_grid.copy()
        u_xi_in = np.clip((xi_g - 0.17) / 0.66, 0.0, 1.0)
        w_xi_in = np.sin(math.pi * u_xi_in)[:, None] ** 2
        turn_loc = kappa_surf * h_base
        w_flat = w_xi_in * np.exp(-((turn_loc / max(0.78 * eff_turn_rad, 0.08)) ** 2)) * (1.0 - kink_protect)
        h_relaxed = h_base * (1.0 + (eff_flat - 1.0) * w_flat)
        in_band = (xi_g >= 0.17) & (xi_g <= 0.83)
        h_curv = np.where(
            in_band[:, None],
            np.maximum(eff_turn_rad / np.maximum(kappa_surf, 1e-6), h_base),
            1e9,
        )
        # Tighter mid-chord cap on slender/moderate wings vs wide BWB centerbodies
        slender_cap = np.clip((y_tip / ch_g - 1.0) / 0.5, 0.0, 1.0)
        cap_frac_1d = 0.28 * (1.0 - slender_cap) + 0.16 * slender_cap
        h_chord_flat_cap = np.minimum(cap_frac_1d[None, :] * ch_g[None, :], eff_flat * h_chord_1d[None, :])
        h_grid = np.minimum(h_relaxed, np.minimum(h_curv, np.maximum(h_base, h_chord_flat_cap)))
    else:
        w_xi_in = np.sin(math.pi * np.clip((xi_g - 0.17) / 0.66, 0.0, 1.0))[:, None] ** 2

    # Interior-weighted area-integral budget guard in metric space (x, y_m)
    pred_one_skin = float(np.sum((4.0 / math.sqrt(3.0)) * da_met / np.maximum(h_grid * h_grid, 1e-16)))
    if pred_one_skin > 1.16 * f_one_skin_budget:
        sc_b = min(math.sqrt(pred_one_skin / (1.08 * f_one_skin_budget)), 1.48)
        h_inflated = h_grid * (1.0 + (sc_b - 1.0) * w_xi_in)
        h_grid = np.minimum(h_inflated, np.maximum(h_grid, (ch_g / 6.0)[None, :]))

    # Smooth Lipschitz gradation across metric-space distances on the (xi, eta) grid
    dx_xi = np.hypot(np.diff(xg_2d, axis=0), np.diff(ymg_2d, axis=0))
    dx_eta = np.hypot(np.diff(xg_2d, axis=1), np.diff(ymg_2d, axis=1))
    for _ in range(8):
        for i in range(ng - 1):
            h_grid[i + 1, :] = np.minimum(h_grid[i + 1, :], h_grid[i, :] + lip_slope * dx_xi[i, :])
        for i in range(ng - 2, -1, -1):
            h_grid[i, :] = np.minimum(h_grid[i, :], h_grid[i + 1, :] + lip_slope * dx_xi[i, :])
        for j in range(ng - 1):
            h_grid[:, j + 1] = np.minimum(h_grid[:, j + 1], h_grid[:, j] + lip_slope * dx_eta[:, j])
        for j in range(ng - 2, -1, -1):
            h_grid[:, j] = np.minimum(h_grid[:, j], h_grid[:, j + 1] + lip_slope * dx_eta[:, j])

    def _eval_h_xym(xq: np.ndarray, ymq: np.ndarray) -> np.ndarray:
        yc = _ym_to_y(ymq)
        x0q = np.interp(yc, ys_p, xl_p)
        chq = np.maximum(np.interp(yc, ys_p, ch_p), 1e-6)
        xiq = np.clip((xq - x0q) / chq, 0.0, 1.0) * (ng - 1)
        etq = np.clip(yc / max(y_tip, 1e-12), 0.0, 1.0) * (ng - 1)
        i0 = np.clip(np.floor(xiq).astype(np.int64), 0, ng - 2)
        j0 = np.clip(np.floor(etq).astype(np.int64), 0, ng - 2)
        tx = xiq - i0
        ty = etq - j0
        v00 = h_grid[i0, j0]
        v10 = h_grid[i0 + 1, j0]
        v01 = h_grid[i0, j0 + 1]
        v11 = h_grid[i0 + 1, j0 + 1]
        return (1.0 - tx) * ((1.0 - ty) * v00 + ty * v01) + tx * ((1.0 - ty) * v10 + ty * v11)

    # 2. Independent Arc-Length Stationing along True LE and True TE Curves in (x, y_m) space
    ym_p = _y_to_ym(ys_p)
    kinks_ym = _y_to_ym(kinks) if len(kinks) else np.zeros(0, dtype=np.float64)

    def _sample_edge_curve_m(x_edge_p: np.ndarray, scale_spacing: float, n_min: int, n_max: int) -> np.ndarray:
        ds = np.hypot(np.diff(x_edge_p), np.diff(ym_p))
        ymm = 0.5 * (ym_p[:-1] + ym_p[1:])
        xm = 0.5 * (x_edge_p[:-1] + x_edge_p[1:])
        hm = np.maximum(_eval_h_xym(xm, ymm) * float(scale_spacing), 1e-6)
        dens = ds / hm
        tot = float(np.sum(dens))
        n_seg = int(np.clip(round(tot), n_min, n_max))
        cum = np.r_[0.0, np.cumsum(dens)]
        ym_s = np.interp(np.linspace(0.0, float(cum[-1]), n_seg + 1), cum, ym_p)
        ym_s[0] = 0.0
        ym_s[-1] = ym_tip
        mean_dy = ym_tip / max(n_seg, 1)
        for ky_m in kinks_ym:
            if len(ym_s) > 3:
                idx_n = int(np.argmin(np.abs(ym_s[1:-1] - ky_m))) + 1
                if (ky_m - ym_s[idx_n - 1] >= 0.38 * mean_dy) and (ym_s[idx_n + 1] - ky_m >= 0.38 * mean_dy):
                    ym_s[idx_n] = float(ky_m)
        return ym_s

    l_le_m = float(np.sum(np.hypot(np.diff(xl_p), np.diff(ym_p))))
    l_te_m = float(np.sum(np.hypot(np.diff(xt_p), np.diff(ym_p))))
    c_slender_ref = max(float(np.percentile(ch_p, 15)), 0.08 * float(np.max(ch_p)), 1e-5)
    n_max_le = min(int(round(180 * scale_n)), max(12, int(round(58 * scale_n)), int(round(4.0 * l_le_m / c_slender_ref))))
    n_max_te = min(int(round(150 * scale_n)), max(10, int(round(48 * scale_n)), int(round(3.4 * l_te_m / c_slender_ref))))
    ym_le = _sample_edge_curve_m(xl_p, 0.92, max(5, int(round(12 * scale_n))), n_max_le)
    ym_te = _sample_edge_curve_m(xt_p, 0.96, max(4, int(round(9 * scale_n))), n_max_te)
    y_le_phys = _ym_to_y(ym_le)
    y_te_phys = _ym_to_y(ym_te)
    x_le = np.interp(y_le_phys, ys_p, xl_p)
    x_te = np.interp(y_te_phys, ys_p, xt_p)

    # Synchronize interior h_grid floor with metric boundary segment lengths on (x_le, ym_le) / (x_te, ym_te)
    def _node_arc_spacing(xe_arr: np.ndarray, ye_arr: np.ndarray) -> np.ndarray:
        sl = np.maximum(np.hypot(np.diff(xe_arr), np.diff(ye_arr)), 1e-8)
        dn = np.empty(len(ye_arr), dtype=np.float64)
        dn[0], dn[-1] = sl[0], sl[-1]
        if len(ye_arr) > 2:
            dn[1:-1] = 0.5 * (sl[:-1] + sl[1:])
        return dn

    ds_le_g = np.interp(ymg_1d, ym_le, _node_arc_spacing(x_le, ym_le))
    ds_te_g = np.interp(ymg_1d, ym_te, _node_arc_spacing(x_te, ym_te))
    h_bnd_raw = (1.0 - xi_g)[:, None] * (0.86 * ds_le_g[None, :]) + xi_g[:, None] * (0.86 * ds_te_g[None, :])
    h_bnd_cap = (ch_g / max(0.72 * float(m_ppc), 6.5))[None, :]
    h_bnd_floor = np.minimum(h_bnd_raw, np.maximum(h_grid, h_bnd_cap))
    h_grid = np.maximum(h_grid, h_bnd_floor)
    for _ in range(4):
        for i in range(ng - 1):
            h_grid[i + 1, :] = np.minimum(h_grid[i + 1, :], h_grid[i, :] + lip_slope * dx_xi[i, :])
        for i in range(ng - 2, -1, -1):
            h_grid[i, :] = np.minimum(h_grid[i, :], h_grid[i + 1, :] + lip_slope * dx_xi[i, :])
        for j in range(ng - 1):
            h_grid[:, j + 1] = np.minimum(h_grid[:, j + 1], h_grid[:, j] + lip_slope * dx_eta[:, j])
        for j in range(ng - 2, -1, -1):
            h_grid[:, j] = np.minimum(h_grid[:, j], h_grid[:, j + 1] + lip_slope * dx_eta[:, j])

    # 3. Geometry-Adaptive 3D Surface-Arc-Length LE & TE Collars in (x, y_m) space
    def _compute_collar_offset_vecs(
        xe: np.ndarray,
        yme: np.ndarray,
        sign_in_x: float,
        depth_scale: float,
        max_c_fraction: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(pts_e [M+1, 2], off_vec [M+1, 2])`` guaranteed strictly non-folding inside [0, ym_tip]."""
        m_pts = len(yme)
        pts_e = np.column_stack([xe, yme])
        seg_v = np.diff(pts_e, axis=0)
        seg_l = np.maximum(np.linalg.norm(seg_v, axis=1), 1e-8)
        seg_t = seg_v / seg_l[:, None]
        tan_v = np.empty_like(pts_e)
        tan_v[0] = seg_t[0]
        tan_v[-1] = seg_t[-1]
        tan_v[1:-1] = seg_t[:-1] + seg_t[1:]
        tan_v /= np.maximum(np.linalg.norm(tan_v, axis=1, keepdims=True), 1e-12)

        nrm = np.column_stack([sign_in_x * tan_v[:, 1], -sign_in_x * tan_v[:, 0]])
        nrm[0] = [sign_in_x, 0.0]
        nrm[-1] = [sign_in_x, 0.0]
        for _ in range(8):
            sm = nrm.copy()
            sm[1:-1] = 0.25 * nrm[:-2] + 0.50 * nrm[1:-1] + 0.25 * nrm[2:]
            sm[:, 0] = sign_in_x * np.maximum(sign_in_x * sm[:, 0], 0.22)
            sm[0] = [sign_in_x, 0.0]
            sm[-1] = [sign_in_x, 0.0]
            sm /= np.maximum(np.linalg.norm(sm, axis=1, keepdims=True), 1e-12)
            nrm = sm

        ds_node = np.empty(m_pts, dtype=np.float64)
        ds_node[0] = seg_l[0]
        ds_node[-1] = seg_l[-1]
        ds_node[1:-1] = 0.5 * (seg_l[:-1] + seg_l[1:])

        h_at = _eval_h_xym(xe, yme)
        ye_phys = _ym_to_y(yme)
        ch_at = np.maximum(np.interp(ye_phys, ys_p, ch_p), 1e-5)
        zu_n, zl_n = eval_zu_zl_xy(xe + 0.08 * ch_at, ye_phys)
        ht_nose = np.maximum(0.5 * (zu_n - zl_n) - min_ht, 0.0) if sign_in_x > 0.0 else np.zeros_like(ch_at)
        d_perp = np.minimum(
            float(depth_scale) * np.minimum(ds_node, 1.15 * h_at) + 0.55 * ht_nose,
            float(max_c_fraction) * ch_at,
        )
        for _ in range(3):
            d_perp[1:-1] = 0.25 * d_perp[:-2] + 0.50 * d_perp[1:-1] + 0.25 * d_perp[2:]

        dy_raw = d_perp * nrm[:, 1]
        abs_dy = np.abs(dy_raw)
        lim_root = 0.44 * yme
        lim_tip = 0.44 * (ym_tip - yme)
        wy = np.ones(m_pts, dtype=np.float64)
        m_neg = dy_raw < -1e-12
        m_pos = dy_raw > 1e-12
        wy[m_neg] = np.minimum(1.0, lim_root[m_neg] / np.maximum(abs_dy[m_neg], 1e-12))
        wy[m_pos] = np.minimum(1.0, lim_tip[m_pos] / np.maximum(abs_dy[m_pos], 1e-12))
        wy[0] = 0.0
        wy[-1] = 0.0

        dy_off = wy * dy_raw
        nx_true = np.maximum(sign_in_x * tan_v[:, 1], 0.18)
        ny_true = -sign_in_x * tan_v[:, 0]
        dx_need = (d_perp - dy_off * ny_true) / nx_true
        dx_cap = np.minimum(1.45 * d_perp / np.maximum(np.abs(nrm[:, 0]), 0.35), float(max_c_fraction) * 1.25 * ch_at)
        dx_off = sign_in_x * np.clip(dx_need, 0.35 * d_perp, np.maximum(dx_cap, 0.36 * d_perp))
        off_vec = np.column_stack([dx_off, dy_off])

        for _ in range(14):
            p_in = pts_e + off_vec
            e_in = np.diff(p_in, axis=0)
            proj = np.einsum("ij,ij->i", e_in, seg_v) / (seg_l * seg_l)
            dy_in = np.diff(p_in[:, 1])
            bad = (proj < 0.42) | (dy_in <= 0.15 * np.diff(yme))
            if not np.any(bad):
                break
            scale = np.ones(m_pts, dtype=np.float64)
            for idx_b in np.flatnonzero(bad):
                scale[idx_b] = min(scale[idx_b], 0.80)
                scale[idx_b + 1] = min(scale[idx_b + 1], 0.80)
            off_vec *= scale[:, None]
            off_vec[1:-1] = 0.20 * off_vec[:-2] + 0.60 * off_vec[1:-1] + 0.20 * off_vec[2:]
            off_vec[0, 1] = 0.0
            off_vec[-1, 1] = 0.0
        return pts_e, off_vec

    def _build_adaptive_3d_collar(
        pts_e: np.ndarray,
        off_vec: np.ndarray,
        sign_in_x: float,
        *,
        explicit_rows: int | None,
        max_rows: int,
    ) -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray]]:
        """Sample each station along true 3D surface arc-length with conformal ``|k[j+1]-k[j]| <= 1``."""
        m_pts = len(pts_e)
        tau_q = np.linspace(0.0, 1.0, 33, dtype=np.float64) ** 1.8
        n_q = len(tau_q)
        pm_x = pts_e[:, 0:1] + tau_q[None, :] * off_vec[:, 0:1]
        pm_y = pts_e[:, 1:2] + tau_q[None, :] * off_vec[:, 1:2]
        ph_x = pm_x
        ph_y = _ym_to_y(pm_y)
        zu_q, zl_q = eval_zu_zl_xy(ph_x.ravel(), ph_y.ravel())
        zu_q = zu_q.reshape(m_pts, n_q)
        zl_q = zl_q.reshape(m_pts, n_q)
        zm_q = 0.5 * (zu_q + zl_q)
        ht_q = np.maximum(0.5 * (zu_q - zl_q), min_ht)
        z_up_q = zm_q + ht_q
        z_lo_q = zm_q - ht_q

        dx_q = np.diff(ph_x, axis=1)
        dy_q = np.diff(ph_y, axis=1)
        d2d_q = np.hypot(dx_q, dy_q)
        ds3_up = np.sqrt(dx_q * dx_q + dy_q * dy_q + np.diff(z_up_q, axis=1) ** 2)
        ds3_lo = np.sqrt(dx_q * dx_q + dy_q * dy_q + np.diff(z_lo_q, axis=1) ** 2)
        ds3_q = np.maximum(ds3_up, ds3_lo)
        s3_cum = np.concatenate([np.zeros((m_pts, 1), dtype=np.float64), np.cumsum(ds3_q, axis=1)], axis=1)
        s3_tot = np.maximum(s3_cum[:, -1], 1e-9)

        # Physical boundary edge spacing and interior target spacing
        pe_phys = np.column_stack([pts_e[:, 0], _ym_to_y(pts_e[:, 1]), zm_q[:, 0]])
        e_phys_l = np.maximum(np.linalg.norm(np.diff(pe_phys, axis=0), axis=1), 1e-8)
        ds_edge_phys = np.empty(m_pts, dtype=np.float64)
        ds_edge_phys[0] = e_phys_l[0]
        ds_edge_phys[-1] = e_phys_l[-1]
        ds_edge_phys[1:-1] = 0.5 * (e_phys_l[:-1] + e_phys_l[1:])
        p_in_m = pts_e + off_vec
        h_int_phys = np.maximum(_eval_h_xym(p_in_m[:, 0], p_in_m[:, 1]), 1e-8)
        ch_phys = np.maximum(np.interp(pe_phys[:, 1], ys_p, ch_p), 1e-5)

        # 3D nose tangent turning angle & bluntness weight
        dz_climb = np.maximum(ht_q[:, -1] - ht_q[:, 0], 0.0)
        d2d_0 = np.maximum(np.sum(d2d_q[:, :3], axis=1), 1e-9)
        dht_0 = np.maximum(ht_q[:, 3] - ht_q[:, 0], 0.0)
        d2d_1 = np.maximum(np.sum(d2d_q[:, -3:], axis=1), 1e-9)
        dht_1 = np.maximum(ht_q[:, -1] - ht_q[:, -4], 0.0)
        gamma_0 = np.arctan2(dht_0, d2d_0)
        gamma_1 = np.arctan2(dht_1, d2d_1)
        theta_nose = np.maximum(0.0, gamma_0 - gamma_1)
        blunt_weight = np.clip(2.4 * dz_climb / np.maximum(ds_edge_phys, 1e-8), 0.0, 1.0)

        if explicit_rows is not None:
            k_rows = np.full(m_pts, max(1, int(explicit_rows)), dtype=np.int64)
        else:
            k_hi = max(1, int(max_rows))
            d_perp_phys = np.hypot(off_vec[:, 0], _ym_to_y(pts_e[:, 1] + off_vec[:, 1]) - pe_phys[:, 1])
            d_ar_ref = np.minimum(s3_tot, np.maximum(d_perp_phys, 0.72 * s3_tot))
            if sign_in_x > 0.0:
                h_ref = np.maximum(0.78 * ds_edge_phys, np.minimum(ds_edge_phys, 0.95 * h_int_phys))
                ratio_s = s3_tot / np.maximum(0.76 * h_ref, 1e-8)
                k_iso = (
                    1
                    + (ratio_s >= 1.18).astype(np.int64)
                    + (ratio_s >= 1.78).astype(np.int64)
                    + (ratio_s >= 2.38).astype(np.int64)
                )
                k_ar_cap = np.maximum(1, np.floor(d_ar_ref / np.maximum(0.62 * ds_edge_phys, 1e-8))).astype(np.int64)
                k_cap = np.minimum(
                    k_ar_cap,
                    np.maximum(1, np.floor(0.32 * ch_phys / np.maximum(0.38 * ds_edge_phys, 1e-8))).astype(np.int64),
                )
                k_raw = np.minimum(k_cap, np.clip(k_iso, 1, k_hi))
            else:
                h_ref = np.maximum(0.82 * ds_edge_phys, np.minimum(ds_edge_phys, 0.95 * h_int_phys))
                ratio_s = s3_tot / np.maximum(0.82 * h_ref, 1e-8)
                k_iso = 1 + (ratio_s >= 1.35).astype(np.int64) + (ratio_s >= 2.20).astype(np.int64)
                k_ar_cap = np.maximum(1, np.floor(d_ar_ref / np.maximum(0.65 * ds_edge_phys, 1e-8))).astype(np.int64)
                k_cap = np.minimum(
                    k_ar_cap,
                    np.maximum(1, np.floor(0.24 * ch_phys / np.maximum(0.42 * ds_edge_phys, 1e-8))).astype(np.int64),
                )
                k_raw = np.minimum(k_cap, np.clip(k_iso, 1, k_hi))
            k_rows = k_raw.copy()
            if m_pts >= 3:
                for j in range(1, m_pts - 1):
                    k_rows[j] = int(np.median(k_raw[j - 1 : j + 2]))
            for j in range(m_pts - 1):
                if k_rows[j + 1] > k_rows[j] + 1:
                    k_rows[j + 1] = k_rows[j] + 1
            for j in range(m_pts - 2, -1, -1):
                if k_rows[j] > k_rows[j + 1] + 1:
                    k_rows[j] = k_rows[j + 1] + 1
            for j in range(m_pts - 1):
                if k_rows[j + 1] > k_rows[j] + 1:
                    k_rows[j + 1] = k_rows[j] + 1

        # Precompute & spanwise-smooth first-row tau_1 across adaptive row-count transitions
        tau1_arr = np.ones(m_pts, dtype=np.float64)
        g_arr = np.clip(float(sm_cfg.grow_ratio if grow_ratio is None else grow_ratio) + 0.06 * blunt_weight, 1.10, 1.28)
        for j in range(m_pts):
            kj = int(k_rows[j])
            if kj > 1:
                gj = float(g_arr[j])
                fr1 = (1.0 / kj) if abs(gj - 1.0) <= 1e-4 else ((gj - 1.0) / (gj ** kj - 1.0))
                t1 = float(np.interp(fr1 * float(s3_tot[j]), s3_cum[j], tau_q))
                d_min1 = min(0.22, 0.42 / float(kj))
                tau1_arr[j] = min(max(t1, d_min1), 1.0 - d_min1 * (kj - 1))
        if sign_in_x > 0.0 and m_pts >= 5 and np.any(k_rows > 1):
            t1_sm = tau1_arr.copy()
            for _ in range(10):
                nxt = t1_sm.copy()
                nxt[1:-1] = 0.25 * t1_sm[:-2] + 0.50 * t1_sm[1:-1] + 0.25 * t1_sm[2:]
                m_gt1 = k_rows > 1
                t1_sm[m_gt1] = np.clip(nxt[m_gt1], 0.06, 0.68)
            tau1_arr = t1_sm

        chains_xym: list[np.ndarray] = []
        fracs_list: list[np.ndarray] = []
        for j in range(m_pts):
            kj = int(k_rows[j])
            gj = float(g_arr[j])
            if kj == 1:
                tau_r = np.array([0.0, 1.0], dtype=np.float64)
            elif kj == 2:
                tau_r = np.array([0.0, float(tau1_arr[j]), 1.0], dtype=np.float64)
            else:
                t1 = float(tau1_arr[j])
                s1 = float(np.interp(t1, tau_q, s3_cum[j]))
                rem_k = kj - 1
                r_idx = np.arange(rem_k + 1, dtype=np.float64)
                fr_rem = np.linspace(0.0, 1.0, rem_k + 1) if abs(gj - 1.0) <= 1e-4 else ((gj ** r_idx - 1.0) / (gj ** rem_k - 1.0))
                s_rem = s1 + fr_rem * max(float(s3_tot[j]) - s1, 1e-9)
                tau_rem = np.interp(s_rem, s3_cum[j], tau_q)
                tau_r = np.concatenate([[0.0], tau_rem])
                tau_r[1] = t1
                tau_r[-1] = 1.0
                d_tau_min = min(0.16, 0.55 * (1.0 - t1) / float(rem_k))
                for r in range(2, kj):
                    tau_r[r] = min(max(tau_r[r], tau_r[r - 1] + d_tau_min), 1.0 - d_tau_min * (kj - r))
            pts_j = pts_e[j : j + 1] + tau_r[:, None] * off_vec[j : j + 1]
            chains_xym.append(pts_j)
            fr_act = np.interp(tau_r, tau_q, s3_cum[j]) / float(s3_tot[j])
            fr_act[0] = 0.0
            fr_act[-1] = 1.0
            fracs_list.append(fr_act)
        return chains_xym, k_rows, fracs_list

    eff_max_c = max(max_c_frac, 0.20)
    pts_le_e, off_le = _compute_collar_offset_vecs(x_le, ym_le, +1.0, d_h_ratio, eff_max_c)
    pts_te_e, off_te = _compute_collar_offset_vecs(x_te, ym_te, -1.0, 0.82 * d_h_ratio, 0.88 * eff_max_c)

    # Guarantee clean interior chordwise clearance between inner LE collar and inner TE collar everywhere
    b_front = (pts_le_e + off_le).copy()
    b_back_asc = (pts_te_e + off_te).copy()
    ym_chk = np.unique(np.r_[b_front[:, 1], b_back_asc[:, 1]])
    y_chk = _ym_to_y(ym_chk)
    xf_chk = np.interp(ym_chk, b_front[:, 1], b_front[:, 0])
    xb_chk = np.interp(ym_chk, b_back_asc[:, 1], b_back_asc[:, 0])
    ch_chk = np.maximum(np.interp(y_chk, ys_p, ch_p), 1e-5)
    min_gap = 0.20 * ch_chk
    if np.any((xb_chk - xf_chk) < min_gap):
        for j in range(len(b_front)):
            ymj = float(b_front[j, 1])
            yj = float(_ym_to_y(ymj))
            xb_at = float(np.interp(ymj, b_back_asc[:, 1], b_back_asc[:, 0]))
            x0_at = float(np.interp(yj, ys_p, xl_p))
            x1_at = float(np.interp(yj, ys_p, xt_p))
            ch_at = max(x1_at - x0_at, 1e-5)
            lim_f = x0_at + min(b_front[j, 0] - x0_at, 0.36 * ch_at)
            if xb_at - lim_f < 0.20 * ch_at:
                lim_f = x0_at + 0.32 * ch_at
            if lim_f < b_front[j, 0]:
                ratio = max(0.1, (lim_f - pts_le_e[j, 0]) / max(b_front[j, 0] - pts_le_e[j, 0], 1e-9))
                off_le[j] *= ratio
        b_front = (pts_le_e + off_le).copy()
        for k in range(len(b_back_asc)):
            ymk = float(b_back_asc[k, 1])
            yk = float(_ym_to_y(ymk))
            xf_at = float(np.interp(ymk, b_front[:, 1], b_front[:, 0]))
            x0_at = float(np.interp(yk, ys_p, xl_p))
            x1_at = float(np.interp(yk, ys_p, xt_p))
            ch_at = max(x1_at - x0_at, 1e-5)
            lim_b = max(b_back_asc[k, 0], xf_at + 0.20 * ch_at)
            if lim_b > b_back_asc[k, 0]:
                ratio = max(0.1, (pts_te_e[k, 0] - lim_b) / max(pts_te_e[k, 0] - b_back_asc[k, 0], 1e-9))
                off_te[k] *= ratio
        b_back_asc = (pts_te_e + off_te).copy()

    le_max_rows = 2 if f_half_target < 320 else 4
    te_max_rows = 1 if f_half_target < 320 else 2
    le_chains_xym, k_le_rows, le_fracs_list = _build_adaptive_3d_collar(
        pts_le_e, off_le, +1.0,
        explicit_rows=(None if n_le is None else int(n_le)),
        max_rows=le_max_rows,
    )
    te_chains_xym, k_te_rows, te_fracs_list = _build_adaptive_3d_collar(
        pts_te_e, off_te, -1.0,
        explicit_rows=(None if n_te is None else int(n_te)),
        max_rows=te_max_rows,
    )

    def _subdivide_1d_by_h(xa: float, xb: float, ym_const: float, min_segs: int) -> np.ndarray:
        span_x = abs(xb - xa)
        if span_x <= 1e-8:
            return np.array([xa, xb], dtype=np.float64)
        xp = np.linspace(xa, xb, 65)
        hp = np.maximum(_eval_h_xym(xp, np.full_like(xp, ym_const)), 1e-6)
        ds = np.abs(np.diff(xp))
        dens = ds / (0.5 * (hp[:-1] + hp[1:]))
        n_s = max(min_segs, int(round(float(np.sum(dens)))))
        cum = np.r_[0.0, np.cumsum(dens)]
        xs = np.interp(np.linspace(0.0, float(cum[-1]), n_s + 1), cum, xp)
        xs[0], xs[-1] = xa, xb
        return xs

    x_tip_in = _subdivide_1d_by_h(float(b_front[-1, 0]), float(b_back_asc[-1, 0]), ym_tip, 2)
    x_root_in = _subdivide_1d_by_h(float(b_back_asc[0, 0]), float(b_front[0, 0]), 0.0, 3)

    n_le_pts = len(b_front)
    n_tip_in = len(x_tip_in) - 1
    n_te_pts = len(b_back_asc)
    n_root_in = len(x_root_in) - 1

    b_tip = np.column_stack([x_tip_in[1:-1], np.full(max(0, n_tip_in - 1), ym_tip)])
    b_back = b_back_asc[::-1]
    b_root = np.column_stack([x_root_in[1:-1], np.zeros(max(0, n_root_in - 1))])
    b_poly = np.vstack([b_front, b_tip, b_back, b_root])
    n_b = len(b_poly)

    # 4. Triangulate Interior Jordan Polygon in (x, y_m) space with Gmsh 5.0.0 Frontal-Delaunay
    with _gmsh_isolated_model(gmsh, "dpanel_planform_interior_gmsh5"):
        geo = gmsh.model.geo

        b_h_init = _eval_h_xym(b_poly[:, 0], b_poly[:, 1])
        p_tags = [geo.addPoint(float(b_poly[i, 0]), float(b_poly[i, 1]), 0.0, float(b_h_init[i])) for i in range(n_b)]
        l_tags = [geo.addLine(p_tags[i], p_tags[(i + 1) % n_b]) for i in range(n_b)]
        for lt in l_tags:
            geo.mesh.setTransfiniteCurve(lt, 2)
        cl_tag = geo.addCurveLoop(l_tags)
        s_tag = geo.addPlaneSurface([cl_tag])
        geo.synchronize()

        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMin", float(h_grid.min()) * 0.45)
        gmsh.option.setNumber("Mesh.MeshSizeMax", float(h_grid.max()) * 1.35)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.Optimize", 1)

        def _size_cb(dim, tag, x, y, z, lc):
            del dim, tag, z, lc
            yc = float(np.interp(min(max(float(y), 0.0), ym_tip), ym_grid, y_met_grid))
            et_f = (yc / max(y_tip, 1e-12)) * (ng - 1)
            j0 = min(max(int(et_f), 0), ng - 2)
            ty = et_f - j0
            x0_loc = (1.0 - ty) * float(x0_g[j0]) + ty * float(x0_g[j0 + 1])
            ch_loc = max((1.0 - ty) * float(ch_g[j0]) + ty * float(ch_g[j0 + 1]), 1e-6)
            xi_f = min(max((float(x) - x0_loc) / ch_loc, 0.0), 1.0) * (ng - 1)
            i0 = min(max(int(xi_f), 0), ng - 2)
            tx = xi_f - i0
            v00 = float(h_grid[i0, j0])
            v10 = float(h_grid[i0 + 1, j0])
            v01 = float(h_grid[i0, j0 + 1])
            v11 = float(h_grid[i0 + 1, j0 + 1])
            return (1.0 - tx) * ((1.0 - ty) * v00 + ty * v01) + tx * ((1.0 - ty) * v10 + ty * v11)

        gmsh.model.mesh.setSizeCallback(_size_cb)
        gmsh.model.mesh.generate(2)

        ntags, ncoords, _ = gmsh.model.mesh.getNodes()
        etags, enodes = gmsh.model.mesh.getElementsByType(2, s_tag)
        if len(etags) == 0:
            raise RuntimeError("Gmsh 5.0.0 returned zero interior triangles")
        pts_gmsh = np.asarray(ncoords, dtype=np.float64).reshape(-1, 3)[:, :2]
        tag_to_raw = {int(t): idx for idx, t in enumerate(ntags)}

        b_node_tags = []
        for pt_tag in p_tags:
            nt_p, _, _ = gmsh.model.mesh.getNodes(0, pt_tag)
            b_node_tags.append(int(nt_p[0]))
        b_tag_set = set(b_node_tags)
        remap_tag: dict[int, int] = {t_b: i_b for i_b, t_b in enumerate(b_node_tags)}
        ordered_xy = [b_poly.copy()]
        in_xy_list = []
        next_id = n_b
        for t_all in ntags:
            ti = int(t_all)
            if ti not in b_tag_set:
                remap_tag[ti] = next_id
                next_id += 1
                in_xy_list.append(pts_gmsh[tag_to_raw[ti]])
        if in_xy_list:
            ordered_xy.append(np.asarray(in_xy_list, dtype=np.float64))
        all2d_m = np.vstack(ordered_xy)
        simp = np.fromiter((remap_tag[int(v)] for v in enodes), dtype=np.int64, count=len(enodes)).reshape(-1, 3)

    # Map (x, y_m) back to exact physical (x, y) coordinates!
    all2d = all2d_m.copy()
    all2d[:, 1] = _ym_to_y(all2d_m[:, 1])
    le_chains_xy = [np.column_stack([ch[:, 0], _ym_to_y(ch[:, 1])]) for ch in le_chains_xym]
    te_chains_xy = [np.column_stack([ch[:, 0], _ym_to_y(ch[:, 1])]) for ch in te_chains_xym]
    n_le_pts = len(le_chains_xy)
    n_te_pts = len(te_chains_xy)

    # Ensure positive 2D CCW orientation for upper skin (+z outward)
    t2d = all2d[simp]
    sa = (t2d[:, 1, 0] - t2d[:, 0, 0]) * (t2d[:, 2, 1] - t2d[:, 0, 1]) - (t2d[:, 1, 1] - t2d[:, 0, 1]) * (
        t2d[:, 2, 0] - t2d[:, 0, 0]
    )
    neg_m = sa < 0.0
    if np.any(neg_m):
        simp[neg_m] = simp[neg_m][:, [0, 2, 1]]

    # Optional 3D area-weighted tangential smoothing of interior vertices on curved skins
    def _lift_and_smooth_3d(xy_pts: np.ndarray, tri_idx: np.ndarray, bank_sign: float) -> tuple[np.ndarray, np.ndarray]:
        pts_cur = xy_pts.copy()
        zu_a, zl_a = eval_zu_zl_xy(pts_cur[:, 0], pts_cur[:, 1])
        zm_a = 0.5 * (zu_a + zl_a)
        ht_a = np.maximum(0.5 * (zu_a - zl_a), min_ht)
        z_a = zm_a + ht_a if bank_sign > 0 else zm_a - ht_a
        if int(smooth_3d_iters) <= 0 or len(pts_cur) <= n_b:
            return pts_cur, z_a
        v2f_loc: list[list[int]] = [[] for _ in range(len(pts_cur))]
        for fi, (a, b, c) in enumerate(tri_idx):
            v2f_loc[int(a)].append(fi)
            v2f_loc[int(b)].append(fi)
            v2f_loc[int(c)].append(fi)
        for _ in range(int(smooth_3d_iters)):
            xyz_cur = np.column_stack([pts_cur[:, 0], pts_cur[:, 1], z_a])
            tri_xyz = xyz_cur[tri_idx]
            cr = np.cross(tri_xyz[:, 1] - tri_xyz[:, 0], tri_xyz[:, 2] - tri_xyz[:, 0])
            ar = 0.5 * np.linalg.norm(cr, axis=1)
            ctr = tri_xyz.mean(axis=1)
            cand_xy = pts_cur.copy()
            for vi in range(n_b, len(pts_cur)):
                fl = v2f_loc[vi]
                if not fl:
                    continue
                ws = ar[fl]
                wsum = float(ws.sum())
                if wsum <= 1e-18:
                    continue
                tgt = (ws[:, None] * ctr[fl]).sum(axis=0) / wsum
                cand_xy[vi] = 0.45 * tgt[:2] + 0.55 * pts_cur[vi]
            pts_try = pts_cur.copy()
            pts_try[n_b:] = cand_xy[n_b:]
            t_try = pts_try[tri_idx]
            sa_try = (
                (t_try[:, 1, 0] - t_try[:, 0, 0]) * (t_try[:, 2, 1] - t_try[:, 0, 1])
                - (t_try[:, 1, 1] - t_try[:, 0, 1]) * (t_try[:, 2, 0] - t_try[:, 0, 0])
            )
            if np.all(sa_try > 1e-13):
                pts_cur[n_b:] = cand_xy[n_b:]
                zu_n, zl_n = eval_zu_zl_xy(pts_cur[n_b:, 0], pts_cur[n_b:, 1])
                zm_n = 0.5 * (zu_n + zl_n)
                ht_n = np.maximum(0.5 * (zu_n - zl_n), min_ht)
                z_a[n_b:] = zm_n + ht_n if bank_sign > 0 else zm_n - ht_n
        return pts_cur, z_a

    # 5. Assemble Watertight 3D Half-Wing + Beveled Tip Cap + Mirror Full Wall
    verts: list[np.ndarray] = []
    le_edge_xy = np.asarray([ch[0] for ch in le_chains_xy], dtype=np.float64)
    zu_le, zl_le = eval_zu_zl_xy(le_edge_xy[:, 0], le_edge_xy[:, 1])
    le_ids = np.arange(n_le_pts, dtype=np.int64)
    verts.extend(np.column_stack([le_edge_xy[:, 0], le_edge_xy[:, 1], 0.5 * (zu_le + zl_le)]))

    te_edge_xy = np.asarray([ch[0] for ch in te_chains_xy], dtype=np.float64)
    zu_te, zl_te = eval_zu_zl_xy(te_edge_xy[:, 0], te_edge_xy[:, 1])
    te_ids = len(verts) + np.arange(n_te_pts, dtype=np.int64)
    verts.extend(np.column_stack([te_edge_xy[:, 0], te_edge_xy[:, 1], 0.5 * (zu_te + zl_te)]))

    faces_h_list: list[np.ndarray] = []
    tip_up_chain = [int(le_ids[-1])]
    tip_lo_chain = [int(le_ids[-1])]

    for side in (+1, -1):
        xy_s, z_all = _lift_and_smooth_3d(all2d, simp, float(side))
        base_all = len(verts)
        verts.extend(np.column_stack([xy_s[:, 0], xy_s[:, 1], z_all]))
        all_ids = base_all + np.arange(len(xy_s), dtype=np.int64)

        b_front_ids = all_ids[:n_le_pts]
        b_tip_ids = all_ids[n_le_pts : n_le_pts + max(0, n_tip_in - 1)]
        b_back_ids = all_ids[n_le_pts + max(0, n_tip_in - 1) : n_le_pts + max(0, n_tip_in - 1) + n_te_pts][::-1]

        le_chains_ids: list[np.ndarray] = []
        for j in range(n_le_pts):
            ch_xy = le_chains_xy[j]
            kj = len(ch_xy) - 1
            if kj > 1:
                rx, ry = ch_xy[1:kj, 0], ch_xy[1:kj, 1]
                zu_r, zl_r = eval_zu_zl_xy(rx, ry)
                zm_r = 0.5 * (zu_r + zl_r)
                ht_r = np.maximum(0.5 * (zu_r - zl_r), min_ht)
                zr = zm_r + ht_r if side > 0 else zm_r - ht_r
                mid_ids = len(verts) + np.arange(kj - 1, dtype=np.int64)
                verts.extend(np.column_stack([rx, ry, zr]))
                chain_id = np.concatenate([[int(le_ids[j])], mid_ids, [int(b_front_ids[j])]])
            else:
                chain_id = np.array([int(le_ids[j]), int(b_front_ids[j])], dtype=np.int64)
            le_chains_ids.append(chain_id)

        te_chains_ids: list[np.ndarray] = []
        for j in range(n_te_pts):
            ch_xy = te_chains_xy[j]
            kj = len(ch_xy) - 1
            if kj > 1:
                rx, ry = ch_xy[1:kj, 0], ch_xy[1:kj, 1]
                zu_r, zl_r = eval_zu_zl_xy(rx, ry)
                zm_r = 0.5 * (zu_r + zl_r)
                ht_r = np.maximum(0.5 * (zu_r - zl_r), min_ht)
                zr = zm_r + ht_r if side > 0 else zm_r - ht_r
                mid_ids = len(verts) + np.arange(kj - 1, dtype=np.int64)
                verts.extend(np.column_stack([rx, ry, zr]))
                chain_id = np.concatenate([[int(te_ids[j])], mid_ids, [int(b_back_ids[j])]])
            else:
                chain_id = np.array([int(te_ids[j]), int(b_back_ids[j])], dtype=np.int64)
            te_chains_ids.append(chain_id)

        pts_tmp = np.asarray(verts, dtype=np.float64)
        collar_tris: list[list[int]] = []
        for j in range(n_le_pts - 1):
            c0, c1 = le_chains_ids[j], le_chains_ids[j + 1]
            if len(c0) == len(c1):
                collar_tris.extend(_triangulate_collar_3d(pts_tmp, c0, c1, flip_winding=(side > 0)).tolist())
            else:
                collar_tris.extend(
                    _stitch_monotonic_strip(
                        pts_tmp, c0, c1,
                        u0=le_fracs_list[j], u1=le_fracs_list[j + 1],
                        flip_winding=(side < 0),
                    )
                )
        for j in range(n_te_pts - 1):
            c0, c1 = te_chains_ids[j], te_chains_ids[j + 1]
            if len(c0) == len(c1):
                collar_tris.extend(_triangulate_collar_3d(pts_tmp, c0, c1, flip_winding=(side < 0)).tolist())
            else:
                collar_tris.extend(
                    _stitch_monotonic_strip(
                        pts_tmp, c0, c1,
                        u0=te_fracs_list[j], u1=te_fracs_list[j + 1],
                        flip_winding=(side > 0),
                    )
                )
        faces_h_list.append(np.asarray(collar_tris, dtype=np.int64))

        in_tris = all_ids[simp]
        if side < 0:
            in_tris = in_tris[:, [0, 2, 1]]
        faces_h_list.append(in_tris)

        chain_tip = (
            [int(v) for v in le_chains_ids[-1][1:]]
            + [int(v) for v in b_tip_ids]
            + [int(v) for v in te_chains_ids[-1][::-1]]
        )
        if side > 0:
            tip_up_chain.extend(chain_tip)
        else:
            tip_lo_chain.extend(chain_tip)

    # Exact outer-envelope wingtip closure:
    #   - If exact_envelope and shoulder y_tip < y_max_design with sharp/tapered apex (no CFD tip surface):
    #     extend cleanly to exact y_max_design (point apex or finite tip chord).
    #   - If exact_envelope and tip_surface_tris is supplied with y_tip < y_max_design:
    #     build a rounded CFD-conforming cap whose lateral reach equals exactly (y_max_design - y_tip).
    #   - If y_tip == y_max_design and cap_bulge <= 1e-9 (default):
    #     close flat strictly in the y = y_max_design plane (zero outward bulge).
    nc_tip = len(tip_up_chain) - 1
    dy_cap_exact = max(0.0, y_max_design - y_tip)
    use_apex_ext = bool(exact_envelope and dy_cap_exact > 1e-6 * max(y_max_design, 1.0) and tip_surface_tris is None)
    use_cfd_tip_cap = bool(exact_envelope and dy_cap_exact > 1e-6 * max(y_max_design, 1.0) and tip_surface_tris is not None and len(tip_surface_tris) > 0)
    if use_apex_ext:
        cap_f = _build_exact_apex_extension(
            verts, tip_up_chain, tip_lo_chain, y_tip, y_max_design,
            ys_raw_in, xl_raw_in, xt_raw_in, eval_zu_zl_xy, min_ht, c_root_raw,
        )
        xh = np.asarray(verts, dtype=np.float64)
        xh[np.abs(xh[:, 1]) <= 1e-9 * max(y_max_design, 1.0), 1] = 0.0
        faces_h_list.append(np.asarray(cap_f, dtype=np.int64))
        tip_closure_mode = "exact_apex_extension"
    else:
        flat_cap = (not use_cfd_tip_cap) and (float(cap_bulge) <= 1e-9)
        bulge = 0.0 if flat_cap else min(max(float(cap_bulge), 0.35), 0.95)
        tip_ratios = []
        tip_ds_l = []
        tip_thk_l = []
        for i in range(1, nc_tip):
            pu_i = np.asarray(verts[tip_up_chain[i]], dtype=np.float64)
            pl_i = np.asarray(verts[tip_lo_chain[i]], dtype=np.float64)
            pp_i = np.asarray(verts[tip_up_chain[i - 1]], dtype=np.float64)
            pn_i = np.asarray(verts[tip_up_chain[i + 1]], dtype=np.float64)
            ds_i = max(0.5 * (float(np.linalg.norm(pu_i - pp_i)) + float(np.linalg.norm(pn_i - pu_i))), 1e-9)
            thk_i = max(float(pu_i[2] - pl_i[2]), 1e-6)
            tip_ds_l.append(ds_i)
            tip_thk_l.append(thk_i)
            tip_ratios.append(thk_i / ds_i)
        ds_tip_med = float(np.median(tip_ds_l)) if tip_ds_l else 1.0
        thk_tip_med = float(np.median(tip_thk_l)) if tip_thk_l else 0.0
        ht_tip_max = max((0.5 * t for t in tip_thk_l), default=1e-6)
        if flat_cap:
            cap_strips = 1 if (thk_tip_med <= 1.15 * ds_tip_med) else 2
        else:
            cap_strips = 2 if (not tip_ratios or min(tip_ratios) < 0.36) else 4
        # Collapse pinched LE/TE tip-cap corners to single-strip wedges so sharp edges do not form sliver fans.
        thick_idx: list[int] = []
        if cap_strips >= 2 and nc_tip >= 3:
            thick_idx = [i for i in range(1, nc_tip) if tip_ratios[i - 1] >= 0.42]
            if not thick_idx:
                flat_cap = True
                cap_strips = 1
                bulge = 0.0
        i_first = int(thick_idx[0]) if thick_idx else 1
        i_last = int(thick_idx[-1]) if thick_idx else max(1, nc_tip - 1)
        sl_le_tip = 0.0
        sl_te_tip = 0.0
        x_le_tip = float(xl_p[-1])
        x_te_tip = float(xt_p[-1])
        c_tip_sh = max(x_te_tip - x_le_tip, 1e-6)
        tip_proj = None
        tip_scale = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        if use_cfd_tip_cap:
            m_sw = ys_p >= 0.88 * y_tip
            if int(m_sw.sum()) >= 2 and float(ys_p[m_sw][-1] - ys_p[m_sw][0]) > 1e-6:
                sl_le_tip = float(np.polyfit(ys_p[m_sw], xl_p[m_sw], 1)[0])
                sl_te_tip = float(np.polyfit(ys_p[m_sw], xt_p[m_sw], 1)[0])
            k_y_tip = max(3.5, 1.6 * math.hypot(1.0, max(abs(sl_le_tip), abs(sl_te_tip))))
            tip_scale = np.array([1.0, k_y_tip, 1.0], dtype=np.float64)
            ts_arr = np.asarray(tip_surface_tris, dtype=np.float64).reshape(-1, 3, 3)
            if len(ts_arr) > 0:
                tip_pts_flat = ts_arr.reshape(-1, 3)
                tip_f_flat = np.arange(len(tip_pts_flat), dtype=np.int64).reshape(-1, 3)
                tip_proj = _surface_projector(tip_pts_flat * tip_scale, tip_f_flat, k_cand=12)

        grid_t = np.empty((nc_tip + 1, cap_strips + 1), dtype=np.int64)
        grid_t[0, :] = tip_up_chain[0]
        grid_t[nc_tip, :] = tip_up_chain[-1]
        grid_t[:, 0] = tip_up_chain
        grid_t[:, cap_strips] = tip_lo_chain
        prev_cap_x = [float(verts[tip_up_chain[i_first - 1]][0])] * max(0, cap_strips - 1)
        row_start = i_first if (cap_strips >= 2 and nc_tip >= 3) else 1
        row_end = i_last if (cap_strips >= 2 and nc_tip >= 3) else (nc_tip - 1)
        for i in range(row_start, row_end + 1):
            pu = np.asarray(verts[tip_up_chain[i]], dtype=np.float64)
            pl = np.asarray(verts[tip_lo_chain[i]], dtype=np.float64)
            ht_tip = max(0.5 * float(pu[2] - pl[2]), 1e-6)
            y_sh_pt = float(pu[1])
            zm_tip = 0.5 * (float(pu[2]) + float(pl[2]))
            xm_tip = 0.5 * (float(pu[0]) + float(pl[0]))
            xi_i = float(np.clip((xm_tip - x_le_tip) / c_tip_sh, 0.0, 1.0))
            sl_x_i = (1.0 - xi_i) * sl_le_tip + xi_i * sl_te_tip
            prev_cap_z = float(pu[2])
            for k in range(1, cap_strips):
                if flat_cap:
                    fk = k / float(cap_strips)
                    pt_cap = np.array([
                        (1.0 - fk) * float(pu[0]) + fk * float(pl[0]),
                        y_sh_pt,
                        (1.0 - fk) * float(pu[2]) + fk * float(pl[2]),
                    ], dtype=np.float64)
                elif use_cfd_tip_cap:
                    th = math.pi * k / cap_strips
                    st = 1.0 if (2 * k == cap_strips) else math.sin(th)
                    ct = 0.0 if (2 * k == cap_strips) else math.cos(th)
                    ry_tip = dy_cap_exact * (ht_tip / max(ht_tip_max, 1e-9))
                    dy_k = min(ry_tip * st, dy_cap_exact)
                    pt_init = np.array(
                        [xm_tip + sl_x_i * dy_k, min(y_sh_pt + dy_k, float(y_max_design)), zm_tip + ht_tip * ct],
                        dtype=np.float64,
                    )
                    pt_cap = pt_init
                    if tip_proj is not None and dy_k > 1e-9:
                        p_hit_sc, _ = tip_proj(pt_init * tip_scale)
                        p_hit = np.asarray(p_hit_sc, dtype=np.float64) / tip_scale
                        z_hi_lim = prev_cap_z - 1e-6 * ht_tip
                        z_lo_lim = float(pl[2]) + 1e-6 * ht_tip
                        if (
                            float(np.linalg.norm(p_hit - pt_init)) <= 1.35 * max(dy_cap_exact, ht_tip_max)
                            and y_sh_pt + 1e-4 * dy_cap_exact <= float(p_hit[1]) <= float(y_max_design) + 1e-7
                            and z_lo_lim < float(p_hit[2]) < z_hi_lim
                            and float(p_hit[0]) > prev_cap_x[k - 1] + 1e-6 * c_tip_sh
                        ):
                            pt_cap = p_hit.copy()
                            prev_cap_x[k - 1] = float(pt_cap[0])
                            prev_cap_z = float(pt_cap[2])
                        else:
                            if float(p_hit[1]) >= y_sh_pt + 0.04 * dy_cap_exact and float(np.linalg.norm(p_hit - pt_init)) <= 1.35 * max(dy_cap_exact, ht_tip_max):
                                pt_cap = p_hit.copy()
                                pt_cap[1] = float(np.clip(pt_cap[1], y_sh_pt + 0.05 * dy_cap_exact, float(y_max_design)))
                            if pt_cap[0] <= prev_cap_x[k - 1] + 1e-6 * c_tip_sh:
                                pt_cap[0] = prev_cap_x[k - 1] + 1e-6 * c_tip_sh
                            prev_cap_x[k - 1] = float(pt_cap[0])
                            if pt_cap[2] > z_hi_lim:
                                pt_cap[2] = z_hi_lim if z_hi_lim >= z_lo_lim else float(pt_init[2])
                            elif pt_cap[2] < z_lo_lim:
                                pt_cap[2] = z_lo_lim if z_lo_lim <= z_hi_lim else float(pt_init[2])
                            prev_cap_z = float(pt_cap[2])
                    else:
                        if pt_cap[0] <= prev_cap_x[k - 1] + 1e-6 * c_tip_sh:
                            pt_cap[0] = prev_cap_x[k - 1] + 1e-6 * c_tip_sh
                        prev_cap_x[k - 1] = float(pt_cap[0])
                        z_hi_lim = prev_cap_z - 1e-6 * ht_tip
                        z_lo_lim = float(pl[2]) + 1e-6 * ht_tip
                        if pt_cap[2] > z_hi_lim:
                            pt_cap[2] = z_hi_lim if z_hi_lim >= z_lo_lim else float(pt_init[2])
                        elif pt_cap[2] < z_lo_lim:
                            pt_cap[2] = z_lo_lim if z_lo_lim <= z_hi_lim else float(pt_init[2])
                        prev_cap_z = float(pt_cap[2])
                else:
                    th = math.pi * k / cap_strips
                    st = 1.0 if (2 * k == cap_strips) else math.sin(th)
                    ct = 0.0 if (2 * k == cap_strips) else math.cos(th)
                    ry_tip = bulge * ht_tip
                    pt_cap = np.array([xm_tip, y_sh_pt + ry_tip * st, zm_tip + ht_tip * ct], dtype=np.float64)
                grid_t[i, k] = len(verts)
                verts.append(pt_cap)
        xh = np.asarray(verts, dtype=np.float64)
        xh[np.abs(xh[:, 1]) <= 1e-9 * max(y_max_design, 1.0), 1] = 0.0
        cap_f = []
        if cap_strips >= 2 and nc_tip >= 3 and (i_first > 1 or i_last < nc_tip - 1):
            m_s = cap_strips // 2
            # Left pinched LE region [0..i_first]
            if i_first == 1:
                for b in range(cap_strips):
                    cap_f.append([int(grid_t[1, b + 1]), int(grid_t[0, 0]), int(grid_t[1, b])])
            else:
                cap_f.append([int(tip_lo_chain[1]), int(tip_up_chain[0]), int(tip_up_chain[1])])
                for i in range(1, i_first - 1):
                    cap_f.extend(
                        triangulate(
                            xh,
                            np.array([tip_up_chain[i]], dtype=np.int64),
                            np.array([tip_up_chain[i + 1]], dtype=np.int64),
                            np.array([tip_lo_chain[i + 1]], dtype=np.int64),
                            np.array([tip_lo_chain[i]], dtype=np.int64),
                        ).tolist()
                    )
                u_prev = int(tip_up_chain[i_first - 1])
                l_prev = int(tip_lo_chain[i_first - 1])
                for b in range(m_s):
                    cap_f.append([int(grid_t[i_first, b + 1]), u_prev, int(grid_t[i_first, b])])
                cap_f.append([l_prev, u_prev, int(grid_t[i_first, m_s])])
                for b in range(m_s, cap_strips):
                    cap_f.append([int(grid_t[i_first, b + 1]), l_prev, int(grid_t[i_first, b])])
            # Thick interior region [i_first..i_last]
            if i_last > i_first:
                cap_f.extend(
                    triangulate(
                        xh,
                        grid_t[i_first:i_last, :-1].ravel(),
                        grid_t[i_first + 1 : i_last + 1, :-1].ravel(),
                        grid_t[i_first + 1 : i_last + 1, 1:].ravel(),
                        grid_t[i_first:i_last, 1:].ravel(),
                    ).tolist()
                )
            # Right pinched TE region [i_last..nc_tip]
            if i_last == nc_tip - 1:
                for b in range(cap_strips):
                    cap_f.append([int(grid_t[nc_tip - 1, b]), int(grid_t[nc_tip, 0]), int(grid_t[nc_tip - 1, b + 1])])
            else:
                u_next = int(tip_up_chain[i_last + 1])
                l_next = int(tip_lo_chain[i_last + 1])
                for b in range(m_s):
                    cap_f.append([int(grid_t[i_last, b]), u_next, int(grid_t[i_last, b + 1])])
                cap_f.append([u_next, l_next, int(grid_t[i_last, m_s])])
                for b in range(m_s, cap_strips):
                    cap_f.append([int(grid_t[i_last, b]), l_next, int(grid_t[i_last, b + 1])])
                for i in range(i_last + 1, nc_tip - 1):
                    cap_f.extend(
                        triangulate(
                            xh,
                            np.array([tip_up_chain[i]], dtype=np.int64),
                            np.array([tip_up_chain[i + 1]], dtype=np.int64),
                            np.array([tip_lo_chain[i + 1]], dtype=np.int64),
                            np.array([tip_lo_chain[i]], dtype=np.int64),
                        ).tolist()
                    )
                cap_f.append([int(tip_up_chain[nc_tip - 1]), int(tip_up_chain[nc_tip]), int(tip_lo_chain[nc_tip - 1])])
        else:
            for b in range(cap_strips):
                cap_f.append([int(grid_t[1, b + 1]), int(grid_t[0, 0]), int(grid_t[1, b])])
            if nc_tip > 2:
                cap_f.extend(
                    triangulate(
                        xh,
                        grid_t[1:-2, :-1].ravel(),
                        grid_t[2:-1, :-1].ravel(),
                        grid_t[2:-1, 1:].ravel(),
                        grid_t[1:-2, 1:].ravel(),
                    ).tolist()
                )
            for b in range(cap_strips):
                cap_f.append([int(grid_t[nc_tip - 1, b]), int(grid_t[nc_tip, 0]), int(grid_t[nc_tip - 1, b + 1])])
        faces_h_list.append(np.asarray(cap_f, dtype=np.int64))
        tip_closure_mode = "cfd_conformal_cap" if use_cfd_tip_cap else ("flat_exact_cap" if flat_cap else "bulged_cap")

    fh = np.vstack(faces_h_list)
    xh, fh = _compact_mesh(xh, fh)
    xh[np.abs(xh[:, 1]) <= 1e-9 * max(y_max_design, 1.0), 1] = 0.0
    if eff_half:
        half_stats = _check_manifold_stats(xh, fh, allow_y0_boundary=True, tol=1e-6 * max(y_max_design, 1.0))
        if not half_stats["watertight"]:
            raise ValueError(f"Invalid single-sheet half-wall: {half_stats}")
        if return_meta:
            return xh, fh, {
                "method": "gmsh5_unified_geom",
                "gmsh_version": gmsh.__version__,
                "half_model": True,
                "flat_coarsen_factor": float(eff_flat),
                "span_anisotropy_max": float(eff_aniso),
                "tip_refine_factor": float(eff_tip_ref),
                "y_collar_ratio": float(y_tip / max(y_max_design, 1e-12)),
                "y_tip_ratio": float(float(xh[:, 1].max()) / max(y_max_design, 1e-12)),
                "tip_closure_mode": tip_closure_mode,
                "n_le_stations": int(n_le_pts),
                "n_te_stations": int(n_te_pts),
                "le_rows_range": [int(k_le_rows.min()), int(k_le_rows.max())],
                "te_rows_range": [int(k_te_rows.min()), int(k_te_rows.max())],
                "n_kinks": int(len(kinks)),
                "face_component_id": np.zeros(len(fh), dtype=np.int64),
                "declared_te_polylines": None,
                "n_faces_half": int(len(fh)),
                "n_faces_full": int(2 * len(fh)),
                "half_stats": half_stats,
                "watertight": bool(half_stats["watertight"]),
            }
        return xh, fh
    xyz_full, faces_full = mirror_parts([(xh, fh)])
    xyz_full, faces_full = _compact_mesh(xyz_full, faces_full)
    if return_meta:
        return xyz_full, faces_full, {
            "method": "gmsh5_unified_geom",
            "gmsh_version": gmsh.__version__,
            "half_model": False,
            "flat_coarsen_factor": float(eff_flat),
            "span_anisotropy_max": float(eff_aniso),
            "tip_refine_factor": float(eff_tip_ref),
            "y_collar_ratio": float(y_tip / max(y_max_design, 1e-12)),
            "y_tip_ratio": float(float(xh[:, 1].max()) / max(y_max_design, 1e-12)),
            "tip_closure_mode": tip_closure_mode,
            "n_le_stations": int(n_le_pts),
            "n_te_stations": int(n_te_pts),
            "le_rows_range": [int(k_le_rows.min()), int(k_le_rows.max())],
            "te_rows_range": [int(k_te_rows.min()), int(k_te_rows.max())],
            "n_kinks": int(len(kinks)),
            "face_component_id": np.zeros(len(faces_full), dtype=np.int64),
            "declared_te_polylines": None,
            "n_faces_half": int(len(fh)),
            "n_faces_full": int(len(faces_full)),
        }
    return xyz_full, faces_full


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
            # Valence pouch guard: <= 2 on y=0 boundary edge (len(shared)==1), <= 3 on interior edge (len(shared)==2)
            min_val_guard = len(shared) + 1
            if any(sum(1 for fi in v2f[w] if alive[fi]) <= min_val_guard for w in common):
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

    # Pass 1: link-safe diagonal flips + longest-edge conformal splits on obtuse slivers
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

    out_f = np.asarray([t for fi, t in enumerate(tris) if alive[fi]], dtype=np.int64)
    out_x = np.asarray(pts, dtype=np.float64)
    xh2, fh2 = _compact_mesh(out_x, out_f)
    out_comp2: np.ndarray | None = None
    if comp_list is not None:
        comp_mid = np.asarray([comp_list[fi] for fi, _ in enumerate(tris) if alive[fi]], dtype=np.int64)
        xh2, fh2, out_comp2 = _collapse_half_slivers_safe(
            xh2, fh2, h_min_collapse=h_min_collapse * 1.4, y0_tol=y0_tol, h_base=h_base,
            ar_trigger=ar_thresh, max_passes=3, comp_ids=comp_mid,
        )
    else:
        # Re-collapse tiny edges created by obtuse longest-edge splits under valence-3 guard
        xh2, fh2 = _collapse_half_slivers_safe(
            xh2, fh2, h_min_collapse=h_min_collapse * 1.4, y0_tol=y0_tol, h_base=h_base, ar_trigger=ar_thresh, max_passes=3
        )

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
            n_xi = 45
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


def _is_single_horizontal_lifting_body(geom: Geometry3D) -> bool:
    """Pure-geometry check: True iff ``geom`` is a single horizontal lifting sheet (zero tags)."""
    pts, _ = exposed_skin(geom)
    return _horizontal_extent(pts)


def _horizontal_extent(pts):
    ptp = np.ptp(pts, axis=0)
    dx, dy, dz = float(ptp[0]), float(ptp[1]), float(ptp[2])
    y_max = float(pts[:, 1].max())
    if dx <= 1e-8 or y_max <= 0.05 * dx:
        return False
    if dz > 0.45 * max(dx, y_max):
        return False
    # TriSurface3D: verify thin horizontal profile along y=0 and across span (reject fuselage+fin / winglets)
    y0m = np.abs(pts[:, 1]) <= 0.015 * max(y_max, 1e-6)
    if np.any(y0m):
        dz_root = float(np.ptp(pts[y0m, 2]))
        dx_root = max(float(np.ptp(pts[y0m, 0])), 1e-6)
        if dz_root > 0.42 * dx_root:
            return False
    z_mids = []
    for frac_y in np.linspace(0.02, 0.94, 16):
        yq = float(frac_y) * y_max
        band = np.abs(pts[:, 1] - yq) <= max(0.035 * y_max, 1e-4)
        if int(np.sum(band)) < 4:
            continue
        dx_s = max(float(np.ptp(pts[band, 0])), 1e-6)
        dz_s = float(np.ptp(pts[band, 2]))
        if dz_s > 0.45 * dx_s:
            return False
        z_mids.append(0.5 * (float(pts[band, 2].min()) + float(pts[band, 2].max())))
    if len(z_mids) >= 2 and (max(z_mids) - min(z_mids)) > 0.42 * max(y_max, 1e-6):
        return False
    return True


def _extract_single_sheet_from_trisurface(
    surf: TriSurface3D,
    min_half_thickness_ratio: float,
    sharp_tip_min_chord_ratio: float,
):
    """Extract ``(y_probe, x_le, x_te, eval_zu_zl_xy, tip_tris, y_max, auto_trim)`` from a ``TriSurface3D``."""
    pts_arr = surf.points
    f_arr = surf.faces
    tris = pts_arr[f_arr]
    y_max_raw = float(pts_arr[:, 1].max())
    p_tris = tris[tris.mean(axis=1)[:, 1] >= -0.02 * max(y_max_raw, 1.0)]
    ty0_a = p_tris[:, :, 1].min(axis=1)
    ty1_a = p_tris[:, :, 1].max(axis=1)

    _validate_sheet_sections(p_tris, ty0_a, ty1_a, y_max_raw)

    def _planform_at(yj: float) -> tuple[float, float]:
        sub = p_tris[(ty0_a <= yj + 1e-5) & (ty1_a >= yj - 1e-5)]
        if len(sub) == 0:
            sub = p_tris[np.abs(0.5 * (ty0_a + ty1_a) - yj) <= max(0.012 * y_max_raw, 1e-4)]
        xs = []
        for e0, e1 in ((0, 1), (1, 2), (2, 0)):
            y0, y1 = sub[:, e0, 1], sub[:, e1, 1]
            ce = ((y0 <= yj) & (y1 >= yj)) | ((y1 <= yj) & (y0 >= yj))
            if np.any(ce):
                dy = y1[ce] - y0[ce]
                safe_dy = np.where(np.abs(dy) > 1e-12, dy, 1.0)
                t = np.clip(np.where(np.abs(dy) > 1e-12, (yj - y0[ce]) / safe_dy, 0.5), 0.0, 1.0)
                xs.append(sub[ce, e0, 0] + t * (sub[ce, e1, 0] - sub[ce, e0, 0]))
        xa = np.concatenate(xs) if xs else sub[:, :, 0].ravel()
        return float(xa.min()), float(xa.max())

    cross = np.cross(p_tris[:, 1] - p_tris[:, 0], p_tris[:, 2] - p_tris[:, 0])
    p_nrm = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-30)
    up_tris = p_tris[p_nrm[:, 2] > 0.05]
    lo_tris = p_tris[p_nrm[:, 2] < -0.05]

    def _slice_tris_at_y(src_tris: np.ndarray, sy0: np.ndarray, sy1: np.ndarray, yj: float, band_y: float) -> tuple[float, float, float, float]:
        sub_s = src_tris[(sy0 <= yj + 1e-5) & (sy1 >= yj - 1e-5)]
        if len(sub_s) == 0:
            sub_s = src_tris[np.abs(0.5 * (sy0 + sy1) - yj) <= band_y]
        xs_s = []
        zs_s = []
        for e0, e1 in ((0, 1), (1, 2), (2, 0)):
            y0_s, y1_s = sub_s[:, e0, 1], sub_s[:, e1, 1]
            ce = ((y0_s <= yj) & (y1_s >= yj)) | ((y1_s <= yj) & (y0_s >= yj))
            if np.any(ce):
                dy_s = y1_s[ce] - y0_s[ce]
                sd = np.where(np.abs(dy_s) > 1e-12, dy_s, 1.0)
                tt = np.clip(np.where(np.abs(dy_s) > 1e-12, (yj - y0_s[ce]) / sd, 0.5), 0.0, 1.0)
                xs_s.append(sub_s[ce, e0, 0] + tt * (sub_s[ce, e1, 0] - sub_s[ce, e0, 0]))
                zs_s.append(sub_s[ce, e0, 2] + tt * (sub_s[ce, e1, 2] - sub_s[ce, e0, 2]))
        xa_s = np.concatenate(xs_s) if xs_s else sub_s[:, :, 0].ravel()
        za_s = np.concatenate(zs_s) if zs_s else sub_s[:, :, 2].ravel()
        return float(xa_s.min()), float(xa_s.max()), float(za_s.min()), float(za_s.max())

    # Estimate clean near-tip planform, sweep, and half-thickness strictly inboard of any revolved CFD cap.
    band_ref = max(0.012 * y_max_raw, 1e-4)
    y_ref_in = 0.88 * y_max_raw
    y_ref_out = 0.96 * y_max_raw
    xle_in, xte_in, _, _ = _slice_tris_at_y(p_tris, ty0_a, ty1_a, y_ref_in, band_ref)
    xle_out, xte_out, zmin_out, zmax_out = _slice_tris_at_y(p_tris, ty0_a, ty1_a, y_ref_out, band_ref)
    dy_ref = max(y_ref_out - y_ref_in, 1e-9)
    dx_le_dy = (xle_out - xle_in) / dy_ref
    dx_te_dy = (xte_out - xte_in) / dy_ref
    ht_ref = max(0.5 * (zmax_out - zmin_out), 1e-6)
    y_cap_search_min = y_max_raw - min(max(1.75 * ht_ref, 0.012 * y_max_raw), 0.045 * y_max_raw)

    tri_ctrs = p_tris.mean(axis=1)
    yc_a = tri_ctrs[:, 1]
    x_le_est = xle_out + dx_le_dy * (yc_a - y_ref_out)
    x_te_est = xte_out + dx_te_dy * (yc_a - y_ref_out)
    xi_c = (tri_ctrs[:, 0] - x_le_est) / np.maximum(x_te_est - x_le_est, 1e-6)
    mid_cap_mask = (
        (ty0_a >= y_cap_search_min)
        & (xi_c >= 0.18)
        & (xi_c <= 0.82)
        & (p_nrm[:, 1] > 0.65)
        & ((p_nrm[:, 1] < 0.992) | ((ty1_a - ty0_a) > 1e-4 * max(y_max_raw, 1.0)))
        & (np.abs(p_nrm[:, 2]) < 0.85)
    )

    y_max_target_override = y_max_raw
    tip_tris_cfd = None
    auto_trim_flag = True
    if int(mid_cap_mask.sum()) >= 4:
        # Step inward from the steep cap core (n_y > 0.65) to include the first rounded cap ring (n_y > skin + 0.12).
        in_mid_body = (ty1_a < y_cap_search_min) & (xi_c >= 0.18) & (xi_c <= 0.82)
        skin_ny_med = float(np.median(np.abs(p_nrm[in_mid_body, 1]))) if np.any(in_mid_body) else 0.0
        y_cap_core = float(np.percentile(p_tris[mid_cap_mask, :, 1].min(axis=1), 10))
        cap_ring_mask = (
            (ty0_a >= y_cap_search_min)
            & (ty0_a <= y_cap_core + 1e-5 * max(y_max_raw, 1.0))
            & (xi_c >= 0.18)
            & (xi_c <= 0.82)
            & (p_nrm[:, 1] > max(0.18, skin_ny_med + 0.12))
            & (np.abs(p_nrm[:, 2]) < 0.985)
        )
        y_sh_raw = float(np.percentile(p_tris[cap_ring_mask, :, 1].min(axis=1), 5)) if int(cap_ring_mask.sum()) >= 4 else y_cap_core
        y_sh_cfd = float(np.clip(y_sh_raw, y_cap_search_min, y_max_raw - 1e-5 * max(y_max_raw, 1.0)))
        cap_all_mask = ty0_a >= y_sh_cfd - 1e-6 * max(y_max_raw, 1.0)
        skin_tris = p_tris[~cap_all_mask]
        if len(skin_tris) >= 16:
            sy0 = skin_tris[:, :, 1].min(axis=1)
            sy1 = skin_tris[:, :, 1].max(axis=1)
            y_eps_sh = 1e-6 * max(y_max_raw, 1.0)
            y_probe_raw = np.linspace(0.0, y_sh_cfd, 221)
            pf_raw = np.asarray(
                [
                    _slice_tris_at_y(skin_tris, sy0, sy1, min(float(yv), y_sh_cfd - y_eps_sh), band_ref)[:2]
                    for yv in y_probe_raw
                ],
                dtype=np.float64,
            )
            # Clean tiny rounded nose/tail corner chamfering inside the last 0.35 * cap depth
            dy_cap_est = max(y_max_raw - y_sh_cfd, 0.0)
            y_trend_lo = 0.88 * y_sh_cfd
            y_trend_hi = min(0.96 * y_sh_cfd, y_sh_cfd - 0.5 * dy_cap_est)
            m_tr = (y_probe_raw >= y_trend_lo) & (y_probe_raw <= y_trend_hi)
            m_collar = y_probe_raw >= (y_sh_cfd - 0.35 * dy_cap_est)
            if int(m_tr.sum()) >= 4 and int(m_collar.sum()) >= 2:
                for col_i in (0, 1):
                    p_lin = np.polyfit(y_probe_raw[m_tr], pf_raw[m_tr, col_i], 1)
                    sl_ref = max(abs(float(p_lin[0])), 0.15)
                    sl_col = np.abs(np.diff(pf_raw[m_collar, col_i]) / np.maximum(np.diff(y_probe_raw[m_collar]), 1e-12))
                    if len(sl_col) > 0 and float(np.max(sl_col)) > 2.2 * sl_ref:
                        pf_raw[m_collar, col_i] = np.polyval(p_lin, y_probe_raw[m_collar])
            tip_tris_cfd = p_tris[cap_all_mask]
            auto_trim_flag = False
        else:
            y_probe_raw = np.linspace(0.0, y_max_raw, 221)
            pf_raw = np.asarray(
                [_planform_at(float(yv) if idx_yp < len(y_probe_raw) - 1 else (y_max_raw - 1e-6 * max(y_max_raw, 1.0))) for idx_yp, yv in enumerate(y_probe_raw)],
                dtype=np.float64,
            )
    else:
        y_probe_raw = np.linspace(0.0, y_max_raw, 221)
        pf_list = []
        for idx_yp, yv in enumerate(y_probe_raw):
            yq_use = float(yv)
            if idx_yp == len(y_probe_raw) - 1:
                yq_chk = y_max_raw - 1e-6 * max(y_max_raw, 1.0)
                if np.any((ty0_a <= yq_chk + 1e-5) & (ty1_a >= yq_chk - 1e-5)):
                    yq_use = yq_chk
            pf_list.append(_planform_at(yq_use))
        pf_raw = np.asarray(pf_list, dtype=np.float64)

    c_root_raw = max(float(pf_raw[0, 1] - pf_raw[0, 0]), 1e-4)
    eval_zu_zl = _make_fast_xy_skin_evaluator(up_tris, lo_tris, c_root_raw, min_half_thickness_ratio)
    return y_probe_raw, pf_raw[:, 0], pf_raw[:, 1], eval_zu_zl, tip_tris_cfd, y_max_target_override, auto_trim_flag


def _occ_exterior(lofted_bodies: tuple[LoftedSolid3D, ...]):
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
                    return occ.addWire([occ.addBSpline(pu), occ.addBSpline(pl)])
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
        h = scale_m / 55.
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 20)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h * .36)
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


class _NotSingleSheet(ValueError):
    """Geometry requires a general 3-D surface, not a height envelope."""


def _validate_sheet_sections(tris, lo, hi, span):
    """Reject empty spans, chordwise gaps and multiple stacked skins before envelope fitting."""
    eps = 1e-7 * max(span, np.ptp(tris[:, :, 0]))
    if lo.min() > eps:
        raise _NotSingleSheet("Sheet does not reach the symmetry plane")
    # Sample inside the intervals, never along span-station edges.
    for y in span * (np.arange(128) + .5) / 128:
        t = tris[(lo <= y) & (hi > y)]
        if not len(t):
            raise _NotSingleSheet("Empty cross section in triangulated sheet")
        a, b = t, np.roll(t, 1, axis=1)
        cut = (a[:, :, 1] <= y) != (b[:, :, 1] <= y)
        p, q = a[cut], b[cut]
        x = (p[:, 0] + (y-p[:, 1]) * (q[:, 0]-p[:, 0]) / (q[:, 1]-p[:, 1])).reshape(-1, 2)
        left, right = np.sort(x, axis=1).T
        left, right = np.sort(left), np.sort(right)
        if np.any(left[1:] > right[:-1] + eps):
            raise _NotSingleSheet("Disjoint chord intervals in triangulated sheet")
        # A tessellated blunt edge may double back by a few microns per metre.
        # Do not extend this allowance to interior folds or empty intervals.
        chord = right[-1] - left[0]
        edge = (left[2:] > right[-1] - 2e-4*chord) | (right[:-2] < left[0] + 2e-4*chord)
        if np.any(right[:-2] - left[2:] > np.where(edge, max(eps, 1e-4*chord), eps)):
            raise _NotSingleSheet("Overlapping skins in triangulated sheet")


def exposed_skin(geometry: Geometry3D) -> tuple[np.ndarray, np.ndarray]:
    """Convert input formats to exterior triangles, independent of panel settings."""
    from .loft_mesh import ring_mesh
    from .skin_mesh import positive_skin

    if not isinstance(geometry, Geometry3D):
        raise TypeError(f"Expected Geometry3D, got {type(geometry).__name__}")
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
                dy_target = max(y_span / 32.0, 1e-30)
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
            x, f = _occ_exterior(tuple(solids))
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
    return_meta=False,
):
    """Only the exposed wall and explicit resolution controls enter mesh decisions."""
    from .half_surface_mesh import _orient_open_half_wall
    from .neural.rans_config import load_rans_mesh_smoothing_config
    from .skin_mesh import _measures, canonical_skin, estimate_convergence_face_budget, remesh_skin, topology

    cfg = load_rans_mesh_smoothing_config().surface_meshing
    half = cfg.half_model if half_model is None else bool(half_model)
    if not np.isfinite(mesh_scale) or mesh_scale <= 0:
        raise ValueError("mesh_scale must be positive")

    # Normalize to canonical bounding-box extent 1.6 so PyMeshLab planarweight,
    # curvature integrals, and local thickness tolerances are strictly invariant to physical scale.
    c_scale = 1.6
    x_raw = np.asarray(x, dtype=np.float64)
    scale_L = max(float(np.ptp(x_raw, axis=0).max()), 1e-12)
    x_u = np.round(x_raw * (c_scale / scale_L), decimals=11)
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

    sheet = None
    mht = float(cfg.min_half_thickness_ratio if min_half_thickness_ratio is None else min_half_thickness_ratio)
    if signature == (1, 1, 1) and _horizontal_extent(x_u):
        wall = TriSurface3D(x_u, f)
        try:
            sheet = _extract_single_sheet_from_trisurface(wall, mht, cfg.sharp_tip_min_chord_ratio)
        except _NotSingleSheet:
            # A connected aircraft with overlapping or separated chords is
            # a valid 3-D skin. Never fill the gap with a wing envelope.
            pass

    conv_c = 1.0
    if target_faces is None:
        eff_turn = float(cfg.curvature_turn_deg if curvature_turn_deg is None else curvature_turn_deg)
        _, conv_c = estimate_convergence_face_budget(
            x_u,
            f,
            base_target=int(cfg.base_target_faces),
            curvature_turn_deg=eff_turn,
            span_anisotropy_max=float(cfg.span_anisotropy_max),
        )
        if sheet is not None:
            sheet_c = 1.0 if conv_c <= 1.06 else min(float(conv_c), 1.22)
            goal = int(round((float(cfg.base_target_faces) * sheet_c) / max(mesh_scale ** 2, .09)))
        else:
            goal = int(round((1100.0 * float(conv_c)) / max(mesh_scale ** 2, .09)))
    else:
        goal = int(target_faces) // (1 if half else 2)
    if goal < 4:
        raise ValueError("Invalid half-model panel budget")

    if sheet is not None:
        y, le, te, eval_z, tip, span, trim = sheet
        res = build_planform_collar_gmsh5_mesh(
            y, le, te, eval_z, target_faces=goal if half else 2 * goal, half_model=half,
            min_half_thickness_ratio=mht, flat_coarsen_factor=flat_coarsen_factor,
            curvature_turn_deg=curvature_turn_deg, cap_bulge=0.0, auto_trim_tip=trim,
            exact_envelope=True, tip_surface_tris=tip, y_max_target=span, return_meta=return_meta)
        if return_meta:
            p, g, meta = res
        else:
            p, g = res
            meta = None
    else:
        p, g, meta = remesh_skin(
            x_u, f, goal, signature, base_target=cfg.base_target_faces,
            turn_deg=float(cfg.curvature_turn_deg if curvature_turn_deg is None else curvature_turn_deg),
            flat_coarsen_factor=flat_coarsen_factor,
        )
        if not half:  # explicit legacy full-model comparison only
            p, g = mirror_parts([(p, g)])
            meta.update(half_model=False, face_component_id=np.tile(meta["face_component_id"], 2),
                        full_stats=_check_manifold_stats(p, g))

    inv_scale = scale_L / c_scale
    p = np.asarray(p, dtype=np.float64) * inv_scale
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
