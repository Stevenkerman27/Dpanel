"""Crease- and wake-cut-decoupled Zienkiewicz-Zhu (L2) nodal velocity recovery.

Eliminates the P1 -> P0 unstructured triangle differentiation checkerboard on
thin opposing walls (pylons, nacelle lips, fairings) while strictly preserving
sharp LE/TE/junction creases and wake potential-jump cuts. Pure linear PyTorch
ops keep forward solves, outlets, and implicit adjoint VJPs exactly consistent.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch

_FAN_CACHE: dict[tuple, tuple[np.ndarray, int]] = {}
_MAX_FAN_CACHE = 32


def build_smooth_velocity_fans(
    xyz_ref: np.ndarray,
    faces: np.ndarray,
    dofs: np.ndarray,
    *,
    crease_deg: float = 45.0,
) -> tuple[np.ndarray, int]:
    """Build smooth corner-fan IDs decoupled across sharp creases and split potential DOFs."""
    x = np.asarray(xyz_ref, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    d = np.asarray(dofs, dtype=np.int64)
    n_f = len(f)
    if n_f == 0:
        return np.empty((0, 3), dtype=np.int64), 0

    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(f).tobytes())
    h.update(np.ascontiguousarray(d).tobytes())
    h.update(np.ascontiguousarray(np.round(x, 8)).tobytes())
    key = (n_f, float(crease_deg), h.digest())
    cached = _FAN_CACHE.get(key)
    if cached is not None:
        return cached

    tri = x[f]
    av = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    a2 = np.linalg.norm(av, axis=1)
    nrm = av / np.maximum(a2[:, None], 1e-30)
    cos_th = math.cos(math.radians(float(crease_deg)))

    # Map canonical undirected edge -> list of (face, (u_geo, u_dof, u_slot), (v_geo, v_dof, v_slot)).
    edge_map: dict[tuple[int, int], list[tuple[int, int, int, int, int, int, int]]] = defaultdict(list)
    for fi in range(n_f):
        f0, f1, f2 = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
        d0, d1, d2 = int(d[fi, 0]), int(d[fi, 1]), int(d[fi, 2])
        for (gu, du, su), (gv, dv, sv) in (
            ((f0, d0, 0), (f1, d1, 1)),
            ((f1, d1, 1), (f2, d2, 2)),
            ((f2, d2, 2), (f0, d0, 0)),
        ):
            ek = (gu, gv) if gu < gv else (gv, gu)
            edge_map[ek].append((fi, gu, du, su, gv, dv, sv))

    rows: list[int] = []
    cols: list[int] = []
    for entries in edge_map.values():
        if len(entries) != 2:
            continue
        fa, gau, dau, sau, gav, dav, sav = entries[0]
        fb, gbu, dbu, sbu, gbv, dbv, sbv = entries[1]
        if float(nrm[fa, 0] * nrm[fb, 0] + nrm[fa, 1] * nrm[fb, 1] + nrm[fa, 2] * nrm[fb, 2]) <= cos_th:
            continue
        # Match shared geometric vertices ONLY if they share the exact same potential DOF
        # (never average across a wake / contact potential-jump cut!).
        if gau == gbu and dau == dbu:
            ca, cb = 3 * fa + sau, 3 * fb + sbu
            rows.extend((ca, cb))
            cols.extend((cb, ca))
        elif gau == gbv and dau == dbv:
            ca, cb = 3 * fa + sau, 3 * fb + sbv
            rows.extend((ca, cb))
            cols.extend((cb, ca))
        if gav == gbu and dav == dbu:
            ca, cb = 3 * fa + sav, 3 * fb + sbu
            rows.extend((ca, cb))
            cols.extend((cb, ca))
        elif gav == gbv and dav == dbv:
            ca, cb = 3 * fa + sav, 3 * fb + sbv
            rows.extend((ca, cb))
            cols.extend((cb, ca))

    n_corners = 3 * n_f
    if rows:
        data = np.ones(len(rows), dtype=np.int8)
        graph = coo_matrix((data, (rows, cols)), shape=(n_corners, n_corners)).tocsr()
        n_fans, fan_id = connected_components(graph, directed=False)
        fan_corners = fan_id.reshape(n_f, 3).astype(np.int64)
        n_fans_i = int(n_fans)
    else:
        fan_corners = np.arange(n_corners, dtype=np.int64).reshape(n_f, 3)
        n_fans_i = n_corners

    result = (fan_corners, n_fans_i)
    if len(_FAN_CACHE) >= _MAX_FAN_CACHE:
        _FAN_CACHE.pop(next(iter(_FAN_CACHE)))
    _FAN_CACHE[key] = result
    return result


def get_mesh_velocity_fans(mesh, *, crease_deg: float = 45.0) -> tuple[np.ndarray, int]:
    """Return cached (fan_corners [F, 3], n_fans) on the full reference mesh."""
    cached = getattr(mesh, "_vel_recovery_fans", None)
    if cached is not None and cached[0] == crease_deg and len(cached[1]) == len(mesh.faces):
        return cached[1], cached[2]
    fc, nf = build_smooth_velocity_fans(mesh.xyz, mesh.faces, mesh.dof_face, crease_deg=crease_deg)
    try:
        object.__setattr__(mesh, "_vel_recovery_fans", (crease_deg, fc, nf))
    except Exception:
        pass
    return fc, nf


def _parallel_transport_torch(v: torch.Tensor, n_from: torch.Tensor, n_to: torch.Tensor) -> torch.Tensor:
    """Minimal-angle Riemannian parallel transport of a tangent vector from n_from to n_to."""
    c = (n_from * n_to).sum(dim=-1, keepdim=True)
    v_dot_to = (v * n_to).sum(dim=-1, keepdim=True)
    return v - (v_dot_to / (1.0 + c).clamp_min(1e-6)) * (n_from + n_to)


def recover_smooth_face_velocity_torch(
    v_mu_raw: torch.Tensor,
    areas: torch.Tensor,
    normals: torch.Tensor,
    fan_corners: torch.Tensor,
    n_fans: int,
) -> torch.Tensor:
    """Differentiable Riemannian parallel-transport ZZ nodal velocity recovery."""
    if v_mu_raw.shape[0] == 0:
        return v_mu_raw
    an = areas[:, None] * normals
    fn_raw = v_mu_raw.new_zeros((n_fans, 3))
    for k in range(3):
        fn_raw = fn_raw.index_add(0, fan_corners[:, k], an)
    fan_normals = fn_raw / torch.linalg.vector_norm(fn_raw, dim=-1, keepdim=True).clamp_min(1e-30)

    num = v_mu_raw.new_zeros((n_fans, 3))
    den = areas.new_zeros((n_fans,))
    for k in range(3):
        idx = fan_corners[:, k]
        v_tr = _parallel_transport_torch(v_mu_raw, normals, fan_normals[idx])
        num = num.index_add(0, idx, areas[:, None] * v_tr)
        den = den.index_add(0, idx, areas)
    v_fan = num / den.clamp_min(1e-30)[:, None]
    v_avg = (
        _parallel_transport_torch(v_fan[fan_corners[:, 0]], fan_normals[fan_corners[:, 0]], normals)
        + _parallel_transport_torch(v_fan[fan_corners[:, 1]], fan_normals[fan_corners[:, 1]], normals)
        + _parallel_transport_torch(v_fan[fan_corners[:, 2]], fan_normals[fan_corners[:, 2]], normals)
    ) * (1.0 / 3.0)
    return v_avg - (v_avg * normals).sum(dim=-1, keepdim=True) * normals


def recover_smooth_half_velocity_torch(
    v_mu_half: torch.Tensor,
    areas_half: torch.Tensor,
    normals_half: torch.Tensor,
    fan_corners_full: torch.Tensor,
    n_fans: int,
) -> torch.Tensor:
    """Bit-for-bit symmetric half-model ZZ recovery using the full mirrored fan table."""
    f_cnt = int(v_mu_half.shape[0])
    if int(fan_corners_full.shape[0]) == f_cnt:
        return recover_smooth_face_velocity_torch(v_mu_half, areas_half, normals_half, fan_corners_full, n_fans)
    mir = v_mu_half.new_tensor([1.0, -1.0, 1.0])
    v_full = torch.cat((v_mu_half, v_mu_half * mir), dim=0)
    a_full = torch.cat((areas_half, areas_half), dim=0)
    n_full = torch.cat((normals_half, normals_half * mir), dim=0)
    return recover_smooth_face_velocity_torch(v_full, a_full, n_full, fan_corners_full, n_fans)[:f_cnt]


def _parallel_transport_np(v: np.ndarray, n_from: np.ndarray, n_to: np.ndarray) -> np.ndarray:
    c = np.sum(n_from * n_to, axis=-1, keepdims=True)
    v_dot_to = np.sum(v * n_to, axis=-1, keepdims=True)
    return v - (v_dot_to / np.maximum(1.0 + c, 1e-6)) * (n_from + n_to)


def recover_smooth_face_velocity_np(
    v_mu_raw: np.ndarray,
    areas: np.ndarray,
    normals: np.ndarray,
    fan_corners: np.ndarray,
    n_fans: int,
) -> np.ndarray:
    """NumPy equivalent of ``recover_smooth_face_velocity_torch`` (used by alpha_sensitivity_multi)."""
    v = np.asarray(v_mu_raw, dtype=np.float64)
    a = np.asarray(areas, dtype=np.float64)
    n = np.asarray(normals, dtype=np.float64)
    if len(v) == 0:
        return v
    an = a[:, None] * n
    fn_raw = np.zeros((n_fans, 3), dtype=np.float64)
    for k in range(3):
        np.add.at(fn_raw, fan_corners[:, k], an)
    fan_normals = fn_raw / np.maximum(np.linalg.norm(fn_raw, axis=1, keepdims=True), 1e-30)

    num = np.zeros((n_fans, 3), dtype=np.float64)
    den = np.zeros(n_fans, dtype=np.float64)
    for k in range(3):
        idx = fan_corners[:, k]
        v_tr = _parallel_transport_np(v, n, fan_normals[idx])
        np.add.at(num, idx, a[:, None] * v_tr)
        np.add.at(den, idx, a)
    v_fan = num / np.maximum(den[:, None], 1e-30)
    v_avg = (
        _parallel_transport_np(v_fan[fan_corners[:, 0]], fan_normals[fan_corners[:, 0]], n)
        + _parallel_transport_np(v_fan[fan_corners[:, 1]], fan_normals[fan_corners[:, 1]], n)
        + _parallel_transport_np(v_fan[fan_corners[:, 2]], fan_normals[fan_corners[:, 2]], n)
    ) * (1.0 / 3.0)
    return v_avg - np.sum(v_avg * n, axis=1, keepdims=True) * n
