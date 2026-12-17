"""Exact logarithmic energy integral for a piecewise-linear full-span Gamma.

Research-only *ideal semi-infinite flat wake* diagnostic. No production
pressure, finite-wake force, geometry, Kutta equation or solver is changed.

For Gamma(a)=Gamma(b)=0, with constant piecewise slopes m_i:
    w(y) = -(1/(4 pi)) PV int Gamma'(s)/(y-s) ds
    Di = -rho int Gamma(y) w(y) dy
       = -rho/(4 pi) sum_ij m_i*m_j*J_ij
where J_ij = int_[ai,bi] int_[aj,bj] log|y-s| ds dy.
An exact primitive of log|t| is F(t)=t²*(log|t|/2-3/4), F(0)=0, giving
    J_ij = F(bi-aj) - F(ai-aj) - F(bi-bj) + F(ai-bj).

This removes the *midpoint-on-stations* quadrature bias from the existing
ideal Trefftz research estimator. It does not fix the physical model gap to
VSPAERO, nor claim actual near-field drag accuracy.
"""
from __future__ import annotations

import numpy as np


def _log_second_primitive(value):
    x = np.asarray(value, dtype=np.float64)
    result = np.zeros_like(x)
    nz = x != 0
    result[nz] = x[nz] ** 2 * (0.5 * np.log(np.abs(x[nz])) - 0.75)
    return result


def exact_trefftz_piecewise_linear(stations, gamma, *, U, density,
                                   reference_area, max_segments=512,
                                   chunk=64):
    """Return analytic ideal-wake CDi and KJ CL from a *full-span* Gamma(y).

    Assumes increasing physical y, finite piecewise-linear circulation and
    prescribed zero tip circulation at both ends. The passed stations must
    include both negative and positive half-spans for a symmetric aircraft;
    this function does NOT silently mirror half-span data. Computational
    complexity O(N²) and temporary memory O(chunk*N).
    """
    y, g = np.asarray(stations, dtype=np.float64), np.asarray(gamma, dtype=np.float64)
    refs = np.asarray([U, density, reference_area], dtype=np.float64)
    if (y.ndim != 1 or len(y) < 3 or g.shape != y.shape
            or not np.isfinite(y).all() or not np.isfinite(g).all()
            or not np.isfinite(refs).all() or np.any(refs <= 0)
            or np.any(np.diff(y) <= 0)
            or isinstance(max_segments, bool) or not isinstance(max_segments, int)
            or max_segments < 2 or len(y) - 1 > max_segments
            or isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1):
        raise ValueError("Invalid increasing full-span Gamma, positive references, or budget")
    scale = max(1., float(np.abs(g).max()))
    if max(abs(g[0]), abs(g[-1])) > 1e-12 * scale:
        raise ValueError("Gamma must vanish at both physical tips")

    a, b = y[:-1], y[1:]
    slopes = np.diff(g) / (b - a)
    energy = 0.
    for start in range(0, len(a), chunk):
        stop = min(start + chunk, len(a))
        ai, bi = a[start:stop, None], b[start:stop, None]
        aj, bj = a[None, :], b[None, :]
        kernel = (_log_second_primitive(bi - aj)
                  - _log_second_primitive(ai - aj)
                  - _log_second_primitive(bi - bj)
                  + _log_second_primitive(ai - bj))
        energy += float(np.sum(slopes[start:stop, None] * kernel * slopes[None, :]))

    force = -density * energy / (4 * np.pi)
    qS = 0.5 * density * U ** 2 * reference_area
    if force < -1e-10 * max(1., abs(energy) * density):
        raise ValueError("Negative energy from a zero-tip Gamma: check integration")
    circulation_integral = float(np.sum((g[:-1] + g[1:]) * np.diff(y) / 2))
    cl = density * U * circulation_integral / qS
    return dict(CDi_ideal=float(force / qS), CL_circulation=float(cl),
                induced_drag_N=float(force),
                circulation_lift_N=float(density * U * circulation_integral),
                station_count=int(len(y)),
                span=float(y[-1] - y[0]),
                method="analytic_logarithmic_energy_full_span_P1_gamma")


def _log_first_primitive_2d(t, d):
    """Exact antiderivative int 0.5*log(t^2 + d^2) dt = 0.5*t*log(t^2+d^2) - t + d*atan2(t, d)."""
    r2 = t * t + d * d
    out = np.zeros_like(r2, dtype=np.float64)
    nz = r2 > 0.0
    out[nz] = 0.5 * t[nz] * np.log(r2[nz]) - t[nz]
    pos_d = d > 0.0
    out[pos_d] += d[pos_d] * np.arctan2(t[pos_d], d[pos_d])
    return out


def _log_second_primitive_2d(t, h):
    """Exact second antiderivative of 0.5*log(t^2 + h^2) for parallel segments."""
    r2 = t * t + h * h
    out = np.zeros_like(r2, dtype=np.float64)
    nz = r2 > 0.0
    out[nz] = 0.25 * (t[nz] ** 2 - h[nz] ** 2) * np.log(r2[nz]) - 0.75 * t[nz] ** 2
    pos_h = h > 0.0
    out[pos_h] += h[pos_h] * t[pos_h] * np.arctan2(t[pos_h], h[pos_h])
    return out


def extract_group_trefftz_cut(group, gamma_values):
    """Extract oriented 2D Trefftz-plane (y, z) trailing-vorticity segments for one LiftingGroup.

    Each segment carries endpoint coordinates ``p0``, ``p1`` in the ``(y, z)`` plane
    and circulation jump ``dgamma = Gamma(p1) - Gamma(p0)`` oriented so that
    ``cross(e_x, x_p1 - x_p0) . wake_normal > 0`` (consistent sign of trailing
    streamwise vorticity across all wings, including non-planar and bridged sheets).
    Returns ``None`` if no valid outlet segments exist.
    """
    from .wake_far_field import outlet

    xyz = np.asarray(group.wake_xyz, dtype=np.float64)
    faces = np.asarray(group.wake_faces, dtype=int)
    gamma_hat = np.asarray(group.gamma_hat, dtype=np.float64)
    g_vec = np.asarray(gamma_values, dtype=np.float64).reshape(-1)
    if not len(faces) or not len(xyz) or gamma_hat.shape[1] != len(g_vec):
        return None
    edges, _ = outlet(group)
    if not len(edges):
        return None
    tri = xyz[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    edge_to_f = {}
    for fi, (v0, v1, v2) in enumerate(faces):
        for u, v in ((int(v0), int(v1)), (int(v1), int(v2)), (int(v2), int(v0))):
            edge_to_f[(u, v)] = fi
    g_nodes = gamma_hat @ g_vec
    p0_list, p1_list, dg_list = [], [], []
    ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    for raw_a, raw_b in edges:
        a, b = int(raw_a), int(raw_b)
        fi = edge_to_f.get((a, b))
        if fi is None:
            fi = edge_to_f.get((b, a))
        if fi is not None:
            p_ab = xyz[b] - xyz[a]
            if float(np.dot(np.cross(ex, p_ab), fn[fi])) < 0.0:
                a, b = b, a
        qa = xyz[a, 1:]
        qb = xyz[b, 1:]
        if float(np.hypot(qb[0] - qa[0], qb[1] - qa[1])) <= 1e-14:
            continue
        p0_list.append(qa.tolist())
        p1_list.append(qb.tolist())
        dg_list.append(float(g_nodes[b] - g_nodes[a]))
    if not p0_list:
        return None
    return dict(trefftz_p0=p0_list, trefftz_p1=p1_list, trefftz_dgamma=dg_list)


def exact_trefftz_multi_sheet(segments, *, U=1.0, density=1.0, reference_area, n_gauss=12):
    """Exact 2D Trefftz-plane induced drag (self + all mutual terms) for arbitrary wake sheets.

    Evaluates

        Di = -density / (4*pi) * sum_{i,j} sigma_i * sigma_j * int_{e_i} int_{e_j} log||r_i - r_j|| dt ds,

    where each segment ``e_k = [p0_k, p1_k]`` in the ``(y, z)`` plane carries constant
    shed vorticity density ``sigma_k = dgamma_k / ||p1_k - p0_k||``. Parallel and
    collinear pairs (including coplanar ``h = 0`` tandem sheets and stacked biplanes)
    use the exact closed-form second antiderivative of ``0.5*log(t^2 + h^2)``;
    non-parallel pairs (dihedral, winglets, box wings, twin tails) combine the exact
    analytic inner integral with ``n_gauss``-point Gauss-Legendre outer quadrature.
    """
    refs = np.asarray([U, density, reference_area], dtype=np.float64)
    if not np.isfinite(refs).all() or np.any(refs <= 0.0):
        raise ValueError("U, density, and reference_area must be positive and finite")
    p0_parts, p1_parts, dg_parts = [], [], []
    for item in segments:
        p0 = np.asarray(item["trefftz_p0"], dtype=np.float64).reshape(-1, 2)
        p1 = np.asarray(item["trefftz_p1"], dtype=np.float64).reshape(-1, 2)
        dg = np.asarray(item["trefftz_dgamma"], dtype=np.float64).reshape(-1)
        if not len(dg):
            continue
        if p0.shape != p1.shape or len(p0) != len(dg):
            raise ValueError("Mismatched Trefftz segment shapes")
        if not (np.isfinite(p0).all() and np.isfinite(p1).all() and np.isfinite(dg).all()):
            raise ValueError("Non-finite Trefftz segment data")
        p0_parts.append(p0)
        p1_parts.append(p1)
        dg_parts.append(dg)
    qS = 0.5 * float(density) * float(U) ** 2 * float(reference_area)
    if not p0_parts:
        return dict(CDi_ideal=0.0, induced_drag_N=0.0, segment_count=0,
                    method="exact_trefftz_multi_sheet")
    p0 = np.vstack(p0_parts)
    p1 = np.vstack(p1_parts)
    dg = np.concatenate(dg_parts)
    vec = p1 - p0
    lengths = np.hypot(vec[:, 0], vec[:, 1])
    keep = lengths > 1e-14
    if not np.any(keep):
        return dict(CDi_ideal=0.0, induced_drag_N=0.0, segment_count=0,
                    method="exact_trefftz_multi_sheet")
    p0, p1, dg, vec, lengths = p0[keep], p1[keep], dg[keep], vec[keep], lengths[keep]
    scale_g = max(1.0, float(np.max(np.abs(dg))))
    if abs(float(np.sum(dg))) > 1e-9 * scale_g * max(1, len(dg)):
        raise ValueError("Net shed vorticity across Trefftz sheets must vanish (zero tip Gamma)")
    sigma = dg / lengths
    u = vec / lengths[:, None]
    n = np.column_stack((-u[:, 1], u[:, 0]))
    m = len(lengths)

    # Identify parallel pairs (|u_i x u_j| <= 1e-12) vs non-parallel pairs.
    cross_u = np.abs(u[:, 0:1] * u[None, :, 1] - u[:, 1:2] * u[None, :, 0])
    parallel = cross_u <= 1e-12
    kernel = np.zeros((m, m), dtype=np.float64)

    if np.any(parallel):
        pi_idx, pj_idx = np.nonzero(parallel)
        dp0 = p0[pi_idx] - p0[pj_idx]
        dp1 = p1[pi_idx] - p0[pj_idx]
        uj = u[pj_idx]
        nj = n[pj_idx]
        a_proj = np.einsum("ki,ki->k", dp0, uj)
        b_proj = np.einsum("ki,ki->k", dp1, uj)
        a1 = np.minimum(a_proj, b_proj)
        b1 = np.maximum(a_proj, b_proj)
        lj = lengths[pj_idx]
        h = np.abs(np.einsum("ki,ki->k", dp0, nj))
        kernel[pi_idx, pj_idx] = (
            _log_second_primitive_2d(b1, h)
            - _log_second_primitive_2d(a1, h)
            - _log_second_primitive_2d(b1 - lj, h)
            + _log_second_primitive_2d(a1 - lj, h)
        )

    if not np.all(parallel):
        ni_idx, nj_idx = np.nonzero(~parallel)
        xi, wi = np.polynomial.legendre.leggauss(int(n_gauss))
        s_hat = 0.5 * (xi + 1.0)
        w_hat = 0.5 * wi
        # Evaluate in chunks to keep memory tiny even on fine meshes.
        chunk = 4096
        for start in range(0, len(ni_idx), chunk):
            stop = min(start + chunk, len(ni_idx))
            ii = ni_idx[start:stop]
            jj = nj_idx[start:stop]
            # (C, Q, 2) quadrature points along segment i
            pts = p0[ii, None, :] + s_hat[None, :, None] * vec[ii, None, :]
            rel = p0[jj, None, :] - pts
            t0 = np.einsum("cqi,ci->cq", rel, u[jj])
            t1 = t0 + lengths[jj, None]
            d = np.abs(np.einsum("cqi,ci->cq", -rel, n[jj]))
            inner = _log_first_primitive_2d(t1, d) - _log_first_primitive_2d(t0, d)
            kernel[ii, jj] = lengths[ii] * (inner @ w_hat)
        kernel = 0.5 * (kernel + kernel.T)

    energy = float(sigma @ (kernel @ sigma))
    force = -float(density) * energy / (4.0 * np.pi)
    if force < -1e-10 * max(1.0, abs(energy) * float(density)):
        raise ValueError("Negative induced drag energy from zero-tip Trefftz sheets")
    force = max(0.0, force)
    return dict(
        CDi_ideal=float(force / qS),
        induced_drag_N=float(force),
        segment_count=int(m),
        method="exact_trefftz_multi_sheet",
    )
