"""Production DPanel coarsening. The sole geometric input is the exposed triangular skin."""
from __future__ import annotations

import math
import os
import threading

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# Both native backends have shared process state. Use processes for parallel jobs.
_REMESH_LOCK = threading.RLock()


def _preferred_mesh_device():
    """Prefer CUDA for batched geometry sensors unless ``DPANEL_FORCE_CPU=1``."""
    import torch

    if os.environ.get("DPANEL_FORCE_CPU") != "1" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _sat_2d_disjoint(poly_a: np.ndarray, poly_b: np.ndarray, margin: float) -> bool:
    """Return True if two 2D triangles are separated by a line with gap >= ``margin``."""
    for pa_tri, pb_tri in ((poly_a, poly_b), (poly_b, poly_a)):
        for k in range(3):
            edge = pa_tri[(k + 1) % 3] - pa_tri[k]
            axis_len = math.hypot(float(edge[0]), float(edge[1]))
            if axis_len <= 1e-30:
                continue
            ax = np.array([-edge[1] / axis_len, edge[0] / axis_len], dtype=np.float64)
            pa = pa_tri @ ax
            pb = pb_tri @ ax
            if float(pa.max()) <= float(pb.min()) + margin or float(pb.max()) <= float(pa.min()) + margin:
                return True
    return False


def _segment_pierces_triangle(p0: np.ndarray, p1: np.ndarray, tri: np.ndarray, *, bary_eps: float = 1e-7) -> bool:
    """Strict Möller–Trumbore interior segment-triangle piercing test."""
    v0 = tri[0]
    e1 = tri[1] - v0
    e2 = tri[2] - v0
    d = p1 - p0
    pvec = np.cross(d, e2)
    det = float(np.dot(e1, pvec))
    area2 = float(np.linalg.norm(np.cross(e1, e2)))
    d_len = float(np.linalg.norm(d))
    if abs(det) <= 1e-18 * area2 * max(d_len, 1e-30):
        return False
    inv_det = 1.0 / det
    tvec = p0 - v0
    u = float(np.dot(tvec, pvec)) * inv_det
    if u < bary_eps or u > 1.0 - bary_eps:
        return False
    qvec = np.cross(tvec, e1)
    v = float(np.dot(d, qvec)) * inv_det
    if v < bary_eps or u + v > 1.0 - bary_eps:
        return False
    t_param = float(np.dot(e2, qvec)) * inv_det
    return bary_eps <= t_param <= 1.0 - bary_eps


def _has_self_intersections(p: np.ndarray, g: np.ndarray) -> bool:
    """Return True if ``(p, g)`` contains any genuine self-intersecting faces (caller holds ``_REMESH_LOCK``).

    Cross-checks PyMeshLab's VCG selection with exact FP64 Möller–Trumbore and 2D SAT
    to reject ``1e-17`` near-coplanar floating-point false positives on flat strips.
    """
    from .mesh_quality import detect_self_intersecting_faces

    try:
        import pymeshlab as ml
    except UnicodeDecodeError:
        # Windows can fail decoding the diagnostic for optional Qt plugins
        # after the intersection filter itself has been loaded.
        import sys
        ml = sys.modules.get("pymeshlab.pmeshlab")
        if ml is None or "compute_selection_by_self_intersections_per_face" not in ml.filter_list():
            raise

    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(p, g))
    ms.apply_filter("compute_selection_by_self_intersections_per_face")
    if int(ms.current_mesh().selected_face_number()) == 0:
        return False
    if len(detect_self_intersecting_faces(p, g)) > 0:
        return True

    sel = np.flatnonzero(ms.current_mesh().face_selection_array())
    pts = np.asarray(p, dtype=np.float64)
    tris = pts[np.asarray(g, dtype=np.int64)]
    bmin = tris.min(axis=1)
    bmax = tris.max(axis=1)
    scale = max(float(np.ptp(pts, axis=0).max()), 1e-12)
    tol = 1e-9 * scale

    for i in sel.tolist():
        ov = np.flatnonzero(np.all((bmax[i] >= bmin - tol) & (bmax >= bmin[i] - tol), axis=1))
        ti = tris[i]
        ni = np.cross(ti[1] - ti[0], ti[2] - ti[0])
        ai = float(np.linalg.norm(ni))
        if ai <= 1e-30:
            return True
        ni /= ai
        ax_drop = int(np.argmax(np.abs(ni)))
        axes = [k for k in (0, 1, 2) if k != ax_drop]
        pi2 = ti[:, axes]

        for j in ov.tolist():
            if j == i:
                continue
            tj = tris[j]
            nj = np.cross(tj[1] - tj[0], tj[2] - tj[0])
            aj = float(np.linalg.norm(nj))
            if aj <= 1e-30:
                return True
            nj /= aj
            n_shared = int(np.sum(g[i][:, None] == g[j][None, :]))
            if n_shared >= 3:
                return True
            max_plane_dist = float(np.max(np.abs((tj - ti[0]) @ ni)))
            if n_shared == 2:
                if float(np.dot(ni, nj)) < -0.9999 and max_plane_dist <= 1e-6 * scale:
                    if not _sat_2d_disjoint(pi2, tj[:, axes], margin=1e-7 * scale):
                        return True
            elif n_shared == 1:
                shared_v = np.intersect1d(g[i], g[j])[0]
                opp_j = tj[g[j] != shared_v]
                if len(opp_j) == 2 and _segment_pierces_triangle(opp_j[0], opp_j[1], ti):
                    return True
                opp_i = ti[g[i] != shared_v]
                if len(opp_i) == 2 and _segment_pierces_triangle(opp_i[0], opp_i[1], tj):
                    return True
                if max_plane_dist <= 1e-5 * scale:
                    if not _sat_2d_disjoint(pi2, tj[:, axes], margin=1e-7 * scale):
                        return True
            else:
                if max_plane_dist <= 1e-5 * scale:
                    if not _sat_2d_disjoint(pi2, tj[:, axes], margin=-1e-9 * scale):
                        return True
    return False


def _otsu_1d(vals: np.ndarray) -> float:
    """Parameter-free 1D Otsu inter-class variance threshold on positive salience values."""
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 12:
        return float(np.median(v)) if len(v) else float("inf")
    lo, hi = float(np.percentile(v, 2.0)), float(np.percentile(v, 99.5))
    if hi <= lo + 1e-9:
        return hi
    hw, ed = np.histogram(np.clip(v, lo, hi), bins=64)
    w = hw.astype(np.float64)
    c = 0.5 * (ed[:-1] + ed[1:])
    w0 = np.cumsum(w)[:-1]
    w1 = w.sum() - w0
    ok = (w0 > 1e-12) & (w1 > 1e-12)
    if not np.any(ok):
        return hi
    m0 = np.cumsum(w * c)[:-1] / np.maximum(w0, 1e-12)
    m1 = (np.sum(w * c) - np.cumsum(w * c)[:-1]) / np.maximum(w1, 1e-12)
    var_b = np.where(ok, w0 * w1 * (m0 - m1) ** 2, -1.0)
    return float(ed[int(np.argmax(var_b)) + 1])


def canonical_skin(points, faces):
    """Weld exact coordinates and remove numbering, cyclic and element order dependence."""
    x = np.asarray(points, dtype=np.float64)
    f = np.asarray(faces)
    if (x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all() or f.ndim != 2
            or f.shape[1] != 3 or not len(f) or f.dtype.kind not in 'iu'
            or f.min() < 0 or f.max() >= len(x)):
        raise ValueError("Expected finite surface vertices and valid triangle indices")
    if not np.all(np.bincount(f.ravel().astype(np.int64, copy=False), minlength=len(x))):
        used, inv = np.unique(f, return_inverse=True)
        x, f = x[used], inv.reshape(f.shape)
    # O(N) fast-path when vertices and faces are already in canonical order.
    if not np.any((x == 0.0) & np.signbit(x)):
        if len(x) <= 1:
            x_sorted = True
        else:
            d0 = x[1:, 0] - x[:-1, 0]
            eq0 = d0 == 0.0
            d1 = x[1:, 1] - x[:-1, 1]
            eq1 = eq0 & (d1 == 0.0)
            x_sorted = bool(np.all((d0 > 0.0) | (eq0 & (d1 > 0.0)) | (eq1 & (x[1:, 2] > x[:-1, 2]))))
        if x_sorted and np.all((f[:, 0] < f[:, 1]) & (f[:, 0] < f[:, 2])):
            if len(f) <= 1:
                return x.copy(), f.copy()
            fd0 = f[1:, 0] - f[:-1, 0]
            feq0 = fd0 == 0
            fd1 = f[1:, 1] - f[:-1, 1]
            feq1 = feq0 & (fd1 == 0)
            if bool(np.all((fd0 > 0) | (feq0 & (fd1 > 0)) | (feq1 & (f[1:, 2] >= f[:-1, 2])))):
                return x.copy(), f.copy()
    order = np.lexsort(x.T[::-1])
    x = x[order]
    x[x == 0.] = 0.
    same = np.all(x[1:] == x[:-1], axis=1)
    index = np.empty(len(x), np.int64)
    index[order] = np.cumsum(np.r_[True, ~same])-1
    x = x[np.r_[True, ~same]]
    f = index[f]
    f = np.take_along_axis(f, (f.argmin(1)[:, None]+np.arange(3)) % 3, axis=1)
    return x, f[np.lexsort(f.T[::-1])]


def clip_exterior(triangles):
    """Cut a full triangular skin in metres and weld shared cut edges only."""
    from .half_surface_mesh import clip_positive

    vertices = clip_positive(triangles).reshape(-1, 3)
    if not len(vertices):
        raise ValueError("No positive side of the surface")
    # Opposite traversals of a cut edge can differ by a few ulps; round scale-relatively.
    on_cut = vertices[:, 1] == 0
    if np.any(on_cut):
        vmax = max(float(np.max(np.abs(vertices))), 1e-30)
        s_p2 = math.ldexp(1.0, int(math.floor(math.log2(vmax))))
        vertices[on_cut] = np.round(vertices[on_cut] / s_p2, decimals=12) * s_p2
    return canonical_skin(vertices, np.arange(len(vertices)).reshape(-1, 3))


def positive_skin(x, f):
    """Clip imported symmetric surfaces once. Do not join nearby but distinct skins."""
    from .half_surface_mesh import snap_symmetry

    x, f = canonical_skin(x, f)
    snapped = snap_symmetry(x)
    if snapped[:, 1].min() < 0:
        x, f = clip_exterior(snapped[f])
    elif snapped is not x:
        x, f = canonical_skin(snapped, f)
    if np.any(np.diff(np.sort(f, axis=1), axis=1) == 0):
        raise ValueError("Collapsed triangle in exposed surface")
    if np.any(np.all(x[f, 1] == 0, axis=1)):
        raise ValueError("Artificial symmetry cap in input skin")
    return x, f


def _connected(i, j, n):
    graph = coo_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(n, n))
    return connected_components(graph, directed=False)


def _adjacency(f):
    """Return boundary edges and pairs of faces sharing a manifold edge."""
    u, v = f.ravel(), np.roll(f, -1, axis=1).ravel()
    keys = np.minimum(u, v) * (int(f.max()) + 1) + np.maximum(u, v)
    order = keys.argsort(kind="stable")
    same = np.diff(keys[order]) == 0
    if np.any(same[1:] & same[:-1]):
        raise ValueError("Non-manifold surface edge")
    exterior = order[~(np.r_[False, same] | np.r_[same, False])]
    a, b = order[:-1][same], order[1:][same]
    return np.column_stack((u[exterior], v[exterior])), a // 3, b // 3, np.all(u[a] == v[b])


def _measures(x, f):
    a, b, c = x[f].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    return np.linalg.norm(normal, axis=1) / 2, np.einsum("ij,ij->i", a, normal) / 6


def topology(x, f):
    """Compare shell count, symmetry loops and Euler number before/after remeshing."""
    boundary, i, j, coherent = _adjacency(f)
    vertices, local = np.unique(boundary, return_inverse=True)
    if np.any(x[vertices, 1] != 0):
        raise ValueError("Open edge away from the symmetry plane")
    if np.any(np.bincount(local.ravel()) != 2):
        raise ValueError("Boundary branches at the symmetry cut")
    loops, _ = _connected(*local.reshape(-1, 2).T, len(vertices))
    shells, labels = _connected(i, j, len(f))
    euler = len(x) - len(i) - len(boundary) + len(f)
    return (shells, loops, euler), labels, coherent


def smooth_patches(x, f):
    """Label smooth connected patches without consulting CAD surface or part IDs."""
    _, i, j, _ = _adjacency(f)
    a, b, c = x[f].transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    smooth = np.einsum("ij,ij->i", normal[i], normal[j]) > np.cos(np.deg2rad(40.))
    return _connected(i[smooth], j[smooth], len(f))


# Deterministic 72-direction golden-spiral sphere for ambient sky-view visibility.
def _golden_sphere(n: int = 72) -> np.ndarray:
    idx = np.arange(n, dtype=np.float64)
    z = 1.0 - 2.0 * (idx + 0.5) / float(n)
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    phi = idx * 2.399963229728653
    return np.column_stack((r * np.cos(phi), r * np.sin(phi), z))


_SPHERE_DIRS_72 = _golden_sphere(72)


def _batched_cavity_query(
    x: np.ndarray,
    f: np.ndarray,
    query_pts: np.ndarray,
    query_normals: np.ndarray,
    *,
    query_face_ids: np.ndarray | None = None,
    is_half: bool = True,
    full_sky_thresh: float = 0.28,
    up_sky_thresh: float = 0.24,
) -> np.ndarray:
    """Scale-invariant GPU/vectorized Torch Moller-Trumbore enclosed-cavity query."""
    import torch

    x_arr = np.asarray(x, dtype=np.float64)
    f_arr = np.asarray(f, dtype=np.int64)
    qp_arr = np.asarray(query_pts, dtype=np.float64)
    qn_arr = np.asarray(query_normals, dtype=np.float64)
    n_q = len(qp_arr)
    out = np.zeros(n_q, dtype=bool)
    if n_q == 0 or len(f_arr) == 0:
        return out

    s0 = x_arr.min(axis=0)
    sc = max(float(np.ptp(x_arr, axis=0).max()), 1e-6)
    xn = (x_arr - s0) / sc
    qpn = (qp_arr - s0) / sc
    n_len = np.linalg.norm(qn_arr, axis=1)
    qnn = qn_arr / np.maximum(n_len[:, None], 1e-30)

    dev = _preferred_mesh_device()
    with torch.no_grad():
        x_t = torch.as_tensor(xn, dtype=torch.float32, device=dev)
        f_t = torch.as_tensor(f_arr, dtype=torch.long, device=dev)
        t_pos = x_t[f_t]
        if is_half:
            x_mir = x_t.clone()
            y_plane = float(-s0[1] / sc)
            x_mir[:, 1] = 2.0 * y_plane - x_t[:, 1]
            tris = torch.cat((t_pos, x_mir[f_t.flip(1)]), dim=0)
        else:
            tris = t_pos
        v0 = tris[:, 0]
        e1 = tris[:, 1] - v0
        e2 = tris[:, 2] - v0
        n_tris = int(len(v0))
        dr = torch.as_tensor(_SPHERE_DIRS_72, dtype=torch.float32, device=dev)
        eps = 1.5e-4
        t_min = 2.0 * eps
        t_max = 4.0
        q_f_t = (
            torch.as_tensor(np.asarray(query_face_ids, dtype=np.int64), dtype=torch.long, device=dev)
            if query_face_ids is not None
            else None
        )
        t_idx = torch.arange(n_tris, dtype=torch.long, device=dev) if q_f_t is not None else None
        bs_q = 24
        chunk_t = 16384
        for s_q in range(0, n_q, bs_q):
            e_q = min(n_q, s_q + bs_q)
            b_sz = e_q - s_q
            nb = torch.as_tensor(qnn[s_q:e_q], dtype=torch.float32, device=dev)
            cb = torch.as_tensor(qpn[s_q:e_q], dtype=torch.float32, device=dev) + eps * nb
            m_full = (nb @ dr.T) > 0.20
            act = torch.nonzero(m_full.reshape(-1), as_tuple=False).squeeze(1)
            hits_flat = torch.zeros(b_sz * 72, dtype=torch.bool, device=dev)
            if len(act) > 0:
                d_all = dr.unsqueeze(0).expand(b_sz, 72, 3).reshape(-1, 3)[act]
                o_all = cb.unsqueeze(1).expand(b_sz, 72, 3).reshape(-1, 3)[act]
                qf_all = (
                    q_f_t[s_q:e_q, None].expand(b_sz, 72).reshape(-1)[act]
                    if q_f_t is not None
                    else None
                )
                r_hit = torch.zeros(len(act), dtype=torch.bool, device=dev)
                for r0 in range(0, len(act), 256):
                    r1 = min(len(act), r0 + 256)
                    dr_b = d_all[r0:r1]
                    or_b = o_all[r0:r1]
                    qf_b = qf_all[r0:r1] if qf_all is not None else None
                    rh_b = torch.zeros(r1 - r0, dtype=torch.bool, device=dev)
                    for ti in range(0, n_tris, chunk_t):
                        tj = min(n_tris, ti + chunk_t)
                        v0c = v0[ti:tj]
                        e1c = e1[ti:tj]
                        e2c = e2[ti:tj]
                        hv = torch.linalg.cross(dr_b[:, None, :].expand(-1, tj - ti, 3), e2c[None, :, :].expand(r1 - r0, -1, 3))
                        a = (e1c[None, :, :] * hv).sum(dim=-1)
                        ok = a.abs() > 1e-8
                        inv_a = torch.where(ok, 1.0 / torch.where(ok, a, torch.ones_like(a)), torch.zeros_like(a))
                        sv = or_b[:, None, :] - v0c[None, :, :]
                        u = inv_a * (sv * hv).sum(dim=-1)
                        ok = ok & (u >= 0.0) & (u <= 1.0)
                        qv = torch.linalg.cross(sv, e1c[None, :, :].expand(r1 - r0, -1, 3))
                        v = inv_a * (dr_b[:, None, :] * qv).sum(dim=-1)
                        th = inv_a * (e2c[None, :, :] * qv).sum(dim=-1)
                        hit = ok & (v >= 0.0) & (u + v <= 1.0) & (th >= t_min) & (th <= t_max)
                        if qf_b is not None and t_idx is not None:
                            hit = hit & (t_idx[None, ti:tj] != qf_b[:, None])
                        rh_b |= hit.any(dim=1)
                    r_hit[r0:r1] = rh_b
                hits_flat[act] = r_hit
            hits = hits_flat.reshape(b_sz, 72)
            has_full = m_full.any(dim=1)
            sky_full = ((~hits) & m_full).sum(dim=1).float() / m_full.sum(dim=1).clamp(min=1).float()
            m_up = m_full & (dr[None, :, 0] <= 0.02)
            has_up = m_up.any(dim=1)
            sky_up = torch.where(
                has_up,
                ((~hits) & m_up).sum(dim=1).float() / m_up.sum(dim=1).clamp(min=1).float(),
                sky_full,
            )
            bad = has_full & ((sky_full < float(full_sky_thresh)) | (sky_up < float(up_sky_thresh)))
            out[s_q:e_q] = bad.cpu().numpy()
    out &= n_len > 1e-30
    return out


def enclosed_cavity_face_mask(
    x: np.ndarray,
    f: np.ndarray,
    *,
    face_ids: np.ndarray | list[int] | set[int] | None = None,
    is_half: bool = True,
    full_sky_thresh: float = 0.28,
    up_sky_thresh: float = 0.24,
) -> np.ndarray:
    """Pure-geometry GPU/vectorized detector for faces lining an enclosed internal duct or nozzle.

    Casts outward-hemisphere rays from each queried face centroid against the full
    (mirrored when ``is_half=True``) wall triangulation. Internal flow-through engine
    ducts and annular exhaust nozzle inner lips are enclosed by surrounding duct walls
    (``sky_full < 0.28`` or ``sky_up < 0.24``).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    f_arr = np.asarray(f, dtype=np.int64)
    n_f = len(f_arr)
    mask = np.zeros(n_f, dtype=bool)
    if n_f == 0:
        return mask
    if face_ids is None:
        q_ids = np.arange(n_f, dtype=np.int64)
    else:
        q_ids = np.unique(np.asarray(list(face_ids), dtype=np.int64))
        q_ids = q_ids[(q_ids >= 0) & (q_ids < n_f)]
        if len(q_ids) == 0:
            return mask
    t_q = x_arr[f_arr[q_ids]]
    ctrs = t_q.mean(axis=1)
    nrms = np.cross(t_q[:, 1] - t_q[:, 0], t_q[:, 2] - t_q[:, 0])
    bad = _batched_cavity_query(
        x_arr,
        f_arr,
        ctrs,
        nrms,
        query_face_ids=q_ids,
        is_half=is_half,
        full_sky_thresh=full_sky_thresh,
        up_sky_thresh=up_sky_thresh,
    )
    mask[q_ids[bad]] = True
    return mask


def _prepare(x, f, goal, signature):
    mode = "direct"
    ref_target = max(18 * goal, 24000)
    if len(f) > max(24 * goal, 28000):
        import fast_simplification as fs
        coarse_x, coarse_f = fs.simplify(x * 10.0, f, target_count=ref_target, agg=4)
        coarse_x = np.asarray(coarse_x, dtype=np.float64) * 0.1
        try:
            coarse_sig, _, coherent = topology(coarse_x, coarse_f.astype(np.int64))
        except ValueError:
            coarse_sig, coherent = None, False
        if coarse_sig == signature and coherent:
            x, f = coarse_x, coarse_f.astype(np.int64)
            mode = "precoarsened"
        else:
            mode = "rejected_precoarsening"
    return x, f, mode


def _closest_point_on_triangle(p, a, b, c):
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(ab @ ap)
    d2 = float(ac @ ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a
    bp = p - b
    d3 = float(ab @ bp)
    d4 = float(ac @ bp)
    if d3 >= 0.0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a + (d1 / max(d1 - d3, 1e-30)) * ab
    cp_v = p - c
    d5 = float(ab @ cp_v)
    d6 = float(ac @ cp_v)
    if d6 >= 0.0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a + (d2 / max(d2 - d6, 1e-30)) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        return b + ((d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-30)) * (c - b)
    denom = 1.0 / max(va + vb + vc, 1e-30)
    return a + (vb * denom) * ab + (vc * denom) * ac


def _gpu_reproject_vertices_guarded(p, g, x0, f0, h, *, mask_v=None, outward_only=True):
    """GPU AABB candidate selection + vectorized FP64 Voronoi surface reprojection."""
    import torch

    p_out = p.copy()
    tg = p_out[g]
    ng = np.cross(tg[:, 1] - tg[:, 0], tg[:, 2] - tg[:, 0])
    vn = np.zeros_like(p_out)
    for k in range(3):
        np.add.at(vn, g[:, k], ng)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)

    q_mask = p_out[:, 1] > 1e-7 * h
    if mask_v is not None:
        q_mask &= mask_v
    q_ids = np.flatnonzero(q_mask)
    if not len(q_ids):
        return p_out

    t_ref = x0[f0]
    cr_ref = np.cross(t_ref[:, 1] - t_ref[:, 0], t_ref[:, 2] - t_ref[:, 0])
    n_ref = cr_ref / np.maximum(np.linalg.norm(cr_ref, axis=1, keepdims=True), 1e-30)
    k_top = min(32, len(t_ref))

    cand_idx = np.zeros((len(q_ids), k_top), dtype=np.int64)
    cand_ok = np.zeros((len(q_ids), k_top), dtype=bool)
    if len(t_ref) > 16384:
        # Spatial-indexed candidate search avoids dense (B, 350k) GPU tensors on raw STLs.
        # Gate below strictly rejects best_d2 > (0.28 * h)^2, so any small triangle with
        # circum-offset r_tri <= 0.45 * h within reach must have centroid within 0.75 * h.
        from scipy.spatial import cKDTree

        cref_np = t_ref.mean(axis=1)
        r_tri = np.max(np.linalg.norm(t_ref - cref_np[:, None, :], axis=2), axis=1)
        max_small_r = 0.45 * float(h)
        r_search = 0.75 * float(h)
        small_ids = np.flatnonzero(r_tri <= max_small_r)
        large_ids = np.flatnonzero(r_tri > max_small_r)
        p_q_all = p_out[q_ids]
        v_q_all = vn[q_ids]

        k_sm = min(96, len(small_ids)) if len(small_ids) > 0 else 0
        if k_sm > 0:
            tree_sm = cKDTree(cref_np[small_ids])
            _, sm_pos = tree_sm.query(p_q_all, k=k_sm, distance_upper_bound=r_search, workers=2)
            if k_sm == 1:
                sm_pos = sm_pos[:, None]
            sm_valid = sm_pos < len(small_ids)
            sm_safe = np.where(sm_valid, sm_pos, 0)
            sm_tri_ids = small_ids[sm_safe]
        else:
            sm_valid = np.zeros((len(q_ids), 0), dtype=bool)
            sm_tri_ids = np.zeros((len(q_ids), 0), dtype=np.int64)

        bmin_lg = t_ref[large_ids].min(axis=1) if len(large_ids) > 0 else None
        bmax_lg = t_ref[large_ids].max(axis=1) if len(large_ids) > 0 else None
        cref_lg = cref_np[large_ids] if len(large_ids) > 0 else None
        n_lg = n_ref[large_ids] if len(large_ids) > 0 else None
        bmin_ref = t_ref.min(axis=1)
        bmax_ref = t_ref.max(axis=1)
        max_reach_d2 = (0.30 * float(h)) ** 2

        for qi in range(len(q_ids)):
            pq_i = p_q_all[qi]
            vq_i = v_q_all[qi]
            c_list = []
            d_list = []
            if k_sm > 0 and np.any(sm_valid[qi]):
                ids_s = sm_tri_ids[qi, sm_valid[qi]]
                n_ok = (n_ref[ids_s] @ vq_i) > 0.20
                if np.any(n_ok):
                    ids_s = ids_s[n_ok]
                    dl = np.maximum(bmin_ref[ids_s] - pq_i, 0.0) + np.maximum(pq_i - bmax_ref[ids_s], 0.0)
                    d2_s = (dl * dl).sum(axis=1)
                    in_r = d2_s <= max_reach_d2
                    if np.any(in_r):
                        ids_s = ids_s[in_r]
                        c_list.append(ids_s)
                        d_list.append(d2_s[in_r] + 1e-4 * ((pq_i - cref_np[ids_s]) ** 2).sum(axis=1))
            if len(large_ids) > 0:
                n_ok_l = (n_lg @ vq_i) > 0.20
                if np.any(n_ok_l):
                    ids_l = large_ids[n_ok_l]
                    dl_l = np.maximum(bmin_lg[n_ok_l] - pq_i, 0.0) + np.maximum(pq_i - bmax_lg[n_ok_l], 0.0)
                    d2_l = (dl_l * dl_l).sum(axis=1)
                    in_rl = d2_l <= max_reach_d2
                    if np.any(in_rl):
                        ids_l = ids_l[in_rl]
                        c_list.append(ids_l)
                        d_list.append(d2_l[in_rl] + 1e-4 * ((pq_i - cref_lg[n_ok_l][in_rl]) ** 2).sum(axis=1))
            if not c_list:
                continue
            c_all = np.concatenate(c_list) if len(c_list) > 1 else c_list[0]
            d_all = np.concatenate(d_list) if len(d_list) > 1 else d_list[0]
            m_take = min(k_top, len(c_all))
            if len(c_all) > m_take:
                sel = np.argpartition(d_all, m_take - 1)[:m_take]
            else:
                sel = np.arange(len(c_all), dtype=np.int64)
            cand_idx[qi, :m_take] = c_all[sel]
            cand_ok[qi, :m_take] = True
    else:
        dev = _preferred_mesh_device()
        with torch.no_grad():
            bmin = torch.as_tensor(t_ref.min(axis=1), dtype=torch.float32, device=dev)
            bmax = torch.as_tensor(t_ref.max(axis=1), dtype=torch.float32, device=dev)
            cref = torch.as_tensor(t_ref.mean(axis=1), dtype=torch.float32, device=dev)
            nt = torch.as_tensor(n_ref, dtype=torch.float32, device=dev)
            for s in range(0, len(q_ids), 256):
                e = min(len(q_ids), s + 256)
                pq = torch.as_tensor(p_out[q_ids[s:e]], dtype=torch.float32, device=dev)
                vq = torch.as_tensor(vn[q_ids[s:e]], dtype=torch.float32, device=dev)
                dl = torch.clamp(bmin[None] - pq[:, None], min=0.0) + torch.clamp(pq[:, None] - bmax[None], min=0.0)
                d2 = torch.where(
                    (vq @ nt.T) > 0.20,
                    (dl * dl).sum(dim=-1) + 1e-4 * ((pq[:, None] - cref[None]) ** 2).sum(dim=-1),
                    torch.full((e - s, len(t_ref)), 1e10, device=dev),
                )
                vals, idx = torch.topk(d2, k=k_top, dim=1, largest=False)
                cand_idx[s:e] = idx.cpu().numpy()
                cand_ok[s:e] = (vals < 1e9).cpu().numpy()

    # Exact vectorized FP64 closest point on (Q, K) candidate triangles.
    P = p_out[q_ids][:, None, :]
    T = t_ref[cand_idx]
    A, B, C = T[:, :, 0], T[:, :, 1], T[:, :, 2]
    ab, ac = B - A, C - A
    ap, bp, cp_v = P - A, P - B, P - C
    d1, d2 = (ab * ap).sum(axis=2), (ac * ap).sum(axis=2)
    d3, d4 = (ab * bp).sum(axis=2), (ac * bp).sum(axis=2)
    d5, d6 = (ab * cp_v).sum(axis=2), (ac * cp_v).sum(axis=2)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = 1.0 / np.maximum(va + vb + vc, 1e-30)
    pts = A + (vb * denom)[:, :, None] * ab + (vc * denom)[:, :, None] * ac
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    m_b = (~m_a) & (d3 >= 0.0) & (d4 <= d3)
    m_ab = (~m_a) & (~m_b) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    m_c = (~m_a) & (~m_b) & (~m_ab) & (d6 >= 0.0) & (d5 <= d6)
    m_ac = (~m_a) & (~m_b) & (~m_ab) & (~m_c) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    m_bc = (~m_a) & (~m_b) & (~m_ab) & (~m_c) & (~m_ac) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    pts = np.where(m_bc[:, :, None], B + ((d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-30))[:, :, None] * (C - B), pts)
    pts = np.where(m_ac[:, :, None], A + (d2 / np.maximum(d2 - d6, 1e-30))[:, :, None] * ac, pts)
    pts = np.where(
        m_c[:, :, None],
        C,
        np.where(
            m_ab[:, :, None],
            A + (d1 / np.maximum(d1 - d3, 1e-30))[:, :, None] * ab,
            np.where(m_b[:, :, None], B, np.where(m_a[:, :, None], A, pts)),
        ),
    )

    dd2 = np.where(cand_ok, ((pts - P) ** 2).sum(axis=2), 1e30)
    j_best = np.argmin(dd2, axis=1)
    best_d2 = dd2[np.arange(len(q_ids)), j_best]
    best_pts = pts[np.arange(len(q_ids)), j_best]

    fans = [[] for _ in range(len(p_out))]
    for fi, t in enumerate(g):
        fans[int(t[0])].append(fi)
        fans[int(t[1])].append(fi)
        fans[int(t[2])].append(fi)
    n_old_len = np.linalg.norm(ng, axis=1)
    max_d2 = (0.28 * h) ** 2
    for qi, vid in enumerate(q_ids):
        bp_i = best_pts[qi]
        bd2 = float(best_d2[qi])
        if (
            bp_i[1] <= 1e-6 * h
            or bd2 > max_d2
            or bd2 < 1e-18
            or (outward_only and float((bp_i - p_out[vid]) @ vn[vid]) < 0.0)
        ):
            continue
        inc = fans[int(vid)]
        if not inc:
            continue
        old_pos = p_out[vid].copy()
        p_out[vid] = bp_i
        it = p_out[g[inc]]
        avn = np.cross(it[:, 1] - it[:, 0], it[:, 2] - it[:, 0])
        nn = np.linalg.norm(avn, axis=1)
        no = n_old_len[inc]
        if np.all(nn > 0.18 * no) and np.all((avn * ng[inc]).sum(axis=1) > 0.40 * nn * no):
            ng[inc] = avn
            n_old_len[inc] = nn
        else:
            p_out[vid] = old_pos
    return p_out


def _project_vertices_guarded(p, g, t_ref, n_ref, tree_ref, h, *, mask_v=None):
    """Backward-compatible wrapper delegating to GPU AABB surface reprojection."""
    del n_ref, tree_ref
    t_arr = np.asarray(t_ref, dtype=np.float64)
    x_flat = t_arr.reshape(-1, 3)
    f_flat = np.arange(len(x_flat), dtype=np.int64).reshape(-1, 3)
    return _gpu_reproject_vertices_guarded(p, g, x_flat, f_flat, h, mask_v=mask_v)


def _face_ar(tris: np.ndarray) -> np.ndarray:
    """Triangle aspect ratio matching ``panel.mesh_quality`` (equilateral = 2/sqrt(3) ~ 1.155)."""
    e0 = np.linalg.norm(tris[:, 1] - tris[:, 0], axis=1)
    e1 = np.linalg.norm(tris[:, 2] - tris[:, 1], axis=1)
    e2 = np.linalg.norm(tris[:, 0] - tris[:, 2], axis=1)
    emax = np.maximum(np.maximum(e0, e1), e2)
    area2 = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    return (emax * emax) / np.maximum(area2, 1e-15)


def estimate_convergence_face_budget(
    x_u: np.ndarray,
    f: np.ndarray,
    *,
    base_target: int = 1350,
    curvature_turn_deg: float = 13.0,
    span_anisotropy_max: float = 1.75,
) -> tuple[int, float]:
    """Scale-invariant Riemannian convergence face-budget estimator on unit-normalized skin.

    Integrates discrete smooth curvature density and opposing-wall local feature thickness
    (excluding sharp trailing-edge creases) so identical geometries scaled by any factor
    yield the exact same face budget, while complex multi-wing / high-AR aircraft
    automatically receive proportionally more faces than simple wings.
    """
    from scipy.spatial import cKDTree

    x_arr = np.asarray(x_u, dtype=np.float64)
    f_arr = np.asarray(f, dtype=np.int64)
    s_norm = max(float(np.ptp(x_arr, axis=0).max()), 1e-12)
    x_arr = x_arr / s_norm
    t = x_arr[f_arr]
    cr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    a2 = np.linalg.norm(cr, axis=1)
    areas = 0.5 * a2
    a_tot = float(areas.sum())
    if a_tot <= 1e-30 or len(f_arr) == 0:
        return int(base_target), 1.0
    nrm = cr / np.maximum(a2[:, None], 1e-30)
    ctrs = t.mean(axis=1)

    _, fa, fb, _ = _adjacency(f_arr)
    thetas = np.arccos(np.clip(np.einsum("ij,ij->i", nrm[fa], nrm[fb]), -1.0, 1.0))
    smooth_e = thetas < np.radians(105.0)
    e_len_f = np.linalg.norm(t - np.roll(t, -1, axis=1), axis=2).mean(axis=1)
    l_shared = 0.5 * (e_len_f[fa] + e_len_f[fb])
    curv_int = np.zeros(len(f_arr), dtype=np.float64)
    np.add.at(curv_int, fa[smooth_e], 0.5 * l_shared[smooth_e] * thetas[smooth_e])
    np.add.at(curv_int, fb[smooth_e], 0.5 * l_shared[smooth_e] * thetas[smooth_e])
    kappa_f = curv_int / np.maximum(areas, 1e-30)

    n_sub = min(4000, len(f_arr))
    rng_idx = np.linspace(0, len(f_arr) - 1, n_sub, dtype=np.int64)
    tree_sub = cKDTree(ctrs[rng_idx])
    k_q = min(20, n_sub)
    dists, idx_k = tree_sub.query(ctrs[rng_idx], k=k_q)
    if k_q == 1:
        dists, idx_k = dists[:, None], idx_k[:, None]
    opp = np.einsum("ij,ikj->ik", nrm[rng_idx], nrm[rng_idx][idx_k]) < -0.45
    disp = ctrs[rng_idx][idx_k] - ctrs[rng_idx][:, None, :]
    align = np.abs(np.einsum("ikj,ij->ik", disp, nrm[rng_idx])) / np.maximum(dists, 1e-12)
    d_opp = np.where(opp & (align > 0.55) & (dists > 1e-6), dists, np.inf).min(axis=1)

    h0 = math.sqrt(a_tot / (0.72 * float(base_target) * math.sqrt(3.0) / 4.0))
    theta_rad = math.radians(max(18.0, 2.0 * float(curvature_turn_deg)))
    h_k1 = theta_rad / np.maximum(kappa_f[rng_idx], 1e-6)
    h_lfs = np.where(np.isfinite(d_opp), np.maximum(1.05 * d_opp, 0.16 * h0), h0)
    h1 = np.minimum(h0, np.minimum(h_k1, h_lfs))
    h2 = np.minimum(h0, np.maximum(float(span_anisotropy_max) * h1, 0.48 * h0))
    w_sc = a_tot / max(float(areas[rng_idx].sum()), 1e-30)
    raw_n = float(w_sc * (4.0 / math.sqrt(3.0)) * np.sum(areas[rng_idx] / np.maximum(h1 * h2, 1e-18)))
    complexity = float(np.clip((raw_n / 3600.0) ** 0.45, 1.00, 1.30))
    return int(round(float(base_target) * complexity)), complexity


def _subdivide_conformal_bisection(p, g, marked_edges, y0_tol, *, vn_hint=None):
    """Conformal 1-to-2/3/4 subdivision preserving CCW winding, y=0 seam, and optional ridge diagonals."""
    nv = len(p)
    edge_mid = {}
    new_pts = []
    for e_key in sorted(marked_edges):
        u, v = e_key
        mid = 0.5 * (p[u] + p[v])
        if abs(p[u, 1]) <= y0_tol and abs(p[v, 1]) <= y0_tol:
            mid[1] = 0.0
        elif mid[1] <= y0_tol:
            mid[1] = 0.0
        edge_mid[e_key] = nv + len(new_pts)
        new_pts.append(mid)

    if not new_pts:
        return p, g, np.zeros(len(p), dtype=bool)

    p_new = np.vstack([p, np.asarray(new_pts, dtype=np.float64)])
    new_v_mask = np.zeros(len(p_new), dtype=bool)
    new_v_mask[nv:] = True

    vn_new = None
    if vn_hint is not None and len(vn_hint) == nv:
        extra_vn = []
        for e_key in sorted(marked_edges):
            u, v = e_key
            nv_m = vn_hint[u] + vn_hint[v]
            ln = float(np.linalg.norm(nv_m))
            extra_vn.append(nv_m / ln if ln > 1e-12 else vn_hint[u])
        vn_new = np.vstack([vn_hint, np.asarray(extra_vn, dtype=np.float64)])

    out_faces = []
    for tri in g:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        m0 = edge_mid.get((a, b) if a < b else (b, a))
        m1 = edge_mid.get((b, c) if b < c else (c, b))
        m2 = edge_mid.get((c, a) if c < a else (a, c))
        n_m = (m0 is not None) + (m1 is not None) + (m2 is not None)
        if n_m == 0:
            out_faces.append((a, b, c))
        elif n_m == 3:
            out_faces.append((a, m0, m2))
            out_faces.append((m0, b, m1))
            out_faces.append((m2, m1, c))
            out_faces.append((m0, m1, m2))
        elif n_m == 1:
            if m0 is not None:
                out_faces.append((a, m0, c))
                out_faces.append((m0, b, c))
            elif m1 is not None:
                out_faces.append((a, b, m1))
                out_faces.append((a, m1, c))
            else:
                out_faces.append((a, b, m2))
                out_faces.append((m2, b, c))
        else:
            # Rotate so the unmarked edge is (v1, v2) and marked edges are (v0, v1)=m_a, (v2, v0)=m_c.
            if m1 is None:
                v0, v1, v2, m_a, m_c = a, b, c, m0, m2
            elif m2 is None:
                v0, v1, v2, m_a, m_c = b, c, a, m1, m0
            else:
                v0, v1, v2, m_a, m_c = c, a, b, m2, m1
            out_faces.append((v0, m_a, m_c))
            # Split remaining quad (m_a, v1, v2, m_c) along ridge-aligned or shorter diagonal.
            if vn_new is not None:
                ang1 = math.acos(float(np.clip(vn_new[m_a] @ vn_new[v2], -1.0, 1.0)))
                ang2 = math.acos(float(np.clip(vn_new[m_c] @ vn_new[v1], -1.0, 1.0)))
                pick_d1 = ang1 <= ang2
                if abs(ang1 - ang2) < math.radians(8.0):
                    d1 = float(np.sum((p_new[m_a] - p_new[v2]) ** 2))
                    d2 = float(np.sum((p_new[m_c] - p_new[v1]) ** 2))
                    pick_d1 = d1 <= d2
            else:
                d1 = float(np.sum((p_new[m_a] - p_new[v2]) ** 2))
                d2 = float(np.sum((p_new[m_c] - p_new[v1]) ** 2))
                pick_d1 = d1 <= d2
            if pick_d1:
                out_faces.append((m_a, v1, v2))
                out_faces.append((m_a, v2, m_c))
            else:
                out_faces.append((m_a, v1, m_c))
                out_faces.append((m_c, v1, v2))

    return p_new, np.asarray(out_faces, dtype=np.int64), new_v_mask


def _tangential_smooth_subset(p, g, v_mask, *, alpha=0.30, y0_tol=1e-9):
    """Guarded tangential Laplacian smoothing on an interior vertex subset."""
    ids = np.flatnonzero(v_mask & (p[:, 1] > y0_tol))
    if not len(ids):
        return p
    p_out = p.copy()
    tg = p_out[g]
    ng = np.cross(tg[:, 1] - tg[:, 0], tg[:, 2] - tg[:, 0])
    vn = np.zeros_like(p_out)
    nbrs = [set() for _ in range(len(p_out))]
    fans = [[] for _ in range(len(p_out))]
    for fi, t in enumerate(g):
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        vn[a] += ng[fi]
        vn[b] += ng[fi]
        vn[c] += ng[fi]
        fans[a].append(fi)
        fans[b].append(fi)
        fans[c].append(fi)
        nbrs[a].update((b, c))
        nbrs[b].update((a, c))
        nbrs[c].update((a, b))
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)

    for vid in ids:
        nb = list(nbrs[int(vid)])
        if not nb:
            continue
        # Prefer neighbors also in v_mask when available to avoid dragging flat interior skin.
        nb_sub = [u for u in nb if v_mask[u]]
        use_nb = nb_sub if len(nb_sub) >= 2 else nb
        delta = p_out[use_nb].mean(axis=0) - p_out[vid]
        nv = vn[vid]
        t_delta = delta - float(delta @ nv) * nv
        cand = p_out[vid] + alpha * t_delta
        if cand[1] <= y0_tol:
            continue
        inc = fans[int(vid)]
        old_pos = p_out[vid].copy()
        p_out[vid] = cand
        ok = True
        for fi in inc:
            a_i, b_i, c_i = p_out[g[fi]]
            av_new = np.cross(b_i - a_i, c_i - a_i)
            n_new = float(np.linalg.norm(av_new))
            av_old = ng[fi]
            n_old = float(np.linalg.norm(av_old))
            if n_new <= 0.18 * n_old or float(av_new @ av_old) <= 0.40 * n_new * n_old:
                ok = False
                break
        if not ok:
            p_out[vid] = old_pos
    return p_out


def _rollback_self_intersections(p_new, p_prev, g):
    """Revert 1-ring around self-intersecting faces (caller must hold ``_REMESH_LOCK``)."""
    import pymeshlab as ml

    p_cur = p_new.copy()
    for rb in range(4):
        check = ml.MeshSet()
        check.add_mesh(ml.Mesh(p_cur, g))
        check.compute_selection_by_self_intersections_per_face()
        if int(check.current_mesh().selected_face_number()) == 0:
            return p_cur, True
        if rb == 3:
            return p_prev.copy(), False
        si_mask = check.current_mesh().face_selection_array().astype(bool)
        bad_v = np.zeros(len(p_cur), dtype=bool)
        bad_v[g[si_mask].ravel()] = True
        bad_f = np.any(bad_v[g], axis=1)
        bad_v[g[bad_f].ravel()] = True
        p_cur[bad_v] = p_prev[bad_v]
    return p_prev.copy(), False


def _split_conformal_min_ar(g: np.ndarray, edge_mid: dict[tuple[int, int], int], p_ext: np.ndarray) -> np.ndarray:
    """Conformal 1-to-2/3/4 split choosing the lower max-AR quad diagonal."""
    out_faces = []
    for t in g:
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        m0 = edge_mid.get((a, b) if a < b else (b, a))
        m1 = edge_mid.get((b, c) if b < c else (c, b))
        m2 = edge_mid.get((c, a) if c < a else (a, c))
        n_m = (m0 is not None) + (m1 is not None) + (m2 is not None)
        if n_m == 0:
            out_faces.append((a, b, c))
        elif n_m == 1:
            if m0 is not None:
                out_faces.extend(((a, m0, c), (m0, b, c)))
            elif m1 is not None:
                out_faces.extend(((a, b, m1), (a, m1, c)))
            else:
                out_faces.extend(((a, b, m2), (m2, b, c)))
        elif n_m == 2:
            if m1 is None:
                v0t, v1t, v2t, ma, mc = a, b, c, m0, m2
            elif m2 is None:
                v0t, v1t, v2t, ma, mc = b, c, a, m1, m0
            else:
                v0t, v1t, v2t, ma, mc = c, a, b, m2, m1
            out_faces.append((v0t, ma, mc))
            d1 = np.array([[p_ext[ma], p_ext[v1t], p_ext[v2t]], [p_ext[ma], p_ext[v2t], p_ext[mc]]])
            d2 = np.array([[p_ext[ma], p_ext[v1t], p_ext[mc]], [p_ext[mc], p_ext[v1t], p_ext[v2t]]])
            if float(_face_ar(d1).max()) <= float(_face_ar(d2).max()):
                out_faces.extend(((ma, v1t, v2t), (ma, v2t, mc)))
            else:
                out_faces.extend(((ma, v1t, mc), (mc, v1t, v2t)))
        else:
            out_faces.extend(((a, m0, m2), (m0, b, m1), (m2, m1, c), (m0, m1, m2)))
    return np.asarray(out_faces, dtype=np.int64)


def _harmonic_tangential_relax(p, g, v_mask, *, alpha=0.36, y0_tol=1e-9):
    """Dirichlet-boundary tangential umbrella relaxation using ALL 1-ring neighbors."""
    ids = np.flatnonzero(v_mask & (p[:, 1] > y0_tol))
    if not len(ids):
        return p
    p_out = p.copy()
    tg = p_out[g]
    ng = np.cross(tg[:, 1] - tg[:, 0], tg[:, 2] - tg[:, 0])
    vn = np.zeros_like(p_out)
    nbrs = [set() for _ in range(len(p_out))]
    fans = [[] for _ in range(len(p_out))]
    for fi, t in enumerate(g):
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        vn[a] += ng[fi]
        vn[b] += ng[fi]
        vn[c] += ng[fi]
        fans[a].append(fi)
        fans[b].append(fi)
        fans[c].append(fi)
        nbrs[a].update((b, c))
        nbrs[b].update((a, c))
        nbrs[c].update((a, b))
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
    n_old_len = np.linalg.norm(ng, axis=1)

    for vid in ids:
        nb = list(nbrs[int(vid)])
        if not nb:
            continue
        delta = p_out[nb].mean(axis=0) - p_out[vid]
        nv = vn[vid]
        cand = p_out[vid] + alpha * (delta - float(delta @ nv) * nv)
        if cand[1] <= y0_tol:
            continue
        inc = fans[int(vid)]
        old_pos = p_out[vid].copy()
        p_out[vid] = cand
        it = p_out[g[inc]]
        avn = np.cross(it[:, 1] - it[:, 0], it[:, 2] - it[:, 0])
        nn = np.linalg.norm(avn, axis=1)
        no = n_old_len[inc]
        if np.all(nn > 0.18 * no) and np.all((avn * ng[inc]).sum(axis=1) > 0.40 * nn * no):
            ng[inc] = avn
            n_old_len[inc] = nn
        else:
            p_out[vid] = old_pos
    return p_out


def _compute_3d_lfs_and_curvature(x0: np.ndarray, f0: np.ndarray, h0_ref: float):
    """GPU scale-invariant smooth vertex curvature, sharp-edge mask, and ball-max opposing-wall LFS.

    ``d_ball_max`` takes the maximum finite opposing-wall thickness inside Euclidean ball
    ``r = 1.25 * h0_ref`` so sharp trailing edges of large wings remain large (zero spurious
    TE refinement), while genuinely small wings and ultra-thin tapered tips keep small
    ``d_ball_max`` across their entire span.
    """
    import torch
    from scipy.spatial import cKDTree

    t0 = x0[f0]
    ctrs0 = t0.mean(axis=1)
    cr0 = np.cross(t0[:, 1] - t0[:, 0], t0[:, 2] - t0[:, 0])
    a20 = np.linalg.norm(cr0, axis=1)
    areas0 = 0.5 * a20
    nrm0 = cr0 / np.maximum(a20[:, None], 1e-30)
    _, fa0, fb0, _ = _adjacency(f0)
    th0 = np.arccos(np.clip(np.einsum("ij,ij->i", nrm0[fa0], nrm0[fb0]), -1.0, 1.0))
    sm_e = th0 < np.radians(78.0)
    sh_e = ~sm_e
    sharp_f = np.zeros(len(f0), dtype=bool)
    sharp_f[fa0[sh_e]] = True
    sharp_f[fb0[sh_e]] = True

    el0 = np.linalg.norm(t0 - np.roll(t0, -1, axis=1), axis=2).mean(axis=1)
    l_sh = 0.5 * (el0[fa0] + el0[fb0])
    cf0 = np.zeros(len(f0), dtype=np.float64)
    np.add.at(cf0, fa0[sm_e], 0.5 * l_sh[sm_e] * th0[sm_e])
    np.add.at(cf0, fb0[sm_e], 0.5 * l_sh[sm_e] * th0[sm_e])
    va = np.zeros(len(x0), dtype=np.float64)
    vc = np.zeros(len(x0), dtype=np.float64)
    for k in range(3):
        np.add.at(va, f0[:, k], areas0 / 3.0)
        np.add.at(vc, f0[:, k], cf0 / 3.0)
    kv = vc / np.maximum(va, 1e-30)
    eu_a = np.concatenate([f0[:, 0], f0[:, 1], f0[:, 2]])
    ev_a = np.concatenate([f0[:, 1], f0[:, 2], f0[:, 0]])
    deg_v = np.maximum(np.bincount(eu_a, minlength=len(x0)), 1).astype(np.float64)
    for _ in range(2):
        acc = np.zeros_like(kv)
        np.add.at(acc, eu_a, kv[ev_a])
        kv = 0.5 * kv + 0.5 * (acc / deg_v)

    n_sub = min(5000, len(f0))
    s_ids = np.linspace(0, len(f0) - 1, n_sub, dtype=np.int64)
    dev = _preferred_mesh_device()
    with torch.no_grad():
        cst = torch.as_tensor(ctrs0[s_ids], dtype=torch.float32, device=dev)
        nst = torch.as_tensor(nrm0[s_ids], dtype=torch.float32, device=dev)
        csm = cst.clone()
        csm[:, 1] *= -1.0
        nsm = nst.clone()
        nsm[:, 1] *= -1.0
        c_all = torch.cat([cst, csm], dim=0)
        n_all = torch.cat([nst, nsm], dim=0)
        d_opp = np.full(n_sub, np.inf, dtype=np.float64)
        for si in range(0, n_sub, 1024):
            ei = min(n_sub, si + 1024)
            cb, nb = cst[si:ei], nst[si:ei]
            dp = c_all[None, :, :] - cb[:, None, :]
            ds = torch.linalg.norm(dp, dim=-1).clamp_min(1e-9)
            valid = (
                ((nb @ n_all.T) < -0.35)
                & (((dp * nb[:, None, :]).sum(dim=-1) / ds) < -0.35)
                & (((dp * n_all[None, :, :]).sum(dim=-1) / ds) > 0.35)
                & (ds > 1e-5)
            )
            d_opp[si:ei] = torch.where(valid, ds, torch.full_like(ds, 1e10)).min(dim=1).values.cpu().numpy()

        d_opp_fin = np.where(d_opp < 5.0, d_opp, 0.0)
        dt_t = torch.as_tensor(d_opp_fin, dtype=torch.float32, device=dev)
        r_ball = float(1.85 * max(h0_ref, 1e-6))
        d_ball = np.zeros(n_sub, dtype=np.float64)
        for si in range(0, n_sub, 1024):
            ei = min(n_sub, si + 1024)
            d2b = torch.cdist(cst[si:ei], cst)
            d_ball[si:ei] = torch.where(d2b < r_ball, dt_t[None, :], torch.zeros_like(d2b)).max(dim=1).values.cpu().numpy()

    d_ball = np.where(d_opp < 5.0, np.maximum(d_ball, d_opp), np.inf)
    d_opp_clean = np.where(d_opp < 5.0, d_opp, np.inf)
    tree_sub = cKDTree(ctrs0[s_ids])
    nn_idx = tree_sub.query(x0, k=1)[1]
    return kv, sharp_f, d_opp_clean[nn_idx], d_ball[nn_idx], cKDTree(x0)


def _split_and_project_conformal(
    pc,
    gc,
    edge_mid,
    new_pts,
    hint_nrm,
    proj_fn,
    y0_tol,
    sig,
    h,
    *,
    post_proj_fn=None,
    override_mask: np.ndarray | None = None,
):
    """Self-healing conformal 1-to-2/3/4 split with shared-face bank normals and SI midpoint pruning.

    Returns ``(p_out, g_out, keep_mask)`` on success (where ``keep_mask`` is a boolean mask over
    ``edge_mid.keys()``) or ``(pc, gc, None)`` if no valid non-self-intersecting split is found.
    """
    import pymeshlab as ml

    del hint_nrm
    eks = list(edge_mid.keys())
    if not eks:
        return pc, gc, None
    npa_all = np.asarray(new_pts, dtype=np.float64)
    ov_all = np.asarray(override_mask, dtype=bool) if override_mask is not None else None
    tc = pc[gc]
    cr = np.cross(tc[:, 1] - tc[:, 0], tc[:, 2] - tc[:, 0])
    a2 = np.linalg.norm(cr, axis=1)
    nf = cr / np.maximum(a2[:, None], 1e-30)
    e_faces: dict[tuple[int, int], list[int]] = {}
    for fi, t in enumerate(gc):
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        for u, v in ((a, b), (b, c), (c, a)):
            ek = (u, v) if u < v else (v, u)
            if ek in edge_mid:
                e_faces.setdefault(ek, []).append(fi)
    ehint = np.zeros((len(eks), 3), dtype=np.float64)
    is_sharp_crease = np.zeros(len(eks), dtype=bool)
    for i, ek in enumerate(eks):
        fl = e_faces.get(ek, ())
        if len(fl) == 2:
            if float(nf[fl[0]] @ nf[fl[1]]) < 0.05:
                is_sharp_crease[i] = True
            ehint[i] = cr[fl[0]] + cr[fl[1]]
        elif len(fl) == 1:
            ehint[i] = cr[fl[0]]
    p_prj_all, _ = proj_fn(npa_all, hint_nrm=ehint)
    if post_proj_fn is not None:
        p_prj_all = post_proj_fn(npa_all, p_prj_all)
    for i, ek in enumerate(eks):
        if is_sharp_crease[i] and (ov_all is None or not bool(ov_all[i])):
            p_prj_all[i] = npa_all[i]
            continue
        el_c = float(np.linalg.norm(pc[ek[1]] - pc[ek[0]]))
        disp = p_prj_all[i] - npa_all[i]
        dl = float(np.linalg.norm(disp))
        if dl > 0.25 * el_c:
            p_prj_all[i] = npa_all[i] + (0.25 * el_c / dl) * disp
        if abs(pc[ek[0], 1]) <= y0_tol and abs(pc[ek[1], 1]) <= y0_tol:
            p_prj_all[i, 1] = 0.0
        elif p_prj_all[i, 1] <= y0_tol:
            p_prj_all[i] = npa_all[i]

    keep_total = np.ones(len(eks), dtype=bool)
    for _ in range(3):
        act = np.flatnonzero(keep_total)
        if len(act) == 0:
            break
        nv_prev = len(pc)
        em_cur = {eks[int(k)]: nv_prev + idx for idx, k in enumerate(act)}
        npa = npa_all[act]
        p_lin = np.vstack([pc, npa])
        p_ext = np.vstack([pc, p_prj_all[act]])
        g_sub = _split_conformal_min_ar(gc, em_cur, p_ext)
        tl = p_lin[g_sub]
        nl = np.cross(tl[:, 1] - tl[:, 0], tl[:, 2] - tl[:, 0])
        al = np.linalg.norm(nl, axis=1)
        te = p_ext[g_sub]
        ne = np.cross(te[:, 1] - te[:, 0], te[:, 2] - te[:, 0])
        ae = np.linalg.norm(ne, axis=1)
        ar_l = _face_ar(tl)
        ar_e = _face_ar(te)
        bad_f = (ae <= 0.22 * al) | ((ne * nl).sum(axis=1) <= 0.45 * ae * al) | (ar_e > np.maximum(3.8, 1.28 * ar_l))
        _, fa_s, fb_s, _ = _adjacency(g_sub)
        nl_u = nl / np.maximum(al[:, None], 1e-30)
        ne_u = ne / np.maximum(ae[:, None], 1e-30)
        fold_e = ((nl_u[fa_s] * nl_u[fb_s]).sum(axis=1) > 0.55) & ((ne_u[fa_s] * ne_u[fb_s]).sum(axis=1) < 0.15)
        if np.any(fold_e):
            bad_f[fa_s[fold_e]] = True
            bad_f[fb_s[fold_e]] = True
        if np.any(bad_f):
            bad_v = np.unique(g_sub[bad_f])
            p_ext[bad_v[bad_v >= nv_prev]] = p_lin[bad_v[bad_v >= nv_prev]]
        p_safe, ok_rb = _rollback_self_intersections(p_ext, p_lin, g_sub)
        cand = p_safe if (ok_rb and not _has_self_intersections(p_safe, g_sub)) else p_lin
        try:
            c2, g2 = _finish_half(cand, g_sub, h)
            if len(c2) == len(cand) and topology(c2, g2)[0] == sig and not _has_self_intersections(c2, g2):
                return c2, g2, keep_total
        except ValueError:
            pass
        ms = ml.MeshSet()
        ms.add_mesh(ml.Mesh(cand, g_sub))
        ms.compute_selection_by_self_intersections_per_face()
        if int(ms.current_mesh().selected_face_number()) == 0:
            break
        si_mask = ms.current_mesh().face_selection_array().astype(bool)
        bad_v = np.zeros(len(cand), dtype=bool)
        bad_v[g_sub[si_mask].ravel()] = True
        touch_f = np.any(bad_v[g_sub], axis=1)
        bad_new = [int(v - nv_prev) for v in np.unique(g_sub[touch_f]) if v >= nv_prev]
        if not bad_new or len(bad_new) >= len(act):
            break
        keep_total[act[bad_new]] = False
    return pc, gc, None


def _feature_sets_locked(p_cur, g_cur, r_mask, cos_feat):
    eff_cos = min(float(cos_feat), math.cos(math.radians(68.0)))
    t_cur = p_cur[g_cur]
    n_cur = np.cross(t_cur[:, 1] - t_cur[:, 0], t_cur[:, 2] - t_cur[:, 0])
    n_cur /= np.maximum(np.linalg.norm(n_cur, axis=1, keepdims=True), 1e-30)
    _, fa_c, fb_c, _ = _adjacency(g_cur)
    fe: set[tuple[int, int]] = set()
    oc = np.zeros(len(p_cur), dtype=bool)
    s_m = (n_cur[fa_c] * n_cur[fb_c]).sum(axis=1) < eff_cos
    for fia, fib in zip(fa_c[s_m], fb_c[s_m]):
        sh = sorted(set(g_cur[fia]).intersection(g_cur[fib]))
        if len(sh) == 2:
            u_s, v_s = int(sh[0]), int(sh[1])
            if not (r_mask[u_s] and r_mask[v_s]):
                fe.add((u_s, v_s))
                oc[u_s] = oc[v_s] = True
    for t_i in g_cur:
        a_i, b_i, c_i = int(t_i[0]), int(t_i[1]), int(t_i[2])
        for u_i, v_i in ((a_i, b_i), (b_i, c_i), (c_i, a_i)):
            if r_mask[u_i] and r_mask[v_i]:
                fe.add((u_i, v_i) if u_i < v_i else (v_i, u_i))
    return fe, oc


def _relax_and_swap_locked(
    pc,
    gc,
    on_r,
    x0,
    f0,
    h,
    yt,
    sig,
    *,
    n_iters: int = 3,
    collapse_slivers: bool = True,
    flat_coarsen_len: float = 0.0,
    flat_protect_fn=None,
    proj_fn=None,
):
    """Crease/ridge-locked harmonic tangential relaxation, link-safe collapse, and min-AR swaps."""
    cos_feat = math.cos(math.radians(68.0))
    for d_it in range(n_iters):
        td = pc[gc]
        ngd = np.cross(td[:, 1] - td[:, 0], td[:, 2] - td[:, 0])
        nln = np.linalg.norm(ngd, axis=1)
        nd = ngd / np.maximum(nln[:, None], 1e-30)
        fe, on_c = _feature_sets_locked(pc, gc, on_r, cos_feat)

        if collapse_slivers:
            ars0 = _face_ar(td)
            e0 = np.linalg.norm(td[:, 1] - td[:, 0], axis=1)
            e1 = np.linalg.norm(td[:, 2] - td[:, 1], axis=1)
            e2 = np.linalg.norm(td[:, 0] - td[:, 2], axis=1)
            emax_f = np.maximum(np.maximum(e0, e1), e2)
            la_d = np.zeros(len(pc), dtype=np.float64)
            lc_d = np.zeros(len(pc), dtype=np.float64)
            for ue, ve in ((gc[:, 0], gc[:, 1]), (gc[:, 1], gc[:, 2]), (gc[:, 2], gc[:, 0])):
                el_d = np.linalg.norm(pc[ve] - pc[ue], axis=1)
                np.add.at(la_d, ue, el_d)
                np.add.at(la_d, ve, el_d)
                np.add.at(lc_d, ue, 1.0)
                np.add.at(lc_d, ve, 1.0)
            lb_d = la_d / np.maximum(lc_d, 1.0)
            fans_c: list[set[int]] = [set() for _ in range(len(pc))]
            r_nbrs: list[set[int]] = [set() for _ in range(len(pc))]
            for fi, ti in enumerate(gc):
                a_i, b_i, c_i = int(ti[0]), int(ti[1]), int(ti[2])
                fans_c[a_i].add(fi)
                fans_c[b_i].add(fi)
                fans_c[c_i].add(fi)
                for u_i, v_i in ((a_i, b_i), (b_i, c_i), (c_i, a_i)):
                    if on_r[u_i] and on_r[v_i]:
                        r_nbrs[u_i].add(v_i)
                        r_nbrs[v_i].add(u_i)
            prot_flat = (
                flat_protect_fn(pc, gc, on_c, on_r)
                if (flat_coarsen_len > 0.0 and d_it < 2 and flat_protect_fn is not None)
                else None
            )
            best_cand: dict[tuple[int, int], tuple[int, float, float, int, int]] = {}
            for fi, ti in enumerate(gc):
                a_i, b_i, c_i = int(ti[0]), int(ti[1]), int(ti[2])
                for u_i, v_i in ((a_i, b_i), (b_i, c_i), (c_i, a_i)):
                    ek = (u_i, v_i) if u_i < v_i else (v_i, u_i)
                    both_r = bool(on_r[u_i] and on_r[v_i])
                    if ek in fe and not both_r:
                        continue
                    el_d = float(np.linalg.norm(pc[v_i] - pc[u_i]))
                    both_y0 = (pc[u_i, 1] <= yt and pc[v_i, 1] <= yt)
                    if both_r:
                        if both_y0 or pc[u_i, 1] <= yt or pc[v_i, 1] <= yt or on_c[u_i] or on_c[v_i]:
                            continue
                        if len(r_nbrs[u_i]) != 2 or len(r_nbrs[v_i]) != 2:
                            continue
                        is_slv = (
                            ((ars0[fi] > 2.55) and (el_d < 0.48 * float(emax_f[fi])))
                            or (el_d < 0.36 * min(float(lb_d[u_i]), float(lb_d[v_i])))
                        )
                        is_flt = False
                    else:
                        is_slv = (
                            (ars0[fi] > 2.25)
                            and (not both_y0)
                            and (not (on_c[u_i] and on_c[v_i]))
                            and (
                                (el_d < 0.62 * min(float(lb_d[u_i]), float(lb_d[v_i])))
                                or ((ars0[fi] > 2.55) and (el_d < 0.48 * float(emax_f[fi])))
                            )
                        )
                        is_flt = (
                            (prot_flat is not None)
                            and (not prot_flat[u_i])
                            and (not prot_flat[v_i])
                            and (pc[u_i, 1] > yt)
                            and (pc[v_i, 1] > yt)
                            and (el_d < flat_coarsen_len)
                        )
                    if is_slv or is_flt:
                        key = (0 if is_slv else 1, -float(ars0[fi]) if is_slv else el_d, el_d, ek[0], ek[1])
                        if ek not in best_cand or key < best_cand[ek]:
                            best_cand[ek] = key
            if best_cand:
                cands = sorted(best_cand.values())
                pw = pc.copy()
                par = np.arange(len(pw), dtype=np.int64)
                frz = np.zeros(len(pw), dtype=bool)
                on_r_w = on_r.copy()
                on_fe = on_c | on_r
                for kind_c, _, _, u_i, v_i in cands:
                    if frz[u_i] or frz[v_i]:
                        continue
                    sh = fans_c[u_i] & fans_c[v_i]
                    if len(sh) != 2:
                        continue
                    comm = set(gc[list(fans_c[u_i])].flat) & set(gc[list(fans_c[v_i])].flat)
                    if comm != set(gc[list(sh)].flat):
                        continue
                    both_r = bool(on_r[u_i] and on_r[v_i])
                    if both_r:
                        tgt = 0.5 * (pw[u_i] + pw[v_i])
                        if proj_fn is not None:
                            ps_t, _ = proj_fn(tgt)
                            if ps_t[1] > yt and float(np.linalg.norm(ps_t - tgt)) < 0.20 * h:
                                tgt = ps_t
                    else:
                        u_fix = (pc[u_i, 1] <= yt) or on_fe[u_i]
                        v_fix = (pc[v_i, 1] <= yt) or on_fe[v_i]
                        if u_fix and v_fix:
                            continue
                        if u_fix:
                            tgt = pw[u_i].copy()
                        elif v_fix:
                            tgt = pw[v_i].copy()
                        else:
                            tgt = 0.5 * (pw[u_i] + pw[v_i])
                    if tgt[1] <= yt and not (pc[u_i, 1] <= yt or pc[v_i, 1] <= yt):
                        continue
                    if kind_c == 1 and proj_fn is not None:
                        pt_surf, _ = proj_fn(tgt)
                        if float(np.linalg.norm(pt_surf - tgt)) > 0.008 * h:
                            continue
                    aff = list(fans_c[u_i] ^ fans_c[v_i])
                    all_f = list(fans_c[u_i] | fans_c[v_i])
                    tt = par[gc[aff]].copy()
                    z = pw[tt]
                    z[(tt == u_i) | (tt == v_i)] = tgt
                    av = np.cross(z[:, 1] - z[:, 0], z[:, 2] - z[:, 0])
                    nn = np.linalg.norm(av, axis=1)
                    min_cos = 0.42 if kind_c == 0 else 0.75
                    if np.any(nn <= 0.20 * nln[aff]) or np.any((av * ngd[aff]).sum(axis=1) <= min_cos * nn * nln[aff]):
                        continue
                    old_mx = float(ars0[all_f].max())
                    ar_lim = max(2.62, old_mx * 0.88) if kind_c == 0 else 2.35
                    if float(_face_ar(z).max()) > ar_lim:
                        continue
                    par[v_i] = u_i
                    pw[u_i] = tgt
                    on_r_w[u_i] = bool(on_r_w[u_i] or on_r_w[v_i])
                    frz[list(comm)] = True
                if frz.any():
                    gn = par[gc]
                    gn = gn[(np.diff(np.sort(gn, axis=1), axis=1) != 0).all(axis=1)]
                    gn = gn[~np.all(pw[gn, 1] <= yt, axis=1)]
                    if len(gn) > 0:
                        uv, inv_v = np.unique(gn, return_inverse=True)
                        pw_c = pw[uv].copy()
                        gn_c = inv_v.reshape(gn.shape).astype(np.int64)
                        on_r_c = on_r_w[uv].copy()
                        try:
                            pw_c, gn_c = _finish_half(pw_c, gn_c, h)
                            if (
                                len(pw_c) == len(uv)
                                and topology(pw_c, gn_c)[0] == sig
                                and not _has_self_intersections(pw_c, gn_c)
                            ):
                                pc, gc, on_r = pw_c, gn_c, on_r_c
                                fe, on_c = _feature_sets_locked(pc, gc, on_r, cos_feat)
                        except ValueError:
                            pass

        sm_mask = ~(on_c | on_r)
        p_prev = pc.copy()
        p_rel = _harmonic_tangential_relax(pc, gc, sm_mask, alpha=0.36, y0_tol=yt)
        p_rel = _gpu_reproject_vertices_guarded(p_rel, gc, x0, f0, h, mask_v=sm_mask, outward_only=True)
        p_safe, ok_r = _rollback_self_intersections(p_rel, p_prev, gc)
        if ok_r and not _has_self_intersections(p_safe, gc):
            pc = p_safe

        td = pc[gc]
        ngd = np.cross(td[:, 1] - td[:, 0], td[:, 2] - td[:, 0])
        nd = ngd / np.maximum(np.linalg.norm(ngd, axis=1, keepdims=True), 1e-30)
        ars = _face_ar(td)
        em: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
        for fi in range(len(gc)):
            a_i, b_i, c_i = int(gc[fi, 0]), int(gc[fi, 1]), int(gc[fi, 2])
            for u_i, v_i, w_i in ((a_i, b_i, c_i), (b_i, c_i, a_i), (c_i, a_i, b_i)):
                em.setdefault((u_i, v_i) if u_i < v_i else (v_i, u_i), []).append((fi, u_i, v_i, w_i))
        swaps = []
        for ek, items in em.items():
            if len(items) != 2 or ek in fe:
                continue
            (f1, u1, v1, w1), (f2, u2, v2, w2) = items
            if not (u1 == v2 and v1 == u2) or w1 == w2:
                continue
            om = max(float(ars[f1]), float(ars[f2]))
            if om <= 1.55 or float(nd[f1] @ nd[f2]) < cos_feat:
                continue
            nt = np.array([[pc[w1], pc[u1], pc[w2]], [pc[w2], pc[v1], pc[w1]]])
            t1 = np.cross(nt[0, 1] - nt[0, 0], nt[0, 2] - nt[0, 0])
            t2 = np.cross(nt[1, 1] - nt[1, 0], nt[1, 2] - nt[1, 0])
            a1, a2f = float(np.linalg.norm(t1)), float(np.linalg.norm(t2))
            nv = ngd[f1] + ngd[f2]
            nl = float(np.linalg.norm(nv))
            if a1 > 1e-16 and a2f > 1e-16 and nl > 1e-16:
                n_avg = nv / nl
                if float(t1 @ n_avg) > 0.65 * a1 and float(t2 @ n_avg) > 0.65 * a2f:
                    na = float(_face_ar(nt).max())
                    if na < 0.96 * om:
                        swaps.append((om - na, f1, f2, u1, v1, w1, w2))
        if swaps:
            swaps.sort(reverse=True)
            gt = gc.copy()
            lck = np.zeros(len(gt), dtype=bool)
            ex = set(em.keys())
            applied = False
            for _, f1, f2, u_i, v_i, w1, w2 in swaps:
                nk = (w1, w2) if w1 < w2 else (w2, w1)
                if not lck[f1] and not lck[f2] and nk not in ex and not (pc[w1, 1] <= yt and pc[w2, 1] <= yt):
                    gt[f1] = (w1, u_i, w2)
                    gt[f2] = (w2, v_i, w1)
                    lck[f1] = lck[f2] = True
                    ex.add(nk)
                    applied = True
            if applied:
                try:
                    if topology(*_finish_half(pc, gt, h))[0] == sig and not _has_self_intersections(pc, gt):
                        gc = gt
                except ValueError:
                    pass
    return pc, gc, on_r


def _rivara_obtuse_leb_polish(
    pc,
    gc,
    on_r,
    x0,
    f0,
    h,
    yt,
    sig,
    proj_fn,
    *,
    max_faces: int,
    explicit_target: bool = False,
):
    """Full-closure Rivara longest-edge bisection strictly on obtuse high-AR triangles when p95_ar >= 2.76."""
    add_cap = round(0.31 * len(gc)) if len(gc) < 2600 else round(0.58 * len(gc))
    eff_max = (
        int(max_faces)
        if explicit_target
        else min(round(1.74 * max_faces), max(int(max_faces), len(gc) + add_cap))
    )
    for _ in range(9):
        tc = pc[gc]
        ars = _face_ar(tc)
        if len(ars) == 0 or float(np.percentile(ars, 95)) < 2.76:
            break
        e0 = np.linalg.norm(tc[:, 1] - tc[:, 0], axis=1)
        e1 = np.linalg.norm(tc[:, 2] - tc[:, 1], axis=1)
        e2 = np.linalg.norm(tc[:, 0] - tc[:, 2], axis=1)
        elen = np.stack([e0, e1, e2], axis=1)
        es = np.sort(elen, axis=1)
        is_obt = (es[:, 0] ** 2 + es[:, 1] ** 2) < 1.04 * (es[:, 2] ** 2)
        seeds = np.flatnonzero((ars > 2.55) & is_obt & (es[:, 2] > 0.04 * h))
        edge_cap = min(300, max(0, (eff_max - len(gc)) // 2))
        if len(seeds) == 0 or edge_cap < 8:
            break
        n_seed = min(len(seeds), max(12, min(76, edge_cap // 3)))
        seeds = seeds[np.argsort(-ars[seeds])][:n_seed]
        imax = np.argmax(elen, axis=1)
        epairs = ((0, 1), (1, 2), (2, 0))
        f_long = []
        for fi in range(len(gc)):
            i0, i1 = epairs[int(imax[fi])]
            u, v = int(gc[fi, i0]), int(gc[fi, i1])
            f_long.append((u, v) if u < v else (v, u))
        marked = {f_long[int(fi)] for fi in seeds}
        for _ in range(10):
            added = False
            for fi in range(len(gc)):
                a, b, c = int(gc[fi, 0]), int(gc[fi, 1]), int(gc[fi, 2])
                e_ab = (a, b) if a < b else (b, a)
                e_bc = (b, c) if b < c else (c, b)
                e_ca = (c, a) if c < a else (a, c)
                if (e_ab in marked or e_bc in marked or e_ca in marked) and (f_long[fi] not in marked):
                    marked.add(f_long[fi])
                    added = True
            if not added or len(marked) >= edge_cap:
                break
        for _ in range(3):
            pruned = False
            for fi in range(len(gc)):
                if float(ars[fi]) <= 1.85 or f_long[fi] in marked:
                    continue
                a, b, c = int(gc[fi, 0]), int(gc[fi, 1]), int(gc[fi, 2])
                for ek in (
                    (a, b) if a < b else (b, a),
                    (b, c) if b < c else (c, b),
                    (c, a) if c < a else (a, c),
                ):
                    if ek in marked:
                        marked.add(f_long[fi])
                        pruned = True
            if not pruned:
                break
        nf = np.cross(tc[:, 1] - tc[:, 0], tc[:, 2] - tc[:, 0])
        vn_c = np.zeros_like(pc)
        for k in range(3):
            np.add.at(vn_c, gc[:, k], nf)
        vn_c /= np.maximum(np.linalg.norm(vn_c, axis=1, keepdims=True), 1e-30)
        me: dict[tuple[int, int], int] = {}
        npts, nnrm, is_re = [], [], []
        for ek in sorted(marked):
            u, v = ek
            mp = 0.5 * (pc[u] + pc[v])
            if abs(pc[u, 1]) <= yt and abs(pc[v, 1]) <= yt:
                mp[1] = 0.0
            me[ek] = len(pc) + len(npts)
            npts.append(mp)
            nnrm.append(vn_c[u] + vn_c[v])
            is_re.append(bool(on_r[u] and on_r[v]))
        if not me:
            break
        is_re_b = np.asarray(is_re, dtype=bool)
        pc, gc, kept = _split_and_project_conformal(
            pc, gc, me, npts, nnrm, proj_fn, yt, sig, h, override_mask=is_re_b
        )
        if kept is None:
            break
        on_r = np.concatenate([on_r, np.asarray(is_re, dtype=bool)[kept]])
        pc, gc, on_r = _relax_and_swap_locked(
            pc, gc, on_r, x0, f0, h, yt, sig, n_iters=2, collapse_slivers=True, proj_fn=proj_fn,
        )
    return pc, gc, on_r


def _refine_thin_appendages_conformal(pc, gc, x0, f0, h, max_cap, d_ball_v, tx0, proj_fn, sig):
    """Pure conformal 1-to-4 subdivision on genuinely thin appendages (small wings / thin tips)."""
    yt = 1e-7 * h
    for _ in range(2):
        f_bud = (int(max_cap) - len(gc)) // 3
        if f_bud < 4:
            break
        tc = pc[gc]
        el_m = np.linalg.norm(tc - np.roll(tc, -1, axis=1), axis=2).max(axis=1)
        df_c = d_ball_v[tx0.query(tc.mean(axis=1), k=1)[1]]
        need_ref = (el_m > np.maximum(1.90 * df_c, 0.34 * h)) & (df_c < 0.30 * h)
        cand_f = np.flatnonzero(need_ref)
        if len(cand_f) == 0:
            break
        if len(cand_f) > f_bud:
            prio = el_m[cand_f] / np.maximum(df_c[cand_f], 1e-4 * h)
            cand_f = cand_f[np.argsort(-prio)[:f_bud]]
        nf = np.cross(tc[:, 1] - tc[:, 0], tc[:, 2] - tc[:, 0])
        vn_c = np.zeros_like(pc)
        for k in range(3):
            np.add.at(vn_c, gc[:, k], nf)
        vn_c /= np.maximum(np.linalg.norm(vn_c, axis=1, keepdims=True), 1e-30)
        me: dict[tuple[int, int], int] = {}
        new_pts = []
        new_nrm = []
        for fi in cand_f:
            a, b, c = int(gc[fi, 0]), int(gc[fi, 1]), int(gc[fi, 2])
            for u, v in ((a, b), (b, c), (c, a)):
                ek = (u, v) if u < v else (v, u)
                if ek not in me:
                    mp = 0.5 * (pc[u] + pc[v])
                    if abs(pc[u, 1]) <= yt and abs(pc[v, 1]) <= yt:
                        mp[1] = 0.0
                    me[ek] = len(pc) + len(new_pts)
                    new_pts.append(mp)
                    new_nrm.append(vn_c[u] + vn_c[v])
        pc, gc, kept_s = _split_and_project_conformal(pc, gc, me, new_pts, new_nrm, proj_fn, yt, sig, h)
        if kept_s is None:
            break
        pc, gc, _ = _relax_and_swap_locked(
            pc, gc, np.zeros(len(pc), dtype=bool), x0, f0, h, yt, sig, n_iters=2, collapse_slivers=False,
        )
    return pc, gc


def _align_and_refine_curved_ridges(
    p,
    g,
    x0,
    f0,
    h,
    goal,
    *,
    turn_deg=13.0,
    flat_coarsen_factor=1.55,
    explicit_target=False,
    sensor_data=None,
):
    """GPU-accelerated, coordinate-frame-invariant crest alignment + 1-to-4 equilateral LE star-collar.

    Call only while ``_REMESH_LOCK`` is already held (never re-acquires the lock).
    """
    import torch
    from .universal_mesher import _surface_projector

    sig = topology(p, g)[0]
    if sensor_data is None:
        kv, sharp_f, d_opp_v, d_ball_v, tx0 = _compute_3d_lfs_and_curvature(x0, f0, h)
    else:
        kv, sharp_f, d_opp_v, d_ball_v, tx0 = sensor_data

    dev = _preferred_mesh_device()
    s_min = math.sin(math.radians(float(turn_deg)))
    yt = 1e-7 * h
    proj_fn = _surface_projector(x0, f0, k_cand=24)

    with torch.no_grad():
        x0_t = torch.as_tensor(x0, dtype=torch.float32, device=dev)
        f0_t = torch.as_tensor(f0, dtype=torch.long, device=dev)
        t0 = x0_t[f0_t]
        c0 = t0.mean(dim=1)
        cr0 = torch.linalg.cross(t0[:, 1] - t0[:, 0], t0[:, 2] - t0[:, 0])
        a2 = torch.linalg.norm(cr0, dim=1)
        a0 = 0.5 * a2
        n0 = cr0 / a2.unsqueeze(1).clamp_min(1e-20)
        n09 = (n0[:, :, None] * n0[:, None, :]).reshape(-1, 9)
        ns_t = torch.as_tensor(~sharp_f, dtype=torch.bool, device=dev)
        a0_ns = torch.where(ns_t, a0, torch.zeros_like(a0))

        def eval_crest(q_np, nh_np, l_np):
            q_len = len(q_np)
            qt = torch.as_tensor(q_np, dtype=torch.float32, device=dev)
            nht = torch.as_tensor(nh_np, dtype=torch.float32, device=dev)
            lt = torch.as_tensor(l_np, dtype=torch.float32, device=dev).clamp_min(0.16 * float(h))
            rs_o = np.zeros(q_len, dtype=np.float64)
            ns_o = np.zeros((q_len, 3), dtype=np.float64)
            bv_o = np.zeros((q_len, 3), dtype=np.float64)
            ep_o = np.zeros((q_len, 3), dtype=np.float64)
            e3_o = np.zeros((q_len, 3), dtype=np.float64)
            ap_o = np.asarray(q_np, dtype=np.float64).copy()
            hap_o = np.zeros(q_len, dtype=bool)
            for s in range(0, q_len, 512):
                e = min(q_len, s + 512)
                qb, nhb, lb = qt[s:e], nht[s:e], lt[s:e]
                b_sz = e - s
                sig2 = (0.48 * lb[:, None]) ** 2
                d2 = torch.cdist(qb, c0).pow(2)
                w = torch.where(
                    d2 < (1.5 * lb[:, None]) ** 2,
                    a0_ns[None, :] * torch.exp(-d2 / (2.0 * sig2)),
                    torch.zeros_like(d2),
                )
                ws = w.sum(dim=1).clamp_min(1e-20)
                nb = (w @ n0) / ws[:, None]
                cm = (w @ c0) / ws[:, None]
                cv = ((qb - cm) * nb).sum(dim=1)
                cov = ((w @ n09) / ws[:, None]).reshape(b_sz, 3, 3) - nb[:, :, None] * nb[:, None, :]
                ev, vc = torch.linalg.eigh(cov)
                l3, l2, l1 = ev[:, 0].clamp_min(0.0), ev[:, 1].clamp_min(0.0), ev[:, 2].clamp_min(0.0)
                nn = torch.linalg.norm(nb, dim=1)
                bv = nb / nn.unsqueeze(1).clamp_min(1e-12)
                # No global axis sign flip on e3; edges compute their own shared frame.
                e3 = vc[:, :, 0]
                e1 = vc[:, :, 2]
                b_orth = torch.linalg.cross(e3, e1)
                b_orth = b_orth / torch.linalg.norm(b_orth, dim=1, keepdim=True).clamp_min(1e-12)
                bv = torch.where(((b_orth * nb).sum(dim=1, keepdim=True) >= 0.0), b_orth, -b_orth)
                ep = torch.linalg.cross(e3, bv)
                ep = ep / torch.linalg.norm(ep, dim=1, keepdim=True).clamp_min(1e-12)
                ns_idx = (d2 + torch.where((nhb @ n0.T) > 0.05, 0.0, 1e6 * float(h * h))).argmin(dim=1)
                ns = n0[ns_idx]
                anr = 1.0 - (l3 / l1.clamp_min(1e-8)).clamp(0.0, 1.0)
                has_apex = ((d2 < (1.25 * lb[:, None]) ** 2) & ns_t[None, :] & ((bv @ n0.T) > 0.72)).any(dim=1)
                sc = torch.where(
                    (cv > 0.0)
                    & (nn > 0.12)
                    & has_apex
                    & (anr > 0.55)
                    & (l2 < 0.36 * l1.clamp_min(1e-8))
                    & ((ns * bv).sum(dim=1) > -0.35),
                    torch.sqrt(l1) * anr,
                    torch.zeros_like(l1),
                )
                ci = torch.nonzero(sc > 0.22 * s_min, as_tuple=False).squeeze(1)
                ap = qb.clone()
                hp = torch.zeros(b_sz, dtype=torch.bool, device=dev)
                if len(ci) > 0:
                    qc, bc, e3c, epc, lc = qb[ci], bv[ci], e3[ci], ep[ci], lb[ci]
                    k_c = min(200, int(len(c0)))
                    _, ik = torch.topk(d2[ci], k=k_c, largest=False, dim=1)
                    nk, tk, nsk = n0[ik], t0[ik], ns_t[ik]
                    ab = (nk * bc[:, None, :]).sum(dim=-1)
                    sd_pl = ((tk - qc[:, None, None, :]) * e3c[:, None, None, :]).sum(dim=-1)
                    best_sc = torch.full((len(ci),), -1e20, device=dev)
                    best_pt = qc.clone()
                    found_pl = torch.zeros((len(ci),), dtype=torch.bool, device=dev)
                    lc_safe = lc[:, None].clamp_min(1e-6)
                    for e_a, e_b in ((0, 1), (1, 2), (2, 0)):
                        da_e, db_e = sd_pl[:, :, e_a], sd_pl[:, :, e_b]
                        cr_m = ((da_e <= 0.0) & (db_e >= 0.0)) | ((da_e >= 0.0) & (db_e <= 0.0))
                        denom_e = da_e - db_e
                        t_e = torch.where(
                            denom_e.abs() > 1e-12,
                            da_e / torch.where(denom_e.abs() > 1e-12, denom_e, torch.ones_like(denom_e)),
                            torch.full_like(da_e, 0.5),
                        ).clamp(0.0, 1.0)
                        p_int = tk[:, :, e_a, :] + t_e.unsqueeze(-1) * (tk[:, :, e_b, :] - tk[:, :, e_a, :])
                        rel = p_int - qc[:, None, :]
                        val_m = cr_m & nsk & (ab > 0.25) & ((rel * rel).sum(dim=-1) < (1.25 * lc[:, None]) ** 2)
                        sc_p = torch.where(
                            val_m,
                            (rel * bc[:, None, :]).sum(dim=-1) - 0.12 * ((rel * epc[:, None, :]).sum(dim=-1).pow(2)) / lc_safe,
                            torch.full_like(da_e, -1e20),
                        )
                        mx_sc, mx_j = sc_p.max(dim=1)
                        imp = mx_sc > best_sc
                        best_sc = torch.where(imp, mx_sc, best_sc)
                        best_pt = torch.where(imp[:, None], p_int[torch.arange(len(ci), device=dev), mx_j], best_pt)
                        found_pl |= val_m.any(dim=1)
                    ap[ci] = best_pt
                    hp[ci] = found_pl
                rs_o[s:e] = sc.cpu().numpy()
                ns_o[s:e] = ns.cpu().numpy()
                bv_o[s:e] = bv.cpu().numpy()
                ep_o[s:e] = ep.cpu().numpy()
                e3_o[s:e] = e3.cpu().numpy()
                ap_o[s:e] = ap.to(torch.float64).cpu().numpy()
                hap_o[s:e] = hp.cpu().numpy()
            return rs_o, ns_o, bv_o, ep_o, e3_o, ap_o, hap_o

        pc, gc = p.copy(), g.copy()
        tg = pc[gc]
        ng = np.cross(tg[:, 1] - tg[:, 0], tg[:, 2] - tg[:, 0])
        vn = np.zeros_like(pc)
        for k in range(3):
            np.add.at(vn, gc[:, k], ng)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
        la = np.zeros(len(pc), dtype=np.float64)
        lc = np.zeros(len(pc), dtype=np.float64)
        for ue, ve in ((gc[:, 0], gc[:, 1]), (gc[:, 1], gc[:, 2]), (gc[:, 2], gc[:, 0])):
            el = np.linalg.norm(pc[ve] - pc[ue], axis=1)
            np.add.at(la, ue, el)
            np.add.at(la, ve, el)
            np.add.at(lc, ue, 1.0)
            np.add.at(lc, ve, 1.0)
        lb = la / np.maximum(lc, 1.0)

        rs, nsv, bv, ep, e3, ap, hp = eval_crest(pc, vn, lb)
        iv_pc = tx0.query(pc, k=1)[1]
        thin_nose = d_opp_v[iv_pc] < 1.85 * np.maximum(lb, 0.45 * h)
        pos = rs[(rs > 0.25 * s_min) & thin_nose]
        on_r = np.zeros(len(pc), dtype=bool)
        if len(pos) >= 10 and float(pos.max()) > 1.50 * s_min:
            # Exclude thick fuselage barrels while keeping main and small wing leading edges.
            thr = float(np.clip(_otsu_1d(pos) * 0.92, 2.15 * s_min, 3.25 * s_min))
            cv_m = (rs >= thr) & hp & thin_nose
            # Directional crest hysteresis along e3 (closes multi-vertex gaps on swept single-wing LEs without leaking onto booms).
            e_pairs = []
            seen_ep: set[tuple[int, int]] = set()
            for ti in gc:
                for u_i, v_i in ((int(ti[0]), int(ti[1])), (int(ti[1]), int(ti[2])), (int(ti[2]), int(ti[0]))):
                    ek = (u_i, v_i) if u_i < v_i else (v_i, u_i)
                    if ek not in seen_ep:
                        seen_ep.add(ek)
                        e_pairs.append(ek)
            da0 = np.linalg.norm(ap - pc, axis=1)
            cand_low = hp & thin_nose & (rs >= 1.55 * s_min) & (bv[:, 0] < 0.15)
            e_pairs.sort(key=lambda ek: min(float(da0[ek[0]]), float(da0[ek[1]])))
            for _ in range(5):
                grow = False
                c_cur = np.flatnonzero(cv_m)
                for u_i, v_i in e_pairs:
                    if cv_m[u_i] == cv_m[v_i]:
                        continue
                    src_i, dst_i = (u_i, v_i) if cv_m[u_i] else (v_i, u_i)
                    if not cand_low[dst_i] or float(bv[src_i] @ bv[dst_i]) <= 0.88:
                        continue
                    dv = ap[dst_i] - ap[src_i]
                    dn = float(np.linalg.norm(dv))
                    if dn <= 1e-12 or abs(float(dv @ e3[src_i])) / dn <= 0.80:
                        continue
                    if len(c_cur):
                        d_all = ap[c_cur] - ap[dst_i]
                        near = np.linalg.norm(d_all, axis=1) < 1.8 * float(lb[dst_i])
                        if np.any(near) and np.any(np.abs(d_all[near] @ e3[dst_i]) < 0.62 * float(lb[dst_i])):
                            continue
                    cv_m[dst_i] = True
                    c_cur = np.flatnonzero(cv_m)
                    grow = True
                if not grow:
                    break
            c_ids = np.flatnonzero(cv_m)
            if len(c_ids):
                cv_m[c_ids[_batched_cavity_query(x0, f0, ap[c_ids], bv[c_ids], is_half=True)]] = False
            if np.any(cv_m):
                ib = cv_m.copy()
                ib[gc[np.any(cv_m[gc], axis=1)].ravel()] = True
                ib &= hp
                da = np.linalg.norm(ap - pc, axis=1)
                nb_s = [set() for _ in range(len(pc))]
                fn_s = [[] for _ in range(len(pc))]
                for fi, t in enumerate(gc):
                    a, b, c = int(t[0]), int(t[1]), int(t[2])
                    fn_s[a].append(fi)
                    fn_s[b].append(fi)
                    fn_s[c].append(fi)
                    nb_s[a].update((b, c))
                    nb_s[b].update((a, c))
                    nb_s[c].update((a, b))

                # Step A: Near-crest apex snapping.
                snap_order = np.flatnonzero(cv_m & (da < 0.38 * lb) & (pc[:, 1] > yt))
                snap_order = snap_order[np.argsort(da[snap_order] / np.maximum(lb[snap_order], 1e-12))]
                pt = pc.copy()
                ngc = ng.copy()
                cars_s = _face_ar(pt[gc])
                for vid in map(int, snap_order):
                    if ap[vid, 1] <= yt:
                        continue
                    if any(on_r[u] and abs(float((pt[u] - ap[vid]) @ e3[vid])) < 0.22 * lb[vid] for u in nb_s[vid]):
                        continue
                    op = pt[vid].copy()
                    pt[vid] = ap[vid]
                    inc = fn_s[vid]
                    it = pt[gc[inc]]
                    av = np.cross(it[:, 1] - it[:, 0], it[:, 2] - it[:, 0])
                    nnf = np.linalg.norm(av, axis=1)
                    nof = np.linalg.norm(ngc[inc], axis=1)
                    nars = _face_ar(it)
                    if (
                        np.all(nnf > 0.15 * nof)
                        and np.all((av * ngc[inc]).sum(axis=1) > 0.20 * nnf * nof)
                        and float(nars.max()) <= max(3.6, float(cars_s[inc].max()) * 1.18)
                    ):
                        ngc[inc] = av
                        cars_s[inc] = nars
                        on_r[vid] = True
                    else:
                        pt[vid] = op
                ps, ok_s = _rollback_self_intersections(pt, pc, gc)
                if ok_s and not _has_self_intersections(ps, gc):
                    for vid in np.flatnonzero(on_r):
                        if float(np.linalg.norm(ps[vid] - pc[vid])) <= 1e-10 * h:
                            on_r[vid] = False
                    pc = ps
                else:
                    on_r[:] = False

                def edge_s_shared(u: int, v: int) -> tuple[float, float]:
                    eb = ep[u] + (1.0 if float(ep[u] @ ep[v]) >= 0.0 else -1.0) * ep[v]
                    ln = float(np.linalg.norm(eb))
                    if ln < 1e-12:
                        return 0.0, 0.0
                    eu_n = eb / ln
                    return float(nsv[u] @ eu_n), float(nsv[v] @ eu_n)

                def flip_ridge_diagonals(pa, ga, or_m):
                    gw = ga.copy()
                    for _ in range(3):
                        em = {}
                        for fi in range(len(gw)):
                            a, b, c = int(gw[fi, 0]), int(gw[fi, 1]), int(gw[fi, 2])
                            for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
                                em.setdefault((u, v) if u < v else (v, u), []).append((fi, u, v, w))
                        gt = gw.copy()
                        lck = np.zeros(len(gt), dtype=bool)
                        ex = set(em.keys())
                        changed = False
                        for items in em.values():
                            if len(items) != 2:
                                continue
                            (f1, u1, v1, w1), (f2, u2, v2, w2) = items
                            if not (u1 == v2 and v1 == u2) or w1 == w2 or lck[f1] or lck[f2]:
                                continue
                            if or_m[w1] and or_m[w2] and (not or_m[u1]) and (not or_m[v1]):
                                opp_sides = False
                                if max(w1, w2) < len(bv):
                                    ep_w = np.cross(pa[w2] - pa[w1], bv[w1] + bv[w2])
                                    if float(np.linalg.norm(ep_w)) > 1e-12:
                                        mid_w = 0.5 * (pa[w1] + pa[w2])
                                        opp_sides = float((pa[u1] - mid_w) @ ep_w) * float((pa[v1] - mid_w) @ ep_w) < 0.0
                                    elif max(u1, v1) < len(ep):
                                        su, sv_e = edge_s_shared(u1, v1)
                                        opp_sides = su * sv_e < 0.0
                                elif max(u1, v1) < len(ep):
                                    su, sv_e = edge_s_shared(u1, v1)
                                    opp_sides = su * sv_e < 0.0
                                nk = (w1, w2) if w1 < w2 else (w2, w1)
                                if opp_sides and nk not in ex and not (pa[w1, 1] <= yt and pa[w2, 1] <= yt):
                                    nv = (
                                        np.cross(pa[v1] - pa[u1], pa[w1] - pa[u1])
                                        + np.cross(pa[u1] - pa[v1], pa[w2] - pa[v1])
                                    )
                                    nl = float(np.linalg.norm(nv))
                                    if nl > 1e-20:
                                        nv /= nl
                                        t1 = np.cross(pa[u1] - pa[w1], pa[w2] - pa[w1])
                                        t2 = np.cross(pa[v1] - pa[w2], pa[w1] - pa[w2])
                                        a1, a2f = float(np.linalg.norm(t1)), float(np.linalg.norm(t2))
                                        if a1 > 1e-16 and a2f > 1e-16 and float(t1 @ nv) > 0.25 * a1 and float(t2 @ nv) > 0.25 * a2f:
                                            gt[f1] = (w1, u1, w2)
                                            gt[f2] = (w2, v1, w1)
                                            lck[f1] = lck[f2] = True
                                            ex.add(nk)
                                            changed = True
                        if not changed or _has_self_intersections(pa, gt):
                            break
                        gw = gt
                    return gw

                # Step B: Batched midpoint crest evaluation on straddling non-ridge edges.
                gc = flip_ridge_diagonals(pc, gc, on_r)
                ec: dict[tuple[int, int], int] = {}
                cl, cn, clb, ck = [], [], [], []
                cand_edges_b: list[tuple[int, int]] = []
                seen_cb: set[tuple[int, int]] = set()
                for t in gc:
                    a, b, c = int(t[0]), int(t[1]), int(t[2])
                    if not (ib[a] or ib[b] or ib[c] or on_r[a] or on_r[b] or on_r[c]):
                        continue
                    for u, v in ((a, b), (b, c), (c, a)):
                        if on_r[u] or on_r[v]:
                            continue
                        ek = (u, v) if u < v else (v, u)
                        if ek in seen_cb:
                            continue
                        if not (thin_nose[ek[0]] or thin_nose[ek[1]] or ib[ek[0]] or ib[ek[1]]):
                            continue
                        seen_cb.add(ek)
                        cand_edges_b.append(ek)
                if cand_edges_b:
                    ceb_a = np.asarray(cand_edges_b, dtype=np.int64)
                    u_arr, v_arr = ceb_a[:, 0], ceb_a[:, 1]
                    mps = 0.5 * (pc[u_arr] + pc[v_arr])
                    nh_m = vn[u_arr] + vn[v_arr]
                    lb_m = 0.5 * (lb[u_arr] + lb[v_arr])
                    rs_m, _, bv_m, ep_m, _, cap_m, chp_m = eval_crest(mps, nh_m, lb_m)
                    for k_c, ek in enumerate(cand_edges_b):
                        if not chp_m[k_c] or rs_m[k_c] < 0.88 * thr:
                            continue
                        u_k, v_k = ek[0], ek[1]
                        el_k = float(np.linalg.norm(pc[v_k] - pc[u_k]))
                        if el_k < 1e-12:
                            continue
                        su_m = float((pc[u_k] - cap_m[k_c]) @ ep_m[k_c])
                        sv_m = float((pc[v_k] - cap_m[k_c]) @ ep_m[k_c])
                        if su_m * sv_m >= -1e-4 * (el_k * el_k):
                            continue
                        if float(np.linalg.norm(cap_m[k_c] - mps[k_c])) >= 0.65 * max(el_k, float(lb_m[k_c])):
                            continue
                        tc = float(np.clip(abs(su_m) / max(abs(su_m) + abs(sv_m), 1e-12), 0.20, 0.80))
                        mp = (1.0 - tc) * pc[u_k] + tc * pc[v_k]
                        if abs(pc[u_k, 1]) <= yt and abs(pc[v_k, 1]) <= yt:
                            mp[1] = 0.0
                        ec[ek] = -1
                        ck.append(ek)
                        cl.append(mp)
                        cn.append(bv_m[k_c])
                        clb.append(float(lb_m[k_c]))
                if ck:
                    cla = np.asarray(cl, dtype=np.float64)
                    cna = np.asarray(cn, dtype=np.float64)
                    clba = np.asarray(clb, dtype=np.float64)
                    _, _, _, _, _, cap, chp = eval_crest(cla, cna, clba)
                    ccv = _batched_cavity_query(x0, f0, cap, cna, is_half=True)
                    nv0 = len(pc)
                    cpj = []
                    for i, ek in enumerate(ck):
                        pn = cap[i] if (chp[i] and not ccv[i]) else cla[i]
                        el = float(np.linalg.norm(pc[ek[1]] - pc[ek[0]]))
                        if min(float(np.linalg.norm(pn - pc[ek[0]])), float(np.linalg.norm(pn - pc[ek[1]]))) < 0.22 * el:
                            pn = 0.5 * pn + 0.5 * cla[i]
                        disp = pn - cla[i]
                        dl = float(np.linalg.norm(disp))
                        mdl = max(0.85 * el, 0.85 * float(clba[i]))
                        if dl > mdl:
                            pn = cla[i] + (mdl / dl) * disp
                        if abs(pc[ek[0], 1]) <= yt and abs(pc[ek[1], 1]) <= yt:
                            pn[1] = 0.0
                        elif pn[1] <= yt:
                            pn = cla[i].copy()
                        ec[ek] = nv0 + i
                        cpj.append(pn)
                    pl = np.vstack([pc, cla])
                    pe = np.vstack([pc, np.asarray(cpj, dtype=np.float64)])
                    on_rn = np.concatenate([on_r, np.ones(len(cpj), dtype=bool)])
                    bv = np.vstack([bv, cna])
                    lb = np.concatenate([lb, clba])
                    ep = np.vstack([ep, np.zeros((len(cpj), 3), dtype=np.float64)])
                    nsv = np.vstack([nsv, np.zeros((len(cpj), 3), dtype=np.float64)])
                    gcut = _split_conformal_min_ar(gc, ec, pe)
                    tl = pl[gcut]
                    nl = np.cross(tl[:, 1] - tl[:, 0], tl[:, 2] - tl[:, 0])
                    al = np.linalg.norm(nl, axis=1)
                    tem = pe[gcut]
                    nem = np.cross(tem[:, 1] - tem[:, 0], tem[:, 2] - tem[:, 0])
                    aem = np.linalg.norm(nem, axis=1)
                    bf = (
                        (aem <= 0.20 * al)
                        | ((nem * nl).sum(axis=1) <= 0.30 * aem * al)
                        | (_face_ar(tem) > np.maximum(4.0, 1.32 * _face_ar(tl)))
                    )
                    if np.any(bf):
                        bvi = np.unique(gcut[bf])
                        pe[bvi[bvi >= nv0]] = pl[bvi[bvi >= nv0]]
                    ps, ok_c = _rollback_self_intersections(pe, pl, gcut)
                    if ok_c and not _has_self_intersections(ps, gcut):
                        pc, gc, on_r = ps, flip_ridge_diagonals(ps, gcut, on_rn), on_rn
                    elif not _has_self_intersections(pl, gcut):
                        pc, gc, on_r = pl, flip_ridge_diagonals(pl, gcut, on_rn), on_rn

                # Sub-scale ridge segment merge (el < 0.46 * min(lb[u], lb[v])) on interior deg-2 ridge chains.
                td_m = pc[gc]
                ng_m = np.cross(td_m[:, 1] - td_m[:, 0], td_m[:, 2] - td_m[:, 0])
                nlen_m = np.linalg.norm(ng_m, axis=1)
                fans_m: list[set[int]] = [set() for _ in range(len(pc))]
                r_deg = np.zeros(len(pc), dtype=np.int64)
                seen_rdeg: set[tuple[int, int]] = set()
                for fi, ti in enumerate(gc):
                    a_i, b_i, c_i = int(ti[0]), int(ti[1]), int(ti[2])
                    fans_m[a_i].add(fi)
                    fans_m[b_i].add(fi)
                    fans_m[c_i].add(fi)
                    for u_i, v_i in ((a_i, b_i), (b_i, c_i), (c_i, a_i)):
                        if on_r[u_i] and on_r[v_i]:
                            ek = (u_i, v_i) if u_i < v_i else (v_i, u_i)
                            if ek not in seen_rdeg:
                                seen_rdeg.add(ek)
                                r_deg[u_i] += 1
                                r_deg[v_i] += 1
                r_cands = []
                seen_rm: set[tuple[int, int]] = set()
                for ti in gc:
                    a_i, b_i, c_i = int(ti[0]), int(ti[1]), int(ti[2])
                    for u_i, v_i in ((a_i, b_i), (b_i, c_i), (c_i, a_i)):
                        if not (on_r[u_i] and on_r[v_i]):
                            continue
                        ek = (u_i, v_i) if u_i < v_i else (v_i, u_i)
                        if ek in seen_rm:
                            continue
                        seen_rm.add(ek)
                        if pc[u_i, 1] <= yt or pc[v_i, 1] <= yt:
                            continue
                        if r_deg[u_i] != 2 or r_deg[v_i] != 2:
                            continue
                        if max(u_i, v_i) >= len(lb):
                            continue
                        el_r = float(np.linalg.norm(pc[v_i] - pc[u_i]))
                        if el_r < 0.46 * min(float(lb[u_i]), float(lb[v_i])):
                            r_cands.append((el_r, ek[0], ek[1]))
                if r_cands:
                    r_cands.sort()
                    pw = pc.copy()
                    par = np.arange(len(pw), dtype=np.int64)
                    frz = np.zeros(len(pw), dtype=bool)
                    on_rw = on_r.copy()
                    for _, u_i, v_i in r_cands:
                        if frz[u_i] or frz[v_i]:
                            continue
                        sh = fans_m[u_i] & fans_m[v_i]
                        if len(sh) != 2:
                            continue
                        comm = set(gc[list(fans_m[u_i])].flat) & set(gc[list(fans_m[v_i])].flat)
                        if comm != set(gc[list(sh)].flat):
                            continue
                        mid_r = 0.5 * (pw[u_i] + pw[v_i])
                        nh_r = bv[u_i] + bv[v_i]
                        lb_r = 0.5 * (lb[u_i] + lb[v_i])
                        _, _, _, _, _, ap_m, hp_m = eval_crest(mid_r[None, :], nh_r[None, :], np.array([lb_r]))
                        tgt = (
                            ap_m[0]
                            if (hp_m[0] and ap_m[0, 1] > yt and float(np.linalg.norm(ap_m[0] - mid_r)) < 0.35 * lb_r)
                            else mid_r
                        )
                        aff = list(fans_m[u_i] ^ fans_m[v_i])
                        tt = par[gc[aff]].copy()
                        z = pw[tt]
                        z[(tt == u_i) | (tt == v_i)] = tgt
                        av = np.cross(z[:, 1] - z[:, 0], z[:, 2] - z[:, 0])
                        nn = np.linalg.norm(av, axis=1)
                        if np.any(nn <= 0.20 * nlen_m[aff]) or np.any((av * ng_m[aff]).sum(axis=1) <= 0.45 * nn * nlen_m[aff]):
                            continue
                        par[v_i] = u_i
                        pw[u_i] = tgt
                        on_rw[u_i] = True
                        frz[list(comm)] = True
                    if frz.any():
                        gn = par[gc]
                        gn = gn[(np.diff(np.sort(gn, axis=1), axis=1) != 0).all(axis=1)]
                        gn = gn[~np.all(pw[gn, 1] <= yt, axis=1)]
                        if len(gn) > 0:
                            uv, inv_v = np.unique(gn, return_inverse=True)
                            pw_c = pw[uv].copy()
                            gn_c = inv_v.reshape(gn.shape).astype(np.int64)
                            on_rc = on_rw[uv].copy()
                            try:
                                pw_c, gn_c = _finish_half(pw_c, gn_c, h)
                                if (
                                    len(pw_c) == len(uv)
                                    and topology(pw_c, gn_c)[0] == sig
                                    and not _has_self_intersections(pw_c, gn_c)
                                ):
                                    pc, gc, on_r = pw_c, gn_c, on_rc
                                    bv = bv[uv]
                                    lb = lb[uv]
                            except ValueError:
                                pass

                # Prune isolated on_r vertices, equalize 1D ridge-chain spacing, and relax adjacent triangles.
                rd = np.zeros(len(pc), dtype=np.int64)
                for ti in gc:
                    for u_i, v_i in ((int(ti[0]), int(ti[1])), (int(ti[1]), int(ti[2])), (int(ti[2]), int(ti[0]))):
                        if on_r[u_i] and on_r[v_i]:
                            rd[u_i] += 1
                            rd[v_i] += 1
                on_r &= (rd > 0)

                for _ in range(2):
                    r_adj: list[set[int]] = [set() for _ in range(len(pc))]
                    fans_eq: list[list[int]] = [[] for _ in range(len(pc))]
                    for fi, ti in enumerate(gc):
                        a_i, b_i, c_i = int(ti[0]), int(ti[1]), int(ti[2])
                        fans_eq[a_i].append(fi)
                        fans_eq[b_i].append(fi)
                        fans_eq[c_i].append(fi)
                        for u_i, v_i in ((a_i, b_i), (b_i, c_i), (c_i, a_i)):
                            if on_r[u_i] and on_r[v_i]:
                                r_adj[u_i].add(v_i)
                                r_adj[v_i].add(u_i)
                    eq_ids = np.array(
                        [v for v in range(len(pc)) if on_r[v] and pc[v, 1] > yt and len(r_adj[v]) == 2],
                        dtype=np.int64,
                    )
                    if len(eq_ids) == 0:
                        break
                    r_left = np.array([min(r_adj[int(v)]) for v in eq_ids], dtype=np.int64)
                    r_right = np.array([max(r_adj[int(v)]) for v in eq_ids], dtype=np.int64)
                    q_eq = 0.5 * pc[eq_ids] + 0.25 * (pc[r_left] + pc[r_right])
                    tg_e = pc[gc]
                    ng_e = np.cross(tg_e[:, 1] - tg_e[:, 0], tg_e[:, 2] - tg_e[:, 0])
                    nlen_e = np.linalg.norm(ng_e, axis=1)
                    vn_e = np.zeros_like(pc)
                    for k in range(3):
                        np.add.at(vn_e, gc[:, k], ng_e)
                    vn_e /= np.maximum(np.linalg.norm(vn_e, axis=1, keepdims=True), 1e-30)
                    lb_eq = np.array(
                        [
                            float(lb[int(v)]) if int(v) < len(lb) else float(h)
                            for v in eq_ids
                        ],
                        dtype=np.float64,
                    )
                    nh_eq = (
                        np.array([bv[int(v)] if int(v) < len(bv) else vn_e[int(v)] for v in eq_ids], dtype=np.float64)
                    )
                    _, _, _, _, _, ap_eq, hp_eq = eval_crest(q_eq, nh_eq, lb_eq)
                    cav_eq = _batched_cavity_query(x0, f0, ap_eq, nh_eq, is_half=True)
                    pt_eq = pc.copy()
                    cars_eq = _face_ar(tg_e)
                    moved_eq = False
                    for idx_e, vid in enumerate(eq_ids):
                        if not hp_eq[idx_e] or cav_eq[idx_e] or ap_eq[idx_e, 1] <= yt:
                            continue
                        cand_p = ap_eq[idx_e]
                        inc = fans_eq[int(vid)]
                        old_p = pt_eq[int(vid)].copy()
                        pt_eq[int(vid)] = cand_p
                        it = pt_eq[gc[inc]]
                        av = np.cross(it[:, 1] - it[:, 0], it[:, 2] - it[:, 0])
                        nn = np.linalg.norm(av, axis=1)
                        nars = _face_ar(it)
                        if (
                            np.all(nn > 0.20 * nlen_e[inc])
                            and np.all((av * ng_e[inc]).sum(axis=1) > 0.50 * nn * nlen_e[inc])
                            and float(nars.max()) <= max(3.4, float(cars_eq[inc].max()) * 1.08)
                        ):
                            ng_e[inc] = av
                            nlen_e[inc] = nn
                            cars_eq[inc] = nars
                            moved_eq = True
                        else:
                            pt_eq[int(vid)] = old_p
                    if moved_eq:
                        ps_eq, ok_eq = _rollback_self_intersections(pt_eq, pc, gc)
                        if ok_eq and not _has_self_intersections(ps_eq, gc):
                            pc = ps_eq
                    else:
                        break

                pc, gc, on_r = _relax_and_swap_locked(
                    pc, gc, on_r, x0, f0, h, yt, sig, n_iters=2, proj_fn=proj_fn,
                )

                # Step C: Conformal 1-to-4 Equilateral LE Star-Collar (edges with on_r[u] or on_r[v]).
                tg2 = pc[gc]
                ng2 = np.cross(tg2[:, 1] - tg2[:, 0], tg2[:, 2] - tg2[:, 0])
                vn2 = np.zeros_like(pc)
                for k in range(3):
                    np.add.at(vn2, gc[:, k], ng2)
                vn2 /= np.maximum(np.linalg.norm(vn2, axis=1, keepdims=True), 1e-30)
                la2 = np.zeros(len(pc), dtype=np.float64)
                lc2 = np.zeros(len(pc), dtype=np.float64)
                for ue, ve in ((gc[:, 0], gc[:, 1]), (gc[:, 1], gc[:, 2]), (gc[:, 2], gc[:, 0])):
                    el2 = np.linalg.norm(pc[ve] - pc[ue], axis=1)
                    np.add.at(la2, ue, el2)
                    np.add.at(la2, ve, el2)
                    np.add.at(lc2, ue, 1.0)
                    np.add.at(lc2, ve, 1.0)
                lb2 = la2 / np.maximum(lc2, 1.0)
                _, _, bv2, _, _, _, _ = eval_crest(pc, vn2, lb2)

                ce: dict[tuple[int, int], int] = {}
                npts, nnh, is_re, r_nh, r_lb = [], [], [], [], []
                for ti in gc:
                    a_i, b_i, c_i = int(ti[0]), int(ti[1]), int(ti[2])
                    for u_i, v_i in ((a_i, b_i), (b_i, c_i), (c_i, a_i)):
                        if on_r[u_i] or on_r[v_i]:
                            ek = (u_i, v_i) if u_i < v_i else (v_i, u_i)
                            if ek not in ce:
                                both_r = bool(on_r[u_i] and on_r[v_i])
                                ptc = 0.5 * (pc[u_i] + pc[v_i])
                                if abs(pc[u_i, 1]) <= yt and abs(pc[v_i, 1]) <= yt:
                                    ptc[1] = 0.0
                                ce[ek] = len(pc) + len(npts)
                                npts.append(ptc)
                                is_re.append(both_r)
                                nnh.append(vn2[u_i] + vn2[v_i] if both_r else vn2[v_i if on_r[u_i] else u_i])
                                r_nh.append(bv2[u_i] + bv2[v_i])
                                r_lb.append(0.5 * (lb2[u_i] + lb2[v_i]))
                skip_collar = bool(explicit_target and (len(gc) + 2 * len(npts) > round(1.92 * goal)))
                if npts and not skip_collar:
                    is_re_a = np.asarray(is_re, dtype=bool)
                    r_nh_a = np.asarray(r_nh, dtype=np.float64)
                    r_lb_a = np.asarray(r_lb, dtype=np.float64)

                    def _snap_ridge_midpoints(npa, p_prj):
                        if np.any(is_re_a):
                            r_ids = np.flatnonzero(is_re_a)
                            _, _, _, _, _, r_ap, r_hp = eval_crest(npa[r_ids], r_nh_a[r_ids], r_lb_a[r_ids])
                            r_cav = _batched_cavity_query(x0, f0, r_ap, r_nh_a[r_ids], is_half=True)
                            for k_i, g_i in enumerate(r_ids):
                                if r_hp[k_i] and not r_cav[k_i]:
                                    p_prj[g_i] = r_ap[k_i]
                        return p_prj

                    pc, gc, kept_cl = _split_and_project_conformal(
                        pc,
                        gc,
                        ce,
                        npts,
                        nnh,
                        proj_fn,
                        yt,
                        sig,
                        h,
                        post_proj_fn=_snap_ridge_midpoints,
                        override_mask=is_re_a,
                    )
                    if kept_cl is not None:
                        on_r = np.concatenate([on_r, is_re_a[kept_cl]])

        # Step D: Flat-zone coarsening (outside 2-ring of on_r) + locked relaxation + min-AR swaps + Rivara obtuse polish.
        eff_flat = max(float(flat_coarsen_factor), 1.0)
        fl_lim = (min(0.62 * eff_flat, 0.98) * h) if eff_flat > 1.02 else 0.0

        def _flat_protect_mask(p_a, g_a, oc_a, or_a):
            iv = tx0.query(p_a, k=1)[1]
            nr1 = or_a.copy()
            nr1[g_a[np.any(or_a[g_a], axis=1)].ravel()] = True
            nr2 = nr1.copy()
            nr2[g_a[np.any(nr1[g_a], axis=1)].ravel()] = True
            return oc_a | nr2 | (d_ball_v[iv] < 0.40 * h) | (kv[iv] * h > 0.28)

        pc, gc, on_r = _relax_and_swap_locked(
            pc,
            gc,
            on_r,
            x0,
            f0,
            h,
            yt,
            sig,
            n_iters=4,
            collapse_slivers=True,
            flat_coarsen_len=fl_lim,
            flat_protect_fn=_flat_protect_mask if fl_lim > 0.0 else None,
            proj_fn=proj_fn,
        )
        max_polish_faces = (
            min(round(1.62 * goal / (eff_flat ** 0.35)), round(1.36 * len(gc)))
            if explicit_target
            else round(1.76 * goal)
        )
        pc, gc, on_r = _rivara_obtuse_leb_polish(
            pc,
            gc,
            on_r,
            x0,
            f0,
            h,
            yt,
            sig,
            proj_fn,
            max_faces=max_polish_faces,
            explicit_target=explicit_target,
        )

    return _finish_half(pc, gc, h)


def _remesh(x, f, goal, h, *, conservative, base_target, retain_vertices=False, tlf_override=None, msd_override=None):
    import pymeshlab as ml

    coarse = np.clip(np.sqrt(base_target / goal), 1.0, 1.3) if conservative else 1.0
    tlf = float(tlf_override) if tlf_override is not None else (0.85 * coarse if conservative else 0.90)
    msd = float(msd_override) if msd_override is not None else (0.018 / coarse if conservative else 0.018)

    def _run_pass(preserve_bnd: bool, q_mul: float, q_thr: float):
        ms = ml.MeshSet()
        ms.add_mesh(ml.Mesh(x, f))
        intermediate = round(q_mul * goal)
        if len(f) > intermediate:
            ms.meshing_decimation_quadric_edge_collapse(
                targetfacenum=intermediate,
                preservetopology=True,
                preservenormal=True,
                planarquadric=True,
                planarweight=0.002 / coarse**2 if conservative else 0.0025,
                boundaryweight=50.0,
                qualitythr=q_thr,
                preserveboundary=preserve_bnd,
                optimalplacement=not retain_vertices,
                qualityweight=False,
                autoclean=True,
                selected=False,
            )
        ms.meshing_isotropic_explicit_remeshing(
            checksurfdist=True,
            reprojectflag=False,
            adaptive=False,
            selectedonly=False,
            splitflag=True,
            collapseflag=True,
            swapflag=True,
            smoothflag=not conservative,
            iterations=5,
            targetlen=ml.PureValue(tlf * h),
            featuredeg=46.0 if conservative else 44.0,
            maxsurfdist=ml.PureValue(msd * h),
        )
        out = ms.current_mesh()
        return out.vertex_matrix(), out.face_matrix().astype(np.int64)

    p_out, g_out = _run_pass(False, 2.55 if conservative else 2.35, 0.3)
    if len(f) > round((2.55 if conservative else 2.35) * goal) and _has_self_intersections(p_out, g_out):
        p_alt, g_alt = _run_pass(True, 2.80 if conservative else 2.65, 0.5)
        if not _has_self_intersections(p_alt, g_alt):
            return p_alt, g_alt
    return p_out, g_out


def _finish_half(p, g, h):
    from .universal_mesher import _compact_mesh, _flip_y0_interior_pinch_edges

    boundary = _adjacency(g)[0]
    ids = np.unique(boundary)
    if np.any(np.abs(p[ids, 1]) > 0.1 * h):
        raise ValueError("Symmetry seam displaced during surface adaptation")
    p[ids, 1] = 0.0
    if np.any(p[:, 1] < 0):
        raise ValueError("Interior surface crosses symmetry plane")
    p, g = _compact_mesh(p, g[~np.all(p[g, 1] == 0, axis=1)])
    g = _flip_y0_interior_pinch_edges(p, g, 1e-10 * h)
    return p, g


def _validate(p, g, h, signature, area, volume):
    from .universal_mesher import _check_manifold_stats

    p, g = _finish_half(p, g, h)
    stats = _check_manifold_stats(p, g, allow_y0_boundary=True)
    output_signature, labels, _ = topology(p, g)
    if not stats["watertight"] or output_signature != signature:
        raise ValueError(f"Invalid half-wall or topology change: {stats}")
    with _REMESH_LOCK:
        if _has_self_intersections(p, g):
            raise ValueError("Self-intersection in adapted half-wall")
    new_area, new_volume = _measures(p, g)
    if np.any(np.bincount(labels, weights=new_volume) <= 0):
        raise ValueError("Inverted or collapsed shell")
    ratios = np.array([new_area.sum() / area.sum(), new_volume.sum() / volume.sum()])
    if not np.all(np.abs(ratios - 1) < [0.05, 0.03]):
        raise ValueError(f"Excessive area or volume change: {ratios}")
    return p, g, stats, ratios


def _clean_needles(p, g, h, *, refined):
    """Remove sub-resolution cut-plane ears before splitting residual slivers (never snap y < 0.02*h)."""
    from .mesh_quality import compute_mesh_quality_metrics
    from .universal_mesher import _collapse_half_slivers_safe, _eliminate_obtuse_half_slivers

    p = p.copy()
    p[p[:, 1] < 0.001 * h, 1] = 0.0
    p, g = _finish_half(p, g, h)
    scale = dict(h_min_collapse=0.045 * h, y0_tol=1e-9 * h, h_base=h)
    p, g = _collapse_half_slivers_safe(p, g, **scale, ar_trigger=15.0)
    q_c1 = compute_mesh_quality_metrics(p, g)
    if q_c1["max_ar"] > 28.0 or q_c1["pct_ar_gt_15"] >= 0.20:
        p, g = _eliminate_obtuse_half_slivers(p, g, **scale, smooth_iters=0, ar_thresh=16.0)
    q_c2 = compute_mesh_quality_metrics(p, g)
    if refined and (q_c2["max_ar"] > 28.0 or q_c2["pct_ar_gt_15"] >= 0.20):
        p, g = _finish_half(p, g, h)
        p, g = _eliminate_obtuse_half_slivers(p, g, **scale, smooth_iters=0, ar_thresh=13.0)
    return p, g


def _resolve_thin_bases(p, g, h, *, cavity_faces=None):
    """Replace sub-panel blunt trailing strips by a common edge for sharp Kutta."""
    from .universal_mesher import _compact_mesh

    p = p.copy()
    cav_mask = None
    if cavity_faces is not None:
        cav_mask = np.asarray(cavity_faces, dtype=bool)
        if len(cav_mask) != len(g):
            cav_mask = None
    for _ in range(6):
        tri = p[g]
        a, b, c = tri.transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        area2 = np.linalg.norm(normal, axis=1)
        normal /= np.maximum(area2[:, None], 1e-30)
        length = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2)
        base = (normal[:, 0] > 0.65) & (area2 < 0.20 * h * length.max(1))
        if cav_mask is not None and len(cav_mask) == len(g):
            base &= ~cav_mask
        banks = np.zeros((len(p), 2), bool)
        skin_up = (normal[:, 2] > 0.65) & (~cav_mask if cav_mask is not None and len(cav_mask) == len(g) else True)
        skin_dn = (normal[:, 2] < -0.65) & (~cav_mask if cav_mask is not None and len(cav_mask) == len(g) else True)
        banks[g[skin_dn], 0] = True
        banks[g[skin_up], 1] = True
        side = banks[:, 1].astype(int) - banks[:, 0].astype(int)
        skin = skin_up | skin_dn
        bank_normal = np.zeros_like(p)
        np.add.at(bank_normal, g[skin], (normal[skin] * area2[skin, None])[:, None, :])
        bank_normal /= np.maximum(np.linalg.norm(bank_normal, axis=1, keepdims=True), 1e-30)
        if not np.any(base):
            break
        edges = np.stack([g[base], np.roll(g[base], -1, axis=1)], axis=-1).reshape(-1, 2)
        u, v = np.unique(np.sort(edges, axis=1), axis=0).T
        delta = p[u] - p[v]
        dist = np.linalg.norm(delta, axis=1)
        thickness = 0.5 * np.einsum("ij,ij->i", delta, bank_normal[u] - bank_normal[v])
        opposing = (side[u] * side[v] == -1) & (bank_normal[u, 0] + bank_normal[v, 0] > 0.05) & (thickness > 0)
        sharp = banks.all(1)
        isolated = g[base & (sharp[g].sum(1) == 2)]
        extra = np.zeros(len(p), bool)
        extra[isolated[~sharp[isolated]]] = True
        finish = ((extra[u] & sharp[v]) | (extra[v] & sharp[u])) & (dist < 0.35 * h)
        ok = (
            (opposing | finish)
            & ((p[u, 1] == 0) == (p[v, 1] == 0))
            & (dist <= 0.65 * h)
            & (np.abs(delta[:, 2]) < 0.20 * h)
        )
        if not ok.any():
            break
        fans = [set() for _ in p]
        for idx, t in enumerate(g):
            for vertex in t:
                fans[vertex].add(idx)
        parent = np.arange(len(p))
        frozen = np.zeros(len(p), bool)
        for k in np.argsort(dist, kind="stable"):
            i, j = u[k], v[k]
            if not ok[k] or frozen[i] or frozen[j]:
                continue
            shared = fans[i] & fans[j]
            if len(shared) != (1 if p[i, 1] == 0 else 2):
                continue
            common = set(g[list(fans[i])].flat) & set(g[list(fans[j])].flat)
            if common != set(g[list(shared)].flat):
                continue
            idx = list(fans[i] ^ fans[j])
            tt = parent[g[idx]]
            z = p[tt]
            mid = (p[i] + p[j]) / 2
            if finish[k]:
                mid = p[i if sharp[i] else j].copy()
            z[(tt == i) | (tt == j)] = mid
            av = np.cross(z[:, 1] - z[:, 0], z[:, 2] - z[:, 0])
            if np.any((av * normal[idx]).sum(1) <= 0.25 * np.linalg.norm(av, axis=1)):
                continue
            parent[j] = i
            frozen[[i, j]] = True
            p[i] = mid
        if not frozen.any():
            break
        g = parent[g]
        keep_f = (np.diff(np.sort(g, axis=1), axis=1) != 0).all(1)
        g = g[keep_f]
        if cav_mask is not None and len(cav_mask) == len(keep_f):
            cav_mask = cav_mask[keep_f]
        p, g = _compact_mesh(p, g)
    return p, g


def remesh_skin(
    x,
    f,
    goal,
    signature,
    *,
    base_target,
    turn_deg=13.0,
    flat_coarsen_factor=1.55,
    explicit_target=False,
):
    """Unified 3D surface mesher: LFS thin-appendage refinement + crest-line 1-to-4 LE star-collar."""
    from .mesh_quality import compute_mesh_quality_metrics
    from .universal_mesher import _surface_projector

    area, volume = _measures(x, f)
    y_max_in = float(x[:, 1].max())
    h_goal = float(np.sqrt(area.sum() / (goal * np.sqrt(3.0) / 4.0)))
    with _REMESH_LOCK:
        x0, f0, mode = _prepare(x, f, max(goal, 1800), signature)
    sensor_data = _compute_3d_lfs_and_curvature(x0, f0, h_goal)
    _, _, _, d_ball_v, tx0 = sensor_data
    proj_fn = _surface_projector(x0, f0, k_cand=24)
    eff_flat = float(1.55 if flat_coarsen_factor is None else flat_coarsen_factor)

    rejected = []
    used_method = "skin_isotropic"
    # Bounded finite ladder: compact msd=0.0165 first, tight msd=0.0085 second for ultra-thin tips, then fallbacks.
    attempts = (
        (round(0.66 * goal), False, False, True, 0.96, 0.0115),
        (round(0.86 * goal), False, False, True, 0.92, 0.0060),
        (round(0.98 * goal), False, False, True, 0.86, 0.0045),
        (goal, False, False, False, 0.88, 0.0190),
        (goal, True, True, False, None, None),
    )
    for budget, conservative, retain_vertices, conformal_le, tlf_ov, msd_ov in attempts:
        budget = max(4, int(budget))
        h = float(np.sqrt(area.sum() / (budget * np.sqrt(3.0) / 4.0)))
        try:
            with _REMESH_LOCK:
                p, g = _remesh(
                    x0,
                    f0,
                    budget,
                    h,
                    conservative=conservative,
                    base_target=base_target,
                    retain_vertices=retain_vertices,
                    tlf_override=tlf_ov,
                    msd_override=msd_ov,
                )
                p, g = _finish_half(p, g, h)
                p_up = _gpu_reproject_vertices_guarded(p, g, x0, f0, h, outward_only=True)
                p_up, ok_up = _rollback_self_intersections(p_up, p, g)
                if ok_up and not _has_self_intersections(p_up, g):
                    p = p_up
                if conformal_le:
                    if _has_self_intersections(p, g):
                        raise ValueError("Self-intersection before crest alignment")
                    p, g = _refine_thin_appendages_conformal(
                        p, g, x0, f0, h, round(1.32 * goal), d_ball_v, tx0, proj_fn, signature,
                    )
                    p, g = _align_and_refine_curved_ridges(
                        p,
                        g,
                        x0,
                        f0,
                        h,
                        goal,
                        turn_deg=turn_deg,
                        flat_coarsen_factor=eff_flat,
                        explicit_target=explicit_target,
                        sensor_data=sensor_data,
                    )
                elif not conservative:
                    p_pr = _gpu_reproject_vertices_guarded(p, g, x0, f0, h)
                    p_pr, ok_pr = _rollback_self_intersections(p_pr, p, g)
                    if ok_pr:
                        p = p_pr
            p[:, 1] = np.minimum(p[:, 1], y_max_in)
            p, g, stats, ratios = _validate(p, g, h, signature, area, volume)
            n_before = len(p)
            cav_mask = None
            if len(g) > 0:
                tri_c = p[g]
                av_c = np.cross(tri_c[:, 1] - tri_c[:, 0], tri_c[:, 2] - tri_c[:, 0])
                ar2_c = np.linalg.norm(av_c, axis=1)
                ln_c = np.linalg.norm(tri_c - np.roll(tri_c, -1, axis=1), axis=2)
                cand_base = (av_c[:, 0] / np.maximum(ar2_c, 1e-30) > 0.65) & (ar2_c < 0.20 * h * ln_c.max(1))
                if np.any(cand_base):
                    b_verts = np.zeros(len(p), dtype=bool)
                    b_verts[g[cand_base].ravel()] = True
                    q_fids = np.flatnonzero(np.any(b_verts[g], axis=1))
                    cav_mask = enclosed_cavity_face_mask(p, g, face_ids=q_fids, is_half=True)
            h_res = 0.72 * h if conformal_le else h
            try:
                p2, g2 = _resolve_thin_bases(p, g, h_res, cavity_faces=cav_mask)
                merged = n_before - len(p2)
                if merged:
                    p2[:, 1] = np.minimum(p2[:, 1], y_max_in)
                    p2, g2, stats2, ratios2 = _validate(p2, g2, h, signature, area, volume)
                    p, g, stats, ratios = p2, g2, stats2, ratios2
            except ValueError:
                merged = 0
            q_chk = compute_mesh_quality_metrics(p, g)
            if q_chk["max_ar"] > 28.0 or q_chk["pct_ar_gt_15"] >= 0.20:
                p, g = _clean_needles(p, g, h_res, refined=(budget > goal or conformal_le))
                p[:, 1] = np.minimum(p[:, 1], y_max_in)
                p, g, stats, ratios = _validate(p, g, h, signature, area, volume)
                if compute_mesh_quality_metrics(p, g)["max_ar"] > 30.0:
                    raise ValueError("Unresolved sliver in adapted skin")
            used_method = "skin_conformal_le" if conformal_le else "skin_isotropic"
            break
        except ValueError as exc:
            rejected.append(str(exc))
    else:
        raise ValueError("Adaptation failed: " + "; ".join(rejected))
    n, labels = smooth_patches(p, g)
    return p, g, dict(
        method=used_method,
        reduction=mode,
        rejected_passes=rejected,
        retained_decimation_vertices=retain_vertices,
        thin_base_contractions=merged,
        target_faces=goal,
        final_budget=budget,
        half_model=True,
        face_component_id=labels,
        n_components=n,
        declared_te_polylines=None,
        half_stats=stats,
        watertight=True,
        n_faces_half=len(g),
        n_faces_full=2 * len(g),
        h_base=float(h),
        area_ratio=float(ratios[0]),
        volume_ratio=float(ratios[1]),
    )
