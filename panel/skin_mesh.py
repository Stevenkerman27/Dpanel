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


def _has_self_intersections(p: np.ndarray, g: np.ndarray) -> bool:
    """Return True if ``(p, g)`` contains any self-intersecting faces (caller holds ``_REMESH_LOCK``)."""
    import pymeshlab as ml

    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(p, g))
    ms.compute_selection_by_self_intersections_per_face()
    return int(ms.current_mesh().selected_face_number()) > 0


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

    dev = _preferred_mesh_device()
    with torch.no_grad():
        bmin = torch.as_tensor(t_ref.min(axis=1), dtype=torch.float32, device=dev)
        bmax = torch.as_tensor(t_ref.max(axis=1), dtype=torch.float32, device=dev)
        cref = torch.as_tensor(t_ref.mean(axis=1), dtype=torch.float32, device=dev)
        nt = torch.as_tensor(n_ref, dtype=torch.float32, device=dev)
        cand_idx = np.empty((len(q_ids), k_top), dtype=np.int64)
        cand_ok = np.empty((len(q_ids), k_top), dtype=bool)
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
    complexity = float(np.clip((raw_n / 3600.0) ** 0.45, 1.00, 1.24))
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


def _align_and_refine_curved_ridges(p, g, x0, f0, h, budget, *, turn_deg=13.0):
    """GPU-accelerated, geometry-adaptive intrinsic crest-line zero-contour alignment.

    Detects convex high-angular-span ridges from local vertex edge-scale Gaussian normal
    covariance (Ohtake-Belyaev crest frame) with parameter-free 1D Otsu thresholding and
    GPU enclosed-cavity exclusion. Aligns triangle edges flush along the true crest via:
      1. Equilateral half-altitude snapping of near-crest vertices;
      2. Ridge-linking diagonal flips and conformal ``s = 0`` transverse-normal cuts;
      3. Stretched ridge-edge midpoint bisection (using purely local edge scale ``lb``);
      4. Sharp-crease-locked harmonic tangential relaxation, GPU AABB reprojection, and
         non-ridge min-AR Delaunay edge swaps.

    Call only while ``_REMESH_LOCK`` is already held (never re-acquires the lock).
    """
    import torch
    from .universal_mesher import _collapse_half_slivers_safe

    del budget
    try:
        base_sig = topology(p, g)[0]
        p_c, g_c = _collapse_half_slivers_safe(
            p, g, h_min_collapse=0.05 * h, y0_tol=1e-9 * h, h_base=h, ar_trigger=12.0,
        )
        p_c, g_c = _finish_half(p_c, g_c, h)
        if topology(p_c, g_c)[0] == base_sig:
            p, g = p_c, g_c
    except ValueError:
        pass

    dev = _preferred_mesh_device()
    h_half_eq = math.sqrt(3.0) / 4.0
    s_min = math.sin(math.radians(float(turn_deg)))
    yt = 1e-7 * h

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
        _, fa, fb, _ = _adjacency(f0)
        n0_cpu = n0.cpu().numpy()
        sharp_e = np.einsum("ij,ij->i", n0_cpu[fa], n0_cpu[fb]) < 0.0
        sharp_f = np.zeros(len(f0), dtype=bool)
        sharp_f[fa[sharp_e]] = True
        sharp_f[fb[sharp_e]] = True
        ns_t = torch.as_tensor(~sharp_f, dtype=torch.bool, device=dev)
        a0_ns = torch.where(ns_t, a0, torch.zeros_like(a0))

        def eval_crest(q_np, nh_np, l_np):
            q_len = len(q_np)
            qt = torch.as_tensor(q_np, dtype=torch.float32, device=dev)
            nht = torch.as_tensor(nh_np, dtype=torch.float32, device=dev)
            lt = torch.as_tensor(l_np, dtype=torch.float32, device=dev).clamp_min(0.25 * float(h))
            rs_o = np.zeros(q_len, dtype=np.float64)
            sv_o = np.zeros(q_len, dtype=np.float64)
            bv_o = np.zeros((q_len, 3), dtype=np.float64)
            ep_o = np.zeros((q_len, 3), dtype=np.float64)
            e3_o = np.zeros((q_len, 3), dtype=np.float64)
            ap_o = np.asarray(q_np, dtype=np.float64).copy()
            hap_o = np.zeros(q_len, dtype=bool)
            for s in range(0, q_len, 512):
                e = min(q_len, s + 512)
                qb, nhb, lb = qt[s:e], nht[s:e], lt[s:e]
                b_sz = e - s
                sig2 = (0.5 * lb[:, None]) ** 2
                d2 = torch.cdist(qb, c0).pow(2)
                w = torch.where(
                    d2 < (1.6 * lb[:, None]) ** 2,
                    a0_ns[None, :] * torch.exp(-d2 / (2.0 * sig2)),
                    torch.zeros_like(d2),
                )
                ws = w.sum(dim=1).clamp_min(1e-20)
                nb = (w @ n0) / ws[:, None]
                cm = (w @ c0) / ws[:, None]
                cv = ((qb - cm) * nb).sum(dim=1)
                cov = ((w @ n09) / ws[:, None]).reshape(b_sz, 3, 3) - nb[:, :, None] * nb[:, None, :]
                ev, vc = torch.linalg.eigh(cov)
                l3, l1 = ev[:, 0].clamp_min(0.0), ev[:, 2].clamp_min(0.0)
                nn = torch.linalg.norm(nb, dim=1)
                bv = nb / nn.unsqueeze(1).clamp_min(1e-12)
                e3 = vc[:, :, 0]
                fl = torch.where(
                    e3[:, 1].abs() > 0.25,
                    e3[:, 1] < 0.0,
                    torch.where(e3[:, 2].abs() > 0.25, e3[:, 2] < 0.0, e3[:, 0] < 0.0),
                )
                e3 = torch.where(fl[:, None], -e3, e3)
                ep = torch.linalg.cross(e3, bv)
                ep = ep / torch.linalg.norm(ep, dim=1, keepdim=True).clamp_min(1e-12)
                ns_idx = (d2 + torch.where((nhb @ n0.T) > -0.05, 0.0, 1e6 * float(h * h))).argmin(dim=1)
                ns = n0[ns_idx]
                sc = torch.where(
                    (cv > 0.0) & (nn > 0.10) & ((ns * bv).sum(dim=1) > -0.25),
                    torch.sqrt(l1) * (1.0 - (l3 / l1.clamp_min(1e-8)).clamp(0.0, 1.0)),
                    torch.zeros_like(l1),
                )
                ci = torch.nonzero(sc > 0.25 * s_min, as_tuple=False).squeeze(1)
                ap = qb.clone()
                hp = torch.zeros(b_sz, dtype=torch.bool, device=dev)
                if len(ci) > 0:
                    qc, bc, e3c, epc, lc = qb[ci], bv[ci], e3[ci], ep[ci], lb[ci]
                    k_c = min(160, int(len(c0)))
                    d2k, ik = torch.topk(d2[ci], k=k_c, largest=False, dim=1)
                    ck, nk, tk, nsk = c0[ik], n0[ik], t0[ik], ns_t[ik]
                    ab = (nk * bc[:, None, :]).sum(dim=-1)
                    # Exact GPU transverse-plane intersection of reference triangles with (x - qc) . e3c = 0.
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
                        r2_pl = (rel * rel).sum(dim=-1)
                        val_m = cr_m & nsk & (ab > 0.22) & (r2_pl < (1.05 * lc[:, None]) ** 2)
                        sc_p = (rel * bc[:, None, :]).sum(dim=-1) - 0.15 * ((rel * epc[:, None, :]).sum(dim=-1).pow(2)) / lc_safe
                        sc_p = torch.where(val_m, sc_p, torch.full_like(sc_p, -1e20))
                        mx_sc, mx_j = sc_p.max(dim=1)
                        imp = mx_sc > best_sc
                        best_sc = torch.where(imp, mx_sc, best_sc)
                        best_pt = torch.where(imp[:, None], p_int[torch.arange(len(ci), device=dev), mx_j], best_pt)
                        found_pl |= val_m.any(dim=1)
                    # Fallback to ray-hit only when no transverse-plane crossing edge hits.
                    sl = (
                        nsk
                        & (d2k < (0.85 * lc[:, None]) ** 2)
                        & (((ck - qc[:, None, :]) * e3c[:, None, :]).sum(dim=-1).abs() < 0.20 * lc[:, None])
                        & (ab > 0.35)
                    )
                    score_sl = (
                        ((ck - qc[:, None, :]) * bc[:, None, :]).sum(dim=-1)
                        - 0.10 * lc[:, None] * (nk * epc[:, None, :]).sum(dim=-1).abs()
                    )
                    bj = torch.where(sl, score_sl, torch.full_like(d2k, -1e20)).argmax(dim=1)
                    hs = sl.any(dim=1)
                    sa = torch.where(hs[:, None], ck[torch.arange(len(ci), device=dev), bj], qc)
                    og = sa - 0.25 * lc[:, None] * bc
                    v0k = tk[:, :, 0]
                    e1k = tk[:, :, 1] - v0k
                    e2k = tk[:, :, 2] - v0k
                    hv = torch.linalg.cross(bc[:, None, :].expand(-1, k_c, 3), e2k)
                    a_mt = (e1k * hv).sum(dim=-1)
                    ok = nsk & (a_mt.abs() > 1e-8) & (ab > 0.30)
                    inv_a = torch.where(ok, 1.0 / torch.where(ok, a_mt, torch.ones_like(a_mt)), torch.zeros_like(a_mt))
                    sr = og[:, None, :] - v0k
                    ur = inv_a * (sr * hv).sum(dim=-1)
                    qr = torch.linalg.cross(sr, e1k)
                    vr = inv_a * (bc[:, None, :] * qr).sum(dim=-1)
                    th = inv_a * (e2k * qr).sum(dim=-1) - 0.25 * lc[:, None]
                    ht = (
                        ok
                        & (ur >= -1e-3)
                        & (vr >= -1e-3)
                        & (ur + vr <= 1.002)
                        & (th >= -0.15 * lc[:, None])
                        & (th <= 0.35 * lc[:, None])
                    )
                    ah = ht.any(dim=1)
                    tb = th.gather(1, torch.where(ht, th, torch.full_like(th, -1e20)).argmax(dim=1)[:, None]).squeeze(1)
                    fb_pt = torch.where(ah[:, None], sa + tb[:, None] * bc, sa)
                    ap[ci] = torch.where(found_pl[:, None], best_pt, fb_pt)
                    hp[ci] = found_pl | hs | ah
                rs_o[s:e] = sc.cpu().numpy()
                sv_o[s:e] = (ns * ep).sum(dim=1).cpu().numpy()
                bv_o[s:e] = bv.cpu().numpy()
                ep_o[s:e] = ep.cpu().numpy()
                e3_o[s:e] = e3.cpu().numpy()
                ap_o[s:e] = ap.to(torch.float64).cpu().numpy()
                hap_o[s:e] = hp.cpu().numpy()
            return rs_o, sv_o, bv_o, ep_o, e3_o, ap_o, hap_o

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

        rs, sv, bv, ep, e3, ap, hp = eval_crest(pc, vn, lb)
        pos = rs[rs > 0.25 * s_min]
        if len(pos) < 10 or float(rs.max()) <= s_min:
            return pc, gc
        cv_m = (rs >= max(_otsu_1d(pos), s_min)) & hp
        if not np.any(cv_m):
            return pc, gc
        c_ids = np.flatnonzero(cv_m)
        cv_m[c_ids[_batched_cavity_query(x0, f0, ap[c_ids], bv[c_ids], is_half=True)]] = False
        if not np.any(cv_m):
            return pc, gc

        # Step A: Equilateral half-altitude snapping of near-crest vertices.
        ib = cv_m.copy()
        ib[gc[np.any(cv_m[gc], axis=1)].ravel()] = True
        ib &= hp
        da = np.linalg.norm(ap - pc, axis=1)
        on_r = np.zeros(len(pc), dtype=bool)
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

        snap_order = np.flatnonzero(cv_m & (da < h_half_eq * lb) & (pc[:, 1] > yt))
        snap_order = snap_order[np.argsort(da[snap_order] / np.maximum(lb[snap_order], 1e-12))]
        pt = pc.copy()
        ngc = ng.copy()
        cars_s = _face_ar(pt[gc])
        snapped_ids = []
        for vid_raw in snap_order:
            vid = int(vid_raw)
            if ap[vid, 1] <= yt:
                continue
            if any(on_r[u] and abs(float((pt[u] - ap[vid]) @ e3[vid])) < 0.30 * lb[vid] for u in nb_s[vid]):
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
                np.all(nnf > 0.18 * nof)
                and np.all((av * ngc[inc]).sum(axis=1) > 0.25 * nnf * nof)
                and float(nars.max()) <= max(3.6, float(cars_s[inc].max()) * 1.18)
            ):
                ngc[inc] = av
                cars_s[inc] = nars
                on_r[vid] = True
                snapped_ids.append(vid)
            else:
                pt[vid] = op
        ps, ok_s = _rollback_self_intersections(pt, pc, gc)
        if ok_s:
            for vid in snapped_ids:
                if float(np.linalg.norm(ps[vid] - pc[vid])) <= 1e-10 * h:
                    on_r[vid] = False
                else:
                    sv[vid] = 0.0
            pc = ps
        else:
            on_r[:] = False

        def flip_ridge_diagonals(pa, ga, or_m, sa):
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
                    if or_m[w1] and or_m[w2] and (not or_m[u1]) and (not or_m[v1]) and sa[u1] * sa[v1] < 0.0:
                        nk = (w1, w2) if w1 < w2 else (w2, w1)
                        if nk in ex:
                            continue
                        nv = np.cross(pa[v1] - pa[u1], pa[w1] - pa[u1]) + np.cross(pa[u1] - pa[v1], pa[w2] - pa[v1])
                        nl = float(np.linalg.norm(nv))
                        if nl <= 1e-20:
                            continue
                        nv /= nl
                        nt = np.array([[pa[w1], pa[u1], pa[w2]], [pa[w2], pa[v1], pa[w1]]])
                        t1 = np.cross(nt[0, 1] - nt[0, 0], nt[0, 2] - nt[0, 0])
                        t2 = np.cross(nt[1, 1] - nt[1, 0], nt[1, 2] - nt[1, 0])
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

        # Step B: Ridge-linking flips + conformal s=0 straddling edge cut.
        gc = flip_ridge_diagonals(pc, gc, on_r, sv)
        ec = {}
        cl, cn, clb, ck = [], [], [], []
        for t in gc:
            a, b, c = int(t[0]), int(t[1]), int(t[2])
            if not (cv_m[a] or cv_m[b] or cv_m[c]):
                continue
            for u, v in ((a, b), (b, c), (c, a)):
                if on_r[u] or on_r[v] or not (ib[u] and ib[v]):
                    continue
                if float(ep[u] @ ep[v]) > 0.25 and sv[u] * sv[v] < -0.04:
                    ek = (u, v) if u < v else (v, u)
                    if ek not in ec and da[ek[0]] >= 0.26 * lb[ek[0]] and da[ek[1]] >= 0.26 * lb[ek[1]]:
                        ec[ek] = -1
                        tc = float(np.clip(abs(sv[ek[0]]) / max(abs(sv[ek[0]]) + abs(sv[ek[1]]), 1e-12), 0.25, 0.75))
                        mp = (1.0 - tc) * pc[ek[0]] + tc * pc[ek[1]]
                        if abs(pc[ek[0], 1]) <= yt and abs(pc[ek[1], 1]) <= yt:
                            mp[1] = 0.0
                        ck.append(ek)
                        cl.append(mp)
                        cn.append(bv[ek[0]] + bv[ek[1]])
                        clb.append(0.5 * (lb[ek[0]] + lb[ek[1]]))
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
                if min(float(np.linalg.norm(pn - pc[ek[0]])), float(np.linalg.norm(pn - pc[ek[1]]))) < 0.24 * el:
                    pn = 0.5 * pn + 0.5 * cla[i]
                disp = pn - cla[i]
                dl = float(np.linalg.norm(disp))
                max_dl = max(0.85 * el, 0.85 * float(clba[i]))
                if dl > max_dl:
                    pn = cla[i] + (max_dl / dl) * disp
                if abs(pc[ek[0], 1]) <= yt and abs(pc[ek[1], 1]) <= yt:
                    pn[1] = 0.0
                elif pn[1] <= yt:
                    pn = cla[i].copy()
                ec[ek] = nv0 + i
                cpj.append(pn)
            pl = np.vstack([pc, cla])
            pe = np.vstack([pc, np.asarray(cpj, dtype=np.float64)])
            on_r = np.concatenate([on_r, np.ones(len(cpj), dtype=bool)])
            bv = np.vstack([bv, cna])
            lb = np.concatenate([lb, clba])
            gcut = _split_conformal_min_ar(gc, ec, pe)
            tl = pl[gcut]
            nl = np.cross(tl[:, 1] - tl[:, 0], tl[:, 2] - tl[:, 0])
            al = np.linalg.norm(nl, axis=1)
            te = pe[gcut]
            ne = np.cross(te[:, 1] - te[:, 0], te[:, 2] - te[:, 0])
            ae = np.linalg.norm(ne, axis=1)
            bad_f = (
                (ae <= 0.18 * al)
                | ((ne * nl).sum(axis=1) <= 0.28 * ae * al)
                | (_face_ar(te) > np.maximum(9.0, 1.45 * _face_ar(tl)))
            )
            if np.any(bad_f):
                bad_v = np.unique(gcut[bad_f])
                pe[bad_v] = pl[bad_v]
            ps, ok_c = _rollback_self_intersections(pe, pl, gcut)
            pc = ps if ok_c else pl
            gc = flip_ridge_diagonals(pc, gcut, on_r, np.concatenate([sv, np.zeros(len(cpj), dtype=np.float64)]))

        # Step C: 2-pass stretched ridge-edge midpoint bisection using local edge scale lb.
        ar_bisect = 5.0 / math.sqrt(3.0)
        for _ in range(2):
            hi = np.flatnonzero(_face_ar(pc[gc]) > ar_bisect)
            if not len(hi):
                break
            rm = {}
            rlin, rnh, rlb, rkeys = [], [], [], []
            for fi in hi:
                a, b, c = int(gc[fi, 0]), int(gc[fi, 1]), int(gc[fi, 2])
                els = [
                    float(np.linalg.norm(pc[b] - pc[a])),
                    float(np.linalg.norm(pc[c] - pc[b])),
                    float(np.linalg.norm(pc[a] - pc[c])),
                ]
                emx = max(els)
                for (u, v), el in zip(((a, b), (b, c), (c, a)), els):
                    lb_min = min(float(lb[u]), float(lb[v])) if max(u, v) < len(lb) else h
                    if on_r[u] and on_r[v] and el >= 0.82 * emx and el > 0.25 * lb_min:
                        ek = (u, v) if u < v else (v, u)
                        if ek not in rm:
                            rm[ek] = -1
                            mp = 0.5 * (pc[ek[0]] + pc[ek[1]])
                            if abs(pc[ek[0], 1]) <= yt and abs(pc[ek[1], 1]) <= yt:
                                mp[1] = 0.0
                            rkeys.append(ek)
                            rlin.append(mp)
                            rnh.append(bv[ek[0]] + bv[ek[1]] if max(ek) < len(bv) else np.array([-1.0, 0.0, 0.0]))
                            rlb.append(0.5 * (lb[ek[0]] + lb[ek[1]]) if max(ek) < len(lb) else h)
            if not rkeys:
                break
            rla = np.asarray(rlin, dtype=np.float64)
            rnha = np.asarray(rnh, dtype=np.float64)
            rlba = np.asarray(rlb, dtype=np.float64)
            _, _, _, _, _, rap, rhp = eval_crest(rla, rnha, rlba)
            nvo = len(pc)
            rpj = []
            for i, ek in enumerate(rkeys):
                el = float(np.linalg.norm(pc[ek[1]] - pc[ek[0]]))
                pn = (
                    rap[i]
                    if (rhp[i] and rap[i, 1] > yt and float(np.linalg.norm(rap[i] - rla[i])) < 0.35 * el)
                    else rla[i]
                )
                if abs(pc[ek[0], 1]) <= yt and abs(pc[ek[1], 1]) <= yt:
                    pn[1] = 0.0
                rm[ek] = nvo + i
                rpj.append(pn)
            pl = np.vstack([pc, rla])
            pe = np.vstack([pc, np.asarray(rpj, dtype=np.float64)])
            on_r_n = np.concatenate([on_r, np.ones(len(rpj), dtype=bool)])
            gcut = _split_conformal_min_ar(gc, rm, pe)
            tl_b = pl[gcut]
            nl_b = np.cross(tl_b[:, 1] - tl_b[:, 0], tl_b[:, 2] - tl_b[:, 0])
            al_b = np.linalg.norm(nl_b, axis=1)
            te_b = pe[gcut]
            ne_b = np.cross(te_b[:, 1] - te_b[:, 0], te_b[:, 2] - te_b[:, 0])
            ae_b = np.linalg.norm(ne_b, axis=1)
            ar_tl = _face_ar(tl_b)
            ar_te = _face_ar(te_b)
            bad_f = (
                (ae_b <= 0.18 * al_b)
                | ((ne_b * nl_b).sum(axis=1) <= 0.28 * ae_b * al_b)
                | (ar_te > np.maximum(12.0, 1.5 * ar_tl))
            )
            if np.any(bad_f):
                bad_v = np.unique(gcut[bad_f])
                bad_new = bad_v[bad_v >= nvo]
                if len(bad_new):
                    pe[bad_new] = pl[bad_new]
            ps, ok_b = _rollback_self_intersections(pe, pl, gcut)
            pc = ps if ok_b else pl
            gc = gcut
            on_r = on_r_n
            bv = np.vstack([bv, rnha])
            lb = np.concatenate([lb, rlba])

        # Step D: Sub-scale non-feature sliver collapse + crease-locked harmonic relaxation
        # + GPU AABB reprojection + non-feature min-AR Delaunay edge swaps.
        cos_feat = math.cos(math.radians(42.0))
        cur_sig = topology(pc, gc)[0]

        def _feature_sets(p_cur, g_cur, r_mask):
            t_cur = p_cur[g_cur]
            n_cur = np.cross(t_cur[:, 1] - t_cur[:, 0], t_cur[:, 2] - t_cur[:, 0])
            n_cur /= np.maximum(np.linalg.norm(n_cur, axis=1, keepdims=True), 1e-30)
            _, fa_c, fb_c, _ = _adjacency(g_cur)
            fe: set[tuple[int, int]] = set()
            oc = np.zeros(len(p_cur), dtype=bool)
            s_m = (n_cur[fa_c] * n_cur[fb_c]).sum(axis=1) < cos_feat
            for fia, fib in zip(fa_c[s_m], fb_c[s_m]):
                sh = sorted(set(g_cur[fia]).intersection(g_cur[fib]))
                if len(sh) == 2:
                    u_s, v_s = int(sh[0]), int(sh[1])
                    fe.add((u_s, v_s))
                    oc[u_s] = oc[v_s] = True
            for t_i in g_cur:
                a_i, b_i, c_i = int(t_i[0]), int(t_i[1]), int(t_i[2])
                for u_i, v_i in ((a_i, b_i), (b_i, c_i), (c_i, a_i)):
                    if r_mask[u_i] and r_mask[v_i]:
                        fe.add((u_i, v_i) if u_i < v_i else (v_i, u_i))
            return fe, oc, (r_mask | oc)

        for d_pass in range(4):
            feat_e, on_crease, on_feat = _feature_sets(pc, gc, on_r)
            if d_pass < 3:
                la_d = np.zeros(len(pc), dtype=np.float64)
                lc_d = np.zeros(len(pc), dtype=np.float64)
                for ue_d, ve_d in ((gc[:, 0], gc[:, 1]), (gc[:, 1], gc[:, 2]), (gc[:, 2], gc[:, 0])):
                    el_d = np.linalg.norm(pc[ve_d] - pc[ue_d], axis=1)
                    np.add.at(la_d, ue_d, el_d)
                    np.add.at(la_d, ve_d, el_d)
                    np.add.at(lc_d, ue_d, 1.0)
                    np.add.at(lc_d, ve_d, 1.0)
                lb_d = la_d / np.maximum(lc_d, 1.0)
                ars0 = _face_ar(pc[gc])
                fans_d: list[set[int]] = [set() for _ in range(len(pc))]
                for fi, t_i in enumerate(gc):
                    fans_d[int(t_i[0])].add(fi)
                    fans_d[int(t_i[1])].add(fi)
                    fans_d[int(t_i[2])].add(fi)
                cand_col = []
                for fi in np.flatnonzero(ars0 > 2.48):
                    a_i, b_i, c_i = int(gc[fi, 0]), int(gc[fi, 1]), int(gc[fi, 2])
                    for u_i, v_i in ((a_i, b_i), (b_i, c_i), (c_i, a_i)):
                        ek = (u_i, v_i) if u_i < v_i else (v_i, u_i)
                        if (
                            ek in feat_e
                            or (pc[u_i, 1] <= yt and pc[v_i, 1] <= yt)
                            or (on_crease[u_i] and on_crease[v_i])
                        ):
                            continue
                        el_d = float(np.linalg.norm(pc[v_i] - pc[u_i]))
                        if el_d < 0.58 * min(float(lb_d[u_i]), float(lb_d[v_i])):
                            cand_col.append((el_d, ek[0], ek[1]))
                if cand_col:
                    cand_col.sort()
                    pw = pc.copy()
                    on_r_w = on_r.copy()
                    parent = np.arange(len(pw), dtype=np.int64)
                    frozen = np.zeros(len(pw), dtype=bool)
                    t_all = pw[gc]
                    n_all = np.cross(t_all[:, 1] - t_all[:, 0], t_all[:, 2] - t_all[:, 0])
                    n_len = np.linalg.norm(n_all, axis=1)
                    for _, u_i, v_i in cand_col:
                        if frozen[u_i] or frozen[v_i]:
                            continue
                        shared = fans_d[u_i] & fans_d[v_i]
                        if len(shared) != 2:
                            continue
                        common = set(gc[list(fans_d[u_i])].flat) & set(gc[list(fans_d[v_i])].flat)
                        if common != set(gc[list(shared)].flat):
                            continue
                        u_fix = pc[u_i, 1] <= yt or on_feat[u_i]
                        v_fix = pc[v_i, 1] <= yt or on_feat[v_i]
                        if u_fix:
                            tgt = pw[u_i].copy()
                        elif v_fix:
                            tgt = pw[v_i].copy()
                        else:
                            tgt = 0.5 * (pw[u_i] + pw[v_i])
                        if tgt[1] <= yt and not (pc[u_i, 1] <= yt or pc[v_i, 1] <= yt):
                            continue
                        aff = list(fans_d[u_i] ^ fans_d[v_i])
                        tt = parent[gc[aff]].copy()
                        z = pw[tt]
                        z[(tt == u_i) | (tt == v_i)] = tgt
                        av = np.cross(z[:, 1] - z[:, 0], z[:, 2] - z[:, 0])
                        nn = np.linalg.norm(av, axis=1)
                        if (
                            np.any(nn <= 0.20 * n_len[aff])
                            or np.any((av * n_all[aff]).sum(axis=1) <= 0.45 * nn * n_len[aff])
                        ):
                            continue
                        if float(_face_ar(z).max()) > max(2.65, float(ars0[aff].max()) * 0.94):
                            continue
                        parent[v_i] = u_i
                        pw[u_i] = tgt
                        on_r_w[u_i] = bool(on_r_w[u_i] or on_r_w[v_i])
                        frozen[list(common)] = True
                    if frozen.any():
                        gn = parent[gc]
                        keep = (np.diff(np.sort(gn, axis=1), axis=1) != 0).all(axis=1)
                        gn = gn[keep]
                        gn = gn[~np.all(pw[gn, 1] <= yt, axis=1)]
                        if len(gn) > 0:
                            used_v, inv_v = np.unique(gn, return_inverse=True)
                            pw_c = pw[used_v].copy()
                            gn_c = inv_v.reshape(gn.shape).astype(np.int64)
                            on_r_c = on_r_w[used_v].copy()
                            try:
                                bnd_ids = np.unique(_adjacency(gn_c)[0])
                                if not np.any(np.abs(pw_c[bnd_ids, 1]) > 0.1 * h):
                                    pw_c[bnd_ids, 1] = 0.0
                                    if (
                                        not np.any(pw_c[:, 1] < 0.0)
                                        and topology(pw_c, gn_c)[0] == cur_sig
                                        and not _has_self_intersections(pw_c, gn_c)
                                    ):
                                        pc, gc, on_r = pw_c, gn_c, on_r_c
                                        feat_e, on_crease, on_feat = _feature_sets(pc, gc, on_r)
                            except ValueError:
                                pass

            sm = ~on_crease
            p_prev = pc.copy()
            p_rel = _harmonic_tangential_relax(pc, gc, sm, alpha=0.35, y0_tol=yt)
            p_rel = _gpu_reproject_vertices_guarded(p_rel, gc, x0, f0, h, mask_v=sm, outward_only=True)
            ps, ok_m = _rollback_self_intersections(p_rel, p_prev, gc)
            if ok_m:
                pc = ps

            tc = pc[gc]
            ngc = np.cross(tc[:, 1] - tc[:, 0], tc[:, 2] - tc[:, 0])
            nrc = ngc / np.maximum(np.linalg.norm(ngc, axis=1, keepdims=True), 1e-30)
            ars = _face_ar(tc)
            em = {}
            for fi in range(len(gc)):
                a, b, c = int(gc[fi, 0]), int(gc[fi, 1]), int(gc[fi, 2])
                for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
                    em.setdefault((u, v) if u < v else (v, u), []).append((fi, u, v, w))
            swaps = []
            for ek, items in em.items():
                if len(items) != 2 or ek in feat_e:
                    continue
                (f1, u1, v1, w1), (f2, u2, v2, w2) = items
                if not (u1 == v2 and v1 == u2) or w1 == w2:
                    continue
                om = max(float(ars[f1]), float(ars[f2]))
                if om <= 1.85 or float(nrc[f1] @ nrc[f2]) < cos_feat:
                    continue
                nt = np.array([[pc[w1], pc[u1], pc[w2]], [pc[w2], pc[v1], pc[w1]]])
                t1 = np.cross(nt[0, 1] - nt[0, 0], nt[0, 2] - nt[0, 0])
                t2 = np.cross(nt[1, 1] - nt[1, 0], nt[1, 2] - nt[1, 0])
                a1, a2f = float(np.linalg.norm(t1)), float(np.linalg.norm(t2))
                nv = ngc[f1] + ngc[f2]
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
                for _, f1, f2, u, v, w1, w2 in swaps:
                    nk = (w1, w2) if w1 < w2 else (w2, w1)
                    if not lck[f1] and not lck[f2] and nk not in ex:
                        gt[f1] = (w1, u, w2)
                        gt[f2] = (w2, v, w1)
                        lck[f1] = lck[f2] = True
                        ex.add(nk)
                        applied = True
                if applied and not _has_self_intersections(pc, gt):
                    gc = gt

    return _finish_half(pc, gc, h)


def _remesh(x, f, goal, h, *, conservative, base_target, retain_vertices=False):
    import pymeshlab as ml

    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(x, f))
    # At coarse budgets reserve shape fidelity over planar regularity. Scale
    # with the requested relative edge length, not a body name or chord.
    coarse = np.clip(np.sqrt(base_target / goal), 1., 1.3) if conservative else 1.
    intermediate = round((2.55 if conservative else 2.25) * goal)
    if len(f) > intermediate:
        ms.meshing_decimation_quadric_edge_collapse(
            targetfacenum=intermediate, preservetopology=True, preservenormal=True,
            planarquadric=True, planarweight=.002 / coarse**2 if conservative else .0025, boundaryweight=50.,
            qualitythr=.3, preserveboundary=False, optimalplacement=not retain_vertices,
            qualityweight=False, autoclean=True, selected=False)
    # Nearest-surface reprojection can jump to the opposite side of a
    # thin wing. Keep the surface-distance check during local operations.
    ms.meshing_isotropic_explicit_remeshing(
        checksurfdist=True, reprojectflag=False, adaptive=False, selectedonly=False,
        splitflag=True, collapseflag=True, swapflag=True, smoothflag=not conservative,
        iterations=5, targetlen=ml.PureValue((.85 * coarse if conservative else .88) * h),
        featuredeg=46. if conservative else 44.,
        maxsurfdist=ml.PureValue((.018 / coarse if conservative else .019) * h))
    out = ms.current_mesh()
    return out.vertex_matrix(), out.face_matrix().astype(np.int64)


def _finish_half(p, g, h):
    from .universal_mesher import _compact_mesh, _flip_y0_interior_pinch_edges

    boundary = _adjacency(g)[0]
    ids = np.unique(boundary)
    if np.any(np.abs(p[ids, 1]) > .1 * h):
        raise ValueError("Symmetry seam displaced during surface adaptation")
    p[ids, 1] = 0.
    if np.any(p[:, 1] < 0):
        raise ValueError("Interior surface crosses symmetry plane")
    # Simplification can leave ears bounded by three points on the seam.
    p, g = _compact_mesh(p, g[~np.all(p[g, 1] == 0, axis=1)])
    g = _flip_y0_interior_pinch_edges(p, g, 1e-10 * h)
    return p, g


def _validate(p, g, h, signature, area, volume):
    import pymeshlab as ml
    from .universal_mesher import _check_manifold_stats

    p, g = _finish_half(p, g, h)
    stats = _check_manifold_stats(p, g, allow_y0_boundary=True)
    output_signature, labels, _ = topology(p, g)
    if not stats["watertight"] or output_signature != signature:
        raise ValueError(f"Invalid half-wall or topology change: {stats}")
    with _REMESH_LOCK:
        check = ml.MeshSet()
        check.add_mesh(ml.Mesh(p, g))
        check.compute_selection_by_self_intersections_per_face()
        if check.current_mesh().selected_face_number():
            raise ValueError("Self-intersection in adapted half-wall")
    new_area, new_volume = _measures(p, g)
    if np.any(np.bincount(labels, weights=new_volume) <= 0):
        raise ValueError("Inverted or collapsed shell")
    ratios = np.array([new_area.sum()/area.sum(), new_volume.sum()/volume.sum()])
    # The volume of thin appendages can shrink before a change in span
    # becomes obvious. Apply the same limits to both attempts.
    if not np.all(np.abs(ratios - 1) < [.05, .03]):
        raise ValueError(f"Excessive area or volume change: {ratios}")
    return p, g, stats, ratios


def _clean_needles(p, g, h, *, refined):
    """Remove sub-resolution cut-plane ears before splitting any residual slivers."""
    from .mesh_quality import compute_mesh_quality_metrics
    from .universal_mesher import _collapse_half_slivers_safe, _eliminate_obtuse_half_slivers

    p = p.copy()
    p[p[:, 1] < .001 * h, 1] = 0.
    p, g = _finish_half(p, g, h)
    scale = dict(h_min_collapse=.05 * h, y0_tol=1e-9 * h, h_base=h)
    p, g = _collapse_half_slivers_safe(p, g, **scale, ar_trigger=15.)
    q_c1 = compute_mesh_quality_metrics(p, g)
    if q_c1["max_ar"] > 30. or q_c1["pct_ar_gt_15"] >= 0.20:
        p, g = _eliminate_obtuse_half_slivers(p, g, **scale, smooth_iters=0, ar_thresh=18.)
    # On the final, finer pass only, resolve remaining sub-cell boundary
    # triangles. Reject any resulting change in open loops or volume below.
    q_c2 = compute_mesh_quality_metrics(p, g)
    if refined and (q_c2["max_ar"] > 30. or q_c2["pct_ar_gt_15"] >= 0.20):
        p[p[:, 1] < .02 * h, 1] = 0.
        p, g = _finish_half(p, g, h)
        p, g = _eliminate_obtuse_half_slivers(
            p, g, h_min_collapse=.06*h, y0_tol=1e-9*h, h_base=h, smooth_iters=0, ar_thresh=14.)
    return p, g


def _resolve_thin_bases(p, g, h, *, cavity_faces=None):
    """Replace sub-panel blunt trailing strips by a common edge for sharp Kutta.

    Only contract existing edges between opposing banks on a thin downstream
    face. Never weld by proximity (separate wings and slots may be closer).
    Test topology and orientation locally, then validate the whole skin.
    """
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
        normal = np.cross(b-a, c-a)
        area2 = np.linalg.norm(normal, axis=1)
        normal /= np.maximum(area2[:, None], 1e-30)
        length = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2)
        # The altitude bounds the resolved width of the downstream strip.
        base = (normal[:, 0] > .65) & (area2 < .20*h*length.max(1))
        if cav_mask is not None and len(cav_mask) == len(g):
            base &= ~cav_mask
        banks = np.zeros((len(p), 2), bool)
        skin_up = (normal[:, 2] > .65) & (~cav_mask if cav_mask is not None and len(cav_mask) == len(g) else True)
        skin_dn = (normal[:, 2] < -.65) & (~cav_mask if cav_mask is not None and len(cav_mask) == len(g) else True)
        banks[g[skin_dn], 0] = True
        banks[g[skin_up], 1] = True
        side = banks[:, 1].astype(int) - banks[:, 0].astype(int)
        # Area-weighted skin normals must converge downstream. In particular,
        # a thin rim on a hollow body can have opposing but parallel banks.
        skin = skin_up | skin_dn
        bank_normal = np.zeros_like(p)
        np.add.at(bank_normal, g[skin], (normal[skin]*area2[skin, None])[:, None, :])
        bank_normal /= np.maximum(np.linalg.norm(bank_normal, axis=1, keepdims=True), 1e-30)
        if not np.any(base):
            break
        edges = np.stack([g[base], np.roll(g[base], -1, axis=1)], axis=-1).reshape(-1, 2)
        u, v = np.unique(np.sort(edges, axis=1), axis=0).T
        # Preserve the open cut. Bound spanwise drift on staggered strips,
        # and reject diagonals across a resolved base or a thick end cap.
        delta = p[u] - p[v]
        dist = np.linalg.norm(delta, axis=1)
        thickness = .5*np.einsum("ij,ij->i", delta, bank_normal[u]-bank_normal[v])
        opposing = ((side[u]*side[v] == -1) & (bank_normal[u, 0]+bank_normal[v, 0] > .05)
                    & (thickness > 0))
        # An isolated last triangle has a single extra bank vertex between
        # two already sharp stations. Retain the sharp edge, not a mid-point.
        sharp = banks.all(1)
        isolated = g[base & (sharp[g].sum(1) == 2)]
        extra = np.zeros(len(p), bool)
        extra[isolated[~sharp[isolated]]] = True
        finish = ((extra[u] & sharp[v]) | (extra[v] & sharp[u])) & (dist < .35*h)
        ok = ((opposing | finish) & ((p[u, 1] == 0) == (p[v, 1] == 0))
              & (dist <= .65*h) & (np.abs(delta[:, 2]) < .20*h))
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
            mid = (p[i]+p[j])/2
            if finish[k]:
                mid = p[i if sharp[i] else j].copy()
            z[(tt == i) | (tt == j)] = mid
            av = np.cross(z[:, 1]-z[:, 0], z[:, 2]-z[:, 0])
            if np.any((av*normal[idx]).sum(1) <= .25*np.linalg.norm(av, axis=1)):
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


def remesh_skin(x, f, goal, signature, *, base_target, turn_deg=13.0, flat_coarsen_factor=None):
    """Adapt the actual wall with GPU crest-line leading-edge alignment and safe fallbacks."""
    from .mesh_quality import compute_mesh_quality_metrics

    area, volume = _measures(x, f)
    with _REMESH_LOCK:
        x0, f0, mode = _prepare(x, f, goal, signature)
    rejected = []
    used_method = "skin_isotropic"
    # Bounded finite fallback ladder (zero risk of unbounded escalation).
    attempts = (
        (goal, False, False, True),
        (round(1.18 * goal), False, False, True),
        (goal, True, False, goal >= 1000),
        (goal, False, False, False),
        (goal, True, False, False),
        (goal, True, True, False),
    )
    for budget, conservative, retain_vertices, conformal_le in attempts:
        h = np.sqrt(area.sum() / (budget * np.sqrt(3.) / 4))
        try:
            with _REMESH_LOCK:
                p, g = _remesh(x0, f0, budget, h, conservative=conservative, base_target=base_target,
                               retain_vertices=retain_vertices)
                p, g = _finish_half(p, g, h)
                p_up = _gpu_reproject_vertices_guarded(p, g, x0, f0, h, outward_only=True)
                p_up, ok_up = _rollback_self_intersections(p_up, p, g)
                if ok_up:
                    p = p_up
                if conformal_le:
                    if _has_self_intersections(p, g):
                        raise ValueError("Self-intersection before crest alignment")
                    p, g = _align_and_refine_curved_ridges(p, g, x0, f0, h, budget, turn_deg=turn_deg)
                elif not conservative:
                    p_pr = _gpu_reproject_vertices_guarded(p, g, x0, f0, h)
                    p_pr, ok_pr = _rollback_self_intersections(p_pr, p, g)
                    if ok_pr:
                        p = p_pr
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
            h_res = 0.80 * h if conformal_le else h
            p, g = _resolve_thin_bases(p, g, h_res, cavity_faces=cav_mask)
            merged = n_before - len(p)
            if merged:
                p, g, stats, ratios = _validate(p, g, h, signature, area, volume)
            q_chk = compute_mesh_quality_metrics(p, g)
            if q_chk["max_ar"] > 30. or q_chk["pct_ar_gt_15"] >= 0.20:
                p, g = _clean_needles(p, g, h_res, refined=(budget > goal or conformal_le))
                p, g, stats, ratios = _validate(p, g, h, signature, area, volume)
                if compute_mesh_quality_metrics(p, g)["max_ar"] > 30.:
                    raise ValueError("Unresolved sliver in adapted skin")
            used_method = "skin_conformal_le" if conformal_le else "skin_isotropic"
            break
        except ValueError as exc:
            rejected.append(str(exc))
    else:
        raise ValueError("Adaptation failed: " + "; ".join(rejected))
    n, labels = smooth_patches(p, g)
    return p, g, dict(method=used_method, reduction=mode, rejected_passes=rejected,
                      retained_decimation_vertices=retain_vertices,
                      thin_base_contractions=merged,
                      target_faces=goal, final_budget=budget, half_model=True, face_component_id=labels,
                      n_components=n, declared_te_polylines=None, half_stats=stats, watertight=True, n_faces_half=len(g),
                      n_faces_full=2*len(g), h_base=float(h), area_ratio=float(ratios[0]),
                      volume_ratio=float(ratios[1]))
