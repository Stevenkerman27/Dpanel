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
    from .metric_skin import _hinges, _sample_sharp_crease_points, _triangle_shape_operator

    x_arr = np.asarray(x_u, dtype=np.float64)
    f_arr = np.asarray(f, dtype=np.int64)
    s_norm = max(float(np.ptp(x_arr, axis=0).max()), 1e-12)
    x_arr = x_arr / s_norm
    hinges = _hinges(f_arr)
    area2, _, nf, _, _, _, efg, _ = _triangle_shape_operator(x_arr, f_arr, *hinges)
    areas = 0.5 * area2
    a_tot = float(areas.sum())
    if a_tot <= 1e-30 or len(f_arr) == 0:
        return int(base_target), 1.0
    tr_half = 0.5 * (efg[:, 0] + efg[:, 2])
    disc = np.sqrt(np.maximum(0.25 * (efg[:, 0] - efg[:, 2]) ** 2 + efg[:, 1] ** 2, 0.0))
    kappa_f = np.maximum(np.abs(tr_half + disc), np.abs(tr_half - disc))

    ctrs = x_arr[f_arr].mean(axis=1)
    # Cumulative-area stratified quantile sampling eliminates index-order & clustering bias.
    n_sub = min(4000, len(f_arr))
    cum_a = np.cumsum(areas)
    q_targets = np.linspace(0.5 / n_sub, 1.0 - 0.5 / n_sub, n_sub) * a_tot
    rng_idx = np.clip(np.searchsorted(cum_a, q_targets), 0, len(f_arr) - 1)
    tree_sub = cKDTree(ctrs[rng_idx])
    k_q = min(20, n_sub)
    dists, idx_k = tree_sub.query(ctrs[rng_idx], k=k_q)
    if k_q == 1:
        dists, idx_k = dists[:, None], idx_k[:, None]
    opp = np.einsum("ij,ikj->ik", nf[rng_idx], nf[rng_idx][idx_k]) < -0.45
    disp = ctrs[rng_idx][idx_k] - ctrs[rng_idx][:, None, :]
    align = np.abs(np.einsum("ikj,ij->ik", disp, nf[rng_idx])) / np.maximum(dists, 1e-12)
    edges, interior, ia, ib = hinges
    h0 = math.sqrt(a_tot / (0.72 * float(base_target) * math.sqrt(3.0) / 4.0))
    sharp_h = np.einsum("ij,ij->i", nf[ia], nf[ib]) < -0.10
    if np.any(sharp_h):
        sp = _sample_sharp_crease_points(x_arr, edges[interior][sharp_h], 0.15 * h0)
        near_sh = cKDTree(sp).query(ctrs[rng_idx], k=1)[0] <= (0.55 * h0)
    else:
        near_sh = np.zeros(n_sub, dtype=bool)
    same_w = near_sh[:, None] & near_sh[idx_k] & (dists < 0.85 * h0)
    d_opp = np.where(opp & (align > 0.55) & (dists > 1e-6) & (~same_w), dists, np.inf).min(axis=1)

    theta_rad = math.radians(max(18.0, 2.0 * float(curvature_turn_deg)))
    h_k1 = theta_rad / np.maximum(kappa_f[rng_idx], 1e-6)
    h_lfs = np.where(np.isfinite(d_opp), np.maximum(1.05 * d_opp, 0.16 * h0), h0)
    h1 = np.minimum(h0, np.minimum(h_k1, h_lfs))
    h2 = np.minimum(h0, np.maximum(float(span_anisotropy_max) * h1, 0.48 * h0))
    raw_n = float((a_tot / n_sub) * (4.0 / math.sqrt(3.0)) * np.sum(1.0 / np.maximum(h1 * h2, 1e-18)))
    complexity = float(np.clip((raw_n / 3600.0) ** 0.45, 1.00, 1.30))
    return int(round(float(base_target) * complexity)), complexity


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

