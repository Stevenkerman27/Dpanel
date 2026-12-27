"""Production DPanel coarsening. The sole geometric input is the exposed triangular skin."""
from __future__ import annotations

import threading

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# Both native backends have shared process state. Use processes for parallel jobs.
_REMESH_LOCK = threading.Lock()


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
    # Opposite traversals of a cut edge can differ by a few ulps.
    on_cut = vertices[:, 1] == 0
    vertices[on_cut] = np.round(vertices[on_cut], decimals=11)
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


def enclosed_cavity_face_mask(
    x: np.ndarray,
    f: np.ndarray,
    *,
    face_ids: np.ndarray | list[int] | set[int] | None = None,
    is_half: bool = True,
    full_sky_thresh: float = 0.28,
    up_sky_thresh: float = 0.24,
) -> np.ndarray:
    """Pure-geometry detector for faces lining an enclosed internal duct or nozzle interior.

    Casts outward-hemisphere rays from each queried face centroid against the full
    (mirrored when ``is_half=True``) wall triangulation. External wings, tails,
    biplanes, struts, and outer fuselage skins see open sky along both the full
    outward hemisphere and the transverse/upstream hemisphere, whereas internal
    flow-through engine ducts and annular exhaust nozzle inner lips are enclosed
    by surrounding duct walls (``sky_full < 0.28`` or ``sky_up < 0.24``).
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

    t_pos = x_arr[f_arr]
    if is_half:
        t_neg = (x_arr * np.array([1.0, -1.0, 1.0]))[f_arr[:, ::-1]]
        tris = np.vstack((t_pos, t_neg))
    else:
        tris = t_pos

    v0 = tris[:, 0]
    e1 = tris[:, 1] - v0
    e2 = tris[:, 2] - v0
    bmin = tris.min(axis=1)
    bmax = tris.max(axis=1)
    scale = max(float(np.ptp(x_arr, axis=0).max()), 1e-6)
    eps = 1e-4 * scale
    t_min = 2.0 * eps
    t_max = 4.0 * scale

    ctrs = t_pos[q_ids].mean(axis=1)
    cr = np.cross(t_pos[q_ids, 1] - t_pos[q_ids, 0], t_pos[q_ids, 2] - t_pos[q_ids, 0])
    norm = np.linalg.norm(cr, axis=1)
    nrms = cr / np.maximum(norm[:, None], 1e-30)
    dirs_all = _SPHERE_DIRS_72
    n_all_tris = len(tris)
    tri_idx = np.arange(n_all_tris, dtype=np.int64)

    for k, fi in enumerate(q_ids):
        if norm[k] <= 1e-30:
            continue
        n = nrms[k]
        dots = dirs_all @ n
        m_full = dots > 0.20
        if not np.any(m_full):
            continue
        dirs_f = dirs_all[m_full]
        m_up = m_full & (dirs_all[:, 0] <= 0.02)
        orig = ctrs[k] + eps * n

        # Vectorized AABB + Moller-Trumbore test per ray (zero external deps, deterministic).
        hits = np.zeros(len(dirs_f), dtype=bool)
        for ri, d in enumerate(dirs_f):
            inv_d = np.where(np.abs(d) > 1e-12, 1.0 / np.where(np.abs(d) > 1e-12, d, 1.0), 1e12)
            ta = (bmin - orig) * inv_d
            tb = (bmax - orig) * inv_d
            tmin_b = np.maximum(np.minimum(ta, tb).max(axis=1), t_min)
            tmax_b = np.minimum(np.maximum(ta, tb).min(axis=1), t_max)
            cand = np.flatnonzero((tmax_b >= tmin_b) & (tri_idx != int(fi)))
            if not len(cand):
                continue
            e1c = e1[cand]
            e2c = e2[cand]
            v0c = v0[cand]
            h = np.cross(d[None, :], e2c)
            a = np.einsum("ij,ij->i", e1c, h)
            ok = np.abs(a) > 1e-10
            if not np.any(ok):
                continue
            f_inv = 1.0 / a[ok]
            s = orig - v0c[ok]
            u = f_inv * np.einsum("ij,ij->i", s, h[ok])
            ok2 = (u >= 0.0) & (u <= 1.0)
            if not np.any(ok2):
                continue
            q = np.cross(s[ok2], e1c[ok][ok2])
            v = f_inv[ok2] * (q @ d)
            t_hit = f_inv[ok2] * np.einsum("ij,ij->i", e2c[ok][ok2], q)
            if np.any((v >= 0.0) & (u[ok2] + v <= 1.0) & (t_hit >= t_min)):
                hits[ri] = True

        sky_full = float(np.mean(~hits))
        if np.any(m_up):
            up_sel = dirs_all[m_full, 0] <= 0.02
            sky_up = float(np.mean(~hits[up_sel]))
        else:
            sky_up = sky_full
        if sky_full < float(full_sky_thresh) or sky_up < float(up_sky_thresh):
            mask[int(fi)] = True
    return mask


def _prepare(x, f, goal, signature):
    mode = "direct"
    ref_target = max(18 * goal, 24000)
    if len(f) > max(24 * goal, 28000):
        import fast_simplification as fs
        coarse_x, coarse_f = fs.simplify(x, f, target_count=ref_target, agg=4)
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


def _project_vertices_guarded(p, g, t_ref, n_ref, tree_ref, h, *, mask_v=None):
    """Normal-aware projection onto reference skin; accepts only moves preserving face orientation."""
    p_out = p.copy()
    tg = p_out[g]
    ng = np.cross(tg[:, 1] - tg[:, 0], tg[:, 2] - tg[:, 0])
    vn = np.zeros_like(p_out)
    for k in range(3):
        np.add.at(vn, g[:, k], ng)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)

    fans = [[] for _ in range(len(p_out))]
    for fi, t in enumerate(g):
        for vid in t:
            fans[int(vid)].append(fi)

    on_y0 = p_out[:, 1] <= 1e-7 * h
    q_mask = ~on_y0
    if mask_v is not None:
        q_mask &= mask_v
    q_ids = np.flatnonzero(q_mask)
    if not len(q_ids):
        return p_out

    k_q = min(32, len(t_ref))
    _, idx_k = tree_ref.query(p_out[q_ids], k=k_q)
    if k_q == 1:
        idx_k = idx_k[:, None]

    for ii, vid in enumerate(q_ids):
        pv = p_out[vid]
        nv = vn[vid]
        cands = idx_k[ii]
        good = cands[(n_ref[cands] @ nv) > 0.20]
        if not len(good):
            continue
        best_pt = pv
        best_d2 = 1e30
        for fi in good:
            pt = _closest_point_on_triangle(pv, t_ref[fi, 0], t_ref[fi, 1], t_ref[fi, 2])
            dd2 = float(np.sum((pt - pv) ** 2))
            if dd2 < best_d2:
                best_d2 = dd2
                best_pt = pt
        if best_pt[1] <= 1e-6 * h or best_d2 > (0.30 * h) ** 2 or best_d2 < 1e-18:
            continue
        # Guard every incident triangle against flip or collapse.
        inc = fans[int(vid)]
        if not inc:
            continue
        ok = True
        old_pos = p_out[vid].copy()
        p_out[vid] = best_pt
        for fi in inc:
            a_i, b_i, c_i = p_out[g[fi]]
            av_new = np.cross(b_i - a_i, c_i - a_i)
            n_new = float(np.linalg.norm(av_new))
            av_old = ng[fi]
            n_old = float(np.linalg.norm(av_old))
            if n_new <= 0.15 * n_old or float(av_new @ av_old) <= 0.35 * n_new * n_old:
                ok = False
                break
        if not ok:
            p_out[vid] = old_pos
    return p_out


def _subdivide_conformal_bisection(p, g, marked_edges, y0_tol):
    """Conformal 1-to-2/3/4 Rivara-style subdivision preserving CCW winding and y=0 seam."""
    nv = len(p)
    edge_mid = {}
    new_pts = []
    # Map each edge key -> (u, v, mid_id)
    for e_key in sorted(marked_edges):
        u, v = e_key
        mid = 0.5 * (p[u] + p[v])
        if abs(p[u, 1]) <= y0_tol and abs(p[v, 1]) <= y0_tol:
            mid[1] = 0.0
        elif mid[1] <= 1e-9:
            mid[1] = 0.0
        edge_mid[e_key] = nv + len(new_pts)
        new_pts.append(mid)

    if not new_pts:
        return p, g, np.zeros(len(p), dtype=bool)

    p_new = np.vstack([p, np.asarray(new_pts, dtype=np.float64)])
    new_v_mask = np.zeros(len(p_new), dtype=bool)
    new_v_mask[nv:] = True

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
            # Split remaining quad (m_a, v1, v2, m_c) along the shorter diagonal.
            d1 = float(np.sum((p_new[m_a] - p_new[v2]) ** 2))
            d2 = float(np.sum((p_new[m_c] - p_new[v1]) ** 2))
            if d1 <= d2:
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


def _refine_thin_leading_edges(p, g, x0, f0, h, budget):
    """Topology-invariant conformal Rivara LE bisection + guarded exact projection.

    Call only while ``_REMESH_LOCK`` is already held (never re-acquires the lock).
    """
    import pymeshlab as ml
    from scipy.spatial import cKDTree
    from .universal_mesher import _collapse_half_slivers_safe

    # Pre-clean tiny y=0 cut-plane micro-ears when topology stays identical.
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

    t_ref = x0[f0]
    c_ref = t_ref.mean(axis=1)
    cr_ref = np.cross(t_ref[:, 1] - t_ref[:, 0], t_ref[:, 2] - t_ref[:, 0])
    n_ref = cr_ref / np.maximum(np.linalg.norm(cr_ref, axis=1, keepdims=True), 1e-30)
    tree_ref = cKDTree(c_ref)

    k_opp = min(48, len(c_ref))
    _, idx_opp = tree_ref.query(c_ref, k=k_opp)
    if k_opp == 1:
        idx_opp = idx_opp[:, None]
    opp_dots = np.einsum("ij,ikj->ik", n_ref, n_ref[idx_opp])
    disp = c_ref[idx_opp] - c_ref[:, None, :]
    opp_dist = np.linalg.norm(disp, axis=2)
    norm_align = np.abs(np.einsum("ikj,ij->ik", disp, n_ref)) / np.maximum(opp_dist, 1e-12)
    thin_ref = np.any((opp_dots < -0.50) & (opp_dist < 0.68 * h) & (norm_align > 0.62), axis=1)
    if not np.any(thin_ref):
        return None
    v_thin = np.zeros(len(x0), dtype=bool)
    v_thin[f0[thin_ref].ravel()] = True
    thin_ref = np.any(v_thin[f0], axis=1)

    le_ref = thin_ref & (n_ref[:, 0] < -0.40)
    if not np.any(le_ref):
        return None

    y0_tol = 1e-7 * h
    max_new_per_pass = max(120, int(0.18 * budget))
    refined_any = False

    for pass_idx, edge_thresh in enumerate((0.45 * h, 0.26 * h)):
        tg = p[g]
        cg = tg.mean(axis=1)
        crg = np.cross(tg[:, 1] - tg[:, 0], tg[:, 2] - tg[:, 0])
        n_g = crg / np.maximum(np.linalg.norm(crg, axis=1, keepdims=True), 1e-30)
        _, nn_r = tree_ref.query(cg, k=1)
        cand_f = le_ref[nn_r] & (n_g[:, 0] < -0.35)
        if not np.any(cand_f):
            break
        cand_ids = np.flatnonzero(cand_f)
        cav_mask = enclosed_cavity_face_mask(p, g, face_ids=cand_ids, is_half=True)
        cand_f &= ~cav_mask
        if not np.any(cand_f):
            break

        # Collect candidate edges from LE faces longer than edge_thresh, capped by max_new_per_pass.
        cand_edges: dict[tuple[int, int], float] = {}
        for tri in g[cand_f]:
            for u, v in ((int(tri[0]), int(tri[1])), (int(tri[1]), int(tri[2])), (int(tri[2]), int(tri[0]))):
                ek = (u, v) if u < v else (v, u)
                if ek not in cand_edges:
                    el = float(np.linalg.norm(p[ek[1]] - p[ek[0]]))
                    if el > edge_thresh:
                        cand_edges[ek] = el
        if not cand_edges:
            break
        sorted_edges = sorted(cand_edges.items(), key=lambda kv: kv[1], reverse=True)
        marked = {ek for ek, _ in sorted_edges[:max_new_per_pass]}

        # Precompute per-face edge lengths and Rivara longest-edge closure.
        e0 = np.linalg.norm(p[g[:, 1]] - p[g[:, 0]], axis=1)
        e1 = np.linalg.norm(p[g[:, 2]] - p[g[:, 1]], axis=1)
        e2 = np.linalg.norm(p[g[:, 0]] - p[g[:, 2]], axis=1)
        elens = np.column_stack((e0, e1, e2))
        emax = elens.max(axis=1)

        edge_to_faces: dict[tuple[int, int], list[int]] = {}
        for fi, tri in enumerate(g):
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            for ek in ((a, b) if a < b else (b, a), (b, c) if b < c else (c, b), (c, a) if c < a else (a, c)):
                edge_to_faces.setdefault(ek, []).append(fi)

        queue = list(marked)
        head = 0
        while head < len(queue):
            ek = queue[head]
            head += 1
            for fi in edge_to_faces.get(ek, ()):
                tri = g[fi]
                a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
                thr = 0.98 * float(emax[fi])
                for loc_idx, ek2 in enumerate((
                    (a, b) if a < b else (b, a),
                    (b, c) if b < c else (c, b),
                    (c, a) if c < a else (a, c),
                )):
                    if elens[fi, loc_idx] >= thr and ek2 not in marked:
                        marked.add(ek2)
                        queue.append(ek2)

        p_sub, g_sub, new_v_mask = _subdivide_conformal_bisection(p, g, marked, y0_tol)
        if len(g_sub) == len(g):
            break

        # Build 1-ring LE vertex mask around newly inserted vertices for projection & tangential smoothing.
        le_proj_mask = new_v_mask.copy()
        inc_new_f = np.any(new_v_mask[g_sub], axis=1)
        le_proj_mask[g_sub[inc_new_f].ravel()] = True
        # Only move original vertices that actually lie on the thin LE zone.
        old_zone = np.zeros(len(p_sub), dtype=bool)
        if np.any(cand_f):
            # Re-evaluate candidate faces on subdivided mesh using nearest ref centroid.
            _, nn_sub = tree_ref.query(p_sub[g_sub].mean(axis=1), k=1)
            sub_le_f = le_ref[nn_sub] | thin_ref[nn_sub]
            old_zone[g_sub[sub_le_f].ravel()] = True
        le_proj_mask &= (new_v_mask | old_zone)

        p_proj = _project_vertices_guarded(p_sub, g_sub, t_ref, n_ref, tree_ref, h, mask_v=le_proj_mask)
        p_proj = _tangential_smooth_subset(p_proj, g_sub, le_proj_mask, alpha=0.30, y0_tol=y0_tol)
        p_proj = _project_vertices_guarded(p_proj, g_sub, t_ref, n_ref, tree_ref, h, mask_v=le_proj_mask)

        # Self-intersection rollback guard (caller already holds _REMESH_LOCK).
        for _rb in range(3):
            check = ml.MeshSet()
            check.add_mesh(ml.Mesh(p_proj, g_sub))
            check.compute_selection_by_self_intersections_per_face()
            n_si = int(check.current_mesh().selected_face_number())
            if n_si == 0:
                break
            if _rb == 2:
                p_proj = p_sub
                break
            si_mask = check.current_mesh().face_selection_array().astype(bool)
            bad_v = np.zeros(len(p_proj), dtype=bool)
            bad_v[g_sub[si_mask].ravel()] = True
            # Expand by 1 ring and revert to unprojected conformal subdivision coordinates.
            bad_f = np.any(bad_v[g_sub], axis=1)
            bad_v[g_sub[bad_f].ravel()] = True
            p_proj[bad_v] = p_sub[bad_v]

        p, g = p_proj, g_sub
        refined_any = True

    if not refined_any:
        return None
    p, g = _finish_half(p, g, h)
    return p, g


def _remesh(x, f, goal, h, *, conservative, base_target, retain_vertices=False):
    import pymeshlab as ml

    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(x, f))
    # At coarse budgets reserve shape fidelity over planar regularity. Scale
    # with the requested relative edge length, not a body name or chord.
    coarse = np.clip(np.sqrt(base_target / goal), 1., 1.3) if conservative else 1.
    intermediate = round((2.25 if conservative else 1.85) * goal)
    if len(f) > intermediate:
        ms.meshing_decimation_quadric_edge_collapse(
            targetfacenum=intermediate, preservetopology=True, preservenormal=True,
            planarquadric=True, planarweight=.003 / coarse**2 if conservative else .005, boundaryweight=30.,
            qualitythr=.3, preserveboundary=False, optimalplacement=not retain_vertices,
            qualityweight=False, autoclean=True, selected=False)
    # Nearest-surface reprojection can jump to the opposite side of a
    # thin wing. Keep the surface-distance check during local operations.
    ms.meshing_isotropic_explicit_remeshing(
        checksurfdist=True, reprojectflag=False, adaptive=False, selectedonly=False,
        splitflag=True, collapseflag=True, swapflag=True, smoothflag=not conservative,
        iterations=5, targetlen=ml.PureValue((.85 * coarse if conservative else .88) * h),
        featuredeg=52. if conservative else 50.,
        maxsurfdist=ml.PureValue((.03 / coarse if conservative else .05) * h))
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
    if compute_mesh_quality_metrics(p, g)["max_ar"] > 30.:
        p, g = _eliminate_obtuse_half_slivers(p, g, **scale, smooth_iters=0, ar_thresh=18.)
    # On the final, finer pass only, resolve remaining sub-cell boundary
    # triangles. Reject any resulting change in open loops or volume below.
    if refined and compute_mesh_quality_metrics(p, g)["max_ar"] > 30.:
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


def remesh_skin(x, f, goal, signature, *, base_target):
    """Adapt the actual wall. Preserve smooth thin-wing leading edges first, then fallback safely."""
    from .mesh_quality import compute_mesh_quality_metrics

    area, volume = _measures(x, f)
    with _REMESH_LOCK:
        x0, f0, mode = _prepare(x, f, goal, signature)
    rejected = []
    used_method = "skin_isotropic"
    # Primary pass tries curvature/thickness-aware multi-zone remeshing (dense smooth LE),
    # followed by existing conservative isotropic passes if any gate rejects it.
    attempts = (
        (goal, False, False, True),
        (goal, False, False, False),
        (goal, True, False, False),
        (round(1.25 * goal), True, False, False),
        (goal, True, True, False),
    )
    for budget, conservative, retain_vertices, conformal_le in attempts:
        h = np.sqrt(area.sum() / (budget * np.sqrt(3.) / 4))
        try:
            with _REMESH_LOCK:
                p, g = _remesh(x0, f0, budget, h, conservative=conservative, base_target=base_target,
                               retain_vertices=retain_vertices)
                if conformal_le:
                    p, g = _finish_half(p, g, h)
                    le_res = _refine_thin_leading_edges(p, g, x0, f0, h, budget)
                    if le_res is None:
                        continue
                    p, g = le_res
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
            if compute_mesh_quality_metrics(p, g)["max_ar"] > 30.:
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
