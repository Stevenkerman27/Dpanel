"""Production DPanel coarsening. The sole geometric input is the exposed triangular skin."""
from __future__ import annotations

import math
import threading

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# Both native backends have shared process state. Use processes for parallel jobs.
_REMESH_LOCK = threading.RLock()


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

    for vid in q_ids:
        pv = p_out[vid]
        nv = vn[vid]
        ball = tree_ref.query_ball_point(pv, r=0.45 * h)
        if ball:
            cands = np.asarray(ball, dtype=np.int64)
        else:
            _, c_idx = tree_ref.query(pv, k=min(32, len(t_ref)))
            cands = np.atleast_1d(np.asarray(c_idx, dtype=np.int64))
        good = cands[(n_ref[cands] @ nv) > 0.25]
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
        if best_pt[1] <= 1e-6 * h or best_d2 > (0.35 * h) ** 2 or best_d2 < 1e-18:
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


def _align_and_refine_curved_ridges(p, g, x0, f0, h, budget):
    """Two-stage thin-leading-edge ridge refinement and 3%-budgeted edge alignment.

    Stage 1 runs a single-pass conformal Rivara bisection on thin leading-edge faces
    (including coarse straddling faces with positive outward bisector-ray sagitta),
    projects high-angular-span nose midpoints onto the curved apex along the outward
    normal bisector, and smooths only non-crest transition vertices.
    Stage 2 performs 2 rounds of crest-vertex snapping and convex diagonal edge flipping
    within a strict 3.0% anisotropic face budget (AR > 2.72 -> up to 7.0) so >= 97% of
    faces stay isotropic and global p95_ar stays strictly below 3.0.

    Call only while ``_REMESH_LOCK`` is already held (never re-acquires the lock).
    """
    import pymeshlab as ml
    from scipy.spatial import cKDTree
    from .universal_mesher import _collapse_half_slivers_safe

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
    vn0 = np.zeros_like(x0)
    for k in range(3):
        np.add.at(vn0, f0[:, k], cr_ref)
    vn0 /= np.maximum(np.linalg.norm(vn0, axis=1, keepdims=True), 1e-30)
    tree_ref = cKDTree(c_ref)
    tree_v = cKDTree(x0)

    k_opp = min(48, len(c_ref))
    _, idx_opp = tree_ref.query(c_ref, k=k_opp)
    if k_opp == 1:
        idx_opp = idx_opp[:, None]
    opp_dots = np.einsum("ij,ikj->ik", n_ref, n_ref[idx_opp])
    disp = c_ref[idx_opp] - c_ref[:, None, :]
    opp_dist = np.linalg.norm(disp, axis=2)
    norm_align = np.abs(np.einsum("ikj,ij->ik", disp, n_ref)) / np.maximum(opp_dist, 1e-12)
    thin_ref = np.any((opp_dots < -0.50) & (opp_dist < 0.68 * h) & (norm_align > 0.58), axis=1)
    if not np.any(thin_ref):
        return None
    v_thin = np.zeros(len(x0), dtype=bool)
    v_thin[f0[thin_ref].ravel()] = True
    thin_ref = np.any(v_thin[f0], axis=1)
    le_ref = thin_ref & (n_ref[:, 0] < -0.35)
    if not np.any(le_ref):
        return None

    def ray_apex(pt, d_vec):
        dn = float(np.linalg.norm(d_vec))
        if dn <= 0.20:
            return None, None
        d = d_vec / dn
        f_ray = tree_ref.query_ball_point(pt + 0.08 * h * d, r=0.35 * h)
        if not f_ray:
            return None, None
        rc = np.asarray(f_ray, dtype=np.int64)
        rc = rc[(n_ref[rc] @ d) > 0.25]
        if not len(rc):
            return None, None
        v0 = t_ref[rc, 0]
        e1 = t_ref[rc, 1] - v0
        e2 = t_ref[rc, 2] - v0
        hv = np.cross(d[None, :], e2)
        a = np.einsum("ij,ij->i", e1, hv)
        ok = np.abs(a) > 1e-10
        if not np.any(ok):
            return None, None
        finv = 1.0 / a[ok]
        s = pt - v0[ok]
        u = finv * np.einsum("ij,ij->i", s, hv[ok])
        q = np.cross(s, e1[ok])
        v = finv * (q @ d)
        th = finv * np.einsum("ij,ij->i", e2[ok], q)
        hit = (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0 + 2e-4) & (th >= -0.02 * h) & (th <= 0.35 * h)
        if not np.any(hit):
            return None, None
        rc_h = rc[ok][hit]
        th_h = th[hit]
        jb = int(np.argmin(np.abs(th_h)))
        return pt + th_h[jb] * d, n_ref[rc_h[jb]]

    def est_bisector(mid, evec, nu, nv):
        br = nu + nv
        bn = float(np.linalg.norm(br))
        if bn > 0.25:
            return br / bn
        el = float(np.linalg.norm(evec))
        f_loc = tree_ref.query_ball_point(mid, r=0.28 * h)
        if f_loc and el > 1e-12:
            eu_h = evec / el
            nr = n_ref[np.asarray(f_loc, dtype=np.int64)]
            perp = (np.abs(nr @ eu_h) < 0.70) & (nr[:, 0] < -0.15)
            if np.any(perp):
                bm = nr[perp].mean(axis=0)
                bl = float(np.linalg.norm(bm))
                if bl > 0.20:
                    return bm / bl
        return np.array([-1.0, 0.0, 0.0], dtype=np.float64)

    iso_ar_thr = 2.55
    aniso_frac = 0.020
    aniso_max_ar = 7.0
    y0_tol = 1e-7 * h
    refined_any = False

    # Stage 1: Single-pass closed Rivara bisection on thin leading-edge band + straddling faces.
    tg = p[g]
    cg = tg.mean(axis=1)
    crg = np.cross(tg[:, 1] - tg[:, 0], tg[:, 2] - tg[:, 0])
    n_g = crg / np.maximum(np.linalg.norm(crg, axis=1, keepdims=True), 1e-30)
    _, nn_r = tree_ref.query(cg, k=1)
    _, kv_p = tree_v.query(p, k=1)
    vn_p = vn0[kv_p]
    f_thin = thin_ref[nn_r] | np.any(v_thin[kv_p[g]], axis=1)
    d01 = np.einsum("ij,ij->i", vn_p[g[:, 0]], vn_p[g[:, 1]])
    d12 = np.einsum("ij,ij->i", vn_p[g[:, 1]], vn_p[g[:, 2]])
    d20 = np.einsum("ij,ij->i", vn_p[g[:, 2]], vn_p[g[:, 0]])
    min_dot_f = np.minimum(np.minimum(d01, d12), d20)
    has_fwd_v = np.any(vn_p[g, 0] < -0.20, axis=1) | (vn_p[g][:, :, 2].max(1) * vn_p[g][:, :, 2].min(1) < -0.25)
    cand_f = (le_ref[nn_r] & (n_g[:, 0] < -0.30)) | (f_thin & (min_dot_f < 0.50) & has_fwd_v & (n_g[:, 0] < 0.15))

    if np.any(cand_f):
        keep_c = np.zeros(len(g), dtype=bool)
        for fi in np.flatnonzero(cand_f):
            if le_ref[nn_r[fi]] and n_g[fi, 0] < -0.30:
                keep_c[fi] = True
                continue
            a, b, c = int(g[fi, 0]), int(g[fi, 1]), int(g[fi, 2])
            for u, v in ((a, b), (b, c), (c, a)):
                if float(vn_p[u] @ vn_p[v]) < 0.50:
                    mid = 0.5 * (p[u] + p[v])
                    bd = est_bisector(mid, p[v] - p[u], vn_p[u], vn_p[v])
                    if bd[0] < -0.15:
                        pt_h, n_h = ray_apex(mid, bd)
                        if pt_h is not None and float((pt_h - mid) @ bd) > 0.002 * h and float(n_h @ bd) > 0.55:
                            keep_c[fi] = True
                            break
        cand_f = keep_c
    if np.any(cand_f):
        cav_mask = enclosed_cavity_face_mask(p, g, face_ids=np.flatnonzero(cand_f), is_half=True)
        cand_f &= ~cav_mask
    if np.any(cand_f):
        max_new = max(90, int(0.14 * budget))
        cand_edges: dict[tuple[int, int], float] = {}
        for tri in g[cand_f]:
            for u, v in ((int(tri[0]), int(tri[1])), (int(tri[1]), int(tri[2])), (int(tri[2]), int(tri[0]))):
                ek = (u, v) if u < v else (v, u)
                if ek not in cand_edges:
                    el = float(np.linalg.norm(p[ek[1]] - p[ek[0]]))
                    if el > 0.38 * h:
                        cand_edges[ek] = el
        if cand_edges:
            marked = {ek for ek, _ in sorted(cand_edges.items(), key=lambda kv: kv[1], reverse=True)[:max_new]}
            e0 = np.linalg.norm(p[g[:, 1]] - p[g[:, 0]], axis=1)
            e1 = np.linalg.norm(p[g[:, 2]] - p[g[:, 1]], axis=1)
            e2 = np.linalg.norm(p[g[:, 0]] - p[g[:, 2]], axis=1)
            elens = np.column_stack((e0, e1, e2))
            emax = elens.max(axis=1)
            e2f: dict[tuple[int, int], list[int]] = {}
            for fi, tri in enumerate(g):
                a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
                for ek in ((a, b) if a < b else (b, a), (b, c) if b < c else (c, b), (c, a) if c < a else (a, c)):
                    e2f.setdefault(ek, []).append(fi)
            queue = list(marked)
            head = 0
            while head < len(queue):
                ek = queue[head]
                head += 1
                for fi in e2f.get(ek, ()):
                    a, b, c = int(g[fi, 0]), int(g[fi, 1]), int(g[fi, 2])
                    thr = 0.98 * float(emax[fi])
                    for li, ek2 in enumerate((
                        (a, b) if a < b else (b, a),
                        (b, c) if b < c else (c, b),
                        (c, a) if c < a else (a, c),
                    )):
                        if elens[fi, li] >= thr and ek2 not in marked:
                            marked.add(ek2)
                            queue.append(ek2)

            nv_old = len(p)
            p_sub, g_sub, new_v_mask = _subdivide_conformal_bisection(p, g, marked, y0_tol)
            if len(g_sub) > len(g):
                sorted_m = sorted(marked)
                p_proj = p_sub.copy()
                crest_locked = np.zeros(len(p_proj), dtype=bool)
                tgs = p_proj[g_sub]
                ngs = np.cross(tgs[:, 1] - tgs[:, 0], tgs[:, 2] - tgs[:, 0])
                cars = _face_ar(tgs)
                aniso_cap_s = int(aniso_frac * len(g_sub))
                cur_aniso = int(np.sum(cars > iso_ar_thr))
                fans: list[list[int]] = [[] for _ in range(len(p_proj))]
                for fi, t in enumerate(g_sub):
                    for vid in t:
                        fans[int(vid)].append(fi)
                cos34 = math.cos(math.radians(34.0))
                for ii, (u_k, v_k) in enumerate(sorted_m):
                    vid = nv_old + ii
                    if p_proj[vid, 1] <= y0_tol:
                        continue
                    if float(vn_p[u_k] @ vn_p[v_k]) < cos34:
                        bd = est_bisector(p_proj[vid], p_proj[v_k] - p_proj[u_k], vn_p[u_k], vn_p[v_k])
                        if bd[0] < -0.10:
                            pt_h, n_h = ray_apex(p_proj[vid], bd)
                            if (
                                pt_h is not None
                                and pt_h[1] > y0_tol
                                and float((pt_h - p_proj[vid]) @ bd) > 0.0015 * h
                                and float(n_h @ bd) > 0.50
                            ):
                                inc = fans[vid]
                                op = p_proj[vid].copy()
                                nof = np.linalg.norm(ngs[inc], axis=1)
                                oc = int(np.sum(cars[inc] > iso_ar_thr))
                                for af in (1.0, 0.5):
                                    cpv = op + af * (pt_h - op)
                                    p_proj[vid] = cpv
                                    it = p_proj[g_sub[inc]]
                                    avn = np.cross(it[:, 1] - it[:, 0], it[:, 2] - it[:, 0])
                                    nnf = np.linalg.norm(avn, axis=1)
                                    nars = _face_ar(it)
                                    nc_a = int(np.sum(nars > iso_ar_thr))
                                    arl = (
                                        aniso_max_ar
                                        if (cur_aniso + nc_a - oc <= aniso_cap_s)
                                        else max(iso_ar_thr, float(cars[inc].max()))
                                    )
                                    if (
                                        np.all(nnf > 0.18 * nof)
                                        and np.all(np.einsum("ij,ij->i", avn, ngs[inc]) > 0.30 * nnf * nof)
                                        and float(nars.max()) <= arl
                                    ):
                                        ngs[inc] = avn
                                        cars[inc] = nars
                                        cur_aniso += nc_a - oc
                                        crest_locked[vid] = True
                                        break
                                    p_proj[vid] = op

                # Smooth only non-crest transition vertices so apex vertices are never pulled backward.
                le_proj_mask = new_v_mask.copy()
                inc_new_f = np.any(new_v_mask[g_sub], axis=1)
                le_proj_mask[g_sub[inc_new_f].ravel()] = True
                _, nn_sub = tree_ref.query(p_proj[g_sub].mean(axis=1), k=1)
                old_zone = np.zeros(len(p_proj), dtype=bool)
                old_zone[g_sub[le_ref[nn_sub] | thin_ref[nn_sub]].ravel()] = True
                smooth_mask = (le_proj_mask & (new_v_mask | old_zone)) & (~crest_locked)
                p_proj = _project_vertices_guarded(p_proj, g_sub, t_ref, n_ref, tree_ref, h, mask_v=smooth_mask)
                p_proj = _tangential_smooth_subset(p_proj, g_sub, smooth_mask, alpha=0.25, y0_tol=y0_tol)
                p_proj = _project_vertices_guarded(p_proj, g_sub, t_ref, n_ref, tree_ref, h, mask_v=smooth_mask)
                p_proj, ok_s1 = _rollback_self_intersections(p_proj, p_sub, g_sub)
                p, g = (p_proj if ok_s1 else p_sub), g_sub
                refined_any = True

    if not refined_any:
        return None

    # Stage 2: Strict 3.0% anisotropy-budgeted crest-vertex snapping & convex ridge edge-flipping.
    _, kv_f = tree_v.query(p, k=1)
    vn_ref = vn0[kv_f].copy()
    is_thin = v_thin[kv_f]
    aniso_cap = int(aniso_frac * len(g))
    cos52 = math.cos(math.radians(52.0))

    for _round in range(2):
        nbrs: list[set[int]] = [set() for _ in range(len(p))]
        fans_s: list[list[int]] = [[] for _ in range(len(p))]
        tg = p[g]
        ng = np.cross(tg[:, 1] - tg[:, 0], tg[:, 2] - tg[:, 0])
        cars = _face_ar(tg)
        p_snap = p.copy()
        cur_aniso = int(np.sum(cars > iso_ar_thr))
        for fi, t in enumerate(g):
            a, b, c = int(t[0]), int(t[1]), int(t[2])
            fans_s[a].append(fi)
            fans_s[b].append(fi)
            fans_s[c].append(fi)
            nbrs[a].update((b, c))
            nbrs[b].update((a, c))
            nbrs[c].update((a, b))

        v_order = sorted(range(len(p_snap)), key=lambda v: (0 if is_thin[v] else 1, v))
        for vid in v_order:
            if p_snap[vid, 1] <= y0_tol:
                continue
            nb = list(nbrs[vid])
            if len(nb) < 3:
                continue
            n_nb = vn_ref[nb]
            if float(np.min(n_nb @ n_nb.T)) > cos52:
                continue
            na = np.vstack([vn_ref[vid : vid + 1], n_nb])
            nm = na.mean(axis=0)
            nl = float(np.linalg.norm(nm))
            if nl < 0.22:
                continue
            bd = nm / nl
            if bd[0] > -0.10:
                continue
            _, evs = np.linalg.eigh((na - nm).T @ (na - nm))
            e2 = evs[:, 0]
            cv = tree_v.query_ball_point(p_snap[vid], r=0.16 * h)
            if len(cv) < 5:
                continue
            cv_arr = np.asarray(cv, dtype=np.int64)
            ins = np.abs((x0[cv_arr] - p_snap[vid]) @ e2) <= 0.055 * h
            if int(np.sum(ins)) < 3:
                continue
            cvs = cv_arr[ins]
            ps, ns = x0[cvs], vn0[cvs]
            pv_b = float(p_snap[vid] @ bd)
            nbs = [u for u in nb if abs(float((p_snap[u] - p_snap[vid]) @ e2)) < 0.22 * h]
            if any(float(p_snap[u] @ bd) > pv_b + 0.015 * h for u in nbs):
                continue
            al = ns @ bd
            gs = al > 0.72
            if not np.any(gs):
                continue
            ia = int(np.argmax((ps[gs] @ bd) + 0.02 * h * al[gs]))
            pa, nap = ps[gs][ia], ns[gs][ia]
            if pa[1] <= y0_tol or float(np.linalg.norm(pa - p_snap[vid])) > 0.16 * h:
                continue
            inc = fans_s[vid]
            op = p_snap[vid].copy()
            nof = np.linalg.norm(ng[inc], axis=1)
            oc = int(np.sum(cars[inc] > iso_ar_thr))
            for af in (1.0, 0.5):
                cpv = op + af * (pa - op)
                if cpv[1] <= y0_tol:
                    continue
                p_snap[vid] = cpv
                it = p_snap[g[inc]]
                avn = np.cross(it[:, 1] - it[:, 0], it[:, 2] - it[:, 0])
                nnf = np.linalg.norm(avn, axis=1)
                nars = _face_ar(it)
                nc_a = int(np.sum(nars > iso_ar_thr))
                arl = (
                    aniso_max_ar
                    if (cur_aniso + nc_a - oc <= aniso_cap)
                    else max(iso_ar_thr, float(cars[inc].max()))
                )
                if (
                    np.all(nnf > 0.20 * nof)
                    and np.all(np.einsum("ij,ij->i", avn, ng[inc]) > 0.30 * nnf * nof)
                    and float(nars.max()) <= arl
                ):
                    if af == 1.0:
                        vn_ref[vid] = nap
                    ng[inc] = avn
                    cars[inc] = nars
                    cur_aniso += nc_a - oc
                    break
                p_snap[vid] = op

        p_safe, ok_s = _rollback_self_intersections(p_snap, p, g)
        if ok_s:
            p = p_safe

        cars = _face_ar(p[g])
        cur_aniso = int(np.sum(cars > iso_ar_thr))
        for _ in range(3):
            em: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
            for fi in range(len(g)):
                a, b, c = int(g[fi, 0]), int(g[fi, 1]), int(g[fi, 2])
                for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
                    em.setdefault((u, v) if u < v else (v, u), []).append((fi, u, v, w))
            cands = []
            for items in em.values():
                if len(items) != 2:
                    continue
                (f1, u1, v1, w1), (f2, u2, v2, w2) = items
                if not (u1 == v2 and v1 == u2) or w1 == w2:
                    continue
                if abs(p[w1, 1]) <= y0_tol and abs(p[w2, 1]) <= y0_tol:
                    continue
                t1 = np.cross(p[v1] - p[u1], p[w1] - p[u1])
                a1 = float(np.linalg.norm(t1))
                if a1 <= 1e-16 or float((p[w2] - p[u1]) @ (t1 / a1)) > 0.008 * h:
                    continue
                ac = math.degrees(math.acos(float(np.clip(vn_ref[u1] @ vn_ref[v1], -1.0, 1.0))))
                an = math.degrees(math.acos(float(np.clip(vn_ref[w1] @ vn_ref[w2], -1.0, 1.0))))
                if ac > 28.0 and an < ac - 14.0:
                    tb = 50.0 if (is_thin[u1] or is_thin[v1] or is_thin[w1] or is_thin[w2]) else 0.0
                    cands.append((tb + ac - an, f1, f2, u1, v1, w1, w2))
            if not cands:
                break
            cands.sort(reverse=True)
            gt = g.copy()
            lck = np.zeros(len(gt), dtype=bool)
            ex = set(em.keys())
            pairs = []
            for _, f1, f2, u, v, w1, w2 in cands:
                if lck[f1] or lck[f2]:
                    continue
                nek = (w1, w2) if w1 < w2 else (w2, w1)
                if nek in ex or float(np.linalg.norm(p[w2] - p[w1])) > 1.30 * h:
                    continue
                nav = np.cross(p[v] - p[u], p[w1] - p[u]) + np.cross(p[u] - p[v], p[w2] - p[v])
                nn = float(np.linalg.norm(nav))
                if nn <= 1e-20:
                    continue
                nav /= nn
                nt = np.array([[p[w1], p[u], p[w2]], [p[w2], p[v], p[w1]]], dtype=np.float64)
                tn1 = np.cross(nt[0, 1] - nt[0, 0], nt[0, 2] - nt[0, 0])
                tn2 = np.cross(nt[1, 1] - nt[1, 0], nt[1, 2] - nt[1, 0])
                an1, an2 = float(np.linalg.norm(tn1)), float(np.linalg.norm(tn2))
                if an1 <= 1e-16 or an2 <= 1e-16 or (tn1 @ nav) <= 0.38 * an1 or (tn2 @ nav) <= 0.38 * an2:
                    continue
                nars = _face_ar(nt)
                oc = int(cars[f1] > iso_ar_thr) + int(cars[f2] > iso_ar_thr)
                nc_a = int(nars[0] > iso_ar_thr) + int(nars[1] > iso_ar_thr)
                arl = (
                    aniso_max_ar
                    if (cur_aniso + nc_a - oc <= aniso_cap)
                    else max(iso_ar_thr, float(max(cars[f1], cars[f2])))
                )
                if float(nars.max()) > arl:
                    continue
                gt[f1] = (w1, u, w2)
                gt[f2] = (w2, v, w1)
                lck[f1] = lck[f2] = True
                cars[f1], cars[f2] = nars[0], nars[1]
                cur_aniso += nc_a - oc
                ex.discard((u, v) if u < v else (v, u))
                ex.add(nek)
                pairs.append((f1, f2))
            if not pairs:
                break
            chk = ml.MeshSet()
            chk.add_mesh(ml.Mesh(p, gt))
            chk.compute_selection_by_self_intersections_per_face()
            if int(chk.current_mesh().selected_face_number()) > 0:
                si = chk.current_mesh().face_selection_array().astype(bool)
                for f1, f2 in pairs:
                    if si[f1] or si[f2]:
                        gt[f1] = g[f1]
                        gt[f2] = g[f2]
                chk2 = ml.MeshSet()
                chk2.add_mesh(ml.Mesh(p, gt))
                chk2.compute_selection_by_self_intersections_per_face()
                if int(chk2.current_mesh().selected_face_number()) > 0:
                    break
            g = gt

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
        (round(1.20 * goal), False, False, True),
        (goal, True, False, goal >= 1000),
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
                p, g = _finish_half(p, g, h)
                if not conservative:
                    from scipy.spatial import cKDTree
                    t_r0 = x0[f0]
                    cr_r0 = np.cross(t_r0[:, 1] - t_r0[:, 0], t_r0[:, 2] - t_r0[:, 0])
                    n_r0 = cr_r0 / np.maximum(np.linalg.norm(cr_r0, axis=1, keepdims=True), 1e-30)
                    p_pr = _project_vertices_guarded(p, g, t_r0, n_r0, cKDTree(t_r0.mean(axis=1)), h)
                    p_pr, ok_pr = _rollback_self_intersections(p_pr, p, g)
                    if ok_pr:
                        p = p_pr
                if conformal_le:
                    le_res = _align_and_refine_curved_ridges(p, g, x0, f0, h, budget)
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
