"""Geometry-only tangential metric and one native adaptation of an exposed half skin."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class SurfaceMetric:
    tensor: np.ndarray
    lengths: np.ndarray  # shorter, longer tangent lengths
    h_reference: float
    hausdorff: float
    complexity: float
    edge_gradient: float


def limit_size_gradient(raw, edges, lengths, slope):
    """Largest minorant with |h_i-h_j| <= slope*|x_i-x_j| along the skin."""
    n = len(raw)
    a, b = edges.T
    cost = slope * lengths
    graph = coo_matrix((np.r_[cost, cost, raw],
                        (np.r_[a, b, np.full(n, n)], np.r_[b, a, np.arange(n)])),
                       shape=(n+1, n+1)).tocsr()
    return dijkstra(graph, indices=n)[:n]


def _hinges(f):
    # Canonical undirected mesh edges, with their incident faces in CSR order.
    edges = np.column_stack((f.ravel(), np.roll(f, -1, axis=1).ravel()))
    edges.sort(axis=1)
    unique, inv, count = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind='stable') // 3
    interior = count == 2
    start = np.r_[0, np.cumsum(count[:-1])][interior]
    return unique, interior, order[start], order[start+1]


def _sample_sharp_crease_points(x: np.ndarray, sharp_edges: np.ndarray, step: float) -> np.ndarray:
    """Sample 1D sharp-crease polylines uniformly so Euclidean distance is triangulation-invariant."""
    if len(sharp_edges) == 0:
        return np.empty((0, 3), dtype=np.float64)
    p0 = x[sharp_edges[:, 0]]
    p1 = x[sharp_edges[:, 1]]
    lens = np.linalg.norm(p1 - p0, axis=1)
    chunks = [p0, p1]
    long_m = lens > step
    if np.any(long_m) and step > 1e-18:
        for a_pt, b_pt, l_seg in zip(p0[long_m], p1[long_m], lens[long_m]):
            n_int = min(64, int(math.ceil(float(l_seg) / step)) - 1)
            if n_int >= 1:
                ts = np.linspace(1.0 / (n_int + 1), n_int / (n_int + 1), n_int)[:, None]
                chunks.append(a_pt[None, :] * (1.0 - ts) + b_pt[None, :] * ts)
    return np.vstack(chunks)


def _triangle_shape_operator(
    x: np.ndarray,
    f: np.ndarray,
    edges: np.ndarray,
    interior: np.ndarray,
    fa: np.ndarray,
    fb: np.ndarray,
    *,
    crease_deg: float = 38.0,
):
    """Crease-split angle-weighted Rusinkiewicz per-triangle shape operator.

    Dimensionless edge-normalized least-squares Weingarten fit (II * e = dn) avoids the
    dy/dx divergence of hinge-angle / barycentric-area on highly anisotropic input triangles.
    """
    tri = x[f]
    e01 = tri[:, 1] - tri[:, 0]
    e02 = tri[:, 2] - tri[:, 0]
    e12 = tri[:, 2] - tri[:, 1]
    cross = np.cross(e01, e02)
    area2 = np.linalg.norm(cross, axis=1)
    nf = cross / np.maximum(area2[:, None], 1e-30)

    dual = np.zeros(len(x), dtype=np.float64)
    for c in range(3):
        np.add.at(dual, f[:, c], area2 / 6.0)

    # Interior corner angles for triangulation-invariant vertex normals.
    l01 = np.maximum(np.linalg.norm(e01, axis=1), 1e-30)
    l02 = np.maximum(np.linalg.norm(e02, axis=1), 1e-30)
    l12 = np.maximum(np.linalg.norm(e12, axis=1), 1e-30)
    ang0 = np.arccos(np.clip(np.einsum('ij,ij->i', e01, e02) / (l01 * l02), -1.0, 1.0))
    ang1 = np.arccos(np.clip(np.einsum('ij,ij->i', -e01, e12) / (l01 * l12), -1.0, 1.0))
    ang2 = np.maximum(0.0, math.pi - ang0 - ang1)
    angs = np.column_stack((ang0, ang1, ang2))

    nv = np.zeros_like(x)
    for c in range(3):
        np.add.at(nv, f[:, c], angs[:, c:c + 1] * nf)
    nv /= np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-30)

    # Split corner normals across sharp creases (> crease_deg) and open y=0 boundaries so
    # trailing edges, flat wingtip caps, and T-junctions never leak fake smooth curvature.
    cos_crease = math.cos(math.radians(float(crease_deg)))
    smooth_adj = np.einsum('ij,ij->i', nf[fa], nf[fb]) > cos_crease
    crease_v = np.zeros(len(x), dtype=bool)
    if np.any(~smooth_adj):
        crease_v[edges[interior][~smooth_adj].ravel()] = True
    if np.any(~interior):
        crease_v[edges[~interior].ravel()] = True

    nc = nv[f].copy()
    crease_f_ids = np.flatnonzero(np.any(crease_v[f], axis=1))
    if len(crease_f_ids) > 0:
        fc_v = f[crease_f_ids].ravel()
        fc_f = np.repeat(crease_f_ids, 3)
        fc_c = np.tile(np.arange(3), len(crease_f_ids))
        keep = crease_v[fc_v]
        fc_v, fc_f, fc_c = fc_v[keep], fc_f[keep], fc_c[keep]
        order = np.argsort(fc_v, kind='stable')
        fc_v, fc_f, fc_c = fc_v[order], fc_f[order], fc_c[order]
        splits = np.r_[0, np.flatnonzero(np.diff(fc_v)) + 1, len(fc_v)]
        for s0, s1 in zip(splits[:-1], splits[1:]):
            f_loc = fc_f[s0:s1]
            c_loc = fc_c[s0:s1]
            n_loc = nf[f_loc]
            w_loc = angs[f_loc, c_loc]
            compat = (n_loc @ n_loc.T) > cos_crease
            summed = (compat * w_loc[None, :]) @ n_loc
            summed /= np.maximum(np.linalg.norm(summed, axis=1, keepdims=True), 1e-30)
            nc[f_loc, c_loc] = summed

    u_t = e01 / l01[:, None]
    v_t = np.cross(nf, u_t)
    v_t /= np.maximum(np.linalg.norm(v_t, axis=1, keepdims=True), 1e-30)

    ata = np.zeros((len(f), 3, 3), dtype=np.float64)
    atb = np.zeros((len(f), 3), dtype=np.float64)
    l_max2 = np.maximum(np.maximum(l01, l02), l12) ** 2
    for p_i, q_i, vec_e in ((0, 1, e01), (0, 2, e02), (1, 2, e12)):
        du = np.einsum('ij,ij->i', vec_e, u_t)
        dv = np.einsum('ij,ij->i', vec_e, v_t)
        dn = nc[:, q_i] - nc[:, p_i]
        dnu = np.einsum('ij,ij->i', dn, u_t)
        dnv = np.einsum('ij,ij->i', dn, v_t)
        inv_l2 = 1.0 / np.maximum(du * du + dv * dv, 1e-6 * l_max2)
        du2 = du * du * inv_l2
        dv2 = dv * dv * inv_l2
        dudv = du * dv * inv_l2
        ata[:, 0, 0] += du2
        ata[:, 0, 1] += dudv
        ata[:, 1, 0] += dudv
        ata[:, 1, 1] += du2 + dv2
        ata[:, 1, 2] += dudv
        ata[:, 2, 1] += dudv
        ata[:, 2, 2] += dv2
        atb[:, 0] += (du * dnu) * inv_l2
        atb[:, 1] += (dv * dnu + du * dnv) * inv_l2
        atb[:, 2] += (dv * dnv) * inv_l2

    ata[:, 0, 0] += 1e-4
    ata[:, 1, 1] += 1e-4
    ata[:, 2, 2] += 1e-4
    efg = np.linalg.solve(ata, atb[..., None])[..., 0]
    return area2, dual, nf, nv, u_t, v_t, efg, cos_crease


def _curvature(x, f, edges, interior, i, j, *, h_smooth: float | None = None):
    area2, dual, nf, nv, u_t, v_t, efg, cos_crease = _triangle_shape_operator(
        x, f, edges, interior, i, j
    )
    k_f = (
        efg[:, 0, None, None] * (u_t[:, :, None] * u_t[:, None, :])
        + efg[:, 1, None, None] * (u_t[:, :, None] * v_t[:, None, :] + v_t[:, :, None] * u_t[:, None, :])
        + efg[:, 2, None, None] * (v_t[:, :, None] * v_t[:, None, :])
    )
    k = np.zeros((len(x), 3, 3), dtype=np.float64)
    w_f = (area2 / 6.0)[:, None, None]
    for c in range(3):
        np.add.at(k, f[:, c], w_f * k_f)
    k /= np.maximum(dual[:, None, None], 1e-30)

    # Physical-radius area-weighted ball smoothing across compatible normals (scale- & mesh-invariant).
    if h_smooth is None:
        h_ref = float(np.sqrt(max(0.5 * float(area2.sum()), 1e-30) / (2500.0 * math.sqrt(3.0) / 4.0)))
    else:
        h_ref = float(h_smooth)
    r_ball = 0.14 * max(h_ref, 1e-12)
    if r_ball > 0.0 and len(x) > 0:
        pairs = cKDTree(x).query_pairs(r=r_ball, output_type='ndarray')
        if len(pairs) > 0:
            pa, pb = pairs[:, 0], pairs[:, 1]
            same_side = np.einsum('ij,ij->i', nv[pa], nv[pb]) > cos_crease
            pa, pb = pa[same_side], pb[same_side]
            if len(pa) > 0:
                dist = np.linalg.norm(x[pa] - x[pb], axis=1)
                kern = np.maximum(0.0, 1.0 - (dist / r_ball) ** 2)
                acc = dual[:, None, None] * k
                den = dual.copy()
                w_ab = kern * dual[pb]
                w_ba = kern * dual[pa]
                np.add.at(acc, pa, w_ab[:, None, None] * k[pb])
                np.add.at(acc, pb, w_ba[:, None, None] * k[pa])
                np.add.at(den, pa, w_ab)
                np.add.at(den, pb, w_ba)
                k = acc / np.maximum(den[:, None, None], 1e-30)

    tangent = np.eye(3) - nv[:, :, None] * nv[:, None, :]
    eig, vec = np.linalg.eigh(tangent @ k @ tangent)
    abs_eig = np.abs(eig)
    order_e = np.argsort(abs_eig, axis=1)
    k_max = np.take_along_axis(abs_eig, order_e[:, 2:3], axis=1)[:, 0]
    k_mid = np.take_along_axis(abs_eig, order_e[:, 1:2], axis=1)[:, 0]
    direction = vec[np.arange(len(x)), :, order_e[:, 2]]
    direction -= nv * np.einsum('ij,ij->i', direction, nv)[:, None]
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-30)
    return area2 / 2.0, dual, nf, nv, np.column_stack((k_max, k_mid)), direction


def _opposing_skin(x, f, nf, nv, h, sharp_vertex_mask=None):
    """Bounded local estimate of wall thickness / gap, excluding sharp closing wedges."""
    center = x[f].mean(axis=1)
    tree = cKDTree(center)
    out = np.full(len(x), np.inf)
    sharp_f = (
        np.any(sharp_vertex_mask[f], axis=1)
        if sharp_vertex_mask is not None and len(sharp_vertex_mask) == len(x)
        else None
    )
    for start in range(0, len(x), 4096):
        stop = min(len(x), start + 4096)
        p, n = x[start:stop], nv[start:stop]
        nearest = np.full(len(p), np.inf)
        sv_sub = (
            sharp_vertex_mask[start:stop]
            if sharp_vertex_mask is not None and len(sharp_vertex_mask) == len(x)
            else None
        )
        for fraction in (-.65, -.22, .22, .65):
            _, ids = tree.query(p + fraction*h*n, k=min(12, len(f)), workers=1)
            delta = center[ids]-p[:, None, :]
            dist = np.linalg.norm(delta, axis=2)
            axial = np.einsum('bkc,bc->bk', delta, n) * np.sign(fraction)
            opposite = np.einsum('bkc,bc->bk', nf[ids], n) < -.55
            plausible = opposite & (axial > .72*dist) & (dist > 1e-6*h)
            if sharp_f is not None and sv_sub is not None:
                # Bawin et al. (2020) wedge regularization: ignore opposing facets sharing
                # the same sharp trailing/tip crease neighborhood where d_opp -> 0 singularly.
                same_wedge = sv_sub[:, None] & sharp_f[ids] & (dist < 0.85 * h)
                plausible &= ~same_wedge
            nearest = np.minimum(nearest, np.min(np.where(plausible, dist, np.inf), axis=1))
        out[start:stop] = nearest
    return out


def _thickness_weight(x, f, nf, nv, h, edges, *, sharp_vertex_mask=None, scale: float = 1.1):
    del edges
    distance = _opposing_skin(x, f, nf, nv, h, sharp_vertex_mask=sharp_vertex_mask)
    reach = np.clip(.30*h/np.maximum(distance, 1e-30)-1., 0., 1.35)
    # Pool via physical Euclidean ball (0.08*h) among same-side normals so a single
    # sharp-wedge vertex never triggers refinement and pooling is triangulation-invariant.
    pooled = reach.copy()
    r_pool = 0.08 * max(float(h), 1e-12)
    if len(x) > 0 and r_pool > 0.0:
        pairs = cKDTree(x).query_pairs(r=r_pool, output_type='ndarray')
        if len(pairs) > 0:
            pa, pb = pairs[:, 0], pairs[:, 1]
            same_side = np.einsum('ij,ij->i', nv[pa], nv[pb]) > 0.5
            pa, pb = pa[same_side], pb[same_side]
            if len(pa) > 0:
                np.minimum.at(pooled, pa, reach[pb])
                np.minimum.at(pooled, pb, reach[pa])
    return 1. + float(scale)*pooled


def build_contour_sizes(
    x,
    f,
    goal,
    hinges,
    lengths,
    *,
    seam_edges=None,
    flat_coarsen_factor: float = 1.0,
    cavity_vertex_mask=None,
    thin_aft_vertex_mask=None,
    hausdorff_fraction: float = 0.055,
    volume_curv_weight: float = 1.20,
    grad_slope: float = 0.2,
):
    """Budget a scalar edge field combining sagitta + Cauchy-Schwarz volume curvature and regularized LFS.

    Combines linear sagitta density ``k_max / (8 * eps * h)`` for leading-edge normal fidelity
    with sublinear Cauchy-Schwarz volume-optimal curvature density ``c_vol * sqrt(k_max * h) / h^2``
    so moderate-curvature volume-enclosing bodies (fuselages, twin booms, nacelles) retain
    circumferential resolution without thin airfoil leading edges (k_max * h >> 1) blowing up.
    """
    if goal < 4:
        raise ValueError('Expected a positive surface face budget')
    unit_area = np.sqrt(3.)/4.
    edges, interior, i, j = hinges
    tri = x[f]
    a_tot = 0.5 * float(np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1).sum())
    h = float(np.sqrt(max(a_tot, 1e-30)/(unit_area*goal)))
    area, dual, nf, nv, curvature, _ = _curvature(x, f, edges, interior, i, j, h_smooth=h)

    # Pure-geometry Euclidean tubular neighborhood around 1D sharp-wedge creases (replaces 1-ring dilation).
    sharp_hinge = np.einsum('ij,ij->i', nf[i], nf[j]) < -0.10
    sharp_pts_l = []
    if np.any(sharp_hinge):
        sharp_pts_l.append(_sample_sharp_crease_points(x, edges[interior][sharp_hinge], 0.15 * h))
    has_thin_aft = (
        thin_aft_vertex_mask is not None
        and len(thin_aft_vertex_mask) == len(x)
        and bool(np.any(thin_aft_vertex_mask))
    )
    if has_thin_aft:
        sharp_pts_l.append(x[np.asarray(thin_aft_vertex_mask, dtype=bool)])
    sharp_v = np.zeros(len(x), dtype=bool)
    if sharp_pts_l:
        sp = np.vstack(sharp_pts_l)
        if len(sp) > 0:
            sharp_v = cKDTree(sp).query(x, k=1)[0] <= (0.55 * h)

    weight = _thickness_weight(x, f, nf, nv, h, edges, sharp_vertex_mask=sharp_v, scale=0.30)
    kh = np.maximum(curvature[:, 0] * h, 0.0)
    if has_thin_aft:
        # Sub-panel aft blunt-TE bevels/fillets collapse onto a single 1D TE seam; do not spend LE sagitta budget on them.
        kh = np.where(np.asarray(thin_aft_vertex_mask, dtype=bool), 0.0, kh)
    curv_inv2 = (kh / (8.0 * float(hausdorff_fraction)) + float(volume_curv_weight) * np.sqrt(kh)) / (h * h)
    lam1 = weight / (h * h) + curv_inv2
    if cavity_vertex_mask is not None and len(cavity_vertex_mask) == len(x) and np.any(cavity_vertex_mask):
        # Coarsen enclosed internal flow-through ducts so exterior lifting surfaces keep the budget.
        lam1 = np.where(cavity_vertex_mask, 0.22 / (h * h), lam1)

    raw1 = 1. / np.sqrt(np.maximum(lam1, 1e-30))
    smallest, largest = .16*h, 3.2*h

    seam_u = seam_v = seam_l = None
    base_seam_steps = 4.2 * np.sqrt(float(area.sum()))
    if seam_edges is not None and len(seam_edges) > 0:
        se = np.asarray(seam_edges, dtype=np.int64)
        seam_u, seam_v = se[:, 0], se[:, 1]
        seam_l = np.linalg.norm(x[seam_v] - x[seam_u], axis=1)

    # Match the area of the field that the native mesher actually receives,
    # after limiting its gradient, plus excess 1D inter-chart seam conformity overhead.
    target = goal/1.05**2
    lo, hi = np.log(smallest/raw1.max()), np.log(largest/raw1.min())
    for _ in range(22):
        scale = .5*(lo+hi)
        sizes = limit_size_gradient(np.clip(np.exp(scale)*raw1, smallest, largest), edges, lengths, grad_slope)
        complexity = np.sum(dual/(sizes*sizes))/unit_area
        if seam_l is not None:
            h_seam = np.maximum(0.5 * (sizes[seam_u] + sizes[seam_v]), 1e-30)
            extra_seam = max(0.0, float(np.sum(seam_l / h_seam) - base_seam_steps / h))
            eff_complexity = complexity + 0.37 * extra_seam
        else:
            eff_complexity = complexity
        if abs(eff_complexity/target-1.) <= .005:
            break
        if eff_complexity > target:
            lo = scale
        else:
            hi = scale

    eff_flat = max(float(flat_coarsen_factor), 1.0)
    if eff_flat > 1.001:
        # Coarsen flat interior panels without over-refining curved ridges beyond their target resolution.
        lam_c = weight / ((eff_flat * h) ** 2) + curv_inv2
        if cavity_vertex_mask is not None and len(cavity_vertex_mask) == len(x) and np.any(cavity_vertex_mask):
            lam_c = np.where(cavity_vertex_mask, 0.22 / (h * h), lam_c)
        raw_c = 1. / np.sqrt(np.maximum(lam_c, 1e-30))
        sizes_c = limit_size_gradient(np.clip(np.exp(scale) * raw_c, smallest, largest), edges, lengths, grad_slope)
        comp_c = np.sum(dual / (sizes_c * sizes_c)) / unit_area
        min_comp = 0.72 * target
        if comp_c < min_comp:
            lo2, hi2 = scale, scale + 0.75
            for _ in range(18):
                sc2 = 0.5 * (lo2 + hi2)
                sizes_c = limit_size_gradient(np.clip(np.exp(sc2) * raw_c, smallest, largest), edges, lengths, grad_slope)
                comp_c = np.sum(dual / (sizes_c * sizes_c)) / unit_area
                if abs(comp_c / min_comp - 1.0) <= 0.01:
                    break
                if comp_c > min_comp:
                    lo2 = sc2
                else:
                    hi2 = sc2
        sizes, complexity = sizes_c, comp_c
    return sizes, float(h), float(complexity)


def build_metric(x, f, goal, *, growth=1.2, max_direction_ratio=2.35,
                 metric_area_fraction=1., hausdorff_fraction=.055):
    """Construct a continuous P1 SPD field with a controlled metric area.

    Solve the monotonic complexity equation on the dense input. Bisection
    changes only the field, never remeshes a coarse intermediate surface.
    """
    if (goal < 4 or growth <= 1 or max_direction_ratio < 1
            or not 0 < metric_area_fraction <= 1 or hausdorff_fraction <= 0):
        raise ValueError('Invalid directional metric settings')
    edges, interior, i, j = hinges = _hinges(f)
    el = np.linalg.norm(x[edges[:, 0]]-x[edges[:, 1]], axis=1)
    unit_area = np.sqrt(3.)/4
    tri = x[f]
    a_tot = 0.5 * float(np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1).sum())
    h = float(np.sqrt(max(a_tot, 1e-30)/(unit_area*goal)))
    area, dual, nf, nv, curvature, direction = _curvature(x, f, edges, interior, i, j, h_smooth=h)
    tolerance = hausdorff_fraction*h
    metric_goal = metric_area_fraction*goal
    # Curvature weights are squared inverse lengths from the circular sagitta.
    # The capped thickness weight is a density preference, not a constraint
    # that every edge on a thin wing must be smaller than its skin thickness.
    weight = _thickness_weight(x, f, nf, nv, h, edges)
    lam = (weight[:, None]/h**2 + curvature/(8*tolerance))
    raw = 1/np.sqrt(lam)
    raw[:, 1] = np.minimum(raw[:, 1], max_direction_ratio*raw[:, 0])

    slope = growth-1.

    def evaluate(scale):
        lengths = np.clip(scale*raw, .12*h, 2.6*h)
        for j in range(2):
            lengths[:, j] = limit_size_gradient(lengths[:, j], edges, el, slope)
        return lengths, float((dual/(lengths[:, 0]*lengths[:, 1])).sum()/unit_area)

    lo, hi = .25, 8.
    scale = np.sqrt(float((dual/(raw[:, 0]*raw[:, 1])).sum()/unit_area)/metric_goal)
    for _ in range(9):
        lengths, size = evaluate(scale)
        if abs(size/metric_goal-1.) < .01:
            break
        if size > metric_goal:
            lo = scale
        else:
            hi = scale
        scale = np.clip(scale*np.sqrt(size/metric_goal), lo+.15*(hi-lo), hi-.15*(hi-lo))

    a, b = edges.T
    edge_gradient = float(np.max(np.abs(lengths[a]-lengths[b])/el[:, None], initial=0.))
    # Give the normal the coarser length to avoid introducing an artificial
    # small length when the backend interpolates between tilted tangent frames.
    inv_minor, inv_major = (lengths**-2).T
    tensor = (inv_major[:, None, None]*np.eye(3)
              + (inv_minor-inv_major)[:, None, None]*direction[:, :, None]*direction[:, None, :])
    return SurfaceMetric(tensor, lengths, h, tolerance, size, edge_gradient)


class RemeshRejected(ValueError):
    """Keep native evidence when a surface is inadmissible."""

    def __init__(self, message, diagnostics=None):
        super().__init__(message)
        self.diagnostics = {} if diagnostics is None else diagnostics

    def __reduce__(self):
        msg = self.args[0] if self.args else ""
        return (self.__class__, (msg, self.diagnostics))

