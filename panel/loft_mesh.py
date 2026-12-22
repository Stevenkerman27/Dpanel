"""Structured P1 exterior meshing, with fixed topology between design updates."""
from dataclasses import dataclass

import numpy as np

from .p1_lifting_g1 import _airfoil


@dataclass(frozen=True)
class MeshConfig:
    chord: int = 9
    span: int = 16
    half_body: int = 10
    clustering: float = .62
    taper_bias: float = .5
    reference_chord: float = 1.
    variable_chord: bool = True

    def __post_init__(self):
        if (min(self.chord, self.span, self.half_body) < 4 or not self.reference_chord > 0
                or not 0 <= self.clustering <= 1 or not 0 <= self.taper_bias <= 1):
            raise ValueError("Need at least four panels and spacing weights in [0,1]")

    def counts(self, chords):
        """h/c_ref = (c/c_ref)**bias / chord across the entire aircraft."""
        ratios = np.asarray(chords, float)/self.reference_chord
        if not np.all(np.isfinite(ratios) & (ratios > 0)):
            raise ValueError("Section chords must be finite and positive")
        if not self.variable_chord:
            return np.full(ratios.shape, self.chord)
        return np.maximum(4, np.rint(self.chord*ratios**(1-self.taper_bias)).astype(int))

    def fractions(self, count=None):
        u = np.linspace(0., 1., (count or self.chord)+1)
        return u + self.clustering*(.5*(1.-np.cos(np.pi*u))-u)

    def spanwise(self, knots, chords, count=None):
        """Equidistribute c**(-bias), preserving each planform break exactly."""
        samples = np.linspace(knots[0], knots[-1], 513)
        density = np.interp(samples, knots, chords)**(-self.taper_bias)
        cumulative = np.r_[0., np.cumsum(density[1:]+density[:-1])]
        breaks = np.interp(knots, samples, cumulative)
        count = self.span if count is None else count
        sizes = np.maximum(1, np.diff(np.rint(count*breaks/breaks[-1])).astype(int))
        target = np.concatenate([np.linspace(a, b, n, endpoint=False)
                                 for a, b, n in zip(breaks, breaks[1:], sizes)])
        return np.interp(np.r_[target, breaks[-1]], cumulative, samples)


PRESETS = {"screen": MeshConfig(6, 10, 7), "design": MeshConfig(),
           "check": MeshConfig(12, 22, 14)}


def triangulate(xyz, a, b, c, d, *, forced=None):
    """Maximise the worse triangle's scale-independent area/edge-squared score."""
    a, b, c, d = (v.ravel() for v in (a, b, c, d))
    def quality(i, j, k):
        u, v = xyz[j]-xyz[i], xyz[k]-xyz[i]
        return np.linalg.norm(np.cross(u, v), axis=1)/(
            u*u+v*v+(u-v)**2).sum(1)
    ac = np.minimum(quality(a,b,c), quality(a,c,d))
    bd = np.minimum(quality(a,b,d), quality(b,c,d))
    flip = bd > ac + 1e-12
    if forced is not None:
        fixed = forced.ravel()
        flip = np.where(fixed < 0, flip, fixed > 0)
    return np.vstack((np.column_stack((a, b, np.where(flip, d, c))),
                      np.column_stack((np.where(flip, b, a), c, d))))


def section_rings(config, sections, *, counts=None):
    """Sections: LE x, y, z, chord, t/c, roll in degrees, elliptic blend."""
    sections = np.asarray(sections, float)
    if counts is None:
        counts = config.counts(sections[:, 3])
    perimeters = []
    for n in counts:
        u = config.fractions(n)
        perimeters.append(np.r_[u[::-1], u[1:-1]])
    xi = np.concatenate(perimeters)
    x, y, z, chord, tc, roll, blend = np.repeat(sections, 2*np.asarray(counts), axis=0).T
    profile, _ = _airfoil(xi, thickness=tc)
    sign = np.repeat(np.tile([1., -1.], len(counts)), np.repeat(counts, 2))
    h = chord*((1-blend)*profile + blend*tc*np.sqrt(xi*(1-xi)))*sign
    h[(xi == 0.) | (xi == 1.)] = 0.
    roll = np.deg2rad(roll)
    points = np.column_stack((x+chord*xi, y-h*np.sin(roll), z+h*np.cos(roll)))
    points[y == 0., 1] = 0.
    return np.split(points, np.cumsum(counts[:-1])*2)


def ring_mesh(rings, *, cap=True, sharp=None):
    """Protect LE/TE panels, absorbing count changes inside each bank."""
    xyz = np.vstack(rings)
    ids = np.split(np.arange(len(xyz)), np.cumsum(list(map(len, rings[:-1]))))
    quads, extra = [], []
    for row, (left, right) in enumerate(zip(ids, ids[1:])):
        change = sharp is not None and sharp[row] != sharp[row+1]
        for side in (0, 1):
            def bank(idx):
                half = len(idx)//2
                return idx[(side*half + np.arange(half+1)) % len(idx)]
            a, b = bank(left), bank(right)
            n, m = len(a)-1, len(b)-1
            k = min(n, m)//2 if n != m else n
            for i in range(min(n, m)):
                if i == k:
                    continue
                ia = i if i < k else i+n-min(n, m)
                ib = i if i < k else i+m-min(n, m)
                forced = -1
                if change and ((side == 0 and i == 0) or (side == 1 and i == min(n,m)-1)):
                    forced = int(sharp[row+side])
                quads.append((a[ia], b[ib], b[ib+1], a[ia+1], forced))
            if n == m:
                continue
            # Reopen one central quad. For parallel rows the Delaunay
            # zipper advances the segment with the earlier projected midpoint.
            i = j = k
            end_a, end_b = n-min(n,m)+k+1, m-min(n,m)+k+1
            while i < end_a or j < end_b:
                if j == end_b or (i < end_a and
                        (xyz[a[i:i+2], 0].sum()-xyz[b[j:j+2], 0].sum())*(2*side-1) <= 0):
                    extra.append((a[i], b[j], a[i+1]))
                    i += 1
                else:
                    extra.append((a[i], b[j], b[j+1]))
                    j += 1
    a, b, c, d, fixed = np.asarray(quads).T
    faces = triangulate(xyz, a, b, c, d, forced=fixed)
    if extra:
        faces = np.vstack((faces, extra))
    if cap:
        tip = ids[-1]
        n = len(tip)//2
        i = np.arange(1, n-1)
        strips = triangulate(xyz, tip[i+1], tip[i], tip[-i], tip[-i-1])
        ends = [[tip[1], tip[0], tip[-1]], [tip[n], tip[n-1], tip[n+1]]]
        faces = np.vstack((faces, strips, ends))
    return xyz, faces


def loft(config, sections):
    rings = section_rings(config, sections)
    return ring_mesh(rings, cap=sections[-1][1] != 0., sharp=np.asarray(sections)[:, 6] == 0.)


def mirror_parts(parts):
    """Weld shared root rings, then reflect the positive-y surface once."""
    offsets = np.cumsum([0]+[len(x) for x, _ in parts])
    x = np.vstack([x for x, _ in parts])
    f = np.vstack([f+i for i, (_, f) in zip(offsets, parts)])
    _, unique, weld = np.unique(x, axis=0, return_index=True, return_inverse=True)
    x, f = x[unique], weld[f]
    half = x[:, 1] > 0.
    mirrored = np.arange(len(x))
    mirrored[half] = len(x)+np.arange(half.sum())
    return np.vstack((x, x[half]*[1., -1., 1.])), np.vstack((f, mirrored[f[:, ::-1]]))


def le_fractions(count, clustering=0.58):
    """Single-sided LE cosine-linear blend ``[count + 1]`` resolving LE without pinching TE."""
    n = int(count)
    if n < 2:
        raise ValueError(f"count must be >= 2, got {n}")
    t = np.linspace(0., 1., n + 1)
    u_cos = 1. - np.cos(0.5 * np.pi * t)
    u = t + float(clustering) * (u_cos - t)
    u[0] = 0.
    u[-1] = 1.
    return u


def oblique_spanwise(
    y_knots,
    x_le,
    x_te,
    *,
    span_count,
    reference_chord,
    taper_bias=0.42,
    oblique_weight=1.0,
):
    """Equidistribute sweep-aware oblique arc-length ``ds_eff * (c / c_ref)^(-taper_bias)``."""
    y_arr = np.asarray(y_knots, dtype=np.float64)
    le_arr = np.asarray(x_le, dtype=np.float64)
    te_arr = np.asarray(x_te, dtype=np.float64)
    if len(y_arr) < 2 or np.any(np.diff(y_arr) <= 0.):
        raise ValueError("y_knots must have length >= 2 and increase strictly")
    n_span = int(span_count)
    if n_span < 2:
        raise ValueError(f"span_count must be >= 2, got {n_span}")
    ch_arr = np.maximum(te_arr - le_arr, 1e-4)
    dy = np.diff(y_arr)
    ds_le = np.hypot(dy, np.diff(le_arr))
    ds_te = np.hypot(dy, np.diff(te_arr))
    ow = float(oblique_weight)
    ds_eff = (1. - ow) * dy + ow * np.maximum(ds_le, ds_te)
    ch_mid = 0.5 * (ch_arr[:-1] + ch_arr[1:])
    dens = ds_eff * (ch_mid / max(float(reference_chord), 1e-12)) ** (-float(taper_bias))
    cum = np.r_[0., np.cumsum(dens)]
    y_st = np.interp(np.linspace(0., float(cum[-1]), n_span + 1), cum, y_arr)
    y_st[0] = float(y_arr[0])
    y_st[-1] = float(y_arr[-1])
    return y_st


def smooth_chord_counts(counts, max_step=2, min_count=4):
    """Clamp chord counts and enforce ``|counts[j+1] - counts[j]| <= max_step``."""
    arr = np.maximum(int(min_count), np.asarray(counts, dtype=np.int64).copy())
    step = max(1, int(max_step))
    for j in range(1, len(arr)):
        if arr[j] > arr[j - 1] + step:
            arr[j] = arr[j - 1] + step
    for j in range(len(arr) - 2, -1, -1):
        if arr[j] > arr[j + 1] + step:
            arr[j] = arr[j + 1] + step
    return arr


def section_to_ring(x_chord, y_val, z_upper, z_lower, *, sym_tol=1e-12):
    """Build ``ring_mesh`` closed perimeter ``[2*N, 3]``: upper TE->LE, lower interior LE->TE."""
    xj = np.asarray(x_chord, dtype=np.float64)
    zu = np.asarray(z_upper, dtype=np.float64)
    zl = np.asarray(z_lower, dtype=np.float64)
    n = len(xj) - 1
    y_eff = 0. if abs(float(y_val)) <= float(sym_tol) else float(y_val)
    up = np.column_stack((xj[::-1], np.full(n + 1, y_eff), zu[::-1]))
    lo = np.column_stack((xj[1:-1], np.full(n - 1, y_eff), zl[1:-1]))
    return np.vstack((up, lo))


def loft_sections_symmetric(rings, *, cap=True, cap_bulge=0.90):
    """Loft +y section rings via native ``ring_mesh``, add beveled tip cap, mirror, and compact."""
    xh, fh = ring_mesh(rings, cap=False)
    if cap:
        tip_len = len(rings[-1])
        tip = np.arange(len(xh) - tip_len, len(xh))
        nc = tip_len // 2
        up_tip = tip[nc::-1]
        lo_tip = np.r_[tip[nc], tip[nc + 1 :], tip[0]]
        verts = list(xh)
        grid = np.empty((nc + 1, 3), dtype=np.int64)
        grid[0, :] = up_tip[0]
        grid[nc, :] = up_tip[nc]
        grid[:, 0] = up_tip
        grid[:, 2] = lo_tip
        bulge = float(cap_bulge)
        for i in range(1, nc):
            pu = xh[up_tip[i]]
            pl = xh[lo_tip[i]]
            xi = 0.5 * (pu[0] + pl[0])
            yi = float(pu[1])
            zm = 0.5 * (pu[2] + pl[2])
            ri = max(0.5 * (pu[2] - pl[2]), 1e-6)
            grid[i, 1] = len(verts)
            verts.append([xi, yi + bulge * ri, zm])
        xh2 = np.asarray(verts, dtype=np.float64)
        cap_f = []
        for b in range(2):
            cap_f.append([grid[1, b + 1], grid[0, 0], grid[1, b]])
        if nc > 2:
            a = grid[1:-2, :-1].ravel()
            bv = grid[2:-1, :-1].ravel()
            cv = grid[2:-1, 1:].ravel()
            dv = grid[1:-2, 1:].ravel()
            cap_f.extend(triangulate(xh2, a, bv, cv, dv).tolist())
        for b in range(2):
            cap_f.append([grid[nc - 1, b], grid[nc, 0], grid[nc - 1, b + 1]])
        fh2 = np.vstack((fh, np.asarray(cap_f, dtype=np.int64)))
        xyz, faces = mirror_parts([(xh2, fh2)])
    else:
        xyz, faces = mirror_parts([(xh, fh)])
    used, inv = np.unique(faces, return_inverse=True)
    if len(used) == len(xyz) and np.array_equal(used, np.arange(len(xyz))):
        return xyz, faces.astype(np.int64)
    return xyz[used].copy(), inv.reshape(faces.shape).astype(np.int64)


def slice_tri_surface_to_loft(
    pts,
    faces,
    *,
    chord=22,
    span=36,
    clustering=0.58,
    taper_bias=0.42,
    tip_clip=0.992,
    min_half_thickness_ratio=1.5e-4,
    max_count_step=2,
    kink_y=None,
):
    """Slice a watertight ``+y`` triangular CFD surface directly into a native ``loft_mesh`` wing."""
    from scipy.spatial import cKDTree

    pts_arr = np.asarray(pts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    tris = pts_arr[f_arr]
    y_max_raw = float(pts_arr[:, 1].max())
    p_tris = tris[tris.mean(axis=1)[:, 1] >= -0.02 * max(y_max_raw, 1.)]
    y_tip = y_max_raw * float(tip_clip)
    ty0_a = p_tris[:, :, 1].min(axis=1)
    ty1_a = p_tris[:, :, 1].max(axis=1)

    def _planform_at(yj):
        sub = p_tris[(ty0_a <= yj + 1e-5) & (ty1_a >= yj - 1e-5)]
        xs, zs = [], []
        for e0, e1 in ((0, 1), (1, 2), (2, 0)):
            y0, y1 = sub[:, e0, 1], sub[:, e1, 1]
            ce = ((y0 <= yj) & (y1 >= yj)) | ((y1 <= yj) & (y0 >= yj))
            if np.any(ce):
                dy = y1[ce] - y0[ce]
                safe_dy = np.where(np.abs(dy) > 1e-12, dy, 1.)
                t = np.clip(np.where(np.abs(dy) > 1e-12, (yj - y0[ce]) / safe_dy, 0.5), 0., 1.)
                xs.append(sub[ce, e0, 0] + t * (sub[ce, e1, 0] - sub[ce, e0, 0]))
                zs.append(sub[ce, e0, 2] + t * (sub[ce, e1, 2] - sub[ce, e0, 2]))
        xa = np.concatenate(xs)
        za = np.concatenate(zs)
        x0, x1 = float(xa.min()), float(xa.max())
        ch = max(x1 - x0, 1e-6)
        z0 = float(np.mean(za[xa <= x0 + 0.008 * ch]))
        z1 = float(np.mean(za[xa >= x1 - 0.008 * ch]))
        return x0, x1, z0, z1

    y_probe = np.linspace(0., y_tip, 181)
    pf_p = np.asarray([_planform_at(float(y)) for y in y_probe], dtype=np.float64)
    ch_p = np.maximum(pf_p[:, 1] - pf_p[:, 0], 1e-4)
    c_root = float(ch_p[0])
    y_st = oblique_spanwise(
        y_probe,
        pf_p[:, 0],
        pf_p[:, 1],
        span_count=int(span),
        reference_chord=c_root,
        taper_bias=float(taper_bias),
        oblique_weight=1.0,
    )
    if kink_y is not None and 0.1 * y_tip < float(kink_y) < 0.85 * y_tip:
        ky = float(kink_y)
        idx_near = int(np.argmin(np.abs(y_st[1:-1] - ky))) + 1
        mean_dy = y_tip / max(int(span), 1)
        if (ky - y_st[idx_near - 1] >= 0.45 * mean_dy) and (y_st[idx_near + 1] - ky >= 0.45 * mean_dy):
            y_st[idx_near] = ky

    pfs = np.asarray([_planform_at(float(y)) for y in y_st], dtype=np.float64)
    chords = np.maximum(pfs[:, 1] - pfs[:, 0], 1e-4)
    cfg = MeshConfig(
        chord=int(chord),
        span=int(span),
        half_body=10,
        clustering=float(clustering),
        taper_bias=float(taper_bias),
        reference_chord=c_root,
        variable_chord=True,
    )
    counts = smooth_chord_counts(cfg.counts(chords), max_step=int(max_count_step), min_count=4)

    cross = np.cross(p_tris[:, 1] - p_tris[:, 0], p_tris[:, 2] - p_tris[:, 0])
    p_nrm = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-30)
    up_tris = p_tris[p_nrm[:, 2] > 0.05]
    lo_tris = p_tris[p_nrm[:, 2] < -0.05]
    tree_u = cKDTree(up_tris[:, :, :2].mean(axis=1))
    tree_l = cKDTree(lo_tris[:, :, :2].mean(axis=1))
    ty0_u, ty1_u = up_tris[:, :, 1].min(axis=1), up_tris[:, :, 1].max(axis=1)
    ty0_l, ty1_l = lo_tris[:, :, 1].min(axis=1), lo_tris[:, :, 1].max(axis=1)
    tol = 1e-4 * max(y_tip, 1.)

    def _sample_skin(skin_tris, ty0, ty1, tree_fb, xq, yj, pick_max):
        sub = skin_tris[(ty0 - tol <= yj) & (yj <= ty1 + tol)]
        tx0 = sub[:, :, 0].min(axis=1)
        tx1 = sub[:, :, 0].max(axis=1)
        v0 = sub[:, 0, :2]
        v1 = sub[:, 1, :2] - v0
        v2 = sub[:, 2, :2] - v0
        det = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
        good = np.abs(det) > 1e-13
        z0 = sub[:, 0, 2]
        dz1 = sub[:, 1, 2] - z0
        dz2 = sub[:, 2, 2] - z0
        out = np.empty(len(xq), dtype=np.float64)
        for ki, x0f in enumerate(xq):
            cand = np.where(good & (tx0 - tol <= x0f) & (x0f <= tx1 + tol))[0]
            hit = False
            if len(cand):
                px = x0f - v0[cand, 0]
                py = yj - v0[cand, 1]
                u = (px * v2[cand, 1] - py * v2[cand, 0]) / det[cand]
                v = (v1[cand, 0] * py - v1[cand, 1] * px) / det[cand]
                ins = (u >= -2e-3) & (v >= -2e-3) & (u + v <= 1. + 2e-3)
                if np.any(ins):
                    ci = cand[ins]
                    zs = z0[ci] + u[ins] * dz1[ci] + v[ins] * dz2[ci]
                    out[ki] = float(zs.max() if pick_max else zs.min())
                    hit = True
            if not hit:
                _, nn = tree_fb.query([x0f, yj])
                out[ki] = float(skin_tris[int(nn), :, 2].mean())
        return out

    min_ht = float(min_half_thickness_ratio) * c_root
    rings = []
    for j, (yj, n_j) in enumerate(zip(y_st, counts)):
        x0, x1, z0, z1 = pfs[j]
        ch = max(x1 - x0, 1e-4)
        u = le_fractions(int(n_j), clustering)
        xj = x0 + ch * u
        zu_i = _sample_skin(up_tris, ty0_u, ty1_u, tree_u, xj[1:-1], float(yj), True)
        zl_i = _sample_skin(lo_tris, ty0_l, ty1_l, tree_l, xj[1:-1], float(yj), False)
        zm = 0.5 * (zu_i + zl_i)
        ht = np.maximum(0.5 * (zu_i - zl_i), min_ht)
        rings.append(section_to_ring(xj, float(yj), np.r_[z0, zm + ht, z1], np.r_[z0, zm - ht, z1]))
    return loft_sections_symmetric(rings, cap=True)
