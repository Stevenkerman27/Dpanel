"""Pure-NumPy surface mesh quality and leading-edge Cp continuity diagnostics for DPanel."""
from __future__ import annotations

import math

import numpy as np


def compute_mesh_quality_metrics(
    xyz: np.ndarray,
    faces: np.ndarray,
    *,
    smooth_cos_thresh: float = 0.85,
) -> dict[str, float]:
    """Compute triangle aspect ratio and smooth-neighbor area jump ratios.

    Aspect ratio uses ``emax^2 / (2 * area)`` (equilateral triangle = ``2 / sqrt(3) ≈ 1.155``).
    Area jumps are evaluated across shared edges whose adjacent face normals satisfy
    ``n_i · n_j >= smooth_cos_thresh`` so intentional wingtip/TE creases do not confound grading.
    """
    x = np.asarray(xyz, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    tris = x[f]
    e0 = np.linalg.norm(tris[:, 1] - tris[:, 0], axis=1)
    e1 = np.linalg.norm(tris[:, 2] - tris[:, 1], axis=1)
    e2 = np.linalg.norm(tris[:, 0] - tris[:, 2], axis=1)
    emax = np.maximum(np.maximum(e0, e1), e2)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    areas = 0.5 * area2
    normals = cross / np.maximum(area2[:, None], 1e-30)
    ar = (emax * emax) / np.maximum(area2, 1e-15)

    edge_owner: dict[tuple[int, int], int] = {}
    jumps: list[float] = []
    ct = float(smooth_cos_thresh)
    for fi, (a, b, c) in enumerate(f):
        ai, bi, ci = int(a), int(b), int(c)
        for u, v in ((ai, bi), (bi, ci), (ci, ai)):
            k = (u, v) if u < v else (v, u)
            prev = edge_owner.get(k)
            if prev is None:
                edge_owner[k] = fi
            elif float(np.dot(normals[fi], normals[prev])) >= ct:
                a1 = float(areas[fi])
                a2 = float(areas[prev])
                jumps.append(max(a1, a2) / max(min(a1, a2), 1e-15))
    j_arr = np.asarray(jumps, dtype=np.float64) if jumps else np.ones(1, dtype=np.float64)

    return {
        "n_faces": int(len(f)),
        "median_ar": float(np.median(ar)),
        "p95_ar": float(np.percentile(ar, 95)),
        "max_ar": float(np.max(ar)),
        "pct_ar_gt_15": float(100.0 * np.mean(ar > 15.0)),
        "p95_area_jump": float(np.percentile(j_arr, 95)),
        "p99_area_jump": float(np.percentile(j_arr, 99)),
        "max_area_jump": float(np.max(j_arr)),
    }


def compute_le_cp_jump_metrics(
    xyz: np.ndarray,
    faces: np.ndarray,
    cp: np.ndarray,
    *,
    nx_thresh: float = -0.10,
    smooth_cos_thresh: float = 0.70,
) -> dict[str, float]:
    """Measure adjacent same-side ``|dCp|`` jumps on leading-edge faces and globally smooth patches."""
    x = np.asarray(xyz, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    c_arr = np.asarray(cp, dtype=np.float64).reshape(-1)
    tris = x[f]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(area2[:, None], 1e-30)

    edge_owner: dict[tuple[int, int], int] = {}
    le_jumps: list[float] = []
    spanwise_le_jumps: list[float] = []
    smooth_jumps: list[float] = []
    ct = float(smooth_cos_thresh)
    nxl = float(nx_thresh)
    for fi, (a, b, c) in enumerate(f):
        ai, bi, ci = int(a), int(b), int(c)
        for u, v in ((ai, bi), (bi, ci), (ci, ai)):
            k = (u, v) if u < v else (v, u)
            prev = edge_owner.get(k)
            if prev is None:
                edge_owner[k] = fi
                continue
            ni = normals[fi]
            nj = normals[prev]
            if float(np.dot(ni, nj)) >= ct and float(ni[2] * nj[2]) > 0.0:
                dcp = abs(float(c_arr[fi] - c_arr[prev]))
                smooth_jumps.append(dcp)
                if min(float(ni[0]), float(nj[0])) < nxl:
                    le_jumps.append(dcp)
                if max(float(ni[0]), float(nj[0])) < nxl:
                    spanwise_le_jumps.append(dcp)

    s_arr = np.asarray(smooth_jumps, dtype=np.float64) if smooth_jumps else np.zeros(1, dtype=np.float64)
    l_arr = np.asarray(le_jumps, dtype=np.float64) if le_jumps else np.zeros(1, dtype=np.float64)
    sw_arr = np.asarray(spanwise_le_jumps, dtype=np.float64) if spanwise_le_jumps else np.zeros(1, dtype=np.float64)
    return {
        "le_edge_count": int(len(le_jumps)),
        "median_le_dcp": float(np.median(l_arr)),
        "p90_le_dcp": float(np.percentile(l_arr, 90)),
        "max_le_dcp": float(np.max(l_arr)),
        "p95_smooth_dcp": float(np.percentile(s_arr, 95)),
        "p90_spanwise_le_dcp": float(np.percentile(sw_arr, 90)),
        "max_spanwise_le_dcp": float(np.max(sw_arr)),
    }


def _vec_sat_2d_overlap(
    ta: np.ndarray,
    tb: np.ndarray,
    na: np.ndarray,
    margin: float,
) -> np.ndarray:
    """Vectorized 2D SAT overlap test on each pair's dominant projection plane."""
    m = len(ta)
    overlap = np.zeros(m, dtype=bool)
    if m == 0:
        return overlap
    ax_drop = np.argmax(np.abs(na), axis=1)
    for d in (0, 1, 2):
        sel = np.flatnonzero(ax_drop == d)
        if len(sel) == 0:
            continue
        axes = [k for k in (0, 1, 2) if k != d]
        pa = ta[sel][:, :, axes]
        pb = tb[sel][:, :, axes]
        disjoint = np.zeros(len(sel), dtype=bool)
        for poly in (pa, pb):
            for k in range(3):
                edge = poly[:, (k + 1) % 3] - poly[:, k]
                elen = np.hypot(edge[:, 0], edge[:, 1])
                valid = elen > 1e-30
                if not np.any(valid):
                    continue
                inv_l = np.where(valid, 1.0 / np.maximum(elen, 1e-30), 0.0)
                ax = np.empty_like(edge)
                ax[:, 0] = -edge[:, 1] * inv_l
                ax[:, 1] = edge[:, 0] * inv_l
                pa_p = np.einsum("mvi,mi->mv", pa, ax)
                pb_p = np.einsum("mvi,mi->mv", pb, ax)
                sep = (pa_p.max(axis=1) <= pb_p.min(axis=1) + margin) | (
                    pb_p.max(axis=1) <= pa_p.min(axis=1) + margin
                )
                disjoint |= valid & sep
        overlap[sel] = ~disjoint
    return overlap


def detect_self_intersecting_faces(
    xyz: np.ndarray,
    faces: np.ndarray,
    *,
    eps: float = 1e-10,
) -> np.ndarray:
    """Unified lock-free FP64 3D self-intersection and foldover detector.

    Handles all triangle-pair adjacencies (``n_shared >= 3, == 2, == 1, == 0``),
    degenerate faces, strict opposite-edge interior piercing on vertex fans,
    and near-coplanar overlaps via vectorized 2D SAT.
    """
    x = np.asarray(xyz, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    n_f = len(f)
    if n_f < 1:
        return np.zeros(0, dtype=np.int64)

    tris = x[f]  # [F, 3, 3]
    scale = max(float(np.ptp(x, axis=0).max()), 1e-12)
    tol = float(eps) * scale

    n_f_vec = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area2 = np.linalg.norm(n_f_vec, axis=1)
    dup_v = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 0])
    degen_mask = dup_v | (area2 <= 1e-30 * scale * scale)
    bad_faces_list: list[np.ndarray] = []
    if np.any(degen_mask):
        bad_faces_list.append(np.flatnonzero(degen_mask))
    u_f = n_f_vec / np.maximum(area2[:, None], 1e-30)

    if n_f < 2:
        return bad_faces_list[0] if bad_faces_list else np.zeros(0, dtype=np.int64)

    bb_min = tris.min(axis=1)
    bb_max = tris.max(axis=1)
    if float(np.max(bb_max - bb_min)) <= tol:
        return bad_faces_list[0] if bad_faces_list else np.zeros(0, dtype=np.int64)

    # 3D AABB sort-and-sweep along dominant axis: avoids O(N^2) blow-up when one large flat
    # triangle coexists with tens of thousands of fine leading-edge triangles.
    sweep_ax = int(np.argmax(np.ptp(0.5 * (bb_min + bb_max), axis=0)))
    ax1, ax2 = (sweep_ax + 1) % 3, (sweep_ax + 2) % 3
    order = np.argsort(bb_min[:, sweep_ax], kind="mergesort")
    bmin_s = bb_min[order]
    bmax_s = bb_max[order]
    s_starts = bmin_s[:, sweep_ax]
    s_ends = bmax_s[:, sweep_ax] + tol
    stop_idx = np.searchsorted(s_starts, s_ends, side="right")

    counts = np.maximum(0, stop_idx[:-1] - np.arange(1, n_f, dtype=np.int64))
    total_pairs = int(counts.sum())
    if total_pairs == 0:
        return bad_faces_list[0] if bad_faces_list else np.zeros(0, dtype=np.int64)
    if total_pairs <= 5_000_000:
        i_rep = np.repeat(np.arange(n_f - 1, dtype=np.int64), counts)
        offsets = np.cumsum(counts) - counts
        j_rep = np.arange(total_pairs, dtype=np.int64) - np.repeat(offsets, counts) + i_rep + 1
        ok = (
            (bmax_s[i_rep, ax1] >= bmin_s[j_rep, ax1] - tol)
            & (bmax_s[j_rep, ax1] >= bmin_s[i_rep, ax1] - tol)
            & (bmax_s[i_rep, ax2] >= bmin_s[j_rep, ax2] - tol)
            & (bmax_s[j_rep, ax2] >= bmin_s[i_rep, ax2] - tol)
        )
        if not np.any(ok):
            return bad_faces_list[0] if bad_faces_list else np.zeros(0, dtype=np.int64)
        ia = order[i_rep[ok]]
        ib = order[j_rep[ok]]
    else:
        ia_chunks: list[np.ndarray] = []
        ib_chunks: list[np.ndarray] = []
        for i in range(n_f - 1):
            hi = int(stop_idx[i])
            if hi <= i + 1:
                continue
            js = np.arange(i + 1, hi, dtype=np.int64)
            ok = (
                (bmax_s[i, ax1] >= bmin_s[js, ax1] - tol)
                & (bmax_s[js, ax1] >= bmin_s[i, ax1] - tol)
                & (bmax_s[i, ax2] >= bmin_s[js, ax2] - tol)
                & (bmax_s[js, ax2] >= bmin_s[i, ax2] - tol)
            )
            if np.any(ok):
                js_ok = js[ok]
                ia_chunks.append(np.full(len(js_ok), order[i], dtype=np.int64))
                ib_chunks.append(order[js_ok])
        if not ia_chunks:
            return bad_faces_list[0] if bad_faces_list else np.zeros(0, dtype=np.int64)
        ia = np.concatenate(ia_chunks)
        ib = np.concatenate(ib_chunks)

    # Skip pairs containing already-flagged degenerate triangles.
    if np.any(degen_mask):
        keep_p = (~degen_mask[ia]) & (~degen_mask[ib])
        ia, ib = ia[keep_p], ib[keep_p]
        if len(ia) == 0:
            return bad_faces_list[0]

    fa = f[ia]
    fb = f[ib]
    m00 = fa[:, 0:1] == fb
    m01 = fa[:, 1:2] == fb
    m02 = fa[:, 2:3] == fb
    shared_a = np.stack((m00.any(axis=1), m01.any(axis=1), m02.any(axis=1)), axis=1)
    n_shared = shared_a.sum(axis=1)

    # Case 1: duplicate triangles (n_shared >= 3)
    m3 = n_shared >= 3
    if np.any(m3):
        bad_faces_list.append(ia[m3])
        bad_faces_list.append(ib[m3])

    def _max_plane_dist(src_idx: np.ndarray, dst_idx: np.ndarray) -> np.ndarray:
        return np.max(
            np.abs(np.einsum("pvi,pi->pv", tris[dst_idx] - tris[src_idx][:, 0:1], u_f[src_idx])),
            axis=1,
        )

    # Case 2: edge-sharing folded duplicate flap (n_shared == 2).
    # Require strict coplanarity within tolerance so valid razor-cusped TEs are not flagged.
    m2 = n_shared == 2
    if np.any(m2):
        ia2, ib2 = ia[m2], ib[m2]
        ndot = np.einsum("ij,ij->i", u_f[ia2], u_f[ib2])
        cand2 = ndot < -0.999999
        if np.any(cand2):
            ia2, ib2 = ia2[cand2], ib2[cand2]
            copl2 = _max_plane_dist(ia2, ib2) <= max(tol, 1e-10 * scale)
            if np.any(copl2):
                ia2, ib2 = ia2[copl2], ib2[copl2]
                hit2 = _vec_sat_2d_overlap(tris[ia2], tris[ib2], u_f[ia2], margin=1e-7 * scale)
                if np.any(hit2):
                    bad_faces_list.append(ia2[hit2])
                    bad_faces_list.append(ib2[hit2])

    def _opp_seg_pierces_tris(
        p0: np.ndarray,
        p1: np.ndarray,
        dst_idx: np.ndarray,
        x_sh_pt: np.ndarray,
    ) -> np.ndarray:
        td = tris[dst_idx]
        v0 = td[:, 0]
        e1 = td[:, 1] - v0
        e2 = td[:, 2] - v0
        n_d = n_f_vec[dst_idx]
        area2_d = area2[dst_idx]
        d = p1 - p0
        h0 = np.einsum("ij,ij->i", p0 - v0, n_d)
        h1 = np.einsum("ij,ij->i", p1 - v0, n_d)
        plane_tol = tol * area2_d
        transverse = np.maximum(np.abs(h0), np.abs(h1)) > plane_tol
        straddle = transverse & (
            ((h0 >= -plane_tol) & (h1 <= plane_tol)) | ((h0 <= plane_tol) & (h1 >= -plane_tol))
        )
        hit = np.zeros(len(dst_idx), dtype=bool)
        cand = np.flatnonzero(straddle)
        if len(cand) == 0:
            return hit
        dc = d[cand]
        e1c = e1[cand]
        e2c = e2[cand]
        pvec = np.cross(dc, e2c)
        det = np.einsum("ij,ij->i", e1c, pvec)
        ok = np.abs(det) > 1e-10 * (area2_d[cand] * np.maximum(np.linalg.norm(dc, axis=1), 1e-30))
        if not np.any(ok):
            return hit
        cand = cand[ok]
        dc = dc[ok]
        inv_det = 1.0 / det[ok]
        tvec = p0[cand] - v0[cand]
        u = np.einsum("ij,ij->i", tvec, pvec[ok]) * inv_det
        qvec = np.cross(tvec, e1c[ok])
        v = np.einsum("ij,ij->i", dc, qvec) * inv_det
        t_param = np.einsum("ij,ij->i", e2c[ok], qvec) * inv_det
        bary_eps = -1e-7
        inside = (
            (u >= bary_eps)
            & (v >= bary_eps)
            & (u + v <= 1.0 - bary_eps)
            & (t_param >= -1e-7)
            & (t_param <= 1.0 + 1e-7)
        )
        if np.any(inside):
            p_hit = p0[cand[inside]] + np.clip(t_param[inside], 0.0, 1.0)[:, None] * dc[inside]
            away = np.linalg.norm(p_hit - x_sh_pt[cand[inside]], axis=1) > 1e-6 * scale
            hit[cand[inside][away]] = True
        return hit

    def _edges_pierce_tris(src_idx: np.ndarray, dst_idx: np.ndarray) -> np.ndarray:
        ts = tris[src_idx]
        td = tris[dst_idx]
        v0 = td[:, 0]
        e1 = td[:, 1] - v0
        e2 = td[:, 2] - v0
        n_d = n_f_vec[dst_idx]
        area2_d = area2[dst_idx]
        hit = np.zeros(len(src_idx), dtype=bool)
        for k0, k1 in ((0, 1), (1, 2), (2, 0)):
            p0 = ts[:, k0]
            d = ts[:, k1] - p0
            h0 = np.einsum("ij,ij->i", p0 - v0, n_d)
            h1 = np.einsum("ij,ij->i", ts[:, k1] - v0, n_d)
            plane_tol = tol * area2_d
            transverse = np.maximum(np.abs(h0), np.abs(h1)) > plane_tol
            straddle = transverse & (
                ((h0 >= -plane_tol) & (h1 <= plane_tol)) | ((h0 <= plane_tol) & (h1 >= -plane_tol))
            )
            cand = np.flatnonzero(straddle & (~hit))
            if len(cand) == 0:
                continue
            dc = d[cand]
            e1c = e1[cand]
            e2c = e2[cand]
            pvec = np.cross(dc, e2c)
            det = np.einsum("ij,ij->i", e1c, pvec)
            ok = np.abs(det) > 1e-10 * (area2_d[cand] * np.maximum(np.linalg.norm(dc, axis=1), 1e-30))
            if not np.any(ok):
                continue
            cand = cand[ok]
            dc = dc[ok]
            inv_det = 1.0 / det[ok]
            tvec = p0[cand] - v0[cand]
            u = np.einsum("ij,ij->i", tvec, pvec[ok]) * inv_det
            qvec = np.cross(tvec, e1c[ok])
            v = np.einsum("ij,ij->i", dc, qvec) * inv_det
            t_param = np.einsum("ij,ij->i", e2c[ok], qvec) * inv_det
            bary_eps = -1e-7
            inside = (
                (u >= bary_eps)
                & (v >= bary_eps)
                & (u + v <= 1.0 - bary_eps)
                & (t_param >= -1e-7)
                & (t_param <= 1.0 + 1e-7)
            )
            hit[cand[inside]] = True
        return hit

    # Case 3: vertex-sharing fan foldover (n_shared == 1) — only unshared opposite edges can pierce transversely.
    m1 = n_shared == 1
    if np.any(m1):
        ia1, ib1 = ia[m1], ib[m1]
        x_sh = tris[ia1, np.argmax(shared_a[m1], axis=1)]
        opp_a = tris[ia1][~shared_a[m1]].reshape(-1, 2, 3)
        shared_b = (fa[m1, :, None] == fb[m1, None, :]).any(axis=1)
        opp_b = tris[ib1][~shared_b].reshape(-1, 2, 3)
        hit1 = _opp_seg_pierces_tris(opp_b[:, 0], opp_b[:, 1], ia1, x_sh)
        rem1 = ~hit1
        if np.any(rem1):
            hit1[rem1] = _opp_seg_pierces_tris(opp_a[rem1, 0], opp_a[rem1, 1], ib1[rem1], x_sh[rem1])
        if np.any(hit1):
            bad_faces_list.append(ia1[hit1])
            bad_faces_list.append(ib1[hit1])
        rem1 = ~hit1
        if np.any(rem1):
            ia1r, ib1r = ia1[rem1], ib1[rem1]
            copl1 = _max_plane_dist(ia1r, ib1r) <= 1e-5 * scale
            if np.any(copl1):
                ia1c, ib1c = ia1r[copl1], ib1r[copl1]
                hit1c = _vec_sat_2d_overlap(tris[ia1c], tris[ib1c], u_f[ia1c], margin=1e-6 * scale)
                if np.any(hit1c):
                    bad_faces_list.append(ia1c[hit1c])
                    bad_faces_list.append(ib1c[hit1c])

    # Case 4: non-adjacent triangles (n_shared == 0), including T-grazing edge/vertex contact
    m0 = n_shared == 0
    if np.any(m0):
        ia0, ib0 = ia[m0], ib[m0]
        hit0 = _edges_pierce_tris(ia0, ib0)
        rem0 = ~hit0
        if np.any(rem0):
            hit0[rem0] = _edges_pierce_tris(ib0[rem0], ia0[rem0])
        if np.any(hit0):
            bad_faces_list.append(ia0[hit0])
            bad_faces_list.append(ib0[hit0])
        rem0 = ~hit0
        if np.any(rem0):
            ia0r, ib0r = ia0[rem0], ib0[rem0]
            copl0 = _max_plane_dist(ia0r, ib0r) <= 1e-5 * scale
            if np.any(copl0):
                ia0c, ib0c = ia0r[copl0], ib0r[copl0]
                hit0c = _vec_sat_2d_overlap(tris[ia0c], tris[ib0c], u_f[ia0c], margin=1e-8 * scale)
                if np.any(hit0c):
                    bad_faces_list.append(ia0c[hit0c])
                    bad_faces_list.append(ib0c[hit0c])

    if not bad_faces_list:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.concatenate(bad_faces_list))


DEFAULT_SURFACE_QUALITY_GATES: dict[str, float] = {
    "max_wall_faces": 4000,
    "max_area_drift_pct": 3.0,
    "max_volume_drift_pct": 3.0,
    "max_span_drift_pct": 0.25,
    "max_surface_dist_p95_pct": 1.0,
    "min_angle_deg": 8.0,
    "max_ar": 20.0,
    "max_p99_area_jump": 4.5,
}


def evaluate_surface_mesh_quality(
    src_points: np.ndarray,
    src_faces: np.ndarray,
    out_points: np.ndarray,
    out_faces: np.ndarray,
    *,
    target_faces: int | None = None,
    gates: dict[str, float] | None = None,
    certified_te_points: np.ndarray | None = None,
    check_fidelity: bool = True,
) -> dict[str, object]:
    """Five-tier pure-geometry quality & admission audit (G1..G5) for y >= 0 half-model skins.

    Zero dataset metadata, zero part tags, and zero aerodynamic solve dependency.
    """
    from scipy.spatial import cKDTree

    from .skin_mesh import _measures, positive_skin, topology
    from .universal_mesher import _check_manifold_stats, _closest_points_on_triangles

    eff_gates = dict(DEFAULT_SURFACE_QUALITY_GATES)
    if gates is not None:
        eff_gates.update(gates)

    x0, f0 = positive_skin(src_points, src_faces)
    p = np.asarray(out_points, dtype=np.float64)
    g = np.asarray(out_faces, dtype=np.int64)
    scale = max(float(np.ptp(x0, axis=0).max()), 1e-12)
    y0_tol = 1e-6 * scale

    failed: list[str] = []

    # --- G1: Topology & Half-Model Manifold ---
    sig0, _, _ = topology(x0, f0)
    m_stats = _check_manifold_stats(p, g, allow_y0_boundary=True, tol=y0_tol)
    has_neg_y = bool(len(p) > 0 and float(p[:, 1].min()) < -y0_tol)
    has_y0_cap = bool(len(g) > 0 and np.any(np.all(np.abs(p[g, 1]) <= y0_tol, axis=1)))
    try:
        sig_out, shell_labels, coherent = topology(p, g)
    except ValueError as exc:
        sig_out, shell_labels, coherent = (-1, -1, 0), np.zeros(len(g), dtype=np.int64), False
        failed.append(f"g1_topology_invalid:{exc}")

    si_faces = detect_self_intersecting_faces(p, g)
    n_si = int(len(si_faces))
    area_0, vol_0 = _measures(x0, f0)
    area_out, vol_out = _measures(p, g)
    shell_vols = np.bincount(shell_labels, weights=vol_out) if len(g) else np.zeros(0)
    inverted_shell = bool(len(shell_vols) == 0 or np.any(shell_vols <= 0.0))

    if not m_stats["watertight"]:
        failed.append("g1_non_watertight_half_manifold")
    if has_neg_y:
        failed.append("g1_negative_y_vertices")
    if has_y0_cap:
        failed.append("g1_artificial_symmetry_cap")
    if not coherent:
        failed.append("g1_incoherent_orientation")
    if sig_out[:2] != sig0[:2]:
        failed.append(f"g1_shell_or_loop_mismatch:{sig_out[:2]}!={sig0[:2]}")
    if inverted_shell:
        failed.append("g1_inverted_or_zero_volume_shell")
    if n_si > 0:
        failed.append(f"g1_self_intersection:{n_si}")

    # --- G2: Geometric Envelope Fidelity ---
    a0_sum = max(float(area_0.sum()), 1e-30)
    v0_sum = max(float(vol_0.sum()), 1e-30)
    span0 = max(float(x0[:, 1].max()), 1e-30)
    span_out = float(p[:, 1].max()) if len(p) else 0.0

    area_drift_pct = 100.0 * (float(area_out.sum()) / a0_sum - 1.0)
    vol_drift_pct = 100.0 * (float(vol_out.sum()) / v0_sum - 1.0)
    span_drift_pct = 100.0 * (span_out / span0 - 1.0)

    tri0 = x0[f0]
    av0_z = np.abs(np.cross(tri0[:, 1] - tri0[:, 0], tri0[:, 2] - tri0[:, 0])[:, 2])
    c_geom = float(av0_z.sum()) / (4.0 * span0)
    if not np.isfinite(c_geom) or c_geom <= 1e-9 * scale:
        c_geom = scale

    surf_dist_p95_pct = 0.0
    surf_dist_max_pct = 0.0
    le_normal_err_p95_deg = 0.0
    if check_fidelity and len(g) > 0 and len(f0) > 0:
        n_samp = min(2048, len(f0))
        s_idx = np.linspace(0, len(f0) - 1, n_samp, dtype=np.int64)
        s_tris = tri0[s_idx]
        s_ctrs = s_tris.mean(axis=1)
        s_cr = np.cross(s_tris[:, 1] - s_tris[:, 0], s_tris[:, 2] - s_tris[:, 0])
        s_w = np.linalg.norm(s_cr, axis=1)
        s_nrm = s_cr / np.maximum(s_w[:, None], 1e-30)

        d_tris = p[g]
        d_cr = np.cross(d_tris[:, 1] - d_tris[:, 0], d_tris[:, 2] - d_tris[:, 0])
        d_nrm = d_cr / np.maximum(np.linalg.norm(d_cr, axis=1, keepdims=True), 1e-30)
        k_q = min(16, len(g))
        near = cKDTree(d_tris.mean(axis=1)).query(s_ctrs, k=k_q)[1].reshape(n_samp, k_q)
        cp_proj, _ = _closest_points_on_triangles(np.repeat(s_ctrs, k_q, axis=0), d_tris[near.ravel()])
        dists = np.linalg.norm(cp_proj.reshape(n_samp, k_q, 3) - s_ctrs[:, None, :], axis=2)
        cos_n = np.einsum("ijk,ik->ij", d_nrm[near], s_nrm)
        pick = np.argmin(dists + 0.005 * c_geom * np.maximum(0.0, 1.0 - cos_n), axis=1)
        row_i = np.arange(n_samp)
        best_d = dists[row_i, pick] / c_geom
        best_ang = np.degrees(np.arccos(np.clip(cos_n[row_i, pick], -1.0, 1.0)))

        w_sum = max(float(s_w.sum()), 1e-30)
        ord_d = np.argsort(best_d)
        surf_dist_p95_pct = 100.0 * float(np.interp(0.95, np.cumsum(s_w[ord_d]) / w_sum, best_d[ord_d]))
        surf_dist_max_pct = 100.0 * float(best_d.max())

        nose_m = s_nrm[:, 0] < -0.55
        if np.any(nose_m):
            nw = s_w[nose_m]
            na = best_ang[nose_m]
            ord_a = np.argsort(na)
            le_normal_err_p95_deg = float(np.interp(0.95, np.cumsum(nw[ord_a]) / max(float(nw.sum()), 1e-30), na[ord_a]))

    if abs(area_drift_pct) > eff_gates["max_area_drift_pct"]:
        failed.append(f"g2_area_drift:{area_drift_pct:.3f}%")
    if abs(vol_drift_pct) > eff_gates["max_volume_drift_pct"]:
        failed.append(f"g2_volume_drift:{vol_drift_pct:.3f}%")
    if abs(span_drift_pct) > eff_gates["max_span_drift_pct"]:
        failed.append(f"g2_span_drift:{span_drift_pct:.3f}%")
    if surf_dist_p95_pct > eff_gates["max_surface_dist_p95_pct"]:
        failed.append(f"g2_surface_dist_p95:{surf_dist_p95_pct:.3f}%")

    # --- G3: Feature & trailing-edge resolution ---
    te_cov_pct = None
    te_height_ratio_p90 = None
    if len(g) > 0:
        d_tris = p[g]
        d_cr = np.cross(d_tris[:, 1] - d_tris[:, 0], d_tris[:, 2] - d_tris[:, 0])
        d_a2 = np.linalg.norm(d_cr, axis=1)
        d_n = d_cr / np.maximum(d_a2[:, None], 1e-30)

        u_e, v_e = g.ravel(), np.roll(g, -1, axis=1).ravel()
        e_min, e_max = np.minimum(u_e, v_e), np.maximum(u_e, v_e)
        e_keys = e_min * (len(p) + 1) + e_max
        ord_e = np.argsort(e_keys, kind="stable")
        same_e = np.diff(e_keys[ord_e]) == 0
        ia_e = ord_e[:-1][same_e] // 3
        ib_e = ord_e[1:][same_e] // 3
        eu_i = e_min[ord_e[:-1][same_e]]
        ev_i = e_max[ord_e[:-1][same_e]]

        cos_ab = np.einsum("ij,ij->i", d_n[ia_e], d_n[ib_e])
        sharp_m = cos_ab < -0.15  # dihedral > ~99 deg (wedge < ~81 deg)
        if np.any(sharp_m):
            el_s = np.maximum(np.linalg.norm(p[ev_i[sharp_m]] - p[eu_i[sharp_m]], axis=1), 1e-30)
            ha = d_a2[ia_e[sharp_m]] / el_s
            hb = d_a2[ib_e[sharp_m]] / el_s
            hr = np.maximum(ha / np.maximum(hb, 1e-30), hb / np.maximum(ha, 1e-30))
            te_height_ratio_p90 = float(np.percentile(hr, 90))
            if certified_te_points is not None and len(certified_te_points) > 0:
                sh_mids = 0.5 * (p[eu_i[sharp_m]] + p[ev_i[sharp_m]])
                h_ref = math.sqrt(float(area_out.sum()) / max(len(g) * math.sqrt(3.0) / 4.0, 1.0))
                d_te, _ = cKDTree(sh_mids).query(np.asarray(certified_te_points, dtype=np.float64), k=1)
                te_cov_pct = 100.0 * float(np.mean(d_te <= 0.85 * h_ref))

    # --- G4: Element Conditioning & Gradation ---
    q_m = compute_mesh_quality_metrics(p, g) if len(g) > 0 else {
        "n_faces": 0, "median_ar": 1e9, "p95_ar": 1e9, "max_ar": 1e9,
        "pct_ar_gt_15": 100.0, "p95_area_jump": 1e9, "p99_area_jump": 1e9, "max_area_jump": 1e9,
    }
    min_angle_deg = 0.0
    p01_angle_deg = 0.0
    if len(g) > 0:
        dt = p[g]
        e01, e12, e20 = dt[:, 1] - dt[:, 0], dt[:, 2] - dt[:, 1], dt[:, 0] - dt[:, 2]
        angs = np.stack(
            [
                np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), np.einsum("ij,ij->i", u, v)))
                for u, v in ((-e20, e01), (-e01, e12), (-e12, e20))
            ],
            axis=1,
        )
        f_min_ang = angs.min(axis=1)
        min_angle_deg = float(f_min_ang.min())
        p01_angle_deg = float(np.percentile(f_min_ang, 1))

    if min_angle_deg < eff_gates["min_angle_deg"]:
        failed.append(f"g4_min_angle:{min_angle_deg:.2f}deg")
    if q_m["max_ar"] > eff_gates["max_ar"]:
        failed.append(f"g4_max_ar:{q_m['max_ar']:.2f}")
    if q_m["p99_area_jump"] > eff_gates["max_p99_area_jump"]:
        failed.append(f"g4_p99_area_jump:{q_m['p99_area_jump']:.2f}")

    # --- G5: Budget ---
    max_wf = int(eff_gates["max_wall_faces"])
    if len(g) > max_wf or len(g) < 4:
        failed.append(f"g5_wall_face_limit:{len(g)}>{max_wf}")
    if target_faces is not None:
        lo_b = int(math.floor(0.60 * float(target_faces)))
        hi_b = min(max_wf, max(int(math.ceil(1.25 * float(target_faces))), int(target_faces) + 120))
        if not (lo_b <= len(g) <= hi_b):
            failed.append(f"g5_target_budget_miss:{len(g)}_not_in_[{lo_b},{hi_b}]")

    return {
        "passed": len(failed) == 0,
        "failed_gates": failed,
        "g1_manifold": {
            **m_stats,
            "source_topology": list(sig0),
            "output_topology": list(sig_out),
            "coherent": bool(coherent),
            "self_intersecting_faces": n_si,
        },
        "g2_fidelity": {
            "area_drift_pct": float(area_drift_pct),
            "volume_drift_pct": float(vol_drift_pct),
            "span_drift_pct": float(span_drift_pct),
            "surface_dist_p95_pct": float(surf_dist_p95_pct),
            "surface_dist_max_pct": float(surf_dist_max_pct),
            "le_normal_err_p95_deg": float(le_normal_err_p95_deg),
        },
        "g3_features": {
            "te_coverage_pct": te_cov_pct,
            "te_bank_height_ratio_p90": te_height_ratio_p90,
        },
        "g4_elements": {
            **q_m,
            "min_angle_deg": float(min_angle_deg),
            "p01_angle_deg": float(p01_angle_deg),
        },
        "g5_budget": {
            "n_faces": int(len(g)),
            "target_faces": int(target_faces) if target_faces is not None else None,
            "max_wall_faces": max_wf,
        },
    }

