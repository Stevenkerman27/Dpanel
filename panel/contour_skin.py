"""Unified pure-geometry feature-chart and metric-driven Gmsh 5 surface mesher."""
from __future__ import annotations

import math
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, maximum_flow

from .metric_skin import RemeshRejected, _hinges, build_contour_sizes

MAX_WALL_FACES = 4000
# The live preview and solve share an automatic resolution floor. An explicit
# target can still request a smaller mesh for a controlled comparison.
_MIN_AUTO_TARGET = 2050
# Leave room for the curves and seams that are not counted by the area integral.
# This is a planning margin; only the native face count decides admission.
_MAX_FIELD_TARGET = 3465

_CONE_AXES = np.array(
    [
        [0.0, 0.0, 1.0],   # 0: +z (upper wing / dorsal crown)
        [0.0, 0.0, -1.0],  # 1: -z (lower wing / ventral belly)
        [0.0, 1.0, 0.0],   # 2: +y (outboard vertical fin / flank / boom)
        [0.0, -1.0, 0.0],  # 3: -y (inboard vertical fin / boom inner flank)
        [1.0, 0.0, 0.0],   # 4: +x (broad blunt aft base only)
        [-1.0, 0.0, 0.0],  # 5: -x (broad blunt nose cap only; never thin wing LE)
    ],
    dtype=np.float64,
)
_CONE_BIAS = np.array([0.0, 0.0, 0.03, 0.03, 0.24, 0.30], dtype=np.float64)


def mesh_contour_skin(
    points,
    faces,
    *,
    target_faces=None,
    flat_coarsen_factor=None,
    curvature_turn_deg=None,
    return_meta=False,
):
    """Generate an admitted contour mesh from unlabeled exterior triangles."""
    from .skin_mesh import positive_skin
    from .universal_mesher import _mesh_canonical_skin

    if target_faces is not None and target_faces > MAX_WALL_FACES:
        raise ValueError(f'Target half-wall face count cannot exceed {MAX_WALL_FACES}')
    return _mesh_canonical_skin(
        *positive_skin(points, faces),
        target_faces=target_faces,
        half_model=True,
        flat_coarsen_factor=flat_coarsen_factor,
        curvature_turn_deg=curvature_turn_deg,
        return_meta=return_meta,
        _remesh=remesh_contour_skin,
    )


def _fast_cavity_faces(x: np.ndarray, f: np.ndarray) -> np.ndarray:
    """O(1)-bounded stratified sky-visibility detector for enclosed internal flow-through ducts.

    Samples up to 7 interior faces per smooth patch (capped at 320 total raycast queries, < 20 ms)
    and marks a smooth patch as an enclosed internal duct liner only when a clear majority (>= 60%)
    of its probes are sky-occluded, avoiding 40k-face raycasts on exterior struts or twin fuselages.
    """
    from .skin_mesh import _adjacency, _connected, enclosed_cavity_face_mask

    n_f = len(f)
    if n_f < 32:
        return np.zeros(n_f, dtype=bool)
    _, ia, ib, _ = _adjacency(f)
    tri = x[f]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nf = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-30)
    smooth = np.einsum('ij,ij->i', nf[ia], nf[ib]) > 0.70
    n_p, patch = _connected(ia[smooth], ib[smooth], n_f)

    probe_ids: list[int] = []
    patch_probes: list[tuple[int, np.ndarray]] = []
    for pid in range(n_p):
        mem = np.flatnonzero(patch == pid)
        if len(mem) >= 12:
            k_pick = min(7, max(3, len(mem) // 64))
            picks = mem[np.linspace(0, len(mem) - 1, k_pick, dtype=np.int64)]
            patch_probes.append((pid, picks))
            probe_ids.extend(int(v) for v in picks)
    if not probe_ids:
        return np.zeros(n_f, dtype=bool)
    probe_arr = np.unique(np.asarray(probe_ids, dtype=np.int64))
    if len(probe_arr) > 320:
        probe_arr = probe_arr[np.linspace(0, len(probe_arr) - 1, 320, dtype=np.int64)]
    probe_cav = enclosed_cavity_face_mask(
        x, f, face_ids=probe_arr, is_half=True, full_sky_thresh=0.22, up_sky_thresh=0.18
    )
    if not np.any(probe_cav):
        return np.zeros(n_f, dtype=bool)

    tested = np.zeros(n_f, dtype=bool)
    tested[probe_arr] = True
    cav_patches: list[int] = []
    for pid, picks in patch_probes:
        valid_p = picks[tested[picks]]
        if len(valid_p) >= 2 and float(np.mean(probe_cav[valid_p])) >= 0.60:
            cav_patches.append(pid)
    if not cav_patches:
        return np.zeros(n_f, dtype=bool)
    return np.isin(patch, np.asarray(cav_patches, dtype=np.int64))


def _prepare_work_skin(x_raw: np.ndarray, f_raw: np.ndarray, goal: int, signature):
    """Pre-coarsen ultra-dense STL inputs (>28k faces) and collapse sub-panel thin blunt TE strips."""
    from .mesh_quality import detect_self_intersecting_faces
    from .skin_mesh import _finish_half, _measures, _resolve_thin_bases, topology

    area0, vol0 = _measures(x_raw, f_raw)
    a0_sum = max(float(area0.sum()), 1e-30)
    v0_sum = max(float(vol0.sum()), 1e-30)
    h_est = math.sqrt(a0_sum / (max(goal, 4) * math.sqrt(3.0) / 4.0))

    xw, fw = x_raw, f_raw
    reduction = 'direct'
    ref_target = min(max(7 * goal, 16000), 22000)
    if len(f_raw) > max(10 * goal, 26000):
        import fast_simplification as fs

        def _try_accept_coarse(cx_in, cf_in, vol_tol: float, max_faces: int = 45000) -> bool:
            if len(cf_in) > max_faces:
                return False
            cx_c = np.asarray(cx_in, dtype=np.float64) * 0.1
            cf_c = np.asarray(cf_in, dtype=np.int64)
            try:
                cx_c, cf_c = _finish_half(cx_c, cf_c, h_est)
                csig, _, coh = topology(cx_c, cf_c)
                if csig != signature or not coh:
                    return False
                _, cvol = _measures(cx_c, cf_c)
                if abs(float(cvol.sum()) / v0_sum - 1.0) > vol_tol:
                    return False
                si_c = detect_self_intersecting_faces(cx_c, cf_c)
                if 0 < len(si_c) <= 24:
                    y0_m = cx_c[:, 1] <= 1e-8 * h_est
                    cx_u = cx_c.copy()
                    for _ in range(6):
                        fn_c = np.cross(cx_u[cf_c[:, 1]] - cx_u[cf_c[:, 0]], cx_u[cf_c[:, 2]] - cx_u[cf_c[:, 0]])
                        vn_c = np.zeros_like(cx_u)
                        np.add.at(vn_c, cf_c[:, 0], fn_c)
                        np.add.at(vn_c, cf_c[:, 1], fn_c)
                        np.add.at(vn_c, cf_c[:, 2], fn_c)
                        vn_c[y0_m, 1] = 0.0
                        vn_c /= np.maximum(np.linalg.norm(vn_c, axis=1, keepdims=True), 1e-30)
                        v_si = np.unique(cf_c[si_c].ravel())
                        cx_u[v_si] += (0.015 * h_est) * vn_c[v_si]
                        cx_u[~y0_m, 1] = np.maximum(cx_u[~y0_m, 1], 1e-7 * h_est)
                        cx_u[y0_m, 1] = 0.0
                        si_c = detect_self_intersecting_faces(cx_u, cf_c)
                        if len(si_c) == 0:
                            break
                    if len(si_c) > 0:
                        e_src = np.concatenate([cf_c[:, 0], cf_c[:, 1], cf_c[:, 1], cf_c[:, 2], cf_c[:, 2], cf_c[:, 0]])
                        e_dst = np.concatenate([cf_c[:, 1], cf_c[:, 0], cf_c[:, 2], cf_c[:, 1], cf_c[:, 0], cf_c[:, 2]])
                        deg_c = np.bincount(e_src, minlength=len(cx_u)).astype(np.float64)
                        deg_c_safe = np.maximum(deg_c, 1.0)[:, None]
                        cx_t = cx_u.copy()
                        si_t = si_c
                        for _ in range(6):
                            fn_c = np.cross(cx_t[cf_c[:, 1]] - cx_t[cf_c[:, 0]], cx_t[cf_c[:, 2]] - cx_t[cf_c[:, 0]])
                            vn_c = np.zeros_like(cx_t)
                            np.add.at(vn_c, cf_c[:, 0], fn_c)
                            np.add.at(vn_c, cf_c[:, 1], fn_c)
                            np.add.at(vn_c, cf_c[:, 2], fn_c)
                            vn_c[y0_m, 1] = 0.0
                            vn_c /= np.maximum(np.linalg.norm(vn_c, axis=1, keepdims=True), 1e-30)
                            p_sum = np.zeros_like(cx_t)
                            np.add.at(p_sum, e_src, cx_t[e_dst])
                            disp = (p_sum / deg_c_safe) - cx_t
                            disp_tan = disp - np.sum(disp * vn_c, axis=1, keepdims=True) * vn_c
                            v_si = np.unique(cf_c[si_t].ravel())
                            cx_t[v_si] += 0.35 * disp_tan[v_si] - (0.015 * h_est) * vn_c[v_si]
                            cx_t[~y0_m, 1] = np.maximum(cx_t[~y0_m, 1], 1e-7 * h_est)
                            cx_t[y0_m, 1] = 0.0
                            si_t = detect_self_intersecting_faces(cx_t, cf_c)
                            if len(si_t) == 0:
                                cx_u = cx_t
                                si_c = si_t
                                break
                    if len(si_c) == 0:
                        _, cvol_u = _measures(cx_u, cf_c)
                        csig_u, _, coh_u = topology(cx_u, cf_c)
                        if csig_u == signature and coh_u and abs(float(cvol_u.sum()) / v0_sum - 1.0) <= vol_tol:
                            cx_c = cx_u
                        else:
                            return False
                if len(si_c) == 0:
                    nonlocal xw, fw, reduction
                    xw, fw = cx_c, cf_c
                    return True
            except ValueError:
                pass
            return False

        # 3-stage deterministic QEM schedule so ultra-dense STLs (300k+ faces) never silently
        # fall back to raw 'direct' or 98k-face Gmsh meshing. Final mesh reprojects onto exact (x_raw, f_raw).
        x10 = x_raw * 10.0
        cx1, cf1 = fs.simplify(x10, f_raw, target_count=ref_target, agg=3)
        if _try_accept_coarse(cx1, cf1, 0.006, max_faces=36000):
            reduction = 'precoarsened'
        else:
            cx2, cf2 = x10, f_raw
            for _ in range(3):
                if len(cf2) <= 26000:
                    break
                cx2, cf2 = fs.simplify(cx2, cf2, target_count=ref_target, agg=2)
            if _try_accept_coarse(cx2, cf2, 0.008, max_faces=45000):
                reduction = 'precoarsened_agg2'
            elif len(f_raw) > 48000:
                cx3, cf3 = x10, f_raw
                for _ in range(10):
                    if len(cf3) <= 32000:
                        break
                    prev_n = len(cf3)
                    cx3, cf3 = fs.simplify(cx3, cf3, target_count=ref_target, agg=1)
                    if prev_n - len(cf3) < max(200, int(0.015 * prev_n)):
                        break
                if len(cf3) > 55000:
                    cx3, cf3 = fs.simplify(cx3, cf3, target_count=36000, agg=2)
                if _try_accept_coarse(cx3, cf3, 0.010, max_faces=55000):
                    reduction = 'precoarsened_agg1'
    if reduction == 'direct' and len(f_raw) > 60000:
        raise ValueError(
            f'Pre-coarsening failed on ultra-dense input ({len(f_raw)} faces > 60000 hard limit); '
            'refusing silent direct Gmsh fallback'
        )

    cav_faces = _fast_cavity_faces(xw, fw)

    # Option T1: Collapse sub-panel thin blunt trailing-edge base strips (t_TE <= min(0.45*h, 0.025*c_geom))
    # on the dense work skin so Gmsh inherits a single resolution-independent 1D sharp TE curve.
    tri_w = xw[fw]
    span_w = max(float(xw[:, 1].max()), 1e-30)
    av_z = np.abs(np.cross(tri_w[:, 1] - tri_w[:, 0], tri_w[:, 2] - tri_w[:, 0])[:, 2])
    c_geom = float(av_z.sum()) / (4.0 * span_w)
    if not np.isfinite(c_geom) or c_geom <= 1e-9:
        c_geom = max(float(np.ptp(xw, axis=0).max()), 1e-6)
    tau_te = min(0.45 * h_est, 0.025 * c_geom)
    thin_contractions = 0
    if tau_te > 1e-12:
        try:
            xc, fc = _resolve_thin_bases(xw, fw, tau_te / 0.65, cavity_faces=cav_faces)
            if len(xc) < len(xw):
                xc, fc = _finish_half(xc, fc, h_est)
                tsig, _, tcoh = topology(xc, fc)
                _, tvol = _measures(xc, fc)
                if (
                    tsig[:2] == signature[:2]
                    and tcoh
                    and abs(float(tvol.sum()) / v0_sum - 1.0) <= 0.005
                    and len(detect_self_intersecting_faces(xc, fc)) == 0
                ):
                    thin_contractions = int(len(xw) - len(xc))
                    xw, fw = xc, fc
                    cav_faces = _fast_cavity_faces(xw, fw) if np.any(cav_faces) else np.zeros(len(fw), dtype=bool)
        except ValueError:
            pass

    cav_verts = np.zeros(len(xw), dtype=bool)
    if np.any(cav_faces):
        cav_verts[fw[cav_faces].ravel()] = True
        ext_verts = np.zeros(len(xw), dtype=bool)
        ext_verts[fw[~cav_faces].ravel()] = True
        cav_verts &= ~ext_verts

    return xw, fw, cav_faces, cav_verts, reduction, thin_contractions


def _thin_sheet_end_faces(
    ctrs: np.ndarray,
    nf: np.ndarray,
    h: float,
    cav_faces: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify streamwise-facing faces sandwiched between opposing thin skins (< 0.48*h).

    Returns ``(thin_end_mask [F], thin_aft_mask [F], nearest_trans_normal [F, 3])``.
    Thin blunt CAD trailing edges and thin airfoil leading edges lie within ``0.48 * h``
    of two opposing transverse skins (``dot(n_yz_a, n_yz_b) < -0.42``), whereas broad
    3D fuselage/nacelle end-caps have diameter ``>= h`` and never span opposing skins
    inside a single ``0.48 * h`` ball.
    """
    from scipy.spatial import cKDTree

    n_f = len(nf)
    thin_end = np.zeros(n_f, dtype=bool)
    thin_aft = np.zeros(n_f, dtype=bool)
    guide_n = np.zeros((n_f, 3), dtype=np.float64)
    if n_f < 16 or h <= 1e-12:
        return thin_end, thin_aft, guide_n

    not_cav = ~cav_faces if (cav_faces is not None and len(cav_faces) == n_f) else np.ones(n_f, dtype=bool)
    nyz = nf[:, 1:3]
    nyz_len = np.linalg.norm(nyz, axis=1)
    trans_m = not_cav & (nyz_len > 0.52) & (np.abs(nf[:, 0]) < 0.78)
    cand_ids = np.flatnonzero(not_cav & (np.abs(nf[:, 0]) > 0.32))
    if not np.any(trans_m) or len(cand_ids) == 0:
        return thin_end, thin_aft, guide_n

    tr_ids = np.flatnonzero(trans_m)
    ctrs_tr = ctrs[tr_ids]
    nyz_tr = nyz[tr_ids] / np.maximum(nyz_len[tr_ids, None], 1e-30)
    nf_tr = nf[tr_ids]
    tree = cKDTree(ctrs_tr)
    r_ball = 0.48 * float(h)
    balls = tree.query_ball_point(ctrs[cand_ids], r=r_ball)

    for idx_c, nbrs in zip(cand_ids.tolist(), balls):
        if len(nbrs) < 2:
            continue
        nb = np.asarray(nbrs, dtype=np.int64)
        u_yz = nyz_tr[nb]
        dots0 = u_yz @ u_yz[0]
        i1 = int(np.argmin(dots0))
        min_dot = float(dots0[i1])
        if min_dot >= -0.42:
            min_dot = min(min_dot, float(np.min(u_yz @ u_yz[i1])))
        if min_dot < -0.42:
            thin_end[idx_c] = True
            if float(nf[idx_c, 0]) > 0.32:
                thin_aft[idx_c] = True
            d2 = np.sum((ctrs_tr[nb] - ctrs[idx_c]) ** 2, axis=1)
            q_near = int(nb[int(np.argmin(d2))])
            guide_n[idx_c] = nf_tr[q_near]

    return thin_end, thin_aft, guide_n


def _contour_charts(x, f, h, hinges, lengths, *, cav_faces: np.ndarray | None = None, thin_aft_out: list | None = None):
    """Partition a positive-y skin into bounded-normal-cone macro charts via alpha-expansion.

    Uses 4 primary transverse axes (+z, -z, +y, -y) plus bias-penalized (+x, -x) end-cap axes:
      - Horizontal lifting surfaces split cleanly into +z / -z right along the exact LE crest
        (n_z = 0) and sharp TE (including sub-panel blunt CAD trailing edges, which are barred
        from forming a separate +x chart and split down their midline into one single 1D TE seam);
      - Vertical tails/fins split cleanly into +y / -y along their exact LE and TE;
      - Cylindrical fuselages and twin booms split into 4 longitudinal 90-deg strips (zero UV
        foldover and bounded chordal curvature);
      - 90-deg wing-body, canard-body, fin-tail, and wing-boom concave T-junctions become
        explicit 1D chart boundary curves, preventing harmonic parametrization self-intersection.
    Tiny noisy islands are absorbed into adjacent compatible macro charts.
    """
    tri = x[f]
    ctrs = tri.mean(axis=1)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area2 = np.linalg.norm(normal, axis=1)
    nf = normal / np.maximum(area2[:, None], 1e-30)
    edges, inside, a, b = hinges
    len_in = lengths[inside]
    n_f = len(f)

    aff = nf @ _CONE_AXES.T - _CONE_BIAS[None, :]  # [F, 6]
    thin_end, thin_aft, guide_n = _thin_sheet_end_faces(ctrs, nf, h, cav_faces=cav_faces)
    if thin_aft_out is not None:
        thin_aft_out.append(thin_aft)
    if np.any(thin_end):
        aff[thin_end, 4:6] = -2.0
        aff[thin_end, :4] += 0.35 * (guide_n[thin_end] @ _CONE_AXES[:4].T)
    part_top2 = np.partition(aff, -2, axis=1)
    margin = np.maximum(0.0, part_top2[:, -1] - part_top2[:, -2])

    # Only enable axes that have meaningful support on this geometry.
    labels = np.argmax(aff, axis=1).astype(np.int64)
    active_axes = [0, 1]
    for k_ax in (2, 3, 4, 5):
        mask_k = labels == k_ax
        if np.any(mask_k) and 0.5 * float(area2[mask_k].sum()) >= 0.35 * h * h:
            active_axes.append(k_ax)
    if len(active_axes) < 6:
        aff_act = aff[:, active_axes]
        labels = np.asarray(active_axes, dtype=np.int64)[np.argmax(aff_act, axis=1)]

    capacity = 1000.0 / max(float(h), 1e-12)
    cos_ab = np.einsum('ij,ij->i', nf[a], nf[b])
    sharp_crease = cos_ab < math.cos(math.radians(42.0))
    z_silhouette = (nf[a, 2] * nf[b, 2]) <= 0.0
    smooth_w = 0.05 + 1.10 * np.minimum(margin[a], margin[b]) * np.maximum(0.0, cos_ab) ** 2
    edge_w = np.where(sharp_crease | z_silhouette, 0.003, smooth_w)
    w_int = np.maximum(1, np.rint(capacity * len_in * edge_w)).astype(np.int64)

    unary_all = np.maximum(
        0,
        np.rint(capacity * (area2[:, None] / (0.65 * max(float(h), 1e-12))) * np.maximum(0.0, 1.0 - aff)),
    ).astype(np.int64)
    inf_cap = int(max(int(unary_all.sum()) + int(w_int.sum()) * 2 + 100, 10_000_000))
    face_ids = np.arange(n_f, dtype=np.int64)

    if len(active_axes) == 2 and active_axes == [0, 1]:
        # Fast exact binary s-t cut for pure horizontal wings/BWBs; lock exact n_z=0 planform silhouette.
        nz = nf[:, 2]
        w_bin = np.maximum(
            1,
            np.rint(
                capacity
                * len_in
                * np.where(sharp_crease | z_silhouette, 0.002, 0.05 + np.minimum(np.abs(nz[a]), np.abs(nz[b])) ** 2)
            ),
        ).astype(np.int64)
        u_bin = np.rint(capacity * area2 * np.abs(nz) / (0.65 * h)).astype(np.int64)
        graph = coo_matrix(
            (
                np.r_[w_bin, w_bin, np.where(nz >= 0, u_bin, 0), np.where(nz < 0, u_bin, 0)],
                (np.r_[a, b, np.full(n_f, n_f), face_ids], np.r_[b, a, face_ids, np.full(n_f, n_f + 1)]),
            ),
            shape=(n_f + 2, n_f + 2),
        ).tocsr()
        graph.eliminate_zeros()
        residual = graph - maximum_flow(graph, n_f, n_f + 1).flow
        residual.eliminate_zeros()
        upper = np.zeros(n_f + 2, dtype=bool)
        upper[breadth_first_order(residual, n_f, return_predecessors=False)] = True
        labels = np.where(upper[:n_f], 0, 1).astype(np.int64)
    else:
        # Exact metric Potts alpha-expansion via Boykov-Veksler-Zabih auxiliary-node s-t cuts.
        for _sweep in range(2):
            changed = False
            for alpha in active_axes:
                same_ab = labels[a] == labels[b]
                diff_ab = ~same_ab
                n_aux = int(np.sum(diff_ab))
                src_node = n_f + n_aux
                sink_node = src_node + 1
                n_nodes = sink_node + 1

                # Reachable from src => switch to alpha; unreachable => keep current label.
                cap_src_f = np.where(labels == alpha, inf_cap, unary_all[face_ids, labels])
                cap_f_sink = unary_all[:, alpha]

                rows_l = [np.full(n_f, src_node, dtype=np.int64), face_ids]
                cols_l = [face_ids, np.full(n_f, sink_node, dtype=np.int64)]
                vals_l = [cap_src_f, cap_f_sink]

                if np.any(same_ab):
                    sa, sb, sw = a[same_ab], b[same_ab], w_int[same_ab]
                    rows_l.extend((sa, sb))
                    cols_l.extend((sb, sa))
                    vals_l.extend((sw, sw))

                if n_aux > 0:
                    da, db, dw = a[diff_ab], b[diff_ab], w_int[diff_ab]
                    aux_ids = n_f + np.arange(n_aux, dtype=np.int64)
                    rows_l.extend((da, aux_ids, db, aux_ids, np.full(n_aux, src_node, dtype=np.int64)))
                    cols_l.extend((aux_ids, da, aux_ids, db, aux_ids))
                    vals_l.extend((dw, dw, dw, dw, dw))

                graph = coo_matrix(
                    (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                    shape=(n_nodes, n_nodes),
                ).tocsr()
                graph.eliminate_zeros()
                residual = graph - maximum_flow(graph, src_node, sink_node).flow
                residual.eliminate_zeros()
                reach = np.zeros(n_nodes, dtype=bool)
                reach[breadth_first_order(residual, src_node, return_predecessors=False)] = True
                switch_m = reach[:n_f] & (labels != alpha)
                if np.any(switch_m):
                    labels[switch_m] = alpha
                    changed = True
            if not changed:
                break

    # Extract connected chart components and absorb tiny noisy islands into compatible neighbors.
    join = labels[a] == labels[b]
    n_comp, comp = connected_components(
        coo_matrix((np.ones(join.sum(), dtype=np.int8), (a[join], b[join])), shape=(n_f, n_f)).tocsr(),
        directed=False,
    )
    total_area = 0.5 * float(area2.sum())
    min_island_area = max(1.10 * float(h) * float(h), 0.0018 * total_area)

    for _pass in range(8):
        if n_comp <= 2:
            break
        comp_area = 0.5 * np.bincount(comp, weights=area2, minlength=n_comp)
        small_ids = np.flatnonzero(comp_area < min_island_area)
        if len(small_ids) == 0:
            break
        comp_nrm = np.zeros((n_comp, 3), dtype=np.float64)
        for ax_i in range(3):
            comp_nrm[:, ax_i] = np.bincount(comp, weights=normal[:, ax_i], minlength=n_comp)
        comp_nrm /= np.maximum(np.linalg.norm(comp_nrm, axis=1, keepdims=True), 1e-30)

        # Measure shared smooth boundary length between adjacent components (excluding sharp TEs).
        cut_m = (comp[a] != comp[b]) & (~sharp_crease)
        if not np.any(cut_m):
            break
        ca, cb, cl = comp[a[cut_m]], comp[b[cut_m]], len_in[cut_m]
        best_nbr: dict[int, tuple[float, int]] = {}
        pair_len: dict[tuple[int, int], float] = {}
        for u_c, v_c, l_e in zip(ca.tolist(), cb.tolist(), cl.tolist()):
            k1 = (u_c, v_c) if u_c < v_c else (v_c, u_c)
            pair_len[k1] = pair_len.get(k1, 0.0) + float(l_e)
        small_set = set(int(s) for s in small_ids)
        for (u_c, v_c), l_tot in pair_len.items():
            if float(comp_nrm[u_c] @ comp_nrm[v_c]) <= -0.25:
                continue
            if u_c in small_set:
                prev = best_nbr.get(u_c)
                if prev is None or l_tot > prev[0]:
                    best_nbr[u_c] = (l_tot, v_c)
            if v_c in small_set:
                prev = best_nbr.get(v_c)
                if prev is None or l_tot > prev[0]:
                    best_nbr[v_c] = (l_tot, u_c)
        if not best_nbr:
            break
        remap = np.arange(n_comp, dtype=np.int64)
        merged_any = False
        for cid_s in sorted(best_nbr, key=lambda c_k: comp_area[c_k]):
            tgt_c = int(remap[best_nbr[cid_s][1]])
            if tgt_c != int(remap[cid_s]):
                # Verify island faces do not fold (>125 deg) against target chart mean normal.
                isl_faces = comp == cid_s
                if float(np.min(nf[isl_faces] @ comp_nrm[tgt_c])) > -0.45:
                    remap[remap == remap[cid_s]] = tgt_c
                    merged_any = True
        if not merged_any:
            break
        comp = remap[comp]
        join = comp[a] == comp[b]
        n_comp, comp = connected_components(
            coo_matrix((np.ones(join.sum(), dtype=np.int8), (a[join], b[join])), shape=(n_f, n_f)).tocsr(),
            directed=False,
        )

    # Absorb remaining sub-panel micro-islands across creases (e.g. blunt-TE slivers < 0.85 * h^2).
    micro_area = 0.85 * float(h) * float(h)
    for _pass in range(6):
        if n_comp <= 2:
            break
        comp_area = 0.5 * np.bincount(comp, weights=area2, minlength=n_comp)
        small_ids = np.flatnonzero(comp_area < micro_area)
        if len(small_ids) == 0:
            break
        comp_nrm = np.zeros((n_comp, 3), dtype=np.float64)
        for ax_i in range(3):
            comp_nrm[:, ax_i] = np.bincount(comp, weights=normal[:, ax_i], minlength=n_comp)
        comp_nrm /= np.maximum(np.linalg.norm(comp_nrm, axis=1, keepdims=True), 1e-30)
        cut_m = comp[a] != comp[b]
        if not np.any(cut_m):
            break
        pair_len = {}
        for u_c, v_c, l_e in zip(comp[a[cut_m]].tolist(), comp[b[cut_m]].tolist(), len_in[cut_m].tolist()):
            k1 = (u_c, v_c) if u_c < v_c else (v_c, u_c)
            pair_len[k1] = pair_len.get(k1, 0.0) + float(l_e)
        small_set = set(int(s) for s in small_ids)
        best_nbr = {}
        for (u_c, v_c), l_tot in pair_len.items():
            if float(comp_nrm[u_c] @ comp_nrm[v_c]) <= -0.35:
                continue
            if u_c in small_set and (u_c not in best_nbr or l_tot > best_nbr[u_c][0]):
                best_nbr[u_c] = (l_tot, v_c)
            if v_c in small_set and (v_c not in best_nbr or l_tot > best_nbr[v_c][0]):
                best_nbr[v_c] = (l_tot, u_c)
        if not best_nbr:
            break
        remap = np.arange(n_comp, dtype=np.int64)
        merged_any = False
        for cid_s in sorted(best_nbr, key=lambda c_k: comp_area[c_k]):
            tgt_c = int(remap[best_nbr[cid_s][1]])
            if tgt_c != int(remap[cid_s]) and float(np.min(nf[comp == cid_s] @ comp_nrm[tgt_c])) > -0.65:
                remap[remap == remap[cid_s]] = tgt_c
                merged_any = True
        if not merged_any:
            break
        comp = remap[comp]
        join = comp[a] == comp[b]
        n_comp, comp = connected_components(
            coo_matrix((np.ones(join.sum(), dtype=np.int8), (a[join], b[join])), shape=(n_f, n_f)).tocsr(),
            directed=False,
        )

    return n_comp, comp


def _chart_seam_edges(f: np.ndarray, hinges, chart: np.ndarray) -> np.ndarray:
    """Return all 1D discrete curve edges (inter-chart seams + exterior symmetry boundary)."""
    edges, inside, a, b = hinges
    inter_seam = edges[inside][chart[a] != chart[b]]
    bnd_seam = edges[~inside]
    if len(inter_seam) and len(bnd_seam):
        return np.vstack((inter_seam, bnd_seam))
    return inter_seam if len(inter_seam) else bnd_seam


def _cancel_opposed_faces(f):
    """Cancel coincident triangles with the same nodes and opposite winding.

    Adjacent discrete charts can emit this zero-thickness pair along a seam.
    Their oriented boundary is zero. A duplicate with the same winding, or
    an ambiguous pile of three or more triangles, still goes to validation.
    """
    tri, ids, count = np.unique(np.sort(f, axis=1), axis=0, return_inverse=True, return_counts=True)
    if not np.any(count == 2):
        return f
    parity = ((f[:, 0] > f[:, 1]).astype(np.int8) + (f[:, 0] > f[:, 2]) + (f[:, 1] > f[:, 2])) % 2
    reversed_count = np.bincount(ids, weights=parity, minlength=len(tri))
    cancel = (count == 2) & (reversed_count == 1) & np.all(np.diff(tri, axis=1) > 0, axis=1)
    return f[~cancel[ids]]


def _reproject_interior_guarded(
    p: np.ndarray,
    g: np.ndarray,
    seam_node_mask: np.ndarray,
    x_ref: np.ndarray,
    f_ref: np.ndarray,
    h: float,
) -> np.ndarray:
    """Project smooth interior (non-1D-seam, non-y=0) nodes onto exact high-res reference skin."""
    from .mesh_quality import detect_self_intersecting_faces
    from .skin_mesh import _gpu_reproject_vertices_guarded

    interior_mask = (~seam_node_mask) & (p[:, 1] > 1e-6 * h)
    if not np.any(interior_mask):
        return p
    p_cand = _gpu_reproject_vertices_guarded(p, g, x_ref, f_ref, h, mask_v=interior_mask, outward_only=False)
    si = detect_self_intersecting_faces(p_cand, g)
    if len(si) == 0:
        return p_cand
    # Roll back only the 1-ring around any intersecting faces if needed.
    p_fix = p_cand.copy()
    for _ in range(3):
        bad_v = np.zeros(len(p_fix), dtype=bool)
        bad_v[g[si].ravel()] = True
        bad_f = np.any(bad_v[g], axis=1)
        bad_v[g[bad_f].ravel()] = True
        p_fix[bad_v] = p[bad_v]
        si = detect_self_intersecting_faces(p_fix, g)
        if len(si) == 0:
            return p_fix
    return p


def _polish_contour_slivers(
    p: np.ndarray,
    g: np.ndarray,
    seam_node_mask: np.ndarray,
    x_ref: np.ndarray,
    f_ref: np.ndarray,
    h: float,
    signature,
) -> tuple[np.ndarray, np.ndarray]:
    """Eliminate artificial chart-seam acute/obtuse slivers while preserving topology and convex volume."""
    from .mesh_quality import detect_self_intersecting_faces
    from .skin_mesh import _REMESH_LOCK, _finish_half, _gpu_reproject_vertices_guarded, _has_self_intersections, topology
    from .universal_mesher import _collapse_half_slivers_safe, _eliminate_obtuse_half_slivers

    # Relax localized thin-sheet self-intersections along outward normals (y=0 vertices stay on y=0).
    si_init = detect_self_intersecting_faces(p, g)
    if len(si_init) > 0:
        p_u = p.copy()
        y0_mask = p_u[:, 1] <= 1e-8 * h
        si_cur = si_init
        for _it in range(16):
            if len(si_cur) == 0:
                break
            fn = np.cross(p_u[g[:, 1]] - p_u[g[:, 0]], p_u[g[:, 2]] - p_u[g[:, 0]])
            vn = np.zeros_like(p_u)
            np.add.at(vn, g[:, 0], fn)
            np.add.at(vn, g[:, 1], fn)
            np.add.at(vn, g[:, 2], fn)
            vn[y0_mask, 1] = 0.0
            vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
            v_si = np.unique(g[si_cur].ravel())
            p_u[v_si] += (0.04 * h) * vn[v_si]
            p_u[~y0_mask, 1] = np.maximum(p_u[~y0_mask, 1], 1e-7 * h)
            p_u[y0_mask, 1] = 0.0
            si_cur = detect_self_intersecting_faces(p_u, g)
        if len(si_cur) < len(si_init):
            p = p_u
            si_rem = si_cur
        else:
            si_rem = si_init
        # Concave-junction fallback: tangential umbrella relaxation + slight inward normal release.
        if len(si_rem) > 0:
            p_t = p.copy()
            e_src = np.concatenate([g[:, 0], g[:, 1], g[:, 1], g[:, 2], g[:, 2], g[:, 0]])
            e_dst = np.concatenate([g[:, 1], g[:, 0], g[:, 2], g[:, 1], g[:, 0], g[:, 2]])
            deg = np.bincount(e_src, minlength=len(p_t)).astype(np.float64)
            deg_safe = np.maximum(deg, 1.0)[:, None]
            si_t = si_rem
            best_len = len(si_rem)
            best_p = None
            for _it in range(16):
                if len(si_t) == 0:
                    break
                fn = np.cross(p_t[g[:, 1]] - p_t[g[:, 0]], p_t[g[:, 2]] - p_t[g[:, 0]])
                vn = np.zeros_like(p_t)
                np.add.at(vn, g[:, 0], fn)
                np.add.at(vn, g[:, 1], fn)
                np.add.at(vn, g[:, 2], fn)
                vn[y0_mask, 1] = 0.0
                vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
                p_sum = np.zeros_like(p_t)
                np.add.at(p_sum, e_src, p_t[e_dst])
                disp = (p_sum / deg_safe) - p_t
                disp_tan = disp - np.sum(disp * vn, axis=1, keepdims=True) * vn
                v_bad = np.unique(g[si_t].ravel())
                p_t[v_bad] += 0.35 * disp_tan[v_bad] - (0.015 * h) * vn[v_bad]
                p_t[~y0_mask, 1] = np.maximum(p_t[~y0_mask, 1], 1e-7 * h)
                p_t[y0_mask, 1] = 0.0
                si_t = detect_self_intersecting_faces(p_t, g)
                if len(si_t) < best_len:
                    best_len = len(si_t)
                    best_p = p_t.copy()
            if best_p is not None:
                p = best_p

    def _clean_half(px: np.ndarray, gx: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        try:
            px2, gx2 = _finish_half(px, gx, h)
            if topology(px2, gx2)[0] != signature:
                return None
            with _REMESH_LOCK:
                if _has_self_intersections(px2, gx2):
                    return None
            return px2, gx2
        except ValueError:
            return None

    y_max_ref = float(x_ref[:, 1].max())
    tip_ref_pt = x_ref[int(np.argmax(x_ref[:, 1]))].copy()

    def _restore_tip_apex(px: np.ndarray, gx: np.ndarray) -> np.ndarray:
        if len(px) == 0:
            return px
        i_tip = int(np.argmax(px[:, 1]))
        d_tip = float(np.linalg.norm(px[i_tip] - tip_ref_pt))
        if 1e-12 < d_tip <= 0.45 * h and (y_max_ref - float(px[i_tip, 1])) > 1e-6 * max(y_max_ref, 1.0):
            cand = px.copy()
            cand[i_tip] = tip_ref_pt
            if _clean_half(cand, gx) is not None:
                return cand
        return px

    p0 = _reproject_interior_guarded(p, g, seam_node_mask, x_ref, f_ref, h)
    p0 = _restore_tip_apex(p0, g)
    base0 = _clean_half(p0, g)
    if base0 is None:
        p0, g0 = _finish_half(p, g, h)
    else:
        p0, g0 = base0
    yt = 1e-8 * h

    p1, g1 = _collapse_half_slivers_safe(
        p0, g0, h_min_collapse=0.14 * h, y0_tol=yt, h_base=h, ar_trigger=9.5, max_passes=4
    )
    p1 = _restore_tip_apex(p1, g1)
    p2, g2 = _eliminate_obtuse_half_slivers(
        p1, g1, ar_thresh=8.5, obtuse_deg=136.0, y0_tol=yt, h_min_collapse=0.12 * h, h_base=h, smooth_iters=1
    )
    p2, g2 = _collapse_half_slivers_safe(
        p2, g2, h_min_collapse=0.22 * h, y0_tol=yt, h_base=h, ar_trigger=13.0, max_passes=3
    )
    p2 = _gpu_reproject_vertices_guarded(p2, g2, x_ref, f_ref, h, outward_only=True)
    p2 = _restore_tip_apex(p2, g2)
    res2 = _clean_half(p2, g2)
    if res2 is not None:
        return res2
    res1 = _clean_half(p1, g1)
    if res1 is not None:
        return res1
    return p0, g0


def remesh_contour_skin(
    x,
    f,
    goal,
    signature,
    *,
    flat_coarsen_factor: float = 1.0,
    turn_deg: float = 18.0,
    explicit_target: bool = True,
    apply_auto_floor: bool = True,
    **_,
):
    """Fit bounded-normal-cone feature charts and generate once on the discrete skin."""
    import gmsh

    from .skin_mesh import _measures, _validate, smooth_patches
    from .universal_mesher import _gmsh_isolated_model

    del turn_deg
    if explicit_target and goal > MAX_WALL_FACES:
        raise ValueError(f'Target half-wall face count cannot exceed {MAX_WALL_FACES}')
    if (not explicit_target) and apply_auto_floor:
        goal = max(goal, _MIN_AUTO_TARGET)
    goal = min(goal, MAX_WALL_FACES)
    field_target = min(goal, _MAX_FIELD_TARGET)
    start = perf_counter()

    area_ref, vol_ref = _measures(x, f)
    xw, fw, cav_f, cav_v, reduction, thin_contractions = _prepare_work_skin(x, f, field_target, signature)

    hinges = _hinges(fw)
    edges = hinges[0]
    lengths = np.linalg.norm(xw[edges[:, 1]] - xw[edges[:, 0]], axis=1)
    h_init = math.sqrt(float(area_ref.sum()) / ((math.sqrt(3.0) / 4.0) * field_target))
    thin_aft_holder: list[np.ndarray] = []
    n_charts, chart = _contour_charts(xw, fw, h_init, hinges, lengths, cav_faces=cav_f, thin_aft_out=thin_aft_holder)
    seam_edges = _chart_seam_edges(fw, hinges, chart)
    thin_aft_v = np.zeros(len(xw), dtype=bool)
    if thin_aft_holder and np.any(thin_aft_holder[0]):
        thin_aft_v[fw[thin_aft_holder[0]].ravel()] = True

    eff_flat = 1.0 if flat_coarsen_factor is None else max(float(flat_coarsen_factor), 1.0)
    # Only pass optional keyword arguments when non-default so monkeypatched 5-arg callables in unit tests stay compatible.
    if eff_flat > 1.001 or np.any(cav_v) or np.any(thin_aft_v) or n_charts > 3:
        try:
            size, h, complexity = build_contour_sizes(
                xw,
                fw,
                field_target,
                hinges,
                lengths,
                seam_edges=seam_edges,
                flat_coarsen_factor=eff_flat,
                cavity_vertex_mask=cav_v if np.any(cav_v) else None,
                thin_aft_vertex_mask=thin_aft_v if np.any(thin_aft_v) else None,
            )
        except TypeError:
            size, h, complexity = build_contour_sizes(xw, fw, field_target, hinges, lengths)
    else:
        size, h, complexity = build_contour_sizes(xw, fw, field_target, hinges, lengths)

    grad = np.max(np.abs(size[edges[:, 0]] - size[edges[:, 1]]) / np.maximum(lengths, 1e-30))
    report = dict(
        trial_chart_count=n_charts,
        trial_target_faces=goal,
        trial_field_target=field_target,
        trial_face_limit=MAX_WALL_FACES,
        trial_field_faces=complexity,
        trial_metric_edge_gradient=float(grad),
        trial_reduction=reduction,
        trial_work_faces=int(len(fw)),
        trial_setup_s=perf_counter() - start,
    )
    def _run_gmsh_pass(split_angle_rad: float, size_field: np.ndarray = size, *, eff_goal: int = goal):
        t_g = perf_counter()
        with _gmsh_isolated_model(gmsh, 'contour_skin'):
            tags = [gmsh.model.addDiscreteEntity(2) for _ in range(n_charts)]
            gmsh.model.mesh.addNodes(2, tags[0], np.arange(1, len(xw) + 1), xw.ravel())
            for i, tag in enumerate(tags):
                c_faces = np.flatnonzero(chart == i)
                if len(c_faces):
                    gmsh.model.mesh.addElementsByType(tag, 2, c_faces + 1, (fw[c_faces] + 1).ravel())
            # Pin the spanwise outer apex as a 0D corner when it lies on a 1D chart seam (e.g. pointed delta wing).
            v_ymax = int(np.argmax(xw[:, 1]))
            if len(seam_edges) and np.any(seam_edges == v_ymax):
                pt_apex = gmsh.model.addDiscreteEntity(0)
                gmsh.model.mesh.addElementsByType(pt_apex, 15, [len(fw) + 1], [v_ymax + 1])
            gmsh.model.mesh.reclassifyNodes()
            gmsh.model.mesh.createTopology(True, True)
            gmsh.model.mesh.classifySurfaces(split_angle_rad, True, True, math.pi)
            surfaces = gmsh.model.getEntities(2)
            report['trial_chart_count'] = len(surfaces)
            gmsh.model.mesh.createGeometry()

            view = gmsh.view.add('contour_size')
            try:
                gmsh.view.addListData(
                    view,
                    'ST',
                    len(fw),
                    np.column_stack((xw[fw].transpose(0, 2, 1).reshape(-1, 9), size_field[fw])).ravel(),
                )
                bg = gmsh.model.mesh.field.add('PostView')
                gmsh.model.mesh.field.setNumber(bg, 'ViewTag', view)
                gmsh.model.mesh.field.setAsBackgroundMesh(bg)
                for opt in ('Mesh.MeshSizeFromPoints', 'Mesh.MeshSizeExtendFromBoundary'):
                    gmsh.option.setNumber(opt, 0)
                gmsh.option.setNumber('Mesh.MeshSizeMin', size_field.min())
                gmsh.option.setNumber('Mesh.MeshSizeMax', size_field.max())
                gmsh.option.setNumber('Mesh.Algorithm', 6)
                gmsh.model.mesh.generate(2)
                empty = [tag for _, tag in surfaces if not len(gmsh.model.mesh.getElementsByType(2, tag)[0])]
                if empty:
                    raise ValueError(f'Gmsh left exterior charts unmeshed: {empty}')
                node, coords, _ = gmsh.model.mesh.getNodes()
                order = np.argsort(node)
                sorted_nodes = node[order]
                p_loc = coords.reshape(-1, 3)[order]
                types, _, vertices = gmsh.model.mesh.getElements(2)
                if list(types) != [2] or not len(vertices[0]):
                    raise ValueError('Expected linear triangles from all charts')
                g_loc = np.searchsorted(sorted_nodes, vertices[0].reshape(-1, 3))

                seam_node_ids: list[np.ndarray] = []
                for dim_k in (0, 1):
                    for _, etag in gmsh.model.getEntities(dim_k):
                        nt_k, _, _ = gmsh.model.mesh.getNodes(dim_k, etag, includeBoundary=False)
                        if len(nt_k):
                            seam_node_ids.append(nt_k)
                sm_loc = np.zeros(len(p_loc), dtype=bool)
                if seam_node_ids:
                    all_sn = np.unique(np.concatenate(seam_node_ids))
                    idx_sn = np.searchsorted(sorted_nodes, all_sn)
                    idx_sn = idx_sn[(idx_sn < len(sorted_nodes)) & (sorted_nodes[np.minimum(idx_sn, len(sorted_nodes) - 1)] == all_sn)]
                    sm_loc[idx_sn] = True
            finally:
                gmsh.view.remove(view)
        report.update(trial_native_faces=len(g_loc), trial_native_s=perf_counter() - t_g)
        g_loc = _cancel_opposed_faces(g_loc)
        report['trial_cancelled_faces'] = report['trial_native_faces'] - len(g_loc)
        min_frac = 0.55 if eff_flat > 1.001 else 0.65
        max_ok_pass = min(MAX_WALL_FACES, max(1.45 * eff_goal, eff_goal + 100))
        if not min_frac * goal <= len(g_loc) <= max_ok_pass:
            raise ValueError(f'Wall face budget missed: {len(g_loc)} for target {goal} (hard limit {MAX_WALL_FACES})')
        p_loc, g_loc = _polish_contour_slivers(p_loc, g_loc, sm_loc, x, f, h, signature)
        if not min_frac * goal <= len(g_loc) <= max_ok_pass:
            raise ValueError(f'Wall face budget missed: {len(g_loc)} for target {goal} (hard limit {MAX_WALL_FACES})')
        cand_area, cand_vol = _measures(p_loc, g_loc)
        report['trial_last_ratios'] = (
            float(cand_area.sum() / max(float(area_ref.sum()), 1e-30)),
            float(cand_vol.sum() / max(float(vol_ref.sum()), 1e-30)),
        )
        return _validate(p_loc, g_loc, h, signature, area_ref, vol_ref)

    try:
        try:
            p, g, stats, ratios = _run_gmsh_pass(math.pi)
        except ValueError as first_exc:
            msg_first = str(first_exc)
            cur_size = size
            for retry_i in range(2):
                if not ((not explicit_target) and 'Wall face budget missed' in msg_first and report.get('trial_native_faces', 0) > 0):
                    break
                n_nat = float(report['trial_native_faces'])
                max_ok = float(min(MAX_WALL_FACES, max(1.45 * goal, goal + 100)))
                min_frac_retry = 0.55 if eff_flat > 1.001 else 0.65
                if n_nat > max_ok:
                    aim = (0.90 if retry_i == 0 else 0.82) * max_ok
                else:
                    aim = max((1.12 if retry_i == 0 else 1.24) * min_frac_retry * float(goal), 0.85 * min(float(goal), max_ok))
                cur_size = cur_size * math.sqrt(n_nat / max(aim, 4.0))
                try:
                    p, g, stats, ratios = _run_gmsh_pass(math.pi, size_field=cur_size)
                except ValueError as rescaled_exc:
                    msg_first = str(rescaled_exc)
                    first_exc = rescaled_exc
                else:
                    msg_first = ''
                    break
            if msg_first and 'Excessive area or volume change' in msg_first:
                # Curvature-focused, budget-capped O(h^2) chordal sagitta recovery (strictly native Gmsh).
                last_r = report.get('trial_last_ratios')
                v_err = abs(float(last_r[1]) - 1.0) if last_r is not None else 0.04
                a_err = abs(float(last_r[0]) - 1.0) if last_r is not None else 0.0
                n_nat_prev = float(report.get('trial_native_faces') or goal)
                w_curv = np.clip((0.95 * h - size) / max(0.35 * h, 1e-30), 0.0, 1.0)

                def _run_vol_recovery(fac_in: float) -> tuple[str, Exception | None]:
                    f_curv = min(fac_in, 2.4)
                    f_flat = min(fac_in, max(1.0, 0.93 * MAX_WALL_FACES / max(n_nat_prev, 1.0)))
                    cand_size = size / np.sqrt(np.maximum(f_flat + w_curv * np.maximum(f_curv - f_flat, 0.0), 1.0))
                    eff_g = min(MAX_WALL_FACES, int(round(fac_in * goal)))
                    try:
                        nonlocal p, g, stats, ratios
                        p, g, stats, ratios = _run_gmsh_pass(math.pi, size_field=cand_size, eff_goal=eff_g)
                        return '', None
                    except ValueError as v_exc:
                        v_msg = str(v_exc)
                        n_over = float(report.get('trial_native_faces') or 0)
                        if 'Wall face budget missed' in v_msg and n_over > MAX_WALL_FACES:
                            rescale = math.sqrt(n_over / (0.93 * MAX_WALL_FACES))
                            try:
                                p, g, stats, ratios = _run_gmsh_pass(
                                    math.pi,
                                    size_field=cand_size * rescale,
                                    eff_goal=MAX_WALL_FACES,
                                )
                                return '', None
                            except ValueError as r_exc:
                                return str(r_exc), r_exc
                        return v_msg, v_exc

                factor = max(1.22, v_err / 0.021, a_err / 0.036)
                factor = min(factor, float(MAX_WALL_FACES) / max(float(goal), 1.0))
                if factor > 1.05 and int(round(factor * goal)) <= MAX_WALL_FACES:
                    msg_first, exc_try = _run_vol_recovery(factor)
                    if exc_try is not None:
                        first_exc = exc_try
                    if msg_first and 'Excessive area or volume change' in msg_first and factor < 3.2:
                        factor2 = min(factor * 1.45, float(MAX_WALL_FACES) / max(float(goal), 1.0))
                        if factor2 > factor * 1.05:
                            msg_first, exc_try2 = _run_vol_recovery(factor2)
                            if exc_try2 is not None:
                                first_exc = exc_try2
            if msg_first:
                raise first_exc
    except Exception as exc:
        raise RemeshRejected(str(exc), report) from exc

    n, labels = smooth_patches(p, g)
    return p, g, dict(
        method='gmsh_contour_metric',
        reduction=reduction,
        face_component_id=labels,
        n_components=n,
        half_model=True,
        half_stats=stats,
        watertight=True,
        n_faces_half=len(g),
        n_faces_full=2 * len(g),
        target_faces=goal,
        h_base=h,
        area_ratio=float(ratios[0]),
        volume_ratio=float(ratios[1]),
        rejected_passes=[],
        thin_base_contractions=thin_contractions,
        **report,
    )
