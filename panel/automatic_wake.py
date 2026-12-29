"""Fixed and material P1 wake candidates on oriented, full-span triangular exteriors.

Supports open, downstream-facing ridges in the transverse plane. Freestream in
the solve can have incidence. Candidate topology is frozen in body axes.
"""
from collections import defaultdict
from dataclasses import replace

import numpy as np

from .p1_lifting_g2 import LiftingGroup, MultiLiftingMesh
from .p1_wake_contact import _edge_table, split_wall_trace_fans


def _local_bridge(x, proposal, chord, *, symmetric_root=False):
    """Apply the same detour limits to both candidate paths (wider contour allowance on symmetric root)."""
    joined, first, length = proposal
    p = x[joined[first:first+length+1]]
    span = max(p[-1, 1] - p[0, 1], 1e-9)
    if symmetric_root:
        sharp_span = float(np.ptp(x[joined[:first+1], 1])) + float(np.ptp(x[joined[first+length:], 1]))
        if span > 2.6 * max(sharp_span, 1e-9):
            return False
    base_gap = span if symmetric_root else max(span, float(np.linalg.norm(p[-1] - p[0])))
    lateral = p[:, [0, 2]]
    ends = lateral[[0, -1]]
    detour = max((lateral.max(0) - ends.max(0)).max(), (ends.min(0) - lateral.min(0)).max())
    arc_lim = 2.6 if symmetric_root else 2.2
    detour_lim = 0.90 if symmetric_root else 0.65
    chord_fac = 0.35 if symmetric_root else 0.25
    detour_cap = detour_lim * max(base_gap, chord_fac * chord)
    if symmetric_root and chord is not None and chord > 0:
        detour_cap = min(detour_cap, max(1.45 * float(chord), 0.75 * base_gap))
    return (np.linalg.norm(np.diff(p, axis=0), axis=1).sum() <= arc_lim * base_gap
            and detour <= detour_cap)


def _root_cut(x, edges, normals, end, partner, excluded, tol):
    """Shortest outward-facing span-monotone skin cut from the symmetry plane."""
    y_end = max(float(x[end, 1]), 1e-4)
    x_min_cut = float(x[end, 0]) - 0.55 * y_end
    links = defaultdict(list)
    for (a, b), pair in edges.items():
        if x[a, 1] > x[b, 1]:
            a, b = b, a
        if x[a, 1] < -tol or x[b, 1] > x[end, 1] + tol or x[b, 1] - x[a, 1] <= tol:
            continue
        if a in excluded or b in excluded or partner[a] in excluded or partner[b] in excluded:
            continue
        if (x[a, 0] < x_min_cut and a != end) or (x[b, 0] < x_min_cut and b != end):
            continue
        if max(normals[i, 0] for i, _, _ in pair) <= -0.30:
            continue
        links[a].append(b)
    dist, prev = {}, {}
    for a in sorted(links, key=lambda i: tuple(x[i, [1, 0, 2]])):
        if partner[a] == a:
            dist[a] = 0.
        if a in dist:
            for b in links[a]:
                d = dist[a] + np.linalg.norm(x[b] - x[a])
                if d < dist.get(b, np.inf):
                    dist[b], prev[b] = d, a
    if end not in prev:
        return None
    path = [end]
    while path[-1] in prev:
        path.append(prev[path[-1]])
    # For a direct cut, the second half has no interior nodes. An untyped empty
    # slice promotes every vertex ID to float when concatenated.
    return np.r_[partner[path[1:]], np.asarray(path[-2:0:-1], dtype=np.intp)]


def _aft_bridge(x, faces, chains, labels, tol, excluded=(), *, allow_unstructured=False, partner=None, chord=None):
    """Follow the aft silhouette between the two inner ends on one wall."""
    if len(chains) != 2:
        raise ValueError("Continuous root requires two ridges")
    left, right = sorted(chains, key=lambda c: x[c[0], 1])
    start, end = left[-1], right[0]
    if labels[start] != labels[end] or x[start, 1] >= x[end, 1]-tol:
        raise ValueError("Expected two separated ridges on one wall")
    if partner is not None and 0.5 * (float(x[start, 1]) + float(x[end, 1])) < -tol:
        left_pos = partner[right[::-1]]
        right_pos = partner[left[::-1]]
        excl_pos = {int(partner[v]) for v in excluded}
        joined_pos, _fst_p, ln_p = _aft_bridge(
            x, faces, [left_pos, right_pos], labels, tol, excl_pos,
            allow_unstructured=allow_unstructured, partner=partner, chord=chord,
        )
        return partner[joined_pos[::-1]], len(left) - 1, ln_p
    edge_pairs = _edge_table(faces)
    if allow_unstructured:
        import heapq

        def _dijkstra_aft_silhouette(sym_half: bool):
            body_lbl = int(labels[end])
            body_f_mask = labels[faces[:, 0]] == body_lbl
            body_tris = x[faces[body_f_mask]]
            body_cr = np.cross(body_tris[:, 1] - body_tris[:, 0], body_tris[:, 2] - body_tris[:, 0])
            body_nrm = body_cr / np.maximum(np.linalg.norm(body_cr, axis=1, keepdims=True), 1e-30)
            y_span_loc = max(float(x[end, 1] - x[start, 1]), 1e-6)
            x_root_min = min(float(x[start, 0]), float(x[end, 0]))
            x_root_max = max(float(x[start, 0]), float(x[end, 0]))
            x_mid_t = 0.5 * (float(x[start, 0]) + float(x[end, 0]))
            z_mid_t = 0.5 * (float(x[start, 2]) + float(x[end, 2]))
            c_est = max(0.35 * y_span_loc, float(np.ptp(x[labels == body_lbl, 2])) * 0.25, 1e-4)
            w_b = max(y_span_loc, 0.45 * c_est)
            chord_check = float(chord) if chord is not None else c_est
            # Exclude both dorsal and ventral vertical-fin-only vertices well away from the wing plane.
            is_vert_fin_face = (
                (np.abs(body_nrm[:, 1]) > 0.78)
                & (np.abs(body_tris[:, :, 2].mean(axis=1) - z_mid_t) > 0.18 * c_est)
            )
            fin_faces = faces[body_f_mask][is_vert_fin_face]
            fin_only_v = set()
            has_dorsal_fin = False
            has_ventral_fin = False
            if len(fin_faces):
                fin_ctrs = x[fin_faces].mean(axis=1)
                aft_fin = fin_ctrs[:, 0] >= x_root_min - 0.25 * c_est
                has_dorsal_fin = bool(np.any(aft_fin & (fin_ctrs[:, 2] > z_mid_t + 0.15 * c_est)))
                has_ventral_fin = bool(np.any(aft_fin & (fin_ctrs[:, 2] < z_mid_t - 0.15 * c_est)))
                non_fin_faces = faces[body_f_mask][~is_vert_fin_face]
                non_fin_v = set(int(v) for v in non_fin_faces.ravel())
                fin_only_v = {int(v) for v in fin_faces.ravel() if int(v) not in non_fin_v}
            y_pad_b = 0.15 * y_span_loc if sym_half else max(0.15 * y_span_loc, 0.06 * chord_check)
            y_lo_b = -tol if sym_half else float(x[start, 1]) - y_pad_b
            y_hi_b = float(x[end, 1]) + y_pad_b
            corr_mask = (labels == body_lbl) & (x[:, 1] >= y_lo_b) & (x[:, 1] <= y_hi_b)
            corr_non_fin = corr_mask & (np.abs(x[:, 2] - z_mid_t) <= 0.45 * c_est)
            x_body_max = float(np.max(x[corr_non_fin, 0])) if np.any(corr_non_fin) else (
                float(np.max(x[corr_mask, 0])) if np.any(corr_mask) else float(np.max(x[labels == body_lbl, 0]))
            )
            is_through_body = x_body_max > x_root_max + 0.95 * w_b
            min_trans_edge = max(tol, 1e-6 * y_span_loc)
            ep_all = np.asarray(list(edge_pairs.keys()), dtype=np.int64)
            if len(ep_all):
                ea0, eb0 = ep_all[:, 0], ep_all[:, 1]
                keep_y = (
                    (labels[ea0] == body_lbl)
                    & (labels[eb0] == body_lbl)
                    & (x[ea0, 1] >= y_lo_b)
                    & (x[eb0, 1] >= y_lo_b)
                    & (x[ea0, 1] <= y_hi_b)
                    & (x[eb0, 1] <= y_hi_b)
                    & (np.hypot(x[eb0, 1] - x[ea0, 1], x[eb0, 2] - x[ea0, 2]) > min_trans_edge)
                )
                if sym_half:
                    keep_y &= ~((partner[ea0] == ea0) & (partner[eb0] == eb0))
                local_ep = ep_all[keep_y]
            else:
                local_ep = np.empty((0, 2), dtype=np.int64)

            def _run_window(x_lo_w: float, x_hi_w: float, *, use_transverse_cost: bool | None = None, flip_skin_side: bool = False):
                use_trans = is_through_body if use_transverse_cost is None else bool(use_transverse_cost)
                undir = defaultdict(list)
                for a_i, b_i in local_ep.tolist():
                    if (a_i in excluded and a_i not in (start, end)) or (b_i in excluded and b_i not in (start, end)):
                        continue
                    if (a_i in fin_only_v and a_i not in (start, end)) or (b_i in fin_only_v and b_i not in (start, end)):
                        continue
                    if (x[a_i, 0] < x_lo_w and a_i not in (start, end)) or (x[b_i, 0] < x_lo_w and b_i not in (start, end)):
                        continue
                    if (x[a_i, 0] > x_hi_w and a_i not in (start, end)) or (x[b_i, 0] > x_hi_w and b_i not in (start, end)):
                        continue
                    undir[a_i].append(b_i)
                    undir[b_i].append(a_i)
                if end not in undir:
                    return None
                band_m = corr_mask & (x[:, 0] >= x_lo_w) & (x[:, 0] <= x_hi_w)
                if np.any(band_m):
                    z_body_lo = float(np.min(x[band_m, 2]))
                    z_body_hi = float(np.max(x[band_m, 2]))
                else:
                    z_body_lo = z_mid_t - 0.5 * w_b
                    z_body_hi = z_mid_t + 0.5 * w_b
                z_body_mid = 0.5 * (z_body_lo + z_body_hi)
                prefer_ventral = z_mid_t <= z_body_mid
                if flip_skin_side:
                    prefer_ventral = not prefer_ventral
                z_ref_skin = z_body_lo if prefer_ventral else z_body_hi
                w_b_safe = max(w_b, 1e-4)

                dist_pq: dict[int, float] = {}
                prev_d: dict[int, int] = {}
                pq: list[tuple[float, int]] = []
                if sym_half:
                    for v0 in undir:
                        if labels[v0] == body_lbl and int(partner[v0]) == int(v0) and v0 not in excluded:
                            if float(x[v0, 0]) < x_lo_w or float(x[v0, 0]) > x_hi_w:
                                continue
                            if use_trans:
                                z0 = float(x[v0, 2])
                                side_pen0 = abs(z0 - z_ref_skin)
                                c0 = 0.85 * abs(float(x[v0, 0]) - x_mid_t) + 2.5 * side_pen0
                            else:
                                c0 = (
                                    (x_body_max - float(x[v0, 0])) * 0.25 * y_span_loc
                                    + 0.45 * y_span_loc * max(0.0, abs(float(x[v0, 2]) - z_mid_t) - 0.20 * y_span_loc)
                                )
                            dist_pq[int(v0)] = c0
                            heapq.heappush(pq, (c0, int(v0)))
                    if not pq:
                        for v0 in undir:
                            if labels[v0] == body_lbl and int(partner[v0]) == int(v0) and v0 not in excluded:
                                c0 = abs(float(x[v0, 0]) - x_mid_t)
                                dist_pq[int(v0)] = c0
                                heapq.heappush(pq, (c0, int(v0)))
                else:
                    dist_pq[int(start)] = 0.0
                    heapq.heappush(pq, (0.0, int(start)))
                while pq:
                    d_u, u = heapq.heappop(pq)
                    if u == end:
                        break
                    if d_u > dist_pq.get(u, np.inf):
                        continue
                    for v in undir[u]:
                        if not sym_half and float(x[v, 1] - x[u, 1]) <= tol:
                            continue
                        dx = float(x[v, 0] - x[u, 0])
                        seg = float(np.linalg.norm(x[v] - x[u]))
                        dy_fwd = max(0.0, float(x[v, 1] - x[u, 1]))
                        dy_back = max(0.0, float(x[u, 1] - x[v, 1]))
                        x_bar = 0.5 * (float(x[u, 0]) + float(x[v, 0]))
                        z_bar = 0.5 * (float(x[u, 2]) + float(x[v, 2]))
                        if use_trans:
                            z_side_pen = abs(z_bar - z_ref_skin)
                            w = (
                                1.0 * dy_fwd
                                + 4.0 * dy_back
                                + 0.85 * abs(dx)
                                + 0.30 * seg
                                + 2.5 * (seg / w_b_safe) * z_side_pen
                            )
                        else:
                            w = (
                                max(0.0, x_body_max - x_bar) * dy_fwd
                                + 3.5 * y_span_loc * dy_back
                                + 0.35 * abs(dx)
                                + 1.8 * max(0.0, -dx)
                                + 0.04 * seg
                                + 0.45 * seg * max(0.0, abs(z_bar - z_mid_t) - 0.25 * y_span_loc)
                            )
                        nd = d_u + w
                        if nd < dist_pq.get(v, np.inf):
                            dist_pq[v] = nd
                            prev_d[v] = u
                            heapq.heappush(pq, (nd, int(v)))
                if end not in dist_pq:
                    return None
                path_out = [int(end)]
                while path_out[-1] in prev_d:
                    path_out.append(int(prev_d[path_out[-1]]))
                path_out.reverse()
                if sym_half:
                    if int(partner[path_out[0]]) != path_out[0]:
                        return None
                    full_path = [int(partner[w]) for w in path_out[:0:-1]] + path_out
                    mid_nodes = np.asarray(full_path[1:-1], int)
                    if (
                        use_trans
                        and len(mid_nodes)
                        and x_body_max > x_root_max + 3.0 * y_span_loc
                        and float(np.max(np.abs(x[mid_nodes, 2] - z_mid_t))) > 0.90 * max(y_span_loc, 1e-4)
                    ):
                        return None
                    return np.r_[left, mid_nodes, right], len(left) - 1, len(full_path) - 1
                if path_out[0] != int(start):
                    return None
                mid_nodes = np.asarray(path_out[1:-1], int)
                return np.r_[left, mid_nodes, right], len(left) - 1, len(path_out) - 1

            def _accept_prop(res):
                return res is not None and _local_bridge(x, res, chord_check, symmetric_root=sym_half)

            def _bridge_cost(res):
                joined, first, length = res
                pts_b = x[joined[first:first + length + 1]]
                arc = float(np.linalg.norm(np.diff(pts_b, axis=0), axis=1).sum())
                x_det = float(np.max(np.abs(pts_b[:, 0] - x_mid_t)))
                fin_pen = 0.0
                if has_dorsal_fin and not has_ventral_fin and float(np.mean(pts_b[:, 2])) > z_mid_t + 0.10 * w_b:
                    fin_pen = 0.45 * w_b
                elif has_ventral_fin and not has_dorsal_fin and float(np.mean(pts_b[:, 2])) < z_mid_t - 0.10 * w_b:
                    fin_pen = 0.45 * w_b
                return arc + 2.2 * x_det + fin_pen

            if is_through_body:
                first_bad = None
                for lo_w, hi_w in (
                    (x_root_min - 0.30 * w_b, x_root_max + 0.75 * w_b),
                    (x_root_min - 0.55 * w_b, x_root_max + 1.25 * w_b),
                ):
                    valid_cands = []
                    for flip in (False, True):
                        res_win = _run_window(lo_w, hi_w, use_transverse_cost=True, flip_skin_side=flip)
                        if _accept_prop(res_win):
                            valid_cands.append(res_win)
                        elif first_bad is None and res_win is not None:
                            first_bad = res_win
                    if valid_cands:
                        return min(valid_cands, key=_bridge_cost)
                return first_bad

            res_cone = _run_window(x_root_min - 0.22 * w_b, x_body_max + 0.05 * w_b, use_transverse_cost=False)
            if _accept_prop(res_cone):
                return res_cone
            # Aft tailcone detour failed or exceeded local detour cap; try local transverse route.
            valid_tr = []
            for flip in (False, True):
                res_tr = _run_window(
                    x_root_min - 0.35 * w_b,
                    min(x_body_max + 0.05 * w_b, x_root_max + 0.75 * w_b),
                    use_transverse_cost=True,
                    flip_skin_side=flip,
                )
                if _accept_prop(res_tr):
                    valid_tr.append(res_tr)
            if valid_tr:
                return min(valid_tr, key=_bridge_cost)
            return res_cone

        sym_res = _dijkstra_aft_silhouette(True) if (partner is not None and int(partner[start]) == int(end)) else None
        if sym_res is not None:
            return sym_res
        if partner is not None and int(partner[start]) == int(end):
            # Fall through to acyclic DP if symmetry-plane Dijkstra failed
            pass
    y_span_dp = max(float(x[end, 1] - x[start, 1]), 1e-6)
    x_root_min_dp = min(float(x[start, 0]), float(x[end, 0]))
    x_root_max_dp = max(float(x[start, 0]), float(x[end, 0]))
    z_mid_dp = 0.5 * (float(x[start, 2]) + float(x[end, 2]))
    w_dp = max(y_span_dp, 0.45 * float(np.ptp(x[labels == labels[start], 2])) * 0.25)
    y_pad_dp = max(0.15 * y_span_dp, 0.06 * (float(chord) if chord is not None else w_dp))
    body_corr_dp = (labels == labels[start]) & (x[:, 1] >= x[start, 1] - y_pad_dp) & (x[:, 1] <= x[end, 1] + y_pad_dp)
    x_body_max_dp = float(np.max(x[body_corr_dp, 0])) if np.any(body_corr_dp) else x_root_max_dp
    is_through_body_dp = allow_unstructured and (x_body_max_dp > x_root_max_dp + 0.95 * w_dp)
    x_lo_dp = x_root_min_dp - 0.35 * w_dp
    x_hi_dp = min(x_body_max_dp + 0.05 * w_dp, x_root_max_dp + 1.15 * w_dp)
    links = defaultdict(list)
    for a, b in edge_pairs:
        if a in excluded or b in excluded:
            continue
        if allow_unstructured and ((x[a, 0] < x_lo_dp and a not in (start, end)) or (x[b, 0] < x_lo_dp and b not in (start, end))
                                   or (x[a, 0] > x_hi_dp and a not in (start, end)) or (x[b, 0] > x_hi_dp and b not in (start, end))):
            continue
        if is_through_body_dp and ((abs(float(x[a, 2]) - z_mid_dp) > 0.90 * y_span_dp and a not in (start, end))
                                   or (abs(float(x[b, 2]) - z_mid_dp) > 0.90 * y_span_dp and b not in (start, end))):
            continue
        if x[b, 1] < x[a, 1]:
            a, b = b, a
        if x[a, 1] < x[start, 1]-tol or x[b, 1] > x[end, 1]+tol or x[b, 1]-x[a, 1] <= tol:
            continue
        links[a].append(b)
    # Acyclic graph: prefer the most downstream path by integrating x dy.
    score, previous = {start: 0.}, {}
    for a in sorted(links, key=lambda v: x[v, 1]):
        if a not in score:
            continue
        for b in links[a]:
            value = score[a]+(x[a, 0]+x[b, 0])*(x[b, 1]-x[a, 1])
            if value > score.get(b, -np.inf):
                score[b], previous[b] = value, a
    if end not in previous and allow_unstructured:
        off_res = _dijkstra_aft_silhouette(False)
        if off_res is not None:
            return off_res
    if end not in previous:
        raise ValueError("No span-monotone wall path between ridges")
    path = [end]
    while path[-1] != start:
        path.append(previous[path[-1]])
    return np.r_[left, np.asarray(path[-2:0:-1], int), right], len(left)-1, len(path)-1


def _build_declared_te_segments(declared_te_polylines):
    """Build segment arrays ``(p0 [S,3], d [S,3], len2 [S], unit [S,3], wing_id [S])``."""
    p0_l, d_l, l2_l, u_l, wid_l = [], [], [], [], []
    for wid, poly in enumerate(declared_te_polylines):
        arr = np.asarray(poly, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 2:
            continue
        segs = arr[1:] - arr[:-1]
        l2 = np.sum(segs * segs, axis=1)
        ok = l2 > 1e-18
        if not np.any(ok):
            continue
        s_ok = segs[ok]
        l2_ok = l2[ok]
        p0_l.append(arr[:-1][ok])
        d_l.append(s_ok)
        l2_l.append(l2_ok)
        u_l.append(s_ok / np.sqrt(l2_ok)[:, None])
        wid_l.append(np.full(len(l2_ok), wid, dtype=int))
    if not p0_l:
        return None
    return (
        np.vstack(p0_l),
        np.vstack(d_l),
        np.concatenate(l2_l),
        np.vstack(u_l),
        np.concatenate(wid_l),
    )


def _point_to_segments_dist(pt, seg_data):
    p0, d, l2, u, wid = seg_data
    t = np.clip(np.sum((pt[None, :] - p0) * d, axis=1) / l2, 0.0, 1.0)
    proj = p0 + t[:, None] * d
    dists = np.linalg.norm(proj - pt[None, :], axis=1)
    return dists, u, wid


def _edge_matches_declared_te(pa, pb, seg_data, te_tol, min_align=0.62):
    dv = pb - pa
    el = float(np.linalg.norm(dv))
    if el <= 1e-12:
        return False
    t_e = dv / el
    mid = 0.5 * (pa + pb)
    da, u, _ = _point_to_segments_dist(pa, seg_data)
    db, _, _ = _point_to_segments_dist(pb, seg_data)
    dm, _, _ = _point_to_segments_dist(mid, seg_data)
    align = np.abs(u @ t_e)
    ok = (da <= te_tol) & (db <= te_tol) & (dm <= te_tol) & (align >= min_align)
    return bool(np.any(ok))


def _deflect_wake_clear_of_walls(mesh, reference_chord, *, allow_inter_group_crossing=False):
    """Smoothly deflect offending downstream wake columns clear of exact reported wall/wake contacts."""
    from .p1_filament_free_wake import structured_wake
    from .p1_geometry_contact import GeometryGates, geometry_audit, wake_wall_attachments
    from .p1_steady_free_wake import prepare_wake_material, with_wake_xyz
    from .p1_symmetry import mirror_indices

    gates = GeometryGates(max_step_fraction=float("inf"), max_area_ratio=float("inf"))
    tol_att = gates.tolerance_fraction * reference_chord
    declared = wake_wall_attachments(mesh, tol_att)
    tris = mesh.xyz[mesh.faces]
    f_av = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    f_dbl_area = np.linalg.norm(f_av, axis=1)
    f_normals = f_av / np.maximum(f_dbl_area[:, None], 1e-18)
    f_areas = 0.5 * f_dbl_area
    f_ctrs = tris.mean(axis=1)
    f_bb_min = tris.min(axis=1)
    f_bb_max = tris.max(axis=1)
    clear_dist = max(0.08 * reference_chord, 4.0 * tol_att)

    targets = {g.name: g.wake_xyz.copy() for g in mesh.groups}
    w_mirror = None
    g_names = [g.name for g in mesh.groups]
    g_splits = np.cumsum([len(targets[nm]) for nm in g_names])[:-1]
    if mesh.symmetry and g_names:
        try:
            w_mirror = mirror_indices(np.vstack([targets[nm] for nm in g_names]), 1e-7 * reference_chord)
        except ValueError:
            w_mirror = None

    def _symmetrize_targets() -> None:
        if w_mirror is None:
            return
        stacked = np.vstack([targets[nm] for nm in g_names])
        stacked = 0.5 * (stacked + stacked[w_mirror] * np.array([1.0, -1.0, 1.0]))
        stacked[np.abs(stacked[:, 1]) <= 1e-12 * reference_chord, 1] = 0.0
        for nm, chunk in zip(g_names, np.split(stacked, g_splits)):
            g_obj = next(gg for gg in mesh.groups if gg.name == nm)
            att = g_obj.wake_attachment_nodes
            chunk[att] = g_obj.wake_xyz[att]
            targets[nm] = chunk

    orig_grids = {g0.name: structured_wake(g0) for g0 in mesh.groups}
    orig_lines = {g0.name: g0.wake_xyz[orig_grids[g0.name]].copy() for g0 in mesh.groups}
    orig_seg_l = {nm: np.linalg.norm(np.diff(ln, axis=0), axis=2) for nm, ln in orig_lines.items()}
    orig_seg_dx = {
        nm: np.maximum(np.diff(ln[:, :, 0], axis=0), 1e-4 * reference_chord)
        for nm, ln in orig_lines.items()
    }

    def _rebuild_with_orig_lengths(nm: str, w_arr: np.ndarray, grid_arr: np.ndarray) -> None:
        w_pre = w_arr[grid_arr].copy()
        raw_v = np.diff(w_pre, axis=0)
        ref_l_g = orig_seg_l[nm]
        ref_dx_g = orig_seg_dx[nm]
        raw_v[:, :, 0] = np.maximum(raw_v[:, :, 0], 0.35 * ref_dx_g)
        raw_n = np.maximum(np.linalg.norm(raw_v, axis=2), 1e-12)
        unit_v = raw_v / raw_n[:, :, None]
        rebuilt = np.empty_like(w_pre)
        rebuilt[0] = orig_lines[nm][0]
        for r_len in range(grid_arr.shape[0] - 1):
            rebuilt[r_len + 1] = rebuilt[r_len] + ref_l_g[r_len][:, None] * unit_v[r_len]
        w_arr[grid_arr] = rebuilt

    from .p1_geometry_contact import closest_wall_surface, outward_wall_normals
    col_sgn_lock: dict[tuple[str, int], float] = {}
    wall_data_dr = outward_wall_normals(mesh.xyz, mesh.faces) if any(g.contact_pairs is not None for g in mesh.groups) else None

    def _drape_wake_outside_walls() -> None:
        if wall_data_dr is None:
            return
        w_tris_d, w_nrms_d, w_min_d, w_max_d = wall_data_dr
        margin_d = 0.048 * float(reference_chord)
        for g_d in mesh.groups:
            if g_d.contact_pairs is None:
                continue
            gr_d = orig_grids[g_d.name]
            w_arr = targets[g_d.name]
            n_r_d, n_c_d = gr_d.shape
            att_pts_d = w_arr[gr_d[0]]
            is_vert_d = float(np.ptp(att_pts_d[:, 2])) > 2.0 * max(float(np.ptp(att_pts_d[:, 1])), 1e-12)
            br_mask = np.count_nonzero(g_d.gamma_hat[gr_d[0]], axis=1) > 1
            if not np.any(br_mask):
                continue
            br_band = br_mask.copy()
            for sh_b in (1, 2):
                br_band[sh_b:] |= br_mask[:-sh_b]
                br_band[:-sh_b] |= br_mask[sh_b:]
            # Build 2-ring wall mask of vertices sharing the group's attachment line (rows 1-2 only).
            if g_d.wake_wall_indices is None:
                att_mask_2r = np.zeros(len(mesh.faces), dtype=bool)
            else:
                att_v_ids = np.asarray(g_d.wake_wall_indices[g_d.wake_attachment_nodes], dtype=int)
                v_flag = np.zeros(len(mesh.xyz), dtype=bool)
                v_flag[att_v_ids] = True
                att_mask_1r = np.any(v_flag[mesh.faces], axis=1)
                v_flag2 = v_flag.copy()
                v_flag2[mesh.faces[att_mask_1r].ravel()] = True
                att_mask_2r = np.any(v_flag2[mesh.faces], axis=1)
            moved_d = False
            for r_d in range(1, n_r_d):
                cum_s_r = np.sum(orig_seg_l[g_d.name][:r_d], axis=0)
                c_tgt = np.minimum(0.045 * float(reference_chord), 0.42 * cum_s_r)
                p_prev = w_arr[gr_d[r_d - 1]]
                p_cur = w_arr[gr_d[r_d]]
                p_mid = 0.5 * (p_prev + p_cur)
                excl = att_mask_2r if r_d <= 2 else None
                act_c, sd_c, dir_c, _ = closest_wall_surface(
                    p_cur, w_tris_d, w_nrms_d, w_min_d, w_max_d,
                    margin=margin_d, excluded_mask=excl,
                )
                act_m, sd_m, dir_m, _ = closest_wall_surface(
                    p_mid, w_tris_d, w_nrms_d, w_min_d, w_max_d,
                    margin=margin_d, excluded_mask=excl,
                )
                push_vec = np.zeros_like(p_cur)
                pushed_c = np.zeros(n_c_d, dtype=bool)
                for j_c in range(n_c_d):
                    if not bool(br_band[j_c]):
                        continue
                    tgt_j = float(c_tgt[j_c])
                    def_c = (tgt_j - float(sd_c[j_c])) if (act_c[j_c] and float(sd_c[j_c]) < tgt_j) else 0.0
                    def_m = (tgt_j - float(sd_m[j_c])) if (act_m[j_c] and float(sd_m[j_c]) < tgt_j) else 0.0
                    if def_c > 0.0 or def_m > 0.0:
                        if def_c >= def_m:
                            push_vec[j_c] = def_c * dir_c[j_c]
                        else:
                            push_vec[j_c] = def_m * dir_m[j_c]
                        pushed_c[j_c] = True
                if np.any(pushed_c):
                    row_new = p_cur + push_vec
                    if n_c_d >= 3:
                        sm_mask = pushed_c.copy()
                        sm_mask[1:] |= pushed_c[:-1]
                        sm_mask[:-1] |= pushed_c[1:]
                        row_sm = row_new.copy()
                        for j_c in range(1, n_c_d - 1):
                            if sm_mask[j_c]:
                                row_sm[j_c] = 0.2 * row_new[j_c - 1] + 0.6 * row_new[j_c] + 0.2 * row_new[j_c + 1]
                        row_new = row_sm
                    w_arr[gr_d[r_d]] = row_new
                    moved_d = True
            if moved_d:
                ax_sp = 2 if is_vert_d else 1
                s0 = att_pts_d[:, ax_sp]
                d0 = np.diff(s0)
                if len(d0):
                    asc = float(s0[-1] - s0[0]) >= 0.0
                    min_gap = 0.25 * np.maximum(np.abs(d0), 1e-6 * reference_chord)
                    for r_m in range(1, n_r_d):
                        vals = w_arr[gr_d[r_m], ax_sp].copy()
                        for c_m in range(1, n_c_d):
                            if asc and vals[c_m] < vals[c_m - 1] + min_gap[c_m - 1]:
                                vals[c_m] = vals[c_m - 1] + min_gap[c_m - 1]
                            elif (not asc) and vals[c_m] > vals[c_m - 1] - min_gap[c_m - 1]:
                                vals[c_m] = vals[c_m - 1] - min_gap[c_m - 1]
                        w_arr[gr_d[r_m], ax_sp] = vals
                _rebuild_with_orig_lengths(g_d.name, w_arr, gr_d)
                targets[g_d.name] = w_arr
        _symmetrize_targets()

    _drape_wake_outside_walls()

    for pass_i in range(16):
        _symmetrize_targets()
        cur_mesh = with_wake_xyz(mesh, targets)
        audit = geometry_audit(
            cur_mesh,
            {g.name: targets[g.name] for g in cur_mesh.groups},
            {g.name: prepare_wake_material(g) for g in cur_mesh.groups},
            gates,
            declared=declared,
            allow_inter_group_crossing=allow_inter_group_crossing,
        )
        c_det = audit["detail"]["contacts"]
        if not audit["reason"] and not c_det["pre_existing"]:
            return cur_mesh, audit

        moved_any = False
        all_pairs = list(c_det.get("pre_existing_pairs", [])) + list(c_det.get("violations", []))
        pairs_by_g: dict[str, list[dict]] = defaultdict(list)
        for p in all_pairs:
            pairs_by_g[p["group"]].append(p)

        ip = c_det.get("intersection_pair")
        ip_groups = {item[0] for item in ip} if ip else set()
        hit_groups = set(pairs_by_g.keys()) | ip_groups

        for g in cur_mesh.groups:
            if hit_groups and g.name not in hit_groups:
                continue
            grid = structured_wake(g)
            w_xyz = targets[g.name]
            n_rows, n_cols = grid.shape
            att_pts = w_xyz[grid[0]]

            is_vert_fin = float(np.ptp(att_pts[:, 2])) > 2.0 * max(float(np.ptp(att_pts[:, 1])), 1e-12)

            def _enforce_sheet_monotone(w_arr: np.ndarray) -> None:
                ax_sp = 2 if is_vert_fin else 1
                s0 = att_pts[:, ax_sp]
                d0 = np.diff(s0)
                if len(d0) == 0:
                    return
                asc = float(s0[-1] - s0[0]) >= 0.0
                min_gap = 0.25 * np.maximum(np.abs(d0), 1e-6 * reference_chord)
                for r_m in range(1, n_rows):
                    vals = w_arr[grid[r_m], ax_sp].copy()
                    for c_m in range(1, n_cols):
                        if asc:
                            if vals[c_m] < vals[c_m - 1] + min_gap[c_m - 1]:
                                vals[c_m] = vals[c_m - 1] + min_gap[c_m - 1]
                        else:
                            if vals[c_m] > vals[c_m - 1] - min_gap[c_m - 1]:
                                vals[c_m] = vals[c_m - 1] - min_gap[c_m - 1]
                    w_arr[grid[r_m], ax_sp] = vals

            # Map wake vertex id -> column index
            v2col: dict[int, int] = {}
            for c_idx in range(n_cols):
                for r_idx in range(n_rows):
                    v2col[int(grid[r_idx, c_idx])] = c_idx

            g_pairs = pairs_by_g.get(g.name, [])
            if g_pairs:
                moved_g = False
                col_walls: dict[int, set[int]] = defaultdict(set)
                for p in g_pairs:
                    wf = int(p["wake_face"])
                    wall_f = int(p["wall_face"])
                    if 0 <= wf < len(g.wake_faces) and 0 <= wall_f < len(mesh.faces):
                        for nid in g.wake_faces[wf]:
                            c0 = v2col.get(int(nid))
                            if c0 is not None:
                                for cc in range(max(0, c0 - 1), min(n_cols, c0 + 2)):
                                    col_walls[cc].add(wall_f)

                margin = max(0.08 * reference_chord, clear_dist) + 0.015 * pass_i * reference_chord
                # Split hit columns into contiguous runs (gap <= 1) and give EACH contiguous run
                # ONE consistent vertical deflection sign based on that run's own attachment z.
                all_cols = sorted(col_walls.keys())
                runs: list[list[int]] = []
                for cc in all_cols:
                    if not runs or cc > runs[-1][-1] + 1:
                        runs.append([cc])
                    else:
                        runs[-1].append(cc)

                for run_idx, run_cols in enumerate(runs):
                    run_w_ids = np.asarray(sorted({wf for cc in run_cols for wf in col_walls[cc]}), dtype=int)
                    xy_lo_r = f_bb_min[run_w_ids, :2].min(axis=0) - 0.15 * reference_chord
                    xy_hi_r = f_bb_max[run_w_ids, :2].max(axis=0) + 0.15 * reference_chord
                    x_obs_min = float(f_bb_min[run_w_ids, 0].min())
                    x_obs_max = float(f_bb_max[run_w_ids, 0].max())
                    z_lo_r = float(f_bb_min[run_w_ids, 2].min())
                    z_hi_r = float(f_bb_max[run_w_ids, 2].max())
                    att_z_r = float(np.mean(att_pts[run_cols, 2]))
                    near_r = np.all((f_ctrs[:, :2] >= xy_lo_r) & (f_ctrs[:, :2] <= xy_hi_r), axis=1)
                    d_own_3d = np.min(np.linalg.norm(f_ctrs[:, None, :] - att_pts[run_cols][None, :, :], axis=2), axis=1)
                    near_r &= d_own_3d > 0.045 * reference_chord
                    near_r &= (f_bb_max[:, 2] >= z_lo_r - 0.12 * reference_chord) & (f_bb_min[:, 2] <= z_hi_r + 0.12 * reference_chord)
                    if not is_vert_fin:
                        # Exclude vertical-fin side walls (|n_y| > 0.75) from inflating vertical obstacle bounds
                        near_r &= np.abs(f_normals[:, 1]) <= 0.75
                    obs_r = np.flatnonzero(near_r)
                    if len(obs_r):
                        z_wall_min_r = min(z_lo_r, float(f_bb_min[obs_r, 2].min()))
                        z_wall_max_r = max(z_hi_r, float(f_bb_max[obs_r, 2].max()))
                    else:
                        z_wall_min_r, z_wall_max_r = z_lo_r, z_hi_r

                    hit_area_sum = float(np.sum(f_areas[run_w_ids]))
                    hit_nz_vals = f_normals[run_w_ids, 2]
                    mean_hit_nz = float(np.sum(f_areas[run_w_ids] * hit_nz_vals) / max(hit_area_sum, 1e-18))
                    one_sided_skin = not (float(hit_nz_vals.min()) < -0.25 and float(hit_nz_vals.max()) > 0.25)

                    # Expand run_cols across full span of a separate downstream thin horizontal obstacle (e.g. aft h-tail)
                    # so boundary wake triangles never slice diagonally through the tail plane.
                    max_att_x_r = float(np.max(att_pts[run_cols, 0]))
                    if (z_hi_r - z_lo_r) < 0.30 * reference_chord and x_obs_min > max_att_x_r + 0.22 * reference_chord:
                        mean_y_r = float(np.mean(att_pts[run_cols, 1]))
                        slab_mask = (
                            (f_ctrs[:, 0] >= x_obs_min - 0.18 * reference_chord)
                            & (f_ctrs[:, 0] <= x_obs_max + 0.35 * reference_chord)
                            & (f_bb_max[:, 2] >= z_lo_r - 0.08 * reference_chord)
                            & (f_bb_min[:, 2] <= z_hi_r + 0.08 * reference_chord)
                        )
                        if abs(mean_y_r) > 0.05 * reference_chord:
                            slab_mask &= (np.sign(f_ctrs[:, 1]) == np.sign(mean_y_r))
                        slab_ids = np.flatnonzero(slab_mask)
                        if len(slab_ids):
                            y_slab_min = float(f_bb_min[slab_ids, 1].min())
                            y_slab_max = float(f_bb_max[slab_ids, 1].max())
                            exp_cols = [
                                c_i for c_i in range(n_cols)
                                if (y_slab_min - 0.06 * reference_chord) <= float(att_pts[c_i, 1]) <= (y_slab_max + 0.06 * reference_chord)
                            ]
                            if len(exp_cols) > len(run_cols):
                                run_cols = exp_cols
                                z_wall_min_r = min(z_wall_min_r, float(f_bb_min[slab_ids, 2].min()))
                                z_wall_max_r = max(z_wall_max_r, float(f_bb_max[slab_ids, 2].max()))

                    # Scan ALL non-own wall faces in the full downstream (x, y) wake corridor before locking sign
                    # so low booms/fins never trick pass 0 into locking upward over a tall downstream vertical fin.
                    max_att_x_r = float(np.max(att_pts[run_cols, 0]))
                    x_wake_end_r = float(np.max(w_xyz[grid[-1, run_cols], 0]))
                    y_lo_corr = float(np.min(att_pts[run_cols, 1])) - 0.06 * reference_chord
                    y_hi_corr = float(np.max(att_pts[run_cols, 1])) + 0.06 * reference_chord
                    corr_mask = (
                        (f_bb_max[:, 0] >= max_att_x_r + 0.04 * reference_chord)
                        & (f_bb_min[:, 0] <= x_wake_end_r)
                        & (f_bb_max[:, 1] >= y_lo_corr)
                        & (f_bb_min[:, 1] <= y_hi_corr)
                    )
                    corr_own_d = np.min(np.linalg.norm(f_ctrs[:, None, :] - att_pts[run_cols][None, :, :], axis=2), axis=1)
                    corr_mask &= corr_own_d > 0.045 * reference_chord
                    corr_mask &= (f_bb_max[:, 2] >= z_lo_r - 0.12 * reference_chord) & (f_bb_min[:, 2] <= z_hi_r + 0.12 * reference_chord)
                    if not is_vert_fin:
                        corr_mask &= np.abs(f_normals[:, 1]) <= 0.75
                    corr_ids = np.flatnonzero(corr_mask)
                    up_imm = z_wall_max_r - float(np.mean(att_pts[run_cols, 2]))
                    dn_imm = float(np.mean(att_pts[run_cols, 2])) - z_wall_min_r
                    if (
                        x_obs_min > max_att_x_r + 0.20 * reference_chord
                        and len(corr_ids)
                        and abs(up_imm - dn_imm) <= 0.045 * reference_chord
                    ):
                        z_corr_min = min(z_wall_min_r, float(f_bb_min[corr_ids, 2].min()))
                        z_corr_max = max(z_wall_max_r, float(f_bb_max[corr_ids, 2].max()))
                    else:
                        z_corr_min, z_corr_max = z_wall_min_r, z_wall_max_r

                    att_z_r = float(np.mean(att_pts[run_cols, 2]))
                    min_att_x_r = float(np.min(att_pts[run_cols, 0]))
                    up_travel = z_corr_max - att_z_r
                    dn_travel = att_z_r - z_corr_min
                    rz_mask = (
                        (f_ctrs[:, 0] >= max_att_x_r + 0.01 * reference_chord)
                        & (f_bb_min[:, 0] <= max_att_x_r + 0.35 * reference_chord)
                        & (f_bb_max[:, 1] >= y_lo_corr)
                        & (f_bb_min[:, 1] <= y_hi_corr)
                        & (f_bb_max[:, 2] >= att_z_r - 0.45 * reference_chord)
                        & (f_bb_min[:, 2] <= att_z_r + 0.45 * reference_chord)
                    )
                    if not is_vert_fin:
                        rz_mask &= np.abs(f_normals[:, 1]) <= 0.75
                    rz_own_d = np.min(np.linalg.norm(f_ctrs[:, None, :] - att_pts[run_cols][None, :, :], axis=2), axis=1)
                    rz_mask &= rz_own_d > 0.025 * reference_chord
                    rz_ids = np.flatnonzero(rz_mask)
                    dn_root_blk = max(0.0, att_z_r - float(f_bb_min[rz_ids, 2].min())) if len(rz_ids) else 0.0
                    up_root_blk = max(0.0, float(f_bb_max[rz_ids, 2].max()) - att_z_r) if len(rz_ids) else 0.0
                    force_sgn = None
                    if x_obs_min <= max_att_x_r + 0.25 * reference_chord:
                        if dn_imm > 0.10 * reference_chord and dn_imm > 2.0 * max(up_imm, 0.015 * reference_chord):
                            force_sgn = 1.0
                        elif up_imm > 0.10 * reference_chord and up_imm > 2.0 * max(dn_imm, 0.015 * reference_chord):
                            force_sgn = -1.0
                    if force_sgn is None:
                        if dn_root_blk > 0.18 * reference_chord and dn_root_blk > 2.5 * max(up_root_blk, 0.02 * reference_chord):
                            force_sgn = 1.0
                        elif up_root_blk > 0.18 * reference_chord and up_root_blk > 2.5 * max(dn_root_blk, 0.02 * reference_chord):
                            force_sgn = -1.0
                    locked_sgns = [
                        col_sgn_lock[(g.name, c_i)]
                        for c_i in range(max(0, run_cols[0] - 2), min(n_cols, run_cols[-1] + 3))
                        if (g.name, c_i) in col_sgn_lock
                    ]
                    if locked_sgns:
                        sgn_r = 1.0 if sum(locked_sgns) >= 0.0 else -1.0
                    elif force_sgn is not None:
                        sgn_r = force_sgn
                    else:
                        cur_dz_mean = float(np.mean(w_xyz[grid[-1, run_cols], 2] - g.wake_xyz[grid[-1, run_cols], 2]))
                        if abs(cur_dz_mean) > 0.025 * reference_chord:
                            sgn_r = 1.0 if cur_dz_mean > 0.0 else -1.0
                        elif one_sided_skin and abs(mean_hit_nz) > 0.25 and x_obs_min <= max_att_x_r + 0.35 * reference_chord:
                            sgn_r = 1.0 if mean_hit_nz > 0.0 else -1.0
                        elif abs(up_travel - dn_travel) <= 0.025 * reference_chord and abs(mean_hit_nz) > 0.15:
                            sgn_r = 1.0 if mean_hit_nz > 0.0 else -1.0
                        else:
                            sgn_r = 1.0 if up_travel <= dn_travel else -1.0
                    for c_i in run_cols:
                        col_sgn_lock[(g.name, c_i)] = sgn_r
                    if not is_vert_fin and float(np.max(np.abs(f_normals[run_w_ids, 1]))) > 0.75:
                        fin_box = (
                            (f_bb_max[:, 0] >= x_obs_min - 0.08 * reference_chord)
                            & (f_bb_min[:, 0] <= x_obs_max + 0.15 * reference_chord)
                            & (f_bb_max[:, 1] >= y_lo_corr)
                            & (f_bb_min[:, 1] <= y_hi_corr)
                            & (f_bb_max[:, 2] >= z_lo_r - 0.25 * reference_chord)
                            & (f_bb_min[:, 2] <= z_hi_r + 0.25 * reference_chord)
                            & (corr_own_d > 0.045 * reference_chord)
                        )
                        fin_ids = np.flatnonzero(fin_box)
                        if len(fin_ids):
                            if sgn_r > 0.0:
                                z_corr_max = max(z_corr_max, float(f_bb_max[fin_ids, 2].max()))
                            else:
                                z_corr_min = min(z_corr_min, float(f_bb_min[fin_ids, 2].min()))
                    z_clear_r = (z_corr_max + margin) if sgn_r > 0.0 else (z_corr_min - margin)
                    is_bridge_col = (
                        (np.count_nonzero(g.gamma_hat[grid[0]], axis=1) > 1)
                        if g.contact_pairs is not None
                        else np.zeros(n_cols, dtype=bool)
                    )
                    if np.any(is_bridge_col):
                        min_abs_y_sheet = float(np.max(np.abs(att_pts[is_bridge_col, 1])))
                    else:
                        min_abs_y_sheet = float(np.min(np.abs(att_pts[:, 1])))
                    max_abs_y_sheet = float(np.max(np.abs(att_pts[:, 1])))

                    for cc in run_cols:
                        x0_c = float(att_pts[cc, 0])
                        y0_c = float(att_pts[cc, 1])
                        z0_c = float(att_pts[cc, 2])
                        cw_ids = sorted(col_walls.get(cc, ()))
                        is_inboard_end = (
                            not is_vert_fin
                            and not bool(is_bridge_col[cc])
                            and min_abs_y_sheet > 0.035 * reference_chord
                            and abs(y0_c) <= min_abs_y_sheet + 0.18 * reference_chord
                        )
                        is_outboard_boom_end = (
                            not is_vert_fin
                            and not bool(is_bridge_col[cc])
                            and abs(y0_c) >= max_abs_y_sheet - 0.18 * reference_chord
                        )
                        y_flank_goal = None
                        y_flank_dir = 0.0
                        if is_inboard_end and cw_ids:
                            near_flank = [
                                wf for wf in cw_ids
                                if float(f_bb_min[wf, 0]) <= x0_c + 0.75 * reference_chord
                                and float(np.max(np.abs(tris[wf, :, 1]))) <= abs(y0_c) + 0.18 * reference_chord
                            ]
                            if near_flank:
                                nf_arr = np.asarray(near_flank, dtype=int)
                                cw_y_max = float(np.max(np.abs(tris[nf_arr, :, 1])))
                                y_flank_goal = max(
                                    abs(y0_c) + (0.060 + 0.025 * pass_i) * reference_chord,
                                    cw_y_max + (0.035 + 0.015 * pass_i) * reference_chord,
                                )
                                y_flank_dir = 1.0
                        elif is_outboard_boom_end and cw_ids:
                            near_out_flank = [
                                wf for wf in cw_ids
                                if float(f_bb_max[wf, 0]) >= x0_c + 0.15 * reference_chord
                                and float(np.min(np.abs(tris[wf, :, 1]))) >= abs(y0_c) - 0.18 * reference_chord
                            ]
                            if near_out_flank:
                                nf_arr = np.asarray(near_out_flank, dtype=int)
                                cw_y_min = float(np.min(np.abs(tris[nf_arr, :, 1])))
                                y_flank_goal = max(
                                    0.04 * reference_chord,
                                    min(
                                        abs(y0_c) - (0.060 + 0.025 * pass_i) * reference_chord,
                                        cw_y_min - (0.035 + 0.015 * pass_i) * reference_chord,
                                    ),
                                )
                                y_flank_dir = -1.0

                        prev_goal_z = z0_c
                        for r in range(1, n_rows):
                            ramp = min(1.0, (r / max(float(n_rows - 1), 1.0)) ** 0.55)
                            nid = int(grid[r, cc])
                            xr_c = float(w_xyz[nid, 0])
                            if y_flank_goal is not None and r == 1:
                                goal_z = z0_c + 0.28 * (z_clear_r - z0_c) + sgn_r * 0.01 * reference_chord
                            else:
                                min_rx = 0.08 if x_obs_min > x0_c + 0.35 * reference_chord else 0.25
                                ramp_x = float(np.clip((xr_c - x0_c) / max(x_obs_min - x0_c, 0.18 * reference_chord), min_rx, 1.0))
                                goal_z = z0_c + ramp_x * (z_clear_r - z0_c) + sgn_r * 0.015 * reference_chord * ramp
                            if r > 1:
                                goal_z = max(goal_z, prev_goal_z) if sgn_r > 0.0 else min(goal_z, prev_goal_z)
                            prev_goal_z = goal_z
                            cur_z = float(w_xyz[nid, 2])
                            if (sgn_r > 0.0 and cur_z < goal_z) or (sgn_r < 0.0 and cur_z > goal_z):
                                w_xyz[nid, 2] = goal_z
                                moved_g = True
                            if y_flank_goal is not None:
                                sgn_y = 1.0 if y0_c > 0.0 else -1.0
                                r_y = max(ramp, 0.78 if r == 1 else ramp)
                                tgt_abs_y = abs(y0_c) + (y_flank_goal - abs(y0_c)) * r_y
                                cur_y = float(w_xyz[nid, 1])
                                if y_flank_dir > 0.0:
                                    dz_cap = min(abs(float(w_xyz[nid, 2]) - z0_c), 0.32 * reference_chord)
                                    tgt_abs_y = max(tgt_abs_y, abs(y0_c) + 0.95 * dz_cap)
                                    if abs(cur_y) < tgt_abs_y - 1e-12:
                                        w_xyz[nid, 1] = sgn_y * tgt_abs_y
                                        moved_g = True
                                elif y_flank_dir < 0.0 and abs(cur_y) > tgt_abs_y + 1e-12:
                                    w_xyz[nid, 1] = sgn_y * tgt_abs_y
                                    moved_g = True

                    # Blend up to 5 transition columns outside run_cols so canard/tail tips never form vertical cliffs
                    for offset, w_bl in enumerate((0.88, 0.70, 0.50, 0.30, 0.14), start=1):
                        for c_out in (run_cols[0] - offset, run_cols[-1] + offset):
                            if 0 <= c_out < n_cols and c_out not in run_cols:
                                for r in range(1, n_rows):
                                    ramp = min(1.0, (r / max(float(n_rows - 1), 1.0)) ** 0.55)
                                    nid = int(grid[r, c_out])
                                    cur_z = float(w_xyz[nid, 2])
                                    if (sgn_r > 0.0 and cur_z < z_clear_r) or (sgn_r < 0.0 and cur_z > z_clear_r):
                                        goal_bl = (1.0 - w_bl) * cur_z + w_bl * (z_clear_r + sgn_r * 0.015 * reference_chord * ramp)
                                        w_xyz[nid, 2] = goal_bl
                                        moved_g = True
                if moved_g:
                    _enforce_sheet_monotone(w_xyz)
                    _rebuild_with_orig_lengths(g.name, w_xyz, grid)
                    targets[g.name] = w_xyz
                    moved_any = True
                    continue

            # Handle intra-sheet fold when no wall move resolved this group
            if ip and g.name in ip_groups:
                g_a, _ = ip[0]
                g_b, _ = ip[1]
                if g_a == g_b and g.name == g_a:
                    for r in range(1, n_rows):
                        for ax_sm in (1, 2):
                            v_row = w_xyz[grid[r], ax_sm].copy()
                            if n_cols >= 3:
                                v_row[1:-1] = 0.25 * v_row[:-2] + 0.50 * v_row[1:-1] + 0.25 * v_row[2:]
                                w_xyz[grid[r], ax_sm] = v_row
                    _enforce_sheet_monotone(w_xyz)
                    _rebuild_with_orig_lengths(g.name, w_xyz, grid)
                    targets[g.name] = w_xyz
                    moved_any = True

        # Handle inter-group wake-wake intersection ONLY after all groups have processed wall contacts
        if not moved_any and ip and ip[0][0] != ip[1][0]:
            g_a, f_a = ip[0][0], int(ip[0][1])
            g_b, f_b = ip[1][0], int(ip[1][1])
            ga_obj = next(gg for gg in cur_mesh.groups if gg.name == g_a)
            gb_obj = next(gg for gg in cur_mesh.groups if gg.name == g_b)
            ya_lo, ya_hi = float(ga_obj.te_xyz[:, 1].min()), float(ga_obj.te_xyz[:, 1].max())
            yb_lo, yb_hi = float(gb_obj.te_xyz[:, 1].min()), float(gb_obj.te_xyz[:, 1].max())
            y_ov_lo, y_ov_hi = max(ya_lo, yb_lo), min(ya_hi, yb_hi)
            ma_ov = (ga_obj.te_xyz[:, 1] >= y_ov_lo - 1e-6) & (ga_obj.te_xyz[:, 1] <= y_ov_hi + 1e-6)
            mb_ov = (gb_obj.te_xyz[:, 1] >= y_ov_lo - 1e-6) & (gb_obj.te_xyz[:, 1] <= y_ov_hi + 1e-6)
            z_a = float(np.mean(ga_obj.te_xyz[ma_ov, 2])) if np.any(ma_ov) else float(np.mean(ga_obj.te_xyz[:, 2]))
            z_b = float(np.mean(gb_obj.te_xyz[mb_ov, 2])) if np.any(mb_ov) else float(np.mean(gb_obj.te_xyz[:, 2]))
            hi_g, lo_g = (g_a, g_b) if z_a >= z_b else (g_b, g_a)
            shifts = {hi_g: +0.07 * reference_chord, lo_g: -0.07 * reference_chord}
            if mesh.symmetry:
                for base_name, dz in list(shifts.items()):
                    gb = next(gg for gg in cur_mesh.groups if gg.name == base_name)
                    zb = float(np.mean(gb.te_xyz[:, 2]))
                    yb = float(np.mean(gb.te_xyz[:, 1]))
                    for go in cur_mesh.groups:
                        if go.name not in shifts and abs(float(np.mean(go.te_xyz[:, 2])) - zb) < 1e-3 * reference_chord and abs(float(np.mean(go.te_xyz[:, 1])) + yb) < 1e-3 * reference_chord:
                            shifts[go.name] = dz
            for s_name, dz in shifts.items():
                gs = next(gg for gg in cur_mesh.groups if gg.name == s_name)
                gr_s = structured_wake(gs)
                ws = targets[s_name]
                for r in range(1, gr_s.shape[0]):
                    ramp = min(1.0, (r / max(float(gr_s.shape[0] - 1), 1.0)) ** 0.7)
                    for c in range(gr_s.shape[1]):
                        ws[int(gr_s[r, c]), 2] += dz * (0.35 + 0.65 * ramp)
                _rebuild_with_orig_lengths(s_name, ws, gr_s)
                targets[s_name] = ws
            moved_any = True

        if not moved_any:
            return cur_mesh, audit

    _symmetrize_targets()
    cur_mesh = with_wake_xyz(mesh, targets)
    audit = geometry_audit(
        cur_mesh,
        {g.name: targets[g.name] for g in cur_mesh.groups},
        {g.name: prepare_wake_material(g) for g in cur_mesh.groups},
        gates,
        declared=declared,
        allow_inter_group_crossing=allow_inter_group_crossing,
    )
    return cur_mesh, audit


def _bisector_release(mesh, chains, edges, normals, chord):
    """Try the local trailing-edge bisector when a straight wake hits another wall."""
    from .p1_filament_free_wake import line_target, structured_wake
    from .p1_steady_free_wake import with_wake_xyz

    release_length = .25 * chord
    targets = {}
    for group, chain in zip(mesh.groups, chains, strict=True):
        grid = structured_wake(group)
        lines = group.wake_xyz[grid]
        avg = np.zeros_like(lines[0])
        for k, (i, j) in enumerate(zip(chain, chain[1:])):
            a, b = edges[tuple(sorted((i, j)))]
            normal = normals[a[0]] + normals[b[0]]
            if normal[0] > 0:
                avg[k:k+2] += normal / np.linalg.norm(normal)
        # Limit the lateral slope near blunt junctions. Relax toward the
        # downstream axis over the near wake, using the geometric chord.
        slope = avg / np.maximum(avg[:, :1], 1.)
        slope[:, 0] = 0.
        lengths = np.linalg.norm(np.diff(lines, axis=0), axis=2)
        # A coarse first row can jump over the entire near wake. Cluster
        # the same number of rows, preserving total filament arclength.
        if len(lengths) > 1 and lengths[0, 0] > release_length:
            arc = np.linspace(0., 1., len(lines))**3
            lengths = np.diff(arc)[:, None] * lengths.sum(axis=0)
            lines = lines[0] + arc[:, None, None] * (lines[-1] - lines[0])
        distance = np.vstack((np.zeros_like(lengths[0]), np.cumsum(lengths, axis=0)))
        trial = lines + slope * (release_length * -np.expm1(-distance / release_length))[..., None]
        xyz = group.wake_xyz.copy()
        xyz[grid] = line_target(lines, np.diff(trial, axis=0), lengths)
        targets[group.name] = xyz
    return with_wake_xyz(mesh, targets)


def _spanwise_continuations(x, fragments, chord):
    """Match non-overlapping positive-span fragments, one continuation per end.

    A fuselage stub can be close to both a wing and a tail. A connected
    component of all nearby pairs would then splice overlapping ridges.
    Prefer the shortest physical gap; retain both ends for serial gaps.
    """
    candidates = []
    for ka, a in fragments:
        for kb, b in fragments:
            if ka == kb or ka[0] != kb[0]:
                continue
            delta = x[b[0]] - x[a[-1]]
            dx, dy, dz = np.abs(delta)
            if not (0. < delta[1] < .70 * chord and dx < .85 * chord and dz < .32 * chord):
                continue
            distance = float(np.linalg.norm(delta))
            # A path on the skin cannot be shorter than the straight gap; also allow
            # collinear T-junction continuation across thin vertical pylons/fins (dy -> 0).
            if distance <= 2.2 * dy:
                candidates.append((distance, ka, kb))
            elif distance <= 0.16 * chord and dx <= 0.14 * chord and dz <= 0.10 * chord:
                candidates.append((distance, ka, kb))
            elif distance <= 0.22 * chord and dz <= 0.12 * chord:
                va = x[a[-1]] - x[a[0]]
                vb = x[b[-1]] - x[b[0]]
                la = float(np.linalg.norm(va))
                lb = float(np.linalg.norm(vb))
                if la > 1e-12 and lb > 1e-12 and float(np.dot(va, vb) / (la * lb)) > 0.70:
                    slope_a = float(va[0]) / max(float(va[1]), 1e-12) if abs(float(va[1])) > 1e-12 else 0.0
                    dx_extrap = abs(float(delta[0]) - slope_a * float(delta[1]))
                    if dx_extrap <= 0.06 * chord:
                        candidates.append((distance, ka, kb))
    outgoing, incoming = set(), set()
    for _, ka, kb in sorted(candidates):
        if ka not in outgoing and kb not in incoming:
            outgoing.add(ka)
            incoming.add(kb)
            yield ka, kb


def _unmatched_mirror_ridges(chains, bridges, partner):
    """A reflected Kutta cut must have the same vertices and contact-edge types."""
    def key(chain, intervals):
        kinds = np.zeros(len(chain) - 1, dtype=bool)
        for first, length in intervals:
            kinds[first:first + length] = True
        fwd = (tuple(chain), tuple(kinds))
        rev = (tuple(chain[::-1]), tuple(kinds[::-1]))
        return min(fwd, rev)

    direct = {key(c, bridges.get(i, ())) for i, c in enumerate(chains)}
    return [i for i, c in enumerate(chains) if key(partner[c], bridges.get(i, ())) not in direct]


def _aft_section_envelope(a, b, y, tol):
    """Evaluate the same projected edge envelope using only edges in each span block."""
    aft = np.empty(len(y))
    dy = b[:, 1] - a[:, 1]
    moving = np.abs(dy) > tol
    slope = np.where(moving, dy, 1.)
    lo, hi = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
    xa, dx = a[:, 0], b[:, 0] - a[:, 0]
    flat_x = np.maximum(a[:, 0], b[:, 0])
    for start in range(0, len(y), 128):
        ys = y[start:start+128]
        active = (lo <= ys.max()+tol) & (ys.min() <= hi+tol)
        if not np.any(active):
            aft[start:start+len(ys)] = -np.inf
            continue
        yy = ys[:, None]
        s = np.clip((yy - a[active, 1])/slope[active], 0., 1.)
        xx = np.where(moving[active], xa[active]+s*dx[active], flat_x[active])
        valid = (lo[active] <= yy+tol) & (yy <= hi[active]+tol)
        aft[start:start+len(ys)] = np.max(np.where(valid, xx, -np.inf), axis=1)
    return aft


def _single_strip_aft_ridge(x, faces, edge_table, positive_chains, chord, tol, min_downstream):
    """Join resolved pieces of the aft rim of a single thickness strip.

    A section must contain one top/bottom interval in the chordwise interior.
    This is an eligibility check, not a replacement for local ridge discovery:
    other geometry (including overlapping lifting surfaces) keeps its own chains.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    edges = np.asarray([e for e in edge_table if x[list(e), 1].min() >= -tol], dtype=int)
    if not len(edges):
        return None
    a, b = x[edges].transpose(1, 0, 2)
    span = float(x[:, 1].max())
    if span <= tol:
        return None
    t = x[faces[np.max(x[faces, 1], axis=1) > tol]]
    ty = t[..., 1]
    ty_min, ty_max = ty.min(axis=1), ty.max(axis=1)
    # Test both the broad section and the small inboard region where a root
    # bridge could otherwise connect two distinct surfaces.
    for y in span * np.r_[.022, .053, .087, np.linspace(.12, .96, 15)]:
        y += 3.1 * tol
        cut = t[(ty_min < y) & (ty_max > y)]
        if not len(cut):
            return None
        end = np.roll(cut, 1, axis=1)
        crossed = (cut[..., 1] < y) != (end[..., 1] < y)
        p, q = cut[crossed], end[crossed]
        xc = (p[:, 0] + (q[:, 0] - p[:, 0]) * (y-p[:, 1])/(q[:, 1]-p[:, 1])).reshape(-1, 2)
        xc.sort(axis=1)
        breaks = np.unique(xc)
        widths = np.diff(breaks)
        mids = .5 * (breaks[:-1] + breaks[1:])
        count = ((xc[:, :1] < mids) & (mids < xc[:, 1:])).sum(axis=0)
        if not len(mids) or widths[count != 2].sum() > .025 * widths.sum():
            return None

    v = np.unique(edges)
    # Arc distance to the projected rim, rather than a chordwise difference
    # at equal y: a very steep swept edge would otherwise have an almost
    # zero-width acceptance corridor in its actual normal direction.
    y_rim = np.unique(np.r_[x[v, 1], .5*(a[:, 1]+b[:, 1])])
    rim_xy = np.column_stack((_aft_section_envelope(a, b, y_rim, tol), y_rim))
    rim_vec = np.diff(rim_xy, axis=0)
    rim_len2 = np.einsum('ij,ij->i', rim_vec, rim_vec)

    def rim_distance(p):
        from scipy.spatial import cKDTree

        _, idx = cKDTree(rim_xy).query(p, k=min(8, len(rim_xy)))
        ie = np.clip(np.concatenate((idx-1, idx), axis=1), 0, len(rim_vec)-1)
        r = p[:, None, :] - rim_xy[ie]
        t = np.clip(np.einsum('mki,mki->mk', r, rim_vec[ie])/rim_len2[ie], 0., 1.)
        return np.linalg.norm(r - t[..., None]*rim_vec[ie], axis=2).min(axis=1)

    v_gap = np.full(len(x), np.inf)
    v_gap[v] = rim_distance(x[v, :2])
    # Only continuations within the actual aft envelope can replace a root
    # bridge. A shortcut across the rounded afterbody is never an aft rim.
    rim_tol = .018 * chord
    ids = np.flatnonzero(np.max(v_gap[edges], axis=1) <= rim_tol)
    e = edges[ids]
    if not len(e):
        return None
    mid = .5 * (x[e[:, 0]] + x[e[:, 1]])
    mid_gap = rim_distance(mid[:, :2])
    length = np.linalg.norm(x[e[:, 1]]-x[e[:, 0]], axis=1)
    span_step = np.abs(x[e[:, 1], 1] - x[e[:, 0], 1])
    good = (mid_gap <= rim_tol) & (span_step > tol) & (span_step >= min_downstream * length)
    e, length, mid_gap = e[good], length[good], mid_gap[good]
    if not len(e):
        return None
    e[x[e[:, 0], 1] > x[e[:, 1], 1]] = e[x[e[:, 0], 1] > x[e[:, 1], 1], ::-1]
    known = {tuple(sorted((int(u), int(v)))) for chain in positive_chains for u, v in zip(chain[:-1], chain[1:])}
    supported = np.array([tuple(sorted((u, v))) in known for u, v in e])
    if not np.any(supported):
        return None
    roots = np.unique(e[np.abs(x[e[:, 0], 1]) <= tol, 0])
    if not len(roots):
        return None
    root = roots[np.argmax(x[roots, 0])]
    tip = int(e[supported, 1][np.argmax(x[e[supported, 1], 1])])
    cost = length * (1. + 3. * np.maximum(mid_gap, v_gap[e].max(axis=1))/rim_tol + 2. * ~supported)
    graph = coo_matrix((cost, (e[:, 0], e[:, 1])), shape=(len(x), len(x))).tocsr()
    distance, pred = dijkstra(graph, indices=int(root), return_predecessors=True)
    if not np.isfinite(distance[tip]):
        return None
    path = [tip]
    while path[-1] != root:
        path.append(int(pred[path[-1]]))
    path = np.array(path[::-1], dtype=int)
    if len(path) < 3:
        return None
    edge_span = np.diff(x[path, 1])
    path_support = np.array([tuple(sorted((u, v))) in known for u, v in zip(path[:-1], path[1:])])
    # Do not release a sheet from a rounded or predominantly inferred rim.
    if edge_span[path_support].sum() < .65 * edge_span.sum():
        return None
    return path


def candidate_mesh(vertices, faces, *, reference_area, reference_chord,
                   reference_point=(0., 0., 0.), max_wedge_deg=55., wake_chords=12.,
                   wake_panels=1, continuous_root=None, symmetry=True, frozen_groups=None,
                   min_downstream=0.1, declared_te_polylines=None, unstructured_auto_te=False,
                   wake_collision_mode="deflect",
                   _excluded_bridge_ids=None, _chain_trims=None, _check_mirror_bridges=False,
                   _retry_roots=frozenset()):
    if wake_collision_mode not in ("deflect", "soft_core_w1"):
        raise ValueError(f"Unsupported wake_collision_mode {wake_collision_mode!r}; expected 'deflect' or 'soft_core_w1'")
    if not isinstance(wake_panels, (int, np.integer)) or wake_panels < 1:
        raise ValueError("wake_panels must be a positive integer")
    x = np.asarray(vertices, dtype=float)
    f = np.asarray(faces)
    point = np.asarray(reference_point, dtype=float)
    if (x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all()
            or f.ndim != 2 or f.shape[1] != 3 or not len(f)
            or not np.issubdtype(f.dtype, np.integer) or f.min() < 0 or f.max() >= len(x)
            or not np.isfinite([reference_area, reference_chord, wake_chords]).all()
            or min(reference_area, reference_chord, wake_chords) <= 0
            or not 0 < max_wedge_deg < 90 or point.shape != (3,) or not np.isfinite(point).all()):
        raise ValueError("Invalid full wall mesh, reference, or wedge angle")
    used, compact = np.unique(f, return_inverse=True)
    x, f = x[used], compact.reshape(f.shape)
    reporting_chord = reference_chord
    auto_chord_mode = bool(unstructured_auto_te or declared_te_polylines is not None)
    if auto_chord_mode:
        # Intrinsic mean projected chord (area of both skins / 2 / span), strictly
        # independent of caller reporting reference_chord. Evaluate before reflection:
        # both integral and span double on a symmetric half wing.
        tri0 = x[f]
        av_z = np.cross(tri0[:, 1] - tri0[:, 0], tri0[:, 2] - tri0[:, 0])[:, 2]
        span = float(np.ptp(x[:, 1]))
        geom_chord = float(np.abs(av_z).sum()) / (4 * max(span, 1e-30))
        if not np.isfinite(geom_chord) or geom_chord <= 0:
            if unstructured_auto_te:
                raise ValueError("Missing positive projected chord")
            geom_chord = max(float(np.ptp(x[:, 0])), 1e-6)
        reference_chord = geom_chord
    is_half_input = False
    v_half_in: int | None = None
    f_half_in: int | None = None
    if symmetry:
        sym_tol = max(1e-7 * float(reference_chord), 1e-8 * max(float(np.ptp(x, axis=0).max()), 1e-30))
        if float(x[:, 1].min()) >= -sym_tol and float(x[:, 1].max()) > sym_tol:
            et_init = _edge_table(f)
            open_init = [ek for ek, pr in et_init.items() if len(pr) == 1]
            has_y0_cap = bool(np.any(np.all(np.abs(x[f, 1]) <= sym_tol, axis=1)))
            if not has_y0_cap and (
                (len(open_init) > 0 and all(abs(float(x[u, 1])) <= sym_tol and abs(float(x[v, 1])) <= sym_tol for u, v in open_init))
                or (len(open_init) == 0 and float(x[:, 1].min()) > sym_tol)
            ):
                is_half_input = True
                v_half_in = int(len(x))
                f_half_in = int(len(f))
                x = x.copy()
                on_sym = np.abs(x[:, 1]) <= sym_tol
                x[on_sym, 1] = 0.0
                if len(open_init) > 0:
                    from .half_surface_mesh import _orient_open_half_wall
                    f, _, _ = _orient_open_half_wall(x, f, sym_tol * 2.0)
                other = np.flatnonzero(~on_sym)
                partner = np.arange(v_half_in, dtype=np.int64)
                partner[other] = v_half_in + np.arange(len(other), dtype=np.int64)
                x = np.vstack((x, x[other] * np.array([1.0, -1.0, 1.0])))
                f = np.vstack((f, partner[f[:, ::-1]]))
    tri = x[f]
    av = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    norm = np.linalg.norm(av, axis=1)
    tol = 1e-10 * reference_chord
    if np.any(norm <= tol**2):
        raise ValueError("Degenerate wall face")
    if np.any(np.ptp(x, axis=0) == 0):
        raise ValueError("Expected a three-dimensional closed wall")
    normals = av / norm[:, None]
    centers = tri.mean(axis=1)
    bank = np.sign(normals[:, 2]).astype(int)
    adjacent = defaultdict(set)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    links = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    graph = coo_matrix((np.ones(len(links)), links.T), shape=(len(x), len(x)))
    count, labels = connected_components(graph, directed=False)
    for body in range(count):
        mask = labels[f[:, 0]] == body
        origin = tri[mask][0, 0]
        if np.sum((centers[mask] - origin) * av[mask]) <= 0:
            raise ValueError("Each wall must have outward winding")
    seg_data = _build_declared_te_segments(declared_te_polylines) if declared_te_polylines is not None else None
    auto_mode = bool(seg_data is not None or unstructured_auto_te)
    te_tol = 0.10 * float(reference_chord)
    y0_te_tol = max(tol, 1e-6 * float(reference_chord), 1e-7 * max(float(np.ptp(x, axis=0).max()), 1e-30))
    edge_tbl = _edge_table(f)
    cand_te_edges = []
    for (a, b), pair in edge_tbl.items():
        if len(pair) != 2 or pair[0][1:] != pair[1][1:][::-1]:
            raise ValueError("Expected a closed, consistently wound full wall")
        i, j = pair[0][0], pair[1][0]
        if normals[i] @ normals[j] > -np.cos(np.deg2rad(max_wedge_deg)):
            continue
        if auto_mode and symmetry:
            if abs(float(x[a, 1])) <= y0_te_tol and abs(float(x[b, 1])) <= y0_te_tol:
                continue
            if seg_data is None:
                m_ab = 0.5 * (x[a] + x[b])
                if float((centers[j] - m_ab) @ normals[i]) >= -tol or float((centers[i] - m_ab) @ normals[j]) >= -tol:
                    continue
                nyz_i = float(np.hypot(normals[i, 1], normals[i, 2]))
                nyz_j = float(np.hypot(normals[j, 1], normals[j, 2]))
                if (
                    nyz_i < 0.25
                    or nyz_j < 0.25
                    or (float(normals[i, 1] * normals[j, 1] + normals[i, 2] * normals[j, 2]) / (nyz_i * nyz_j)) > -0.35
                ):
                    continue
                t_yz = x[b] - x[a]
                if (
                    max(abs(float(normals[i, 2])), abs(float(normals[j, 2]))) < 0.36
                    and min(abs(float(normals[i, 1])), abs(float(normals[j, 1]))) > 0.80
                ) or (
                    abs(float(t_yz[2])) > 2.2 * abs(float(t_yz[1]))
                    and float(normals[i, 2] * normals[j, 2]) >= -0.08
                ):
                    continue
        tangent = x[b] - x[a]
        downstream = np.array([1., 0., 0.]) - tangent * tangent[0] / (tangent @ tangent)
        upstream = (centers[[i, j]] - x[a]) @ downstream
        if np.linalg.norm(downstream) < min_downstream or np.any(upstream >= -tol):
            continue
        if seg_data is not None and not _edge_matches_declared_te(x[a], x[b], seg_data, te_tol):
            continue
        cand_te_edges.append((a, b, i, j))

    # Pure-geometry exterior filter: drop internal flow-through duct / annular nozzle inner-lip edges.
    if auto_mode and seg_data is None and cand_te_edges:
        from .skin_mesh import enclosed_cavity_face_mask
        if is_half_input and f_half_in is not None and v_half_in is not None:
            q_half = sorted({int(i) % f_half_in for _, _, i, j in cand_te_edges}
                            | {int(j) % f_half_in for _, _, i, j in cand_te_edges})
            cav_half = enclosed_cavity_face_mask(x[:v_half_in], f[:f_half_in], face_ids=q_half, is_half=True)
            def _is_cav_face(fi: int) -> bool:
                return bool(cav_half[int(fi) % f_half_in])
        else:
            q_full = sorted({int(i) for _, _, i, j in cand_te_edges} | {int(j) for _, _, i, j in cand_te_edges})
            cav_full = enclosed_cavity_face_mask(x, f, face_ids=q_full, is_half=False)
            def _is_cav_face(fi: int) -> bool:
                return bool(cav_full[int(fi)])
        for a, b, i, j in cand_te_edges:
            if _is_cav_face(i) or _is_cav_face(j):
                continue
            adjacent[a].add(b)
            adjacent[b].add(a)
    else:
        for a, b, _, _ in cand_te_edges:
            adjacent[a].add(b)
            adjacent[b].add(a)

    if auto_mode and adjacent:
        changed_prune = True
        while changed_prune:
            changed_prune = False
            for u in list(adjacent.keys()):
                if len(adjacent[u]) >= 3:
                    leaves = [v for v in list(adjacent[u]) if len(adjacent.get(v, ())) == 1]
                    if leaves and len(adjacent[u]) - len(leaves) >= 1:
                        for lf in leaves:
                            adjacent[u].discard(lf)
                            adjacent.pop(lf, None)
                        changed_prune = True
        for u in list(adjacent.keys()):
            nbrs = list(adjacent.get(u, ()))
            if len(nbrs) <= 2:
                continue
            dirs = {}
            for v in nbrs:
                dv = x[v] - x[u]
                dl = float(np.linalg.norm(dv))
                dirs[v] = dv / max(dl, 1e-18)
            best_pair = max(
                ((nbrs[ii], nbrs[jj]) for ii in range(len(nbrs)) for jj in range(ii + 1, len(nbrs))),
                key=lambda pr: -float(dirs[pr[0]] @ dirs[pr[1]]),
            )
            keep_set = set(best_pair)
            for v in nbrs:
                if v not in keep_set:
                    adjacent[u].discard(v)
                    if v in adjacent:
                        adjacent[v].discard(u)
                        if not adjacent[v]:
                            del adjacent[v]

    partner_sym = None
    if symmetry and auto_mode:
        from .p1_symmetry import mirror_indices
        try:
            partner_sym = mirror_indices(x, max(tol, 1e-7 * reference_chord))
        except ValueError:
            partner_sym = None

    if partner_sym is not None and adjacent:
        # Extract chains strictly on the y >= -tol half-mesh and mirror identically to guarantee
        # exact y=0 mirror symmetry even with unstructured junction triangles.
        adj_pos = defaultdict(set)
        for u, nbrs in adjacent.items():
            if x[u, 1] < -tol:
                continue
            for v in nbrs:
                if x[v, 1] < -tol:
                    continue
                if 0.5 * (float(x[u, 1]) + float(x[v, 1])) >= -1e-12:
                    adj_pos[int(u)].add(int(v))
        pos_chains = []
        rem_pos = set(adj_pos)
        while rem_pos:
            ends_p = [v for v in rem_pos if len(adj_pos[v] & rem_pos) <= 1]
            if not ends_p:
                ends_p = [min(rem_pos, key=lambda v: (x[v, 1], x[v, 2], x[v, 0]))]
            first_p = min(ends_p, key=lambda v: (x[v, 1], x[v, 2], x[v, 0]))
            ch_p = [first_p]
            rem_pos.remove(first_p)
            while ch_nbrs := adj_pos[ch_p[-1]] & rem_pos:
                if len(ch_nbrs) != 1:
                    dv_prev = x[ch_p[-1]] - x[ch_p[-2]] if len(ch_p) >= 2 else np.array([0., 1., 0.])
                    dv_prev = dv_prev / max(float(np.linalg.norm(dv_prev)), 1e-18)
                    nxt_p = max(
                        ch_nbrs,
                        key=lambda w: float(((x[w] - x[ch_p[-1]]) / max(float(np.linalg.norm(x[w] - x[ch_p[-1]])), 1e-18)) @ dv_prev),
                    )
                else:
                    nxt_p = ch_nbrs.pop()
                ch_p.append(nxt_p)
                rem_pos.remove(nxt_p)
            if len(ch_p) < 2:
                continue
            ch_arr = np.asarray(ch_p, dtype=int)
            if x[ch_arr[0], 1] > x[ch_arr[-1], 1]:
                ch_arr = ch_arr[::-1]
            pos_chains.append(ch_arr)
        if auto_mode and seg_data is None and len(pos_chains) >= 2:
            span_half = max(float(np.max(x[:, 1])), 1e-6)
            has_primary_wing = any(
                len(ch) >= 5 and float(np.ptp(x[ch, 1])) >= 0.25 * span_half
                for ch in pos_chains
            )
            if has_primary_wing:
                filtered_pos = []
                for ch_arr in pos_chains:
                    dy_c = float(np.ptp(x[ch_arr, 1]))
                    dz_c = float(np.ptp(x[ch_arr, 2]))
                    arc_c = float(np.sum(np.linalg.norm(np.diff(x[ch_arr], axis=0), axis=1)))
                    # Prune predominantly vertical (>70 deg) tip-strut / endplate chains while keeping canted V-tails/wings
                    if dz_c > 2.8 * max(dy_c, 1e-9):
                        ny_adj = []
                        for ua, ub in zip(ch_arr[:-1], ch_arr[1:]):
                            ek_c = (int(min(ua, ub)), int(max(ua, ub)))
                            for f_i, _, _ in edge_tbl.get(ek_c, ()):
                                ny_adj.append(abs(float(normals[f_i, 1])))
                        if ny_adj and float(np.mean(ny_adj)) > 0.85:
                            continue
                    # Prune corner-fillet and dorsal fin-junction collar micro-stubs
                    if (
                        len(ch_arr) <= 5
                        and dy_c < min(0.12 * float(reference_chord), 0.08 * span_half)
                        and arc_c < 0.32 * float(reference_chord)
                    ):
                        continue
                    # Prune short blunt body/tailcone creases lacking thin-airfoil bilateral skin support
                    if arc_c < 0.25 * float(reference_chord) and dy_c < 0.18 * span_half:
                        ndots_c = []
                        for ua, ub in zip(ch_arr[:-1], ch_arr[1:]):
                            pr_c = edge_tbl.get((int(min(ua, ub)), int(max(ua, ub))), ())
                            if len(pr_c) == 2:
                                ndots_c.append(float(normals[pr_c[0][0]] @ normals[pr_c[1][0]]))
                        if ndots_c and float(np.mean(ndots_c)) > -0.76:
                            continue
                    filtered_pos.append(ch_arr)
                if filtered_pos:
                    pos_chains = filtered_pos
            if len(pos_chains) >= 2 and unstructured_auto_te:
                rim = _single_strip_aft_ridge(x, f, edge_tbl, pos_chains, reference_chord, tol, min_downstream)
                if rim is not None:
                    pos_chains = [rim]
                else:
                    # Trim 1-2 overlapping bevel vertices at cranked-wing planform kinks before mirroring
                    # so adjacent co-wing sharp-TE segments connect via a strictly y-monotone local skin path.
                    kink_y_tol = max(tol, 2e-3 * float(reference_chord))
                    wall_adj_pos: dict[int, list[int]] = defaultdict(list)
                    for (ea_k, eb_k) in edge_tbl:
                        if float(x[ea_k, 1]) >= -tol and float(x[eb_k, 1]) >= -tol:
                            if float(x[eb_k, 1] - x[ea_k, 1]) > tol:
                                wall_adj_pos[int(ea_k)].append(int(eb_k))
                            elif float(x[ea_k, 1] - x[eb_k, 1]) > tol:
                                wall_adj_pos[int(eb_k)].append(int(ea_k))

                    def _has_monotone_kink_path(u_start: int, v_goal: int) -> bool:
                        p_s, p_g = x[u_start], x[v_goal]
                        y_g = float(p_g[1])
                        x_lo_k = min(float(p_s[0]), float(p_g[0])) - 0.14 * float(reference_chord)
                        x_hi_k = max(float(p_s[0]), float(p_g[0])) + 0.14 * float(reference_chord)
                        z_lo_k = min(float(p_s[2]), float(p_g[2])) - 0.10 * float(reference_chord)
                        z_hi_k = max(float(p_s[2]), float(p_g[2])) + 0.10 * float(reference_chord)
                        frontier = {int(u_start)}
                        visited = {int(u_start)}
                        for _ in range(4):
                            nxt_f: set[int] = set()
                            for u_cur in frontier:
                                for w_nxt in wall_adj_pos.get(u_cur, ()):
                                    if w_nxt == int(v_goal):
                                        return True
                                    if w_nxt in visited or float(x[w_nxt, 1]) >= y_g - tol:
                                        continue
                                    if (
                                        x_lo_k <= float(x[w_nxt, 0]) <= x_hi_k
                                        and z_lo_k <= float(x[w_nxt, 2]) <= z_hi_k
                                    ):
                                        visited.add(w_nxt)
                                        nxt_f.add(w_nxt)
                            if not nxt_f:
                                break
                            frontier = nxt_f
                        return False

                    pos_chains = sorted(pos_chains, key=lambda c_p: float(x[c_p[0], 1]))
                    for i_p in range(len(pos_chains)):
                        for j_p in range(i_p + 1, len(pos_chains)):
                            ca, cb = pos_chains[i_p], pos_chains[j_p]
                            if labels[ca[0]] != labels[cb[0]]:
                                continue
                            if (
                                float(x[ca[0], 1]) >= float(x[cb[0], 1]) - kink_y_tol
                                or float(x[ca[-1], 1]) >= float(x[cb[-1], 1]) - kink_y_tol
                            ):
                                continue
                            dv_k = x[cb[0]] - x[ca[-1]]
                            if (
                                float(np.linalg.norm(dv_k)) <= 0.14 * float(reference_chord)
                                and abs(float(dv_k[0])) <= 0.12 * float(reference_chord)
                                and abs(float(dv_k[2])) <= 0.10 * float(reference_chord)
                                and (float(dv_k[1]) <= kink_y_tol or not _has_monotone_kink_path(int(ca[-1]), int(cb[0])))
                            ):
                                best_trim = None
                                for ta in (0, 1, 2):
                                    if len(ca) - ta < 3:
                                        continue
                                    for tb in (0, 1, 2):
                                        if ta + tb == 0 or ta + tb > 3 or len(cb) - tb < 3:
                                            continue
                                        u_end = int(ca[-1 - ta])
                                        v_beg = int(cb[tb])
                                        pa_end = x[u_end]
                                        pb_beg = x[v_beg]
                                        if float(pb_beg[1] - pa_end[1]) > kink_y_tol and _has_monotone_kink_path(u_end, v_beg):
                                            cand_k = (ta + tb, float(np.linalg.norm(pb_beg - pa_end)), ta, tb)
                                            if best_trim is None or cand_k < best_trim:
                                                best_trim = cand_k
                                if best_trim is not None:
                                    _, _, ta_b, tb_b = best_trim
                                    if ta_b > 0:
                                        pos_chains[i_p] = ca[: len(ca) - ta_b]
                                    if tb_b > 0:
                                        pos_chains[j_p] = cb[tb_b:]
        chains = []
        short_chains_seen = 0
        for ch_arr in pos_chains:
            if int(partner_sym[ch_arr[0]]) == int(ch_arr[0]):
                full_ch = np.r_[partner_sym[ch_arr[:0:-1]], ch_arr]
                if len(full_ch) >= 3:
                    chains.append(full_ch)
                else:
                    short_chains_seen += 1
            elif len(ch_arr) >= 3 and x[ch_arr[0], 1] > tol:
                chains.append(partner_sym[ch_arr[::-1]])
                chains.append(ch_arr)
            elif len(ch_arr) >= 2:
                short_chains_seen += 1
        adjacent = defaultdict(set)
        for ch_c in chains:
            for u, v in zip(ch_c[:-1], ch_c[1:]):
                adjacent[int(u)].add(int(v))
                adjacent[int(v)].add(int(u))
    else:
        chains = []
        short_chains_seen = 0
        remaining = set(adjacent)
        while remaining:
            ends = [v for v in remaining if len(adjacent[v] & remaining) <= 1]
            if not ends:
                if auto_mode:
                    ends = [min(remaining, key=lambda v: (x[v, 1], x[v, 2], x[v, 0]))]
                else:
                    raise ValueError("Closed or branched candidate ridge requires an explicit cut")
            first = min(ends, key=lambda v: (x[v, 1], x[v, 2], x[v, 0]))
            chain = [first]
            remaining.remove(first)
            while children := adjacent[chain[-1]] & remaining:
                if len(children) != 1:
                    if auto_mode:
                        dv_prev = x[chain[-1]] - x[chain[-2]] if len(chain) >= 2 else np.array([0., 1., 0.])
                        dv_prev = dv_prev / max(float(np.linalg.norm(dv_prev)), 1e-18)
                        child = max(
                            children,
                            key=lambda w: float(((x[w] - x[chain[-1]]) / max(float(np.linalg.norm(x[w] - x[chain[-1]])), 1e-18)) @ dv_prev),
                        )
                    else:
                        raise ValueError("Branched candidate ridge requires an explicit cut")
                else:
                    child = children.pop()
                chain.append(child)
                remaining.remove(child)
            if len(chain) < 3:
                if auto_mode:
                    short_chains_seen += 1
                    continue
                raise ValueError("Candidate ridge needs at least three stations")
            chains.append(np.asarray(chain))
    if auto_mode and not chains and short_chains_seen > 0:
        raise ValueError("Candidate ridge needs at least three stations")
    if auto_mode and len(chains) >= 2:
        decl_lens = [
            float(np.sum(np.linalg.norm(np.diff(np.asarray(p, dtype=float), axis=0), axis=1)))
            for p in (declared_te_polylines or ())
            if len(p) >= 2
        ]
        min_chain_len = min(0.10 * float(reference_chord), 0.25 * min(decl_lens)) if decl_lens else 0.08 * float(reference_chord)
        kept_chains = [
            ch_c for ch_c in chains
            if float(np.sum(np.linalg.norm(np.diff(x[ch_c], axis=0), axis=1))) >= min_chain_len
        ]
        if kept_chains and len(kept_chains) < len(chains):
            chains = kept_chains
            adjacent = defaultdict(set)
            for ch_c in chains:
                for u, v in zip(ch_c[:-1], ch_c[1:]):
                    adjacent[int(u)].add(int(v))
                    adjacent[int(v)].add(int(u))

    bridges: dict[int, list[tuple[int, int]]] = {}
    if frozen_groups is not None:
        chains = [g.wake_wall_indices[g.wake_attachment_nodes] for g in frozen_groups]
        for k, group in enumerate(frozen_groups):
            # One sheet can have several cuts, including one-edge contacts
            # with no interior contact pair. Their counts cannot locate them.
            intervals = group.wall_contact_intervals
            if intervals:
                bridges[k] = list(intervals)
            elif intervals is None and group.contact_pairs is not None:
                raise ValueError("Frozen wake with wall contact requires explicit attachment intervals")
    elif continuous_root and len(chains) == 2:
        joined, first, length = _aft_bridge(x, f, chains, labels, tol)
        chains = [joined]
        bridges[0] = [(first, length)]
    elif symmetry and continuous_root is not False:
        # First merge any spanwise-consecutive sharp-(x, z) aft-silhouette chains on the same body
        # (e.g. steep BWB wing-body fillet steps where spanwise slope tilts 3D normals outboard).
        emap = _edge_table(f)
        xz = normals[:, [0, 2]]
        xz_n = xz / np.maximum(np.linalg.norm(xz, axis=1, keepdims=True), 1e-12)

        def _is_aft_knife_bridge(path_nodes):
            for u, v in zip(path_nodes[:-1], path_nodes[1:]):
                pair = emap.get((int(min(u, v)), int(max(u, v))))
                if pair is None or len(pair) != 2:
                    return False
                ii, jj = pair[0][0], pair[1][0]
                if float(xz_n[ii] @ xz_n[jj]) > -0.5 or float(normals[ii, 2] * normals[jj, 2]) >= 0.0:
                    return False
                tt = x[v] - x[u]
                ds = np.array([1., 0., 0.]) - tt * tt[0] / (tt @ tt)
                up = (centers[[ii, jj]] - x[u]) @ ds
                if np.linalg.norm(ds) < min_downstream or np.any(up >= -tol):
                    return False
            return True

        by_body = defaultdict(list)
        for idx_c, ch_c in enumerate(chains):
            if np.all(np.diff(x[ch_c, 1]) > tol):
                by_body[int(labels[ch_c[0]])].append(idx_c)
        if any(len(v) >= 3 for v in by_body.values()):
            consumed = set()
            rebuilt = []
            for _, idxs in by_body.items():
                if len(idxs) < 3:
                    continue
                ordered = sorted(idxs, key=lambda k_i: float(x[chains[k_i][0], 1]))
                if (
                    len(chains[ordered[0]]) != len(chains[ordered[-1]])
                    or not np.allclose(x[chains[ordered[0]]] * [1., -1., 1.], x[chains[ordered[-1]][::-1]], atol=tol, rtol=0.)
                ):
                    continue
                cur = chains[ordered[0]]
                ok_join = True
                other_res = set(adjacent).difference(*[set(chains[k_i]) for k_i in ordered])
                for nxt_i in ordered[1:]:
                    nxt = chains[nxt_i]
                    if x[cur[-1], 1] >= x[nxt[0], 1] - tol:
                        ok_join = False
                        break
                    try:
                        joined, fst, ln = _aft_bridge(x, f, [cur, nxt], labels, tol, other_res)
                    except ValueError:
                        ok_join = False
                        break
                    if not _is_aft_knife_bridge(joined[fst : fst + ln + 1]):
                        ok_join = False
                        break
                    cur = joined
                if ok_join:
                    consumed.update(ordered)
                    rebuilt.append(cur)
            if consumed:
                chains = rebuilt + [ch_c for idx_c, ch_c in enumerate(chains) if idx_c not in consumed]
                adjacent = defaultdict(set)
                for ch_c in chains:
                    for u, v in zip(ch_c[:-1], ch_c[1:]):
                        adjacent[int(u)].add(int(v))
                        adjacent[int(v)].add(int(u))

        excl_bridges = set(_excluded_bridge_ids or ())
        bridge_pair_key_by_chain: dict[int, tuple] = {}
        bridge_gap_keys_by_chain: dict[int, list[tuple]] = {}
        match_tol = max(tol, 2e-3 * float(reference_chord)) if auto_mode else tol
        if auto_mode and len(chains) >= 2:
            def _chain_wing_pair_id(ch_arr):
                if seg_data is not None:
                    mid_pts = x[ch_arr]
                    best_wid = -1
                    best_d = np.inf
                    for wid, poly in enumerate(declared_te_polylines):
                        pa = np.asarray(poly, dtype=float)
                        if len(pa) < 2:
                            continue
                        sd = _build_declared_te_segments([pa])
                        if sd is None:
                            continue
                        ds = [float(_point_to_segments_dist(p, sd)[0].min()) for p in mid_pts]
                        md = float(np.median(ds))
                        if md < best_d:
                            best_d = md
                            best_wid = wid
                    return best_wid // 2 if best_wid >= 0 else -1
                # Pure-geometry mirror partnership key: canonicalize +y end coordinates
                pos_end = ch_arr[-1] if float(x[ch_arr[-1], 1]) >= abs(float(x[ch_arr[0], 1])) else ch_arr[0]
                return (
                    int(round(float(x[pos_end, 0]) / max(0.05 * float(reference_chord), 1e-4))),
                    int(round(float(x[pos_end, 2]) / max(0.05 * float(reference_chord), 1e-4))),
                    int(round(abs(float(x[pos_end, 1])) / max(0.05 * float(reference_chord), 1e-4))),
                )

            grouped_wp = defaultdict(list)
            for idx_c, ch_c in enumerate(chains):
                if np.ptp(x[ch_c, 1]) > match_tol and np.all(np.diff(x[ch_c, 1]) >= -match_tol):
                    if np.any(np.diff(x[ch_c, 1]) <= tol):
                        ok_step = np.diff(x[ch_c, 1]) > tol
                        best_s = best_e = cur_s = 0
                        for k_st, ok_v in enumerate(ok_step):
                            if ok_v:
                                if k_st + 1 - cur_s > best_e - best_s:
                                    best_s, best_e = cur_s, k_st + 1
                            else:
                                cur_s = k_st + 1
                        if best_e - best_s + 1 >= 3:
                            chains[idx_c] = np.asarray(ch_c[best_s : best_e + 1], dtype=int)
                            ch_c = chains[idx_c]
                        else:
                            continue
                    wp_id = _chain_wing_pair_id(ch_c)
                    if wp_id != -1:
                        grouped_wp[(int(labels[ch_c[0]]), wp_id)].append(idx_c)

            # Merge collinear same-wing spanwise chains interrupted by an off-center boom/pod on the same body.
            wp_keys = sorted(grouped_wp.keys())
            uf_par = {k: k for k in wp_keys}

            def _uf_find(k):
                while uf_par[k] != k:
                    uf_par[k] = uf_par[uf_par[k]]
                    k = uf_par[k]
                return k

            pos_chain_info = []
            for k in wp_keys:
                if len(grouped_wp[k]) == 2:
                    idxs_k = sorted(grouped_wp[k], key=lambda ki: float(x[chains[ki][0], 1]))
                    ch_l, ch_r = chains[idxs_k[0]], chains[idxs_k[1]]
                    if float(x[ch_l[-1], 1]) < -tol and float(x[ch_r[0], 1]) > tol:
                        pos_chain_info.append((k, ch_r))
                elif len(grouped_wp[k]) == 1:
                    ch_s = chains[grouped_wp[k][0]]
                    if float(x[ch_s[0], 1]) < -tol and float(x[ch_s[-1], 1]) > tol:
                        ch_pos = ch_s[x[ch_s, 1] >= -tol]
                        if len(ch_pos) >= 2:
                            pos_chain_info.append((k, ch_pos))
            for ka, kb in _spanwise_continuations(x, pos_chain_info, reference_chord):
                uf_par[_uf_find(kb)] = _uf_find(ka)
            if any(_uf_find(k) != k for k in wp_keys):
                merged_groups_wp = defaultdict(list)
                for k in wp_keys:
                    merged_groups_wp[_uf_find(k)].extend(grouped_wp[k])
                grouped_wp = merged_groups_wp

            consumed_wp = set()
            merged_wp = []
            bridge_gap_keys_by_chain: dict[int, list[tuple]] = {}
            global_reserved_wp = set(adjacent)
            # Exclude internal flow-through duct vertices from fuselage root bridges (pure geometry).
            cavity_bridge_verts: set[int] = set()
            if auto_mode and seg_data is None:
                needs_root_cav = any(
                    len(idxs_c) >= 2 and any(
                        partner_sym is not None and float(x[chains[ci][0], 1]) > tol
                        for ci in idxs_c
                    )
                    for idxs_c in grouped_wp.values()
                )
                if needs_root_cav:
                    from .skin_mesh import enclosed_cavity_face_mask
                    # Query only body faces in the central fuselage corridor around ridge root ends.
                    root_y_max = max(
                        (
                            min(abs(float(x[chains[ci][0], 1])), abs(float(x[chains[ci][-1], 1])))
                            for idxs_c in grouped_wp.values() if len(idxs_c) >= 2
                            for ci in idxs_c
                        ),
                        default=0.0,
                    )
                    root_x_vals = [
                        float(x[chains[ci][0 if abs(float(x[chains[ci][0], 1])) <= abs(float(x[chains[ci][-1], 1])) else -1], 0])
                        for idxs_c in grouped_wp.values() if len(idxs_c) >= 2
                        for ci in idxs_c
                    ]
                    if root_x_vals and root_y_max > tol:
                        rx_lo = min(root_x_vals) - 0.6 * float(reference_chord)
                        rx_hi = max(root_x_vals) + 1.2 * float(reference_chord)
                        ry_hi = root_y_max + 0.15 * float(reference_chord)
                        if is_half_input and f_half_in is not None and v_half_in is not None:
                            ch_f = centers[:f_half_in]
                            q_cf = np.flatnonzero((ch_f[:, 0] >= rx_lo) & (ch_f[:, 0] <= rx_hi) & (ch_f[:, 1] <= ry_hi))
                            if len(q_cf):
                                cm_h = enclosed_cavity_face_mask(x[:v_half_in], f[:f_half_in], face_ids=q_cf, is_half=True)
                                cav_v_h = np.zeros(v_half_in, dtype=bool)
                                ext_v_h = np.zeros(v_half_in, dtype=bool)
                                cav_v_h[f[:f_half_in][cm_h].ravel()] = True
                                ext_v_h[f[:f_half_in][~cm_h].ravel()] = True
                                pure_cav = np.flatnonzero(cav_v_h & ~ext_v_h)
                                for vv in pure_cav:
                                    cavity_bridge_verts.add(int(vv))
                                    if partner_sym is not None:
                                        cavity_bridge_verts.add(int(partner_sym[vv]))
            retryable = set()
            pos_spans_by_body: dict[int, list[tuple[float, float, np.ndarray]]] = defaultdict(list)
            for ch_sp in chains:
                ch_sp_pos = ch_sp[x[ch_sp, 1] >= -tol]
                if len(ch_sp_pos) >= 2 and float(x[ch_sp_pos[-1], 1]) > match_tol:
                    pos_spans_by_body[int(labels[ch_sp[0]])].append(
                        (float(x[ch_sp_pos[0], 1]), float(x[ch_sp_pos[-1], 1]), ch_sp_pos)
                    )
            for (lbl_k, _wp_id), idxs in sorted(grouped_wp.items()):
                if len(idxs) < 2:
                    continue
                b_key = (lbl_k, _wp_id)
                ordered = sorted(idxs, key=lambda ki: float(x[chains[ki][0], 1]))
                y_lo = float(x[chains[ordered[0]][0], 1])
                y_hi = float(x[chains[ordered[-1]][-1], 1])
                if not (y_lo < -tol and y_hi > tol):
                    continue
                reserved_wp = set(global_reserved_wp)
                # Build pieces: bridge across valid gaps, split cleanly at excluded/failed gaps.
                cur = chains[ordered[0]]
                cur_bridges: list[tuple[int, int]] = []
                cur_gap_keys: list[tuple] = []
                built_pieces: list[tuple[np.ndarray, list[tuple[int, int]], list[tuple]]] = []
                for nxt_i in ordered[1:]:
                    nxt = chains[nxt_i]
                    y_l, y_r = float(x[cur[-1], 1]), float(x[nxt[0], 1])
                    gap = (int(cur[-1]), int(nxt[0]))
                    if partner_sym is not None:
                        gap = min(gap, tuple(map(int, partner_sym[list(gap[::-1])])))
                    g_key = ("gap", *gap)
                    root = (unstructured_auto_te and partner_sym is not None
                            and partner_sym[cur[-1]] == nxt[0])
                    root_occluded = False
                    if root and y_r > 0.15 * float(reference_chord):
                        x_r0, z_r0 = float(x[nxt[0], 0]), float(x[nxt[0], 2])
                        for oy0, oy1, o_ch_p in pos_spans_by_body.get(int(lbl_k), ()):
                            if oy0 >= y_r - 0.05 * float(reference_chord):
                                continue
                            ov_in = min(oy1, y_r) - max(oy0, 0.0)
                            o_span = max(oy1 - oy0, 1e-9)
                            if ov_in >= 0.70 * o_span and ov_in >= 0.20 * float(reference_chord):
                                o_end_pt = x[o_ch_p[-1]]
                                if (
                                    abs(float(o_end_pt[0]) - x_r0) < 0.55 * float(reference_chord)
                                    and abs(float(o_end_pt[2]) - z_r0) < 0.40 * float(reference_chord)
                                ):
                                    root_occluded = True
                                    break
                    proposal = None
                    if not root_occluded and b_key not in excl_bridges and g_key not in excl_bridges and y_l < y_r - tol:
                        blocked = (reserved_wp | cavity_bridge_verts).difference([cur[-1], nxt[0]])
                        if g_key not in _retry_roots:
                            try:
                                proposal = _aft_bridge(
                                    x, f, [cur, nxt], labels, tol, blocked,
                                    allow_unstructured=True, partner=partner_sym,
                                    chord=reference_chord,
                                )
                            except ValueError:
                                pass
                            if proposal is not None and not _local_bridge(x, proposal, reference_chord, symmetric_root=bool(root)):
                                proposal = None
                            if root and proposal is not None:
                                retryable.add(g_key)
                        if root and proposal is None:
                            cut = _root_cut(x, edge_tbl, normals, nxt[0], partner_sym, blocked, tol)
                            if cut is not None:
                                trial = (np.r_[cur, cut, nxt], len(cur)-1, len(cut)+1)
                                if _local_bridge(x, trial, reference_chord, symmetric_root=True):
                                    proposal = trial
                    if proposal is None:
                        built_pieces.append((cur, cur_bridges, cur_gap_keys))
                        cur = nxt
                        cur_bridges = []
                        cur_gap_keys = []
                        continue
                    joined, fst, ln = proposal
                    cur_bridges.append((fst, ln))
                    cur_gap_keys.append(g_key)
                    reserved_wp.update(joined)
                    cur = joined
                built_pieces.append((cur, cur_bridges, cur_gap_keys))
                if any(br for _, br, _ in built_pieces):
                    for pc_arr, pc_br, pc_gkeys in built_pieces:
                        new_idx_m = len(merged_wp)
                        if pc_br:
                            bridges[new_idx_m] = pc_br
                            bridge_pair_key_by_chain[new_idx_m] = b_key
                            bridge_gap_keys_by_chain[new_idx_m] = pc_gkeys
                        merged_wp.append(pc_arr)
                    consumed_wp.update(ordered)
                    global_reserved_wp = reserved_wp
            if consumed_wp:
                chains = merged_wp + [ch_c for idx_c, ch_c in enumerate(chains) if idx_c not in consumed_wp]
        else:
            reserved = set(adjacent)
            paired, merged = set(), []
            for i, left in enumerate(chains):
                if i in paired:
                    continue
                match = None
                if x[left[-1], 1] < -tol and np.all(np.diff(x[left, 1]) > tol):
                    match = next((j for j, right in enumerate(chains) if j != i
                                  and labels[left[0]] == labels[right[0]] and len(left) == len(right)
                                  and np.allclose(x[left]*[1., -1., 1.], x[right[::-1]],
                                                  atol=match_tol, rtol=0.)), None)
                if match is not None:
                    right = chains[match]
                    left, first, length = _aft_bridge(x, f, [left, right], labels, tol,
                                                      reserved.difference([left[-1], right[0]]))
                    reserved.update(left)
                    bridges[len(merged)] = [(first, length)]
                    paired.add(match)
                merged.append(left)
            chains = merged
    if _check_mirror_bridges and auto_mode and partner_sym is not None and bridges and continuous_root is None:
        unmatched = _unmatched_mirror_ridges(chains, bridges, partner_sym)
        rejected = {bridge_pair_key_by_chain[i] for i in unmatched if i in bridge_pair_key_by_chain}
        if rejected - excl_bridges:
            # Restart without the invalid bridge proposals. Keep other mirrored root continuations.
            return candidate_mesh(
                vertices, faces, reference_area=reference_area, reference_chord=reporting_chord,
                reference_point=reference_point, max_wedge_deg=max_wedge_deg, wake_chords=wake_chords,
                wake_panels=wake_panels, symmetry=symmetry, min_downstream=min_downstream,
                declared_te_polylines=declared_te_polylines, unstructured_auto_te=unstructured_auto_te,
                wake_collision_mode=wake_collision_mode,
                _excluded_bridge_ids=excl_bridges | rejected, _chain_trims=_chain_trims,
                _check_mirror_bridges=True, _retry_roots=_retry_roots,
            )
    # Apply any concave junction-pocket end-station trims requested during recursive contact recovery.
    trim_map = dict(_chain_trims or {})
    if trim_map:
        trimmed_chains = []
        for idx_ch, ch_c in enumerate(chains):
            tl, tr = trim_map.get(idx_ch, (0, 0))
            if idx_ch in bridges:
                ivs = bridges[idx_ch]
                min_fst = min(fst for fst, _ in ivs)
                max_end = max(fst + ln for fst, ln in ivs)
                if (tl > 0 or tr > 0) and tl <= min_fst - 2 and (len(ch_c) - tr) >= max_end + 2 and (len(ch_c) - tl - tr) >= 5:
                    end_i = len(ch_c) - tr if tr > 0 else len(ch_c)
                    trimmed_chains.append(ch_c[tl:end_i])
                    bridges[idx_ch] = [(fst - tl, ln) for fst, ln in ivs]
                else:
                    trimmed_chains.append(ch_c)
                continue
            if (tl > 0 or tr > 0) and len(ch_c) - tl - tr >= 3:
                end_i = len(ch_c) - tr if tr > 0 else len(ch_c)
                trimmed_chains.append(ch_c[tl:end_i])
            else:
                trimmed_chains.append(ch_c)
        chains = trimmed_chains

    owner = np.full(len(f), -1, int)
    if not chains:
        return MultiLiftingMesh(x, f, bank, owner, f.copy(), len(x), (), reference_area,
                                reporting_chord, point, symmetry, half_model=is_half_input,
                                n_half_vertices=v_half_in, n_half_faces=f_half_in,
                                geometry_chord=reference_chord if unstructured_auto_te else None,
                                wake_collision_mode=wake_collision_mode)

    # For one continuous wing use its actual root chord for transport and
    # core sizing. Averaging over the span shortens both on highly tapered
    # wings. Never use the root envelope across several shedding surfaces.
    if unstructured_auto_te and len(chains) == 1:
        root = x[np.abs(x[:, 1]) <= tol]
        line = x[chains[0]]
        if len(root) and line[:, 1].min() < -tol and line[:, 1].max() > tol:
            root_chord = float(np.ptp(root[:, 0]))
            if abs(root[:, 0].max() - line[:, 0][np.abs(line[:, 1]).argmin()]) <= te_tol:
                reference_chord = max(reference_chord, root_chord)
    wakes, cuts, rows = [], [], []
    extended = [x]
    offset = len(x)
    ext_chunks = [x]
    chain_nodes = []
    for chain in chains:
        downstream = np.arange(offset, offset + wake_panels*len(chain)).reshape(wake_panels, -1)
        offset += downstream.size
        nodes = np.vstack((chain, downstream))
        rows.append(nodes)
        chain_nodes.append((chain, nodes))
        for s in np.linspace(0., 1., wake_panels+1)[1:]:
            ext_chunks.append(x[chain] + [s*s*wake_chords*reference_chord, 0., 0.])
    extended = np.concatenate(ext_chunks)
    for chain, nodes in chain_nodes:
        a, b = nodes[:-1], nodes[1:]
        qa, qb, qc, qd = a[:, :-1], b[:, :-1], b[:, 1:], a[:, 1:]
        faces1 = np.stack((qa, qb, qc), axis=-1).reshape(-1, 3)
        faces2 = np.stack((qa, qc, qd), axis=-1).reshape(-1, 3)
        d_ac = np.linalg.norm(extended[qa] - extended[qc], axis=-1).reshape(-1)
        d_bd = np.linalg.norm(extended[qb] - extended[qd], axis=-1).reshape(-1)
        if symmetry:
            # Chains ordered by increasing y reverse direction on reflection.
            # Parallel mirrored fins ordered by increasing z do not.
            mirror_flip = np.tile((x[chain[:-1], 1]+x[chain[1:], 1] < -tol)
                                  & (np.ptp(x[chain, 1]) > tol), wake_panels)
            use_bd = (d_ac > d_bd + tol) | ((np.abs(d_ac - d_bd) <= tol) & mirror_flip)
        else:
            use_bd = d_ac > d_bd + tol
        if np.any(use_bd):
            faces1[use_bd] = np.stack((qa, qb, qd), -1).reshape(-1, 3)[use_bd]
            faces2[use_bd] = np.stack((qb, qc, qd), -1).reshape(-1, 3)[use_bd]
        wakes.append(np.stack((faces1, faces2), axis=1).reshape(-1, 3))
        cuts.append(np.column_stack((chain[:-1], chain[1:])))
    # Only the jump support on the wall enters the trace split.
    support = np.zeros((len(extended), 1))
    for chain in chains:
        support[chain[1:-1]] = 1.
    edges = np.concatenate(cuts)
    kinds = np.full(len(edges), "trailing_edge", dtype="U19")
    offsets = np.cumsum([0]+list(map(len, cuts)))
    for k, iv_list in bridges.items():
        for first, length in iv_list:
            start = offsets[k]+first
            kinds[start:start+length] = "smooth_wall_contact"
    try:
        trace = split_wall_trace_fans(extended, f, np.concatenate(wakes), edges, kinds, support)
    except ValueError:
        if auto_mode and continuous_root is None and symmetry and bridges:
            drop_all = set(bridge_pair_key_by_chain.values()) - excl_bridges
            if drop_all:
                return candidate_mesh(
                    vertices, faces,
                    reference_area=reference_area,
                    reference_chord=reporting_chord,
                    reference_point=reference_point,
                    max_wedge_deg=max_wedge_deg,
                    wake_chords=wake_chords,
                    wake_panels=wake_panels,
                    continuous_root=False,
                    symmetry=symmetry,
                    frozen_groups=frozen_groups,
                    min_downstream=min_downstream,
                    declared_te_polylines=declared_te_polylines,
                    unstructured_auto_te=unstructured_auto_te,
                    wake_collision_mode=wake_collision_mode,
                    _check_mirror_bridges=_check_mirror_bridges,
                )
        raise
    # Connected wall faces belong to one body. For multiple ridges on the
    # same body no unique pressure-load partition exists in this interface.
    groups = []
    ridge_count = np.bincount([labels[c[0]] for c in chains])
    for k, (chain, wake, nodes_by_row) in enumerate(zip(chains, wakes, rows)):
        ids = np.flatnonzero(labels[f[:, 0]] == labels[chain[0]])
        shared = ridge_count[labels[chain[0]]] > 1
        if not shared:
            owner[ids] = k
        by_node = {node: i for i, node in enumerate(trace["te_geo"])}
        active = np.ones(len(chain), bool)
        iv_list = bridges.get(k, [])
        for first, length in iv_list:
            active[first+1:first+length] = False
        stations = np.array([by_node[v] for v in chain[active][1:-1]], int)
        nodes = trace["te_geo"][stations]
        wake_nodes, local = np.unique(wake, return_inverse=True)
        columns = np.searchsorted(wake_nodes, nodes_by_row)
        gamma_y = x[chain[active], 1]
        active_idx = np.flatnonzero(active)[1:-1]
        hats = np.zeros((len(chain), len(gamma_y)-2))
        hats[active_idx] = np.eye(len(gamma_y)-2)
        active_cols = {int(v_idx): col for col, v_idx in enumerate(active_idx)}
        contact = {}
        if iv_list:
            y = x[chain, 1]
            for first, length in iv_list:
                sl = slice(first+1, first+length)
                denom = max(float(y[first+length] - y[first]), 1e-18)
                fraction = (y[sl] - y[first]) / denom
                c_l = active_cols.get(first)
                c_r = active_cols.get(first+length)
                if c_l is not None:
                    hats[sl, c_l] = 1. - fraction
                if c_r is not None:
                    hats[sl, c_r] = fraction
            by_vertex = {v: i for i, v in enumerate(chain)}
            keep = np.isin(trace["contact_geo"], chain)
            contact = dict(contact_pairs=trace["contact_pairs"][keep],
                           contact_gamma_hat=hats[[by_vertex[v] for v in trace["contact_geo"][keep]]])
        basis = np.empty((len(wake_nodes), hats.shape[1]))
        basis[columns] = hats
        anchors = np.empty_like(wake_nodes)
        anchors[columns] = chain
        station = np.empty(len(wake_nodes))
        station[columns] = np.r_[0., np.cumsum(np.linalg.norm(np.diff(x[chain], axis=0), axis=1))]
        grp = LiftingGroup(
            name=f"ridge_{k}", face_ids=ids, te_pairs=trace["te_pairs"][stations],
            te_xyz=x[nodes], te_pair_y=x[nodes, 1], wake_xyz=extended[wake_nodes],
            wake_faces=local.reshape(wake.shape), gamma_y=gamma_y, gamma_hat=basis, **contact,
            shared_wall=shared, wake_wall_indices=anchors,
            material_station=station,
            wall_contact_intervals=tuple(iv_list),
            chord=reference_chord, reference_area=reference_area,
            te_face_pairs=tuple(trace["te_face_pairs"][s] for s in stations),
            wake_attachment_nodes=np.searchsorted(wake_nodes, chain))
        # On 3D unstructured wing-body / pylon T-junctions, never enforce nonlinear pressure-Kutta
        # right on the body-wall junction corner vertex when the adjoining sharp-TE segment retains
        # >= 2 clean interior Kutta stations of its own; instead, carry constant circulation strictly
        # from that segment's own first clean station (never tying across a bridge gap).
        if unstructured_auto_te and iv_list and len(active_idx) >= 4:
            # Partition chain into contiguous sharp-TE runs separated by wall_contact_intervals.
            sorted_ivs = sorted((int(f_i), int(l_i)) for f_i, l_i in iv_list)
            sharp_runs: list[tuple[int, int]] = []
            cur_s = 0
            for f_i, l_i in sorted_ivs:
                if f_i > cur_s:
                    sharp_runs.append((cur_s, f_i))
                cur_s = f_i + l_i
            if cur_s < len(chain) - 1:
                sharp_runs.append((cur_s, len(chain) - 1))

            bridge_ends = {int(f_i) for f_i, _ in sorted_ivs} | {int(f_i + l_i) for f_i, l_i in sorted_ivs}
            act_set = {int(v_p) for v_p in active_idx}
            drop_to_neighbor: dict[int, int] = {}
            for r_lo, r_hi in sharp_runs:
                run_act = [v_p for v_p in range(r_lo, r_hi + 1) if v_p in act_set]
                cand_lo = r_lo in bridge_ends and r_lo in act_set
                cand_hi = r_hi in bridge_ends and r_hi in act_set
                n_drop = int(cand_lo) + int(cand_hi)
                if n_drop > 0 and len(run_act) - n_drop >= 2:
                    if cand_lo:
                        drop_to_neighbor[r_lo] = run_act[1]
                    if cand_hi:
                        drop_to_neighbor[r_hi] = run_act[-2]

            if symmetry and partner_sym is not None and drop_to_neighbor:
                chain_pos_by_v = {int(v_id): c_pos for c_pos, v_id in enumerate(chain)}
                # Keep only drops whose mirror twin is also dropped so symmetry_maps stays exact.
                sym_drops: dict[int, int] = {}
                for dv_pos, nb_pos in drop_to_neighbor.items():
                    mir_v = int(partner_sym[int(chain[dv_pos])])
                    mir_pos = chain_pos_by_v.get(mir_v)
                    if mir_pos is None or mir_pos in drop_to_neighbor:
                        sym_drops[dv_pos] = nb_pos
                drop_to_neighbor = sym_drops

            keep_mask = np.array([int(v_pos) not in drop_to_neighbor for v_pos in active_idx], dtype=bool)
            if int(keep_mask.sum()) >= 2 and not bool(keep_mask.all()):
                keep_cols = np.flatnonzero(keep_mask)
                pos_to_kept_col = {int(active_idx[k_i]): c_out for c_out, k_i in enumerate(keep_cols)}
                T_j = np.zeros((len(active_idx), len(keep_cols)), dtype=float)
                for c_out, c_in in enumerate(keep_cols):
                    T_j[c_in, c_out] = 1.0
                for d_in in np.flatnonzero(~keep_mask):
                    nb_pos = drop_to_neighbor[int(active_idx[d_in])]
                    T_j[d_in, pos_to_kept_col[nb_pos]] = 1.0
                dropped_m = ~keep_mask
                extra_cp = grp.te_pairs[dropped_m]
                extra_ch = T_j[dropped_m]
                new_cp = extra_cp if grp.contact_pairs is None else np.vstack((grp.contact_pairs, extra_cp))
                new_ch = extra_ch if grp.contact_gamma_hat is None else np.vstack((grp.contact_gamma_hat @ T_j, extra_ch))
                new_gy = np.r_[grp.gamma_y[0], grp.te_pair_y[keep_mask], grp.gamma_y[-1]]
                new_tfp = tuple(p_tf for p_tf, km in zip(grp.te_face_pairs, keep_mask) if km)
                grp = replace(
                    grp,
                    te_pairs=grp.te_pairs[keep_mask],
                    te_xyz=grp.te_xyz[keep_mask],
                    te_pair_y=grp.te_pair_y[keep_mask],
                    gamma_y=new_gy,
                    gamma_hat=grp.gamma_hat @ T_j,
                    contact_pairs=new_cp,
                    contact_gamma_hat=new_ch,
                    te_face_pairs=new_tfp,
                )
        groups.append(grp)
    mesh = MultiLiftingMesh(
        x, f, bank, owner, trace["dof_face"], trace["ndof_mu"],
        tuple(groups), reference_area, reporting_chord, point, symmetry,
        geometry_chord=reference_chord if unstructured_auto_te else None,
        half_model=is_half_input,
        n_half_vertices=v_half_in,
        n_half_faces=f_half_in,
        wake_collision_mode=wake_collision_mode,
    )
    if wake_collision_mode == "soft_core_w1":
        from .p1_wake_collision_w1 import prepare_w1_fixed_wake
        return prepare_w1_fixed_wake(mesh)
    from .p1_geometry_contact import GeometryGates, geometry_audit, wake_wall_attachments
    from .p1_steady_free_wake import prepare_wake_material
    gates = GeometryGates()
    straight = mesh
    allow_ig_init = bool(auto_mode and len(groups) >= 2)
    audit = geometry_audit(
        mesh,
        {g.name: g.wake_xyz for g in groups},
        {g.name: prepare_wake_material(g) for g in groups},
        gates,
        declared=wake_wall_attachments(mesh, gates.tolerance_fraction * reference_chord),
        allow_inter_group_crossing=allow_ig_init,
    )
    if (audit["reason"] or audit["detail"]["contacts"]["pre_existing"]) and auto_mode:
        mesh, audit = _deflect_wake_clear_of_walls(
            mesh, reference_chord, allow_inter_group_crossing=allow_ig_init
        )
    if (audit["reason"] or audit["detail"]["contacts"]["pre_existing"]) and auto_mode and continuous_root is None and symmetry and bridges:
        c_det = audit["detail"]["contacts"]
        bad_pairs_all = list(c_det.get("pre_existing_pairs", [])) + list(c_det.get("violations", []))
        bad_g_names = {p["group"] for p in bad_pairs_all}
        ip = c_det.get("intersection_pair")
        if ip:
            bad_g_names.update(item[0] for item in ip)
        bridged_g_names = {f"ridge_{ch_idx}" for ch_idx in bridge_pair_key_by_chain}
        new_excl = set(excl_bridges)
        any_unmatched_outboard = False
        if bool(bad_g_names & bridged_g_names):
            for ch_idx, b_key in bridge_pair_key_by_chain.items():
                g_nm = f"ridge_{ch_idx}"
                if g_nm not in bad_g_names:
                    continue
                g_obj_b = groups[ch_idx]
                iv_list_b = bridges.get(ch_idx, [])
                g_keys_b = bridge_gap_keys_by_chain.get(ch_idx, [])
                g_bad_b = [p for p in bad_pairs_all if p.get("group") == g_nm]
                matched_gap = False
                if iv_list_b and len(g_keys_b) == len(iv_list_b) and g_bad_b:
                    from .p1_filament_free_wake import structured_wake as _sw_b
                    grid_b = _sw_b(g_obj_b)
                    v2c_b = {
                        int(grid_b[r_b, c_b]): c_b
                        for c_b in range(grid_b.shape[1])
                        for r_b in range(grid_b.shape[0])
                    }
                    hit_cols_b: set[int] = set()
                    for p in g_bad_b:
                        wf_i = int(p.get("wake_face", -1))
                        if 0 <= wf_i < len(g_obj_b.wake_faces):
                            for nid in g_obj_b.wake_faces[wf_i]:
                                if int(nid) in v2c_b:
                                    hit_cols_b.add(v2c_b[int(nid)])
                    for (fst_b, ln_b), g_key_b in zip(iv_list_b, g_keys_b):
                        if any(fst_b - 3 <= c <= fst_b + ln_b + 3 for c in hit_cols_b):
                            new_excl.add(g_key_b)
                            matched_gap = True
                    if not matched_gap and hit_cols_b:
                        any_unmatched_outboard = True
                if not matched_gap and not g_bad_b:
                    # Intra-sheet fold/intersection without specific wall-face pairs: drop this bridge pair.
                    if g_keys_b:
                        new_excl.update(g_keys_b)
                    else:
                        new_excl.add(b_key)
            # A failed extrusion need not imply a free tip. Try the local
            # symmetric cut once, with the same trace and contact checks.
            if len(new_excl) > len(excl_bridges):
                retry = new_excl & retryable
                return candidate_mesh(
                    vertices, faces,
                    reference_area=reference_area,
                    reference_chord=reporting_chord,
                    reference_point=reference_point,
                    max_wedge_deg=max_wedge_deg,
                    wake_chords=wake_chords,
                    wake_panels=wake_panels,
                    continuous_root=None,
                    symmetry=symmetry,
                    frozen_groups=frozen_groups,
                    min_downstream=min_downstream,
                    declared_te_polylines=declared_te_polylines,
                    unstructured_auto_te=unstructured_auto_te,
                    _excluded_bridge_ids=new_excl - retry,
                    _retry_roots=_retry_roots | retry,
                    _check_mirror_bridges=_check_mirror_bridges,
                )
            if not any_unmatched_outboard:
                return candidate_mesh(
                    vertices, faces,
                    reference_area=reference_area,
                    reference_chord=reporting_chord,
                    reference_point=reference_point,
                    max_wedge_deg=max_wedge_deg,
                    wake_chords=wake_chords,
                    wake_panels=wake_panels,
                    continuous_root=False,
                    symmetry=symmetry,
                    frozen_groups=frozen_groups,
                    min_downstream=min_downstream,
                    declared_te_polylines=declared_te_polylines,
                    unstructured_auto_te=unstructured_auto_te,
                    _chain_trims=_chain_trims,
                    _check_mirror_bridges=_check_mirror_bridges,
                )
    if ((audit["reason"] or audit["detail"]["contacts"]["pre_existing"])
            and unstructured_auto_te and frozen_groups is None):
        seeded = _bisector_release(straight, chains, edge_tbl, normals, reference_chord)
        candidate, checked = _deflect_wake_clear_of_walls(
            seeded, reference_chord, allow_inter_group_crossing=allow_ig_init)
        if not checked["reason"] and not checked["detail"]["contacts"]["pre_existing"]:
            return candidate
        mesh, audit = candidate, checked
    if (audit["reason"] or audit["detail"]["contacts"]["pre_existing"]) and auto_mode:
        # Concave junction-pocket TE trim fallback on unbridged or outer-end-of-bridged ridges.
        c_det = audit["detail"]["contacts"]
        bad_pairs = list(c_det.get("pre_existing_pairs", [])) + list(c_det.get("violations", []))
        ip_end = c_det.get("intersection_pair") or ()
        new_trims = dict(_chain_trims or {})
        trimmed_any = False
        for ch_idx, g_obj in enumerate(groups):
            g_bad = [p for p in bad_pairs if p.get("group") == g_obj.name]
            g_ip = [int(wf_i) for g_nm_i, wf_i in ip_end if g_nm_i == g_obj.name]
            if not g_bad and not g_ip:
                continue
            grid_len = len(g_obj.wake_attachment_nodes)
            if grid_len < 4:
                continue
            hit_cols_t: set[int] = set()
            from .p1_filament_free_wake import structured_wake as _sw_t
            grid_t = _sw_t(g_obj)
            v2c_t = {
                int(grid_t[r_t, c_t]): c_t
                for c_t in range(grid_t.shape[1])
                for r_t in range(grid_t.shape[0])
            }
            for wf_i in [int(p.get("wake_face", -1)) for p in g_bad] + g_ip:
                if 0 <= wf_i < len(g_obj.wake_faces):
                    for nid in g_obj.wake_faces[wf_i]:
                        if int(nid) in v2c_t:
                            hit_cols_t.add(v2c_t[int(nid)])
            if ch_idx in bridges:
                ivs_c = bridges[ch_idx]
                if any(fst - 1 <= c <= fst + ln for fst, ln in ivs_c for c in hit_cols_t):
                    continue
            if not hit_cols_t:
                continue
            end_band = max(2, min(5, grid_len // 6))
            max_trim = max(3, min(5, grid_len // 5))
            tl_cur, tr_cur = new_trims.get(ch_idx, (0, 0))
            if tl_cur + tr_cur >= max_trim:
                continue
            near_lo = any(c <= end_band for c in hit_cols_t)
            near_hi = any(c >= grid_len - 1 - end_band for c in hit_cols_t)
            all_near_ends = all(c <= end_band or c >= grid_len - 1 - end_band for c in hit_cols_t)
            if all_near_ends and (near_lo or near_hi):
                dl = 1 if near_lo else 0
                dr = 1 if near_hi else 0
                if grid_len - dl - dr < 3:
                    continue
                new_trims[ch_idx] = (tl_cur + dl, tr_cur + dr)
                trimmed_any = True
                if partner_sym is not None:
                    # Mirror trim onto symmetric twin chain if present
                    ch_a = chains[ch_idx]
                    p_mir = x[ch_a] * np.array([1.0, -1.0, 1.0])
                    for j_idx, ch_b in enumerate(chains):
                        if j_idx == ch_idx or len(ch_b) != len(ch_a):
                            continue
                        if np.allclose(p_mir, x[ch_b[::-1]], atol=max(tol, 2e-3 * float(reference_chord)), rtol=0.0):
                            jt_l, jt_r = new_trims.get(j_idx, (0, 0))
                            new_trims[j_idx] = (jt_l + dr, jt_r + dl)
                            break
        if trimmed_any:
            return candidate_mesh(
                vertices, faces,
                reference_area=reference_area,
                reference_chord=reporting_chord,
                reference_point=reference_point,
                max_wedge_deg=max_wedge_deg,
                wake_chords=wake_chords,
                wake_panels=wake_panels,
                continuous_root=continuous_root,
                symmetry=symmetry,
                frozen_groups=frozen_groups,
                min_downstream=min_downstream,
                declared_te_polylines=declared_te_polylines,
                unstructured_auto_te=unstructured_auto_te,
                _excluded_bridge_ids=_excluded_bridge_ids,
                _retry_roots=_retry_roots,
                _chain_trims=new_trims,
                _check_mirror_bridges=_check_mirror_bridges,
            )
    if audit["reason"] or audit["detail"]["contacts"]["pre_existing"]:
        raise ValueError("Automatic extrusion intersects a wall or wake; provide a conforming cut")
    return mesh


def freestream_wake(mesh, alpha_deg):
    """Uniform arc stations on uncut lines, preserving length, attachment IDs, and downstream wall clearance."""
    from .p1_filament_free_wake import bridge_release, line_target, structured_wake
    from .p1_geometry_contact import GeometryGates, geometry_audit, wake_wall_attachments
    from .p1_steady_free_wake import prepare_wake_material, with_wake_xyz
    from .p1_wake_collision_w1 import restore_multirow_wake_for_free_wake
    if getattr(mesh, "w1_partition", None) is not None:
        mesh = restore_multirow_wake_for_free_wake(mesh)
    a = np.radians(alpha_deg)
    direction = np.array([np.cos(a), 0., np.sin(a)])
    cref_fw = float(mesh.numerical_chord)
    targets = {}
    for g in mesh.groups:
        grid = structured_wake(g)
        lines = g.wake_xyz[grid]
        length = np.linalg.norm(lines[-1]-lines[0], axis=1)
        seg_lengths = np.broadcast_to((length / max(len(grid) - 1, 1))[None, :], (len(grid) - 1, grid.shape[1])).copy()
        xyz = g.wake_xyz.copy()
        if g.contact_pairs is not None:
            try:
                w_br = bridge_release(g, grid, seg_lengths, 0.5 * cref_fw)[..., None]
                v_dir = w_br * direction[None, None, :] + (1.0 - w_br) * np.array([[[1.0, 0.0, 0.0]]])
                xyz[grid] = line_target(lines, v_dir, seg_lengths)
            except ValueError:
                xyz[grid] = lines[0] + np.linspace(0., 1., len(grid))[:, None, None]*length[:, None]*direction
        else:
            xyz[grid] = lines[0] + np.linspace(0., 1., len(grid))[:, None, None]*length[:, None]*direction
        targets[g.name] = xyz
    if mesh.symmetry and targets:
        from .p1_symmetry import mirror_indices as _fw_mirror
        _g_ord = [g.name for g in mesh.groups]
        _g_spl = np.cumsum([len(targets[nm]) for nm in _g_ord])[:-1]
        try:
            _fw_mir = _fw_mirror(np.vstack([targets[nm] for nm in _g_ord]), 1e-7 * cref_fw)
            _st_fw = np.vstack([targets[nm] for nm in _g_ord])
            _st_fw = 0.5 * (_st_fw + _st_fw[_fw_mir] * np.array([1.0, -1.0, 1.0]))
            _st_fw[np.abs(_st_fw[:, 1]) <= 1e-12 * cref_fw, 1] = 0.0
            for _g_o, _ch in zip(mesh.groups, np.split(_st_fw, _g_spl)):
                _ch[_g_o.wake_attachment_nodes] = _g_o.wake_xyz[_g_o.wake_attachment_nodes]
                targets[_g_o.name] = _ch
        except ValueError:
            pass
    tilted = replace(with_wake_xyz(mesh, targets), wake_collision_mode="deflect", w1_partition=None)
    if len(tilted.groups) >= 2 or any(g.contact_pairs is not None for g in tilted.groups):
        gates = GeometryGates(max_step_fraction=float("inf"), max_area_ratio=float("inf"))
        cref = float(tilted.numerical_chord)
        audit = geometry_audit(
            tilted,
            {g.name: g.wake_xyz for g in tilted.groups},
            {g.name: prepare_wake_material(g) for g in tilted.groups},
            gates,
            declared=wake_wall_attachments(tilted, gates.tolerance_fraction * cref),
            allow_inter_group_crossing=True,
        )
        if audit["reason"] or audit["detail"]["contacts"]["pre_existing"]:
            cleared, aud_c = _deflect_wake_clear_of_walls(tilted, cref, allow_inter_group_crossing=True)
            if not aud_c["reason"] and not aud_c["detail"]["contacts"]["pre_existing"]:
                return replace(cleared, wake_collision_mode="deflect", w1_partition=None)
            declared_fw = wake_wall_attachments(mesh, gates.tolerance_fraction * cref)
            mats_fw = {g.name: prepare_wake_material(g) for g in mesh.groups}
            for lam in (0.65, 0.35, 0.15, 0.0):
                blend_targets = {}
                for g in mesh.groups:
                    b_xyz = (1.0 - lam) * g.wake_xyz + lam * targets[g.name]
                    b_xyz[g.wake_attachment_nodes] = g.wake_xyz[g.wake_attachment_nodes]
                    blend_targets[g.name] = b_xyz
                cand_fw = replace(with_wake_xyz(mesh, blend_targets), wake_collision_mode="deflect", w1_partition=None)
                aud_b = geometry_audit(
                    cand_fw,
                    {g.name: g.wake_xyz for g in cand_fw.groups},
                    mats_fw,
                    gates,
                    declared=declared_fw,
                    allow_inter_group_crossing=True,
                )
                if not aud_b["reason"] and not aud_b["detail"]["contacts"]["pre_existing"]:
                    return cand_fw
            return replace(mesh, wake_collision_mode="deflect", w1_partition=None)
    return tilted


def solve_active_wakes(mesh, alpha, *, kutta=None, assembly_device="cpu", solve_device="cpu",
                       polar_cache=None, mach=0.0, disks=()):
    """Inference only. Verify loss of small sheets against the all-candidate solution."""
    from .p1_lifting_g2 import solve_multi

    def solve(model):
        if polar_cache is not None:
            from .p1_lifting_g2 import FixedWakePolarSolver
            key = (id(mesh), tuple(g.name for g in model.groups), kutta, assembly_device, solve_device, float(mach))
            if key not in polar_cache:
                polar_cache[key] = FixedWakePolarSolver(model, kutta=kutta,
                                                        assembly_device=assembly_device,
                                                        device=solve_device, mach=mach)
            return polar_cache[key].solve(alpha, disks=disks)
        return solve_multi(model, alpha, kutta=kutta, assembly_device=assembly_device,
                           device=solve_device, mach=mach, disks=disks)

    pilot = solve(mesh)
    reports = pilot["group_results"]
    dropped = {r["name"] for r in reports if r["wake_activity"] == "below_tolerance"}
    receipt = dict(candidates=len(reports), removed=[], pilot_activity=[
        {k: r[k] for k in ("name", "wake_activity", "peak_gamma_over_Uc", "wake_activity_tolerance")}
        for r in reports])
    if not dropped or any(r["wake_activity"] == "unresolved" for r in reports):
        return mesh, pilot, receipt
    dofs = np.arange(mesh.ndof_mu)
    for g in mesh.groups:
        if g.name in dropped:
            dofs[g.te_pairs[:, 1]] = g.te_pairs[:, 0]
            if g.contact_pairs is not None:
                dofs[g.contact_pairs[:, 1]] = g.contact_pairs[:, 0]
    _, renumber = np.unique(dofs, return_inverse=True)
    kept = []
    kept_indices = []
    owner = np.full(len(mesh.faces), -1)
    for gi, g in enumerate(mesh.groups):
        if g.name not in dropped:
            if not g.shared_wall:
                owner[g.face_ids] = len(kept)
            kept.append(replace(g, te_pairs=renumber[g.te_pairs],
                                contact_pairs=None if g.contact_pairs is None else renumber[g.contact_pairs]))
            kept_indices.append(gi)
    from .p1_wake_collision_w1 import subset_w1_partition
    new_w1 = subset_w1_partition(mesh, kept_indices)
    trial = replace(mesh, dof_face=renumber[mesh.dof_face], ndof_mu=int(renumber.max()+1),
                    groups=tuple(kept), face_group=owner, w1_partition=new_w1)
    corrected = solve(trial)
    delta_cp = float(np.max(abs(corrected["cp"] - pilot["cp"])))
    delta_cl = abs(corrected["CL"] - pilot["CL"])
    receipt.update(max_cp_change=delta_cp, abs_cl_change=delta_cl)
    if (delta_cl <= 1e-3 and delta_cp <= 1e-2 and
            all(r["wake_activity"] == "resolved" for r in corrected["group_results"])):
        receipt["removed"] = sorted(dropped)
        return trial, corrected, receipt
    return mesh, pilot, receipt


def fixed_candidate_loads(mesh, wall_xyz, alpha_deg, *, reference_area=None,
                          kutta="pressure", assembly_device=None, solve_device=None,
                          disks=(), disk_params=None, disk_inflows=None):
    """Differentiable pressure CL/CD on the unpruned automatic candidate mesh.

    Derivatives hold edge selection, incidence and extrusion length fixed.
    The material wake translates with its wall anchors. The area may be a
    differentiable scalar. Use the original candidate mesh even at zero lift.
    """
    import torch
    from .p1_cst_gradient import fixed_wake_geometry

    if mesh.symmetry:
        from .p1_symmetry import mirror_indices
        partner = mirror_indices(mesh.xyz, 1e-9*mesh.reference_chord)
        wall_xyz = .5*(wall_xyz + wall_xyz[partner]*wall_xyz.new_tensor([1., -1., 1.]))

    if not mesh.groups:
        from .actuator_disk import coerce_disks, disk_wall_field, weak_source_rhs
        from .p1_assembly_torch import cuda_assembly_chunks, mesh_kernel, weak_doublet_matrix
        from .p1_galerkin_wall import _duffy_rule

        work_dev = wall_xyz.device if solve_device is None else torch.device(solve_device)
        asm_dev = work_dev if assembly_device is None else torch.device(assembly_device)
        wx = wall_xyz.to(device=work_dev)
        faces = torch.as_tensor(mesh.faces, dtype=torch.long, device=work_dev)
        geometry = mesh_kernel(wx, faces)
        bary, weights = (wx.new_tensor(a) for a in _duffy_rule(3))
        points = torch.einsum("qi,fij->fqj", bary, geometry["triangles"])
        tests = 2*geometry["areas"][:, None, None]*weights[None, :, None]*bary
        disk_tuple = coerce_disks(disks)
        overrides_arg = None
        if disk_params is not None:
            param_list = [disk_params] if isinstance(disk_params, dict) else list(disk_params)
            if len(param_list) != len(disk_tuple):
                raise ValueError("disk_params length must match disks length")
            overrides_arg = [
                ({k: (v.to(device=work_dev) if torch.is_tensor(v)
                      else torch.as_tensor(v, dtype=wx.dtype, device=work_dev))
                  for k, v in mapping.items()} if mapping else None)
                for mapping in param_list
            ]
        need_grad = wx.requires_grad or any(
            torch.is_tensor(v) and v.requires_grad
            for ov in (overrides_arg or ()) if ov for v in ov.values()
        )
        face_chunk, target_chunk = cuda_assembly_chunks(asm_dev, for_grad=need_grad)
        operator = weak_doublet_matrix(geometry["triangles"].to(device=asm_dev),
                                       points.to(device=asm_dev), tests.to(device=asm_dev),
                                       faces.to(device=asm_dev), faces.to(device=asm_dev),
                                       len(wx), len(wx), self_faces=True,
                                       face_chunk=face_chunk, target_chunk=target_chunk,
                                       device=asm_dev).to(device=work_dev)
        angle = np.deg2rad(alpha_deg)
        flow = wx.new_tensor([np.cos(angle), 0., np.sin(angle)])
        lift = wx.new_tensor([-np.sin(angle), 0., np.cos(angle)])
        rhs = wx.new_zeros(len(wx)).index_add(
            0, faces.flatten(), -torch.einsum("fqk,fq->fk", tests, points @ flow).flatten())
        v_disk_tan = None
        dcp0_face = None
        if disk_tuple:
            inflows_t = (
                None if disk_inflows is None else [
                    None if v is None else torch.as_tensor(v, dtype=wx.dtype, device=work_dev)
                    for v in disk_inflows
                ]
            )
            v_disk_face, dcp0_face = disk_wall_field(
                disk_tuple, geometry["triangles"], flow,
                symmetry=False, inflows=inflows_t, param_overrides=overrides_arg,
            )
            sigma_disk = (v_disk_face * geometry["normals"]).sum(dim=1)
            v_disk_tan = v_disk_face - sigma_disk[:, None] * geometry["normals"]
            rhs_disk = weak_source_rhs(
                geometry["triangles"].to(device=asm_dev), sigma_disk.to(device=asm_dev),
                points.to(device=asm_dev), tests.to(device=asm_dev),
                faces.to(device=asm_dev), len(wx),
                self_faces=True, target_face_offset=0,
                face_chunk=face_chunk, target_chunk=target_chunk,
                device=asm_dev, checkpoint_blocks=False,
            ).to(device=work_dev)
            rhs = rhs - rhs_disk
        mu = torch.linalg.solve(operator, rhs)
        velocity = torch.einsum("fi,fij->fj", mu[faces], geometry["basis_gradients"])
        if disk_tuple:
            velocity = velocity + v_disk_tan
            pressure = 1. - velocity.square().sum(dim=1) + dcp0_face
        else:
            pressure = 1. - velocity.square().sum(dim=1)
        force = -((pressure*geometry["areas"])[:, None]*geometry["normals"]).sum(dim=0)
        area = mesh.reference_area if reference_area is None else reference_area.to(device=work_dev) if torch.is_tensor(reference_area) else reference_area
        return (torch.stack((force @ lift, force @ flow))/area).to(device=wall_xyz.device), dict(kutta="none")
    # For symmetric motion the two endpoint jumps coincide: derivatives
    # of the interpolation weights cancel exactly on the contact strip.
    if not mesh.symmetry and any(g.contact_pairs is not None for g in mesh.groups):
        raise ValueError("Continuous root derivatives require mirror symmetry")
    coords = np.asarray(mesh.xyz)
    parts = []
    for g in mesh.groups:
        ids = g.wake_wall_indices
        if ids is None:
            raise ValueError("Expected unpruned automatic wake anchors")
        parts.append(wall_xyz[ids] + wall_xyz.new_tensor(g.wake_xyz - coords[ids]))
    area = mesh.reference_area if reference_area is None else reference_area
    return fixed_wake_geometry(mesh, wall_xyz, torch.cat(parts), area, alpha_deg, 100,
                               kutta=kutta, assembly_device=assembly_device,
                               solve_device=solve_device, disks=disks,
                               disk_params=disk_params, disk_inflows=disk_inflows)


def exterior_load_vjp(mesh, alpha_deg, *, mode="fixed", seed=(1., 0.),
                      assembly_device=None, solve_device=None):
    """Pressure [CL, CD], seeded wall coordinate gradient, diagnostics.

    Pass an unpruned candidate mesh at the nominal design point. Reference
    area, extrusion length and active topology are held fixed in both modes.
    """
    import torch

    seed = np.asarray(seed, float)
    if seed.shape != (2,) or not np.isfinite(seed).all():
        raise ValueError("Expected finite [CL, CD_pressure] weights")
    if mode not in ("fixed", "free"):
        raise ValueError("Expected mode fixed or free")
    if mode == "free" and mesh.groups:
        if any(g.contact_pairs is not None for g in mesh.groups):
            raise ValueError("Continuous root contact interpolation is forward-only")
        from .material_adjoint import material_load_vjp
        return material_load_vjp(mesh, alpha_deg, seed)
    xyz = torch.tensor(mesh.xyz, dtype=torch.float64, requires_grad=True)
    loads, info = fixed_candidate_loads(
        mesh, xyz, alpha_deg,
        assembly_device=assembly_device, solve_device=solve_device,
    )
    grad, = torch.autograd.grad(loads, xyz, xyz.new_tensor(seed))
    return loads.detach(), grad, info
