"""Shared extractor for Web UI trailing-edge polylines and truthful 3D wake overlays."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def _clip_polyline_pos_y(pts: np.ndarray, *, tol: float = 1e-6) -> list[np.ndarray]:
    """Split a 3D polyline into contiguous segments strictly in ``y >= -tol``."""
    if len(pts) < 2:
        return []
    out: list[np.ndarray] = []
    cur: list[np.ndarray] = []
    for i in range(len(pts) - 1):
        a = pts[i]
        b = pts[i + 1]
        a_in = float(a[1]) >= -tol
        b_in = float(b[1]) >= -tol
        if a_in and b_in:
            if not cur:
                cur.append(a)
            cur.append(b)
        elif a_in and not b_in:
            t = float(a[1]) / max(float(a[1] - b[1]), 1e-30)
            mid = a + t * (b - a)
            mid[1] = 0.0
            if not cur:
                cur.append(a)
            cur.append(mid)
            if len(cur) >= 2:
                out.append(np.asarray(cur, dtype=np.float64))
            cur = []
        elif not a_in and b_in:
            t = -float(a[1]) / max(float(b[1] - a[1]), 1e-30)
            mid = a + t * (b - a)
            mid[1] = 0.0
            cur = [mid, b]
        else:
            if len(cur) >= 2:
                out.append(np.asarray(cur, dtype=np.float64))
            cur = []
    if len(cur) >= 2:
        out.append(np.asarray(cur, dtype=np.float64))
    return out


def _clip_structured_lines_along_material(
    wxyz_raw: np.ndarray,
    grid: np.ndarray,
    max_len: float,
    *,
    preserve_prefix_rows: int = 0,
) -> np.ndarray:
    """Clip structured wake nodes strictly along each station's own material polyline without collapsing triangles."""
    wxyz = wxyz_raw.copy()
    n_rows, n_sta = grid.shape
    r0 = min(max(int(preserve_prefix_rows), 0), n_rows - 1)
    for j in range(n_sta):
        col = grid[:, j]
        pts = wxyz_raw[col]
        x_lim = max(float(pts[0, 0]) + max_len, float(pts[r0, 0]) + 1e-6)
        if n_rows - 1 <= r0 or float(pts[-1, 0]) <= x_lim:
            continue
        tail = pts[r0:]
        if float(tail[:, 0].max()) <= x_lim:
            continue
        # Truncate tail at the first crossing of x_lim.
        poly_list = [tail[0]]
        for k in range(1, len(tail)):
            p_prev, p_cur = tail[k - 1], tail[k]
            if float(p_cur[0]) > x_lim:
                t = np.clip((x_lim - float(p_prev[0])) / max(float(p_cur[0] - p_prev[0]), 1e-12), 0.0, 1.0)
                poly_list.append(p_prev + t * (p_cur - p_prev))
                break
            poly_list.append(p_cur)
        poly = np.asarray(poly_list, dtype=np.float64)
        seg_len = np.linalg.norm(np.diff(poly, axis=0), axis=1)
        s_cum = np.r_[0.0, np.cumsum(seg_len)]
        if s_cum[-1] <= 1e-12:
            continue
        orig_seg = np.linalg.norm(np.diff(tail, axis=0), axis=1)
        s_orig = np.r_[0.0, np.cumsum(orig_seg)]
        n_tail = len(tail) - 1
        if s_orig[-1] > 1e-12:
            fracs = s_orig[1:] / s_orig[-1]
        else:
            fracs = np.arange(1, n_tail + 1, dtype=np.float64) / n_tail
        s_targets = fracs * s_cum[-1]
        for k_dim in range(3):
            wxyz[col[r0 + 1 :], k_dim] = np.interp(s_targets, s_cum, poly[:, k_dim])
    return wxyz


def extract_wake_display_overlay(
    model,
    *,
    is_fixed: bool = True,
    max_fixed_chords: float = 2.2,
    max_free_chords: float = 3.5,
    preserve_topology: bool = False,
) -> dict:
    """Truthfully project the solver's physical vortex-shedding trailing edges and wake sheets.

    - Physical vortex-shedding trailing edges (``sharp_te``) and their resolved wake sheets
      (on Track 1 ``soft_core_w1``, the short ``~0.18 c`` near-TE resolved wake collar) are
      projected 1:1 from ``model.groups``.
    - Zero-shed-vorticity smooth-wall carryover branch cuts (``wall_contact_intervals`` /
      ``root_bridge`` across fuselages or pylons, where ``dGamma/dy == 0``) are recorded in
      ``bridge_cuts`` for diagnostics and omitted from displayed ``trailing_edges`` and
      ``wake_faces`` (unless ``preserve_topology=True`` is requested for AMR index alignment),
      so smooth fuselages never display spurious trailing edges or protruding wake sheets.
    """
    from panel.p1_filament_free_wake import structured_wake
    from panel.p1_wake_collision_w1 import active_wake_strand_mask, get_w1_partition

    c_ref = max(float(getattr(model, "reference_chord", 1.0)), 1e-6)
    only_pos_y = bool(getattr(model, "half_model", False))
    max_len = float(max_fixed_chords if is_fixed else max_free_chords) * c_ref

    w1_part = get_w1_partition(model)
    soft_all = np.asarray(w1_part.soft_wake_mask, dtype=bool) if w1_part is not None else None
    wf_offset = 0

    trailing_edges: list[dict] = []
    bridge_cuts: list[dict] = []
    wake_strands: list[dict] = []
    wake_vertices: list[list[float]] = []
    wake_faces: list[list[int]] = []
    soft_wake: list[bool] = []
    total_wake_panels = 0
    active_display_groups = 0
    groups = tuple(getattr(model, "groups", ()) or ())
    nw_split = getattr(model, "near_wake_split", None) or {}

    for g in groups:
        g_name = str(getattr(g, "name", "group"))
        wxyz_raw = np.asarray(getattr(g, "wake_xyz", np.empty((0, 3))), dtype=np.float64)
        wf_raw = np.asarray(getattr(g, "wake_faces", np.empty((0, 3))), dtype=np.int64)
        n_wf = int(len(wf_raw))
        g_soft = (
            soft_all[wf_offset : wf_offset + n_wf]
            if (soft_all is not None and wf_offset + n_wf <= len(soft_all))
            else np.zeros(n_wf, dtype=bool)
        )
        wf_offset += n_wf

        att_nodes = getattr(g, "wake_attachment_nodes", None)
        if att_nodes is not None and len(att_nodes) >= 2 and len(wxyz_raw) > 0:
            att_idx = np.asarray(att_nodes, dtype=np.int64)
            te_pts = wxyz_raw[att_idx]
            contact_edges = {
                int(i)
                for first, length in (getattr(g, "wall_contact_intervals", None) or ())
                for i in range(int(first), int(first) + int(length))
            }
        else:
            te_pts = np.asarray(getattr(g, "te_xyz", np.empty((0, 3))), dtype=np.float64)
            contact_edges = set()

        group_has_pos = False
        if len(te_pts) >= 2:
            runs: list[tuple[str, list[np.ndarray]]] = []
            for i in range(len(te_pts) - 1):
                kind = "root_bridge" if i in contact_edges else "sharp_te"
                if runs and runs[-1][0] == kind:
                    runs[-1][1].append(te_pts[i + 1])
                else:
                    runs.append((kind, [te_pts[i], te_pts[i + 1]]))
            for kind, raw_list in runs:
                arr = np.asarray(raw_list, dtype=np.float64)
                segs = _clip_polyline_pos_y(arr) if only_pos_y else [arr]
                for seg in segs:
                    if len(seg) >= 2:
                        if only_pos_y:
                            seg = seg.copy()
                            seg[(seg[:, 1] >= -1e-5 * c_ref) & (seg[:, 1] < 0.0), 1] = 0.0
                        entry = {
                            "group": g_name,
                            "kind": kind,
                            "points": np.round(seg, 5).tolist(),
                        }
                        if kind == "root_bridge":
                            bridge_cuts.append(entry)
                        else:
                            trailing_edges.append(entry)
                            group_has_pos = True

        if n_wf == 0 or len(wxyz_raw) == 0:
            if group_has_pos:
                active_display_groups += 1
            continue

        grid = None
        if att_nodes is not None and len(att_nodes) >= 2:
            try:
                grid = structured_wake(g)
            except ValueError:
                grid = None

        if grid is not None:
            wxyz = _clip_structured_lines_along_material(
                wxyz_raw, grid, max_len, preserve_prefix_rows=int(nw_split.get(g_name) or 0)
            )
        elif len(te_pts) >= 1:
            tree_yz = cKDTree(te_pts[:, 1:3])
            _, nn_att = tree_yz.query(wxyz_raw[:, 1:3], k=1)
            p_att = te_pts[nn_att]
            wxyz = wxyz_raw.copy()
            dx = wxyz[:, 0] - p_att[:, 0]
            over = dx > max_len
            if np.any(over):
                wxyz[over, 0] = p_att[over, 0] + max_len
        else:
            wxyz = wxyz_raw.copy()

        keep = np.ones(n_wf, dtype=bool)
        if not preserve_topology and grid is not None:
            n_rows, n_cols = grid.shape
            k_nw = nw_split.get(g_name)
            if k_nw is not None and int(k_nw) < n_rows - 1 and n_wf == 2 * (n_rows - 1) * (n_cols - 1):
                row_mask = np.arange(n_rows - 1) < int(k_nw)
                keep &= np.repeat(row_mask, 2 * (n_cols - 1))
                act_s = active_wake_strand_mask(g, n_cols)
                for j_s in range(n_cols):
                    if not act_s[j_s]:
                        continue
                    pts_s = wxyz[grid[int(k_nw) :, j_s]]
                    segs_s = _clip_polyline_pos_y(pts_s) if only_pos_y else [pts_s]
                    for sg_s in segs_s:
                        if len(sg_s) >= 2:
                            wake_strands.append({"group": g_name, "points": np.round(sg_s, 5).tolist()})
            if contact_edges and n_wf == 2 * (n_rows - 1) * (n_cols - 1):
                col_phys = np.ones(n_cols - 1, dtype=bool)
                for ce in contact_edges:
                    if 0 <= ce < n_cols - 1:
                        col_phys[ce] = False
                keep &= np.tile(np.repeat(col_phys, 2), n_rows - 1)
        if only_pos_y:
            wxyz[(wxyz[:, 1] >= -1e-5 * c_ref) & (wxyz[:, 1] < 0.0), 1] = 0.0
            keep &= wxyz[wf_raw, 1].min(axis=1) >= -1e-5 * c_ref
        if not preserve_topology:
            tri_w = wxyz[wf_raw]
            area2_w = np.linalg.norm(np.cross(tri_w[:, 1] - tri_w[:, 0], tri_w[:, 2] - tri_w[:, 0]), axis=1)
            keep &= area2_w > (1e-10 * c_ref * c_ref)
        if not np.any(keep):
            if group_has_pos:
                active_display_groups += 1
            continue

        wf_k = wf_raw[keep]
        soft_k = g_soft[keep]
        total_wake_panels += int(len(wf_k))
        active_display_groups += 1
        u_v, inv_v = np.unique(wf_k, return_inverse=True)
        v_base = len(wake_vertices)
        wake_vertices.extend(np.round(wxyz[u_v], 5).tolist())
        wake_faces.extend((inv_v.reshape(wf_k.shape) + v_base).tolist())
        soft_wake.extend(bool(v) for v in soft_k.tolist())

    return {
        "wake_vertices": wake_vertices,
        "wake_faces": wake_faces,
        "wake_strands": wake_strands,
        "soft_wake": soft_wake,
        "trailing_edges": trailing_edges,
        "bridge_cuts": bridge_cuts,
        "wake_groups": int(active_display_groups if only_pos_y else len(groups)),
        "wake_panels": int(total_wake_panels),
    }
