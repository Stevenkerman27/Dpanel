"""Shared extractor for Web UI trailing-edge polylines and clipped 3D wake overlays."""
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


def _raycast_plus_x_clearance(
    origins: np.ndarray,
    wall_tris: np.ndarray,
    *,
    max_len: float,
    min_self_clear: float,
) -> np.ndarray:
    """Vectorized +x ray distance from ``origins [M, 3]`` to downstream ``wall_tris [F, 3, 3]``."""
    m = len(origins)
    best = np.full(m, float(max_len), dtype=np.float64)
    if m == 0 or len(wall_tris) == 0:
        return best

    tri_yz_min = wall_tris[:, :, 1:3].min(axis=1)
    tri_yz_max = wall_tris[:, :, 1:3].max(axis=1)
    tri_x_max = wall_tris[:, :, 0].max(axis=1)

    v0 = wall_tris[:, 0]
    e1 = wall_tris[:, 1] - v0
    e2 = wall_tris[:, 2] - v0
    # For ray dir = (1, 0, 0), h = dir x e2 = (0, -e2_z, e2_y) and det = e1 · h = -e1_y*e2_z + e1_z*e2_y.
    det = e1[:, 2] * e2[:, 1] - e1[:, 1] * e2[:, 2]
    valid_tri = np.abs(det) > 1e-14

    for idx in range(m):
        ox, oy, oz = float(origins[idx, 0]), float(origins[idx, 1]), float(origins[idx, 2])
        cand = (
            valid_tri
            & (tri_x_max > ox + min_self_clear)
            & (oy >= tri_yz_min[:, 0] - 1e-9)
            & (oy <= tri_yz_max[:, 0] + 1e-9)
            & (oz >= tri_yz_min[:, 1] - 1e-9)
            & (oz <= tri_yz_max[:, 1] + 1e-9)
        )
        if not np.any(cand):
            continue
        c_ids = np.flatnonzero(cand)
        v0_c = v0[c_ids]
        e1_c = e1[c_ids]
        e2_c = e2[c_ids]
        inv_det = 1.0 / det[c_ids]
        sx = ox - v0_c[:, 0]
        sy = oy - v0_c[:, 1]
        sz = oz - v0_c[:, 2]
        # u = inv_det * (s · h) where h = (0, -e2_z, e2_y)
        u = inv_det * (-sy * e2_c[:, 2] + sz * e2_c[:, 1])
        ok_u = (u >= -1e-7) & (u <= 1.0 + 1e-7)
        if not np.any(ok_u):
            continue
        sub = np.flatnonzero(ok_u)
        sx, sy, sz = sx[sub], sy[sub], sz[sub]
        e1_s, e2_s, inv_s = e1_c[sub], e2_c[sub], inv_det[sub]
        u_s = u[sub]
        # q = s x e1; dir · q = q_x = sy*e1_z - sz*e1_y
        qx = sy * e1_s[:, 2] - sz * e1_s[:, 1]
        v = inv_s * qx
        ok_v = (v >= -1e-7) & (u_s + v <= 1.0 + 1e-7)
        if not np.any(ok_v):
            continue
        sub2 = np.flatnonzero(ok_v)
        sx2, sy2, sz2 = sx[sub2], sy[sub2], sz[sub2]
        e1_2, e2_2, inv_2 = e1_s[sub2], e2_s[sub2], inv_s[sub2]
        qx2 = qx[sub2]
        qy2 = sz2 * e1_2[:, 0] - sx2 * e1_2[:, 2]
        qz2 = sx2 * e1_2[:, 1] - sy2 * e1_2[:, 0]
        t = inv_2 * (e2_2[:, 0] * qx2 + e2_2[:, 1] * qy2 + e2_2[:, 2] * qz2)
        t_pos = t[t > min_self_clear]
        if len(t_pos):
            t_hit = float(np.min(t_pos))
            if t_hit < best[idx]:
                best[idx] = t_hit
    return best


def _clip_structured_lines_along_material(wxyz_raw: np.ndarray, grid: np.ndarray, max_len: float) -> np.ndarray:
    """Clip structured wake nodes strictly along each station's own material polyline."""
    wxyz = wxyz_raw.copy()
    n_rows, n_sta = grid.shape
    for j in range(n_sta):
        col = grid[:, j]
        pts = wxyz_raw[col]
        x0 = float(pts[0, 0])
        x_lim = x0 + max_len
        clipped_pt = None
        for r in range(1, n_rows):
            if clipped_pt is not None:
                wxyz[col[r]] = clipped_pt
                continue
            xr = float(pts[r, 0])
            if xr > x_lim:
                x_prev = float(pts[r - 1, 0])
                t = np.clip((x_lim - x_prev) / max(xr - x_prev, 1e-12), 0.0, 1.0)
                clipped_pt = pts[r - 1] + t * (pts[r] - pts[r - 1])
                wxyz[col[r]] = clipped_pt
    return wxyz


def extract_wake_display_overlay(
    model,
    *,
    is_fixed: bool = True,
    max_fixed_chords: float = 2.2,
    max_free_chords: float = 3.5,
    preserve_topology: bool = False,
) -> dict:
    """Extract detected trailing-edge polylines and clean 3D wake sheet for Web UI display.

    - Track 1 fixed wake (``is_fixed=True, preserve_topology=False``):
      Draws sharp trailing edges (orange) and fuselage root-closure bridges (sky-blue),
      and emits straight ``+x`` clean P1 vortex ribbons strictly from physical sharp-TE
      spans (omitting internal constant-circulation fuselage root bridges and symmetry-plane
      unloaded vertical fins, and smoothly truncating strips right before any downstream body
      where Option W1 transitions from clean P1 doublet ``W_clean`` to diffused soft-core
      weak-source coupling).
    - Track 2 free wake or AMR topology replay (``is_fixed=False`` or ``preserve_topology=True``):
      Preserves original wake triangle topology while clipping far-field length strictly
      along each station's own material line (zero lateral KDTree distortion).
    """
    from panel.p1_filament_free_wake import structured_wake

    c_ref = max(float(getattr(model, "reference_chord", 1.0)), 1e-6)
    only_pos_y = bool(getattr(model, "half_model", False))
    max_len = float(max_fixed_chords if is_fixed else max_free_chords) * c_ref

    wall_tris = np.empty((0, 3, 3), dtype=np.float64)
    if is_fixed and not preserve_topology:
        m_xyz = np.asarray(getattr(model, "xyz", np.empty((0, 3))), dtype=np.float64)
        m_faces = np.asarray(getattr(model, "faces", np.empty((0, 3))), dtype=np.int64)
        if len(m_xyz) and len(m_faces):
            if only_pos_y and getattr(model, "n_half_faces", None):
                m_faces = m_faces[: int(model.n_half_faces)]
            wall_tris = m_xyz[m_faces]

    trailing_edges: list[dict] = []
    wake_vertices: list[list[float]] = []
    wake_faces: list[list[int]] = []
    total_wake_panels = 0
    active_display_groups = 0
    groups = tuple(getattr(model, "groups", ()) or ())

    for g in groups:
        g_name = str(getattr(g, "name", "group"))
        wxyz_raw = np.asarray(getattr(g, "wake_xyz", np.empty((0, 3))), dtype=np.float64)
        wf_raw = np.asarray(getattr(g, "wake_faces", np.empty((0, 3))), dtype=np.int64)
        total_wake_panels += int(len(wf_raw))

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

        # Skip pure y=0 centerline vertical-fin wakes on zero-sideslip symmetric models (Gamma === 0).
        if (
            is_fixed
            and not preserve_topology
            and len(te_pts) >= 2
            and float(np.max(np.abs(te_pts[:, 1]))) <= 1e-4 * c_ref
        ):
            continue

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
                        trailing_edges.append(
                            {
                                "group": g_name,
                                "kind": kind,
                                "points": np.round(seg, 5).tolist(),
                            }
                        )
                        if kind == "sharp_te":
                            group_has_pos = True

        if len(wf_raw) == 0 or len(wxyz_raw) == 0:
            if group_has_pos:
                active_display_groups += 1
            continue

        grid = None
        if att_nodes is not None and len(att_nodes) >= 2:
            try:
                grid = structured_wake(g)
            except ValueError:
                grid = None

        # Clean Track 1 fixed-wake ribbon mode: straight +x sharp-TE ribbons truncated at downstream walls.
        if is_fixed and not preserve_topology and grid is not None and len(te_pts) == grid.shape[1]:
            n_sta = grid.shape[1]
            # Identify valid sharp-TE intervals (excluding internal fuselage root bridges and y < 0 half).
            sharp_js: list[int] = []
            for j in range(n_sta - 1):
                if j in contact_edges:
                    continue
                a0, b0 = te_pts[j], te_pts[j + 1]
                if only_pos_y and (0.5 * (float(a0[1]) + float(b0[1])) < -1e-5 * c_ref):
                    continue
                if float(np.linalg.norm(b0 - a0)) <= 1e-9 * c_ref:
                    continue
                sharp_js.append(j)

            if sharp_js:
                group_has_pos = True
                # Compute per-station downstream +x clearance to any downstream body wall.
                used_sta = sorted({j for j in sharp_js} | {j + 1 for j in sharp_js})
                sta_map = {s: k for k, s in enumerate(used_sta)}
                sta_pts = te_pts[used_sta].copy()
                if only_pos_y:
                    sta_pts[(sta_pts[:, 1] >= -1e-5 * c_ref) & (sta_pts[:, 1] < 0.0), 1] = 0.0
                min_clear = 0.035 * c_ref
                clear_raw = _raycast_plus_x_clearance(
                    sta_pts, wall_tris, max_len=max_len, min_self_clear=min_clear
                )
                # Leave a clean 0.02*c_ref visual gap in front of obstructed downstream bodies.
                sta_len = np.where(
                    clear_raw < max_len - 1e-6 * c_ref,
                    np.maximum(0.06 * c_ref, clear_raw - 0.02 * c_ref),
                    max_len,
                )

                n_sub = 4
                s_fracs = np.linspace(0.0, 1.0, n_sub + 1)
                v_base = len(wake_vertices)
                # Allocate (n_sub + 1) vertices per used station.
                for k_s, pt0 in enumerate(sta_pts):
                    Lk = float(sta_len[k_s])
                    for sf in s_fracs:
                        p_row = [float(pt0[0]) + float(sf) * Lk, float(pt0[1]), float(pt0[2])]
                        wake_vertices.append([round(v, 5) for v in p_row])

                stride = n_sub + 1
                for j in sharp_js:
                    c0 = v_base + sta_map[j] * stride
                    c1 = v_base + sta_map[j + 1] * stride
                    for r in range(n_sub):
                        v00 = c0 + r
                        v10 = c0 + r + 1
                        v01 = c1 + r
                        v11 = c1 + r + 1
                        # Consecutive coplanar pair sharing diagonal (v00, v11) for exact quad rendering.
                        wake_faces.append([v00, v10, v11])
                        wake_faces.append([v00, v11, v01])

            if group_has_pos:
                active_display_groups += 1
            continue

        # Topology-preserving path (Track 2 free wake, AMR refined wake, or unstructured wake).
        if grid is not None:
            wxyz = _clip_structured_lines_along_material(wxyz_raw, grid, max_len)
        elif len(te_pts) >= 1:
            # Match in cross-flow (y, z) plane so streamwise distance never pulls vertices laterally.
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

        if only_pos_y:
            wxyz[(wxyz[:, 1] >= -1e-5 * c_ref) & (wxyz[:, 1] < 0.0), 1] = 0.0
            y_min = wxyz[wf_raw, 1].min(axis=1)
            keep = y_min >= -1e-5 * c_ref
            if not np.any(keep):
                continue
            wf_k = wf_raw[keep]
        else:
            wf_k = wf_raw

        group_has_pos = True
        active_display_groups += 1
        u_v, inv_v = np.unique(wf_k, return_inverse=True)
        v_base = len(wake_vertices)
        wake_vertices.extend(np.round(wxyz[u_v], 5).tolist())
        wake_faces.extend((inv_v.reshape(wf_k.shape) + v_base).tolist())

    return {
        "wake_vertices": wake_vertices,
        "wake_faces": wake_faces,
        "trailing_edges": trailing_edges,
        "wake_groups": int(active_display_groups if only_pos_y else len(groups)),
        "wake_panels": int(total_wake_panels),
    }
