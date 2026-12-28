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


def extract_wake_display_overlay(
    model,
    *,
    is_fixed: bool = True,
    max_fixed_chords: float = 2.2,
    max_free_chords: float = 3.5,
) -> dict:
    """Extract detected trailing-edge polylines and clipped 3D wake sheet for Web UI display.

    Returned ``wake_faces`` are **0-based** into ``wake_vertices``; callers concatenate
    ``wall_vertices + wake_vertices`` and add ``len(wall_vertices)`` to each wake face index.
    """
    c_ref = max(float(getattr(model, "reference_chord", 1.0)), 1e-6)
    only_pos_y = bool(getattr(model, "half_model", False))
    max_len = float(max_fixed_chords if is_fixed else max_free_chords) * c_ref

    trailing_edges: list[dict] = []
    wake_vertices: list[list[float]] = []
    wake_faces: list[list[int]] = []
    total_wake_panels = 0
    groups = tuple(getattr(model, "groups", ()) or ())

    for g in groups:
        g_name = str(getattr(g, "name", "group"))
        wxyz_raw = np.asarray(getattr(g, "wake_xyz", np.empty((0, 3))), dtype=np.float64)
        wf_raw = np.asarray(getattr(g, "wake_faces", np.empty((0, 3))), dtype=np.int64)
        total_wake_panels += int(len(wf_raw))

        # 1. Trailing-edge polylines split into sharp_te vs root_bridge (wall_contact_intervals).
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
            te_xyz_raw = np.asarray(getattr(g, "te_xyz", np.empty((0, 3))), dtype=np.float64)
            te_pts = te_xyz_raw
            contact_edges = set()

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

        # 2. Clipped 3D wake sheet so far-field 12c/24c ribbons never dominate the viewport.
        if len(wf_raw) == 0 or len(wxyz_raw) == 0:
            continue
        wxyz = wxyz_raw.copy()
        if len(te_pts) >= 1:
            tree = cKDTree(te_pts)
            _, nn_att = tree.query(wxyz, k=1)
            p_att = te_pts[nn_att]
            dx = wxyz[:, 0] - p_att[:, 0]
            over = dx > max_len
            if np.any(over):
                frac = max_len / np.maximum(dx[over], 1e-12)
                wxyz[over] = p_att[over] + frac[:, None] * (wxyz[over] - p_att[over])
        if only_pos_y:
            wxyz[(wxyz[:, 1] >= -1e-5 * c_ref) & (wxyz[:, 1] < 0.0), 1] = 0.0
            y_min = wxyz[wf_raw, 1].min(axis=1)
            keep = y_min >= -1e-5 * c_ref
            if not np.any(keep):
                continue
            wf_k = wf_raw[keep]
        else:
            wf_k = wf_raw

        u_v, inv_v = np.unique(wf_k, return_inverse=True)
        v_base = len(wake_vertices)
        wake_vertices.extend(np.round(wxyz[u_v], 5).tolist())
        wake_faces.extend((inv_v.reshape(wf_k.shape) + v_base).tolist())

    return {
        "wake_vertices": wake_vertices,
        "wake_faces": wake_faces,
        "trailing_edges": trailing_edges,
        "wake_groups": int(len(groups)),
        "wake_panels": int(total_wake_panels),
    }
