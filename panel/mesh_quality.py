"""Pure-NumPy surface mesh quality and leading-edge Cp continuity diagnostics for DPanel."""
from __future__ import annotations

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
