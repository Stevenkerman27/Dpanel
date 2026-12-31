"""Unit tests for the 5-tier pure-geometry surface mesh quality audit (G1..G5)."""
from __future__ import annotations

import numpy as np

from panel.mesh_quality import detect_self_intersecting_faces, evaluate_surface_mesh_quality
from panel.p1_lifting_g1 import make_wing
from panel.run_p1_closed import icosphere
from panel.skin_mesh import positive_skin


def _clean_half_ellipsoid(level: int = 3):
    x, f = icosphere(level=level, radius=1.0)
    x = x * np.array([1.2, 1.0, 0.45])
    return positive_skin(x, f)


def test_five_tier_quality_audit_passes_clean_half_body_and_is_scale_invariant():
    src_x, src_f = _clean_half_ellipsoid(level=4)
    out_x, out_f = _clean_half_ellipsoid(level=3)

    rep_1 = evaluate_surface_mesh_quality(src_x, src_f, out_x, out_f, target_faces=len(out_f))
    rep_1000 = evaluate_surface_mesh_quality(
        1000.0 * src_x, src_f, 1000.0 * out_x, out_f, target_faces=len(out_f)
    )

    assert rep_1["passed"], f"Expected clean half-body to pass G1..G5, failed: {rep_1['failed_gates']}"
    assert rep_1000["passed"]
    assert rep_1["g1_manifold"]["self_intersecting_faces"] == 0
    assert rep_1["g4_elements"]["p95_ar"] < 3.5
    np.testing.assert_allclose(
        rep_1["g2_fidelity"]["volume_drift_pct"],
        rep_1000["g2_fidelity"]["volume_drift_pct"],
        atol=1e-9,
    )
    np.testing.assert_allclose(
        rep_1["g2_fidelity"]["surface_dist_p95_pct"],
        rep_1000["g2_fidelity"]["surface_dist_p95_pct"],
        atol=1e-9,
    )


def test_quality_audit_catches_flat_tip_cap_needle_slivers():
    w = make_wing(chord_panels=10, span_panels=14, span=4.0, chord=1.0, thickness=0.12)
    hx, hf = positive_skin(w.xyz, w.faces)
    rep = evaluate_surface_mesh_quality(hx, hf, hx, hf)
    assert not rep["passed"]
    assert any(g.startswith("g4_min_angle") or g.startswith("g4_max_ar") for g in rep["failed_gates"])


def test_self_intersection_detector_catches_non_adjacent_crossing_and_ignores_clean_mesh():
    x, f = _clean_half_ellipsoid(level=2)
    assert len(detect_self_intersecting_faces(x, f)) == 0

    # Push an upper-surface interior vertex down through the lower skin to force true self-intersection.
    x_bad = x.copy()
    mid_up = np.flatnonzero((np.abs(x_bad[:, 0]) < 0.4) & (x_bad[:, 1] > 0.35) & (x_bad[:, 2] > 0.15))
    assert len(mid_up) > 0
    x_bad[mid_up[0], 2] = -0.45
    si = detect_self_intersecting_faces(x_bad, f)
    assert len(si) >= 2

    rep = evaluate_surface_mesh_quality(x, f, x_bad, f)
    assert not rep["passed"]
    assert any(g.startswith("g1_self_intersection") for g in rep["failed_gates"])


def test_quality_gates_reject_volume_shrinkage_and_budget_overrun():
    src_x, src_f = _clean_half_ellipsoid(level=4)
    out_x, out_f = _clean_half_ellipsoid(level=3)

    # Shrink thickness by 10% -> violates 2.5% volume gate
    shrunk = out_x.copy()
    shrunk[:, 2] *= 0.90
    rep_vol = evaluate_surface_mesh_quality(src_x, src_f, shrunk, out_f)
    assert not rep_vol["passed"]
    assert any(g.startswith("g2_volume_drift") for g in rep_vol["failed_gates"])

    # Exceed max_wall_faces gate
    rep_bud = evaluate_surface_mesh_quality(src_x, src_f, out_x, out_f, gates={"max_wall_faces": 100})
    assert not rep_bud["passed"]
    assert any(g.startswith("g5_wall_face_limit") for g in rep_bud["failed_gates"])


def test_self_intersection_detector_catches_vertex_fan_foldover():
    # Two triangles sharing only vertex 0; the opposite edge of triangle 1 strictly pierces triangle 0.
    pts = np.array(
        [
            [0.0, 0.0, 0.0],   # 0: shared apex
            [1.0, 0.0, 0.0],   # 1
            [0.0, 1.0, 0.0],   # 2
            [0.35, 0.35, -0.5],  # 3: below tri 0
            [0.35, 0.35, 0.5],   # 4: above tri 0
        ],
        dtype=np.float64,
    )
    tris = np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64)
    si = detect_self_intersecting_faces(pts, tris)
    assert set(si.tolist()) == {0, 1}

    # Control: clean fan sharing vertex 0 with disjoint opposite edges must not be flagged.
    pts_clean = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.2, 0.0],
            [-0.2, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    assert len(detect_self_intersecting_faces(pts_clean, tris)) == 0


def test_self_intersection_detector_fan_grazing_t_grazing_and_razor_te():
    # 1. n_shared == 1: unshared vertex folds onto T0's plane strictly inside T0 while third vertex stays off-plane.
    pts_fan = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.3, 0.3, 0.0], [0.3, -0.5, 0.4]],
        dtype=np.float64,
    )
    tris_fan = np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64)
    assert set(detect_self_intersecting_faces(pts_fan, tris_fan).tolist()) == {0, 1}

    # 2. n_shared == 0: T-grazing edge sits in T0's plane strictly inside T0 with third vertex off-plane.
    pts_t = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.3, 0.3, 0.0], [0.6, 0.3, 0.0], [0.45, 0.3, 0.5]],
        dtype=np.float64,
    )
    tris_t = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    assert set(detect_self_intersecting_faces(pts_t, tris_t).tolist()) == {0, 1}

    # 3. Valid non-intersecting razor-cusped trailing edge (scale = 20, z = +-5e-6 off hinge).
    pts_te = np.array(
        [[0.0, 0.0, 0.0], [0.0, 20.0, 0.0], [-0.05, 10.0, 5e-6], [-0.05, 10.0, -5e-6]],
        dtype=np.float64,
    )
    tris_te = np.array([[0, 1, 2], [1, 0, 3]], dtype=np.int64)
    assert len(detect_self_intersecting_faces(pts_te, tris_te)) == 0
