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
