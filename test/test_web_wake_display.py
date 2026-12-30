"""Regression tests for truthful Web UI Track 1 / Track 2 wake display overlay extraction."""
from __future__ import annotations

import numpy as np

from panel.neural import build_panel_mesh, compact_surface_mesh
from tools.design_library import design_mesh
from tools.neural.external_adapters import _build_delta_wing_mesh
from tools.web.wake_display import extract_wake_display_overlay


def test_fixed_wake_overlay_keeps_swept_streamlines_straight_without_lateral_pull():
    # 60-deg swept delta wing: root and tip TE have large dx, which previously caused
    # 3D cKDTree(te_pts) clipping to pull downstream wake vertices toward the aft station.
    xyz, faces = _build_delta_wing_mesh(60.0, "2412", c_root=1.0, b_half=0.58, nc=8, ns_half=6)
    xyz, faces, _ = compact_surface_mesh(xyz, faces)
    pm = build_panel_mesh(xyz, faces, ref_area=0.58, ref_chord=0.5, ref_point=(0.25, 0.0, 0.0), symmetry=True)

    ov = extract_wake_display_overlay(pm, is_fixed=True, max_fixed_chords=2.2)
    assert ov["wake_groups"] == 1
    w_verts = np.asarray(ov["wake_vertices"], dtype=np.float64)
    w_faces = np.asarray(ov["wake_faces"], dtype=np.int64)
    assert len(w_faces) > 0 and w_faces.shape[1] == 3
    assert len(ov["soft_wake"]) == len(w_faces)
    assert not any(ov["soft_wake"])

    # Every unique y station in the solver's positive-y TE must stay invariant downstream (zero lateral pull)!
    te_y = np.round(np.asarray(ov["trailing_edges"][0]["points"], dtype=np.float64)[:, 1], 5)
    wake_y = np.unique(np.round(w_verts[:, 1], 5))
    np.testing.assert_allclose(np.sort(wake_y), np.sort(np.unique(te_y)), atol=1e-4)
    assert float(w_verts[:, 1].max()) >= float(xyz[:, 1].max()) - 0.05


def test_fixed_wake_overlay_shows_only_short_sharp_te_collar_and_hides_fuselage_bridges():
    # Wing + smooth fuselage + downstream horizontal tail (CRM screen tier).
    wb = design_mesh("crm", config="screen")
    tri = wb.xyz[wb.faces]
    pos_f = wb.faces[tri[:, :, 1].mean(axis=1) > 1e-7]
    xh, fh, _ = compact_surface_mesh(wb.xyz, pos_f)
    pm = build_panel_mesh(xh, fh, ref_area=wb.reference_area, ref_chord=wb.reference_chord, symmetry=True)

    ov = extract_wake_display_overlay(pm, is_fixed=True)
    kinds = {te["kind"] for te in ov["trailing_edges"]}
    assert kinds == {"sharp_te"}
    assert len(ov["bridge_cuts"]) >= 1
    assert len(ov["wake_faces"]) > 0
    assert len(ov["soft_wake"]) == len(ov["wake_faces"])

    # Verify zero wake faces are emitted across the smooth fuselage centerline bridge (y -> 0)
    # and every displayed wake triangle is a short near-TE collar cell (dx <= 0.30 * numerical_chord).
    w_verts = np.asarray(ov["wake_vertices"], dtype=np.float64)
    w_faces = np.asarray(ov["wake_faces"], dtype=np.int64)
    w_tris = w_verts[w_faces]
    assert float(w_verts[:, 1].min()) > 0.02 * float(pm.numerical_chord)
    tri_dx = np.ptp(w_tris[:, :, 0], axis=1)
    assert float(tri_dx.max()) <= 0.30 * float(pm.numerical_chord)
    assert any(ov["soft_wake"])


def test_w1_collar_ignores_upstream_airfoil_triangles_on_fine_te_wing():
    # Fine chordwise delta/swept wing (and swept-back TE): neither upstream 3rd-ring faces
    # nor laterally adjacent swept TE stations may trigger false collar shortening.
    for sweep_deg, b_half, nc, ns_half in ((35.0, 0.8, 24, 14), (70.0, 0.32, 18, 12)):
        xyz, faces = _build_delta_wing_mesh(sweep_deg, "0012", c_root=1.0, b_half=b_half, nc=nc, ns_half=ns_half)
        xyz, faces, _ = compact_surface_mesh(xyz, faces)
        pm = build_panel_mesh(xyz, faces, ref_area=b_half, ref_chord=0.6, ref_point=(0.25, 0.0, 0.0), symmetry=True)

        ov = extract_wake_display_overlay(pm, is_fixed=True)
        w_verts = np.asarray(ov["wake_vertices"], dtype=np.float64)
        w_faces = np.asarray(ov["wake_faces"], dtype=np.int64)
        assert len(w_faces) > 0
        n_cols = len(w_verts) // 2
        dx = w_verts[n_cols:, 0] - w_verts[:n_cols, 0]
        assert np.all(dx > 0.04 * float(pm.numerical_chord)), (
            f"sw={sweep_deg}: unexpected collar drop min dx={dx.min()}, max dx={dx.max()}"
        )
        assert float(dx.max() / max(dx.min(), 1e-12)) < 1.25
