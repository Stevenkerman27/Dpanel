"""Regression tests for Web UI Track 1 / Track 2 wake display overlay extraction."""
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

    # Every 5 consecutive vertices form one streamwise station column [s=0..1]: y and z must be constant!
    assert len(w_verts) % 5 == 0
    cols = w_verts.reshape(-1, 5, 3)
    np.testing.assert_allclose(cols[:, :, 1], np.broadcast_to(cols[:, :1, 1], cols[:, :, 1].shape), atol=1e-5)
    np.testing.assert_allclose(cols[:, :, 2], np.broadcast_to(cols[:, :1, 2], cols[:, :, 2].shape), atol=1e-5)
    # Streamwise length equals 2.2 * c_ref = 1.10 on unobstructed delta wing
    np.testing.assert_allclose(cols[:, -1, 0] - cols[:, 0, 0], 2.2 * 0.5, atol=1e-4)

    # Topology-preserving / free-wake mode also preserves straight y without lateral KDTree pull
    ov_free = extract_wake_display_overlay(pm, is_fixed=False, max_free_chords=2.0)
    wf_v = np.asarray(ov_free["wake_vertices"], dtype=np.float64)
    assert float(wf_v[:, 1].max()) >= float(xyz[:, 1].max()) - 0.08


def test_fixed_wake_overlay_hides_fuselage_bridge_sheet_and_truncates_at_downstream_body():
    # Wing + fuselage + downstream horizontal tail (CRM screen tier).
    wb = design_mesh("crm", config="screen")
    tri = wb.xyz[wb.faces]
    pos_f = wb.faces[tri[:, :, 1].mean(axis=1) > 1e-7]
    xh, fh, _ = compact_surface_mesh(wb.xyz, pos_f)
    pm = build_panel_mesh(xh, fh, ref_area=wb.reference_area, ref_chord=wb.reference_chord, symmetry=True)

    ov = extract_wake_display_overlay(pm, is_fixed=True)
    kinds = {te["kind"] for te in ov["trailing_edges"]}
    assert "sharp_te" in kinds and "root_bridge" in kinds

    # No 3D wake sheet triangle should be emitted inside the fuselage root-bridge y-band [0, y_junction)!
    sharp_pts = np.vstack([np.asarray(te["points"]) for te in ov["trailing_edges"] if te["kind"] == "sharp_te"])
    y_junc = float(sharp_pts[:, 1].min())
    w_verts = np.asarray(ov["wake_vertices"], dtype=np.float64)
    w_faces = np.asarray(ov["wake_faces"], dtype=np.int64)
    assert len(w_faces) > 0
    assert float(w_verts[w_faces, 1].min()) >= y_junc - 1e-4
