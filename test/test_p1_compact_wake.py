from dataclasses import replace

import numpy as np
import torch

from panel.neural import (build_panel_mesh, compute_exact_panel_load_gradients,
                          panel_state_acceptance, solve_exact_panel_outlet)
from panel.neural.features import build_derived_features, trailing_edge_jump
from panel.p1_compact_wake import compact_fixed_wake
from panel.p1_filament_free_wake import structured_wake
from panel.p1_lifting_g1 import make_wing
from panel.skin_mesh import positive_skin


def _mesh(wake_collision_mode="straight"):
    wing = make_wing(chord_panels=5, span_panels=4, span=4.0)
    xyz, faces = positive_skin(wing.xyz, wing.faces)
    return build_panel_mesh(xyz, faces, wake_panels=6, symmetry=True, wake_collision_mode=wake_collision_mode)


def test_compression_keeps_a_bent_release_and_rejects_a_warped_tail():
    mesh = _mesh("straight")
    g, = mesh.groups
    grid = structured_wake(g)
    points = g.wake_xyz.copy()
    points[grid[1:], 2] += .05
    bent = replace(mesh, groups=(replace(g, wake_xyz=points),))
    compressed, = compact_fixed_wake(bent).groups
    np.testing.assert_array_equal(compressed.wake_xyz[structured_wake(compressed)], points[grid[[0, 1, -1]]])
    np.testing.assert_array_equal(compressed.wake_faces[:2*(grid.shape[1]-1)], g.wake_faces[:2*(grid.shape[1]-1)])
    points[grid[-1, -1], 2] += .06
    assert compact_fixed_wake(bent) is bent


def test_compact_track1_finite_tail_preserves_features():
    mesh = _mesh("straight")
    mesh_w1 = _mesh("soft_core_w1")
    assert structured_wake(mesh_w1.groups[0]).shape[0] == 2
    cache = {}
    options = dict(wake_mode="fixed", operator_cache=cache)
    _, before, geo0, out0 = solve_exact_panel_outlet(mesh, 4., **options)
    new, after, geo, out = solve_exact_panel_outlet(mesh, 4., compact_fixed_tail=True, **options)
    _, w1_st, geo_w1, out_w1 = solve_exact_panel_outlet(mesh_w1, 4., wake_mode="fixed")
    assert len(cache) == 2
    assert panel_state_acceptance(before, "fixed")[0]
    assert panel_state_acceptance(after, "fixed")[0]
    assert panel_state_acceptance(w1_st, "fixed")[0]
    assert new.half_model and after["fixed_wake_faces_assembled"] * 3 == after["fixed_wake_faces_original"]
    for key in ("CL", "CD_pressure", "CM_y", "CDi"):
        np.testing.assert_allclose(after[key], before[key], atol=1e-9, rtol=0.)
        np.testing.assert_allclose(w1_st[key], before[key], atol=1e-9, rtol=0.)
    a = build_derived_features(geo0, out0, 4., .2, 3e6)
    b = build_derived_features(geo, out, 4., .2, 3e6)
    c = build_derived_features(geo_w1, out_w1, 4., .2, 3e6)
    torch.testing.assert_close(a.phys_features, b.phys_features, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(a.phys_features, c.phys_features, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(trailing_edge_jump(geo0, a.phi_panel), trailing_edge_jump(geo, b.phi_panel),
                               atol=1e-9, rtol=0.)
    torch.testing.assert_close(trailing_edge_jump(geo0, a.phi_panel), trailing_edge_jump(geo_w1, c.phi_panel),
                               atol=1e-9, rtol=0.)

    for model, state in ((mesh, before), (new, after), (mesh_w1, w1_st)):
        loads, grad, _ = compute_exact_panel_load_gradients(model, 4., wake_mode="fixed", forward_state=state)
        if model is mesh:
            reference_loads, reference_grad = loads, grad
        else:
            torch.testing.assert_close(loads, reference_loads, atol=1e-9, rtol=0.)
            torch.testing.assert_close(grad, reference_grad, atol=1e-8, rtol=1e-7)
