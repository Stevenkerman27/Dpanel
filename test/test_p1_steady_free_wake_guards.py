"""Guards that keep the steady free wake honest on a strongly anisotropic sheet."""
import numpy as np
import pytest


def test_synchronous_triangle_motion_distinguishes_swept_false_positive():
    from panel.p1_coupled_material_wake import convex_overlap, synchronous_overlap
    tri = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    motion = np.vstack((tri, tri + [0, 0, 2]))
    ahead = motion + [0, 0, 1]
    assert convex_overlap(motion, ahead, 1e-10)
    assert not synchronous_overlap(motion, ahead, 1e-10)
    assert synchronous_overlap(motion, ahead[[3, 4, 5, 0, 1, 2]], 1e-10)
    assert synchronous_overlap(motion, np.vstack((tri+[0, 0, 2], tri+[0, 0, 2])), 1e-10)

from panel.p1_lifting_g2 import make_conventional_fixture
from panel.p1_steady_free_wake import (
    _one_wake_target, _shortest_edges, _wake_mesh, mean_wake_velocity,
    prepare_wake_material, solve_steady_free_wake)


@pytest.mark.parametrize("persistent", [False, True])
def test_deformation_retries_all_sheets_or_stops_safely(monkeypatch, persistent):
    from panel import p1_steady_free_wake as solver
    model = make_conventional_fixture(wake_panels=2)
    limit = solver._limit_wake_step
    requests = []

    def reject_last_sheet(old, target, *args, **kwargs):
        requests.append(target - old)
        if len(requests) == len(model.groups) or persistent:
            return None, None
        return limit(old, target, *args, **kwargs)

    monkeypatch.setattr(solver, "_limit_wake_step", reject_last_sheet)
    result = solve_steady_free_wake(model, iterations=1, intersection_guard=False)
    update = result["history"][0]["orientation_backtracking"]
    if persistent:
        assert result["status"] == "blocked_geometry" and not result["converged"]
        assert update["reason"] == "deformation"
        assert result["iterations"] == 0
    else:
        assert update["accepted"] and update["factor"] == .5
        for a, b in zip(requests[:len(model.groups)], requests[len(model.groups):], strict=True):
            np.testing.assert_allclose(b, .5*a, atol=1e-14)


def test_shortest_edge_scales_the_two_sided_probe():
    model = make_conventional_fixture(wake_panels=2)
    g = model.groups[0]
    wm = _wake_mesh(g)
    edge = _shortest_edges(wm)
    assert edge.shape == (len(wm.faces),)
    area_edge = wm.triangles
    manual = np.min(np.stack([np.linalg.norm(area_edge[:, 1] - area_edge[:, 0], axis=1),
                              np.linalg.norm(area_edge[:, 2] - area_edge[:, 1], axis=1),
                              np.linalg.norm(area_edge[:, 0] - area_edge[:, 2], axis=1)]), axis=0)
    np.testing.assert_allclose(edge, manual, atol=1e-15)
    fake = dict(alpha_deg=0., mu=np.zeros(model.ndof_mu),
                gamma=np.zeros(sum(g.gamma_hat.shape[1] for g in model.groups)))
    _, base = mean_wake_velocity(model, fake)
    _, floored = mean_wake_velocity(model, fake, probe_floor_fraction=2.0)
    for name in base:
        assert base[name]['probe_over_shortest_max'] > 0.0
        assert floored[name]['probe_over_shortest_max'] >= base[name]['probe_over_shortest_max']
        assert floored[name]['requested_probe_over_shortest_max'] >= 2.0 - 1e-9
        assert floored[name]['probe_over_shortest_max'] <= floored[name]['requested_probe_over_shortest_max']
        assert floored[name]['probe_adjusted_faces'] > 0
        assert floored[name]['aspect_p90'] >= 1.0


def test_axial_stagnation_freezes_the_node_and_is_reported():
    model = make_conventional_fixture(wake_panels=2)
    g = model.groups[0]
    material = prepare_wake_material(g)
    stalled = np.zeros((len(g.wake_xyz), 3))
    target, frozen = _one_wake_target(g, material, stalled, freeze=True)
    assert len(frozen) == int(np.sum(material.predecessor[np.asarray(material.order)] >= 0))
    np.testing.assert_allclose(target, g.wake_xyz, atol=0)
    with pytest.raises(ValueError, match='wake streamwise marching requires Vx>0'):
        _one_wake_target(g, material, stalled, freeze=False)


def test_step_cap_and_masks_bound_the_geometry_update():
    model = make_conventional_fixture(wake_panels=3)
    names = [g.name for g in model.groups]
    value = solve_steady_free_wake(model, 5, kutta='pressure', iterations=2,
                                   relaxation=.5, max_step_chord=.01, slip_gate=1e-9)
    for record in value['history']:
        assert record['wake_geometry_change'] <= .01 + 1e-12
        assert all(record['relaxed_nodes'][name] == 0 for name in names)
    assert value['history'][0]['CL'] == pytest.approx(value['history'][-1]['CL'], abs=1e-9)


def test_junction_mask_keeps_the_inner_strip_fixed():
    model = make_conventional_fixture(wake_panels=3)
    names = [g.name for g in model.groups]
    value = solve_steady_free_wake(model, 5, kutta='pressure', iterations=2,
                                   relaxation=.3, relax_min_abs_y=1e9)
    for record in value['history']:
        assert all(record['relaxed_nodes'][name] == 0 for name in names)
        assert record['wake_geometry_change'] == 0.0
