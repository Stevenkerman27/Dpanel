import numpy as np
import pytest
import torch

from panel.base_pressure import separated_force
from panel.run_p1_closed import icosphere
from tools.wing_body_gradient import check


@pytest.mark.parametrize("option,sheets", [(False, 2), (None, 1)])
def test_fused_width(option, sheets):
    row = check(4, continuous_root=option)
    assert row["sheets"] == sheets and row["kutta_rms"] < 1e-6
    np.testing.assert_allclose(row["gradient"], row["finite_difference"], atol=5e-7)


@pytest.mark.parametrize("name", ["root", "twin_tail", "box_wing"])
def test_half_wall_matches_full(name):
    from tools.wing_body_gradient import exterior, solve_multi
    from tools.design_library import design_mesh
    model = (exterior(.32, 4, continuous_root=None)[0] if name == "root"
             else design_mesh(name, n=4))
    half = solve_multi(model, 5.)
    full = solve_multi(model, 5., symmetry=False)
    assert half["wall_unknowns"] < full["wall_unknowns"]
    assert half["circulation_unknowns"] < full["circulation_unknowns"]
    for key in ("cp", "gamma", "force"):
        np.testing.assert_allclose(half[key], full[key], atol=2e-8)


def test_swept_material_edges_transport_from_own_attachment():
    from tools.design_library import design_mesh
    from panel.p1_steady_free_wake import _edge_target, prepare_wake_material

    group, = design_mesh("bwb", n=4, wake_panels=3).groups
    mat = prepare_wake_material(group)
    velocity = np.tile([1., 0., .15], (len(group.wake_faces), 1))
    target, frozen = _edge_target(group, mat, velocity, min_axial=.08, freeze=False)
    assert not frozen
    for anchor in mat.attachments:
        line = group.material_station == group.material_station[anchor]
        delta = target[line] - group.wake_xyz[anchor]
        np.testing.assert_allclose(delta[:, 2], .15*delta[:, 0], atol=1e-14)


def test_continuous_root_uses_contact_rows_only_on_body():
    from tools.wing_body_gradient import exterior

    n = 4
    bridge, rings = exterior(.32, n, continuous_root=True)
    group, = bridge.groups
    np.testing.assert_array_equal(group.wake_wall_indices[group.wake_attachment_nodes], rings[::-1, 0])
    assert len(group.te_pairs) == 2*n
    assert len(group.contact_pairs) == n-1
    np.testing.assert_allclose(group.contact_gamma_hat.sum(axis=1), 1.)


def test_sphere_base_projection_and_derivative():
    x, faces = icosphere(level=4, radius=1.)
    x = torch.tensor(x)
    plane = torch.tensor(.38, dtype=x.dtype, requires_grad=True)
    base = torch.tensor(-.7, dtype=x.dtype, requires_grad=True)
    drag = separated_force(x, faces, x.new_zeros(len(faces)), x[:, 0]-plane, base)[0]
    front, pressure = torch.autograd.grad(drag, (plane, base))
    assert drag.item() == pytest.approx(.7*np.pi*(1-.38**2), rel=.004)
    assert pressure.item() == pytest.approx(-np.pi*(1-.38**2), rel=.004)
    assert front.item() == pytest.approx(-.7*2*np.pi*.38, rel=.05)


def test_extruded_cylinder_prescribed_separation():
    n = 256
    angle = np.arange(n)*2*np.pi/n
    rim = np.stack((-np.cos(angle), np.sin(angle), np.zeros(n)), axis=1)
    xyz = torch.tensor(np.vstack((rim, rim+[0, 0, 1.])))
    a = np.arange(n)
    b = (a+1)%n
    faces = np.vstack((np.column_stack((a, a+n, b)), np.column_stack((b, a+n, b+n))))
    cp = np.tile(1-4*np.sin(angle+np.pi/n)**2, 2)
    beta, base = np.deg2rad(82.), -1.2
    drag = separated_force(xyz, faces, cp, xyz[:, 0]+np.cos(beta), base)[0]/2
    s = np.sin(beta)
    assert drag.item() == pytest.approx((1-base)*s-4*s**3/3, abs=3e-4)


def test_material_adjoint_rebuilds_equilibrium():
    from panel.automatic_wake import candidate_mesh, exterior_load_vjp
    from panel.material_adjoint import material_load_vjp
    from panel.p1_lifting_g1 import make_wing
    from panel.p1_steady_free_wake import solve_steady_free_wake

    wing = make_wing(chord_panels=4, span_panels=4)
    direction = np.zeros_like(wing.xyz)
    direction[:, 2] = (wing.xyz[:, 0]-.25)*(1+.1*wing.xyz[:, 1])

    def build(s):
        return candidate_mesh(wing.xyz+s*direction, wing.faces, reference_area=4.,
                              reference_chord=1., wake_chords=4., wake_panels=3, symmetry=False)
    with pytest.raises(ValueError, match="equilibrium"):
        material_load_vjp(build(0), 1.5, iterations=1)
    seed = np.array([1., .3])
    loads, grad, info = exterior_load_vjp(build(0), 1.5, mode="free", seed=seed)
    assert info["residual"] < 1e-10
    h = 1e-5
    values = []
    for s in (-h, h):
        value = solve_steady_free_wake(build(s), 1.5, iterations=24, relaxation=1.,
                                       intersection_guard=True, geometry_tol=1e-10,
                                       stop_at_equilibrium=True)
        row = value["history"][-1]
        assert value["converged"], (s, row["equilibrium_checks"], row["raw_map_residual"],
                                    row["wake_geometry_change"])
        state = value["state"]
        values.append(np.array([state["CL"], state["CD_pressure"]]))
    np.testing.assert_allclose(loads, np.mean(values, axis=0), atol=1e-7)
    fd = seed @ (values[1]-values[0])/(2*h)
    assert np.sum(grad.numpy()*direction) == pytest.approx(fd, rel=2e-5)
