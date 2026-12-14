import numpy as np
import pytest

from panel.p1_filament_free_wake import filament_velocity, structured_wake, wake_ring_segments
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import combine_wings
from panel.p1_regularized_sheet_velocity import RegularizedP1SheetField
from panel.p1_regularized_sheet_velocity_torch import TorchRegularizedP1SheetField


def test_open_ribbons_independent_of_straight_cutoff():
    results = []
    for length in (2., 7.):
        mesh = combine_wings([make_wing(chord_panels=3, span_panels=4,
                                        wake_panels=2, wake_length=length)])
        g = mesh.groups[0]
        args = wake_ring_segments(g, [.2,.5,.3], 3, core=.05, direction=[1.,0.,0.])
        results.append(filament_velocity([[3.,.2,.1]], *args[:-1], rays=args[-1]))
    np.testing.assert_allclose(*results, atol=1e-13)
    from panel.wake_far_field import wall_extension
    long = wall_extension(mesh, 15.).groups[0]
    grid = structured_wake(g)
    assert len(long.wake_xyz) == len(g.wake_xyz)+5
    np.testing.assert_allclose(long.gamma_hat[-5:], g.gamma_hat[grid[-1]])
    delta = long.wake_xyz[-5:]-g.wake_xyz[grid[-1]]
    assert np.min(delta[:,0]) > 20*mesh.reference_chord
    np.testing.assert_allclose(delta[:,2]/delta[:,0], np.tan(np.radians(15)))


@pytest.mark.parametrize("field", [RegularizedP1SheetField, TorchRegularizedP1SheetField])
def test_sheet_constant_jump_equals_two_rays_and_bound_edge(field):
    xyz = np.array([[0.,0.,0.],[0.,1.,0.],[2.,0.,0.],[2.,1.,0.]])
    parts = [(xyz, np.array([[0,2,3],[0,3,1]]), np.ones((2,3)))]
    p = np.array([2.,.3,.1])
    def at(delta):
        return field(parts, core_radius=.1, diffusion=delta, quadrature_order=6,
                     stations=[(np.array([0.,0.,2.,2.]), [2,3])])(p)
    ref = filament_velocity([p], xyz[[0,0,1]], [[0,1,0],[1e7,0,0],[1e7,1,0]],
                            [1,-1,1], .1)
    np.testing.assert_allclose(at(0), [1,0,0]+ref[0], atol=1e-12, rtol=0)
    assert np.linalg.norm(at(.04)-at(0)) > .01


def test_local_limit_fraction_and_global_backtrack():
    from panel.wake_far_field import mobile_step
    assert mobile_step(1., .25, .125)
    assert not mobile_step(1., .26, .125)
    assert not mobile_step(.1, 0., .125)


def test_residual_excludes_anchors_and_weights_area():
    from types import SimpleNamespace
    from panel.wake_far_field import residual
    xyz = np.array([[0.,0.,0.],[0.,1.,0.],[1.,0.,0.],[1.,.01,0.]])
    g = SimpleNamespace(wake_xyz=xyz, wake_faces=np.array([[0,2,1],[1,2,3]]),
                        wake_attachment_nodes=[0,1])
    d = np.zeros_like(xyz)
    d[:2] = 1.
    d[3,2] = .01
    assert residual(g,d,1.) == pytest.approx(.01*np.sqrt(.01/1.02))
    d[2,2] = .01
    assert residual(g,d,1.) == pytest.approx(.01)


def test_free_wake_static_operator_reuse_and_sheet_initial_alpha():
    from panel.p1_filament_free_wake import solve_filament_free_wake
    from panel.p1_steady_free_wake import solve_steady_free_wake
    from tools.concept_sweep import configuration_meshes

    mesh = dict(configuration_meshes(engineering=True))["swept30"]
    ref_fil = solve_filament_free_wake(mesh, 8., iterations=2, relaxation=.5,
                                       core_radius=.035, diffusion=.04, initial_alpha=0.)
    reused_fil = solve_filament_free_wake(mesh, 8., iterations=2, relaxation=.5,
                                          core_radius=.035, diffusion=.04, initial_alpha=0.,
                                          static_operators=ref_fil["static_operators"])
    assert reused_fil["state"]["CL"] == pytest.approx(ref_fil["state"]["CL"], abs=1e-11)

    ref_sh = solve_steady_free_wake(mesh, 8., iterations=2, relaxation=.5,
                                    transport="arclength", core_radius=.035, diffusion=.04,
                                    initial_alpha=0.)
    reused_sh = solve_steady_free_wake(mesh, 8., iterations=2, relaxation=.5,
                                       transport="arclength", core_radius=.035, diffusion=.04,
                                       initial_alpha=0., static_operators=ref_sh["static_operators"])
    assert reused_sh["state"]["CL"] == pytest.approx(ref_sh["state"]["CL"], abs=1e-11)
    assert ref_sh["history"][0]["CL"] == pytest.approx(ref_fil["history"][0]["CL"], abs=1e-10)

