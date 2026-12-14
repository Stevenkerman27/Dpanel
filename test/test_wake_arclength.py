import numpy as np
from tools.material_equilibrium import biplane
from panel.p1_filament_free_wake import structured_wake
from panel.automatic_wake import freestream_wake
from panel.p1_steady_free_wake import _edge_target, prepare_wake_material


def test_regularized_zero_strength_sheet():
    from panel.p1_steady_free_wake import mean_wake_velocity
    m = freestream_wake(biplane(4, 3), 20)
    state = dict(alpha_deg=20, gamma=np.zeros(sum(g.gamma_hat.shape[1] for g in m.groups)),
                 mu=np.zeros(m.ndof_mu))
    v, diag = mean_wake_velocity(m, state, core_radius=.03)
    for name, values in v.items():
        assert diag[name]["area_cp_jump_rms"] == 0
        assert np.max(abs(values[:, 2]-np.sin(np.radians(20)))) < 1e-12


def test_uniform_oblique_flow_fixed_point():
    mesh = biplane(6, 12)
    v = np.array([np.cos(np.radians(20)), 0., np.sin(np.radians(20))])
    for g, old in zip(freestream_wake(mesh, 20).groups, mesh.groups):
        grid = structured_wake(g)
        np.testing.assert_array_equal(g.wake_xyz[grid[0]], old.wake_xyz[grid[0]])
        np.testing.assert_allclose(np.diff(g.wake_xyz[grid], axis=0),
                                   np.broadcast_to(v/3, (12, 7, 3)), atol=1e-13)
        t, frozen = _edge_target(g, prepare_wake_material(g),
            np.tile(v, (len(g.wake_faces), 1)), min_axial=.08, freeze=True, arclength=True)
        assert not frozen
        assert np.max(np.abs(t-g.wake_xyz)) < 1e-12


def test_anderson_scalar_affine_map():
    from panel.p1_steady_free_wake import Anderson
    aa = Anderson(4)
    assert aa.mix(np.zeros(1), np.ones(1)) is None
    np.testing.assert_allclose(aa.mix(np.ones(1), np.array([1.5])), 2., atol=1e-9)

