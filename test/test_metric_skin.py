"""Geometry, physical gradation and budget of the directional panel metric."""
import numpy as np

from panel.metric_skin import _hinges, build_contour_sizes, build_metric


def _cylindrical_patch():
    t, z = np.meshgrid(np.linspace(-1., 1., 27), np.linspace(0., 2., 19))
    xyz = np.column_stack((.16*np.cos(t.ravel()), .16*np.sin(t.ravel()), z.ravel()))
    grid = np.arange(t.size).reshape(t.shape)
    a, b = grid[:-1, :-1].ravel(), grid[:-1, 1:].ravel()
    c, d = grid[1:, :-1].ravel(), grid[1:, 1:].ravel()
    return xyz, np.vstack((np.column_stack((a, b, c)), np.column_stack((b, d, c))))


def test_metric_resolves_curvature_across_cylinder_without_refining_its_axis():
    x, f = _cylindrical_patch()
    metric = build_metric(x, f, 320)
    np.testing.assert_allclose(metric.complexity, 320, rtol=.01)
    assert metric.edge_gradient <= .2+1e-11
    assert np.max(metric.lengths[:, 1]/metric.lengths[:, 0]) <= 2.35+1e-11
    assert np.all(np.linalg.eigvalsh(metric.tensor) > 0.)
    tangent = np.column_stack((-x[:, 1]/.16, x[:, 0]/.16, np.zeros(len(x))))
    across = np.einsum('ni,nij,nj->n', tangent, metric.tensor, tangent)
    assert np.median(across/metric.tensor[:, 2, 2]) > 1.8


def test_metric_scales_with_geometry_instead_of_input_units():
    x, f = _cylindrical_patch()
    base = build_metric(x, f, 280)
    m = build_metric(6*x, f, 280)
    np.testing.assert_allclose(m.tensor*36, base.tensor, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(m.lengths, 6*base.lengths, rtol=1e-9)


def test_scalar_contour_budget_refines_curvature_and_respects_gradation():
    curve, f = _cylindrical_patch()
    curve[:, :2] *= .5
    # Unroll a second patch to compare points with similar spacing and area
    # at the same face budget. Both patches are passed as unlabeled triangles.
    flat = np.column_stack((np.full(len(curve), 5.),
                            .08*np.arctan2(curve[:, 1], curve[:, 0]), curve[:, 2]))
    x = np.vstack((curve, flat))
    f = np.vstack((f, f+len(curve)))
    hinges = _hinges(f)
    a, b = hinges[0].T
    d = np.linalg.norm(x[a]-x[b], axis=1)
    size, _, count = build_contour_sizes(x, f, 600, hinges, d)
    assert np.median(size[:len(curve)]) < .65*np.median(size[len(curve):])
    assert np.max(np.abs(size[a]-size[b])/d) <= .2+1e-10
    np.testing.assert_allclose(count, 600/1.05**2, rtol=.006)
    scaled, _, _ = build_contour_sizes(3*x, f, 600, hinges, 3*d)
    np.testing.assert_allclose(scaled, 3*size, rtol=1e-10)


def test_discretization_invariance_on_anisotropic_twisted_swept_wing():
    import pytest
    pytest.importorskip('gmsh')
    from panel.contour_skin import mesh_contour_skin
    from panel.skin_mesh import estimate_convergence_face_budget
    from panel.universal_mesher import Geometry3D, exposed_skin

    def _build_wing(xi: np.ndarray):
        ys = np.array([0.0, 2.5, 6.0], dtype=np.float64)
        chords = np.array([1.2, 0.85, 0.55], dtype=np.float64)
        sw = np.radians([48.0, 54.0])
        tw = np.radians([0.0, -3.0, -6.0])[:, None]
        xc4 = 0.25 * chords[0] + np.r_[0.0, np.cumsum(np.diff(ys) * np.tan(sw))]
        # Cambered 12% NACA 4-digit section
        m, p, t = 0.03, 0.4, 0.12
        yt = 5.0 * t * (0.2969 * np.sqrt(xi) - 0.1260 * xi - 0.3516 * xi**2 + 0.2843 * xi**3 - 0.1036 * xi**4)
        yt[0] = yt[-1] = 0.0
        yc = np.where(xi < p, m / p**2 * (2 * p * xi - xi**2), m / (1 - p)**2 * ((1 - 2 * p) + 2 * p * xi - xi**2))
        zu, zl = yc + yt, yc - yt
        dx = (xi[None, :] - 0.25) * chords[:, None]
        ct, st = np.cos(tw), np.sin(tw)
        xu = xc4[:, None] + dx * ct + (zu[None, :] * chords[:, None]) * st
        z_u = -dx * st + (zu[None, :] * chords[:, None]) * ct
        xl = xc4[:, None] + dx * ct + (zl[None, :] * chords[:, None]) * st
        z_l = -dx * st + (zl[None, :] * chords[:, None]) * ct
        return Geometry3D.from_sections(ys, xu, z_u, xl, z_l)

    xi_dense_te = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, 201)))
    xi_half_cos = 1.0 - np.cos(0.5 * np.pi * np.linspace(0.0, 1.0, 81))
    budgets = []
    for label, xi in (('fullcos_201', xi_dense_te), ('halfcos_81', xi_half_cos)):
        x, f = exposed_skin(_build_wing(xi), sampling=1.0)
        b_faces, b_comp = estimate_convergence_face_budget(x, f, base_target=1350, curvature_turn_deg=13.0, span_anisotropy_max=1.75)
        assert 1.02 < b_comp < 1.29, f'{label}: budget complexity unexpectedly clamped at {b_comp}'
        budgets.append(b_faces)
        hinges = _hinges(f)
        a, b = hinges[0].T
        d = np.linalg.norm(x[a] - x[b], axis=1)
        sizes, _, _ = build_contour_sizes(x, f, 3200, hinges, d, flat_coarsen_factor=1.65)
        # Local chord fraction per vertex
        x_rel = np.zeros(len(x), dtype=np.float64)
        for yv in np.unique(np.round(x[:, 1], 7)):
            mk = np.abs(x[:, 1] - yv) < 1e-6
            x0, x1 = x[mk, 0].min(), x[mk, 0].max()
            x_rel[mk] = (x[mk, 0] - x0) / max(x1 - x0, 1e-9)
        le_m = x_rel < 0.08
        aft_m = x_rel > 0.75
        assert np.median(sizes[le_m]) < 0.75 * np.median(sizes[aft_m]), (
            f'{label}: LE/Aft density inverted: {np.median(sizes[le_m]):.4f} vs {np.median(sizes[aft_m]):.4f}'
        )
        _, _, meta = mesh_contour_skin(x, f, return_meta=True)
        assert meta['area_ratio'] >= 0.99, (label, meta['area_ratio'])
        assert meta['volume_ratio'] >= 0.97, (label, meta['volume_ratio'])

    assert abs(budgets[0] - budgets[1]) / max(budgets) <= 0.04, f'Budgets disagree: {budgets}'
