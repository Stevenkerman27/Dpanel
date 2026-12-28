"""Geometry, physical gradation and budget of the directional panel metric."""
import numpy as np

from panel.metric_skin import build_metric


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
