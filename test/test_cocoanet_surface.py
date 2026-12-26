import numpy as np

from tools.neural.audit_cocoanet import _clip_positive, _loads


def test_plane_cut_conserves_linear_traction_and_moment_without_symmetry_cap():
    # One/two retained nodes, one on the cut, and a triangle in the symmetry plane.
    xyz = np.array([
        [[0., -2, 0], [1, -1, 0], [0, 1, 0]],
        [[0., -2, 0], [1, 1, 0], [0, 2, 0]],
        [[0., -1, 0], [1, 0, 0], [0, 2, 0]],
        [[0., 0, 0], [1, 0, 0], [0, 0, 1]],
    ])
    cp = 1 + xyz[:, :, 0:1] + 2 * xyz[:, :, 1:2]
    vertices = np.concatenate([xyz, cp, .01 * xyz], axis=2)
    pos = _clip_positive(vertices)
    reverse = vertices.copy()
    reverse[:, :, 1] *= -1
    neg = _clip_positive(reverse)
    neg[:, :, 1] *= -1
    assert pos[:, :, 1].min() >= 0 and (pos[:, :, 1].max(1) > 0).all()
    expected = _loads(vertices[:-1])
    for full, a, b in zip(expected, _loads(pos), _loads(neg)):
        np.testing.assert_allclose(a + b, full, atol=1.e-12)
