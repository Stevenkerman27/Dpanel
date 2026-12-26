"""Regression tests for the surface-only production boundary."""
import numpy as np
import pytest

from panel.skin_mesh import positive_skin, topology
from panel.universal_mesher import Geometry3D, exposed_skin, mesh_exposed_skin, mesh_geometry_universal


def _wing():
    def section(u):
        z = .22 * np.sqrt(u) * (1. - u)
        return z, -z

    y = np.linspace(0., 1.5, 9)
    return Geometry3D.from_planform(y, .3*y, 1.+.1*y, section, n_sections=9, n_chord_pts=25)


def test_only_symmetry_boundary_is_allowed():
    x, f = exposed_skin(_wing())
    assert topology(x, f)[0] == (1, 1, 1)
    # Removing an interior triangle must not turn a hole into another symmetry cut.
    interior = np.flatnonzero(np.min(x[f, 1], axis=1) > 0)
    with pytest.raises(ValueError, match="Open edge"):
        topology(x, np.delete(f, interior[0], axis=0))
    rim = np.flatnonzero(x[:, 1] == 0)
    with pytest.raises(ValueError, match="cap"):
        positive_skin(x, np.vstack((f, rim[:3])))
    with pytest.raises(ValueError, match="indices"):
        Geometry3D.from_surface(x, f + .5)


def test_full_surface_and_clipped_soup_share_cut_edges():
    from panel.skin_mesh import clip_exterior

    # A tetrahedron whose cut edges are traversed in both directions.
    x = np.array([[0., -1., 0.], [1., 2., 0.], [0., 2., 1.], [0., -1., 1.]])
    f = np.array([[0, 1, 2], [0, 2, 3], [1, 0, 3], [1, 3, 2]])
    skin = exposed_skin(Geometry3D.from_surface(x, f))
    assert topology(*skin)[0] == (1, 1, 1)
    for actual, expected in zip(skin, clip_exterior(x[f]), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_roundoff_at_symmetry_does_not_create_slivers_or_close_a_real_gap():
    x, f = exposed_skin(_wing())
    rim = np.flatnonzero(x[:, 1] == 0.)
    noisy = x.copy()
    noisy[rim, 1] = np.finfo(float).eps
    noisy[rim[::2], 1] *= -1.
    clean, faces = positive_skin(noisy, f)
    np.testing.assert_array_equal(clean, x)
    assert topology(clean, faces)[0] == (1, 1, 1)
    noisy[rim, 1] = 1.e-8
    with pytest.raises(ValueError, match="Open edge"):
        topology(*positive_skin(noisy, f))


def test_triangle_soup_and_section_adapter_match_without_hidden_hints():
    geom = _wing()
    x, f = exposed_skin(geom)
    # STL-style unshared vertices, reversed winding and re-ordered triangles.
    soup = x[f[::-1, ::-1]].reshape(-1, 3)
    idx = np.arange(len(soup)).reshape(-1, 3)
    ref = mesh_geometry_universal(geom, target_faces=480, return_meta=True)
    alt = mesh_exposed_skin(soup, idx, target_faces=480, return_meta=True)
    for i in (0, 1):
        np.testing.assert_array_equal(ref[i], alt[i])
    np.testing.assert_array_equal(ref[2]["face_component_id"], alt[2]["face_component_id"])
    assert alt[2]["half_stats"]["watertight"] and alt[0][:, 1].min() == 0.


def test_separate_wings_retain_real_gap_in_one_budget():
    x, f = exposed_skin(_wing())
    p, g, meta = mesh_exposed_skin(np.vstack((x, x + [2., 0., 0.])),
                                   np.vstack((f, f+len(x))), target_faces=1100, return_meta=True)
    assert topology(p, g)[0] == (2, 2, 2)
    assert not np.any((p[g, 0].min(1) < 1.5) & (p[g, 0].max(1) > 1.5))
    assert meta["half_stats"]["watertight"]


def test_thin_tapered_strip_becomes_one_ridge_but_parallel_rim_stays_open():
    from panel.skin_mesh import _resolve_thin_bases

    # Four cross sections with a thin downstream base and an open symmetry cut.
    p = np.array([[x, y, z] for y in (0., .12, .24, .36)
                  for x, z in ((0., .04), (.2, .005), (.2, -.005), (0., -.04))])
    g = []
    for start in (0, 4, 8):
        for i in range(4):
            u, v = start+i, start+(i+1) % 4
            g.extend(((u, v, v+4), (u, v+4, u+4)))
    g = np.array(g + [(12, 13, 14), (12, 14, 15)])
    x, f = _resolve_thin_bases(p, g, .15)
    assert topology(x, f)[0] == topology(p, g)[0]
    np.testing.assert_allclose(x[x[:, 0] == .2, 2], np.zeros(4))
    # Parallel sheets with the same thin rim must not collapse into one another.
    p[:, 2] = np.sign(p[:, 2])*.005
    x, f = _resolve_thin_bases(p, g, .15)
    np.testing.assert_array_equal(x, p)
    np.testing.assert_array_equal(f, g)
