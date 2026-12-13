"""Geometric invariants, independent of the aerodynamic polar."""
import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from panel.automatic_wake import candidate_mesh
from panel.symmetry import face_map, mirror_map
from panel.loft_mesh import mirror_parts, PRESETS
from tools.design_library import _downstream_body, design_mesh


def _check_mirror(x, f):
    pair, residual = mirror_map(x, 0.)
    np.testing.assert_array_equal(residual, 0.)
    np.testing.assert_array_equal(pair[pair], np.arange(len(x)))
    mapped = face_map(f, pair)
    assert np.all(mapped['winding'] == 1)


@pytest.mark.parametrize("name,walls,handles,sheets", [
    ("bwb", 1, 0, 1), ("joined_wing", 1, 1, 2), ("box_wing", 1, 1, 2),
    ("twin_tail", 2, 0, 2), ("downstream_body", 2, 0, 1), ("crm", 1, 0, 2)])
def test_design_topology(name, walls, handles, sheets):
    ends = []
    for n in (4, 6):
        mesh = design_mesh(name, n=n, wake_panels=2)
        x, f = mesh.xyz, mesh.faces
        _check_mirror(x, f)
        edges = np.vstack((f[:, :2], f[:, 1:], f[:, [2, 0]]))
        graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(x), len(x)))
        assert connected_components(graph, directed=False, return_labels=False) == walls
        # candidate_mesh checks winding and closed edges (2E = 3F).
        assert len(x)-len(f)//2 == 2*(walls-handles)
        assert len(mesh.groups) == sheets
        for group in mesh.groups:
            _check_mirror(group.wake_xyz, group.wake_faces)
        ends.append([g.wake_xyz[g.wake_attachment_nodes[[0, -1]]] for g in mesh.groups])
    np.testing.assert_allclose(*ends, atol=1e-12)


def test_refine_contact_wall():
    from panel.adaptive_mesh import refine_wall
    mesh = design_mesh("crm", config="screen", wake_panels=2)
    refined = refine_wall(mesh)
    _check_mirror(refined.xyz, refined.faces)
    assert len(mesh.faces) < len(refined.faces) <= 1.3*len(mesh.faces)
    assert len(refined.xyz)-len(refined.faces)//2 == 2
    def contact_vertices(wall, group):
        vertices = np.empty(wall.ndof_mu, int)
        vertices[wall.dof_face] = wall.faces
        return vertices[group.contact_pairs]
    for old, new in zip(mesh.groups, refined.groups, strict=True):
        np.testing.assert_array_equal(contact_vertices(mesh, old), contact_vertices(refined, new))
        np.testing.assert_allclose(old.contact_gamma_hat, new.contact_gamma_hat)
        np.testing.assert_allclose(old.wake_xyz, new.wake_xyz)


def test_downstream_body_enters_wake():
    with pytest.raises(ValueError, match="conforming cut"):
        candidate_mesh(*mirror_parts(_downstream_body(PRESETS["screen"], height=.1)),
                       reference_area=4., reference_chord=1., symmetry=True)


def test_transport_mirror_contacts_and_refinement():
    models = [design_mesh("crm", config=preset) for preset in ("screen", "design")]
    assert len(models[0].faces) < len(models[1].faces)
    for mesh in models:
        assert mesh.symmetry
        main, tail = mesh.groups
        assert not np.intersect1d(main.contact_pairs, tail.contact_pairs).size
        for group in mesh.groups:
            assert group.shared_wall and len(group.contact_pairs)
            np.testing.assert_allclose(group.contact_gamma_hat.sum(1), 1.)
            assert len(group.te_pairs) == group.gamma_hat.shape[1]
