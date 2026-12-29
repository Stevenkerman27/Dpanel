from dataclasses import replace
import numpy as np
import pytest

from panel.adjoint_amr import adaptive_solve, frozen_gradient, insert_rows
from panel.automatic_wake import freestream_wake
from panel.p1_filament_free_wake import line_target, structured_wake, ribbon_quadrature
from panel.p1_lifting_g2 import solve_multi
from panel.p1_symmetry import mirror_indices
from panel.wake_far_field import wall_extension
from tools.concept_sweep import configuration_meshes


def model():
    return dict(configuration_meshes(engineering=True))["swept30"]


def test_wall_and_wake_adjoint():
    mesh = freestream_wake(model(), 8.)
    g, = mesh.groups
    w = g.wake_xyz.copy()
    w[structured_wake(g)[1:],2] += .01*np.arange(8)[:,None]**2
    mesh = replace(mesh, groups=(replace(g, wake_xyz=w),))
    grad = frozen_gradient(mesh, 8., "free_filament", (1.,2.))
    def objective(x, wake):
        m = replace(mesh, xyz=x, groups=(replace(g, wake_xyz=wake),))
        m = wall_extension(m, 8.)
        state = solve_multi(ribbon_quadrature(m, {g.name:structured_wake(m.groups[0])}),8.,
                            symmetry=False)
        return state["CL"]+2*state["CD_pressure"]
    rng = np.random.default_rng(42)
    for key, x in (("wall",mesh.xyz), ("wake",w)):
        d = rng.normal(size=x.shape)
        ids = g.wake_attachment_nodes
        d[g.wake_wall_indices[ids] if key=="wall" else ids] = 0
        def at(h):
            return objective(x+h*d,w) if key=="wall" else objective(mesh.xyz,w+h*d)
        fd = (at(1e-6)-at(-1e-6))/2e-6
        adj = np.sum(d*grad[key])
        print(key,abs(adj/fd-1))
        assert abs(adj/fd-1)<1e-4


def test_insert_uniform_flow():
    mesh = freestream_wake(model(),20.)
    g, = mesh.groups
    new = insert_rows(g,[0,3])
    grid = structured_wake(new)
    xyz = new.wake_xyz[grid]
    assert len(grid)==11
    np.testing.assert_array_equal(xyz[0],g.wake_xyz[g.wake_attachment_nodes])
    v = np.broadcast_to([np.cos(np.radians(20)),0.,np.sin(np.radians(20))],xyz[1:].shape)
    target = line_target(xyz,v,np.linalg.norm(np.diff(xyz,axis=0),axis=2))
    assert np.max(abs(target-xyz))<1e-12
    mirror_indices(new.wake_xyz,1e-10)


def test_insert_rows_keeps_reflected_triangles_and_untouched_strips():
    from panel.neural import build_panel_mesh
    from panel.p1_lifting_g1 import make_wing

    wing = make_wing(chord_panels=5, span_panels=8)
    f = wing.faces[wing.xyz[wing.faces, 1].mean(1) > 0]
    ids, idx = np.unique(f, return_inverse=True)
    mesh = build_panel_mesh(wing.xyz[ids], idx.reshape(f.shape), ref_chord=1.0)
    for group in mesh.groups:
        refined = insert_rows(group, [0])
        strip_faces = 2 * (len(group.wake_attachment_nodes) - 1)
        np.testing.assert_array_equal(
            refined.wake_xyz[refined.wake_faces[2 * strip_faces:]],
            group.wake_xyz[group.wake_faces[strip_faces:]],
        )
        mirror = mirror_indices(refined.wake_xyz, 1e-10)
        faces = {tuple(sorted(f)) for f in refined.wake_faces}
        assert all(tuple(sorted(mirror[f])) in faces for f in refined.wake_faces)


@pytest.mark.parametrize("mode", ["fixed","free_filament","free_sheet"])
def test_adaptive_round(mode):
    mesh = model()
    r = adaptive_solve(mesh, 4., wake_mode=mode, rounds=1, wake_insert_rows=1)
    m = r["mesh"]
    assert r["converged"] and len(m.faces)>len(mesh.faces)
    a,b,c = m.xyz[m.faces].transpose(1,0,2)
    assert np.all(np.linalg.norm(np.cross(b-a,c-a),axis=1)>0)
    mirror_indices(m.xyz,1e-10)
    g, = m.groups
    ids = g.wake_attachment_nodes
    np.testing.assert_array_equal(g.wake_xyz[ids],m.xyz[g.wake_wall_indices[ids]])
    assert len(structured_wake(g))==9+(mode!="fixed")
    if mode!="fixed":
        assert r["history"][0]["map_rms"]<.2


def test_half_refinement_keeps_wake_and_dual_transfer():
    from panel.adaptive_mesh import bisect_wall
    from panel.neural import build_panel_mesh
    from panel.p1_lifting_g1 import make_wing
    w = make_wing(chord_panels=5, span_panels=6)
    f = w.faces[w.xyz[w.faces, 1].mean(1) > 0]
    ids, idx = np.unique(f, return_inverse=True)
    x, f = w.xyz[ids], idx.reshape(f.shape)
    parts = np.arange(len(f)) % 2
    mesh = build_panel_mesh(x, f, ref_chord=1., component_id=parts)
    other = build_panel_mesh(x, f, ref_chord=4., component_id=parts)
    assert mesh.groups and mesh.numerical_chord == other.numerical_chord
    for g, h in zip(mesh.groups, other.groups, strict=True):
        np.testing.assert_array_equal(g.wake_wall_indices, h.wake_wall_indices)
        np.testing.assert_allclose(g.wake_xyz, h.wake_xyz)
    refined, P, parent = bisect_wall(mesh, np.arange(len(f)), .25, return_transfer=True)
    assert refined.half_model and refined.n_half_faces == len(parent) > len(f)
    np.testing.assert_array_equal(refined.face_component_id, parts[parent])
    np.testing.assert_allclose(P @ x, refined.xyz[:refined.n_half_vertices])
    for g, h in zip(mesh.groups, refined.groups, strict=True):
        np.testing.assert_allclose(mesh.xyz[g.wake_wall_indices], refined.xyz[h.wake_wall_indices])
    rng = np.random.default_rng(9)
    u, v = rng.normal(size=x.shape), rng.normal(size=(P.shape[0], 3))
    np.testing.assert_allclose((v * (P @ u)).sum(), (u * (P.T @ v)).sum())


def test_half_refinement_preserves_multiple_wall_contact_cuts():
    from panel.adaptive_mesh import bisect_wall
    from panel.neural import build_panel_mesh
    from panel.p1_lifting_g1 import make_wing
    from panel.p1_symmetry import symmetry_maps
    from panel.skin_mesh import positive_skin

    wing = make_wing(chord_panels=5, span_panels=20)
    x = wing.xyz.copy()
    # Interrupt the sharp edge at the centre and two reflected shoulder cuts (<65% sharp span).
    y = np.abs(x[:, 1])
    swell = ((y < .79) | (np.abs(y - 1.2) < .19)) & (x[:, 0] > .89) & (x[:, 0] < 1.)
    x[swell, 2] = .09 * np.sign(x[swell, 2])
    x, f = positive_skin(x, wing.faces)
    mesh = build_panel_mesh(x, f, ref_area=4., ref_chord=1., wake_chords=3., wake_panels=2)
    assert len(mesh.groups) == 1
    original = mesh.groups[0]
    assert len(original.wall_contact_intervals) == 3
    assert sum(length == 1 for _, length in original.wall_contact_intervals) == 2
    refined = bisect_wall(mesh, np.ones(len(f)), .25)
    assert refined.n_half_faces > len(f)
    updated = refined.groups[0]
    np.testing.assert_array_equal(updated.te_xyz, original.te_xyz)
    np.testing.assert_array_equal(updated.contact_gamma_hat, original.contact_gamma_hat)
    np.testing.assert_array_equal(updated.wake_xyz, original.wake_xyz)
    np.testing.assert_array_equal(symmetry_maps(refined)[1], symmetry_maps(mesh)[1])
    assert updated.wall_contact_intervals == original.wall_contact_intervals
