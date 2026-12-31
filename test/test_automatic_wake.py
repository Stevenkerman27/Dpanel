import json

import numpy as np
import pytest

from panel.automatic_wake import candidate_mesh, fixed_candidate_loads, solve_active_wakes
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import solve_multi
from panel.p1_symmetry import mirror_faces
from panel.run_p1_closed import icosphere
from tools.web.solve_runner import solve_fixed, solve_free


def test_overlapping_wing_and_tail_do_not_merge_through_a_center_stub():
    from panel.automatic_wake import _spanwise_continuations

    # Both inboard ends are within reach, but only one can continue the stub.
    # The outboard wing still has to reconnect across a second gap.
    x = np.array([[1., 0., 0.], [1., .2, 0.], [1., .4, 0.], [1.1, .9, 0.],
                  [.7, .5, 0.], [.7, 1., 0.], [.7, 1.1, 0.], [.7, 2., 0.]])
    fragments = [((0, i), [2*i, 2*i+1]) for i in range(4)]
    expected = {((0, 0), (0, 1)), ((0, 2), (0, 3))}
    for scale, order in ((1., fragments), (.001, fragments[::-1])):
        assert set(_spanwise_continuations(x*scale, order, scale)) == expected


def test_root_cut_mirrors_only_available_downstream_facing_wall_edges():
    from panel.automatic_wake import _root_cut

    # The shorter route is hidden. The longer one must have both sides
    # free, including its reflected vertices, or no bridge is available.
    x = np.array([[0., 0., 0.], [0., 1., 0.], [0., 1., .5], [0., 2., 0.],
                  [0., -1., 0.], [0., -1., .5], [0., -2., 0.]])
    partner = np.array([0, 4, 5, 6, 1, 2, 3])
    normals = np.array([[1., 0., 0.], [-1., 0., 0.]])
    edges = {(0, 1): [(1, 0, 1)], (1, 3): [(0, 1, 3)],
             (0, 2): [(0, 0, 2)], (2, 3): [(0, 2, 3)]}
    args = x, edges, normals, 3, partner
    np.testing.assert_array_equal(_root_cut(*args, set(), 1e-10), [5, 0, 2])
    assert _root_cut(*args, {5}, 1e-10) is None
    straight = _root_cut(x, {(0, 3): [(0, 0, 3)]}, normals, 3, partner, set(), 1e-10)
    # The shared centerline node alone joins the mirrored ends when both
    # wall edges go straight to the symmetry plane.
    np.testing.assert_array_equal(x[straight], x[[0]])


def test_automatic_fin_rotation_preserves_pressure_and_free_wake():
    from panel.p1_steady_free_wake import solve_steady_free_wake

    wing = make_wing(chord_panels=4, span_panels=6, camber=.02)
    rotation = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
    def run(x):
        mesh = candidate_mesh(x, wing.faces, reference_area=4., reference_chord=1.,
                              wake_chords=4., wake_panels=3, symmetry=False)
        return solve_steady_free_wake(mesh, 0., iterations=1, intersection_guard=True)
    wing_run, fin = run(wing.xyz), run(wing.xyz @ rotation)
    assert fin["iterations"] == 1 and fin["state"]["CL_gamma"] == pytest.approx(0., abs=1e-12)
    np.testing.assert_allclose(fin["state"]["cp"], wing_run["state"]["cp"], atol=1e-7)
    np.testing.assert_allclose(fin["mesh"].groups[0].wake_xyz,
                               wing_run["mesh"].groups[0].wake_xyz @ rotation, atol=1e-7)


def test_unlabeled_half_wing_keeps_its_sharp_edge_when_pitched():
    from panel.skin_mesh import positive_skin

    wing = make_wing(chord_panels=6, span_panels=8)
    # The two banks still meet at the same physical edge after pitching the
    # wing, even if one bank's outward normal no longer points downstream.
    c, s = np.cos(np.deg2rad(8.)), np.sin(np.deg2rad(8.))
    pitch = np.array([[c, 0., -s], [0., 1., 0.], [s, 0., c]])

    def attach(points):
        x, f = positive_skin(points, wing.faces)
        model = candidate_mesh(x, f, reference_area=4., reference_chord=1.,
                               wake_chords=3., wake_panels=3, symmetry=True,
                               unstructured_auto_te=True)
        assert model.half_model and len(model.groups) == 1
        return model.groups[0].te_xyz

    np.testing.assert_allclose(attach(wing.xyz @ pitch.T), attach(wing.xyz) @ pitch.T,
                               rtol=0., atol=1e-9)


def test_folded_tip_with_span_reversal():
    wing = make_wing(chord_panels=5, span_panels=8)
    x = wing.xyz.copy()
    tip = x[:, 1] > 1.49
    y, z = x[tip, 1]-1., x[tip, 2]
    x[tip, 1] = 1.35-.2*y-z
    x[tip, 2] = y+.2*z
    mesh = candidate_mesh(x, wing.faces, reference_area=4., reference_chord=1., symmetry=False)
    assert len(mesh.groups) == 1 and np.diff(mesh.groups[0].gamma_y).min() < 0
    state = solve_multi(mesh, 4.)
    assert abs(state["CL_gamma"]) > .05 and state["pressure_kutta_rms"] < 1e-4


def test_one_wall_two_ridges_and_reordered_nodes():
    wing = make_wing(chord_panels=5, span_panels=8)
    x = wing.xyz.copy()
    mid = (x[:, 1] == 0) & (x[:, 0] > .89) & (x[:, 0] < 1.)
    x[mid, 2] = .095*np.sign(x[mid, 2])
    order = np.random.default_rng(42).permutation(len(x))
    def build(ids):
        return candidate_mesh(x[ids], np.argsort(ids)[wing.faces],
                              reference_area=4., reference_chord=1., wake_panels=3, symmetry=False)
    model = build(order)
    assert len(model.groups) == 2
    for g in model.groups:
        np.testing.assert_allclose(g.wake_xyz[:, 1:], model.xyz[g.wake_wall_indices, 1:])
    state = solve_multi(model, 4.)
    assert all(r["CL_pressure"] is None for r in state["group_results"])
    assert state["CL"] > .1
    np.testing.assert_allclose(state["cp"], solve_multi(build(np.arange(len(x))), 4.)["cp"], atol=1e-8)


def test_full_wall_material_sheet_ignores_labels(tmp_path):
    wing = make_wing(chord_panels=4, span_panels=6)
    path = tmp_path / "wall.json"
    def run(x, f, tag):
        path.write_text(json.dumps(dict(schema="dpanel.full_wall.v1", coordinates=x.tolist(),
                        faces=f.tolist(), reference_area=4., reference_chord=1.,
                        component_ids=[tag]*len(f))))
        return solve_free(path, 4., 1, {})
    a, b = [run(wing.xyz, mirror_faces(wing.xyz, wing.faces), tag) for tag in ("body", "wing")]
    np.testing.assert_allclose(a["field"]["cp"], b["field"]["cp"])
    assert a["iterations"] == 1 and a["history"][-1]["raw_map_residual"]
    assert len(a["field"]["wake_faces"]) == 2*8*6
    assert np.max(np.abs(np.array(a["field"]["vertices"])[len(wing.xyz):, 2])) > .01
    x, f = icosphere(level=1, radius=1.)
    closed = run(x, f, "wing")
    assert closed["status"] == "no_sharp_ridge" and not closed["field"]["wake_faces"]


def test_unlabeled_wall_no_lift_and_opposite_lift(tmp_path):
    wing = make_wing(chord_panels=6, span_panels=8)
    path = tmp_path / "wall.json"
    path.write_text(json.dumps(dict(schema="dpanel.full_wall.v1", coordinates=wing.xyz.tolist(),
                                    faces=mirror_faces(wing.xyz, wing.faces).tolist(),
                                    reference_area=4., reference_chord=1.)))
    unloaded = solve_fixed(path, 0., {})
    assert unloaded["wake_selection"]["removed"] == ["ridge_0"]
    assert unloaded["kutta"] == "none" and not unloaded["field"]["wake_faces"]
    for alpha in (-4., 4.):
        loaded = solve_fixed(path, alpha, {})
        assert loaded["field"]["wake_faces"] and loaded["group_rows"][0]["wake_activity"] == "resolved"
        assert loaded["CL"] * np.sign(alpha) > .2


def test_sphere_no_sheet_and_analytic_pressure():
    x, f = icosphere(level=2, radius=1.)
    model = candidate_mesh(x, f, reference_area=np.pi, reference_chord=2., symmetry=False)
    assert not model.groups
    state = solve_multi(model, 0.)
    tri = x[f]
    center = tri.mean(axis=1)
    nx = center[:, 0] / np.linalg.norm(center, axis=1)
    area = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)
    assert np.sqrt(np.average((state["cp"] - (1.-2.25*(1.-nx*nx)))**2, weights=area)) < .07
    with pytest.raises(ValueError, match="outward"):
        candidate_mesh(x, f[:, ::-1], reference_area=np.pi, reference_chord=2.)


def test_reference_chord_invariance_on_multibody():
    from pathlib import Path
    from panel.universal_mesher import mesh_freeass_aircraft

    for name in ("canard_layout", "box_joined_wing"):
        spec = json.loads(Path(f"cases/freeass_showcase/{name}.json").read_text(encoding="utf-8"))
        spec_clean = dict(spec, components=[c for c in spec.get("components", []) if int(c.get("type", 0)) != 2])
        xh, fh, meta = mesh_freeass_aircraft(spec_clean, target_faces=2200, return_meta=True)
        m1 = candidate_mesh(
            xh, fh,
            reference_area=10.0,
            reference_chord=1.0,
            reference_point=(0.25, 0.0, 0.0),
            max_wedge_deg=86.0,
            wake_chords=4.0,
            wake_panels=4,
            symmetry=True,
            min_downstream=0.02,
            unstructured_auto_te=True,
        )
        m4 = candidate_mesh(
            xh, fh,
            reference_area=10.0,
            reference_chord=4.0,
            reference_point=(0.25, 0.0, 0.0),
            max_wedge_deg=86.0,
            wake_chords=4.0,
            wake_panels=4,
            symmetry=True,
            min_downstream=0.02,
            unstructured_auto_te=True,
        )
        assert [len(g.wake_attachment_nodes) for g in m1.groups] == [len(g.wake_attachment_nodes) for g in m4.groups]
        assert m1.numerical_chord == pytest.approx(m4.numerical_chord, rel=0.0, abs=1e-15)
        for g1, g4 in zip(m1.groups, m4.groups):
            np.testing.assert_array_equal(g1.wake_xyz, g4.wake_xyz)


def test_closed_wall_shape_derivative():
    import torch

    x, f = icosphere(level=1, radius=1.)
    model = candidate_mesh(x, f, reference_area=np.pi, reference_chord=2., symmetry=False)
    xyz = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    loads, _ = fixed_candidate_loads(model, xyz, 3.)
    expected = solve_multi(model, 3.)
    np.testing.assert_allclose(loads.detach(), [expected["CL"], expected["CD_pressure"]], atol=1e-9)
    direction = np.zeros_like(x)
    direction[0] = x[0]
    grad, = torch.autograd.grad(loads[0], xyz)
    delta = 1e-5
    values = [solve_multi(candidate_mesh(x + sign*delta*direction, f,
                         reference_area=np.pi, reference_chord=2., symmetry=False), 3.)["CL"] for sign in (-1, 1)]
    assert float((grad * torch.tensor(direction)).sum()) == pytest.approx(
        (values[1]-values[0])/(2*delta), rel=1e-4, abs=1e-7)


def test_implicit_body_radius_and_plane_intersection():
    import torch
    from panel.implicit_wall import implicit_wall_xyz

    wing = make_wing(chord_panels=4, span_panels=5)
    unit, faces = icosphere(level=1, radius=1.)
    center = np.array([.55, 0., .51])
    ring = np.flatnonzero(np.isclose(unit[:, 2], -.5))
    assert len(ring) >= 3
    radius = .28
    plane = radius*unit[ring[0], 2]
    def build(r):
        body = unit*r
        body[ring, :2] *= np.sqrt((r*r-plane**2)/(radius**2-plane**2))*radius/r
        body[ring, 2] = plane
        return candidate_mesh(np.vstack((wing.xyz, center+body)),
                              np.vstack((wing.faces, faces+len(wing.xyz))),
                              reference_area=4., reference_chord=1., symmetry=False)
    model = build(radius)
    r = torch.tensor(radius, dtype=torch.float64, requires_grad=True)
    sphere = (np.arange(len(unit))+len(wing.xyz),
              lambda p: (p-p.new_tensor(center)).square().sum(1)-r*r)
    clip = (ring+len(wing.xyz), lambda p: p[:, 2]-center[2]-plane)
    xyz = implicit_wall_xyz(model.xyz, [sphere, clip])
    loads, _ = fixed_candidate_loads(model, xyz, 4.)
    grad, = torch.autograd.grad(loads, r, torch.eye(2, dtype=r.dtype), is_grads_batched=True)
    h = 1e-5
    states = [solve_multi(build(radius+s*h), 4.) for s in (-1, 1)]
    fd = [(states[1][k]-states[0][k])/(2*h) for k in ("CL", "CD_pressure")]
    assert abs(fd[0]) > 1e-4
    np.testing.assert_allclose(grad, fd, rtol=3e-4, atol=2e-6)
    with pytest.raises(ValueError, match="Tangent"):
        implicit_wall_xyz(model.xyz, [sphere, sphere])


def test_opposing_components_keep_both_sheets():
    wing = make_wing(chord_panels=5, span_panels=6, camber=.03)
    x = np.vstack((wing.xyz, wing.xyz*[1., 1., -1.] + [0., 0., 2.]))
    f = np.vstack((wing.faces, wing.faces[:, ::-1] + len(wing.xyz)))
    model = candidate_mesh(x, mirror_faces(x, f), reference_area=8., reference_chord=1.)
    selected, state, _ = solve_active_wakes(model, 0.)
    assert abs(state["CL_gamma"]) < .001 and len(selected.groups) == 2
    assert np.prod([r["CL_gamma"] for r in state["group_results"]]) < 0.


@pytest.mark.parametrize("kutta", ["pressure", "potential_jump"])
def test_unlabeled_canard_incidence_gradient(kutta):
    import torch

    main = make_wing(chord_panels=4, span_panels=6)
    fore = make_wing(chord_panels=4, span_panels=4, chord=.5, span=1.8)
    x = np.vstack((main.xyz, fore.xyz+[-1., 0., .65]))
    f = np.vstack((main.faces, fore.faces+len(main.xyz)))
    def build(coords):
        return candidate_mesh(coords, f, reference_area=4., reference_chord=1., symmetry=False)
    mesh = build(x)
    xyz = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    # Move only the foreplane, including its trailing edge and attached sheet.
    direction = np.zeros_like(x)
    direction[len(main.xyz):, 2] = fore.xyz[:, 0] - .125
    out, _ = fixed_candidate_loads(mesh, xyz, 0., kutta=kutta)
    grad, = torch.autograd.grad(out[0], xyz)
    delta = 2e-5
    cl = [solve_multi(build(x + sign*delta*direction), 0., kutta=kutta)["CL"]
          for sign in (-1, 1)]
    assert float((grad * torch.tensor(direction)).sum()) == pytest.approx(
        (cl[1]-cl[0]) / (2*delta), rel=3e-4, abs=2e-5)


def test_bwb_steep_fillet_step_merges_into_single_full_span_ridge():
    from panel.loft_mesh import le_fractions, loft_sections_symmetric, section_to_ring
    from panel.p1_lifting_g1 import _airfoil

    y_st = np.array([0.0, 0.08, 0.14, 0.18, 0.19, 0.20, 0.28, 0.40, 0.56, 0.72])
    x_le = np.array([0.0, 0.06, 0.12, 0.17, 0.18, 0.19, 0.25, 0.34, 0.45, 0.54])
    x_te = np.array([0.74, 0.74, 0.74, 0.74, 0.65, 0.56, 0.57, 0.59, 0.61, 0.63])
    tc = np.array([0.18, 0.18, 0.17, 0.16, 0.12, 0.08, 0.08, 0.08, 0.08, 0.08])
    u = le_fractions(12, 0.60)
    rings = []
    for yj, xl, xt, t_val in zip(y_st, x_le, x_te, tc):
        ch = xt - xl
        prof, _ = _airfoil(u, thickness=float(t_val), camber=0.0)
        rings.append(section_to_ring(xl + ch * u, float(yj), ch * prof, -ch * prof))
    xyz, faces = loft_sections_symmetric(rings, cap=True)
    mesh = candidate_mesh(
        xyz,
        faces,
        reference_area=1.0,
        reference_chord=1.0,
        max_wedge_deg=86.0,
        min_downstream=0.02,
        wake_chords=4.0,
        wake_panels=2,
        symmetry=True,
    )
    assert len(mesh.groups) == 1
    assert mesh.groups[0].contact_pairs is None
    assert len(mesh.groups[0].te_pairs) == 2 * (len(y_st) - 1) - 1


@pytest.mark.macro
def test_multibody_carry_over_bridges_stay_local_and_consistent():
    """Verify freeAss multi-body main wings keep local carry-over bridges without tailcone detours."""
    pytest.importorskip("gmsh")
    from panel.neural import build_panel_mesh, load_dpanel_solver_config
    from panel.universal_mesher import freeass_spec_to_geometry3d, mesh_geometry_universal
    from tools.neural.freeass_sampler import sample_freeass_aircraft_spec

    scfg = load_dpanel_solver_config()
    conv_counts = {}
    for fam, sd, ms in (
        ("canard_layout", 101, 1.0),
        ("conventional_wing_prop", 101, 1.0),
        ("conventional_wing_prop", 101, 0.52),
        ("conventional_wing_prop", 202, 1.0),
        ("twin_boom_bridge", 202, 1.0),
        ("twin_fuselage", 202, 1.0),
    ):
        sp = sample_freeass_aircraft_spec(fam, seed=sd)
        cref = float(sp["reference_chord"])
        x, f, meta = mesh_geometry_universal(
            freeass_spec_to_geometry3d(sp), mesh_scale=ms, half_model=True, return_meta=True
        )
        cm = build_panel_mesh(
            x, f,
            ref_area=float(sp["reference_area"]),
            ref_chord=cref,
            ref_point=tuple(float(v) for v in sp["reference_point"]),
            symmetry=True,
            solver_config=scfg,
            component_id=meta.get("face_component_id"),
        )
        if fam == "conventional_wing_prop" and sd == 101:
            conv_counts[ms] = len(cm.groups)
        bridged = [g for g in cm.groups if g.contact_pairs is not None and len(g.contact_pairs) > 0]
        assert len(bridged) >= 1, f"{fam} s={sd} ms={ms} lost all carry-over bridges (groups={len(cm.groups)})"
        for g in bridged:
            att = g.wake_xyz[g.wake_attachment_nodes]
            br_mask = np.count_nonzero(g.gamma_hat[g.wake_attachment_nodes], axis=1) > 1
            if np.any(br_mask):
                x_span_br = float(np.ptp(att[br_mask, 0]))
                assert x_span_br < 1.2 * cref, (
                    f"{fam} s={sd} ms={ms} {g.name} bridge detoured {x_span_br:.3f}m (> 1.2 * {cref:.3f}m)"
                )
    assert conv_counts[1.0] == conv_counts[0.52], f"conventional_wing_prop s=101 group flip: {conv_counts}"
