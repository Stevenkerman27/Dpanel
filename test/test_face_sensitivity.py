from dataclasses import replace
import numpy as np
from panel.face_sensitivity import face_sensitivity
from panel.p1_symmetry import mirror_indices
from panel.p1_lifting_g2 import solve_multi
from tools.design_library import design_mesh
from tools.web import pipeline


def test_normal_motion():
    m = design_mesh("bwb", n=4)
    loads, fields = face_sensitivity(m, 4.)
    face = np.argmax(m.xyz[m.faces, 2].mean(axis=1))
    ids = m.faces[face]
    a,b,c = m.xyz[ids]
    n = np.cross(b-a,c-a)
    d = np.zeros_like(m.xyz)
    d[ids] = n/np.linalg.norm(n)
    pair = mirror_indices(m.xyz, 1e-9)
    d[pair[ids]] = d[ids]*[1.,-1.,1.]
    d[pair == np.arange(len(d)), 1] = 0.
    def evaluate(step):
        groups = tuple(replace(g, wake_xyz=g.wake_xyz+step*d[g.wake_wall_indices]) for g in m.groups)
        res = solve_multi(replace(m, xyz=m.xyz+step*d, groups=groups),4.,kutta="pressure")
        return np.array([res["CL"],res["CD_pressure"]])
    np.testing.assert_allclose(loads, evaluate(0.), atol=1e-7)
    fd = (evaluate(1e-5)-evaluate(-1e-5))/2e-5
    np.testing.assert_allclose([fields["dCL_dn"][face], fields["dCD_dn"][face]], fd,
                               rtol=2e-4, atol=2e-6)


def test_load_geometry_then_mesh(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "RUNS", tmp_path)
    job = pipeline.new_job()
    record = pipeline.load_design(job, dict(name="crm"))
    assert not record["mesh"] and not job.mesh_info and job.state == "built"
    counts = []
    for size in (.21,.14):
        assert not pipeline.mesh_matches(job,size,5)
        pipeline.run_mesh(job, dict(size=size,alpha=4))
        assert job.state == "meshed", job.error
        assert pipeline.mesh_matches(job,size,12)
        counts.append(job.mesh_info["panels"])
    assert counts[1] > counts[0]


def test_frozen_free_wake_sensitivity_matches_forward_and_fd():
    """Frozen filament and sheet free-wake sensitivities must reproduce forward loads and central differences."""
    from scipy.spatial import cKDTree
    from panel.p1_filament_free_wake import (
        ribbon_quadrature, solve_filament_free_wake, structured_wake,
    )
    from panel.p1_lifting_g1 import make_wing
    from panel.p1_lifting_g2 import combine_wings
    from panel.p1_steady_free_wake import solve_steady_free_wake
    from panel.wake_far_field import wall_extension

    mesh = combine_wings([make_wing(chord_panels=4, span_panels=8, wake_panels=4, wake_length=4.0)])
    run = solve_filament_free_wake(
        mesh, 6.0, relaxation=0.5, stop_at_engineering=True, intersection_guard=True,
    )
    assert run["converged"] is True
    final = run["mesh"]
    assert final.wake_operator_mode == "free_filament"
    loads, fields = face_sensitivity(final, 6.0)
    np.testing.assert_allclose(loads, [run["state"]["CL"], run["state"]["CD_pressure"]],
                               atol=2e-6, rtol=2e-5)

    # Central-difference check on an interior upper-surface face under the exact frozen-wake operator.
    face = int(np.argmax(final.xyz[final.faces, 2].mean(axis=1)))
    ids = final.faces[face]
    a, b, c = final.xyz[ids]
    n = np.cross(b - a, c - a)
    d = np.zeros_like(final.xyz)
    d[ids] = n / np.linalg.norm(n)
    pair = mirror_indices(final.xyz, 1e-9 * final.reference_chord)
    d[pair[ids]] = d[ids] * [1.0, -1.0, 1.0]
    d[pair == np.arange(len(d)), 1] = 0.0

    ext0 = wall_extension(final, 6.0)
    op0 = ribbon_quadrature(ext0, {g.name: structured_wake(g) for g in ext0.groups})
    anchor_map = []
    tree = cKDTree(op0.xyz)
    for g in op0.groups:
        nodes = np.asarray(g.wake_attachment_nodes, int)
        _, idx = tree.query(g.wake_xyz[nodes])
        anchor_map.append((nodes, idx))

    def eval_frozen(step):
        groups = []
        for g, (nodes, idx) in zip(op0.groups, anchor_map):
            w = g.wake_xyz.copy()
            w[nodes] = w[nodes] + step * d[idx]
            groups.append(replace(g, wake_xyz=w))
        res = solve_multi(replace(op0, xyz=op0.xyz + step * d, groups=tuple(groups)), 6.0, kutta="pressure")
        return np.array([res["CL"], res["CD_pressure"]])

    np.testing.assert_allclose(loads, eval_frozen(0.0), atol=1e-7)
    fd = (eval_frozen(1e-5) - eval_frozen(-1e-5)) / 2e-5
    np.testing.assert_allclose([fields["dCL_dn"][face], fields["dCD_dn"][face]], fd,
                               rtol=5e-4, atol=2e-6)

    # Regularized sheet free wake (24c extension, single-diagonal) on candidate_mesh also aligns.
    from panel.automatic_wake import candidate_mesh
    from panel.p1_symmetry import mirror_faces
    w = make_wing(chord_panels=4, span_panels=8, wake_panels=4, wake_length=4.0)
    cand = candidate_mesh(w.xyz, mirror_faces(w.xyz, w.faces),
                          reference_area=w.reference_area, reference_chord=w.chord,
                          wake_chords=4.0, wake_panels=4, symmetry=True)
    sh = solve_steady_free_wake(
        cand, 6.0, iterations=4, relaxation=0.5, transport="arclength",
        core_radius=0.05, intersection_guard=True,
    )
    assert sh["mesh"].wake_operator_mode == "free_sheet"
    sh_loads, sh_fields = face_sensitivity(sh["mesh"], 6.0)
    np.testing.assert_allclose(sh_loads, [sh["state"]["CL"], sh["state"]["CD_pressure"]],
                               atol=2e-6, rtol=2e-5)
    assert np.isfinite(sh_fields["dCL_dn"]).all()


