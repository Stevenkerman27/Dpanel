import numpy as np
import pytest
import json
import os
import subprocess
import sys
from dataclasses import replace

from panel.p1_closed_body import influence_block
from panel.p1_filament_free_wake import (
    audit_nonadjacent_intersections, filament_velocity, line_target, resample_structured_wake, solve_filament_free_wake, structured_wake, structure_cad_wake,
    wake_ring_segments,
)
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import combine_wings
from panel.p1_steady_free_wake import _potentials_at, _wake_mesh
from panel.regularized_vortex_filament import regularized_segment_velocity


def test_segment_cores_match_separate_integrals():
    from panel.p1_filament_free_wake import segment_cores
    p = np.array([[.4, .1, .03]])
    a = np.array([[0.,0.,0.], [1.,0.,0.]])
    b = a+[1.,0.,0.]
    cores = segment_cores(.03, .01, [0., 1.])
    np.testing.assert_allclose(cores**2, [.0009, .0109])
    v = filament_velocity(p, a, b, [1., 1.], cores)
    ref = sum(filament_velocity(p, [x], [y], [1.], r) for x,y,r in zip(a,b,cores))
    np.testing.assert_allclose(v, ref, atol=1e-13)


def test_vectorized_filament_matches_existing_regularized_kernel():
    point=np.array([[.2,.4,.7],[-.3,.2,.5]])
    a=np.array([[-1.,0.,0.],[0.,1.,0.]])
    b=np.array([[1.,.2,0.],[.5,1.,1.]])
    gamma=np.array([.8,-.3])
    actual=filament_velocity(point,a,b,gamma,.1)
    expected=np.array([sum((regularized_segment_velocity(p,x,y,g,.1)
                            for x,y,g in zip(a,b,gamma)),np.zeros(3)) for p in point])
    np.testing.assert_allclose(actual,expected,atol=1e-14)


def test_ribbon_induction_converges_to_p1_potential_gradient_off_sheet():
    group=combine_wings([make_wing(chord_panels=3,span_panels=4,
                                    wake_panels=2,wake_length=2.)]).groups[0]
    gamma=np.array([.2,.5,.3])
    wake=_wake_mesh(group)
    face_mu=(group.gamma_hat @ gamma)[group.wake_faces]
    point=np.array([[2.,.3,.8]])
    h=1e-5
    expected=[]
    for axis in np.eye(3):
        _,_,plus=influence_block(point+h*axis,wake)
        _,_,minus=influence_block(point-h*axis,wake)
        expected.append(np.einsum("bfa,fa->b",plus-minus,face_mu)[0]/(2*h))
    expected=np.array(expected)
    errors=[]
    for subdivisions in (1,4,16):
        a,b,g=wake_ring_segments(group,gamma,subdivisions)
        actual=filament_velocity(point,a,b,g,1e-5)[0]
        errors.append(np.linalg.norm(actual-expected))
    assert errors[-1] < errors[0]*.03
    assert errors[-1] < 1e-4


def test_line_target_uniform_flow_keeps_root_and_material_lengths():
    xyz=np.array([[[0.,0.,0.],[0.,1.,0.]],
                  [[1.,0.,0.],[1.,1.,0.]],
                  [[2.,0.,0.],[2.,1.,0.]]])
    velocity=np.broadcast_to([1.,.2,.3],(2,2,3))
    target=line_target(xyz,velocity,np.ones((2,2)))
    np.testing.assert_array_equal(target[0],xyz[0])
    np.testing.assert_allclose(np.linalg.norm(np.diff(target,axis=0),axis=2),1.)
    np.testing.assert_allclose(np.diff(target,axis=0),
                               velocity/np.linalg.norm(velocity,axis=2)[:,:,None])


def test_structured_experiment_solves_and_keeps_material_gamma():
    mesh=combine_wings([make_wing(chord_panels=3,span_panels=4,
                                    wake_panels=2,wake_length=2.)])
    group=mesh.groups[0]
    result=solve_filament_free_wake(mesh,4.,iterations=2,core_radius=.08,subdivisions=2)
    new=result["mesh"].groups[0]
    grid=structured_wake(group)
    assert result["status"] in ("completed","blocked_geometry")
    assert len(result["history"])>=2
    np.testing.assert_array_equal(new.wake_xyz[grid[0]],group.wake_xyz[grid[0]])
    np.testing.assert_array_equal(new.gamma_hat,group.gamma_hat)
    assert np.max(np.abs(new.wake_xyz-group.wake_xyz))>1e-4


def test_resample_swept_structured_wake_keeps_sheet_and_gamma():
    wing = make_wing(chord_panels=3, span_panels=4, wake_panels=2)
    xyz = wing.xyz.copy()
    wake = wing.wake_xyz.copy()
    xyz[:, 0] += .3 * np.abs(xyz[:, 1])
    wake[:, 0] += .3 * np.abs(wake[:, 1])
    mesh = combine_wings([replace(wing, xyz=xyz, wake_xyz=wake)])
    old = mesh.groups[0]
    new = resample_structured_wake(mesh, wake_panels=8).groups[0]
    old_grid = structured_wake(old)
    new_grid = structured_wake(new)
    np.testing.assert_allclose(new.wake_xyz[new_grid[0]], old.wake_xyz[old_grid[0]])
    np.testing.assert_allclose(new.wake_xyz[new_grid[-1]], old.wake_xyz[old_grid[-1]])
    np.testing.assert_array_equal(new.gamma_hat[new_grid[0]], old.gamma_hat[old_grid[0]])


def test_unstructured_wake_is_rejected():
    group=combine_wings([make_wing(chord_panels=3,span_panels=4,wake_panels=2)]).groups[0]
    with pytest.raises(ValueError,match="structured triangles"):
        structured_wake(replace(group,wake_faces=group.wake_faces[::-1]))


def test_cad_regrid_preserves_sheet_potential_and_attachment():
    mesh=combine_wings([make_wing(chord_panels=3,span_panels=4,wake_panels=2,wake_length=3.)])
    rebuilt=structure_cad_wake(mesh,wake_panels=4)
    group=rebuilt.groups[0]
    assert structured_wake(group).shape==(5,5)
    np.testing.assert_allclose(group.wake_xyz[group.wake_attachment_nodes],
                               mesh.groups[0].wake_xyz[mesh.groups[0].wake_attachment_nodes])
    state=dict(alpha_deg=4.,mu=np.zeros(mesh.ndof_mu),gamma=np.array([.1,.3,-.2]))
    points=np.array([[2.,.2,.8],[3.,-.4,.9]])
    np.testing.assert_allclose(_potentials_at(mesh,state,points),_potentials_at(rebuilt,state,points),
                               atol=1e-12,rtol=0)


def test_cad_regrid_preserves_first_row_contact_and_rejects_interior_anchor():
    mesh=combine_wings([make_wing(chord_panels=3,span_panels=4,wake_panels=2)])
    group=mesh.groups[0]
    group=replace(group,contact_pairs=np.array([[0,1]]))
    rebuilt=structure_cad_wake(replace(mesh,groups=(group,))).groups[0]
    np.testing.assert_array_equal(rebuilt.contact_pairs,group.contact_pairs)
    np.testing.assert_array_equal(rebuilt.wake_xyz[rebuilt.wake_attachment_nodes],
                                  group.wake_xyz[group.wake_attachment_nodes])
    interior=replace(group,wake_attachment_nodes=np.r_[group.wake_attachment_nodes,5])
    with pytest.raises(ValueError,match="fluid|上游边界"):
        structure_cad_wake(replace(mesh,groups=(interior,)))
    basis=group.gamma_hat.copy()
    basis[-2,0]+=.1
    with pytest.raises(ValueError,match="环量基函数"):
        structure_cad_wake(replace(mesh,groups=(replace(group,gamma_hat=basis),)))


def test_nonadjacent_intersection_audit_detects_crossing_and_overlap():
    a=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    crossing=np.array([[.25,.25,-1.],[.25,.25,1.],[.8,.25,0.]])
    faces=np.array([[0,1,2],[3,4,5]])
    assert audit_nonadjacent_intersections(np.vstack((a,crossing)),faces)
    assert audit_nonadjacent_intersections(np.vstack((a,a)),faces)[0][2]=="coplanar"
    assert not audit_nonadjacent_intersections(np.vstack((a,a+[0.,0.,1.])),faces)


def test_intersection_guard_reports_blocked_without_moving_root(monkeypatch):
    import panel.p1_filament_free_wake as module
    import panel.p1_geometry_contact as audit
    mesh=combine_wings([make_wing(chord_panels=3,span_panels=4,wake_panels=2)])
    monkeypatch.setattr(audit,"geometry_audit",lambda *args, **kwargs:
                        dict(reason="intersection", detail=dict(contacts={})))
    result=module.solve_filament_free_wake(mesh,4.,iterations=1,core_radius=.08,
                                          intersection_guard=True)
    assert result["status"]=="blocked_intersection"
    from panel.automatic_wake import freestream_wake
    initial = freestream_wake(mesh, 4.).groups[0]
    np.testing.assert_array_equal(result["mesh"].groups[0].wake_xyz, initial.wake_xyz)
    roots = initial.wake_attachment_nodes
    np.testing.assert_array_equal(initial.wake_xyz[roots], mesh.groups[0].wake_xyz[roots])
    assert not result["converged"]


def test_residual_convergence_does_not_accept_intersecting_wake(monkeypatch):
    import panel.p1_filament_free_wake as module
    mesh=combine_wings([make_wing(chord_panels=3,span_panels=4,wake_panels=2)])
    monkeypatch.setattr(module,"audit_nonadjacent_intersections",lambda *args: [[0,1,"test"]])
    result=module.solve_filament_free_wake(mesh,4.,iterations=0,core_radius=.08,
                          geometry_tol=100.,direction_tol=100.,slip_tol=100.)
    assert result["status"]=="invalid_self_intersection"
    assert not result["converged"]


def test_filament_runs_full_budget_even_when_tolerances_already_met():
    mesh=combine_wings([make_wing(chord_panels=3,span_panels=4,wake_panels=2)])
    result=solve_filament_free_wake(mesh,4.,iterations=3,core_radius=.08,
                                   geometry_tol=100.,direction_tol=100.,slip_tol=100.,
                                   load_cl_tol=100.,load_cd_tol=100.,load_cm_tol=100.)
    assert result["status"]=="completed"
    assert result["converged"] and result["engineering_converged"]
    assert [row["iteration"] for row in result["history"]]==[0,1,2,3]


def test_filament_engineering_convergence_decouples_from_sheet_probe_balance():
    mesh=combine_wings([make_wing(chord_panels=3,span_panels=4,wake_panels=2)])
    result=solve_filament_free_wake(mesh,6.,iterations=10,relaxation=.5,core_radius=.08,
                                    geometry_tol=10.,direction_tol=1e-9,slip_tol=1e-9,cp_jump_tol=1e-9,
                                    load_cl_tol=1.,load_cd_tol=1.,load_cm_tol=1.,
                                    load_window=4,stop_at_engineering=True)
    assert result["status"]=="completed"
    assert result["iterations"]==3
    assert result["engineering_converged"] is True
    assert result["converged"] is True
    assert result["physical_equilibrium"] is False
    assert all(result["history"][-1]["engineering_checks"].values())
    assert "normalized_slip_rms" in result["balance_diagnostics"]


def test_filament_study_cli_saves_audited_result(tmp_path):
    output=tmp_path/"study.json"
    snapshot=tmp_path/"wake.npz"
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    result=subprocess.run([sys.executable,"-m","tools.wake_filament_study",
        "--out",str(output),"--snapshot",str(snapshot),"--chord-panels","3",
        "--span-panels","4","--wake-panels","2","--length","2","--core",".08",
        "--iterations","1","--order","2","--intersection-guard"],
        env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    report=json.loads(output.read_text(encoding="utf-8"))
    assert report["wall_formulation"]=="galerkin"
    assert report["intersection_guard"]
    assert report["nonadjacent_self_intersections"]==[]
    with np.load(snapshot) as data:
        assert {"xyz","faces","gamma_hat","gamma","mu"} <= set(data.files)
    benchmark=tmp_path/"benchmark.json"
    result=subprocess.run([sys.executable,"-m","tools.wake_filament_benchmark",
        "--snapshot",str(snapshot),"--out",str(benchmark),"--chord-panels","3",
        "--span-panels","4","--wake-panels","2","--length","2","--core",".08",
        "--repeat","1"],env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    assert json.loads(benchmark.read_text(encoding="utf-8"))["targets"]==16
    crosscheck=tmp_path/"crosscheck.json"
    result=subprocess.run(
        [sys.executable,"-m","tools.wake_velocity_crosscheck",
         "--snapshot",str(snapshot),"--out",str(crosscheck),"--chord-panels","3",
         "--span-panels","4","--wake-panels","2","--length","2",
         "--cores",".08","--subdivisions","2","--audit-stencils"],
        env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    report=json.loads(crosscheck.read_text(encoding="utf-8"))
    assert report["state_source"]=="snapshot"
    assert report["targets"]==16
    assert np.isfinite(report["ribbons"][0]["slip_difference_rms"])
    assert isinstance(report["sheet"][0]["requested_stencil_crossings"],list)
    with np.load(snapshot) as data:
        np.savez(tmp_path/"old.npz",xyz_0=data["xyz"],faces_0=data["faces"])
    result=subprocess.run(
        [sys.executable,"-m","tools.wake_velocity_crosscheck",
         "--snapshot",str(tmp_path/"old.npz"),"--out",str(tmp_path/"recomputed.json"),
         "--chord-panels","3","--span-panels","4","--wake-panels","2","--length","2",
         "--cores",".08","--subdivisions","2","--order","2"],
        env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    assert json.loads((tmp_path/"recomputed.json").read_text(encoding="utf-8"))["state_source"].startswith("recomputed")


def test_inter_group_core_scale_only_smooths_cross_group_and_keeps_symmetry():
    from panel.p1_filament_free_wake import wake_velocity
    from panel.p1_lifting_g2 import solve_multi

    w1 = make_wing(chord_panels=3, span_panels=4, wake_panels=2, wake_length=2.)
    w2 = make_wing(chord_panels=3, span_panels=4, wake_panels=2, wake_length=2.)
    single = combine_wings([w1], names=["main"], origins=[(0., 0., 0.)])
    state_s = solve_multi(single, 6., galerkin_order=2)
    pts_s = np.array([[1.5, .4, .05], [1.5, -.4, .05]])
    v1 = wake_velocity(single, state_s, pts_s, .04, 2, point_groups=["main", "main"], inter_group_core_scale=1.0)
    v2 = wake_velocity(single, state_s, pts_s, .04, 2, point_groups=["main", "main"], inter_group_core_scale=2.0)
    np.testing.assert_allclose(v1, v2, atol=1e-14, rtol=0)

    from tools.concept_sweep import configuration_meshes

    bi = dict(configuration_meshes(engineering=True))["tandem"]
    state_b = solve_multi(bi, 6., galerkin_order=2)
    pts_b = np.array([[1.5, .5, .02], [1.5, -.5, .02], [2.0, .5, .02], [2.0, -.5, .02]])
    g0, g1 = bi.groups[0].name, bi.groups[1].name
    groups_b = [g0, g0, g1, g1]
    vb1 = wake_velocity(bi, state_b, pts_b, .04, 2, point_groups=groups_b, inter_group_core_scale=1.0)
    vb2 = wake_velocity(bi, state_b, pts_b, .04, 2, point_groups=groups_b, inter_group_core_scale=2.0)
    # Cross-group core thickening changes velocity near the other wake and preserves y-symmetry.
    assert np.max(np.abs(vb1 - vb2)) > 1e-6
    np.testing.assert_allclose(vb2[0, [0, 2]], vb2[1, [0, 2]], atol=1e-13)
    np.testing.assert_allclose(vb2[0, 1], -vb2[1, 1], atol=1e-13)
    np.testing.assert_allclose(vb2[2, [0, 2]], vb2[3, [0, 2]], atol=1e-13)
    np.testing.assert_allclose(vb2[2, 1], -vb2[3, 1], atol=1e-13)


def test_geometry_audit_inter_group_crossing_keeps_same_group_and_wall_strict():
    from panel.p1_geometry_contact import GeometryGates, geometry_audit, wake_wall_attachments
    from panel.p1_steady_free_wake import prepare_wake_material

    w1 = make_wing(chord_panels=3, span_panels=4, wake_panels=2, wake_length=2.)
    w2 = make_wing(chord_panels=3, span_panels=4, wake_panels=2, wake_length=2.)
    mesh = combine_wings([w1, w2], names=["fore", "aft"], origins=[(0., 0., 0.), (1.6, 0., .35)])
    materials = {g.name: prepare_wake_material(g) for g in mesh.groups}
    gates = GeometryGates(max_step_fraction=float("inf"))
    declared = wake_wall_attachments(mesh, gates.tolerance_fraction * mesh.reference_chord)

    # Move the aft-most row of 'fore' upward so its wake crosses 'aft' wake cleanly behind the aft wing.
    cand = {g.name: g.wake_xyz.copy() for g in mesh.groups}
    g0 = mesh.groups[0]
    grid0 = structured_wake(g0)
    cand["fore"][grid0[2], 2] += 0.65
    cand["fore"][grid0[2], 0] += 0.35
    strict = geometry_audit(mesh, cand, materials, gates, declared=declared, allow_inter_group_crossing=False)
    relaxed = geometry_audit(mesh, cand, materials, gates, declared=declared, allow_inter_group_crossing=True)
    assert strict["reason"] == "intersection"
    assert relaxed["reason"] is None
    assert relaxed["detail"]["contacts"].get("inter_group_crossings_count", 0) > 0

    # Wall penetration must still be strictly rejected even with allow_inter_group_crossing=True.
    wall_cand = {g.name: g.wake_xyz.copy() for g in mesh.groups}
    wall_cand["fore"][grid0[1], 2] += 0.35
    wall_cand["fore"][grid0[1], 0] += 0.10
    wall_audit = geometry_audit(mesh, wall_cand, materials, gates, declared=declared, allow_inter_group_crossing=True)
    assert wall_audit["reason"] == "wall"


def test_wall_avoidance_tangential_slip_and_arclength_projection():
    from panel.p1_filament_free_wake import avoid_wall_velocity, line_target_with_wall_avoidance
    from panel.p1_geometry_contact import closest_wall_surface, outward_wall_normals

    # Build a closed unit box [1,2] x [-1,1] x [0.4,0.6] with inverted orientation to test auto-flip.
    box = make_wing(chord_panels=3, span_panels=4, wake_panels=2, thickness=0.12)
    mesh = combine_wings([box], origins=[(1.6, 0., .6)])
    wall_data = outward_wall_normals(mesh.xyz, mesh.faces)
    # Test orientation invariance: flipping faces gives the exact same outward normals.
    flipped = outward_wall_normals(mesh.xyz, mesh.faces[:, [0, 2, 1]])
    np.testing.assert_allclose(wall_data[1], flipped[1], atol=1e-14)

    # A point just below the lower surface at x=2.0, y=0.0, z=0.52 (below z~0.54) moving upward (+z).
    pt = np.array([[2.0, 0.0, 0.51]])
    active, sd, n_out, _ = closest_wall_surface(pt, *wall_data, margin=0.1)
    assert active[0] and sd[0] > 0.0 and n_out[0, 2] < -0.5

    vel = np.array([[1.0, 0.0, 0.5]])  # strongly inward toward lower surface
    adj, hits = avoid_wall_velocity(pt, vel, wall_data, clearance=0.05)
    assert hits == 1
    assert float(np.dot(adj[0], n_out[0])) >= -1e-9  # inward normal component damped/reversed
    assert adj[0, 0] > 0.5  # tangential streamwise slip preserved

    # Segment marching directly into the wing keeps root fixed, preserves exact length, and clears wall.
    xyz = np.array([[[1.3, 0.0, 0.48]], [[1.8, 0.0, 0.48]], [[2.3, 0.0, 0.48]]])
    v_grid = np.broadcast_to([0.97, 0.0, 0.24], (2, 1, 3)).copy()
    lengths = np.full((2, 1), 0.5)
    target, t_hits = line_target_with_wall_avoidance(xyz, v_grid, lengths, wall_data, clearance=0.05)
    assert t_hits > 0
    np.testing.assert_array_equal(target[0], xyz[0])
    np.testing.assert_allclose(np.linalg.norm(np.diff(target, axis=0), axis=2), lengths, atol=1e-12)
    _, sd_after, _, _ = closest_wall_surface(target[1:].reshape(-1, 3), *wall_data, margin=0.05)
    assert np.all(sd_after >= 0.049)


def test_filament_tandem_16deg_converges_without_wall_or_self_intersection():
    from tools.concept_sweep import configuration_meshes

    tandem = dict(configuration_meshes(engineering=True))["tandem"]
    res = solve_filament_free_wake(
        tandem, 16., relaxation=0.5, iterations=20, initial_alpha=0.0,
        stop_at_engineering=True, intersection_guard=True,
    )
    assert res["status"] == "completed"
    assert res["converged"] is True
    assert res["history"][-1]["wall_avoidance_hits"] > 0
    assert res["history"][-2]["backtracking_factor"] >= 0.125


def test_unguarded_wall_penetration_cannot_report_l1_converged():
    """Even with intersection_guard=False, a final wake piercing a wing must fail contacts & L1."""
    from panel.p1_steady_free_wake import solve_steady_free_wake

    w = make_wing(chord_panels=4, span_panels=6, wake_length=4.0, wake_panels=3)
    tandem = combine_wings([w, w], origins=[(0.0, 0.0, 0.0), (1.7, 0.0, 0.02)])

    fil = solve_filament_free_wake(
        tandem, 0.0, iterations=6, stop_at_engineering=True,
        intersection_guard=False, wall_clearance=0.0,
    )
    assert fil["converged"] is False
    assert fil["engineering_converged"] is False
    assert fil["history"][-1]["engineering_checks"]["contacts"] is False
    assert fil["history"][-1]["contact_check_status"] == "failed"
    assert fil["history"][-1]["final_geometry_contacts"]["pre_existing"] > 0

    sh = solve_steady_free_wake(
        tandem, 0.0, iterations=6, stop_at_engineering=True,
        intersection_guard=False, core_radius=0.035,
    )
    assert sh["converged"] is False
    assert sh["engineering_converged"] is False
    assert sh["history"][-1]["engineering_checks"]["contacts"] is False
    assert sh["history"][-1]["contact_check_status"] == "failed"
    assert sh["history"][-1]["final_geometry_contacts"]["pre_existing"] > 0


def test_hybrid_obstacle_adaptive_helmholtz_and_tandem():
    """Opt-in hybrid near-P1/far-filament mode preserves Helmholtz CL and converges tandem 16deg."""
    from tools.concept_sweep import configuration_meshes

    w = make_wing(chord_panels=4, span_panels=6, span=4.0, chord=1.0, wake_panels=5, wake_length=4.0)
    wing = combine_wings([w], names=["wing"])
    r_full = solve_filament_free_wake(
        wing, 8.0, iterations=0, near_wake_mode="full_sheet", compute_l2_diagnostics=False
    )
    r_hyb = solve_filament_free_wake(
        wing, 8.0, iterations=0, near_wake_mode="fixed_rows", near_wake_rows=2, compute_l2_diagnostics=False
    )
    rel_cl = abs(r_hyb["state"]["CL"] - r_full["state"]["CL"]) / abs(r_full["state"]["CL"])
    assert rel_cl < 0.005, f"Helmholtz split CL mismatch {rel_cl:.4%}"

    from panel.p1_filament_free_wake import segment_cores

    rc_base = segment_cores(np.array([0.035, 0.035]), 0.04, np.array([1.0, 2.0]), strength=np.array([0.2, 0.2]), squire_diffusion=0.0)
    rc_sq = segment_cores(np.array([0.035, 0.035]), 0.04, np.array([1.0, 2.0]), strength=np.array([0.2, 0.2]), squire_diffusion=0.08)
    assert np.all(rc_sq > rc_base) and rc_sq[1] > rc_sq[0]

    tandem = dict(configuration_meshes(engineering=True))["tandem"]
    res = solve_filament_free_wake(
        tandem, 16.0, relaxation=0.5, iterations=20, initial_alpha=0.0,
        stop_at_engineering=True, intersection_guard=True,
        near_wake_mode="obstacle_adaptive", near_wake_rows=1, squire_diffusion=0.0,
    )
    assert res["status"] == "completed"
    assert res["converged"] is True


def test_hybrid_split_is_not_reused_between_angles(monkeypatch):
    import panel.p1_filament_free_wake as fw

    wing = combine_wings([make_wing(chord_panels=3, span_panels=4, wake_panels=3)])
    angles = []

    def detect(mesh, group, attached_mask, alpha_deg, clearance):
        angles.append(alpha_deg)
        return alpha_deg > 0.0, None

    monkeypatch.setattr(fw, "_detect_downstream_obstacle_gap", detect)
    kwargs = dict(iterations=0, near_wake_mode="obstacle_adaptive", compute_l2_diagnostics=False)
    cold = solve_filament_free_wake(wing, -5.0, **kwargs)
    warm = solve_filament_free_wake(wing, 20.0, static_operators=cold["static_operators"], **kwargs)
    name = wing.groups[0].name
    assert angles == [-5.0, 20.0]
    assert cold["near_wake_split"] == {name: 3}
    assert warm["near_wake_split"] == {name: 1}


def test_hybrid_with_zero_steering_clearance_still_rejects_far_strand_crossing():
    w = make_wing(chord_panels=3, span_panels=4, wake_length=4.0, wake_panels=4)
    tandem = combine_wings([w, w], origins=[(0.0, 0.0, 0.0), (2.4, 0.0, 0.02)])
    result = solve_filament_free_wake(
        tandem, 0.0, iterations=0, near_wake_mode="fixed_rows", near_wake_rows=1,
        warm_start=True, wall_clearance=0.0, intersection_guard=True, compute_l2_diagnostics=False,
    )
    h = result["history"][-1]
    assert h["wall_avoidance_hits"] == 0
    assert h["final_geometry_reason"] == "wall"
    assert any(v["kind"] == "strand_wall_crossing" for v in h["final_geometry_contacts"]["violations"])


def test_w1_strands_collar_bifurcation_and_uhlman_cp():
    """Track 2 w1_strands freezes the 1-row W1 collar, advects independent strands past a coplanar wing, and recovers Uhlman Cp."""
    from panel.p1_filament_free_wake import structured_wake
    from panel.p1_wake_collision_w1 import prepare_w1_fixed_wake
    from tools.web.wake_display import extract_wake_display_overlay

    w_front = make_wing(chord_panels=4, span_panels=6, span=3.2, chord=0.8, wake_panels=5, wake_length=3.6)
    w_rear = make_wing(chord_panels=4, span_panels=6, span=4.0, chord=1.0, wake_panels=5, wake_length=3.6)
    # Coplanar tandem (z_rear = 0.04): front wake impinges directly into rear leading edge at alpha=6 deg.
    tandem_raw = combine_wings([w_front, w_rear], origins=[(0.0, 0.0, 0.0), (1.35, 0.0, 0.04)], names=["canard", "main"])
    tandem_w1 = prepare_w1_fixed_wake(tandem_raw)
    collar_r0_r1 = [g.wake_xyz[structured_wake(g)[:2]].copy() for g in tandem_w1.groups]

    res = solve_filament_free_wake(
        tandem_w1,
        6.0,
        near_wake_mode="w1_strands",
        iterations=12,
        relaxation=0.5,
        stop_at_engineering=True,
        intersection_guard=True,
        compute_l2_diagnostics=False,
    )
    assert res["status"] == "completed"
    assert res["converged"] is True
    assert res["near_wake_split"] == {"canard": 1, "main": 1}

    # 1. Exact 1-row W1 collar coordinates [row 0, row 1] are strictly preserved across all iterations.
    for g_out, ref_01 in zip(res["mesh"].groups, collar_r0_r1, strict=True):
        gr_out = structured_wake(g_out)
        np.testing.assert_allclose(g_out.wake_xyz[gr_out[:2]], ref_01, atol=1e-13, rtol=0.0)

    # 2. Uhlman rotational Bernoulli pressure jump is active, finite, and y-mirror symmetric.
    dcp_uhl = np.asarray(res["state"]["uhlman_dcp"], dtype=np.float64)
    assert np.all(np.isfinite(dcp_uhl))
    assert float(res["state"]["uhlman_dcp_max"]) > 1e-4
    ctrs = res["mesh"].xyz[res["mesh"].faces].mean(axis=1)
    for idx_pos in np.flatnonzero(ctrs[:, 1] > 1e-4):
        p_mir = ctrs[idx_pos] * np.array([1.0, -1.0, 1.0])
        idx_neg = int(np.argmin(np.linalg.norm(ctrs - p_mir, axis=1)))
        assert abs(dcp_uhl[idx_pos] - dcp_uhl[idx_neg]) < 1e-10

    # 3. Web wake overlay emits ONLY the 1-row collar as surface triangles and downstream strands as 1D polylines.
    ov = extract_wake_display_overlay(res["mesh"], is_fixed=False)
    expected_collar_tris = sum(2 * (structured_wake(g).shape[1] - 1) for g in res["mesh"].groups)
    assert len(ov["wake_faces"]) == expected_collar_tris
    assert len(ov["wake_strands"]) == sum(structured_wake(g).shape[1] for g in res["mesh"].groups)

    # 4. True over/under topological bifurcation across a downstream V-tail (inboard strands pass OVER, outboard pass UNDER).
    rx = w_rear.xyz.copy()
    rx[:, 2] += 0.18 * np.abs(rx[:, 1])
    rwx = w_rear.wake_xyz.copy()
    rwx[:, 2] += 0.18 * np.abs(rwx[:, 1])
    w_vtail = replace(w_rear, xyz=rx, wake_xyz=rwx)
    vtail_w1 = prepare_w1_fixed_wake(
        combine_wings([w_front, w_vtail], origins=[(0.0, 0.0, 0.0), (1.35, 0.0, -0.08)], names=["canard", "vtail"])
    )
    res_v = solve_filament_free_wake(
        vtail_w1,
        4.0,
        near_wake_mode="w1_strands",
        iterations=14,
        relaxation=0.5,
        stop_at_engineering=True,
        intersection_guard=True,
        compute_l2_diagnostics=False,
    )
    assert res_v["converged"] is True
    g_can = res_v["mesh"].groups[0]
    wx_can = g_can.wake_xyz[structured_wake(g_can)]
    dz_v = wx_can[3, :, 2] - (-0.08 + 0.18 * np.abs(wx_can[3, :, 1]))
    assert dz_v[1] < -0.06 and dz_v[2] > 0.06
    assert dz_v[5] < -0.06 and dz_v[4] > 0.06



