"""Stage 1 verification for the OpenVSP/VSPAERO-style momentum actuator disk."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from panel.actuator_disk import ActuatorDisk, evaluate_disk_field, expand_disks
from panel.automatic_wake import candidate_mesh
from panel.p1_galerkin_wall import assemble_galerkin_multi
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import FixedWakePolarSolver, solve_multi
from panel.p1_solve_torch import solve_multi_torch
from panel.p1_symmetry import mirror_faces


def _make_symmetric_wing(chord_panels=4, span_panels=8, span=4.0, chord=1.0, camber=0.0):
    wing = make_wing(
        chord_panels=chord_panels, span_panels=span_panels,
        span=span, chord=chord, camber=camber,
        wake_panels=1, wake_length=12.0,
    )
    return candidate_mesh(
        wing.xyz, mirror_faces(wing.xyz, wing.faces),
        reference_area=wing.reference_area, reference_chord=wing.chord,
        wake_chords=12.0, wake_panels=1, symmetry=True,
    )


def test_zero_thrust_and_torque_exact_identity():
    mesh = _make_symmetric_wing()
    base = solve_multi(mesh, 5.0, kutta="pressure", symmetry=True)
    disk = ActuatorDisk(center=(-0.3, 0.8, 0.0), diameter=0.7, CT=0.0, CP=0.0, J=0.8)
    with_zero = solve_multi(mesh, 5.0, kutta="pressure", symmetry=True, disks=[disk])
    assert abs(with_zero["CL"] - base["CL"]) < 1e-13
    assert abs(with_zero["CD_pressure"] - base["CD_pressure"]) < 1e-13
    assert abs(with_zero["CM_y"] - base["CM_y"]) < 1e-13
    assert np.max(np.abs(with_zero["cp"] - base["cp"])) < 1e-13
    assert np.max(np.abs(with_zero["gamma"] - base["gamma"])) < 1e-13
    assert with_zero["propulsion"]["n_physical_disks"] == 2
    assert abs(with_zero["propulsion"]["CL_prop"]) < 1e-15
    assert abs(with_zero["propulsion"]["CD_prop"]) < 1e-15


@pytest.mark.parametrize("symmetry", [False, True])
@pytest.mark.parametrize("kutta", ["pressure", "potential_jump"])
def test_constant_velocity_field_exact_algebraic_identity(symmetry, kutta):
    """Injecting uniform V0 = U(a2) - U(a1) must reproduce freestream U(a2) identically."""
    mesh = _make_symmetric_wing(chord_panels=4, span_panels=6, span=4.0, chord=1.0)
    ops = assemble_galerkin_multi(mesh, symmetry=symmetry)
    a1, a2 = 2.0, 6.0
    u1 = torch.tensor([math.cos(math.radians(a1)), 0.0, math.sin(math.radians(a1))], dtype=torch.float64)
    u2 = torch.tensor([math.cos(math.radians(a2)), 0.0, math.sin(math.radians(a2))], dtype=torch.float64)
    v0 = (u2 - u1)[None, :].expand(len(mesh.faces), 3)
    dcp0 = torch.zeros(len(mesh.faces), dtype=torch.float64)

    ref = solve_multi_torch(mesh, a2, kutta=kutta, operators=ops)
    got = solve_multi_torch(mesh, a1, kutta=kutta, operators=ops, disk_field=(v0, dcp0))

    # Cp and wall force vectors (in global axes) must match U(a2) to solver stopping precision.
    tol = 1e-8 if kutta == "pressure" else 1e-10
    assert float((got["cp"] - ref["cp"]).abs().max()) < tol
    assert float((got["gamma"] - ref["gamma"]).abs().max()) < tol
    assert np.allclose(got["force"], ref["force"], atol=tol, rtol=tol)


@pytest.mark.parametrize("loading", ["conway_elliptic", "uniform"])
@pytest.mark.parametrize("hub_ratio", [0.0, 0.2])
def test_thrust_and_torque_integral_conservation(loading, hub_ratio):
    D = 0.8
    disk = ActuatorDisk(
        center=(0.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0),
        diameter=D, hub_diameter=hub_ratio * D,
        CT=0.28, CP=0.32, J=0.85, spin=1, loading=loading,
    )
    U = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    # Integrate across a far-downstream cross-section x_a = 4 D.
    x_eval = 4.0 * D
    r_max = 1.3 * disk.radius
    nr, nt = 160, 48
    r_edges = torch.linspace(0.0, r_max, nr + 1, dtype=torch.float64)
    r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])
    dr = r_edges[1:] - r_edges[:-1]
    theta = torch.linspace(0.0, 2.0 * math.pi, nt + 1, dtype=torch.float64)[:-1]
    dth = 2.0 * math.pi / nt
    rr, tt = torch.meshgrid(r_mid, theta, indexing="ij")
    pts = torch.stack((
        torch.full_like(rr, x_eval),
        rr * torch.cos(tt),
        rr * torch.sin(tt),
    ), dim=-1).reshape(-1, 3)

    vel_far, dcp0_far = evaluate_disk_field([disk], pts, U, symmetry=False)
    vel_far = vel_far.reshape(nr, nt, 3)
    dcp0_far = dcp0_far.reshape(nr, nt)
    dA = (r_mid * dr)[:, None] * dth

    # Evaluate also right on the disk plane (x_a = 0) and very far downstream (x_a = 40 D).
    pts_disk = pts.clone()
    pts_disk[:, 0] = 0.0
    vel_disk, _ = evaluate_disk_field([disk], pts_disk, U, symmetry=False)
    w_a_disk = vel_disk.reshape(nr, nt, 3)[:, :, 0]

    pts_inf = pts.clone()
    pts_inf[:, 0] = 40.0 * D
    vel_inf, _ = evaluate_disk_field([disk], pts_inf, U, symmetry=False)
    v_a_inf = vel_inf.reshape(nr, nt, 3)[:, :, 0]

    # 1. Conway (1995) half-speed theorem: v_a(r, 0) == 0.5 * v_a(r, +inf).
    assert float((2.0 * w_a_disk - v_a_inf).abs().max()) < 5e-4

    # 2. Exact thrust conservation via Bernoulli total-pressure jump AND disk-plane flux:
    #    (1/2) int dCp0 dA == int (U_a + w_a) * (2 w_a) dA == T* = 0.5 * Tc * A_disk.
    thrust_target = 0.5 * disk.Tc * disk.area
    thrust_bernoulli = float((0.5 * dcp0_far * dA).sum())
    thrust_disk_flux = float(((1.0 + w_a_disk) * (2.0 * w_a_disk) * dA).sum())
    assert abs(thrust_bernoulli - thrust_target) / thrust_target < 1e-2, (
        f"Bernoulli thrust rel err ({loading}, hub={hub_ratio})"
    )
    assert abs(thrust_disk_flux - thrust_target) / thrust_target < 1e-2, (
        f"Disk-plane thrust rel err ({loading}, hub={hub_ratio})"
    )

    # 3. Exact disk-plane angular momentum conservation: int r * (U_a + w_a) * v_theta dA == Q*.
    e_th_y = -torch.sin(tt)
    e_th_z = torch.cos(tt)
    v_th = vel_far[:, :, 1] * e_th_y + vel_far[:, :, 2] * e_th_z
    torque_flux = float((rr * (1.0 + w_a_disk) * v_th * dA).sum())
    torque_target = 0.5 * disk.Qc * disk.area * disk.radius
    rel_torque = abs(torque_flux - torque_target) / torque_target
    assert rel_torque < 1e-2, f"torque flux rel err={rel_torque:.4f} ({loading}, hub={hub_ratio})"


def test_blown_wing_lift_increase_stagnation_cp_and_swirl_sign():
    mesh = _make_symmetric_wing(chord_panels=6, span_panels=10, span=4.0, chord=1.0)
    base = solve_multi(mesh, 4.0, kutta="pressure", symmetry=True)

    # Each half has just five strips. Check the rotation response on this
    # coarse grid; the size of the increment requires a resolution sweep.
    disk_pos = ActuatorDisk(
        center=(-0.35, 0.80, 0.0), diameter=0.75, hub_diameter=0.12,
        CT=0.35, CP=0.40, J=0.80, spin=1, loading="conway_elliptic",
    )
    disk_neg = ActuatorDisk(
        center=(-0.35, 0.80, 0.0), diameter=0.75, hub_diameter=0.12,
        CT=0.35, CP=0.40, J=0.80, spin=-1, loading="conway_elliptic",
    )
    blown_pos = solve_multi(mesh, 4.0, kutta="pressure", symmetry=True, disks=[disk_pos])
    blown_neg = solve_multi(mesh, 4.0, kutta="pressure", symmetry=True, disks=[disk_neg])

    # Blown wing produces higher airframe lift & stagnation Cp > 1 inside slipstream,
    # with inboard-up rotation (spin=-1) delivering a stronger lift increment.
    assert blown_neg["CL"] > blown_pos["CL"] > base["CL"]
    assert float(blown_pos["cp"].max()) > 1.05

    # Propulsion breakdown reports forward thrust (CD_prop < 0) and separate totals.
    prop = blown_pos["propulsion"]
    assert prop["CD_thrust"] < -0.05
    assert prop["CL_thrust"] > 0.0
    assert abs(prop["CL_total"] - (blown_pos["CL"] + prop["CL_prop"])) < 1e-12
    assert abs(prop["CD_total"] - (blown_pos["CD_pressure"] + prop["CD_prop"])) < 1e-12

    # Swirl sign flips inboard vs outboard upwash on the y > 0 wing:
    # For axis=(1,0,0), spin=+1 gives e_th = (0, 0, +1) on outboard side (y > y_disk) -> higher Gamma outboard,
    # while spin=-1 gives upwash on inboard side (y < y_disk) -> higher Gamma inboard!
    g_pos = np.asarray(blown_pos["group_results"][0]["gamma"])
    g_neg = np.asarray(blown_neg["group_results"][0]["gamma"])
    y_st = np.asarray(blown_pos["group_results"][0]["gamma_y"])[1:-1]
    inboard = (y_st > 0.3) & (y_st < 0.80)
    outboard = (y_st > 0.80) & (y_st < 1.30)
    assert g_neg[inboard].mean() > g_pos[inboard].mean()
    assert g_pos[outboard].mean() > g_neg[outboard].mean()


def test_slipstream_crossing_a_face_is_not_lost_when_centroid_is_outside():
    from panel.actuator_disk import disk_wall_field

    # Part of the face lies in the jet, even though its centroid does not.
    tri = torch.tensor([[[1., .8, 0.], [1., 1.6, 0.], [0., 1.6, 0.]]], dtype=torch.float64)
    u = tri.new_tensor([1., 0., 0.])
    disk = ActuatorDisk(center=(-.3, .8, 0.), diameter=.7, Tc=.6, swirl=False)
    _, point = evaluate_disk_field([disk], tri.mean(1), u)
    v, dp = disk_wall_field([disk], tri, u)
    assert point.item() == 0 and 0 < dp.item() < disk.Tc
    v_rev, dp_rev = disk_wall_field([disk], tri.flip(1), u)
    torch.testing.assert_close(v, v_rev)
    torch.testing.assert_close(dp, dp_rev)


def test_half_mesh_counter_rotating_symmetry_matches_full_mesh():
    mesh = _make_symmetric_wing(chord_panels=4, span_panels=8, span=4.0, chord=1.0)
    disk = ActuatorDisk(
        center=(-0.3, 0.8, 0.02), axis=(1.0, 0.0, -0.03),
        diameter=0.7, hub_diameter=0.1,
        CT=0.30, CP=0.35, J=0.85, spin=1, mirror_spin="counter",
    )
    sym_res = solve_multi(mesh, 5.0, kutta="pressure", symmetry=True, disks=[disk])
    explicit_pair = [d for d, _, _ in expand_disks([disk], symmetry=True)]
    full_res = solve_multi(mesh, 5.0, kutta="pressure", symmetry=False, disks=explicit_pair)

    assert abs(sym_res["CL"] - full_res["CL"]) < 1e-10
    assert abs(sym_res["CD_pressure"] - full_res["CD_pressure"]) < 1e-10
    assert abs(sym_res["CM_y"] - full_res["CM_y"]) < 1e-10
    assert np.max(np.abs(sym_res["cp"] - full_res["cp"])) < 1e-10
    assert abs(sym_res["propulsion"]["CD_prop"] - full_res["propulsion"]["CD_prop"]) < 1e-12


def test_tilted_disk_uses_axial_speed_for_performance_but_freestream_for_thrust_scale():
    from panel.actuator_disk import summarize_propulsion

    disk = ActuatorDisk(center=(0., .8, 0.), axis=(.8, 0., .6), diameter=.5,
                        rpm=3000., vinf=20., CT=.2, CP=.25, dCT_dJ=-.1,
                        cp_curve=((.6, .3), (.8, .25)))
    def point(velocity):
        return summarize_propulsion(
            [disk], torch.tensor([1., 0., 0.]), torch.tensor([0., 0., 1.]), 4., 1.,
            torch.zeros(3), symmetry=True, inflows=[torch.tensor(velocity, dtype=torch.float64)]*2,
        )["disks"][0]

    # Same 16 m/s normal component, different tangential component.
    for velocity in ([1., 0., 0.], [.64, 0., .48]):
        row = point(velocity)
        assert row["J_eff"] == pytest.approx(16. / (50. * .5))
        assert row["CT"] == pytest.approx(.216)
        assert row["CP"] == pytest.approx(.29)
        assert row["Tc"] == pytest.approx(8 * .216 / (math.pi * .8**2))
    with pytest.raises(ValueError, match="axial inflow"):
        point([-1., 0., 0.])


def test_two_way_coupling_senses_wing_blockage_and_upwash():
    mesh = _make_symmetric_wing(chord_panels=6, span_panels=8, span=4.0, chord=1.0, camber=0.02)
    base_kwargs = dict(
        center=(-0.20, 0.80, 0.0), diameter=0.70, hub_diameter=0.10,
        CT=0.25, CP=0.30, J=0.85, spin=-1, dCT_dJ=-0.22, dCP_dJ=-0.18,
    )
    one_way = solve_multi(
        mesh, 6.0, kutta="pressure", symmetry=True,
        disks=[ActuatorDisk(coupling="one_way", **base_kwargs)],
    )
    two_way = solve_multi(
        mesh, 6.0, kutta="pressure", symmetry=True,
        disks=[ActuatorDisk(coupling="two_way", **base_kwargs)],
    )
    p1 = one_way["propulsion"]["disks"][0]
    p2 = two_way["propulsion"]["disks"][0]

    assert two_way["propulsion"]["coupling"] == "two_way"
    assert two_way["propulsion"]["coupling_iterations"] >= 2
    assert two_way["propulsion"]["coupling_residual"] < 1e-4

    # Disk right ahead of a lifting wing experiences stagnation blockage (u_axial_in < u_axial_inf)
    # and lifting upwash (u_inflow[2] > sin(alpha))!
    assert p2["u_axial_in"] < p1["u_axial_in"] - 1e-3
    assert p2["u_inflow"][2] > p1["u_inflow"][2] + 1e-3
    # Lower local J_eff with dCT_dJ < 0 increases effective CT and airframe CL (inboard-up).
    assert p2["J_eff"] < p1["J_eff"]
    assert p2["CT"] > p1["CT"]
    assert two_way["CL"] > one_way["CL"]


def _half_wing():
    wing = make_wing(chord_panels=4, span_panels=8, span=4., chord=1.)
    positive = (wing.xyz[wing.faces, 1] >= -1e-10).all(1)
    return candidate_mesh(wing.xyz, wing.faces[positive], reference_area=4.,
                          reference_chord=1., symmetry=True)


def test_pusher_sheet_trace_matches_independent_analytic_velocity():
    from panel.actuator_disk import exterior_perturbation_velocity
    from panel.p1_analytic_sheet_velocity import AnalyticSheetField

    mesh = _half_wing()
    result = solve_multi(mesh, 5.)
    assert mesh.half_model and len(mesh.groups) == 1
    g = mesh.groups[0]
    gamma = g.gamma_hat @ result["gamma"]
    field = AnalyticSheetField([
        (mesh.xyz, mesh.faces, result["mu"][mesh.dof_face]),
        (g.wake_xyz, g.wake_faces, gamma[g.wake_faces]),
    ], freestream=(0., 0., 0.))
    probes = np.array([[1.3, .72, 0.], [1.3, .72, .17], [1.3, .72, -.17]])
    dz = np.array([0., 0., 1.e-6])
    expected = (field.evaluate_many(probes + dz) + field.evaluate_many(probes - dz)) / 2
    assert expected[0, 2] < 0
    for step in (1.e-4, 1.e-5):
        actual = exterior_perturbation_velocity(mesh, result["mu"], result["gamma"],
                                                probes, step_fraction=step)
        np.testing.assert_allclose(actual, expected, atol=1.e-6)


def test_fixed_disk_outlet_and_convergence_follow_returned_operating_point():
    from panel.neural.exact_bridge import extract_panel_outlet_from_state, panel_state_acceptance

    mesh = _half_wing()
    disk = ActuatorDisk(center=(-.2, .8, 0.), diameter=.7, CT=.25, CP=.3, J=.85,
                        dCT_dJ=-.22, dCP_dJ=-.18)
    out = solve_multi(mesh, 5., disks=[disk])
    assert panel_state_acceptance(out, "fixed")[0]
    assert out["propulsion"]["disks"][0]["CT"] != disk.CT
    for dtype in (torch.float64, torch.float32):
        geom, outlet = extract_panel_outlet_from_state(mesh, out, dtype=dtype)
        assert geom.symmetry_factor.item() == 2.
        torch.testing.assert_close(outlet.cp, 1 - outlet.u_e.square().sum(-1) + geom.disk_dcp0)
    failed = solve_multi(mesh, 5., disks=[disk], coupling_max_iter=1, coupling_relax=.01)
    assert failed["propulsion"]["coupling_converged"] is False
    assert panel_state_acceptance(failed, "fixed")[:2] == (False, "fixed_disk_unconverged")
    with pytest.raises(ValueError, match="incompressible"):
        FixedWakePolarSolver(mesh, mach=.2).solve(5., disks=[disk])
    with pytest.raises(ValueError, match="intersects"):
        solve_multi(mesh, 5., disks=[dict(disk.to_dict(), center=(.45, .8, 0.))])


def test_polar_solver_reuses_factorization_across_alpha_and_thrust():
    mesh = _make_symmetric_wing(chord_panels=4, span_panels=6, span=4.0, chord=1.0)
    polar = FixedWakePolarSolver(mesh, symmetry=True, kutta="pressure")
    d_lo = ActuatorDisk(center=(-0.3, 0.8, 0.0), diameter=0.7, CT=0.15, CP=0.18, J=0.85)
    d_hi = ActuatorDisk(center=(-0.3, 0.8, 0.0), diameter=0.7, CT=0.35, CP=0.40, J=0.85)

    r_lo = polar.solve(4.0, disks=[d_lo])
    r_hi = polar.solve(4.0, disks=[d_hi])
    r_clean = polar.solve(4.0, disks=())

    ref_hi = solve_multi(mesh, 4.0, symmetry=True, kutta="pressure", disks=[d_hi])
    ref_clean = solve_multi(mesh, 4.0, symmetry=True, kutta="pressure")

    assert abs(r_hi["CL"] - ref_hi["CL"]) < 1e-10
    assert abs(r_clean["CL"] - ref_clean["CL"]) < 1e-10
    assert r_hi["CL"] > r_lo["CL"] > r_clean["CL"]
    assert polar.warm_starts >= 1


def test_filament_and_sheet_free_wake_with_actuator_disk():
    from panel.p1_filament_free_wake import solve_filament_free_wake
    from panel.p1_steady_free_wake import solve_steady_free_wake

    wing = make_wing(
        chord_panels=4, span_panels=12, span=4.0, chord=1.0, camber=0.0,
        wake_panels=6, wake_length=4.5,
    )
    mesh = candidate_mesh(
        wing.xyz, mirror_faces(wing.xyz, wing.faces),
        reference_area=wing.reference_area, reference_chord=wing.chord,
        wake_chords=4.5, wake_panels=6, symmetry=True,
    )
    disk_1w = ActuatorDisk(
        center=(-0.30, 0.85, 0.0), diameter=0.70, hub_diameter=0.12,
        CT=0.12, CP=0.12, J=0.85, spin=-1, coupling="one_way",
    )
    disk_2w = ActuatorDisk(
        center=(-0.30, 0.85, 0.0), diameter=0.70, hub_diameter=0.12,
        CT=0.12, CP=0.12, J=0.85, spin=-1, dCT_dJ=-0.20, coupling="two_way",
    )

    fil_clean = solve_filament_free_wake(
        mesh, 5.0, iterations=12, relaxation=0.5, stop_at_engineering=True,
        intersection_guard=True,
    )
    fil_1w = solve_filament_free_wake(
        mesh, 5.0, iterations=24, relaxation=0.4, stop_at_engineering=True,
        intersection_guard=True, disks=[disk_1w],
    )
    fil_2w = solve_filament_free_wake(
        mesh, 5.0, iterations=24, relaxation=0.4, stop_at_engineering=True,
        intersection_guard=True, disks=[disk_2w],
    )
    assert fil_clean["converged"]
    assert fil_1w["converged"]
    assert fil_2w["converged"]
    assert fil_1w["state"]["CL"] > fil_clean["state"]["CL"] + 0.02
    assert fil_2w["state"]["propulsion"]["coupling"] == "two_way"
    assert fil_2w["state"]["propulsion"]["disks"][0]["CT"] > disk_2w.CT
    # Wake behind propeller must deform noticeably due to slipstream swirl/axial jet.
    dz_diff = np.max(np.abs(fil_1w["mesh"].groups[0].wake_xyz[:, 2]
                            - fil_clean["mesh"].groups[0].wake_xyz[:, 2]))
    assert dz_diff > 0.02

    # Sheet free-wake (regularized P1) also converges cleanly with actuator disk.
    sh_1w = solve_steady_free_wake(
        mesh, 5.0, iterations=20, relaxation=0.4, transport="arclength",
        core_radius=0.05, stop_at_engineering=True, intersection_guard=True,
        disks=[disk_1w],
    )
    assert sh_1w["converged"]
    assert sh_1w["state"]["CL"] > fil_clean["state"]["CL"] + 0.02
    assert abs(sh_1w["state"]["CL"] - fil_1w["state"]["CL"]) < 0.01
    assert "propulsion" in sh_1w["state"]


@pytest.mark.parametrize("kutta", ["pressure", "potential_jump"])
def test_actuator_disk_implicit_adjoint_matches_central_differences(kutta):
    from panel.automatic_wake import fixed_candidate_loads
    from panel.face_sensitivity import face_sensitivity

    mesh = _make_symmetric_wing(chord_panels=4, span_panels=8, span=4.0, chord=1.0)
    disk = ActuatorDisk(
        center=(-0.30, 0.85, 0.02), diameter=0.70, hub_diameter=0.12,
        CT=0.15, CP=0.15, J=0.85, spin=-1, coupling="one_way",
    )
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    xyz = torch.tensor(mesh.xyz, dtype=torch.float64, requires_grad=True)
    center = torch.tensor(disk.center, dtype=torch.float64, requires_grad=True)
    diameter = torch.tensor(disk.diameter, dtype=torch.float64, requires_grad=True)
    ct = torch.tensor(disk.CT, dtype=torch.float64, requires_grad=True)
    cp = torch.tensor(disk.CP, dtype=torch.float64, requires_grad=True)

    loads, info = fixed_candidate_loads(
        mesh, xyz, 4.0, kutta=kutta,
        assembly_device=dev, solve_device=dev,
        disks=[disk],
        disk_params={"center": center, "diameter": diameter, "CT": ct, "CP": cp},
    )
    assert info["stationary_verified"]
    # Forward parity with production solve_multi.
    ref = solve_multi(mesh, 4.0, kutta=kutta, symmetry=True, disks=[disk])
    np.testing.assert_allclose(loads.detach().numpy(), [ref["CL"], ref["CD_pressure"]], atol=1e-7)

    # Differentiate objective J = CL + 3 * CD_pressure w.r.t. wall xyz and all disk params.
    obj = loads[0] + 3.0 * loads[1]
    g_xyz, g_center, g_diam, g_ct, g_cp = torch.autograd.grad(
        obj, (xyz, center, diameter, ct, cp)
    )

    def eval_obj(xyz_np, c_val, d_val, ct_val, cp_val):
        with torch.no_grad():
            res, _ = fixed_candidate_loads(
                mesh, torch.tensor(xyz_np, dtype=torch.float64), 4.0, kutta=kutta,
                assembly_device=dev, solve_device=dev,
                disks=[disk],
                disk_params={
                    "center": torch.tensor(c_val, dtype=torch.float64),
                    "diameter": torch.tensor(d_val, dtype=torch.float64),
                    "CT": torch.tensor(ct_val, dtype=torch.float64),
                    "CP": torch.tensor(cp_val, dtype=torch.float64),
                },
            )
            return float((res[0] + 3.0 * res[1]).item())

    # 1. Central-difference check on disk parameters: center[0], center[1], center[2], diameter, CT, CP.
    eps = 1e-5
    for axis_i in range(3):
        c_p = list(disk.center); c_p[axis_i] += eps
        c_m = list(disk.center); c_m[axis_i] -= eps
        fd = (eval_obj(mesh.xyz, c_p, disk.diameter, disk.CT, disk.CP)
              - eval_obj(mesh.xyz, c_m, disk.diameter, disk.CT, disk.CP)) / (2.0 * eps)
        np.testing.assert_allclose(float(g_center[axis_i]), fd, rtol=1e-4, atol=1e-6)

    for name, ad_val, p_args, m_args in (
        ("diameter", float(g_diam),
         (disk.center, disk.diameter + eps, disk.CT, disk.CP),
         (disk.center, disk.diameter - eps, disk.CT, disk.CP)),
        ("CT", float(g_ct),
         (disk.center, disk.diameter, disk.CT + eps, disk.CP),
         (disk.center, disk.diameter, disk.CT - eps, disk.CP)),
        ("CP", float(g_cp),
         (disk.center, disk.diameter, disk.CT, disk.CP + eps),
         (disk.center, disk.diameter, disk.CT, disk.CP - eps)),
    ):
        fd = (eval_obj(mesh.xyz, *p_args) - eval_obj(mesh.xyz, *m_args)) / (2.0 * eps)
        np.testing.assert_allclose(ad_val, fd, rtol=1e-4, atol=1e-6, err_msg=f"grad mismatch for {name}")

    # 2. Directional derivative check on wall geometry inside the propeller slipstream.
    rng = np.random.default_rng(7)
    direction = rng.standard_normal(mesh.xyz.shape)
    direction /= np.linalg.norm(direction)
    ad_dir = float((g_xyz.numpy() * direction).sum())
    fd_dir = (eval_obj(mesh.xyz + eps * direction, disk.center, disk.diameter, disk.CT, disk.CP)
              - eval_obj(mesh.xyz - eps * direction, disk.center, disk.diameter, disk.CT, disk.CP)) / (2.0 * eps)
    np.testing.assert_allclose(ad_dir, fd_dir, rtol=1e-4, atol=1e-6)

    # 3. face_sensitivity entry point matches production loads and returns finite fields.
    fs_loads, fs_fields = face_sensitivity(
        mesh, 4.0, kutta=kutta, device=dev, solve_device=dev, disks=[disk],
    )
    np.testing.assert_allclose(fs_loads, [ref["CL"], ref["CD_pressure"]], atol=1e-7)
    assert np.isfinite(fs_fields["dCL_dn"]).all()
    assert np.isfinite(fs_fields["dCD_dn"]).all()

    # 4. Default two-way disk also works cleanly in face_sensitivity (frozen converged inflows).
    if kutta == "pressure":
        disk_2w = ActuatorDisk(
            center=(-0.30, 0.85, 0.02), diameter=0.70, hub_diameter=0.12,
            CT=0.15, CP=0.15, rpm=3000.0, vinf=30.0, spin=-1, dCT_dJ=-0.22,
        )
        assert disk_2w.coupling == "two_way"
        ref_2w = solve_multi(mesh, 4.0, kutta="pressure", symmetry=True, disks=[disk_2w])
        fs_2w, _ = face_sensitivity(
            mesh, 4.0, kutta="pressure", device=dev, solve_device=dev, disks=[disk_2w],
        )
        np.testing.assert_allclose(fs_2w, [ref_2w["CL"], ref_2w["CD_pressure"]], atol=1e-6)


def test_full_span_mesh_mirrors_disk_by_default_and_is_idempotent():
    mesh = _make_symmetric_wing(chord_panels=4, span_panels=8, span=4.0, chord=1.0)
    disk = ActuatorDisk(
        center=(-0.30, 0.85, 0.0), diameter=0.70, hub_diameter=0.14,
        CT=0.20, CP=0.22, rpm=3000.0, vinf=30.0, spin=-1, dCT_dJ=-0.22,
    )
    assert disk.coupling == "two_way"
    assert disk.mirror_spin == "counter"
    assert disk.J == pytest.approx(60.0 * 30.0 / (3000.0 * 0.70))

    # Full-span solve (symmetry=False, e.g. GRASS/CAD mirrored wing) MUST still mirror the disk.
    full_res = solve_multi(mesh, 4.0, kutta="pressure", symmetry=False, disks=[disk])
    sym_res = solve_multi(mesh, 4.0, kutta="pressure", symmetry=True, disks=[disk])
    assert full_res["propulsion"]["n_physical_disks"] == 2
    assert abs(full_res["CL"] - sym_res["CL"]) < 1e-10
    assert np.max(np.abs(full_res["cp"] - sym_res["cp"])) < 1e-10

    # expand_disks is strictly idempotent.
    once = [d for d, _, _ in expand_disks([disk], symmetry=False)]
    twice = [d for d, _, _ in expand_disks(once, symmetry=False)]
    assert len(once) == 2 and len(twice) == 2

    # Half-domain symmetry=True refuses asymmetric off-centerline mirror_spin='none'.
    asym = ActuatorDisk(center=(-0.30, 0.85, 0.0), diameter=0.70, Tc=0.5, mirror_spin="none", swirl=False)
    with pytest.raises(ValueError, match="mirror_spin='none'"):
        expand_disks([asym], symmetry=True)


def test_zero_swirl_ducted_jet_mode():
    mesh = _make_symmetric_wing(chord_panels=4, span_panels=8, span=4.0, chord=1.0)
    jet_neg = ActuatorDisk(
        name="duct_neg", center=(-0.30, 0.85, 0.0), diameter=0.65, hub_diameter=0.12,
        Tc=0.70, swirl=False, spin=-1,
    )
    jet_pos = ActuatorDisk(
        name="duct_pos", center=(-0.30, 0.85, 0.0), diameter=0.65, hub_diameter=0.12,
        Tc=0.70, swirl=False, spin=+1,
    )
    # Direct field check: zero tangential swirl everywhere downstream.
    pts = torch.tensor([[0.5, 0.85 + 0.18, 0.0], [0.5, 0.85 - 0.18, 0.0], [0.5, 0.85, 0.18]], dtype=torch.float64)
    U = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    vel, dcp0 = evaluate_disk_field([jet_neg], pts, U, symmetry=False)
    assert float(vel[:, 0].min()) > 0.10
    assert float(dcp0.min()) > 0.20
    # Tangential velocity at (y_disk +/- r, z=0) is pure v_z; at (y_disk, z=r) is pure v_y (except mirror radial).
    assert abs(float(vel[0, 2])) < 1e-14
    assert abs(float(vel[1, 2])) < 1e-14

    base = solve_multi(mesh, 4.0, kutta="pressure", symmetry=True)
    r_neg = solve_multi(mesh, 4.0, kutta="pressure", symmetry=True, disks=[jet_neg])
    r_pos = solve_multi(mesh, 4.0, kutta="pressure", symmetry=True, disks=[jet_pos])
    assert r_neg["CL"] > base["CL"] + 0.010
    assert abs(r_neg["CL"] - r_pos["CL"]) < 1e-13
    assert np.max(np.abs(r_neg["cp"] - r_pos["cp"])) < 1e-13
    assert r_neg["propulsion"]["disks"][0]["swirl"] is False
    assert r_neg["propulsion"]["disks"][0]["torque"] == 0.0
    assert r_neg["propulsion"]["CD_prop"] < -0.05


def test_web_solve_runner_cli_with_disks_and_sensitivity(tmp_path):
    import json
    from tools.web.solve_runner import main as runner_main

    mesh = _make_symmetric_wing(chord_panels=4, span_panels=8, span=4.0, chord=1.0)
    surf_path = tmp_path / "surface.json"
    surf_path.write_text(json.dumps(dict(
        schema="dpanel.full_wall.v1",
        coordinates=mesh.xyz.tolist(),
        faces=mesh.faces.tolist(),
        reference_area=float(mesh.reference_area),
        reference_chord=float(mesh.reference_chord),
        moment_reference=mesh.reference_point.tolist(),
        symmetry=True,
    )), encoding="utf-8")

    disk_spec = [ActuatorDisk(
        name="tractor_0", center=(-0.30, 0.85, 0.0), diameter=0.70, hub_diameter=0.14,
        CT=0.20, CP=0.22, J=0.85, spin=-1, coupling="one_way",
    ).to_dict()]

    out_dir = tmp_path / "out_fixed"
    rc = runner_main([
        "--surface", str(surf_path),
        "--out", str(out_dir),
        "--wake", "fixed",
        "--alpha", "4.0",
        "--sensitivity",
        "--disks", json.dumps(disk_spec),
    ])
    assert rc == 0
    res = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert "propulsion" in res
    assert res["propulsion"]["n_disks"] == 1
    assert res["propulsion"]["n_physical_disks"] == 2
    assert res["propulsion"]["CD_prop"] < -0.05
    assert "disks" in res["field"] and len(res["field"]["disks"]) == 2
    assert "dCL_dn" in res["field"] and len(res["field"]["dCL_dn"]) == len(mesh.faces)

    # Also test polar sweep with two-way disk via solve_runner.
    disk_2w = [dict(disk_spec[0], coupling="two_way", dCT_dJ=-0.20)]
    out_polar = tmp_path / "out_polar"
    rc2 = runner_main([
        "--surface", str(surf_path),
        "--out", str(out_polar),
        "--wake", "fixed",
        "--alphas", "0.0", "4.0",
        "--fields",
        "--disks", json.dumps(disk_2w),
    ])
    assert rc2 == 0
    res_p = json.loads((out_polar / "result.json").read_text(encoding="utf-8"))
    assert res_p["mode"] == "fixed_polar"
    assert len(res_p["polar"]) == 2
    assert res_p["polar"][1]["propulsion"]["coupling"] == "two_way"


def test_hybrid_cuda_assembly_cpu_solve_disk_offloads_weak_source_rhs():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from panel.p1_galerkin_wall import assemble_galerkin_multi

    mesh = _make_symmetric_wing(chord_panels=4, span_panels=8, span=4.0, chord=1.0)
    disk = ActuatorDisk(
        name="tractor_hybrid", center=(-0.30, 0.85, 0.0), diameter=0.70, hub_diameter=0.14,
        CT=0.20, CP=0.22, J=0.85, spin=-1, coupling="one_way",
    )
    ops_cpu = assemble_galerkin_multi(mesh, order=3, assembly_device="cpu")
    res_cpu = solve_multi(mesh, 4.0, kutta="pressure", operators=ops_cpu, device="cpu", disks=[disk])

    ops_cuda = assemble_galerkin_multi(mesh, order=3, assembly_device="cuda")
    res_hybrid = solve_multi(mesh, 4.0, kutta="pressure", operators=ops_cuda, device="cpu", disks=[disk])

    dstatic_cpu = ops_cuda["_device_static"]["cpu"]
    assert dstatic_cpu["_disk_quad"]["device"].startswith("cuda")
    assert res_hybrid["CL"] == pytest.approx(res_cpu["CL"], rel=0.0, abs=1e-10)
    assert res_hybrid["CD_pressure"] == pytest.approx(res_cpu["CD_pressure"], rel=0.0, abs=1e-10)
    assert res_hybrid["CM_y"] == pytest.approx(res_cpu["CM_y"], rel=0.0, abs=1e-10)
    assert res_hybrid["propulsion"]["CD_prop"] == pytest.approx(res_cpu["propulsion"]["CD_prop"], rel=0.0, abs=1e-10)


def test_symmetry_compatibility_guard_and_full_domain_fallback():
    """Verify swirl, centerline, yawed, and asymmetric-thrust symmetry rules."""
    from panel.p1_filament_free_wake import solve_filament_free_wake

    mesh = _make_symmetric_wing(chord_panels=4, span_panels=8, span=4.0, chord=1.0)
    common = dict(diameter=0.7, hub_diameter=0.1, CT=0.30, CP=0.35, J=0.85, coupling="one_way")

    # 1. Counter-rotating off-centerline pair: compatible with explicit symmetry=True
    #    and strictly idempotent when passed back already expanded.
    d_counter = ActuatorDisk(center=(-0.3, 0.8, 0.02), axis=(1.0, 0.0, -0.03), mirror_spin="counter", **common)
    expanded_counter = [d for d, _, _ in expand_disks([d_counter], symmetry=True)]
    assert len(expand_disks(expanded_counter, symmetry=True)) == 2
    r_full = solve_multi(mesh, 5.0, symmetry=False, disks=[d_counter])
    r_half = solve_multi(mesh, 5.0, symmetry=True, disks=[d_counter])
    assert r_half["symmetry"] is True
    assert abs(r_half["CL"] - r_full["CL"]) < 1e-10
    assert np.max(np.abs(r_half["cp"] - r_full["cp"])) < 1e-10

    # 2. Centerline zero-swirl (ducted/jet) with axis_y == 0: compatible with symmetry=True.
    d_center_jet = ActuatorDisk(
        center=(-0.3, 0.0, 0.02), axis=(1.0, 0.0, -0.03),
        diameter=0.7, hub_diameter=0.1, Tc=0.5, swirl=False, coupling="one_way",
    )
    r_cj_full = solve_multi(mesh, 5.0, symmetry=False, disks=[d_center_jet])
    r_cj_half = solve_multi(mesh, 5.0, symmetry=True, disks=[d_center_jet])
    assert r_cj_half["symmetry"] is True
    assert abs(r_cj_half["CL"] - r_cj_full["CL"]) < 1e-10
    assert np.max(np.abs(r_cj_half["cp"] - r_cj_full["cp"])) < 1e-10

    # 3. Incompatible configurations MUST be rejected under explicit symmetry=True,
    #    and automatically fall back to full-domain solve under default symmetry=None.
    incompatible = [
        ("co_rotating", [ActuatorDisk(center=(-0.3, 0.8, 0.02), axis=(1.0, 0.0, -0.03), mirror_spin="co", **common)]),
        ("centerline_swirl", [ActuatorDisk(center=(-0.3, 0.0, 0.02), axis=(1.0, 0.0, -0.03), mirror_spin="counter", **common)]),
        ("yawed_centerline", [ActuatorDisk(center=(-0.3, 0.0, 0.02), axis=(1.0, 0.12, 0.0), diameter=0.7, Tc=0.4, swirl=False, coupling="one_way")]),
        ("asymmetric_thrust", [
            ActuatorDisk(name="p_right", center=(-0.3, 0.8, 0.0), diameter=0.7, Tc=0.5, swirl=False, mirror_spin="none", coupling="one_way"),
            ActuatorDisk(name="p_left", center=(-0.3, -0.8, 0.0), diameter=0.7, Tc=0.2, swirl=False, mirror_spin="none", coupling="one_way"),
        ]),
    ]
    for label, disk_list in incompatible:
        with pytest.raises(ValueError, match="symmetry=True"):
            solve_multi(mesh, 5.0, symmetry=True, disks=disk_list)
        ref = solve_multi(mesh, 5.0, symmetry=False, disks=disk_list)
        auto = solve_multi(mesh, 5.0, disks=disk_list)
        assert auto["symmetry"] is False, label
        assert abs(auto["CL"] - ref["CL"]) < 1e-12, label
        assert abs(auto["CD_pressure"] - ref["CD_pressure"]) < 1e-12, label
        assert abs(auto["CM_y"] - ref["CM_y"]) < 1e-12, label
        assert np.max(np.abs(auto["cp"] - ref["cp"])) < 1e-12, label

    # 4. FixedWakePolarSolver and filament free wake also fall back cleanly on asymmetric swirl.
    d_co = incompatible[0][1]
    with pytest.raises(ValueError, match="symmetry=True"):
        FixedWakePolarSolver(mesh, symmetry=True, disks=d_co)
    polar = FixedWakePolarSolver(mesh, disks=d_co)
    r_polar = polar.solve(5.0)
    r_co_ref = solve_multi(mesh, 5.0, symmetry=False, disks=d_co)
    assert r_polar["symmetry"] is False
    assert abs(r_polar["CL"] - r_co_ref["CL"]) < 1e-10
    assert np.max(np.abs(r_polar["cp"] - r_co_ref["cp"])) < 1e-10

    w_fw = make_wing(chord_panels=3, span_panels=6, wake_panels=3, wake_length=3.0)
    m_sym = candidate_mesh(w_fw.xyz, mirror_faces(w_fw.xyz, w_fw.faces),
                           reference_area=w_fw.reference_area, reference_chord=w_fw.chord,
                           wake_chords=3.0, wake_panels=3, symmetry=True)
    m_full = candidate_mesh(w_fw.xyz, mirror_faces(w_fw.xyz, w_fw.faces),
                            reference_area=w_fw.reference_area, reference_chord=w_fw.chord,
                            wake_chords=3.0, wake_panels=3, symmetry=False)
    fw_auto = solve_filament_free_wake(m_sym, 4.0, iterations=2, relaxation=0.4, disks=d_co)
    fw_ref = solve_filament_free_wake(m_full, 4.0, iterations=2, relaxation=0.4, disks=d_co)
    assert fw_auto["state"]["symmetry"] is False
    assert abs(fw_auto["state"]["CL"] - fw_ref["state"]["CL"]) < 1e-10
    assert np.max(np.abs(fw_auto["state"]["cp"] - fw_ref["state"]["cp"])) < 1e-10


def test_wakeless_closed_body_differentiable_branch_includes_actuator_disks():
    """Closed bodies without wakes must couple actuator disks in fixed_candidate_loads and autograd."""
    from panel.automatic_wake import fixed_candidate_loads
    from panel.face_sensitivity import face_sensitivity
    from panel.run_p1_closed import icosphere

    xyz, faces = icosphere(level=1, radius=1.0)
    body = candidate_mesh(xyz, faces, reference_area=math.pi, reference_chord=2.0, symmetry=False)
    assert not body.groups

    # 1. Zero thrust matches unpowered closed-body solve.
    d_zero = ActuatorDisk(center=(-1.5, 0.0, 0.4), diameter=2.0, Tc=0.0, swirl=False, coupling="one_way")
    fwd_zero = solve_multi(body, 0.0, disks=[d_zero])
    diff_zero, info_zero = fixed_candidate_loads(body, torch.as_tensor(xyz, dtype=torch.float64), 0.0, disks=[d_zero])
    assert info_zero["kutta"] == "none"
    np.testing.assert_allclose(diff_zero.detach().numpy(), [fwd_zero["CL"], fwd_zero["CD_pressure"]], atol=1e-12)

    # 2. Offset thrusted disk matches solve_multi forward loads and central-difference gradients.
    prop = ActuatorDisk(center=(-1.5, 0.0, 0.4), diameter=2.0, Tc=1.0, swirl=False, coupling="one_way")
    fwd = solve_multi(body, 0.0, disks=[prop])
    xyz_t = torch.tensor(xyz, dtype=torch.float64, requires_grad=True)
    tc_t = torch.tensor(prop.Tc, dtype=torch.float64, requires_grad=True)
    center_t = torch.tensor(prop.center, dtype=torch.float64, requires_grad=True)
    loads, _ = fixed_candidate_loads(
        body, xyz_t, 0.0, disks=[prop],
        disk_params={"Tc": tc_t, "center": center_t},
    )
    np.testing.assert_allclose(loads.detach().numpy(), [fwd["CL"], fwd["CD_pressure"]], atol=1e-11)
    assert abs(float(loads[0].detach())) > 0.25 and abs(float(loads[1].detach())) > 0.10

    obj = loads[0] + 2.0 * loads[1]
    g_xyz, g_tc, g_center = torch.autograd.grad(obj, (xyz_t, tc_t, center_t))

    def eval_obj(x_np, tc_val, c_val):
        with torch.no_grad():
            res, _ = fixed_candidate_loads(
                body, torch.tensor(x_np, dtype=torch.float64), 0.0, disks=[prop],
                disk_params={
                    "Tc": torch.tensor(tc_val, dtype=torch.float64),
                    "center": torch.tensor(c_val, dtype=torch.float64),
                },
            )
            return float((res[0] + 2.0 * res[1]).item())

    eps = 1e-5
    fd_tc = (eval_obj(xyz, prop.Tc + eps, prop.center) - eval_obj(xyz, prop.Tc - eps, prop.center)) / (2.0 * eps)
    np.testing.assert_allclose(float(g_tc), fd_tc, rtol=1e-5, atol=1e-7)
    for ax in range(3):
        cp = list(prop.center); cp[ax] += eps
        cm = list(prop.center); cm[ax] -= eps
        fd_c = (eval_obj(xyz, prop.Tc, cp) - eval_obj(xyz, prop.Tc, cm)) / (2.0 * eps)
        np.testing.assert_allclose(float(g_center[ax]), fd_c, rtol=1e-5, atol=1e-7)

    rng = np.random.default_rng(11)
    direction = rng.standard_normal(xyz.shape)
    direction /= np.linalg.norm(direction)
    ad_dir = float((g_xyz.numpy() * direction).sum())
    fd_dir = (eval_obj(xyz + eps * direction, prop.Tc, prop.center)
              - eval_obj(xyz - eps * direction, prop.Tc, prop.center)) / (2.0 * eps)
    np.testing.assert_allclose(ad_dir, fd_dir, rtol=1e-5, atol=1e-7)

    # 3. face_sensitivity on powered closed body also matches forward loads.
    fs_loads, fs_fields = face_sensitivity(body, 0.0, disks=[prop])
    np.testing.assert_allclose(fs_loads, [fwd["CL"], fwd["CD_pressure"]], atol=1e-11)
    assert np.isfinite(fs_fields["dCL_dn"]).all()


def test_conway1995_solenoidal_irrotational_symmetry_and_hub_grad():
    """Verify exact Conway (1995) div(v)=0, exterior curl(v)=0, radial symmetry, and hub_diameter AD."""
    U = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    sample_pts = [
        [-0.8, 0.3, 0.1], [-0.2, 0.7, 0.2], [-0.5, 1.5, 0.0],
        [0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 1.5, 0.0],
        [0.25, 0.0, 0.0], [0.25, 0.2, 0.0], [0.25, 0.5, 0.0],
        [0.25, 0.8, 0.0], [0.25, 1.5, 0.0], [0.25, 2.0, 0.0],
        [6.0, 0.5, 0.2], [12.0, 4.0, 1.0],
    ]
    for loading in ("conway_elliptic", "uniform"):
        for hub_ratio in (0.0, 0.2, 0.3):
            for swirl in (False, True):
                d = ActuatorDisk(
                    diameter=2.0, hub_diameter=2.0 * hub_ratio,
                    CT=0.28, CP=0.32, J=0.85, spin=1, swirl=swirl,
                    loading=loading, coupling="one_way",
                )
                pts = torch.tensor(sample_pts, dtype=torch.float64, requires_grad=True)
                vel, _ = evaluate_disk_field([d], pts, U, symmetry=False)
                assert torch.isfinite(vel).all()
                jac = torch.stack([
                    torch.autograd.grad(vel[:, c].sum(), pts, retain_graph=True)[0]
                    for c in range(3)
                ], dim=1)
                assert torch.isfinite(jac).all()
                div = jac[:, 0, 0] + jac[:, 1, 1] + jac[:, 2, 2]
                assert float(div.abs().max()) < 1e-12, (
                    f"non-zero divergence {float(div.abs().max()):.2e} ({loading}, hr={hub_ratio}, swirl={swirl})"
                )
                if not swirl:
                    curl = torch.stack((
                        jac[:, 2, 1] - jac[:, 1, 2],
                        jac[:, 0, 2] - jac[:, 2, 0],
                        jac[:, 1, 0] - jac[:, 0, 1],
                    ), dim=-1)
                    r = torch.sqrt(pts[:, 1] ** 2 + pts[:, 2] ** 2)
                    outside = (pts[:, 0] < -0.25) | (r > 1.2)
                    assert float(curl[outside].abs().max()) < 1e-12, (
                        f"non-zero exterior curl ({loading}, hr={hub_ratio})"
                    )
                    # Axial symmetry of radial inflow: v_r(r, -x) == v_r(r, +x).
                    p_pos = torch.tensor([[0.4, 0.6, 0.1], [1.2, 1.4, -0.3]], dtype=torch.float64)
                    p_neg = p_pos.clone(); p_neg[:, 0] = -p_neg[:, 0]
                    vp, _ = evaluate_disk_field([d], p_pos, U, symmetry=False)
                    vn, _ = evaluate_disk_field([d], p_neg, U, symmetry=False)
                    assert float((vp[:, 1:] - vn[:, 1:]).abs().max()) < 1e-13

    # Differentiability w.r.t. hub_diameter matches central finite differences.
    d_hub = ActuatorDisk(
        center=(0.0, 0.0, 0.0), diameter=1.0, hub_diameter=0.22,
        CT=0.25, CP=0.30, J=0.85, spin=1, coupling="one_way",
    )
    pts_g = torch.tensor([[0.3, 0.35, 0.05], [0.5, 0.18, -0.04], [-0.2, 0.4, 0.1]], dtype=torch.float64)
    hd = torch.tensor(0.22, dtype=torch.float64, requires_grad=True)
    vel_g, dcp_g = evaluate_disk_field([d_hub], pts_g, U, param_overrides=[{"hub_diameter": hd}])
    (g_hd,) = torch.autograd.grad((vel_g * vel_g).sum() + dcp_g.sum(), (hd,))
    eps = 1e-6
    def _eval_hd(val: float) -> float:
        with torch.no_grad():
            vv, dd = evaluate_disk_field(
                [d_hub], pts_g, U,
                param_overrides=[{"hub_diameter": torch.tensor(val, dtype=torch.float64)}],
            )
            return float(((vv * vv).sum() + dd.sum()).item())
    fd_hd = (_eval_hd(0.22 + eps) - _eval_hd(0.22 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(float(g_hd), fd_hd, rtol=1e-4, atol=1e-6)







