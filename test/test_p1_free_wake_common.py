"""Direct behavioral tests for shared P1 free-wake utilities (L1/L2, Anderson)."""
from __future__ import annotations

import numpy as np
import pytest

from panel.p1_free_wake_common import (
    Anderson,
    aggregate_balance_diagnostics,
    contact_audit_status,
    evaluate_l1_checks,
    load_window_span,
)


def test_anderson_accelerates_linear_fixed_point_and_respects_zero_history():
    # Contractive map g(x) = A x + b with fixed point x* = (I - A)^{-1} b
    A = np.array([[0.7, 0.15, 0.0], [0.05, 0.8, 0.1], [0.0, 0.1, 0.75]])
    b = np.array([1.0, -0.5, 0.25])
    x_star = np.linalg.solve(np.eye(3) - A, b)

    assert Anderson(0).mix(np.zeros(3), b) is None

    aa = Anderson(4)
    x = np.zeros(3)
    for _ in range(12):
        y = A @ x + b
        mixed = aa.mix(x, y)
        x = y if mixed is None else mixed
    np.testing.assert_allclose(x, x_star, atol=1e-10)


def test_aggregate_balance_diagnostics_area_weighting_and_empty_case():
    empty = aggregate_balance_diagnostics({}, cl=0.4)
    assert empty["area_normal_slip_rms"] == 0.0
    assert empty["load_scale"] == 1.0

    wakes = {
        "main": dict(area=3.0, area_normal_slip_rms=0.02, area_cp_jump_rms=0.04,
                     area_mean_abs_slip=0.01, area_mean_abs_jump=0.02,
                     normal_slip_rms=0.03, wake_cp_jump_rms=0.05),
        "tail": dict(area=1.0, area_normal_slip_rms=0.06, area_cp_jump_rms=0.08,
                     area_mean_abs_slip=0.05, area_mean_abs_jump=0.06,
                     normal_slip_rms=0.07, wake_cp_jump_rms=0.09),
    }
    diag = aggregate_balance_diagnostics(wakes, cl=2.0)
    expected_slip = np.sqrt((3.0 * 0.02**2 + 1.0 * 0.06**2) / 4.0)
    expected_jump = np.sqrt((3.0 * 0.04**2 + 1.0 * 0.08**2) / 4.0)
    assert diag["area_normal_slip_rms"] == pytest.approx(expected_slip)
    assert diag["area_cp_jump_rms"] == pytest.approx(expected_jump)
    assert diag["load_scale"] == 2.0
    assert diag["normalized_slip_rms"] == pytest.approx(expected_slip / 2.0)
    assert diag["max_group_normal_slip_rms"] == pytest.approx(0.07)


def test_evaluate_l1_checks_enforces_engineering_gates_decoupled_from_l2():
    clean_contacts = dict(tested=4, pre_existing=0, violations_count=0)

    def _row(cl, cd, cm, step=1e-4, contacts=clean_contacts):
        row = dict(CL=cl, CD_pressure=cd, CM_y=cm, step_rms=step)
        if contacts is not None:
            row["geometry_contacts"] = contacts
        return row

    assert contact_audit_status(None) == ("unchecked", False)
    assert contact_audit_status({}) == ("unchecked", False)
    assert contact_audit_status(clean_contacts) == ("passed", True)
    assert contact_audit_status(dict(tested=4, pre_existing=1, violations_count=0)) == ("failed", False)
    assert contact_audit_status(clean_contacts, reason="intersection") == ("failed", False)

    # Not enough history for 4-state window yet
    short_hist = [_row(0.5, 0.01, -0.05), _row(0.5, 0.01, -0.05)]
    state = dict(CL=0.5, CD_pressure=0.01, CM_y=-0.05,
                 group_results=[dict(wake_activity="resolved")])
    checks, span = evaluate_l1_checks(
        short_hist, state, map_rms=1e-4,
        geometry_tol=1e-3, load_cl_tol=1e-3, load_cd_tol=1e-4, load_cm_tol=5e-4,
        load_window=4, not_collapsed=True, mobile_ok=True,
    )
    assert span["ready"] is False
    assert checks["loads"] is False
    assert checks["map"] is True and checks["step"] is True

    # 4-state sliding window within L1 tolerances -> all L1 checks pass
    hist = [
        _row(0.5000, 0.01000, -0.0500),
        _row(0.5002, 0.01002, -0.0501),
        _row(0.5004, 0.01004, -0.0502),
        _row(0.5005, 0.01005, -0.0502),
    ]
    checks, span = evaluate_l1_checks(
        hist, state, map_rms=2e-4,
        geometry_tol=1e-3, load_cl_tol=1e-3, load_cd_tol=1e-4, load_cm_tol=5e-4,
        load_window=4, not_collapsed=True, mobile_ok=True,
    )
    assert span["ready"] is True
    assert span["CL"] == pytest.approx(5e-4)
    assert all(checks.values()), checks
    assert "physical_accuracy_accepted" not in checks

    # Unchecked contacts (missing or empty geometry_contacts) MUST NOT pass L1
    unchecked_hist = hist[:-2] + [_row(0.5004, 0.01004, -0.0502, contacts=None), hist[-1]]
    checks_unchecked, _ = evaluate_l1_checks(
        unchecked_hist, state, map_rms=2e-4,
        geometry_tol=1e-3, load_cl_tol=1e-3, load_cd_tol=1e-4, load_cm_tol=5e-4,
        load_window=4, not_collapsed=True,
    )
    assert checks_unchecked["contacts"] is False

    # Contact violation in previous step blocks L1 convergence
    bad_hist = hist[:-2] + [_row(0.5004, 0.01004, -0.0502, contacts={"violations_count": 1}), hist[-1]]
    checks_bad, _ = evaluate_l1_checks(
        bad_hist, state, map_rms=2e-4,
        geometry_tol=1e-3, load_cl_tol=1e-3, load_cd_tol=1e-4, load_cm_tol=5e-4,
        load_window=4, not_collapsed=True,
    )
    assert checks_bad["contacts"] is False
    assert load_window_span(bad_hist, 4)["ready"] is True


def test_anderson_safeguard_rejects_kink_stagnation_and_projection_is_idempotent():
    from panel.p1_filament_free_wake import _project_wake_grid_outside_wall, avoid_wall_velocity
    from panel.p1_geometry_contact import outward_wall_normals

    # 1. Safeguarded Anderson rejects fake stagnation across a non-smooth projection kink
    aa = Anderson(4)
    x0 = np.zeros(4)
    y0 = np.array([1e-2, 0.0, 0.0, 0.0])
    assert aa.mix(x0, y0) is None
    # Tiny step crossing a kink yields a huge residual jump parallel to r0 -> unguarded AA collapses step -> ~0
    x1 = np.array([1e-5, 0.0, 0.0, 0.0])
    y1 = np.array([2e-2, 0.0, 0.0, 0.0])
    mixed = aa.mix(x1, y1)
    assert mixed is None, f"Expected kink stagnation rejection (None), got step={np.linalg.norm(mixed - x1):.3e}"
    assert len(aa.history) == 1

    # 2. Idempotent near-wall projection & smooth inward-normal damping (no outward kick)
    wing_x = np.array([[0.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
                       [0.0, -1.0, -0.2], [1.0, -1.0, -0.2], [1.0, 1.0, -0.2], [0.0, 1.0, -0.2]])
    wing_f = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
                       [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
                       [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]])
    wall_data = outward_wall_normals(wing_x, wing_f)
    clearance = 0.05
    # Purely tangential/outward velocity slightly inside clearance must NOT receive a discontinuous kick
    pts_in = np.array([[0.5, 0.0, 0.01]])
    vel_out = np.array([[1.0, 0.0, 0.02]])
    vel_mod, _ = avoid_wall_velocity(pts_in, vel_out, wall_data, clearance)
    np.testing.assert_allclose(vel_mod, vel_out, atol=1e-14)
    # Inward velocity IS smoothly damped
    vel_in = np.array([[1.0, 0.0, -0.2]])
    vel_damp, hits = avoid_wall_velocity(pts_in, vel_in, wall_data, clearance)
    assert hits == 1 and vel_damp[0, 2] > vel_in[0, 2] and vel_damp[0, 2] <= 0.0

    # Grid projection applied twice must be an exact fixed point (Pi(Pi(x)) == Pi(x))
    # Row 0 sits above clearance (as on a TE-excluded anchor row); row 1 dips into the clearance band.
    grid = np.array([
        [[0.2, -0.3, 0.06], [0.2, 0.3, 0.06]],
        [[0.8, -0.3, 0.01], [0.8, 0.3, 0.01]],
    ])
    lens = np.linalg.norm(np.diff(grid, axis=0), axis=2)
    p1, _ = _project_wake_grid_outside_wall(grid, lens, wall_data, clearance)
    p2, h2 = _project_wake_grid_outside_wall(p1, lens, wall_data, clearance)
    assert h2 == 0, f"Expected second projection pass to have 0 hits, got {h2}"
    np.testing.assert_allclose(p2, p1, atol=1e-12)
