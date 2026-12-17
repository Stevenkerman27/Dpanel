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
