import json
import numpy as np
import pytest

from tools.euler_span_efficiency import REFERENCE, ideal_parallel_drag, run_case


def test_two_sheet_energy_limits():
    y = np.linspace(-1., 1., 31)
    profile = dict(gamma_y=y, gamma=1.-y[1:-1]**2)
    self_drag = ideal_parallel_drag([profile], [0.], 2.)
    # For two identical spanloads the coincident limit has 4x the energy.
    assert ideal_parallel_drag([profile]*2, [0., 1e-4], 2.) == pytest.approx(4*self_drag, rel=.003)
    assert ideal_parallel_drag([profile]*2, [0., 1e4], 2.) == pytest.approx(2*self_drag, rel=1e-7)


@pytest.mark.macro
@pytest.mark.parametrize("case", ["ellipse", "crescent-double"])
def test_public_euler_efficiency(case):
    ref = json.loads(REFERENCE.read_text())
    row, = run_case(ref, case, 4, 12, "cpu", ["pressure"])
    assert row["solve_accepted"] and abs(row["e_relative_error"]) < .02
    if len(row["groups"]) == 2:
        assert row["groups"][0]["CL_pressure"] > row["groups"][1]["CL_pressure"]
