"""Pressure model equations, finite-difference derivatives, and input validation."""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _torch():
    return pytest.importorskip("torch")


def _reference_model(maps, state):
    top, bottom = maps
    n_wall = top.shape[2]
    vt, vb = top @ state[:n_wall], bottom @ state[:n_wall]
    pressure = (vt**2 - vb**2).sum(axis=1)
    rows = 2. * (vt[..., None] * top - vb[..., None] * bottom).sum(axis=1)
    jacobian = np.column_stack((rows, np.zeros((len(rows), state.size - n_wall))))
    return pressure, jacobian


def _recovered_problem(seed=7, stations=3, n_wall=11, n_gamma=3):
    rng = np.random.default_rng(seed)
    maps = rng.normal(size=(2, stations, 3, n_wall))
    state = rng.normal(size=n_wall + n_gamma)
    return maps, state


def test_pressure_model_matches_the_numpy_definition():
    torch = _torch()
    from panel.p1_pressure_kutta_torch_driver import TorchPressureModel

    maps, state = _recovered_problem()
    model = TorchPressureModel(maps, state.size)
    reference, reference_jacobian = _reference_model(maps, state)
    pressure = model(torch.as_tensor(state))
    jacobian = model.jacobian(torch.as_tensor(state))
    assert pressure.shape == (maps.shape[1],)
    assert jacobian.shape == (maps.shape[1], state.size)
    np.testing.assert_allclose(pressure.numpy(), reference, rtol=0, atol=1e-12)
    np.testing.assert_allclose(jacobian.numpy(), reference_jacobian, rtol=0, atol=1e-12)
    assert np.all(jacobian.numpy()[:, model.n_wall:] == 0.0)


def test_pressure_jacobian_matches_finite_differences():
    torch = _torch()
    from panel.p1_pressure_kutta_torch_driver import TorchPressureModel

    maps, state = _recovered_problem(seed=11)
    model = TorchPressureModel(maps, state.size)
    step = 1e-6
    numeric = np.zeros((maps.shape[1], state.size))
    for j in range(state.size):
        bump = np.zeros_like(state)
        bump[j] = step
        numeric[:, j] = (model(torch.as_tensor(state + bump)).numpy()
                         - model(torch.as_tensor(state - bump)).numpy()) / (2 * step)
    analytic = model.jacobian(torch.as_tensor(state)).numpy()
    np.testing.assert_allclose(analytic, numeric, rtol=0, atol=1e-7)


def test_rejects_inconsistent_inputs():
    torch = _torch()
    from panel.p1_pressure_kutta_torch_driver import TorchPressureModel, solve_pressure_kutta_torch

    maps, state = _recovered_problem()
    with pytest.raises(ValueError):
        TorchPressureModel((maps[0][:0], maps[1][:0]), state.size)
    with pytest.raises(ValueError):
        TorchPressureModel((maps[0], maps[1][:-1]), state.size)
    with pytest.raises(ValueError):
        TorchPressureModel(maps, maps.shape[-1] - 1)
    kutta = np.zeros((2, state.size))
    with pytest.raises(ValueError):
        solve_pressure_kutta_torch(wall_operator=np.zeros((5, state.size)), wall_rhs=np.zeros(4),
                                   kutta_operator=kutta, pressure_model=TorchPressureModel(maps, state.size),
                                   x0=state)


def test_forward_branch_pressure_model_eliminates_reverse_flow_root_and_matches_fd():
    torch = _torch()
    from panel.p1_pressure_kutta_torch_driver import TorchPressureModel

    # 1 station, 2 unknowns: top velocity = [state[0], 0.2, 0.0], bottom = [0.8, 0.2, 0.0]
    top = np.array([[[1.0, 0.0], [0.0, 0.2], [0.0, 0.0]]])
    bot = np.array([[[0.0, 0.8], [0.0, 0.2], [0.0, 0.0]]])
    m_unsigned = TorchPressureModel((top, bot), 2, forward_branch=False)
    m_forward = TorchPressureModel((top, bot), 2, forward_branch=True)

    # Positive forward flow (vt_x = +0.8, vb_x = +0.8): bit-for-bit identical value, Jacobian, curvature
    s_pos = torch.tensor([0.8, 1.0], dtype=torch.float64)
    assert torch.allclose(m_unsigned(s_pos), m_forward(s_pos), atol=1e-15)
    assert torch.allclose(m_unsigned.jacobian(s_pos), m_forward.jacobian(s_pos), atol=1e-15)
    basis = torch.eye(2, dtype=torch.float64)
    w_res = torch.tensor([1.3], dtype=torch.float64)
    assert torch.allclose(
        m_unsigned.reduced_curvature(w_res, basis),
        m_forward.reduced_curvature(w_res, basis, state=s_pos),
        atol=1e-15,
    )

    # Spurious reverse-flow point (vt_x = -0.8, vb_x = +0.8): unsigned model has a fake zero root,
    # whereas forward_branch rejects it (nonzero residual) with positive restoring derivative +2|vt_x|.
    s_rev = torch.tensor([-0.8, 1.0], dtype=torch.float64)
    assert float(m_unsigned(s_rev).abs().item()) < 1e-15
    assert float(m_forward(s_rev).item()) < -1.0
    jac_rev = m_forward.jacobian(s_rev)
    assert float(jac_rev[0, 0].item()) > 1.5

    # Central FD verification on negative-vx state
    eps = 1e-6
    for j in range(2):
        e = torch.zeros(2, dtype=torch.float64)
        e[j] = eps
        fd = (m_forward(s_rev + e) - m_forward(s_rev - e)) / (2.0 * eps)
        assert torch.allclose(jac_rev[:, j], fd, atol=1e-7)

