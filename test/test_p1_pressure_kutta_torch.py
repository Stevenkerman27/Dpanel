"""Structured Torch pressure solver dependencies and invalid input handling."""
from __future__ import annotations

import pathlib
import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def test_torch_module_has_no_numpy_or_scipy():
    """The torch path must not reach back into NumPy LAPACK or SciPy.

    Checked on the syntax tree, not the text: the module docstring lists the
    NumPy/SciPy calls it replaces, and those names must stay allowed there.
    """
    import ast

    source = (REPO / "panel" / "p1_pressure_kutta_torch.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    banned_modules = ("numpy", "scipy")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in banned_modules,                     "torch module imports %s" % alias.name
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            assert root not in banned_modules, "torch module imports from %s" % node.module
        elif isinstance(node, ast.Attribute):
            chain = []
            current = node
            while isinstance(current, ast.Attribute):
                chain.append(current.attr)
                current = current.value
            if isinstance(current, ast.Name):
                chain.append(current.id)
            root = chain[-1]
            assert root not in ("np", "numpy", "scipy"),                 "torch module calls %s" % ".".join(reversed(chain))


def _problem(scenario):
    """Build the shared problem before torch is allowed to run any op."""
    from tools.issue92.s1_problem import build

    return build(scenario=scenario)


def _solve_in_torch(problem, device="cpu"):
    import torch

    from panel.p1_pressure_kutta_torch import solve_structured_pressure_torch

    tensors = {k: torch.as_tensor(problem[k], dtype=torch.float64, device=device)
               for k in ("B", "N", "bw", "K", "target")}
    n_mu = problem["n_mu"]
    n_pressure = int(problem["K"].shape[0])
    K, c2, target = tensors["K"], problem["c2"], tensors["target"]

    def pressure(v):
        mu = v[:n_mu]
        return K @ mu + c2 * mu[:n_pressure] ** 2 - target

    def jacobian(v):
        mu = v[:n_mu]
        block = K.clone()
        idx = torch.arange(n_pressure, device=mu.device)
        block[idx, idx] = block[idx, idx] + 2.0 * c2 * mu[:n_pressure]
        P = torch.zeros((n_pressure, v.numel()), dtype=mu.dtype, device=mu.device)
        P[:, :n_mu] = block
        return P

    return solve_structured_pressure_torch(
        wall_operator=tensors["B"], reduction=tensors["N"], wall_rhs=tensors["bw"],
        pressure=pressure, pressure_jacobian=jacobian,
        x0=torch.as_tensor(problem["x0"], dtype=torch.float64, device=device),
        weight=5., device=device)


def test_torch_rejects_a_bad_problem():
    pytest.importorskip("torch")
    problem = _problem("base")
    with pytest.raises(ValueError):
        _solve_in_torch(dict(problem, bw=problem["bw"][:-1]))
    with pytest.raises(ValueError):
        _solve_in_torch(dict(problem, x0=problem["x0"][:-1]))


def test_stiff_rank_deficient_pressure_block_does_not_go_singular():
    """Regression: ||R^-T F^T|| ~ 1e9 with duplicated symmetric TE rows.

    Explicitly forming S = I + F (R^T R)^-1 F^T squares ||Y|| to ~1e18, wiping
    out I in the null space of Y and causing singular-matrix failures or
    non-descent steps on fine meshes with symmetry=True.
    """
    torch = pytest.importorskip("torch")
    from panel.p1_pressure_kutta_torch import TorchStructuredPressureKutta

    gen = torch.Generator().manual_seed(42)
    n = 60
    p_unique = 12
    Q, _ = torch.linalg.qr(torch.randn((n, n), dtype=torch.float64, generator=gen))
    # Mimic fine-mesh Galerkin wall block scaling (diag ~ 1e-6 .. 1e-2)
    B = Q @ torch.diag(torch.logspace(-6, -2, n, dtype=torch.float64))
    N = torch.eye(n, dtype=torch.float64)
    bw = torch.randn((n,), dtype=torch.float64, generator=gen) * 1e-3

    # Mimic fine-mesh TE velocity-gradient Jacobian scaling (~1e3) with mirrored duplicates
    K_half = torch.randn((p_unique, n), dtype=torch.float64, generator=gen) * 1e3
    K = torch.vstack((K_half, K_half))
    target_half = torch.randn((p_unique,), dtype=torch.float64, generator=gen) * 0.5
    target = torch.cat((target_half, target_half))

    def pressure(v):
        return K @ v - target

    def jacobian(_v):
        return K

    solver = TorchStructuredPressureKutta(
        wall_operator=B, reduction=N, wall_rhs=bw,
        pressure=pressure, pressure_jacobian=jacobian, weight=5.0,
    )
    x0 = torch.linalg.solve(B, bw)
    g, F = solver.gradient(x0)
    w_grad, _ = solver.step_from_gradient(g, F)
    assert bool(torch.isfinite(w_grad).all())

    res = solver.solve(x0, max_nfev=40)
    assert res.success, res.message
    p_rms = float(torch.linalg.vector_norm(pressure(res.x)) / (len(target) ** 0.5))
    scale_p = float(torch.linalg.vector_norm(K) * torch.linalg.vector_norm(res.x) + torch.linalg.vector_norm(target))
    assert p_rms < 1e-13 * scale_p
    assert p_rms < 1e-8
    # Check against stacked reference least squares
    A_aug = torch.vstack((B, 5.0 * K))
    b_aug = torch.cat((bw, 5.0 * target))
    x_ref = torch.linalg.lstsq(A_aug, b_aug).solution
    rel = float(torch.linalg.vector_norm(res.x - x_ref) / torch.linalg.vector_norm(x_ref))
    assert rel < 1e-6


def test_structured_step_edge_cases_and_failure_status():
    """Zero/empty/wide pressure blocks work and non-finite Jacobians fail cleanly."""
    torch = pytest.importorskip("torch")
    from panel.p1_pressure_kutta_torch import TorchStructuredPressureKutta

    gen = torch.Generator().manual_seed(7)
    m, n = 12, 8  # strictly overdetermined
    B = torch.randn((m, n), dtype=torch.float64, generator=gen)
    N = torch.eye(n, dtype=torch.float64)
    bw = torch.randn((m,), dtype=torch.float64, generator=gen)
    x0 = torch.zeros((n,), dtype=torch.float64)

    # Empty pressure block
    s_empty = TorchStructuredPressureKutta(
        wall_operator=B, reduction=N, wall_rhs=bw,
        pressure=lambda v: v.new_zeros((0,)),
        pressure_jacobian=lambda v: v.new_zeros((0, n)),
    )
    r_empty = s_empty.solve(x0)
    assert r_empty.success
    x_wall = torch.linalg.lstsq(B, bw).solution
    assert float(torch.linalg.vector_norm(r_empty.x - x_wall)) < 1e-11

    # Wide pressure block (n_pressure > n_free)
    K_wide = torch.randn((14, n), dtype=torch.float64, generator=gen)
    t_wide = torch.randn((14,), dtype=torch.float64, generator=gen)
    s_wide = TorchStructuredPressureKutta(
        wall_operator=B, reduction=N, wall_rhs=bw,
        pressure=lambda v: K_wide @ v - t_wide,
        pressure_jacobian=lambda _v: K_wide,
        weight=3.0,
    )
    r_wide = s_wide.solve(x0)
    assert r_wide.success
    x_wide = torch.linalg.lstsq(torch.vstack((B, 3.0 * K_wide)), torch.cat((bw, 3.0 * t_wide))).solution
    assert float(torch.linalg.vector_norm(r_wide.x - x_wide)) < 1e-11

    # Zero Jacobian
    s_zero = TorchStructuredPressureKutta(
        wall_operator=B, reduction=N, wall_rhs=bw,
        pressure=lambda v: torch.ones((3,), dtype=torch.float64, device=v.device),
        pressure_jacobian=lambda v: v.new_zeros((3, n)),
    )
    r_zero = s_zero.solve(x0)
    assert r_zero.success
    assert float(torch.linalg.vector_norm(r_zero.x - x_wall)) < 1e-11

    # Non-finite Jacobian must report failure (status < 0, success=False)
    s_nan = TorchStructuredPressureKutta(
        wall_operator=B, reduction=N, wall_rhs=bw,
        pressure=lambda v: v[:2] + 1.0,
        pressure_jacobian=lambda v: v.new_full((2, n), float("nan")),
    )
    r_nan = s_nan.solve(x0)
    assert not r_nan.success
    assert r_nan.status == -2
