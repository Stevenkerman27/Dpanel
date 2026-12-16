"""Torch solver input validation and CPU/CUDA numerical parity."""
from __future__ import annotations

import pytest

LOADS = ("CL", "CL_gamma", "CD_pressure", "CM_y")

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _torch():
    return pytest.importorskip("torch")


def _mesh():
    from panel.p1_lifting_g2 import make_conventional_fixture
    return make_conventional_fixture()


def test_torch_rejects_an_unknown_kutta_closure():
    _torch()
    from panel.p1_solve_torch import solve_multi_torch
    mesh = _mesh()
    with pytest.raises(ValueError, match="kutta="):
        solve_multi_torch(mesh, 5., kutta="magic")


def test_cuda_matches_cpu_when_a_device_is_present():
    """The device must not change the answer: CPU and CUDA agree to 1e-10."""
    torch = _torch()
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device on this host")
    from panel.p1_galerkin_wall import assemble_galerkin_multi
    from panel.p1_solve_torch import solve_multi_torch
    mesh = _mesh()
    operators = assemble_galerkin_multi(mesh)
    cpu = solve_multi_torch(mesh, 5., operators=operators, device="cpu")
    cuda = solve_multi_torch(mesh, 5., operators=operators, device="cuda")
    assert cpu["device"] == "cpu" and cuda["device"] == "cuda"
    for key in LOADS:
        relative = abs(cuda[key]-cpu[key])/max(abs(cpu[key]), 1e-12)
        assert relative <= 1e-10, (key, cuda[key], cpu[key], relative)
    assert int(cuda["linear_constrained_rank"]) == int(cpu["linear_constrained_rank"])


def test_source_basis_and_cuda_assembly_parity():
    """Direct source_basis contraction and CUDA assembly match CPU assembly to 1e-11."""
    import numpy as np
    torch = _torch()
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device on this host")
    from panel.p1_galerkin_wall import assemble_galerkin_multi
    from panel.p1_solve_torch import solve_multi_torch
    mesh = _mesh()
    ops_cpu = assemble_galerkin_multi(mesh, assembly_device="cpu")
    ops_cuda = assemble_galerkin_multi(mesh, assembly_device="cuda")
    for key in ("A", "W", "M", "b_xyz"):
        assert np.allclose(ops_cuda[key], ops_cpu[key], atol=1e-11, rtol=1e-11), key
    s_cpu = solve_multi_torch(mesh, 6., operators=ops_cpu, device="cpu")
    s_cuda = solve_multi_torch(mesh, 6., operators=ops_cuda, device="cuda")
    for key in LOADS:
        assert abs(s_cuda[key] - s_cpu[key]) <= 1e-10 * max(abs(s_cpu[key]), 1.0), key
