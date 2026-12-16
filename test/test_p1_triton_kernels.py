"""Direct availability and numerical parity tests for Triton GPU kernels."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from panel import p1_triton_kernels as tk


def test_triton_unavailable_on_cpu():
    assert tk.triton_available("cpu") is False
    assert tk.triton_available(torch.device("cpu")) is False


@pytest.mark.skipif(
    not (torch.cuda.is_available() and tk.triton_available("cuda")),
    reason="Triton CUDA kernels unavailable on this host",
)
def test_triton_doublet_potential_matches_torch_reference():
    from panel.p1_assembly_torch import doublet_matrix

    rng = np.random.default_rng(17)
    tris = np.array([
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
    ])
    targets = rng.normal(size=(12, 3)) + np.array([0.5, 0.5, 1.5])
    density = rng.normal(size=(2, 3))

    ref_mat = doublet_matrix(tris, targets).numpy()
    ref_phi = (ref_mat * density[None, :, :]).sum(axis=(1, 2))

    got = tk.triton_doublet_potential(
        torch.as_tensor(tris, dtype=torch.float64, device="cuda"),
        torch.as_tensor(targets, dtype=torch.float64, device="cuda"),
        torch.as_tensor(density, dtype=torch.float64, device="cuda"),
    ).cpu().numpy()
    np.testing.assert_allclose(got, ref_phi, rtol=1e-10, atol=1e-10)
