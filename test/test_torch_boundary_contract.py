"""Centralized AST boundary check for pure-Torch modules.

Prevents NumPy/SciPy LAPACK calls from leaking into Torch modules (which can
conflict with PyTorch's OpenMP/MKL runtime on Windows).
"""
from __future__ import annotations

import ast
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parents[1]

PURE_TORCH_MODULES = (
    "panel/actuator_disk.py",
    "panel/p1_assembly_torch.py",
    "panel/p1_implicit_adjoint.py",
    "panel/p1_pressure_kutta_torch.py",
    "panel/p1_pressure_kutta_torch_driver.py",
    "panel/p1_rank_aware_torch.py",
    "panel/p1_solve_torch.py",
)

NO_LINALG_MODULES = (
    "panel/p1_regularized_sheet_velocity_torch.py",
)


@pytest.mark.parametrize("relative", PURE_TORCH_MODULES)
def test_pure_torch_modules_have_no_numpy_or_scipy(relative):
    tree = ast.parse((REPO / relative).read_text(encoding="utf-8"))
    banned = ("numpy", "scipy")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in banned, f"{relative} imports {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            assert root not in banned, f"{relative} imports from {node.module}"
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert node.value.id not in ("np", "numpy", "sp", "scipy"), (
                f"{relative}:{node.lineno} accesses {node.value.id}.{node.attr}"
            )


@pytest.mark.parametrize("relative", NO_LINALG_MODULES)
def test_torch_evaluator_keeps_numpy_linalg_and_scipy_out(relative):
    tree = ast.parse((REPO / relative).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
            )
            for name in names:
                assert not name.startswith("scipy"), f"{relative} imports {name}"
        if isinstance(node, ast.Attribute) and node.attr in ("linalg", "least_squares", "lstsq", "svd", "qr"):
            if isinstance(node.value, ast.Name):
                assert node.value.id not in ("np", "numpy"), f"{relative}:{node.lineno} calls {node.value.id}.{node.attr}"
