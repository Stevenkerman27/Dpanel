"""Exactness and wall-clock latency regression gates for core geometry & Kutta paths."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SHOWCASE_CANARD = REPO / "cases" / "freeass_showcase" / "canard_layout.json"


def _cube_mesh():
    xyz = np.array(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return xyz, faces


def test_winding_number_and_closest_point_torch_match_numpy():
    pytest.importorskip("torch")
    from panel.universal_mesher import _closest_points_on_triangles, _solid_angle_winding_number

    rng = np.random.default_rng(123)
    xyz, faces = _cube_mesh()
    # 500 queries x 12 faces = 6000 pairs -> triggers Torch path in _solid_angle_winding_number
    q_big = rng.uniform(-1.5, 1.5, size=(500, 3))
    wn_big = _solid_angle_winding_number(q_big, xyz, faces)
    wn_ref = np.concatenate([
        _solid_angle_winding_number(q_big[i : i + 10], xyz, faces)
        for i in range(0, len(q_big), 10)
    ])
    assert np.allclose(wn_big, wn_ref, atol=1e-14, rtol=0.0)

    # 3000 pairs -> triggers Torch path in _closest_points_on_triangles
    pts = rng.uniform(-2.0, 2.0, size=(3000, 3))
    tris = rng.uniform(-1.0, 1.0, size=(3000, 3, 3))
    cl_big, ba_big = _closest_points_on_triangles(pts, tris)
    cl_ref_parts, ba_ref_parts = [], []
    for s in range(0, len(pts), 500):
        cl_p, ba_p = _closest_points_on_triangles(pts[s : s + 500], tris[s : s + 500])
        cl_ref_parts.append(cl_p)
        ba_ref_parts.append(ba_p)
    assert np.allclose(cl_big, np.vstack(cl_ref_parts), atol=1e-14, rtol=0.0)
    assert np.allclose(ba_big, np.vstack(ba_ref_parts), atol=1e-14, rtol=0.0)


def test_vmap_subspace_pressure_kutta_matches_full_space():
    torch = pytest.importorskip("torch")
    from panel.p1_pressure_kutta_torch import TorchStructuredPressureKutta
    from panel.p1_pressure_kutta_torch_driver import TorchPressureModel

    gen = torch.Generator().manual_seed(17)
    m_wall, n_full, n_free, n_p = 90, 80, 64, 8
    B = torch.randn((m_wall, n_full), dtype=torch.float64, generator=gen) * 0.05
    B[:n_full, :] += torch.eye(n_full, dtype=torch.float64)
    Q, _ = torch.linalg.qr(torch.randn((n_full, n_free), dtype=torch.float64, generator=gen), mode="reduced")
    bw = torch.randn((m_wall,), dtype=torch.float64, generator=gen) * 0.1
    top = torch.randn((n_p, 3, n_full - 4), dtype=torch.float64, generator=gen) * 0.2
    bot = torch.randn((n_p, 3, n_full - 4), dtype=torch.float64, generator=gen) * 0.2
    top[:, 0, :] += 0.25
    bot[:, 0, :] += 0.20

    pm_fast = TorchPressureModel((top, bot), n_full, forward_branch=True,
                                 velocity_bias=(torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).repeat(n_p, 1),
                                                torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).repeat(n_p, 1)))
    pm_ref = TorchPressureModel((top.clone(), bot.clone()), n_full, forward_branch=True,
                                velocity_bias=(torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).repeat(n_p, 1),
                                               torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).repeat(n_p, 1)))
    x0 = torch.zeros((n_free,), dtype=torch.float64)

    s_fast = TorchStructuredPressureKutta(
        wall_operator=B, reduction=Q, wall_rhs=bw,
        pressure=pm_fast, pressure_jacobian=pm_fast.jacobian, weight=5.0,
    )
    assert s_fast._ensure_vmap_subspace() is not None
    # Wrap pm_ref without velocity_maps attribute to force full-space baseline path.
    s_ref = TorchStructuredPressureKutta(
        wall_operator=B, reduction=Q, wall_rhs=bw,
        pressure=lambda v: pm_ref(v), pressure_jacobian=lambda v: pm_ref.jacobian(v), weight=5.0,
    )
    assert s_ref._ensure_vmap_subspace() is None

    r_fast = s_fast.solve(x0, max_nfev=120)
    r_ref = s_ref.solve(x0, max_nfev=120)
    assert r_fast.success and r_ref.success, (r_fast.message, r_ref.message)
    assert float(torch.linalg.vector_norm(r_fast.x - r_ref.x)) < 1e-11
    assert abs(r_fast.cost - r_ref.cost) < 1e-12


def test_unstructured_multi_component_latency_budget():
    torch = pytest.importorskip("torch")
    if not SHOWCASE_CANARD.is_file():
        pytest.skip("canard_layout showcase fixture missing")
    from panel.neural import build_panel_mesh, load_dpanel_solver_config, solve_exact_panel_outlet
    from panel.neural.exact_bridge import preferred_solve_device
    from panel.universal_mesher import freeass_spec_to_geometry3d, mesh_geometry_universal

    spec = json.loads(SHOWCASE_CANARD.read_text(encoding="utf-8"))
    xyz, faces, meta = mesh_geometry_universal(
        freeass_spec_to_geometry3d(spec), half_model=True, return_meta=True
    )
    cfg = load_dpanel_solver_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    solve_dev = preferred_solve_device(dev)

    t0 = time.perf_counter()
    cm = build_panel_mesh(
        xyz, faces,
        ref_area=float(spec["reference_area"]),
        ref_chord=float(spec["reference_chord"]),
        ref_point=tuple(float(v) for v in spec["reference_point"]),
        symmetry=True,
        solver_config=cfg,
        component_id=meta.get("face_component_id"),
        wake_collision_mode="soft_core_w1",
    )
    t_build = time.perf_counter() - t0
    assert t_build < 3.0, f"build_panel_mesh too slow: {t_build:.2f}s (faces={len(faces)})"

    t1 = time.perf_counter()
    solve_exact_panel_outlet(
        cm, 4.0, mach=0.0, wake_mode="fixed", compact_fixed_tail=True,
        solver_config=cfg, assembly_device=dev, solve_device=solve_dev,
    )
    t_t1 = time.perf_counter() - t1
    t1_budget = 6.0 if solve_dev.startswith("cuda") else 10.0
    assert t_t1 < t1_budget, f"Track 1 fixed solve too slow: {t_t1:.2f}s > {t1_budget:.1f}s (faces={len(faces)}, dev={dev}/{solve_dev})"

    t2 = time.perf_counter()
    solve_exact_panel_outlet(
        cm, 4.0, mach=0.0, wake_mode="free_filament", near_wake_mode="w1_strands",
        iterations=3, compute_l2_diagnostics=False,
        solver_config=cfg, assembly_device=dev, solve_device=solve_dev,
    )
    t_t2 = time.perf_counter() - t2
    t2_budget = 12.0 if solve_dev.startswith("cuda") else 15.0
    assert t_t2 < t2_budget, f"Track 2 w1_strands (3 iters) too slow: {t_t2:.2f}s > {t2_budget:.1f}s (faces={len(faces)}, dev={dev}/{solve_dev})"
