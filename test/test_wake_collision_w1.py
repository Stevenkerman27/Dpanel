"""Unit and falsification tests for Option W1 collision-softened fixed-wake coupling."""
from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from panel.automatic_wake import candidate_mesh, freestream_wake
from panel.half_surface_mesh import clip_positive
from panel.neural.exact_bridge import (
    build_panel_mesh,
    compute_exact_panel_load_gradients,
    differentiable_exact_panel_outlet,
    panel_state_acceptance,
    solve_exact_panel_outlet,
)
from panel.p1_assembly_torch import _doublet_block
from panel.p1_lifting_g1 import make_wing
from panel.p1_wake_collision_w1 import _soft_block_eval, get_w1_partition


def _closed_tandem_full(*, dz_rear: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Two closed 3D wings where front wake (z=0) directly hits rear wing when dz_rear=0."""
    w_front = make_wing(chord_panels=4, span_panels=6, span=2.0, thickness=0.12, wake_panels=4, wake_length=6.0)
    w_rear = make_wing(chord_panels=4, span_panels=6, span=2.4, thickness=0.12, wake_panels=4, wake_length=6.0)
    x_f = np.asarray(w_front.xyz, dtype=np.float64).copy()
    f_f = np.asarray(w_front.faces, dtype=np.int64).copy()
    x_r = np.asarray(w_rear.xyz, dtype=np.float64).copy()
    x_r[:, 0] += 1.65
    x_r[:, 2] += float(dz_rear)
    f_r = np.asarray(w_rear.faces, dtype=np.int64).copy() + len(x_f)
    return np.vstack((x_f, x_r)), np.vstack((f_f, f_r))


def _half_from_full(xyz: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tris_pos = clip_positive(xyz[faces])
    pts_raw = tris_pos.reshape(-1, 3)
    pts_q = np.round(pts_raw / 1e-10).astype(np.int64)
    _, first_idx, inv = np.unique(pts_q, axis=0, return_index=True, return_inverse=True)
    hx = pts_raw[first_idx].copy()
    hx[np.abs(hx[:, 1]) <= 1e-9, 1] = 0.0
    hf = inv.reshape(-1, 3).astype(np.int64)
    return hx, hf


def test_stokes_soft_block_matches_analytic_doublet_gradient():
    """Verify _soft_block_eval reproduces +grad_X(D_DPanel[mu](X)) for both constant and P1 mu."""
    tri = torch.tensor(
        [[[0.1, -0.2, 0.05], [1.2, 0.3, -0.10], [0.25, 0.95, 0.20]]],
        dtype=torch.float64,
    )
    eps = 1e-6

    # 1. Constant mu: pure closed-form Rosenhead boundary filaments must agree to < 1e-8 even near-field.
    h_const = torch.ones((1, 3, 1), dtype=torch.float64)
    near_targets = torch.tensor(
        [[0.45, 0.25, 0.85], [-0.60, 0.40, -0.55], [1.65, -0.35, 0.40]],
        dtype=torch.float64,
    )
    v_const = _soft_block_eval(tri, h_const, near_targets, torch.tensor(1e-7, dtype=torch.float64))
    v_const_fd = torch.zeros_like(v_const)
    for ax in range(3):
        shift = torch.zeros(3, dtype=torch.float64)
        shift[ax] = eps
        pot_p = _doublet_block(tri, near_targets + shift, None)[:, 0, :] @ h_const[0]
        pot_m = _doublet_block(tri, near_targets - shift, None)[:, 0, :] @ h_const[0]
        v_const_fd[:, ax, :] = (pot_p - pot_m) / (2.0 * eps)
    rel_const = float(torch.linalg.vector_norm(v_const - v_const_fd) / torch.linalg.vector_norm(v_const_fd))
    assert rel_const < 1e-8, f"Constant-mu closed-form filament mismatch: rel_const={rel_const:.3e}"

    # 2. Linearly varying P1 mu: sheet vorticity + boundary filaments must converge rapidly with distance.
    h_vals = torch.tensor([[[0.7, -0.3], [-0.4, 1.1], [1.25, 0.5]]], dtype=torch.float64)
    mid_targets = torch.tensor(
        [[0.45, 0.25, 1.75], [-0.95, 0.40, -1.10], [2.05, -0.55, 0.85]],
        dtype=torch.float64,
    )
    v_stokes = _soft_block_eval(tri, h_vals, mid_targets, torch.tensor(1e-7, dtype=torch.float64))
    v_fd = torch.zeros_like(v_stokes)
    for ax in range(3):
        shift = torch.zeros(3, dtype=torch.float64)
        shift[ax] = eps
        pot_plus = _doublet_block(tri, mid_targets + shift, None)[:, 0, :] @ h_vals[0]
        pot_minus = _doublet_block(tri, mid_targets - shift, None)[:, 0, :] @ h_vals[0]
        v_fd[:, ax, :] = (pot_plus - pot_minus) / (2.0 * eps)

    rel_err = float(torch.linalg.vector_norm(v_stokes - v_fd) / torch.linalg.vector_norm(v_fd))
    assert rel_err < 1e-4, f"Stokes P1 doublet velocity mismatch vs analytic doublet FD: rel_err={rel_err:.3e}"


def test_non_colliding_high_tail_matches_deflect_bit_for_bit():
    """Non-colliding wakes must have n_soft_faces == 0 and match legacy fixed wake identically."""
    xyz_full, faces_full = _closed_tandem_full(dz_rear=0.55)
    hx, hf = _half_from_full(xyz_full, faces_full)

    m_w1 = build_panel_mesh(hx, hf, ref_area=4.4, ref_chord=1.0, wake_panels=4, wake_collision_mode="soft_core_w1")
    m_def = build_panel_mesh(hx, hf, ref_area=4.4, ref_chord=1.0, wake_panels=4, wake_collision_mode="deflect")
    assert get_w1_partition(m_w1) is None

    _, st_w1, _, out_w1 = solve_exact_panel_outlet(m_w1, 4.0, wake_mode="fixed", compact_fixed_tail=True)
    _, st_def, _, out_def = solve_exact_panel_outlet(m_def, 4.0, wake_mode="fixed", compact_fixed_tail=True)
    assert abs(st_w1["CL"] - st_def["CL"]) < 1e-12
    assert abs(st_w1["CDi"] - st_def["CDi"]) < 1e-12
    assert torch.allclose(out_w1.cp, out_def.cp, atol=1e-12, rtol=1e-12)
    assert torch.allclose(out_w1.u_e, out_def.u_e, atol=1e-12, rtol=1e-12)


def test_coplanar_wake_collision_solves_fast_spike_free_and_symmetric():
    """Direct wake-on-wing collision must build fast, stay spike-free, and obey exact half/full symmetry."""
    xyz_full, faces_full = _closed_tandem_full(dz_rear=0.0)
    hx, hf = _half_from_full(xyz_full, faces_full)

    t0 = time.perf_counter()
    m_half = build_panel_mesh(hx, hf, ref_area=4.4, ref_chord=1.0, wake_panels=6, wake_collision_mode="soft_core_w1")
    build_sec = time.perf_counter() - t0
    assert build_sec < 0.25, f"W1 fixed-wake build took too long: {build_sec:.3f}s"

    part = get_w1_partition(m_half)
    assert part is not None and part.n_soft_faces > 0

    # Free-wake initialization must clear W1 partition cleanly
    m_fw_init = freestream_wake(m_half, 4.0)
    assert get_w1_partition(m_fw_init) is None

    # Half-model vs full-model AND symmetry=True vs symmetry=False exact equivalence at M=0 and M=0.5
    m_full = build_panel_mesh(
        xyz_full, faces_full,
        ref_area=4.4, ref_chord=1.0,
        wake_panels=6, symmetry=True,
        wake_collision_mode="soft_core_w1",
    )
    from panel.p1_lifting_g2 import solve_multi

    for mach_val in (0.0, 0.5):
        _, st_h, geom_h, out_h = solve_exact_panel_outlet(
            m_half, 5.0, mach=mach_val, wake_mode="fixed", compact_fixed_tail=True,
        )
        ok_h, status_h, _ = panel_state_acceptance(st_h, "fixed")
        assert ok_h, f"Half-model W1 solve rejected: {status_h}"
        assert float(out_h.cp.abs().max()) < 10.0, f"Unexpected Cp spike: {float(out_h.cp.abs().max()):.3f}"
        # AR=2 tandem in coplanar front-wing downwash has total CL ~ 0.16 at alpha=5 deg (M=0).
        assert 0.12 < st_h["CL"] < 0.35

        _, st_f, _, _ = solve_exact_panel_outlet(
            m_full, 5.0, mach=mach_val, wake_mode="fixed", compact_fixed_tail=True,
        )
        st_nosym = solve_multi(m_half, 5.0, mach=mach_val, symmetry=False)
        assert abs(st_h["CL"] - st_f["CL"]) < 1e-11
        assert abs(st_h["CD_pressure"] - st_f["CD_pressure"]) < 1e-11
        assert abs(st_h["CM_y"] - st_f["CM_y"]) < 1e-11
        assert abs(st_h["CDi"] - st_f["CDi"]) < 1e-11
        assert abs(st_h["CL"] - st_nosym["CL"]) < 1e-11
        assert abs(st_h["CD_pressure"] - st_nosym["CD_pressure"]) < 1e-11
        n_hf = int(m_half.n_half_faces)
        assert np.max(np.abs(st_h["cp"][:n_hf] - st_nosym["cp"][:n_hf])) < 1e-11

        # Differentiable forward must match forward state outlet to machine precision
        xyz_in = torch.tensor(m_half.xyz[: m_half.n_half_vertices], dtype=torch.float64)
        _, out_diff, _ = differentiable_exact_panel_outlet(
            m_half, xyz_in, 5.0, mach=mach_val, wake_mode="fixed", forward_state=st_h,
        )
        assert torch.allclose(out_diff.cp, out_h.cp, atol=1e-11, rtol=1e-11)
        assert torch.allclose(out_diff.u_e, out_h.u_e, atol=1e-11, rtol=1e-11)
        assert torch.allclose(out_diff.phi, out_h.phi, atol=1e-11, rtol=1e-11)


def test_w1_implicit_adjoint_matches_central_finite_differences():
    """Verify exact implicit shape gradients through W_clean + W_soft + V_tan on colliding tandem."""
    xyz_full, faces_full = _closed_tandem_full(dz_rear=0.0)
    hx, hf = _half_from_full(xyz_full, faces_full)
    m_half = build_panel_mesh(hx, hf, ref_area=4.4, ref_chord=1.0, wake_panels=5, wake_collision_mode="soft_core_w1")
    assert get_w1_partition(m_half) is not None

    _, st_fwd, _, _ = solve_exact_panel_outlet(m_half, 4.0, mach=0.35, wake_mode="fixed")
    loads_adj, grads_adj, _ = compute_exact_panel_load_gradients(
        m_half, 4.0, mach=0.35, wake_mode="fixed", forward_state=st_fwd,
    )

    v_half = int(m_half.n_half_vertices)
    x0 = torch.tensor(m_half.xyz[:v_half], dtype=torch.float64)
    rng = np.random.default_rng(20261229)
    direction = torch.tensor(rng.standard_normal(x0.shape), dtype=torch.float64)
    # Keep y=0 symmetry-plane vertices strictly at y=0
    on_y0 = torch.abs(x0[:, 1]) <= 1e-8
    direction[on_y0, 1] = 0.0
    direction = direction / torch.linalg.vector_norm(direction)

    # Also test arbitrary outlet scalar objective L = sum(w_cp * cp + w_u * u_e + w_p * phi)
    x_leaf = x0.clone().requires_grad_(True)
    _, out0, _ = differentiable_exact_panel_outlet(m_half, x_leaf, 4.0, mach=0.35, wake_mode="fixed", forward_state=st_fwd)
    w_cp = torch.linspace(-0.5, 0.8, out0.cp.numel(), dtype=torch.float64).reshape_as(out0.cp)
    w_ue = torch.linspace(0.3, -0.4, out0.u_e.numel(), dtype=torch.float64).reshape_as(out0.u_e)
    w_ph = torch.linspace(-0.2, 0.6, out0.phi.numel(), dtype=torch.float64).reshape_as(out0.phi)
    obj0 = (w_cp * out0.cp).sum() + (w_ue * out0.u_e).sum() + (w_ph * out0.phi).sum()
    (grad_obj,) = torch.autograd.grad(obj0, x_leaf)
    dir_adj_obj = float((grad_obj * direction).sum())

    eps = 1e-5
    from panel.neural.sensors import integrate_surface_loads

    with torch.no_grad():
        gp, op, _ = differentiable_exact_panel_outlet(m_half, x0 + eps * direction, 4.0, mach=0.35, wake_mode="fixed")
        gm, om, _ = differentiable_exact_panel_outlet(m_half, x0 - eps * direction, 4.0, mach=0.35, wake_mode="fixed")
        lp = integrate_surface_loads(op.cp, torch.zeros_like(op.u_e), gp, 4.0)["loads"][0]
        lm = integrate_surface_loads(om.cp, torch.zeros_like(om.u_e), gm, 4.0)["loads"][0]
        fd_loads = (lp - lm) / (2.0 * eps)
        obj_p = float((w_cp * op.cp).sum() + (w_ue * op.u_e).sum() + (w_ph * op.phi).sum())
        obj_m = float((w_cp * om.cp).sum() + (w_ue * om.u_e).sum() + (w_ph * om.phi).sum())
        fd_obj = (obj_p - obj_m) / (2.0 * eps)

    adj_dir_loads = torch.einsum("kij,ij->k", grads_adj, direction)
    rel_loads = float(torch.linalg.vector_norm(adj_dir_loads - fd_loads) / torch.linalg.vector_norm(fd_loads))
    rel_obj = abs(dir_adj_obj - fd_obj) / max(abs(fd_obj), 1e-12)
    assert rel_loads < 1e-4, f"W1 load gradient mismatch vs central FD: adj={adj_dir_loads.tolist()}, fd={fd_loads.tolist()}, rel={rel_loads:.3e}"
    assert rel_obj < 1e-4, f"W1 outlet VJP mismatch vs central FD: adj={dir_adj_obj:.8e}, fd={fd_obj:.8e}, rel={rel_obj:.3e}"
