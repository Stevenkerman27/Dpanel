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
from panel.p1_wake_collision_w1 import (
    _semi_infinite_fuzzy_block_eval,
    _soft_block_eval,
    get_w1_partition,
)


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

    # 3. Semi-infinite P1 strip (with 3D sweep + dihedral upstream edge) must match 800c analytic doublet gradient:
    #    - Constant jump (h_a == h_b): closed-form upstream + side rays agree to < 1e-5.
    #    - Linear jump on a mesh-scale strip (|d| ~ 0.12): 4-pt GL + Moore overlap floor agrees to < 1e-3.
    p1_a = torch.tensor([[0.25, 0.10, 0.05]], dtype=torch.float64)
    p1_b = torch.tensor([[0.29, 0.21, 0.08]], dtype=torch.float64)
    c_tiny = torch.tensor([1e-7], dtype=torch.float64)
    s_buf = torch.tensor([0.15], dtype=torch.float64)
    p_inf_a = p1_a + torch.tensor([[800.0, 0.0, 0.0]], dtype=torch.float64)
    p_inf_b = p1_b + torch.tensor([[800.0, 0.0, 0.0]], dtype=torch.float64)
    strip_tris = torch.stack(
        (torch.cat((p1_a, p_inf_a, p_inf_b), dim=0), torch.cat((p1_a, p_inf_b, p1_b), dim=0)), dim=0,
    )

    h_c_semi = torch.ones((1, 1), dtype=torch.float64)
    v_semi_c = _semi_infinite_fuzzy_block_eval(
        p1_a, p1_b, h_c_semi, h_c_semi, mid_targets, c_tiny, s_buf, c_tiny, c_tiny, c_tiny,
    )
    strip_hc = torch.ones((2, 3, 1), dtype=torch.float64)
    v_strip_cfd = torch.zeros_like(v_semi_c)
    for ax in range(3):
        shift = torch.zeros(3, dtype=torch.float64)
        shift[ax] = eps
        pot_p = torch.einsum("qfk,fkg->qg", _doublet_block(strip_tris, mid_targets + shift, None), strip_hc)
        pot_m = torch.einsum("qfk,fkg->qg", _doublet_block(strip_tris, mid_targets - shift, None), strip_hc)
        v_strip_cfd[:, ax, :] = (pot_p - pot_m) / (2.0 * eps)
    rel_semi_c = float(torch.linalg.vector_norm(v_semi_c - v_strip_cfd) / torch.linalg.vector_norm(v_strip_cfd))
    assert rel_semi_c < 1e-5, f"Constant-mu semi-infinite strip mismatch: rel_semi_c={rel_semi_c:.3e}"

    h_a = torch.tensor([[0.4, -0.2]], dtype=torch.float64)
    h_b = torch.tensor([[1.1, 0.6]], dtype=torch.float64)
    v_semi = _semi_infinite_fuzzy_block_eval(
        p1_a, p1_b, h_a, h_b, mid_targets, c_tiny, s_buf, c_tiny, c_tiny, c_tiny,
    )
    strip_h = torch.stack(
        (torch.cat((h_a, h_a, h_b), dim=0), torch.cat((h_a, h_b, h_b), dim=0)), dim=0,
    )
    v_strip_fd = torch.zeros_like(v_semi)
    for ax in range(3):
        shift = torch.zeros(3, dtype=torch.float64)
        shift[ax] = eps
        pot_p = torch.einsum("qfk,fkg->qg", _doublet_block(strip_tris, mid_targets + shift, None), strip_h)
        pot_m = torch.einsum("qfk,fkg->qg", _doublet_block(strip_tris, mid_targets - shift, None), strip_h)
        v_strip_fd[:, ax, :] = (pot_p - pot_m) / (2.0 * eps)
    rel_semi = float(torch.linalg.vector_norm(v_semi - v_strip_fd) / torch.linalg.vector_norm(v_strip_fd))
    assert rel_semi < 1e-3, f"Semi-infinite P1 strip Stokes velocity mismatch: rel_semi={rel_semi:.3e}"


def test_non_colliding_high_tail_matches_deflect_bit_for_bit():
    """Non-colliding wakes keep only a 1-row collar, have n_soft_faces == 0, and match legacy wake bit-for-bit."""
    xyz_full, faces_full = _closed_tandem_full(dz_rear=0.55)
    hx, hf = _half_from_full(xyz_full, faces_full)

    m_w1 = build_panel_mesh(hx, hf, ref_area=4.4, ref_chord=1.0, wake_panels=4, wake_collision_mode="soft_core_w1")
    m_def = build_panel_mesh(hx, hf, ref_area=4.4, ref_chord=1.0, wake_panels=4, wake_collision_mode="straight")
    part = get_w1_partition(m_w1)
    assert part is not None and part.n_soft_faces == 0
    for g in m_w1.groups:
        assert len(g.wake_faces) == 2 * (len(g.wake_attachment_nodes) - 1)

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

    # Free-wake initialization must restore multi-row structured wake and clear W1 partition cleanly
    m_fw_init = freestream_wake(m_half, 4.0)
    assert get_w1_partition(m_fw_init) is None
    for g_fw in m_fw_init.groups:
        assert len(g_fw.wake_faces) == 6 * 2 * (len(g_fw.wake_attachment_nodes) - 1)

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

    # Verify batched 3-RHS compute_exact_panel_load_gradients agrees with unbatched _FixedWakeImplicit.backward to machine precision
    x_unb = x0.clone().requires_grad_(True)
    g_unb, o_unb, _ = differentiable_exact_panel_outlet(m_half, x_unb, 4.0, mach=0.35, wake_mode="fixed", forward_state=st_fwd)
    loads_unb = integrate_surface_loads(o_unb.cp, torch.zeros_like(o_unb.u_e), g_unb, 4.0)["loads"][0]
    grads_unb = torch.stack([torch.autograd.grad(loads_unb[k], x_unb, retain_graph=(k < 2))[0] for k in range(3)])
    rel_b_vs_u = float(torch.linalg.vector_norm(grads_adj - grads_unb) / torch.linalg.vector_norm(grads_unb))
    assert rel_b_vs_u < 1e-11, f"Batched 3-RHS W1 VJP drifted from _FixedWakeImplicit.backward: rel={rel_b_vs_u:.3e}"


def test_batched_weak_source_vjp_matches_autograd_to_machine_precision():
    """Verify tiled multi-RHS batched_weak_source_vjp agrees with autograd through weak_source_matrix_torch."""
    from panel.p1_galerkin_wall import _duffy_rule
    from panel.p1_wake_collision_w1 import batched_weak_source_vjp, weak_source_matrix_torch

    rng = np.random.default_rng(77)
    xyz_full, faces_full = _closed_tandem_full(dz_rear=0.0)
    hx, hf = _half_from_full(xyz_full, faces_full)
    tris0 = torch.tensor(hx[hf][:28], dtype=torch.float64)
    n_f = int(tris0.shape[0])
    n_g = 7
    ndof = int(hf[:28].max()) + 1
    tdofs = torch.tensor(hf[:28], dtype=torch.long)
    bary_np, wts_np = _duffy_rule(3)
    bary = torch.tensor(bary_np, dtype=torch.float64)
    wq = torch.tensor(wts_np, dtype=torch.float64)

    tri_leaf = tris0.clone().requires_grad_(True)
    sig_leaf = torch.tensor(rng.standard_normal((n_f, n_g)), dtype=torch.float64, requires_grad=True)
    pts_leaf = torch.einsum("qk,fkd->fqd", bary, tris0).detach().clone().requires_grad_(True)
    areas = 0.5 * torch.linalg.vector_norm(
        torch.linalg.cross(tris0[:, 1] - tris0[:, 0], tris0[:, 2] - tris0[:, 0]), dim=-1
    )
    tw_leaf = ((2.0 * areas[:, None] * wq[None, :])[:, :, None] * bary[None, :, :]).detach().clone().requires_grad_(True)

    mat = weak_source_matrix_torch(
        tri_leaf, sig_leaf, pts_leaf, tw_leaf, tdofs, ndof,
        self_faces=True, target_face_offset=0, face_chunk=9, target_chunk=11,
        checkpoint_blocks=False,
    )
    seeds = torch.tensor(rng.standard_normal((3, ndof, n_g)), dtype=torch.float64)
    d_tri_b, d_sig_b, d_pts_b, d_wts_b = batched_weak_source_vjp(
        tris0, sig_leaf.detach(), pts_leaf.detach(), tw_leaf.detach(), tdofs, seeds,
        self_faces=True, target_face_offset=0, face_chunk=9, target_chunk=11,
    )
    for k in range(3):
        gt, gs, gp, gw = torch.autograd.grad(mat, (tri_leaf, sig_leaf, pts_leaf, tw_leaf), grad_outputs=seeds[k], retain_graph=(k < 2))
        assert torch.allclose(d_tri_b[k], gt, atol=1e-13, rtol=1e-12)
        assert torch.allclose(d_sig_b[k], gs, atol=1e-13, rtol=1e-12)
        assert torch.allclose(d_pts_b[k], gp, atol=1e-13, rtol=1e-12)
        assert torch.allclose(d_wts_b[k], gw, atol=1e-13, rtol=1e-12)


def test_w1_tandem_downwash_and_v5_wake_signal_preserved():
    """Verify colliding 1-row + fuzzy closure retains rear-wing downwash in Cp_panel and v5 wake channels."""
    from dataclasses import replace
    from panel.neural.features import build_derived_features, trailing_edge_jump
    from panel.p1_wake_collision_w1 import restore_multirow_wake_for_free_wake

    # Isolated rear wing baseline at alpha=5 deg
    w_rear = make_wing(chord_panels=4, span_panels=6, span=2.4, thickness=0.12, wake_panels=4, wake_length=6.0)
    xr = np.asarray(w_rear.xyz, dtype=np.float64).copy()
    xr[:, 0] += 1.65
    hx_iso, hf_iso = _half_from_full(xr, np.asarray(w_rear.faces, dtype=np.int64))
    m_iso = build_panel_mesh(hx_iso, hf_iso, ref_area=2.4, ref_chord=1.0, wake_panels=4, wake_collision_mode="soft_core_w1")
    _, st_iso, geom_iso, out_iso = solve_exact_panel_outlet(m_iso, 5.0, wake_mode="fixed")
    feat_iso = build_derived_features(geom_iso, out_iso, alpha_deg=5.0, mach=0.0, reynolds=2e6)
    assert float(feat_iso.phys_features[0, :, 10].abs().max()) == 0.0
    cl_iso = float(st_iso["CL"])

    # Coplanar colliding tandem (dz=0) vs well-separated tandem (dz=0.40)
    hx0, hf0 = _half_from_full(*_closed_tandem_full(dz_rear=0.0))
    rear_m0 = hx0[hf0].mean(axis=1)[:, 0] > 1.3
    m0 = build_panel_mesh(hx0, hf0, ref_area=4.4, ref_chord=1.0, wake_panels=4, wake_collision_mode="soft_core_w1")
    _, _, geom0_a2, out0_a2 = solve_exact_panel_outlet(m0, 2.0, wake_mode="fixed")
    _, _, geom0_a5, out0_a5 = solve_exact_panel_outlet(m0, 5.0, wake_mode="fixed")

    areas0 = geom0_a5.areas[0].numpy()
    nrm0 = geom0_a5.normals[0].numpy()
    lift_dir = np.array([-np.sin(np.deg2rad(5.0)), 0.0, np.cos(np.deg2rad(5.0))])
    f_rear0 = -(out0_a5.cp[0].numpy()[rear_m0] * areas0[rear_m0])[:, None] * nrm0[rear_m0]
    cl_rear_hit = float(2.0 * (f_rear0.sum(axis=0) @ lift_dir) / 2.4)
    # Physical downwash from front wing must reduce rear-wing CL substantially even under diffused collision
    assert 0.25 * cl_iso < cl_rear_hit < 0.72 * cl_iso

    f2 = build_derived_features(geom0_a2, out0_a2, alpha_deg=2.0, mach=0.0, reynolds=2e6)
    f5 = build_derived_features(geom0_a5, out0_a5, alpha_deg=5.0, mach=0.0, reynolds=2e6)
    assert float(trailing_edge_jump(geom0_a5, out0_a5.phi).abs().mean()) > 2.0 * float(
        trailing_edge_jump(geom0_a2, out0_a2.phi).abs().mean()
    )
    assert float(f5.phys_features[0, rear_m0, 10].norm()) > 2.0 * float(f2.phys_features[0, rear_m0, 10].norm())

    # Clear separation (dz=0.40 -> w_hit == 0) must match full 4-row straight analytic wake bit-for-bit
    hxc, hfc = _half_from_full(*_closed_tandem_full(dz_rear=0.40))
    mc_w1 = build_panel_mesh(hxc, hfc, ref_area=4.4, ref_chord=1.0, wake_panels=4, wake_collision_mode="soft_core_w1")
    assert float(mc_w1.w1_partition.w_hit.max()) == 0.0
    mc_full = replace(restore_multirow_wake_for_free_wake(mc_w1), wake_collision_mode="straight", w1_partition=None)
    _, st_cw1, _, out_cw1 = solve_exact_panel_outlet(mc_w1, 5.0, wake_mode="fixed")
    _, st_cf, _, out_cf = solve_exact_panel_outlet(mc_full, 5.0, wake_mode="fixed")
    assert abs(st_cw1["CL"] - st_cf["CL"]) < 1e-12
    assert float((out_cw1.cp - out_cf.cp).abs().max()) < 1e-11


def test_outboard_split_wing_never_routes_root_bridge_over_inner_wing():
    """An outboard TE ridge on the same shell must never bridge [-y_in, +y_in] over an inner sharp-TE wing."""
    w_in = make_wing(chord_panels=3, span_panels=8, span=2.0, chord=1.0, thickness=0.12)
    w_out_r = make_wing(chord_panels=3, span_panels=4, span=0.90, chord=0.6, thickness=0.10)
    hx_in, hf_in = _half_from_full(w_in.xyz, w_in.faces)
    hx_out = w_out_r.xyz.copy()
    hx_out[:, 0] += 0.35
    hx_out[:, 1] += 1.50  # closed watertight outboard panel y in [1.05, 1.95]
    hf_out = w_out_r.faces.copy()
    # Weld one shared junction vertex so both panels belong to the same connected shell (labels == 0)
    d2 = np.sum((hx_in[:, None, :] - hx_out[None, :, :]) ** 2, axis=-1)
    i_in, i_out = np.unravel_index(int(np.argmin(d2)), d2.shape)
    hx_out_s = hx_out + (hx_in[i_in] - hx_out[i_out]) + np.array([0.30, 0.08, 0.0])
    hx_out_s[i_out] = hx_in[i_in]
    x_comb = np.vstack((hx_in, hx_out_s))
    f_comb = np.vstack((hf_in, hf_out + len(hx_in)))
    f_comb[f_comb == len(hx_in) + i_out] = i_in
    from panel.neural.exact_bridge import compact_surface_mesh
    xc, fc, _ = compact_surface_mesh(x_comb, f_comb)

    pm = build_panel_mesh(xc, fc, ref_area=4.4, ref_chord=1.0, wake_panels=3, wake_collision_mode="soft_core_w1")
    assert len(pm.groups) >= 2
    for g in pm.groups:
        att = g.wake_xyz[g.wake_attachment_nodes]
        te_pos = g.te_xyz[g.te_xyz[:, 1] >= -1e-6]
        if len(te_pos) and float(te_pos[:, 1].min()) > 0.8:
            # Outboard segment must NOT have a [0, y_in] symmetric root bridge spanning over the inner wing!
            for fst, ln in (g.wall_contact_intervals or ()):
                b_pts = att[fst : fst + ln + 1]
                assert not (float(b_pts[:, 1].min()) < -0.5 and float(b_pts[:, 1].max()) > 0.5)


def test_podded_annular_nacelle_periodic_ring_wake():
    """Closed off-center annular nacelle produces a periodic ring W1 wake matching full-model symmetry."""
    from panel.neural.exact_bridge import compact_surface_mesh

    # Half-model main wing (y >= 0)
    w = make_wing(chord_panels=4, span_panels=6, span=3.2, chord=1.0, thickness=0.12)
    hx_w, hf_w = _half_from_full(w.xyz, w.faces)

    # Watertight revolved NACA-0012 annular duct/nacelle centered at (0.35, 0.85, -0.35)
    n_c = 10  # airfoil stations around closed section (sharp TE)
    n_th = 16  # azimuthal stations around +x axis
    chord_n = 0.55
    r_mean = 0.18
    yc_n, zc_n, x0_n = 0.85, -0.35, 0.05
    tc_n = 0.14
    beta = np.linspace(0.0, np.pi, n_c // 2 + 1)
    u = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * tc_n * (0.2969 * np.sqrt(u) - 0.1260 * u - 0.3516 * u**2 + 0.2843 * u**3 - 0.1036 * u**4)
    # Closed sharp-TE profile starting at TE -> upper -> LE -> lower (excluding duplicate TE)
    x_prof = np.concatenate((u[::-1], u[1:-1])) * chord_n + x0_n
    r_prof = r_mean + np.concatenate((yt[::-1], -yt[1:-1])) * chord_n
    n_p = len(x_prof)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False)
    nac_xyz = np.array([
        [x_prof[ip], yc_n + r_prof[ip] * np.cos(th), zc_n + r_prof[ip] * np.sin(th)]
        for th in thetas for ip in range(n_p)
    ], dtype=np.float64)
    nac_faces = []
    for it in range(n_th):
        it2 = (it + 1) % n_th
        for ip in range(n_p):
            ip2 = (ip + 1) % n_p
            a = it * n_p + ip
            b = it * n_p + ip2
            c = it2 * n_p + ip2
            d = it2 * n_p + ip
            nac_faces.append([a, b, c])
            nac_faces.append([a, c, d])
    nac_faces = np.asarray(nac_faces, dtype=np.int64)
    # Ensure outward normals (positive signed volume)
    tri_n = nac_xyz[nac_faces]
    vol_n = float(np.sum(np.einsum("ij,ij->i", tri_n[:, 0], np.cross(tri_n[:, 1], tri_n[:, 2]))) / 6.0)
    if vol_n < 0.0:
        nac_faces = nac_faces[:, ::-1]

    hx_comb, hf_comb, _ = compact_surface_mesh(
        np.vstack((hx_w, nac_xyz)),
        np.vstack((hf_w, nac_faces + len(hx_w))),
    )
    # Build full mirrored geometry for half-vs-full symmetry check
    other = np.flatnonzero(np.abs(hx_comb[:, 1]) > 1e-10)
    idx_map = np.full(len(hx_comb), -1, dtype=np.int64)
    idx_map[other] = np.arange(len(other), dtype=np.int64) + len(hx_comb)
    on_sym = idx_map < 0
    idx_map[on_sym] = np.flatnonzero(on_sym)
    x_full = np.vstack((hx_comb, hx_comb[other] * np.array([1.0, -1.0, 1.0])))
    f_full = np.vstack((hf_comb, idx_map[hf_comb[:, ::-1]]))

    m_half = build_panel_mesh(hx_comb, hf_comb, ref_area=3.2, ref_chord=1.0, symmetry=True, wake_panels=3, wake_collision_mode="soft_core_w1")
    m_full = build_panel_mesh(x_full, f_full, ref_area=3.2, ref_chord=1.0, symmetry=False, wake_panels=3, wake_collision_mode="soft_core_w1")

    periodic_groups = [g for g in m_half.groups if len(g.gamma_y) == g.gamma_hat.shape[1] + 1]
    assert len(periodic_groups) >= 1, f"Expected closed periodic ring wake for annular nacelle, got groups={[ (g.name, len(g.gamma_y), g.gamma_hat.shape[1]) for g in m_half.groups ]}"

    for mach in (0.0, 0.5):
        _, st_h, _, out_h = solve_exact_panel_outlet(m_half, 4.0, mach=mach, wake_mode="fixed")
        _, st_f, _, _ = solve_exact_panel_outlet(m_full, 4.0, mach=mach, wake_mode="fixed")
        ok_h, status_h, _ = panel_state_acceptance(st_h, "fixed")
        ok_f, status_f, _ = panel_state_acceptance(st_f, "fixed")
        assert ok_h, f"Half annular nacelle solve failed at M={mach}: {status_h}"
        assert ok_f, f"Full annular nacelle solve failed at M={mach}: {status_f}"
        cp_h = out_h.cp[0].numpy()
        assert np.isfinite(cp_h).all() and float(np.max(np.abs(cp_h))) < 10.0
        assert abs(float(st_h["CL"]) - float(st_f["CL"])) < 1e-6, (
            f"Half vs full CL mismatch at M={mach}: half={st_h['CL']:.8f}, full={st_f['CL']:.8f}"
        )


def test_w1_multi_alpha_adjoint_cache_bit_identical():
    """Shared static_adjoint_cache must hit across alphas and match uncached VJPs to < 1e-13."""
    xyz_full, faces_full = _closed_tandem_full(dz_rear=0.0)
    hx, hf = _half_from_full(xyz_full, faces_full)
    m_half = build_panel_mesh(hx, hf, ref_area=4.4, ref_chord=1.0, wake_panels=5, wake_collision_mode="soft_core_w1")
    assert get_w1_partition(m_half) is not None

    op_cache = {}
    for idx, alpha in enumerate((0.0, 3.0, 6.0)):
        _, st_fwd, _, _ = solve_exact_panel_outlet(m_half, alpha, mach=0.35, wake_mode="fixed")
        loads_c, grads_c, _ = compute_exact_panel_load_gradients(
            m_half, alpha, mach=0.35, wake_mode="fixed", forward_state=st_fwd, operator_cache=op_cache,
        )
        loads_u, grads_u, _ = compute_exact_panel_load_gradients(
            m_half, alpha, mach=0.35, wake_mode="fixed", forward_state=st_fwd, operator_cache=None,
        )
        assert float((loads_c - loads_u).abs().max()) < 1e-13, f"loads mismatch at alpha={alpha}"
        assert float((grads_c - grads_u).abs().max()) < 1e-13, f"grads mismatch at alpha={alpha}"
        assert op_cache.get("__static_adjoint_hits__", 0) == idx, (
            f"Expected {idx} cache hits after alpha={alpha}, got {op_cache.get('__static_adjoint_hits__', 0)}"
        )


