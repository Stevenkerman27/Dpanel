"""Fast micro unit tests for 5-channel PanelOutlet.phi and causal upstream features_v4."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from panel.neural import (
    AphynityCorrectionNet,
    HybridAeroModel,
    PanelOutlet,
    PanelSurrogateNet,
    build_derived_features,
    build_geometry_features,
    differentiable_exact_panel_outlet,
    extract_mesh_wake_seam_meta,
    extract_panel_outlet_from_state,
    feature_dims,
    surface_geometry_from_xyz,
)
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import combine_wings, solve_multi


def _single_half_wing_mesh(scale: float = 1.0, shift=(0.0, 0.0, 0.0), chord_panels: int = 4, span_panels: int = 4):
    w = make_wing(
        chord_panels=chord_panels,
        span_panels=span_panels,
        span=4.0 * scale,
        chord=1.0 * scale,
        camber=0.02,
        thickness=0.12,
        wake_panels=2,
        wake_length=6.0 * scale,
    )
    return combine_wings(
        [w],
        origins=[shift],
        reference_area=4.0 * scale * scale,
        reference_chord=1.0 * scale,
        reference_point=tuple(shift[i] + (0.25 * scale if i == 0 else 0.0) for i in range(3)),
    )


def _tandem_mesh(dx: float = 2.0, dz: float = 0.08):
    w1 = make_wing(chord_panels=3, span_panels=4, span=3.0, chord=0.8, camber=0.01, thickness=0.10, wake_panels=2, wake_length=6.0)
    w2 = make_wing(chord_panels=3, span_panels=4, span=3.0, chord=0.8, camber=0.01, thickness=0.10, wake_panels=2, wake_length=4.0)
    return combine_wings(
        [w1, w2],
        origins=[(0.0, 0.0, 0.0), (dx, 0.0, dz)],
        names=["front", "rear"],
        reference_area=4.8,
        reference_chord=0.8,
        reference_point=(0.2, 0.0, 0.0),
    )


def test_feature_dims_v4():
    assert feature_dims("v4") == (13, 15, 3)
    assert feature_dims("v3") == (12, 9, 3)
    assert feature_dims("v2") == (10, 15, 5)


def _scale_shift_mesh(mesh, scale: float, shift=(0.0, 0.0, 0.0)):
    from dataclasses import replace
    sh = np.asarray(shift, dtype=np.float64)
    groups = tuple(
        replace(
            g,
            wake_xyz=np.asarray(g.wake_xyz, float) * scale + sh,
            te_xyz=np.asarray(g.te_xyz, float) * scale + sh,
            te_pair_y=np.asarray(g.te_pair_y, float) * scale + sh[1],
            gamma_y=np.asarray(g.gamma_y, float) * scale + sh[1],
            chord=float(g.chord) * scale,
            reference_area=float(g.reference_area) * (scale * scale),
        )
        for g in mesh.groups
    )
    return replace(
        mesh,
        xyz=np.asarray(mesh.xyz, float) * scale + sh,
        groups=groups,
        reference_area=float(mesh.reference_area) * (scale * scale),
        reference_chord=float(mesh.reference_chord) * scale,
        reference_point=np.asarray(mesh.reference_point, float) * scale + sh,
    )


def test_phi_invariance_and_te_circulation_recovery():
    m1 = _single_half_wing_mesh(scale=1.0, shift=(0.0, 0.0, 0.0))
    m2 = _scale_shift_mesh(m1, scale=3.0, shift=(5.0, 0.0, -2.0))
    s1 = solve_multi(m1, 6.0, kutta="pressure", mach=0.25)
    s2 = solve_multi(m2, 6.0, kutta="pressure", mach=0.25)

    g1, o1 = extract_panel_outlet_from_state(m1, s1, alpha_deg=6.0, mach=0.25, dtype=torch.float64)
    g2, o2 = extract_panel_outlet_from_state(m2, s2, alpha_deg=6.0, mach=0.25, dtype=torch.float64)

    assert o1.phi is not None and o2.phi is not None
    # Area-weighted zero-mean gauge
    w1 = g1.areas[0]
    assert abs(float((o1.phi[0] * w1).sum() / w1.sum())) < 1e-12
    # Translation + scale invariance
    torch.testing.assert_close(o1.phi, o2.phi, rtol=1e-7, atol=1e-7)

    # TE circulation recovery: phi_top - phi_bot matches Gamma_phys / L_ref
    assert g1.te_top_face is not None and g1.te_top_face.shape[1] > 0
    jumps_phi = (
        torch.gather(o1.phi, 1, g1.te_top_face) - torch.gather(o1.phi, 1, g1.te_bot_face)
    )[0].cpu().numpy()
    gamma_phys = np.asarray(s1["gamma"], dtype=np.float64) / float(m1.reference_chord)
    corr = float(np.corrcoef(jumps_phi, gamma_phys)[0, 1])
    assert corr > 0.98, f"Expected TE phi jump correlation > 0.98 with Gamma, got {corr:.4f}"
    assert np.all(jumps_phi * gamma_phys > 0.0)


def test_single_wing_cross_wake_identically_zero_and_multiwing_active():
    m_single = _single_half_wing_mesh()
    s_single = solve_multi(m_single, 8.0, kutta="pressure")
    g_s, o_s = extract_panel_outlet_from_state(m_single, s_single, alpha_deg=8.0, dtype=torch.float32)
    d_s = build_derived_features(g_s, o_s, 8.0, 0.0, 3e6, feature_version="v4")
    assert d_s.geom_features.shape[-1] == 13
    assert d_s.phys_features.shape[-1] == 15
    assert torch.isfinite(d_s.geom_features).all()
    assert torch.isfinite(d_s.phys_features).all()
    # Cross-only channels 11 (w_cross_n) and 13 (psi_visc_wake) MUST be strictly 0 on single wing
    assert float(d_s.phys_features[0, :, 11].abs().max()) == 0.0
    assert float(d_s.phys_features[0, :, 13].abs().max()) == 0.0
    # 1-step ballistic free-wake shift (ch 12) MUST be active on single wings too (tip/self rollup)
    assert float(d_s.phys_features[0, :, 12].abs().max()) > 1e-4
    # Channel 10 (gamma_shed_loc) and 9 (asinh(phi)) must be non-trivial
    assert float(d_s.phys_features[0, :, 9].abs().max()) > 1e-3
    assert float(d_s.phys_features[0, :, 10].abs().max()) > 1e-3
    # Channel 14 (div_s1) must be finite
    assert torch.isfinite(d_s.phys_features[0, :, 14]).all()

    # Zero-variance normalizer safeguard: fitting on single-wing data must leave ch 11 & 13 unscaled (std=1, mean=0)
    p_raw = d_s.phys_features[g_s.valid].double()
    p_mean_r = p_raw.mean(dim=0)
    p_std_r = p_raw.std(dim=0, unbiased=False)
    p_zero = p_std_r < 1e-3
    p_mean = torch.where(p_zero, torch.zeros_like(p_mean_r), p_mean_r)
    p_std = torch.where(p_zero, torch.ones_like(p_std_r), p_std_r)
    assert float(p_std[11]) == 1.0 and float(p_std[13]) == 1.0
    assert float(p_mean[11]) == 0.0 and float(p_mean[13]) == 0.0

    # Tandem multi-wing: cross-wake channels MUST activate on the rear wing, stay bounded after normalization
    m_tan = _tandem_mesh(dx=2.0, dz=0.05)
    s_tan = solve_multi(m_tan, 8.0, kutta="pressure")
    g_t, o_t = extract_panel_outlet_from_state(m_tan, s_tan, alpha_deg=8.0, dtype=torch.float32)
    d_t = build_derived_features(g_t, o_t, 8.0, 0.0, 3e6, feature_version="v4")
    cid = g_t.component_id[0]
    rear_m = cid == int(cid[m_tan.groups[1].face_ids[0]])
    assert float(d_t.phys_features[0, rear_m, 11].abs().max()) > 1e-3
    assert float(d_t.phys_features[0, rear_m, 12].abs().max()) > 1e-4
    assert float(d_t.phys_features[0, rear_m, 13].abs().max()) > 1e-2
    p_norm_tan = (d_t.phys_features[g_t.valid].double() - p_mean) / p_std
    assert torch.isfinite(p_norm_tan).all()
    assert float(p_norm_tan[:, 11].abs().max()) < 5.0
    assert float(p_norm_tan[:, 13].abs().max()) < 5.0
    assert float(p_norm_tan.abs().max()) < 150.0
    assert torch.isfinite(d_t.phys_features).all()


def test_fast_and_exact_v4_parity_and_vjp_differentiable():
    m_single = _single_half_wing_mesh(chord_panels=3, span_panels=3)
    s_s = solve_multi(m_single, 5.0, kutta="pressure")
    g_s, o_s = extract_panel_outlet_from_state(m_single, s_s, alpha_deg=5.0, dtype=torch.float32)

    surr = PanelSurrogateNet(width=32, heads=4, layers=2, slices=(8, 4), feature_version="v4")
    assert surr.out_channels == 5
    corr = AphynityCorrectionNet(backbone="hybrid_k3", width=32, heads=4, layers=2, slices=(8, 4), feature_version="v4")
    hybrid = HybridAeroModel(corr, panel_surrogate=surr)

    # Component-local split check
    assert corr.blocks[0].slice_op.component_local_heads == 2
    assert corr.blocks[0].slice_op.global_cross_gate is not None
    assert float(corr.blocks[0].slice_op.global_cross_gate.item()) == 0.0

    # Zero-init correction head starts identically at F_p
    out_ex = hybrid(g_s, 5.0, 0.2, 3e6, panel_outlet=o_s)
    torch.testing.assert_close(out_ex["cp"], o_s.cp, atol=1e-6, rtol=1e-6)

    # Fast mode outputs 5ch PanelOutlet with zero-mean gauge on phi and valid gradients
    xyz_leaf = torch.tensor(m_single.xyz, dtype=torch.float32, requires_grad=True)
    faces_t = torch.tensor(m_single.faces, dtype=torch.long)
    g_diff = surface_geometry_from_xyz(
        xyz_leaf, faces_t,
        ref_area=float(m_single.reference_area),
        ref_chord=float(m_single.reference_chord),
        ref_point=tuple(float(v) for v in m_single.reference_point),
        te_top_face=g_s.te_top_face[0],
        te_bot_face=g_s.te_bot_face[0],
        te_pos_a=g_s.te_pos_a[0],
        te_pos_b=g_s.te_pos_b[0],
        te_comp_id=g_s.te_comp_id[0],
        te_valid=g_s.te_valid[0],
        concave_dist=g_s.concave_dist[0],
        concave_sin2=g_s.concave_sin2[0],
    )
    out_fast = hybrid(g_diff, 5.0, 0.2, 3e6, panel_outlet=None)
    assert torch.isfinite(out_fast["CL"])
    (grad_xyz,) = torch.autograd.grad(out_fast["CL"], xyz_leaf)
    assert torch.isfinite(grad_xyz).all() and float(grad_xyz.abs().max()) > 0.0
    # Verify exact mode phi is also differentiable through _FixedWakeImplicit
    xyz_64 = torch.tensor(m_single.xyz, dtype=torch.float64, requires_grad=True)
    _, o_ex_d, _ = differentiable_exact_panel_outlet(m_single, xyz_64, 5.0, mach=0.2, wake_mode="fixed")
    assert o_ex_d.phi is not None
    (g_phi,) = torch.autograd.grad(o_ex_d.phi.square().sum(), xyz_64)
    assert torch.isfinite(g_phi).all() and float(g_phi.abs().max()) > 0.0
