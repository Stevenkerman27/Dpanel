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
from panel.neural.features import trailing_edge_jump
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


def test_feature_dims_v5_only():
    assert feature_dims("v5") == (20, 15, 3)
    for bad in ("v2", "v3", "v4"):
        with pytest.raises(ValueError, match="only 'v5'"):
            feature_dims(bad)


def test_fixed_teacher_checks_raw_pressure_separately_from_convergence():
    from dataclasses import replace

    from panel.neural.exact_bridge import panel_state_acceptance, panel_teacher_acceptance

    mesh = _single_half_wing_mesh()
    state = solve_multi(mesh, 4.0, mach=.25)
    geom, outlet = extract_panel_outlet_from_state(mesh, state)
    assert panel_teacher_acceptance(state, "fixed", geom, outlet, mach=.25)[:2] == (True, "fixed_completed")
    cp = outlet.cp.clone()
    cp[0, 0] = -100.  # finite and below the old |Cp| <= 500 numerical cutoff
    altered = replace(outlet, cp=cp)
    assert panel_state_acceptance(state, "fixed")[0]
    ok, status, details = panel_teacher_acceptance(state, "fixed", geom, altered, mach=.25)
    assert (ok, status) == (False, "fixed_nonphysical_pressure")
    assert details["min_pressure_ratio"] == pytest.approx(-3.375)
    assert details["nonpositive_pressure_area_fraction"] == pytest.approx(float(geom.areas[0, 0] / geom.areas.sum()))
    # An explicitly incompressible teacher does not use compressible air pressure limits.
    assert panel_teacher_acceptance(state, "fixed", geom, altered, mach=0.)[0]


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


def test_te_jump_is_independent_of_face_numbering_and_batch_padding():
    from types import SimpleNamespace
    from panel.neural.features import face_neighbors_k3
    from tools.neural.training_common import _collate_cases

    # Two adjacent edges meet at station 1. Reorder only the lower bank.
    x = np.array([[1., 0., 0.], [1., 1., 0.], [1., 2., 0.],
                  [0., 1., .1], [0., 1., -.1]])
    faces = np.array([[0, 1, 3], [1, 2, 3], [1, 0, 4], [2, 1, 4]])
    phi = torch.tensor([2., 8., 1., 3.])
    records = []
    for order in ([0, 1, 2, 3], [0, 1, 3, 2]):
        f = faces[order]
        group = SimpleNamespace(te_xyz=x[[1]], te_face_pairs=[([0, 1], [2, 3])])
        mesh = SimpleNamespace(xyz=x, faces=f, half_model=True, n_half_faces=len(f), groups=[group])
        meta = extract_mesh_wake_seam_meta(mesh, x, f, None)
        for u, l in zip(meta["te_top_face"][0], meta["te_bot_face"][0]):
            assert len(set(f[u]).intersection(f[l])) == 2
        nbr, mask = face_neighbors_k3(f, x)
        records.append(dict(xyz=torch.tensor(x), faces=torch.tensor(f), neighbors=nbr, neighbor_mask=mask,
                            phi_panel=phi[order], alpha_deg=4., mach=.2, reynolds=3.e6, symmetry_factor=2., **meta))
    records.append({k: v for k, v in records[0].items() if not k.startswith("te_")})
    batch = _collate_cases(records)
    potential = batch["outlet"].phi.requires_grad_()
    jump = trailing_edge_jump(batch["geom"], potential)
    torch.testing.assert_close(jump[:, 0], torch.tensor([3., 3., 0.]))
    jump.sum().backward()
    torch.testing.assert_close(potential.grad[0], torch.tensor([.5, .5, -.5, -.5]))
    assert not potential.grad[2].any()


def test_te_tip_one_triangle_can_support_two_edges():
    from types import SimpleNamespace

    x = np.array([[0., .8, 0.], [1., 1., .1], [1., .8, 0.], [0., .9, -.1]])
    faces = np.array([[0, 1, 2], [1, 0, 3], [2, 1, 3]])
    group = SimpleNamespace(te_xyz=x[[1]], te_face_pairs=[([0], [2, 1])])
    mesh = SimpleNamespace(xyz=x, faces=faces, half_model=True, n_half_faces=3, groups=[group])
    meta = extract_mesh_wake_seam_meta(mesh, x, faces, None)
    assert meta["te_top_face"].tolist() == [[0, 0]]
    assert sorted(meta["te_bot_face"][0].tolist()) == [1, 2]


def test_local_wake_hint_respects_smooth_links_and_physical_tip():
    from panel.neural import build_panel_mesh
    from panel.skin_mesh import positive_skin

    wing = make_wing(chord_panels=5, span_panels=20, span=2.0)
    x = wing.xyz.copy()
    y = np.abs(x[:, 1])
    swell = ((y < .15) | (np.abs(y - .6) < .15)) & (x[:, 0] > .89) & (x[:, 0] < 1.)
    x[swell, 2] = .09 * np.sign(x[swell, 2])
    x, f = positive_skin(x, wing.faces)
    mesh = build_panel_mesh(x, f, ref_area=4., ref_chord=1., wake_chords=3., wake_panels=2)
    legacy = extract_mesh_wake_seam_meta(mesh, x, f, None)
    local = extract_mesh_wake_seam_meta(mesh, x, f, None, local_support=True)
    for key in ("te_top_face", "te_bot_face", "te_comp_id", "te_valid"):
        torch.testing.assert_close(local[key], legacy[key])

    def bounds(meta):
        a, b = (meta[key][:, 1].numpy() for key in ("te_pos_a", "te_pos_b"))
        return np.minimum(a, b), np.maximum(a, b)

    old_lo, old_hi = bounds(legacy)
    lo, hi = bounds(local)
    group, = mesh.groups
    line = group.wake_xyz[group.wake_attachment_nodes]
    assert len(group.wall_contact_intervals) == 3
    for start, length in group.wall_contact_intervals:
        left, right = sorted(line[[start, start + length], 1])
        left = max(left, 0.)
        if left >= right:
            continue
        assert np.any((old_lo < right - 1e-6) & (old_hi > left + 1e-6))
        assert not np.any((lo < right - 1e-6) & (hi > left + 1e-6))
    assert lo.min() >= 0.
    assert hi.max() <= line[:, 1].max() + 1e-6
    assert hi.max() == pytest.approx(old_hi.max())  # undisrupted tip region

    # The comparison also accepts a no-wake body and a structured legacy wing.
    from dataclasses import replace

    no_wake = replace(mesh, groups=())
    assert not extract_mesh_wake_seam_meta(no_wake, x, f, None, local_support=True)["te_valid"].numel()
    structured = _single_half_wing_mesh()
    base = extract_mesh_wake_seam_meta(structured, structured.xyz, structured.faces, None)
    audit = extract_mesh_wake_seam_meta(structured, structured.xyz, structured.faces, None, local_support=True)
    for key, value in base.items():
        torch.testing.assert_close(audit[key], value)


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
    jumps_phi = trailing_edge_jump(g1, o1.phi)[0].cpu().numpy()
    gamma_phys = np.asarray(s1["gamma"], dtype=np.float64) / float(m1.reference_chord)
    corr = float(np.corrcoef(jumps_phi, gamma_phys)[0, 1])
    assert corr > 0.98, f"Expected TE phi jump correlation > 0.98 with Gamma, got {corr:.4f}"
    assert np.all(jumps_phi * gamma_phys > 0.0)


def test_single_wing_cross_wake_identically_zero_and_multiwing_active():
    m_single = _single_half_wing_mesh()
    s_single = solve_multi(m_single, 8.0, kutta="pressure")
    g_s, o_s = extract_panel_outlet_from_state(m_single, s_single, alpha_deg=8.0, dtype=torch.float32)
    d_s = build_derived_features(g_s, o_s, 8.0, 0.0, 3e6, feature_version="v5")
    assert d_s.geom_features.shape[-1] == 20
    assert d_s.phys_features.shape[-1] == 15
    assert torch.isfinite(d_s.geom_features).all()
    assert torch.isfinite(d_s.phys_features).all()
    # Channel 9 (asinh(phi)) must be non-trivial
    assert float(d_s.phys_features[0, :, 9].abs().max()) > 1e-3
    # Cross-only channels 10 (w_cross_n), 13 (psi_uhlman), 14 (psi_wake_q) MUST be strictly 0 on single wing
    assert float(d_s.phys_features[0, :, 10].abs().max()) == 0.0
    assert float(d_s.phys_features[0, :, 13].abs().max()) == 0.0
    assert float(d_s.phys_features[0, :, 14].abs().max()) == 0.0
    # 1-step ballistic free-wake shift (ch 11) MUST be active on single wings too (tip/self rollup)
    assert float(d_s.phys_features[0, :, 11].abs().max()) > 1e-4
    # Channel 12 (div_s1) must be finite
    assert torch.isfinite(d_s.phys_features[0, :, 12]).all()

    # Zero-variance normalizer safeguard: fitting on single-wing data must leave ch 10, 13, 14 unscaled (std=1, mean=0)
    from panel.neural import fit_masked_zscore
    p_raw = d_s.phys_features[g_s.valid].double()
    p_mean, p_std = fit_masked_zscore(p_raw.sum(0), p_raw.square().sum(0), int(p_raw.shape[0]), zero_std_tol=1e-3)
    for ch_z in (10, 13, 14):
        assert float(p_std[ch_z]) == 1.0
        assert float(p_mean[ch_z]) == 0.0

    # Tandem multi-wing: cross-wake channels MUST activate on the rear wing, stay bounded after normalization
    m_tan = _tandem_mesh(dx=2.0, dz=0.05)
    s_tan = solve_multi(m_tan, 8.0, kutta="pressure")
    g_t, o_t = extract_panel_outlet_from_state(m_tan, s_tan, alpha_deg=8.0, dtype=torch.float32)
    d_t = build_derived_features(g_t, o_t, 8.0, 0.0, 3e6, feature_version="v5")
    cid = g_t.component_id[0]
    front_m = cid == int(cid[m_tan.groups[0].face_ids[0]])
    rear_m = cid == int(cid[m_tan.groups[1].face_ids[0]])
    assert float(d_t.phys_features[0, front_m, 13].abs().max()) == 0.0
    assert float(d_t.phys_features[0, front_m, 14].abs().max()) == 0.0
    assert float(d_t.phys_features[0, rear_m, 10].abs().max()) > 1e-3
    assert float(d_t.phys_features[0, rear_m, 11].abs().max()) > 1e-4
    assert float(d_t.phys_features[0, rear_m, 13].max()) > 1e-3
    assert float(d_t.phys_features[0, rear_m, 14].max()) > 1e-2
    p_norm_tan = (d_t.phys_features[g_t.valid].double() - p_mean) / p_std
    assert torch.isfinite(p_norm_tan).all()
    assert float(p_norm_tan[:, 10].abs().max()) < 5.0
    assert float(p_norm_tan.abs().max()) < 150.0
    assert torch.isfinite(d_t.phys_features).all()


def test_fast_and_exact_v4_parity_and_vjp_differentiable():
    m_single = _single_half_wing_mesh(chord_panels=3, span_panels=3)
    s_s = solve_multi(m_single, 5.0, kutta="pressure")
    g_s, o_s = extract_panel_outlet_from_state(m_single, s_s, alpha_deg=5.0, dtype=torch.float32)

    surr = PanelSurrogateNet(width=32, heads=4, layers=2, slices=(8, 4), feature_version="v5")
    assert surr.out_channels == 5
    corr = AphynityCorrectionNet(backbone="hybrid_k3", width=32, heads=4, layers=2, slices=(8, 4), feature_version="v5")
    hybrid = HybridAeroModel(corr, panel_surrogate=surr)

    # Shared single-GEMM SurfaceOperatorTrunk contract check
    from panel.neural import SurfaceOperatorTrunk
    assert isinstance(surr, SurfaceOperatorTrunk)
    assert isinstance(corr, SurfaceOperatorTrunk)
    assert not hasattr(corr.blocks[0].slice_op, "global_cross_gate")
    assert not hasattr(surr, "effective_cp_base")
    assert hasattr(corr, "effective_cp_base")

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


def test_panel_surrogate_gothert_wrapper_scheme_a():
    """Scheme A: pure M=0 Laplace surrogate trunk + exact differentiable 3D Göthert wrapper."""
    import math
    from panel.compressibility import gothert_alpha_deg, gothert_transform_mesh
    from panel.neural import gothert_pullback_outlet, gothert_transform_surface_geometry
    from panel.neural.exact_bridge import _gothert_velocity_to_physical

    m_single = _single_half_wing_mesh(chord_panels=3, span_panels=3)
    mach = 0.62
    alpha_deg = 7.5
    beta = math.sqrt(1.0 - mach * mach)
    m_g = gothert_transform_mesh(m_single, mach)
    alpha_g_ref = gothert_alpha_deg(alpha_deg, mach)

    xyz_64 = torch.tensor(m_single.xyz, dtype=torch.float64)
    faces_t = torch.tensor(m_single.faces, dtype=torch.long)
    xyz_g_ref = torch.tensor(m_g.xyz, dtype=torch.float64)
    g_phys = surface_geometry_from_xyz(
        xyz_64, faces_t,
        ref_area=float(m_single.reference_area),
        ref_chord=float(m_single.reference_chord),
        ref_point=tuple(float(v) for v in m_single.reference_point),
    )
    g_ref = surface_geometry_from_xyz(
        xyz_g_ref, faces_t,
        ref_area=float(m_g.reference_area),
        ref_chord=float(m_g.reference_chord),
        ref_point=tuple(float(v) for v in m_g.reference_point),
    )

    g_got, a_got, beta_t = gothert_transform_surface_geometry(g_phys, alpha_deg, mach)
    assert abs(float(a_got.item()) - alpha_g_ref) < 1e-12
    assert abs(float(beta_t.item()) - beta) < 1e-12
    torch.testing.assert_close(g_got.centers, g_ref.centers, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(g_got.normals, g_ref.normals, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(g_got.areas, g_ref.areas, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(g_got.ref_area, g_ref.ref_area, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(g_got.ref_point, g_ref.ref_point, atol=1e-12, rtol=1e-12)

    # Pullback outlet velocity matches exact_bridge._gothert_velocity_to_physical to < 1e-12
    rng = torch.Generator().manual_seed(7)
    u_g = torch.randn(g_got.normals.shape, dtype=torch.float64, generator=rng)
    u_g = u_g - (u_g * g_got.normals).sum(dim=-1, keepdim=True) * g_got.normals
    cp_g = torch.randn(g_got.areas.shape, dtype=torch.float64, generator=rng)
    phi_g = torch.randn(g_got.areas.shape, dtype=torch.float64, generator=rng)
    o_phys = gothert_pullback_outlet(PanelOutlet(cp=cp_g, u_e=u_g, phi=phi_g), g_phys, alpha_deg, a_got, beta_t)
    u_ref = _gothert_velocity_to_physical(u_g[0], g_phys.normals[0], alpha_deg, mach)
    torch.testing.assert_close(o_phys.u_e[0], u_ref, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(o_phys.cp, cp_g / (beta * beta), atol=1e-12, rtol=1e-12)
    assert float(((o_phys.phi * g_phys.areas).sum() / g_phys.areas.sum()).abs()) < 1e-12

    # Surrogate with gothert_wrapper=True has zero Mach input channel (21 = 20 geom + 1 sin_alpha_g)
    surr = PanelSurrogateNet(
        width=24, heads=4, layers=2, slices=(6, 4),
        use_local_k3=True, edge_width=8, feature_version="v5", gothert_wrapper=True,
    ).double()
    assert surr.gothert_wrapper is True
    assert surr.inviscid_cond_dim == 1
    assert tuple(surr.in_mean.shape) == (21,)

    # At M=0, wrapper forward is identical to raw incompressible trunk forward
    out_m0 = surr(g_phys, alpha_deg, 0.0)
    _, gf0, ic0, _, _ = surr.build_surrogate_inputs(g_phys, alpha_deg, 0.0)
    assert tuple(ic0.shape) == (1, 1)
    h0, _ = surr.encode_trunk(
        torch.cat((gf0, ic0[:, None, :].expand(-1, gf0.shape[1], -1)), dim=-1),
        g_phys, global_cond=ic0, use_k3=True, include_normal_dot=surr.include_normal_dot,
    )
    r0 = surr.head(h0) * surr.out_std + surr.out_mean
    torch.testing.assert_close(out_m0.cp, r0[..., 0], atol=1e-12, rtol=1e-12)

    # At M=0.62, tangency holds on physical normals and autograd flows w.r.t. xyz and mach
    xyz_leaf = xyz_64.clone().detach().requires_grad_(True)
    m_leaf = torch.tensor([mach], dtype=torch.float64, requires_grad=True)
    g_leaf = surface_geometry_from_xyz(
        xyz_leaf, faces_t,
        ref_area=float(m_single.reference_area),
        ref_chord=float(m_single.reference_chord),
        ref_point=tuple(float(v) for v in m_single.reference_point),
    )
    out_m = surr(g_leaf, alpha_deg, m_leaf)
    assert float((out_m.u_e * g_leaf.normals).sum(dim=-1).abs().max().detach()) < 1e-12
    g_xyz, g_m = torch.autograd.grad(out_m.cp.square().sum() + out_m.u_e.square().sum(), (xyz_leaf, m_leaf))
    assert torch.isfinite(g_xyz).all() and float(g_xyz.abs().max()) > 0.0
    assert torch.isfinite(g_m).all() and float(g_m.abs().max()) > 0.0


def test_boolean_fused_multiwing_cross_wake_and_exact_hybrid_vjp():
    """F2: single-shell fused multi-wing must activate w_cross_n causally while single wing with smooth_patches stays 0."""
    from panel.half_surface_mesh import clip_positive
    from panel.neural import build_panel_mesh, solve_exact_panel_outlet
    from panel.p1_wake_collision_w1 import get_w1_partition
    from panel.skin_mesh import smooth_patches

    # 1. Single wing with smooth_patches splitting upper/lower skins into distinct patch IDs {0, 1}:
    #    w_cross_n (phys channel 10) MUST remain strictly 0.0 everywhere.
    w1 = make_wing(chord_panels=4, span_panels=6, span=2.0, thickness=0.12)
    tris_pos_1 = clip_positive(w1.xyz[w1.faces]).reshape(-1, 3)
    _, idx1, inv1 = np.unique(np.round(tris_pos_1 / 1e-10).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    hx1 = tris_pos_1[idx1].copy()
    hx1[np.abs(hx1[:, 1]) <= 1e-9, 1] = 0.0
    hf1 = inv1.reshape(-1, 3).astype(np.int64)
    _, patches_1 = smooth_patches(hx1, hf1)
    assert len(np.unique(patches_1)) >= 2
    pm1 = build_panel_mesh(hx1, hf1, ref_area=2.0, ref_chord=1.0, component_id=patches_1)
    _, _, g1, o1 = solve_exact_panel_outlet(pm1, 6.0, wake_mode="fixed", component_id=patches_1)
    d1 = build_derived_features(g1, o1, 6.0, 0.0, 3e6, feature_version="v5")
    assert float(d1.phys_features[0, :, 10].abs().max()) == 0.0

    # 2. Fused single-component (component_id == 0 everywhere) coplanar canard + main wing with active W1 collision:
    w_front = make_wing(chord_panels=3, span_panels=4, span=1.6, chord=0.6, thickness=0.12)
    w_rear = make_wing(chord_panels=3, span_panels=6, span=2.4, chord=1.0, thickness=0.12)
    xf = np.vstack((w_front.xyz, w_rear.xyz + np.array([1.25, 0.0, 0.0])))
    ff = np.vstack((w_front.faces, w_rear.faces + len(w_front.xyz)))
    tris_pos = clip_positive(xf[ff]).reshape(-1, 3)
    _, idx2, inv2 = np.unique(np.round(tris_pos / 1e-10).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    hx2 = tris_pos[idx2].copy()
    hx2[np.abs(hx2[:, 1]) <= 1e-9, 1] = 0.0
    hf2 = inv2.reshape(-1, 3).astype(np.int64)
    fused_cid = np.zeros(len(hf2), dtype=np.int64)  # single boolean-fused shell (all 0!)

    pm2 = build_panel_mesh(hx2, hf2, ref_area=3.36, ref_chord=1.0, wake_panels=5, component_id=fused_cid)
    assert get_w1_partition(pm2) is not None
    _, st2, g2, o2 = solve_exact_panel_outlet(pm2, 6.0, wake_mode="fixed", component_id=fused_cid)
    assert torch.unique(g2.te_comp_id[0]).numel() == 2

    d2 = build_derived_features(g2, o2, 6.0, 0.0, 3e6, feature_version="v5")
    front_faces = g2.centers[0, :, 0] < 0.55
    rear_faces = g2.centers[0, :, 0] > 1.25
    # Causal upstream silence on front canard + strong cross-wake normal wash & Uhlman/Schlichting corridor on rear collided wing
    assert float(d2.phys_features[0, front_faces, 10].abs().max()) < 1e-3
    assert float(d2.phys_features[0, rear_faces, 10].abs().max()) > 2e-2
    assert float(d2.phys_features[0, front_faces, 13].abs().max()) < 1e-3
    assert float(d2.phys_features[0, rear_faces, 13].max()) > 1e-2
    assert float(d2.phys_features[0, rear_faces, 14].max()) > 5e-2

    # 3. End-to-end exact HybridAeroModel VJP (W1 fixed wake + v5 fused cross-wake features + F_a head) vs central FD
    torch.manual_seed(17)
    corr = AphynityCorrectionNet(
        backbone="hybrid_k3", width=24, heads=4, layers=2, slices=(6, 4), feature_version="v5"
    ).double()
    with torch.no_grad():
        for p in corr.out_head.parameters():
            p.normal_(mean=0.0, std=0.05)
    hybrid = HybridAeroModel(corr).double()

    v_half = int(pm2.n_half_vertices)
    x0 = torch.tensor(pm2.xyz[:v_half], dtype=torch.float64)
    rng = np.random.default_rng(42)
    direction = torch.tensor(rng.standard_normal(x0.shape), dtype=torch.float64)
    direction[torch.abs(x0[:, 1]) <= 1e-8, 1] = 0.0
    direction = direction / torch.linalg.vector_norm(direction)

    x_leaf = x0.clone().requires_grad_(True)
    gd0, od0, _ = differentiable_exact_panel_outlet(
        pm2, x_leaf, 6.0, mach=0.0, wake_mode="fixed", forward_state=st2, component_id=fused_cid,
    )
    pred0 = hybrid(gd0, 6.0, 0.25, 3e6, panel_outlet=od0)
    loss0 = pred0["CL"].sum() + 2.0 * pred0["CD"].sum() - 0.5 * pred0["CM_y"].sum()
    (grad_x,) = torch.autograd.grad(loss0, x_leaf)
    adj_dir = float((grad_x * direction).sum())

    def _fd_at(h_step: float) -> float:
        with torch.no_grad():
            gp, op, _ = differentiable_exact_panel_outlet(
                pm2, x0 + h_step * direction, 6.0, mach=0.0, wake_mode="fixed", forward_state=st2, component_id=fused_cid,
            )
            gm, om, _ = differentiable_exact_panel_outlet(
                pm2, x0 - h_step * direction, 6.0, mach=0.0, wake_mode="fixed", forward_state=st2, component_id=fused_cid,
            )
            pp = hybrid(gp, 6.0, 0.25, 3e6, panel_outlet=op)
            pm_out = hybrid(gm, 6.0, 0.25, 3e6, panel_outlet=om)
            lp = float(pp["CL"].sum() + 2.0 * pp["CD"].sum() - 0.5 * pp["CM_y"].sum())
            lm = float(pm_out["CL"].sum() + 2.0 * pm_out["CD"].sum() - 0.5 * pm_out["CM_y"].sum())
            return (lp - lm) / (2.0 * h_step)

    # Richardson extrapolation eliminates C^1 piecewise-C^2 clamp hinge O(h) remainder on symmetric grid ties.
    fd_dir = 2.0 * _fd_at(5e-7) - _fd_at(1e-6)
    rel_err = abs(adj_dir - fd_dir) / max(abs(fd_dir), 1e-12)
    assert rel_err < 1e-4, f"Hybrid W1+F2 VJP mismatch vs Richardson FD: adj={adj_dir:.8e}, fd={fd_dir:.8e}, rel={rel_err:.3e}"
