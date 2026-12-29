"""Fast CPU micro-tests for Track 1 v4 Shapley/SAGE interpretability audit contracts."""
from __future__ import annotations

import torch

from panel.neural import (
    AphynityCorrectionNet,
    PanelOutlet,
    PanelSurrogateNet,
    build_derived_features,
    build_geometry_features,
    face_connected_components,
    face_neighbors_k3,
    integrate_surface_loads,
    surface_geometry_from_xyz,
)
from panel.p1_lifting_g1 import make_wing
from tools.neural.audit_shapley_v4 import (
    CORRECTION_V4_GROUPS,
    SURROGATE_V4_GROUPS,
    compute_antithetic_channel_shapley,
    compute_exact_grouped_shapley,
    eval_correction_coalition,
    eval_surrogate_coalition,
)


def _tiny_half_batch():
    w = make_wing(chord_panels=3, span_panels=3, span=2.0, chord=1.0, camber=0.02, thickness=0.10, wake_panels=1, wake_length=4.0)
    mask = w.xyz[w.faces, 1].mean(axis=1) > 0.0
    faces = torch.tensor(w.faces[mask], dtype=torch.long)
    xyz = torch.tensor(w.xyz, dtype=torch.float32)
    # Compact vertices
    used = torch.unique(faces)
    remap = torch.full((len(xyz),), -1, dtype=torch.long)
    remap[used] = torch.arange(len(used))
    xyz_c = xyz[used]
    faces_c = remap[faces]
    nbr, nmask = face_neighbors_k3(faces_c, xyz_c)
    comp = face_connected_components(nbr, nmask)
    g1 = surface_geometry_from_xyz(
        xyz_c, faces_c, neighbors=nbr, neighbor_mask=nmask,
        ref_area=2.0, ref_chord=1.0, ref_point=(0.25, 0.0, 0.0),
        component_id=comp, symmetry_factor=2.0,
    )
    n_f = g1.centers.shape[1]
    cp = torch.linspace(-1.0, 0.5, n_f).unsqueeze(0).repeat(2, 1)
    ue = torch.zeros((2, n_f, 3))
    ue[..., 0] = 1.0
    ue = ue - (ue * g1.normals.expand(2, -1, -1)).sum(-1, keepdim=True) * g1.normals.expand(2, -1, -1)
    phi = torch.linspace(-0.2, 0.2, n_f).unsqueeze(0).repeat(2, 1)
    geom = surface_geometry_from_xyz(
        xyz_c.unsqueeze(0).repeat(2, 1, 1), faces_c,
        neighbors=nbr.unsqueeze(0).repeat(2, 1, 1),
        neighbor_mask=nmask.unsqueeze(0).repeat(2, 1, 1),
        ref_area=torch.tensor([2.0, 2.0]),
        ref_chord=torch.tensor([1.0, 1.0]),
        ref_point=torch.tensor([[0.25, 0.0, 0.0], [0.25, 0.0, 0.0]]),
        component_id=comp.unsqueeze(0).repeat(2, 1),
        symmetry_factor=torch.tensor([2.0, 2.0]),
    )
    outlet = PanelOutlet(cp=cp, u_e=ue, phi=phi)
    alpha = torch.tensor([4.0, 10.0])
    mach = torch.tensor([0.15, 0.45])
    reynolds = torch.tensor([2e6, 5e6])
    return geom, outlet, alpha, mach, reynolds


def test_surrogate_coalition_efficiency_and_null_player():
    torch.manual_seed(0)
    geom, outlet, alpha, mach, _ = _tiny_half_batch()
    model = PanelSurrogateNet(width=16, heads=2, layers=2, slices=(4, 4), use_local_k3=True, edge_width=8, feature_version="v5").eval()
    # Zero out channel 11 (psi_crease) in input projection to test exact null-player axiom
    with torch.no_grad():
        model.preprocess[0].weight[:, 11].zero_()

    gf, gc, _, _ = build_geometry_features(geom, alpha, mach, reynolds=1e6, feature_version="v5")
    x_full = torch.cat((gf, gc[:, None, :2].expand(-1, gf.shape[1], -1)), dim=-1)
    bg = torch.randn((18,)) * 0.2

    ref = model(geom, alpha, mach)
    chk = eval_surrogate_coalition(model, geom, x_full, bg, torch.ones((18,), dtype=torch.bool), alpha)
    assert float((ref.cp - chk["cp"]).abs().max()) < 1e-5
    assert float((ref.u_e - chk["u_e"]).abs().max()) < 1e-5
    assert float((ref.phi - chk["phi"]).abs().max()) < 1e-5

    grp_res, grp_eff = compute_exact_grouped_shapley(
        lambda m: {"CL": eval_surrogate_coalition(model, geom, x_full, bg, m, alpha)["CL"]},
        SURROGATE_V4_GROUPS, 18, ("CL",), (), torch.device("cpu"),
    )
    assert float(grp_eff["CL"]) < 1e-5

    ch_res, ch_eff = compute_antithetic_channel_shapley(
        lambda m, b: {"CL": eval_surrogate_coalition(model, geom, x_full, b, m, alpha)["CL"]},
        [bg, bg * -0.5], 18, ("CL",), (), seed=7, device=torch.device("cpu"),
    )
    assert float(ch_eff["CL"]) < 1e-5
    # Null-player channel 11 must have exact zero attribution
    assert float(ch_res["CL"]["abs"][:, 11].max()) < 1e-6


def test_correction_coalition_efficiency_and_null_player():
    torch.manual_seed(1)
    geom, outlet, alpha, mach, reynolds = _tiny_half_batch()
    corr = AphynityCorrectionNet(
        backbone="hybrid_k3", width=16, heads=2, layers=2, slices=(4, 4),
        edge_width=8, feature_version="v5", suction_saturation=True,
    ).eval()
    # Enable non-zero residual head weights and zero out channel 26 (p_w_wake_cross_n) across all input paths
    with torch.no_grad():
        corr.out_head.weight.normal_(0.0, 0.2)
        corr.preprocess[0].weight[:, 26].zero_()
        for blk in corr.blocks:
            if hasattr(blk, "phys_skip") and blk.phys_skip is not None:
                blk.phys_skip.weight[:, 26 - 16].zero_()

    der = build_derived_features(geom, outlet, alpha, mach, reynolds, feature_version="v5")
    x_full = torch.cat((der.geom_features, der.phys_features, der.global_cond[:, None, :].expand(-1, der.geom_features.shape[1], -1)), dim=-1)
    n_ch = int(x_full.shape[-1])
    assert n_ch == 34
    bg = torch.randn((n_ch,)) * 0.2

    dcp_ref, dcf_ref = corr(geom, der)
    chk = eval_correction_coalition(corr, geom, der, x_full, bg, torch.ones((n_ch,), dtype=torch.bool), alpha)
    assert float((dcp_ref - chk["delta_cp"]).abs().max()) < 1e-5
    assert float((dcf_ref - chk["delta_cf"]).abs().max()) < 1e-5

    grp_res, grp_eff = compute_exact_grouped_shapley(
        lambda m: {"CD": eval_correction_coalition(corr, geom, der, x_full, bg, m, alpha)["CD"] * 1e4},
        CORRECTION_V4_GROUPS, n_ch, ("CD",), (), torch.device("cpu"),
    )
    assert float(grp_eff["CD"]) < 1e-4

    ch_res, ch_eff = compute_antithetic_channel_shapley(
        lambda m, b: {"CD": eval_correction_coalition(corr, geom, der, x_full, b, m, alpha)["CD"] * 1e4},
        [bg, -bg * 0.3], n_ch, ("CD",), (), seed=3, device=torch.device("cpu"),
    )
    assert float(ch_eff["CD"]) < 1e-4
    # Null-player channel 26 (p_w_wake_cross_n) must have exact zero attribution
    assert float(ch_res["CD"]["abs"][:, 26].max()) < 1e-6
