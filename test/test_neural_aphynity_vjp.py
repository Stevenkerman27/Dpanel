"""Phase 0 tests: Arm A/B backbones, APHYNITY H^1/AL loop, and Exact/Fast full geometry VJP."""
from __future__ import annotations

import pytest
import torch

from panel.p1_lifting_g1 import make_wing
from panel.neural import (
    AphynityAugmentedLagrangian,
    AphynityCorrectionNet,
    HybridAeroModel,
    PanelOutlet,
    PanelSurrogateNet,
    VirtualSensorSuite,
    build_derived_features,
    count_parameters,
    differentiable_exact_panel_outlet,
    solve_exact_panel_outlet,
    surface_geometry_from_xyz,
    surface_h1_norm,
)


def _small_wing():
    return make_wing(chord_panels=4, span_panels=4, span=4.0, wake_panels=2)


@pytest.mark.parametrize("backbone", ["no_token", "hybrid_k3"])
def test_zero_init_reduces_to_pure_physics_and_backbones_run(backbone):
    wing = _small_wing()
    _, _, geom, outlet = solve_exact_panel_outlet(
        wing, alpha_deg=4.0, mach=0.3, wake_mode="fixed"
    )
    surrogate = PanelSurrogateNet(width=32, heads=4, layers=2, slices=(8, 4)).double()
    corr = AphynityCorrectionNet(backbone=backbone, width=32, heads=4, layers=2, slices=(8, 4)).double()
    assert count_parameters(corr) > 0

    model = HybridAeroModel(corr, panel_surrogate=surrogate)
    # Exact mode at epoch 0: delta_cp == 0, delta_cf == 0 identically.
    out_exact = model(geom, alpha_deg=4.0, mach=0.3, reynolds=2e6, panel_outlet=outlet, return_balance=True)
    assert out_exact["mode"] == "exact"
    assert torch.allclose(out_exact["delta_cp"], torch.zeros_like(out_exact["delta_cp"]), atol=1e-15)
    assert torch.allclose(out_exact["delta_cf"], torch.zeros_like(out_exact["delta_cf"]), atol=1e-15)
    assert torch.allclose(out_exact["cp"], out_exact["cp_panel"], atol=1e-15)
    assert torch.allclose(out_exact["cf"], out_exact["cf_base"], atol=1e-15)

    # Fast mode: PanelSurrogateNet produces strictly tangential u_e and valid loads.
    out_fast = model(geom, alpha_deg=4.0, mach=0.3, reynolds=2e6, panel_outlet=None, return_balance=True)
    assert out_fast["mode"] == "fast"
    assert float((out_fast["u_e_panel"] * geom.normals).sum(dim=-1).abs().max().detach()) < 1e-12
    assert torch.isfinite(out_fast["loads"]).all()


@pytest.mark.parametrize("backbone", ["no_token", "hybrid_k3"])
@pytest.mark.parametrize("include_normal_dot", [False, True])
def test_fast_mode_geometry_vjp_matches_central_finite_difference(backbone, include_normal_dot):
    torch.manual_seed(7)
    wing = _small_wing()
    xyz0 = torch.tensor(wing.xyz, dtype=torch.float64)
    faces = torch.tensor(wing.faces, dtype=torch.long)

    surrogate = PanelSurrogateNet(
        width=24, heads=4, layers=2, slices=(6, 4),
        use_local_k3=(backbone == "hybrid_k3"),
        include_normal_dot=include_normal_dot,
    ).double().eval()
    corr = AphynityCorrectionNet(
        backbone=backbone, width=24, heads=4, layers=2, slices=(6, 4),
        include_normal_dot=include_normal_dot,
    ).double().eval()
    # Non-zero output head weights so both F_hat_p and F_a actively contribute to gradients.
    with torch.no_grad():
        corr.out_head.weight.normal_(0.0, 0.05)
        corr.out_head.bias.normal_(0.0, 0.01)
    model = HybridAeroModel(corr, panel_surrogate=surrogate).eval()

    def eval_objective(xyz_in: torch.Tensor) -> torch.Tensor:
        geom = surface_geometry_from_xyz(
            xyz_in, faces, ref_area=wing.reference_area, ref_chord=wing.chord
        )
        out = model(geom, alpha_deg=6.0, mach=0.4, reynolds=3e6, panel_outlet=None)
        return out["CL"][0] - 2.5 * out["CD"][0] + 0.7 * out["CM_y"][0]

    xyz_req = xyz0.clone().requires_grad_(True)
    val = eval_objective(xyz_req)
    grad = torch.autograd.grad(val, xyz_req)[0]
    assert torch.isfinite(grad).all()

    # Smooth physical thickness/camber perturbation direction.
    direction = torch.zeros_like(xyz0)
    direction[:, 2] = 0.05 * torch.sin(3.14159 * xyz0[:, 0]) * torch.cos(0.5 * xyz0[:, 1])
    direction[:, 0] = 0.02 * xyz0[:, 2]
    ad_dir = float((grad * direction).sum())

    eps = 1e-6
    with torch.no_grad():
        fd_dir = float((eval_objective(xyz0 + eps * direction) - eval_objective(xyz0 - eps * direction)) / (2.0 * eps))
    rel_err = abs(ad_dir - fd_dir) / max(abs(fd_dir), 1e-8)
    assert rel_err < 1e-5, f"Fast-mode {backbone} VJP mismatch: ad={ad_dir:.8e}, fd={fd_dir:.8e}, rel={rel_err:.3e}"


@pytest.mark.parametrize("mach", [0.0, 0.4])
def test_exact_mode_implicit_adjoint_plus_neural_vjp_matches_fd(mach):
    torch.manual_seed(11)
    wing = _small_wing()
    xyz0 = torch.tensor(wing.xyz, dtype=torch.float64)

    corr = AphynityCorrectionNet(backbone="hybrid_k3", width=24, heads=4, layers=2, slices=(6, 4)).double().eval()
    with torch.no_grad():
        corr.out_head.weight.normal_(0.0, 0.05)
        corr.out_head.bias.normal_(0.0, 0.01)
    model = HybridAeroModel(corr).eval()

    def eval_exact(xyz_in: torch.Tensor) -> torch.Tensor:
        geom, outlet, _ = differentiable_exact_panel_outlet(
            wing, xyz_in, alpha_deg=5.0, mach=mach, wake_mode="fixed"
        )
        out = model(geom, alpha_deg=5.0, mach=mach, reynolds=2e6, panel_outlet=outlet)
        return out["CL"][0] + 1.5 * out["CD"][0] - 0.8 * out["CM_y"][0]

    xyz_req = xyz0.clone().requires_grad_(True)
    val = eval_exact(xyz_req)
    grad = torch.autograd.grad(val, xyz_req)[0]
    assert torch.isfinite(grad).all()

    # Symmetric smooth camber perturbation (preserves spanwise symmetry & valid geometry).
    direction = torch.zeros_like(xyz0)
    direction[:, 2] = 0.04 * (xyz0[:, 0] * (1.0 - xyz0[:, 0]))
    ad_dir = float((grad * direction).sum())

    eps = 1e-5
    with torch.no_grad():
        fd_dir = float((eval_exact(xyz0 + eps * direction) - eval_exact(xyz0 - eps * direction)) / (2.0 * eps))
    rel_err = abs(ad_dir - fd_dir) / max(abs(fd_dir), 1e-8)
    assert rel_err < 1e-4, f"Exact-mode M={mach} VJP mismatch: ad={ad_dir:.8e}, fd={fd_dir:.8e}, rel={rel_err:.3e}"


def test_exact_mode_frozen_filament_free_wake_parity_and_vjp():
    torch.manual_seed(19)
    wing = _small_wing()
    final_mesh, state, geom_fwd, outlet_fwd = solve_exact_panel_outlet(
        wing, alpha_deg=6.0, mach=0.3, wake_mode="free_filament", iterations=4
    )
    assert state["converged"] or state["CL"] > 0.2

    xyz0 = torch.tensor(final_mesh.xyz, dtype=torch.float64)
    geom_ad, outlet_ad, info = differentiable_exact_panel_outlet(
        final_mesh, xyz0, alpha_deg=6.0, mach=0.3, wake_mode="free_filament"
    )
    assert info["wake_mode"] == "free_filament"
    assert torch.allclose(outlet_ad.cp, outlet_fwd.cp, atol=1e-10, rtol=1e-10)
    assert torch.allclose(outlet_ad.u_e, outlet_fwd.u_e, atol=1e-10, rtol=1e-10)

    corr = AphynityCorrectionNet(backbone="no_token", width=16, heads=4, layers=1, slices=(6,)).double().eval()
    with torch.no_grad():
        corr.out_head.weight.normal_(0.0, 0.04)
    model = HybridAeroModel(corr).eval()

    def eval_obj(xyz_in: torch.Tensor) -> torch.Tensor:
        g, o, _ = differentiable_exact_panel_outlet(
            final_mesh, xyz_in, alpha_deg=6.0, mach=0.3, wake_mode="free_filament"
        )
        out = model(g, alpha_deg=6.0, mach=0.3, reynolds=2e6, panel_outlet=o)
        return out["CL"][0] + 0.5 * out["CM_y"][0]

    xyz_req = xyz0.clone().requires_grad_(True)
    grad = torch.autograd.grad(eval_obj(xyz_req), xyz_req)[0]
    direction = torch.zeros_like(xyz0)
    direction[:, 2] = 0.03 * (xyz0[:, 0] * (1.0 - xyz0[:, 0]))
    ad_dir = float((grad * direction).sum())
    eps = 1e-5
    with torch.no_grad():
        fd_dir = float((eval_obj(xyz0 + eps * direction) - eval_obj(xyz0 - eps * direction)) / (2.0 * eps))
    rel_err = abs(ad_dir - fd_dir) / max(abs(fd_dir), 1e-8)
    assert rel_err < 1e-4, f"Frozen free-wake VJP mismatch: ad={ad_dir:.8e}, fd={fd_dir:.8e}, rel={rel_err:.3e}"


def test_synthetic_aphynity_virtual_sensor_mixed_supervision_loop():
    """Verify APHYNITY H^1 + AL with mixed surface + integral-only synthetic RANS data."""
    torch.manual_seed(123)
    wing = _small_wing()
    # 3 operating points on the same wing:
    #   case 0: attached low-M (2 deg, M=0.15) -> true residual == 0 (surface + integral)
    #   case 1: high-alpha stall + compressibility (14 deg, M=0.50) -> smooth suction loss & Cf drop (surface + integral)
    #   case 2: mid-alpha (10 deg, M=0.35) -> supervised ONLY by integral (CL, CD) virtual sensor!
    conds = [(2.0, 0.15, 3e6), (14.0, 0.50, 3e6), (10.0, 0.35, 3e6)]
    geoms, outlets = [], []
    for alpha, mach, _ in conds:
        _, _, g, o = solve_exact_panel_outlet(wing, alpha_deg=alpha, mach=mach, wake_mode="fixed")
        geoms.append(g)
        outlets.append(o)

    # Stack into a single batch of B=3.
    batch_geom = surface_geometry_from_xyz(
        torch.tensor(wing.xyz, dtype=torch.float64).unsqueeze(0).expand(3, -1, -1).contiguous(),
        torch.tensor(wing.faces, dtype=torch.long),
        ref_area=wing.reference_area,
        ref_chord=wing.chord,
    )
    batch_outlet = PanelOutlet(
        cp=torch.cat([o.cp for o in outlets], dim=0),
        u_e=torch.cat([o.u_e for o in outlets], dim=0),
    )
    alphas = torch.tensor([c[0] for c in conds], dtype=torch.float64)
    machs = torch.tensor([c[1] for c in conds], dtype=torch.float64)
    res_re = torch.tensor([c[2] for c in conds], dtype=torch.float64)

    derived0 = build_derived_features(batch_geom, batch_outlet, alphas, machs, res_re)
    # Synthetic ground-truth residual: 0 for case 0; smooth suction-side separation for cases 1 & 2.
    upper_mask = (batch_geom.normals[..., 2] > 0.0).to(dtype=torch.float64)
    x_coord = batch_geom.centers[..., 0].clamp(0.0, 1.0)
    stall_strength = torch.tensor([0.0, 1.0, 0.45], dtype=torch.float64)[:, None]
    true_dcp = stall_strength * upper_mask * (0.45 * (1.0 - x_coord).square() + 0.15 * x_coord)
    true_dcf = -0.6 * stall_strength.unsqueeze(-1) * upper_mask.unsqueeze(-1) * derived0.cf_base

    true_cp = derived0.cp_panel + true_dcp
    true_cf = derived0.cf_base + true_dcf

    from panel.neural.sensors import integrate_surface_loads

    true_loads = integrate_surface_loads(true_cp, true_cf, batch_geom, alphas)["loads"]
    targets = {
        "surface_cp": true_cp,
        "has_surface_cp": torch.tensor([True, True, False]),   # case 2 has NO surface Cp!
        "surface_cf": true_cf,
        "has_surface_cf": torch.tensor([True, True, False]),   # case 2 has NO surface Cf!
        "integral_loads": true_loads,
        "integral_mask": torch.tensor([[True, True, True], [True, True, True], [True, True, False]]),
    }

    corr = AphynityCorrectionNet(backbone="hybrid_k3", width=32, heads=4, layers=2, slices=(8, 4)).double()
    model = HybridAeroModel(corr)
    sensors = VirtualSensorSuite()
    al = AphynityAugmentedLagrangian(
        tolerances={"surface_cp": 5e-4, "surface_cf": 5e-3, "integral": 5e-4},
        init_lambda=25.0,
        rho=40.0,
    )
    opt = torch.optim.Adam(corr.parameters(), lr=3e-3)

    init_out = model(batch_geom, alphas, machs, res_re, panel_outlet=batch_outlet)
    init_err_cl = float((init_out["CL"] - true_loads[:, 0]).abs().max().detach())

    for step in range(140):
        opt.zero_grad()
        out = model(batch_geom, alphas, machs, res_re, panel_outlet=batch_outlet, return_balance=True)
        sens = sensors.evaluate(out["cp"], out["cf"], batch_geom, alphas, targets)
        h1 = surface_h1_norm(out["delta_cp"], out["delta_cf"], batch_geom, gamma_smooth=0.05)
        obj = al.compute_objective(h1["h1"], sens["losses"], sens["active"], slice_balance=out["slice_balance"])
        obj["total"].backward()
        opt.step()
        if (step + 1) % 20 == 0:
            al.dual_step({k: float(v.detach()) for k, v in sens["losses"].items() if sens["active"].get(k)})

    with torch.no_grad():
        final = model(batch_geom, alphas, machs, res_re, panel_outlet=batch_outlet)
        final_err_cl = float((final["CL"] - true_loads[:, 0]).abs().max())
        case2_cl_err = float((final["CL"][2] - true_loads[2, 0]).abs())
        case2_cd_err = float((final["CD"][2] - true_loads[2, 1]).abs())

        # Attached case 0 residual must remain far smaller than stall case 1 residual (APHYNITY!).
        att_norm = float(final["delta_cp"][0].square().mean().sqrt())
        stall_norm = float(final["delta_cp"][1].square().mean().sqrt())

        # Integral-only case 2 surface residual must stay spatially smooth (no checkerboard).
        h1_case2 = surface_h1_norm(
            final["delta_cp"][2:3], final["delta_cf"][2:3],
            surface_geometry_from_xyz(
                torch.tensor(wing.xyz, dtype=torch.float64),
                torch.tensor(wing.faces, dtype=torch.long),
                ref_area=wing.reference_area, ref_chord=wing.chord,
            ),
        )

    assert final_err_cl < 0.25 * init_err_cl, f"CL error failed to drop: {init_err_cl:.4f} -> {final_err_cl:.4f}"
    assert case2_cl_err < 0.02 and case2_cd_err < 0.01
    assert att_norm < 0.35 * stall_norm, f"APHYNITY minimal-action failed: att={att_norm:.4f}, stall={stall_norm:.4f}"
    assert torch.isfinite(h1_case2["grad"]) and float(h1_case2["grad"]) < 5.0

    # Verify dual_step raises multiplier above tolerance and lowers below tolerance.
    lam_before = al.lambdas["integral"]
    al.dual_step({"integral": 0.1})
    assert al.lambdas["integral"] > lam_before
    al.dual_step({"integral": 0.0})
    assert al.lambdas["integral"] < 1e4


@pytest.mark.parametrize("use_k3", [False, True])
def test_surrogate_sobolev_vjp_double_backward_and_exact_load_gradients(use_k3):
    import math
    import numpy as np
    from panel.neural import build_panel_mesh, compute_exact_panel_load_gradients, face_neighbors_k3
    from panel.universal_mesher import mesh_sections_universal
    from tools.neural.train_correction import PrecomputedAeroDataset, _collate_cases
    from tools.neural.train_surrogate import _surrogate_loss, evaluate_surrogate
    from torch.utils.data import DataLoader

    ys_s = np.array([0.0, 0.8, 1.6], dtype=np.float64)
    u_s = np.linspace(0.0, 1.0, 25)
    yt_s = 0.55 * (0.2969 * np.sqrt(u_s) - 0.1260 * u_s - 0.3516 * u_s**2 + 0.2843 * u_s**3 - 0.1036 * u_s**4)
    yt_s[0] = yt_s[-1] = 0.0
    yc_s = 0.02 * np.sin(math.pi * u_s)
    xu_stack = np.vstack([0.15 * y + u_s * (1.0 - 0.15 * y) for y in ys_s])
    zu_stack = np.vstack([(yc_s + yt_s) * (1.0 - 0.15 * y) for y in ys_s])
    zl_stack = np.vstack([(yc_s - yt_s) * (1.0 - 0.15 * y) for y in ys_s])
    xh, fh = mesh_sections_universal(
        ys_s, xu_stack, zu_stack, xu_stack, zl_stack, target_faces=180, half_model=True
    )
    wing = build_panel_mesh(xh, fh, ref_area=2.8, ref_chord=0.9, ref_point=(0.25, 0.0, 0.0), symmetry=True)
    final_mesh, st, _, outlet = solve_exact_panel_outlet(
        wing, alpha_deg=5.0, mach=0.3, wake_mode="free_filament", iterations=6
    )
    loads, g_xyz, _ = compute_exact_panel_load_gradients(
        final_mesh, alpha_deg=5.0, mach=0.3, wake_mode="free_filament", forward_state=st
    )
    assert loads.shape == (3,) and g_xyz.shape == (3, len(xh), 3)
    assert torch.isfinite(g_xyz).all() and float(g_xyz[0].abs().sum()) > 0.0

    # Pack a 1-case synthetic half-model shard record meeting the valid_free_teacher / valid_teacher_vjp contract.
    nbr, nmask = face_neighbors_k3(fh, xh)
    n_f = len(fh)
    rec = {
        "geom_name": "wing_0",
        "case_name": "c0",
        "alpha_deg": 5.0,
        "mach": 0.3,
        "reynolds": 2e6,
        "wake_mode": "free_filament",
        "free_wake_status": str(st["free_wake_status"]),
        "converged": bool(st["converged"]),
        "has_panel_valid": bool(st["converged"] and st["free_wake_status"] == "completed"),
        "half_model": True,
        "symmetry": True,
        "symmetry_factor": 2.0,
        "has_valid_vjp": True,
        "xyz": torch.tensor(xh, dtype=torch.float32),
        "faces": torch.tensor(fh, dtype=torch.int32),
        "neighbors": nbr.to(torch.int32),
        "neighbor_mask": nmask.to(torch.bool),
        "cp_panel": outlet.cp[0].to(torch.float32),
        "u_e_panel": outlet.u_e[0].to(torch.float32),
        "cp_rans": outlet.cp[0].to(torch.float32),
        "cf_rans": torch.zeros((n_f, 3), dtype=torch.float32),
        "loads_rans": loads.to(torch.float32),
        "load_grad_xyz": g_xyz.to(torch.float32),
    }
    loader = DataLoader(PrecomputedAeroDataset([rec]), batch_size=1, collate_fn=_collate_cases)
    batch = next(iter(loader))
    assert bool(batch["has_vjp"].all())

    model = PanelSurrogateNet(width=24, heads=4, layers=2, slices=(6, 4), use_local_k3=use_k3, edge_width=12)
    ld = _surrogate_loss(model, batch, vjp_weight=0.25)
    assert torch.isfinite(ld["vjp"]) and float(ld["vjp"].detach()) > 0.0
    ld["total"].backward()
    grad_norm = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0 and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    metrics = evaluate_surrogate(model, loader, torch.device("cpu"))
    assert "vjp_cos_CL" in metrics and "vjp_rel_l2" in metrics and "cp_main_rmse" in metrics
    assert -1.0 <= metrics["vjp_cos_CL"] <= 1.0


def test_direct_net_vjp_and_head_ablation_and_swap_loss(tmp_path):
    from panel.neural import (
        AphynityCorrectionNet,
        DirectAeroNet,
        HybridAeroModel,
        PanelSurrogateNet,
        VirtualSensorSuite,
        build_derived_features,
        face_neighbors_k3,
    )
    from tools.neural.precompute_engine import AeroCaseSpec, precompute_cases
    from tools.neural.train_direct import _teacher_approx_vertex_gradient
    from tools.neural.train_surrogate import _surrogate_loss
    from tools.neural.training_common import PrecomputedAeroDataset, _collate_cases, evaluate_model
    from torch.utils.data import DataLoader

    wing = _small_wing()
    # 1. Verify dataset-agnostic precompute_engine runs on a generic non-BlendedNet wing mesh.
    spec = AeroCaseSpec(
        dataset="synthetic_test",
        split="train",
        case_name="syn_0",
        geom_name="wing_0",
        alpha_deg=4.0,
        mach=0.25,
        reynolds=2e6,
        ref_area=float(wing.reference_area),
        ref_chord=float(wing.chord),
        ref_point=(0.0, 0.0, 0.0),
        symmetry=True,
        loads_rans=(0.35, 0.02, -0.05),
        mesh_loader=lambda: (wing.xyz, wing.faces[wing.xyz[wing.faces, 1].mean(1) > 0]),
        surface_loader=None,
    )
    summary = precompute_cases(
        [spec],
        tmp_path / "pre",
        "train",
        dataset_config={"kind": "unit_test"},
        device="cpu",
        wake_mode="fixed",
        compute_vjp=True,
    )
    assert summary["solved_this_run"] == 1 and summary["valid_vjp_this_run"] == 1

    # 2. Verify AphynityCorrectionNet head_mode & correct_mode ablations.
    _, _, geom_d, outlet_d = solve_exact_panel_outlet(wing, alpha_deg=4.0, mach=0.25, wake_mode="fixed")
    derived = build_derived_features(geom_d, outlet_d, 4.0, 0.25, 2e6)
    for hm, cm in (("additive", "both"), ("kirchhoff", "cf_only"), ("kirchhoff", "cp_only")):
        net = AphynityCorrectionNet(
            backbone="hybrid_k3", width=16, heads=2, layers=1, slices=(4,),
            include_normal_dot=True, head_mode=hm, correct_mode=cm,
        ).double()
        with torch.no_grad():
            net.out_head.weight.fill_(0.05)
            net.out_head.bias.fill_(0.05)
        with torch.no_grad():
            dcp, dcf = net(geom_d, derived)
        if cm == "cf_only":
            assert float(dcp.abs().max()) == 0.0 and float(dcf.abs().max()) > 0.0
        elif cm == "cp_only":
            assert float(dcf.abs().max()) == 0.0 and float(dcp.abs().max()) > 0.0
        else:
            assert float(dcp.abs().max()) > 0.0 and float(dcf.abs().max()) > 0.0

    # 3. Verify DirectAeroNet exact AD vs FD vertex VJP and strict tangential Cf.
    dnet = DirectAeroNet(width=20, heads=4, layers=2, slices=(6, 4), use_local_k3=True, edge_width=10).double().eval()
    xyz0 = torch.tensor(wing.xyz, dtype=torch.float64)
    faces_t = torch.tensor(wing.faces, dtype=torch.long)
    nbr, nmask = face_neighbors_k3(wing.faces)
    dx = torch.zeros_like(xyz0)
    dx[:, 2] = 0.02 * torch.sin(3.0 * xyz0[:, 0])
    xyz_req = xyz0.clone().requires_grad_(True)
    g_req = surface_geometry_from_xyz(
        xyz_req, faces_t, neighbors=nbr, neighbor_mask=nmask,
        ref_area=float(wing.reference_area), ref_chord=float(wing.chord),
    )
    out = dnet(g_req, 4.0, 0.25, 2e6)
    # Strict wall tangency cf · n == 0.
    assert float((out["cf"] * g_req.normals).sum(dim=-1).abs().max().detach()) < 1e-12
    (g_cl,) = torch.autograd.grad(out["CL"][0], xyz_req)
    ad_dir = float((g_cl * dx).sum())
    eps = 1e-6
    with torch.no_grad():
        gp = surface_geometry_from_xyz(xyz0 + eps * dx, faces_t, neighbors=nbr, neighbor_mask=nmask, ref_area=float(wing.reference_area), ref_chord=float(wing.chord))
        gm = surface_geometry_from_xyz(xyz0 - eps * dx, faces_t, neighbors=nbr, neighbor_mask=nmask, ref_area=float(wing.reference_area), ref_chord=float(wing.chord))
        fd_dir = float((dnet(gp, 4.0, 0.25, 2e6)["CL"][0] - dnet(gm, 4.0, 0.25, 2e6)["CL"][0]) / (2.0 * eps))
    assert abs(ad_dir - fd_dir) / max(abs(fd_dir), 1e-6) < 1e-4

    # 4. Verify frozen-F_a swap loss & teacher approx vertex gradient flow cleanly on sharded records.
    rec = torch.load(tmp_path / "pre" / "shards" / "train" / "shard_0000.pt", weights_only=False)[0]
    loader = DataLoader(PrecomputedAeroDataset([rec]), batch_size=1, collate_fn=_collate_cases)
    batch = next(iter(loader))

    corr_f = AphynityCorrectionNet(backbone="hybrid_k3", width=16, heads=2, layers=1, slices=(4,), include_normal_dot=True)
    with torch.no_grad():
        corr_f.out_head.weight.fill_(0.02)
    for p in corr_f.parameters():
        p.requires_grad_(False)
    frozen_h = HybridAeroModel(corr_f).eval()

    surr = PanelSurrogateNet(width=16, heads=2, layers=1, slices=(4,), use_local_k3=True, edge_width=8, include_normal_dot=True)
    ld = _surrogate_loss(surr, batch, vjp_weight=0.1, swap_weight=1.0, frozen_hybrid=frozen_h)
    assert torch.isfinite(ld["swap"]) and float(ld["swap"].detach()) > 0.0
    ld["total"].backward()
    assert all(p.grad is None for p in corr_f.parameters())
    assert sum(float(p.grad.abs().sum()) for p in surr.parameters() if p.grad is not None) > 0.0

    g_teacher = _teacher_approx_vertex_gradient(frozen_h, batch)
    assert g_teacher.shape == batch["load_grad_xyz"].shape and torch.isfinite(g_teacher).all()

    # 5. Verify unified evaluate_model supports DirectAeroNet seamlessly.
    em = evaluate_model(dnet.float(), loader, VirtualSensorSuite(), torch.device("cpu"), return_per_case=True)
    assert em["count"] == 1 and "CD_pressure_counts_mae" in em and len(em["per_case"]) == 1


def test_aphynity_suction_saturation_backward_compat_and_vjp():
    from panel.neural import (
        AphynityCorrectionNet,
        HybridAeroModel,
        PanelOutlet,
        PanelSurrogateNet,
        build_derived_features,
        surface_geometry_from_xyz,
        surface_h1_norm,
    )

    wing = _small_wing()
    xyz = torch.tensor(wing.xyz, dtype=torch.float64)
    faces = torch.tensor(wing.faces, dtype=torch.long)
    geom = surface_geometry_from_xyz(xyz, faces, ref_area=wing.reference_area, ref_chord=wing.chord)
    n_f = geom.centers.shape[1]

    # Legacy checkpoint compatibility: missing suction_saturation defaults to False.
    legacy_cfg = dict(
        backbone="hybrid_k3", width=16, heads=2, layers=1, slices=(4,),
        include_normal_dot=True, feature_version="v5",
    )
    net_leg = AphynityCorrectionNet(**legacy_cfg).double()
    assert net_leg.suction_saturation is False
    cp_spike = torch.full((1, n_f), -450.0, dtype=torch.float64)
    u_spike = torch.zeros((1, n_f, 3), dtype=torch.float64)
    u_spike[..., 0] = 1.0
    out_leg = HybridAeroModel(net_leg)(geom, 18.0, 0.25, 3e6, panel_outlet=PanelOutlet(cp=cp_spike, u_e=u_spike))
    assert float(out_leg["cp"].min()) < -400.0

    # Saturation enabled: cp_hat is bounded even at epoch-0 zero-init, delta_cp stays small in H^1.
    net_sat = AphynityCorrectionNet(**legacy_cfg, suction_saturation=True).double()
    assert net_sat.config["suction_saturation"] is True
    hyb_sat = HybridAeroModel(net_sat, panel_surrogate=PanelSurrogateNet(width=16, heads=2, layers=1, slices=(4,), use_local_k3=True, feature_version="v5").double())
    out_sat = hyb_sat(geom, 18.0, 0.25, 3e6, panel_outlet=PanelOutlet(cp=cp_spike, u_e=u_spike))
    assert float(out_sat["cp"].min()) >= -12.1
    assert float(out_sat["cp_panel"].min()) == -450.0
    assert float(out_sat["cp_panel_base"].min()) >= -12.1
    assert float(surface_h1_norm(out_sat["delta_cp"], out_sat["delta_cf"], geom)["h1"]) < 1e-12

    # VJP finite-difference check in Exact Mode with raw cp=-450 & Fast Mode.
    with torch.no_grad():
        net_sat.out_head.weight.normal_(0.0, 0.03)
        net_sat.out_head.bias.normal_(0.0, 0.01)
    direction = torch.zeros_like(xyz)
    direction[:, 2] = 0.03 * torch.sin(3.0 * xyz[:, 0])
    for mode_fast in (False, True):
        def _obj(x_in: torch.Tensor) -> torch.Tensor:
            gm = surface_geometry_from_xyz(x_in, faces, ref_area=wing.reference_area, ref_chord=wing.chord)
            po = None if mode_fast else PanelOutlet(cp=cp_spike, u_e=u_spike)
            res = hyb_sat(gm, 18.0, 0.25, 3e6, panel_outlet=po)
            return res["CL"][0] - 1.5 * res["CD"][0] + 0.5 * res["CM_y"][0]

        xr = xyz.clone().requires_grad_(True)
        (g_ad,) = torch.autograd.grad(_obj(xr), xr)
        assert torch.isfinite(g_ad).all()
        with torch.no_grad():
            fd = float((_obj(xyz + 1e-6 * direction) - _obj(xyz - 1e-6 * direction)) / 2e-6)
        ad = float((g_ad.detach() * direction).sum())
        assert abs(ad - fd) / max(abs(fd), 1e-6) < 1e-4


def test_zero_leakage_group_oob_mahalanobis_and_calibrated_risk_monitor():
    from panel.neural import (
        AphynityCorrectionNet,
        CalibratedRiskMonitor,
        HybridAeroModel,
        MahalanobisTrustMonitor,
        PanelOutlet,
        build_risk_summary,
        risk_feature_dim,
        surface_geometry_from_xyz,
    )

    torch.manual_seed(7)
    n_g, per_g = 25, 4
    n = n_g * per_g
    d_maha = 33
    d_risk = risk_feature_dim("v5")
    assert d_risk == 46

    x_maha = torch.randn((n, d_maha), dtype=torch.float64)
    gids = [f"ds:geom_{i // per_g}" for i in range(n)]

    # Group-OOB Mahalanobis calibration without val_summaries, evaluated on unseen held-out points.
    x_maha_val = torch.randn((n, d_maha), dtype=torch.float64)
    tm = MahalanobisTrustMonitor(d_maha, confidence_quantile=0.90)
    tm.fit(x_maha, val_summaries=None, group_ids=gids)
    assert bool(tm.fitted)
    out_m = tm(x_maha_val)
    ood_frac = float(out_m["ood_warning"].float().mean())
    assert 0.01 <= ood_frac < 0.30

    # Synthetic heteroscedastic risk targets correlated with feature 24 (|sin(alpha)|) and residual.
    x_risk = torch.randn((n, d_risk), dtype=torch.float64)
    sig = 1.2 * x_risk[:, 32] + 0.9 * x_risk[:, 33]
    cd_err = torch.exp(2.0 + 0.9 * sig + 0.1 * torch.randn(n, dtype=torch.float64)) - 1.0
    cd_err = cd_err.clamp_min(0.0)
    cp_rmse = (0.04 + 0.03 * torch.sigmoid(sig)).clamp_min(0.001)

    rm = CalibratedRiskMonitor(d_risk, threshold_counts=25.0, conformal_quantile=0.75, ood_slope_counts=10.0)
    diag = rm.fit(x_risk, cd_err, cp_rmse=cp_rmse, group_ids=gids)
    assert bool(rm.fitted)
    assert diag["oob_r2_log_cd"] > 0.6

    # Monotone increase with mahalanobis_excess.
    pred_in = rm(x_risk[:5], mahalanobis_excess=torch.zeros(5, dtype=torch.float64))
    pred_ood = rm(x_risk[:5], mahalanobis_excess=torch.full((5,), 2.0, dtype=torch.float64))
    assert torch.all(pred_ood["pred_cd_err_counts"] > pred_in["pred_cd_err_counts"] + 19.0)

    # End-to-end smooth gradient d(risk_penalty)/d(xyz) through HybridAeroModel.
    wing = _small_wing()
    xyz = torch.tensor(wing.xyz, dtype=torch.float64, requires_grad=True)
    faces = torch.tensor(wing.faces, dtype=torch.long)
    geom = surface_geometry_from_xyz(xyz, faces, ref_area=wing.reference_area, ref_chord=wing.chord)
    n_f = geom.centers.shape[1]
    corr = AphynityCorrectionNet(
        backbone="hybrid_k3", width=16, heads=2, layers=1, slices=(4,),
        include_normal_dot=True, feature_version="v5", suction_saturation=True,
    ).double()
    with torch.no_grad():
        corr.out_head.weight.normal_(0.0, 0.02)
    hyb = HybridAeroModel(corr).double()
    hyb.trust_monitor.fit(torch.randn((20, d_maha), dtype=torch.float64), group_ids=[f"g{i}" for i in range(20)])
    hyb.risk_monitor.fit(x_risk.float(), cd_err.float(), cp_rmse=cp_rmse.float(), group_ids=gids)
    out_h = hyb(
        geom, 8.0, 0.3, 2e6,
        panel_outlet=PanelOutlet(cp=torch.zeros((1, n_f), dtype=torch.float64), u_e=torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).expand(1, n_f, 3).clone()),
    )
    assert out_h["guards"]["risk_monitor_calibrated"] is True
    assert "combined_guard_warning" in out_h["guards"]
    out_h["guards"]["risk_penalty"].sum().backward()
    assert torch.isfinite(xyz.grad).all()
    assert float(xyz.grad.abs().sum()) > 0.0


@pytest.mark.parametrize("mach", [0.0, 0.25])
def test_batched_3rhs_vjp_and_half_target_galerkin_parity(mach):
    import math
    import numpy as np
    from panel.neural import build_panel_mesh, compute_exact_panel_load_gradients, integrate_surface_loads
    from panel.p1_cst_gradient import galerkin_operators
    from panel.universal_mesher import mesh_sections_universal

    ys_s = np.array([0.0, 0.8, 1.6], dtype=np.float64)
    u_s = np.linspace(0.0, 1.0, 25)
    yt_s = 0.55 * (0.2969 * np.sqrt(u_s) - 0.1260 * u_s - 0.3516 * u_s**2 + 0.2843 * u_s**3 - 0.1036 * u_s**4)
    yt_s[0] = yt_s[-1] = 0.0
    yc_s = 0.02 * np.sin(math.pi * u_s)
    xu_stack = np.vstack([0.15 * y + u_s * (1.0 - 0.15 * y) for y in ys_s])
    zu_stack = np.vstack([(yc_s + yt_s) * (1.0 - 0.15 * y) for y in ys_s])
    zl_stack = np.vstack([(yc_s - yt_s) * (1.0 - 0.15 * y) for y in ys_s])
    xh, fh = mesh_sections_universal(
        ys_s, xu_stack, zu_stack, xu_stack, zl_stack, target_faces=180, half_model=True
    )
    pm = build_panel_mesh(xh, fh, ref_area=2.8, ref_chord=0.9, ref_point=(0.25, 0.0, 0.0), symmetry=True)

    # 1. Verify half_tests=True sliced target Galerkin matches masked full-span reference to < 1e-13
    xyz_full = torch.tensor(pm.xyz, dtype=torch.float64)
    wake_full = torch.tensor(np.concatenate([g.wake_xyz for g in pm.groups]), dtype=torch.float64)
    _, _, _, A_h, W_h, b_h, m_h, _ = galerkin_operators(pm, xyz_full, wake_xyz=wake_full, build_grad=False, half_tests=True)
    _, _, _, A_f, W_f, b_f, m_f, _ = galerkin_operators(pm, xyz_full, wake_xyz=wake_full, build_grad=False, half_tests=False)
    from panel.p1_symmetry import symmetry_maps
    idx_s, gam_s = symmetry_maps(pm)
    P = torch.nn.functional.one_hot(torch.as_tensor(idx_s, dtype=torch.long), int(idx_s.max()) + 1).double()
    G = torch.as_tensor(gam_s, dtype=torch.float64)
    assert torch.allclose(P.T @ A_h @ P, P.T @ A_f @ P, atol=1e-12, rtol=1e-12)
    assert torch.allclose(P.T @ W_h @ G, P.T @ W_f @ G, atol=1e-12, rtol=1e-12)
    # Column 1 (y-axis) cancels across y <-> -y for beta=0 symmetric flow; columns [0, 2] match exactly.
    assert torch.allclose(P.T @ b_h[:, [0, 2]], P.T @ b_f[:, [0, 2]], atol=1e-12, rtol=1e-12)
    assert torch.allclose(P.T @ m_h @ P, P.T @ m_f @ P, atol=1e-12, rtol=1e-12)

    # 2. Verify batched 3-RHS compute_exact_panel_load_gradients matches 3-loop autograd.grad to < 1e-12
    loads_bat, grads_bat, _ = compute_exact_panel_load_gradients(pm, alpha_deg=5.0, mach=mach, wake_mode="fixed")
    xyz_ref = torch.tensor(pm.xyz[: len(xh)], dtype=torch.float64, requires_grad=True)
    geom_ref, out_ref, _ = differentiable_exact_panel_outlet(pm, xyz_ref, alpha_deg=5.0, mach=mach, wake_mode="fixed")
    loads_ref = integrate_surface_loads(out_ref.cp, torch.zeros_like(out_ref.u_e), geom_ref, 5.0)["loads"][0]
    grads_ref = torch.stack(
        [torch.autograd.grad(loads_ref[k], xyz_ref, retain_graph=(k < 2))[0].detach() for k in range(3)],
        dim=0,
    )
    assert torch.allclose(loads_bat, loads_ref.detach(), atol=1e-12, rtol=1e-12)
    max_diff = float((grads_bat - grads_ref).abs().max())
    assert max_diff < 1e-12, f"M={mach} batched 3-RHS VJP mismatch: max_diff={max_diff:.3e}"


