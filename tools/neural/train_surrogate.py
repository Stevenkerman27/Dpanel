"""Phase 3 / Route D1 trainer for the fast panel surrogate F_hat_p with optional swap-consistency.

Trains ``PanelSurrogateNet`` on exact DPanel 4-channel ``PanelOutlet(cp, u_e)``
shards (zero RANS required for base training), combining:
  - Area-weighted ``asinh``-MSE on ``cp_panel`` and tangential ``u_e_panel``;
  - Surface ``K=3`` neighbor gradient consistency (preserves sharp ``grad_s(Cp)``);
  - Inviscid integrated loads ``(CL, CDp, CMy)`` consistency;
  - Optional Sobolev exact VJP supervision (``--vjp-weight``);
  - Optional frozen-F_a swap-consistency regularization (``--swap-weight`` with
    ``--correction-ckpt``), directly suppressing Exact->Fast cascade amplification
    without modifying the shared frozen APHYNITY correction head F_a.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from panel.neural.features import trailing_edge_jump
from panel.neural import (
    AphynityCorrectionNet,
    HybridAeroModel,
    PanelSurrogateNet,
    SurfaceGeometry,
    VirtualSensorSuite,
    build_derived_features,
    build_geometry_features,
    count_parameters,
    fit_masked_zscore,
    gothert_transform_surface_geometry,
    integrate_surface_loads,
    pool_trust_summary,
    project_tangential,
    surface_gradient_k3,
)
from tools.neural.precompute_engine import TRAINING_WAKE_MODE, valid_teacher_vjp
from tools.neural.training_common import (
    require_powered_features,
    PrecomputedAeroDataset,
    _asinh_mse,
    _build_diff_geom,
    _collate_cases,
    _to_device,
    _vjp_gradient_metrics,
    assert_cv_ckpt_compatible,
    build_balanced_sampler,
    evaluate_model,
    file_sha256,
    fit_calibrated_risk_monitor,
    load_multi_dataset_records,
    load_split_records,
    load_unified_cv_records,
    restore_al_from_ckpt,
)


@torch.no_grad()
def _fit_surrogate_normalizers(model: PanelSurrogateNet, loader: DataLoader, device: torch.device) -> None:
    in_sum = in_sq = out_sum = out_sq = None
    count = 0
    is_gw = bool(getattr(model, "gothert_wrapper", False))
    for raw in loader:
        b = _to_device(raw, device)
        g = b["geom"]
        valid = g.valid
        geom_g, geom_feat, inviscid_cond, alpha_g_deg, beta = model.build_surrogate_inputs(
            g, b["alpha_deg"], b.get("panel_mach", b["mach"])
        )
        cond_exp = inviscid_cond[:, None, :].expand(-1, geom_feat.shape[1], -1)
        x_raw = torch.cat((geom_feat, cond_exp), dim=-1)[valid].double()

        if is_gw:
            b2 = (beta * beta).clamp_min(1e-6)
            cp_tgt = b["outlet"].cp * b2[:, None]
            a_rad = torch.deg2rad(b["alpha_deg"])
            ag_rad = torch.deg2rad(alpha_g_deg)
            u_inf_phys = torch.stack((torch.cos(a_rad), torch.zeros_like(a_rad), torch.sin(a_rad)), dim=-1)
            u_inf_g = torch.stack((torch.cos(ag_rad), torch.zeros_like(ag_rad), torch.sin(ag_rad)), dim=-1)
            u_scale = torch.stack((b2, beta, beta), dim=-1)
            u_g_raw = u_inf_g[:, None, :] + (b["outlet"].u_e - u_inf_phys[:, None, :]) * u_scale[:, None, :]
            u_tgt = project_tangential(u_g_raw, geom_g.normals)
            y_parts = [cp_tgt.unsqueeze(-1), u_tgt]
            if getattr(model, "predict_phi", False):
                phi_t = b["outlet"].phi if b["outlet"].phi is not None else torch.zeros_like(b["outlet"].cp)
                y_parts.append((phi_t * b2[:, None]).unsqueeze(-1))
        else:
            y_parts = [b["outlet"].cp.unsqueeze(-1), b["outlet"].u_e]
            if getattr(model, "predict_phi", False):
                phi_t = b["outlet"].phi if b["outlet"].phi is not None else torch.zeros_like(b["outlet"].cp)
                y_parts.append(phi_t.unsqueeze(-1))

        y_raw = torch.cat(y_parts, dim=-1)[valid].double()
        if in_sum is None:
            in_sum, in_sq = x_raw.sum(0), x_raw.square().sum(0)
            out_sum, out_sq = y_raw.sum(0), y_raw.square().sum(0)
        else:
            in_sum += x_raw.sum(0)
            in_sq += x_raw.square().sum(0)
            out_sum += y_raw.sum(0)
            out_sq += y_raw.square().sum(0)
        count += int(x_raw.shape[0])

    in_mean, in_std = fit_masked_zscore(in_sum, in_sq, count, zero_std_tol=1e-3)
    out_mean, out_std = fit_masked_zscore(out_sum, out_sq, count, zero_std_tol=1e-3)

    model.in_mean.copy_(in_mean.to(model.in_mean))
    model.in_std.copy_(in_std.to(model.in_std))
    model.out_mean.copy_(out_mean.to(model.out_mean))
    model.out_std.copy_(out_std.to(model.out_std))


def _load_frozen_hybrid(correction_ckpt_path: Path, device: torch.device) -> tuple[HybridAeroModel, dict]:
    ckpt = torch.load(correction_ckpt_path, map_location=device, weights_only=False)
    corr = AphynityCorrectionNet(**ckpt["model_config"]).to(device)
    corr.load_state_dict(ckpt["correction_head"])
    corr.eval()
    for p in corr.parameters():
        p.requires_grad_(False)
    hybrid = HybridAeroModel(corr).to(device).eval()
    if "trust_monitor" in ckpt:
        hybrid.trust_monitor.load_state_dict(ckpt["trust_monitor"])
    if "risk_monitor" in ckpt:
        hybrid.risk_monitor.load_state_dict(ckpt["risk_monitor"])
    return hybrid, ckpt


def _surrogate_loss(
    model: PanelSurrogateNet,
    batch: dict,
    *,
    u_weight: float = 1.0,
    grad_weight: float = 0.15,
    load_weight: float = 0.25,
    vjp_weight: float = 0.0,
    swap_weight: float = 0.0,
    frozen_hybrid: HybridAeroModel | None = None,
    balance_weight: float = 2e-3,
) -> dict[str, torch.Tensor]:
    use_vjp = vjp_weight > 0.0 and bool(batch["has_vjp"].any())
    if use_vjp:
        xyz_req = batch["xyz"].detach().requires_grad_(True)
        g = _build_diff_geom(batch, xyz_req)
    else:
        xyz_req = None
        g = batch["geom"]

    pred, bal = model(g, batch["alpha_deg"], batch.get("panel_mach", batch["mach"]), return_balance=True)
    tgt = batch["outlet"]

    vf = g.valid.float()
    w = g.areas * vf
    wn = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
    w_uni = vf / vf.sum(dim=1, keepdim=True).clamp_min(1.0)
    w_mix = 0.5 * wn + 0.5 * w_uni

    cp_loss = (_asinh_mse(pred.cp, tgt.cp, scale=1.0) * w_mix).sum(dim=1).mean()
    u_loss = ((pred.u_e - tgt.u_e).square().mean(dim=-1) * w_mix).sum(dim=1).mean()
    phi_loss = cp_loss.new_zeros(())
    gamma_loss = cp_loss.new_zeros(())
    if pred.phi is not None and tgt.phi is not None:
        phi_loss = (_asinh_mse(pred.phi, tgt.phi, scale=0.5) * wn).sum(dim=1).mean()
        if (
            g.te_top_face is not None
            and g.te_bot_face is not None
            and g.te_valid is not None
            and g.te_valid.shape[1] > 0
            and bool(g.te_valid.any())
        ):
            vm = g.te_valid.to(dtype=pred.phi.dtype)
            gp = trailing_edge_jump(g, pred.phi)
            gt = trailing_edge_jump(g, tgt.phi)
            gamma_loss = ((gp - gt).square() * vm).sum() / vm.sum().clamp_min(1.0)

    grad_pred = surface_gradient_k3(pred.cp, g.centers, g.normals, g.neighbors, g.neighbor_mask, g.ref_length)
    grad_tgt = surface_gradient_k3(tgt.cp, g.centers, g.normals, g.neighbors, g.neighbor_mask, g.ref_length)
    grad_loss = ((torch.asinh(grad_pred) - torch.asinh(grad_tgt)).square().mean(dim=-1) * w_mix).sum(dim=1).mean()

    zero_cf = torch.zeros_like(pred.u_e)
    pred_loads = integrate_surface_loads(pred.cp, zero_cf, g, batch["alpha_deg"])["loads"]
    tgt_loads = integrate_surface_loads(tgt.cp, zero_cf, g, batch["alpha_deg"])["loads"]
    floors = torch.tensor([0.10, 0.01, 0.05], dtype=pred_loads.dtype, device=pred_loads.device).view(1, 3)
    load_loss = ((pred_loads - tgt_loads) / tgt_loads.abs().clamp_min(floors)).square().mean()

    if use_vjp and xyz_req is not None:
        g_list = []
        for k in range(3):
            (g_k,) = torch.autograd.grad(
                pred_loads[:, k].sum(), xyz_req, create_graph=True, retain_graph=True
            )
            g_list.append(g_k)
        g_pred = torch.stack(g_list, dim=1)
        vjp_m = _vjp_gradient_metrics(g_pred, batch["load_grad_xyz"], batch["vert_valid"], batch["has_vjp"])
        vjp_loss = vjp_m["loss"]
    else:
        vjp_loss = cp_loss.new_zeros(())

    # Swap-consistency regularization through frozen F_a: directly targets Fast-vs-Exact drift.
    if swap_weight > 0.0 and frozen_hybrid is not None:
        with torch.no_grad():
            out_ex = frozen_hybrid(
                g, batch["alpha_deg"], batch["mach"], batch["reynolds"], panel_outlet=tgt
            )
        out_fa = frozen_hybrid(
            g, batch["alpha_deg"], batch["mach"], batch["reynolds"], panel_outlet=pred
        )
        sw_cp = (_asinh_mse(out_fa["cp"], out_ex["cp"], scale=1.0) * w_mix).sum(dim=1).mean()
        sw_cf = (((out_fa["cf"] - out_ex["cf"]) / 0.005).square().mean(dim=-1) * wn).sum(dim=1).mean()
        sw_loads = ((out_fa["loads"] - out_ex["loads"]) / out_ex["loads"].abs().clamp_min(floors)).square().mean()
        swap_loss = sw_cp + 0.25 * sw_cf + 2.0 * sw_loads
    else:
        swap_loss = cp_loss.new_zeros(())

    total = (
        cp_loss
        + u_weight * u_loss
        + 0.5 * phi_loss
        + 2.0 * gamma_loss
        + grad_weight * grad_loss
        + load_weight * load_loss
        + vjp_weight * vjp_loss
        + swap_weight * swap_loss
        + balance_weight * bal
    )
    return {
        "total": total,
        "cp": cp_loss,
        "u_e": u_loss,
        "phi": phi_loss,
        "gamma_te": gamma_loss,
        "grad_cp": grad_loss,
        "loads": load_loss,
        "vjp": vjp_loss,
        "swap": swap_loss,
        "balance": bal,
    }


def evaluate_surrogate(
    model: PanelSurrogateNet,
    loader: DataLoader,
    device: torch.device,
    *,
    compute_vjp: bool = True,
) -> dict:
    model.eval()
    cp_rmses, cp_main_rmses, u_rmses, cl_errs, cdp_errs, cm_errs = [], [], [], [], [], []
    vjp_cos_all, vjp_rel_all = [], []
    for raw in loader:
        b = _to_device(raw, device)
        has_vjp = bool(compute_vjp and b["has_vjp"].any())
        if has_vjp:
            with torch.enable_grad():
                xyz_req = b["xyz"].detach().requires_grad_(True)
                g = _build_diff_geom(b, xyz_req)
                pred = model(g, b["alpha_deg"], b.get("panel_mach", b["mach"]), return_balance=False)
                zero_cf = torch.zeros_like(pred.u_e)
                p_l = integrate_surface_loads(pred.cp, zero_cf, g, b["alpha_deg"])
                g_list = []
                for k in range(3):
                    (g_k,) = torch.autograd.grad(p_l["loads"][:, k].sum(), xyz_req, retain_graph=(k < 2))
                    g_list.append(g_k.detach())
                g_pred = torch.stack(g_list, dim=1)
                vm = _vjp_gradient_metrics(g_pred, b["load_grad_xyz"], b["vert_valid"], b["has_vjp"])
                vjp_cos_all.append(vm["cos"].detach().cpu())
                vjp_rel_all.append(vm["rel_l2"].detach().cpu())
            pred_cp = pred.cp.detach()
            pred_ue = pred.u_e.detach()
            p_cl = p_l["CL"].detach()
            p_cd = p_l["CD"].detach()
            p_cm = p_l["CM_y"].detach()
            g_eval = SurfaceGeometry(
                centers=g.centers.detach(),
                normals=g.normals.detach(),
                areas=g.areas.detach(),
                neighbors=g.neighbors.detach(),
                neighbor_mask=g.neighbor_mask.detach(),
                valid=g.valid.detach(),
                ref_area=g.ref_area.detach(),
                ref_chord=g.ref_chord.detach(),
                ref_length=g.ref_length.detach(),
                ref_point=g.ref_point.detach(),
                component_id=g.component_id.detach() if g.component_id is not None else None,
                symmetry_factor=g.symmetry_factor.detach() if g.symmetry_factor is not None else None,
            )
        else:
            with torch.no_grad():
                g_eval = b["geom"]
                pred = model(g_eval, b["alpha_deg"], b.get("panel_mach", b["mach"]), return_balance=False)
                zero_cf = torch.zeros_like(pred.u_e)
                p_l = integrate_surface_loads(pred.cp, zero_cf, g_eval, b["alpha_deg"])
                pred_cp, pred_ue = pred.cp, pred.u_e
                p_cl, p_cd, p_cm = p_l["CL"], p_l["CD"], p_l["CM_y"]

        with torch.no_grad():
            tgt = b["outlet"]
            w = g_eval.areas * g_eval.valid.float()
            wn = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
            cp_rmses.append(torch.sqrt(((pred_cp - tgt.cp).square() * wn).sum(dim=1)).cpu())
            w_main = g_eval.areas * (g_eval.valid & (tgt.cp.abs() <= 10.0)).float()
            wn_main = w_main / w_main.sum(dim=1, keepdim=True).clamp_min(1e-12)
            cp_main_rmses.append(torch.sqrt(((pred_cp - tgt.cp).square() * wn_main).sum(dim=1)).cpu())
            u_rmses.append(torch.sqrt(((pred_ue - tgt.u_e).square().mean(dim=-1) * wn).sum(dim=1)).cpu())

            t_l = integrate_surface_loads(tgt.cp, torch.zeros_like(tgt.u_e), g_eval, b["alpha_deg"])
            cl_errs.append((p_cl - t_l["CL"]).abs().cpu())
            cdp_errs.append((p_cd - t_l["CD"]).abs().cpu())
            cm_errs.append((p_cm - t_l["CM_y"]).abs().cpu())

    out: dict[str, float] = {
        "cp_rmse": float(torch.cat(cp_rmses).mean()),
        "cp_main_rmse": float(torch.cat(cp_main_rmses).mean()),
        "u_e_rmse": float(torch.cat(u_rmses).mean()),
        "CL_mae": float(torch.cat(cl_errs).mean()),
        "CDp_counts_mae": float(torch.cat(cdp_errs).mean() * 1e4),
        "CMy_mae": float(torch.cat(cm_errs).mean()),
    }
    if vjp_cos_all:
        vc = torch.cat(vjp_cos_all, dim=0)
        vr = torch.cat(vjp_rel_all, dim=0)
        out["vjp_count"] = int(len(vr))
        out["vjp_cos_CL"] = float(vc[:, 0].mean())
        out["vjp_cos_CDp"] = float(vc[:, 1].mean())
        out["vjp_cos_CMy"] = float(vc[:, 2].mean())
        out["vjp_rel_l2"] = float(vr.mean())
    else:
        out["vjp_count"] = 0
    return out


def _surrogate_selection_score(
    vm: dict[str, float],
    swap_delta: dict[str, float] | None = None,
    *,
    require_vjp: bool = False,
) -> float:
    if require_vjp and ("vjp_rel_l2" not in vm or int(vm.get("vjp_count", 0)) == 0):
        raise ValueError(
            "Cannot score VJP-trained surrogate: validation split has zero valid VJP samples."
        )
    score = (
        vm["cp_main_rmse"]
        + 0.25 * vm["cp_rmse"]
        + 1.5 * vm["u_e_rmse"]
        + 3.0 * vm["CL_mae"]
        + 0.01 * vm["CDp_counts_mae"]
        + 6.0 * vm["CMy_mae"]
    )
    if "vjp_rel_l2" in vm:
        score += 0.5 * vm["vjp_rel_l2"]
    if swap_delta is not None:
        score += 2.0 * swap_delta["CL_mae"] + 0.01 * swap_delta["CD_counts_mae"] + 4.0 * swap_delta["CMy_mae"]
    return float(score)


@torch.no_grad()
def fit_fast_trust_monitor(
    hybrid: HybridAeroModel,
    train_loader: DataLoader,
    device: torch.device,
    *,
    threshold_counts: float = 25.0,
) -> dict[str, float]:
    """Calibrate Fast-Mode Mahalanobis & Risk monitors strictly inside ``train_loader`` (zero val touch)."""
    hybrid.eval()
    fv = str(getattr(hybrid, "feature_version", "v5"))
    train_sums = []
    group_ids: list[str] = []
    for raw in train_loader:
        b = _to_device(raw, device)
        bsz = int(b["alpha_deg"].shape[0])
        outlet_fa = hybrid.panel_surrogate(b["geom"], b["alpha_deg"], b.get("panel_mach", b["mach"]), return_balance=False)
        d = build_derived_features(
            b["geom"], outlet_fa, b["alpha_deg"], b["mach"], b["reynolds"], feature_version=fv
        )
        train_sums.append(pool_trust_summary(d.phys_features, d.global_cond, b["geom"].areas, b["geom"].valid).cpu())
        ds_b = b.get("datasets") or ["unknown"] * bsz
        gn_b = b.get("geom_names") or [f"geom_{i}" for i in range(bsz)]
        group_ids.extend(f"{ds}:{gn}" for ds, gn in zip(ds_b, gn_b))
    all_train = torch.cat(train_sums, dim=0)
    if len(all_train) >= 2:
        hybrid.fast_trust_monitor.fit(
            all_train.to(device),
            val_summaries=None,
            group_ids=group_ids,
        )
    return fit_calibrated_risk_monitor(
        hybrid, train_loader, device, threshold_counts=threshold_counts, use_fast_mode=True
    )


def verify_dual_mode_swap(
    surrogate: PanelSurrogateNet,
    correction_ckpt_path: Path,
    loader: DataLoader,
    device: torch.device,
    *,
    train_loader: DataLoader | None = None,
    return_hybrid: bool = False,
    threshold_counts: float = 25.0,
) -> dict | tuple[dict, HybridAeroModel]:
    """Measure Exact Mode (F_p^exact + F_a) vs Fast Mode (F_hat_p + F_a) swap delta on eval set."""
    hybrid, c_ckpt = _load_frozen_hybrid(correction_ckpt_path, device)
    hybrid.panel_surrogate = surrogate.eval()
    fast_risk_diag: dict[str, float] | None = None
    if train_loader is not None:
        fast_risk_diag = fit_fast_trust_monitor(
            hybrid, train_loader, device, threshold_counts=threshold_counts
        )

    sensors = VirtualSensorSuite()
    al_restored = restore_al_from_ckpt(c_ckpt)
    exact_m = evaluate_model(hybrid, loader, sensors, device, al=al_restored, use_fast_mode=False)
    fast_m = evaluate_model(hybrid, loader, sensors, device, al=al_restored, use_fast_mode=True)

    swap_cl, swap_cd, swap_cm, swap_cp, swap_cf = [], [], [], [], []
    with torch.no_grad():
        for raw in loader:
            b = _to_device(raw, device)
            out_ex = hybrid(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=b["outlet"])
            out_fa = hybrid(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=None)
            swap_cl.append((out_fa["CL"] - out_ex["CL"]).abs().cpu())
            swap_cd.append((out_fa["CD"] - out_ex["CD"]).abs().cpu())
            swap_cm.append((out_fa["CM_y"] - out_ex["CM_y"]).abs().cpu())
            w = b["geom"].areas * b["geom"].valid.float()
            wn = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
            swap_cp.append(torch.sqrt(((out_fa["cp"] - out_ex["cp"]).square() * wn).sum(dim=1)).cpu())
            cf_ex_t = project_tangential(out_ex["cf"], b["geom"].normals)
            cf_fa_t = project_tangential(out_fa["cf"], b["geom"].normals)
            swap_cf.append(torch.sqrt(((cf_fa_t - cf_ex_t).square().mean(dim=-1) * wn).sum(dim=1)).cpu())

    scd = torch.cat(swap_cd)
    res = {
        "exact_mode": exact_m,
        "fast_mode_vs_rans": fast_m,
        "swap_delta_fast_vs_exact": {
            "CL_mae": float(torch.cat(swap_cl).mean()),
            "CD_counts_mae": float(scd.mean() * 1e4),
            "CD_counts_p95": float(torch.quantile(scd.double(), 0.95) * 1e4),
            "CMy_mae": float(torch.cat(swap_cm).mean()),
            "Cp_rmse": float(torch.cat(swap_cp).mean()),
            "Cf_rmse": float(torch.cat(swap_cf).mean()),
        },
        "fast_trust_monitor_fitted": bool(hybrid.fast_trust_monitor.fitted),
        "fast_risk_monitor_fitted": bool(hybrid.fast_risk_monitor.fitted),
        "fast_risk_fit_diag": fast_risk_diag,
    }
    if return_hybrid:
        return res, hybrid
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Route D1 panel surrogate F_hat_p.")
    parser.add_argument("--unified-manifest", type=str, default="", help="Unified 5-fold RANS manifest JSON (preferred)")
    parser.add_argument("--cv-mode", choices=("five_fold", "one_fold_split", "one_fold_overfit"), default="five_fold")
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--analysis-only-dataset", type=str, default="", help="Explicit single-dataset diagnostic filter")
    parser.add_argument("--allow-legacy-single-dataset", action="store_true", help="Allow legacy --precomputed/--dataset-manifest")
    parser.add_argument("--precomputed", type=str, default="")
    parser.add_argument("--dataset-manifest", type=str, default="", help="Legacy multi-dataset JSON manifest")
    parser.add_argument("--balance-temp", type=float, default=1.0, help="Multi-dataset sampling temperature (1.0=natural, 0.5=sqrt, 0.0=equal)")
    parser.add_argument("--out", type=str, default="", help="Experiment directory under models/panel_surrogate/")
    parser.add_argument("--width", type=int, default=92)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=4)
    k3_grp = parser.add_mutually_exclusive_group()
    k3_grp.add_argument("--use-k3", dest="use_k3", action="store_true", default=True,
                        help="Enable K=3 local geometric edge residual (default ON)")
    k3_grp.add_argument("--no-k3", dest="use_k3", action="store_false",
                        help="Disable K=3 local geometric edge residual")
    parser.add_argument("--k3-hops", type=int, default=2, help="Message-passing hops per LocalK3EdgeResidual block")
    parser.add_argument("--feature-version", choices=("v5",), default="v5")
    gw_grp = parser.add_mutually_exclusive_group()
    gw_grp.add_argument("--gothert-wrapper", dest="gothert_wrapper", action="store_true", default=None,
                        help="Wrap pure M=0 Laplace trunk with exact 3D Göthert transform (default ON for v4/v5)")
    gw_grp.add_argument("--no-gothert-wrapper", dest="gothert_wrapper", action="store_false",
                        help="Disable Göthert wrapper and pass Mach directly to trunk")
    parser.add_argument("--edge-width", type=int, default=32)
    parser.add_argument("--no-normal-dot", action="store_true", help="Disable n_i·n_j crease feature on K=3 edges")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--vjp-weight", type=float, default=0.0, help="Sobolev VJP weight on exact DPanel d(CL,CDp,CMy)/dxyz")
    parser.add_argument("--vjp-every", type=int, default=1, help="Apply Sobolev VJP supervision every N train steps (1=every step)")
    parser.add_argument("--vjp-eval-every", type=int, default=1, help="Evaluate full 3-RHS autograd VJP on val every N epochs (1=every epoch)")
    parser.add_argument("--swap-weight", type=float, default=0.0, help="Frozen-F_a swap-consistency weight (requires --correction-ckpt)")
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--split-file", type=str, default="", help="Optional locked JSON with train_geoms/val_geoms")
    parser.add_argument("--no-test", action="store_true", help="Do not load or evaluate test split (default behavior)")
    parser.add_argument("--eval-test", action="store_true", help="Explicitly opt-in to load/evaluate test split")
    parser.add_argument("--overfit", action="store_true", help="Train and evaluate on exact same subset for capacity check")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--init-ckpt", type=str, default="", help="Optional pretrained PanelSurrogateNet checkpoint to warm-start from")
    parser.add_argument("--correction-ckpt", type=str, default="", help="Frozen Route C F_a checkpoint for swap consistency / eval")
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(int(args.num_threads))
    if args.swap_weight > 0.0 and not args.correction_ckpt.strip():
        raise ValueError("--swap-weight > 0 requires --correction-ckpt pointing to a trained Route C F_a checkpoint")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    if args.unified_manifest.strip():
        loaded = load_unified_cv_records(
            Path(args.unified_manifest),
            cv_mode=args.cv_mode,
            fold=args.fold,
            only_converged=True,
            require_rans=False,
            analysis_only_dataset=args.analysis_only_dataset.strip(),
        )
    elif args.dataset_manifest.strip():
        if not args.allow_legacy_single_dataset:
            raise ValueError("Pass --unified-manifest (preferred) or --allow-legacy-single-dataset for legacy --dataset-manifest")
        loaded = load_multi_dataset_records(
            Path(args.dataset_manifest),
            only_converged=True,
            require_rans=False,
            seed=args.seed,
            overfit=args.overfit,
            load_test=bool(args.eval_test and not args.no_test),
            max_cases_per_dataset=args.max_cases,
        )
    elif args.precomputed.strip():
        if not args.allow_legacy_single_dataset:
            raise ValueError(
                "Single-dataset --precomputed formal training is disabled; pass --unified-manifest "
                "(or --allow-legacy-single-dataset for analysis/tests)."
            )
        split_path = Path(args.split_file) if args.split_file.strip() else None
        loaded = load_split_records(
            Path(args.precomputed),
            only_converged=True,
            require_rans=False,
            max_cases=args.max_cases,
            split_file=split_path,
            seed=args.seed,
            overfit=args.overfit,
            load_test=bool(args.eval_test and not args.no_test),
        )
    else:
        raise ValueError("Provide --unified-manifest (or legacy --precomputed/--dataset-manifest with --allow-legacy-single-dataset)")
    require_powered_features(loaded, args.feature_version)
    cv_mode_rec = loaded.get("cv_mode")
    cv_fold_rec = loaded.get("cv_fold")
    unified_manifest_sha = loaded.get("unified_manifest_sha256")
    is_overfit = bool(args.overfit or cv_mode_rec == "one_fold_overfit")
    train_recs = loaded["train_recs"]
    val_recs = loaded["val_recs"]
    test_recs = loaded["test_recs"]
    train_geoms = list(loaded["train_geoms"])
    val_geoms = list(loaded["val_geoms"])
    test_geoms = list(loaded["test_geoms"])
    split_hash = str(loaded["split_hash"])
    dataset_fp = loaded.get("dataset_fingerprint")

    train_ds = PrecomputedAeroDataset(train_recs)
    train_sampler = build_balanced_sampler(train_recs, temperature=args.balance_temp, seed=args.seed)
    fit_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=False, collate_fn=_collate_cases)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        collate_fn=_collate_cases,
    )
    val_loader = DataLoader(PrecomputedAeroDataset(val_recs), batch_size=args.batch, shuffle=False, collate_fn=_collate_cases)
    test_loader = (
        DataLoader(PrecomputedAeroDataset(test_recs), batch_size=args.batch, shuffle=False, collate_fn=_collate_cases)
        if test_recs
        else None
    )

    slices = (
        (16, 8)
        if args.layers == 2
        else ((32, 16, 16) if args.layers == 3 else tuple([32, 32] + [16] * (args.layers - 2)))
    )
    all_incomp_panel = bool(train_recs) and all(
        abs(float(r.get("panel_mach", r["mach"]))) <= 1e-8 for r in train_recs
    )
    use_gw = (
        False
        if all_incomp_panel
        else (True if args.gothert_wrapper is None else bool(args.gothert_wrapper))
    )
    use_incomp_prior = (not use_gw) and all_incomp_panel
    model = PanelSurrogateNet(
        width=args.width,
        heads=args.heads,
        layers=args.layers,
        slices=slices,
        use_local_k3=args.use_k3,
        edge_width=args.edge_width if args.use_k3 else None,
        include_normal_dot=(not args.no_normal_dot) if args.use_k3 else False,
        k3_hops=args.k3_hops if args.use_k3 else 1,
        feature_version=args.feature_version,
        gothert_wrapper=use_gw,
        incompressible_prior=use_incomp_prior,
    ).to(dev)
    _fit_surrogate_normalizers(model, fit_loader, dev)
    if args.init_ckpt.strip():
        init_meta = torch.load(Path(args.init_ckpt), map_location=dev, weights_only=False)
        assert_cv_ckpt_compatible(
            init_meta,
            expected_cv_mode=cv_mode_rec,
            expected_fold=cv_fold_rec,
            expected_split_hash=split_hash,
            label="init_ckpt",
        )
        model.load_state_dict(init_meta["panel_surrogate"])

    parent_ckpt_sha256: str | None = None
    frozen_hybrid = None
    if args.correction_ckpt.strip():
        c_path = Path(args.correction_ckpt)
        parent_ckpt_sha256 = file_sha256(c_path)
        c_ckpt_meta = torch.load(c_path, map_location="cpu", weights_only=False)
        assert_cv_ckpt_compatible(
            c_ckpt_meta,
            expected_cv_mode=cv_mode_rec,
            expected_fold=cv_fold_rec,
            expected_split_hash=split_hash,
            label="correction_ckpt",
        )
        if args.swap_weight > 0.0:
            frozen_hybrid, _ = _load_frozen_hybrid(c_path, dev)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.02)
    repo_root = Path(__file__).resolve().parents[2]
    if args.out.strip():
        out_dir = Path(args.out)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = repo_root / "models" / "panel_surrogate" / f"{stamp}_w{args.width}"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_vjp_train = sum(
        1 for r in train_recs
        if valid_teacher_vjp(r)
    )
    if args.vjp_weight > 0.0 and n_vjp_train == 0:
        raise ValueError(
            f"--vjp-weight={args.vjp_weight} requires valid VJP targets, but train split has 0 valid VJP records."
        )
    print(
        f"[train_surrogate] params={count_parameters(model):,} k3={args.use_k3} "
        f"vjp_w={args.vjp_weight} (every {max(args.vjp_every, 1)}) swap_w={args.swap_weight} | "
        f"train={len(train_recs)} (vjp={n_vjp_train}) val={len(val_recs)} split={split_hash} dev={dev}",
        flush=True,
    )

    best_score = float("inf")
    history = []
    vjp_every = max(int(args.vjp_every), 1)
    vjp_eval_every = max(int(args.vjp_eval_every), 1)
    last_vjp_val: dict[str, float] = {}
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        losses_ep = []
        swap_ep = []
        for step_idx, raw in enumerate(train_loader):
            b = _to_device(raw, dev)
            opt.zero_grad()
            step_vjp_w = args.vjp_weight if (step_idx % vjp_every == 0) else 0.0
            ld = _surrogate_loss(
                model,
                b,
                vjp_weight=step_vjp_w,
                swap_weight=args.swap_weight,
                frozen_hybrid=frozen_hybrid,
            )
            ld["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses_ep.append(float(ld["total"].detach().cpu()))
            swap_ep.append(float(ld["swap"].detach().cpu()))
        sched.step()

        run_vjp_val = (epoch == 1) or (epoch % vjp_eval_every == 0) or (epoch == args.epochs)
        vm = evaluate_surrogate(model, val_loader, dev, compute_vjp=run_vjp_val)
        if run_vjp_val and int(vm.get("vjp_count", 0)) > 0:
            last_vjp_val = {
                k: vm[k]
                for k in ("vjp_count", "vjp_cos_CL", "vjp_cos_CDp", "vjp_cos_CMy", "vjp_rel_l2")
                if k in vm
            }
        elif not run_vjp_val and last_vjp_val:
            vm.update(last_vjp_val)
        swap_val_delta = None
        if frozen_hybrid is not None:
            frozen_hybrid.panel_surrogate = model.eval()
            sw_cl, sw_cd, sw_cm = [], [], []
            with torch.no_grad():
                for raw in val_loader:
                    b = _to_device(raw, dev)
                    o_ex = frozen_hybrid(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=b["outlet"])
                    o_fa = frozen_hybrid(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=None)
                    sw_cl.append((o_fa["CL"] - o_ex["CL"]).abs().cpu())
                    sw_cd.append((o_fa["CD"] - o_ex["CD"]).abs().cpu())
                    sw_cm.append((o_fa["CM_y"] - o_ex["CM_y"]).abs().cpu())
            swap_val_delta = {
                "CL_mae": float(torch.cat(sw_cl).mean()),
                "CD_counts_mae": float(torch.cat(sw_cd).mean() * 1e4),
                "CMy_mae": float(torch.cat(sw_cm).mean()),
            }
            vm["swap_CL_mae"] = swap_val_delta["CL_mae"]
            vm["swap_CD_counts_mae"] = swap_val_delta["CD_counts_mae"]
            vm["swap_CMy_mae"] = swap_val_delta["CMy_mae"]

        score = _surrogate_selection_score(vm, swap_delta=swap_val_delta, require_vjp=(args.vjp_weight > 0.0))
        row = {
            "epoch": epoch,
            "seconds": round(time.perf_counter() - t0, 2),
            "train_loss": float(np.mean(losses_ep)),
            "train_swap_loss": float(np.mean(swap_ep)),
            "val": vm,
            "score": score,
        }
        history.append(row)
        if score < best_score:
            best_score = score
            torch.save(
                {
                    "schema": "dpanel_p3_surrogate_v2",
                    "model_config": model.config,
                    "panel_surrogate": model.state_dict(),
                    "wake_mode": TRAINING_WAKE_MODE,
                    "dataset_fingerprint": dataset_fp,
                    "unified_manifest_sha256": unified_manifest_sha,
                    "cv_mode": cv_mode_rec,
                    "cv_fold": cv_fold_rec,
                    "split_hash": split_hash,
                    "train_geoms": train_geoms,
                    "val_geoms": val_geoms,
                    "parent_ckpt_sha256": parent_ckpt_sha256,
                    "correction_ckpt": str(args.correction_ckpt) if args.correction_ckpt.strip() else "",
                    "best_epoch": epoch,
                    "val_metrics": vm,
                },
                out_dir / "best.pt",
            )
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            vjp_str = ""
            if "vjp_cos_CL" in vm:
                vjp_str = (
                    f" | vjp_cos={vm['vjp_cos_CL']:.3f}/{vm['vjp_cos_CDp']:.3f}/{vm['vjp_cos_CMy']:.3f} "
                    f"relL2={vm['vjp_rel_l2']:.3f}"
                )
            sw_str = f" | swapCD={vm['swap_CD_counts_mae']:.1f}cts" if "swap_CD_counts_mae" in vm else ""
            print(
                f"ep {epoch:03d}/{args.epochs} ({row['seconds']:.1f}s) | "
                f"val cp={vm['cp_rmse']:.4f} (main={vm['cp_main_rmse']:.4f}) u={vm['u_e_rmse']:.4f} "
                f"CL={vm['CL_mae']:.4f} CDp={vm['CDp_counts_mae']:.1f}cts CMy={vm['CMy_mae']:.4f}"
                f"{vjp_str}{sw_str}",
                flush=True,
            )

    summary: dict[str, object] = {
        "args": vars(args),
        "params": count_parameters(model),
        "wake_mode": TRAINING_WAKE_MODE,
        "dataset_fingerprint": dataset_fp,
        "unified_manifest_sha256": unified_manifest_sha,
        "cv_mode": cv_mode_rec,
        "cv_fold": cv_fold_rec,
        "parent_ckpt_sha256": parent_ckpt_sha256,
        "load_stats": loaded["load_stats"],
        "split": {
            "hash": split_hash,
            "train_geoms": train_geoms,
            "val_geoms": val_geoms,
            "test_geoms": test_geoms,
        },
        "best_score": best_score,
        "history": history,
    }
    ckpt = torch.load(out_dir / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ckpt["panel_surrogate"])
    if args.correction_ckpt.strip():
        val_swap, hybrid_cal = verify_dual_mode_swap(
            model,
            Path(args.correction_ckpt),
            val_loader,
            dev,
            train_loader=fit_loader,
            return_hybrid=True,
        )
        summary["val_dual_mode_swap"] = val_swap
        ckpt["fast_trust_monitor"] = hybrid_cal.fast_trust_monitor.state_dict()
        if bool(hybrid_cal.fast_risk_monitor.fitted):
            ckpt["fast_risk_monitor"] = hybrid_cal.fast_risk_monitor.state_dict()
            ckpt["fast_risk_fit_diag"] = val_swap.get("fast_risk_fit_diag")
        ckpt["correction_ckpt"] = str(args.correction_ckpt)
        ckpt["parent_ckpt_sha256"] = parent_ckpt_sha256
        torch.save(ckpt, out_dir / "best.pt")
        print(
            "[train_surrogate] VAL SWAP:",
            json.dumps(val_swap["swap_delta_fast_vs_exact"], indent=2),
            flush=True,
        )
    summary["best_ckpt_sha256"] = file_sha256(out_dir / "best.pt")
    if test_loader is not None:
        summary["test_surrogate"] = evaluate_surrogate(model, test_loader, dev)
        if args.correction_ckpt.strip():
            summary["dual_mode_swap"] = verify_dual_mode_swap(
                model,
                Path(args.correction_ckpt),
                test_loader,
                dev,
                train_loader=fit_loader,
            )
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
