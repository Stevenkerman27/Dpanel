"""Phase 3 trainer for the fast No-Token Transolver panel surrogate F_hat_p.

Trains ``PanelSurrogateNet`` on exact DPanel 4-channel ``PanelOutlet(cp, u_e)``
shards (zero RANS required — supports BlendedNet precomputed shards plus any
synthetic DPanel multi-wing / wing-body / BWB shards), combining:
  - Area-weighted ``asinh``-MSE on ``cp_panel`` and tangential ``u_e_panel``;
  - Surface ``K=3`` neighbor gradient consistency (preserves sharp ``grad_s(Cp)``
    entering the downstream APHYNITY correction head F_a);
  - Inviscid integrated loads ``(CL, CDp, CMy)`` consistency;
  - Optional paired geometry-perturbation finite-difference supervision (``L_pair``);
  - Built-in Exact-Mode vs Fast-Mode swap consistency verification against a
    frozen Phase 2 ``AphynityCorrectionNet`` checkpoint.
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

from panel.neural import (
    AphynityCorrectionNet,
    HybridAeroModel,
    PanelSurrogateNet,
    VirtualSensorSuite,
    build_geometry_features,
    count_parameters,
    integrate_surface_loads,
    surface_geometry_from_xyz,
    surface_gradient_k3,
)
from tools.neural.train_correction import (
    PrecomputedAeroDataset,
    _collate_cases,
    _load_shards,
    _split_by_geometry,
    _to_device,
    evaluate_model,
)


def _asinh_mse(pred: torch.Tensor, target: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    diff = scale * (torch.asinh(pred / scale) - torch.asinh(target / scale))
    return diff * diff


@torch.no_grad()
def _fit_surrogate_normalizers(model: PanelSurrogateNet, loader: DataLoader, device: torch.device) -> None:
    in_sum = in_sq = out_sum = out_sq = None
    count = 0
    for raw in loader:
        b = _to_device(raw, device)
        g = b["geom"]
        valid = g.valid
        geom_feat, global_cond, _, _ = build_geometry_features(g, b["alpha_deg"], b["mach"], reynolds=1e6)
        cond_exp = global_cond[:, None, :4].expand(-1, geom_feat.shape[1], -1)
        x_raw = torch.cat((geom_feat, cond_exp), dim=-1)[valid].double()
        y_raw = torch.cat((b["outlet"].cp.unsqueeze(-1), b["outlet"].u_e), dim=-1)[valid].double()
        if in_sum is None:
            in_sum, in_sq = x_raw.sum(0), x_raw.square().sum(0)
            out_sum, out_sq = y_raw.sum(0), y_raw.square().sum(0)
        else:
            in_sum += x_raw.sum(0)
            in_sq += x_raw.square().sum(0)
            out_sum += y_raw.sum(0)
            out_sq += y_raw.square().sum(0)
        count += int(x_raw.shape[0])

    in_mean = in_sum / max(count, 1)
    in_std = torch.sqrt((in_sq / max(count, 1) - in_mean.square()).clamp_min(1e-6))
    out_mean = out_sum / max(count, 1)
    out_std = torch.sqrt((out_sq / max(count, 1) - out_mean.square()).clamp_min(1e-6))

    model.in_mean.copy_(in_mean.to(model.in_mean))
    model.in_std.copy_(in_std.to(model.in_std))
    model.out_mean.copy_(out_mean.to(model.out_mean))
    model.out_std.copy_(out_std.to(model.out_std))


def _build_diff_geom(batch: dict, xyz_req: torch.Tensor):
    g = batch["geom"]
    return surface_geometry_from_xyz(
        xyz_req,
        batch["faces"],
        neighbors=g.neighbors,
        neighbor_mask=g.neighbor_mask,
        ref_area=g.ref_area,
        ref_chord=g.ref_chord,
        ref_length=g.ref_length,
        ref_point=g.ref_point,
        valid=g.valid,
    )


def _vjp_gradient_metrics(
    g_pred: torch.Tensor,
    g_tgt: torch.Tensor,
    vert_valid: torch.Tensor,
    has_vjp: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Relative L2 and cosine alignment between surrogate and exact DPanel d(CL,CDp,CMy)/dxyz."""
    mask_b = has_vjp.to(dtype=torch.bool)
    gp = g_pred[mask_b]  # [Bv, 3, V, 3]
    gt = g_tgt[mask_b]   # [Bv, 3, V, 3]
    vm = vert_valid[mask_b].to(dtype=gp.dtype)[:, None, :]  # [Bv, 1, V]

    diff2 = ((gp - gt).square().sum(dim=-1) * vm).sum(dim=-1)          # [Bv, 3]
    ref2 = (gt.square().sum(dim=-1) * vm).sum(dim=-1).clamp_min(1e-6)  # [Bv, 3]
    pred2 = (gp.square().sum(dim=-1) * vm).sum(dim=-1).clamp_min(1e-12)
    dot = ((gp * gt).sum(dim=-1) * vm).sum(dim=-1)

    rel_l2 = torch.sqrt(diff2 / ref2 + 1e-12)
    cos = dot / torch.sqrt(pred2 * ref2)
    loss = (diff2 / ref2).mean() + 0.5 * (1.0 - cos).mean()
    return {
        "loss": loss,
        "rel_l2": rel_l2,  # [Bv, 3]
        "cos": cos,        # [Bv, 3]
    }


def _surrogate_loss(
    model: PanelSurrogateNet,
    batch: dict,
    *,
    u_weight: float = 1.0,
    grad_weight: float = 0.15,
    load_weight: float = 0.25,
    vjp_weight: float = 0.0,
    balance_weight: float = 2e-3,
) -> dict[str, torch.Tensor]:
    use_vjp = vjp_weight > 0.0 and bool(batch["has_vjp"].any())
    if use_vjp:
        xyz_req = batch["xyz"].detach().requires_grad_(True)
        g = _build_diff_geom(batch, xyz_req)
    else:
        xyz_req = None
        g = batch["geom"]

    pred, bal = model(g, batch["alpha_deg"], batch["mach"], return_balance=True)
    tgt = batch["outlet"]

    w = g.areas * g.valid.float()
    wn = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)

    cp_loss = (_asinh_mse(pred.cp, tgt.cp, scale=1.0) * wn).sum(dim=1).mean()
    u_loss = ((pred.u_e - tgt.u_e).square().mean(dim=-1) * wn).sum(dim=1).mean()

    grad_pred = surface_gradient_k3(pred.cp, g.centers, g.normals, g.neighbors, g.neighbor_mask, g.ref_length)
    grad_tgt = surface_gradient_k3(tgt.cp, g.centers, g.normals, g.neighbors, g.neighbor_mask, g.ref_length)
    grad_loss = ((torch.asinh(grad_pred) - torch.asinh(grad_tgt)).square().mean(dim=-1) * wn).sum(dim=1).mean()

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
        g_pred = torch.stack(g_list, dim=1)  # [B, 3, V, 3]
        vjp_m = _vjp_gradient_metrics(g_pred, batch["load_grad_xyz"], batch["vert_valid"], batch["has_vjp"])
        vjp_loss = vjp_m["loss"]
    else:
        vjp_loss = cp_loss.new_zeros(())

    total = (
        cp_loss
        + u_weight * u_loss
        + grad_weight * grad_loss
        + load_weight * load_loss
        + vjp_weight * vjp_loss
        + balance_weight * bal
    )
    return {
        "total": total,
        "cp": cp_loss,
        "u_e": u_loss,
        "grad_cp": grad_loss,
        "loads": load_loss,
        "vjp": vjp_loss,
        "balance": bal,
    }


def evaluate_surrogate(model: PanelSurrogateNet, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    cp_rmses, cp_main_rmses, u_rmses, cl_errs, cdp_errs, cm_errs = [], [], [], [], [], []
    vjp_cos_all, vjp_rel_all = [], []
    for raw in loader:
        b = _to_device(raw, device)
        has_vjp = bool(b["has_vjp"].any())
        if has_vjp:
            with torch.enable_grad():
                xyz_req = b["xyz"].detach().requires_grad_(True)
                g = _build_diff_geom(b, xyz_req)
                pred = model(g, b["alpha_deg"], b["mach"], return_balance=False)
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
            g_eval = b["geom"]
        else:
            with torch.no_grad():
                g_eval = b["geom"]
                pred = model(g_eval, b["alpha_deg"], b["mach"], return_balance=False)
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
        out["vjp_cos_CL"] = float(vc[:, 0].mean())
        out["vjp_cos_CDp"] = float(vc[:, 1].mean())
        out["vjp_cos_CMy"] = float(vc[:, 2].mean())
        out["vjp_rel_l2"] = float(vr.mean())
    return out


@torch.no_grad()
def verify_dual_mode_swap(
    surrogate: PanelSurrogateNet,
    correction_ckpt_path: Path,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    """Measure Exact Mode (F_p^exact + F_a) vs Fast Mode (F_hat_p + F_a) swap delta on test set."""
    ckpt = torch.load(correction_ckpt_path, map_location=device, weights_only=False)
    corr = AphynityCorrectionNet(**ckpt["model_config"]).to(device)
    corr.load_state_dict(ckpt["correction_head"])
    corr.eval()
    surrogate.eval()

    hybrid = HybridAeroModel(corr, panel_surrogate=surrogate).to(device).eval()
    sensors = VirtualSensorSuite()
    exact_m = evaluate_model(hybrid, loader, sensors, device)

    swap_cl, swap_cd, swap_cm, fast_cl_err, fast_cd_err = [], [], [], [], []
    for raw in loader:
        b = _to_device(raw, device)
        out_ex = hybrid(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=b["outlet"])
        out_fa = hybrid(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=None)
        tgt = b["targets"]["integral_loads"]
        swap_cl.append((out_fa["CL"] - out_ex["CL"]).abs().cpu())
        swap_cd.append((out_fa["CD"] - out_ex["CD"]).abs().cpu())
        swap_cm.append((out_fa["CM_y"] - out_ex["CM_y"]).abs().cpu())
        fast_cl_err.append((out_fa["CL"] - tgt[:, 0]).abs().cpu())
        fast_cd_err.append((out_fa["CD"] - tgt[:, 1]).abs().cpu())

    return {
        "exact_mode": exact_m,
        "fast_mode_vs_rans": {
            "CL_mae": float(torch.cat(fast_cl_err).mean()),
            "CD_counts_mae": float(torch.cat(fast_cd_err).mean() * 1e4),
        },
        "swap_delta_fast_vs_exact": {
            "CL_mae": float(torch.cat(swap_cl).mean()),
            "CD_counts_mae": float(torch.cat(swap_cd).mean() * 1e4),
            "CMy_mae": float(torch.cat(swap_cm).mean()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 3 No-Token Transolver panel surrogate F_hat_p.")
    parser.add_argument("--precomputed", type=str, required=True)
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="Experiment directory (default: models/panel_surrogate/<timestamp>_w<width>)",
    )
    parser.add_argument("--width", type=int, default=92)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--use-k3", action="store_true", help="Enable K=3 local geometric edge residual in PanelSurrogateNet")
    parser.add_argument("--edge-width", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--vjp-weight", type=float, default=0.0, help="Sobolev VJP weight on exact DPanel d(CL,CDp,CMy)/dxyz")
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--overfit", action="store_true", help="Train and evaluate on exact same subset for capacity/VJP sanity check")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--correction-ckpt", type=str, default="", help="Optional Phase 2 F_a checkpoint for swap test")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    pre_root = Path(args.precomputed) / "shards"
    train_all = _load_shards(pre_root / "train")
    if args.max_cases > 0:
        train_all = train_all[: args.max_cases]
    test_recs = _load_shards(pre_root / "test") if (pre_root / "test").exists() else []
    if args.overfit:
        train_recs = train_all
        val_recs = train_all
        test_recs = []
    else:
        train_recs, val_recs = _split_by_geometry(train_all, val_fraction=0.12, seed=args.seed)
        if not val_recs:
            val_recs = test_recs if test_recs else train_recs

    train_loader = DataLoader(PrecomputedAeroDataset(train_recs), batch_size=args.batch, shuffle=True, collate_fn=_collate_cases)
    val_loader = DataLoader(PrecomputedAeroDataset(val_recs), batch_size=args.batch, shuffle=False, collate_fn=_collate_cases)
    test_loader = (
        DataLoader(PrecomputedAeroDataset(test_recs), batch_size=args.batch, shuffle=False, collate_fn=_collate_cases)
        if test_recs
        else None
    )

    slices = (16, 8) if args.layers == 2 else tuple([16] * args.layers)
    model = PanelSurrogateNet(
        width=args.width,
        heads=args.heads,
        layers=args.layers,
        slices=slices,
        use_local_k3=args.use_k3,
        edge_width=args.edge_width if args.use_k3 else None,
    ).to(dev)
    _fit_surrogate_normalizers(model, train_loader, dev)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.02)
    repo_root = Path(__file__).resolve().parents[2]
    if args.out.strip():
        out_dir = Path(args.out)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = repo_root / "models" / "panel_surrogate" / f"{stamp}_w{args.width}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train_surrogate] params={count_parameters(model):,} train={len(train_recs)} val={len(val_recs)} dev={dev}", flush=True)

    best_cp = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        losses_ep = []
        for raw in train_loader:
            b = _to_device(raw, dev)
            opt.zero_grad()
            ld = _surrogate_loss(model, b, vjp_weight=args.vjp_weight)
            ld["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses_ep.append(float(ld["total"].detach().cpu()))
        sched.step()

        vm = evaluate_surrogate(model, val_loader, dev)
        row = {"epoch": epoch, "seconds": round(time.perf_counter() - t0, 2), "train_loss": float(np.mean(losses_ep)), "val": vm}
        history.append(row)
        if vm["cp_rmse"] < best_cp:
            best_cp = vm["cp_rmse"]
            torch.save(
                {
                    "schema": "dpanel_p3_surrogate_v1",
                    "model_config": model.config,
                    "panel_surrogate": model.state_dict(),
                    "best_epoch": epoch,
                    "val_metrics": vm,
                },
                out_dir / "best.pt",
            )
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            vjp_str = ""
            if "vjp_cos_CL" in vm:
                vjp_str = (
                    f" | vjp_cos(CL/CDp/CMy)={vm['vjp_cos_CL']:.3f}/{vm['vjp_cos_CDp']:.3f}/{vm['vjp_cos_CMy']:.3f} "
                    f"relL2={vm['vjp_rel_l2']:.3f}"
                )
            print(
                f"ep {epoch:03d}/{args.epochs} ({row['seconds']:.1f}s) | "
                f"val cp_rmse={vm['cp_rmse']:.4f} (main={vm['cp_main_rmse']:.4f}) u_rmse={vm['u_e_rmse']:.4f} "
                f"CL_mae={vm['CL_mae']:.4f} CDp={vm['CDp_counts_mae']:.1f}cts{vjp_str}",
                flush=True,
            )

    summary: dict[str, object] = {"args": vars(args), "params": count_parameters(model), "history": history}
    if test_loader is not None:
        ckpt = torch.load(out_dir / "best.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["panel_surrogate"])
        summary["test_surrogate"] = evaluate_surrogate(model, test_loader, dev)
        if args.correction_ckpt:
            summary["dual_mode_swap"] = verify_dual_mode_swap(model, Path(args.correction_ckpt), test_loader, dev)
            print("[train_surrogate] SWAP:", json.dumps(summary["dual_mode_swap"], indent=2), flush=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
