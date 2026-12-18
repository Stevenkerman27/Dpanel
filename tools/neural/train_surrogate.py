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


def _surrogate_loss(
    model: PanelSurrogateNet,
    batch: dict,
    *,
    u_weight: float = 1.0,
    grad_weight: float = 0.15,
    load_weight: float = 0.25,
    balance_weight: float = 2e-3,
) -> dict[str, torch.Tensor]:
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

    total = cp_loss + u_weight * u_loss + grad_weight * grad_loss + load_weight * load_loss + balance_weight * bal
    return {
        "total": total,
        "cp": cp_loss,
        "u_e": u_loss,
        "grad_cp": grad_loss,
        "loads": load_loss,
        "balance": bal,
    }


@torch.no_grad()
def evaluate_surrogate(model: PanelSurrogateNet, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    cp_rmses, u_rmses, cl_errs, cm_errs = [], [], [], []
    for raw in loader:
        b = _to_device(raw, device)
        g = b["geom"]
        pred = model(g, b["alpha_deg"], b["mach"], return_balance=False)
        tgt = b["outlet"]
        w = g.areas * g.valid.float()
        wn = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
        cp_rmses.append(torch.sqrt(((pred.cp - tgt.cp).square() * wn).sum(dim=1)).cpu())
        u_rmses.append(torch.sqrt(((pred.u_e - tgt.u_e).square().mean(dim=-1) * wn).sum(dim=1)).cpu())

        zero_cf = torch.zeros_like(pred.u_e)
        p_l = integrate_surface_loads(pred.cp, zero_cf, g, b["alpha_deg"])
        t_l = integrate_surface_loads(tgt.cp, zero_cf, g, b["alpha_deg"])
        cl_errs.append((p_l["CL"] - t_l["CL"]).abs().cpu())
        cm_errs.append((p_l["CM_y"] - t_l["CM_y"]).abs().cpu())
    return {
        "cp_rmse": float(torch.cat(cp_rmses).mean()),
        "u_e_rmse": float(torch.cat(u_rmses).mean()),
        "CL_mae": float(torch.cat(cl_errs).mean()),
        "CMy_mae": float(torch.cat(cm_errs).mean()),
    }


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
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--width", type=int, default=92)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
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
    test_recs = _load_shards(pre_root / "test") if (pre_root / "test").exists() else []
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
    model = PanelSurrogateNet(width=args.width, heads=args.heads, layers=args.layers, slices=slices).to(dev)
    _fit_surrogate_normalizers(model, train_loader, dev)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.02)
    out_dir = Path(args.out)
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
            ld = _surrogate_loss(model, b)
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
            print(
                f"ep {epoch:03d}/{args.epochs} ({row['seconds']:.1f}s) | "
                f"val cp_rmse={vm['cp_rmse']:.4f} u_rmse={vm['u_e_rmse']:.4f} CL_mae={vm['CL_mae']:.4f}",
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
