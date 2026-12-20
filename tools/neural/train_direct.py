"""Unified trainer for Route A (Direct RANS Baseline) and Route D2 (Single-Network Distilled Student).

Uses ``DirectAeroNet`` (identical No-Token Physics-Slice + K=3 crease-aware backbone
to ``PanelSurrogateNet`` / ``AphynityCorrectionNet``, running at ~1.15x GRASS-plane
vertex-VJP latency) and shares the exact same dataset loading, geometry splits,
``VirtualSensorSuite``, and evaluation protocol as Route C and Route D1:
  - Route A (``--teacher-ckpt ""``): Pure RANS Virtual Sensor supervision without any panel solver.
  - Route D2 (``--teacher-ckpt <route_c/best.pt>``): Distills from frozen Exact Free-Wake + F_a
    teacher surface ``(cp, cf)`` + integrated loads (+ optional teacher vertex-gradient distillation
    combining precomputed exact DPanel VJP and frozen-outlet F_a sensitivity).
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
    DirectAeroNet,
    HybridAeroModel,
    VirtualSensorSuite,
    build_geometry_features,
    count_parameters,
    integrate_surface_loads,
    pool_direct_trust_summary,
    project_tangential,
)
from tools.neural.training_common import (
    PrecomputedAeroDataset,
    _asinh_mse,
    _build_diff_geom,
    _collate_cases,
    _to_device,
    _vjp_gradient_metrics,
    assert_cv_ckpt_compatible,
    build_balanced_sampler,
    composite_aero_score,
    evaluate_model,
    file_sha256,
    load_multi_dataset_records,
    load_split_records,
    load_unified_cv_records,
)


def _fmt_opt(val: float | None, fmt: str = ".4f", scale: float = 1.0) -> str:
    return "null" if val is None else format(float(val) * scale, fmt)


@torch.no_grad()
def _fit_direct_normalizers_and_trust(
    model: DirectAeroNet,
    train_loader: DataLoader,
    device: torch.device,
    *,
    val_loader: DataLoader | None = None,
) -> None:
    in_sum = in_sq = out_sum = out_sq = None
    in_count = out_count = 0
    train_trust = []
    fv = str(getattr(model, "feature_version", "v2"))
    for raw in train_loader:
        b = _to_device(raw, device)
        g = b["geom"]
        valid = g.valid
        geom_feat, global_cond, _, _ = build_geometry_features(
            g, b["alpha_deg"], b["mach"], b["reynolds"], feature_version=fv
        )
        cond_exp = global_cond[:, None, :].expand(-1, geom_feat.shape[1], -1)
        x_raw = torch.cat((geom_feat, cond_exp), dim=-1)[valid].double()
        if in_sum is None:
            in_sum, in_sq = x_raw.sum(0), x_raw.square().sum(0)
        else:
            in_sum += x_raw.sum(0)
            in_sq += x_raw.square().sum(0)
        in_count += int(x_raw.shape[0])
        train_trust.append(pool_direct_trust_summary(geom_feat, global_cond, g.areas, valid).cpu())

        has_surf = b["targets"]["has_surface_cp"] & b["targets"]["has_surface_cf"]
        if bool(has_surf.any()):
            mask_y = valid & has_surf[:, None]
            cf_tan = project_tangential(b["targets"]["surface_cf"], g.normals)
            y_raw = torch.cat((b["targets"]["surface_cp"].unsqueeze(-1), cf_tan), dim=-1)[mask_y].double()
            if out_sum is None:
                out_sum, out_sq = y_raw.sum(0), y_raw.square().sum(0)
            else:
                out_sum += y_raw.sum(0)
                out_sq += y_raw.square().sum(0)
            out_count += int(y_raw.shape[0])

    in_mean = in_sum / max(in_count, 1)
    in_std = torch.sqrt((in_sq / max(in_count, 1) - in_mean.square()).clamp_min(1e-6))
    model.in_mean.copy_(in_mean.to(model.in_mean))
    model.in_std.copy_(in_std.to(model.in_std))
    if out_sum is not None and out_count > 0:
        out_mean = out_sum / out_count
        out_std = torch.sqrt((out_sq / out_count - out_mean.square()).clamp_min(1e-6))
        model.out_mean.copy_(out_mean.to(model.out_mean))
        model.out_std.copy_(out_std.to(model.out_std))

    val_trust = None
    if val_loader is not None:
        vs = []
        for raw in val_loader:
            b = _to_device(raw, device)
            geom_feat, global_cond, _, _ = build_geometry_features(
                b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], feature_version=fv
            )
            vs.append(pool_direct_trust_summary(geom_feat, global_cond, b["geom"].areas, b["geom"].valid).cpu())
        if vs:
            val_trust = torch.cat(vs, dim=0)

    all_train = torch.cat(train_trust, dim=0)
    if len(all_train) >= 2:
        model.trust_monitor.fit(
            all_train.to(device),
            val_summaries=val_trust.to(device) if val_trust is not None else None,
        )


def _load_teacher_hybrid(teacher_ckpt_path: Path, device: torch.device) -> HybridAeroModel:
    ckpt = torch.load(teacher_ckpt_path, map_location=device, weights_only=False)
    corr = AphynityCorrectionNet(**ckpt["model_config"]).to(device)
    corr.load_state_dict(ckpt["correction_head"])
    corr.eval()
    for p in corr.parameters():
        p.requires_grad_(False)
    hybrid = HybridAeroModel(corr).to(device).eval()
    if "trust_monitor" in ckpt:
        hybrid.trust_monitor.load_state_dict(ckpt["trust_monitor"])
    return hybrid


def _teacher_approx_vertex_gradient(
    teacher: HybridAeroModel,
    batch: dict,
) -> torch.Tensor:
    """Approximate teacher d(CL, CD, CMy)/dxyz = exact_panel_VJP + d(delta_loads + cf_base_loads)/dxyz|_outlet."""
    xyz_t = batch["xyz"].detach().requires_grad_(True)
    g_t = _build_diff_geom(batch, xyz_t)
    out_t = teacher(
        g_t,
        batch["alpha_deg"],
        batch["mach"],
        batch["reynolds"],
        panel_outlet=batch["outlet"],
    )
    # Subtract the inviscid cp_panel integral (whose exact implicit-adjoint gradient is load_grad_xyz)
    # and differentiate the viscous/correction residual loads w.r.t. xyz at fixed panel_outlet.
    zero_cf = torch.zeros_like(out_t["cf"])
    panel_l = integrate_surface_loads(out_t["cp_panel"], zero_cf, g_t, batch["alpha_deg"])["loads"]
    resid_l = out_t["loads"] - panel_l
    g_list = []
    for k in range(3):
        (gk,) = torch.autograd.grad(resid_l[:, k].sum(), xyz_t, retain_graph=(k < 2))
        g_list.append(gk.detach())
    g_resid = torch.stack(g_list, dim=1)  # [B, 3, V, 3]
    return batch["load_grad_xyz"].detach() + g_resid


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Route A (Direct RANS) or Route D2 (Distilled Single-Net).")
    parser.add_argument("--unified-manifest", type=str, default="", help="Unified 5-fold RANS manifest JSON (preferred)")
    parser.add_argument("--cv-mode", choices=("five_fold", "one_fold_overfit"), default="five_fold")
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--analysis-only-dataset", type=str, default="", help="Explicit single-dataset diagnostic filter")
    parser.add_argument("--allow-legacy-single-dataset", action="store_true", help="Allow legacy --precomputed/--dataset-manifest")
    parser.add_argument("--precomputed", type=str, default="")
    parser.add_argument("--dataset-manifest", type=str, default="", help="Legacy multi-dataset JSON manifest")
    parser.add_argument("--balance-temp", type=float, default=1.0, help="Multi-dataset sampling temperature (1.0=natural, 0.5=sqrt, 0.0=equal)")
    parser.add_argument("--out", type=str, default="", help="Experiment directory under models/rans_head/")
    parser.add_argument("--width", type=int, default=92)
    parser.add_argument("--edge-width", type=int, default=24)
    parser.add_argument("--no-k3", action="store_true", help="Disable K=3 local geometric edge residual")
    parser.add_argument("--feature-version", choices=("v2", "v3"), default="v3")
    parser.add_argument("--no-normal-dot", action="store_true", help="Disable n_i·n_j crease feature on K=3 edges")
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.8e-3)
    parser.add_argument("--sensor-weights", type=str, default="1.0,1.0,1.0,1.5", help="surface_cp,surface_cf,taps,integral weights")
    parser.add_argument("--teacher-ckpt", type=str, default="", help="Optional Route C best.pt for Route D2 distillation")
    parser.add_argument("--distill-weight", type=float, default=0.5, help="Teacher surface+load distillation weight (Route D2)")
    parser.add_argument("--grad-distill-weight", type=float, default=0.0, help="Optional teacher vertex-gradient distillation weight")
    parser.add_argument("--integral-only-frac", type=float, default=0.0)
    parser.add_argument("--taps-only-frac", type=float, default=0.0)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--split-file", type=str, default="")
    parser.add_argument("--no-test", action="store_true", help="Do not load or evaluate test split (default behavior)")
    parser.add_argument("--eval-test", action="store_true", help="Explicitly opt-in to load/evaluate test split")
    parser.add_argument("--allow-unconverged", action="store_true")
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(int(args.num_threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    sw_vals = [float(x) for x in args.sensor_weights.split(",")]
    if len(sw_vals) != 4:
        raise ValueError("--sensor-weights must have 4 comma-separated floats: cp,cf,taps,integral")
    sensor_w = {"surface_cp": sw_vals[0], "surface_cf": sw_vals[1], "taps": sw_vals[2], "integral": sw_vals[3]}

    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    if args.unified_manifest.strip():
        loaded = load_unified_cv_records(
            Path(args.unified_manifest),
            cv_mode=args.cv_mode,
            fold=args.fold,
            only_converged=(not args.allow_unconverged),
            require_rans=True,
            analysis_only_dataset=args.analysis_only_dataset.strip(),
        )
    elif args.dataset_manifest.strip():
        if not args.allow_legacy_single_dataset:
            raise ValueError("Pass --unified-manifest (preferred) or --allow-legacy-single-dataset for legacy --dataset-manifest")
        loaded = load_multi_dataset_records(
            Path(args.dataset_manifest),
            only_converged=(not args.allow_unconverged),
            require_rans=True,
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
            only_converged=(not args.allow_unconverged),
            require_rans=True,
            max_cases=args.max_cases,
            split_file=split_path,
            seed=args.seed,
            overfit=args.overfit,
            load_test=bool(args.eval_test and not args.no_test),
        )
    else:
        raise ValueError("Provide --unified-manifest (or legacy --precomputed/--dataset-manifest with --allow-legacy-single-dataset)")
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

    rng = random.Random(args.seed + 1)
    rng.shuffle(train_geoms)
    n_int = int(round(len(train_geoms) * args.integral_only_frac))
    n_tap = int(round(len(train_geoms) * args.taps_only_frac))
    int_geoms = set(train_geoms[:n_int])
    tap_geoms = set(train_geoms[n_int : n_int + n_tap])

    train_ds = PrecomputedAeroDataset(
        train_recs, integral_only_geoms=int_geoms, taps_only_geoms=tap_geoms, seed=args.seed
    )
    train_sampler = build_balanced_sampler(train_recs, temperature=args.balance_temp, seed=args.seed)
    fit_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=False, collate_fn=_collate_cases)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        collate_fn=_collate_cases,
    )
    val_loader = DataLoader(
        PrecomputedAeroDataset(val_recs, seed=args.seed + 2),
        batch_size=args.batch,
        shuffle=False,
        collate_fn=_collate_cases,
    )
    test_loader = (
        DataLoader(PrecomputedAeroDataset(test_recs, seed=args.seed + 3), batch_size=args.batch, shuffle=False, collate_fn=_collate_cases)
        if test_recs
        else None
    )

    slices = (16, 8) if args.layers == 2 else tuple([16] * args.layers)
    model = DirectAeroNet(
        width=args.width,
        heads=args.heads,
        layers=args.layers,
        slices=slices,
        use_local_k3=(not args.no_k3),
        edge_width=args.edge_width if (not args.no_k3) else None,
        include_normal_dot=(not args.no_normal_dot) if (not args.no_k3) else False,
        feature_version=args.feature_version,
    ).to(dev)
    _fit_direct_normalizers_and_trust(
        model, fit_loader, dev, val_loader=(None if is_overfit else val_loader)
    )

    parent_ckpt_sha256: str | None = None
    teacher = None
    if args.teacher_ckpt.strip():
        t_path = Path(args.teacher_ckpt)
        parent_ckpt_sha256 = file_sha256(t_path)
        t_ckpt_meta = torch.load(t_path, map_location="cpu", weights_only=False)
        assert_cv_ckpt_compatible(
            t_ckpt_meta,
            expected_cv_mode=cv_mode_rec,
            expected_fold=cv_fold_rec,
            expected_split_hash=split_hash,
            label="teacher_ckpt",
        )
        teacher = _load_teacher_hybrid(t_path, dev)
        if args.grad_distill_weight > 0.0:
            n_vjp_tr = sum(
                1 for r in train_recs
                if r.get("has_valid_vjp", r.get("has_panel_valid", r.get("converged", False))) and "load_grad_xyz" in r
            )
            if n_vjp_tr == 0:
                raise ValueError("--grad-distill-weight > 0 requires valid VJP targets, but train split has 0.")
    route_tag = "route_d2_distill" if teacher is not None else "route_a_direct"

    sensors = VirtualSensorSuite()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.02)

    repo_root = Path(__file__).resolve().parents[2]
    if args.out.strip():
        out_dir = Path(args.out)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = repo_root / "models" / "rans_head" / f"{stamp}_{route_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[train_direct:{route_tag}] params={count_parameters(model):,} k3={not args.no_k3} "
        f"distill_w={args.distill_weight if teacher else 0.0} grad_w={args.grad_distill_weight if teacher else 0.0} | "
        f"train={len(train_recs)} val={len(val_recs)} test={len(test_recs)} split={split_hash} dev={dev}",
        flush=True,
    )

    floors = torch.tensor([0.10, 0.01, 0.05], dtype=torch.float32, device=dev).view(1, 3)
    best_score = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        loss_ep, dist_ep, grad_ep = [], [], []
        active_sup_batches = 0
        for raw in train_loader:
            b = _to_device(raw, dev)
            opt.zero_grad()
            use_gdist = teacher is not None and args.grad_distill_weight > 0.0 and bool(b["has_vjp"].any())
            if use_gdist:
                xyz_req = b["xyz"].detach().requires_grad_(True)
                g_cur = _build_diff_geom(b, xyz_req)
            else:
                xyz_req = None
                g_cur = b["geom"]

            out = model(g_cur, b["alpha_deg"], b["mach"], b["reynolds"], return_balance=True)
            sens = sensors.evaluate(out["cp"], out["cf"], g_cur, b["alpha_deg"], b["targets"])
            data_loss = out["cp"].new_zeros(())
            has_any_sensor = False
            for k, v in sens["losses"].items():
                if sens["active"].get(k, False):
                    has_any_sensor = True
                    data_loss = data_loss + sensor_w.get(k, 1.0) * v
            if has_any_sensor or teacher is not None:
                active_sup_batches += 1

            dist_loss = out["cp"].new_zeros(())
            gdist_loss = out["cp"].new_zeros(())
            if teacher is not None and args.distill_weight > 0.0:
                with torch.no_grad():
                    t_out = teacher(
                        b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=b["outlet"]
                    )
                w = g_cur.areas * g_cur.valid.float()
                wn = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
                d_cp = (_asinh_mse(out["cp"], t_out["cp"], scale=1.0) * wn).sum(dim=1).mean()
                d_cf = (((out["cf"] - t_out["cf"]) / 0.005).square().mean(dim=-1) * wn).sum(dim=1).mean()
                d_loads = ((out["loads"] - t_out["loads"]) / t_out["loads"].abs().clamp_min(floors)).square().mean()
                dist_loss = d_cp + 0.5 * d_cf + 1.5 * d_loads

            if use_gdist and xyz_req is not None:
                g_tgt = _teacher_approx_vertex_gradient(teacher, b)
                g_list = []
                for k in range(3):
                    (gk,) = torch.autograd.grad(out["loads"][:, k].sum(), xyz_req, create_graph=True, retain_graph=True)
                    g_list.append(gk)
                g_pred = torch.stack(g_list, dim=1)
                gdist_loss = _vjp_gradient_metrics(g_pred, g_tgt, b["vert_valid"], b["has_vjp"])["loss"]

            total = (
                data_loss
                + float(args.distill_weight) * dist_loss
                + float(args.grad_distill_weight) * gdist_loss
                + 2e-3 * out["slice_balance"]
            )
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            loss_ep.append(float(total.detach().cpu()))
            dist_ep.append(float(dist_loss.detach().cpu()))
            grad_ep.append(float(gdist_loss.detach().cpu()))
        sched.step()
        if active_sup_batches == 0:
            raise ValueError("Training epoch had zero active supervision; aborting training.")

        val_m = evaluate_model(model, val_loader, sensors, dev)
        score = composite_aero_score(val_m)
        row = {
            "epoch": epoch,
            "seconds": round(time.perf_counter() - t0, 2),
            "train_loss": float(np.mean(loss_ep)),
            "train_distill": float(np.mean(dist_ep)),
            "train_grad_distill": float(np.mean(grad_ep)),
            "val": val_m,
            "score": score,
        }
        history.append(row)
        if score < best_score:
            best_score = score
            torch.save(
                {
                    "schema": "dpanel_p3_direct_v1",
                    "route": route_tag,
                    "model_config": model.config,
                    "direct_net": model.state_dict(),
                    "teacher_ckpt": str(args.teacher_ckpt),
                    "parent_ckpt_sha256": parent_ckpt_sha256,
                    "dataset_fingerprint": dataset_fp,
                    "unified_manifest_sha256": unified_manifest_sha,
                    "cv_mode": cv_mode_rec,
                    "cv_fold": cv_fold_rec,
                    "split_hash": split_hash,
                    "train_geoms": sorted(set(train_geoms)),
                    "val_geoms": val_geoms,
                    "best_epoch": epoch,
                    "val_metrics": val_m,
                },
                out_dir / "best.pt",
            )
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"ep {epoch:03d}/{args.epochs} ({row['seconds']:.1f}s) | "
                f"val CL={_fmt_opt(val_m['CL_mae'])} CD={_fmt_opt(val_m['CD_counts_mae'], '.1f')}cts "
                f"(P95 {_fmt_opt(val_m['CD_counts_p95'], '.1f')}, "
                f"p={_fmt_opt(val_m['CD_pressure_counts_mae'], '.1f')}/f={_fmt_opt(val_m['CD_friction_counts_mae'], '.1f')}) "
                f"CMy={_fmt_opt(val_m['CMy_mae'])} | Cp={_fmt_opt(val_m['Cp_rmse'])} Cf={_fmt_opt(val_m['Cf_rmse'], '.5f')} "
                f"| ood={_fmt_opt(val_m['ood_rate'], '.1f', 100.0)}%",
                flush=True,
            )

    summary = {
        "args": vars(args),
        "route": route_tag,
        "params": count_parameters(model),
        "dataset_fingerprint": dataset_fp,
        "unified_manifest_sha256": unified_manifest_sha,
        "cv_mode": cv_mode_rec,
        "cv_fold": cv_fold_rec,
        "parent_ckpt_sha256": parent_ckpt_sha256,
        "best_ckpt_sha256": file_sha256(out_dir / "best.pt"),
        "load_stats": loaded["load_stats"],
        "split": {
            "hash": split_hash,
            "train_geoms": sorted(set(train_geoms)),
            "val_geoms": val_geoms,
            "test_geoms": test_geoms,
        },
        "best_score": best_score,
        "history": history,
    }
    if test_loader is not None:
        best_ckpt = torch.load(out_dir / "best.pt", map_location=dev, weights_only=False)
        model.load_state_dict(best_ckpt["direct_net"])
        summary["test_metrics"] = evaluate_model(model, test_loader, sensors, dev)
        print(f"[train_direct:{route_tag}] TEST:", json.dumps(summary["test_metrics"], indent=2), flush=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
