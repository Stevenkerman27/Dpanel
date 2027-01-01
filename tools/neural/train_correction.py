"""Phase 2 / Route C trainer for the shared APHYNITY correction head F_a on precomputed shards.

Supports:
  - Controlled Arm A (``--backbone no_token``) vs Arm B (``--backbone hybrid_k3``) ablation;
  - Component & head ablations (``--correct-mode both|cf_only|cp_only``, ``--head-mode kirchhoff|additive``);
  - Strict geometry-ID train/val/test isolation via ``--split-file``;
  - Heterogeneous Virtual Sensor ablation (``--integral-only-frac`` / ``--taps-only-frac``);
  - Authentic APHYNITY surface H^1 minimal-norm + Adaptive Augmented Lagrangian dual updates;
  - Automatic fitting & val calibration of ``MahalanobisTrustMonitor``.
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
    AphynityAugmentedLagrangian,
    AphynityCorrectionNet,
    HybridAeroModel,
    VirtualSensorSuite,
    build_derived_features,
    count_parameters,
    fit_masked_zscore,
    pool_trust_summary,
    surface_h1_norm,
    transfer_surrogate_trunk_to_correction,
)
from tools.neural.precompute_engine import TRAINING_WAKE_MODE
from tools.neural.training_common import (  # noqa: F401 - re-exported for backward compatibility
    require_powered_features,
    VALID_PANEL_STATUSES,
    PrecomputedAeroDataset,
    _collate_cases,
    _geometry_split_hash,
    _load_shards,
    _record_geom_entity,
    _split_by_geometry,
    _to_device,
    assert_cv_ckpt_compatible,
    build_balanced_sampler,
    composite_aero_score,
    evaluate_model,
    file_sha256,
    fit_calibrated_risk_monitor,
    load_multi_dataset_records,
    load_split_records,
    load_unified_cv_records,
)


def _loss_gradient_probe(corr, sens, objective, al):
    """Sample weighted loss gradients at the shared input projection."""
    shared = tuple(corr.preprocess.parameters())
    grads = {}

    def measure(name, term):
        g = torch.autograd.grad(term, shared, retain_graph=True, allow_unused=True)
        grads[name] = torch.cat([v.detach().flatten() if v is not None else torch.zeros_like(p).flatten()
                                for p, v in zip(shared, g)])

    for name, loss in sens["losses"].items():
        if not sens["active"][name]:
            continue
        term = al.compute_objective(loss.new_zeros(()), {name: loss}, {name: True})["data_al"]
        measure(name, term)
        if name == "integral":
            scale, = torch.autograd.grad(term, loss, retain_graph=True)
            for channel, part in sens["integral_parts"].items():
                measure(channel, scale.detach() * part)
    measure("total", objective["total"])
    nonzero = {name: g for name, g in grads.items() if bool(g.norm() > 0)}
    norms = {name: float(g.norm()) for name, g in grads.items()}
    cosines = {f"{a}:{b}": float(torch.nn.functional.cosine_similarity(u, v, dim=0))
               for i, (a, u) in enumerate(nonzero.items()) for b, v in list(nonzero.items())[i+1:]}
    return {"norms": norms, "cosines": cosines, "counts": sens["counts"]}


def _fmt_opt(val: float | None, fmt: str = ".4f", scale: float = 1.0) -> str:
    return "null" if val is None else format(float(val) * scale, fmt)


@torch.no_grad()
def _fit_normalizers_and_trust(
    model: HybridAeroModel,
    train_loader: DataLoader,
    device: torch.device,
) -> None:
    in_sum = in_sq = phys_sum = phys_sq = None
    count = 0
    trust_summaries = []
    group_ids: list[str] = []
    fv = str(getattr(model, "feature_version", "v5"))
    for raw in train_loader:
        b = _to_device(raw, device)
        bsz = int(b["alpha_deg"].shape[0])
        d = (
            b["derived"]
            if b.get("derived") is not None
            else build_derived_features(
                b["geom"], b["outlet"], b["alpha_deg"], b["mach"], b["reynolds"], feature_version=fv
            )
        )
        valid = b["geom"].valid
        cond_exp = d.global_cond[:, None, :].expand(-1, d.geom_features.shape[1], -1)
        x_raw = torch.cat((d.geom_features, d.phys_features, cond_exp), dim=-1)[valid].double()
        p_raw = d.phys_features[valid].double()
        if in_sum is None:
            in_sum = x_raw.sum(dim=0)
            in_sq = x_raw.square().sum(dim=0)
            phys_sum = p_raw.sum(dim=0)
            phys_sq = p_raw.square().sum(dim=0)
        else:
            in_sum += x_raw.sum(dim=0)
            in_sq += x_raw.square().sum(dim=0)
            phys_sum += p_raw.sum(dim=0)
            phys_sq += p_raw.square().sum(dim=0)
        count += int(x_raw.shape[0])
        trust_summaries.append(pool_trust_summary(d.phys_features, d.global_cond, b["geom"].areas, valid).cpu())
        ds_b = b.get("datasets") or ["unknown"] * bsz
        gn_b = b.get("geom_names") or [f"geom_{i}" for i in range(bsz)]
        group_ids.extend(f"{ds}:{gn}" for ds, gn in zip(ds_b, gn_b))

    in_mean, in_std = fit_masked_zscore(in_sum, in_sq, count, zero_std_tol=1e-3)
    p_mean, p_std = fit_masked_zscore(phys_sum, phys_sq, count, zero_std_tol=1e-3)

    head = model.correction_head
    head.in_mean.copy_(in_mean.to(head.in_mean))
    head.in_std.copy_(in_std.to(head.in_std))
    head.phys_mean.copy_(p_mean.to(head.phys_mean))
    head.phys_std.copy_(p_std.to(head.phys_std))

    all_trust = torch.cat(trust_summaries, dim=0)
    if len(all_trust) >= 2:
        # Strict zero-leakage threshold calibration via deterministic group-OOB CV inside train folds.
        model.trust_monitor.fit(
            all_trust.to(device),
            val_summaries=None,
            group_ids=group_ids,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Route C APHYNITY correction head F_a.")
    parser.add_argument("--unified-manifest", type=str, default="", help="Unified 5-fold RANS manifest JSON (preferred)")
    parser.add_argument("--cv-mode", choices=("five_fold", "one_fold_split", "one_fold_overfit"), default="five_fold")
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--analysis-only-dataset", type=str, default="", help="Explicit single-dataset diagnostic filter")
    parser.add_argument("--allow-legacy-single-dataset", action="store_true", help="Allow legacy --precomputed/--dataset-manifest")
    parser.add_argument("--precomputed", type=str, default="", help="Legacy directory with shards/train")
    parser.add_argument("--dataset-manifest", type=str, default="", help="Legacy multi-dataset JSON manifest")
    parser.add_argument("--balance-geometry", action="store_true",
                        help="Give equal mass to each geometry entity within a dataset")
    parser.add_argument("--balance-temp", type=float, default=1.0, help="Multi-dataset sampling temperature (1.0=natural, 0.5=sqrt, 0.0=equal)")
    parser.add_argument("--out", type=str, default="", help="Experiment directory under models/rans_head/")
    parser.add_argument("--backbone", choices=("no_token", "hybrid_k3"), default="hybrid_k3")
    parser.add_argument("--feature-version", choices=("v5",), default="v5")
    parser.add_argument("--head-mode", choices=("kirchhoff", "additive"), default="kirchhoff")
    parser.add_argument("--correct-mode", choices=("both", "cf_only", "cp_only"), default="both")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--edge-width", type=int, default=24)
    parser.add_argument("--no-suction-saturation", action="store_true", help="Disable smooth physical vacuum/suction saturation on Kirchhoff Cp base")
    parser.add_argument("--k3-hops", type=int, default=1, help="Number of K=3 local edge message-passing hops")
    parser.add_argument("--init-from-surrogate", type=str, default="", help="Optional pure-inviscid PanelSurrogateNet best.pt to transfer geometry trunk from (M3)")
    parser.add_argument("--trunk-lr-scale", type=float, default=1.0, help="Learning-rate multiplier for transferred trunk params (incl. preprocess.0.weight) when --init-from-surrogate is set")
    parser.add_argument("--train-geom-frac", type=float, default=1.0, help="Optional stratified fraction (0, 1] of train geometry entities for scarce-RANS transfer ablation; keeps val_recs unchanged")
    parser.add_argument("--risk-threshold-counts", type=float, default=25.0, help="Target CD error threshold (counts) for CalibratedRiskMonitor")
    parser.add_argument("--no-normal-dot", action="store_true", help="Disable n_i·n_j crease feature on K=3 edges")
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--gamma-smooth", type=float, default=0.05)
    parser.add_argument("--h1-weight", type=float, default=1.0, help="Scale on APHYNITY H^1 norm (0.0 for pure-data capacity check)")
    parser.add_argument("--dual-every", type=int, default=5)
    parser.add_argument("--grad-probe-every", type=int, default=0,
                        help="Sample weighted sensor gradients on the first batch every N epochs (0 disables)")
    parser.add_argument("--integral-only-frac", type=float, default=0.0)
    parser.add_argument("--taps-only-frac", type=float, default=0.0)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--split-file", type=str, default="", help="Optional locked JSON with train_geoms/val_geoms")
    parser.add_argument("--no-test", action="store_true", help="Do not load or evaluate test split (default behavior)")
    parser.add_argument("--eval-test", action="store_true", help="Explicitly opt-in to load/evaluate test split")
    parser.add_argument("--overfit", action="store_true", help="Train and evaluate on exact same subset to verify capacity")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(int(args.num_threads))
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
            require_rans=True,
            analysis_only_dataset=args.analysis_only_dataset.strip(),
        )
    elif args.dataset_manifest.strip():
        if not args.allow_legacy_single_dataset:
            raise ValueError("Pass --unified-manifest (preferred) or --allow-legacy-single-dataset for legacy --dataset-manifest")
        loaded = load_multi_dataset_records(
            Path(args.dataset_manifest),
            only_converged=True,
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
            only_converged=True,
            require_rans=True,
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
    full_split_hash = str(loaded["split_hash"])
    split_hash = full_split_hash
    dataset_fp = loaded.get("dataset_fingerprint")

    train_geom_frac = float(args.train_geom_frac)
    if not (0.0 < train_geom_frac <= 1.0):
        raise ValueError(f"--train-geom-frac must be in (0, 1], got {train_geom_frac}")
    if train_geom_frac < 1.0:
        by_ds_ents: dict[str, set[str]] = {}
        for r in train_recs:
            ds_k = str(r.get("dataset", ""))
            by_ds_ents.setdefault(ds_k, set()).add(_record_geom_entity(r))
        rng_sub = random.Random(args.seed + 777)
        keep_keys: set[tuple[str, str]] = set()
        for ds_k in sorted(by_ds_ents):
            ents = sorted(by_ds_ents[ds_k])
            rng_sub.shuffle(ents)
            n_keep = max(1, int(round(train_geom_frac * len(ents))))
            for ent in ents[:n_keep]:
                keep_keys.add((ds_k, ent))
        train_recs = [r for r in train_recs if (str(r.get("dataset", "")), _record_geom_entity(r)) in keep_keys]
        train_geoms = sorted({f"{r.get('dataset', '')}:{r['geom_name']}" for r in train_recs})
        if not train_recs or not set(train_geoms).isdisjoint(set(val_geoms)):
            raise RuntimeError("Scarce-RANS sub-sampling produced empty train set or overlapped val_geoms")
        split_hash = _geometry_split_hash(train_geoms, val_geoms, test_geoms)
        print(
            f"[train_correction] Scarce-RANS sub-sample: frac={train_geom_frac:.3f} -> "
            f"train={len(train_recs)} cases ({len(train_geoms)} geoms), val={len(val_recs)} unchanged "
            f"(full_split={full_split_hash}, sub_split={split_hash})",
            flush=True,
        )

    rng = random.Random(args.seed + 1)
    rng.shuffle(train_geoms)
    n_int = int(round(len(train_geoms) * args.integral_only_frac))
    n_tap = int(round(len(train_geoms) * args.taps_only_frac))
    int_geoms = set(train_geoms[:n_int])
    tap_geoms = set(train_geoms[n_int : n_int + n_tap])

    train_ds = PrecomputedAeroDataset(
        train_recs, integral_only_geoms=int_geoms, taps_only_geoms=tap_geoms, seed=args.seed
    )
    val_ds = PrecomputedAeroDataset(val_recs, seed=args.seed + 2)
    test_ds = PrecomputedAeroDataset(test_recs, seed=args.seed + 3) if test_recs else None
    train_ds.precompute_exact_derived(dev, feature_version=args.feature_version, batch_size=args.batch)
    if val_recs is train_recs:
        val_ds._derived_cache = train_ds._derived_cache
    else:
        val_ds.precompute_exact_derived(dev, feature_version=args.feature_version, batch_size=args.batch)
    if test_ds is not None:
        test_ds.precompute_exact_derived(dev, feature_version=args.feature_version, batch_size=args.batch)
    train_sampler = build_balanced_sampler(train_recs, temperature=args.balance_temp,
                                           balance_geometry=args.balance_geometry, seed=args.seed)
    fit_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=False, collate_fn=_collate_cases)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        collate_fn=_collate_cases,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, collate_fn=_collate_cases)
    test_loader = (
        DataLoader(test_ds, batch_size=args.batch, shuffle=False, collate_fn=_collate_cases)
        if test_ds is not None
        else None
    )

    surr_ckpt = None
    if args.init_from_surrogate.strip():
        surr_ckpt = torch.load(Path(args.init_from_surrogate), map_location=dev, weights_only=False)
        if surr_ckpt.get("parent_ckpt_sha256"):
            raise ValueError(
                "Refusing --init-from-surrogate from a swap-finetuned PanelSurrogateNet "
                f"(parent_ckpt_sha256={surr_ckpt.get('parent_ckpt_sha256')!r}): "
                "swap distillation embeds full-fold RANS supervision and would leak labels."
            )
        assert_cv_ckpt_compatible(
            surr_ckpt,
            expected_cv_mode=cv_mode_rec,
            expected_fold=cv_fold_rec,
            expected_split_hash=full_split_hash,
            label="panel_surrogate",
        )
        s_cfg = surr_ckpt["model_config"]
        slices = tuple(int(v) for v in s_cfg["slices"])
        args.layers = int(s_cfg["layers"])
        args.width = int(s_cfg["width"])
        args.heads = int(s_cfg["heads"])
    else:
        slices = (
            (16, 8)
            if args.layers == 2
            else ((32, 16, 16) if args.layers == 3 else tuple([32, 32] + [16] * (args.layers - 2)))
        )
    corr = AphynityCorrectionNet(
        backbone=args.backbone,
        width=args.width,
        heads=args.heads,
        layers=args.layers,
        slices=slices,
        edge_width=args.edge_width,
        include_normal_dot=(not args.no_normal_dot),
        k3_hops=args.k3_hops,
        head_mode=args.head_mode,
        correct_mode=args.correct_mode,
        feature_version=args.feature_version,
        suction_saturation=(not args.no_suction_saturation),
    ).to(dev)
    model = HybridAeroModel(corr).to(dev)
    _fit_normalizers_and_trust(model, fit_loader, dev)

    transfer_summary = None
    transferred_names: set[str] = set()
    if surr_ckpt is not None:
        transfer_summary = transfer_surrogate_trunk_to_correction(
            corr, surr_ckpt["panel_surrogate"], surr_ckpt["model_config"]
        )
        transferred_names = set(transfer_summary.pop("transferred_param_names"))
        print(
            f"[train_correction] M3 trunk transfer from {args.init_from_surrogate}: "
            f"{transfer_summary['transferred_params']:,}/{transfer_summary['total_corr_params']:,} params "
            f"(k3_blocks={transfer_summary['k3_copied_blocks']}, trunk_lr_scale={args.trunk_lr_scale})",
            flush=True,
        )
        if corr.backbone == "hybrid_k3" and transfer_summary["k3_copied_blocks"] == 0:
            s_cfg = surr_ckpt["model_config"]
            print(
                "[train_correction] WARN M3 skipped K=3 local-edge transfer "
                f"(surr edge_width={s_cfg.get('edge_width')}, k3_hops={s_cfg.get('k3_hops', 1)} vs "
                f"corr edge_width={corr.config.get('edge_width')}, k3_hops={corr.k3_hops}). "
                "Pass matching --edge-width and --k3-hops to transfer K=3 blocks.",
                flush=True,
            )

    sensors = VirtualSensorSuite()
    al = AphynityAugmentedLagrangian(
        tolerances={"surface_cp": 2e-3, "surface_cf": 4e-2, "taps": 2e-3, "integral": 2e-3},
        init_lambda=20.0,
        rho=25.0,
    )
    if transferred_names and float(args.trunk_lr_scale) != 1.0:
        trunk_params = [p for n, p in corr.named_parameters() if n in transferred_names]
        new_params = [p for n, p in corr.named_parameters() if n not in transferred_names]
        opt = torch.optim.AdamW(
            [
                {"params": trunk_params, "lr": args.lr * float(args.trunk_lr_scale)},
                {"params": new_params, "lr": args.lr},
            ],
            weight_decay=1e-4,
        )
    else:
        opt = torch.optim.AdamW(corr.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.03)

    repo_root = Path(__file__).resolve().parents[2]
    if args.out.strip():
        out_dir = Path(args.out)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = repo_root / "models" / "rans_head" / f"{stamp}_{args.backbone}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[train_correction] backbone={args.backbone} head={args.head_mode} mode={args.correct_mode} "
        f"h1={args.h1_weight} params={count_parameters(corr):,} | "
        f"train={len(train_recs)} val={len(val_recs)} test={len(test_recs)} | "
        f"int_only={len(int_geoms)} taps_only={len(tap_geoms)} split={split_hash} dev={dev}",
        flush=True,
    )

    best_score = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        sensor_num: dict[str, float] = {}
        sensor_den: dict[str, int] = {}
        h1_num = 0.0
        h1_den = 0
        probe = None
        grad_norm_sum = torch.zeros((), device=dev)
        grad_clipped = torch.zeros((), dtype=torch.long, device=dev)
        n_steps = 0
        for step, raw in enumerate(train_loader):
            probe_now = args.grad_probe_every > 0 and (epoch - 1) % args.grad_probe_every == 0 and step == 0
            b = _to_device(raw, dev)
            bsz = int(b["alpha_deg"].shape[0])
            opt.zero_grad()
            out = model(
                b["geom"], b["alpha_deg"], b["mach"], b["reynolds"],
                panel_outlet=b["outlet"], precomputed_derived=b.get("derived"), return_balance=True,
            )
            sens = sensors.evaluate(out["cp"], out["cf"], b["geom"], b["alpha_deg"], b["targets"],
                                    return_integral_parts=probe_now)
            h1 = surface_h1_norm(out["delta_cp"], out["delta_cf"], b["geom"], gamma_smooth=args.gamma_smooth)
            obj = al.compute_objective(
                float(args.h1_weight) * h1["h1"],
                sens["losses"],
                sens["active"],
                slice_balance=out["slice_balance"],
            )
            if probe_now:
                probe = _loss_gradient_probe(corr, sens, obj, al)
                probe["datasets"] = b["datasets"]
                probe["geometry"] = b["geom_names"]
            obj["total"].backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(corr.parameters(), 2.0)
            grad_norm_sum += grad_norm.to(dev)
            grad_clipped += (grad_norm > 2.0).to(dev)
            n_steps += 1
            opt.step()

            h1_num += float(h1["h1"].detach().cpu()) * bsz
            h1_den += bsz
            sens_counts = sens["denominators"]
            for k, v in sens["losses"].items():
                if sens["active"].get(k, False):
                    cnt = int(sens_counts.get(k, bsz))
                    if cnt > 0:
                        sensor_num[k] = sensor_num.get(k, 0.0) + float(v.detach().cpu()) * cnt
                        sensor_den[k] = sensor_den.get(k, 0) + cnt
        sched.step()

        if not sensor_den:
            raise ValueError("Training epoch had zero active virtual sensor supervision; aborting training.")
        mean_sens = {k: float(sensor_num[k] / sensor_den[k]) for k in sensor_num if sensor_den.get(k, 0) > 0}
        if epoch % args.dual_every == 0:
            al.dual_step(mean_sens)

        val_m = evaluate_model(model, val_loader, sensors, dev, al=al)
        score = composite_aero_score(val_m)
        row = {
            "epoch": epoch,
            "seconds": round(time.perf_counter() - t0, 2),
            "train_h1": float(h1_num / max(h1_den, 1)),
            "train_sensors": mean_sens,
            "train_sensor_counts": dict(sensor_den),
            "grad_norm_mean_pre_clip": float(grad_norm_sum / max(n_steps, 1)),
            "grad_clipped_steps": int(grad_clipped),
            "optimizer_steps": n_steps,
            "loss_gradient_probe": probe,
            "train_violations": al.constraint_violations(mean_sens),
            "lambdas": dict(al.lambdas),
            "val": val_m,
            "score": score,
        }
        history.append(row)
        if score < best_score:
            best_score = score
            torch.save(
                {
                    "schema": "dpanel_p3_correction_v2",
                    "backbone": args.backbone,
                    "model_config": corr.config,
                    "correction_head": corr.state_dict(),
                    "trust_monitor": model.trust_monitor.state_dict(),
                    "al_state": al.state_dict(),
                    "wake_mode": TRAINING_WAKE_MODE,
                    "dataset_fingerprint": dataset_fp,
                    "unified_manifest_sha256": unified_manifest_sha,
                    "cv_mode": cv_mode_rec,
                    "cv_fold": cv_fold_rec,
                    "split_hash": split_hash,
                    "full_split_hash": full_split_hash,
                    "train_geom_frac": train_geom_frac,
                    "train_geoms": sorted(set(train_geoms)),
                    "val_geoms": val_geoms,
                    "best_epoch": epoch,
                    "val_metrics": val_m,
                    "transfer_init_summary": transfer_summary,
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
                f"| ood={_fmt_opt(val_m['ood_rate'], '.1f', 100.0)}% h1={row['train_h1']:.3f}",
                flush=True,
            )

    # Reload best checkpoint and calibrate selection-aware risk monitor strictly on train_recs (zero val touch).
    best_ckpt = torch.load(out_dir / "best.pt", map_location=dev, weights_only=False)
    corr.load_state_dict(best_ckpt["correction_head"])
    model.trust_monitor.load_state_dict(best_ckpt["trust_monitor"])
    if is_overfit and (len(train_recs) < 8 or len(set(train_geoms)) < 2):
        risk_diag = {"calibrated": False, "reason": "insufficient_independent_training_data"}
    else:
        risk_diag = fit_calibrated_risk_monitor(
            model, fit_loader, dev, threshold_counts=args.risk_threshold_counts, use_fast_mode=False
        )
    best_ckpt["risk_monitor"] = model.risk_monitor.state_dict()
    best_ckpt["risk_fit_diag"] = risk_diag
    torch.save(best_ckpt, out_dir / "best.pt")
    post_cal_val = evaluate_model(model, val_loader, sensors, dev, al=al)
    risk_status = (
        f"reg={risk_diag['reg_best']} oob_r2_log_cd={risk_diag['oob_r2_log_cd']:.3f} "
        f"scale={risk_diag['conformal_scale_cd']:.3f}" if "reg_best" in risk_diag
        else f"not calibrated: {risk_diag['reason']}"
    )
    print(
        f"[train_correction] risk_cal {risk_status} | "
        f"val risk={_fmt_opt(post_cal_val.get('risk_rate'), '.1f', 100.0)}% "
        f"comb={_fmt_opt(post_cal_val.get('combined_guard_rate'), '.1f', 100.0)}%",
        flush=True,
    )

    summary = {
        "args": vars(args),
        "params": count_parameters(corr),
        "wake_mode": TRAINING_WAKE_MODE,
        "dataset_fingerprint": dataset_fp,
        "unified_manifest_sha256": unified_manifest_sha,
        "cv_mode": cv_mode_rec,
        "cv_fold": cv_fold_rec,
        "best_ckpt_sha256": file_sha256(out_dir / "best.pt"),
        "risk_fit_diag": risk_diag,
        "post_calibration_val_metrics": post_cal_val,
        "load_stats": loaded["load_stats"],
        "split": {
            "hash": split_hash,
            "full_split_hash": full_split_hash,
            "train_geom_frac": train_geom_frac,
            "train_geoms": sorted(set(train_geoms)),
            "val_geoms": val_geoms,
            "test_geoms": test_geoms,
        },
        "best_score": best_score,
        "transfer_init_summary": transfer_summary,
        "history": history,
    }
    if test_loader is not None:
        summary["test_metrics"] = evaluate_model(model, test_loader, sensors, dev, al=al)
        print("[train_correction] TEST:", json.dumps(summary["test_metrics"], indent=2), flush=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
