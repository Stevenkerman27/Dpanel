"""Phase 2 trainer for the shared APHYNITY correction head F_a on precomputed exact DPanel shards.

Supports:
  - Controlled Arm A (``--backbone no_token``) vs Arm B (``--backbone hybrid_k3``) ablation;
  - Strict geometry-ID train/val/test isolation;
  - Heterogeneous Virtual Sensor ablation (``--integral-only-frac`` / ``--taps-only-frac``);
  - Authentic APHYNITY surface H^1 minimal-norm + Adaptive Augmented Lagrangian dual updates;
  - Automatic fitting of ``MahalanobisTrustMonitor`` on training physics summaries;
  - Regime-stratified evaluation (attached low-M, high-subsonic M>=0.35, high-|alpha|>=12 deg).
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
from torch.utils.data import DataLoader, Dataset

from panel.neural import (
    AphynityAugmentedLagrangian,
    AphynityCorrectionNet,
    HybridAeroModel,
    PanelOutlet,
    VirtualSensorSuite,
    build_derived_features,
    count_parameters,
    pool_trust_summary,
    surface_geometry_from_xyz,
    surface_h1_norm,
)


def _load_shards(shard_dir: Path, *, only_converged: bool = False) -> list[dict]:
    records: list[dict] = []
    skipped_bad = 0
    for p in sorted(shard_dir.glob("shard_*.pt")):
        items = torch.load(p, map_location="cpu", weights_only=False)
        for rec in items:
            if only_converged and not rec.get("converged", True):
                continue
            if not all(
                bool(torch.isfinite(rec[k]).all())
                for k in ("cp_panel", "u_e_panel", "cp_rans", "cf_rans", "loads_rans")
            ):
                skipped_bad += 1
                continue
            records.append(rec)
    if skipped_bad:
        print(f"[_load_shards] Skipped {skipped_bad} non-finite records from {shard_dir}", flush=True)
    return records


def _split_by_geometry(
    records: list[dict],
    *,
    val_fraction: float = 0.12,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    geoms = sorted({r["geom_name"] for r in records})
    rng = random.Random(seed)
    rng.shuffle(geoms)
    n_val = max(1, int(round(len(geoms) * val_fraction))) if len(geoms) > 1 else 0
    val_geoms = set(geoms[:n_val])
    train_recs = [r for r in records if r["geom_name"] not in val_geoms]
    val_recs = [r for r in records if r["geom_name"] in val_geoms]
    return train_recs, val_recs


class PrecomputedAeroDataset(Dataset):
    """In-memory dataset of precomputed exact DPanel + projected RANS cases."""

    def __init__(
        self,
        records: list[dict],
        *,
        integral_only_geoms: set[str] | None = None,
        taps_only_geoms: set[str] | None = None,
        n_taps: int = 32,
        seed: int = 0,
    ) -> None:
        self.records = records
        self.integral_only = integral_only_geoms or set()
        self.taps_only = taps_only_geoms or set()
        self.n_taps = int(n_taps)
        rng = np.random.default_rng(seed)
        self.tap_indices: list[np.ndarray] = []
        self._geom_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for rec in records:
            n_f = int(rec["faces"].shape[0])
            k = min(self.n_taps, n_f)
            self.tap_indices.append(rng.choice(n_f, size=k, replace=False).astype(np.int64))
            gname = rec["geom_name"]
            if gname not in self._geom_cache:
                g1 = surface_geometry_from_xyz(
                    rec["xyz"].to(torch.float32),
                    rec["faces"].to(torch.long),
                    neighbors=rec["neighbors"].to(torch.long),
                    neighbor_mask=rec["neighbor_mask"].to(torch.bool),
                    ref_area=1.0,
                    ref_chord=1.0,
                    ref_point=(0.0, 0.0, 0.0),
                )
                self._geom_cache[gname] = (g1.centers[0], g1.normals[0], g1.areas[0])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        gname = rec["geom_name"]
        mode = "full"
        if gname in self.integral_only:
            mode = "integral_only"
        elif gname in self.taps_only:
            mode = "taps_only"
        centers, normals, areas = self._geom_cache[gname]
        return {
            **rec,
            "sensor_mode": mode,
            "tap_idx": self.tap_indices[idx],
            "_centers": centers,
            "_normals": normals,
            "_areas": areas,
        }


def _collate_cases(batch: list[dict]) -> dict[str, object]:
    """Collate variable-face-count closed meshes into padded ``[B, N_max, ...]`` tensors."""
    bsz = len(batch)
    n_max = max(int(item["faces"].shape[0]) for item in batch)
    v_max = max(int(item["xyz"].shape[0]) for item in batch)
    m_taps = max(int(len(item["tap_idx"])) for item in batch)

    xyz_pad = torch.zeros((bsz, v_max, 3), dtype=torch.float32)
    faces_pad = torch.zeros((bsz, n_max, 3), dtype=torch.long)
    vert_valid = torch.zeros((bsz, v_max), dtype=torch.bool)
    load_grad_xyz = torch.zeros((bsz, 3, v_max, 3), dtype=torch.float32)
    has_vjp = torch.zeros((bsz,), dtype=torch.bool)

    centers = torch.zeros((bsz, n_max, 3), dtype=torch.float32)
    normals = torch.zeros((bsz, n_max, 3), dtype=torch.float32)
    normals[..., 2] = 1.0
    areas = torch.zeros((bsz, n_max), dtype=torch.float32)
    neighbors = torch.zeros((bsz, n_max, 3), dtype=torch.long)
    neighbor_mask = torch.zeros((bsz, n_max, 3), dtype=torch.bool)
    valid = torch.zeros((bsz, n_max), dtype=torch.bool)

    cp_panel = torch.zeros((bsz, n_max), dtype=torch.float32)
    u_e_panel = torch.zeros((bsz, n_max, 3), dtype=torch.float32)
    cp_rans = torch.zeros((bsz, n_max), dtype=torch.float32)
    cf_rans = torch.zeros((bsz, n_max, 3), dtype=torch.float32)

    has_surface_cp = torch.zeros((bsz,), dtype=torch.bool)
    has_surface_cf = torch.zeros((bsz,), dtype=torch.bool)
    tap_face_idx = torch.zeros((bsz, m_taps, 1), dtype=torch.long)
    tap_weights = torch.ones((bsz, m_taps, 1), dtype=torch.float32)
    tap_cp = torch.zeros((bsz, m_taps), dtype=torch.float32)
    tap_mask = torch.zeros((bsz, m_taps), dtype=torch.bool)
    integral_loads = torch.zeros((bsz, 3), dtype=torch.float32)
    integral_mask = torch.ones((bsz, 3), dtype=torch.bool)

    alphas = torch.zeros((bsz,), dtype=torch.float32)
    machs = torch.zeros((bsz,), dtype=torch.float32)
    reynolds = torch.zeros((bsz,), dtype=torch.float32)

    for b, item in enumerate(batch):
        n_f = int(item["faces"].shape[0])
        n_v = int(item["xyz"].shape[0])
        xyz_pad[b, :n_v] = item["xyz"].to(torch.float32)
        faces_pad[b, :n_f] = item["faces"].to(torch.long)
        vert_valid[b, :n_v] = True
        if "load_grad_xyz" in item and bool(torch.isfinite(item["load_grad_xyz"]).all()):
            load_grad_xyz[b, :, :n_v] = item["load_grad_xyz"].to(torch.float32)
            has_vjp[b] = True
        if "_centers" in item:
            centers[b, :n_f] = item["_centers"]
            normals[b, :n_f] = item["_normals"]
            areas[b, :n_f] = item["_areas"]
        else:
            g1 = surface_geometry_from_xyz(
                item["xyz"].to(torch.float32),
                item["faces"].to(torch.long),
                neighbors=item["neighbors"].to(torch.long),
                neighbor_mask=item["neighbor_mask"].to(torch.bool),
                ref_area=1.0,
                ref_chord=1.0,
                ref_point=(0.0, 0.0, 0.0),
            )
            centers[b, :n_f] = g1.centers[0]
            normals[b, :n_f] = g1.normals[0]
            areas[b, :n_f] = g1.areas[0]
        neighbors[b, :n_f] = item["neighbors"].to(torch.long)
        neighbor_mask[b, :n_f] = item["neighbor_mask"].to(torch.bool)
        valid[b, :n_f] = True

        cp_panel[b, :n_f] = item["cp_panel"]
        u_e_panel[b, :n_f] = item["u_e_panel"]
        cp_rans[b, :n_f] = item["cp_rans"]
        cf_rans[b, :n_f] = item["cf_rans"]
        integral_loads[b] = item["loads_rans"]

        smode = item["sensor_mode"]
        if smode == "full":
            has_surface_cp[b] = True
            has_surface_cf[b] = True
        elif smode == "taps_only":
            t_idx = torch.as_tensor(item["tap_idx"], dtype=torch.long)
            k = len(t_idx)
            tap_face_idx[b, :k, 0] = t_idx
            tap_cp[b, :k] = item["cp_rans"][t_idx]
            tap_mask[b, :k] = True
        elif smode == "integral_only":
            # Simulate CL/CD-only polar data (no CMy, no surface).
            integral_mask[b, 2] = False

        alphas[b] = float(item["alpha_deg"])
        machs[b] = float(item["mach"])
        reynolds[b] = float(item["reynolds"])

    from panel.neural.features import SurfaceGeometry

    geom = SurfaceGeometry(
        centers=centers,
        normals=normals,
        areas=areas,
        neighbors=neighbors,
        neighbor_mask=neighbor_mask,
        valid=valid,
        ref_area=torch.ones((bsz,), dtype=torch.float32),
        ref_chord=torch.ones((bsz,), dtype=torch.float32),
        ref_length=torch.ones((bsz,), dtype=torch.float32),
        ref_point=torch.zeros((bsz, 3), dtype=torch.float32),
    )
    outlet = PanelOutlet(cp=cp_panel, u_e=u_e_panel)
    targets = {
        "surface_cp": cp_rans,
        "has_surface_cp": has_surface_cp,
        "surface_cf": cf_rans,
        "has_surface_cf": has_surface_cf,
        "tap_face_idx": tap_face_idx,
        "tap_weights": tap_weights,
        "tap_cp": tap_cp,
        "tap_mask": tap_mask,
        "integral_loads": integral_loads,
        "integral_mask": integral_mask,
    }
    return {
        "geom": geom,
        "xyz": xyz_pad,
        "faces": faces_pad,
        "vert_valid": vert_valid,
        "load_grad_xyz": load_grad_xyz,
        "has_vjp": has_vjp,
        "outlet": outlet,
        "targets": targets,
        "alpha_deg": alphas,
        "mach": machs,
        "reynolds": reynolds,
    }


def _to_device(batch: dict, device: torch.device) -> dict:
    from panel.neural.features import SurfaceGeometry

    g = batch["geom"]
    geom_d = SurfaceGeometry(
        centers=g.centers.to(device),
        normals=g.normals.to(device),
        areas=g.areas.to(device),
        neighbors=g.neighbors.to(device),
        neighbor_mask=g.neighbor_mask.to(device),
        valid=g.valid.to(device),
        ref_area=g.ref_area.to(device),
        ref_chord=g.ref_chord.to(device),
        ref_length=g.ref_length.to(device),
        ref_point=g.ref_point.to(device),
    )
    o = batch["outlet"]
    outlet_d = PanelOutlet(cp=o.cp.to(device), u_e=o.u_e.to(device))
    targets_d = {k: v.to(device) for k, v in batch["targets"].items()}
    return {
        "geom": geom_d,
        "xyz": batch["xyz"].to(device),
        "faces": batch["faces"].to(device),
        "vert_valid": batch["vert_valid"].to(device),
        "load_grad_xyz": batch["load_grad_xyz"].to(device),
        "has_vjp": batch["has_vjp"].to(device),
        "outlet": outlet_d,
        "targets": targets_d,
        "alpha_deg": batch["alpha_deg"].to(device),
        "mach": batch["mach"].to(device),
        "reynolds": batch["reynolds"].to(device),
    }


@torch.no_grad()
def _fit_normalizers_and_trust(model: HybridAeroModel, loader: DataLoader, device: torch.device) -> None:
    in_sum = in_sq = phys_sum = phys_sq = None
    count = 0
    trust_summaries = []
    for raw in loader:
        b = _to_device(raw, device)
        d = build_derived_features(b["geom"], b["outlet"], b["alpha_deg"], b["mach"], b["reynolds"])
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

    in_mean = in_sum / max(count, 1)
    in_std = torch.sqrt((in_sq / max(count, 1) - in_mean.square()).clamp_min(1e-6))
    p_mean = phys_sum / max(count, 1)
    p_std = torch.sqrt((phys_sq / max(count, 1) - p_mean.square()).clamp_min(1e-6))

    head = model.correction_head
    head.in_mean.copy_(in_mean.to(head.in_mean))
    head.in_std.copy_(in_std.to(head.in_std))
    head.phys_mean.copy_(p_mean.to(head.phys_mean))
    head.phys_std.copy_(p_std.to(head.phys_std))

    all_trust = torch.cat(trust_summaries, dim=0)
    if len(all_trust) >= 2:
        model.trust_monitor.fit(all_trust.to(device))


@torch.no_grad()
def evaluate_model(
    model: HybridAeroModel,
    loader: DataLoader,
    sensors: VirtualSensorSuite,
    device: torch.device,
) -> dict:
    model.eval()
    cl_errs, cd_errs, cm_errs = [], [], []
    base_cl_errs, base_cd_errs = [], []
    cp_rmses, cf_rmses, h1_vals = [], [], []
    alphas_all, machs_all = [], []

    for raw in loader:
        b = _to_device(raw, device)
        out = model(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=b["outlet"])
        tgt = b["targets"]["integral_loads"]
        cl_errs.append((out["CL"] - tgt[:, 0]).abs().cpu())
        cd_errs.append((out["CD"] - tgt[:, 1]).abs().cpu())
        cm_errs.append((out["CM_y"] - tgt[:, 2]).abs().cpu())

        # Compare against pure physics baseline (delta == 0).
        from panel.neural.sensors import integrate_surface_loads

        base_loads = integrate_surface_loads(
            out["cp_panel"], out["cf_base"], b["geom"], b["alpha_deg"]
        )
        base_cl_errs.append((base_loads["CL"] - tgt[:, 0]).abs().cpu())
        base_cd_errs.append((base_loads["CD"] - tgt[:, 1]).abs().cpu())

        w = b["geom"].areas * b["geom"].valid.float()
        wn = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
        cp_rmses.append(torch.sqrt(((out["cp"] - b["targets"]["surface_cp"]).square() * wn).sum(dim=1)).cpu())
        cf_rmses.append(
            torch.sqrt(((out["cf"] - b["targets"]["surface_cf"]).square().mean(dim=-1) * wn).sum(dim=1)).cpu()
        )
        h1_vals.append(float(surface_h1_norm(out["delta_cp"], out["delta_cf"], b["geom"])["h1"].cpu()))
        alphas_all.append(b["alpha_deg"].cpu())
        machs_all.append(b["mach"].cpu())

    cl_e = torch.cat(cl_errs)
    cd_e = torch.cat(cd_errs)
    cm_e = torch.cat(cm_errs)
    bcl_e = torch.cat(base_cl_errs)
    bcd_e = torch.cat(base_cd_errs)
    cp_r = torch.cat(cp_rmses)
    cf_r = torch.cat(cf_rmses)
    aa = torch.cat(alphas_all)
    mm = torch.cat(machs_all)

    def _subset_metrics(mask: torch.Tensor) -> dict | None:
        if not bool(mask.any()):
            return None
        return {
            "count": int(mask.sum()),
            "CL_mae": float(cl_e[mask].mean()),
            "CD_counts_mae": float(cd_e[mask].mean() * 1e4),
            "CMy_mae": float(cm_e[mask].mean()),
            "Cp_rmse": float(cp_r[mask].mean()),
            "Cf_rmse": float(cf_r[mask].mean()),
        }

    return {
        "count": int(len(cl_e)),
        "CL_mae": float(cl_e.mean()),
        "CD_counts_mae": float(cd_e.mean() * 1e4),
        "CMy_mae": float(cm_e.mean()),
        "baseline_CL_mae": float(bcl_e.mean()),
        "baseline_CD_counts_mae": float(bcd_e.mean() * 1e4),
        "Cp_rmse": float(cp_r.mean()),
        "Cf_rmse": float(cf_r.mean()),
        "mean_h1": float(np.mean(h1_vals)),
        "regimes": {
            "attached_low_M": _subset_metrics((aa.abs() < 8.0) & (mm < 0.35)),
            "high_subsonic_M35": _subset_metrics(mm >= 0.35),
            "high_alpha_12deg": _subset_metrics(aa.abs() >= 12.0),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 2 APHYNITY correction head F_a.")
    parser.add_argument("--precomputed", type=str, required=True, help="Directory with shards/train and shards/test")
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="Experiment directory (default: models/rans_head/<timestamp>_<backbone>)",
    )
    parser.add_argument("--backbone", choices=("no_token", "hybrid_k3"), default="hybrid_k3")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--edge-width", type=int, default=24)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--gamma-smooth", type=float, default=0.05)
    parser.add_argument("--h1-weight", type=float, default=1.0, help="Scale on APHYNITY H^1 norm (0.0 for pure-data capacity check)")
    parser.add_argument("--dual-every", type=int, default=5)
    parser.add_argument("--integral-only-frac", type=float, default=0.0)
    parser.add_argument("--taps-only-frac", type=float, default=0.0)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--overfit", action="store_true", help="Train and evaluate on the exact same subset to verify capacity")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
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
    if not train_all:
        raise RuntimeError(f"No precomputed train shards found in {pre_root / 'train'}")

    if args.overfit:
        train_recs = train_all
        val_recs = train_all
        test_recs = []
    else:
        train_recs, val_recs = _split_by_geometry(train_all, val_fraction=0.12, seed=args.seed)
        if not val_recs:
            val_recs = test_recs if test_recs else train_recs
    train_geoms = sorted({r["geom_name"] for r in train_recs})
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
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=_collate_cases)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, collate_fn=_collate_cases)
    test_loader = (
        DataLoader(PrecomputedAeroDataset(test_recs, seed=args.seed + 3), batch_size=args.batch, shuffle=False, collate_fn=_collate_cases)
        if test_recs
        else None
    )

    slices = (16, 8) if args.layers == 2 else tuple([16] * args.layers)
    corr = AphynityCorrectionNet(
        backbone=args.backbone,
        width=args.width,
        heads=args.heads,
        layers=args.layers,
        slices=slices,
        edge_width=args.edge_width,
    ).to(dev)
    model = HybridAeroModel(corr).to(dev)
    _fit_normalizers_and_trust(model, train_loader, dev)

    sensors = VirtualSensorSuite()
    al = AphynityAugmentedLagrangian(
        tolerances={"surface_cp": 2e-3, "surface_cf": 4e-2, "taps": 2e-3, "integral": 2e-3},
        init_lambda=20.0,
        rho=25.0,
    )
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
        f"[train_correction] backbone={args.backbone} params={count_parameters(corr):,} | "
        f"train={len(train_recs)} val={len(val_recs)} test={len(test_recs)} | "
        f"int_only_geoms={len(int_geoms)} taps_only_geoms={len(tap_geoms)} | dev={dev}",
        flush=True,
    )

    best_score = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        sensor_accum: dict[str, list[float]] = {}
        h1_accum: list[float] = []
        for raw in train_loader:
            b = _to_device(raw, dev)
            opt.zero_grad()
            out = model(
                b["geom"], b["alpha_deg"], b["mach"], b["reynolds"],
                panel_outlet=b["outlet"], return_balance=True,
            )
            sens = sensors.evaluate(out["cp"], out["cf"], b["geom"], b["alpha_deg"], b["targets"])
            h1 = surface_h1_norm(out["delta_cp"], out["delta_cf"], b["geom"], gamma_smooth=args.gamma_smooth)
            obj = al.compute_objective(
                float(args.h1_weight) * h1["h1"],
                sens["losses"],
                sens["active"],
                slice_balance=out["slice_balance"],
            )
            obj["total"].backward()
            torch.nn.utils.clip_grad_norm_(corr.parameters(), 2.0)
            opt.step()

            h1_accum.append(float(h1["h1"].detach().cpu()))
            for k, v in sens["losses"].items():
                if sens["active"].get(k, False):
                    sensor_accum.setdefault(k, []).append(float(v.detach().cpu()))
        sched.step()

        mean_sens = {k: float(np.mean(vs)) for k, vs in sensor_accum.items() if vs}
        if epoch % args.dual_every == 0:
            al.dual_step(mean_sens)

        val_m = evaluate_model(model, val_loader, sensors, dev)
        score = val_m["CL_mae"] + 0.002 * val_m["CD_counts_mae"] + 0.5 * val_m["Cp_rmse"]
        row = {
            "epoch": epoch,
            "seconds": round(time.perf_counter() - t0, 2),
            "train_h1": float(np.mean(h1_accum)),
            "train_sensors": mean_sens,
            "lambdas": dict(al.lambdas),
            "val": val_m,
            "score": score,
        }
        history.append(row)
        if score < best_score:
            best_score = score
            torch.save(
                {
                    "schema": "dpanel_p3_correction_v1",
                    "backbone": args.backbone,
                    "model_config": corr.config,
                    "correction_head": corr.state_dict(),
                    "trust_monitor": model.trust_monitor.state_dict(),
                    "al_state": al.state_dict(),
                    "best_epoch": epoch,
                    "val_metrics": val_m,
                },
                out_dir / "best.pt",
            )
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"ep {epoch:03d}/{args.epochs} ({row['seconds']:.1f}s) | "
                f"val CL={val_m['CL_mae']:.4f} (base {val_m['baseline_CL_mae']:.4f}) | "
                f"CD={val_m['CD_counts_mae']:.1f}cts (base {val_m['baseline_CD_counts_mae']:.1f}) | "
                f"Cp={val_m['Cp_rmse']:.4f} | h1={row['train_h1']:.3f}",
                flush=True,
            )

    summary = {"args": vars(args), "params": count_parameters(corr), "best_score": best_score, "history": history}
    if test_loader is not None:
        best_ckpt = torch.load(out_dir / "best.pt", map_location=dev, weights_only=False)
        corr.load_state_dict(best_ckpt["correction_head"])
        summary["test_metrics"] = evaluate_model(model, test_loader, sensors, dev)
        print("[train_correction] TEST:", json.dumps(summary["test_metrics"], indent=2), flush=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
