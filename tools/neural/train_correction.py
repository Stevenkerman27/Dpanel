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
import hashlib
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
    face_connected_components,
    pool_trust_summary,
    project_tangential,
    surface_geometry_from_xyz,
    surface_h1_norm,
)

VALID_PANEL_STATUSES = {"completed", "fixed", "ok"}


def _load_shards(
    shard_dir: Path,
    *,
    only_converged: bool = True,
    require_rans: bool = True,
    return_stats: bool = False,
) -> list[dict] | tuple[list[dict], dict[str, int]]:
    records: list[dict] = []
    stats = {
        "total": 0,
        "kept": 0,
        "rejected_unconverged": 0,
        "rejected_status": 0,
        "rejected_nonfinite": 0,
        "rejected_missing_rans": 0,
        "valid_vjp": 0,
    }
    for p in sorted(shard_dir.glob("shard_*.pt")):
        items = torch.load(p, map_location="cpu", weights_only=False)
        for rec in items:
            stats["total"] += 1
            if only_converged:
                status = str(rec.get("free_wake_status", "completed"))
                conv = bool(rec.get("converged", False))
                panel_valid = bool(rec.get("has_panel_valid", conv and (status in VALID_PANEL_STATUSES)))
                if not conv:
                    stats["rejected_unconverged"] += 1
                    continue
                if status not in VALID_PANEL_STATUSES or not panel_valid:
                    stats["rejected_status"] += 1
                    continue

            req_keys = ["cp_panel", "u_e_panel"]
            if require_rans:
                has_any_rans = (
                    ("cp_rans" in rec)
                    or ("cf_rans" in rec)
                    or ("loads_rans" in rec)
                    or ("tap_cp" in rec)
                )
                if not has_any_rans:
                    stats["rejected_missing_rans"] += 1
                    continue
            present_check = req_keys + [k for k in ("cp_rans", "cf_rans", "loads_rans") if k in rec]
            if not all(k in rec and bool(torch.isfinite(rec[k]).all()) for k in present_check):
                stats["rejected_nonfinite"] += 1
                continue
            stats["kept"] += 1
            if "load_grad_xyz" in rec and bool(torch.isfinite(rec["load_grad_xyz"]).all()):
                stats["valid_vjp"] += 1
            records.append(rec)
    if stats["rejected_nonfinite"] or stats["rejected_unconverged"] or stats["rejected_status"]:
        print(
            f"[_load_shards] {shard_dir}: kept={stats['kept']}/{stats['total']} "
            f"(unconv={stats['rejected_unconverged']}, bad_status={stats['rejected_status']}, "
            f"nonfinite={stats['rejected_nonfinite']}, valid_vjp={stats['valid_vjp']})",
            flush=True,
        )
    if return_stats:
        return records, stats
    return records


def _geometry_split_hash(train_geoms: list[str], val_geoms: list[str], test_geoms: list[str]) -> str:
    payload = {
        "train": sorted(set(train_geoms)),
        "val": sorted(set(val_geoms)),
        "test": sorted(set(test_geoms)),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _split_by_geometry(
    records: list[dict],
    *,
    val_fraction: float = 0.12,
    seed: int = 42,
    split_file: Path | None = None,
) -> tuple[list[dict], list[dict]]:
    if split_file is not None:
        spec = json.loads(split_file.read_text(encoding="utf-8"))
        train_set = set(spec["train_geoms"])
        val_set = set(spec["val_geoms"])
        overlap = train_set & val_set
        if overlap:
            raise ValueError(f"Split file {split_file} has overlapping train/val geometries: {sorted(overlap)[:5]}")
        train_recs = [r for r in records if r["geom_name"] in train_set]
        val_recs = [r for r in records if r["geom_name"] in val_set]
        return train_recs, val_recs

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
        self._geom_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for rec in records:
            n_f = int(rec["faces"].shape[0])
            k = min(self.n_taps, n_f)
            self.tap_indices.append(rng.choice(n_f, size=k, replace=False).astype(np.int64))
            gname = rec["geom_name"]
            if gname not in self._geom_cache:
                nbr_t = rec["neighbors"].to(torch.long)
                nmask_t = rec["neighbor_mask"].to(torch.bool)
                comp_t = (
                    rec["component_id"].to(torch.long)
                    if "component_id" in rec
                    else face_connected_components(nbr_t, nmask_t)
                )
                g1 = surface_geometry_from_xyz(
                    rec["xyz"].to(torch.float32),
                    rec["faces"].to(torch.long),
                    neighbors=nbr_t,
                    neighbor_mask=nmask_t,
                    ref_area=float(rec.get("ref_area", 1.0)),
                    ref_chord=float(rec.get("ref_chord", 1.0)),
                    ref_point=tuple(float(v) for v in rec.get("ref_point", (0.0, 0.0, 0.0))),
                    component_id=comp_t,
                )
                self._geom_cache[gname] = (g1.centers[0], g1.normals[0], g1.areas[0], comp_t)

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
        centers, normals, areas, comp_id = self._geom_cache[gname]
        return {
            **rec,
            "sensor_mode": mode,
            "tap_idx": self.tap_indices[idx],
            "_centers": centers,
            "_normals": normals,
            "_areas": areas,
            "_component_id": comp_id,
        }


def _collate_cases(batch: list[dict]) -> dict[str, object]:
    """Collate variable-face-count closed meshes into padded ``[B, N_max, ...]`` tensors."""
    bsz = len(batch)
    n_max = max(int(item["faces"].shape[0]) for item in batch)
    v_max = max(int(item["xyz"].shape[0]) for item in batch)
    m_taps = max(1, max(int(len(item["tap_idx"])) for item in batch))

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
    component_id = torch.zeros((bsz, n_max), dtype=torch.long)
    valid = torch.zeros((bsz, n_max), dtype=torch.bool)
    ref_area = torch.ones((bsz,), dtype=torch.float32)
    ref_chord = torch.ones((bsz,), dtype=torch.float32)
    ref_point = torch.zeros((bsz, 3), dtype=torch.float32)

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
    integral_mask = torch.zeros((bsz, 3), dtype=torch.bool)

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
        ref_area[b] = float(item.get("ref_area", 1.0))
        ref_chord[b] = float(item.get("ref_chord", 1.0))
        rp = item.get("ref_point", (0.0, 0.0, 0.0))
        ref_point[b] = torch.as_tensor(rp, dtype=torch.float32)

        if "_centers" in item:
            centers[b, :n_f] = item["_centers"]
            normals[b, :n_f] = item["_normals"]
            areas[b, :n_f] = item["_areas"]
            component_id[b, :n_f] = item["_component_id"]
        else:
            nbr_t = item["neighbors"].to(torch.long)
            nmask_t = item["neighbor_mask"].to(torch.bool)
            g1 = surface_geometry_from_xyz(
                item["xyz"].to(torch.float32),
                item["faces"].to(torch.long),
                neighbors=nbr_t,
                neighbor_mask=nmask_t,
                ref_area=float(ref_area[b]),
                ref_chord=float(ref_chord[b]),
                ref_point=tuple(float(v) for v in ref_point[b].tolist()),
            )
            centers[b, :n_f] = g1.centers[0]
            normals[b, :n_f] = g1.normals[0]
            areas[b, :n_f] = g1.areas[0]
            component_id[b, :n_f] = (
                item["component_id"].to(torch.long)
                if "component_id" in item
                else face_connected_components(nbr_t, nmask_t)
            )
        neighbors[b, :n_f] = item["neighbors"].to(torch.long)
        neighbor_mask[b, :n_f] = item["neighbor_mask"].to(torch.bool)
        valid[b, :n_f] = True

        cp_panel[b, :n_f] = item["cp_panel"]
        u_e_panel[b, :n_f] = item["u_e_panel"]

        rec_has_cp = bool(item.get("has_surface_cp", "cp_rans" in item)) and ("cp_rans" in item)
        rec_has_cf = bool(item.get("has_surface_cf", "cf_rans" in item)) and ("cf_rans" in item)
        rec_has_loads = "loads_rans" in item
        if rec_has_cp:
            cp_rans[b, :n_f] = item["cp_rans"]
        if rec_has_cf:
            cf_rans[b, :n_f] = item["cf_rans"]
        if rec_has_loads:
            integral_loads[b] = item["loads_rans"]
            rec_int_mask = (
                item["integral_mask"].to(torch.bool)
                if "integral_mask" in item
                else torch.ones((3,), dtype=torch.bool)
            )
        else:
            rec_int_mask = torch.zeros((3,), dtype=torch.bool)

        smode = item["sensor_mode"]
        if smode == "full":
            has_surface_cp[b] = rec_has_cp
            has_surface_cf[b] = rec_has_cf
            integral_mask[b] = rec_int_mask
        elif smode == "taps_only":
            # Strictly pressure-tap supervision only (no dense surface and no integral loads).
            if rec_has_cp:
                t_idx = torch.as_tensor(item["tap_idx"], dtype=torch.long)
                k = len(t_idx)
                tap_face_idx[b, :k, 0] = t_idx
                tap_cp[b, :k] = item["cp_rans"][t_idx]
                tap_mask[b, :k] = True
        elif smode == "integral_only":
            # Strictly CL/CD polar supervision only (no CMy, no surface).
            if rec_has_loads:
                integral_mask[b, 0] = bool(rec_int_mask[0])
                integral_mask[b, 1] = bool(rec_int_mask[1])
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
        ref_area=ref_area,
        ref_chord=ref_chord,
        ref_length=ref_chord,
        ref_point=ref_point,
        component_id=component_id,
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
        component_id=g.component_id.to(device) if g.component_id is not None else None,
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
def _fit_normalizers_and_trust(
    model: HybridAeroModel,
    train_loader: DataLoader,
    device: torch.device,
    *,
    val_loader: DataLoader | None = None,
) -> None:
    in_sum = in_sq = phys_sum = phys_sq = None
    count = 0
    trust_summaries = []
    for raw in train_loader:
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

    val_trust = None
    if val_loader is not None:
        val_summaries = []
        for raw in val_loader:
            b = _to_device(raw, device)
            d = build_derived_features(b["geom"], b["outlet"], b["alpha_deg"], b["mach"], b["reynolds"])
            val_summaries.append(
                pool_trust_summary(d.phys_features, d.global_cond, b["geom"].areas, b["geom"].valid).cpu()
            )
        if val_summaries:
            val_trust = torch.cat(val_summaries, dim=0)

    all_trust = torch.cat(trust_summaries, dim=0)
    if len(all_trust) >= 2:
        model.trust_monitor.fit(
            all_trust.to(device),
            val_summaries=val_trust.to(device) if val_trust is not None else None,
        )


@torch.no_grad()
def evaluate_model(
    model: HybridAeroModel,
    loader: DataLoader,
    sensors: VirtualSensorSuite,
    device: torch.device,
    *,
    al: AphynityAugmentedLagrangian | None = None,
    use_fast_mode: bool = False,
) -> dict:
    model.eval()
    cl_errs, cd_errs, cm_errs = [], [], []
    base_cl_errs, base_cd_errs, base_cm_errs = [], [], []
    cp_rmses, cf_rmses, cf_raw_rmses, h1_vals = [], [], [], []
    has_cp_all, has_cf_all, int_mask_all = [], [], []
    alphas_all, machs_all = [], []
    ood_flags, shock_flags = [], []
    sensor_accum: dict[str, list[float]] = {}

    from panel.neural.sensors import integrate_surface_loads

    for raw in loader:
        b = _to_device(raw, device)
        out = model(
            b["geom"],
            b["alpha_deg"],
            b["mach"],
            b["reynolds"],
            panel_outlet=None if use_fast_mode else b["outlet"],
        )
        sens = sensors.evaluate(out["cp"], out["cf"], b["geom"], b["alpha_deg"], b["targets"])
        for k, v in sens["losses"].items():
            if sens["active"].get(k, False):
                sensor_accum.setdefault(k, []).append(float(v.detach().cpu()))

        tgt = b["targets"]["integral_loads"]
        cl_errs.append((out["CL"] - tgt[:, 0]).abs().cpu())
        cd_errs.append((out["CD"] - tgt[:, 1]).abs().cpu())
        cm_errs.append((out["CM_y"] - tgt[:, 2]).abs().cpu())
        int_mask_all.append(b["targets"]["integral_mask"].to(torch.bool).cpu())

        # Compare against pure physics baseline (delta == 0).
        base_loads = integrate_surface_loads(
            out["cp_panel"], out["cf_base"], b["geom"], b["alpha_deg"]
        )
        base_cl_errs.append((base_loads["CL"] - tgt[:, 0]).abs().cpu())
        base_cd_errs.append((base_loads["CD"] - tgt[:, 1]).abs().cpu())
        base_cm_errs.append((base_loads["CM_y"] - tgt[:, 2]).abs().cpu())

        w = b["geom"].areas * b["geom"].valid.float()
        wn = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
        cp_rmses.append(torch.sqrt(((out["cp"] - b["targets"]["surface_cp"]).square() * wn).sum(dim=1)).cpu())
        cf_tgt_tan = project_tangential(b["targets"]["surface_cf"], b["geom"].normals)
        cf_rmses.append(
            torch.sqrt(((out["cf"] - cf_tgt_tan).square().mean(dim=-1) * wn).sum(dim=1)).cpu()
        )
        cf_raw_rmses.append(
            torch.sqrt(((out["cf"] - b["targets"]["surface_cf"]).square().mean(dim=-1) * wn).sum(dim=1)).cpu()
        )
        has_cp_all.append(b["targets"]["has_surface_cp"].to(torch.bool).cpu())
        has_cf_all.append(b["targets"]["has_surface_cf"].to(torch.bool).cpu())
        h1_vals.append(float(surface_h1_norm(out["delta_cp"], out["delta_cf"], b["geom"])["h1"].cpu()))
        alphas_all.append(b["alpha_deg"].cpu())
        machs_all.append(b["mach"].cpu())
        guards = out["guards"]
        shock_flags.append(guards["shock_onset_warning"].to(torch.float32).cpu())
        if "ood_warning" in guards:
            ood_flags.append(guards["ood_warning"].to(torch.float32).cpu())

    cl_e = torch.cat(cl_errs)
    cd_e = torch.cat(cd_errs)
    cm_e = torch.cat(cm_errs)
    bcl_e = torch.cat(base_cl_errs)
    bcd_e = torch.cat(base_cd_errs)
    bcm_e = torch.cat(base_cm_errs)
    cp_r = torch.cat(cp_rmses)
    cf_r = torch.cat(cf_rmses)
    cf_raw_r = torch.cat(cf_raw_rmses)
    int_m = torch.cat(int_mask_all, dim=0)
    cp_m = torch.cat(has_cp_all)
    cf_m = torch.cat(has_cf_all)
    aa = torch.cat(alphas_all)
    mm = torch.cat(machs_all)
    mean_sens = {k: float(np.mean(vs)) for k, vs in sensor_accum.items() if vs}
    violations = al.constraint_violations(mean_sens) if al is not None else {}
    max_viol = max([0.0] + [float(v) for v in violations.values()])

    def _masked_mean(vals: torch.Tensor, m: torch.Tensor, scale: float = 1.0) -> float:
        return float(vals[m].mean() * scale) if bool(m.any()) else 0.0

    def _masked_q95(vals: torch.Tensor, m: torch.Tensor, scale: float = 1.0) -> float:
        return float(torch.quantile(vals[m].double(), 0.95) * scale) if bool(m.any()) else 0.0

    def _subset_metrics(mask: torch.Tensor) -> dict | None:
        if not bool(mask.any()):
            return None
        return {
            "count": int(mask.sum()),
            "CL_mae": _masked_mean(cl_e, mask & int_m[:, 0]),
            "CD_counts_mae": _masked_mean(cd_e, mask & int_m[:, 1], 1e4),
            "CD_counts_p95": _masked_q95(cd_e, mask & int_m[:, 1], 1e4),
            "CMy_mae": _masked_mean(cm_e, mask & int_m[:, 2]),
            "Cp_rmse": _masked_mean(cp_r, mask & cp_m),
            "Cf_rmse": _masked_mean(cf_r, mask & cf_m),
        }

    return {
        "count": int(len(cl_e)),
        "CL_mae": _masked_mean(cl_e, int_m[:, 0]),
        "CD_counts_mae": _masked_mean(cd_e, int_m[:, 1], 1e4),
        "CD_counts_p95": _masked_q95(cd_e, int_m[:, 1], 1e4),
        "CMy_mae": _masked_mean(cm_e, int_m[:, 2]),
        "baseline_CL_mae": _masked_mean(bcl_e, int_m[:, 0]),
        "baseline_CD_counts_mae": _masked_mean(bcd_e, int_m[:, 1], 1e4),
        "baseline_CMy_mae": _masked_mean(bcm_e, int_m[:, 2]),
        "Cp_rmse": _masked_mean(cp_r, cp_m),
        "Cf_rmse": _masked_mean(cf_r, cf_m),
        "Cf_raw_rmse": _masked_mean(cf_raw_r, cf_m),
        "mean_h1": float(np.mean(h1_vals)),
        "ood_rate": float(torch.cat(ood_flags).mean()) if ood_flags else 0.0,
        "shock_rate": float(torch.cat(shock_flags).mean()) if shock_flags else 0.0,
        "sensor_losses": mean_sens,
        "constraint_violations": violations,
        "max_constraint_violation": float(max_viol),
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
    parser.add_argument("--no-normal-dot", action="store_true", help="Disable n_i·n_j crease feature on K=3 edges")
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
    parser.add_argument("--split-file", type=str, default="", help="Optional locked JSON with train_geoms/val_geoms")
    parser.add_argument("--allow-unconverged", action="store_true", help="Include unconverged free-wake cases (debug only)")
    parser.add_argument("--overfit", action="store_true", help="Train and evaluate on the exact same subset to verify capacity")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    pre_root = Path(args.precomputed) / "shards"
    only_conv = not args.allow_unconverged
    train_all, train_load_stats = _load_shards(
        pre_root / "train", only_converged=only_conv, require_rans=True, return_stats=True
    )
    if args.max_cases > 0:
        train_all = train_all[: args.max_cases]
    if (pre_root / "test").exists():
        test_recs, test_load_stats = _load_shards(
            pre_root / "test", only_converged=only_conv, require_rans=True, return_stats=True
        )
    else:
        test_recs, test_load_stats = [], {}
    if not train_all:
        raise RuntimeError(f"No valid precomputed train shards found in {pre_root / 'train'} (only_converged={only_conv})")

    split_path = Path(args.split_file) if args.split_file.strip() else None
    if args.overfit:
        train_recs = train_all
        val_recs = train_all
        test_recs = []
    else:
        train_recs, val_recs = _split_by_geometry(
            train_all, val_fraction=0.12, seed=args.seed, split_file=split_path
        )
        if not val_recs:
            raise ValueError(
                "Formal training requires at least 2 distinct geometries for strict geometry-disjoint "
                "validation (refusing to fall back to test or train). Pass --overfit only for capacity checks."
            )
    train_geoms = sorted({r["geom_name"] for r in train_recs})
    val_geoms = sorted({r["geom_name"] for r in val_recs})
    test_geoms = sorted({r["geom_name"] for r in test_recs})
    split_hash = _geometry_split_hash(train_geoms, val_geoms, test_geoms)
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
        include_normal_dot=(not args.no_normal_dot),
    ).to(dev)
    model = HybridAeroModel(corr).to(dev)
    _fit_normalizers_and_trust(
        model, train_loader, dev, val_loader=(None if args.overfit else val_loader)
    )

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

        val_m = evaluate_model(model, val_loader, sensors, dev, al=al)
        score = (
            val_m["CL_mae"]
            + 0.002 * val_m["CD_counts_mae"]
            + 0.0005 * val_m["CD_counts_p95"]
            + 2.0 * val_m["CMy_mae"]
            + 0.35 * val_m["Cp_rmse"]
            + 25.0 * val_m["Cf_rmse"]
            + 5.0 * max(0.0, val_m["max_constraint_violation"])
        )
        row = {
            "epoch": epoch,
            "seconds": round(time.perf_counter() - t0, 2),
            "train_h1": float(np.mean(h1_accum)),
            "train_sensors": mean_sens,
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
                    "split_hash": split_hash,
                    "best_epoch": epoch,
                    "val_metrics": val_m,
                },
                out_dir / "best.pt",
            )
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"ep {epoch:03d}/{args.epochs} ({row['seconds']:.1f}s) | "
                f"val CL={val_m['CL_mae']:.4f} CD={val_m['CD_counts_mae']:.1f}cts (P95 {val_m['CD_counts_p95']:.1f}) "
                f"CMy={val_m['CMy_mae']:.4f} | Cp={val_m['Cp_rmse']:.4f} Cf={val_m['Cf_rmse']:.5f} "
                f"| ood={100*val_m['ood_rate']:.1f}% viol={val_m['max_constraint_violation']:.4f} h1={row['train_h1']:.3f}",
                flush=True,
            )

    summary = {
        "args": vars(args),
        "params": count_parameters(corr),
        "load_stats": {"train": train_load_stats, "test": test_load_stats},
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
        corr.load_state_dict(best_ckpt["correction_head"])
        model.trust_monitor.load_state_dict(best_ckpt["trust_monitor"])
        summary["test_metrics"] = evaluate_model(model, test_loader, sensors, dev, al=al)
        print("[train_correction] TEST:", json.dumps(summary["test_metrics"], indent=2), flush=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
