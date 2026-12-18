"""Shared dataset loading, geometry-ID splitting, collation, and evaluation for all P3 trainers.

Centralizes all data pipeline and metric logic so Route A (direct RANS), Route C
(exact free-wake + APHYNITY F_a), Route D1 (fast cascade F_hat_p + F_a), and
Route D2 (single-network distilled student) share identical splits, sensor masks,
load decomposition (pressure vs friction drag), and evaluation definitions.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from panel.neural import (
    AphynityAugmentedLagrangian,
    HybridAeroModel,
    PanelOutlet,
    SurfaceGeometry,
    VirtualSensorSuite,
    build_derived_features,
    face_connected_components,
    integrate_surface_loads,
    project_tangential,
    surface_geometry_from_xyz,
    surface_h1_norm,
)

VALID_PANEL_STATUSES = {"completed", "fixed", "ok"}


def _asinh_mse(pred: torch.Tensor, target: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    s = float(scale)
    diff = s * (torch.asinh(pred / s) - torch.asinh(target / s))
    return diff * diff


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


def load_split_records(
    precomputed_dir: Path,
    *,
    only_converged: bool = True,
    require_rans: bool = True,
    max_cases: int = 0,
    split_file: Path | None = None,
    val_fraction: float = 0.12,
    seed: int = 42,
    overfit: bool = False,
    load_test: bool = True,
) -> dict[str, object]:
    """Load precomputed shards and enforce strict geometry-disjoint train/val/test isolation."""
    pre_root = Path(precomputed_dir) / "shards"
    train_all, train_load_stats = _load_shards(
        pre_root / "train", only_converged=only_converged, require_rans=require_rans, return_stats=True
    )
    if max_cases > 0:
        train_all = train_all[:max_cases]
    if load_test and (pre_root / "test").exists():
        test_recs, test_load_stats = _load_shards(
            pre_root / "test", only_converged=only_converged, require_rans=require_rans, return_stats=True
        )
    else:
        test_recs, test_load_stats = [], {}
    if not train_all:
        raise RuntimeError(
            f"No valid precomputed train shards found in {pre_root / 'train'} (only_converged={only_converged})"
        )

    if overfit:
        train_recs = train_all
        val_recs = train_all
        test_recs = []
    else:
        train_recs, val_recs = _split_by_geometry(
            train_all, val_fraction=val_fraction, seed=seed, split_file=split_file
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
    return {
        "train_recs": train_recs,
        "val_recs": val_recs,
        "test_recs": test_recs,
        "train_geoms": train_geoms,
        "val_geoms": val_geoms,
        "test_geoms": test_geoms,
        "split_hash": split_hash,
        "load_stats": {"train": train_load_stats, "test": test_load_stats},
    }


class PrecomputedAeroDataset(Dataset):
    """In-memory dataset of precomputed DPanel + optional projected RANS cases."""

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
    case_names: list[str] = []
    geom_names: list[str] = []

    for b, item in enumerate(batch):
        case_names.append(str(item.get("case_name", f"case_{b}")))
        geom_names.append(str(item.get("geom_name", f"geom_{b}")))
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
            if rec_has_cp:
                t_idx = torch.as_tensor(item["tap_idx"], dtype=torch.long)
                k = len(t_idx)
                tap_face_idx[b, :k, 0] = t_idx
                tap_cp[b, :k] = item["cp_rans"][t_idx]
                tap_mask[b, :k] = True
        elif smode == "integral_only":
            if rec_has_loads:
                integral_mask[b, 0] = bool(rec_int_mask[0])
                integral_mask[b, 1] = bool(rec_int_mask[1])
                integral_mask[b, 2] = False

        alphas[b] = float(item["alpha_deg"])
        machs[b] = float(item["mach"])
        reynolds[b] = float(item["reynolds"])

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
        "case_names": case_names,
        "geom_names": geom_names,
    }


def _to_device(batch: dict, device: torch.device) -> dict:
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
        "case_names": batch.get("case_names", []),
        "geom_names": batch.get("geom_names", []),
    }


def _build_diff_geom(batch: dict, xyz_req: torch.Tensor) -> SurfaceGeometry:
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
        component_id=g.component_id,
    )


def _vjp_gradient_metrics(
    g_pred: torch.Tensor,
    g_tgt: torch.Tensor,
    vert_valid: torch.Tensor,
    has_vjp: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Relative L2 and cosine alignment between predicted and reference d(CL,CD,CMy)/dxyz."""
    mask_b = has_vjp.to(dtype=torch.bool)
    gp = g_pred[mask_b]
    gt = g_tgt[mask_b]
    vm = vert_valid[mask_b].to(dtype=gp.dtype)[:, None, :]

    diff2 = ((gp - gt).square().sum(dim=-1) * vm).sum(dim=-1)
    ref2 = (gt.square().sum(dim=-1) * vm).sum(dim=-1).clamp_min(1e-6)
    pred2 = (gp.square().sum(dim=-1) * vm).sum(dim=-1).clamp_min(1e-12)
    dot = ((gp * gt).sum(dim=-1) * vm).sum(dim=-1)

    rel_l2 = torch.sqrt(diff2 / ref2 + 1e-12)
    cos = dot / torch.sqrt(pred2 * ref2)
    loss = (diff2 / ref2).mean() + 0.5 * (1.0 - cos).mean()
    return {"loss": loss, "rel_l2": rel_l2, "cos": cos}


def composite_aero_score(val_m: dict) -> float:
    """Unified multi-metric validation selection score across all P3 aerodynamic routes."""
    return float(
        val_m["CL_mae"]
        + 0.002 * val_m["CD_counts_mae"]
        + 0.0005 * val_m["CD_counts_p95"]
        + 2.0 * val_m["CMy_mae"]
        + 0.35 * val_m["Cp_rmse"]
        + 25.0 * val_m["Cf_rmse"]
        + 5.0 * max(0.0, float(val_m.get("max_constraint_violation", 0.0)))
    )


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader,
    sensors: VirtualSensorSuite,
    device: torch.device,
    *,
    al: AphynityAugmentedLagrangian | None = None,
    use_fast_mode: bool = False,
    return_per_case: bool = False,
) -> dict:
    """Evaluate any P3 aero model (HybridAeroModel or DirectAeroNet) on the exact same metrics."""
    model.eval()
    is_hybrid = isinstance(model, HybridAeroModel)

    cl_errs, cd_errs, cm_errs = [], [], []
    cdp_errs, cdf_errs = [], []
    base_cl_errs, base_cd_errs, base_cm_errs = [], [], []
    cp_rmses, cf_rmses, cf_raw_rmses, h1_vals = [], [], [], []
    has_cp_all, has_cf_all, int_mask_all = [], [], []
    alphas_all, machs_all = [], []
    ood_flags, shock_flags = [], []
    sensor_accum: dict[str, list[float]] = {}
    per_case_rows: list[dict] = []

    for raw in loader:
        b = _to_device(raw, device)
        if is_hybrid:
            out = model(
                b["geom"],
                b["alpha_deg"],
                b["mach"],
                b["reynolds"],
                panel_outlet=None if use_fast_mode else b["outlet"],
            )
            cp_base = out["cp_panel"]
            cf_base = out["cf_base"]
        else:
            out = model(b["geom"], b["alpha_deg"], b["mach"], b["reynolds"])
            d_base = build_derived_features(b["geom"], b["outlet"], b["alpha_deg"], b["mach"], b["reynolds"])
            cp_base = d_base.cp_panel
            cf_base = d_base.cf_base

        sens = sensors.evaluate(out["cp"], out["cf"], b["geom"], b["alpha_deg"], b["targets"])
        for k, v in sens["losses"].items():
            if sens["active"].get(k, False):
                sensor_accum.setdefault(k, []).append(float(v.detach().cpu()))

        tgt = b["targets"]["integral_loads"]
        cl_e_b = (out["CL"] - tgt[:, 0]).abs().cpu()
        cd_e_b = (out["CD"] - tgt[:, 1]).abs().cpu()
        cm_e_b = (out["CM_y"] - tgt[:, 2]).abs().cpu()
        cl_errs.append(cl_e_b)
        cd_errs.append(cd_e_b)
        cm_errs.append(cm_e_b)
        int_mask_all.append(b["targets"]["integral_mask"].to(torch.bool).cpu())

        # Decomposed pressure / friction drag errors against projected RANS surface fields.
        tgt_surf_loads = integrate_surface_loads(
            b["targets"]["surface_cp"], b["targets"]["surface_cf"], b["geom"], b["alpha_deg"]
        )
        cdp_e_b = (out["CD_pressure"] - tgt_surf_loads["CD_pressure"]).abs().cpu()
        cdf_e_b = (out["CD_friction"] - tgt_surf_loads["CD_friction"]).abs().cpu()
        cdp_errs.append(cdp_e_b)
        cdf_errs.append(cdf_e_b)

        # Pure physics baseline (exact panel Cp + flat-plate Cf).
        base_loads = integrate_surface_loads(cp_base, cf_base, b["geom"], b["alpha_deg"])
        bcl_e_b = (base_loads["CL"] - tgt[:, 0]).abs().cpu()
        bcd_e_b = (base_loads["CD"] - tgt[:, 1]).abs().cpu()
        bcm_e_b = (base_loads["CM_y"] - tgt[:, 2]).abs().cpu()
        base_cl_errs.append(bcl_e_b)
        base_cd_errs.append(bcd_e_b)
        base_cm_errs.append(bcm_e_b)

        w = b["geom"].areas * b["geom"].valid.float()
        wn = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
        cp_r_b = torch.sqrt(((out["cp"] - b["targets"]["surface_cp"]).square() * wn).sum(dim=1)).cpu()
        cf_tgt_tan = project_tangential(b["targets"]["surface_cf"], b["geom"].normals)
        cf_r_b = torch.sqrt(((out["cf"] - cf_tgt_tan).square().mean(dim=-1) * wn).sum(dim=1)).cpu()
        cf_raw_b = torch.sqrt(((out["cf"] - b["targets"]["surface_cf"]).square().mean(dim=-1) * wn).sum(dim=1)).cpu()
        cp_rmses.append(cp_r_b)
        cf_rmses.append(cf_r_b)
        cf_raw_rmses.append(cf_raw_b)
        has_cp_all.append(b["targets"]["has_surface_cp"].to(torch.bool).cpu())
        has_cf_all.append(b["targets"]["has_surface_cf"].to(torch.bool).cpu())
        h1_vals.append(float(surface_h1_norm(out["delta_cp"], out["delta_cf"], b["geom"])["h1"].cpu()))
        alphas_all.append(b["alpha_deg"].cpu())
        machs_all.append(b["mach"].cpu())
        guards = out["guards"]
        shock_b = guards["shock_onset_warning"].to(torch.float32).cpu()
        shock_flags.append(shock_b)
        ood_b = guards["ood_warning"].to(torch.float32).cpu() if "ood_warning" in guards else None
        if ood_b is not None:
            ood_flags.append(ood_b)

        if return_per_case:
            bsz = len(cl_e_b)
            cnames = b.get("case_names") or [f"case_{i}" for i in range(bsz)]
            gnames = b.get("geom_names") or [f"geom_{i}" for i in range(bsz)]
            for i in range(bsz):
                per_case_rows.append(
                    {
                        "case_name": cnames[i],
                        "geom_name": gnames[i],
                        "alpha_deg": float(b["alpha_deg"][i].cpu()),
                        "mach": float(b["mach"][i].cpu()),
                        "reynolds": float(b["reynolds"][i].cpu()),
                        "pred_loads": [float(v) for v in out["loads"][i].detach().cpu().tolist()],
                        "tgt_loads": [float(v) for v in tgt[i].detach().cpu().tolist()],
                        "CL_err": float(cl_e_b[i]),
                        "CD_counts_err": float(cd_e_b[i] * 1e4),
                        "CD_pressure_counts_err": float(cdp_e_b[i] * 1e4),
                        "CD_friction_counts_err": float(cdf_e_b[i] * 1e4),
                        "CMy_err": float(cm_e_b[i]),
                        "base_CL_err": float(bcl_e_b[i]),
                        "base_CD_counts_err": float(bcd_e_b[i] * 1e4),
                        "base_CMy_err": float(bcm_e_b[i]),
                        "Cp_rmse": float(cp_r_b[i]),
                        "Cf_rmse": float(cf_r_b[i]),
                        "ood": bool(ood_b[i] > 0.5) if ood_b is not None else False,
                        "shock": bool(shock_b[i] > 0.5),
                    }
                )

    cl_e = torch.cat(cl_errs)
    cd_e = torch.cat(cd_errs)
    cm_e = torch.cat(cm_errs)
    cdp_e = torch.cat(cdp_errs)
    cdf_e = torch.cat(cdf_errs)
    bcl_e = torch.cat(base_cl_errs)
    bcd_e = torch.cat(base_cd_errs)
    bcm_e = torch.cat(base_cm_errs)
    cp_r = torch.cat(cp_rmses)
    cf_r = torch.cat(cf_rmses)
    cf_raw_r = torch.cat(cf_raw_rmses)
    int_m = torch.cat(int_mask_all, dim=0)
    cp_m = torch.cat(has_cp_all)
    cf_m = torch.cat(has_cf_all)
    surf_both = cp_m & cf_m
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
            "CD_pressure_counts_mae": _masked_mean(cdp_e, mask & surf_both, 1e4),
            "CD_friction_counts_mae": _masked_mean(cdf_e, mask & surf_both, 1e4),
            "CMy_mae": _masked_mean(cm_e, mask & int_m[:, 2]),
            "baseline_CL_mae": _masked_mean(bcl_e, mask & int_m[:, 0]),
            "baseline_CD_counts_mae": _masked_mean(bcd_e, mask & int_m[:, 1], 1e4),
            "baseline_CMy_mae": _masked_mean(bcm_e, mask & int_m[:, 2]),
            "Cp_rmse": _masked_mean(cp_r, mask & cp_m),
            "Cf_rmse": _masked_mean(cf_r, mask & cf_m),
        }

    result: dict[str, object] = {
        "count": int(len(cl_e)),
        "CL_mae": _masked_mean(cl_e, int_m[:, 0]),
        "CD_counts_mae": _masked_mean(cd_e, int_m[:, 1], 1e4),
        "CD_counts_p95": _masked_q95(cd_e, int_m[:, 1], 1e4),
        "CD_pressure_counts_mae": _masked_mean(cdp_e, surf_both, 1e4),
        "CD_friction_counts_mae": _masked_mean(cdf_e, surf_both, 1e4),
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
    if return_per_case:
        result["per_case"] = per_case_rows
    return result
