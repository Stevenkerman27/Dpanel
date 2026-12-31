"""150-case multi-dataset Option A Track 1 overfit cohort, DPanel-vs-RANS bias audit, and dual-model overfit check.

Builds a deterministic, zero-cherry-picking 150-case cohort across all 6 active external datasets:
  - ``cocoanet``    : 100 cases (25 aircraft x 4 flight conditions spanning AoA & local Mach < 0.98)
  - ``blendednet``  :  10 cases (5 BWB geometries x 2 flight conditions)
  - ``double_delta``:  10 cases (5 cranked double-delta wings x 2 vortex-lift AoAs)
  - ``optiwing3d``  :  10 cases (10 3D wings stratified across Mach, local Mach < 0.98)
  - ``mf_vortexnet``:  10 cases (5 slender delta planforms x 2 AoAs)
  - ``prowim``      :  10 cases (5 conventional + 5 tip_mounted wind-tunnel polars)

Stages:
  1. ``build``       : Warm half-meshes in parallel, run multi-worker GPU DPanel Track 1 precompute,
                       and emit a standard ``unified_cv5_manifest.json`` (``fold_0`` populated).
  2. ``audit``       : Quantify systematic DPanel (Option A 1-row collar + semi-infinite exact/diffused W1,
                       ``panel_mach = 0.0``) vs RANS/wind-tunnel discrepancies across 6 physical gates.
  3. ``eval-overfit``: Evaluate trained ``PanelSurrogateNet`` (F_hat_p) and ``AphynityCorrectionNet`` (F_a)
                       on the exact cohort (Exact mode, Fast mode, swap drift, and COCOANet 3-zone wake audit).

Usage on .58 (idle GPU 1):
    CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \\
        PYTHONPATH=/mnt/sda/zyx/Dpanel /home/ps/miniconda3/bin/python -B -u \\
        -m tools.neural.study_overfit_optA --stage build \\
        --data-root /mnt/sda/zyx/Dpanel/data \\
        --out /mnt/sda/zyx/Dpanel/runs/studies/overfit_optA_v5/precompute \\
        --workers 4 --mesh-workers 16 --device cuda
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from panel.neural import (
    AphynityCorrectionNet,
    HybridAeroModel,
    PanelOutlet,
    PanelSurrogateNet,
    VirtualSensorSuite,
    build_derived_features,
    integrate_surface_loads,
)
from tools.neural.build_track1_cv5 import (
    FOLD_PLAN_SCHEMA,
    _build_fold_specs,
    _load_quarantine_keys,
    _write_unified_manifest,
)
from tools.neural.dataset_registry import (
    DATASET_REGISTRY,
    active_source_fingerprints,
    overfit_dataset_keys,
)
from tools.neural.external_adapters import ADAPTER_VERSION
from tools.neural.precompute_engine import (
    TRAINING_WAKE_MODE,
    AeroCaseSpec,
    file_sha256,
    merge_worker_splits,
    precompute_cases,
    precompute_config_fingerprint,
    published_worker_summary,
    read_published_worker_split,
)
from tools.neural.train_surrogate import evaluate_surrogate
from tools.neural.training_common import (
    PrecomputedAeroDataset,
    _collate_cases,
    _load_shards,
    _to_device,
    evaluate_model,
    load_unified_cv_records,
    restore_al_from_ckpt,
)


def plan_overfit_cohort(
    data_root: Path,
    out_dir: Path,
    *,
    seed: int = 42,
    cocoa_cases: int = 100,
    other_cases: int = 10,
    overwrite: bool = False,
) -> dict[str, object]:
    """Deterministically plan the multi-dataset overfit cohort without solver pre-filtering."""
    plan_path = out_dir / "fold_plan.json"
    cohort_path = out_dir / "cohort_plan.json"
    cohort_keys = overfit_dataset_keys()
    source_fps = active_source_fingerprints(data_root, keys=cohort_keys)
    q_path = data_root / "unified_rans_v1" / "quarantine_manifest.json"
    q_sha = file_sha256(q_path) if q_path.is_file() else None
    budget = {"cocoa_cases": int(cocoa_cases), "other_cases": int(other_cases)}
    if plan_path.is_file() and cohort_path.is_file() and not overwrite:
        saved = json.loads(plan_path.read_text(encoding="utf-8"))
        if (
            saved.get("schema") != FOLD_PLAN_SCHEMA
            or saved.get("adapter_version") != ADAPTER_VERSION
            or saved.get("seed") != int(seed)
            or saved.get("source_fingerprints") != source_fps
            or saved.get("quarantine_sha256") != q_sha
            or saved.get("budget") != budget
        ):
            raise ValueError(
                f"Existing overfit plan in {out_dir} is stale (schema/adapter/source/quarantine/budget mismatch); rerun with --overwrite or use a fresh directory"
            )
        return saved

    quarantine = _load_quarantine_keys(data_root)
    selected_entries: list[dict[str, object]] = []
    cohort_details: dict[str, object] = {}

    for ds_key in cohort_keys:
        mod = DATASET_REGISTRY[ds_key]
        if mod.sample_overfit_cohort is None:
            continue
        n_for_ds = int(cocoa_cases) if ds_key == "cocoanet" else int(other_cases)
        picked, detail = mod.sample_overfit_cohort(
            data_root,
            quarantine,
            seed=int(seed),
            n_cases=n_for_ds,
        )
        selected_entries.extend(picked)
        cohort_details[ds_key] = detail

    # Build fold_plan.json placing all selected cases in fold_0 (folds 1..4 empty)
    fold_stats_0 = Counter(str(e["dataset"]) for e in selected_entries)
    fold_entities_0 = {
        ds: len({str(e["geom_entity"]) for e in selected_entries if e["dataset"] == ds})
        for ds in fold_stats_0
    }
    plan = {
        "schema": FOLD_PLAN_SCHEMA,
        "adapter_version": ADAPTER_VERSION,
        "source_fingerprints": source_fps,
        "quarantine_sha256": q_sha,
        "budget": budget,
        "study": f"overfit_optA_{len(selected_entries)}_v5",
        "wake_mode": TRAINING_WAKE_MODE,
        "seed": int(seed),
        "n_folds": 5,
        "total_clean_cases": len(selected_entries),
        "excluded_by_dataset": {},
        "fold_stats": {f"fold_{k}": (dict(fold_stats_0) if k == 0 else {}) for k in range(5)},
        "fold_entities": {f"fold_{k}": (dict(fold_entities_0) if k == 0 else {}) for k in range(5)},
        "folds": {
            f"fold_{k}": ([str(e["case_name"]) for e in selected_entries] if k == 0 else [])
            for k in range(5)
        },
        "case_meta": {
            str(e["case_name"]): {
                "dataset": str(e["dataset"]),
                "orig_split": str(e["orig_split"]),
                "geom_name": str(e["geom_name"]),
                "geom_entity": str(e["geom_entity"]),
                "alpha_deg": float(e["alpha_deg"]),
                "mach": float(e["mach"]),
                "fold": 0,
            }
            for e in selected_entries
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    cohort_path.write_text(
        json.dumps({"seed": int(seed), "counts": dict(fold_stats_0), "details": cohort_details, "entries": selected_entries}, indent=2),
        encoding="utf-8",
    )
    print(f"[overfit_optA] Planned {len(selected_entries)} cases across {len(fold_stats_0)} datasets: {dict(fold_stats_0)}", flush=True)
    return plan


def build_cohort_specs(
    data_root: Path,
    out_dir: Path,
    plan: dict[str, object],
    *,
    mesh_workers: int = 16,
    prepare_meshes: bool = True,
) -> tuple[list[AeroCaseSpec], dict[str, object]]:
    """Construct AeroCaseSpec descriptors for all datasets present in fold_0 and warm meshes in parallel."""
    return _build_fold_specs(
        data_root,
        out_dir,
        plan,
        0,
        mesh_workers=mesh_workers,
        prepare_meshes=prepare_meshes,
        builder_tag="study_overfit_optA_v2",
        log_prefix="overfit_optA",
    )


def _pearson_r(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or len(y) != len(x):
        return None
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    sx, sy = float(np.std(xa)), float(np.std(ya))
    if sx <= 1e-12 or sy <= 1e-12:
        return None
    return float(np.corrcoef(xa, ya)[0, 1])


@torch.no_grad()
def audit_dpanel_vs_rans(precompute_dir: Path, audit_out_path: Path, *, device_str: str = "cuda") -> dict:
    """Perform 6-gate quantitative physical discrepancy analysis between Option A Track 1 DPanel and RANS."""
    manifest_path = precompute_dir / "unified_cv5_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    plan = json.loads((precompute_dir / "fold_plan.json").read_text(encoding="utf-8"))
    fold_dir = precompute_dir / "shards" / "fold_0"
    all_raw = []
    for sp in sorted(fold_dir.glob("shard_*.pt")):
        all_raw.extend(torch.load(sp, map_location="cpu", weights_only=False))
    conv_recs, load_st = _load_shards(fold_dir, only_converged=True, require_rans=True, return_stats=True)
    dev = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")

    planned_by_ds = Counter(cm["dataset"] for cm in plan["case_meta"].values())
    written_by_ds = Counter(str(r["dataset"]) for r in all_raw)
    status_by_ds: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    unconv_cases = []
    for r in all_raw:
        ds = str(r["dataset"])
        st_s = str(r.get("free_wake_status", "unknown"))
        status_by_ds[ds][st_s] += 1
        if not bool(r.get("converged", False)) or not bool(r.get("has_panel_valid", False)):
            unconv_cases.append({
                "dataset": ds,
                "case_name": str(r.get("case_name")),
                "geom_name": str(r.get("geom_name")),
                "alpha_deg": float(r.get("alpha_deg", 0.0)),
                "mach": float(r.get("mach", 0.0)),
                "status": st_s,
                "acceptance": r.get("panel_acceptance"),
            })

    ds_obj = PrecomputedAeroDataset(conv_recs, seed=42)
    loader = DataLoader(ds_obj, batch_size=16, shuffle=False, collate_fn=_collate_cases)
    sensors = VirtualSensorSuite()
    rec_by_name = {str(r["case_name"]): r for r in conv_recs}

    per_case: list[dict] = []
    cocoa_zones = {
        "upstream_60pct": {"sq_raw": 0.0, "sq_pg": 0.0, "bias_raw": 0.0, "bias_pg": 0.0, "area": 0.0, "min_cp": 1e9},
        "aft_40pct_non_wake": {"sq_raw": 0.0, "sq_pg": 0.0, "bias_raw": 0.0, "bias_pg": 0.0, "area": 0.0, "min_cp": 1e9},
        "aft_40pct_wake_corridor": {"sq_raw": 0.0, "sq_pg": 0.0, "bias_raw": 0.0, "bias_pg": 0.0, "area": 0.0, "min_cp": 1e9},
    }
    # Streaming weighted correlation accumulators on full-surface Cp datasets
    feat_names = (
        "cp_panel", "m_loc", "psi_sonic", "cp_rec", "stratford_asinh",
        "phi_asinh", "w_wake_cross_asinh", "du_wake_deflect_asinh",
        "psi_uhlman", "psi_wake_q",
    )
    feat_X_chunks = []
    feat_y_chunks = []
    feat_w_chunks = []

    for raw_b in loader:
        b = _to_device(raw_b, dev)
        g = b["geom"]
        d = build_derived_features(g, b["outlet"], b["alpha_deg"], b["mach"], b["reynolds"], feature_version="v5")
        zero_cf = torch.zeros_like(d.cf_base)
        p_inviscid = integrate_surface_loads(d.cp_panel, zero_cf, g, b["alpha_deg"])
        p_plus_cf = integrate_surface_loads(d.cp_panel, d.cf_base, g, b["alpha_deg"])
        rans_surf = integrate_surface_loads(b["targets"]["surface_cp"], b["targets"]["surface_cf"], g, b["alpha_deg"])

        t_mask = b["targets"]["tap_mask"].to(torch.bool)
        pred_taps_raw = sensors.sample_taps(d.cp_panel, b["targets"]["tap_face_idx"], b["targets"]["tap_weights"]) if t_mask.shape[1] > 0 else None

        bsz = int(b["alpha_deg"].shape[0])
        for i in range(bsz):
            cn = str(b["case_names"][i])
            ds = str(b["datasets"][i])
            gn = str(b["geom_names"][i])
            rec_i = rec_by_name[cn]
            val_m = g.valid[i]
            areas_i = g.areas[i, val_m]
            w_i = areas_i / areas_i.sum().clamp_min(1e-12)
            mach_i = float(b["mach"][i].item())
            alpha_i = float(b["alpha_deg"][i].item())
            beta_i = math.sqrt(max(1.0 - mach_i * mach_i, 0.04))

            cp_p_i = d.cp_panel[i, val_m]
            cp_pg_i = cp_p_i / beta_i
            min_cp_i = float(cp_p_i.min().item())
            p01_cp_i = float(torch.quantile(cp_p_i, 0.01).item())
            p99_abs_cp_i = float(torch.quantile(cp_p_i.abs(), 0.99).item())

            cl_p = float(p_inviscid["CL"][i].item())
            cdp_p = float(p_inviscid["CD"][i].item())
            cmy_p = float(p_inviscid["CM_y"][i].item())
            cdf_base = float(p_plus_cf["CD_friction"][i].item())
            cdi_tr = float(rec_i.get("cdi_trefftz", cdp_p))
            cl_gam = float(rec_i.get("cl_gamma", cl_p))

            int_m = b["targets"]["integral_mask"][i].detach().cpu().tolist()
            tgt_l = b["targets"]["integral_loads"][i].detach().cpu().tolist()
            cl_r = float(tgt_l[0]) if int_m[0] else None
            cd_r = float(tgt_l[1]) if int_m[1] else None
            cmy_r = float(tgt_l[2]) if int_m[2] else None

            has_cp_i = bool(b["targets"]["has_surface_cp"][i].item())
            has_cf_i = bool(b["targets"]["has_surface_cf"][i].item())
            cp_rmse_raw = cp_rmse_pg = None
            cdp_r = cdf_r = None
            if has_cp_i:
                cp_t_i = b["targets"]["surface_cp"][i, val_m]
                d_raw = cp_t_i - cp_p_i
                d_pg = cp_t_i - cp_pg_i
                cp_rmse_raw = float(torch.sqrt((d_raw.square() * w_i).sum()).item())
                cp_rmse_pg = float(torch.sqrt((d_pg.square() * w_i).sum()).item())
                if has_cf_i:
                    cdp_r = float(rans_surf["CD_pressure"][i].item())
                    cdf_r = float(rans_surf["CD_friction"][i].item())

                # Collect feature probe samples (subsampled or full weighted)
                pf_i = d.phys_features[i, val_m]
                X_i = torch.stack((
                    cp_p_i,
                    d.m_loc[i, val_m],
                    pf_i[:, 4],   # psi_sonic
                    pf_i[:, 6],   # cp_rec
                    pf_i[:, 7],   # asinh(stratford/0.35)
                    pf_i[:, 9],   # asinh(phi)
                    pf_i[:, 10],  # asinh(w_wake_cross_n / 0.10)
                    pf_i[:, 11],  # asinh(du_wake_deflect_n / 0.05)
                    pf_i[:, 13],  # psi_uhlman
                    pf_i[:, 14],  # psi_wake_q
                ), dim=-1).detach().cpu().numpy()
                feat_X_chunks.append(X_i)
                feat_y_chunks.append(d_raw.detach().cpu().numpy())
                feat_w_chunks.append((w_i.detach().cpu().numpy()) / max(len(conv_recs), 1))

                if ds == "cocoanet":
                    ctrs_x = g.centers[i, val_m, 0]
                    x_min = float(ctrs_x.min().item())
                    x_max = float(ctrs_x.max().item())
                    x_cut = x_min + 0.60 * max(x_max - x_min, 1e-6)
                    w_cross_raw = torch.sinh(pf_i[:, 10]) * 0.10
                    m_up = ctrs_x < x_cut
                    m_aft_wake = (~m_up) & (w_cross_raw.abs() > 0.015)
                    m_aft_non = (~m_up) & (~m_aft_wake)
                    for z_key, z_mask in (
                        ("upstream_60pct", m_up),
                        ("aft_40pct_non_wake", m_aft_non),
                        ("aft_40pct_wake_corridor", m_aft_wake),
                    ):
                        if bool(z_mask.any()):
                            az = areas_i[z_mask]
                            asum = float(az.sum().item())
                            cocoa_zones[z_key]["sq_raw"] += float(((cp_p_i[z_mask] - cp_t_i[z_mask]).square() * az).sum().item())
                            cocoa_zones[z_key]["sq_pg"] += float(((cp_pg_i[z_mask] - cp_t_i[z_mask]).square() * az).sum().item())
                            cocoa_zones[z_key]["bias_raw"] += float(((cp_t_i[z_mask] - cp_p_i[z_mask]) * az).sum().item())
                            cocoa_zones[z_key]["bias_pg"] += float(((cp_t_i[z_mask] - cp_pg_i[z_mask]) * az).sum().item())
                            cocoa_zones[z_key]["area"] += asum
                            cocoa_zones[z_key]["min_cp"] = min(cocoa_zones[z_key]["min_cp"], float(cp_p_i[z_mask].min().item()))

            tap_rmse_raw = tap_rmse_pg = None
            n_taps_i = int(t_mask[i].sum().item())
            if n_taps_i > 0 and pred_taps_raw is not None:
                tm_i = t_mask[i]
                pt_i = pred_taps_raw[i, tm_i]
                tt_i = b["targets"]["tap_cp"][i, tm_i]
                tap_rmse_raw = float(torch.sqrt((pt_i - tt_i).square().mean()).item())
                tap_rmse_pg = float(torch.sqrt((pt_i / beta_i - tt_i).square().mean()).item())

            per_case.append({
                "dataset": ds,
                "case_name": cn,
                "geom_name": gn,
                "alpha_deg": alpha_i,
                "mach": mach_i,
                "beta": beta_i,
                "reynolds": float(b["reynolds"][i].item()),
                "n_faces": int(val_m.sum().item()),
                "n_wake_groups": int(rec_i.get("n_wake_groups", 0)),
                "solve_seconds": float(rec_i.get("solve_seconds", 0.0)),
                "min_cp_panel": min_cp_i,
                "p01_cp_panel": p01_cp_i,
                "p99_abs_cp_panel": p99_abs_cp_i,
                "CL_panel_m0": cl_p,
                "CL_panel_pg": cl_p / beta_i,
                "CL_gamma": cl_gam,
                "CL_rans": cl_r,
                "CDi_trefftz": cdi_tr,
                "CDp_panel": cdp_p,
                "CDf_base": cdf_base,
                "CD_rans": cd_r,
                "CDp_rans": cdp_r,
                "CDf_rans": cdf_r,
                "CMy_panel": cmy_p,
                "CMy_rans": cmy_r,
                "cp_rmse_raw": cp_rmse_raw,
                "cp_rmse_pg": cp_rmse_pg,
                "tap_rmse_raw": tap_rmse_raw,
                "tap_rmse_pg": tap_rmse_pg,
            })

    # Aggregate Gate 1 & Gate 2 per dataset
    by_dataset_summary = {}
    for ds in sorted({str(r["dataset"]) for r in per_case} | set(planned_by_ds)):
        rows = [r for r in per_case if r["dataset"] == ds]
        cl_pairs = [(r["CL_panel_m0"], r["CL_panel_pg"], r["CL_rans"]) for r in rows if r["CL_rans"] is not None]
        cd_pairs = [(r["CDi_trefftz"], r["CDp_panel"], r["CDf_base"], r["CD_rans"]) for r in rows if r["CD_rans"] is not None]
        cm_pairs = [(r["CMy_panel"], r["CMy_rans"]) for r in rows if r["CMy_rans"] is not None]
        cp_rows = [r for r in rows if r["cp_rmse_raw"] is not None]
        tap_rows = [r for r in rows if r["tap_rmse_raw"] is not None]
        surf_cd_rows = [r for r in rows if r["CDp_rans"] is not None and r["CDf_rans"] is not None]

        by_dataset_summary[ds] = {
            "planned": int(planned_by_ds.get(ds, 0)),
            "meshed_written": int(written_by_ds.get(ds, 0)),
            "converged_l1": len(rows),
            "status_counts": dict(status_by_ds.get(ds, {})),
            "wake_groups_dist": dict(Counter(r["n_wake_groups"] for r in rows)),
            "min_cp_worst": min((r["min_cp_panel"] for r in rows), default=None),
            "min_cp_median": float(np.median([r["min_cp_panel"] for r in rows])) if rows else None,
            "p99_abs_cp_max": max((r["p99_abs_cp_panel"] for r in rows), default=None),
            "median_solve_s": float(np.median([r["solve_seconds"] for r in rows])) if rows else None,
            "CL_bias_rans_minus_m0": float(np.mean([c[2] - c[0] for c in cl_pairs])) if cl_pairs else None,
            "CL_bias_rans_minus_pg": float(np.mean([c[2] - c[1] for c in cl_pairs])) if cl_pairs else None,
            "CL_mae_m0": float(np.mean([abs(c[2] - c[0]) for c in cl_pairs])) if cl_pairs else None,
            "CL_mae_pg": float(np.mean([abs(c[2] - c[1]) for c in cl_pairs])) if cl_pairs else None,
            "CL_pearson_r": _pearson_r([c[0] for c in cl_pairs], [c[2] for c in cl_pairs]),
            "CD_rans_minus_CDi_counts_mean": float(np.mean([(c[3] - c[0]) * 1e4 for c in cd_pairs])) if cd_pairs else None,
            "CD_rans_gt_CDi_frac": float(np.mean([1.0 if c[3] > c[0] else 0.0 for c in cd_pairs])) if cd_pairs else None,
            "CD_rans_minus_CDi_plus_Cfbase_counts_mean": float(np.mean([(c[3] - (c[0] + c[2])) * 1e4 for c in cd_pairs])) if cd_pairs else None,
            "CD_mae_CDi_plus_Cfbase_counts": float(np.mean([abs(c[3] - (c[0] + c[2])) * 1e4 for c in cd_pairs])) if cd_pairs else None,
            "CDf_rans_counts_mean": float(np.mean([r["CDf_rans"] * 1e4 for r in surf_cd_rows])) if surf_cd_rows else None,
            "CDf_base_counts_mean": float(np.mean([r["CDf_base"] * 1e4 for r in surf_cd_rows])) if surf_cd_rows else None,
            "CDp_rans_counts_mean": float(np.mean([r["CDp_rans"] * 1e4 for r in surf_cd_rows])) if surf_cd_rows else None,
            "CDi_trefftz_counts_mean": float(np.mean([r["CDi_trefftz"] * 1e4 for r in rows])) if rows else None,
            "CMy_bias_rans_minus_panel": float(np.mean([c[1] - c[0] for c in cm_pairs])) if cm_pairs else None,
            "CMy_mae": float(np.mean([abs(c[1] - c[0]) for c in cm_pairs])) if cm_pairs else None,
            "CMy_pearson_r": _pearson_r([c[0] for c in cm_pairs], [c[1] for c in cm_pairs]),
            "Cp_rmse_raw_mean": float(np.mean([r["cp_rmse_raw"] for r in cp_rows])) if cp_rows else None,
            "Cp_rmse_pg_mean": float(np.mean([r["cp_rmse_pg"] for r in cp_rows])) if cp_rows else None,
            "tap_rmse_raw_mean": float(np.mean([r["tap_rmse_raw"] for r in tap_rows])) if tap_rows else None,
            "tap_rmse_pg_mean": float(np.mean([r["tap_rmse_pg"] for r in tap_rows])) if tap_rows else None,
        }

    # Gate 3: Subsonic compressibility bins on attached lifting cases (|alpha| <= 8 deg, |CL_panel| >= 0.12)
    mach_bins = {}
    for b_lbl, m_lo, m_hi in (("low_M_lt_0p30", 0.0, 0.30), ("mid_M_0p30_0p50", 0.30, 0.50), ("high_M_0p50_0p70", 0.50, 0.71)):
        sub = [
            r for r in per_case
            if m_lo <= r["mach"] < m_hi and abs(r["alpha_deg"]) <= 8.0
            and r["CL_rans"] is not None and abs(r["CL_panel_m0"]) >= 0.12
        ]
        mach_bins[b_lbl] = {
            "count": len(sub),
            "mean_mach": float(np.mean([r["mach"] for r in sub])) if sub else None,
            "mean_1_over_beta": float(np.mean([1.0 / r["beta"] for r in sub])) if sub else None,
            "median_CL_rans_over_CL_m0": float(np.median([r["CL_rans"] / r["CL_panel_m0"] for r in sub])) if sub else None,
            "CL_bias_rans_minus_m0": float(np.mean([r["CL_rans"] - r["CL_panel_m0"] for r in sub])) if sub else None,
            "CL_bias_rans_minus_pg": float(np.mean([r["CL_rans"] - r["CL_panel_pg"] for r in sub])) if sub else None,
            "CL_mae_m0": float(np.mean([abs(r["CL_rans"] - r["CL_panel_m0"]) for r in sub])) if sub else None,
            "CL_mae_pg": float(np.mean([abs(r["CL_rans"] - r["CL_panel_pg"]) for r in sub])) if sub else None,
        }

    # Gate 5: COCOANet 3-zone spatial wake-impingement summary + within-aircraft polar monotonicity
    cocoa_zone_summary = {}
    for zk, zv in cocoa_zones.items():
        a_tot = max(zv["area"], 1e-12)
        cocoa_zone_summary[zk] = {
            "area_fraction": zv["area"] / max(sum(v["area"] for v in cocoa_zones.values()), 1e-12),
            "cp_rmse_m0": math.sqrt(zv["sq_raw"] / a_tot) if zv["area"] > 0 else None,
            "cp_rmse_pg": math.sqrt(zv["sq_pg"] / a_tot) if zv["area"] > 0 else None,
            "cp_bias_rans_minus_m0": zv["bias_raw"] / a_tot if zv["area"] > 0 else None,
            "cp_bias_rans_minus_pg": zv["bias_pg"] / a_tot if zv["area"] > 0 else None,
            "min_cp_panel": zv["min_cp"] if zv["area"] > 0 else None,
        }

    cocoa_by_g = defaultdict(list)
    for r in per_case:
        if r["dataset"] == "cocoanet":
            cocoa_by_g[r["geom_name"]].append(r)
    n_pairs = n_panel_mono = n_rans_mono = n_agree_sign = 0
    for gn, glist in cocoa_by_g.items():
        gs = sorted(glist, key=lambda x: x["alpha_deg"])
        for a, b_row in zip(gs, gs[1:]):
            if b_row["alpha_deg"] - a["alpha_deg"] >= 0.5:
                n_pairs += 1
                dp = b_row["CL_panel_pg"] - a["CL_panel_pg"]
                dr = (b_row["CL_rans"] or 0.0) - (a["CL_rans"] or 0.0)
                if dp > 0:
                    n_panel_mono += 1
                if dr > 0:
                    n_rans_mono += 1
                if (dp > 0) == (dr > 0):
                    n_agree_sign += 1

    # Gate 6: Weighted feature correlations & linear ridge R^2 for Delta_Cp = Cp_RANS - Cp_panel
    feat_probe = {}
    if feat_X_chunks:
        X = np.concatenate(feat_X_chunks, axis=0).astype(np.float64)
        y = np.concatenate(feat_y_chunks, axis=0).astype(np.float64)
        w = np.concatenate(feat_w_chunks, axis=0).astype(np.float64)
        w = w / max(w.sum(), 1e-12)
        ym = float((w * y).sum())
        vy = max(float((w * (y - ym) ** 2).sum()), 1e-12)
        corrs = {}
        for j, fn in enumerate(feat_names):
            xj = X[:, j]
            xm = float((w * xj).sum())
            vx = float((w * (xj - xm) ** 2).sum())
            corrs[fn] = float((w * (xj - xm) * (y - ym)).sum() / math.sqrt(vx * vy)) if vx > 1e-12 else 0.0
        # Weighted ridge probe
        Xm = (w[:, None] * X).sum(axis=0, keepdims=True)
        Xs = np.sqrt(np.maximum((w[:, None] * (X - Xm) ** 2).sum(axis=0, keepdims=True), 1e-12))
        Xn = np.hstack([np.ones((len(X), 1)), (X - Xm) / Xs])
        sw = np.sqrt(w)[:, None]
        Xw = Xn * sw
        yw = y * sw[:, 0]
        reg = 1e-4 * np.eye(Xn.shape[1])
        reg[0, 0] = 0.0
        beta_w = np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ yw)
        yp = Xn @ beta_w
        res_var = float((w * (y - yp) ** 2).sum())
        feat_probe = {
            "weighted_correlations_with_Cp_rans_minus_panel": corrs,
            "linear_ridge_r2_on_delta_cp": float(1.0 - res_var / vy),
            "raw_delta_cp_weighted_rmse": math.sqrt(float((w * y * y).sum())),
            "linear_ridge_residual_rmse": math.sqrt(res_var),
        }

    report = {
        "schema": "dpanel_optA_bias_audit_v1",
        "manifest_path": str(manifest_path),
        "dataset_fingerprint": manifest.get("dataset_fingerprint"),
        "totals": {
            "planned": sum(planned_by_ds.values()),
            "meshed_written": len(all_raw),
            "converged_l1": len(conv_recs),
            "load_stats": load_st,
            "mesh_failures": manifest.get("mesh_failures", {}),
            "unconverged_cases": unconv_cases,
        },
        "by_dataset": by_dataset_summary,
        "compressibility_mach_bins": mach_bins,
        "cocoanet_spatial_wake_audit": {
            "zones": cocoa_zone_summary,
            "polar_monotonicity": {
                "n_aircraft": len(cocoa_by_g),
                "n_alpha_step_pairs": n_pairs,
                "panel_pg_dCL_gt_0": n_panel_mono,
                "rans_dCL_gt_0": n_rans_mono,
                "sign_agreement": n_agree_sign,
            },
        },
        "v5_feature_explanatory_probe": feat_probe,
    }
    def _f(v: float | None, fmt: str = ".4f") -> str:
        return "null" if v is None else format(float(v), fmt)

    audit_out_path.parent.mkdir(parents=True, exist_ok=True)
    audit_out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[overfit_optA] Wrote bias audit -> {audit_out_path}", flush=True)
    for ds, sm in by_dataset_summary.items():
        print(
            f"  {ds:13s} | L1 {sm['converged_l1']:3d}/{sm['planned']:3d} | minCp={_f(sm['min_cp_worst'], '.2f')} | "
            f"CL_mae(M0->PG)={_f(sm['CL_mae_m0'])}->{_f(sm['CL_mae_pg'])} (r={_f(sm['CL_pearson_r'], '.3f')}) | "
            f"CD-CDi={_f(sm['CD_rans_minus_CDi_counts_mean'], '+.1f')}cts (>0:{100*(sm['CD_rans_gt_CDi_frac'] or 0):.0f}%) | "
            f"Cp_rmse(M0->PG)={_f(sm['Cp_rmse_raw_mean'])}->{_f(sm['Cp_rmse_pg_mean'])} tap={_f(sm['tap_rmse_raw_mean'])}",
            flush=True,
        )
    print("  COCOANet 3-zone:", json.dumps(cocoa_zone_summary, indent=2), flush=True)
    return report


@torch.no_grad()
def evaluate_overfit_models(
    manifest_path: Path,
    correction_ckpt_path: Path,
    surrogate_ckpt_path: Path,
    out_json_path: Path,
    *,
    device_str: str = "cuda",
) -> dict:
    """Evaluate trained F_hat_p and F_a (Exact + Fast modes + COCOANet 3-zone wake recovery) on fold_0."""
    dev = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    loaded = load_unified_cv_records(manifest_path, cv_mode="one_fold_overfit", fold=0, only_converged=True, require_rans=True)
    recs = loaded["val_recs"]
    loader = DataLoader(PrecomputedAeroDataset(recs, seed=42), batch_size=16, shuffle=False, collate_fn=_collate_cases)
    sensors = VirtualSensorSuite()

    # Load F_a
    c_ckpt = torch.load(correction_ckpt_path, map_location=dev, weights_only=False)
    corr = AphynityCorrectionNet(**c_ckpt["model_config"]).to(dev).eval()
    corr.load_state_dict(c_ckpt["correction_head"])
    hybrid = HybridAeroModel(corr).to(dev).eval()
    if "trust_monitor" in c_ckpt:
        hybrid.trust_monitor.load_state_dict(c_ckpt["trust_monitor"])
    if "risk_monitor" in c_ckpt:
        hybrid.risk_monitor.load_state_dict(c_ckpt["risk_monitor"])
    al = restore_al_from_ckpt(c_ckpt)

    # Load F_hat_p
    s_ckpt = torch.load(surrogate_ckpt_path, map_location=dev, weights_only=False)
    surr = PanelSurrogateNet(**s_ckpt["model_config"]).to(dev).eval()
    surr.load_state_dict(s_ckpt["panel_surrogate"])
    hybrid.panel_surrogate = surr
    if "fast_trust_monitor" in s_ckpt:
        hybrid.fast_trust_monitor.load_state_dict(s_ckpt["fast_trust_monitor"])
    if "fast_risk_monitor" in s_ckpt:
        hybrid.fast_risk_monitor.load_state_dict(s_ckpt["fast_risk_monitor"])

    # 1. Surrogate vs Exact DPanel (overall + per-dataset)
    surr_overall = evaluate_surrogate(surr, loader, dev)
    surr_by_ds = {}
    for ds in sorted({str(r["dataset"]) for r in recs}):
        sub_r = [r for r in recs if str(r["dataset"]) == ds]
        if sub_r:
            sub_l = DataLoader(PrecomputedAeroDataset(sub_r, seed=42), batch_size=16, shuffle=False, collate_fn=_collate_cases)
            surr_by_ds[ds] = evaluate_surrogate(surr, sub_l, dev)

    # 2. Exact Mode (DPanel + F_a) & Fast Mode (F_hat_p + F_a) vs RANS
    exact_eval = evaluate_model(hybrid, loader, sensors, dev, al=al, use_fast_mode=False, return_per_case=True)
    fast_eval = evaluate_model(hybrid, loader, sensors, dev, al=al, use_fast_mode=True, return_per_case=False)

    # 3. COCOANet 3-zone Cp RMSE before vs after F_a (Exact & Fast)
    cocoa_zone_acc = {
        k: {"panel_m0_sq": 0.0, "exact_fa_sq": 0.0, "fast_fa_sq": 0.0, "surr_panel_sq": 0.0, "area": 0.0}
        for k in ("upstream_60pct", "aft_40pct_non_wake", "aft_40pct_wake_corridor")
    }
    cocoa_recs = [r for r in recs if str(r["dataset"]) == "cocoanet"]
    cocoa_loader = DataLoader(PrecomputedAeroDataset(cocoa_recs, seed=42), batch_size=16, shuffle=False, collate_fn=_collate_cases)
    for raw_b in cocoa_loader:
        b = _to_device(raw_b, dev)
        g = b["geom"]
        d_ex = build_derived_features(g, b["outlet"], b["alpha_deg"], b["mach"], b["reynolds"], feature_version="v5")
        out_ex = hybrid(g, b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=b["outlet"])
        out_fa = hybrid(g, b["alpha_deg"], b["mach"], b["reynolds"], panel_outlet=None)
        pred_p: PanelOutlet = surr(g, b["alpha_deg"], b.get("panel_mach", b["mach"]), return_balance=False)
        for i in range(int(b["alpha_deg"].shape[0])):
            if not bool(b["targets"]["has_surface_cp"][i].item()):
                continue
            vm = g.valid[i]
            ai = g.areas[i, vm]
            cp_t = b["targets"]["surface_cp"][i, vm]
            cp_p = b["outlet"].cp[i, vm]
            cp_ps = pred_p.cp[i, vm]
            cp_ex = out_ex["cp"][i, vm]
            cp_fa = out_fa["cp"][i, vm]
            cx = g.centers[i, vm, 0]
            x_cut = float(cx.min().item()) + 0.60 * max(float((cx.max() - cx.min()).item()), 1e-6)
            w_cr = torch.sinh(d_ex.phys_features[i, vm, 10]) * 0.10
            m_up = cx < x_cut
            m_aw = (~m_up) & (w_cr.abs() > 0.015)
            m_an = (~m_up) & (~m_aw)
            for zk, zm in (("upstream_60pct", m_up), ("aft_40pct_non_wake", m_an), ("aft_40pct_wake_corridor", m_aw)):
                if bool(zm.any()):
                    az = ai[zm]
                    cocoa_zone_acc[zk]["panel_m0_sq"] += float(((cp_p[zm] - cp_t[zm]).square() * az).sum().item())
                    cocoa_zone_acc[zk]["surr_panel_sq"] += float(((cp_ps[zm] - cp_p[zm]).square() * az).sum().item())
                    cocoa_zone_acc[zk]["exact_fa_sq"] += float(((cp_ex[zm] - cp_t[zm]).square() * az).sum().item())
                    cocoa_zone_acc[zk]["fast_fa_sq"] += float(((cp_fa[zm] - cp_t[zm]).square() * az).sum().item())
                    cocoa_zone_acc[zk]["area"] += float(az.sum().item())

    cocoa_zones_post = {}
    for zk, zv in cocoa_zone_acc.items():
        at = max(zv["area"], 1e-12)
        cocoa_zones_post[zk] = {
            "dpanel_m0_vs_rans_cp_rmse": math.sqrt(zv["panel_m0_sq"] / at) if zv["area"] > 0 else None,
            "surrogate_vs_dpanel_cp_rmse": math.sqrt(zv["surr_panel_sq"] / at) if zv["area"] > 0 else None,
            "exact_fa_vs_rans_cp_rmse": math.sqrt(zv["exact_fa_sq"] / at) if zv["area"] > 0 else None,
            "fast_fa_vs_rans_cp_rmse": math.sqrt(zv["fast_fa_sq"] / at) if zv["area"] > 0 else None,
        }

    per_case_rows = exact_eval.pop("per_case", [])
    worst_cd = sorted(
        [r for r in per_case_rows if r["CD_counts_err"] is not None],
        key=lambda r: float(r["CD_counts_err"]),
        reverse=True,
    )[:8]
    worst_cp = sorted(
        [r for r in per_case_rows if r["Cp_rmse"] is not None],
        key=lambda r: float(r["Cp_rmse"]),
        reverse=True,
    )[:8]

    out = {
        "schema": "dpanel_optA_overfit_eval_v1",
        "n_cases": len(recs),
        "correction_ckpt": str(correction_ckpt_path),
        "correction_best_epoch": c_ckpt.get("best_epoch"),
        "surrogate_ckpt": str(surrogate_ckpt_path),
        "surrogate_best_epoch": s_ckpt.get("best_epoch"),
        "surrogate_vs_dpanel": {
            "overall": surr_overall,
            "by_dataset": surr_by_ds,
        },
        "exact_mode_fa_vs_rans": exact_eval,
        "fast_mode_fhatp_fa_vs_rans": fast_eval,
        "cocoanet_3zone_wake_learning": cocoa_zones_post,
        "top_outliers_exact_mode": {
            "worst_cd_counts": worst_cd,
            "worst_cp_rmse": worst_cp,
        },
    }
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[overfit_optA] Wrote overfit evaluation -> {out_json_path}", flush=True)
    print("  Surrogate overall:", json.dumps(surr_overall), flush=True)
    print(
        f"  Exact F_a overall: CL_mae={exact_eval['CL_mae']:.4f} (base {exact_eval['baseline_CL_mae']:.4f}) | "
        f"CD_mae={exact_eval['CD_counts_mae']:.2f}cts (base {exact_eval['baseline_CD_counts_mae']:.2f}cts) | "
        f"CMy_mae={exact_eval['CMy_mae']:.4f} (base {exact_eval['baseline_CMy_mae']:.4f}) | "
        f"Cp_rmse={exact_eval['Cp_rmse']:.4f} | Cf_rmse={exact_eval['Cf_rmse']:.5f} | taps_rmse={exact_eval['taps_rmse']:.4f}",
        flush=True,
    )
    print(
        f"  Fast  F_a overall: CL_mae={fast_eval['CL_mae']:.4f} | CD_mae={fast_eval['CD_counts_mae']:.2f}cts | "
        f"CMy_mae={fast_eval['CMy_mae']:.4f} | Cp_rmse={fast_eval['Cp_rmse']:.4f} | taps_rmse={fast_eval['taps_rmse']:.4f}",
        flush=True,
    )
    print("  COCOANet 3-zone Cp RMSE:", json.dumps(cocoa_zones_post, indent=2), flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("build", "audit", "eval-overfit", "build-and-audit"), default="build-and-audit")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True, help="Precompute output directory (contains fold_plan.json & shards/)")
    parser.add_argument("--audit-out", type=Path, default=None)
    parser.add_argument("--eval-out", type=Path, default=None)
    parser.add_argument("--correction-ckpt", type=Path, default=None)
    parser.add_argument("--surrogate-ckpt", type=Path, default=None)
    parser.add_argument("--cocoa-cases", type=int, default=100)
    parser.add_argument("--other-cases", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mesh-workers", type=int, default=16)
    parser.add_argument("--compute-vjp", action="store_true")
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite-plan", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-threads", type=int, default=2)
    # Internal parallel worker flags
    parser.add_argument("--worker-rank", type=int, default=-1)
    parser.add_argument("--num-workers", type=int, default=1)
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(int(args.num_threads))

    if args.worker_rank >= 0:
        plan = json.loads((args.out / "fold_plan.json").read_text(encoding="utf-8"))
        specs, ds_cfg = build_cohort_specs(args.data_root, args.out, plan, mesh_workers=args.mesh_workers, prepare_meshes=False)
        uniq_g = sorted({(s.dataset, s.geom_name) for s in specs})
        my_g = {g for i, g in enumerate(uniq_g) if i % int(args.num_workers) == int(args.worker_rank)}
        my_specs = [s for s in specs if (s.dataset, s.geom_name) in my_g]
        split_name = f"fold_0_w{args.worker_rank}"
        print(f"[overfit_optA:{split_name}] Solving {len(my_specs)} cases ({len(my_g)} geoms) on {args.device} ...", flush=True)
        precompute_cases(
            my_specs,
            args.out,
            split_name,
            dataset_config=ds_cfg,
            device=args.device,
            wake_mode=TRAINING_WAKE_MODE,
            shard_size=args.shard_size,
            compute_vjp=args.compute_vjp,
            vjp_only_converged=True,
            prefetch_workers=4,
        )
        return

    if args.stage in ("build", "build-and-audit"):
        t0 = time.monotonic()
        plan = plan_overfit_cohort(
            args.data_root,
            args.out,
            seed=args.seed,
            cocoa_cases=args.cocoa_cases,
            other_cases=args.other_cases,
            overwrite=args.overwrite_plan,
        )
        published = published_worker_summary(args.out, "fold_0") is not None
        specs, ds_cfg = build_cohort_specs(
            args.data_root, args.out, plan, mesh_workers=args.mesh_workers, prepare_meshes=not published
        )
        if published and read_published_worker_split(
            args.out,
            "fold_0",
            expected_fp=precompute_config_fingerprint(ds_cfg, wake_mode=TRAINING_WAKE_MODE),
            compute_vjp=args.compute_vjp,
            cases=specs,
        ) is not None:
            print("[overfit_optA] Reusing verified published fold_0.", flush=True)
        else:
            workers = min(max(1, int(args.workers)), max(1, len({(s.dataset, s.geom_name) for s in specs})))
            if workers == 1:
                precompute_cases(
                    specs, args.out, "fold_0", dataset_config=ds_cfg, device=args.device,
                    wake_mode=TRAINING_WAKE_MODE, shard_size=args.shard_size,
                    compute_vjp=args.compute_vjp, vjp_only_converged=True, prefetch_workers=4,
                )
            else:
                procs = []
                env = dict(os.environ)
                env.setdefault("OMP_NUM_THREADS", "2")
                env.setdefault("OPENBLAS_NUM_THREADS", "2")
                env.setdefault("MKL_NUM_THREADS", "2")
                for rk in range(workers):
                    cmd = [
                        sys.executable, "-B", "-u", "-m", "tools.neural.study_overfit_optA",
                        "--stage", "build",
                        "--data-root", str(args.data_root),
                        "--out", str(args.out),
                        "--worker-rank", str(rk),
                        "--num-workers", str(workers),
                        "--device", str(args.device),
                        "--shard-size", str(args.shard_size),
                        "--num-threads", str(args.num_threads),
                    ]
                    if args.compute_vjp:
                        cmd.append("--compute-vjp")
                    procs.append(subprocess.Popen(cmd, env=env))
                rcs = [p.wait() for p in procs]
                if any(rc != 0 for rc in rcs):
                    raise RuntimeError(f"One or more worker subprocesses failed: returncodes={rcs}")
                merge_worker_splits(args.out, "fold_0", workers, expected_cases={s.case_name for s in specs})
        _write_unified_manifest(args.out, plan, built_folds=[0], seed=args.seed)
        print(f"[overfit_optA] Build completed in {time.monotonic() - t0:.1f}s.", flush=True)

    if args.stage in ("audit", "build-and-audit"):
        audit_out = args.audit_out or (args.out.parent / "dpanel_vs_rans_bias_audit.json")
        audit_dpanel_vs_rans(args.out, audit_out, device_str=args.device)

    if args.stage == "eval-overfit":
        if args.correction_ckpt is None or args.surrogate_ckpt is None:
            raise ValueError("--stage eval-overfit requires both --correction-ckpt and --surrogate-ckpt")
        eval_out = args.eval_out or (args.out.parent / "overfit_eval_summary.json")
        evaluate_overfit_models(args.out / "unified_cv5_manifest.json", args.correction_ckpt, args.surrogate_ckpt, eval_out, device_str=args.device)


if __name__ == "__main__":
    main()
