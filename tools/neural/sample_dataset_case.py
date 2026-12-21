"""Randomly sample one dataset case and run the latest RANS correction head on CPU.

Intended to be invoked by the Web workbench (locally or over SSH on .58).
Strictly runs on CPU so it never touches active GPU training jobs.
When a case belongs to ``fold_k`` of ``unified_cv5_manifest.json``, the sampler
automatically loads the matching out-of-fold ``fold_k/best.pt`` checkpoint so
visualized RANS-head predictions are strictly unseen-geometry OOF.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from panel.neural import (
    AphynityCorrectionNet,
    HybridAeroModel,
    VirtualSensorSuite,
    integrate_surface_loads,
    local_isentropic_mach,
    project_tangential,
)
from tools.neural.training_common import PrecomputedAeroDataset, _collate_cases, _load_shards

DEFAULT_MANIFEST = Path("data/unified_rans_v1/unified_cv5_manifest.json")
DEFAULT_MODELS_ROOT = Path("models/rans_head")


def _find_latest_rans_checkpoint(models_root: Path, *, fold: int | None = None) -> tuple[Path, bool]:
    """Locate the newest formal APHYNITY RANS correction head checkpoint.

    Preference order:
      1. Latest run dir under ``models_root`` containing ``route_c_v3_sat/fold_{fold}/best.pt``
         (then ``route_c_v3``, then ``route_c_v2``), strictly out-of-fold when ``fold`` is supplied.
      2. Fallback: any non-smoke/non-sanity/non-overfit ``fold_{fold}/best.pt`` or ``best.pt``.
    """
    if not models_root.is_dir():
        raise FileNotFoundError(f"RANS head models directory not found: {models_root}")

    run_dirs = sorted(
        (p for p in models_root.iterdir() if p.is_dir()),
        key=lambda p: (p.name, p.stat().st_mtime),
        reverse=True,
    )
    target_fold = 0 if fold is None else int(fold)
    route_priority = ("route_c_v3_sat", "route_c_v3", "route_c_v2")
    for route_name in route_priority:
        for rdir in run_dirs:
            low = rdir.name.lower()
            if "smoke" in low or "sanity" in low:
                continue
            cand = rdir / route_name / f"fold_{target_fold}" / "best.pt"
            if cand.is_file():
                return cand, (fold is not None)

    # Fallback: any route_c* fold_k or best.pt excluding overfit/smoke.
    for rdir in run_dirs:
        low = rdir.name.lower()
        if "smoke" in low or "sanity" in low or "overfit" in low:
            continue
        hits = sorted(rdir.glob(f"**/fold_{target_fold}/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if hits:
            return hits[0], (fold is not None)
        hits_any = sorted(
            (p for p in rdir.glob("**/best.pt") if "overfit" not in str(p).lower()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if hits_any:
            return hits_any[0], False

    raise FileNotFoundError(f"No usable RANS head checkpoint found under {models_root}")


def _pick_case_from_manifest(
    manifest_path: Path,
    dataset: str,
    rng: random.Random,
    *,
    fold: int | None = None,
    case_name: str | None = None,
) -> tuple[dict, int | None, str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ds_low = str(dataset).strip().lower()

    if ds_low == "prowim":
        pw_info = manifest.get("external_benchmarks", {}).get("prowim")
        if not pw_info:
            raise ValueError("PROWIM external benchmark not registered in manifest")
        pw_root = Path(pw_info["precomputed_dir"]) / "shards"
        recs: list[dict] = []
        for sp in pw_info.get("splits", ["train", "val"]):
            if (pw_root / sp / "completed_cases.json").is_file():
                recs.extend(_load_shards(pw_root / sp, only_converged=True, require_rans=True))
        if not recs:
            raise ValueError("No converged PROWIM records found")
        if case_name:
            matches = [r for r in recs if str(r.get("case_name")) == case_name]
            if not matches:
                raise ValueError(f"PROWIM case not found: {case_name}")
            chosen = matches[0]
        else:
            chosen = rng.choice(recs)
        chosen = dict(chosen)
        chosen["dataset"] = "prowim"
        return chosen, None, "external_zero_shot"

    folds_map = manifest.get("folds") or {}
    if not folds_map:
        raise ValueError(f"Manifest {manifest_path} has no folds")

    cand_folds: list[tuple[int, dict]] = []
    for f_info in folds_map.values():
        f_idx = int(f_info["fold"])
        if fold is not None and f_idx != int(fold):
            continue
        by_ds = f_info.get("by_dataset") or {}
        if ds_low in ("all", "") or int(by_ds.get(ds_low, 0)) > 0:
            cand_folds.append((f_idx, f_info))
    if not cand_folds:
        raise ValueError(f"No fold contains dataset {dataset!r}")

    # Load shard index metadata only (fast: reads a single ~120-case shard instead of the whole dataset).
    rng.shuffle(cand_folds)
    for f_idx, f_info in cand_folds:
        f_dir = Path(f_info["dir"])
        idx_file = f_dir / "completed_cases.json"
        if not idx_file.is_file():
            continue
        idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
        shards = list(idx_data.get("shards") or [])
        if ds_low not in ("all", ""):
            # Filter shards whose geoms contain the requested dataset prefix.
            shards = [
                sh for sh in shards
                if any(str(g).startswith(f"{ds_low}:") for g in (sh.get("geoms") or []))
            ]
        if case_name:
            shards = [sh for sh in shards if case_name in (sh.get("case_names") or [])]
        if not shards:
            continue
        rng.shuffle(shards)
        for sh in shards:
            sp = f_dir / str(sh["file"])
            if not sp.is_file():
                continue
            items = torch.load(sp, map_location="cpu", weights_only=False)
            if ds_low not in ("all", ""):
                items = [r for r in items if str(r.get("dataset", "")).lower() == ds_low]
            if case_name:
                items = [r for r in items if str(r.get("case_name")) == case_name]
            items = [
                r for r in items
                if bool(r.get("converged", False)) and bool(r.get("has_panel_valid", True))
            ]
            if items:
                chosen = rng.choice(items)
                return chosen, f_idx, f"fold_{f_idx}"

    raise ValueError(f"Could not find any usable case for dataset={dataset!r}, case_name={case_name!r}")


def _round_list(arr: np.ndarray, digits: int = 5) -> list[float]:
    return [round(float(v), digits) if np.isfinite(v) else 0.0 for v in np.asarray(arr, dtype=np.float64).ravel()]


def _opt_float(val: float | None, digits: int = 6) -> float | None:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), digits)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample one dataset case and run latest RANS head on CPU.")
    parser.add_argument("--dataset", type=str, required=True, help="blendednet|double_delta|optiwing3d|mf_vortexnet|prowim|all")
    parser.add_argument("--manifest", type=str, default=str(DEFAULT_MANIFEST))
    parser.add_argument("--models-root", type=str, default=str(DEFAULT_MODELS_ROOT))
    parser.add_argument("--ckpt", type=str, default="", help="Optional explicit RANS head checkpoint path")
    parser.add_argument("--fold", type=int, default=-1, help="Optional fold filter (-1=any)")
    parser.add_argument("--case-name", type=str, default="", help="Optional exact case name")
    parser.add_argument("--seed", type=int, default=-1, help="Optional RNG seed (-1=system random)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.SystemRandom() if args.seed < 0 else random.Random(int(args.seed))
    repo_root = Path(__file__).resolve().parents[2]
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = repo_root / manifest_path
    models_root = Path(args.models_root)
    if not models_root.is_absolute():
        models_root = repo_root / models_root

    rec, fold_idx, split_label = _pick_case_from_manifest(
        manifest_path,
        args.dataset,
        rng,
        fold=(None if args.fold < 0 else int(args.fold)),
        case_name=(args.case_name.strip() or None),
    )

    if args.ckpt.strip():
        ckpt_path = Path(args.ckpt)
        is_oof = (fold_idx is not None)
    else:
        ckpt_path, is_oof = _find_latest_rans_checkpoint(models_root, fold=fold_idx)

    torch.set_num_threads(2)
    device = torch.device("cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    corr = AphynityCorrectionNet(**ckpt["model_config"]).to(device)
    corr.load_state_dict(ckpt["correction_head"])
    model = HybridAeroModel(corr).to(device).eval()
    if "trust_monitor" in ckpt:
        model.trust_monitor.load_state_dict(ckpt["trust_monitor"])
    if "risk_monitor" in ckpt:
        model.risk_monitor.load_state_dict(ckpt["risk_monitor"])

    ds_item = PrecomputedAeroDataset([rec])[0]
    batch = _collate_cases([ds_item])
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        out = model(
            batch["geom"],
            batch["alpha_deg"],
            batch["mach"],
            batch["reynolds"],
            panel_outlet=batch["outlet"],
        )
        base_loads = integrate_surface_loads(
            out["cp_panel"], out["cf_base"], batch["geom"], batch["alpha_deg"]
        )
        panel_inv_loads = integrate_surface_loads(
            out["cp_panel"], torch.zeros_like(out["cf_base"]), batch["geom"], batch["alpha_deg"]
        )
    inf_ms = (time.perf_counter() - t_inf0) * 1000.0

    geom = batch["geom"]
    n_f = int(geom.valid[0].sum().item())
    xyz = rec["xyz"].detach().cpu().numpy().astype(np.float64)
    faces = rec["faces"].detach().cpu().numpy().astype(np.int64)
    f_centers = xyz[faces[:n_f]].mean(axis=1)
    areas = geom.areas[0, :n_f].detach().cpu().numpy().astype(np.float64)
    wn = areas / max(float(areas.sum()), 1e-12)
    normals = geom.normals[0, :n_f].detach().cpu().numpy().astype(np.float64)

    alpha_rad = np.deg2rad(float(rec["alpha_deg"]))
    e_d = np.array([np.cos(alpha_rad), 0.0, np.sin(alpha_rad)], dtype=np.float64)
    t_raw = e_d[None, :] - (normals @ e_d)[:, None] * normals
    t_hat = t_raw / np.maximum(np.linalg.norm(t_raw, axis=1, keepdims=True), 1e-8)

    cp_panel_t = out["cp_panel"][0, :n_f]
    cp_base_t = out.get("cp_panel_base", out["cp_panel"])[0, :n_f]
    cp_head_t = out["cp"][0, :n_f]

    cp_panel = cp_panel_t.detach().cpu().numpy().astype(np.float64)
    cp_base = cp_base_t.detach().cpu().numpy().astype(np.float64)
    cp_head = cp_head_t.detach().cpu().numpy().astype(np.float64)
    cp_delta_panel = cp_base - cp_panel
    cp_delta_head = cp_head - cp_base

    cf_base_np = out["cf_base"][0, :n_f].detach().cpu().numpy().astype(np.float64)
    cf_head_np = out["cf"][0, :n_f].detach().cpu().numpy().astype(np.float64)
    cf_panel_mag = np.linalg.norm(cf_base_np, axis=-1)
    cf_head_mag = np.linalg.norm(cf_head_np, axis=-1)
    cf_stream_panel = np.sum(cf_base_np * t_hat, axis=-1)
    cf_stream_head = np.sum(cf_head_np * t_hat, axis=-1)
    sep_area_frac_head = float(wn[cf_stream_head < 0.0].sum())

    has_cp_true = bool(batch["targets"]["has_surface_cp"][0].item())
    has_cf_true = bool(batch["targets"]["has_surface_cf"][0].item())
    has_mach_loc = bool(float(rec["mach"]) > 1e-3)
    int_mask = batch["targets"]["integral_mask"][0].detach().cpu().numpy().tolist()
    loads_tgt_t = batch["targets"]["integral_loads"][0].detach().cpu().numpy().astype(np.float64)

    cp_true = None
    cp_true_list = None
    cp_err_head_list = None
    cp_delta_true_list = None
    cp_delta_err_list = None
    cp_rmse_panel = None
    cp_rmse_head = None
    cp_p95_err = None
    if has_cp_true:
        cp_true_t = batch["targets"]["surface_cp"][0, :n_f]
        cp_true = cp_true_t.detach().cpu().numpy().astype(np.float64)
        cp_err_head = cp_head - cp_true
        cp_true_list = _round_list(cp_true, 5)
        cp_err_head_list = _round_list(cp_err_head, 5)
        cp_delta_true_list = _round_list(cp_true - cp_base, 5)
        cp_delta_err_list = _round_list(cp_err_head, 5)
        cp_rmse_panel = float(np.sqrt(np.sum(wn * (cp_panel - cp_true) ** 2)))
        cp_rmse_head = float(np.sqrt(np.sum(wn * cp_err_head ** 2)))
        cp_p95_err = float(np.quantile(np.abs(cp_err_head), 0.95))

    cf_true_t = None
    cf_true_mag_list = None
    cf_err_head_list = None
    cf_stream_true_list = None
    cf_stream_err_list = None
    cf_rmse_base = None
    cf_rmse_head = None
    cf_stream_rmse_head = None
    sep_area_frac_true = None
    if has_cf_true:
        cf_true_t = project_tangential(batch["targets"]["surface_cf"], geom.normals)[0, :n_f].detach().cpu().numpy().astype(np.float64)
        cf_true_mag = np.linalg.norm(cf_true_t, axis=-1)
        cf_stream_true = np.sum(cf_true_t * t_hat, axis=-1)
        cf_true_mag_list = _round_list(cf_true_mag, 6)
        cf_err_head_list = _round_list(cf_head_mag - cf_true_mag, 6)
        cf_stream_true_list = _round_list(cf_stream_true, 6)
        cf_stream_err_list = _round_list(cf_stream_head - cf_stream_true, 6)
        cf_rmse_base = float(np.sqrt(np.sum(wn * np.mean((cf_base_np - cf_true_t) ** 2, axis=-1))))
        cf_rmse_head = float(np.sqrt(np.sum(wn * np.mean((cf_head_np - cf_true_t) ** 2, axis=-1))))
        cf_stream_rmse_head = float(np.sqrt(np.sum(wn * (cf_stream_head - cf_stream_true) ** 2)))
        sep_area_frac_true = float(wn[cf_stream_true < 0.0].sum())

    # Local isentropic Mach number (enabled whenever M > 1e-3).
    mach_panel_list = None
    mach_head_list = None
    mach_true_list = None
    mach_err_list = None
    mach_rmse_panel = None
    mach_rmse_head = None
    if has_mach_loc:
        with torch.no_grad():
            mach_panel_np = local_isentropic_mach(cp_base_t.unsqueeze(0), batch["mach"])[0].detach().cpu().numpy().astype(np.float64)
            mach_head_np = local_isentropic_mach(cp_head_t.unsqueeze(0), batch["mach"])[0].detach().cpu().numpy().astype(np.float64)
            mach_panel_list = _round_list(mach_panel_np, 4)
            mach_head_list = _round_list(mach_head_np, 4)
            if has_cp_true:
                mach_true_np = local_isentropic_mach(batch["targets"]["surface_cp"][0, :n_f].unsqueeze(0), batch["mach"])[0].detach().cpu().numpy().astype(np.float64)
                mach_err_np = mach_head_np - mach_true_np
                mach_true_list = _round_list(mach_true_np, 4)
                mach_err_list = _round_list(mach_err_np, 4)
                mach_rmse_panel = float(np.sqrt(np.sum(wn * (mach_panel_np - mach_true_np) ** 2)))
                mach_rmse_head = float(np.sqrt(np.sum(wn * mach_err_np ** 2)))

    # Local mesh-independent drag traction density f_D = (-Cp * n + Cf) . e_D.
    cf_true_for_cd = cf_true_t if has_cf_true else np.zeros_like(cf_head_np)
    cf_panel_for_cd = cf_base_np if has_cf_true else np.zeros_like(cf_base_np)
    cf_head_for_cd = cf_head_np if has_cf_true else np.zeros_like(cf_head_np)
    cd_dens_panel = (-cp_panel[:, None] * normals + cf_panel_for_cd) @ e_d
    cd_dens_head = (-cp_head[:, None] * normals + cf_head_for_cd) @ e_d
    cd_dens_true_list = None
    cd_dens_err_list = None
    cd_dens_rmse_panel = None
    cd_dens_rmse_head = None
    if has_cp_true and cp_true is not None:
        cd_dens_true = (-cp_true[:, None] * normals + cf_true_for_cd) @ e_d
        cd_dens_err = cd_dens_head - cd_dens_true
        cd_dens_true_list = _round_list(cd_dens_true, 5)
        cd_dens_err_list = _round_list(cd_dens_err, 5)
        cd_dens_rmse_panel = float(np.sqrt(np.sum(wn * (cd_dens_panel - cd_dens_true) ** 2)))
        cd_dens_rmse_head = float(np.sqrt(np.sum(wn * cd_dens_err ** 2)))

    # Sparse pressure taps RMSE & 3D tap markers (OptiWing3D / MF-VortexNet / PROWIM).
    t_mask = batch["targets"]["tap_mask"][0].to(torch.bool)
    n_taps = int(t_mask.sum().item())
    tap_rmse_panel = None
    tap_rmse_head = None
    taps_3d = None
    if n_taps > 0:
        suite = VirtualSensorSuite()
        tp_panel_all = suite.sample_taps(out["cp_panel"], batch["targets"]["tap_face_idx"], batch["targets"]["tap_weights"])[0]
        tp_sat_all = suite.sample_taps(out.get("cp_panel_base", out["cp_panel"]), batch["targets"]["tap_face_idx"], batch["targets"]["tap_weights"])[0]
        tp_head_all = suite.sample_taps(out["cp"], batch["targets"]["tap_face_idx"], batch["targets"]["tap_weights"])[0]
        tp_tgt_all = batch["targets"]["tap_cp"][0]
        tap_rmse_panel = float(torch.sqrt((tp_panel_all[t_mask] - tp_tgt_all[t_mask]).square().mean()).item())
        tap_rmse_head = float(torch.sqrt((tp_head_all[t_mask] - tp_tgt_all[t_mask]).square().mean()).item())

        valid_m = np.where(t_mask.detach().cpu().numpy())[0]
        t_idx_np = np.clip(batch["targets"]["tap_face_idx"][0, valid_m].detach().cpu().numpy(), 0, n_f - 1)
        t_w_np = batch["targets"]["tap_weights"][0, valid_m].detach().cpu().numpy().astype(np.float64)
        t_xyz = (f_centers[t_idx_np] * t_w_np[:, :, None]).sum(axis=1)
        tp_p = tp_panel_all[t_mask]
        tp_s = tp_sat_all[t_mask]
        tp_h = tp_head_all[t_mask]
        tp_t = tp_tgt_all[t_mask]
        tp_e = tp_h - tp_t
        taps_3d = {
            "xyz": [[round(float(v), 5) for v in row] for row in t_xyz],
            "cp_panel": _round_list(tp_p.detach().cpu().numpy(), 5),
            "cp_true": _round_list(tp_t.detach().cpu().numpy(), 5),
            "cp_head": _round_list(tp_h.detach().cpu().numpy(), 5),
            "cp_err": _round_list(tp_e.detach().cpu().numpy(), 5),
            "delta_panel": _round_list((tp_s - tp_p).detach().cpu().numpy(), 5),
            "delta_true": _round_list((tp_t - tp_s).detach().cpu().numpy(), 5),
            "delta_head": _round_list((tp_h - tp_s).detach().cpu().numpy(), 5),
            "delta_err": _round_list(tp_e.detach().cpu().numpy(), 5),
        }
        if has_mach_loc:
            with torch.no_grad():
                mp_t = local_isentropic_mach(tp_s.unsqueeze(0), batch["mach"])[0].detach().cpu().numpy()
                mt_t = local_isentropic_mach(tp_t.unsqueeze(0), batch["mach"])[0].detach().cpu().numpy()
                mh_t = local_isentropic_mach(tp_h.unsqueeze(0), batch["mach"])[0].detach().cpu().numpy()
            taps_3d["mach_panel"] = _round_list(mp_t, 4)
            taps_3d["mach_true"] = _round_list(mt_t, 4)
            taps_3d["mach_head"] = _round_list(mh_t, 4)
            taps_3d["mach_err"] = _round_list(mh_t - mt_t, 4)

    guards = out.get("guards") or {}
    ood_warn = bool(guards["ood_warning"][0].item()) if "ood_warning" in guards else None
    shock_warn = bool(guards["shock_onset_warning"][0].item()) if "shock_onset_warning" in guards else None
    risk_warn = bool(guards["risk_warning"][0].item()) if "risk_warning" in guards else None
    comb_warn = bool(guards["combined_guard_warning"][0].item()) if "combined_guard_warning" in guards else None
    confidence = float(guards["confidence"][0].item()) if "confidence" in guards else None
    max_local_mach = float(guards["max_local_mach"][0].item()) if "max_local_mach" in guards else None
    pred_cd_err_cts = float(guards["pred_cd_err_counts"][0].item()) if "pred_cd_err_counts" in guards else None

    try:
        ckpt_rel = str(ckpt_path.relative_to(repo_root)).replace("\\", "/")
    except ValueError:
        ckpt_rel = str(ckpt_path).replace("\\", "/")

    ds_name = str(rec.get("dataset", args.dataset))
    payload = {
        "schema": "dpanel_web_dataset_case_v1",
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "inference_ms": round(inf_ms, 2),
        "case_info": {
            "dataset": ds_name,
            "geom_name": str(rec.get("geom_name", "")),
            "case_name": str(rec.get("case_name", "")),
            "split_label": split_label,
            "fold": fold_idx,
            "alpha_deg": float(rec["alpha_deg"]),
            "mach": float(rec["mach"]),
            "reynolds": float(rec["reynolds"]),
            "n_vertices": int(len(xyz)),
            "n_faces": int(n_f),
            "n_taps": n_taps,
            "has_surface_cp": has_cp_true,
            "has_surface_cf": has_cf_true,
            "free_wake_status": str(rec.get("free_wake_status", "")),
        },
        "model_info": {
            "ckpt_rel": ckpt_rel,
            "feature_version": str(ckpt.get("model_config", {}).get("feature_version", "v2")),
            "backbone": str(ckpt.get("model_config", {}).get("backbone", "hybrid_k3")),
            "cv_mode": str(ckpt.get("cv_mode", "")),
            "cv_fold": ckpt.get("cv_fold"),
            "best_epoch": ckpt.get("best_epoch"),
            "is_oof": bool(is_oof and ckpt.get("cv_fold") == fold_idx),
        },
        "mesh": {
            "coordinates": [[round(float(v), 5) for v in row] for row in xyz],
            "faces": faces.tolist(),
            "reference_area": float(rec.get("ref_area", 1.0)),
            "reference_chord": float(rec.get("ref_chord", 1.0)),
            "reference_point": [float(v) for v in rec.get("ref_point", (0.0, 0.0, 0.0))],
            "mirror": False,
        },
        "fields": {
            "cp": _round_list(cp_panel, 5),
            "cp_rans_head": _round_list(cp_head, 5),
            "cp_delta_panel": _round_list(cp_delta_panel, 5),
            "cp_delta": _round_list(cp_delta_head, 5),
            "cp_delta_true": cp_delta_true_list,
            "cp_delta_err": cp_delta_err_list,
            "cp_rans_true": cp_true_list,
            "cp_err_head": cp_err_head_list,
            "cf_panel": _round_list(cf_panel_mag, 6),
            "cf_head": _round_list(cf_head_mag, 6),
            "cf_true": cf_true_mag_list,
            "cf_err_head": cf_err_head_list,
            "cf_stream_panel": _round_list(cf_stream_panel, 6),
            "cf_stream_head": _round_list(cf_stream_head, 6),
            "cf_stream_true": cf_stream_true_list,
            "cf_stream_err": cf_stream_err_list,
            "mach_panel": mach_panel_list,
            "mach_head": mach_head_list,
            "mach_true": mach_true_list,
            "mach_err": mach_err_list,
            "cd_dens_panel": _round_list(cd_dens_panel, 5),
            "cd_dens_head": _round_list(cd_dens_head, 5),
            "cd_dens_true": cd_dens_true_list,
            "cd_dens_err": cd_dens_err_list,
            "taps_3d": taps_3d,
        },
        "loads": {
            "panel_inviscid": {
                "CL": _opt_float(float(panel_inv_loads["CL"][0].item())),
                "CD": _opt_float(float(panel_inv_loads["CD"][0].item())),
                "CM_y": _opt_float(float(panel_inv_loads["CM_y"][0].item())),
            },
            "panel_baseline": {
                "CL": _opt_float(float(base_loads["CL"][0].item())),
                "CD": _opt_float(float(base_loads["CD"][0].item())),
                "CD_pressure": _opt_float(float(base_loads["CD_pressure"][0].item())),
                "CD_friction": _opt_float(float(base_loads["CD_friction"][0].item())),
                "CM_y": _opt_float(float(base_loads["CM_y"][0].item())),
            },
            "rans_head": {
                "CL": _opt_float(float(out["CL"][0].item())),
                "CD": _opt_float(float(out["CD"][0].item())),
                "CD_pressure": _opt_float(float(out["CD_pressure"][0].item())),
                "CD_friction": _opt_float(float(out["CD_friction"][0].item())),
                "CM_y": _opt_float(float(out["CM_y"][0].item())),
            },
            "rans_true": {
                "CL": _opt_float(float(loads_tgt_t[0])) if int_mask[0] else None,
                "CD": _opt_float(float(loads_tgt_t[1])) if int_mask[1] else None,
                "CM_y": _opt_float(float(loads_tgt_t[2])) if int_mask[2] else None,
            },
        },
        "metrics": {
            "cp_rmse_panel": _opt_float(cp_rmse_panel, 5),
            "cp_rmse_head": _opt_float(cp_rmse_head, 5),
            "cp_p95_err": _opt_float(cp_p95_err, 5),
            "cf_rmse_base": _opt_float(cf_rmse_base, 6),
            "cf_rmse_head": _opt_float(cf_rmse_head, 6),
            "cf_stream_rmse_head": _opt_float(cf_stream_rmse_head, 6),
            "mach_rmse_panel": _opt_float(mach_rmse_panel, 5),
            "mach_rmse_head": _opt_float(mach_rmse_head, 5),
            "cd_dens_rmse_panel": _opt_float(cd_dens_rmse_panel, 5),
            "cd_dens_rmse_head": _opt_float(cd_dens_rmse_head, 5),
            "tap_rmse_panel": _opt_float(tap_rmse_panel, 5),
            "tap_rmse_head": _opt_float(tap_rmse_head, 5),
            "sep_area_frac_true": _opt_float(sep_area_frac_true, 5),
            "sep_area_frac_head": _opt_float(sep_area_frac_head, 5),
        },
        "guards": {
            "ood_warning": ood_warn,
            "shock_onset_warning": shock_warn,
            "risk_warning": risk_warn,
            "combined_guard_warning": comb_warn,
            "confidence": _opt_float(confidence, 4),
            "max_local_mach": _opt_float(max_local_mach, 4),
            "pred_cd_err_counts": _opt_float(pred_cd_err_cts, 2),
            "suction_saturation": bool(ckpt.get("model_config", {}).get("suction_saturation", False)),
        },
    }
    _ = normals
    print("__JSON_START__")
    print(json.dumps(payload, separators=(",", ":")))
    print("__JSON_END__")


if __name__ == "__main__":
    main()
