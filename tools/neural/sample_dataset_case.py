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
    compute_mesh_quality_metrics,
    face_connected_components,
    face_neighbors_k3,
    integrate_surface_loads,
    load_rans_mesh_smoothing_config,
    local_isentropic_mach,
    project_surface_rans_to_panel,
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


def _ensure_half_model_record(rec: dict) -> dict:
    """Ensure any loaded shard record (including legacy full-span v2 shards) is strictly a y >= 0 half-model."""
    from scipy.spatial import cKDTree

    xyz = rec["xyz"].detach().cpu().numpy().astype(np.float64) if torch.is_tensor(rec["xyz"]) else np.asarray(rec["xyz"], dtype=np.float64)
    faces = rec["faces"].detach().cpu().numpy().astype(np.int64) if torch.is_tensor(rec["faces"]) else np.asarray(rec["faces"], dtype=np.int64)
    ctrs = xyz[faces].mean(axis=1)
    scale = max(float(np.ptp(xyz, axis=0).max()), 1e-6)
    if len(ctrs) == 0 or float(ctrs[:, 1].min()) >= -1e-4 * scale:
        return rec

    keep_f = np.flatnonzero(ctrs[:, 1] >= -1e-6 * scale)
    if len(keep_f) == 0 or len(keep_f) == len(faces):
        return rec

    f_sub = faces[keep_f]
    used_v, inv_v = np.unique(f_sub, return_inverse=True)
    xyz_h = xyz[used_v].copy()
    xyz_h[np.abs(xyz_h[:, 1]) <= 1e-5 * scale, 1] = 0.0
    faces_h = inv_v.reshape(f_sub.shape).astype(np.int64)
    nbr_h, nmask_h = face_neighbors_k3(faces_h, xyz_h)
    comp_h = face_connected_components(nbr_h, nmask_h)

    out = dict(rec)
    out["half_model"] = True
    out["xyz"] = torch.from_numpy(xyz_h.astype(np.float32))
    out["faces"] = torch.from_numpy(faces_h.astype(np.int32))
    out["neighbors"] = nbr_h.to(torch.int32)
    out["neighbor_mask"] = nmask_h.to(torch.bool)
    out["component_id"] = comp_h.to(torch.int16)
    keep_t = torch.as_tensor(keep_f, dtype=torch.long)
    for fkey in ("cp_panel", "u_e_panel", "cp_rans", "cf_rans"):
        if fkey in out and out[fkey] is not None:
            v = out[fkey]
            out[fkey] = v[keep_t] if torch.is_tensor(v) else np.asarray(v)[keep_f]
    if "load_grad_xyz" in out and out["load_grad_xyz"] is not None:
        gv = out["load_grad_xyz"]
        used_t = torch.as_tensor(used_v, dtype=torch.long)
        out["load_grad_xyz"] = gv[:, used_t] if torch.is_tensor(gv) else np.asarray(gv)[:, used_v]
    if "tap_face_idx" in out and out["tap_face_idx"] is not None:
        old_to_new = np.full(len(faces), -1, dtype=np.int64)
        old_to_new[keep_f] = np.arange(len(keep_f), dtype=np.int64)
        ctrs_h = xyz_h[faces_h].mean(axis=1)
        tree_h = cKDTree(ctrs_h)
        mir_ctrs = ctrs * np.array([1.0, -1.0, 1.0])
        neg_f = np.flatnonzero(old_to_new < 0)
        if len(neg_f) > 0:
            _, nn_h = tree_h.query(mir_ctrs[neg_f], k=1)
            old_to_new[neg_f] = nn_h
        t_raw = out["tap_face_idx"].detach().cpu().numpy() if torch.is_tensor(out["tap_face_idx"]) else np.asarray(out["tap_face_idx"])
        t_mapped = old_to_new[np.clip(t_raw, 0, len(faces) - 1)]
        out["tap_face_idx"] = torch.from_numpy(t_mapped.astype(np.int64))
    out.pop("mesh_sha16", None)
    return out


def _is_usable_rec(r: dict) -> bool:
    return bool(r.get("converged", False)) and bool(r.get("has_panel_valid", True))


def _case_summary(r: dict, *, fold_idx: int | None, split_label: str, default_ds: str) -> dict:
    return {
        "case_name": str(r.get("case_name", "")),
        "geom_name": str(r.get("geom_name", "")),
        "dataset": str(r.get("dataset", default_ds)).lower(),
        "alpha_deg": round(float(r["alpha_deg"]), 4),
        "mach": round(float(r["mach"]), 4),
        "reynolds": float(r["reynolds"]),
        "fold": fold_idx,
        "split_label": split_label,
    }


def _sort_geom_cases(cases: list[dict]) -> list[dict]:
    return sorted(
        cases,
        key=lambda x: (float(x["alpha_deg"]), float(x["mach"]), float(x["reynolds"]), str(x["case_name"])),
    )


def _parse_geom_entry(raw_g: str, fallback_ds: str) -> tuple[str, str]:
    s = str(raw_g)
    if ":" in s:
        ds_part, g_part = s.split(":", 1)
        return ds_part.lower(), g_part
    return fallback_ds.lower(), s


def _pick_case_from_manifest(
    manifest_path: Path,
    dataset: str,
    rng: random.Random,
    *,
    fold: int | None = None,
    case_name: str | None = None,
    geom_name: str | None = None,
) -> tuple[dict, int | None, str, list[dict]]:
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
            target_geom = str(chosen.get("geom_name", ""))
        elif geom_name:
            matches = [r for r in recs if str(r.get("geom_name")) == geom_name]
            if not matches:
                raise ValueError(f"PROWIM geometry not found: {geom_name}")
            target_geom = geom_name
            chosen = rng.choice(matches)
        else:
            unique_geoms = sorted({str(r.get("geom_name", "")) for r in recs})
            target_geom = rng.choice(unique_geoms)
            chosen = rng.choice([r for r in recs if str(r.get("geom_name", "")) == target_geom])
        chosen = dict(chosen)
        chosen["dataset"] = "prowim"
        geom_cases = _sort_geom_cases([
            _case_summary(r, fold_idx=None, split_label="external_zero_shot", default_ds="prowim")
            for r in recs
            if str(r.get("geom_name", "")) == target_geom
        ])
        return chosen, None, "external_zero_shot", geom_cases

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

    # Load shard index metadata only first so we can sample uniformly across geometries
    # and only deserialize the shard(s) belonging to the chosen geometry.
    shard_cache: dict[Path, list[dict]] = {}

    def _read_shard(sp: Path) -> list[dict]:
        if sp not in shard_cache:
            shard_cache[sp] = torch.load(sp, map_location="cpu", weights_only=False)
        return shard_cache[sp]

    # Index: (f_idx, f_dir, ds_key, g_name) -> list[Path]
    geom_shards: dict[tuple[int, Path, str, str], list[Path]] = {}
    fold_shards_info: list[tuple[int, Path, list[dict]]] = []
    for f_idx, f_info in cand_folds:
        f_dir = Path(f_info["dir"])
        idx_file = f_dir / "completed_cases.json"
        if not idx_file.is_file():
            continue
        idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
        shards = list(idx_data.get("shards") or [])
        fold_shards_info.append((f_idx, f_dir, shards))
        for sh in shards:
            sp = f_dir / str(sh["file"])
            if not sp.is_file():
                continue
            for raw_g in (sh.get("geoms") or []):
                g_ds, g_name = _parse_geom_entry(raw_g, ds_low if ds_low not in ("all", "") else "")
                if ds_low not in ("all", "") and g_ds and g_ds != ds_low:
                    continue
                if geom_name and g_name != geom_name:
                    continue
                geom_shards.setdefault((f_idx, f_dir, g_ds, g_name), []).append(sp)

    def _collect_geom_records(f_idx: int, f_dir: Path, ds_key: str, g_name: str) -> list[dict]:
        paths = geom_shards.get((f_idx, f_dir, ds_key, g_name))
        if not paths:
            # Fallback match if shard index key omitted dataset prefix or differed in dataset label.
            matched_paths: list[Path] = []
            for (fi, fd, gd, gn), ps in geom_shards.items():
                if fi == f_idx and fd == f_dir and gn == g_name and (not ds_key or gd == ds_key or not gd):
                    matched_paths.extend(ps)
            paths = list(dict.fromkeys(matched_paths))
        if not paths:
            for fi, fd, shards in fold_shards_info:
                if fi != f_idx or fd != f_dir:
                    continue
                for sh in shards:
                    sp = fd / str(sh["file"])
                    if not sp.is_file():
                        continue
                    for raw_g in (sh.get("geoms") or []):
                        _, gn = _parse_geom_entry(raw_g, ds_key)
                        if gn == g_name:
                            paths.append(sp)
                            break
        seen_names: set[str] = set()
        out_recs: list[dict] = []
        for sp in dict.fromkeys(paths):
            for r in _read_shard(sp):
                r_ds = str(r.get("dataset", "")).lower()
                if ds_key and r_ds and r_ds != ds_key:
                    continue
                if str(r.get("geom_name", "")) != g_name:
                    continue
                if not _is_usable_rec(r):
                    continue
                cn = str(r.get("case_name", ""))
                if cn in seen_names:
                    continue
                seen_names.add(cn)
                out_recs.append(r)
        return out_recs

    if case_name:
        for f_idx, f_dir, shards in fold_shards_info:
            for sh in shards:
                if case_name not in (sh.get("case_names") or []):
                    continue
                sp = f_dir / str(sh["file"])
                if not sp.is_file():
                    continue
                for r in _read_shard(sp):
                    r_ds = str(r.get("dataset", "")).lower()
                    if ds_low not in ("all", "") and r_ds != ds_low:
                        continue
                    if str(r.get("case_name")) != case_name:
                        continue
                    if not _is_usable_rec(r):
                        raise ValueError(f"Case {case_name!r} exists but is not usable (converged/panel_valid)")
                    target_geom = str(r.get("geom_name", ""))
                    target_ds = r_ds or ds_low
                    geom_recs = _collect_geom_records(f_idx, f_dir, target_ds, target_geom)
                    if not geom_recs:
                        geom_recs = [r]
                    geom_cases = _sort_geom_cases([
                        _case_summary(gr, fold_idx=f_idx, split_label=f"fold_{f_idx}", default_ds=target_ds)
                        for gr in geom_recs
                    ])
                    return r, f_idx, f"fold_{f_idx}", geom_cases
        raise ValueError(f"Could not find case_name={case_name!r} for dataset={dataset!r}")

    cand_geoms = list(geom_shards.keys())
    rng.shuffle(cand_geoms)
    for f_idx, f_dir, ds_key, g_name in cand_geoms:
        geom_recs = _collect_geom_records(f_idx, f_dir, ds_key, g_name)
        if not geom_recs:
            continue
        chosen = rng.choice(geom_recs)
        target_ds = str(chosen.get("dataset", ds_key)).lower()
        geom_cases = _sort_geom_cases([
            _case_summary(gr, fold_idx=f_idx, split_label=f"fold_{f_idx}", default_ds=target_ds)
            for gr in geom_recs
        ])
        return chosen, f_idx, f"fold_{f_idx}", geom_cases

    raise ValueError(f"Could not find any usable case for dataset={dataset!r}, geom_name={geom_name!r}, case_name={case_name!r}")


def _round_list(arr: np.ndarray, digits: int = 5) -> list[float]:
    return [round(float(v), digits) if np.isfinite(v) else 0.0 for v in np.asarray(arr, dtype=np.float64).ravel()]


def _opt_float(val: float | None, digits: int = 6) -> float | None:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), digits)


def _project_points_idw_by_side(
    pts_src: np.ndarray,
    side_src: np.ndarray,
    cp_src: np.ndarray,
    xyz: np.ndarray,
    faces: np.ndarray,
    *,
    use_abs_y: bool = False,
    mirror_y_src: bool = False,
    k: int = 4,
) -> np.ndarray:
    """Side-aware 7-point Dunavant quadrature IDW projection onto a closed panel mesh."""
    from scipy.spatial import cKDTree
    from panel.neural.sensors import _DUNAVANT7_BARY, _DUNAVANT7_WEIGHTS

    tris = xyz[faces]
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nz = nrm[:, 2]
    q_pts = np.einsum("gb,fbi->fgi", _DUNAVANT7_BARY, tris)  # [F, 7, 3]
    n_f, n_q, _ = q_pts.shape

    if use_abs_y:
        q_flat = np.column_stack([q_pts[:, :, 0].ravel(), np.abs(q_pts[:, :, 1].ravel())])
        s_pts = np.column_stack([pts_src[:, 0], np.abs(pts_src[:, 1])])
        s_side = side_src
        s_cp = cp_src
    else:
        q_flat = q_pts.reshape(-1, 3)
        if mirror_y_src:
            pm = pts_src.copy()
            pm[:, 1] = -pm[:, 1]
            s_pts = np.vstack([pts_src, pm])
            s_side = np.concatenate([side_src, side_src])
            s_cp = np.concatenate([cp_src, cp_src])
        else:
            s_pts = pts_src
            s_side = side_src
            s_cp = cp_src

    q_all = q_flat.reshape(n_f, n_q, -1)
    cp_out = np.zeros(n_f, dtype=np.float64)
    for sign in (1, -1):
        f_mask = (nz >= 0.0) if sign > 0 else (nz < 0.0)
        s_mask = (s_side > 0) if sign > 0 else (s_side < 0)
        if not np.any(f_mask):
            continue
        if not np.any(s_mask):
            s_mask = np.ones(len(s_cp), dtype=bool)
        tree = cKDTree(s_pts[s_mask])
        kk = min(max(1, int(k)), int(s_mask.sum()))
        sub_q = q_all[f_mask].reshape(-1, q_all.shape[-1])
        d, idx = tree.query(sub_q, k=kk)
        if kk == 1:
            d = d[:, None]
            idx = idx[:, None]
        w = 1.0 / np.maximum(d * d, 1e-10)
        vals = s_cp[s_mask][idx]
        cp_q = ((w * vals).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-30)).reshape(-1, n_q)
        cp_out[f_mask] = cp_q @ _DUNAVANT7_WEIGHTS
    return cp_out


def _build_preview_payload(
    *,
    dataset: str,
    geom_name: str,
    case_name: str,
    split_label: str,
    alpha_deg: float,
    mach: float,
    reynolds: float,
    xyz: np.ndarray,
    faces: np.ndarray,
    ref_area: float,
    ref_chord: float,
    ref_point: tuple[float, float, float],
    cp_proj: np.ndarray | None,
    loads_true: tuple[float | None, float | None, float | None],
    geom_cases: list[dict],
    t0: float,
    export_mode: str = "",
) -> dict:
    mq = compute_mesh_quality_metrics(xyz, faces)
    has_cp = cp_proj is not None
    cp_list = _round_list(cp_proj, 5) if cp_proj is not None else [0.0] * len(faces)
    cp_true_list = cp_list if has_cp else None
    cl_t, cd_t, cmy_t = loads_true
    cl_f = float(cl_t) if cl_t is not None and np.isfinite(cl_t) else 0.0
    cd_f = float(cd_t) if cd_t is not None and np.isfinite(cd_t) else 0.0
    cmy_f = float(cmy_t) if cmy_t is not None and np.isfinite(cmy_t) else 0.0
    elapsed = round(time.perf_counter() - t0, 3)

    rcfg = load_rans_mesh_smoothing_config()
    sm = rcfg.surface_meshing
    return {
        "schema": "dpanel_web_dataset_case_v1",
        "elapsed_seconds": elapsed,
        "inference_ms": round(elapsed * 1000.0, 2),
        "case_info": {
            "dataset": str(dataset),
            "geom_name": str(geom_name),
            "case_name": str(case_name),
            "split_label": str(split_label),
            "fold": None,
            "alpha_deg": float(alpha_deg),
            "mach": float(mach),
            "reynolds": float(reynolds),
            "n_vertices": int(len(xyz)),
            "n_faces": int(len(faces)),
            "n_taps": 0,
            "has_surface_cp": bool(has_cp),
            "has_surface_cf": False,
            "free_wake_status": f"preview_{sm.mesher_version}",
            "preview_only": True,
            "half_model": bool(sm.half_model),
            "mesh_version": rcfg.config_version,
            "export_mode": str(export_mode),
            "mesh_quality": mq,
        },
        "geom_cases": geom_cases,
        "model_info": {
            "ckpt_rel": f"{rcfg.config_version} / {sm.mesher_version} (半模 + 平坦区曲率稀疏 + Dual-P1 投影 Cp)",
            "feature_version": f"{sm.mesher_version}_preview",
            "backbone": "preview",
            "cv_mode": "preview",
            "cv_fold": None,
            "best_epoch": 0,
            "is_oof": True,
        },
        "mesh": {
            "coordinates": [[round(float(v), 5) for v in row] for row in xyz],
            "faces": faces.tolist(),
            "reference_area": float(ref_area),
            "reference_chord": float(ref_chord),
            "reference_point": [float(v) for v in ref_point],
            "mirror": False,
            "half_model": bool(sm.half_model),
        },
        "fields": {
            "cp": cp_list,
            "cp_rans_head": None,
            "cp_delta_panel": None,
            "cp_delta": None,
            "cp_delta_true": None,
            "cp_delta_err": None,
            "cp_rans_true": cp_true_list,
            "cp_err_head": None,
            "cf_panel": None,
            "cf_head": None,
            "cf_true": None,
            "cf_err_head": None,
            "cf_stream_panel": None,
            "cf_stream_head": None,
            "cf_stream_true": None,
            "cf_stream_err": None,
            "mach_panel": None,
            "mach_head": None,
            "mach_true": None,
            "mach_err": None,
            "cd_dens_panel": None,
            "cd_dens_head": None,
            "cd_dens_true": None,
            "cd_dens_err": None,
            "taps_3d": None,
        },
        "loads": {
            "panel_inviscid": {"CL": cl_f, "CD": cd_f, "CM_y": cmy_f},
            "panel_baseline": {"CL": cl_f, "CD": cd_f, "CD_pressure": cd_f, "CD_friction": 0.0, "CM_y": cmy_f},
            "rans_head": {"CL": cl_f, "CD": cd_f, "CD_pressure": cd_f, "CD_friction": 0.0, "CM_y": cmy_f},
            "rans_true": {
                "CL": _opt_float(cl_t),
                "CD": _opt_float(cd_t),
                "CM_y": _opt_float(cmy_t),
            },
        },
        "metrics": {
            "cp_rmse_panel": None,
            "cp_rmse_head": None,
            "cp_p95_err": None,
            "cf_rmse_base": None,
            "cf_rmse_head": None,
            "cf_stream_rmse_head": None,
            "mach_rmse_panel": None,
            "mach_rmse_head": None,
            "cd_dens_rmse_panel": None,
            "cd_dens_rmse_head": None,
            "tap_rmse_panel": None,
            "tap_rmse_head": None,
            "sep_area_frac_true": None,
            "sep_area_frac_head": None,
        },
        "guards": {
            "ood_warning": None,
            "shock_onset_warning": None,
            "risk_warning": None,
            "combined_guard_warning": None,
            "confidence": None,
            "max_local_mach": None,
            "pred_cd_err_counts": None,
            "suction_saturation": False,
        },
    }


def _preview_blendednet(data_root: Path, rng: random.Random, *, geom_name: str | None, case_name: str | None, t0: float) -> dict:
    from panel.neural import load_rans_mesh_smoothing_config
    from panel.universal_mesher import slice_surface_universal
    from tools.neural.blendednet_io import load_blendednet_cases, read_blendednet_vtk

    sm = load_rans_mesh_smoothing_config().surface_meshing
    bn_ext = data_root / "blendednet" / "extracted"
    mesh_root = data_root / "blendednet" / "precomputed_v3" / f"universal_meshes_{sm.mesher_version}"
    cases_by_split = {
        sp: load_blendednet_cases(bn_ext, sp, only_existing_vtk=True)
        for sp in ("train", "test")
        if (bn_ext / sp / "case_data.dat").is_file()
    }
    by_geom: dict[tuple[str, str], list] = {}
    by_case: dict[str, tuple[str, object]] = {}
    for sp, clist in cases_by_split.items():
        for c in clist:
            by_case[c.case_name] = (sp, c)
            if c.mach < 0.78 and c.cd > 0.0:
                by_geom.setdefault((sp, c.geom_name), []).append(c)

    def _finish(sp: str, gn: str, c_pick) -> dict:
        mp = mesh_root / sp / f"{gn}.npz"
        surf = read_blendednet_vtk(c_pick.vtk_path)
        if mp.is_file():
            d = np.load(mp, allow_pickle=True)
            xyz = np.asarray(d["xyz"], dtype=np.float64)
            faces = np.asarray(d["faces"], dtype=np.int64)
            export_mode = str(d["export_mode"].item()) if "export_mode" in d else "gmsh5_universal_v7"
        else:
            xyz, faces = slice_surface_universal(
                surf["points"],
                surf["faces"],
                method=sm.engine,
                target_faces=sm.target_faces_single,
                min_half_thickness_ratio=sm.min_half_thickness_ratio,
            )
            export_mode = "gmsh5_universal_v7_live"
        cp_proj, _ = project_surface_rans_to_panel(
            surf["face_centers"], surf["face_normals"], surf["face_areas"],
            surf["face_cp"], surf["face_cf"], xyz, faces,
            src_points=surf.get("points"), src_faces=surf.get("faces"),
            src_point_cp=surf.get("cp"), src_point_cf=surf.get("cf"),
            ref_point=(0.0, 0.0, 0.0), preserve_loads=True,
        )
        glist = by_geom.get((sp, gn)) or [c_pick]
        geom_cases = _sort_geom_cases([
            {
                "case_name": str(gc.case_name),
                "geom_name": str(gc.geom_name),
                "dataset": "blendednet",
                "alpha_deg": round(float(gc.alpha_deg), 4),
                "mach": round(float(gc.mach), 4),
                "reynolds": float(gc.reynolds),
                "fold": None,
                "split_label": f"v5_{sp}",
            }
            for gc in glist
        ])
        return _build_preview_payload(
            dataset="blendednet",
            geom_name=gn,
            case_name=str(c_pick.case_name),
            split_label=f"v5_{sp}",
            alpha_deg=float(c_pick.alpha_deg),
            mach=float(c_pick.mach),
            reynolds=float(c_pick.reynolds),
            xyz=xyz,
            faces=faces,
            ref_area=1.0,
            ref_chord=1.0,
            ref_point=(0.0, 0.0, 0.0),
            cp_proj=cp_proj,
            loads_true=(float(c_pick.cl), float(c_pick.cd), float(c_pick.cmy)),
            geom_cases=geom_cases,
            t0=t0,
            export_mode=export_mode,
        )

    if case_name:
        if case_name not in by_case:
            raise ValueError(f"BlendedNet case not found: {case_name}")
        sp, c_pick = by_case[case_name]
        return _finish(sp, c_pick.geom_name, c_pick)

    if geom_name:
        matches = [(sp, gn) for (sp, gn) in by_geom if gn == geom_name]
        if not matches:
            raise ValueError(f"BlendedNet geometry not found: {geom_name}")
        sp, gn = matches[0]
        c_pick = sorted(by_geom[(sp, gn)], key=lambda c: abs(c.alpha_deg - 6.0))[0]
        return _finish(sp, gn, c_pick)

    cands = list(by_geom.keys())
    rng.shuffle(cands)
    for sp, gn in cands[:20]:
        c_list = by_geom[(sp, gn)]
        c_pick = rng.choice(c_list)
        return _finish(sp, gn, c_pick)
    raise ValueError("No valid BlendedNet v5 preview mesh found")


def _preview_double_delta(data_root: Path, rng: random.Random, *, geom_name: str | None, case_name: str | None, t0: float) -> dict:
    from tools.neural.external_adapters import (
        _load_or_extract_dd_mesh,
        double_delta_mesh_fingerprint,
        read_su2_surface_vtu,
    )

    sm = load_rans_mesh_smoothing_config().surface_meshing
    dd_root = data_root / "double_delta"
    dd_ext = dd_root / "extracted"
    mesh_root = dd_root / "precomputed_v3" / f"universal_meshes_{sm.mesher_version}"
    dd_manifest = json.loads((dd_root / "dpanel_ready" / "manifest.json").read_text(encoding="utf-8"))
    mesh_cfg, mesh_fp = double_delta_mesh_fingerprint()

    by_geom: dict[tuple[str, str], list[dict]] = {}
    by_case: dict[str, tuple[str, dict]] = {}
    for src_sp, sp_data in dd_manifest["splits"].items():
        canon_sp = "test" if src_sp == "holdout" else str(src_sp)
        dedup: dict[str, dict] = {}
        for r in sp_data["records"]:
            if str(r.get("scheme", "JST")).upper() != "JST":
                continue
            cn_key = str(r["case_name"])
            vtu_parent = Path(str(r["surface_vtu"])).parent.name
            if cn_key not in dedup:
                dedup[cn_key] = r
            else:
                prev_parent = Path(str(dedup[cn_key]["surface_vtu"])).parent.name
                if prev_parent.endswith("AOA2") and not vtu_parent.endswith("AOA2"):
                    dedup[cn_key] = r
        for r in dedup.values():
            raw_gn = str(r["geom_name"])
            full_cn = f"dd_{canon_sp}_{r['case_name']}"
            full_gn = f"dd_{raw_gn}"
            item = dict(r, _full_cn=full_cn, _full_gn=full_gn, _raw_gn=raw_gn, _sp=canon_sp)
            by_geom.setdefault((canon_sp, full_gn), []).append(item)
            by_case[full_cn] = (canon_sp, item)

    def _finish(sp: str, gn: str, r: dict) -> dict:
        mp = mesh_root / sp / f"{r['_raw_gn']}.npz"
        vtu_path = dd_ext / str(r["surface_vtu"])
        bw2 = float(r.get("design_vars", {}).get("BW2", 0.35))
        xyz, faces = _load_or_extract_dd_mesh(
            mp,
            vtu_path,
            bw2,
            mesh_fp=mesh_fp,
            target_faces=int(mesh_cfg["target_faces"]),
            min_half_thickness_ratio=float(mesh_cfg["min_half_thickness_ratio"]),
        )
        ref_pt = tuple(float(v) for v in r["ref_point"])
        surf = read_su2_surface_vtu(vtu_path)
        cp_proj, _ = project_surface_rans_to_panel(
            surf["face_centers"], surf["face_normals"], surf["face_areas"],
            surf["face_cp"], surf["face_cf"], xyz, faces,
            src_points=surf.get("points"), src_faces=surf.get("faces"),
            src_point_cp=surf.get("cp"), src_point_cf=surf.get("cf"),
            ref_point=ref_pt, preserve_loads=True,
        )
        lr = r["loads_rans"]
        glist = by_geom[(sp, gn)]
        geom_cases = _sort_geom_cases([
            {
                "case_name": str(gr["_full_cn"]),
                "geom_name": str(gr["_full_gn"]),
                "dataset": "double_delta",
                "alpha_deg": round(float(gr["alpha_deg"]), 4),
                "mach": round(float(gr["mach"]), 4),
                "reynolds": float(gr["reynolds"]),
                "fold": None,
                "split_label": f"v5_{sp}",
            }
            for gr in glist
        ])
        return _build_preview_payload(
            dataset="double_delta",
            geom_name=gn,
            case_name=str(r["_full_cn"]),
            split_label=f"v5_{sp}",
            alpha_deg=float(r["alpha_deg"]),
            mach=float(r["mach"]),
            reynolds=float(r["reynolds"]),
            xyz=xyz,
            faces=faces,
            ref_area=float(r["ref_area"]),
            ref_chord=float(r["ref_chord"]),
            ref_point=ref_pt,
            cp_proj=cp_proj,
            loads_true=(float(lr["CL"]), float(lr["CD"]), float(lr["CMy"])),
            geom_cases=geom_cases,
            t0=t0,
            export_mode="vtu_gmsh5_universal_v7",
        )

    if case_name:
        if case_name not in by_case:
            raise ValueError(f"Double-Delta case not found: {case_name}")
        sp, r = by_case[case_name]
        return _finish(sp, r["_full_gn"], r)
    if geom_name:
        matches = [(sp, gn) for (sp, gn) in by_geom if gn == geom_name or gn == f"dd_{geom_name}"]
        if not matches:
            raise ValueError(f"Double-Delta geometry not found: {geom_name}")
        sp, gn = matches[0]
        return _finish(sp, gn, rng.choice(by_geom[(sp, gn)]))
    sp, gn = rng.choice(list(by_geom.keys()))
    return _finish(sp, gn, rng.choice(by_geom[(sp, gn)]))


def _preview_optiwing3d(data_root: Path, rng: random.Random, *, geom_name: str | None, case_name: str | None, t0: float) -> dict:
    from tools.neural.external_adapters import _build_optiwing3d_mesh, _optiwing3d_tap_arrays, _stable_bytes_hash16

    ow_dir = data_root / "optiwing3d" / "dpanel_ready"
    split_files = (("train", "train_subsonic_m070.npz"), ("val", "validation_subsonic_m070.npz"), ("test", "test_subsonic_m070.npz"))
    loaded: dict[str, dict] = {}
    entries: list[tuple[str, int, str, str, float, float, float]] = []
    for sp, fn in split_files:
        p = ow_dir / fn
        if not p.is_file():
            continue
        npz = np.load(p, allow_pickle=True)
        d = {k: np.asarray(npz[k]) for k in (
            "coords", "coef_pressure", "span_stations", "case_num", "slice_num",
            "mach", "alpha_deg", "reynolds", "cl_val", "cd_val_raw", "max_local_mach",
        )}
        loaded[sp] = d
        for i in range(len(d["case_num"])):
            if float(d["max_local_mach"][i]) >= 0.95:
                continue
            cn_i = int(d["case_num"][i])
            sn_i = int(d["slice_num"][i])
            c_hash = _stable_bytes_hash16(d["coords"][i].astype(np.float32).tobytes())
            gn = f"ow3d_c{cn_i:04d}_s{sn_i:03d}_{c_hash[:6]}"
            cn = f"ow3d_{sp}_c{cn_i:04d}_s{sn_i:03d}_r{i:04d}"
            entries.append((sp, i, gn, cn, float(d["alpha_deg"][i]), float(d["mach"][i]), float(d["reynolds"][i])))

    if not entries:
        raise ValueError("No subsonic OptiWing3D preview cases found")

    if case_name:
        hits = [e for e in entries if e[3] == case_name]
        if not hits:
            raise ValueError(f"OptiWing3D case not found: {case_name}")
        sp, idx, gn, cn, alpha, mach, reyn = hits[0]
    elif geom_name:
        hits = [e for e in entries if e[2] == geom_name]
        if not hits:
            raise ValueError(f"OptiWing3D geometry not found: {geom_name}")
        sp, idx, gn, cn, alpha, mach, reyn = rng.choice(hits)
    else:
        sp, idx, gn, cn, alpha, mach, reyn = rng.choice(entries)

    d = loaded[sp]
    co = d["coords"][idx]
    ys = d["span_stations"][idx]
    cp_raw = d["coef_pressure"][idx]
    xyz, faces = _build_optiwing3d_mesh(co, ys)
    t_pts, t_side, t_cp = _optiwing3d_tap_arrays(co, ys, cp_raw, stride=1)
    is_half_ow = bool(float(xyz[:, 1].min()) >= -1e-4)
    cp_proj = _project_points_idw_by_side(t_pts, t_side, t_cp, xyz, faces, mirror_y_src=(not is_half_ow), k=4)
    cl_t = float(d["cl_val"][idx])
    cd_t = float(d["cd_val_raw"][idx]) * 0.01
    same_g = [e for e in entries if e[2] == gn]
    geom_cases = _sort_geom_cases([
        {
            "case_name": e[3],
            "geom_name": e[2],
            "dataset": "optiwing3d",
            "alpha_deg": round(e[4], 4),
            "mach": round(e[5], 4),
            "reynolds": e[6],
            "fold": None,
            "split_label": f"v4_{e[0]}",
        }
        for e in same_g
    ])
    return _build_preview_payload(
        dataset="optiwing3d",
        geom_name=gn,
        case_name=cn,
        split_label=f"v4_{sp}",
        alpha_deg=alpha,
        mach=mach,
        reynolds=reyn,
        xyz=xyz,
        faces=faces,
        ref_area=5.0,
        ref_chord=1.0,
        ref_point=(0.25, 0.0, 0.0),
        cp_proj=cp_proj,
        loads_true=(cl_t, cd_t, None),
        geom_cases=geom_cases,
        t0=t0,
        export_mode="optiwing3d_gmsh5_universal_v7",
    )


def _preview_mf_vortexnet(data_root: Path, rng: random.Random, *, geom_name: str | None, case_name: str | None, t0: float) -> dict:
    from tools.neural.external_adapters import _build_delta_wing_mesh, _mf_vortexnet_pkl_meta

    mfv_root = data_root / "mf_vortexnet"
    ready_dir = mfv_root / "dpanel_ready"
    manifest = json.loads((ready_dir / "manifest.json").read_text(encoding="utf-8"))
    pkl_meta = _mf_vortexnet_pkl_meta(mfv_root)

    all_geoms: list[tuple[str, dict]] = []
    for sp in ("train", "val"):
        for entry in manifest["splits"].get(sp, []):
            all_geoms.append((sp, entry))

    chosen_sp = chosen_entry = None
    chosen_idx = None
    if case_name:
        for sp, entry in all_geoms:
            gid = str(entry["geom_id"])
            prefix = f"mfv_{sp}_{gid}_c"
            if case_name.startswith(prefix):
                chosen_sp, chosen_entry = sp, entry
                chosen_idx = int(case_name[len(prefix):])
                break
        if chosen_entry is None:
            raise ValueError(f"MF-VortexNet case not found: {case_name}")
    elif geom_name:
        for sp, entry in all_geoms:
            gid = str(entry["geom_id"])
            if geom_name in (gid, f"mfv_{gid}"):
                chosen_sp, chosen_entry = sp, entry
                break
        if chosen_entry is None:
            raise ValueError(f"MF-VortexNet geometry not found: {geom_name}")
    else:
        chosen_sp, chosen_entry = rng.choice(all_geoms)

    gid = str(chosen_entry["geom_id"])
    sw = int(chosen_entry["sweep_deg"])
    naca = str(chosen_entry["naca"])
    gm = pkl_meta[(chosen_sp, gid)]
    d = np.load(ready_dir / str(chosen_entry["file"]), allow_pickle=True)
    xc = np.asarray(d["xc"], dtype=np.float64)
    yc = np.asarray(d["yc"], dtype=np.float64)
    alphas = np.asarray(d["alpha_deg"], dtype=np.float64)
    machs = np.asarray(d["mach"], dtype=np.float64)
    reynolds = np.asarray(d["reynolds"], dtype=np.float64)
    loads_cfd = np.asarray(d["loads_cfd"], dtype=np.float64)
    cp_u = np.asarray(d["cp_upper"], dtype=np.float64)
    cp_l = np.asarray(d["cp_lower"], dtype=np.float64)

    if chosen_idx is None:
        # Prefer moderate/high-alpha vortex cases when sampling if available
        chosen_idx = int(rng.randrange(len(alphas)))
    i = max(0, min(int(chosen_idx), len(alphas) - 1))

    xyz, faces = _build_delta_wing_mesh(sw, naca, gm["c_root"], gm["b_half"])
    xy = np.column_stack([xc, np.abs(yc)])
    pts_src = np.vstack([xy, xy])
    side_src = np.concatenate([np.ones(len(xy), dtype=np.int64), -np.ones(len(xy), dtype=np.int64)])
    cp_src = np.concatenate([cp_u[i], cp_l[i]])
    cp_proj = _project_points_idw_by_side(pts_src, side_src, cp_src, xyz, faces, use_abs_y=True, k=4)

    gname = f"mfv_{gid}"
    cname = f"mfv_{chosen_sp}_{gid}_c{i:03d}"
    geom_cases = _sort_geom_cases([
        {
            "case_name": f"mfv_{chosen_sp}_{gid}_c{j:03d}",
            "geom_name": gname,
            "dataset": "mf_vortexnet",
            "alpha_deg": round(float(alphas[j]), 4),
            "mach": round(float(machs[j]), 4),
            "reynolds": float(reynolds[j]),
            "fold": None,
            "split_label": f"v4_{chosen_sp}",
        }
        for j in range(len(alphas))
    ])
    return _build_preview_payload(
        dataset="mf_vortexnet",
        geom_name=gname,
        case_name=cname,
        split_label=f"v4_{chosen_sp}",
        alpha_deg=float(alphas[i]),
        mach=float(machs[i]),
        reynolds=float(reynolds[i]),
        xyz=xyz,
        faces=faces,
        ref_area=float(gm["s_full"]),
        ref_chord=float(gm["c_ref"]),
        ref_point=(float(gm["xbar"]), 0.0, 0.0),
        cp_proj=cp_proj,
        loads_true=(float(loads_cfd[i, 0]), float(loads_cfd[i, 1]), float(loads_cfd[i, 2])),
        geom_cases=geom_cases,
        t0=t0,
        export_mode="mf_vortexnet_gmsh5_universal_v7",
    )


def _preview_prowim(data_root: Path, rng: random.Random, *, geom_name: str | None, case_name: str | None, t0: float) -> dict:
    from tools.neural.external_adapters import _build_prowim_wing_mesh

    manifest = json.loads((data_root / "wind_tunnel" / "tud_prowim_camb" / "clean_wing_manifest.json").read_text(encoding="utf-8"))
    by_geom: dict[str, list[dict]] = {}
    by_case: dict[str, dict] = {}
    for _, cfg in sorted(manifest["configs"].items()):
        layout = str(cfg["layout"])
        sp = "train" if layout == "conventional" else "val"
        gn = f"prowim_model2_{layout}"
        for idx, pt in enumerate(cfg["prop_off_polar"]):
            cn = f"prowim_{sp}_{layout}_re{int(cfg['re_d'])//1000}k_p{idx:02d}"
            item = {
                "case_name": cn,
                "geom_name": gn,
                "sp": sp,
                "chord": float(cfg["chord"]),
                "semi_span": float(cfg["semi_span"]),
                "mach": float(cfg["mach_approx"]),
                "reynolds": float(cfg["re_chord_approx"]),
                "alpha_deg": float(pt["alpha_deg"]),
                "CL": float(pt["CL"]),
                "CD": float(pt["CD"]),
            }
            by_geom.setdefault(gn, []).append(item)
            by_case[cn] = item

    if case_name:
        if case_name not in by_case:
            raise ValueError(f"PROWIM case not found: {case_name}")
        item = by_case[case_name]
    elif geom_name:
        if geom_name not in by_geom:
            raise ValueError(f"PROWIM geometry not found: {geom_name}")
        item = rng.choice(by_geom[geom_name])
    else:
        gn = rng.choice(sorted(by_geom.keys()))
        item = rng.choice(by_geom[gn])

    gn = item["geom_name"]
    chord = item["chord"]
    semi_span = item["semi_span"]
    xyz, faces = _build_prowim_wing_mesh(semi_span, chord)
    geom_cases = _sort_geom_cases([
        {
            "case_name": x["case_name"],
            "geom_name": x["geom_name"],
            "dataset": "prowim",
            "alpha_deg": round(x["alpha_deg"], 4),
            "mach": round(x["mach"], 4),
            "reynolds": x["reynolds"],
            "fold": None,
            "split_label": f"v4_{x['sp']}",
        }
        for x in by_geom[gn]
    ])
    return _build_preview_payload(
        dataset="prowim",
        geom_name=gn,
        case_name=item["case_name"],
        split_label=f"v4_{item['sp']}",
        alpha_deg=item["alpha_deg"],
        mach=item["mach"],
        reynolds=item["reynolds"],
        xyz=xyz,
        faces=faces,
        ref_area=2.0 * semi_span * chord,
        ref_chord=chord,
        ref_point=(0.25 * chord, 0.0, 0.0),
        cp_proj=None,
        loads_true=(item["CL"], item["CD"], None),
        geom_cases=geom_cases,
        t0=t0,
        export_mode="prowim_gmsh5_universal_v7",
    )


def _run_preview_v4(args, rng: random.Random, repo_root: Path, t0: float) -> dict:
    data_root = Path(args.data_root)
    if not data_root.is_absolute():
        data_root = repo_root / data_root
    ds_low = str(args.dataset).strip().lower()
    gn = args.geom_name.strip() or None
    cn = args.case_name.strip() or None
    if ds_low in ("all", ""):
        probe = cn or gn or ""
        if probe.startswith("dd_"):
            ds_low = "double_delta"
        elif probe.startswith("ow3d_"):
            ds_low = "optiwing3d"
        elif probe.startswith("mfv_"):
            ds_low = "mf_vortexnet"
        elif probe.startswith("prowim_"):
            ds_low = "prowim"
        elif probe:
            ds_low = "blendednet"
        else:
            ds_low = rng.choice(["blendednet", "double_delta", "optiwing3d", "mf_vortexnet"])

    if ds_low == "blendednet":
        return _preview_blendednet(data_root, rng, geom_name=gn, case_name=cn, t0=t0)
    if ds_low == "double_delta":
        return _preview_double_delta(data_root, rng, geom_name=gn, case_name=cn, t0=t0)
    if ds_low == "optiwing3d":
        return _preview_optiwing3d(data_root, rng, geom_name=gn, case_name=cn, t0=t0)
    if ds_low == "mf_vortexnet":
        return _preview_mf_vortexnet(data_root, rng, geom_name=gn, case_name=cn, t0=t0)
    if ds_low == "prowim":
        return _preview_prowim(data_root, rng, geom_name=gn, case_name=cn, t0=t0)
    raise ValueError(f"Unsupported dataset for preview_v4: {args.dataset!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample one dataset case and run latest RANS head on CPU.")
    parser.add_argument("--dataset", type=str, required=True, help="blendednet|double_delta|optiwing3d|mf_vortexnet|prowim|all")
    parser.add_argument("--mode", choices=("preview_v4", "preview_v5", "full"), default="preview_v4", help="preview_v4/v5: fast native loft_mesh v5 + 7pt quadrature RANS projected Cp only")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--manifest", type=str, default=str(DEFAULT_MANIFEST))
    parser.add_argument("--models-root", type=str, default=str(DEFAULT_MODELS_ROOT))
    parser.add_argument("--ckpt", type=str, default="", help="Optional explicit RANS head checkpoint path")
    parser.add_argument("--fold", type=int, default=-1, help="Optional fold filter (-1=any)")
    parser.add_argument("--geom-name", type=str, default="", help="Optional exact geometry name")
    parser.add_argument("--case-name", type=str, default="", help="Optional exact case name")
    parser.add_argument("--seed", type=int, default=-1, help="Optional RNG seed (-1=system random)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.SystemRandom() if args.seed < 0 else random.Random(int(args.seed))
    repo_root = Path(__file__).resolve().parents[2]
    if args.mode in ("preview_v4", "preview_v5"):
        payload = _run_preview_v4(args, rng, repo_root, t0)
        print("__JSON_START__")
        print(json.dumps(payload, separators=(",", ":")))
        print("__JSON_END__")
        return
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = repo_root / manifest_path
    models_root = Path(args.models_root)
    if not models_root.is_absolute():
        models_root = repo_root / models_root

    rec, fold_idx, split_label, geom_cases = _pick_case_from_manifest(
        manifest_path,
        args.dataset,
        rng,
        fold=(None if args.fold < 0 else int(args.fold)),
        case_name=(args.case_name.strip() or None),
        geom_name=(args.geom_name.strip() or None),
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

    rec = _ensure_half_model_record(rec)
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
        "geom_cases": geom_cases,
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
