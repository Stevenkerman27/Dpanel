"""160-case multi-dataset Option A Track 1 overfit cohort, DPanel-vs-RANS bias audit, and dual-model overfit check.

Builds a deterministic, zero-cherry-picking 160-case cohort across all 7 external datasets:
  - ``cocoanet``    : 100 cases (25 aircraft x 4 flight conditions spanning AoA & local Mach < 0.98)
  - ``blendednet``  :  10 cases (5 BWB geometries x 2 flight conditions)
  - ``double_delta``:  10 cases (5 cranked double-delta wings x 2 vortex-lift AoAs)
  - ``optiwing3d``  :  10 cases (10 3D wings stratified across Mach, local Mach < 0.98)
  - ``mf_vortexnet``:  10 cases (5 slender delta planforms x 2 AoAs)
  - ``uav_aid``     :  10 cases (5 3-section UAV wings x 2 converged AoAs)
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
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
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
    load_rans_mesh_smoothing_config,
)
from tools.neural.blendednet_io import (
    export_blendednet_loft_meshes,
    load_blendednet_cases,
    load_blendednet_geom_params,
    mesh_export_fingerprint,
    read_blendednet_vtk,
)
from tools.neural.build_track1_cv5 import (
    DATASET_RAW_SPLITS,
    FOLD_PLAN_SCHEMA,
    _cache_simple_npz_valid,
    _dd_warm_worker,
    _load_npz_mesh,
    _load_quarantine_keys,
    _load_simple_npz_mesh,
    _mv_warm_worker,
    _ow_warm_worker,
    _params_sha16,
    _read_mesh_failures,
    _save_fold_mesh_failures,
    _save_simple_npz_atomic,
    _write_unified_manifest,
)
from tools.neural.cocoanet_io import (
    _flow as _cocoa_flow,
    build_cocoanet_specs,
    case_name as _cocoa_case_name,
    read_cocoanet_catalog,
)
from tools.neural.contour_preview_mesh import from_geometry
from tools.neural.external_adapters import (
    OPTIWING3D_CAD_HALF_SPAN,
    _build_prowim_wing_mesh,
    _mf_vortexnet_pkl_meta,
    build_double_delta_specs,
    build_mf_vortexnet_specs,
    build_optiwing3d_specs,
    build_prowim_specs,
    double_delta_mesh_fingerprint,
    double_delta_unique_rows,
)
from tools.neural.mesh_cache import current_meshing_cache_fingerprint, dataset_mesh_cache_dir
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
from tools.neural.raw_dataset_preview import _uav_geometry, _uav_span_stations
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

ALL_SEVEN_DATASETS = (
    "cocoanet",
    "blendednet",
    "double_delta",
    "optiwing3d",
    "mf_vortexnet",
    "uav_aid",
    "prowim",
)


def _quantile_indices(n: int, k: int) -> list[int]:
    if k <= 0 or n <= 0:
        return []
    if n <= k:
        return list(range(n))
    if k == 1:
        return [n // 2]
    chosen: list[int] = []
    used: set[int] = set()
    for i in range(k):
        idx = int(round(i * (n - 1) / (k - 1)))
        if idx in used:
            for delta in range(1, n):
                for cand in (idx + delta, idx - delta):
                    if 0 <= cand < n and cand not in used:
                        idx = cand
                        break
                if idx not in used:
                    break
        used.add(idx)
        chosen.append(idx)
    return sorted(chosen)


def _load_uav_subset_airfoils(uav_root: Path, wanted_wids: set[int] | None = None) -> dict[int, np.ndarray]:
    path = uav_root / "uav_aid_1000_wing_airfoils.csv"
    raw: dict[int, dict[int, list[tuple[float, float]]]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 4:
                continue
            wid = int(row[0])
            if wanted_wids is not None and wid not in wanted_wids:
                continue
            aid = int(row[1])
            if aid not in (1, 2, 3):
                continue
            raw.setdefault(wid, {1: [], 2: [], 3: []})[aid].append((float(row[2]), float(row[3])))
    foil_map: dict[int, np.ndarray] = {}
    for wid, parts in raw.items():
        if all(len(parts[i]) == 401 for i in (1, 2, 3)):
            arr = np.asarray([parts[i] for i in (1, 2, 3)], dtype=np.float64)
            if np.isfinite(arr).all():
                foil_map[wid] = arr
    return foil_map


def _uav_valid_Wing_IDs(uav_root: Path) -> set[int]:
    path = uav_root / "uav_aid_1000_wing_airfoils.csv"
    counts: dict[tuple[int, int], int] = defaultdict(int)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) >= 4:
                counts[(int(row[0]), int(row[1]))] += 1
    wids = {wid for (wid, _) in counts}
    return {wid for wid in wids if all(counts.get((wid, i), 0) == 401 for i in (1, 2, 3))}


def _uav_warm_worker(task: tuple[str, str, dict, str, str]) -> tuple[str, str, str | None]:
    cache_p, uav_root_s, row_dict, meshing_fp, geom_name = task
    cp = Path(cache_p)
    if _cache_simple_npz_valid(cp, meshing_fp):
        return geom_name, "raw", None
    try:
        uav_root = Path(uav_root_s)
        wid = int(row_dict["Wing_ID"])
        foils = _load_uav_subset_airfoils(uav_root, {wid})
        cache_obj = {"uav_foils_map": ((uav_root / "uav_aid_1000_wing_airfoils.csv", (uav_root / "uav_aid_1000_wing_airfoils.csv").stat().st_mtime_ns), foils)}
        geom3d = _uav_geometry(uav_root, row_dict, cache_obj)
        xyz, faces = from_geometry(geom3d)
        _save_simple_npz_atomic(cp, xyz, faces, meshing_fp)
        return geom_name, "raw", None
    except Exception as exc:
        return geom_name, "raw", repr(exc)


def _pw_warm_worker(task: tuple[str, float, float, str, str]) -> tuple[str, str, str | None]:
    cache_p, semi_span, chord, meshing_fp, geom_name = task
    cp = Path(cache_p)
    if _cache_simple_npz_valid(cp, meshing_fp):
        return geom_name, "all", None
    try:
        xyz, faces = _build_prowim_wing_mesh(float(semi_span), float(chord))
        _save_simple_npz_atomic(cp, xyz, faces, meshing_fp)
        return geom_name, "all", None
    except Exception as exc:
        return geom_name, "all", repr(exc)


def plan_overfit_cohort(
    data_root: Path,
    out_dir: Path,
    *,
    seed: int = 42,
    cocoa_cases: int = 100,
    other_cases: int = 10,
    overwrite: bool = False,
) -> dict[str, object]:
    """Deterministically plan the 160-case multi-dataset overfit cohort without solver pre-filtering."""
    plan_path = out_dir / "fold_plan.json"
    cohort_path = out_dir / "cohort_plan.json"
    if plan_path.is_file() and cohort_path.is_file() and not overwrite:
        return json.loads(plan_path.read_text(encoding="utf-8"))

    rng = random.Random(int(seed))
    quarantine = _load_quarantine_keys(data_root)
    selected_entries: list[dict[str, object]] = []
    cohort_details: dict[str, object] = {}

    # 1. COCOANet: 25 aircraft x 4 flight conditions = 100 cases (or cocoa_cases)
    cocoa_root = data_root / "cocoanet"
    audit_path = cocoa_root / "cocoanet_full.jsonl"
    audits: dict[tuple[str, str], dict] = {}
    with audit_path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "error" not in r:
                audits[(str(r["case_id"]), str(r["run_id"]))] = r
    cocoa_by_geom: dict[str, list[tuple[float, float, dict]]] = defaultdict(list)
    for row in read_cocoanet_catalog(cocoa_root):
        if float(row["beta_deg"]) != 0.0:
            continue
        cid, rid = str(row["case_id"]), str(row["run_id"])
        aud = audits.get((cid, rid))
        if aud is None:
            continue
        try:
            mach, re_val = _cocoa_flow(
                float(row["velocity_magnitude_ms"]),
                float(row["altitude_m"]),
                float(aud["raw_mac"]),
            )
        except ValueError:
            continue
        from panel.neural import DEFAULT_SHOCK_MACH_THRESHOLD
        cn_cand = _cocoa_case_name(row)
        if ("cocoanet", cn_cand) in quarantine or ("cocoanet", f"raw:{cn_cand}") in quarantine:
            continue
        if not (0.0 <= mach < DEFAULT_SHOCK_MACH_THRESHOLD and re_val > 0.0):
            continue
        cocoa_by_geom[cid].append((float(row["alpha_deg"]), float(mach), row))

    runs_per_cocoa_geom = 4
    n_cocoa_geoms = max(1, int(cocoa_cases) // runs_per_cocoa_geom)
    eligible_cocoa = sorted(cid for cid, rows in cocoa_by_geom.items() if len(rows) >= runs_per_cocoa_geom)
    rng_cocoa = random.Random(int(seed) + 101)
    rng_cocoa.shuffle(eligible_cocoa)
    chosen_cocoa_geoms = sorted(eligible_cocoa[:n_cocoa_geoms], key=int)
    cocoa_picked = []
    for cid in chosen_cocoa_geoms:
        rows_sorted = sorted(cocoa_by_geom[cid], key=lambda x: (x[0], x[1], int(x[2]["run_id"])))
        idxs = _quantile_indices(len(rows_sorted), runs_per_cocoa_geom)
        for idx in idxs:
            a_val, m_val, r_obj = rows_sorted[idx]
            cn = _cocoa_case_name(r_obj)
            gn = f"cocoa_{cid}"
            selected_entries.append({
                "dataset": "cocoanet",
                "orig_split": "raw",
                "case_name": cn,
                "geom_name": gn,
                "geom_entity": gn,
                "alpha_deg": a_val,
                "mach": round(m_val, 5),
            })
            cocoa_picked.append(cn)
    cohort_details["cocoanet"] = {
        "eligible_geoms_ge4": len(eligible_cocoa),
        "selected_geoms": len(chosen_cocoa_geoms),
        "selected_cases": len(cocoa_picked),
    }

    # 2. BlendedNet: 5 BWB geometries x 2 flight conditions = 10 cases
    bn_ext = data_root / "blendednet" / "extracted"
    bn_by_ent: dict[str, list[tuple[str, object, str]]] = defaultdict(list)
    for sp in DATASET_RAW_SPLITS["blendednet"]:
        gp_map = load_blendednet_geom_params(bn_ext, sp)
        for c in load_blendednet_cases(bn_ext, sp, only_existing_vtk=True):
            if ("blendednet", f"{sp}:{c.case_name}") in quarantine:
                continue
            if not (float(c.mach) >= 0.0):
                continue
            g_ent = f"bn_gp_{_params_sha16(gp_map[c.geom_name])}"
            bn_by_ent[g_ent].append((sp, c, g_ent))
    elig_bn = sorted(ge for ge, rows in bn_by_ent.items() if len(rows) >= 2)
    rng_bn = random.Random(int(seed) + 202)
    rng_bn.shuffle(elig_bn)
    n_bn_g = max(1, int(other_cases) // 2)
    for ge in sorted(elig_bn[:n_bn_g]):
        rows_s = sorted(bn_by_ent[ge], key=lambda x: (float(x[1].alpha_deg), float(x[1].mach), x[1].case_name))
        for idx in _quantile_indices(len(rows_s), 2):
            sp, c, _ = rows_s[idx]
            selected_entries.append({
                "dataset": "blendednet",
                "orig_split": sp,
                "case_name": f"bn_{sp}_{c.case_name}",
                "geom_name": f"bn_{sp}_{c.geom_name}",
                "geom_entity": ge,
                "alpha_deg": float(c.alpha_deg),
                "mach": float(c.mach),
            })
    cohort_details["blendednet"] = {"eligible_geoms": len(elig_bn), "selected_cases": n_bn_g * 2}

    # 3. Double-Delta: 5 cranked double-delta geometries x 2 AoAs = 10 cases
    dd_root = data_root / "double_delta"
    dd_doc = json.loads((dd_root / "dpanel_ready" / "manifest.json").read_text(encoding="utf-8"))
    dd_by_ent: dict[str, list[tuple[str, dict, str]]] = defaultdict(list)
    for sp in DATASET_RAW_SPLITS["double_delta"]:
        src_sp = "holdout" if sp == "test" else sp
        for r in double_delta_unique_rows(dd_doc["splits"][src_sp]["records"]):
            spec_cn = f"dd_{sp}_{r['case_name']}"
            if ("double_delta", f"{sp}:{spec_cn}") in quarantine:
                continue
            if not (float(r["mach"]) >= 0.0):
                continue
            dv = {str(k): float(v) for k, v in (r.get("design_vars") or {}).items()}
            ge = f"dd_dv_{_params_sha16(dv)}" if dv else f"dd_{r['geom_name']}"
            dd_by_ent[ge].append((sp, r, spec_cn))
    elig_dd = sorted(ge for ge, rows in dd_by_ent.items() if len(rows) >= 2)
    rng_dd = random.Random(int(seed) + 303)
    rng_dd.shuffle(elig_dd)
    n_dd_g = max(1, int(other_cases) // 2)
    for ge in sorted(elig_dd[:n_dd_g]):
        rows_s = sorted(dd_by_ent[ge], key=lambda x: (float(x[1]["alpha_deg"]), x[2]))
        for idx in _quantile_indices(len(rows_s), 2):
            sp, r, spec_cn = rows_s[idx]
            selected_entries.append({
                "dataset": "double_delta",
                "orig_split": sp,
                "case_name": spec_cn,
                "geom_name": f"dd_{r['geom_name']}",
                "geom_entity": ge,
                "alpha_deg": float(r["alpha_deg"]),
                "mach": float(r["mach"]),
            })
    cohort_details["double_delta"] = {"eligible_geoms": len(elig_dd), "selected_cases": n_dd_g * 2}

    # 4. OptiWing3D: 10 distinct wings stratified across Mach (local Mach < 0.98)
    from panel.neural import DEFAULT_SHOCK_MACH_THRESHOLD as _SHOCK_M

    ow_root = data_root / "optiwing3d"
    ow_all: list[tuple[str, AeroCaseSpec, str]] = []
    for sp in DATASET_RAW_SPLITS["optiwing3d"]:
        specs_sp, _ = build_optiwing3d_specs(ow_root, sp)
        for s in specs_sp:
            if ("optiwing3d", f"{sp}:{s.case_name}") in quarantine:
                continue
            if float((s.extra_meta or {}).get("max_local_mach", 0.0)) < _SHOCK_M:
                ge = str((s.extra_meta or {}).get("geom_entity", s.geom_name))
                ow_all.append((sp, s, ge))
    ow_all.sort(key=lambda x: (float(x[1].mach), float(x[1].alpha_deg), x[1].case_name))
    used_ow_ge: set[str] = set()
    ow_cnt = 0
    for idx in _quantile_indices(len(ow_all), int(other_cases)):
        # Pick nearest unused geometry entity around quantile index
        best_j = idx
        for delta in range(len(ow_all)):
            for cand in (idx + delta, idx - delta):
                if 0 <= cand < len(ow_all) and ow_all[cand][2] not in used_ow_ge:
                    best_j = cand
                    break
            if ow_all[best_j][2] not in used_ow_ge:
                break
        sp, s, ge = ow_all[best_j]
        used_ow_ge.add(ge)
        selected_entries.append({
            "dataset": "optiwing3d",
            "orig_split": sp,
            "case_name": s.case_name,
            "geom_name": s.geom_name,
            "geom_entity": ge,
            "alpha_deg": float(s.alpha_deg),
            "mach": float(s.mach),
        })
        ow_cnt += 1
    cohort_details["optiwing3d"] = {"eligible_cases": len(ow_all), "selected_cases": ow_cnt}

    # 5. MF-VortexNet: 5 slender delta planforms x 2 AoAs = 10 cases
    mv_root = data_root / "mf_vortexnet"
    mv_by_ent: dict[str, list[tuple[str, AeroCaseSpec]]] = defaultdict(list)
    for sp in DATASET_RAW_SPLITS["mf_vortexnet"]:
        specs_sp, _ = build_mf_vortexnet_specs(mv_root, sp)
        for s in specs_sp:
            if ("mf_vortexnet", f"{sp}:{s.case_name}") in quarantine:
                continue
            if float(s.mach) >= 0.0:
                ge = str((s.extra_meta or {}).get("geom_entity", s.geom_name))
                mv_by_ent[ge].append((sp, s))
    elig_mv = sorted(ge for ge, rows in mv_by_ent.items() if len(rows) >= 2)
    rng_mv = random.Random(int(seed) + 505)
    rng_mv.shuffle(elig_mv)
    n_mv_g = max(1, int(other_cases) // 2)
    for ge in sorted(elig_mv[:n_mv_g]):
        rows_s = sorted(mv_by_ent[ge], key=lambda x: (float(x[1].alpha_deg), x[1].case_name))
        # Pick ~25% quantile (moderate AoA) and ~80% quantile (vortex-lift AoA)
        n_r = len(rows_s)
        i_lo = max(0, min(n_r - 2, int(round(0.25 * (n_r - 1)))))
        i_hi = max(i_lo + 1, min(n_r - 1, int(round(0.80 * (n_r - 1)))))
        for idx in (i_lo, i_hi):
            sp, s = rows_s[idx]
            selected_entries.append({
                "dataset": "mf_vortexnet",
                "orig_split": sp,
                "case_name": s.case_name,
                "geom_name": s.geom_name,
                "geom_entity": ge,
                "alpha_deg": float(s.alpha_deg),
                "mach": float(s.mach),
            })
    cohort_details["mf_vortexnet"] = {"eligible_geoms": len(elig_mv), "selected_cases": n_mv_g * 2}

    # 6. UAV-AID: 5 3-section UAV wings x 2 converged AoAs = 10 cases
    uav_root = data_root / "uav_aid"
    valid_wids = _uav_valid_Wing_IDs(uav_root)
    uav_by_wid: dict[int, list[dict]] = defaultdict(list)
    with (uav_root / "uav_aid_1000_wing_polars.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if str(r.get("ConvergedAoAFlag", "")).strip().lower() != "true":
                continue
            wid = int(r["Wing_ID"])
            if wid not in valid_wids:
                continue
            try:
                _uav_span_stations(r)
                ma = float(r["Ma"])
                re_v = float(r["Re"])
                cl_v = float(r["CL"])
                cd_v = float(r["CD"])
                cm_v = float(r["Cm_0"])
                aoa_v = float(r["AoA"])
            except (KeyError, ValueError):
                continue
            if not (0.0 <= ma < _SHOCK_M and re_v > 0.0 and np.isfinite([cl_v, cd_v, cm_v, aoa_v]).all()):
                continue
            uav_by_wid[wid].append(r)
    elig_uav = sorted(wid for wid, rows in uav_by_wid.items() if len(rows) >= 2)
    rng_uav = random.Random(int(seed) + 606)
    rng_uav.shuffle(elig_uav)
    n_uav_g = max(1, int(other_cases) // 2)
    for wid in sorted(elig_uav[:n_uav_g]):
        rows_s = sorted(uav_by_wid[wid], key=lambda x: float(x["AoA"]))
        for idx in _quantile_indices(len(rows_s), 2):
            r = rows_s[idx]
            gn = f"uav_{wid}"
            cn = f"uav_{wid}_a{r['AoA']}"
            selected_entries.append({
                "dataset": "uav_aid",
                "orig_split": "raw",
                "case_name": cn,
                "geom_name": gn,
                "geom_entity": gn,
                "alpha_deg": float(r["AoA"]),
                "mach": float(r["Ma"]),
            })
    cohort_details["uav_aid"] = {"eligible_geoms": len(elig_uav), "selected_cases": n_uav_g * 2}

    # 7. PROWIM: 5 conventional + 5 tip_mounted wind-tunnel polar points = 10 cases
    pw_root = data_root / "wind_tunnel" / "tud_prowim_camb"
    pw_specs_all, _ = build_prowim_specs(pw_root, "all")
    pw_by_layout: dict[str, list[AeroCaseSpec]] = defaultdict(list)
    for s in pw_specs_all:
        lay = str((s.extra_meta or {}).get("layout", "conventional"))
        pw_by_layout[lay].append(s)
    n_per_lay = max(1, int(other_cases) // 2)
    pw_cnt = 0
    for lay in ("conventional", "tip_mounted"):
        rows_s = sorted(pw_by_layout[lay], key=lambda x: (float(x.alpha_deg), float(x.reynolds), x.case_name))
        for idx in _quantile_indices(len(rows_s), n_per_lay):
            s = rows_s[idx]
            selected_entries.append({
                "dataset": "prowim",
                "orig_split": "all",
                "case_name": s.case_name,
                "geom_name": s.geom_name,
                "geom_entity": s.geom_name,
                "alpha_deg": float(s.alpha_deg),
                "mach": float(s.mach),
            })
            pw_cnt += 1
    cohort_details["prowim"] = {"eligible_cases": len(pw_specs_all), "selected_cases": pw_cnt}

    # Build fold_plan.json placing all 160 selected cases in fold_0 (folds 1..4 empty)
    fold_stats_0 = Counter(str(e["dataset"]) for e in selected_entries)
    fold_entities_0 = {
        ds: len({str(e["geom_entity"]) for e in selected_entries if e["dataset"] == ds})
        for ds in fold_stats_0
    }
    plan = {
        "schema": FOLD_PLAN_SCHEMA,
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
    print(f"[overfit_optA] Planned {len(selected_entries)} cases across 7 datasets: {dict(fold_stats_0)}", flush=True)
    return plan


def build_cohort_specs(
    data_root: Path,
    out_dir: Path,
    plan: dict[str, object],
    *,
    mesh_workers: int = 16,
    prepare_meshes: bool = True,
) -> tuple[list[AeroCaseSpec], dict[str, object]]:
    """Construct AeroCaseSpec descriptors for all 7 datasets in fold_0 and warm meshes in parallel."""
    f_key = "fold_0"
    wanted_names = set(plan["folds"][f_key])
    case_meta = plan["case_meta"]
    meshing_fp = current_meshing_cache_fingerprint()
    specs: list[AeroCaseSpec] = []
    fold_failures: list[dict[str, str]] = []
    simple_loaders = {}

    # 1. COCOANet
    cocoa_root = data_root / "cocoanet"
    audit_path = cocoa_root / "cocoanet_full.jsonl"
    if prepare_meshes:
        print(f"[overfit_optA] Warming COCOANet half-meshes (workers={mesh_workers}) ...", flush=True)
        with ProcessPoolExecutor(max_workers=max(1, int(mesh_workers))) as pool:
            cocoa_specs, cocoa_rej = build_cocoanet_specs(
                cocoa_root, audit_path, wanted_names, f_key, meshing_fp, pool=pool
            )
        fold_failures.extend(r for r in cocoa_rej if "case_name" not in r)
        (out_dir / "cocoanet_admission_fold_0.json").write_text(
            json.dumps(
                {
                    "candidates": sum(1 for n in wanted_names if case_meta[n]["dataset"] == "cocoanet"),
                    "admitted": len(cocoa_specs),
                    "rejected": cocoa_rej,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    else:
        cocoa_specs, _ = build_cocoanet_specs(cocoa_root, audit_path, wanted_names, f_key, meshing_fp)
    specs.extend(cocoa_specs)

    # 2. BlendedNet
    bn_ext = data_root / "blendednet" / "extracted"
    for sp in DATASET_RAW_SPLITS["blendednet"]:
        cases = [c for c in load_blendednet_cases(bn_ext, sp, only_existing_vtk=True) if f"bn_{sp}_{c.case_name}" in wanted_names]
        if not cases:
            continue
        all_gp = load_blendednet_geom_params(bn_ext, sp)
        needed_g = sorted({c.geom_name for c in cases})
        sub_gp = {g: all_gp[g] for g in needed_g if g in all_gp}
        vtk_by_g = {}
        for c in cases:
            vtk_by_g.setdefault(c.geom_name, c.vtk_path)
        m_dir = dataset_mesh_cache_dir(data_root, "blendednet", meshing_fp=meshing_fp)[0] / sp
        if prepare_meshes:
            print(f"[overfit_optA] Exporting {len(sub_gp)} BlendedNet ({sp}) half-meshes ...", flush=True)
            mesh_paths = export_blendednet_loft_meshes(
                sub_gp, m_dir, vtk_paths=vtk_by_g, data_root=data_root, split=sp,
                model_vsp3=bn_ext / "model.vsp3", workers=min(mesh_workers, max(1, len(sub_gp))),
                overwrite_stale=True,
            )
        else:
            mesh_paths = {g: m_dir / f"{g}.npz" for g in needed_g}
        loaders = {g: (lambda p=mp: _load_npz_mesh(p)) for g, mp in mesh_paths.items()}
        for c in cases:
            if c.geom_name not in loaders:
                continue
            q_cn = f"bn_{sp}_{c.case_name}"
            q_gn = f"bn_{sp}_{c.geom_name}"
            specs.append(
                AeroCaseSpec(
                    dataset="blendednet",
                    split=f_key,
                    case_name=q_cn,
                    geom_name=q_gn,
                    alpha_deg=c.alpha_deg,
                    mach=c.mach,
                    reynolds=c.reynolds,
                    alt_kft=c.alt_kft,
                    ref_area=1.0,
                    ref_chord=1.0,
                    ref_point=(0.0, 0.0, 0.0),
                    symmetry=True,
                    loads_rans=(c.cl, c.cd, c.cmy),
                    integral_mask=(True, True, True),
                    mesh_loader=loaders[c.geom_name],
                    surface_loader=lambda p=c.vtk_path: read_blendednet_vtk(p),
                    surface_content_hash=file_sha256(c.vtk_path),
                    extra_meta={
                        "geom_entity": str(case_meta[q_cn]["geom_entity"]),
                        "orig_split": sp,
                        "orig_case_name": c.case_name,
                        "scheme": "FUN3D",
                    },
                )
            )

    # 3. Double-Delta
    dd_root = data_root / "double_delta"
    dd_cache = dataset_mesh_cache_dir(data_root, "double_delta", meshing_fp=meshing_fp)[0]
    dd_warm_tasks = []
    seen_dd: set[str] = set()
    for sp in DATASET_RAW_SPLITS["double_delta"]:
        kept, _ = build_double_delta_specs(dd_root, sp, mesh_cache_dir=dd_cache, case_filter=wanted_names)
        for s in kept:
            if prepare_meshes and s.geom_name not in seen_dd:
                seen_dd.add(s.geom_name)
                dd_warm_tasks.append((s.mesh_loader, s.geom_name, sp))
            em = dict(s.extra_meta or {})
            em["geom_entity"] = str(case_meta[s.case_name]["geom_entity"])
            em["orig_split"] = sp
            s.split = f_key
            s.extra_meta = em
            specs.append(s)
    if prepare_meshes and dd_warm_tasks:
        print(f"[overfit_optA] Warming {len(dd_warm_tasks)} Double-Delta half-meshes ...", flush=True)
        with ProcessPoolExecutor(max_workers=min(mesh_workers, len(dd_warm_tasks))) as pool:
            for g_name, o_sp, err in pool.map(_dd_warm_worker, dd_warm_tasks):
                if err is not None:
                    fold_failures.append({"dataset": "double_delta", "geom_name": g_name, "orig_split": o_sp, "error": err})

    # 4. OptiWing3D
    ow_root = data_root / "optiwing3d"
    ow_cache = dataset_mesh_cache_dir(data_root, "optiwing3d", meshing_fp=meshing_fp)[0]
    ow_warm_tasks = []
    seen_ow: set[str] = set()
    for sp in DATASET_RAW_SPLITS["optiwing3d"]:
        raw_specs, _ = build_optiwing3d_specs(ow_root, sp)
        kept = [s for s in raw_specs if s.case_name in wanted_names]
        if not kept:
            continue
        file_sp = "validation" if sp == "val" else sp
        ow_arrays = None
        if prepare_meshes:
            from tools.neural.external_adapters import optiwing3d_split_npz_path
            with np.load(optiwing3d_split_npz_path(ow_root, sp), allow_pickle=True) as ow_npz:
                ow_arrays = (np.asarray(ow_npz["coords"], dtype=np.float32), np.asarray(ow_npz["span_stations"], dtype=np.float32))
        for s in kept:
            cp = ow_cache / f"{s.geom_name}.npz"
            if prepare_meshes and s.geom_name not in seen_ow:
                seen_ow.add(s.geom_name)
                if not _cache_simple_npz_valid(cp, meshing_fp):
                    row_idx = int(s.case_name.rsplit("_r", 1)[1])
                    assert ow_arrays is not None
                    ow_warm_tasks.append((str(cp), ow_arrays[0][row_idx].copy(), ow_arrays[1][row_idx].copy(), float(OPTIWING3D_CAD_HALF_SPAN), str(meshing_fp), s.geom_name, sp))
            s.mesh_loader = simple_loaders.setdefault(cp, lambda p=cp: _load_simple_npz_mesh(p))
            em = dict(s.extra_meta or {})
            em["orig_split"] = sp
            em["scheme"] = "ADflow"
            s.split = f_key
            s.extra_meta = em
            specs.append(s)
    if prepare_meshes and ow_warm_tasks:
        print(f"[overfit_optA] Warming {len(ow_warm_tasks)} OptiWing3D half-meshes ...", flush=True)
        with ProcessPoolExecutor(max_workers=min(mesh_workers, len(ow_warm_tasks))) as pool:
            for g_name, o_sp, err in pool.map(_ow_warm_worker, ow_warm_tasks):
                if err is not None:
                    fold_failures.append({"dataset": "optiwing3d", "geom_name": g_name, "orig_split": o_sp, "error": err})

    # 5. MF-VortexNet
    mv_root = data_root / "mf_vortexnet"
    mv_cache = dataset_mesh_cache_dir(data_root, "mf_vortexnet", meshing_fp=meshing_fp)[0]
    mv_warm_tasks = []
    seen_mv: set[str] = set()
    mv_pkl_meta = _mf_vortexnet_pkl_meta(mv_root) if prepare_meshes else None
    for sp in DATASET_RAW_SPLITS["mf_vortexnet"]:
        raw_specs, _ = build_mf_vortexnet_specs(mv_root, sp)
        for s in raw_specs:
            if s.case_name not in wanted_names:
                continue
            cp = mv_cache / f"{s.geom_name}.npz"
            em = dict(s.extra_meta or {})
            if prepare_meshes and s.geom_name not in seen_mv:
                seen_mv.add(s.geom_name)
                if not _cache_simple_npz_valid(cp, meshing_fp):
                    raw_gid = s.geom_name[4:] if s.geom_name.startswith("mfv_") else s.geom_name
                    assert mv_pkl_meta is not None
                    gm = mv_pkl_meta[(sp, raw_gid)]
                    mv_warm_tasks.append((str(cp), float(em["sweep_deg"]), str(em["naca"]), float(gm["c_root"]), float(gm["b_half"]), str(meshing_fp), s.geom_name, sp))
            s.mesh_loader = simple_loaders.setdefault(cp, lambda p=cp: _load_simple_npz_mesh(p))
            em["orig_split"] = sp
            em["scheme"] = "CFD_VortexNet"
            s.split = f_key
            s.extra_meta = em
            specs.append(s)
    if prepare_meshes and mv_warm_tasks:
        print(f"[overfit_optA] Warming {len(mv_warm_tasks)} MF-VortexNet half-meshes ...", flush=True)
        with ProcessPoolExecutor(max_workers=min(mesh_workers, len(mv_warm_tasks))) as pool:
            for g_name, o_sp, err in pool.map(_mv_warm_worker, mv_warm_tasks):
                if err is not None:
                    fold_failures.append({"dataset": "mf_vortexnet", "geom_name": g_name, "orig_split": o_sp, "error": err})

    # 6. UAV-AID
    uav_root = data_root / "uav_aid"
    uav_cache = dataset_mesh_cache_dir(data_root, "uav_aid", meshing_fp=meshing_fp)[0]
    uav_warm_tasks = []
    seen_uav: set[str] = set()
    with (uav_root / "uav_aid_1000_wing_polars.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            wid = int(r["Wing_ID"])
            cn = f"uav_{wid}_a{r['AoA']}"
            if cn not in wanted_names:
                continue
            gn = f"uav_{wid}"
            cp = uav_cache / f"{gn}.npz"
            if prepare_meshes and gn not in seen_uav:
                seen_uav.add(gn)
                if not _cache_simple_npz_valid(cp, meshing_fp):
                    uav_warm_tasks.append((str(cp), str(uav_root), dict(r), str(meshing_fp), gn))
            specs.append(
                AeroCaseSpec(
                    dataset="uav_aid",
                    split=f_key,
                    case_name=cn,
                    geom_name=gn,
                    alpha_deg=float(r["AoA"]),
                    mach=float(r["Ma"]),
                    reynolds=float(r["Re"]),
                    ref_area=float(r["FullPlanformSurface"]),
                    ref_chord=float(r["MAC"]),
                    ref_point=(0.0, 0.0, 0.0),
                    symmetry=True,
                    loads_rans=(float(r["CL"]), float(r["CD"]), float(r["Cm_0"])),
                    integral_mask=(True, True, True),
                    mesh_loader=simple_loaders.setdefault(cp, lambda p=cp: _load_simple_npz_mesh(p)),
                    extra_meta={
                        "geom_entity": gn,
                        "orig_split": "raw",
                        "cm_c4": float(r["Cm_c4"]),
                        "uav_class": str(r.get("UAVClass", "")),
                        "ar": float(r.get("AR", 0.0)),
                    },
                )
            )
    if prepare_meshes and uav_warm_tasks:
        print(f"[overfit_optA] Warming {len(uav_warm_tasks)} UAV-AID half-meshes ...", flush=True)
        with ProcessPoolExecutor(max_workers=min(mesh_workers, len(uav_warm_tasks))) as pool:
            for g_name, o_sp, err in pool.map(_uav_warm_worker, uav_warm_tasks):
                if err is not None:
                    fold_failures.append({"dataset": "uav_aid", "geom_name": g_name, "orig_split": o_sp, "error": err})

    # 7. PROWIM
    pw_root = data_root / "wind_tunnel" / "tud_prowim_camb"
    pw_cache = dataset_mesh_cache_dir(data_root, "prowim", meshing_fp=meshing_fp)[0]
    pw_manifest = json.loads((pw_root / "clean_wing_manifest.json").read_text(encoding="utf-8"))
    pw_dims = {f"prowim_model2_{cfg['layout']}": (float(cfg["semi_span"]), float(cfg["chord"])) for cfg in pw_manifest["configs"].values()}
    pw_warm_tasks = []
    seen_pw: set[str] = set()
    raw_pw_specs, _ = build_prowim_specs(pw_root, "all")
    for s in raw_pw_specs:
        if s.case_name not in wanted_names:
            continue
        cp = pw_cache / f"{s.geom_name}.npz"
        if prepare_meshes and s.geom_name not in seen_pw:
            seen_pw.add(s.geom_name)
            if not _cache_simple_npz_valid(cp, meshing_fp):
                ss, ch = pw_dims[s.geom_name]
                pw_warm_tasks.append((str(cp), ss, ch, str(meshing_fp), s.geom_name))
        s.mesh_loader = simple_loaders.setdefault(cp, lambda p=cp: _load_simple_npz_mesh(p))
        s.split = f_key
        specs.append(s)
    if prepare_meshes and pw_warm_tasks:
        print(f"[overfit_optA] Warming {len(pw_warm_tasks)} PROWIM half-meshes ...", flush=True)
        with ProcessPoolExecutor(max_workers=min(mesh_workers, len(pw_warm_tasks))) as pool:
            for g_name, o_sp, err in pool.map(_pw_warm_worker, pw_warm_tasks):
                if err is not None:
                    fold_failures.append({"dataset": "prowim", "geom_name": g_name, "orig_split": o_sp, "error": err})

    if prepare_meshes:
        _save_fold_mesh_failures(out_dir, f_key, fold_failures)
        failed_geoms = {(r["dataset"], r["geom_name"]) for r in fold_failures}
    else:
        saved_rows = _read_mesh_failures(out_dir).get(f_key, [])
        failed_geoms = {(str(r["dataset"]), str(r["geom_name"])) for r in saved_rows}

    if failed_geoms:
        specs = [s for s in specs if (s.dataset, s.geom_name) not in failed_geoms]

    ds_cfg: dict[str, object] = {
        "builder": "study_overfit_optA_v1",
        "fold": 0,
        "meshing_fp": meshing_fp,
        "bn_mesh_fp": mesh_export_fingerprint(bn_ext / "model.vsp3")["fingerprint"] if (bn_ext / "model.vsp3").is_file() else None,
        "dd_mesh_fp": double_delta_mesh_fingerprint()[1],
    }
    return specs, ds_cfg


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
    for ds in ALL_SEVEN_DATASETS:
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
    for ds in ALL_SEVEN_DATASETS:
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
