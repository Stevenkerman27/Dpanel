"""Build grouped RANS folds with fixed-wake DPanel teachers.

Pools all 4 raw RANS datasets (BlendedNet train+test, Double-Delta train+test,
OptiWing3D train+val+test, MF-VortexNet train+val) plus optional COCOANet
and admitted local STAR-CCM+ cases into one grouped 5-fold CV plan
persisted in ``<out>/fold_plan.json``.

Only the geometries belonging to ``--folds`` are meshed and solved, enabling
fast 1-fold (``--folds 0``) production and overfitting tests before running
the remaining 4 folds.

All outputs are strictly positive-``y`` symmetric half-models
(``half_model=True, symmetry=True, symmetry_factor=2.0``).

Usage on .58 (GPU 0):
    CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \\
        PYTHONPATH=/mnt/sda/zyx/Dpanel /home/ps/miniconda3/bin/python -B -u \\
        -m tools.neural.build_track1_cv5 \\
        --data-root /mnt/sda/zyx/Dpanel/data \\
        --out /mnt/sda/zyx/Dpanel/models/rans_head/shared_fixed/precompute \\
        --folds 0 --workers 4 --mesh-workers 16 --compute-vjp --device cuda
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

import numpy as np
import torch

from panel.neural import DEFAULT_SHOCK_MACH_THRESHOLD, load_dpanel_solver_config, load_rans_mesh_smoothing_config
from tools.neural.blendednet_io import (
    export_blendednet_loft_meshes,
    load_blendednet_cases,
    load_blendednet_geom_params,
    mesh_export_fingerprint,
    read_blendednet_vtk,
)
from tools.neural.external_adapters import (
    OPTIWING3D_CAD_HALF_SPAN,
    _build_delta_wing_mesh,
    _build_optiwing3d_mesh,
    build_double_delta_specs,
    build_mf_vortexnet_specs,
    build_optiwing3d_specs,
    double_delta_mesh_fingerprint,
    double_delta_unique_rows,
    optiwing3d_split_npz_path,
)
from tools.neural.precompute_engine import (
    PRECOMPUTE_SCHEMA,
    TRAINING_WAKE_MODE,
    AeroCaseSpec,
    _verify_existing_shards,
    file_sha256,
    merge_worker_splits,
    _case_status,
    precompute_cases,
    precompute_config_fingerprint,
    published_worker_summary,
    read_published_worker_split,
)
from tools.neural.raw_dataset_preview import _uav_airfoil_map, _uav_geometry, _uav_span_stations
from tools.neural.unified_db import (
    UNIFIED_SCHEMA,
    _assign_stratified_5folds,
    _verify_cross_fold_isolation,
)

FOLD_PLAN_SCHEMA = "dpanel_track1_fold_plan_v2"
DATASET_RAW_SPLITS: dict[str, tuple[str, ...]] = {
    "blendednet": ("train", "test"),
    "double_delta": ("train", "test"),
    "optiwing3d": ("train", "val", "test"),
    "mf_vortexnet": ("train", "val"),
    "uav_aid": ("raw",),
}


@contextmanager
def _metadata_file_lock(out_dir: Path, name: str):
    """Cross-process advisory lock protecting shared JSON writes under dual-GPU parallel builds."""
    lock_path = Path(out_dir) / f".{name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as fh:
        try:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        except ImportError:
            pass
        try:
            yield
        finally:
            try:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except ImportError:
                pass


def _params_sha16(params: dict[str, object]) -> str:
    clean = {str(k): round(float(v), 8) if isinstance(v, (int, float)) else v for k, v in sorted(params.items())}
    return hashlib.sha256(json.dumps(clean, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _load_quarantine_keys(data_root: Path) -> set[tuple[str, str]]:
    """Load confirmed raw-CFD defect & transonic exclusions from unified_rans_v1."""
    q_path = data_root / "unified_rans_v1" / "quarantine_manifest.json"
    if not q_path.is_file():
        print(f"[track1_cv5] WARN quarantine manifest not found at {q_path}; proceeding with 0 exclusions.", flush=True)
        return set()
    doc = json.loads(q_path.read_text(encoding="utf-8"))
    keys: set[tuple[str, str]] = set()
    for row in doc.get("records", ()):
        ds = str(row.get("dataset", ""))
        cn = str(row.get("case_name", ""))
        if ds and cn:
            keys.add((ds, cn))
    return keys


def _load_npz_mesh(path: Path):
    with np.load(path, allow_pickle=False) as npz:
        return (
            np.asarray(npz["xyz"], dtype=np.float64),
            np.asarray(npz["faces"], dtype=np.int64),
            {
                "face_component_id": np.asarray(npz["face_component_id"], dtype=np.int64),
                "source_key": str(npz["source_key"]),
            },
        )


def _load_simple_npz_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as npz:
        return (
            np.asarray(npz["xyz"], dtype=np.float64),
            np.asarray(npz["faces"], dtype=np.int64),
        )


def _read_mesh_failures(out_dir: Path) -> dict[str, list[dict[str, str]]]:
    path = Path(out_dir) / "mesh_failures.json"
    if not path.is_file():
        return {}
    doc = json.loads(path.read_text(encoding="utf-8"))
    folds = doc.get("folds")
    if isinstance(folds, dict):
        return {str(k): list(v or []) for k, v in folds.items()}
    return {}


def _save_fold_mesh_failures(out_dir: Path, fold_key: str, rows: list[dict[str, str]]) -> Path:
    path = Path(out_dir) / "mesh_failures.json"
    with _metadata_file_lock(out_dir, "mesh_failures"):
        folds = _read_mesh_failures(out_dir)
        folds[str(fold_key)] = list(rows)
        payload = {"schema": "dpanel_track1_mesh_failures_v1", "folds": folds}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    return path


def _save_simple_npz_atomic(out_path: Path, xyz: np.ndarray, faces: np.ndarray, meshing_fp: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(
        tmp_path,
        xyz=np.asarray(xyz, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        meshing_fp=np.asarray(str(meshing_fp)),
    )
    os.replace(tmp_path, out_path)


def _cache_simple_npz_valid(path: Path, expected_fp: str) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as npz:
            return str(npz["meshing_fp"]) == str(expected_fp)
    except Exception:
        return False


def _collect_all_catalog_entries(
    data_root: Path,
    quarantine: set[tuple[str, str]],
) -> tuple[list[dict[str, object]], dict[str, int]]:
    """Collect lightweight metadata for all clean raw RANS cases across all 4 datasets."""
    entries: list[dict[str, object]] = []
    excluded_by_ds: dict[str, int] = defaultdict(int)

    # 1. BlendedNet (train + test)
    bn_ext = data_root / "blendednet" / "extracted"
    if bn_ext.is_dir():
        for sp in DATASET_RAW_SPLITS["blendednet"]:
            if not (bn_ext / sp / "case_data.dat").is_file():
                continue
            gp_map = load_blendednet_geom_params(bn_ext, sp)
            cases = load_blendednet_cases(bn_ext, sp, only_existing_vtk=True)
            for c in cases:
                qkey = ("blendednet", f"{sp}:{c.case_name}")
                if qkey in quarantine:
                    excluded_by_ds["blendednet"] += 1
                    continue
                gp = gp_map.get(c.geom_name)
                if gp is None:
                    raise RuntimeError(f"Missing geom_params.ini entry for BlendedNet {sp}/{c.geom_name}")
                g_ent = f"bn_gp_{_params_sha16(gp)}"
                entries.append(
                    {
                        "dataset": "blendednet",
                        "orig_split": sp,
                        "raw_case_name": c.case_name,
                        "raw_geom_name": c.geom_name,
                        "case_name": f"bn_{sp}_{c.case_name}",
                        "geom_name": f"bn_{sp}_{c.geom_name}",
                        "geom_entity": g_ent,
                        "mesh_sha16": f"ent:blendednet:{g_ent}",
                    }
                )

    # 2. Double-Delta (train + test)
    dd_root = data_root / "double_delta"
    dd_manifest = dd_root / "dpanel_ready" / "manifest.json"
    if dd_manifest.is_file():
        doc = json.loads(dd_manifest.read_text(encoding="utf-8"))
        for sp in DATASET_RAW_SPLITS["double_delta"]:
            src_sp = "holdout" if sp == "test" else sp
            if src_sp not in doc.get("splits", {}):
                continue
            for r in double_delta_unique_rows(doc["splits"][src_sp]["records"]):
                spec_cn = f"dd_{sp}_{r['case_name']}"
                if ("double_delta", f"{sp}:{spec_cn}") in quarantine:
                    excluded_by_ds["double_delta"] += 1
                    continue
                dv = {str(k): float(v) for k, v in (r.get("design_vars") or {}).items()}
                g_ent = f"dd_dv_{_params_sha16(dv)}" if dv else f"dd_{r['geom_name']}"
                entries.append(
                    {
                        "dataset": "double_delta",
                        "orig_split": sp,
                        "raw_case_name": spec_cn,
                        "raw_geom_name": f"dd_{r['geom_name']}",
                        "case_name": spec_cn,
                        "geom_name": f"dd_{r['geom_name']}",
                        "geom_entity": g_ent,
                        "mesh_sha16": f"ent:double_delta:{g_ent}",
                    }
                )

    # 3. OptiWing3D (train + val + test)
    ow_root = data_root / "optiwing3d"
    if (ow_root / "dpanel_ready" / "manifest.json").is_file():
        for sp in DATASET_RAW_SPLITS["optiwing3d"]:
            specs, _ = build_optiwing3d_specs(ow_root, sp)
            for s in specs:
                if (
                    ("optiwing3d", f"{sp}:{s.case_name}") in quarantine
                    or float((s.extra_meta or {}).get("max_local_mach", 0.0)) >= DEFAULT_SHOCK_MACH_THRESHOLD
                ):
                    excluded_by_ds["optiwing3d"] += 1
                    continue
                g_ent = str((s.extra_meta or {}).get("geom_entity", s.geom_name))
                entries.append(
                    {
                        "dataset": "optiwing3d",
                        "orig_split": sp,
                        "raw_case_name": s.case_name,
                        "raw_geom_name": s.geom_name,
                        "case_name": s.case_name,
                        "geom_name": s.geom_name,
                        "geom_entity": g_ent,
                        "mesh_sha16": f"ow:{s.extra_meta['shape_key']}",
                    }
                )

    # 4. MF-VortexNet (train + val)
    mv_root = data_root / "mf_vortexnet"
    if (mv_root / "dpanel_ready" / "manifest.json").is_file():
        for sp in DATASET_RAW_SPLITS["mf_vortexnet"]:
            specs, _ = build_mf_vortexnet_specs(mv_root, sp)
            for s in specs:
                if ("mf_vortexnet", f"{sp}:{s.case_name}") in quarantine:
                    excluded_by_ds["mf_vortexnet"] += 1
                    continue
                g_ent = str((s.extra_meta or {}).get("geom_entity", s.geom_name))
                entries.append(
                    {
                        "dataset": "mf_vortexnet",
                        "orig_split": sp,
                        "raw_case_name": s.case_name,
                        "raw_geom_name": s.geom_name,
                        "case_name": s.case_name,
                        "geom_name": s.geom_name,
                        "geom_entity": g_ent,
                        "mesh_sha16": f"mf:{s.extra_meta['shape_key']}",
                    }
                )

    # 5. UAV-AID (converged subsonic 3-section wings with complete 3x401 airfoil coordinates; CL/CD supervised)
    uav_root = data_root / "uav_aid"
    uav_polars = uav_root / "uav_aid_1000_wing_polars.csv"
    uav_airfoils = uav_root / "uav_aid_1000_wing_airfoils.csv"
    if uav_polars.is_file() and uav_airfoils.is_file():
        valid_wids: set[int] = set()
        counts_wa: dict[tuple[int, int], int] = defaultdict(int)
        with uav_airfoils.open(newline="", encoding="utf-8") as f:
            rd = csv.reader(f)
            next(rd, None)
            for row in rd:
                if len(row) >= 4:
                    counts_wa[(int(row[0]), int(row[1]))] += 1
        all_wids_a = {w for (w, _) in counts_wa}
        for w in all_wids_a:
            if all(counts_wa.get((w, aid), 0) == 401 for aid in (1, 2, 3)):
                valid_wids.add(w)
        with uav_polars.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                wid = int(r["Wing_ID"])
                if wid not in valid_wids:
                    excluded_by_ds["uav_aid"] += 1
                    continue
                if str(r.get("ConvergedAoAFlag", "")).strip().lower() != "true":
                    excluded_by_ds["uav_aid"] += 1
                    continue
                try:
                    _uav_span_stations(r)
                    ma = float(r["Ma"])
                    re_v = float(r["Re"])
                    aoa_v = float(r["AoA"])
                    cl_v = float(r["CL"])
                    cd_v = float(r["CD"])
                except (KeyError, ValueError):
                    excluded_by_ds["uav_aid"] += 1
                    continue
                if not (0.0 <= ma < DEFAULT_SHOCK_MACH_THRESHOLD and re_v > 0.0 and np.isfinite([ma, re_v, aoa_v, cl_v, cd_v]).all()):
                    excluded_by_ds["uav_aid"] += 1
                    continue
                cn = f"uav_{wid}_a{r['AoA']}"
                gn = f"uav_{wid}"
                entries.append(
                    {
                        "dataset": "uav_aid",
                        "orig_split": "raw",
                        "raw_case_name": cn,
                        "raw_geom_name": gn,
                        "case_name": cn,
                        "geom_name": gn,
                        "geom_entity": gn,
                        "mesh_sha16": f"uav:{wid}",
                    }
                )

    return entries, dict(excluded_by_ds)


def _read_sa_source(source, **filters):
    sa_dir = Path(__file__).resolve().parents[2] / "S-A RANS"
    if str(sa_dir) not in sys.path:
        sys.path.insert(0, str(sa_dir))
    from ingest_to_dpanel import ingest_sa_rans_results

    manifest = Path(source["manifest"])
    if file_sha256(manifest) != source["sha256"]:
        raise ValueError("S-A manifest changed after planning")
    return ingest_sa_rans_results(manifest_path=manifest, results_dir=Path(source["results"]),
                                  return_rejected=True, **filters)


def build_or_load_fold_plan(
    data_root: Path,
    out_dir: Path,
    *,
    seed: int = 42,
    n_folds: int = 5,
    overwrite: bool = False,
    sa_sources=(),
    wake_mode: str = TRAINING_WAKE_MODE,
    cocoanet_audit: Path | None = None,
    datasets=(),
    max_geometries_per_fold: int = 0,
) -> dict[str, object]:
    """Create or load the deterministic zero-leakage 5-fold CV plan BEFORE meshing."""
    if wake_mode != TRAINING_WAKE_MODE:
        raise ValueError("Training requires a fixed-wake teacher")
    plan_path = out_dir / "fold_plan.json"
    sources = [{"manifest": str(Path(m).resolve()), "results": str(Path(d).resolve()),
                "sha256": file_sha256(Path(m))} for m, d in sa_sources]
    selection = dict(datasets=sorted(datasets), max_geometries_per_fold=max_geometries_per_fold)
    cocoa = None if cocoanet_audit is None else {
        "path": str(cocoanet_audit.resolve()), "sha256": file_sha256(cocoanet_audit),
        "catalog_sha256": file_sha256(data_root / "cocoanet" / "dataset_samples.csv"),
    }
    ow_manifest_path = data_root / "optiwing3d" / "dpanel_ready" / "manifest.json"
    ow_manifest_sha = file_sha256(ow_manifest_path) if ow_manifest_path.is_file() else None
    q_path = data_root / "unified_rans_v1" / "quarantine_manifest.json"
    q_sha = file_sha256(q_path) if q_path.is_file() else None
    if plan_path.is_file() and not overwrite:
        saved = json.loads(plan_path.read_text(encoding="utf-8"))
        if (
            saved.get("schema") != FOLD_PLAN_SCHEMA
            or saved.get("seed") != seed
            or saved.get("n_folds") != n_folds
            or saved.get("sa_sources", []) != sources
            or saved.get("wake_mode", "fixed") != wake_mode
            or saved.get("cocoanet_audit") != cocoa
            or saved.get("optiwing3d_manifest_sha256") != ow_manifest_sha
            or saved.get("quarantine_sha256") != q_sha
            or saved.get("selection", dict(datasets=[], max_geometries_per_fold=0)) != selection
        ):
            raise ValueError("Source, OptiWing3D manifest, quarantine manifest, or wake mode changed; use a separate output directory")
        return saved

    quarantine = _load_quarantine_keys(data_root)
    entries, excluded_by_ds = (_collect_all_catalog_entries(data_root, quarantine)
                               if not datasets or set(datasets) & DATASET_RAW_SPLITS.keys() else ([], {}))
    if cocoa:
        from tools.neural.cocoanet_io import case_name, read_cocoanet_catalog
        root = data_root / "cocoanet"
        hashes = {}
        for row in read_cocoanet_catalog(root):
            name, geom = case_name(row), f"cocoa_{row['case_id']}"
            if ("cocoanet", name) in quarantine or ("cocoanet", f"raw:{name}") in quarantine:
                excluded_by_ds["cocoanet"] = excluded_by_ds.get("cocoanet", 0) + 1
                continue
            if geom not in hashes:
                stl = root / f"case_{row['case_id']}" / f"design_{row['case_id']}.stl"
                hashes[geom] = file_sha256(stl) if stl.is_file() else f"missing:{geom}"
            entries.append(dict(dataset="cocoanet", orig_split="raw", case_name=name,
                                geom_name=geom, geom_entity=geom, mesh_sha16=hashes[geom]))
    if datasets:
        entries = [e for e in entries if e["dataset"] in datasets]
    public_entries = list(entries)
    names = {e["case_name"] for e in entries}
    if len(names) != len(entries):
        raise ValueError("Duplicate RANS case keys in catalog")
    sa_admission = []
    for source in sources:
        # A sampling manifest contains many future runs. Count only real, qualifying
        # exports, keeping their original geometry folds and powered pairs together.
        accepted, rejected = _read_sa_source(source)
        admitted = {s.case_name for s in accepted}
        scheduled = json.loads(Path(source["manifest"]).read_text(encoding="utf-8"))["cases"]
        sa_admission.append(dict(manifest=source["manifest"], scheduled=len(scheduled), accepted=len(accepted),
                                 rejected={r["case_id"]: r.get("reason") or
                                           [k for k, g in r["gates"].items() if not g["passed"]] for r in rejected},
                                 missing=len(scheduled)-len(accepted)-len(rejected)))
        for c in scheduled:
            name, geom, fold = c["case_id"], c["geom_id"], int(c["cv_fold"])
            if name not in admitted:
                continue
            if name in names or not 0 <= fold < n_folds or c["split"] != f"fold_{fold}":
                raise ValueError(f"Duplicate case or invalid fold: {name}")
            names.add(name)
            entries.append(dict(dataset="multiwing_sa_rans", orig_split=c["split"], case_name=name,
                                geom_name=geom, geom_entity=geom, fold=fold))
    if not entries:
        raise RuntimeError(f"No clean RANS cases discovered under {data_root}")

    pseudo_recs = [
        {
            "dataset": e["dataset"],
            "geom_name": e["geom_name"],
            "meta": {"geom_entity": e["geom_entity"]},
            "mesh_sha16": e["mesh_sha16"],
        }
        for e in public_entries
    ]
    ent_to_fold = _assign_stratified_5folds(pseudo_recs, n_folds=n_folds, seed=seed) if pseudo_recs else {}

    fold_cases: dict[str, list[dict[str, object]]] = {f"fold_{k}": [] for k in range(n_folds)}
    fold_stats: dict[str, dict[str, int]] = {f"fold_{k}": defaultdict(int) for k in range(n_folds)}
    for e in entries:
        ent_uid = f"{e['dataset']}:{e['geom_entity']}"
        if e["dataset"] == "multiwing_sa_rans" and ent_to_fold.setdefault(ent_uid, e["fold"]) != e["fold"]:
            raise ValueError(f"Conflicting S-A folds: {ent_uid}")
        k = int(ent_to_fold[ent_uid])
        e_out = dict(e)
        e_out["fold"] = k
        fold_cases[f"fold_{k}"].append(e_out)
        fold_stats[f"fold_{k}"][str(e["dataset"])] += 1

    if max_geometries_per_fold:
        # Pilot selection only. Split first, then select whole geometries, independently of labels.
        for fk, rows in fold_cases.items():
            entities = {(r["dataset"], r["geom_entity"]) for r in rows}
            ordered = sorted(entities, key=lambda pair: hashlib.sha256(repr((seed, pair)).encode()).digest())
            chosen = set(ordered[:max_geometries_per_fold])
            fold_cases[fk] = [r for r in rows if (r["dataset"], r["geom_entity"]) in chosen]
            fold_stats[fk].clear()
            for r in fold_cases[fk]:
                fold_stats[fk][r["dataset"]] += 1

    # Strict pre-meshing cross-fold isolation check
    seen_ent: dict[str, int] = {}
    for k in range(n_folds):
        for e in fold_cases[f"fold_{k}"]:
            ent_uid = f"{e['dataset']}:{e['geom_entity']}"
            prev = seen_ent.get(ent_uid)
            if prev is not None and prev != k:
                raise RuntimeError(f"Pre-mesh entity leakage: {ent_uid} in fold_{prev} and fold_{k}")
            seen_ent[ent_uid] = k

    plan = {
        "schema": FOLD_PLAN_SCHEMA,
        "sa_sources": sources,
        "sa_admission": sa_admission,
        "cocoanet_audit": cocoa,
        "optiwing3d_manifest_sha256": ow_manifest_sha,
        "quarantine_sha256": q_sha,
        "selection": selection,
        "wake_mode": wake_mode,
        "seed": int(seed),
        "n_folds": int(n_folds),
        "total_clean_cases": sum(map(len, fold_cases.values())),
        "excluded_by_dataset": excluded_by_ds,
        "fold_stats": {k: dict(v) for k, v in fold_stats.items()},
        "fold_entities": {k: {ds: len({r["geom_entity"] for r in rows if r["dataset"] == ds})
                              for ds in fold_stats[k]} for k, rows in fold_cases.items()},
        "ent_to_fold": ent_to_fold,
        "folds": {
            f"fold_{k}": [str(e["case_name"]) for e in fold_cases[f"fold_{k}"]]
            for k in range(n_folds)
        },
        "case_meta": {
            str(e["case_name"]): {
                "dataset": e["dataset"],
                "orig_split": e["orig_split"],
                "geom_name": e["geom_name"],
                "geom_entity": e["geom_entity"],
                "fold": e["fold"],
            }
            for k in range(n_folds)
            for e in fold_cases[f"fold_{k}"]
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = plan_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    os.replace(tmp, plan_path)
    print(
        f"[track1_cv5] Saved fold plan ({plan['total_clean_cases']} planned, excluded={excluded_by_ds}) -> {plan_path}",
        flush=True,
    )
    for k in range(n_folds):
        fk = f"fold_{k}"
        print(f"[track1_cv5]   {fk}: total={len(plan['folds'][fk])} by_ds={plan['fold_stats'][fk]}", flush=True)
    return plan


def _warm_uav_one_subprocess(
    task: tuple[str, str, int, dict[str, str], str, float],
) -> tuple[str, str, str | None]:
    """Warm one UAV-AID wing mesh in an isolated subprocess with hard timeout protection."""
    cache_p, uav_root_s, wid, row_dict, meshing_fp, timeout_s = task
    cp = Path(cache_p)
    geom_name = f"uav_{wid}"
    if _cache_simple_npz_valid(cp, meshing_fp):
        return geom_name, "raw", None
    cmd = [
        sys.executable, "-B", "-u", "-m", "tools.neural.build_track1_cv5",
        "--data-root", uav_root_s,
        "--out", uav_root_s,
        "--warm-uav-one", cache_p, uav_root_s, str(wid), meshing_fp, json.dumps(row_dict),
    ]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=float(timeout_s))
    except subprocess.TimeoutExpired:
        return geom_name, "raw", f"TimeoutExpired({timeout_s:.0f}s)"
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = err_tail[-1] if err_tail else f"returncode={proc.returncode}"
        return geom_name, "raw", msg
    if not _cache_simple_npz_valid(cp, meshing_fp):
        return geom_name, "raw", "Missing cache output after subprocess exit 0"
    return geom_name, "raw", None


def _run_warm_uav_one(cache_p: str, uav_root_s: str, wid_s: str, meshing_fp: str, row_json: str) -> None:
    from tools.neural.contour_preview_mesh import from_geometry

    uav_root = Path(uav_root_s)
    wid = int(wid_s)
    row_dict = json.loads(row_json)
    airfoil_path = uav_root / "uav_aid_1000_wing_airfoils.csv"
    raw: dict[int, list[tuple[float, float]]] = {1: [], 2: [], 3: []}
    with airfoil_path.open(newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        next(rd, None)
        for row in rd:
            if len(row) >= 4 and int(row[0]) == wid:
                aid = int(row[1])
                if aid in raw:
                    raw[aid].append((float(row[2]), float(row[3])))
    if not all(len(raw[i]) == 401 for i in (1, 2, 3)):
        raise ValueError(f"Incomplete airfoil stations for Wing_ID={wid}")
    arr = np.asarray([raw[i] for i in (1, 2, 3)], dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite airfoil coordinates for Wing_ID={wid}")
    sig = (airfoil_path, airfoil_path.stat().st_mtime_ns)
    cache_obj = {"uav_foils_map": (sig, {wid: arr})}
    geom3d = _uav_geometry(uav_root, row_dict, cache_obj)
    xyz, faces = from_geometry(geom3d)
    _save_simple_npz_atomic(Path(cache_p), xyz, faces, meshing_fp)


def _seed_fold_from_donor(
    donor_dir: Path,
    out_dir: Path,
    f_key: str,
    *,
    expected_fp: dict[str, object],
    compute_vjp: bool,
    wanted_names: set[str],
    num_workers: int,
) -> set[str]:
    """Hard-link verified donor fold_k shards into shards/fold_k_w0/ for zero-recompute expansion."""
    donor_dir = Path(donor_dir)
    target_dir = Path(out_dir) / "shards" / f_key
    w0_dir = Path(out_dir) / "shards" / f"{f_key}_w0"
    if target_dir.is_dir() and (target_dir / "completed_cases.json").is_file():
        return set()
    if w0_dir.is_dir() and (w0_dir / "completed_cases.json").is_file():
        seeded_path = w0_dir / "seeded_cases.json"
        if seeded_path.is_file():
            saved_seeded = json.loads(seeded_path.read_text(encoding="utf-8"))
            return set(str(k) for k in saved_seeded.get("seeded_completed", []))
        saved_w0 = json.loads((w0_dir / "completed_cases.json").read_text(encoding="utf-8"))
        return set(str(k) for k in saved_w0.get("completed", []))
    donor_fold = donor_dir / "shards" / f_key
    donor_idx_path = donor_fold / "completed_cases.json"
    if not donor_idx_path.is_file():
        return set()
    if int(num_workers) < 2:
        raise RuntimeError("--seed-from incremental expansion requires --workers >= 2")

    saved = json.loads(donor_idx_path.read_text(encoding="utf-8"))
    if saved.get("fingerprint") != expected_fp["fingerprint"]:
        raise RuntimeError(
            f"Donor fingerprint mismatch for {donor_fold}: donor={saved.get('fingerprint')!r} "
            f"vs expected={expected_fp['fingerprint']!r}"
        )
    if bool(compute_vjp) and not bool(saved.get("compute_vjp", False)):
        raise RuntimeError(f"Donor {donor_fold} lacks compute_vjp=True required by this run")
    donor_shards = _verify_existing_shards(donor_fold, saved)
    donor_done = set(str(k) for k in saved.get("completed", []))
    extra = donor_done - wanted_names
    if extra:
        raise RuntimeError(
            f"Donor {donor_fold} has {len(extra)} cases not in new fold plan (e.g. {sorted(extra)[:5]})"
        )

    w0_dir.mkdir(parents=True, exist_ok=True)
    for sh in donor_shards:
        src = donor_fold / str(sh["file"])
        dst = w0_dir / str(sh["file"])
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
    idx_out = {
        "schema": saved.get("schema", PRECOMPUTE_SCHEMA),
        "fingerprint": saved["fingerprint"],
        "config": saved["config"],
        "compute_vjp": bool(saved.get("compute_vjp", False)),
        "completed": sorted(donor_done),
        "case_signatures": {str(k): str(v) for k, v in (saved.get("case_signatures") or {}).items()},
        "shards": donor_shards,
    }
    tmp_idx = w0_dir / "completed_cases.json.tmp"
    tmp_idx.write_text(json.dumps(idx_out, indent=2), encoding="utf-8")
    os.replace(tmp_idx, w0_dir / "completed_cases.json")
    seeded_path = w0_dir / "seeded_cases.json"
    if not seeded_path.is_file():
        tmp_seeded = w0_dir / "seeded_cases.json.tmp"
        tmp_seeded.write_text(
            json.dumps({"seeded_completed": sorted(donor_done)}, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_seeded, seeded_path)
    print(
        f"[track1_cv5:{f_key}] Seeded {len(donor_done)} verified cases ({len(donor_shards)} shards) "
        f"from {donor_fold} -> {w0_dir}",
        flush=True,
    )
    return donor_done


def _dd_warm_worker(task) -> tuple[str, str, str | None]:
    load_mesh, geom_name, orig_split = task
    try:
        load_mesh()
        return geom_name, orig_split, None
    except Exception as exc:
        return geom_name, orig_split, repr(exc)


def _ow_warm_worker(
    task: tuple[str, np.ndarray, np.ndarray, float, str, str, str],
) -> tuple[str, str, str | None]:
    cache_p, coords, spans, half_span, meshing_fp, geom_name, orig_split = task
    cp = Path(cache_p)
    if _cache_simple_npz_valid(cp, meshing_fp):
        return geom_name, orig_split, None
    try:
        xyz, faces = _build_optiwing3d_mesh(coords, spans, half_span=float(half_span))
        _save_simple_npz_atomic(cp, xyz, faces, meshing_fp)
        return geom_name, orig_split, None
    except Exception as exc:
        return geom_name, orig_split, repr(exc)


def _mv_warm_worker(
    task: tuple[str, float, str, float, float, str, str, str],
) -> tuple[str, str, str | None]:
    cache_p, sweep_deg, naca, c_root, b_half, meshing_fp, geom_name, orig_split = task
    cp = Path(cache_p)
    if _cache_simple_npz_valid(cp, meshing_fp):
        return geom_name, orig_split, None
    try:
        xyz, faces = _build_delta_wing_mesh(float(sweep_deg), str(naca), float(c_root), float(b_half))
        _save_simple_npz_atomic(cp, xyz, faces, meshing_fp)
        return geom_name, orig_split, None
    except Exception as exc:
        return geom_name, orig_split, repr(exc)


def _build_fold_specs(
    data_root: Path,
    out_dir: Path,
    plan: dict[str, object],
    fold_idx: int,
    *,
    mesh_workers: int = 16,
    prepare_meshes: bool = True,
) -> tuple[list[AeroCaseSpec], dict[str, object]]:
    """Build ``AeroCaseSpec`` items strictly for ``fold_idx`` and warm meshes in parallel."""
    f_key = f"fold_{fold_idx}"
    wanted_names = set(plan["folds"][f_key])
    case_meta = plan["case_meta"]
    wanted_datasets = {case_meta[n]["dataset"] for n in wanted_names}
    rcfg = load_rans_mesh_smoothing_config()
    from tools.neural.mesh_cache import current_meshing_cache_fingerprint, dataset_mesh_cache_dir, ensure_latest_cache_dir
    meshing_fp = current_meshing_cache_fingerprint()
    specs: list[AeroCaseSpec] = []
    fold_failures: list[dict[str, str]] = []
    mesh_cache_root = data_root / "panel_mesh_cache"
    simple_loaders = {}
    if plan.get("sa_sources") and "multiwing_sa_rans" in wanted_datasets:
        for source in plan["sa_sources"]:
            accepted, rejected = _read_sa_source(source, case_filter=wanted_names, split_filter=f_key)
            specs.extend(accepted)
            for row in rejected:
                reasons = [k for k, g in row["gates"].items() if not g["passed"]]
                print(f"[sa_rans] excluded {row['case_id']}: {row.get('reason') or reasons}")
        if {s.case_name for s in specs} != {n for n in wanted_names if case_meta[n]["dataset"] == "multiwing_sa_rans"}:
            raise ValueError("S-A admission changed after planning")

    if plan.get("cocoanet_audit") and "cocoanet" in wanted_datasets:
        from tools.neural.cocoanet_io import build_cocoanet_specs
        source = plan["cocoanet_audit"]
        audit_path = Path(source["path"])
        root = data_root / "cocoanet"
        if (file_sha256(audit_path) != source["sha256"]
                or file_sha256(root / "dataset_samples.csv") != source["catalog_sha256"]):
            raise ValueError("COCOANet wall audit or catalog changed after planning")
        if prepare_meshes:
            with ProcessPoolExecutor(max_workers=mesh_workers) as pool:
                cocoa_specs, rejected = build_cocoanet_specs(root, audit_path, wanted_names, f_key, meshing_fp, pool=pool)
        else:
            cocoa_specs, rejected = build_cocoanet_specs(root, audit_path, wanted_names, f_key, meshing_fp)
        specs.extend(cocoa_specs)
        # Case-level defects must not filter out good cases from the same geometry.
        if prepare_meshes:
            fold_failures.extend(r for r in rejected if "case_name" not in r)
            path = out_dir / f"cocoanet_admission_{f_key}.json"
            path.write_text(json.dumps({"candidates": sum(case_meta[n]["dataset"] == "cocoanet" for n in wanted_names),
                                        "admitted": len(cocoa_specs), "rejected": rejected}, indent=2), encoding="utf-8")

    # 1. BlendedNet
    bn_ext = data_root / "blendednet" / "extracted"
    if "blendednet" in wanted_datasets and bn_ext.is_dir():
        for sp in DATASET_RAW_SPLITS["blendednet"]:
            if not (bn_ext / sp / "case_data.dat").is_file():
                continue
            cases = [c for c in load_blendednet_cases(bn_ext, sp, only_existing_vtk=True) if f"bn_{sp}_{c.case_name}" in wanted_names]
            if not cases:
                continue
            all_gp = load_blendednet_geom_params(bn_ext, sp)
            needed_g = sorted({c.geom_name for c in cases})
            sub_gp = {g: all_gp[g] for g in needed_g if g in all_gp}
            vtk_by_g: dict[str, Path] = {}
            for c in cases:
                vtk_by_g.setdefault(c.geom_name, c.vtk_path)
            m_dir = dataset_mesh_cache_dir(data_root, "blendednet", meshing_fp=meshing_fp)[0] / sp
            if prepare_meshes:
                print(f"[track1_cv5:{f_key}] Exporting {len(sub_gp)} BlendedNet ({sp}) half-meshes (workers={mesh_workers}) ...", flush=True)
                try:
                    mesh_paths = export_blendednet_loft_meshes(
                        sub_gp, m_dir, vtk_paths=vtk_by_g, data_root=data_root, split=sp,
                        model_vsp3=bn_ext / "model.vsp3", workers=mesh_workers, overwrite_stale=True,
                    )
                except Exception as batch_exc:
                    print(f"[track1_cv5:{f_key}] WARN BlendedNet ({sp}) batch export failed ({batch_exc!r}); retrying per geometry ...", flush=True)
                    mesh_paths = {}
                    for g in needed_g:
                        if g not in sub_gp:
                            continue
                        try:
                            one = export_blendednet_loft_meshes(
                                {g: sub_gp[g]}, m_dir, vtk_paths={g: vtk_by_g[g]},
                                data_root=data_root, split=sp, model_vsp3=bn_ext / "model.vsp3",
                                workers=1, overwrite_stale=True,
                            )
                            mesh_paths.update(one)
                        except Exception as g_exc:
                            fold_failures.append({
                                "dataset": "blendednet",
                                "geom_name": f"bn_{sp}_{g}",
                                "orig_split": sp,
                                "error": repr(g_exc),
                            })
                            print(f"[track1_cv5:{f_key}] WARN mesh failed blendednet/{sp}/{g}: {g_exc!r}", flush=True)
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

    # 2. Double-Delta
    dd_root = data_root / "double_delta"
    dd_manifest = dd_root / "dpanel_ready" / "manifest.json"
    if "double_delta" in wanted_datasets and dd_manifest.is_file():
        dd_cache = dataset_mesh_cache_dir(data_root, "double_delta", meshing_fp=meshing_fp)[0]
        warm_tasks = []
        seen_warm: set[str] = set()
        for sp in DATASET_RAW_SPLITS["double_delta"]:
            kept, _ = build_double_delta_specs(dd_root, sp, mesh_cache_dir=dd_cache, case_filter=wanted_names)
            for s in kept:
                if prepare_meshes and s.geom_name not in seen_warm:
                    seen_warm.add(s.geom_name)
                    warm_tasks.append((s.mesh_loader, s.geom_name, sp))
                em = dict(s.extra_meta or {})
                em["geom_entity"] = str(case_meta[s.case_name]["geom_entity"])
                em["orig_split"] = sp
                em["orig_case_name"] = s.case_name
                s.split = f_key
                s.extra_meta = em
                specs.append(s)
        if prepare_meshes and warm_tasks:
            print(f"[track1_cv5:{f_key}] Warming {len(warm_tasks)} Double-Delta half-meshes (workers={mesh_workers}) ...", flush=True)
            with ProcessPoolExecutor(max_workers=max(1, int(mesh_workers))) as pool:
                for g_name, o_sp, err in pool.map(_dd_warm_worker, warm_tasks):
                    if err is not None:
                        fold_failures.append({
                            "dataset": "double_delta",
                            "geom_name": g_name,
                            "orig_split": o_sp,
                            "error": err,
                        })
                        print(f"[track1_cv5:{f_key}] WARN mesh failed double_delta/{o_sp}/{g_name}: {err}", flush=True)

    # 3. OptiWing3D (pre-warmed to NPZ in isolated processes so prefetch threads never invoke Gmsh concurrently)
    ow_root = data_root / "optiwing3d"
    if "optiwing3d" in wanted_datasets and (ow_root / "dpanel_ready" / "manifest.json").is_file():
        ow_cache = dataset_mesh_cache_dir(data_root, "optiwing3d", meshing_fp=meshing_fp)[0]
        ow_warm_tasks: list[tuple[str, np.ndarray, np.ndarray, float, str, str, str]] = []
        seen_ow: set[str] = set()
        for sp in DATASET_RAW_SPLITS["optiwing3d"]:
            raw_specs, _ = build_optiwing3d_specs(ow_root, sp)
            kept = [s for s in raw_specs if s.case_name in wanted_names]
            if not kept:
                continue
            file_sp = "validation" if sp == "val" else sp
            ow_arrays = None
            if prepare_meshes:
                ow_npz = np.load(optiwing3d_split_npz_path(ow_root, sp), allow_pickle=True)
                ow_arrays = (
                    np.asarray(ow_npz["coords"], dtype=np.float32),
                    np.asarray(ow_npz["span_stations"], dtype=np.float32),
                )
                ow_npz.close()
            for s in kept:
                cp = ow_cache / f"{s.geom_name}.npz"
                if prepare_meshes and s.geom_name not in seen_ow:
                    seen_ow.add(s.geom_name)
                    if not _cache_simple_npz_valid(cp, meshing_fp):
                        row_idx = int(s.case_name.rsplit("_r", 1)[1])
                        assert ow_arrays is not None
                        ow_warm_tasks.append((
                            str(cp),
                            ow_arrays[0][row_idx].copy(),
                            ow_arrays[1][row_idx].copy(),
                            float(OPTIWING3D_CAD_HALF_SPAN),
                            str(meshing_fp),
                            s.geom_name,
                            sp,
                        ))
                s.mesh_loader = simple_loaders.setdefault(cp, lambda p=cp: _load_simple_npz_mesh(p))
                em = dict(s.extra_meta or {})
                em["orig_split"] = sp
                em["orig_case_name"] = s.case_name
                em["scheme"] = "ADflow"
                s.split = f_key
                s.extra_meta = em
                specs.append(s)
        if prepare_meshes and ow_warm_tasks:
            print(f"[track1_cv5:{f_key}] Warming {len(ow_warm_tasks)} OptiWing3D half-meshes (workers={mesh_workers}) ...", flush=True)
            with ProcessPoolExecutor(max_workers=max(1, int(mesh_workers))) as pool:
                for g_name, o_sp, err in pool.map(_ow_warm_worker, ow_warm_tasks):
                    if err is not None:
                        fold_failures.append({
                            "dataset": "optiwing3d",
                            "geom_name": g_name,
                            "orig_split": o_sp,
                            "error": err,
                        })
                        print(f"[track1_cv5:{f_key}] WARN mesh failed optiwing3d/{o_sp}/{g_name}: {err}", flush=True)

    # 4. MF-VortexNet (pre-warmed to NPZ in isolated processes so prefetch threads never invoke Gmsh concurrently)
    mv_root = data_root / "mf_vortexnet"
    if "mf_vortexnet" in wanted_datasets and (mv_root / "dpanel_ready" / "manifest.json").is_file():
        mv_cache = dataset_mesh_cache_dir(data_root, "mf_vortexnet", meshing_fp=meshing_fp)[0]
        mv_warm_tasks: list[tuple[str, float, str, float, float, str, str, str]] = []
        seen_mv: set[str] = set()
        mv_pkl_meta = None
        if prepare_meshes:
            from tools.neural.external_adapters import _mf_vortexnet_pkl_meta
            mv_pkl_meta = _mf_vortexnet_pkl_meta(mv_root)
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
                        mv_warm_tasks.append((
                            str(cp),
                            float(em["sweep_deg"]),
                            str(em["naca"]),
                            float(gm["c_root"]),
                            float(gm["b_half"]),
                            str(meshing_fp),
                            s.geom_name,
                            sp,
                        ))
                s.mesh_loader = simple_loaders.setdefault(cp, lambda p=cp: _load_simple_npz_mesh(p))
                em["orig_split"] = sp
                em["orig_case_name"] = s.case_name
                em["scheme"] = "CFD_VortexNet"
                s.split = f_key
                s.extra_meta = em
                specs.append(s)
        if prepare_meshes and mv_warm_tasks:
            print(f"[track1_cv5:{f_key}] Warming {len(mv_warm_tasks)} MF-VortexNet half-meshes (workers={mesh_workers}) ...", flush=True)
            with ProcessPoolExecutor(max_workers=max(1, int(mesh_workers))) as pool:
                for g_name, o_sp, err in pool.map(_mv_warm_worker, mv_warm_tasks):
                    if err is not None:
                        fold_failures.append({
                            "dataset": "mf_vortexnet",
                            "geom_name": g_name,
                            "orig_split": o_sp,
                            "error": err,
                        })
                        print(f"[track1_cv5:{f_key}] WARN mesh failed mf_vortexnet/{o_sp}/{g_name}: {err}", flush=True)

    # 5. UAV-AID (3-section wings, CL/CD supervised, isolated subprocess warming with 90s timeout per wing)
    uav_root = data_root / "uav_aid"
    uav_polars = uav_root / "uav_aid_1000_wing_polars.csv"
    uav_airfoils = uav_root / "uav_aid_1000_wing_airfoils.csv"
    if "uav_aid" in wanted_datasets and uav_polars.is_file() and uav_airfoils.is_file():
        uav_cache = dataset_mesh_cache_dir(data_root, "uav_aid", meshing_fp=meshing_fp)[0]
        uav_rows: list[dict[str, str]] = []
        with uav_polars.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cn = f"uav_{int(r['Wing_ID'])}_a{r['AoA']}"
                if cn in wanted_names:
                    uav_rows.append(r)
        uav_warm_tasks: list[tuple[str, str, int, dict[str, str], str, float]] = []
        seen_uav: set[int] = set()
        for r in uav_rows:
            wid = int(r["Wing_ID"])
            gn = f"uav_{wid}"
            cp = uav_cache / f"{gn}.npz"
            if prepare_meshes and wid not in seen_uav:
                seen_uav.add(wid)
                if not _cache_simple_npz_valid(cp, meshing_fp):
                    uav_warm_tasks.append((str(cp), str(uav_root), wid, r, str(meshing_fp), 90.0))
            cm_raw = r.get("Cm_0", "")
            try:
                cm_val = float(cm_raw) if cm_raw not in ("", None) else 0.0
                if not np.isfinite(cm_val):
                    cm_val = 0.0
            except ValueError:
                cm_val = 0.0
            specs.append(
                AeroCaseSpec(
                    dataset="uav_aid",
                    split=f_key,
                    case_name=f"uav_{wid}_a{r['AoA']}",
                    geom_name=gn,
                    alpha_deg=float(r["AoA"]),
                    mach=float(r["Ma"]),
                    reynolds=float(r["Re"]),
                    ref_area=float(r["FullPlanformSurface"]),
                    ref_chord=float(r["MAC"]),
                    ref_point=(0.0, 0.0, 0.0),
                    symmetry=True,
                    loads_rans=(float(r["CL"]), float(r["CD"]), cm_val),
                    integral_mask=(True, True, False),
                    mesh_loader=simple_loaders.setdefault(cp, lambda p=cp: _load_simple_npz_mesh(p)),
                    extra_meta={
                        "geom_entity": gn,
                        "orig_split": "raw",
                        "orig_case_name": f"uav_{wid}_a{r['AoA']}",
                        "scheme": "Fluent_SST",
                        "uav_class": str(r.get("UAVClass", "")),
                    },
                )
            )
        if prepare_meshes and uav_warm_tasks:
            print(f"[track1_cv5:{f_key}] Warming {len(uav_warm_tasks)} UAV-AID half-meshes (workers={mesh_workers}, timeout=90s/wing) ...", flush=True)
            with ThreadPoolExecutor(max_workers=max(1, int(mesh_workers))) as pool:
                for g_name, o_sp, err in pool.map(_warm_uav_one_subprocess, uav_warm_tasks):
                    if err is not None:
                        fold_failures.append({
                            "dataset": "uav_aid",
                            "geom_name": g_name,
                            "orig_split": o_sp,
                            "error": err,
                        })
                        print(f"[track1_cv5:{f_key}] WARN mesh failed uav_aid/{o_sp}/{g_name}: {err}", flush=True)

    # Persist or load per-fold raw-mesh defect exclusions so parent & worker subprocesses match identically.
    if prepare_meshes:
        _save_fold_mesh_failures(out_dir, f_key, fold_failures)
        if fold_failures:
            print(f"[track1_cv5:{f_key}] Isolated {len(fold_failures)} unmeshable raw geometries into mesh_failures.json.", flush=True)
        failed_geoms = {(r["dataset"], r["geom_name"]) for r in fold_failures}
    else:
        saved_rows = _read_mesh_failures(out_dir).get(f_key, [])
        failed_geoms = {(str(r["dataset"]), str(r["geom_name"])) for r in saved_rows}

    if failed_geoms:
        before_n = len(specs)
        specs = [s for s in specs if (s.dataset, s.geom_name) not in failed_geoms]
        print(f"[track1_cv5:{f_key}] Filtered {before_n - len(specs)} cases from {len(failed_geoms)} failed raw meshes.", flush=True)

    ds_cfg: dict[str, object] = {
        "builder": "build_track1_cv5_v1",
        "fold": int(fold_idx),
        "meshing_fp": meshing_fp,
        "bn_mesh_fp": mesh_export_fingerprint(bn_ext / "model.vsp3")["fingerprint"] if (bn_ext / "model.vsp3").is_file() else None,
        "dd_mesh_fp": double_delta_mesh_fingerprint()[1],
    }
    return specs, ds_cfg


def _write_unified_manifest(
    out_dir: Path,
    plan: dict[str, object],
    *,
    built_folds: list[int],
    seed: int,
) -> Path:
    scfg = load_dpanel_solver_config()
    rcfg = load_rans_mesh_smoothing_config()
    shards_root = out_dir / "shards"
    fold_manifests: dict[str, object] = {}
    fold_geoms_map: dict[str, list[str]] = {}
    total_clean = 0
    datasets = sorted({e["dataset"] for e in plan["case_meta"].values()})
    wake_mode = plan.get("wake_mode", TRAINING_WAKE_MODE)
    if wake_mode != TRAINING_WAKE_MODE:
        raise ValueError("Training requires a fixed-wake teacher")
    stats_by_ds = {ds: {"written": 0, "converged": 0, "valid_vjp": 0} for ds in datasets}

    mesh_failures_by_fold = _read_mesh_failures(out_dir)

    # Check every fold on disk (so re-running with --folds 1 keeps fold_0 marked populated=True!)
    for k in range(int(plan.get("n_folds", 5))):
        fk = f"fold_{k}"
        f_dir = shards_root / fk
        idx_path = f_dir / "completed_cases.json"
        sum_path = f_dir / "summary.json"
        planned_n = len(plan.get("folds", {}).get(fk, ()))
        run_sum_info = None
        if sum_path.is_file():
            raw_sum = json.loads(sum_path.read_text(encoding="utf-8"))
            run_sum_info = {
                "solved_this_run": int(raw_sum.get("solved_this_run", 0)),
                "converged_this_run": int(raw_sum.get("converged_this_run", 0)),
                "valid_vjp_this_run": int(raw_sum.get("valid_vjp_this_run", 0)),
                "status_counts": dict(raw_sum.get("status_counts") or {}),
                "n_failures": len(raw_sum.get("failures") or []),
            }
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            sh_list = list(idx.get("shards") or [])
            by_ds: dict[str, int] = defaultdict(int)
            geoms_set: set[str] = set()
            n_cases = 0
            n_vjp = 0
            if idx["config"]["wake_mode"] != wake_mode:
                raise ValueError(f"Mixed wake modes in {fk}")
            written = 0
            for sh in sh_list:
                rows = sh.get("case_status")
                if rows is None:  # Legacy mixed-dataset shards lack per-case status.
                    rows = _case_status(torch.load(f_dir / sh["file"], map_location="cpu", weights_only=True))
                for cn, ok, vjp in rows:
                    cm = plan["case_meta"][cn]
                    if cm["fold"] != k:
                        raise ValueError(f"{cn} is not in {fk}")
                    ds_n = cm["dataset"]
                    stats_by_ds[ds_n]["written"] += 1
                    written += 1
                    if ok:
                        by_ds[ds_n] += 1
                        n_cases += 1
                        stats_by_ds[ds_n]["converged"] += 1
                        stats_by_ds[ds_n]["valid_vjp"] += int(vjp)
                        n_vjp += int(vjp)
                        geoms_set.add(f"{ds_n}:{cm['geom_name']}")
            fold_geoms_map[fk] = sorted(geoms_set)
            total_clean += n_cases
            fold_manifests[fk] = {
                "fold": k,
                "populated": True,
                "dir": str(f_dir),
                "index_sha256": file_sha256(idx_path),
                "planned_cases": planned_n,
                "cases": n_cases,
                "written": written,
                "geoms": len(fold_geoms_map[fk]),
                "valid_vjp": n_vjp,
                "by_dataset": dict(by_ds),
                "run_summary": run_sum_info,
                "shards": [{"file": sh["file"], "sha256": sh["sha256"], "count": sh["count"]} for sh in sh_list],
            }
        else:
            fold_geoms_map[fk] = []
            fold_manifests[fk] = {
                "fold": k,
                "populated": False,
                "dir": str(f_dir),
                "planned_cases": planned_n,
                "cases": 0,
                "geoms": 0,
                "valid_vjp": 0,
                "by_dataset": dict(plan.get("fold_stats", {}).get(fk, {})),
                "run_summary": run_sum_info,
                "shards": [],
            }

        fold_manifests[fk]["planned_by_dataset"] = dict(Counter(
            plan["case_meta"][cn]["dataset"] for cn in plan["folds"][fk]))
    split_hash = hashlib.sha256(json.dumps(fold_geoms_map, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    fp_info = precompute_config_fingerprint({
        "builder": "build_track1_cv5_v1", "seed": seed,
        "indexes": [f.get("index_sha256") for f in fold_manifests.values()]}, wake_mode=wake_mode)
    manifest = {
        "schema": UNIFIED_SCHEMA,
        "wake_mode": wake_mode,
        "dataset_fingerprint": fp_info["fingerprint"],
        "split_hash": split_hash,
        "seed": int(seed),
        "n_folds": int(plan.get("n_folds", 5)),
        "populated_folds": [k for k in range(int(plan.get("n_folds", 5))) if fold_manifests[f"fold_{k}"]["populated"]],
        "dpanel_solver_version": scfg.config_version,
        "dpanel_solver_fp": scfg.fingerprint(),
        "rans_smoothing_fp": rcfg.fingerprint(),
        "datasets": datasets,
        "projection_config": {
            "projection_version": rcfg.projection.projection_version,
            "k_nearest": int(rcfg.projection.k_nearest),
            "normal_weight": float(rcfg.projection.normal_weight),
            "preserve_loads": bool(rcfg.projection.preserve_loads),
        },
        "total_clean_l1_cases": total_clean,
        "total_clean_l1_geoms": sum(len(v) for v in fold_geoms_map.values()),
        "stats_by_dataset": stats_by_ds,
        "mesh_failures": mesh_failures_by_fold,
        "folds": fold_manifests,
        "fold_plan_path": str(out_dir / "fold_plan.json"),
    }
    m_path = out_dir / "unified_cv5_manifest.json"
    with _metadata_file_lock(out_dir, "unified_manifest"):
        tmp = m_path.with_name(f"{m_path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp, m_path)
    print(f"[track1_cv5] Wrote manifest -> {m_path} (populated_folds={manifest['populated_folds']}, total_cases={total_clean})", flush=True)
    return m_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--sa-source", nargs=2, action="append", default=[], metavar=("MANIFEST", "RESULTS"))
    parser.add_argument("--cocoanet-audit", type=Path, help="JSONL from tools.neural.audit_cocoanet")
    parser.add_argument("--datasets", nargs="+", choices=(*DATASET_RAW_SPLITS, "cocoanet"))
    parser.add_argument("--max-geometries-per-fold", type=int, default=0, help="Optional whole-geometry pilot limit")
    parser.add_argument("--wake-mode", choices=(TRAINING_WAKE_MODE,), default=TRAINING_WAKE_MODE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", type=int, default=[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mesh-workers", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--compute-vjp", action="store_true")
    parser.add_argument("--shard-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite-plan", action="store_true")
    parser.add_argument("--plan-only", action="store_true", help="Freeze all source folds without launching DPanel")
    parser.add_argument("--seed-from", type=Path, default=None, help="Optional donor precompute dir to hard-link verified fold_k shards from")
    parser.add_argument("--num-threads", type=int, default=2)
    # Internal subprocess worker flags
    parser.add_argument("--worker-fold", type=int, default=-1)
    parser.add_argument("--worker-rank", type=int, default=-1)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--warm-uav-one", nargs=5, default=None, metavar=("CACHE_NPZ", "UAV_ROOT", "WING_ID", "MESH_FP", "ROW_JSON"))
    args = parser.parse_args()

    if args.warm_uav_one is not None:
        _run_warm_uav_one(*args.warm_uav_one)
        return

    if args.num_threads > 0:
        torch.set_num_threads(int(args.num_threads))

    if args.worker_fold >= 0 and args.worker_rank >= 0:
        plan = json.loads((args.out / "fold_plan.json").read_text(encoding="utf-8"))
        if plan.get("wake_mode", TRAINING_WAKE_MODE) != args.wake_mode:
            raise ValueError("Worker wake mode disagrees with fold plan")
        specs, ds_cfg = _build_fold_specs(
            args.data_root, args.out, plan, int(args.worker_fold),
            mesh_workers=args.mesh_workers, prepare_meshes=False,
        )
        # If fold_k_w0 was seeded from a donor directory, pin all already-seeded geometries to rank 0
        # (which skips them in <1s) and balance only unseeded geometries across all workers.
        seeded_idx_path = args.out / "shards" / f"fold_{args.worker_fold}_w0" / "seeded_cases.json"
        seeded_geoms: set[tuple[str, str]] = set()
        if seeded_idx_path.is_file():
            seeded_saved = json.loads(seeded_idx_path.read_text(encoding="utf-8"))
            seeded_done = set(str(k) for k in seeded_saved.get("seeded_completed", []))
            seeded_geoms = {(s.dataset, s.geom_name) for s in specs if s.case_name in seeded_done}
        uniq_g = sorted({(s.dataset, s.geom_name) for s in specs})
        unseeded_g = [g for g in uniq_g if g not in seeded_geoms]
        my_g = {g for i, g in enumerate(unseeded_g) if i % int(args.num_workers) == int(args.worker_rank)}
        if int(args.worker_rank) == 0 and seeded_geoms:
            my_g |= seeded_geoms
        my_specs = [s for s in specs if (s.dataset, s.geom_name) in my_g]
        split_name = f"fold_{args.worker_fold}_w{args.worker_rank}"
        print(
            f"[track1_cv5:{split_name}] Starting {len(my_specs)} cases across {len(my_g)} geoms "
            f"(seeded_pinned={len(seeded_geoms) if int(args.worker_rank) == 0 else 0}, unseeded_total={len(unseeded_g)}) on device={args.device}",
            flush=True,
        )
        precompute_cases(
            my_specs,
            args.out,
            split_name,
            dataset_config=ds_cfg,
            device=args.device,
            wake_mode=args.wake_mode,
            shard_size=args.shard_size,
            compute_vjp=args.compute_vjp,
            vjp_only_converged=True,
            prefetch_workers=4,
        )
        return

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cocoanet_audit is None:
        default_ca = args.data_root / "cocoanet" / "cocoanet_full.jsonl"
        if default_ca.is_file():
            args.cocoanet_audit = default_ca
    if args.max_geometries_per_fold < 0 or (args.datasets and "cocoanet" in args.datasets and not args.cocoanet_audit):
        parser.error("Require a nonnegative geometry limit and a wall audit when selecting COCOANet")
    if args.overwrite_plan and (args.out / "shards").exists():
        parser.error("Cannot repartition a populated library; use a fresh directory")
    plan = build_or_load_fold_plan(args.data_root, args.out, seed=args.seed, overwrite=args.overwrite_plan,
                                   sa_sources=args.sa_source, wake_mode=args.wake_mode,
                                   cocoanet_audit=args.cocoanet_audit, datasets=args.datasets or (),
                                   max_geometries_per_fold=args.max_geometries_per_fold)
    if args.plan_only:
        return

    for f_idx in args.folds:
        f_key = f"fold_{f_idx}"
        print(f"\n[track1_cv5] === Building {f_key} (wake_mode={args.wake_mode}, compute_vjp={args.compute_vjp}, workers={args.workers}) ===", flush=True)
        published = published_worker_summary(args.out, f_key) is not None
        # Carry forward donor mesh_failures for f_key before warming meshes so known unmeshable STLs are skipped.
        donor_mf_rows: list[dict[str, str]] = []
        if args.seed_from is not None and not published:
            donor_mf_rows = _read_mesh_failures(args.seed_from).get(f_key, [])
            if donor_mf_rows:
                cur_mf = _read_mesh_failures(args.out).get(f_key, [])
                seen_mf = {(str(r.get("dataset")), str(r.get("geom_name"))) for r in cur_mf}
                merged_mf = list(cur_mf)
                for r in donor_mf_rows:
                    if (str(r.get("dataset")), str(r.get("geom_name"))) not in seen_mf:
                        merged_mf.append(r)
                        seen_mf.add((str(r.get("dataset")), str(r.get("geom_name"))))
                _save_fold_mesh_failures(args.out, f_key, merged_mf)
        specs, ds_cfg = _build_fold_specs(
            args.data_root, args.out, plan, int(f_idx),
            mesh_workers=args.mesh_workers, prepare_meshes=not published,
        )
        # Preserve donor mesh_failures merged with any newly discovered failures in f_key.
        if donor_mf_rows and not published:
            cur_mf = _read_mesh_failures(args.out).get(f_key, [])
            seen_mf = {(str(r.get("dataset")), str(r.get("geom_name"))) for r in cur_mf}
            merged_mf = list(cur_mf)
            for r in donor_mf_rows:
                if (str(r.get("dataset")), str(r.get("geom_name"))) not in seen_mf:
                    merged_mf.append(r)
                    seen_mf.add((str(r.get("dataset")), str(r.get("geom_name"))))
            _save_fold_mesh_failures(args.out, f_key, merged_mf)
            bad_donor = {(str(r["dataset"]), str(r["geom_name"])) for r in donor_mf_rows}
            specs = [s for s in specs if (s.dataset, s.geom_name) not in bad_donor]

        # A previously published parallel fold is a completed attempt, even
        # when some cases failed. Preserve its denominator and never re-solve it silently.
        if published and read_published_worker_split(
            args.out, f_key, expected_fp=precompute_config_fingerprint(ds_cfg, wake_mode=args.wake_mode),
            compute_vjp=args.compute_vjp, cases=specs,
        ) is not None:
            print(f"[track1_cv5:{f_key}] Reusing verified published fold.", flush=True)
            continue
        if not specs:
            print(f"[track1_cv5:{f_key}] No specs found; skipping.", flush=True)
            continue

        workers = min(max(1, int(args.workers)), len({(s.dataset, s.geom_name) for s in specs}))
        if args.seed_from is not None and not published:
            _seed_fold_from_donor(
                args.seed_from,
                args.out,
                f_key,
                expected_fp=precompute_config_fingerprint(ds_cfg, wake_mode=args.wake_mode),
                compute_vjp=bool(args.compute_vjp),
                wanted_names={s.case_name for s in specs},
                num_workers=workers,
            )
        shards = args.out / "shards"
        # An interrupted serial split remains serial. Parallel shards are already
        # partitioned by worker count, so changing that count mid-run is unsafe.
        serial_index = shards / f_key / "completed_cases.json"
        if serial_index.is_file():
            workers = 1
        elif workers == 1 and any(shards.glob(f"{f_key}_w*")):
            raise RuntimeError(f"Resume {f_key} with the original parallel worker count")
        if workers == 1:
            summary = precompute_cases(
                specs, args.out, f_key, dataset_config=ds_cfg,
                device=args.device, wake_mode=args.wake_mode, shard_size=args.shard_size,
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
                    sys.executable, "-B", "-u", "-m", "tools.neural.build_track1_cv5",
                    "--data-root", str(args.data_root),
                    "--out", str(args.out),
                    "--worker-fold", str(f_idx),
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
                raise RuntimeError(f"One or more {f_key} worker subprocesses failed: returncodes={rcs}")
            summary = merge_worker_splits(args.out, f_key, workers,
                                          expected_cases={s.case_name for s in specs})

        idx_path = args.out / "shards" / f_key / "completed_cases.json"
        saved = json.loads(idx_path.read_text(encoding="utf-8"))
        # Resume counts must include valid rows already on disk and keep rejected candidates in the denominator.
        n_tot = len(plan["folds"][f_key])
        n_ok = sum(int(sh["converged"]) for sh in saved["shards"])
        n_vjp = sum(int(sh["valid_vjp"]) for sh in saved["shards"])
        print(
            f"[track1_cv5:{f_key}] DONE: converged={n_ok}/{n_tot} "
            f"({100.0 * n_ok / max(n_tot, 1):.2f}%), valid_vjp={n_vjp}, "
            f"new_status_counts={summary.get('status_counts')}, new_failures={len(summary.get('failures') or [])}",
            flush=True,
        )

    _write_unified_manifest(args.out, plan, built_folds=list(args.folds), seed=args.seed)
    print(f"[track1_cv5] All requested folds {args.folds} finished in {time.monotonic() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
