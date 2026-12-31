"""Build grouped RANS folds with fixed-wake DPanel teachers.

Pools all registered default CV5 datasets in ``tools.neural.dataset_registry``
plus optional admitted local STAR-CCM+ cases into one grouped 5-fold CV plan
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
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

import torch

from panel.neural import load_dpanel_solver_config, load_rans_mesh_smoothing_config
from tools.neural.dataset_registry import (
    DATASET_REGISTRY,
    active_source_fingerprints,
    cv5_dataset_keys,
)
from tools.neural.external_adapters import ADAPTER_VERSION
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
from tools.neural.unified_db import (
    UNIFIED_SCHEMA,
    _assign_stratified_5folds,
)

FOLD_PLAN_SCHEMA = "dpanel_track1_fold_plan_v4"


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
    target_keys = tuple(sorted(datasets)) if datasets else cv5_dataset_keys()
    opts: dict[str, object] = {}
    if cocoanet_audit is not None:
        opts["cocoanet_audit"] = cocoanet_audit
    source_fps = active_source_fingerprints(data_root, keys=target_keys, opts=opts)
    q_path = data_root / "unified_rans_v1" / "quarantine_manifest.json"
    q_sha = file_sha256(q_path) if q_path.is_file() else None
    if plan_path.is_file() and not overwrite:
        saved = json.loads(plan_path.read_text(encoding="utf-8"))
        if (
            saved.get("schema") != FOLD_PLAN_SCHEMA
            or saved.get("adapter_version") != ADAPTER_VERSION
            or saved.get("seed") != seed
            or saved.get("n_folds") != n_folds
            or saved.get("sa_sources", []) != sources
            or saved.get("wake_mode", "fixed") != wake_mode
            or saved.get("source_fingerprints") != source_fps
            or saved.get("quarantine_sha256") != q_sha
            or saved.get("selection", dict(datasets=[], max_geometries_per_fold=0)) != selection
        ):
            raise ValueError("Source, adapter version, schema, quarantine manifest, or wake mode changed; use a separate output directory")
        return saved

    quarantine = _load_quarantine_keys(data_root)
    entries: list[dict[str, object]] = []
    excluded_by_ds: dict[str, int] = {}
    for k in target_keys:
        mod = DATASET_REGISTRY.get(k)
        if mod is None or mod.collect_catalog is None:
            continue
        ds_entries, ds_excluded = mod.collect_catalog(data_root, quarantine, opts)
        if datasets and not ds_entries:
            raise ValueError(f"Explicitly requested dataset {k!r} yielded 0 catalog entries under {data_root}")
        entries.extend(ds_entries)
        if ds_excluded:
            excluded_by_ds[mod.key] = ds_excluded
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
        "adapter_version": ADAPTER_VERSION,
        "sa_sources": sources,
        "sa_admission": sa_admission,
        "source_fingerprints": source_fps,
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


def _build_fold_specs(
    data_root: Path,
    out_dir: Path,
    plan: dict[str, object],
    fold_idx: int,
    *,
    mesh_workers: int = 16,
    prepare_meshes: bool = True,
    builder_tag: str = "build_track1_cv5_v2",
    log_prefix: str | None = None,
) -> tuple[list[AeroCaseSpec], dict[str, object]]:
    """Build ``AeroCaseSpec`` items strictly for ``fold_idx`` and warm meshes in parallel."""
    f_key = f"fold_{fold_idx}"
    eff_prefix = log_prefix or f"track1_cv5:{f_key}"
    wanted_names = set(plan["folds"][f_key])
    case_meta = plan["case_meta"]
    wanted_datasets = {case_meta[n]["dataset"] for n in wanted_names}
    source_fps = plan.get("source_fingerprints") or {}
    from tools.neural.mesh_cache import current_meshing_cache_fingerprint

    meshing_fp = current_meshing_cache_fingerprint()
    specs: list[AeroCaseSpec] = []
    fold_failures: list[dict[str, str]] = []
    ds_mesh_fps: dict[str, str] = {}

    if plan.get("sa_sources") and "multiwing_sa_rans" in wanted_datasets:
        for source in plan["sa_sources"]:
            accepted, rejected = _read_sa_source(source, case_filter=wanted_names, split_filter=f_key)
            specs.extend(accepted)
            for row in rejected:
                reasons = [k for k, g in row["gates"].items() if not g["passed"]]
                print(f"[sa_rans] excluded {row['case_id']}: {row.get('reason') or reasons}")
        if {s.case_name for s in specs} != {n for n in wanted_names if case_meta[n]["dataset"] == "multiwing_sa_rans"}:
            raise ValueError("S-A admission changed after planning")

    for ds_key, mod in DATASET_REGISTRY.items():
        if ds_key not in wanted_datasets or mod.build_specs is None:
            continue
        ds_specs, ds_fails, ds_fp = mod.build_specs(
            data_root,
            out_dir,
            f_key,
            wanted_names,
            case_meta,
            meshing_fp,
            prepare_meshes=prepare_meshes,
            mesh_workers=mesh_workers,
            log_prefix=eff_prefix,
            source_fp=source_fps.get(ds_key),
        )
        specs.extend(ds_specs)
        fold_failures.extend(ds_fails)
        if ds_fp is not None:
            ds_mesh_fps[ds_key] = ds_fp

    # Persist or load per-fold raw-mesh defect exclusions so parent & worker subprocesses match identically.
    if prepare_meshes:
        _save_fold_mesh_failures(out_dir, f_key, fold_failures)
        if fold_failures:
            print(f"[{eff_prefix}] Isolated {len(fold_failures)} unmeshable raw geometries into mesh_failures.json.", flush=True)
        failed_geoms = {(r["dataset"], r["geom_name"]) for r in fold_failures}
    else:
        saved_rows = _read_mesh_failures(out_dir).get(f_key, [])
        failed_geoms = {(str(r["dataset"]), str(r["geom_name"])) for r in saved_rows}

    if failed_geoms:
        before_n = len(specs)
        specs = [s for s in specs if (s.dataset, s.geom_name) not in failed_geoms]
        print(f"[{eff_prefix}] Filtered {before_n - len(specs)} cases from {len(failed_geoms)} failed raw meshes.", flush=True)

    ds_cfg: dict[str, object] = {
        "builder": builder_tag,
        "adapter_version": ADAPTER_VERSION,
        "fold": int(fold_idx),
        "meshing_fp": meshing_fp,
        "dataset_mesh_fps": dict(sorted(ds_mesh_fps.items())),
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
        "builder": "build_track1_cv5_v2", "seed": seed,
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
    parser.add_argument("--datasets", nargs="+", choices=cv5_dataset_keys())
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
    args = parser.parse_args()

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
    if args.max_geometries_per_fold < 0:
        parser.error("Require a nonnegative geometry limit")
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
