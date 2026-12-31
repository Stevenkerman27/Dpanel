"""Modular dataset registry shared by CV5 builders, overfit cohorts, mesh cache, and Web UI.

This module MUST stay free of top-level ``torch``, ``numpy``, and ``panel.neural`` imports so
lightweight callers (``tools.web.dataset_cases`` and ``tools.neural.mesh_cache``) can share the
single dataset registry without pulling heavy ML dependencies into the HTTP server process.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Callable


@dataclass(frozen=True)
class DatasetAdapter:
    """Self-contained registration descriptor for one aerodynamic dataset."""

    key: str
    web_label: str
    rel_dir: str
    case_prefixes: tuple[str, ...] = ()
    in_cv5_default: bool = True
    in_overfit_cohort: bool = True
    in_web_catalog: bool = True
    default_overfit_cases: int = 10
    extra_mesh_dep_files: tuple[str, ...] = ()
    source_fingerprint: Callable[[Path, dict[str, object]], object] | None = None
    collect_catalog: Callable[
        [Path, set[tuple[str, str]], dict[str, object]],
        tuple[list[dict[str, object]], int],
    ] | None = None
    build_specs: Callable[..., tuple[list, list[dict[str, str]], str | None]] | None = None
    sample_overfit_cohort: Callable[
        ...,
        tuple[list[dict[str, object]], dict[str, object]],
    ] | None = None
    sample_preview: Callable[..., dict] | None = None


DATASET_REGISTRY: dict[str, DatasetAdapter] = {}


def register_dataset(adapter: DatasetAdapter) -> DatasetAdapter:
    """Register (or replace) a dataset adapter by its unique key."""
    key = str(adapter.key).strip().lower()
    if not key:
        raise ValueError("DatasetAdapter.key must be non-empty")
    for other_key, other in DATASET_REGISTRY.items():
        if other_key == key:
            continue
        overlap = set(adapter.case_prefixes) & set(other.case_prefixes)
        if overlap:
            raise ValueError(f"Duplicate case_prefixes {sorted(overlap)} between {key!r} and {other_key!r}")
    DATASET_REGISTRY[key] = adapter
    return adapter


def cv5_dataset_keys() -> tuple[str, ...]:
    return tuple(k for k, m in DATASET_REGISTRY.items() if m.in_cv5_default)


def overfit_dataset_keys() -> tuple[str, ...]:
    return tuple(k for k, m in DATASET_REGISTRY.items() if m.in_overfit_cohort)


def active_source_fingerprints(
    data_root: Path,
    *,
    keys: tuple[str, ...] | list[str] | None = None,
    opts: dict[str, object] | None = None,
) -> dict[str, object]:
    """Collect per-dataset upstream source fingerprints for registered adapters."""
    opt_map = dict(opts or {})
    target_keys = tuple(keys) if keys is not None else tuple(DATASET_REGISTRY.keys())
    out: dict[str, object] = {}
    for k in target_keys:
        mod = DATASET_REGISTRY.get(str(k))
        if mod is None or mod.source_fingerprint is None:
            continue
        fp = mod.source_fingerprint(Path(data_root), opt_map)
        if fp is not None:
            out[mod.key] = fp
    return out


def resolve_dataset_key(
    dataset: str,
    *,
    geom_name: str | None = None,
    case_name: str | None = None,
    data_root: Path | None = None,
    rng: random.Random | None = None,
) -> str:
    """Resolve explicit dataset key, prefix-matched key, or random available dataset."""
    ds_low = str(dataset or "").strip().lower()
    if ds_low not in ("all", ""):
        return ds_low
    probe = (case_name or geom_name or "").strip()
    if probe:
        matches = [
            (pfx, mod.key)
            for mod in DATASET_REGISTRY.values()
            for pfx in mod.case_prefixes
            if probe.startswith(pfx)
        ]
        if matches:
            return max(matches, key=lambda item: len(item[0]))[1]
        raise ValueError(f"Could not infer dataset from identifier: {probe!r}")
    if data_root is None:
        raise ValueError("data_root is required when dataset='all' without a case/geom identifier")
    dr = Path(data_root)
    available = [
        mod.key
        for mod in DATASET_REGISTRY.values()
        if mod.in_web_catalog and mod.sample_preview is not None and (dr / mod.rel_dir).is_dir()
    ]
    if not available:
        raise FileNotFoundError(f"No dataset directories available under {dr}")
    chooser = rng if rng is not None else random
    return chooser.choice(available)


def _params_sha16(params: dict[str, object]) -> str:
    clean = {str(k): round(float(v), 8) if isinstance(v, (int, float)) else v for k, v in sorted(params.items())}
    return hashlib.sha256(json.dumps(clean, sort_keys=True).encode("utf-8")).hexdigest()[:16]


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


def _sha256_if_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_npz_mesh(path: Path):
    import numpy as np

    with np.load(path, allow_pickle=False) as npz:
        return (
            np.asarray(npz["xyz"], dtype=np.float64),
            np.asarray(npz["faces"], dtype=np.int64),
            {
                "face_component_id": np.asarray(npz["face_component_id"], dtype=np.int64),
                "source_key": str(npz["source_key"]),
            },
        )


def _load_simple_npz_mesh(path: Path):
    import numpy as np

    with np.load(path, allow_pickle=False) as npz:
        return (
            np.asarray(npz["xyz"], dtype=np.float64),
            np.asarray(npz["faces"], dtype=np.int64),
        )


def _save_simple_npz_atomic(out_path: Path, xyz, faces, meshing_fp: str) -> None:
    import numpy as np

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
    import numpy as np

    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as npz:
            return str(npz["meshing_fp"]) == str(expected_fp)
    except Exception:
        return False


# Top-level picklable worker functions for ProcessPoolExecutor (Windows spawn safe).
def _dd_warm_worker(task) -> tuple[str, str, str | None]:
    load_mesh, geom_name, orig_split = task
    try:
        load_mesh()
        return geom_name, orig_split, None
    except Exception as exc:
        return geom_name, orig_split, repr(exc)


def _ow_warm_worker(task) -> tuple[str, str, str | None]:
    from tools.neural.external_adapters import _build_optiwing3d_mesh

    cache_p, coords, spans, te_shifts, half_span, meshing_fp, geom_name, orig_split = task
    cp = Path(cache_p)
    if _cache_simple_npz_valid(cp, meshing_fp):
        return geom_name, orig_split, None
    try:
        xyz, faces = _build_optiwing3d_mesh(coords, spans, te_shifts, half_span=float(half_span))
        _save_simple_npz_atomic(cp, xyz, faces, meshing_fp)
        return geom_name, orig_split, None
    except Exception as exc:
        return geom_name, orig_split, repr(exc)


def _mv_warm_worker(task) -> tuple[str, str, str | None]:
    from tools.neural.external_adapters import _build_delta_wing_mesh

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


def _pw_warm_worker(task) -> tuple[str, str, str | None]:
    from tools.neural.external_adapters import _build_prowim_wing_mesh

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


def _warm_meshes_parallel(
    worker_fn: Callable,
    tasks: list,
    *,
    dataset: str,
    label: str,
    mesh_workers: int,
    log_prefix: str,
) -> list[dict[str, str]]:
    if not tasks:
        return []
    print(f"[{log_prefix}] Warming {len(tasks)} {label} half-meshes (workers={mesh_workers}) ...", flush=True)
    failures: list[dict[str, str]] = []
    with ProcessPoolExecutor(max_workers=min(max(1, int(mesh_workers)), len(tasks))) as pool:
        for g_name, o_sp, err in pool.map(worker_fn, tasks):
            if err is not None:
                failures.append({"dataset": dataset, "geom_name": g_name, "orig_split": o_sp, "error": err})
                print(f"[{log_prefix}] WARN mesh failed {dataset}/{o_sp}/{g_name}: {err}", flush=True)
    return failures


# ---------------------------------------------------------------------------
# 1. BlendedNet
# ---------------------------------------------------------------------------
_BN_SPLITS = ("train", "test")


def _bn_source_fp(data_root: Path, _opts: dict[str, object]) -> dict[str, str] | None:
    bn_ext = data_root / "blendednet" / "extracted"
    if not bn_ext.is_dir():
        return None
    out: dict[str, str] = {}
    for sp in _BN_SPLITS:
        s = _sha256_if_file(bn_ext / sp / "case_data.dat")
        if s is not None:
            out[sp] = s
    return out or None


def _bn_collect_catalog(
    data_root: Path,
    quarantine: set[tuple[str, str]],
    _opts: dict[str, object],
) -> tuple[list[dict[str, object]], int]:
    from tools.neural.blendednet_io import load_blendednet_cases, load_blendednet_geom_params

    bn_ext = data_root / "blendednet" / "extracted"
    if not bn_ext.is_dir():
        return [], 0
    entries: list[dict[str, object]] = []
    excluded = 0
    for sp in _BN_SPLITS:
        if not (bn_ext / sp / "case_data.dat").is_file():
            continue
        gp_map = load_blendednet_geom_params(bn_ext, sp)
        for c in load_blendednet_cases(bn_ext, sp, only_existing_vtk=True):
            if ("blendednet", f"{sp}:{c.case_name}") in quarantine:
                excluded += 1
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
    return entries, excluded


def _bn_build_specs(
    data_root: Path,
    _out_dir: Path,
    f_key: str,
    wanted_names: set[str],
    case_meta: dict[str, dict[str, object]],
    meshing_fp: str,
    *,
    prepare_meshes: bool = True,
    mesh_workers: int = 16,
    log_prefix: str = "dataset",
    source_fp: object = None,
) -> tuple[list, list[dict[str, str]], str | None]:
    del source_fp
    from tools.neural.blendednet_io import (
        export_blendednet_loft_meshes,
        load_blendednet_cases,
        load_blendednet_geom_params,
        mesh_export_fingerprint,
        read_blendednet_vtk,
    )
    from tools.neural.mesh_cache import dataset_mesh_cache_dir
    from tools.neural.precompute_engine import AeroCaseSpec, file_sha256

    bn_ext = data_root / "blendednet" / "extracted"
    if not bn_ext.is_dir():
        return [], [], None
    specs: list = []
    failures: list[dict[str, str]] = []
    for sp in _BN_SPLITS:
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
            print(f"[{log_prefix}] Exporting {len(sub_gp)} BlendedNet ({sp}) half-meshes (workers={mesh_workers}) ...", flush=True)
            try:
                mesh_paths = export_blendednet_loft_meshes(
                    sub_gp, m_dir, vtk_paths=vtk_by_g, data_root=data_root, split=sp,
                    model_vsp3=bn_ext / "model.vsp3",
                    workers=min(max(1, int(mesh_workers)), max(1, len(sub_gp))),
                    overwrite_stale=True,
                )
            except Exception as batch_exc:
                print(f"[{log_prefix}] WARN BlendedNet ({sp}) batch export failed ({batch_exc!r}); retrying per geometry ...", flush=True)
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
                        failures.append({
                            "dataset": "blendednet",
                            "geom_name": f"bn_{sp}_{g}",
                            "orig_split": sp,
                            "error": repr(g_exc),
                        })
                        print(f"[{log_prefix}] WARN mesh failed blendednet/{sp}/{g}: {g_exc!r}", flush=True)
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
    vsp_path = bn_ext / "model.vsp3"
    bn_fp = str(mesh_export_fingerprint(vsp_path)["fingerprint"]) if vsp_path.is_file() else None
    return specs, failures, bn_fp


def _bn_sample_overfit(
    data_root: Path,
    quarantine: set[tuple[str, str]],
    *,
    seed: int,
    n_cases: int,
    **_kw,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    from tools.neural.blendednet_io import load_blendednet_cases, load_blendednet_geom_params

    bn_ext = data_root / "blendednet" / "extracted"
    by_ent: dict[str, list[tuple[str, object, str]]] = defaultdict(list)
    for sp in _BN_SPLITS:
        gp_map = load_blendednet_geom_params(bn_ext, sp)
        for c in load_blendednet_cases(bn_ext, sp, only_existing_vtk=True):
            if ("blendednet", f"{sp}:{c.case_name}") in quarantine or float(c.mach) < 0.0:
                continue
            g_ent = f"bn_gp_{_params_sha16(gp_map[c.geom_name])}"
            by_ent[g_ent].append((sp, c, g_ent))
    elig = sorted(ge for ge, rows in by_ent.items() if len(rows) >= 2)
    random.Random(int(seed) + 202).shuffle(elig)
    n_g = max(1, int(n_cases) // 2)
    picked: list[dict[str, object]] = []
    for ge in sorted(elig[:n_g]):
        rows_s = sorted(by_ent[ge], key=lambda x: (float(x[1].alpha_deg), float(x[1].mach), x[1].case_name))
        for idx in _quantile_indices(len(rows_s), 2):
            sp, c, _ = rows_s[idx]
            picked.append({
                "dataset": "blendednet",
                "orig_split": sp,
                "case_name": f"bn_{sp}_{c.case_name}",
                "geom_name": f"bn_{sp}_{c.geom_name}",
                "geom_entity": ge,
                "alpha_deg": float(c.alpha_deg),
                "mach": float(c.mach),
            })
    return picked, {"eligible_geoms": len(elig), "selected_cases": len(picked)}


# ---------------------------------------------------------------------------
# 2. Double-Delta
# ---------------------------------------------------------------------------
_DD_SPLITS = ("train", "test")


def _dd_source_fp(data_root: Path, _opts: dict[str, object]) -> str | None:
    return _sha256_if_file(data_root / "double_delta" / "dpanel_ready" / "manifest.json")


def _dd_collect_catalog(
    data_root: Path,
    quarantine: set[tuple[str, str]],
    _opts: dict[str, object],
) -> tuple[list[dict[str, object]], int]:
    from tools.neural.external_adapters import double_delta_unique_rows

    dd_manifest = data_root / "double_delta" / "dpanel_ready" / "manifest.json"
    if not dd_manifest.is_file():
        return [], 0
    doc = json.loads(dd_manifest.read_text(encoding="utf-8"))
    entries: list[dict[str, object]] = []
    excluded = 0
    for sp in _DD_SPLITS:
        src_sp = "holdout" if sp == "test" else sp
        if src_sp not in doc.get("splits", {}):
            continue
        for r in double_delta_unique_rows(doc["splits"][src_sp]["records"]):
            spec_cn = f"dd_{sp}_{r['case_name']}"
            if ("double_delta", f"{sp}:{spec_cn}") in quarantine:
                excluded += 1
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
    return entries, excluded


def _dd_build_specs(
    data_root: Path,
    _out_dir: Path,
    f_key: str,
    wanted_names: set[str],
    case_meta: dict[str, dict[str, object]],
    meshing_fp: str,
    *,
    prepare_meshes: bool = True,
    mesh_workers: int = 16,
    log_prefix: str = "dataset",
    source_fp: object = None,
) -> tuple[list, list[dict[str, str]], str | None]:
    del source_fp
    from tools.neural.external_adapters import build_double_delta_specs, double_delta_mesh_fingerprint
    from tools.neural.mesh_cache import dataset_mesh_cache_dir

    dd_root = data_root / "double_delta"
    if not (dd_root / "dpanel_ready" / "manifest.json").is_file():
        return [], [], None
    dd_cache = dataset_mesh_cache_dir(data_root, "double_delta", meshing_fp=meshing_fp)[0]
    specs: list = []
    failures: list[dict[str, str]] = []
    warm_tasks = []
    seen_warm: set[str] = set()
    for sp in _DD_SPLITS:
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
    failures = _warm_meshes_parallel(
        _dd_warm_worker, warm_tasks, dataset="double_delta", label="Double-Delta",
        mesh_workers=mesh_workers, log_prefix=log_prefix,
    )
    return specs, failures, str(double_delta_mesh_fingerprint()[1])


def _dd_sample_overfit(
    data_root: Path,
    quarantine: set[tuple[str, str]],
    *,
    seed: int,
    n_cases: int,
    **_kw,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    from tools.neural.external_adapters import double_delta_unique_rows

    dd_doc = json.loads((data_root / "double_delta" / "dpanel_ready" / "manifest.json").read_text(encoding="utf-8"))
    by_ent: dict[str, list[tuple[str, dict, str]]] = defaultdict(list)
    for sp in _DD_SPLITS:
        src_sp = "holdout" if sp == "test" else sp
        for r in double_delta_unique_rows(dd_doc["splits"][src_sp]["records"]):
            spec_cn = f"dd_{sp}_{r['case_name']}"
            if ("double_delta", f"{sp}:{spec_cn}") in quarantine or float(r["mach"]) < 0.0:
                continue
            dv = {str(k): float(v) for k, v in (r.get("design_vars") or {}).items()}
            ge = f"dd_dv_{_params_sha16(dv)}" if dv else f"dd_{r['geom_name']}"
            by_ent[ge].append((sp, r, spec_cn))
    elig = sorted(ge for ge, rows in by_ent.items() if len(rows) >= 2)
    random.Random(int(seed) + 303).shuffle(elig)
    n_g = max(1, int(n_cases) // 2)
    picked: list[dict[str, object]] = []
    for ge in sorted(elig[:n_g]):
        rows_s = sorted(by_ent[ge], key=lambda x: (float(x[1]["alpha_deg"]), x[2]))
        for idx in _quantile_indices(len(rows_s), 2):
            sp, r, spec_cn = rows_s[idx]
            picked.append({
                "dataset": "double_delta",
                "orig_split": sp,
                "case_name": spec_cn,
                "geom_name": f"dd_{r['geom_name']}",
                "geom_entity": ge,
                "alpha_deg": float(r["alpha_deg"]),
                "mach": float(r["mach"]),
            })
    return picked, {"eligible_geoms": len(elig), "selected_cases": len(picked)}


# ---------------------------------------------------------------------------
# 3. OptiWing3D
# ---------------------------------------------------------------------------
_OW_SPLITS = ("train", "val", "test")


def _ow_source_fp(data_root: Path, _opts: dict[str, object]) -> str | None:
    return _sha256_if_file(data_root / "optiwing3d" / "dpanel_ready" / "manifest.json")


def _ow_collect_catalog(
    data_root: Path,
    quarantine: set[tuple[str, str]],
    _opts: dict[str, object],
) -> tuple[list[dict[str, object]], int]:
    from panel.neural import DEFAULT_SHOCK_MACH_THRESHOLD
    from tools.neural.external_adapters import build_optiwing3d_specs

    ow_root = data_root / "optiwing3d"
    if not (ow_root / "dpanel_ready" / "manifest.json").is_file():
        return [], 0
    entries: list[dict[str, object]] = []
    excluded = 0
    for sp in _OW_SPLITS:
        specs, _ = build_optiwing3d_specs(ow_root, sp)
        for s in specs:
            if (
                ("optiwing3d", f"{sp}:{s.case_name}") in quarantine
                or float((s.extra_meta or {}).get("max_local_mach", 0.0)) >= DEFAULT_SHOCK_MACH_THRESHOLD
            ):
                excluded += 1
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
    return entries, excluded


def _ow_build_specs(
    data_root: Path,
    _out_dir: Path,
    f_key: str,
    wanted_names: set[str],
    _case_meta: dict[str, dict[str, object]],
    meshing_fp: str,
    *,
    prepare_meshes: bool = True,
    mesh_workers: int = 16,
    log_prefix: str = "dataset",
    source_fp: object = None,
) -> tuple[list, list[dict[str, str]], str | None]:
    del source_fp
    import numpy as np

    from tools.neural.external_adapters import (
        OPTIWING3D_CAD_HALF_SPAN,
        build_optiwing3d_specs,
        optiwing3d_split_npz_path,
    )
    from tools.neural.mesh_cache import dataset_mesh_cache_dir

    ow_root = data_root / "optiwing3d"
    if not (ow_root / "dpanel_ready" / "manifest.json").is_file():
        return [], [], None
    ow_cache, ow_fp = dataset_mesh_cache_dir(data_root, "optiwing3d", meshing_fp=meshing_fp)
    specs: list = []
    failures: list[dict[str, str]] = []
    warm_tasks = []
    seen: set[str] = set()
    loaders: dict[Path, Callable] = {}
    for sp in _OW_SPLITS:
        raw_specs, _ = build_optiwing3d_specs(ow_root, sp)
        kept = [s for s in raw_specs if s.case_name in wanted_names]
        if not kept:
            continue
        ow_arrays = None
        if prepare_meshes:
            with np.load(optiwing3d_split_npz_path(ow_root, sp), allow_pickle=True) as ow_npz:
                ow_arrays = (
                    np.asarray(ow_npz["coords"], dtype=np.float32),
                    np.asarray(ow_npz["span_stations"], dtype=np.float32),
                    np.asarray(ow_npz["te_shifts"], dtype=np.float32),
                )
        for s in kept:
            cp = ow_cache / f"{s.geom_name}.npz"
            if prepare_meshes and s.geom_name not in seen:
                seen.add(s.geom_name)
                if not _cache_simple_npz_valid(cp, ow_fp):
                    row_idx = int(s.case_name.rsplit("_r", 1)[1])
                    assert ow_arrays is not None
                    warm_tasks.append((
                        str(cp),
                        ow_arrays[0][row_idx].copy(),
                        ow_arrays[1][row_idx].copy(),
                        ow_arrays[2][row_idx].copy(),
                        float(OPTIWING3D_CAD_HALF_SPAN),
                        str(ow_fp),
                        s.geom_name,
                        sp,
                    ))
            s.mesh_loader = loaders.setdefault(cp, lambda p=cp: _load_simple_npz_mesh(p))
            em = dict(s.extra_meta or {})
            em["orig_split"] = sp
            em["orig_case_name"] = s.case_name
            em["scheme"] = "ADflow"
            s.split = f_key
            s.extra_meta = em
            specs.append(s)
    failures = _warm_meshes_parallel(
        _ow_warm_worker, warm_tasks, dataset="optiwing3d", label="OptiWing3D",
        mesh_workers=mesh_workers, log_prefix=log_prefix,
    )
    return specs, failures, str(ow_fp)


def _ow_sample_overfit(
    data_root: Path,
    quarantine: set[tuple[str, str]],
    *,
    n_cases: int,
    **_kw,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    from panel.neural import DEFAULT_SHOCK_MACH_THRESHOLD
    from tools.neural.external_adapters import build_optiwing3d_specs

    ow_root = data_root / "optiwing3d"
    ow_all: list[tuple[str, object, str]] = []
    for sp in _OW_SPLITS:
        specs_sp, _ = build_optiwing3d_specs(ow_root, sp)
        for s in specs_sp:
            if ("optiwing3d", f"{sp}:{s.case_name}") in quarantine:
                continue
            if float((s.extra_meta or {}).get("max_local_mach", 0.0)) < DEFAULT_SHOCK_MACH_THRESHOLD:
                ge = str((s.extra_meta or {}).get("geom_entity", s.geom_name))
                ow_all.append((sp, s, ge))
    ow_all.sort(key=lambda x: (float(x[1].mach), float(x[1].alpha_deg), x[1].case_name))
    used_ge: set[str] = set()
    picked: list[dict[str, object]] = []
    for idx in _quantile_indices(len(ow_all), int(n_cases)):
        best_j = idx
        for delta in range(len(ow_all)):
            for cand in (idx + delta, idx - delta):
                if 0 <= cand < len(ow_all) and ow_all[cand][2] not in used_ge:
                    best_j = cand
                    break
            if ow_all[best_j][2] not in used_ge:
                break
        sp, s, ge = ow_all[best_j]
        used_ge.add(ge)
        picked.append({
            "dataset": "optiwing3d",
            "orig_split": sp,
            "case_name": s.case_name,
            "geom_name": s.geom_name,
            "geom_entity": ge,
            "alpha_deg": float(s.alpha_deg),
            "mach": float(s.mach),
        })
    return picked, {"eligible_cases": len(ow_all), "selected_cases": len(picked)}


# ---------------------------------------------------------------------------
# 4. MF-VortexNet
# ---------------------------------------------------------------------------
_MV_SPLITS = ("train", "val")


def _mv_source_fp(data_root: Path, _opts: dict[str, object]) -> str | None:
    return _sha256_if_file(data_root / "mf_vortexnet" / "dpanel_ready" / "manifest.json")


def _mv_collect_catalog(
    data_root: Path,
    quarantine: set[tuple[str, str]],
    _opts: dict[str, object],
) -> tuple[list[dict[str, object]], int]:
    from tools.neural.external_adapters import build_mf_vortexnet_specs

    mv_root = data_root / "mf_vortexnet"
    if not (mv_root / "dpanel_ready" / "manifest.json").is_file():
        return [], 0
    entries: list[dict[str, object]] = []
    excluded = 0
    for sp in _MV_SPLITS:
        specs, _ = build_mf_vortexnet_specs(mv_root, sp)
        for s in specs:
            if ("mf_vortexnet", f"{sp}:{s.case_name}") in quarantine:
                excluded += 1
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
    return entries, excluded


def _mv_build_specs(
    data_root: Path,
    _out_dir: Path,
    f_key: str,
    wanted_names: set[str],
    _case_meta: dict[str, dict[str, object]],
    meshing_fp: str,
    *,
    prepare_meshes: bool = True,
    mesh_workers: int = 16,
    log_prefix: str = "dataset",
    source_fp: object = None,
) -> tuple[list, list[dict[str, str]], str | None]:
    del source_fp
    from tools.neural.external_adapters import _mf_vortexnet_pkl_meta, build_mf_vortexnet_specs
    from tools.neural.mesh_cache import dataset_mesh_cache_dir

    mv_root = data_root / "mf_vortexnet"
    if not (mv_root / "dpanel_ready" / "manifest.json").is_file():
        return [], [], None
    mv_cache, mv_fp = dataset_mesh_cache_dir(data_root, "mf_vortexnet", meshing_fp=meshing_fp)
    mv_pkl_meta = _mf_vortexnet_pkl_meta(mv_root) if prepare_meshes else None
    specs: list = []
    failures: list[dict[str, str]] = []
    warm_tasks = []
    seen: set[str] = set()
    loaders: dict[Path, Callable] = {}
    for sp in _MV_SPLITS:
        raw_specs, _ = build_mf_vortexnet_specs(mv_root, sp)
        for s in raw_specs:
            if s.case_name not in wanted_names:
                continue
            cp = mv_cache / f"{s.geom_name}.npz"
            em = dict(s.extra_meta or {})
            if prepare_meshes and s.geom_name not in seen:
                seen.add(s.geom_name)
                if not _cache_simple_npz_valid(cp, mv_fp):
                    raw_gid = s.geom_name[4:] if s.geom_name.startswith("mfv_") else s.geom_name
                    assert mv_pkl_meta is not None
                    gm = mv_pkl_meta[(sp, raw_gid)]
                    warm_tasks.append((
                        str(cp),
                        float(em["sweep_deg"]),
                        str(em["naca"]),
                        float(gm["c_root"]),
                        float(gm["b_half"]),
                        str(mv_fp),
                        s.geom_name,
                        sp,
                    ))
            s.mesh_loader = loaders.setdefault(cp, lambda p=cp: _load_simple_npz_mesh(p))
            em["orig_split"] = sp
            em["orig_case_name"] = s.case_name
            em["scheme"] = "CFD_VortexNet"
            s.split = f_key
            s.extra_meta = em
            specs.append(s)
    failures = _warm_meshes_parallel(
        _mv_warm_worker, warm_tasks, dataset="mf_vortexnet", label="MF-VortexNet",
        mesh_workers=mesh_workers, log_prefix=log_prefix,
    )
    return specs, failures, str(mv_fp)


def _mv_sample_overfit(
    data_root: Path,
    quarantine: set[tuple[str, str]],
    *,
    seed: int,
    n_cases: int,
    **_kw,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    from tools.neural.external_adapters import build_mf_vortexnet_specs

    mv_root = data_root / "mf_vortexnet"
    by_ent: dict[str, list[tuple[str, object]]] = defaultdict(list)
    for sp in _MV_SPLITS:
        specs_sp, _ = build_mf_vortexnet_specs(mv_root, sp)
        for s in specs_sp:
            if ("mf_vortexnet", f"{sp}:{s.case_name}") in quarantine or float(s.mach) < 0.0:
                continue
            ge = str((s.extra_meta or {}).get("geom_entity", s.geom_name))
            by_ent[ge].append((sp, s))
    elig = sorted(ge for ge, rows in by_ent.items() if len(rows) >= 2)
    random.Random(int(seed) + 505).shuffle(elig)
    n_g = max(1, int(n_cases) // 2)
    picked: list[dict[str, object]] = []
    for ge in sorted(elig[:n_g]):
        rows_s = sorted(by_ent[ge], key=lambda x: (float(x[1].alpha_deg), x[1].case_name))
        n_r = len(rows_s)
        i_lo = max(0, min(n_r - 2, int(round(0.25 * (n_r - 1)))))
        i_hi = max(i_lo + 1, min(n_r - 1, int(round(0.80 * (n_r - 1)))))
        for idx in (i_lo, i_hi):
            sp, s = rows_s[idx]
            picked.append({
                "dataset": "mf_vortexnet",
                "orig_split": sp,
                "case_name": s.case_name,
                "geom_name": s.geom_name,
                "geom_entity": ge,
                "alpha_deg": float(s.alpha_deg),
                "mach": float(s.mach),
            })
    return picked, {"eligible_geoms": len(elig), "selected_cases": len(picked)}


# ---------------------------------------------------------------------------
# 5. COCOANet
# ---------------------------------------------------------------------------
def _cocoa_resolve_audit(data_root: Path, opts: dict[str, object]) -> Path:
    raw = opts.get("cocoanet_audit")
    if raw is not None:
        explicit = Path(raw)
        if not explicit.is_file():
            raise FileNotFoundError(f"Explicit cocoanet_audit file not found: {explicit}")
        return explicit
    return data_root / "cocoanet" / "cocoanet_full.jsonl"


def _cocoa_source_fp(data_root: Path, opts: dict[str, object]) -> dict[str, str] | None:
    root = data_root / "cocoanet"
    audit_path = _cocoa_resolve_audit(data_root, opts)
    csv_path = root / "dataset_samples.csv"
    if not (audit_path.is_file() and csv_path.is_file()):
        return None
    audit_sha = _sha256_if_file(audit_path)
    csv_sha = _sha256_if_file(csv_path)
    assert audit_sha is not None and csv_sha is not None
    return {
        "audit_path": str(audit_path.resolve()),
        "audit_sha256": audit_sha,
        "catalog_sha256": csv_sha,
    }


def _cocoa_collect_catalog(
    data_root: Path,
    quarantine: set[tuple[str, str]],
    opts: dict[str, object],
) -> tuple[list[dict[str, object]], int]:
    from tools.neural.cocoanet_io import case_name, read_cocoanet_catalog
    from tools.neural.precompute_engine import file_sha256

    root = data_root / "cocoanet"
    audit_path = _cocoa_resolve_audit(data_root, opts)
    if not (audit_path.is_file() and (root / "dataset_samples.csv").is_file()):
        return [], 0
    hashes: dict[str, str] = {}
    entries: list[dict[str, object]] = []
    excluded = 0
    for row in read_cocoanet_catalog(root):
        name, geom = case_name(row), f"cocoa_{row['case_id']}"
        if ("cocoanet", name) in quarantine or ("cocoanet", f"raw:{name}") in quarantine:
            excluded += 1
            continue
        if geom not in hashes:
            stl = root / f"case_{row['case_id']}" / f"design_{row['case_id']}.stl"
            hashes[geom] = file_sha256(stl) if stl.is_file() else f"missing:{geom}"
        entries.append(
            {
                "dataset": "cocoanet",
                "orig_split": "raw",
                "case_name": name,
                "geom_name": geom,
                "geom_entity": geom,
                "mesh_sha16": hashes[geom],
            }
        )
    return entries, excluded


def _cocoa_build_specs(
    data_root: Path,
    out_dir: Path,
    f_key: str,
    wanted_names: set[str],
    case_meta: dict[str, dict[str, object]],
    meshing_fp: str,
    *,
    prepare_meshes: bool = True,
    mesh_workers: int = 16,
    log_prefix: str = "dataset",
    source_fp: dict[str, object] | None = None,
) -> tuple[list, list[dict[str, str]], str | None]:
    from tools.neural.cocoanet_io import build_cocoanet_specs
    from tools.neural.precompute_engine import file_sha256

    root = data_root / "cocoanet"
    if isinstance(source_fp, dict) and source_fp.get("audit_path"):
        audit_path = Path(str(source_fp["audit_path"]))
        if (
            file_sha256(audit_path) != source_fp.get("audit_sha256")
            or file_sha256(root / "dataset_samples.csv") != source_fp.get("catalog_sha256")
        ):
            raise ValueError("COCOANet wall audit or catalog changed after planning")
    else:
        audit_path = root / "cocoanet_full.jsonl"
    if not audit_path.is_file():
        return [], [], None
    if prepare_meshes:
        print(f"[{log_prefix}] Warming COCOANet half-meshes (workers={mesh_workers}) ...", flush=True)
        with ProcessPoolExecutor(max_workers=max(1, int(mesh_workers))) as pool:
            cocoa_specs, rejected = build_cocoanet_specs(root, audit_path, wanted_names, f_key, meshing_fp, pool=pool)
        failures = [r for r in rejected if "case_name" not in r]
        (out_dir / f"cocoanet_admission_{f_key}.json").write_text(
            json.dumps(
                {
                    "candidates": sum(1 for n in wanted_names if case_meta[n]["dataset"] == "cocoanet"),
                    "admitted": len(cocoa_specs),
                    "rejected": rejected,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    else:
        cocoa_specs, _ = build_cocoanet_specs(root, audit_path, wanted_names, f_key, meshing_fp)
        failures = []
    return cocoa_specs, failures, str(meshing_fp)


def _cocoa_sample_overfit(
    data_root: Path,
    quarantine: set[tuple[str, str]],
    *,
    seed: int,
    n_cases: int,
    opts: dict[str, object] | None = None,
    **_kw,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    from panel.neural import DEFAULT_SHOCK_MACH_THRESHOLD
    from tools.neural.cocoanet_io import _flow as _cocoa_flow, case_name as _cocoa_case_name, read_cocoanet_catalog

    cocoa_root = data_root / "cocoanet"
    audit_path = _cocoa_resolve_audit(data_root, opts or {})
    audits: dict[tuple[str, str], dict] = {}
    with audit_path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if "error" not in r:
                audits[(str(r["case_id"]), str(r["run_id"]))] = r
    by_geom: dict[str, list[tuple[float, float, dict]]] = defaultdict(list)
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
        cn_cand = _cocoa_case_name(row)
        if ("cocoanet", cn_cand) in quarantine or ("cocoanet", f"raw:{cn_cand}") in quarantine:
            continue
        if not (0.0 <= mach < DEFAULT_SHOCK_MACH_THRESHOLD and re_val > 0.0):
            continue
        by_geom[cid].append((float(row["alpha_deg"]), float(mach), row))

    runs_per_geom = 4
    n_geoms = max(1, int(n_cases) // runs_per_geom)
    eligible = sorted(cid for cid, rows in by_geom.items() if len(rows) >= runs_per_geom)
    random.Random(int(seed) + 101).shuffle(eligible)
    chosen = sorted(eligible[:n_geoms], key=int)
    picked: list[dict[str, object]] = []
    for cid in chosen:
        rows_s = sorted(by_geom[cid], key=lambda x: (x[0], x[1], int(x[2]["run_id"])))
        for idx in _quantile_indices(len(rows_s), runs_per_geom):
            a_val, m_val, r_obj = rows_s[idx]
            gn = f"cocoa_{cid}"
            picked.append({
                "dataset": "cocoanet",
                "orig_split": "raw",
                "case_name": _cocoa_case_name(r_obj),
                "geom_name": gn,
                "geom_entity": gn,
                "alpha_deg": a_val,
                "mach": round(m_val, 5),
            })
    return picked, {
        "eligible_geoms_ge4": len(eligible),
        "selected_geoms": len(chosen),
        "selected_cases": len(picked),
    }


# ---------------------------------------------------------------------------
# 6. TUD-PROWIM-CAMB (external zero-shot wind-tunnel benchmark)
# ---------------------------------------------------------------------------
def _pw_source_fp(data_root: Path, _opts: dict[str, object]) -> str | None:
    return _sha256_if_file(data_root / "wind_tunnel" / "tud_prowim_camb" / "clean_wing_manifest.json")


def _pw_build_specs(
    data_root: Path,
    _out_dir: Path,
    f_key: str,
    wanted_names: set[str],
    _case_meta: dict[str, dict[str, object]],
    meshing_fp: str,
    *,
    prepare_meshes: bool = True,
    mesh_workers: int = 16,
    log_prefix: str = "dataset",
    source_fp: object = None,
) -> tuple[list, list[dict[str, str]], str | None]:
    del source_fp
    from tools.neural.external_adapters import build_prowim_specs
    from tools.neural.mesh_cache import dataset_mesh_cache_dir

    pw_root = data_root / "wind_tunnel" / "tud_prowim_camb"
    manifest_p = pw_root / "clean_wing_manifest.json"
    if not manifest_p.is_file():
        return [], [], None
    pw_cache, pw_fp = dataset_mesh_cache_dir(data_root, "prowim", meshing_fp=meshing_fp)
    pw_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    pw_dims = {
        f"prowim_model2_{cfg['layout']}": (float(cfg["semi_span"]), float(cfg["chord"]))
        for cfg in pw_manifest["configs"].values()
    }
    raw_specs, _ = build_prowim_specs(pw_root, "all")
    specs: list = []
    failures: list[dict[str, str]] = []
    warm_tasks = []
    seen: set[str] = set()
    loaders: dict[Path, Callable] = {}
    for s in raw_specs:
        if s.case_name not in wanted_names:
            continue
        cp = pw_cache / f"{s.geom_name}.npz"
        if prepare_meshes and s.geom_name not in seen:
            seen.add(s.geom_name)
            if not _cache_simple_npz_valid(cp, pw_fp):
                ss, ch = pw_dims[s.geom_name]
                warm_tasks.append((str(cp), ss, ch, str(pw_fp), s.geom_name))
        s.mesh_loader = loaders.setdefault(cp, lambda p=cp: _load_simple_npz_mesh(p))
        s.split = f_key
        specs.append(s)
    failures = _warm_meshes_parallel(
        _pw_warm_worker, warm_tasks, dataset="prowim", label="PROWIM",
        mesh_workers=mesh_workers, log_prefix=log_prefix,
    )
    return specs, failures, str(pw_fp)


def _pw_sample_overfit(
    data_root: Path,
    _quarantine: set[tuple[str, str]],
    *,
    n_cases: int,
    **_kw,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    from tools.neural.external_adapters import build_prowim_specs

    pw_root = data_root / "wind_tunnel" / "tud_prowim_camb"
    pw_specs_all, _ = build_prowim_specs(pw_root, "all")
    by_layout: dict[str, list] = defaultdict(list)
    for s in pw_specs_all:
        by_layout[str((s.extra_meta or {}).get("layout", "conventional"))].append(s)
    n_per_lay = max(1, int(n_cases) // max(1, len(by_layout)))
    picked: list[dict[str, object]] = []
    for lay in sorted(by_layout):
        rows_s = sorted(by_layout[lay], key=lambda x: (float(x.alpha_deg), float(x.reynolds), x.case_name))
        for idx in _quantile_indices(len(rows_s), n_per_lay):
            s = rows_s[idx]
            picked.append({
                "dataset": "prowim",
                "orig_split": "all",
                "case_name": s.case_name,
                "geom_name": s.geom_name,
                "geom_entity": s.geom_name,
                "alpha_deg": float(s.alpha_deg),
                "mach": float(s.mach),
            })
    return picked, {"eligible_cases": len(pw_specs_all), "selected_cases": len(picked)}


def _make_preview_delegator(fn_name: str):
    def _preview(data_root: Path, rng, *, geom_name, case_name, t0: float, state=None, include_wake: bool = True) -> dict:
        import tools.neural.sample_dataset_case as sdc

        return getattr(sdc, fn_name)(
            data_root, rng, geom_name=geom_name, case_name=case_name,
            t0=t0, state=state, include_wake=include_wake,
        )

    return _preview


def _cocoa_sample_preview(
    data_root: Path,
    rng,
    *,
    geom_name,
    case_name,
    t0: float,
    state=None,
    include_wake: bool = True,
) -> dict:
    from tools.neural.raw_dataset_preview import sample
    import tools.neural.sample_dataset_case as sdc

    st = state if state is not None else sdc._DEFAULT_STATE
    raw = sample(data_root / "cocoanet", "cocoanet", rng, geom_name, case_name, st.preview_cache)
    return sdc._build_preview_payload(**raw, t0=t0, include_wake=include_wake)


# Register canonical active datasets in order.
register_dataset(DatasetAdapter(
    key="blendednet",
    web_label="BlendedNet · BWB 翼身融合（8,543 · 随机）",
    rel_dir="blendednet",
    case_prefixes=("bn_", "case_", "geom_"),
    in_cv5_default=True,
    in_overfit_cohort=True,
    source_fingerprint=_bn_source_fp,
    collect_catalog=_bn_collect_catalog,
    build_specs=_bn_build_specs,
    sample_overfit_cohort=_bn_sample_overfit,
    sample_preview=_make_preview_delegator("_preview_blendednet"),
))
register_dataset(DatasetAdapter(
    key="double_delta",
    web_label="Double-Delta · 双三角翼（2,335 · 随机）",
    rel_dir="double_delta",
    case_prefixes=("dd_",),
    in_cv5_default=True,
    in_overfit_cohort=True,
    source_fingerprint=_dd_source_fp,
    collect_catalog=_dd_collect_catalog,
    build_specs=_dd_build_specs,
    sample_overfit_cohort=_dd_sample_overfit,
    sample_preview=_make_preview_delegator("_preview_double_delta"),
))
register_dataset(DatasetAdapter(
    key="optiwing3d",
    web_label="OptiWing3D · 三维优化翼（804 · 随机）",
    rel_dir="optiwing3d",
    case_prefixes=("ow3d_",),
    in_cv5_default=True,
    in_overfit_cohort=True,
    extra_mesh_dep_files=("tools/neural/external_adapters.py",),
    source_fingerprint=_ow_source_fp,
    collect_catalog=_ow_collect_catalog,
    build_specs=_ow_build_specs,
    sample_overfit_cohort=_ow_sample_overfit,
    sample_preview=_make_preview_delegator("_preview_optiwing3d"),
))
register_dataset(DatasetAdapter(
    key="mf_vortexnet",
    web_label="MF-VortexNet · 多保真涡流（608 · 随机）",
    rel_dir="mf_vortexnet",
    case_prefixes=("mfv_",),
    in_cv5_default=True,
    in_overfit_cohort=True,
    extra_mesh_dep_files=("tools/neural/external_adapters.py",),
    source_fingerprint=_mv_source_fp,
    collect_catalog=_mv_collect_catalog,
    build_specs=_mv_build_specs,
    sample_overfit_cohort=_mv_sample_overfit,
    sample_preview=_make_preview_delegator("_preview_mf_vortexnet"),
))
register_dataset(DatasetAdapter(
    key="cocoanet",
    web_label="COCOANet · 整机（压力场与载荷）",
    rel_dir="cocoanet",
    case_prefixes=("cocoa_",),
    in_cv5_default=True,
    in_overfit_cohort=True,
    default_overfit_cases=100,
    source_fingerprint=_cocoa_source_fp,
    collect_catalog=_cocoa_collect_catalog,
    build_specs=_cocoa_build_specs,
    sample_overfit_cohort=_cocoa_sample_overfit,
    sample_preview=_cocoa_sample_preview,
))
register_dataset(DatasetAdapter(
    key="prowim",
    web_label="PROWIM 风洞 · 零样本外推（随机）",
    rel_dir="wind_tunnel/tud_prowim_camb",
    case_prefixes=("prowim_",),
    in_cv5_default=False,
    in_overfit_cohort=True,
    extra_mesh_dep_files=("tools/neural/external_adapters.py", "panel/naca6_series.py"),
    source_fingerprint=_pw_source_fp,
    build_specs=_pw_build_specs,
    sample_overfit_cohort=_pw_sample_overfit,
    sample_preview=_make_preview_delegator("_preview_prowim"),
))
