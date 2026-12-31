"""Single latest-only unified mesh cache for DPanel datasets and Web UI previews.

Every dataset keeps exactly one cache directory under ``<data_root>/panel_mesh_cache/<dataset>/``
guarded by ``cache_meta.json``. Whenever the meshing config or mesher source code fingerprint
changes, stale entries (and any legacy sibling cache directories such as ``precomputed_v3``)
are purged automatically so disk and Web UI always reflect the sole latest mesher.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import uuid
from typing import Callable

import numpy as np

from panel.neural.rans_config import load_rans_mesh_smoothing_config
from panel.skin_mesh import smooth_patches
from panel.solver_config import load_dpanel_solver_config

UNIFIED_CACHE_SCHEMA = "dpanel_unified_mesh_cache_v1"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _file_sha256_16(path: Path) -> str:
    if not path.is_file():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def current_meshing_cache_fingerprint() -> str:
    """Fingerprint combining meshing JSON config and core mesher source code digests."""
    cfg_fp = load_rans_mesh_smoothing_config().meshing_fingerprint()
    payload = {
        "schema": UNIFIED_CACHE_SCHEMA,
        "cfg_fp": str(cfg_fp),
        "contour_skin_sha16": _file_sha256_16(_REPO_ROOT / "panel" / "contour_skin.py"),
        "metric_skin_sha16": _file_sha256_16(_REPO_ROOT / "panel" / "metric_skin.py"),
        "skin_mesh_sha16": _file_sha256_16(_REPO_ROOT / "panel" / "skin_mesh.py"),
        "universal_mesher_sha16": _file_sha256_16(_REPO_ROOT / "panel" / "universal_mesher.py"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def dataset_effective_meshing_fp(dataset: str, meshing_fp: str | None = None) -> str:
    """Return effective cache fingerprint, mixing adapter-declared dependency digests."""
    from tools.neural.dataset_registry import DATASET_REGISTRY

    base_fp = current_meshing_cache_fingerprint() if meshing_fp is None else str(meshing_fp)
    mod = DATASET_REGISTRY.get(str(dataset).strip().lower())
    if mod is None or not mod.extra_mesh_dep_files:
        return base_fp
    payload = {
        "base_fp": base_fp,
        "deps": {rel: _file_sha256_16(_REPO_ROOT / rel) for rel in mod.extra_mesh_dep_files},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def current_web_sampler_fingerprint() -> str:
    """Fingerprint identifying active meshing, solver, and Web preview sampler code."""
    payload = {
        "meshing_cache_fp": current_meshing_cache_fingerprint(),
        "contour_skin_sha16": _file_sha256_16(_REPO_ROOT / "panel" / "contour_skin.py"),
        "metric_skin_sha16": _file_sha256_16(_REPO_ROOT / "panel" / "metric_skin.py"),
        "solver_fp": str(load_dpanel_solver_config().fingerprint()),
        "automatic_wake_sha16": _file_sha256_16(_REPO_ROOT / "panel" / "automatic_wake.py"),
        "w1_collision_sha16": _file_sha256_16(_REPO_ROOT / "panel" / "p1_wake_collision_w1.py"),
        "compact_wake_sha16": _file_sha256_16(_REPO_ROOT / "panel" / "p1_compact_wake.py"),
        "exact_bridge_sha16": _file_sha256_16(_REPO_ROOT / "panel" / "neural" / "exact_bridge.py"),
        "neural_features_sha16": _file_sha256_16(_REPO_ROOT / "panel" / "neural" / "features.py"),
        "external_adapters_sha16": _file_sha256_16(_REPO_ROOT / "tools" / "neural" / "external_adapters.py"),
        "naca6_series_sha16": _file_sha256_16(_REPO_ROOT / "panel" / "naca6_series.py"),
        "dataset_registry_sha16": _file_sha256_16(_REPO_ROOT / "tools" / "neural" / "dataset_registry.py"),
        "sample_dataset_case_sha16": _file_sha256_16(_REPO_ROOT / "tools" / "neural" / "sample_dataset_case.py"),
        "raw_dataset_preview_sha16": _file_sha256_16(_REPO_ROOT / "tools" / "neural" / "raw_dataset_preview.py"),
        "live_fixed_preview_sha16": _file_sha256_16(_REPO_ROOT / "tools" / "neural" / "live_fixed_preview.py"),
        "wake_display_sha16": _file_sha256_16(_REPO_ROOT / "tools" / "web" / "wake_display.py"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _safe_cache_stem(geom_key: str) -> str:
    cleaned = _SAFE_KEY_RE.sub("_", str(geom_key)).strip("._")
    if not cleaned:
        raise ValueError(f"Invalid mesh cache key: {geom_key!r}")
    return cleaned


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        shutil.rmtree(path, ignore_errors=True)


def _write_meta_atomic(meta_path: Path, expected_fp: str) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = meta_path.with_name(f"{meta_path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(
        json.dumps({"schema": UNIFIED_CACHE_SCHEMA, "meshing_fp": str(expected_fp)}, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, meta_path)


def ensure_latest_cache_dir(
    cache_dir: Path,
    expected_fp: str,
    *,
    purge_legacy_siblings: tuple[Path, ...] = (),
) -> Path:
    """Ensure ``cache_dir`` contains only entries matching ``expected_fp``."""
    cdir = Path(cache_dir)
    fp = str(expected_fp)
    cdir.mkdir(parents=True, exist_ok=True)
    meta_path = cdir / "cache_meta.json"
    matches = False
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            matches = (
                meta.get("schema") == UNIFIED_CACHE_SCHEMA
                and str(meta.get("meshing_fp", "")) == fp
            )
        except Exception:
            matches = False

    if not matches:
        for entry in list(cdir.iterdir()):
            if entry.name == "cache_meta.json":
                continue
            if entry.is_dir() or entry.suffix in (".npz", ".json", ".tmp"):
                _remove_path(entry)
        for leg in purge_legacy_siblings:
            lp = Path(leg)
            if lp.exists() and lp.resolve() != cdir.resolve():
                _remove_path(lp)
        _write_meta_atomic(meta_path, fp)
    elif purge_legacy_siblings:
        for leg in purge_legacy_siblings:
            lp = Path(leg)
            if lp.exists() and lp.resolve() != cdir.resolve():
                _remove_path(lp)
    return cdir


def dataset_mesh_cache_dir(
    data_root: Path,
    dataset: str,
    *,
    meshing_fp: str | None = None,
) -> tuple[Path, str]:
    """Return the sole latest-only mesh cache directory for ``dataset`` and its active fingerprint."""
    from tools.neural.dataset_registry import DATASET_REGISTRY

    dr = Path(data_root)
    ds = str(dataset).strip().lower()
    fp = dataset_effective_meshing_fp(ds, meshing_fp)
    siblings: list[Path] = [dr / ds / "precomputed_v3"]
    mod = DATASET_REGISTRY.get(ds)
    if mod is not None:
        siblings.append(dr / mod.rel_dir / "precomputed_v2")
        siblings.append(dr / mod.rel_dir / "precomputed_v3")
    cdir = ensure_latest_cache_dir(
        dr / "panel_mesh_cache" / ds,
        fp,
        purge_legacy_siblings=tuple(dict.fromkeys(siblings)),
    )
    return cdir, fp


def save_cached_mesh_atomic(
    cache_path: Path,
    xyz: np.ndarray,
    faces: np.ndarray,
    *,
    source_key: str,
    meshing_fp: str,
    components: np.ndarray | None = None,
) -> np.ndarray:
    """Atomically store one cached surface mesh ``.npz`` matching the unified schema."""
    x_arr = np.asarray(xyz, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    if components is None:
        _, comp_arr = smooth_patches(x_arr, f_arr)
    else:
        comp_arr = np.asarray(components, dtype=np.int64)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npz")
    np.savez_compressed(
        tmp,
        xyz=x_arr,
        faces=f_arr,
        components=comp_arr,
        source_key=np.asarray(str(source_key)),
        meshing_fp=np.asarray(str(meshing_fp)),
    )
    os.replace(tmp, cache_path)
    return comp_arr


def load_cached_mesh(
    cache_path: Path,
    *,
    source_key: str,
    meshing_fp: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Load cached ``(xyz, faces, components)`` iff both ``meshing_fp`` and ``source_key`` match."""
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as d:
            if str(d["meshing_fp"]) != str(meshing_fp):
                return None
            if str(d["source_key"]) != str(source_key):
                return None
            xyz = np.asarray(d["xyz"], dtype=np.float64)
            faces = np.asarray(d["faces"], dtype=np.int64)
            comp = np.asarray(d["components"], dtype=np.int64) if "components" in d else np.asarray(d["face_component_id"], dtype=np.int64)
            return xyz, faces, comp
    except Exception:
        return None


def load_or_build_cached_mesh(
    data_root: Path,
    dataset: str,
    geom_key: str,
    source_key: str,
    builder_fn: Callable[[], tuple],
    *,
    meshing_fp: str | None = None,
    return_meta: bool = False,
):
    """Fetch a mesh from the sole latest-only dataset cache, or build and save it atomically."""
    cdir, fp = dataset_mesh_cache_dir(data_root, dataset, meshing_fp=meshing_fp)
    cpath = cdir / f"{_safe_cache_stem(geom_key)}.npz"
    hit = load_cached_mesh(cpath, source_key=source_key, meshing_fp=fp)
    if hit is not None:
        xyz, faces, comp = hit
        if return_meta:
            return xyz, faces, {"face_component_id": comp, "source_key": str(source_key), "cache_hit": True}
        return xyz, faces

    built = builder_fn()
    if len(built) == 3:
        xyz, faces, b_meta = built
        comp_raw = b_meta.get("face_component_id") if isinstance(b_meta, dict) else None
    elif len(built) == 2:
        xyz, faces = built
        b_meta = {}
        comp_raw = None
    else:
        raise ValueError(f"Expected builder_fn to return 2- or 3-tuple, got length {len(built)}")

    comp = save_cached_mesh_atomic(
        cpath,
        xyz,
        faces,
        source_key=source_key,
        meshing_fp=fp,
        components=comp_raw,
    )
    if return_meta:
        meta_out = dict(b_meta) if isinstance(b_meta, dict) else {}
        meta_out.setdefault("face_component_id", comp)
        meta_out["source_key"] = str(source_key)
        meta_out["cache_hit"] = False
        return np.asarray(xyz, dtype=np.float64), np.asarray(faces, dtype=np.int64), meta_out
    return np.asarray(xyz, dtype=np.float64), np.asarray(faces, dtype=np.int64)
