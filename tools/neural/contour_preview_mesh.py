"""Geometry-only mesh pipeline for live Web comparisons."""
from __future__ import annotations

from collections.abc import Callable
import hashlib
from pathlib import Path

from panel.contour_skin import mesh_contour_skin
from panel.universal_mesher import Geometry3D, exposed_skin
from tools.neural.mesh_cache import (
    _file_sha256_16,
    _safe_cache_stem,
    current_meshing_cache_fingerprint,
    load_cached_mesh,
    save_cached_mesh_atomic,
)

MESHER = "gmsh_contour_metric"
SOURCE_SAMPLING = 1.4
_ROOT = Path(__file__).resolve().parents[2]
_CACHE = _ROOT / "runs" / "web" / "dataset_contour_cache"


def fingerprint() -> str:
    sources = (
        "panel/contour_skin.py", "panel/metric_skin.py", "panel/half_surface_mesh.py",
        "panel/loft_mesh.py", "panel/naca6_series.py", "tools/neural/external_adapters.py", "tools/neural/raw_dataset_preview.py",
        "tools/neural/audit_cocoanet.py", "tools/neural/sample_dataset_case.py",
        "tools/neural/contour_preview_mesh.py",
    )
    inputs = [current_meshing_cache_fingerprint(), *(_file_sha256_16(_ROOT / s) for s in sources)]
    return hashlib.sha256(":".join(inputs).encode()).hexdigest()[:16]


def from_geometry(geometry: Geometry3D, *, return_meta: bool = False):
    return mesh_contour_skin(*exposed_skin(geometry, sampling=SOURCE_SAMPLING), return_meta=return_meta)


def load_dataset_mesh(dataset: str, geometry_name: str, source_key: str, build: Callable[[], tuple]):
    """Cache exterior meshes only; source pressure and live solves use the returned faces."""
    fp = fingerprint()
    stem = hashlib.sha256(source_key.encode()).hexdigest()
    path = _CACHE / _safe_cache_stem(dataset) / f"{stem}.npz"
    hit = load_cached_mesh(path, source_key=source_key, meshing_fp=fp)
    if hit is not None:
        xyz, faces, _ = hit
        return xyz, faces
    try:
        xyz, faces = build()
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"{dataset}/{geometry_name}: {MESHER} 网格未通过：{exc}") from exc
    save_cached_mesh_atomic(path, xyz, faces, source_key=source_key, meshing_fp=fp)
    return xyz, faces
