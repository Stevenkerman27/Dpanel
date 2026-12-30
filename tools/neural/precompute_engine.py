"""Dataset-agnostic resumable GPU precomputation engine for DPanel P3.

Runs exact DPanel free-wake / fixed-wake baselines (and optional frozen-wake
exact vertex-coordinate VJP ``d(CL, CDp, CMy)/dxyz``) on ANY closed-surface
aerodynamic dataset (BlendedNet, PROWIM, SHIFT-Wing, MF-VortexNet, or pure
synthetic DPanel geometries without RANS labels).

Each dataset adapter only produces a list of ``AeroCaseSpec`` descriptors
(mesh loader, reference frame, flow conditions, and optional RANS surface,
sparse pressure-tap, or integral targets); all DPanel meshing, wake solving,
VJP differentiation, load-preserving 6D projection, content-addressed
fingerprinting, and atomic manifest-verified sharding live here.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4
import threading
import time

import numpy as np
import torch

from panel.neural import (
    DPanelSolverConfig,
    RansMeshSmoothingConfig,
    build_panel_mesh,
    compact_surface_mesh,
    compute_exact_panel_load_gradients,
    compute_surface_loads_np,
    face_connected_components,
    face_neighbors_k3,
    load_dpanel_solver_config,
    load_rans_mesh_smoothing_config,
    project_surface_rans_to_panel,
    solve_exact_panel_outlet,
)
from panel.neural.exact_bridge import FIXED_TEACHER_FIELD_POLICY, panel_state_acceptance, panel_teacher_acceptance

# Training uses Track 1. Free-wake solves remain available for independent studies.
TRAINING_WAKE_MODE = "fixed"
PRECOMPUTE_SCHEMA = "dpanel_p3_precompute_v2"
PROJECTION_VERSION = load_rans_mesh_smoothing_config().projection.projection_version
SOLVER_CODE_VERSION = load_dpanel_solver_config().solver_code_version


@dataclass
class AeroCaseSpec:
    """Dataset-agnostic description of one aerodynamic case to precompute with DPanel."""

    dataset: str
    split: str
    case_name: str
    geom_name: str
    alpha_deg: float
    mach: float
    reynolds: float
    mesh_loader: Callable[[], tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict]]
    alt_kft: float = 0.0
    ref_area: float = 1.0
    ref_chord: float = 1.0
    ref_point: tuple[float, float, float] = (0.0, 0.0, 0.0)
    symmetry: bool = True
    loads_rans: tuple[float, float, float] | None = None
    integral_mask: tuple[bool, bool, bool] = (True, True, True)
    surface_loader: Callable[[], dict[str, np.ndarray]] | None = None
    surface_content_hash: str | None = None
    tap_face_idx: np.ndarray | None = None
    tap_weights: np.ndarray | None = None
    tap_cp: np.ndarray | None = None
    tap_mask: np.ndarray | None = None
    tap_loader: Callable[[np.ndarray, np.ndarray], dict[str, np.ndarray]] | None = None
    tap_content_hash: str | None = None
    extra_meta: dict[str, object] | None = None
    projected_surface: dict | None = None
    shape_gradient_target: bool = True

    @property
    def panel_mach(self) -> float:
        """Explicit panel condition; fixed-wake teachers default to incompressible 0.0 while retaining RANS Mach."""
        return _effective_panel_mach(self, TRAINING_WAKE_MODE)

    @property
    def disks(self):
        from panel.actuator_disk import coerce_disks, disks_symmetry_error
        meta = self.extra_meta or {}
        disks = coerce_disks(meta.get("dpanel_disks"))
        if bool(disks) != bool(meta.get("prop_active")) or disks_symmetry_error(disks):
            raise ValueError("Powered case requires consistent symmetric actuator disk definitions")
        return disks


def _effective_panel_mach(spec: AeroCaseSpec, wake_mode: str) -> float:
    """Resolve panel-solver Mach for a case/wake mode (fixed-wake teacher defaults to 0.0)."""
    meta = spec.extra_meta or {}
    if "panel_mach" in meta:
        return float(meta["panel_mach"])
    return 0.0 if str(wake_mode) == "fixed" else float(spec.mach)


DISK_TEACHER = "direct_disk_wall_mean_axial_v2"


def valid_half_case(rec: dict) -> bool:
    """Shared input checks, independent of the panel solution's success."""
    xyz = rec.get("xyz")
    meta = rec.get("meta") or {}
    if bool(meta.get("prop_active")) != bool(meta.get("dpanel_disks")):
        return False
    if meta.get("prop_active"):
        prop = rec.get("propulsion") or {}
        if (rec.get("disk_teacher") != DISK_TEACHER or rec.get("panel_mach") != 0.
                or not prop.get("disks") or prop.get("coupling") not in ("one_way", "two_way")
                or (prop["coupling"] == "two_way" and rec.get("wake_mode") == "fixed"
                    and prop.get("coupling_converged") is not True)):
            return False
        nf = len(rec["faces"])
        for key, shape in (("disk_vel", (nf, 3)), ("disk_dcp0", (nf,))):
            value = rec.get(key)
            if not torch.is_tensor(value) or tuple(value.shape) != shape or not torch.isfinite(value).all():
                return False
    return (rec.get("half_model") is True and rec.get("symmetry") is True
            and rec.get("symmetry_factor") == 2.0 and xyz is not None and len(xyz) > 0
            and bool((torch.as_tensor(xyz)[:, 1] >= -1e-7).all()))


def valid_panel_teacher(rec: dict, expected_wake_mode: str | None = None) -> bool:
    """Validate a panel teacher record for the requested wake mode (fixed or free)."""
    wm = str(rec.get("wake_mode", ""))
    st = str(rec.get("free_wake_status", ""))
    if expected_wake_mode is None:
        mode_ok = (wm == "fixed" and st == "fixed_completed") or (
            wm in ("free_filament", "free_sheet") and st == "completed"
        )
    elif expected_wake_mode == "fixed":
        mode_ok = (wm == "fixed" and st == "fixed_completed")
    elif expected_wake_mode in ("free_filament", "free_sheet"):
        mode_ok = (wm == expected_wake_mode and st == "completed")
    else:
        raise ValueError(f"Unsupported expected_wake_mode {expected_wake_mode!r}")
    return (
        mode_ok
        and rec.get("converged") is True
        and rec.get("has_panel_valid") is True
        and valid_half_case(rec)
    )


def valid_free_teacher(rec: dict) -> bool:
    """Backward-compatible validator requiring a converged free-filament teacher."""
    return valid_panel_teacher(rec, expected_wake_mode="free_filament")


def valid_teacher_vjp(rec: dict, expected_wake_mode: str | None = None) -> bool:
    grad = rec.get("load_grad_xyz")
    return (
        valid_panel_teacher(rec, expected_wake_mode=expected_wake_mode)
        and rec.get("has_valid_vjp") is True
        and torch.is_tensor(grad)
        and tuple(grad.shape) == (3, len(rec["xyz"]), 3)
        and bool(torch.isfinite(grad).all())
    )


def file_sha256(path: Path) -> str:
    """Compute hex SHA-256 of a file in streaming 1 MB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mesh_content_sha16(xyz: np.ndarray, faces: np.ndarray) -> str:
    """Canonical content hash of compacted surface mesh coordinates and connectivity."""
    x_arr = np.ascontiguousarray(np.round(np.asarray(xyz, dtype=np.float64), 8))
    f_arr = np.ascontiguousarray(np.asarray(faces, dtype=np.int64))
    h = hashlib.sha256()
    h.update(f"{x_arr.shape}|{f_arr.shape}|".encode("utf-8"))
    h.update(x_arr.tobytes())
    h.update(f_arr.tobytes())
    return h.hexdigest()[:16]


def _case_status(rows):
    return [[r["case_name"], valid_panel_teacher(r), valid_teacher_vjp(r)] for r in rows]


def _array_hash(arr: np.ndarray | None) -> str | None:
    if arr is None:
        return None
    a = np.ascontiguousarray(np.asarray(arr))
    return hashlib.sha256(f"{a.dtype}|{a.shape}|".encode("utf-8") + a.tobytes()).hexdigest()[:16]


def _mesh_identity(xyz, faces, metadata):
    mesh_sha = mesh_content_sha16(xyz, faces)
    if not metadata:
        return mesh_sha, None
    part_sha = _array_hash(metadata[0].get("face_component_id"))
    return mesh_sha, (metadata[0].get("source_key"), part_sha)


def _load_compact_case_mesh(spec: AeroCaseSpec):
    xyz_raw, faces_raw, *metadata = spec.mesh_loader()
    xyz, faces, _ = compact_surface_mesh(xyz_raw, faces_raw)
    return xyz, faces, metadata


def _load_mesh_identity(spec: AeroCaseSpec):
    xyz, faces, metadata = _load_compact_case_mesh(spec)
    return _mesh_identity(xyz, faces, metadata)


def case_content_signature(c: AeroCaseSpec, mesh_sha16: str, provenance=None) -> str:
    """Deterministic per-case content hash binding flow, ref frame, mesh, and label inputs."""
    payload = {
        "dataset": str(c.dataset),
        "split": str(c.split),
        "case_name": str(c.case_name),
        "geom_name": str(c.geom_name),
        "alpha_deg": round(float(c.alpha_deg), 9),
        "mach": round(float(c.mach), 9),
        "reynolds": round(float(c.reynolds), 6),
        "alt_kft": round(float(c.alt_kft), 6),
        "ref_area": round(float(c.ref_area), 9),
        "ref_chord": round(float(c.ref_chord), 9),
        "ref_point": [round(float(v), 9) for v in c.ref_point],
        "symmetry": bool(c.symmetry),
        "mesh_sha16": str(mesh_sha16),
        "mesh_provenance": provenance,
        "loads_rans": [round(float(v), 9) for v in c.loads_rans] if c.loads_rans is not None else None,
        "integral_mask": [bool(v) for v in c.integral_mask] if c.loads_rans is not None else None,
        "has_surface_loader": bool(c.surface_loader is not None),
        "surface_content_hash": str(c.surface_content_hash) if c.surface_content_hash is not None else None,
        "tap_face_idx_sha16": _array_hash(c.tap_face_idx),
        "tap_weights_sha16": _array_hash(c.tap_weights),
        "tap_cp_sha16": _array_hash(c.tap_cp),
        "tap_mask_sha16": _array_hash(c.tap_mask),
    }
    if c.tap_loader is not None or c.tap_content_hash is not None:
        payload["has_tap_loader"] = bool(c.tap_loader is not None)
        payload["tap_content_hash"] = str(c.tap_content_hash) if c.tap_content_hash is not None else None
    if c.extra_meta is not None:
        payload["extra_meta"] = c.extra_meta
        if c.extra_meta.get("prop_active"):
            payload["disk_teacher"] = DISK_TEACHER
    if not c.shape_gradient_target:
        payload["shape_gradient_target"] = False
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def precompute_config_fingerprint(
    dataset_config: dict[str, object],
    *,
    wake_mode: str | None = None,
    iterations: int | None = None,
    max_nfev: int | None = None,
    core_radius: float | None = None,
    wake_panels: int | None = None,
    wake_chords: float | None = None,
    preserve_loads: bool | None = None,
    rans_smoothing_config: RansMeshSmoothingConfig | None = None,
    solver_config: DPanelSolverConfig | None = None,
) -> dict[str, object]:
    """Deterministic fingerprint binding dataset mesh config + DPanel solver & projection versions."""
    rcfg = rans_smoothing_config if rans_smoothing_config is not None else load_rans_mesh_smoothing_config()
    scfg = solver_config if solver_config is not None else load_dpanel_solver_config()
    p_cfg = rcfg.projection
    fw_cfg = scfg.free_wake
    vc_cfg = scfg.vortex_core
    wm_cfg = scfg.wake_mesh
    eff_preserve = p_cfg.preserve_loads if preserve_loads is None else bool(preserve_loads)
    eff_wake_mode = TRAINING_WAKE_MODE if wake_mode is None else str(wake_mode)
    eff_iters = fw_cfg.iterations if iterations is None else int(iterations)
    eff_max_nfev = fw_cfg.max_nfev if max_nfev is None else int(max_nfev)
    eff_core_radius = vc_cfg.core_radius if core_radius is None else float(core_radius)
    eff_wake_panels = wm_cfg.wake_panels if wake_panels is None else int(wake_panels)
    eff_wake_chords = wm_cfg.wake_chords if wake_chords is None else float(wake_chords)
    payload: dict[str, object] = {
        "schema": PRECOMPUTE_SCHEMA,
        "solver_version": scfg.solver_code_version,
        "dpanel_solver_version": scfg.config_version,
        "dpanel_solver_fp": scfg.fingerprint(),
        "dataset_config": dataset_config,
        "projection_version": p_cfg.projection_version,
        "half_wall_policy": "clip_positive_support_v1",
        "projection_k_nearest": int(p_cfg.k_nearest),
        "projection_normal_weight": round(float(p_cfg.normal_weight), 6),
        "projection_idw_power": round(float(p_cfg.idw_power), 6),
        "rans_smoothing_version": rcfg.config_version,
        "rans_smoothing_fp": rcfg.fingerprint(),
        "preserve_loads": bool(eff_preserve),
        "wake_mode": eff_wake_mode,
        "iterations": int(eff_iters),
        "max_nfev": int(eff_max_nfev),
        "core_mode": str(vc_cfg.core_mode),
        "core_radius": round(float(eff_core_radius), 6),
        "ribbon_spacing_floor_scale": round(float(vc_cfg.ribbon_spacing_floor_scale), 6),
        "min_core_ref_ratio": round(float(vc_cfg.min_core_ref_ratio), 6),
        "max_core_ref_ratio": round(float(vc_cfg.max_core_ref_ratio), 6),
        "subdivisions": int(vc_cfg.subdivisions),
        "diffusion": round(float(vc_cfg.diffusion), 6),
        "inter_group_core_scale": round(float(vc_cfg.inter_group_core_scale), 6),
        "relaxation": round(float(fw_cfg.relaxation), 6),
        "anderson_m": int(fw_cfg.anderson_m),
        "intersection_guard": bool(fw_cfg.intersection_guard),
        "wall_clearance": round(float(fw_cfg.wall_clearance), 6),
        "wake_panels": int(eff_wake_panels),
        "wake_chords": round(float(eff_wake_chords), 6),
    }
    if eff_wake_mode == TRAINING_WAKE_MODE:
        payload["fixed_wake_mirror_bridge_policy"] = "raw_exterior_te_and_root_v4"
        payload["te_sampling_policy"] = "paired_incident_edges_v1"
        payload["fixed_teacher_field_policy"] = FIXED_TEACHER_FIELD_POLICY
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    payload["fingerprint"] = digest
    return payload


def _compute_panel_projected_loads(
    xyz: np.ndarray,
    faces: np.ndarray,
    cp: np.ndarray,
    cf: np.ndarray,
    alpha_deg: float,
    *,
    ref_area: float,
    ref_chord: float,
    ref_point: tuple[float, float, float],
) -> tuple[float, float, float]:
    tris = xyz[faces]
    centers = tris.mean(axis=1)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norm
    normals = cross / np.maximum(norm[:, None], 1e-30)
    scale = max(float(np.ptp(tris.reshape(-1, 3), axis=0).max()), 1e-6)
    is_half = bool(
        len(centers) > 0
        and float(centers[:, 1].min()) >= -1e-4 * scale
        and float(centers[:, 1].max()) > 1e-3 * scale
    )
    res = compute_surface_loads_np(
        centers,
        normals,
        areas,
        cp,
        cf,
        alpha_deg,
        ref_area=ref_area,
        ref_chord=ref_chord,
        ref_point=ref_point,
        symmetry_factor=(2.0 if is_half else 1.0),
    )
    return res["CL"], res["CD"], res["CMy"]


def _verify_existing_shards(split_dir: Path, saved: dict) -> list[dict]:
    """Verify manifest-indexed shards exist, match SHA-256 (when present), and have no orphans."""
    existing_shards = list(saved.get("shards", []))
    indexed_names = [str(sh["file"]) for sh in existing_shards]
    if len(set(indexed_names)) != len(indexed_names):
        raise RuntimeError(f"Duplicate shard file entries in manifest {split_dir / 'completed_cases.json'}")
    on_disk = sorted(p.name for p in split_dir.glob("shard_*.pt"))
    indexed_set = set(indexed_names)
    orphans = [name for name in on_disk if name not in indexed_set]
    if orphans:
        raise RuntimeError(
            f"Found unregistered orphan shard files in {split_dir}: {orphans[:5]}. "
            "Refusing to silently mix unindexed shards."
        )
    for sh in existing_shards:
        sp = split_dir / str(sh["file"])
        if not sp.exists():
            raise RuntimeError(f"Manifest-listed shard is missing on disk: {sp}")
        if "sha256" in sh and sh["sha256"]:
            actual = file_sha256(sp)
            if actual != str(sh["sha256"]):
                raise RuntimeError(
                    f"Shard checksum mismatch for {sp}: manifest={sh['sha256']} vs disk={actual}"
                )
    return existing_shards


def _write_index_atomic(
    index_path: Path,
    *,
    expected_fp: dict[str, object],
    compute_vjp: bool,
    done_cases: set[str],
    case_signatures: dict[str, str],
    existing_shards: list[dict],
) -> None:
    tmp_idx = index_path.with_suffix(".json.tmp")
    tmp_idx.write_text(
        json.dumps(
            {
                "schema": PRECOMPUTE_SCHEMA,
                "fingerprint": expected_fp["fingerprint"],
                "config": expected_fp,
                "compute_vjp": bool(compute_vjp),
                "completed": sorted(done_cases),
                "case_signatures": {k: case_signatures[k] for k in sorted(case_signatures)},
                "shards": existing_shards,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(tmp_idx, index_path)


def precompute_cases(
    cases: list[AeroCaseSpec],
    out_dir: Path,
    split: str,
    *,
    dataset_config: dict[str, object],
    device: str = "cuda",
    wake_mode: str | None = None,
    iterations: int | None = None,
    max_nfev: int | None = None,
    core_radius: float | None = None,
    wake_panels: int | None = None,
    wake_chords: float | None = None,
    shard_size: int = 64,
    preserve_loads: bool | None = None,
    rans_smoothing_config: RansMeshSmoothingConfig | None = None,
    solver_config: DPanelSolverConfig | None = None,
    compute_vjp: bool = False,
    vjp_only_converged: bool = True,
    backfill_vjp: bool = False,
    max_geom_cache: int = 16,
    max_op_geoms: int = 2,
    max_mach_per_geom: int = 4,
    prefetch_workers: int = 4,
) -> dict[str, object]:
    """Run resumable, content-verified DPanel precomputation on generic ``AeroCaseSpec`` items."""
    if not cases:
        print(f"[precompute:{split}] No cases supplied.", flush=True)
        return {"split": split, "cases": 0, "shards": []}

    seen_input_names: set[str] = set()
    for c in cases:
        if c.case_name in seen_input_names:
            raise ValueError(f"Duplicate case_name {c.case_name!r} in input cases for split {split!r}")
        seen_input_names.add(c.case_name)

    rcfg = rans_smoothing_config if rans_smoothing_config is not None else load_rans_mesh_smoothing_config()
    scfg = solver_config if solver_config is not None else load_dpanel_solver_config()
    eff_preserve = rcfg.projection.preserve_loads if preserve_loads is None else bool(preserve_loads)
    eff_wake_mode = TRAINING_WAKE_MODE if wake_mode is None else str(wake_mode)
    eff_iters = scfg.free_wake.iterations if iterations is None else int(iterations)
    eff_max_nfev = scfg.free_wake.max_nfev if max_nfev is None else int(max_nfev)
    eff_core_radius = scfg.vortex_core.core_radius if core_radius is None else float(core_radius)
    eff_wake_panels = scfg.wake_mesh.wake_panels if wake_panels is None else int(wake_panels)
    eff_wake_chords = scfg.wake_mesh.wake_chords if wake_chords is None else float(wake_chords)
    expected_fp = precompute_config_fingerprint(
        dataset_config,
        wake_mode=eff_wake_mode,
        iterations=eff_iters,
        max_nfev=eff_max_nfev,
        core_radius=eff_core_radius,
        wake_panels=eff_wake_panels,
        wake_chords=eff_wake_chords,
        preserve_loads=eff_preserve,
        rans_smoothing_config=rcfg,
        solver_config=scfg,
    )

    split_dir = Path(out_dir) / "shards" / split
    split_dir.mkdir(parents=True, exist_ok=True)
    index_path = split_dir / "completed_cases.json"
    done_cases: set[str] = set()
    case_signatures: dict[str, str] = {}
    existing_shards: list[dict] = []
    need_vjp_backfill = False

    if index_path.exists():
        saved = json.loads(index_path.read_text(encoding="utf-8"))
        saved_fp = saved.get("fingerprint")
        if saved_fp != expected_fp["fingerprint"]:
            raise RuntimeError(
                f"Precompute fingerprint mismatch in {split_dir}: saved={saved_fp!r} vs "
                f"expected={expected_fp['fingerprint']!r}. Refusing to mix incompatible shards; "
                "use a fresh --out directory."
            )
        existing_shards = _verify_existing_shards(split_dir, saved)
        if compute_vjp and not saved.get("compute_vjp", False):
            if not backfill_vjp:
                raise RuntimeError(
                    f"Existing shards in {split_dir} were computed with compute_vjp=False; "
                    "refusing to silently mix VJP and non-VJP shards. Pass backfill_vjp=True "
                    "to backfill missing VJPs or use a fresh --out directory."
                )
            need_vjp_backfill = True
        elif compute_vjp and backfill_vjp:
            need_vjp_backfill = True
        done_cases = set(saved.get("completed", []))
        case_signatures = {str(k): str(v) for k, v in saved.get("case_signatures", {}).items()}
    elif list(split_dir.glob("shard_*.pt")):
        raise RuntimeError(
            f"Found unindexed shard_*.pt files without completed_cases.json fingerprint in {split_dir}."
        )

    geom_lock = threading.Lock()
    per_geom_locks: dict[str, threading.Lock] = {}
    geom_cache: OrderedDict[str, tuple[np.ndarray, np.ndarray, str, torch.Tensor, torch.Tensor, torch.Tensor, object]] = (
        OrderedDict()
    )
    mesh_sha_cache: dict[str, tuple] = {}
    mesh_rejections: dict[str, str] = {}
    op_cache_by_geom: OrderedDict[str, OrderedDict[tuple, object]] = OrderedDict()
    adj_op_cache_by_geom: OrderedDict[str, dict] = OrderedDict()

    def _geom_key(spec: AeroCaseSpec) -> str:
        return f"{spec.geom_name}|{spec.ref_area!r}|{spec.ref_chord!r}|{spec.ref_point}|{spec.symmetry}|{id(spec.mesh_loader)}"

    def _get_adj_op_cache(spec: AeroCaseSpec) -> dict:
        key = f"{_geom_key(spec)}|{_effective_panel_mach(spec, eff_wake_mode)!r}"
        if eff_wake_mode == "fixed" and key not in adj_op_cache_by_geom:
            adj_op_cache_by_geom.clear()
        if key in adj_op_cache_by_geom:
            adj_op_cache_by_geom.move_to_end(key)
            return adj_op_cache_by_geom[key]
        inner: dict = {}
        adj_op_cache_by_geom[key] = inner
        while len(adj_op_cache_by_geom) > max(1, int(max_op_geoms)):
            adj_op_cache_by_geom.popitem(last=False)
        return inner

    def _get_op_cache(spec: AeroCaseSpec) -> dict:
        key = _geom_key(spec)
        if eff_wake_mode == "fixed":
            # Only the current group needs a dense factorization: inputs are
            # sorted by geometry and effective panel Mach before the sequential solve loop.
            key = f"{key}|{_effective_panel_mach(spec, eff_wake_mode)!r}"
            if key not in op_cache_by_geom:
                op_cache_by_geom.clear()
        if key in op_cache_by_geom:
            op_cache_by_geom.move_to_end(key)
            inner = op_cache_by_geom[key]
        else:
            inner = OrderedDict()
            op_cache_by_geom[key] = inner
            while len(op_cache_by_geom) > max(1, int(max_op_geoms)):
                op_cache_by_geom.popitem(last=False)
        while len(inner) > max(1, int(max_mach_per_geom)):
            inner.popitem(last=False)
        return inner

    def _get_geom_lock(key: str) -> threading.Lock:
        with geom_lock:
            lk = per_geom_locks.get(key)
            if lk is None:
                lk = threading.Lock()
                per_geom_locks[key] = lk
            return lk

    def _get_geom_bundle(spec: AeroCaseSpec):
        key = _geom_key(spec)
        with geom_lock:
            if key in geom_cache:
                geom_cache.move_to_end(key)
                return geom_cache[key]
        with _get_geom_lock(key):
            with geom_lock:
                if key in geom_cache:
                    geom_cache.move_to_end(key)
                    return geom_cache[key]
                if key in mesh_rejections:
                    raise ValueError(mesh_rejections[key])
            try:
                xyz, faces, metadata = _load_compact_case_mesh(spec)
            except ValueError as exc:
                # A geometry rejected by validation is the same at every
                # operating point. Keep every case in the denominator without
                # retrying the same mesher inside this run. I/O errors still retry.
                with geom_lock:
                    mesh_rejections[key] = str(exc)
                raise
            m_sha, provenance = _mesh_identity(xyz, faces, metadata)
            nbr, nmask = face_neighbors_k3(faces, xyz)
            components = metadata[0].get("face_component_id") if metadata else None
            comp_id = (torch.as_tensor(components, dtype=torch.long).reshape(-1) if components is not None
                       else face_connected_components(nbr, nmask))
            panel_error = None
            try:
                pmesh = build_panel_mesh(
                    xyz,
                    faces,
                    ref_area=spec.ref_area,
                    ref_chord=spec.ref_chord,
                    ref_point=spec.ref_point,
                    symmetry=spec.symmetry,
                    component_id=comp_id,
                    wake_panels=eff_wake_panels,
                    wake_chords=eff_wake_chords,
                    solver_config=scfg,
                    repair_mirror_bridges=eff_wake_mode == TRAINING_WAKE_MODE,
                )
                if eff_wake_mode in ("fixed", "free_filament") and not pmesh.half_model:
                    raise ValueError("Production labels require a symmetric positive-y half mesh")
            except (RuntimeError, ValueError) as exc:
                if eff_wake_mode != TRAINING_WAKE_MODE:
                    raise
                pmesh = None
                panel_error = repr(exc)
            bundle = (xyz, faces, m_sha, nbr, nmask, comp_id, pmesh, provenance, panel_error)
            with geom_lock:
                mesh_sha_cache[key] = m_sha, provenance
                geom_cache[key] = bundle
                while len(geom_cache) > max(1, int(max_geom_cache)):
                    geom_cache.popitem(last=False)
            return bundle

    def _get_mesh_identity(spec: AeroCaseSpec) -> tuple:
        key = _geom_key(spec)
        with geom_lock:
            if key in mesh_sha_cache:
                return mesh_sha_cache[key]
        with _get_geom_lock(key):
            with geom_lock:
                if key in mesh_sha_cache:
                    return mesh_sha_cache[key]
            m_sha, provenance = _load_mesh_identity(spec)
            with geom_lock:
                mesh_sha_cache[key] = m_sha, provenance
            return m_sha, provenance

    # Strictly validate content signatures for every already-completed case before skipping!
    pending: list[AeroCaseSpec] = []
    case_by_name = {c.case_name: c for c in cases}
    for c in cases:
        if c.case_name in done_cases:
            m_sha, provenance = _get_mesh_identity(c)
            cur_sig = case_content_signature(c, m_sha, provenance)
            saved_sig = case_signatures.get(c.case_name)
            if saved_sig is None or saved_sig != cur_sig:
                raise RuntimeError(
                    f"Content mismatch on resume for case {c.case_name!r} in {split_dir}: "
                    f"saved_signature={saved_sig!r} vs current_signature={cur_sig!r}. "
                    "Refusing silent reuse of stale cached labels; use a fresh --out directory."
                )
        else:
            pending.append(c)

    # Optional explicit VJP backfill on existing valid shards when requested.
    n_backfilled_vjp = 0
    if need_vjp_backfill and existing_shards:
        for sh in existing_shards:
            sp = split_dir / str(sh["file"])
            items = torch.load(sp, map_location="cpu", weights_only=False)
            changed = False
            for rec in items:
                p_valid = bool(rec.get("has_panel_valid", False))
                has_vjp_already = bool(rec.get("has_valid_vjp", False)) and ("load_grad_xyz" in rec)
                if not p_valid or has_vjp_already:
                    continue
                cname = str(rec["case_name"])
                spec = case_by_name.get(cname)
                if spec is None or not spec.shape_gradient_target:
                    continue
                _, _, _, _, _, _, pmesh, provenance, _ = _get_geom_bundle(spec)
                if pmesh is None:
                    continue
                p_mach_bf = _effective_panel_mach(spec, eff_wake_mode)
                final_mesh, st_bf, _, _ = solve_exact_panel_outlet(
                    pmesh,
                    spec.alpha_deg,
                    mach=p_mach_bf,
                    disks=spec.disks,
                    wake_mode=eff_wake_mode,
                    iterations=eff_iters,
                    max_nfev=eff_max_nfev,
                    core_radius=eff_core_radius,
                    operator_cache=_get_op_cache(spec),
                    compute_l2_diagnostics=False,
                    compact_fixed_tail=eff_wake_mode == TRAINING_WAKE_MODE,
                    solver_config=scfg,
                    assembly_device=device,
                    solve_device="auto",
                )
                bf_valid, _, _ = panel_state_acceptance(st_bf, eff_wake_mode)
                if not bf_valid:
                    continue
                t_vjp = time.perf_counter()
                try:
                    _, g_xyz, _ = compute_exact_panel_load_gradients(
                        final_mesh,
                        spec.alpha_deg,
                        mach=p_mach_bf,
                        wake_mode=eff_wake_mode,
                        max_nfev=max(eff_max_nfev, scfg.adjoint.max_nfev),
                        assembly_device=device,
                        solve_device="auto",
                        forward_state=st_bf,
                        solver_config=scfg,
                        operator_cache=_get_adj_op_cache(spec),
                    )
                    if bool(torch.isfinite(g_xyz.float()).all()):
                        if tuple(g_xyz.shape) != (3, len(rec["xyz"]), 3):
                            raise ValueError("Backfill VJP shape mismatch")
                        rec["load_grad_xyz"] = g_xyz.to(torch.float32)
                        if spec.disks:
                            rec["disk_gradient_inflow"] = "frozen"
                        rec["has_valid_vjp"] = True
                        rec["vjp_seconds"] = float(time.perf_counter() - t_vjp)
                        changed = True
                        n_backfilled_vjp += 1
                except Exception as vjp_exc:
                    print(f"[precompute:{split}] INFO VJP backfill skipped {cname}: {vjp_exc}", flush=True)
            if changed:
                tmp_sp = sp.with_suffix(".pt.tmp")
                torch.save(items, tmp_sp)
                os.replace(tmp_sp, sp)
                sh["sha256"] = file_sha256(sp)
                sh["case_status"] = _case_status(items)
                sh["valid_vjp"] = sum(
                    1 for item in items if item.get("has_valid_vjp", False) and "load_grad_xyz" in item
                )
        _write_index_atomic(
            index_path,
            expected_fp=expected_fp,
            compute_vjp=bool(compute_vjp),
            done_cases=done_cases,
            case_signatures=case_signatures,
            existing_shards=existing_shards,
        )

    # Group pending cases by (geom, effective panel_mach, alpha) to maximize operator_cache hits across alpha/Mach.
    pending.sort(key=lambda c: (c.geom_name, round(_effective_panel_mach(c, eff_wake_mode), 6), float(c.alpha_deg), c.case_name))
    print(
        f"[precompute:{split}] fp={expected_fp['fingerprint']} solver={scfg.solver_code_version} "
        f"core_mode={scfg.vortex_core.core_mode} total={len(cases)}, "
        f"already_done={len(done_cases)}, pending={len(pending)}, backfilled_vjp={n_backfilled_vjp}, "
        f"wake_mode={eff_wake_mode}, iters={eff_iters}, core={eff_core_radius}, max_nfev={eff_max_nfev}, "
        f"preserve_loads={eff_preserve}, compute_vjp={compute_vjp}, device={device}",
        flush=True,
    )

    failures: list[dict] = []
    status_counts: dict[str, int] = {}
    buffer: list[dict] = []
    next_shard_idx = len(existing_shards)
    n_converged = 0
    n_valid_vjp = 0
    n_solved = 0
    t_start = time.monotonic()

    def _flush_shard() -> None:
        nonlocal next_shard_idx, buffer
        if not buffer:
            return
        shard_name = f"shard_{next_shard_idx:04d}.pt"
        shard_path = split_dir / shard_name
        tmp_path = shard_path.with_suffix(".pt.tmp")
        torch.save(buffer, tmp_path)
        os.replace(tmp_path, shard_path)
        shard_sha = file_sha256(shard_path)
        for item in buffer:
            done_cases.add(item["case_name"])
            case_signatures[item["case_name"]] = str(item["case_signature"])
        existing_shards.append(
            {
                "file": shard_name,
                "sha256": shard_sha,
                "count": len(buffer),
                "case_names": [item["case_name"] for item in buffer],
                "case_status": _case_status(buffer),
                "geoms": sorted({item["geom_name"] for item in buffer}),
                "converged": sum(1 for item in buffer if item["converged"]),
                "valid_vjp": sum(
                    1 for item in buffer if item.get("has_valid_vjp", False) and "load_grad_xyz" in item
                ),
            }
        )
        _write_index_atomic(
            index_path,
            expected_fp=expected_fp,
            compute_vjp=bool(compute_vjp),
            done_cases=done_cases,
            case_signatures=case_signatures,
            existing_shards=existing_shards,
        )
        next_shard_idx += 1
        buffer = []

    def _prepare_case_cpu(spec: AeroCaseSpec):
        xyz, faces, m_sha, nbr, nmask, comp_id, pmesh, provenance, panel_error = _get_geom_bundle(spec)
        if pmesh is None and spec.projected_surface is None:
            raise ValueError(panel_error)
        cur_sig = case_content_signature(spec, m_sha, provenance)
        cp_rans = cf_rans = proj_diag = None
        vtk_loads_vec = proj_loads_vec = None
        if spec.projected_surface is not None:
            # Reuse the just-audited projection; a different wall or policy must be re-audited.
            saved = spec.projected_surface
            if (saved["mesh_sha16"] != m_sha or saved["projection_fp"] != rcfg.projection_fingerprint()
                    or saved["diag"]["preserve_loads"] != eff_preserve):
                raise ValueError(f"{spec.case_name}: mismatched audited surface projection")
            cp_rans, cf_rans, proj_diag = saved["cp"], saved["cf"], dict(saved["diag"])
            vtk_loads_vec, proj_loads_vec = saved["source_loads"], saved["projected_loads"]
        elif spec.surface_loader is not None:
            surf = spec.surface_loader()
            if provenance and provenance[0]:
                from panel.universal_mesher import surface_geometry_key
                if surface_geometry_key(surf["points"], surf["faces"]) != provenance[0]:
                    raise ValueError(f"{spec.case_name}: source topology differs from cached geometry")
            sc_s = surf["face_centers"]
            sn_s = surf["face_normals"]
            sa_s = surf["face_areas"]
            scp_s = surf["face_cp"]
            scf_s = surf["face_cf"]
            s_scale = max(float(np.ptp(sc_s, axis=0).max()) if len(sc_s) else 1.0, 1e-6)
            sn_len = np.maximum(np.linalg.norm(sn_s, axis=1), 1e-30)
            is_cap_s = (np.abs(sc_s[:, 1]) <= 1e-5 * s_scale) & (np.abs(sn_s[:, 1]) / sn_len > 0.998)
            if np.any(is_cap_s) and not np.all(is_cap_s):
                kw_s = ~is_cap_s
                sc_w, sn_w, sa_w, scp_w, scf_w = sc_s[kw_s], sn_s[kw_s], sa_s[kw_s], scp_s[kw_s], scf_s[kw_s]
            else:
                sc_w, sn_w, sa_w, scp_w, scf_w = sc_s, sn_s, sa_s, scp_s, scf_s
            src_is_half = bool(
                len(sc_w) > 0
                and float(sc_w[:, 1].min()) >= -1e-4 * s_scale
                and float(sc_w[:, 1].max()) > 1e-3 * s_scale
            )
            src_sym = 2.0 if (bool(spec.symmetry) and src_is_half) else 1.0
            vtk_l = compute_surface_loads_np(
                sc_w,
                sn_w,
                sa_w,
                scp_w,
                scf_w,
                spec.alpha_deg,
                ref_area=spec.ref_area,
                ref_chord=spec.ref_chord,
                ref_point=spec.ref_point,
                symmetry_factor=src_sym,
            )
            cp_rans, cf_rans, proj_diag = project_surface_rans_to_panel(
                surf["face_centers"],
                surf["face_normals"],
                surf["face_areas"],
                surf["face_cp"],
                surf["face_cf"],
                xyz,
                faces,
                src_points=surf.get("points"),
                src_faces=surf.get("faces"),
                src_point_cp=surf.get("cp"),
                src_point_cf=surf.get("cf"),
                ref_point=spec.ref_point,
                preserve_loads=eff_preserve,
                config=rcfg.projection,
                return_face_support=True,
                return_diagnostics=True,
            )
            proj_cl, proj_cd, proj_cmy = _compute_panel_projected_loads(
                xyz,
                faces,
                cp_rans,
                cf_rans,
                spec.alpha_deg,
                ref_area=spec.ref_area,
                ref_chord=spec.ref_chord,
                ref_point=spec.ref_point,
            )
            vtk_loads_vec = [vtk_l["CL"], vtk_l["CD"], vtk_l["CMy"]]
            proj_loads_vec = [proj_cl, proj_cd, proj_cmy]
        return xyz, faces, m_sha, nbr, nmask, comp_id, pmesh, cur_sig, cp_rans, cf_rans, proj_diag, vtk_loads_vec, proj_loads_vec, panel_error

    def _process_one(c: AeroCaseSpec, prepared) -> None:
        nonlocal n_solved, n_converged, n_valid_vjp
        try:
            xyz, faces, m_sha, nbr, nmask, comp_id, pmesh, cur_sig, cp_rans, cf_rans, proj_diag, vtk_loads_vec, proj_loads_vec, panel_error = prepared

            t0 = time.perf_counter()
            disks = c.disks
            if ((cp_rans is not None and not np.isfinite(cp_rans).all())
                    or (cf_rans is not None and not np.isfinite(cf_rans).all())):
                raise ValueError("Non-finite RANS projection")
            try:
                if pmesh is None:
                    raise ValueError(panel_error)
                p_mach = _effective_panel_mach(c, eff_wake_mode)
                final_mesh, st, surface, outlet = solve_exact_panel_outlet(
                    pmesh,
                    c.alpha_deg,
                    mach=p_mach,
                    disks=disks,
                    wake_mode=eff_wake_mode,
                    iterations=eff_iters,
                    max_nfev=eff_max_nfev,
                    core_radius=eff_core_radius,
                    operator_cache=_get_op_cache(c),
                    compute_l2_diagnostics=False,
                    compact_fixed_tail=eff_wake_mode == TRAINING_WAKE_MODE,
                    solver_config=scfg,
                    assembly_device=device,
                    solve_device="auto",
                )
                cp_p = outlet.cp[0].detach().cpu().to(torch.float32)
                ue_p = outlet.u_e[0].detach().cpu().to(torch.float32)
                phi_p = (
                    outlet.phi[0].detach().cpu().to(torch.float32)
                    if outlet.phi is not None
                    else None
                )
                panel_valid, fw_status, acc_details = panel_teacher_acceptance(
                    st, eff_wake_mode, surface, outlet, mach=p_mach)
                if not panel_valid and fw_status in ("invalid_teacher_outlet", "fixed_nonfinite", "free_nonfinite"):
                    cp_p = ue_p = phi_p = None  # never serialize invalid tensor payloads
            except (RuntimeError, ValueError) as exc:
                if disks or c.projected_surface is None or eff_wake_mode != TRAINING_WAKE_MODE:
                    raise
                # The source and the projection were independently audited.
                # Never write a synthetic solver output when the teacher failed.
                status = "fixed_mesh_failed" if pmesh is None else "fixed_solve_failed"
                panel_valid, fw_status, acc_details = False, status, {"error": repr(exc)}
                failures.append({"case_name": c.case_name, "geom_name": c.geom_name, "error": repr(exc)})
                st, surface, final_mesh = {}, None, None
                cp_p = ue_p = phi_p = None
            solve_s = time.perf_counter() - t0
            conv = bool(panel_valid)
            outcome = "unconverged" if fw_status == "completed" and not conv else fw_status
            status_counts[outcome] = status_counts.get(outcome, 0) + 1

            load_grad_xyz = None
            has_valid_vjp = False
            vjp_s = 0.0
            if (final_mesh is not None and compute_vjp and c.shape_gradient_target
                    and (panel_valid or not vjp_only_converged)):
                t_vjp = time.perf_counter()
                try:
                    _, g_xyz, _ = compute_exact_panel_load_gradients(
                        final_mesh,
                        c.alpha_deg,
                        mach=p_mach,
                        wake_mode=eff_wake_mode,
                        max_nfev=max(eff_max_nfev, scfg.adjoint.max_nfev),
                        assembly_device=device,
                        solve_device="auto",
                        forward_state=st,
                        solver_config=scfg,
                        operator_cache=_get_adj_op_cache(c),
                    )
                    vjp_s = time.perf_counter() - t_vjp
                    if bool(torch.isfinite(g_xyz.float()).all()):
                        if tuple(g_xyz.shape) != (3, len(xyz), 3):
                            raise RuntimeError(
                                f"VJP shape mismatch: got {tuple(g_xyz.shape)} vs expected (3, {len(xyz)}, 3)"
                            )
                        load_grad_xyz = g_xyz.to(torch.float32)
                        if panel_valid:
                            has_valid_vjp = True
                            n_valid_vjp += 1
                except Exception as vjp_exc:
                    vjp_s = time.perf_counter() - t_vjp
                    print(
                        f"[precompute:{split}] INFO VJP skipped {c.case_name} (forward kept): {vjp_exc}",
                        flush=True,
                    )

            n_solved += 1
            if panel_valid:
                n_converged += 1

            half_model = bool(pmesh.half_model) if pmesh is not None else bool(c.symmetry and (xyz[:, 1] >= -1e-7).all())
            record: dict[str, object] = {
                "schema": PRECOMPUTE_SCHEMA,
                "fingerprint": expected_fp["fingerprint"],
                "solver_version": scfg.solver_code_version,
                "dpanel_solver_version": scfg.config_version,
                "dpanel_solver_fp": scfg.fingerprint(),
                "rans_smoothing_fp": expected_fp["rans_smoothing_fp"],
                "core_mode": str(scfg.vortex_core.core_mode),
                "case_signature": cur_sig,
                "mesh_sha16": m_sha,
                "dataset": c.dataset,
                "split": c.split,
                "case_name": c.case_name,
                "geom_name": c.geom_name,
                "wake_mode": eff_wake_mode,
                "alpha_deg": float(c.alpha_deg),
                "mach": float(c.mach),
                "panel_mach": _effective_panel_mach(c, eff_wake_mode),
                "reynolds": float(c.reynolds),
                "alt_kft": float(c.alt_kft),
                "ref_area": float(c.ref_area),
                "ref_chord": float(c.ref_chord),
                "ref_point": tuple(float(v) for v in c.ref_point),
                "symmetry": bool(c.symmetry),
                "half_model": half_model,
                "symmetry_factor": 2.0 if (bool(c.symmetry) and half_model) else 1.0,
                "xyz": torch.from_numpy(xyz.astype(np.float32)),
                "faces": torch.from_numpy(faces.astype(np.int32)),
                "neighbors": nbr.to(torch.int32),
                "neighbor_mask": nmask.to(torch.bool),
                "component_id": comp_id.to(torch.int16),
                "has_surface_cp": cp_rans is not None,
                "has_surface_cf": cf_rans is not None,
                "n_wake_groups": len(pmesh.groups) if pmesh is not None else 0,
                "mirror_bridges_rebuilt": bool(getattr(pmesh, "mirror_bridges_rebuilt", False)),
                "converged": conv,
                "has_panel_valid": panel_valid,
                "has_valid_vjp": has_valid_vjp,
                "free_wake_status": fw_status,
                "panel_acceptance": acc_details,
                "free_wake_iterations": int(st.get("free_wake_iterations", 0)),
                "solve_seconds": float(solve_s),
                "vjp_seconds": float(vjp_s),
            }
            if cp_p is not None:
                record.update(cp_panel=cp_p, u_e_panel=ue_p, phi_panel=phi_p,
                              loads_panel=torch.tensor([st["CL"], st["CD_pressure"], st["CM_y"]],
                                                       dtype=torch.float32))
                if "CDi" in st and np.isfinite(float(st["CDi"])):
                    record["cdi_trefftz"] = float(st["CDi"])
                if "CL_gamma" in st and np.isfinite(float(st["CL_gamma"])):
                    record["cl_gamma"] = float(st["CL_gamma"])
            if disks:
                # Never synthesize a powered record from an airframe-only solve.
                record.update(disk_teacher=DISK_TEACHER, propulsion=st["propulsion"])
                if has_valid_vjp:
                    record["disk_gradient_inflow"] = "frozen"
                for key in ("disk_vel", "disk_dcp0"):
                    values = getattr(surface, key)[0].detach().cpu().float()
                    if not torch.isfinite(values).all():
                        raise ValueError(f"Invalid {key} for {c.case_name}")
                    record[key] = values
            if cp_rans is not None and cf_rans is not None:
                record["cp_rans"] = torch.from_numpy(cp_rans.astype(np.float32))
                record["cf_rans"] = torch.from_numpy(cf_rans.astype(np.float32))
                record["loads_vtk"] = torch.tensor(vtk_loads_vec, dtype=torch.float32)
                record["loads_proj"] = torch.tensor(proj_loads_vec, dtype=torch.float32)
                record["surface_support"] = torch.from_numpy(proj_diag.pop("surface_support"))
                record["projection_diag"] = proj_diag
            if c.loads_rans is not None:
                record["loads_rans"] = torch.tensor(list(c.loads_rans), dtype=torch.float32)
                record["integral_mask"] = torch.tensor(list(c.integral_mask), dtype=torch.bool)
            tap_payload = c.tap_loader(xyz, faces) if c.tap_loader is not None else None
            tap_cp_arr = tap_payload.get("tap_cp") if tap_payload is not None else c.tap_cp
            tap_idx_arr = tap_payload.get("tap_face_idx") if tap_payload is not None else c.tap_face_idx
            tap_w_arr = tap_payload.get("tap_weights") if tap_payload is not None else c.tap_weights
            tap_m_arr = tap_payload.get("tap_mask") if tap_payload is not None else c.tap_mask
            if tap_cp_arr is not None and tap_idx_arr is not None:
                t_idx = np.asarray(tap_idx_arr, dtype=np.int64)
                if t_idx.ndim == 1:
                    t_idx = t_idx[:, None]
                t_cp = np.asarray(tap_cp_arr, dtype=np.float32)
                t_w = (
                    np.asarray(tap_w_arr, dtype=np.float32)
                    if tap_w_arr is not None
                    else np.full(t_idx.shape, 1.0 / max(t_idx.shape[1], 1), dtype=np.float32)
                )
                if t_w.ndim == 1:
                    t_w = t_w[:, None]
                t_m = (
                    np.asarray(tap_m_arr, dtype=bool)
                    if tap_m_arr is not None
                    else np.isfinite(t_cp)
                )
                record["tap_face_idx"] = torch.from_numpy(t_idx.astype(np.int32))
                record["tap_weights"] = torch.from_numpy(t_w.astype(np.float32))
                record["tap_cp"] = torch.from_numpy(t_cp.astype(np.float32))
                record["tap_mask"] = torch.from_numpy(t_m.astype(bool))
            if c.extra_meta is not None:
                record["meta"] = dict(c.extra_meta)
            if load_grad_xyz is not None:
                record["load_grad_xyz"] = load_grad_xyz
            from panel.neural import extract_mesh_wake_seam_meta
            if pmesh is not None and cp_p is not None:
                record.update(extract_mesh_wake_seam_meta(pmesh, xyz, faces, comp_id.numpy()))

            buffer.append(record)
            if len(buffer) >= shard_size:
                _flush_shard()
            if n_solved % 10 == 0 or n_solved == len(pending):
                elapsed = max(time.monotonic() - t_start, 1e-3)
                rate = n_solved / elapsed
                eta_min = (len(pending) - n_solved) / max(rate, 1e-6) / 60.0
                proj_str = ""
                if proj_loads_vec is not None and c.loads_rans is not None:
                    proj_str = f" proj_dCD={(proj_loads_vec[1] - c.loads_rans[1]) * 1e4:+.1f}cts"
                print(
                    f"[precompute:{split}] {n_solved}/{len(pending)} | valid_L1={n_converged}/{n_solved} "
                    f"({100.0 * n_converged / max(n_solved, 1):.1f}%) | valid_VJP={n_valid_vjp}/{n_solved} | "
                    f"{rate:.2f} case/s | ETA {eta_min:.1f} min | last={c.case_name} ({c.geom_name}) "
                    f"a={c.alpha_deg:.1f} M={c.mach:.2f} st={fw_status}{proj_str}",
                    flush=True,
                )
        except Exception as exc:
            failures.append({"case_name": c.case_name, "geom_name": c.geom_name, "error": repr(exc)})
            print(f"[precompute:{split}] WARN failed {c.case_name} ({c.geom_name}): {exc}", flush=True)

    use_prefetch = int(prefetch_workers) > 0 and len(pending) > 4
    if use_prefetch:
        win = 8
        with ThreadPoolExecutor(max_workers=int(prefetch_workers)) as pool:
            inflight: OrderedDict[int, tuple[AeroCaseSpec, Future]] = OrderedDict()
            next_sub = 0
            while next_sub < len(pending) and len(inflight) < win:
                sc = pending[next_sub]
                inflight[next_sub] = (sc, pool.submit(_prepare_case_cpu, sc))
                next_sub += 1
            while inflight:
                _, (c, fut) = inflight.popitem(last=False)
                if next_sub < len(pending):
                    sc = pending[next_sub]
                    inflight[next_sub] = (sc, pool.submit(_prepare_case_cpu, sc))
                    next_sub += 1
                try:
                    prepared = fut.result()
                except Exception as exc:
                    failures.append({"case_name": c.case_name, "geom_name": c.geom_name, "error": repr(exc)})
                    print(f"[precompute:{split}] WARN prefetch failed {c.case_name} ({c.geom_name}): {exc}", flush=True)
                    continue
                _process_one(c, prepared)
    else:
        for c in pending:
            try:
                prepared = _prepare_case_cpu(c)
            except Exception as exc:
                failures.append({"case_name": c.case_name, "geom_name": c.geom_name, "error": repr(exc)})
                print(f"[precompute:{split}] WARN failed {c.case_name} ({c.geom_name}): {exc}", flush=True)
                continue
            _process_one(c, prepared)

    _flush_shard()
    if not index_path.is_file():
        # An all-failed worker still participates in the fold merge and reports its full denominator.
        _write_index_atomic(index_path, expected_fp=expected_fp, compute_vjp=bool(compute_vjp),
                            done_cases=done_cases, case_signatures=case_signatures, existing_shards=existing_shards)
    summary = {
        "schema": PRECOMPUTE_SCHEMA,
        "fingerprint": expected_fp["fingerprint"],
        "config": expected_fp,
        "split": split,
        "total_available": len(cases),
        "completed": len(done_cases),
        "solved_this_run": n_solved,
        "converged_this_run": n_converged,
        "valid_vjp_this_run": n_valid_vjp,
        "backfilled_vjp_this_run": n_backfilled_vjp,
        "status_counts": status_counts,
        "failures": failures,
        "shards": existing_shards,
    }
    tmp_sum = (split_dir / "summary.json").with_suffix(".json.tmp")
    tmp_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(tmp_sum, split_dir / "summary.json")
    return summary


def published_worker_summary(out_dir: Path, split: str) -> dict | None:
    """Detect a published parallel split without warming the mesh caches."""
    summary_file = Path(out_dir) / "shards" / split / "summary.json"
    if not summary_file.is_file():
        return None
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    return summary if summary.get("merged_from_workers") else None


def read_published_worker_split(
    out_dir: Path, split: str, *, expected_fp: dict, compute_vjp: bool, cases: list[AeroCaseSpec],
) -> dict | None:
    """Verify a published parallel fold before a rerun skips its workers."""
    summary = published_worker_summary(out_dir, split)
    if summary is None:
        return None
    directory = Path(out_dir) / "shards" / split
    index = json.loads((directory / "completed_cases.json").read_text(encoding="utf-8"))
    done = set(index["completed"])
    failed = {row["case_name"] for row in summary["failures"]}
    case_names = {s.case_name for s in cases}
    if (index["config"] != expected_fp
            or index["fingerprint"] != expected_fp["fingerprint"]
            or index["compute_vjp"] != compute_vjp or (done | failed) != case_names
            or summary["fingerprint"] != index["fingerprint"] or summary["shards"] != index["shards"]
            or summary["total_available"] != len(case_names) or summary["completed"] != len(done)):
        raise RuntimeError(f"Published parallel fold does not match the current plan or policy: {directory}")
    _verify_existing_shards(directory, index)
    identities = {}
    for spec in cases:
        if spec.case_name not in done:
            continue
        key = id(spec.mesh_loader)
        if key not in identities:
            identities[key] = _load_mesh_identity(spec)
        if index["case_signatures"].get(spec.case_name) != case_content_signature(spec, *identities[key]):
            raise RuntimeError(f"Content mismatch on resume for {spec.case_name!r} in {directory}")
    return summary


def merge_worker_splits(
    out_dir: Path, split: str, num_workers: int, *, expected_cases: set[str] | None = None,
) -> dict[str, object]:
    """Stage verified hard links, then publish the complete fold by directory rename."""
    n_w = int(num_workers)
    if n_w < 2:
        raise ValueError(f"num_workers must be >= 2 to merge, got {n_w}")
    if Path(split).name != split or split in ("", ".", ".."):
        raise ValueError("Split must be a single directory name")
    shards_root = Path(out_dir) / "shards"
    target_dir = shards_root / str(split)
    if target_dir.exists() and any(target_dir.iterdir()):
        raise RuntimeError(f"Refusing to merge into non-empty target directory: {target_dir}")

    expected_fp: dict[str, object] | None = None
    expected_fp_hex: str | None = None
    expected_vjp: bool | None = None
    merged_done: set[str] = set()
    merged_sigs: dict[str, str] = {}
    worker_infos: list[tuple[Path, list[dict], dict]] = []
    status_counts: dict[str, int] = {}
    failures: list[dict] = []
    total_available = 0
    total_solved = 0
    total_conv = 0
    total_vjp = 0
    total_bf = 0

    for rank in range(n_w):
        w_dir = shards_root / f"{split}_w{rank}"
        if w_dir.is_symlink() or w_dir.resolve().parent != shards_root.resolve():
            raise ValueError(f"Worker directory outside shard root: {w_dir}")
        idx_path = w_dir / "completed_cases.json"
        if not idx_path.is_file():
            raise FileNotFoundError(f"Missing worker index file: {idx_path}")
        saved = json.loads(idx_path.read_text(encoding="utf-8"))
        w_shards = _verify_existing_shards(w_dir, saved)
        w_fp_hex = str(saved.get("fingerprint"))
        w_vjp = bool(saved.get("compute_vjp", False))
        if expected_fp_hex is None:
            expected_fp_hex = w_fp_hex
            expected_fp = dict(saved.get("config") or {})
            expected_vjp = w_vjp
        else:
            if w_fp_hex != expected_fp_hex:
                raise RuntimeError(
                    f"Fingerprint mismatch while merging {w_dir}: {w_fp_hex!r} vs {expected_fp_hex!r}"
                )
            if w_vjp != expected_vjp:
                raise RuntimeError(
                    f"compute_vjp mismatch while merging {w_dir}: {w_vjp} vs {expected_vjp}"
                )
        w_done = set(str(k) for k in saved.get("completed", []))
        overlap = merged_done & w_done
        if overlap:
            raise RuntimeError(
                f"Overlapping case_names while merging {w_dir}: {sorted(overlap)[:5]}"
            )
        merged_done.update(w_done)
        for k, v in (saved.get("case_signatures") or {}).items():
            merged_sigs[str(k)] = str(v)
        sum_path = w_dir / "summary.json"
        w_sum = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.is_file() else {}
        for sk, sv in (w_sum.get("status_counts") or {}).items():
            status_counts[str(sk)] = status_counts.get(str(sk), 0) + int(sv)
        failures.extend(list(w_sum.get("failures") or []))
        total_available += int(w_sum.get("total_available", len(w_done)))
        total_solved += int(w_sum.get("solved_this_run", 0))
        total_conv += int(w_sum.get("converged_this_run", 0))
        total_vjp += int(w_sum.get("valid_vjp_this_run", 0))
        total_bf += int(w_sum.get("backfilled_vjp_this_run", 0))
        worker_infos.append((w_dir, w_shards, w_sum))

    assert expected_fp is not None and expected_fp_hex is not None and expected_vjp is not None
    attempted = merged_done | {str(row["case_name"]) for row in failures}
    if len(attempted) != total_available or (expected_cases is not None and attempted != expected_cases):
        raise RuntimeError(f"Worker results do not cover the planned cases for {split}")
    expected_fp.setdefault("fingerprint", expected_fp_hex)
    merged_shards: list[dict] = []
    summary = {
        "schema": PRECOMPUTE_SCHEMA,
        "fingerprint": expected_fp_hex,
        "config": expected_fp,
        "split": str(split),
        "merged_from_workers": n_w,
        "total_available": total_available,
        "completed": len(merged_done),
        "solved_this_run": total_solved,
        "converged_this_run": total_conv,
        "valid_vjp_this_run": total_vjp,
        "backfilled_vjp_this_run": total_bf,
        "status_counts": status_counts,
        "failures": failures,
        "shards": merged_shards,
    }
    # Keep the worker copies indexed and readable until publication. A crash
    # while staging cannot invalidate their indexes; hard links duplicate no data.
    stage = shards_root / f".{split}_publish_{uuid4().hex}"
    stage.mkdir()
    try:
        for w_dir, w_shards, _ in worker_infos:
            for sh in w_shards:
                dst = f"shard_{len(merged_shards):04d}.pt"
                os.link(w_dir / str(sh["file"]), stage / dst)
                merged_shards.append(dict(sh, file=dst))
        _write_index_atomic(stage / "completed_cases.json", expected_fp=expected_fp, compute_vjp=expected_vjp,
                            done_cases=merged_done, case_signatures=merged_sigs, existing_shards=merged_shards)
        (stage / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if target_dir.exists():
            target_dir.rmdir()  # never overwrite a published/nonempty fold
        os.replace(stage, target_dir)
    finally:
        if stage.exists():
            shutil.rmtree(stage)

    for w_dir, _, _ in worker_infos:
        shutil.rmtree(w_dir)
    print(
        f"[merge:{split}] Merged {n_w} workers -> {len(merged_shards)} shards, "
        f"completed={len(merged_done)}, fp={expected_fp_hex}",
        flush=True,
    )
    return summary
