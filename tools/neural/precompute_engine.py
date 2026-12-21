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
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from panel.neural import (
    RansMeshSmoothingConfig,
    build_panel_mesh,
    compact_surface_mesh,
    compute_exact_panel_load_gradients,
    compute_surface_loads_np,
    face_connected_components,
    face_neighbors_k3,
    load_rans_mesh_smoothing_config,
    panel_state_acceptance,
    project_surface_rans_to_panel,
    solve_exact_panel_outlet,
)

PRECOMPUTE_SCHEMA = "dpanel_p3_precompute_v2"
PROJECTION_VERSION = load_rans_mesh_smoothing_config().projection.projection_version
SOLVER_CODE_VERSION = "p1_galerkin_v2"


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
    mesh_loader: Callable[[], tuple[np.ndarray, np.ndarray]]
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


def _array_hash(arr: np.ndarray | None) -> str | None:
    if arr is None:
        return None
    a = np.ascontiguousarray(np.asarray(arr))
    return hashlib.sha256(f"{a.dtype}|{a.shape}|".encode("utf-8") + a.tobytes()).hexdigest()[:16]


def case_content_signature(c: AeroCaseSpec, mesh_sha16: str) -> str:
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
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def precompute_config_fingerprint(
    dataset_config: dict[str, object],
    *,
    wake_mode: str,
    iterations: int,
    max_nfev: int,
    core_radius: float,
    wake_panels: int,
    wake_chords: float,
    preserve_loads: bool | None = None,
    rans_smoothing_config: RansMeshSmoothingConfig | None = None,
) -> dict[str, object]:
    """Deterministic fingerprint binding dataset mesh config + DPanel solver & projection versions."""
    rcfg = rans_smoothing_config if rans_smoothing_config is not None else load_rans_mesh_smoothing_config()
    p_cfg = rcfg.projection
    eff_preserve = p_cfg.preserve_loads if preserve_loads is None else bool(preserve_loads)
    payload: dict[str, object] = {
        "schema": PRECOMPUTE_SCHEMA,
        "solver_version": SOLVER_CODE_VERSION,
        "dataset_config": dataset_config,
        "projection_version": p_cfg.projection_version,
        "projection_k_nearest": int(p_cfg.k_nearest),
        "projection_normal_weight": round(float(p_cfg.normal_weight), 6),
        "projection_idw_power": round(float(p_cfg.idw_power), 6),
        "rans_smoothing_version": rcfg.config_version,
        "rans_smoothing_fp": rcfg.fingerprint(),
        "preserve_loads": bool(eff_preserve),
        "wake_mode": str(wake_mode),
        "iterations": int(iterations),
        "max_nfev": int(max_nfev),
        "core_radius": round(float(core_radius), 6),
        "wake_panels": int(wake_panels),
        "wake_chords": round(float(wake_chords), 6),
    }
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
    wake_mode: str = "free_filament",
    iterations: int = 20,
    max_nfev: int = 320,
    core_radius: float = 0.08,
    wake_panels: int = 4,
    wake_chords: float = 4.0,
    shard_size: int = 64,
    preserve_loads: bool | None = None,
    rans_smoothing_config: RansMeshSmoothingConfig | None = None,
    compute_vjp: bool = False,
    vjp_only_converged: bool = True,
    backfill_vjp: bool = False,
    max_geom_cache: int = 16,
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
    eff_preserve = rcfg.projection.preserve_loads if preserve_loads is None else bool(preserve_loads)
    expected_fp = precompute_config_fingerprint(
        dataset_config,
        wake_mode=wake_mode,
        iterations=iterations,
        max_nfev=max_nfev,
        core_radius=core_radius,
        wake_panels=wake_panels,
        wake_chords=wake_chords,
        preserve_loads=eff_preserve,
        rans_smoothing_config=rcfg,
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

    geom_cache: OrderedDict[str, tuple[np.ndarray, np.ndarray, str, torch.Tensor, torch.Tensor, torch.Tensor, object]] = (
        OrderedDict()
    )
    mesh_sha_cache: dict[str, str] = {}

    def _get_geom_bundle(spec: AeroCaseSpec):
        key = f"{spec.geom_name}|{spec.ref_area:.6g}|{spec.ref_chord:.6g}|{spec.ref_point}|{spec.symmetry}"
        if key in geom_cache:
            geom_cache.move_to_end(key)
            return geom_cache[key]
        xyz_raw, faces_raw = spec.mesh_loader()
        xyz, faces, _ = compact_surface_mesh(xyz_raw, faces_raw)
        m_sha = mesh_content_sha16(xyz, faces)
        mesh_sha_cache[key] = m_sha
        nbr, nmask = face_neighbors_k3(faces)
        comp_id = face_connected_components(nbr, nmask)
        pmesh = build_panel_mesh(
            xyz,
            faces,
            ref_area=spec.ref_area,
            ref_chord=spec.ref_chord,
            ref_point=spec.ref_point,
            symmetry=spec.symmetry,
            wake_panels=wake_panels,
            wake_chords=wake_chords,
        )
        bundle = (xyz, faces, m_sha, nbr, nmask, comp_id, pmesh)
        geom_cache[key] = bundle
        while len(geom_cache) > max(1, int(max_geom_cache)):
            geom_cache.popitem(last=False)
        return bundle

    def _get_mesh_sha16_only(spec: AeroCaseSpec) -> str:
        key = f"{spec.geom_name}|{spec.ref_area:.6g}|{spec.ref_chord:.6g}|{spec.ref_point}|{spec.symmetry}"
        if key in mesh_sha_cache:
            return mesh_sha_cache[key]
        xyz_raw, faces_raw = spec.mesh_loader()
        xyz, faces, _ = compact_surface_mesh(xyz_raw, faces_raw)
        m_sha = mesh_content_sha16(xyz, faces)
        mesh_sha_cache[key] = m_sha
        return m_sha

    # Strictly validate content signatures for every already-completed case before skipping!
    pending: list[AeroCaseSpec] = []
    case_by_name = {c.case_name: c for c in cases}
    for c in cases:
        if c.case_name in done_cases:
            m_sha = _get_mesh_sha16_only(c)
            cur_sig = case_content_signature(c, m_sha)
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
                if spec is None:
                    continue
                _, _, _, _, _, _, pmesh = _get_geom_bundle(spec)
                final_mesh, st_bf, _, _ = solve_exact_panel_outlet(
                    pmesh,
                    spec.alpha_deg,
                    mach=spec.mach,
                    wake_mode=wake_mode,
                    iterations=iterations,
                    max_nfev=max_nfev,
                    core_radius=core_radius,
                    assembly_device=device,
                    solve_device=device,
                )
                bf_valid, _, _ = panel_state_acceptance(st_bf, wake_mode)
                if not bf_valid:
                    continue
                t_vjp = time.perf_counter()
                try:
                    _, g_xyz, _ = compute_exact_panel_load_gradients(
                        final_mesh,
                        spec.alpha_deg,
                        mach=spec.mach,
                        wake_mode=wake_mode,
                        max_nfev=max(max_nfev, 320),
                        assembly_device=device,
                        solve_device=device,
                    )
                    if bool(torch.isfinite(g_xyz).all()):
                        rec["load_grad_xyz"] = g_xyz.to(torch.float32)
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

    # Group pending cases by geometry to maximize LRU mesh cache hits without breaking determinism.
    pending.sort(key=lambda c: (c.geom_name, c.case_name))
    print(
        f"[precompute:{split}] fp={expected_fp['fingerprint']} total={len(cases)}, "
        f"already_done={len(done_cases)}, pending={len(pending)}, backfilled_vjp={n_backfilled_vjp}, "
        f"wake_mode={wake_mode}, iters={iterations}, core={core_radius}, max_nfev={max_nfev}, "
        f"preserve_loads={preserve_loads}, compute_vjp={compute_vjp}, device={device}",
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

    for c in pending:
        try:
            xyz, faces, m_sha, nbr, nmask, comp_id, pmesh = _get_geom_bundle(c)
            cur_sig = case_content_signature(c, m_sha)

            cp_rans = cf_rans = proj_diag = None
            vtk_loads_vec = proj_loads_vec = None
            if c.surface_loader is not None:
                surf = c.surface_loader()
                vtk_l = compute_surface_loads_np(
                    surf["face_centers"],
                    surf["face_normals"],
                    surf["face_areas"],
                    surf["face_cp"],
                    surf["face_cf"],
                    c.alpha_deg,
                    ref_area=c.ref_area,
                    ref_chord=c.ref_chord,
                    ref_point=c.ref_point,
                )
                cp_rans, cf_rans, proj_diag = project_surface_rans_to_panel(
                    surf["face_centers"],
                    surf["face_normals"],
                    surf["face_areas"],
                    surf["face_cp"],
                    surf["face_cf"],
                    xyz,
                    faces,
                    ref_point=c.ref_point,
                    preserve_loads=eff_preserve,
                    config=rcfg.projection,
                    return_diagnostics=True,
                )
                proj_cl, proj_cd, proj_cmy = _compute_panel_projected_loads(
                    xyz,
                    faces,
                    cp_rans,
                    cf_rans,
                    c.alpha_deg,
                    ref_area=c.ref_area,
                    ref_chord=c.ref_chord,
                    ref_point=c.ref_point,
                )
                vtk_loads_vec = [vtk_l["CL"], vtk_l["CD"], vtk_l["CMy"]]
                proj_loads_vec = [proj_cl, proj_cd, proj_cmy]

            t0 = time.perf_counter()
            final_mesh, st, _, outlet = solve_exact_panel_outlet(
                pmesh,
                c.alpha_deg,
                mach=c.mach,
                wake_mode=wake_mode,
                iterations=iterations,
                max_nfev=max_nfev,
                core_radius=core_radius,
                assembly_device=device,
                solve_device=device,
            )
            solve_s = time.perf_counter() - t0
            cp_p = outlet.cp[0].detach().cpu().to(torch.float32)
            ue_p = outlet.u_e[0].detach().cpu().to(torch.float32)
            if (
                not bool(torch.isfinite(cp_p).all())
                or not bool(torch.isfinite(ue_p).all())
                or not bool(np.isfinite([st["CL"], st["CD_pressure"], st["CM_y"]]).all())
                or float(cp_p.abs().max()) > 500.0
                or (cp_rans is not None and not bool(np.isfinite(cp_rans).all()))
                or (cf_rans is not None and not bool(np.isfinite(cf_rans).all()))
            ):
                raise RuntimeError(
                    f"Non-finite or blown-up outlet (max|cp|={float(cp_p.abs().max()):.1f}, CL={st['CL']})"
                )

            panel_valid, fw_status, acc_details = panel_state_acceptance(st, wake_mode)
            conv = bool(panel_valid)
            status_counts[fw_status] = status_counts.get(fw_status, 0) + 1

            load_grad_xyz = None
            has_valid_vjp = False
            vjp_s = 0.0
            if compute_vjp and (panel_valid or not vjp_only_converged):
                t_vjp = time.perf_counter()
                try:
                    _, g_xyz, _ = compute_exact_panel_load_gradients(
                        final_mesh,
                        c.alpha_deg,
                        mach=c.mach,
                        wake_mode=wake_mode,
                        max_nfev=max(max_nfev, 320),
                        assembly_device=device,
                        solve_device=device,
                    )
                    vjp_s = time.perf_counter() - t_vjp
                    if bool(torch.isfinite(g_xyz).all()):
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

            record: dict[str, object] = {
                "schema": PRECOMPUTE_SCHEMA,
                "fingerprint": expected_fp["fingerprint"],
                "solver_version": SOLVER_CODE_VERSION,
                "case_signature": cur_sig,
                "mesh_sha16": m_sha,
                "dataset": c.dataset,
                "split": split,
                "case_name": c.case_name,
                "geom_name": c.geom_name,
                "wake_mode": str(wake_mode),
                "alpha_deg": float(c.alpha_deg),
                "mach": float(c.mach),
                "reynolds": float(c.reynolds),
                "alt_kft": float(c.alt_kft),
                "ref_area": float(c.ref_area),
                "ref_chord": float(c.ref_chord),
                "ref_point": tuple(float(v) for v in c.ref_point),
                "symmetry": bool(c.symmetry),
                "xyz": torch.from_numpy(xyz.astype(np.float32)),
                "faces": torch.from_numpy(faces.astype(np.int32)),
                "neighbors": nbr.to(torch.int32),
                "neighbor_mask": nmask.to(torch.bool),
                "component_id": comp_id.to(torch.int16),
                "cp_panel": cp_p,
                "u_e_panel": ue_p,
                "has_surface_cp": cp_rans is not None,
                "has_surface_cf": cf_rans is not None,
                "loads_panel": torch.tensor([st["CL"], st["CD_pressure"], st["CM_y"]], dtype=torch.float32),
                "n_wake_groups": int(len(pmesh.groups)),
                "converged": conv,
                "has_panel_valid": panel_valid,
                "has_valid_vjp": has_valid_vjp,
                "free_wake_status": fw_status,
                "panel_acceptance": acc_details,
                "free_wake_iterations": int(st.get("free_wake_iterations", 0)),
                "solve_seconds": float(solve_s),
                "vjp_seconds": float(vjp_s),
            }
            if cp_rans is not None and cf_rans is not None:
                record["cp_rans"] = torch.from_numpy(cp_rans.astype(np.float32))
                record["cf_rans"] = torch.from_numpy(cf_rans.astype(np.float32))
                record["loads_vtk"] = torch.tensor(vtk_loads_vec, dtype=torch.float32)
                record["loads_proj"] = torch.tensor(proj_loads_vec, dtype=torch.float32)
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

    _flush_shard()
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
