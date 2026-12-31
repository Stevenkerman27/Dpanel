#!/usr/bin/env python3
"""Ingest completed STAR-CCM+ S-A RANS outputs into DPanel AeroCaseSpec records.

Gracefully returns ``[]`` when ``S-A RANS/results/`` is empty so no downstream
pipeline hard-depends on unfinished CFD runs.

Applies 6 physical sanity gates per completed snapshot:
  1. Cauchy convergence (asymptotic CL & CD stopping criteria satisfied)
  2. Wall y+ resolution (mean(y+) <= 3.0)
  3. Subsonic flow validity (q0.995(M_loc) < 0.98)
  4. Wet-wall force re-integration vs reported CL/CD/CM_y within 2%
  5. Skin-friction tangency (Cf . n ~ 0)
  6. Dual-P1 / quadrature load-preserving projection onto <geom_id>_dpanel_half.npz
     with symmetry_factor=2.0 via panel.neural.sensors.project_surface_rans_to_panel

All loads are full-aircraft normalized by (ref_area, ref_chord, ref_point) with
positive-y symmetric half-model convention (half_model=True, symmetry=True, symmetry_factor=2.0).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path, PureWindowsPath
from typing import Any
from functools import lru_cache

import numpy as np

SA_DIR = Path(__file__).resolve().parent
REPO_ROOT = SA_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from panel.neural.guards import DEFAULT_SHOCK_MACH_THRESHOLD  # noqa: E402
from panel.neural.sensors import (  # noqa: E402
    compute_surface_loads_np,
    project_surface_rans_to_panel,
)
from tools.neural.precompute_engine import AeroCaseSpec, mesh_content_sha16  # noqa: E402

DATASET_NAME = "multiwing_sa_rans"
REQUIRED_CSV_COLUMNS = ("x", "y", "z", "area", "nx", "ny", "nz", "Cp", "Cf_x", "Cf_y", "Cf_z")

# Default gate thresholds (wall-resolved y+ ~ 1.0 S-A RANS, < 3M polyhedral cells)
MIN_MEAN_YPLUS = 0.0
MAX_MEAN_YPLUS = 2.0
MAX_BUFFER_YPLUS_AREA_FRAC = 0.05
MAX_VOLUME_CELLS = 3_000_000
MAX_Q995_MACH = DEFAULT_SHOCK_MACH_THRESHOLD
MAX_LOAD_REL_ERR = 0.02
MAX_CF_NORMAL_RMS = 5.0e-4
MAX_CF_NORMAL_REL_RMS = 0.05
MAX_PROJ_REL_ERR = 0.02


def _sha256_files(*paths: Path) -> str:
    h = hashlib.sha256()
    for p in paths:
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def load_wall_surface_csv(csv_path: Path) -> dict[str, np.ndarray]:
    """Load wet-wall CSV exported by RunSaRansCase.java (with optional per-face ``yplus``)."""
    rows: list[list[float]] = []
    yplus_rows: list[float] = []
    has_yplus = False
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header: {csv_path}")
        missing = [col for col in REQUIRED_CSV_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV {csv_path} missing columns: {missing}")
        has_yplus = "yplus" in reader.fieldnames
        for r in reader:
            rows.append([float(r[col]) for col in REQUIRED_CSV_COLUMNS])
            if has_yplus:
                yplus_rows.append(float(r["yplus"]))
    if not rows:
        raise ValueError(f"No data rows in wall surface CSV: {csv_path}")
    arr = np.asarray(rows, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in wall surface CSV: {csv_path}")

    centers = arr[:, 0:3]
    areas = arr[:, 3]
    normals_raw = arr[:, 4:7]
    n_len = np.maximum(np.linalg.norm(normals_raw, axis=1, keepdims=True), 1e-30)
    normals = normals_raw / n_len
    cp = arr[:, 7]
    cf = arr[:, 8:11]
    out: dict[str, np.ndarray] = {
        "centers": centers,
        "areas": areas,
        "normals": normals,
        "cp": cp,
        "cf": cf,
    }
    if has_yplus:
        yp = np.asarray(yplus_rows, dtype=np.float64)
        if not np.all(np.isfinite(yp)):
            raise ValueError(f"Non-finite yplus values in wall surface CSV: {csv_path}")
        out["yplus"] = yp
    return out


def _weighted_quantile_np(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    if len(values) == 0:
        return float("nan")
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    tot = float(w.sum())
    if tot <= 0.0:
        return float("nan")
    order = np.argsort(values)
    v_s = values[order]
    cdf = np.cumsum(w[order]) / tot
    idx = int(np.searchsorted(cdf, q, side="left"))
    idx = min(max(idx, 0), len(v_s) - 1)
    return float(v_s[idx])


def _rel_err(a: float, b: float, floor: float) -> float:
    return abs(float(a) - float(b)) / max(abs(float(b)), float(floor))


def _load_dpanel_half_mesh(npz_path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with np.load(npz_path, allow_pickle=False) as d:
        xyz = np.asarray(d["xyz"], dtype=np.float64)
        faces = np.asarray(d["faces"], dtype=np.int64)
        meta: dict[str, Any] = {
            "face_component_id": np.asarray(d["face_component_id"], dtype=np.int64) if "face_component_id" in d else None,
            "ref_area": float(d["ref_area"]) if "ref_area" in d else 1.0,
            "ref_chord": float(d["ref_chord"]) if "ref_chord" in d else 1.0,
            "ref_point": tuple(float(v) for v in np.asarray(d["ref_point"], dtype=np.float64)) if "ref_point" in d else (0.0, 0.0, 0.0),
            "half_model": bool(d["half_model"]) if "half_model" in d else True,
            "symmetry": bool(d["symmetry"]) if "symmetry" in d else True,
            "symmetry_factor": float(d["symmetry_factor"]) if "symmetry_factor" in d else 2.0,
        }
    if xyz[:, 1].min() < -1e-6:
        raise ValueError(f"DPanel half mesh violates y >= 0: min_y={xyz[:, 1].min()}")
    return xyz, faces, meta


def _strip_y0_sym_faces(surf: dict[str, np.ndarray], scale_m: float) -> tuple[dict[str, np.ndarray], int]:
    centers = surf["centers"]
    normals = surf["normals"]
    is_sym = (np.abs(centers[:, 1]) <= 1e-5 * max(scale_m, 1e-3)) & (np.abs(normals[:, 1]) > 0.998)
    n_drop = int(np.sum(is_sym))
    if n_drop == 0:
        return surf, 0
    keep = ~is_sym
    return {k: v[keep] for k, v in surf.items()}, n_drop


def _check_and_orient_normals(
    surf: dict[str, np.ndarray],
    alpha_deg: float,
    ref_area: float,
    ref_chord: float,
    ref_point: tuple[float, float, float],
    reported: dict[str, float],
) -> tuple[dict[str, np.ndarray], dict[str, float], float, bool]:
    """Check wet-wall re-integrated forces against reported loads.

    STAR-CCM+ exports fluid-boundary area vectors pointing OUT of the fluid (into the wall),
    which is opposite DPanel's outward-from-solid wall normal. Test both +n and -n cleanly,
    recording ``normal_flipped`` explicitly in diagnostics.
    """
    floors = (0.05, 0.005, 0.02)

    def _eval_err(normals: np.ndarray) -> tuple[dict[str, float], float]:
        l = compute_surface_loads_np(
            surf["centers"],
            normals,
            surf["areas"],
            surf["cp"],
            surf["cf"],
            alpha_deg=alpha_deg,
            ref_area=ref_area,
            ref_chord=ref_chord,
            ref_point=ref_point,
            symmetry_factor=2.0,
        )
        errs = (
            _rel_err(l["CL"], reported["CL"], floors[0]),
            _rel_err(l["CD"], reported["CD"], floors[1]),
            _rel_err(l["CMy"], reported["CM_y"], floors[2]),
        )
        return l, max(errs)

    l_pos, err_pos = _eval_err(surf["normals"])
    l_neg, err_neg = _eval_err(-surf["normals"])

    if err_neg < err_pos and err_neg <= MAX_LOAD_REL_ERR:
        oriented = dict(surf)
        oriented["normals"] = -surf["normals"]
        return oriented, l_neg, err_neg, True
    return surf, l_pos, err_pos, False


def _source_path(sa_dir: Path, value: str) -> Path:
    """Resolve archived absolute Windows geometry names on a Linux compute node."""
    win = PureWindowsPath(value)
    if win.is_absolute() and not Path(value).is_absolute() and win.parent.name == "geometries":
        for root in (sa_dir, sa_dir.parent):
            candidate = root / "geometries" / win.name
            if candidate.is_file():
                return candidate
    return (sa_dir / value).resolve()


def result_identity(case, sa_dir):
    """Bind exported fields to the input geometry, disk model and flow."""
    h = hashlib.sha256(json.dumps(case, sort_keys=True).encode())
    h.update(_sha256_files(*(_source_path(sa_dir, case[k]) for k in ("step_file", "dpanel_npz"))).encode())
    return h.hexdigest()


def final_l1_passed(conv: dict[str, Any]) -> bool:
    # Gate 1: Unified DPanel L1 sliding-window-mean convergence (with legacy Cauchy fallback)
    if "converged_l1" in conv:
        cauchy_ok = bool(conv["converged_l1"])
    else:
        cauchy_ok = bool(conv.get("converged_cauchy", False))
        if "cl_asymptotic_satisfied" in conv:
            cauchy_ok = cauchy_ok and bool(conv["cl_asymptotic_satisfied"])
        if "cd_asymptotic_satisfied" in conv:
            cauchy_ok = cauchy_ok and bool(conv["cd_asymptotic_satisfied"])

    # Legacy exports can carry a pre-averaging convergence flag and final statistics.
    ranges, tol = conv.get("l1_range"), conv.get("l1_tol")
    if ranges is not None or tol is not None:
        cauchy_ok = cauchy_ok and all(
            0 <= float((ranges or {}).get(k, -1)) <= float((tol or {}).get(k, -1))
            for k in ("CL", "CD", "CM_y")
        )
    return cauchy_ok


def evaluate_case_gates(
    case_meta: dict[str, Any],
    case_dir: Path,
    *,
    sa_dir: Path = SA_DIR,
    checking_new_run: bool = False,
    training_mesh=None,
    projection_cache: dict | None = None,
    min_mean_yplus: float = MIN_MEAN_YPLUS,
    max_mean_yplus: float = MAX_MEAN_YPLUS,
    max_buffer_yplus_area_frac: float = MAX_BUFFER_YPLUS_AREA_FRAC,
    max_volume_cells: int = MAX_VOLUME_CELLS,
    max_q995_mach: float = MAX_Q995_MACH,
    max_load_rel_err: float = MAX_LOAD_REL_ERR,
    max_cf_normal_rms: float = MAX_CF_NORMAL_RMS,
    max_cf_normal_rel_rms: float = MAX_CF_NORMAL_REL_RMS,
    max_proj_rel_err: float = MAX_PROJ_REL_ERR,
) -> dict[str, Any]:
    """Run all 6 physical sanity gates on a single completed STAR-CCM+ case directory."""
    case_id = str(case_meta["case_id"])
    loads_path = case_dir / f"{case_id}_loads.json"
    wall_path = case_dir / f"{case_id}_wall_surface.csv"
    npz_path = _source_path(sa_dir, case_meta["dpanel_npz"])

    if not loads_path.is_file() or not wall_path.is_file():
        return {"case_id": case_id, "passed": False, "reason": "missing_output_files", "gates": {}}
    if not npz_path.is_file():
        return {"case_id": case_id, "passed": False, "reason": f"missing_dpanel_npz:{npz_path}", "gates": {}}

    if not checking_new_run:
        if any((case_dir / flag).exists() for flag in ("running.json", "failed_run.json")):
            return {"case_id": case_id, "passed": False, "reason": "unfinished_or_failed_run", "gates": {}}
        receipt = case_dir / "accepted_run.json"
        if receipt.is_file():
            saved = json.loads(receipt.read_text(encoding="utf8"))
            if (saved.get("identity") != result_identity(case_meta, sa_dir)
                    or saved.get("_loads.json") != _sha256_files(loads_path)
                    or saved.get("_wall_surface.csv") != _sha256_files(wall_path)):
                return {"case_id": case_id, "passed": False, "reason": "changed_input_or_output", "gates": {}}

    loads_doc = json.loads(loads_path.read_text(encoding="utf-8"))
    conv = loads_doc.get("convergence", {})
    loads = loads_doc.get("loads", {})
    diag = loads_doc.get("diagnostics", {})

    ref_area = float(case_meta["ref_area"])
    ref_chord = float(case_meta["ref_chord"])
    ref_point = tuple(float(v) for v in case_meta["ref_point"])
    alpha_deg = float(case_meta["alpha_deg"])

    cauchy_ok = final_l1_passed(conv)
    tier = str(conv.get("convergence_tier", "legacy"))
    prop = loads_doc.get("propulsion") or {}
    active = bool(case_meta.get("prop_active", False))
    identity_ok = (
        loads_doc.get("case_id") == case_id and loads_doc.get("geom_id") == case_meta["geom_id"]
        and all(loads_doc.get(k) is not None and np.isclose(float(loads_doc[k]), float(case_meta[k]), rtol=1e-6, atol=1e-6)
                for k in ("mach", "alpha_deg", "reynolds"))
        and bool(prop.get("prop_active", False)) == active
        and case_meta.get("half_model") is True and case_meta.get("symmetry") is True
        and case_meta.get("symmetry_factor") == 2 and float(case_meta.get("beta_deg", 0)) == 0
    )
    if active:
        disks = prop.get("disks") or []
        identity_ok = identity_ok and (
            len(disks) == len(case_meta.get("dpanel_disks", ())) == len(case_meta.get("prop_disks", ())) > 0
            and all(0 <= float(d.get("thrust_rel_err", -1)) <= 0.05 for d in disks)
        )

    # Gate 2: Wall y+ resolution (wall-resolved y+ ~ 1.0, hard buffer-layer [3, 30] <= 5% area)
    mean_yplus = float(diag.get("mean_yplus", float("inf")))

    # Gate 2b: Volume cell budget (when reported by STAR-CCM+ 2602 macro)
    vol_cells_raw = diag.get("volume_cell_count")
    vol_cells = int(vol_cells_raw) if vol_cells_raw is not None else None
    cell_budget_ok = vol_cells is not None and 0 < vol_cells <= int(max_volume_cells)

    # Gate 3: Subsonic local Mach
    q995_mach = float(diag.get("q995_local_mach", float("inf")))
    mach_ok = bool(np.isfinite(q995_mach) and q995_mach < max_q995_mach)

    # Load wet-wall CSV & strip any accidental y=0 symmetry faces
    if training_mesh is None:
        xyz_h, faces_h, mesh_meta = _load_dpanel_half_mesh(npz_path)
    else:
        xyz_h, faces_h, mesh_meta = training_mesh()
        if (mesh_meta["geom_id"] != case_meta["geom_id"]
                or not np.allclose([mesh_meta["ref_area"], mesh_meta["ref_chord"], *mesh_meta["ref_point"]],
                                   [ref_area, ref_chord, *ref_point])):
            return {"case_id": case_id, "passed": False, "reason": "mesh_identity_mismatch", "gates": {}}
    scale_m = max(float(np.ptp(xyz_h, axis=0).max()), 1e-3)
    raw_surf = load_wall_surface_csv(wall_path)
    surf, n_sym_stripped = _strip_y0_sym_faces(raw_surf, scale_m)

    # Gate 4: Wet-wall force re-integration vs reported CL/CD/CM_y (within 2%)
    reported_loads = {
        "CL": float(loads.get("CL", float("nan"))),
        "CD": float(loads.get("CD", float("nan"))),
        "CM_y": float(loads.get("CM_y", float("nan"))),
    }
    oriented_surf, reint_loads, reint_max_rel_err, normal_flipped = _check_and_orient_normals(
        surf, alpha_deg, ref_area, ref_chord, ref_point, reported_loads
    )
    reint_ok = bool(np.isfinite(reint_max_rel_err) and reint_max_rel_err <= max_load_rel_err)

    # Finalize Gate 2 using exact per-face area-weighted y+ when exported
    areas = oriented_surf["areas"]
    a_sum = max(float(areas.sum()), 1e-30)
    buffer_area_frac: float | None = None
    lt1_area_frac: float | None = None
    lt3_area_frac: float | None = None
    q95_yplus: float | None = None
    q99_yplus: float | None = None
    if "yplus" in oriented_surf:
        yp_arr = oriented_surf["yplus"]
        lt1_area_frac = float(areas[yp_arr < 1.0].sum() / a_sum)
        lt3_area_frac = float(areas[yp_arr < 3.0].sum() / a_sum)
        buffer_area_frac = float(areas[(yp_arr >= 3.0) & (yp_arr <= 30.0)].sum() / a_sum)
        q95_yplus = _weighted_quantile_np(yp_arr, areas, 0.95)
        q99_yplus = _weighted_quantile_np(yp_arr, areas, 0.99)
    elif "area_frac_buffer_3_to_30" in diag:
        buffer_area_frac = float(diag["area_frac_buffer_3_to_30"])
        if "area_frac_lt_1" in diag:
            lt1_area_frac = float(diag["area_frac_lt_1"])
        if "area_frac_lt_1" in diag and "area_frac_1_to_3" in diag:
            lt3_area_frac = float(diag["area_frac_lt_1"]) + float(diag["area_frac_1_to_3"])
        if "q95_yplus" in diag:
            q95_yplus = float(diag["q95_yplus"])
        if "q99_yplus" in diag:
            q99_yplus = float(diag["q99_yplus"])

    yplus_ok = bool(
        np.isfinite(mean_yplus)
        and (min_mean_yplus <= mean_yplus <= max_mean_yplus)
        and (
            buffer_area_frac is not None
            and np.isfinite(buffer_area_frac) and 0 <= buffer_area_frac <= max_buffer_yplus_area_frac
        )
    )

    # Gate 5: Tangential skin friction (Cf . n ~ 0)
    cf = oriented_surf["cf"]
    nrm = oriented_surf["normals"]
    cf_n = np.sum(cf * nrm, axis=1)
    cf_mag = np.maximum(np.linalg.norm(cf, axis=1), 1.0e-6)
    cf_n_rms = float(np.sqrt(np.sum(areas * cf_n * cf_n) / a_sum))
    cf_n_rel_rms = float(np.sqrt(np.sum(areas * (cf_n / cf_mag) ** 2) / a_sum))
    cf_tan_ok = bool(
        np.isfinite(cf_n_rms)
        and (cf_n_rms <= max_cf_normal_rms)
        and (cf_n_rel_rms <= max_cf_normal_rel_rms)
    )

    # Gate 6: Dual-P1 / quadrature load-preserving projection onto <geom_id>_dpanel_half.npz
    cp_proj, cf_proj, proj_diag = project_surface_rans_to_panel(
        oriented_surf["centers"],
        oriented_surf["normals"],
        oriented_surf["areas"],
        oriented_surf["cp"],
        oriented_surf["cf"],
        xyz_h,
        faces_h,
        ref_point=ref_point,
        preserve_loads=True,
        return_face_support=projection_cache is not None,
        return_diagnostics=True,
    )
    tris_h = xyz_h[faces_h]
    dst_c = tris_h.mean(axis=1)
    dst_cr = np.cross(tris_h[:, 1] - tris_h[:, 0], tris_h[:, 2] - tris_h[:, 0])
    dst_len = np.linalg.norm(dst_cr, axis=1)
    dst_a = 0.5 * dst_len
    dst_n = dst_cr / np.maximum(dst_len[:, None], 1e-30)

    proj_loads = compute_surface_loads_np(
        dst_c,
        dst_n,
        dst_a,
        cp_proj,
        cf_proj,
        alpha_deg=alpha_deg,
        ref_area=ref_area,
        ref_chord=ref_chord,
        ref_point=ref_point,
        symmetry_factor=2.0,
    )
    proj_max_rel_err = max(
        _rel_err(proj_loads["CL"], reint_loads["CL"], 0.05),
        _rel_err(proj_loads["CD"], reint_loads["CD"], 0.005),
        _rel_err(proj_loads["CMy"], reint_loads["CMy"], 0.02),
    )
    proj_ok = bool(
        np.all(np.isfinite(cp_proj))
        and np.all(np.isfinite(cf_proj))
        and proj_max_rel_err <= max_proj_rel_err
    )

    gates = {
        "case_identity": {"passed": bool(identity_ok)},
        "cauchy_converged": {"passed": cauchy_ok, "iterations": int(conv.get("iterations", -1))},
        "cell_budget": {"passed": cell_budget_ok, "volume_cell_count": vol_cells, "limit": int(max_volume_cells)},
        "yplus_mean": {
            "passed": yplus_ok,
            "value": mean_yplus,
            "min": min_mean_yplus,
            "limit": max_mean_yplus,
            "buffer_3_30_area_frac": buffer_area_frac,
            "limit_buffer_3_30_area_frac": max_buffer_yplus_area_frac,
            "lt1_area_frac": lt1_area_frac,
            "lt3_area_frac": lt3_area_frac,
            "q95_yplus": q95_yplus,
            "q99_yplus": q99_yplus,
        },
        "subsonic_mach_q995": {"passed": mach_ok, "value": q995_mach, "limit": max_q995_mach},
        "wet_wall_reintegration": {
            "passed": reint_ok,
            "max_rel_err": float(reint_max_rel_err),
            "limit": max_load_rel_err,
            "reported": reported_loads,
            "reintegrated": {k: float(reint_loads[k]) for k in ("CL", "CD", "CMy")},
            "normal_flipped": bool(normal_flipped),
            "y0_sym_faces_stripped": int(n_sym_stripped),
        },
        "cf_tangency": {
            "passed": cf_tan_ok,
            "rms_abs": cf_n_rms,
            "rms_rel": cf_n_rel_rms,
            "limit_abs": max_cf_normal_rms,
            "limit_rel": max_cf_normal_rel_rms,
        },
        "projection_load_preserving": {
            "passed": proj_ok,
            "max_rel_err": float(proj_max_rel_err),
            "limit": max_proj_rel_err,
            "method_actual": str(proj_diag.get("projection_method_actual", "unknown")),
            "projected": {k: float(proj_loads[k]) for k in ("CL", "CD", "CMy")},
            "src_symmetry_factor": float(proj_diag.get("src_symmetry_factor", 2.0)),
            "dst_symmetry_factor": float(proj_diag.get("dst_symmetry_factor", 2.0)),
        },
    }
    all_ok = all(g["passed"] for g in gates.values())
    if all_ok and projection_cache is not None:
        from panel.neural.rans_config import load_rans_mesh_smoothing_config
        projection_cache.update(
            mesh_sha16=mesh_content_sha16(xyz_h, faces_h),
            projection_fp=load_rans_mesh_smoothing_config().projection_fingerprint(),
            cp=cp_proj, cf=cf_proj, diag=proj_diag,
            source_loads=[reint_loads[k] for k in ("CL", "CD", "CMy")],
            projected_loads=[proj_loads[k] for k in ("CL", "CD", "CMy")],
        )
    return {
        "case_id": case_id,
        "passed": all_ok,
        "convergence_tier": tier,
        "loads": loads,
        "gates": gates,
        "reported_loads": reported_loads,
        "reintegrated_loads": reint_loads,
        "normal_flipped": normal_flipped,
        "loads_path": loads_path,
        "wall_path": wall_path,
        "npz_path": npz_path,
        "mesh_meta": mesh_meta,
    }


@lru_cache(maxsize=32)
def _training_mesh_loader(npz_path: Path, source_sha: str, meshing_fp: str):
    """Treat archived NPZs as exposed skin, never as a current training mesh."""
    from panel.universal_mesher import mesh_exposed_skin

    xyz, faces, meta = _load_dpanel_half_mesh(npz_path)
    with np.load(npz_path, allow_pickle=False) as d:
        geom_id = str(d["geom_id"])
    if not meta["half_model"] or not meta["symmetry"] or meta["symmetry_factor"] != 2.0:
        raise ValueError("Expected symmetric positive-y half surface")
    x, f, wall = mesh_exposed_skin(xyz, faces, half_model=True, return_meta=True)
    meta.update(geom_id=geom_id, source_sha256=source_sha, meshing_fp=meshing_fp,
                face_component_id=wall.get("face_component_id"))
    return lambda: (x, f, meta)


def _make_surface_loader(wall_path: Path, normal_flipped: bool, scale_m: float):
    def _loader() -> dict[str, np.ndarray]:
        surf = load_wall_surface_csv(wall_path)
        surf, _ = _strip_y0_sym_faces(surf, scale_m)
        if normal_flipped:
            surf = dict(surf)
            surf["normals"] = -surf["normals"]
        return {"face_" + k: surf[k] for k in ("centers", "areas", "normals", "cp", "cf")}
    return _loader


def ingest_sa_rans_results(
    *,
    manifest_path: Path = SA_DIR / "manifest_100_cases.json",
    results_dir: Path = SA_DIR / "results",
    split_filter: str | None = None,
    case_filter: set[str] | None = None,
    return_rejected: bool = False,
) -> list[AeroCaseSpec] | tuple[list[AeroCaseSpec], list[dict[str, Any]]]:
    """Build DPanel ``AeroCaseSpec`` records for all completed & gate-passing S-A RANS cases.

    Returns ``[]`` (or ``([], [])`` when ``return_rejected=True``) if ``results_dir`` is
    missing or contains no completed case directories.
    """
    if not results_dir.is_dir():
        return ([], []) if return_rejected else []
    if not manifest_path.is_file():
        return ([], []) if return_rejected else []

    sa_dir = manifest_path.resolve().parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = manifest.get("cases", [])

    specs: list[AeroCaseSpec] = []
    from panel.neural.rans_config import load_rans_mesh_smoothing_config
    meshing_fp = load_rans_mesh_smoothing_config().meshing_fingerprint()
    loaders = {}
    rejected: list[dict[str, Any]] = []

    for case_meta in cases:
        case_id = str(case_meta["case_id"])
        if case_filter is not None and case_id not in case_filter:
            continue
        split = str(case_meta["split"])
        if split_filter is not None and split != split_filter:
            continue
        case_dir = results_dir / case_id
        if not case_dir.is_dir():
            continue
        loads_path = case_dir / f"{case_id}_loads.json"
        wall_path = case_dir / f"{case_id}_wall_surface.csv"
        if not (loads_path.is_file() and wall_path.is_file()):
            continue

        npz_path = _source_path(sa_dir, case_meta["dpanel_npz"])
        projection_cache = {}
        if npz_path not in loaders and npz_path.is_file():
            try:
                loaders[npz_path] = _training_mesh_loader(npz_path, _sha256_files(npz_path), meshing_fp)
            except (KeyError, ValueError, RuntimeError) as exc:
                rejected.append({"case_id": case_id, "reason": f"training_mesh: {exc}", "gates": {}})
                continue
        res = evaluate_case_gates(case_meta, case_dir, sa_dir=sa_dir,
                                  training_mesh=loaders.get(npz_path), projection_cache=projection_cache)
        if res.get("convergence_tier") not in (None, "dataset", "precision", "legacy"):
            res.update(passed=False, reason="non_training_tier")
        if not res["passed"]:
            rejected.append(res)
            continue

        xyz_h, _, mesh_meta = loaders[npz_path]()
        scale_m = max(float(np.ptp(xyz_h, axis=0).max()), 1e-3)
        rep = res["reported_loads"]
        ref_point = tuple(float(v) for v in case_meta["ref_point"])

        specs.append(
            AeroCaseSpec(
                dataset=DATASET_NAME,
                split=split,
                case_name=case_id,
                geom_name=str(case_meta["geom_id"]),
                alpha_deg=float(case_meta["alpha_deg"]),
                mach=float(case_meta["mach"]),
                reynolds=float(case_meta["reynolds"]),
                mesh_loader=loaders[npz_path],
                projected_surface=projection_cache,
                ref_area=float(case_meta["ref_area"]),
                ref_chord=float(case_meta["ref_chord"]),
                ref_point=ref_point,
                symmetry=True,
                loads_rans=(float(rep["CL"]), float(rep["CD"]), float(rep["CM_y"])),
                integral_mask=(True, True, True),
                surface_loader=_make_surface_loader(Path(res["wall_path"]), bool(res["normal_flipped"]), scale_m),
                surface_content_hash=_sha256_files(loads_path, wall_path),
                extra_meta={
                    "geom_entity": str(case_meta["geom_id"]),
                    "source_skin_sha256": mesh_meta["source_sha256"],
                    "meshing_fp": mesh_meta["meshing_fp"],
                    "regime": str(case_meta.get("regime", "S")),
                    "slot": str(case_meta["slot"]),
                    "requested_family": str(case_meta.get("requested_family", case_meta.get("family", ""))),
                    "actual_family": str(case_meta.get("actual_family", case_meta.get("family", ""))),
                    "cv_fold": int(case_meta["cv_fold"]),
                    "half_model": True,
                    "symmetry": True,
                    "symmetry_factor": 2.0,
                    "pure_airframe": not bool(case_meta.get("prop_active", False)),
                    "prop_active": bool(case_meta.get("prop_active", False)),
                    # The prescribed disk model is incompressible. Use that same
                    # panel condition for the paired off run, not for the RANS labels.
                    **({"panel_mach": 0.0} if case_meta.get("prop_disks") else {}),
                    "dpanel_disks": case_meta.get("dpanel_disks", []) if case_meta.get("prop_active") else [],
                    "prop_disks": case_meta.get("prop_disks", []),
                    "convergence_tier": res["convergence_tier"],
                    "load_components": res["loads"],
                    "gates": res["gates"],
                },
            )
        )

    if return_rejected:
        return specs, rejected
    return specs


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate & inspect STAR-CCM+ S-A RANS results for DPanel ingestion.")
    parser.add_argument("--manifest", type=Path, default=SA_DIR / "manifest_100_cases.json")
    parser.add_argument("--results-dir", type=Path, default=SA_DIR / "results")
    parser.add_argument("--split", type=str, default="", help="Optional split filter (train_cv or test).")
    args = parser.parse_args()

    split_f = args.split.strip() or None
    accepted, rejected = ingest_sa_rans_results(
        manifest_path=args.manifest,
        results_dir=args.results_dir,
        split_filter=split_f,
        return_rejected=True,
    )
    print(f"Ingestion summary: accepted={len(accepted)}, rejected={len(rejected)}")
    for r in rejected:
        failed = [k for k, v in r.get("gates", {}).items() if not v.get("passed", False)]
        print(f"  [REJECT] {r['case_id']}: reason={r.get('reason', 'gate_fail')} failed_gates={failed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
