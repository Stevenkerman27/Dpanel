"""Raw-verified label sanity audit, projection de-aliasing, and unified 5-fold RANS DB builder.

Builds an immutable, content-verified 5-fold cross-validation database pooling 100% of
usable subsonic RANS splits across all four RANS datasets (BlendedNet, Double-Delta,
OptiWing3D, MF-VortexNet), while registering TU Delft PROWIM wind-tunnel polars as an
external zero-shot benchmark.

Key guarantees:
  1. Calibrates multi-neighbor 6D normal-aware load-conservative projection
     ``(k_nearest, normal_weight)`` directly against raw ``.vtk`` / ``.vtu`` meshes to
     suppress ``k_nearest=1`` sawtooth aliasing without bleeding across sharp TE creases.
  2. Audits every candidate anomaly against raw source files (never blaming raw CFD for
     naive unweighted point-max spikes or inviscid ``Cp_panel`` spikes).
  3. Separates confirmed upstream raw defects into ``quarantine_manifest.json`` and
     transonic out-of-domain cases into ``transonic_guard_audit.json``.
  4. Preserves already-solved DPanel fixed-wake states and exact VJPs verbatim.
  5. Partitions connected geometry-entity + mesh-SHA16 equivalence classes into 5
     stratified, zero-leakage folds (``fold_0 .. fold_4``) with SHA-256 shard manifests.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import glob
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from panel.compressibility import GAMMA_AIR, static_pressure_ratio
from panel.neural import (
    DEFAULT_SHOCK_MACH_THRESHOLD,
    compute_surface_loads_np,
    face_neighbors_k3,
    load_dpanel_solver_config,
    load_rans_mesh_smoothing_config,
    project_surface_rans_to_panel,
)
from tools.neural.blendednet_io import load_blendednet_cases, read_blendednet_vtk
from tools.neural.external_adapters import read_su2_surface_vtu
from tools.neural.precompute_engine import (file_sha256, mesh_content_sha16, _verify_existing_shards,
                                            precompute_config_fingerprint, TRAINING_WAKE_MODE,
                                            valid_panel_teacher, valid_teacher_vjp)

_DEFAULT_SMOOTHING = load_rans_mesh_smoothing_config()
UNIFIED_SCHEMA = "dpanel_p3_unified_cv5_v1"
PROJECTION_VERSION_V3 = _DEFAULT_SMOOTHING.projection.projection_version
RANS_DATASETS = ("blendednet", "double_delta", "optiwing3d", "mf_vortexnet")


def cp_stagnation_isentropic(mach: float) -> float:
    """Compressible isentropic stagnation pressure coefficient Cp_stag(M)."""
    m = float(mach)
    if m <= 1e-3:
        return 1.0
    m2 = m * m
    return float(((1.0 + 0.5 * (GAMMA_AIR - 1.0) * m2) ** (GAMMA_AIR / (GAMMA_AIR - 1.0)) - 1.0) / (0.5 * GAMMA_AIR * m2))


def local_mach_np(cp: np.ndarray, mach: float) -> np.ndarray:
    """Isentropic local Mach number from Cp and freestream Mach (NumPy)."""
    m = float(mach)
    cp_a = np.asarray(cp, dtype=np.float64)
    if m <= 1e-4:
        return np.zeros_like(cp_a)
    m2 = m * m
    gm1 = GAMMA_AIR - 1.0
    p_ratio = np.maximum(static_pressure_ratio(cp_a, m), 1e-6)
    m_loc2 = (2.0 / gm1) * ((1.0 + 0.5 * gm1 * m2) * (p_ratio ** (-gm1 / GAMMA_AIR)) - 1.0)
    return np.sqrt(np.maximum(m_loc2, 0.0))


def weighted_quantile_np(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Area-weighted quantile in [0, 1] for 1D arrays."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if len(v) == 0:
        return 0.0
    w_sum = float(w.sum())
    if w_sum <= 1e-30:
        return float(np.quantile(v, q))
    order = np.argsort(v)
    cdf = np.cumsum(w[order]) / w_sum
    idx = int(np.searchsorted(cdf, float(q)))
    idx = min(max(idx, 0), len(v) - 1)
    return float(v[order[idx]])


def mesh_face_geometry_np(xyz: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(centers [N,3], normals [N,3], areas [N])`` for a triangle mesh."""
    tris = np.asarray(xyz, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    centers = tris.mean(axis=1)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norm
    normals = cross / np.maximum(norm[:, None], 1e-30)
    return centers, normals, areas


def smooth_patch_roughness_metrics(
    cp: np.ndarray,
    xyz: np.ndarray,
    faces: np.ndarray,
    nbr: np.ndarray,
    nmask: np.ndarray,
    ref_chord: float = 1.0,
) -> dict[str, float]:
    """Measure crease-decoupled smooth-patch Dirichlet roughness & Laplacian sign-flip rate.

    Restricts evaluation to smooth upper-wing patches (``n_z > 0.5`` and downstream of
    the leading-edge stagnation/suction band) so genuine sharp-LE gradients and sharp-TE
    jumps do not confound projection sawtooth aliasing.
    """
    centers, normals, areas = mesh_face_geometry_np(xyz, faces)
    x_min = float(centers[:, 0].min())
    x_span = max(float(centers[:, 0].max() - x_min), 1e-6)
    l_ref = max(float(ref_chord), x_span)

    smooth_cos = load_rans_mesh_smoothing_config().projection.smooth_patch_cos_thresh
    smooth_face = (normals[:, 2] > 0.5) & (centers[:, 0] > x_min + 0.10 * x_span) & (centers[:, 0] < x_min + 0.92 * x_span)
    nbr_n = normals[nbr]  # [N, 3, 3]
    cos_n = (normals[:, None, :] * nbr_n).sum(axis=-1)
    edge_ok = nmask & (cos_n > smooth_cos) & smooth_face[:, None] & smooth_face[nbr]

    dc = (centers[nbr] - centers[:, None, :]) / l_ref
    d2 = (dc * dc).sum(axis=-1) + 1e-6
    dp = cp[nbr] - cp[:, None]
    w_edge = edge_ok.astype(np.float64)
    w_sum = float(w_edge.sum())
    if w_sum < 1.0:
        return {"dirichlet_roughness": 0.0, "lap_sign_flip_rate": 0.0, "lap_rms": 0.0, "n_smooth_faces": 0}

    face_a = np.where(smooth_face, areas, 0.0)
    edge_dir = (dp * dp) / d2 * w_edge
    face_den = np.maximum(w_edge.sum(axis=1), 1.0)
    dir_face = edge_dir.sum(axis=1) / face_den
    dir_rough = float((dir_face * face_a).sum() / max(float(face_a.sum()), 1e-30))

    # Discrete normalized Laplacian sign-flip rate across adjacent smooth faces (checkerboard indicator).
    nbr_valid_cnt = w_edge.sum(axis=1)
    has_all = smooth_face & (nbr_valid_cnt >= 2.0)
    lap = np.zeros_like(cp)
    lap[has_all] = (dp[has_all] * w_edge[has_all]).sum(axis=1) / nbr_valid_cnt[has_all]
    opp = edge_ok & has_all[:, None] & has_all[nbr] & ((lap[:, None] * lap[nbr]) < -1e-6)
    sign_flip_rate = float(opp.sum() / max((edge_ok & has_all[:, None] & has_all[nbr]).sum(), 1))
    lap_rms = float(np.sqrt(((lap[has_all] ** 2) * areas[has_all]).sum() / max(areas[has_all].sum(), 1e-30))) if np.any(has_all) else 0.0
    return {
        "dirichlet_roughness": dir_rough,
        "lap_sign_flip_rate": sign_flip_rate,
        "lap_rms": lap_rms,
        "n_smooth_faces": int(smooth_face.sum()),
    }


def _te_crease_bleed(
    cp_cand: np.ndarray,
    cp_k1: np.ndarray,
    normals: np.ndarray,
    nbr: np.ndarray,
    nmask: np.ndarray,
) -> float:
    """Mean |Cp_cand - Cp_k1| on faces adjacent to a sharp trailing-edge crease (n_i . n_j < te_crease_cos_thresh)."""
    te_cos = load_rans_mesh_smoothing_config().projection.te_crease_cos_thresh
    cos_n = (normals[:, None, :] * normals[nbr]).sum(axis=-1)
    te_face = np.any(nmask & (cos_n < te_cos), axis=1)
    if not np.any(te_face):
        return 0.0
    return float(np.mean(np.abs(cp_cand[te_face] - cp_k1[te_face])))


def bilateral_cp_mirror_l2(
    centers: np.ndarray,
    areas: np.ndarray,
    cp: np.ndarray,
    normals: np.ndarray,
    *,
    max_y_tol: float = 0.02,
) -> float:
    """Area-weighted L2 port-starboard Cp asymmetry on a full-span raw surface mesh."""
    pos = centers[:, 1] > 1e-4
    neg = centers[:, 1] < -1e-4
    if not np.any(pos) or not np.any(neg):
        return 0.0
    # Mirror +y query into -y side including normal orientation sign (y -> -y).
    span_scale = max(float(np.linalg.norm(centers.max(axis=0) - centers.min(axis=0))), 1e-6)
    nw = 0.15 * span_scale
    q_pos = np.column_stack((centers[pos, 0], -centers[pos, 1], centers[pos, 2], nw * normals[pos, 0], -nw * normals[pos, 1], nw * normals[pos, 2]))
    k_neg = np.column_stack((centers[neg, 0], centers[neg, 1], centers[neg, 2], nw * normals[neg, 0], nw * normals[neg, 1], nw * normals[neg, 2]))
    tree = cKDTree(k_neg)
    dists, nn = tree.query(q_pos, k=1)
    # Match only geometrically symmetric pairs (avoids flagging unstructured triangulation mismatch at tip).
    ok = dists <= float(max_y_tol) * span_scale
    if not np.any(ok):
        return 0.0
    diff = cp[pos][ok] - cp[neg][nn[ok]]
    w = areas[pos][ok]
    return float(np.sqrt((w * diff * diff).sum() / max(float(w.sum()), 1e-30)))


def audit_raw_surface_and_reproject(
    surf: dict[str, np.ndarray],
    xyz: np.ndarray,
    faces: np.ndarray,
    *,
    alpha_deg: float,
    mach: float,
    reynolds: float,
    ref_area: float,
    ref_chord: float,
    ref_point: tuple[float, float, float],
    loads_rans: tuple[float, float, float],
    k_nearest: int,
    normal_weight: float,
    preserve_loads: bool = True,
    symmetry_expected: bool = True,
    return_face_support: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, object], dict[str, object]]:
    """Audit raw VTK/VTU surface field physics and re-project onto DPanel mesh."""
    sc = surf["face_centers"]
    sn = surf["face_normals"]
    sa = surf["face_areas"]
    scp = surf["face_cp"]
    scf = surf["face_cf"]
    sf_raw = surf.get("faces")

    dst_tris = np.asarray(xyz, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    raw_scale = max(
        float(np.ptp(dst_tris.reshape(-1, 3), axis=0).max()) if len(dst_tris) else 1.0,
        float(np.ptp(sc, axis=0).max()) if len(sc) else 1.0,
        1e-6,
    )
    sn_len = np.maximum(np.linalg.norm(sn, axis=1), 1e-30)
    is_y0_cap = (np.abs(sc[:, 1]) <= 1e-5 * raw_scale) & (np.abs(sn[:, 1]) / sn_len > 0.998)
    if np.any(is_y0_cap) and not np.all(is_y0_cap):
        keep_w = ~is_y0_cap
        sc_w, sn_w, sa_w, scp_w, scf_w = sc[keep_w], sn[keep_w], sa[keep_w], scp[keep_w], scf[keep_w]
    else:
        sc_w, sn_w, sa_w, scp_w, scf_w = sc, sn, sa, scp, scf

    atot = max(float(sa_w.sum()), 1e-30)
    src_is_half = bool(
        len(sc_w) > 0
        and float(sc_w[:, 1].min()) >= -1e-4 * raw_scale
        and float(sc_w[:, 1].max()) > 1e-3 * raw_scale
    )
    src_sym = 2.0 if (symmetry_expected and src_is_half) else 1.0

    vtk_l = compute_surface_loads_np(
        sc_w, sn_w, sa_w, scp_w, scf_w, alpha_deg,
        ref_area=ref_area, ref_chord=ref_chord, ref_point=ref_point,
        symmetry_factor=src_sym,
    )
    # Lateral force & roll moment on bilateral full raw surface (zero expected for symmetric steady beta=0).
    if src_is_half and symmetry_expected:
        cy_raw = 0.0
        cl_roll_raw = 0.0
        cp_mirror_l2 = 0.0
    else:
        fp = -(scp_w[:, None] * sn_w) * sa_w[:, None]
        ff = scf_w * sa_w[:, None]
        ft = fp + ff
        r_vec = sc_w - np.asarray(ref_point, dtype=np.float64)[None, :]
        cy_raw = float(ft[:, 1].sum() / max(float(ref_area), 1e-12))
        cl_roll_raw = float(np.cross(r_vec, ft)[:, 0].sum() / max(float(ref_area) * float(ref_chord), 1e-12))
        cp_mirror_l2 = bilateral_cp_mirror_l2(sc_w, sa_w, scp_w, sn_w) if symmetry_expected else 0.0

    # Thermodynamic & Re-scaled friction checks on RAW surface field.
    cp_st = cp_stagnation_isentropic(mach)
    stag_area_frac = float(sa_w[scp_w > (cp_st + 0.10)].sum() / atot)
    vac_viol = bool(mach > 0.05 and float(np.min(static_pressure_ratio(scp_w, mach))) <= 0.0)
    m_loc_raw = local_mach_np(scp_w, mach)
    sup_area_frac = float(sa_w[m_loc_raw >= 1.0].sum() / atot)
    q99_m_raw = weighted_quantile_np(m_loc_raw, sa_w, 0.99)
    q995_m_raw = weighted_quantile_np(m_loc_raw, sa_w, 0.995)

    cf_mag = np.linalg.norm(scf_w, axis=1)
    cf_thresh = max(0.05, 15.0 / np.sqrt(max(float(reynolds), 1.0)))
    cf_blow_area_frac = float(sa_w[cf_mag > cf_thresh].sum() / atot)
    finite_ok = bool(np.isfinite(scp_w).all() and np.isfinite(scf_w).all() and np.isfinite(loads_rans).all())

    dcl = abs(float(loads_rans[0]) - float(vtk_l["CL"]))
    dcd = abs(float(loads_rans[1]) - float(vtk_l["CD"]))
    dcmy = abs(float(loads_rans[2]) - float(vtk_l["CMy"]))

    cp_proj, cf_proj, proj_diag = project_surface_rans_to_panel(
        sc, sn, sa, scp, scf, xyz, faces,
        src_points=surf.get("points"),
        src_faces=sf_raw,
        src_point_cp=surf.get("cp"),
        src_point_cf=surf.get("cf"),
        ref_point=ref_point,
        normal_weight=normal_weight,
        k_nearest=k_nearest,
        preserve_loads=preserve_loads,
        return_face_support=return_face_support,
        return_diagnostics=True,
    )
    proj_diag["k_nearest"] = int(k_nearest)
    proj_diag["normal_weight"] = float(normal_weight)

    dc, dn, da = mesh_face_geometry_np(xyz, faces)
    dst_sym = float(proj_diag.get("dst_symmetry_factor", 1.0)) if symmetry_expected else 1.0
    proj_l = compute_surface_loads_np(
        dc, dn, da, cp_proj, cf_proj, alpha_deg,
        ref_area=ref_area, ref_chord=ref_chord, ref_point=ref_point,
        symmetry_factor=dst_sym,
    )

    # Also measure pre-KKT projection load gap from proj_diag pressure_gap_fx_fz_my.
    audit: dict[str, object] = {
        "finite_ok": finite_ok,
        "src_half_model": bool(src_is_half),
        "dst_half_model": bool(proj_diag.get("dst_half_model", False)),
        "src_symmetry_factor": float(src_sym),
        "dst_symmetry_factor": float(dst_sym),
        "projection_version": str(proj_diag.get("projection_version", "")),
        "projection_method_actual": str(proj_diag.get("projection_method_actual", "")),
        "projection_fallback_used": bool(proj_diag.get("fallback_used", False)),
        "loads_vtk": [float(vtk_l["CL"]), float(vtk_l["CD"]), float(vtk_l["CMy"])],
        "loads_proj": [float(proj_l["CL"]), float(proj_l["CD"]), float(proj_l["CMy"])],
        "cd_friction_raw": float(vtk_l["CD_friction"]),
        "cd_pressure_raw": float(vtk_l["CD_pressure"]),
        "cd_friction_proj": float(proj_l["CD_friction"]),
        "cd_pressure_proj": float(proj_l["CD_pressure"]),
        "delta_cl_rans_vtk": dcl,
        "delta_cd_rans_vtk": dcd,
        "delta_cmy_rans_vtk": dcmy,
        "cy_raw": cy_raw,
        "cl_roll_raw": cl_roll_raw,
        "cp_mirror_l2_raw": cp_mirror_l2,
        "cp_raw_min": float(scp_w.min()),
        "cp_raw_max": float(scp_w.max()),
        "cp_raw_q01_area": weighted_quantile_np(scp_w, sa_w, 0.01),
        "cp_stag_limit": cp_st,
        "stag_area_frac_gt_p10": stag_area_frac,
        "vac_viol": vac_viol,
        "cf_thresh_re": float(cf_thresh),
        "cf_blow_area_frac": cf_blow_area_frac,
        "cf_raw_max": float(cf_mag.max()),
        "rans_supersonic_area_frac": sup_area_frac,
        "rans_q99_mach": q99_m_raw,
        "rans_q995_mach": q995_m_raw,
        "rans_max_mach": float(m_loc_raw.max()),
    }
    return cp_proj, cf_proj, proj_diag, audit


def classify_rans_defects(
    *,
    dataset: str,
    loads_rans: tuple[float, float, float],
    audit: dict[str, object],
    scheme: str = "JST",
    meta: dict[str, object] | None = None,
) -> tuple[list[str], bool]:
    """Return ``(reject_reasons, is_transonic_ood)`` using the 5 audited defect rules."""
    reasons: list[str] = []
    if scheme.upper() == "AUSM":
        reasons.append("scheme_fallback_ausm")

    if not bool(audit.get("finite_ok", True)):
        reasons.append("thermodynamic_violation")
    elif float(loads_rans[1]) <= 0.0:
        reasons.append("thermodynamic_violation")
    elif "cd_friction_raw" in audit and float(audit["cd_friction_raw"]) <= 0.0:
        reasons.append("thermodynamic_violation")
    elif bool(audit.get("vac_viol", False)):
        reasons.append("thermodynamic_violation")
    elif float(audit.get("stag_area_frac_gt_p10", 0.0)) >= 0.01:
        reasons.append("thermodynamic_violation")
    elif float(audit.get("cf_blow_area_frac", 0.0)) >= 0.01:
        reasons.append("thermodynamic_violation")

    if "delta_cl_rans_vtk" in audit:
        if (
            float(audit["delta_cl_rans_vtk"]) > 0.01
            or float(audit["delta_cd_rans_vtk"]) > 0.002
            or float(audit["delta_cmy_rans_vtk"]) > 0.01
        ):
            reasons.append("load_surface_inconsistency")

    if "cy_raw" in audit:
        if (
            abs(float(audit["cy_raw"])) > 0.005
            or abs(float(audit["cl_roll_raw"])) > 0.003
            or float(audit.get("cp_mirror_l2_raw", 0.0)) > 0.15
        ):
            reasons.append("broken_bilateral_symmetry")

    # Unified subsonic shock-free filter evaluated strictly on RANS pressure labels.
    is_transonic = False
    if dataset == "optiwing3d" and meta is not None:
        if float(meta.get("max_local_mach", 0.0)) >= DEFAULT_SHOCK_MACH_THRESHOLD:
            is_transonic = True
    if (
        float(audit.get("rans_supersonic_area_frac", 0.0)) >= 0.01
        or float(audit.get("rans_q99_mach", 0.0)) >= DEFAULT_SHOCK_MACH_THRESHOLD
    ):
        is_transonic = True
    if is_transonic:
        reasons.append("transonic_shock_out_of_domain")

    # Deduplicate preserving order.
    dedup = list(dict.fromkeys(reasons))
    return dedup, is_transonic


def _build_raw_surface_lookup(data_root: Path) -> dict[str, dict[str, object]]:
    """Build fast path lookup for raw BlendedNet .vtk and Double-Delta .vtu files."""
    lookup: dict[str, dict[str, object]] = {"blendednet": {}, "double_delta": {}}

    bn_root = data_root / "blendednet" / "extracted"
    for sp in ("train", "test"):
        for c in load_blendednet_cases(bn_root, sp, only_existing_vtk=True):
            lookup["blendednet"][f"{sp}:{c.case_name}"] = {
                "path": str(c.vtk_path),
                "kind": "vtk",
                "loads_table": (float(c.cl), float(c.cd), float(c.cmy)),
            }

    dd_manifest = json.loads((data_root / "double_delta" / "dpanel_ready" / "manifest.json").read_text(encoding="utf-8"))
    dd_ext = data_root / "double_delta" / "extracted"
    for src_sp, sp_data in dd_manifest["splits"].items():
        canon_sp = "test" if src_sp == "holdout" else src_sp
        seen: dict[str, dict] = {}
        for r in sp_data["records"]:
            cn = str(r["case_name"])
            vtu_parent = Path(str(r["surface_vtu"])).parent.name
            if cn not in seen:
                seen[cn] = r
            else:
                prev_parent = Path(str(seen[cn]["surface_vtu"])).parent.name
                if prev_parent.endswith("AOA2") and not vtu_parent.endswith("AOA2"):
                    seen[cn] = r
        for cn, r in seen.items():
            full_cn = f"dd_{canon_sp}_{cn}"
            lookup["double_delta"][f"{canon_sp}:{full_cn}"] = {
                "path": str(dd_ext / str(r["surface_vtu"])),
                "kind": "vtu",
                "scheme": str(r.get("scheme", "JST")),
            }
    return lookup


def _verified_inputs(split_dir: Path, dataset: str, sources: dict):
    """Require exact effective policy, shard bytes and per-case provenance."""
    index = split_dir / "completed_cases.json"
    saved = json.loads(index.read_text(encoding="utf8"))
    cfg = saved["config"]
    expected = precompute_config_fingerprint(cfg["dataset_config"])
    if (cfg != expected or saved["fingerprint"] != expected["fingerprint"]
            or saved["schema"] != expected["schema"] or cfg["wake_mode"] != TRAINING_WAKE_MODE):
        raise ValueError(f"Stale or non-production teacher configuration: {index}")
    entries = _verify_existing_shards(split_dir, saved)
    if not entries or any(not sh.get("sha256") for sh in entries):
        raise ValueError(f"Missing checksummed shards: {index}")
    sources[f"{dataset}/{split_dir.name}"] = file_sha256(index)
    seen = set()
    for sh in entries:
        path = split_dir / sh["file"]
        items = torch.load(path, map_location="cpu", weights_only=False)
        for rec in items:
            name = rec["case_name"]
            if (name in seen or rec["dataset"] != dataset or rec["split"] != split_dir.name
                    or any(rec.get(k) != expected[k] for k in
                           ("fingerprint", "schema", "dpanel_solver_fp", "rans_smoothing_fp", "wake_mode"))
                    or not rec.get("case_signature")
                    or rec["case_signature"] != saved["case_signatures"].get(name)):
                raise ValueError(f"Duplicate or incompatible record {path}: {name}")
            seen.add(name)
            yield rec
    if seen != set(saved["completed"]):
        raise ValueError(f"Manifest and loaded cases differ: {index}")


def calibrate_surface_projection(
    data_root: Path,
    raw_lookup: dict[str, dict[str, object]],
    *,
    k_grid: tuple[int, ...] = (1, 4, 8),
    nw_grid: tuple[float, ...] = (0.08, 0.15, 0.25),
    n_samples_per_ds: int = 12,
    subdir: str = "precomputed_v3",
    seed: int = 42,
) -> tuple[dict[str, object], dict[str, object]]:
    """Sweep ``(k_nearest, normal_weight)`` on representative BlendedNet & Double-Delta cases."""
    rng = random.Random(seed)
    samples: list[dict[str, object]] = []
    for ds in ("blendednet", "double_delta"):
        cand = []
        for rec in _verified_inputs(data_root / ds / subdir / "shards" / "train", ds, {}):
            if not valid_panel_teacher(rec, TRAINING_WAKE_MODE):
                continue
            if ds == "double_delta" and str((rec.get("meta") or {}).get("scheme", "JST")).upper() == "AUSM":
                continue
            key = f"{rec['split']}:{rec['case_name']}"
            if key in raw_lookup[ds]:
                cand.append(rec)
        # Pick spread across alpha_deg (attached, moderate, high-alpha).
        cand.sort(key=lambda r: float(r["alpha_deg"]))
        if len(cand) > n_samples_per_ds:
            idxs = np.linspace(0, len(cand) - 1, n_samples_per_ds).astype(int).tolist()
            chosen = [cand[i] for i in idxs]
        else:
            chosen = cand
        for rec in chosen:
            info = raw_lookup[ds][f"{rec['split']}:{rec['case_name']}"]
            surf = read_blendednet_vtk(info["path"]) if info["kind"] == "vtk" else read_su2_surface_vtu(info["path"])
            xyz = rec["xyz"].numpy().astype(np.float64)
            faces = rec["faces"].numpy().astype(np.int64)
            nbr = rec["neighbors"].numpy().astype(np.int64)
            nmask = rec["neighbor_mask"].numpy().astype(bool)
            _, normals, _ = mesh_face_geometry_np(xyz, faces)
            samples.append(
                {
                    "dataset": ds,
                    "case_name": str(rec["case_name"]),
                    "alpha_deg": float(rec["alpha_deg"]),
                    "ref_chord": float(rec.get("ref_chord", 1.0)),
                    "ref_point": tuple(float(v) for v in rec.get("ref_point", (0.0, 0.0, 0.0))),
                    "surf": surf,
                    "xyz": xyz,
                    "faces": faces,
                    "normals": normals,
                    "nbr": nbr,
                    "nmask": nmask,
                    "raw_q01_cp": weighted_quantile_np(surf["face_cp"], surf["face_areas"], 0.01),
                }
            )

    # Precompute k=1, nw=0.25 reference for TE cross-bleed and roughness normalization.
    base_cp_by_case: dict[tuple[str, str], np.ndarray] = {}
    base_rough_by_ds: dict[str, list[float]] = {"blendednet": [], "double_delta": []}
    for s in samples:
        surf = s["surf"]
        cp1, _, _ = project_surface_rans_to_panel(
            surf["face_centers"], surf["face_normals"], surf["face_areas"],
            surf["face_cp"], surf["face_cf"], s["xyz"], s["faces"],
            ref_point=s["ref_point"], normal_weight=0.25, k_nearest=1, preserve_loads=True, return_diagnostics=True,
        )
        base_cp_by_case[(s["dataset"], s["case_name"])] = cp1
        rm = smooth_patch_roughness_metrics(cp1, s["xyz"], s["faces"], s["nbr"], s["nmask"], s["ref_chord"])
        base_rough_by_ds[s["dataset"]].append(rm["dirichlet_roughness"])

    sweep_rows: list[dict[str, object]] = []
    for k in k_grid:
        for nw in nw_grid:
            by_ds: dict[str, list[dict[str, float]]] = {"blendednet": [], "double_delta": []}
            for s in samples:
                surf = s["surf"]
                cp_p, cf_p, diag = project_surface_rans_to_panel(
                    surf["face_centers"], surf["face_normals"], surf["face_areas"],
                    surf["face_cp"], surf["face_cf"], s["xyz"], s["faces"],
                    ref_point=s["ref_point"], normal_weight=nw, k_nearest=k, preserve_loads=True, return_diagnostics=True,
                )
                rm = smooth_patch_roughness_metrics(cp_p, s["xyz"], s["faces"], s["nbr"], s["nmask"], s["ref_chord"])
                _, _, areas_p = mesh_face_geometry_np(s["xyz"], s["faces"])
                q01_p = weighted_quantile_np(cp_p, areas_p, 0.01)
                peak_ret = abs(q01_p - s["raw_q01_cp"]) / max(abs(s["raw_q01_cp"]), 0.5)
                bleed = _te_crease_bleed(cp_p, base_cp_by_case[(s["dataset"], s["case_name"])], s["normals"], s["nbr"], s["nmask"])
                gap_norm = float(np.linalg.norm(diag.get("pressure_gap_fx_fz_my", [0.0, 0.0, 0.0]))) / max(float(areas_p.sum()), 1e-6)
                by_ds[s["dataset"]].append(
                    {
                        "dirichlet_roughness": rm["dirichlet_roughness"],
                        "lap_sign_flip_rate": rm["lap_sign_flip_rate"],
                        "peak_err_rel": peak_ret,
                        "te_bleed": bleed,
                        "pre_kkt_gap_norm": gap_norm,
                        "post_max_res": float(diag.get("post_max_load_residual", 0.0)),
                    }
                )
            row: dict[str, object] = {"k_nearest": int(k), "normal_weight": float(nw), "by_dataset": {}}
            rough_ratios = []
            flip_rates = []
            peak_errs = []
            bleeds = []
            for ds in ("blendednet", "double_delta"):
                vals = by_ds[ds]
                base_r = max(float(np.mean(base_rough_by_ds[ds])), 1e-12)
                mean_r = float(np.mean([v["dirichlet_roughness"] for v in vals]))
                mean_f = float(np.mean([v["lap_sign_flip_rate"] for v in vals]))
                mean_pk = float(np.mean([v["peak_err_rel"] for v in vals]))
                mean_bl = float(np.mean([v["te_bleed"] for v in vals]))
                mean_gap = float(np.mean([v["pre_kkt_gap_norm"] for v in vals]))
                max_res = float(np.max([v["post_max_res"] for v in vals]))
                row["by_dataset"][ds] = {
                    "dirichlet_roughness": mean_r,
                    "roughness_ratio_vs_k1": mean_r / base_r,
                    "lap_sign_flip_rate": mean_f,
                    "peak_err_rel": mean_pk,
                    "te_bleed": mean_bl,
                    "pre_kkt_gap_norm": mean_gap,
                    "max_post_load_residual": max_res,
                }
                rough_ratios.append(mean_r / base_r)
                flip_rates.append(mean_f)
                peak_errs.append(mean_pk)
                bleeds.append(mean_bl)
            row["mean_roughness_ratio"] = float(np.mean(rough_ratios))
            row["mean_lap_sign_flip_rate"] = float(np.mean(flip_rates))
            row["mean_peak_err_rel"] = float(np.mean(peak_errs))
            row["mean_te_bleed"] = float(np.mean(bleeds))
            # Composite score: prioritize smooth-patch sawtooth cut while guarding LE peak & TE bleed.
            row["score"] = (
                1.0 * row["mean_roughness_ratio"]
                + 2.0 * row["mean_lap_sign_flip_rate"]
                + 1.5 * row["mean_peak_err_rel"]
                + 2.0 * row["mean_te_bleed"]
            )
            sweep_rows.append(row)
            print(
                f"[proj-cal] k={k} nw={nw:.2f} | rough_ratio={row['mean_roughness_ratio']:.3f} "
                f"flip={row['mean_lap_sign_flip_rate']:.3f} peak_err={row['mean_peak_err_rel']:.3f} "
                f"te_bleed={row['mean_te_bleed']:.4f} score={row['score']:.3f}",
                flush=True,
            )

    # Prefer strictly multi-neighbor (k>=4) if it improves or matches k=1 roughness cleanly without TE bleed.
    valid_cands = [r for r in sweep_rows if r["mean_te_bleed"] < 0.05]
    best = min(valid_cands if valid_cands else sweep_rows, key=lambda r: float(r["score"]))
    selected = {
        "projection_version": PROJECTION_VERSION_V3,
        "k_nearest": int(best["k_nearest"]),
        "normal_weight": float(best["normal_weight"]),
        "preserve_loads": True,
        "n_calibration_samples": len(samples),
    }
    return selected, {"selected": selected, "sweep": sweep_rows}


def _surface_worker(task: dict[str, object]) -> dict[str, object]:
    """Process-pool worker reading one raw VTK/VTU, auditing physics, and re-projecting."""
    kind = str(task["kind"])
    path = str(task["path"])
    surf = read_blendednet_vtk(path) if kind == "vtk" else read_su2_surface_vtu(path)
    cp_proj, cf_proj, proj_diag, audit = audit_raw_surface_and_reproject(
        surf,
        np.asarray(task["xyz"], dtype=np.float64),
        np.asarray(task["faces"], dtype=np.int64),
        alpha_deg=float(task["alpha_deg"]),
        mach=float(task["mach"]),
        reynolds=float(task["reynolds"]),
        ref_area=float(task["ref_area"]),
        ref_chord=float(task["ref_chord"]),
        ref_point=tuple(float(v) for v in task["ref_point"]),
        loads_rans=tuple(float(v) for v in task["loads_rans"]),
        k_nearest=int(task["k_nearest"]),
        normal_weight=float(task["normal_weight"]),
        preserve_loads=True,
        symmetry_expected=True,
        return_face_support=True,
    )
    return {
        "idx": int(task["idx"]),
        "cp_rans": cp_proj.astype(np.float32),
        "cf_rans": cf_proj.astype(np.float32),
        "proj_diag": proj_diag,
        "audit": audit,
    }


def _audit_tap_record(rec: dict) -> dict[str, object]:
    """Audit tap-to-face normal distance, thermodynamic & supersonic bounds for tap datasets."""
    xyz = rec["xyz"].numpy().astype(np.float64)
    faces = rec["faces"].numpy().astype(np.int64)
    _, _, areas = mesh_face_geometry_np(xyz, faces)
    m = float(rec["mach"])
    tm = rec["tap_mask"].numpy().astype(bool)
    tcp = rec["tap_cp"].numpy().astype(np.float64)[tm]
    loads_rans = rec["loads_rans"].numpy().astype(np.float64)
    finite_ok = bool(np.isfinite(loads_rans).all() and (len(tcp) == 0 or np.isfinite(tcp).all()))
    cp_st = cp_stagnation_isentropic(m)
    stag_frac = float(np.mean(tcp > cp_st + 0.10)) if len(tcp) else 0.0
    vac_viol = bool(m > 0.05 and len(tcp) and float(np.min(static_pressure_ratio(tcp, m))) <= 0.0)
    ml = local_mach_np(tcp, m) if len(tcp) else np.zeros(1)
    sup_frac = float(np.mean(ml >= 1.0)) if len(tcp) else 0.0
    q99_m = float(np.quantile(ml, 0.99)) if len(tcp) else 0.0
    q995_m = float(np.quantile(ml, 0.995)) if len(tcp) else 0.0
    return {
        "finite_ok": finite_ok,
        "n_valid_taps": int(len(tcp)),
        "cp_raw_min": float(tcp.min()) if len(tcp) else 0.0,
        "cp_raw_max": float(tcp.max()) if len(tcp) else 0.0,
        "cp_stag_limit": cp_st,
        "stag_area_frac_gt_p10": stag_frac,
        "vac_viol": vac_viol,
        "cf_blow_area_frac": 0.0,
        "rans_supersonic_area_frac": sup_frac,
        "rans_q99_mach": q99_m,
        "rans_q995_mach": q995_m,
        "rans_max_mach": float(ml.max()) if len(tcp) else 0.0,
    }


def _assign_stratified_5folds(records: list[dict], *, n_folds: int = 5, seed: int = 42) -> dict[str, int]:
    """Assign connected (entity_uid, mesh_sha16) equivalence classes into balanced stratified 5 folds."""
    parent: dict[str, str] = {}

    def _find(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    ent_dataset: dict[str, str] = {}
    ent_cases: dict[str, int] = {}
    rec_ents: list[str] = []
    for r in records:
        ds = str(r["dataset"])
        ent = str((r.get("meta") or {}).get("geom_entity", r["geom_name"]))
        ent_uid = f"{ds}:{ent}"
        rec_ents.append(ent_uid)
        ent_dataset[ent_uid] = ds
        ent_cases[ent_uid] = ent_cases.get(ent_uid, 0) + 1
        ek = f"e:{ent_uid}"
        parent.setdefault(ek, ek)
        mh = str(r["mesh_sha16"])
        hk = f"h:{mh}"
        parent.setdefault(hk, hk)
        _union(ek, hk)

    # Group clusters by dominant dataset; sort by size descending + seeded tie-break for balanced round-robin.
    clusters: dict[str, list[str]] = {}
    for ent_uid in sorted(ent_dataset):
        root = _find(f"e:{ent_uid}")
        clusters.setdefault(root, []).append(ent_uid)

    by_ds: dict[str, list[tuple[int, str, list[str]]]] = {}
    rng = random.Random(seed)
    for root, members in sorted(clusters.items()):
        ds_counts: dict[str, int] = {}
        n_tot = 0
        for m in members:
            ds_counts[ent_dataset[m]] = ds_counts.get(ent_dataset[m], 0) + ent_cases[m]
            n_tot += ent_cases[m]
        dom_ds = sorted(ds_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        by_ds.setdefault(dom_ds, []).append((n_tot, root, members))

    ent_to_fold: dict[str, int] = {}
    for ds_name in sorted(by_ds):
        items = by_ds[ds_name]
        # Deterministic shuffle inside equal-size groups, then snake-draft across folds by case count.
        rng.shuffle(items)
        items.sort(key=lambda t: -t[0])
        fold_totals = [0] * n_folds
        for n_tot, _root, members in items:
            # Assign to fold with fewest cases from this dataset so far (exact balance).
            best_f = min(range(n_folds), key=lambda f: (fold_totals[f], f))
            fold_totals[best_f] += n_tot
            for m in members:
                ent_to_fold[m] = best_f
    return ent_to_fold


def _verify_cross_fold_isolation(folds_recs: list[list[dict]]) -> None:
    """Assert zero leakage of geom_uid, entity_uid, or mesh_sha16 across all 10 fold pairs."""
    infos = []
    for f_recs in folds_recs:
        g_set, e_set, h_set = set(), set(), set()
        for r in f_recs:
            ds = str(r["dataset"])
            g_set.add(f"{ds}:{r['geom_name']}")
            e_set.add(f"{ds}:{(r.get('meta') or {}).get('geom_entity', r['geom_name'])}")
            h_set.add(str(r["mesh_sha16"]))
        infos.append((g_set, e_set, h_set))

    for i in range(len(infos)):
        for j in range(i + 1, len(infos)):
            for label, idx in (("geom_uid", 0), ("entity_uid", 1), ("mesh_sha16", 2)):
                ov = infos[i][idx] & infos[j][idx]
                if ov:
                    raise RuntimeError(
                        f"Cross-fold leakage ({label}) between fold_{i} and fold_{j}: {sorted(ov)[:5]}"
                    )


def _panel_l1_valid(rec: dict) -> tuple[bool, str]:
    return valid_panel_teacher(rec, TRAINING_WAKE_MODE), str(rec.get("free_wake_status") or "missing")


def build_unified_rans_db(
    data_root: Path,
    out_dir: Path,
    report_dir: Path,
    *,
    workers: int = 12,
    shard_size: int = 128,
    seed: int = 42,
    k_nearest_override: int = 0,
    normal_weight_override: float = 0.0,
    recalibrate_projection: bool = False,
    strict_abort_pct: float = 3.0,
    force_exclude_high_defect: bool = False,
    precomputed_subdir: str = "precomputed_v3",
) -> dict[str, object]:
    """Run raw-verified audit, schema-locked de-aliased re-projection, and 5-fold build."""
    t_start = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    raw_lookup = _build_raw_surface_lookup(data_root)
    scfg = load_dpanel_solver_config()

    eff_subdir = str(precomputed_subdir).strip() or "precomputed_v3"
    sources = {}

    # 1. Load latest validated schema projection config by default; sweep only when explicitly requested.
    rcfg = load_rans_mesh_smoothing_config()
    if k_nearest_override > 0 and normal_weight_override > 0.0:
        proj_cfg = {
            "projection_version": rcfg.projection.projection_version,
            "rans_smoothing_version": rcfg.config_version,
            "rans_smoothing_fp": rcfg.fingerprint(),
            "k_nearest": int(k_nearest_override),
            "normal_weight": float(normal_weight_override),
            "preserve_loads": bool(rcfg.projection.preserve_loads),
            "n_calibration_samples": 0,
            "source": "cli_override",
        }
        cal_report: dict[str, object] = {"selected": proj_cfg, "sweep": []}
    elif recalibrate_projection:
        proj_cfg, cal_report = calibrate_surface_projection(data_root, raw_lookup, seed=seed, subdir=eff_subdir)
        proj_cfg["rans_smoothing_version"] = rcfg.config_version
        proj_cfg["rans_smoothing_fp"] = rcfg.fingerprint()
        proj_cfg["source"] = "recalibrated"
    else:
        proj_cfg = {
            "projection_version": rcfg.projection.projection_version,
            "rans_smoothing_version": rcfg.config_version,
            "rans_smoothing_fp": rcfg.fingerprint(),
            "k_nearest": int(rcfg.projection.k_nearest),
            "normal_weight": float(rcfg.projection.normal_weight),
            "idw_power": float(rcfg.projection.idw_power),
            "preserve_loads": bool(rcfg.projection.preserve_loads),
            "n_calibration_samples": 0,
            "source": "schema_default",
        }
        cal_report = {"selected": proj_cfg, "sweep": []}

    k_star = int(proj_cfg["k_nearest"])
    nw_star = float(proj_cfg["normal_weight"])
    print(f"[unified_db] Selected projection: k_nearest={k_star}, normal_weight={nw_star}", flush=True)

    # 2. Load all precomputed shards across 4 RANS datasets (preserving solved DPanel states + VJPs!).
    all_records: list[dict] = []
    raw_counts_by_ds: dict[str, int] = {}
    for ds in RANS_DATASETS:
        sp_root = data_root / ds / eff_subdir / "shards"
        ds_recs: list[dict] = []
        dirs = sorted(d for d in sp_root.iterdir() if d.is_dir() and (
            (d / "completed_cases.json").is_file() or any(d.glob("shard_*.pt"))))
        if not dirs:
            raise FileNotFoundError(f"No production shards in {sp_root}")
        for directory in dirs:
            for rec in _verified_inputs(directory, ds, sources):
                orig_sp = directory.name
                orig_cn = str(rec["case_name"])
                meta = dict(rec.get("meta") or {})
                meta["orig_split"] = orig_sp
                meta["orig_case_name"] = orig_cn
                meta.setdefault("geom_entity", str(rec["geom_name"]))
                if ds == "blendednet":
                    meta["scheme"] = "FUN3D"
                elif ds == "optiwing3d":
                    meta["scheme"] = "ADflow"
                elif ds == "mf_vortexnet":
                    meta["scheme"] = "CFD_VortexNet"
                rec_copy = dict(rec)
                rec_copy["dataset"] = ds
                rec_copy["meta"] = meta
                rec_copy["case_name"] = f"{orig_sp}:{orig_cn}"
                if not rec_copy.get("mesh_sha16"):
                    rec_copy["mesh_sha16"] = mesh_content_sha16(
                        rec_copy["xyz"].numpy(), rec_copy["faces"].numpy()
                    )
                # Ensure unique lookup key preserved.
                rec_copy["_raw_key"] = f"{orig_sp}:{orig_cn}"
                ds_recs.append(rec_copy)
        raw_counts_by_ds[ds] = len(ds_recs)
        all_records.extend(ds_recs)
        print(f"[unified_db] Loaded {ds}: {len(ds_recs)} precomputed records", flush=True)

    # 3. Parallel raw-source audit & de-aliased re-projection for dense-surface datasets.
    surf_tasks: list[dict[str, object]] = []
    for idx, rec in enumerate(all_records):
        ds = str(rec["dataset"])
        if ds not in ("blendednet", "double_delta"):
            continue
        info = raw_lookup[ds].get(str(rec["_raw_key"]))
        if info is None:
            raise FileNotFoundError(f"Missing raw surface file for {ds} {rec['_raw_key']}")
        lr = rec["loads_rans"].numpy()
        surf_tasks.append(
            {
                "idx": idx,
                "kind": info["kind"],
                "path": info["path"],
                "xyz": rec["xyz"].numpy(),
                "faces": rec["faces"].numpy(),
                "alpha_deg": float(rec["alpha_deg"]),
                "mach": float(rec["mach"]),
                "reynolds": float(rec["reynolds"]),
                "ref_area": float(rec.get("ref_area", 1.0)),
                "ref_chord": float(rec.get("ref_chord", 1.0)),
                "ref_point": tuple(float(v) for v in rec.get("ref_point", (0.0, 0.0, 0.0))),
                "loads_rans": (float(lr[0]), float(lr[1]), float(lr[2])),
                "k_nearest": k_star,
                "normal_weight": nw_star,
            }
        )

    print(f"[unified_db] Auditing & re-projecting {len(surf_tasks)} raw VTK/VTU files (workers={workers}) ...", flush=True)
    audits_by_idx: dict[int, dict[str, object]] = {}
    t_surf = time.monotonic()
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for done_i, res in enumerate(pool.map(_surface_worker, surf_tasks, chunksize=8), start=1):
            idx = int(res["idx"])
            rec = all_records[idx]
            rec["cp_rans"] = torch.from_numpy(res["cp_rans"])
            rec["cf_rans"] = torch.from_numpy(res["cf_rans"])
            rec["surface_support"] = torch.from_numpy(res["proj_diag"].pop("surface_support"))
            rec["projection_diag"] = res["proj_diag"]
            rec["loads_vtk"] = torch.tensor(res["audit"]["loads_vtk"], dtype=torch.float32)
            rec["loads_proj"] = torch.tensor(res["audit"]["loads_proj"], dtype=torch.float32)
            rec["half_model"] = bool(res["audit"]["dst_half_model"])
            rec["symmetry_factor"] = float(res["audit"]["dst_symmetry_factor"])
            audits_by_idx[idx] = res["audit"]
            if done_i % 2000 == 0 or done_i == len(surf_tasks):
                print(f"[unified_db]   processed {done_i}/{len(surf_tasks)} surfaces ({time.monotonic() - t_surf:.1f}s)", flush=True)

    # Audit tap datasets inline (fast).
    for idx, rec in enumerate(all_records):
        if idx in audits_by_idx:
            continue
        audits_by_idx[idx] = _audit_tap_record(rec)

    # 4. Classify every record (confirmed raw defects vs transonic OOD vs panel L1 failures).
    clean_l1_recs: list[dict] = []
    panel_l1_fail_rows: list[dict[str, object]] = []
    quarantine_rows: list[dict[str, object]] = []
    transonic_rows: list[dict[str, object]] = []
    stats_by_ds: dict[str, dict[str, object]] = {}
    reason_counts_by_ds: dict[str, dict[str, int]] = {}

    for ds in RANS_DATASETS:
        stats_by_ds[ds] = {
            "raw_total": raw_counts_by_ds[ds],
            "rans_valid_total": 0,
            "clean_and_panel_L1": 0,
            "clean_panel_L1_failed": 0,
            "valid_vjp": 0,
            "quarantined_total": 0,
            "transonic_ood_total": 0,
            "rans_true_shock_count": 0,
            "panel_inviscid_spike_count": 0,
        }
        reason_counts_by_ds[ds] = {}

    for idx, rec in enumerate(all_records):
        ds = str(rec["dataset"])
        audit = audits_by_idx[idx]
        lr = rec["loads_rans"].numpy()
        meta = rec["meta"]
        scheme = str(meta.get("scheme", "JST"))
        reasons, is_transonic = classify_rans_defects(
            dataset=ds,
            loads_rans=(float(lr[0]), float(lr[1]), float(lr[2])),
            audit=audit,
            scheme=scheme,
            meta=meta,
        )
        # Compute panel inviscid q99.5 Mach separately so we NEVER confuse it with RANS shock rate.
        _, _, areas = mesh_face_geometry_np(rec["xyz"].numpy(), rec["faces"].numpy())
        m_panel = local_mach_np(rec["cp_panel"].numpy(), float(rec["mach"]))
        panel_q995_m = weighted_quantile_np(m_panel, areas, 0.995)
        panel_spike = bool(panel_q995_m >= DEFAULT_SHOCK_MACH_THRESHOLD)
        if panel_spike:
            stats_by_ds[ds]["panel_inviscid_spike_count"] = int(stats_by_ds[ds]["panel_inviscid_spike_count"]) + 1
        if is_transonic:
            stats_by_ds[ds]["rans_true_shock_count"] = int(stats_by_ds[ds]["rans_true_shock_count"]) + 1

        meta["rans_supersonic_area_frac"] = float(audit.get("rans_supersonic_area_frac", 0.0))
        meta["rans_q99_mach"] = float(audit.get("rans_q99_mach", 0.0))
        meta["rans_q995_mach"] = float(audit.get("rans_q995_mach", 0.0))
        meta["panel_q995_mach"] = float(panel_q995_m)
        meta["rans_valid"] = len(reasons) == 0
        meta["rans_reject_reasons"] = reasons

        l1_ok, l1_status = _panel_l1_valid(rec)
        vjp_ok = valid_teacher_vjp(rec)
        rec["has_valid_vjp"] = vjp_ok
        if not vjp_ok:
            rec.pop("load_grad_xyz", None)

        if reasons:
            stats_by_ds[ds]["quarantined_total"] = int(stats_by_ds[ds]["quarantined_total"]) + 1
            for rsn in reasons:
                reason_counts_by_ds[ds][rsn] = reason_counts_by_ds[ds].get(rsn, 0) + 1
            q_row = {
                "dataset": ds,
                "case_name": rec["case_name"],
                "geom_name": rec["geom_name"],
                "orig_split": meta["orig_split"],
                "alpha_deg": float(rec["alpha_deg"]),
                "mach": float(rec["mach"]),
                "reynolds": float(rec["reynolds"]),
                "scheme": scheme,
                "reasons": reasons,
                "panel_L1_valid": l1_ok,
                "loads_rans": [float(v) for v in lr],
                "audit": audit,
            }
            quarantine_rows.append(q_row)
            if is_transonic:
                stats_by_ds[ds]["transonic_ood_total"] = int(stats_by_ds[ds]["transonic_ood_total"]) + 1
                transonic_rows.append(q_row)
            continue

        stats_by_ds[ds]["rans_valid_total"] = int(stats_by_ds[ds]["rans_valid_total"]) + 1
        if not l1_ok:
            stats_by_ds[ds]["clean_panel_L1_failed"] = int(stats_by_ds[ds]["clean_panel_L1_failed"]) + 1
            panel_l1_fail_rows.append(
                {
                    "dataset": ds,
                    "case_name": rec["case_name"],
                    "geom_name": rec["geom_name"],
                    "alpha_deg": float(rec["alpha_deg"]),
                    "mach": float(rec["mach"]),
                    "free_wake_status": l1_status,
                }
            )
            continue

        stats_by_ds[ds]["clean_and_panel_L1"] = int(stats_by_ds[ds]["clean_and_panel_L1"]) + 1
        if vjp_ok:
            stats_by_ds[ds]["valid_vjp"] = int(stats_by_ds[ds]["valid_vjp"]) + 1
        rec.pop("_raw_key", None)
        clean_l1_recs.append(rec)

    # Safety stop per Re-plan condition #1 if reader/frame discrepancy > strict_abort_pct.
    abort_hits = []
    for ds in RANS_DATASETS:
        n_tot = max(int(stats_by_ds[ds]["raw_total"]), 1)
        for critical in ("load_surface_inconsistency", "broken_bilateral_symmetry"):
            cnt = reason_counts_by_ds[ds].get(critical, 0)
            pct = 100.0 * cnt / n_tot
            if pct > float(strict_abort_pct):
                abort_hits.append(f"{ds}:{critical}={cnt}/{n_tot} ({pct:.2f}% > {strict_abort_pct:.2f}%)")
    if abort_hits and not force_exclude_high_defect:
        partial_report = {
            "aborted": True,
            "abort_hits": abort_hits,
            "stats_by_dataset": stats_by_ds,
            "reject_reasons_by_dataset": reason_counts_by_ds,
            "projection_calibration": cal_report,
        }
        (report_dir / "sanity_report_aborted.json").write_text(json.dumps(partial_report, indent=2), encoding="utf-8")
        raise RuntimeError(
            f"Aborting before quarantine: critical defect rate exceeded {strict_abort_pct}% -> {abort_hits}"
        )

    # 5. Stratified 5-fold partition over connected (entity_uid, mesh_sha16) clusters.
    ent_to_fold = _assign_stratified_5folds(clean_l1_recs, n_folds=5, seed=seed)
    folds_recs: list[list[dict]] = [[] for _ in range(5)]
    if not clean_l1_recs:
        raise ValueError("No usable fixed-wake teachers")
    unified_fp = hashlib.sha256(json.dumps({
        "proj": proj_cfg, "seed": seed, "schema": UNIFIED_SCHEMA, "sources": sources,
        "solver": scfg.fingerprint(), "folds": ent_to_fold,
    }, sort_keys=True).encode()).hexdigest()[:16]
    for rec in clean_l1_recs:
        ent_uid = f"{rec['dataset']}:{rec['meta']['geom_entity']}"
        f_idx = ent_to_fold[ent_uid]
        rec["split"] = f"fold_{f_idx}"
        rec["schema"] = UNIFIED_SCHEMA
        rec["fingerprint"] = unified_fp
        folds_recs[f_idx].append(rec)

    _verify_cross_fold_isolation(folds_recs)


    # 6. Write per-fold shards atomically with SHA-256 manifests.
    shards_root = out_dir / "shards"
    fold_manifests: dict[str, object] = {}
    fold_geoms_map: dict[str, list[str]] = {}
    fold_ds_counts: dict[str, dict[str, int]] = {}
    for f_idx, f_recs in enumerate(folds_recs):
        f_name = f"fold_{f_idx}"
        f_dir = shards_root / f_name
        if f_dir.exists():
            for old in f_dir.glob("shard_*.pt"):
                old.unlink()
        f_dir.mkdir(parents=True, exist_ok=True)
        f_recs.sort(key=lambda r: (str(r["dataset"]), str(r["geom_name"]), str(r["case_name"])))
        shard_entries = []
        done_cases = []
        case_sigs = {}
        for s_start in range(0, len(f_recs), shard_size):
            chunk = f_recs[s_start : s_start + shard_size]
            sname = f"shard_{s_start // shard_size:04d}.pt"
            sp = f_dir / sname
            tmp_sp = sp.with_suffix(".pt.tmp")
            torch.save(chunk, tmp_sp)
            os.replace(tmp_sp, sp)
            sha = file_sha256(sp)
            for item in chunk:
                done_cases.append(str(item["case_name"]))
                case_sigs[str(item["case_name"])] = str(item.get("case_signature") or item["mesh_sha16"])
            shard_entries.append(
                {
                    "file": sname,
                    "sha256": sha,
                    "count": len(chunk),
                    "case_names": [str(item["case_name"]) for item in chunk],
                    "geoms": sorted({f"{item['dataset']}:{item['geom_name']}" for item in chunk}),
                    "converged": sum(1 for item in chunk if item.get("converged", False)),
                    "valid_vjp": sum(
                        1 for item in chunk if item.get("has_valid_vjp", False) and "load_grad_xyz" in item
                    ),
                }
            )
        idx_path = f_dir / "completed_cases.json"
        tmp_idx = idx_path.with_suffix(".json.tmp")
        tmp_idx.write_text(
            json.dumps(
                {
                    "schema": UNIFIED_SCHEMA,
                    "fingerprint": unified_fp,
                    "projection_config": proj_cfg,
                    "wake_mode": TRAINING_WAKE_MODE,
                    "fold": f_idx,
                    "compute_vjp": True,
                    "completed": sorted(done_cases),
                    "case_signatures": {k: case_sigs[k] for k in sorted(case_sigs)},
                    "shards": shard_entries,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(tmp_idx, idx_path)
        ds_cnt: dict[str, int] = {}
        for r in f_recs:
            ds_cnt[str(r["dataset"])] = ds_cnt.get(str(r["dataset"]), 0) + 1
        fold_ds_counts[f_name] = ds_cnt
        fold_geoms_map[f_name] = sorted({f"{r['dataset']}:{r['geom_name']}" for r in f_recs})
        fold_manifests[f_name] = {
            "fold": f_idx,
            "dir": str(f_dir),
            "index_sha256": file_sha256(idx_path),
            "cases": len(f_recs),
            "geoms": len(fold_geoms_map[f_name]),
            "valid_vjp": sum(sh["valid_vjp"] for sh in shard_entries),
            "by_dataset": ds_cnt,
            "shards": [{"file": sh["file"], "sha256": sh["sha256"], "count": sh["count"]} for sh in shard_entries],
        }
        print(f"[unified_db] Wrote {f_name}: cases={len(f_recs)} geoms={len(fold_geoms_map[f_name])} by_ds={ds_cnt}", flush=True)

    # Save quarantine, transonic guard audit, and panel L1 failure manifests.
    q_path = out_dir / "quarantine_manifest.json"
    t_path = out_dir / "transonic_guard_audit.json"
    p_path = out_dir / "panel_l1_failures_manifest.json"
    q_path.write_text(
        json.dumps({"schema": UNIFIED_SCHEMA, "count": len(quarantine_rows), "records": quarantine_rows}, indent=2),
        encoding="utf-8",
    )
    t_path.write_text(
        json.dumps({"schema": UNIFIED_SCHEMA, "count": len(transonic_rows), "records": transonic_rows}, indent=2),
        encoding="utf-8",
    )
    p_path.write_text(
        json.dumps({"schema": UNIFIED_SCHEMA, "count": len(panel_l1_fail_rows), "records": panel_l1_fail_rows}, indent=2),
        encoding="utf-8",
    )

    split_hash = hashlib.sha256(json.dumps(fold_geoms_map, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    prowim_sub = eff_subdir
    manifest = {
        "schema": UNIFIED_SCHEMA,
        "wake_mode": TRAINING_WAKE_MODE,
        "dataset_fingerprint": unified_fp,
        "split_hash": split_hash,
        "seed": int(seed),
        "n_folds": 5,
        "precomputed_subdir": eff_subdir,
        "source_indices": sources,
        "dpanel_solver_version": scfg.config_version,
        "dpanel_solver_fp": scfg.fingerprint(),
        "datasets": list(RANS_DATASETS),
        "projection_config": proj_cfg,
        "total_clean_l1_cases": len(clean_l1_recs),
        "total_clean_l1_geoms": sum(len(v) for v in fold_geoms_map.values()),
        "stats_by_dataset": stats_by_ds,
        "reject_reasons_by_dataset": reason_counts_by_ds,
        "folds": fold_manifests,
        "external_benchmarks": {
            "prowim": {
                "precomputed_dir": str(data_root / "wind_tunnel" / "tud_prowim_camb" / prowim_sub),
                "splits": ["train", "val"],
                "note": "Zero-shot clean-wing wind-tunnel polar benchmark (free transition; excluded from RANS folds).",
            }
        },
        "quarantine_manifest_path": str(q_path),
        "transonic_guard_audit_path": str(t_path),
        "panel_l1_failures_manifest_path": str(p_path),
    }
    m_path = out_dir / "unified_cv5_manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    sanity_report = {
        "aborted": False,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "unified_manifest_path": str(m_path),
        "unified_manifest_sha256": file_sha256(m_path),
        "wake_mode": TRAINING_WAKE_MODE,
        "dataset_fingerprint": unified_fp,
        "split_hash": split_hash,
        "projection_calibration": cal_report,
        "stats_by_dataset": stats_by_ds,
        "reject_reasons_by_dataset": reason_counts_by_ds,
        "fold_dataset_counts": fold_ds_counts,
        "total_quarantined": len(quarantine_rows),
        "total_transonic_ood": len(transonic_rows),
        "total_clean_panel_l1_failed": len(panel_l1_fail_rows),
        "total_clean_l1_cases": len(clean_l1_recs),
    }
    (report_dir / "sanity_report.json").write_text(json.dumps(sanity_report, indent=2), encoding="utf-8")
    print(f"[unified_db] DONE in {sanity_report['elapsed_seconds']}s -> {m_path}", flush=True)
    return sanity_report


def refresh_quarantine_manifest(
    data_root: Path,
    out_dir: Path,
    *,
    workers: int = 16,
) -> dict[str, object]:
    """Reproducibly refresh OptiWing3D & COCOANet quarantine rows against DEFAULT_SHOCK_MACH_THRESHOLD."""
    from tools.neural.cocoanet_io import scan_cocoanet_transonic
    from tools.neural.external_adapters import build_optiwing3d_specs

    root = Path(data_root)
    q_path = Path(out_dir) / "quarantine_manifest.json"
    prev_records: list[dict] = []
    if q_path.is_file():
        prev_doc = json.loads(q_path.read_text(encoding="utf-8"))
        prev_records = [
            r for r in prev_doc.get("records", ())
            if str(r.get("dataset", "")) not in ("optiwing3d", "cocoanet")
        ]

    # Rebuild OptiWing3D quarantine rows strictly from *_all_mach.npz via classify_rans_defects.
    ow_root = root / "optiwing3d"
    ow_q: list[dict] = []
    if (ow_root / "dpanel_ready" / "manifest.json").is_file():
        for sp in ("train", "val", "test"):
            specs, _ = build_optiwing3d_specs(ow_root, sp)
            for s in specs:
                meta = dict(s.extra_meta or {})
                loads = tuple(float(v) for v in (s.loads_rans or (0.0, 0.0, 0.0)))
                reasons, _ = classify_rans_defects(
                    dataset="optiwing3d",
                    loads_rans=loads,
                    audit={"finite_ok": bool(np.isfinite(loads).all())},
                    scheme="ADflow",
                    meta=meta,
                )
                if reasons:
                    ow_q.append({
                        "dataset": "optiwing3d",
                        "case_name": f"{sp}:{s.case_name}",
                        "geom_name": s.geom_name,
                        "orig_split": sp,
                        "alpha_deg": float(s.alpha_deg),
                        "mach": float(s.mach),
                        "reynolds": float(s.reynolds),
                        "scheme": "ADflow",
                        "reasons": reasons,
                        "panel_L1_valid": False,
                        "loads_rans": list(loads),
                        "audit": {
                            "max_local_mach": float(meta.get("max_local_mach", 0.0)),
                            "q995_local_mach": float(meta.get("q995_local_mach", 0.0)),
                        },
                    })

    # Scan all COCOANet native .vtp walls for local Mach >= DEFAULT_SHOCK_MACH_THRESHOLD shocks.
    cocoa_q, cocoa_scanned = scan_cocoanet_transonic(root, workers=workers)

    merged = prev_records + ow_q + cocoa_q
    doc = {
        "schema": UNIFIED_SCHEMA,
        "local_mach_threshold": float(DEFAULT_SHOCK_MACH_THRESHOLD),
        "count": len(merged),
        "records": merged,
    }
    q_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = q_path.with_name(f"{q_path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    os.replace(tmp, q_path)

    from collections import Counter
    by_ds = dict(sorted(Counter(str(r.get("dataset", "?")) for r in merged).items()))
    summary = {
        "quarantine_path": str(q_path),
        "local_mach_threshold": float(DEFAULT_SHOCK_MACH_THRESHOLD),
        "preserved_records": len(prev_records),
        "optiwing3d_quarantined": len(ow_q),
        "cocoanet_scanned": cocoa_scanned,
        "cocoanet_quarantined": len(cocoa_q),
        "total_quarantined": len(merged),
        "by_dataset": by_ds,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build raw-verified unified 5-fold RANS database.")
    parser.add_argument("--data-root", type=str, default="/mnt/sda/zyx/Dpanel/data")
    parser.add_argument("--out", type=str, default="/mnt/sda/zyx/Dpanel/data/unified_rans_v1")
    parser.add_argument("--report-dir", type=str, default="/mnt/sda/zyx/Dpanel/models/rans_head/20261220_unified_db_sanity")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--shard-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k-nearest", type=int, default=0)
    parser.add_argument("--normal-weight", type=float, default=0.0)
    parser.add_argument("--recalibrate-projection", action="store_true", help="Re-run (k, normal_weight) sweep instead of loading schema default")
    parser.add_argument("--precomputed-subdir", type=str, default="precomputed_v3", help="Dataset precomputed subdir (default precomputed_v3; no fallback)")
    parser.add_argument("--strict-abort-pct", type=float, default=3.0)
    parser.add_argument("--force-exclude-high-defect", action="store_true")
    parser.add_argument("--refresh-quarantine", action="store_true", help="Refresh OptiWing3D & COCOANet entries in quarantine_manifest.json only")
    args = parser.parse_args()
    if args.refresh_quarantine:
        refresh_quarantine_manifest(Path(args.data_root), Path(args.out), workers=args.workers)
        return
    build_unified_rans_db(
        Path(args.data_root),
        Path(args.out),
        Path(args.report_dir),
        workers=args.workers,
        shard_size=args.shard_size,
        seed=args.seed,
        k_nearest_override=args.k_nearest,
        normal_weight_override=args.normal_weight,
        recalibrate_projection=args.recalibrate_projection,
        strict_abort_pct=args.strict_abort_pct,
        force_exclude_high_defect=args.force_exclude_high_defect,
        precomputed_subdir=args.precomputed_subdir,
    )


if __name__ == "__main__":
    main()
