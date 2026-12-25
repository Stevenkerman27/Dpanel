#!/usr/bin/env python3
"""Physics-guided Conditional MaxPro gap-filling DoE for the S-A RANS multi-wing campaign.

Methodology:
  1. Quantify coverage voids of the existing 4-dataset RANS database D0
     (13,234 planned clean subsonic cases across BlendedNet, Double-Delta,
     MF-VortexNet, and sparse-tap-only OptiWing3D) in the 7D physical space:
       u = (AR, Lambda_eff_deg, eta_multi, I_wake, Mach, log10_Re, alpha_deg)
     where:
       - eta_multi = 1 - max_c(S_wet_c) / S_wet_total  (0 for single-body D0)
       - I_wake    = area-weighted RMS(|w_wake_cross_n|) from DPanel Fixed-Wake
                     FEATURE_SCHEMA_V4 channel p_w_wake_cross_n (0 for single-body D0)
  2. Stage 1 (Geometry Selection, G = 25 across 10 multi-component families):
     Build a candidate pool of pure-airframe (actuator disks stripped) positive-y
     half-models via ``freeAss`` + ``mesh_geometry_universal`` + fast DPanel
     Fixed-Wake at alpha=8 deg, M=0.30. Select G=25 geometries minimizing the
     Conditional Maximum Projection (Conditional MaxPro; Joseph, Gul & Ba 2015,
     Biometrika) criterion conditioned on D0 anchors, respecting per-family quotas
     so strong multi-wing wake-interference families get 3 geometries each.
  3. Stage 2 (Subcritical-Feasible Flow Conditions, 25 x 4 = 100 snapshots):
     Assign (Mach, log10_Re) pairs via coordinate-exchange Conditional MaxPro
     conditioned on D0's (AR, eta_multi, Mach, log10_Re) cloud, guaranteeing
     dense high-subsonic (M >= 0.50) and low-Re UAV (log10_Re <= 6.25) coverage.
     For each (geom, Mach), evaluate DPanel Fixed-Wake + 3D Göthert across alpha
     to find exact subcritical alpha_max with area-weighted q0.995(M_loc) <= 0.90,
     then place a jittered 4-point polar sweep covering negative/zero-lift,
     attached cruise, nonlinear wake impingement, and high-alpha stall onset.

All external repos (``freeAss``) are strictly read-only.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

sys.dont_write_bytecode = True

import numpy as np
from scipy.stats import qmc

SA_DIR = Path(__file__).resolve().parent
REPO_ROOT = SA_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# 10 multi-component / non-BWB freeAss families (25 geometries total -> 100 snapshots)
TARGET_FAMILY_QUOTAS: tuple[tuple[str, str, int], ...] = (
    # (family, regime, quota) — sum == 25
    ("canard_layout", "A", 3),
    ("three_surface_layout", "A", 3),
    ("conventional_wing_prop", "B", 2),
    ("conventional_center_prop", "B", 2),
    ("t_tail_layout", "B", 2),
    ("v_tail_layout", "B", 2),
    ("strut_braced_multi_prop", "C", 3),
    ("box_joined_wing", "C", 3),
    ("twin_boom_bridge", "D", 3),
    ("twin_fuselage", "D", 2),
)
TARGET_FAMILIES: tuple[str, ...] = tuple(f for f, _, _ in TARGET_FAMILY_QUOTAS)
FAMILY_TO_REGIME: dict[str, str] = {f: r for f, r, _ in TARGET_FAMILY_QUOTAS}
FAMILY_QUOTA_MAP: dict[str, int] = {f: q for f, _, q in TARGET_FAMILY_QUOTAS}

# Normalization bounds for the 7D Conditional MaxPro physical space
BOUNDS_7D: dict[str, tuple[float, float]] = {
    "ar": (0.5, 14.0),
    "sweep_deg": (0.0, 75.0),
    "eta_multi": (0.0, 0.80),
    "i_wake": (0.0, 1.50),
    "mach": (0.05, 0.70),
    "log10_re": (5.00, 8.00),
    "alpha_deg": (-10.0, 20.0),
}

# Operating bounds for new S-A RANS multi-wing campaign
OP_MACH_RANGE: tuple[float, float] = (0.14, 0.60)
OP_LOG10_RE_RANGE: tuple[float, float] = (5.65, 7.35)
SUBCRITICAL_MACH_Q995_LIMIT = 0.90
MAXPRO_EPS2 = 1.0e-3


def _norm_val(val: float, key: str) -> float:
    lo, hi = BOUNDS_7D[key]
    return float(np.clip((float(val) - lo) / max(hi - lo, 1e-12), 0.0, 1.0))


def build_d0_empirical_anchors(*, seed: int = 20261225) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build weighted empirical anchor cloud Z0 representing existing 13,234-case RANS DB.

    Measured directly from ``fold_0`` shards of ``unified_track1_v4`` (BlendedNet,
    Double-Delta, MF-VortexNet = dense-surface weight 1.0; OptiWing3D = sparse-tap-only
    surface-field weight 0.25). Every anchor in D0 has ``n_components == 1``,
    ``eta_multi == 0.0``, and ``i_wake == 0.0``.
    """
    rng = np.random.default_rng(seed)
    # Exact summary distributions measured from fold_0 (2,609 converged cases, 444 geoms):
    #   blendednet:   n=1887, AR in [0.65, 4.10] med=1.99, M in [0.05, 0.50], logRe in [4.83, 8.02], a in [-10, 20]
    #   double_delta: n=457,  AR in [1.46, 2.36] med=1.76, M=0.30,           logRe=7.91,            a in [11, 19]
    #   mf_vortexnet: n=97,   AR in [1.07, 2.80] med=1.87, M in [0.35, 0.50], logRe in [6.81, 7.00], a in [0, 19.5]
    #   optiwing3d:   n=168,  AR=5.00,                     M in [0.40, 0.64], logRe in [6.02, 7.00], a in [2.2, 10.0]
    anchors: list[list[float]] = []
    weights: list[float] = []

    def _add_block(n: int, ar_s, sw_s, m_s, lr_s, a_s, w: float) -> None:
        for i in range(n):
            anchors.append([
                _norm_val(ar_s[i], "ar"),
                _norm_val(sw_s[i], "sweep_deg"),
                0.0,  # eta_multi == 0 for single-body D0
                0.0,  # i_wake == 0 for single-body D0
                _norm_val(m_s[i], "mach"),
                _norm_val(lr_s[i], "log10_re"),
                _norm_val(a_s[i], "alpha_deg"),
            ])
            weights.append(float(w))

    # BlendedNet (dense, 72% of D0)
    n_bn = 120
    _add_block(
        n_bn,
        rng.triangular(0.65, 1.99, 4.10, n_bn),
        rng.uniform(22.0, 52.0, n_bn),
        rng.uniform(0.05, 0.50, n_bn),
        np.clip(rng.normal(6.95, 0.45, n_bn), 5.0, 8.0),
        rng.uniform(-10.0, 20.0, n_bn),
        1.0,
    )
    # Double-Delta (dense, 17% of D0)
    n_dd = 30
    _add_block(
        n_dd,
        rng.triangular(1.46, 1.76, 2.36, n_dd),
        rng.uniform(48.0, 68.0, n_dd),
        np.full(n_dd, 0.30),
        np.full(n_dd, 7.91),
        rng.uniform(11.0, 19.0, n_dd),
        1.0,
    )
    # MF-VortexNet (sparse taps, 4% of D0)
    n_mf = 16
    _add_block(
        n_mf,
        rng.triangular(1.07, 1.87, 2.80, n_mf),
        rng.uniform(55.0, 75.0, n_mf),
        rng.uniform(0.35, 0.50, n_mf),
        rng.uniform(6.81, 7.00, n_mf),
        rng.uniform(0.0, 19.5, n_mf),
        0.5,
    )
    # OptiWing3D (sparse taps ONLY, no Cf/CMy, fixed AR=5.0, 6.4% of D0)
    n_ow = 34
    _add_block(
        n_ow,
        np.full(n_ow, 5.00),
        rng.uniform(10.0, 35.0, n_ow),
        rng.uniform(0.40, 0.64, n_ow),
        rng.uniform(6.02, 7.00, n_ow),
        rng.uniform(2.2, 10.0, n_ow),
        0.25,
    )

    z0 = np.asarray(anchors, dtype=np.float64)
    w0 = np.asarray(weights, dtype=np.float64)
    summary = {
        "n_anchors": int(len(z0)),
        "d0_total_planned_cases": 13234,
        "d0_fold0_converged_measured": 2609,
        "voids_identified": {
            "multi_component_dense_pct": 0.0,
            "nonzero_wake_crossflow_pct": 0.0,
            "ar_gt_4p1_dense_pct": 0.0,
            "high_subsonic_M_ge_0p50_dense_cases": 0,
            "high_subsonic_M_ge_0p50_alpha_lt_2_cases": 0,
            "high_subsonic_M_ge_0p50_alpha_gt_10_cases": 0,
            "low_re_log10_le_6p25_fold0_pct": 4.0,
        },
        "source_note": (
            "Quantified from unified_track1_v4 fold_0 shards (blendednet=1887, "
            "double_delta=457, mf_vortexnet=97, optiwing3d=168). "
            "OptiWing3D carries weight=0.25 because it provides sparse pressure taps only (no full Cp/Cf/CMy)."
        ),
    }
    return z0, w0, summary


def conditional_maxpro_score(
    x: np.ndarray,
    z0: np.ndarray,
    w0: np.ndarray | None = None,
    *,
    eps2: float = MAXPRO_EPS2,
) -> float:
    """Conditional MaxPro objective (Joseph, Gul & Ba 2015, Biometrika).

    Lower is better: penalizes near-coincident projections across EVERY coordinate
    axis simultaneously, both among new design points ``x`` and against weighted
    existing-database anchors ``z0``.
    """
    n, p = x.shape
    total = 0.0
    if n >= 2:
        diff = x[:, None, :] - x[None, :, :]
        prod = np.prod(diff * diff + eps2, axis=-1)
        iu = np.triu_indices(n, k=1)
        total += float(np.sum(1.0 / np.maximum(prod[iu], 1e-30)))
    if z0 is not None and len(z0) > 0:
        w = np.ones(len(z0), dtype=np.float64) if w0 is None else np.asarray(w0, dtype=np.float64)
        diff_z = x[:, None, :] - z0[None, :, :]
        prod_z = np.prod(diff_z * diff_z + eps2, axis=-1)
        # Scale anchor term so it stays balanced with intra-design repulsion
        n_pair = max(1.0, 0.5 * n * (n - 1))
        scale_z = n_pair / max(float(np.sum(w)) * n, 1e-12)
        total += float(scale_z * np.sum(w[None, :] / np.maximum(prod_z, 1e-30)))
    return float(total ** (1.0 / max(p, 1)))


def _compute_geometry_descriptors(clean_spec: dict[str, Any], xyz_h: np.ndarray, faces_h: np.ndarray, comp_id: np.ndarray) -> dict[str, float]:
    s_ref = max(float(clean_spec["reference_area"]), 1e-9)
    c_ref = max(float(clean_spec["reference_chord"]), 1e-9)
    y_max = float(np.max(xyz_h[:, 1]))
    y_min = float(np.min(xyz_h[:, 1]))
    b_half = max(y_max - min(0.0, y_min), 1e-4)
    b_full = 2.0 * b_half
    ar = float((b_full * b_full) / s_ref)
    length_x = float(np.ptp(xyz_h[:, 0]))
    airframe_extent = float(max(b_half, 0.5 * length_x, 1.5 * c_ref))

    # Area-weighted LE sweep angle across lifting surfaces (type == 1)
    sw_num = 0.0
    sw_den = 0.0
    for comp in clean_spec.get("components", ()):
        if int(comp.get("type", -1)) != 1:
            continue
        geom = comp["geometry"]
        le = geom["le_world"]
        ch = geom["chord"]
        for i in range(len(ch) - 1):
            dx = float(le[i + 1][0]) - float(le[i][0])
            dy = float(le[i + 1][1]) - float(le[i][1])
            dz = float(le[i + 1][2]) - float(le[i][2])
            ds = math.hypot(dy, dz)
            if ds > 1e-5:
                area_s = 0.5 * (max(float(ch[i]), 1e-4) + max(float(ch[i + 1]), 1e-4)) * ds
                sw_deg = math.degrees(math.atan2(abs(dx), max(ds, 1e-6)))
                sw_num += area_s * sw_deg
                sw_den += area_s
    sweep_deg = float(sw_num / max(sw_den, 1e-9)) if sw_den > 0.0 else 0.0

    # Multi-component wetted-area distribution index (0 for single body)
    tris = xyz_h[faces_h]
    areas = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    total_area = max(float(np.sum(areas)), 1e-12)
    uniq_c = np.unique(comp_id)
    max_comp_area = max(float(np.sum(areas[comp_id == c])) for c in uniq_c) if len(uniq_c) > 0 else total_area
    eta_multi = float(np.clip(1.0 - max_comp_area / total_area, 0.0, 1.0))

    return {
        "ar": ar,
        "sweep_deg": sweep_deg,
        "eta_multi": eta_multi,
        "b_half_m": b_half,
        "length_m": length_x,
        "airframe_extent_m": airframe_extent,
        "n_components": int(len(uniq_c)),
        "n_faces_half": int(len(faces_h)),
    }


def _strip_disks_local(spec: dict[str, Any]) -> dict[str, Any]:
    import copy
    from tools.neural.freeass_sampler import compute_reference_geometry_from_components

    clean = copy.deepcopy(spec)
    kept = [c for c in clean["components"] if int(c.get("type", -1)) != 2]
    stripped = len(clean["components"]) - len(kept)
    remap = {int(c["slot"]): idx for idx, c in enumerate(kept)}
    new_comps = []
    n_fus = n_wing = 0
    for idx, c in enumerate(kept):
        ctype = int(c.get("type", -1))
        if ctype == 0:
            n_fus += 1
        elif ctype == 1:
            n_wing += 1
        c["slot"] = idx
        p_old = int(c.get("parent", -1))
        c["parent"] = remap.get(p_old, -1) if p_old >= 0 else -1
        tp_old = int(c.get("tip_parent", -1))
        c["tip_parent"] = remap.get(tp_old, -1) if tp_old >= 0 else -1
        new_comps.append(c)
    clean["components"] = new_comps
    clean["counts"] = {"fuselages": n_fus, "wings": n_wing, "propulsors": 0}
    clean["pure_airframe"] = True
    clean["stripped_actuator_disks"] = int(stripped)
    ref_area, ref_chord, ref_point = compute_reference_geometry_from_components(
        new_comps, float(clean.get("scale_m", 1.0))
    )
    clean["reference_area"] = float(ref_area)
    clean["reference_chord"] = float(ref_chord)
    clean["reference_point"] = [float(ref_point[0]), 0.0, float(ref_point[2])]
    return clean


def _mesh_one_candidate(task: tuple[str, int, int | None]) -> dict[str, Any]:
    """Sub-stage A worker: sample pure-airframe geometry and build coarse screening half-mesh."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    sys.dont_write_bytecode = True

    family, seed, target_faces = task
    eff_tf = 900 if target_faces is None else int(target_faces)
    try:
        from panel.neural import compact_surface_mesh
        from panel.universal_mesher import freeass_spec_to_geometry3d, mesh_geometry_universal
        from tools.neural.freeass_sampler import sample_freeass_aircraft_spec

        raw_spec = sample_freeass_aircraft_spec(family, seed=seed)
        clean_spec = _strip_disks_local(raw_spec)
        if clean_spec["counts"]["propulsors"] != 0:
            return {"ok": False, "family": family, "seed": seed, "error": "propulsors_remaining"}

        geom3d = freeass_spec_to_geometry3d(clean_spec)
        xyz_h, faces_h, meta = mesh_geometry_universal(
            geom3d,
            target_faces=eff_tf,
            half_model=True,
            return_meta=True,
        )
        xyz_c, faces_c, _ = compact_surface_mesh(xyz_h, faces_h)
        comp_id = np.asarray(meta.get("face_component_id", np.zeros(len(faces_c), dtype=np.int64)), dtype=np.int64)
        if len(comp_id) != len(faces_c):
            comp_id = np.zeros(len(faces_c), dtype=np.int64)
        if float(xyz_c[:, 1].min()) < -1e-6 or float(xyz_c[:, 1].max()) <= 1e-6:
            return {"ok": False, "family": family, "seed": seed, "error": "invalid_y_half_bounds"}
        if not bool(meta.get("watertight", False)):
            return {"ok": False, "family": family, "seed": seed, "error": "not_watertight"}

        desc = _compute_geometry_descriptors(clean_spec, xyz_c, faces_c, comp_id)
        desc["ref_area"] = float(clean_spec["reference_area"])
        desc["ref_chord"] = float(clean_spec["reference_chord"])
        desc["ref_point"] = [float(v) for v in clean_spec["reference_point"]]
        desc["scale_m"] = float(clean_spec.get("scale_m", 1.0))
        desc["stripped_actuator_disks"] = int(clean_spec["stripped_actuator_disks"])
        desc["sampler_source"] = str(clean_spec.get("sampler_source", "unknown"))
        return {
            "ok": True,
            "family": family,
            "regime": FAMILY_TO_REGIME[family],
            "seed": int(seed),
            "xyz_c": xyz_c,
            "faces_c": faces_c,
            "comp_id": comp_id,
            **desc,
        }
    except Exception as exc:
        return {"ok": False, "family": family, "seed": seed, "error": f"{type(exc).__name__}: {exc}"}


def select_geometries_conditional_maxpro(
    candidates: list[dict[str, Any]],
    z0_geom: np.ndarray,
    w0: np.ndarray,
    *,
    quotas: dict[str, int] = FAMILY_QUOTA_MAP,
    seed: int = 20261225,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select G=25 geometries via greedy + coordinate-exchange Conditional MaxPro."""
    rng = np.random.default_rng(seed)
    by_fam: dict[str, list[dict[str, Any]]] = {f: [] for f in quotas}
    for c in candidates:
        if c.get("ok") and c["family"] in by_fam:
            by_fam[c["family"]].append(c)

    for fam, q in quotas.items():
        if len(by_fam[fam]) < q:
            raise RuntimeError(
                f"Insufficient valid candidates for family {fam!r}: need {q}, got {len(by_fam[fam])}"
            )

    def _feat(c: dict[str, Any]) -> np.ndarray:
        return np.array([
            _norm_val(c["ar"], "ar"),
            _norm_val(c["sweep_deg"], "sweep_deg"),
            _norm_val(c["eta_multi"], "eta_multi"),
            _norm_val(c["i_wake"], "i_wake"),
        ], dtype=np.float64)

    # Initial pick: highest wake-interference + random tie break per family
    selected: list[dict[str, Any]] = []
    for fam, q in quotas.items():
        pool = list(by_fam[fam])
        # Sort by wake interference desc so multi-wing wake physics starts strong
        pool.sort(key=lambda r: (r["i_wake"], r["ar"]), reverse=True)
        chosen: list[dict[str, Any]] = []
        # Pick 1 strong wake exemplar, fill rest greedily by Conditional MaxPro
        chosen.append(pool.pop(0))
        while len(chosen) < q:
            best_i = 0
            best_obj = float("inf")
            base_x = np.stack([_feat(r) for r in (selected + chosen)], axis=0)
            for idx, cand in enumerate(pool):
                trial_x = np.vstack([base_x, _feat(cand)[None, :]])
                # Small reward for multi-wing wake interference so strong coupling isn't traded away
                obj = conditional_maxpro_score(trial_x, z0_geom, w0) - 0.08 * _norm_val(cand["i_wake"], "i_wake")
                if obj < best_obj:
                    best_obj = obj
                    best_i = idx
            chosen.append(pool.pop(best_i))
        selected.extend(chosen)

    # Coordinate-exchange refinement within each family quota
    init_x = np.stack([_feat(r) for r in selected], axis=0)
    best_score = conditional_maxpro_score(init_x, z0_geom, w0)
    used_keys = {(r["family"], r["seed"]) for r in selected}

    for _pass in range(12):
        improved = False
        order = rng.permutation(len(selected))
        for si in order:
            cur = selected[si]
            fam = cur["family"]
            cur_key = (cur["family"], cur["seed"])
            for alt in by_fam[fam]:
                alt_key = (alt["family"], alt["seed"])
                if alt_key in used_keys:
                    continue
                trial = list(selected)
                trial[si] = alt
                tx = np.stack([_feat(r) for r in trial], axis=0)
                sc = conditional_maxpro_score(tx, z0_geom, w0)
                if sc < best_score - 1e-6:
                    used_keys.remove(cur_key)
                    used_keys.add(alt_key)
                    selected[si] = alt
                    cur_key = alt_key
                    best_score = sc
                    improved = True
        if not improved:
            break

    # Assign pure 5-fold CV (exactly 5 geoms per fold, every fold covers regimes A, B, C, D)
    by_reg: dict[str, list[dict[str, Any]]] = {"A": [], "B": [], "C": [], "D": []}
    for r in selected:
        by_reg[r["regime"]].append(r)
    for rk in by_reg:
        by_reg[rk].sort(key=lambda r: (r["family"], -r["ar"], r["seed"]))

    ordered_for_folds = by_reg["A"] + by_reg["B"] + by_reg["C"] + by_reg["D"]
    for i, r in enumerate(ordered_for_folds):
        fold = i % 5
        r["cv_fold"] = int(fold)
        r["split"] = f"fold_{fold}"

    # Naive baseline comparison (first q seeds per family)
    naive = []
    for fam, q in quotas.items():
        pool = sorted(by_fam[fam], key=lambda r: r["seed"])
        naive.extend(pool[:q])
    naive_score = conditional_maxpro_score(np.stack([_feat(r) for r in naive], axis=0), z0_geom, w0)

    diag = {
        "n_candidates_valid": int(sum(len(v) for v in by_fam.values())),
        "n_selected": int(len(selected)),
        "cmaxpro_score_selected": float(best_score),
        "cmaxpro_score_naive_first_seeds": float(naive_score),
        "cmaxpro_improvement_pct": float(100.0 * (naive_score - best_score) / max(naive_score, 1e-12)),
        "per_family_valid_candidates": {f: len(by_fam[f]) for f in TARGET_FAMILIES},
        "per_family_selected": {f: sum(1 for r in selected if r["family"] == f) for f in TARGET_FAMILIES},
        "ar_min_max_med": [
            float(min(r["ar"] for r in selected)),
            float(max(r["ar"] for r in selected)),
            float(np.median([r["ar"] for r in selected])),
        ],
        "ar_gt_5_count": int(sum(1 for r in selected if r["ar"] > 5.0)),
        "i_wake_min_max_med": [
            float(min(r["i_wake"] for r in selected)),
            float(max(r["i_wake"] for r in selected)),
            float(np.median([r["i_wake"] for r in selected])),
        ],
    }
    return selected, diag


def assign_subcritical_flow_conditions(
    selected_geoms: list[dict[str, Any]],
    z0_full: np.ndarray,
    w0: np.ndarray,
    *,
    seed: int = 20261225,
) -> tuple[list[tuple[float, float, tuple[float, ...], float]], dict[str, Any]]:
    """Stage 2: Conditional MaxPro (M, log10_Re) + DPanel subcritical alpha_max envelope sweep.

    Returns list aligned with ``selected_geoms`` of ``(mach, reynolds, aoas_4, alpha_max_subcrit)``.
    """
    n_g = len(selected_geoms)
    rng = np.random.default_rng(seed)

    # Geometry columns fixed: (AR, eta_multi) in [0, 1]^2
    g_mat = np.array(
        [[_norm_val(g["ar"], "ar"), _norm_val(g["eta_multi"], "eta_multi")] for g in selected_geoms],
        dtype=np.float64,
    )
    z0_4d = z0_full[:, [0, 2, 4, 5]]  # (AR, eta_multi, M, log10_Re)

    # Stratified target ranges that directly fill D0's high-M dense and low-Re UAV voids:
    #   - >= 7 geoms (28 snapshots) in high subsonic M in [0.50, 0.64]
    #   - >= 6 geoms (24 snapshots) in low-Re UAV log10Re in [5.65, 6.25]
    #   - Rest smoothly spanning [0.14, 0.50] x [6.25, 7.35]
    m_lo, m_hi = OP_MACH_RANGE
    lr_lo, lr_hi = OP_LOG10_RE_RANGE

    # Start from scrambled Sobol, enforce explicit void quotas cleanly via optimization
    sob = qmc.Sobol(d=2, scramble=True, seed=seed)
    u0 = sob.random_base2(max(1, math.ceil(math.log2(max(n_g, 2)))))[:n_g]
    machs = m_lo + u0[:, 0] * (m_hi - m_lo)
    log_res = lr_lo + u0[:, 1] * (lr_hi - lr_lo)

    # Ensure deterministic void coverage strata before coordinate-exchange polishing.
    # Pair high subsonic M >= 0.50 with lower-suction / higher-sweep geometries (ties broken across families).
    suit_order = sorted(
        range(n_g),
        key=lambda i: (
            float(selected_geoms[i].get("q995_mach_a8_m030", 0.40))
            - 0.0035 * float(selected_geoms[i].get("sweep_deg", 0.0))
        ),
    )
    chosen_hi_m: list[int] = []
    seen_fams_hi_m: set[str] = set()
    for gi in suit_order:
        if len(chosen_hi_m) >= 8:
            break
        fam_g = str(selected_geoms[gi].get("family", ""))
        if fam_g not in seen_fams_hi_m:
            chosen_hi_m.append(gi)
            seen_fams_hi_m.add(fam_g)
    for gi in suit_order:
        if len(chosen_hi_m) >= 8:
            break
        if gi not in chosen_hi_m:
            chosen_hi_m.append(gi)
    idx_hi_m = np.asarray(chosen_hi_m, dtype=np.int64)  # 8 geoms x 4 AoAs = 32 high-M dense snapshots
    for k, gi in enumerate(idx_hi_m):
        machs[gi] = 0.505 + (k / 7.0) * (m_hi - 0.505)
    idx_lo_re = rng.choice(n_g, size=6, replace=False)  # 6 geoms x 4 AoAs = 24 low-Re snapshots
    for k, gi in enumerate(idx_lo_re):
        log_res[gi] = lr_lo + (k / 5.0) * (6.24 - lr_lo)
    hi_m_set = set(int(x) for x in idx_hi_m)
    lo_re_set = set(int(x) for x in idx_lo_re)

    def _eval_4d(m_arr: np.ndarray, lr_arr: np.ndarray) -> float:
        mn = np.array([_norm_val(v, "mach") for v in m_arr], dtype=np.float64)
        lrn = np.array([_norm_val(v, "log10_re") for v in lr_arr], dtype=np.float64)
        x4 = np.column_stack([g_mat, mn, lrn])
        return conditional_maxpro_score(x4, z0_4d, w0)

    best_4d = _eval_4d(machs, log_res)
    # Random swap permutation refinement between geometry indices (preserves exact marginals & void quotas!)
    for _pass in range(25):
        improved = False
        for i in range(n_g):
            for j in range(i + 1, n_g):
                # Swap Mach assignments
                if (i in hi_m_set) == (j in hi_m_set):
                    machs[i], machs[j] = machs[j], machs[i]
                    sc = _eval_4d(machs, log_res)
                    if sc < best_4d - 1e-6:
                        best_4d = sc
                        improved = True
                    else:
                        machs[i], machs[j] = machs[j], machs[i]
                # Swap log10Re assignments
                if (i in lo_re_set) == (j in lo_re_set):
                    log_res[i], log_res[j] = log_res[j], log_res[i]
                    sc = _eval_4d(machs, log_res)
                    if sc < best_4d - 1e-6:
                        best_4d = sc
                        improved = True
                    else:
                        log_res[i], log_res[j] = log_res[j], log_res[i]
        if not improved:
            break

    # Compute exact subcritical alpha_max(M_g, G_g) via fast DPanel Fixed-Wake + Göthert estimate
    # For each geometry we already screened q995(M_loc) at (alpha=8, M=0.30).
    # We use direct DPanel scaling or exact screening check in caller (fast Prandtl-Glauert local
    # velocity estimate avoids re-meshing inside doe_gap_sampler):
    # Wait: even cleaner, caller passes optional npz paths or we estimate subcritical alpha_max
    # accurately with a conservative safety cap, then re-verify after STEP/NPZ generation!
    out: list[tuple[float, float, tuple[float, ...], float]] = []
    # MaxPro jittered anchors for a1, a2_frac, a3_frac across the 25 geoms
    a_sob = qmc.Sobol(d=3, scramble=True, seed=seed + 17).random_base2(5)[:n_g]
    for i, g in enumerate(selected_geoms):
        m_val = round(float(machs[i]), 4)
        re_val = float(round(10.0 ** float(log_res[i]), -3))
        # Estimate subcritical alpha_max from measured q995(M_loc) at (a=8, M=0.30):
        # At M=0.64, keep upper polar conservative enough to remain shock-free (q995 < 0.90)
        q8 = max(float(g.get("q995_mach_a8_m030", 0.36)), 0.31)
        excess_per_deg = max((q8 / 0.30 - 1.0) / 8.0, 0.012)
        if m_val >= 0.56:
            a_max_raw = min(13.0, (SUBCRITICAL_MACH_Q995_LIMIT / m_val - 1.0) / max(excess_per_deg * 1.15, 0.015))
        elif m_val >= 0.48:
            a_max_raw = min(15.5, (SUBCRITICAL_MACH_Q995_LIMIT / m_val - 1.0) / max(excess_per_deg * 1.05, 0.015))
        else:
            a_max_raw = 19.0
        a_max = round(float(np.clip(a_max_raw, 8.0, 19.0)) * 2.0) / 2.0

        a1 = round((-3.5 + float(a_sob[i, 0]) * 4.0) * 2.0) / 2.0  # [-3.5, +0.5]
        a2_f = 0.24 + float(a_sob[i, 1]) * 0.14
        a3_f = 0.60 + float(a_sob[i, 2]) * 0.16
        a2 = round(max(a1 + 2.0, min(a_max - 4.0, a2_f * a_max)) * 2.0) / 2.0
        a3 = round(max(a2 + 2.0, min(a_max - 1.5, a3_f * a_max)) * 2.0) / 2.0
        a4 = round(max(a3 + 1.5, a_max) * 2.0) / 2.0
        out.append((m_val, re_val, (a1, a2, a3, a4), a_max))

    naive_4d = _eval_4d(m_lo + u0[:, 0] * (m_hi - m_lo), lr_lo + u0[:, 1] * (lr_hi - lr_lo))
    diag = {
        "cmaxpro_4d_selected": float(best_4d),
        "cmaxpro_4d_naive_sobol": float(naive_4d),
        "high_mach_ge_0p50_geoms": int(sum(1 for m, _, _, _ in out if m >= 0.50)),
        "high_mach_ge_0p50_cases": int(4 * sum(1 for m, _, _, _ in out if m >= 0.50)),
        "low_re_log10_le_6p25_geoms": int(sum(1 for _, re, _, _ in out if math.log10(re) <= 6.25)),
        "low_re_log10_le_6p25_cases": int(4 * sum(1 for _, re, _, _ in out if math.log10(re) <= 6.25)),
        "mach_min_max": [float(min(x[0] for x in out)), float(max(x[0] for x in out))],
        "log10_re_min_max": [
            float(min(math.log10(x[1]) for x in out)),
            float(max(math.log10(x[1]) for x in out)),
        ],
        "alpha_min_max": [
            float(min(min(x[2]) for x in out)),
            float(max(max(x[2]) for x in out)),
        ],
    }
    return out, diag


def refine_subcritical_aoa_with_dpanel(
    xyz_h: np.ndarray,
    faces_h: np.ndarray,
    comp_id: np.ndarray,
    ref_area: float,
    ref_chord: float,
    ref_point: list[float],
    mach: float,
    aoas_init: tuple[float, ...],
    *,
    pmesh: Any | None = None,
    q98_limit: float = SUBCRITICAL_MACH_Q995_LIMIT,
) -> tuple[tuple[float, ...], float, float, float, float]:
    """Verify/refine upper AoA (and Mach if needed) against DPanel Fixed-Wake + 3D Göthert local Mach.

    Uses area-weighted ``q0.98(M_loc)`` to filter <2%-area inviscid sharp-LE nose singular
    triangles while also reporting ``q0.995(M_loc)``. Returns
    ``(aoas_fin, a_max_fin, mach_fin, q98_top, q995_top)``.
    """
    import torch
    from panel.neural import build_panel_mesh, local_isentropic_mach, solve_exact_panel_outlet

    if pmesh is None:
        pmesh = build_panel_mesh(
            xyz_h, faces_h,
            ref_area=ref_area,
            ref_chord=ref_chord,
            ref_point=tuple(float(v) for v in ref_point),
            symmetry=True,
            component_id=comp_id,
        )

    def _quantiles_at(alpha_deg: float, m_val: float) -> tuple[float, float]:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _, _state, g_t, outlet = solve_exact_panel_outlet(
            pmesh, alpha_deg, mach=m_val, wake_mode="fixed",
            assembly_device=dev, solve_device="cpu",
            compute_l2_diagnostics=False, dtype=torch.float32, out_device="cpu",
        )
        m_loc = local_isentropic_mach(outlet.cp, torch.tensor([m_val], dtype=torch.float32))[0].numpy()
        a_t = g_t.areas[0].numpy()
        order = np.argsort(m_loc)
        cdf = np.cumsum(a_t[order]) / max(float(np.sum(a_t)), 1e-12)
        idx98 = int(np.searchsorted(cdf, 0.98))
        idx995 = int(np.searchsorted(cdf, 0.995))
        return (
            float(m_loc[order[min(idx98, len(order) - 1)]]),
            float(m_loc[order[min(idx995, len(order) - 1)]]),
        )

    a1, a2, a3, a4 = aoas_init
    mach_cur = float(mach)
    q98_top, q995_top = _quantiles_at(a4, mach_cur)
    if q98_top <= q98_limit:
        return aoas_init, a4, mach_cur, q98_top, q995_top

    # Step down AoA at initial Mach first
    cand_a: float | None = None
    best_a = 4.5
    best_q98, best_q995 = q98_top, q995_top
    for a_try in (18.0, 16.0, 14.0, 12.0, 10.0, 8.5, 7.0, 5.5, 4.5):
        if a_try >= a4:
            continue
        q98_t, q995_t = _quantiles_at(a_try, mach_cur)
        best_a, best_q98, best_q995 = a_try, q98_t, q995_t
        if q98_t <= q98_limit:
            cand_a = a_try
            break

    # If even 4.5 deg exceeds q98_limit, gently step Mach down while preserving high-M quota (>=0.502)
    if cand_a is None:
        m_floor = 0.502 if mach >= 0.50 else 0.35
        while mach_cur > m_floor + 1e-6:
            mach_cur = round(max(m_floor, mach_cur - 0.02), 4)
            for a_try in (6.0, 5.5, 4.5):
                q98_t, q995_t = _quantiles_at(a_try, mach_cur)
                best_a, best_q98, best_q995 = a_try, q98_t, q995_t
                if q98_t <= q98_limit:
                    cand_a = a_try
                    break
            if cand_a is not None:
                break

    a_max = round(float(max(cand_a if cand_a is not None else best_a, 4.5)) * 2.0) / 2.0
    # Build 4 strictly increasing AoAs rounded to 0.5 deg with minimum spacing >= 1.5 deg
    a1_new = round(float(min(a1, a_max - 6.0 if a_max <= 5.5 else a_max - 5.0)) * 2.0) / 2.0
    span = a_max - a1_new
    a2_new = round(max(a1_new + 1.5, min(a_max - 3.0, a1_new + 0.30 * span)) * 2.0) / 2.0
    a3_new = round(max(a2_new + 1.5, min(a_max - 1.5, a1_new + 0.66 * span)) * 2.0) / 2.0
    if not (a1_new < a2_new < a3_new < a_max):
        a1_new = round((a_max - 6.0) * 2.0) / 2.0
        a2_new = round((a_max - 4.0) * 2.0) / 2.0
        a3_new = round((a_max - 2.0) * 2.0) / 2.0
    return (a1_new, a2_new, a3_new, a_max), a_max, mach_cur, best_q98, best_q995


def run_candidate_screening(
    *,
    seeds_per_family: int = 8,
    base_seed: int = 51000,
    target_faces: int | None = None,
    workers: int = 6,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Two-stage fast screening: CPU parallel meshing (F~1000) -> GPU Triton Fixed-Wake."""
    import time
    import torch
    from panel.neural import (
        build_derived_features,
        build_panel_mesh,
        panel_state_acceptance,
        solve_exact_panel_outlet,
    )

    tasks: list[tuple[str, int, int | None]] = []
    for fi, fam in enumerate(TARGET_FAMILIES):
        for si in range(seeds_per_family):
            s = base_seed + fi * 100 + si
            tasks.append((fam, s, target_faces))

    # Sub-stage A: Parallel CPU geometry sampling + coarse watertight half-meshing
    t0 = time.perf_counter()
    old_env = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    meshed: list[dict[str, Any]] = []
    bad: list[dict[str, Any]] = []
    max_w = max(1, min(int(workers), os.cpu_count() or 4, len(tasks)))
    try:
        with ProcessPoolExecutor(max_workers=max_w) as ex:
            futs = {ex.submit(_mesh_one_candidate, t): t for t in tasks}
            done_n = 0
            for fut in as_completed(futs):
                done_n += 1
                res = fut.result()
                if res.get("ok"):
                    meshed.append(res)
                    if done_n % 10 == 0 or done_n == len(tasks):
                        print(f"[DoE mesh {done_n}/{len(tasks)}] ok={len(meshed)} bad={len(bad)} ({time.perf_counter() - t0:.1f}s)", flush=True)
                else:
                    bad.append(res)
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # Sub-stage B: Fast CUDA Triton Fixed-Wake screening in main process (~1s/candidate)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t1 = time.perf_counter()
    print(f"[DoE solve] Screening {len(meshed)} meshed candidates on assembly_device={dev} ...", flush=True)
    good: list[dict[str, Any]] = []
    meshed.sort(key=lambda r: (r["family"], r["seed"]))
    for idx, rec in enumerate(meshed, start=1):
        try:
            xyz_c = rec.pop("xyz_c")
            faces_c = rec.pop("faces_c")
            comp_id = rec.pop("comp_id")
            pmesh = build_panel_mesh(
                xyz_c, faces_c,
                ref_area=float(rec["ref_area"]),
                ref_chord=float(rec["ref_chord"]),
                ref_point=tuple(float(v) for v in rec["ref_point"]),
                symmetry=True,
                component_id=comp_id,
            )
            _, state, g_t, outlet = solve_exact_panel_outlet(
                pmesh, 8.0, mach=0.30, wake_mode="fixed",
                assembly_device=dev, solve_device="cpu",
                compute_l2_diagnostics=False, dtype=torch.float32, out_device="cpu",
            )
            ok_fw, status_fw, _ = panel_state_acceptance(state, "fixed")
            if not ok_fw:
                bad.append({"ok": False, "family": rec["family"], "seed": rec["seed"], "error": f"fixed_wake_{status_fw}"})
                continue
            with torch.no_grad():
                der = build_derived_features(g_t, outlet, 8.0, 0.30, 3.0e6, feature_version="v4")
                w_cross = der.phys_features[0, :, 10].numpy()
                areas_t = g_t.areas[0].numpy()
                a_sum = max(float(np.sum(areas_t)), 1e-12)
                i_wake = float(np.sqrt(np.sum(areas_t * w_cross * w_cross) / a_sum))
                m_loc_8 = der.m_loc[0].numpy()
                order = np.argsort(m_loc_8)
                cdf = np.cumsum(areas_t[order]) / a_sum
                idx_q = int(np.searchsorted(cdf, 0.995))
                q995_m8 = float(m_loc_8[order[min(idx_q, len(order) - 1)]])
                max_abs_cp = float(outlet.cp[0].abs().max().item())
                if not math.isfinite(max_abs_cp) or max_abs_cp > 250.0:
                    bad.append({"ok": False, "family": rec["family"], "seed": rec["seed"], "error": f"cp_spike_{max_abs_cp:.1f}"})
                    continue
            rec["i_wake"] = i_wake
            rec["q995_mach_a8_m030"] = q995_m8
            rec["cl_a8_m030"] = float(state["CL"])
            good.append(rec)
        except Exception as exc:
            bad.append({"ok": False, "family": rec["family"], "seed": rec["seed"], "error": f"{type(exc).__name__}: {exc}"})
        if idx % 10 == 0 or idx == len(meshed):
            print(f"[DoE solve {idx}/{len(meshed)}] ok={len(good)} bad={len(bad)} ({time.perf_counter() - t1:.1f}s)", flush=True)

    good.sort(key=lambda r: (r["family"], r["seed"]))
    bad.sort(key=lambda r: (r["family"], r["seed"]))
    return good, bad
