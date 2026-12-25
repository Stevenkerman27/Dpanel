#!/usr/bin/env python3
"""Generate the turnkey 100-snapshot multi-wing S-A RANS campaign for STAR-CCM+ & DPanel.

Produces:
  - S-A RANS/geometries/<geom_id>.step              (23 positive-y B-Rep solids)
  - S-A RANS/geometries/<geom_id>_dpanel_half.npz   (23 DPanel y>=0 half surface meshes)
  - S-A RANS/manifest_100_cases.json                (full campaign & flow-state manifest)
  - S-A RANS/manifest_100_cases.csv                 (flat tabular summary for batch tools)

Strictly read-only with respect to D:/3D/Projects/freeAss (sys.dont_write_bytecode=True).
Pure airframe CFD: strips all actuator disks (component type == 2) prior to CAD/meshing.
Global positive-y half-model convention: half_model=True, symmetry=True, symmetry_factor=2.0,
with full-aircraft reference quantities (ref_area, ref_chord, ref_point).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

# Enforce zero bytecode emission before importing external read-only repos.
sys.dont_write_bytecode = True

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc

SA_DIR = Path(__file__).resolve().parent
REPO_ROOT = SA_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from panel.universal_mesher import (  # noqa: E402
    Geometry3D,
    LoftedSolid3D,
    _classify_lofted_ring_geom,
    _close_loft_solid_poly,
    _gmsh_isolated_model,
    _solid_angle_winding_number,
    freeass_spec_to_geometry3d,
    mesh_geometry_universal,
)
from tools.neural.freeass_sampler import (  # noqa: E402
    ARCHETYPE_FAMILIES,
    compute_reference_geometry_from_components,
    sample_freeass_aircraft_spec,
)
from doe_gap_sampler import (  # noqa: E402
    FAMILY_QUOTA_MAP,
    FAMILY_TO_REGIME,
    TARGET_FAMILIES,
    assign_subcritical_flow_conditions,
    build_d0_empirical_anchors,
    refine_subcritical_aoa_with_dpanel,
    run_candidate_screening,
    select_geometries_conditional_maxpro,
)

# Physical constants for Sutherland ideal-gas freestream state
MU_REF_PAS = 1.716e-5
T_REF_K = 273.15
S_SUTH_K = 110.4
GAMMA_AIR = 1.4
R_GAS_J_KGK = 287.058
DEFAULT_T_INF_K = 288.15  # ISA sea-level static temperature
DEFAULT_TARGET_YPLUS = 1.0
DEFAULT_PRISM_STRETCH = 1.30
DEFAULT_WAKE_SPREAD_DEG = 5.0
DEFAULT_MAX_VOLUME_CELLS = 3_000_000

# Campaign geometry slots (23 geometries -> exactly 100 S-A RANS snapshots)
# Split policy: pure 5-fold CV (all 23 geometries / 100 snapshots directly assigned to
#               cv_fold 0..4, split="fold_0".."fold_4", strictly grouped by geom_id,
#               zero separate holdout test split).
# Note on detached_tandem: freeAss ARCHETYPE_FAMILIES does not define 'detached_tandem';
# the closest multi-wing forward+aft lifting-surface archetype available is 'canard_layout'.
CAMPAIGN_SLOTS: tuple[dict[str, Any], ...] = (
    # --- Regime A: 7 geoms x 5 AoAs = 35 cases ---
    {"slot": "A01", "regime": "A", "requested_family": "canard_layout", "actual_family": "canard_layout", "aoas": (-2.0, 4.0, 10.0, 15.0, 19.0), "seed": 41001, "split": "fold_0", "cv_fold": 0},
    {"slot": "A02", "regime": "A", "requested_family": "canard_layout", "actual_family": "canard_layout", "aoas": (-2.0, 4.0, 10.0, 15.0, 19.0), "seed": 41002, "split": "fold_1", "cv_fold": 1},
    {"slot": "A03", "regime": "A", "requested_family": "canard_layout", "actual_family": "canard_layout", "aoas": (-2.0, 4.0, 10.0, 15.0, 19.0), "seed": 41003, "split": "fold_2", "cv_fold": 2},
    {"slot": "A04", "regime": "A", "requested_family": "three_surface_layout", "actual_family": "three_surface_layout", "aoas": (-2.0, 4.0, 10.0, 15.0, 19.0), "seed": 41011, "split": "fold_3", "cv_fold": 3},
    {"slot": "A05", "regime": "A", "requested_family": "three_surface_layout", "actual_family": "three_surface_layout", "aoas": (-2.0, 4.0, 10.0, 15.0, 19.0), "seed": 41012, "split": "fold_4", "cv_fold": 4},
    {"slot": "A06", "regime": "A", "requested_family": "detached_tandem", "actual_family": "canard_layout", "aoas": (-2.0, 4.0, 10.0, 15.0, 19.0), "seed": 41021, "split": "fold_1", "cv_fold": 1, "substitution_note": "freeAss has no detached_tandem family; substituted closest forward+aft two-wing archetype (canard_layout)."},
    {"slot": "A07", "regime": "A", "requested_family": "detached_tandem", "actual_family": "canard_layout", "aoas": (-2.0, 4.0, 10.0, 15.0, 19.0), "seed": 41022, "split": "fold_2", "cv_fold": 2, "substitution_note": "freeAss has no detached_tandem family; substituted closest forward+aft two-wing archetype (canard_layout)."},
    # --- Regime B: 6 geoms x 4 AoAs = 24 cases ---
    {"slot": "B01", "regime": "B", "requested_family": "conventional_wing_prop", "actual_family": "conventional_wing_prop", "aoas": (0.0, 6.0, 13.0, 18.0), "seed": 42001, "split": "fold_0", "cv_fold": 0},
    {"slot": "B02", "regime": "B", "requested_family": "conventional_wing_prop", "actual_family": "conventional_wing_prop", "aoas": (0.0, 6.0, 13.0, 18.0), "seed": 42002, "split": "fold_2", "cv_fold": 2},
    {"slot": "B03", "regime": "B", "requested_family": "t_tail_layout", "actual_family": "t_tail_layout", "aoas": (0.0, 6.0, 13.0, 18.0), "seed": 42011, "split": "fold_1", "cv_fold": 1},
    {"slot": "B04", "regime": "B", "requested_family": "t_tail_layout", "actual_family": "t_tail_layout", "aoas": (0.0, 6.0, 13.0, 18.0), "seed": 42112, "split": "fold_3", "cv_fold": 3},
    {"slot": "B05", "regime": "B", "requested_family": "v_tail_layout", "actual_family": "v_tail_layout", "aoas": (0.0, 6.0, 13.0, 18.0), "seed": 42021, "split": "fold_3", "cv_fold": 3},
    {"slot": "B06", "regime": "B", "requested_family": "v_tail_layout", "actual_family": "v_tail_layout", "aoas": (0.0, 6.0, 13.0, 18.0), "seed": 42022, "split": "fold_4", "cv_fold": 4},
    # --- Regime C: 6 geoms x 4 AoAs = 24 cases ---
    {"slot": "C01", "regime": "C", "requested_family": "strut_braced_multi_prop", "actual_family": "strut_braced_multi_prop", "aoas": (0.0, 5.0, 11.0, 16.0), "seed": 43001, "split": "fold_0", "cv_fold": 0},
    {"slot": "C02", "regime": "C", "requested_family": "strut_braced_multi_prop", "actual_family": "strut_braced_multi_prop", "aoas": (0.0, 5.0, 11.0, 16.0), "seed": 43002, "split": "fold_2", "cv_fold": 2},
    {"slot": "C03", "regime": "C", "requested_family": "strut_braced_multi_prop", "actual_family": "strut_braced_multi_prop", "aoas": (0.0, 5.0, 11.0, 16.0), "seed": 43003, "split": "fold_4", "cv_fold": 4},
    {"slot": "C04", "regime": "C", "requested_family": "box_joined_wing", "actual_family": "box_joined_wing", "aoas": (0.0, 5.0, 11.0, 16.0), "seed": 43011, "split": "fold_1", "cv_fold": 1},
    {"slot": "C05", "regime": "C", "requested_family": "box_joined_wing", "actual_family": "box_joined_wing", "aoas": (0.0, 5.0, 11.0, 16.0), "seed": 43012, "split": "fold_3", "cv_fold": 3},
    {"slot": "C06", "regime": "C", "requested_family": "box_joined_wing", "actual_family": "box_joined_wing", "aoas": (0.0, 5.0, 11.0, 16.0), "seed": 43013, "split": "fold_4", "cv_fold": 4},
    # --- Regime D: 4 geoms (1x5 + 3x4) = 17 cases ---
    {"slot": "D01", "regime": "D", "requested_family": "twin_boom_bridge", "actual_family": "twin_boom_bridge", "aoas": (-2.0, 4.0, 10.0, 15.0, 19.0), "seed": 44001, "split": "fold_0", "cv_fold": 0},
    {"slot": "D02", "regime": "D", "requested_family": "twin_boom_bridge", "actual_family": "twin_boom_bridge", "aoas": (0.0, 5.0, 11.0, 16.0), "seed": 44002, "split": "fold_1", "cv_fold": 1},
    {"slot": "D03", "regime": "D", "requested_family": "twin_fuselage", "actual_family": "twin_fuselage", "aoas": (0.0, 5.0, 11.0, 16.0), "seed": 44011, "split": "fold_2", "cv_fold": 2},
    {"slot": "D04", "regime": "D", "requested_family": "twin_fuselage", "actual_family": "twin_fuselage", "aoas": (0.0, 5.0, 11.0, 16.0), "seed": 44012, "split": "fold_3", "cv_fold": 3},
)


def strip_actuator_disks(spec: dict[str, Any]) -> dict[str, Any]:
    """Return a clean pure-airframe copy with all actuator disks (type == 2) stripped."""
    clean = copy.deepcopy(spec)
    kept = [c for c in clean["components"] if int(c.get("type", -1)) != 2]
    stripped = len(clean["components"]) - len(kept)
    remap = {int(c["slot"]): idx for idx, c in enumerate(kept)}
    new_comps: list[dict[str, Any]] = []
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
    # Recompute full-aircraft reference geometry strictly from remaining lifting surfaces.
    ref_area, ref_chord, ref_point = compute_reference_geometry_from_components(
        new_comps, float(clean.get("scale_m", 1.0))
    )
    clean["reference_area"] = float(ref_area)
    clean["reference_chord"] = float(ref_chord)
    clean["reference_point"] = [float(ref_point[0]), 0.0, float(ref_point[2])]
    return clean


def sutherland_viscosity(T_K: float) -> float:
    """Dynamic viscosity [Pa*s] via Sutherland's law for air."""
    T = float(T_K)
    return MU_REF_PAS * ((T / T_REF_K) ** 1.5) * ((T_REF_K + S_SUTH_K) / (T + S_SUTH_K))


def compute_freestream_si(
    mach: float,
    reynolds: float,
    ref_chord_m: float,
    *,
    T_inf_K: float = DEFAULT_T_INF_K,
    target_yplus: float = DEFAULT_TARGET_YPLUS,
    prism_stretch: float = DEFAULT_PRISM_STRETCH,
) -> dict[str, float]:
    """Compute exact SI freestream quantities and prism stack sizing under Sutherland ideal-gas air."""
    M = float(mach)
    Re = float(reynolds)
    c_ref = max(float(ref_chord_m), 1e-6)
    T = float(T_inf_K)
    y_tgt = max(float(target_yplus), 0.5)
    stretch = max(float(prism_stretch), 1.05)

    a_inf = math.sqrt(GAMMA_AIR * R_GAS_J_KGK * T)
    U_inf = M * a_inf
    mu_inf = sutherland_viscosity(T)
    rho_inf = Re * mu_inf / max(U_inf * c_ref, 1e-30)
    P_inf = rho_inf * R_GAS_J_KGK * T
    q_inf = 0.5 * rho_inf * U_inf * U_inf

    # Schlichting turbulent flat-plate skin-friction estimate for prism first-layer sizing
    cf_est = (2.0 * math.log10(max(Re, 1.0e5)) - 0.65) ** (-2.3)
    tau_w = q_inf * cf_est
    u_tau = math.sqrt(tau_w / max(rho_inf, 1e-30))
    # Wall distance to first cell centroid for y+ = 1.0 (kept for physical reference)
    y_plus1_centroid_m = mu_inf / max(rho_inf * u_tau, 1e-30)
    # Wall distance to first cell centroid for target y+ (default y+ = 1.0 wall-resolved sublayer)
    first_layer_y_m_target = y_tgt * y_plus1_centroid_m
    # Full first-prism-layer cell thickness is ~2 * centroid distance
    prism_first_layer_thickness_m = 2.0 * first_layer_y_m_target
    # Boundary-layer thickness estimate (turbulent flat plate delta99 ~ 0.37 c Re^-0.2)
    delta99_est_m = 0.37 * c_ref * (max(Re, 1.0e5) ** -0.2)
    target_total = 1.05 * delta99_est_m
    raw_layers = math.log(
        1.0 + (stretch - 1.0) * target_total / max(prism_first_layer_thickness_m, 1e-12)
    ) / math.log(stretch)
    if y_tgt <= 3.0:
        prism_layers = int(min(28, max(14, round(raw_layers))))
    else:
        prism_layers = int(min(16, max(5, round(raw_layers))))
    prism_total_thickness_m = prism_first_layer_thickness_m * ((stretch ** prism_layers) - 1.0) / (stretch - 1.0)

    return {
        "T_inf_K": T,
        "P_inf_Pa": P_inf,
        "rho_inf": rho_inf,
        "a_inf_mps": a_inf,
        "U_inf_mps": U_inf,
        "mu_inf_Pas": mu_inf,
        "q_inf_Pa": q_inf,
        "cf_est_schlichting": cf_est,
        "target_yplus": y_tgt,
        "first_layer_y_m_for_yplus1": y_plus1_centroid_m,
        "first_layer_y_m_target": first_layer_y_m_target,
        "prism_first_layer_thickness_m": prism_first_layer_thickness_m,
        "prism_stretch": stretch,
        "prism_layers": prism_layers,
        "prism_total_thickness_m": prism_total_thickness_m,
        "delta99_est_m": delta99_est_m,
        "mach_check": U_inf / a_inf,
        "reynolds_check": rho_inf * U_inf * c_ref / mu_inf,
    }


def export_positive_y_step(
    geometry: Geometry3D,
    step_path: Path,
    *,
    te_blunt_frac: float = 0.005,
) -> dict[str, Any]:
    """Build a fused y>=0 B-Rep solid using Gmsh OCC (blunt flat TE base for RANS) and write .step.

    When ``te_blunt_frac > 0`` (default ``0.005`` = 0.5% local chord), opens each lifting-surface
    section trailing edge with a smooth quadratic wedge + flat vertical base line segment so
    STAR-CCM+ polyhedral + y+~30 prism meshing avoids high-dihedral sharp-TE pinching.
    Symmetry-plane (``y=0``) root rings keep ``n_t[1] = 0.0`` to preserve an exact planar cut.
    """
    import gmsh

    lofted_bodies = [b for b in geometry.bodies if isinstance(b, LoftedSolid3D)]
    if len(lofted_bodies) != len(geometry.bodies) or not lofted_bodies:
        raise ValueError("STEP export requires non-empty LoftedSolid3D bodies")

    all_pts_raw = np.vstack([b.all_points() for b in lofted_bodies])
    bb_raw_min = all_pts_raw.min(axis=0)
    bb_raw_max = all_pts_raw.max(axis=0)
    scale_m = max(float(np.max(bb_raw_max - bb_raw_min)), 1e-3)
    tol = 1e-4 * scale_m

    # 1. Pure-geometry classification + automatic y=0 mirror twin detection
    raw_infos = [_classify_lofted_ring_geom(b.sections) for b in lofted_bodies]
    mirror_twin_needed: list[bool] = []
    for i, info_i in enumerate(raw_infos):
        if info_i["y_cent"] > 1e-3 * scale_m:
            has_twin = False
            for j, info_j in enumerate(raw_infos):
                if j == i:
                    continue
                if (
                    abs(info_j["y_cent"] + info_i["y_cent"]) <= 0.03 * scale_m
                    and float(np.linalg.norm(info_j["bb_min"][[0, 2]] - info_i["bb_min"][[0, 2]])) <= 0.05 * scale_m
                    and float(np.linalg.norm(info_j["bb_max"][[0, 2]] - info_i["bb_max"][[0, 2]])) <= 0.05 * scale_m
                ):
                    has_twin = True
                    break
            mirror_twin_needed.append(not has_twin)
        else:
            mirror_twin_needed.append(False)

    # 2. Fast closed polyhedra for winding-number socketing
    polys: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
    poly_trees: list[cKDTree] = []
    for idx, info in enumerate(raw_infos):
        vx, vf = _close_loft_solid_poly(info["sections"], n_resamp=16)
        polys.append((vx, vf, vx.min(axis=0), vx.max(axis=0), idx))
        poly_trees.append(cKDTree(vx))
        if mirror_twin_needed[idx]:
            vx_m = vx * np.array([1.0, -1.0, 1.0])
            vf_m = vf[:, [0, 2, 1]]
            polys.append((vx_m, vf_m, vx_m.min(axis=0), vx_m.max(axis=0), idx))
            poly_trees.append(cKDTree(vx_m))

    def _query_host_clearance(pts_q: np.ndarray, owner_idx: int) -> tuple[bool, float, int]:
        best_cl = -1e9
        best_host = -1
        for p_i, (vx, vf, bmin, bmax, own_i) in enumerate(polys):
            if own_i == owner_idx:
                continue
            if np.any(pts_q.min(axis=0) < bmin - 2.0 * tol) or np.any(pts_q.max(axis=0) > bmax + 2.0 * tol):
                continue
            wn = _solid_angle_winding_number(pts_q, vx, vf)
            if np.all(wn > 0.5):
                d_surf, _ = poly_trees[p_i].query(pts_q, k=1)
                cl = float(np.min(d_surf))
                if cl > best_cl:
                    best_cl = cl
                    best_host = own_i
        return (best_host >= 0), best_cl, best_host

    # 3. Pure-geometry lifting end-socketing (matches _mesh_multibody_occ_gmsh5 exactly)
    foil_end_plugs: dict[tuple[int, int], tuple[np.ndarray, float, float] | None] = {}
    solid_secs: list[list[np.ndarray]] = [list(info["sections"]) for info in raw_infos]

    for idx, info in enumerate(raw_infos):
        if not info["is_foil"]:
            continue
        secs = solid_secs[idx]
        n_s = len(secs)
        le_arr = info["le_arr"]
        ch_arr = info["ch_arr"]
        for end_side in (0, 1):
            si = 0 if end_side == 0 else (n_s - 1)
            si_in = 1 if end_side == 0 else (n_s - 2)
            ring_end = secs[si]
            ch_end = max(float(ch_arr[si]), 1e-5)
            v_out = le_arr[si] - le_arr[si_in]
            l_seg = max(float(np.linalg.norm(v_out)), 1e-8)
            t_out = v_out / l_seg
            foil_end_plugs[(idx, end_side)] = None

            if (
                info["y_cent"] > 1e-3 * scale_m
                and float(np.min(ring_end[:, 1])) <= 0.025 * max(ch_end, scale_m * 0.1)
                and abs(float(np.mean(ring_end[:, 1]))) <= 0.035 * max(ch_end, scale_m * 0.1)
                and float(t_out[1]) < -0.15
            ):
                ring_y0 = ring_end.copy()
                ring_y0[:, 1] = 0.0
                d_min_y0 = 1e9
                for p_i, (vx, vf, bmin, bmax, own_i) in enumerate(polys):
                    if own_i == idx:
                        continue
                    if np.any(ring_y0.min(axis=0) > bmax + 0.08 * ch_end) or np.any(
                        ring_y0.max(axis=0) < bmin - 0.08 * ch_end
                    ):
                        continue
                    dd_y0, _ = poly_trees[p_i].query(ring_y0, k=1)
                    d_min_y0 = min(d_min_y0, float(np.min(dd_y0)))
                if d_min_y0 > 0.055 * ch_end:
                    solid_secs[idx][si] = ring_y0
                else:
                    y_in = max(float(np.mean(solid_secs[idx][si_in][:, 1])), 0.05 * ch_end)
                    delta_ext = (0.025 * ch_end) / y_in
                    ring_ext = solid_secs[idx][si_in] + (1.0 + delta_ext) * (ring_y0 - solid_secs[idx][si_in])
                    ring_ext[:, 1] = -0.025 * ch_end
                    solid_secs[idx][si] = ring_ext
                foil_end_plugs[(idx, end_side)] = None
                continue

            d_min_sib = 1e9
            best_host_pi = -1
            for p_i, (vx, vf, bmin, bmax, own_i) in enumerate(polys):
                if own_i == idx:
                    continue
                if np.any(ring_end.min(axis=0) > bmax + 0.08 * ch_end) or np.any(
                    ring_end.max(axis=0) < bmin - 0.08 * ch_end
                ):
                    continue
                dd, _ = poly_trees[p_i].query(ring_end, k=1)
                dm = float(np.min(dd))
                if dm < d_min_sib:
                    d_min_sib = dm
                    best_host_pi = p_i

            if d_min_sib > 0.055 * ch_end or best_host_pi < 0:
                continue

            c_end = ring_end.mean(axis=0)
            sample_ring = ring_end[:: max(1, len(ring_end) // 12)]
            host_vx, host_vf = polys[best_host_pi][0], polys[best_host_pi][1]
            base_wn = int(np.sum(_solid_angle_winding_number(sample_ring, host_vx, host_vf) > 0.5))

            best_plug = None
            best_score = -1e9
            base_step = min(l_seg, ch_end)
            for frac_d in (0.015, 0.032, 0.055, 0.085, 0.12):
                sh = frac_d * base_step * t_out
                if abs(float(c_end[1])) <= 0.02 * scale_m and sh[2] > 0.0:
                    sh = sh.copy()
                    sh[2] = 0.0
                plug_pts = c_end[None, :] + 0.85 * (sample_ring - c_end[None, :]) + sh[None, :]
                ok_in, min_cl, _ = _query_host_clearance(plug_pts, idx)
                if ok_in and min_cl >= 2.0 * tol:
                    mid_pts = c_end[None, :] + 0.90 * (sample_ring - c_end[None, :]) + 0.5 * sh[None, :]
                    ok_mid, mid_cl, _ = _query_host_clearance(mid_pts, idx)
                    if ok_mid and mid_cl >= 1.5 * tol:
                        score = min(min_cl, mid_cl)
                        if score > best_score:
                            best_score = score
                            best_plug = (sh, 0.85, 0.85)
            if best_plug is None and base_wn < len(sample_ring):
                h_c = host_vx.mean(axis=0)
                v_in = h_c - c_end
                ln_v = float(np.linalg.norm(v_in))
                if ln_v > 1e-8:
                    u_in = v_in / ln_v
                    for frac_d in (0.012, 0.028):
                        sh = frac_d * base_step * u_in
                        if abs(float(c_end[1])) <= 0.02 * scale_m and sh[2] > 0.0:
                            sh = sh.copy()
                            sh[2] = 0.0
                        plug_pts = c_end[None, :] + 0.78 * (sample_ring - c_end[None, :]) + sh[None, :]
                        ok_in, min_cl, _ = _query_host_clearance(plug_pts, idx)
                        if ok_in and min_cl >= 2.0 * tol:
                            best_plug = (sh, 0.78, 0.78)
                            break
            foil_end_plugs[(idx, end_side)] = best_plug

    step_path.parent.mkdir(parents=True, exist_ok=True)
    if step_path.exists():
        step_path.unlink()

    with _gmsh_isolated_model(gmsh, "sa_rans_step_export"):
        prev_occ_unit = gmsh.option.getString("Geometry.OCCTargetUnit")
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        try:
            occ = gmsh.model.occ

            def _make_occ_wire(ring: np.ndarray, *, sharp_te: bool, shift=None, scale_t: float = 1.0, scale_c: float = 1.0):
                pts_r = ring.copy()
                if scale_t != 1.0 or scale_c != 1.0:
                    ctr = pts_r.mean(axis=0)
                    pts_r = ctr[None, :] + float(scale_c) * (pts_r - ctr[None, :])
                if shift is not None:
                    pts_r = pts_r + shift[None, :]
                if sharp_te:
                    i_te = int(np.argmax(pts_r[:, 0]))
                    i_le = int(np.argmin(pts_r[:, 0]))
                    m = len(pts_r)
                    n_a = (i_le - i_te) % m
                    n_b = (i_te - i_le) % m
                    if n_a >= 2 and n_b >= 2:
                        up_r = [pts_r[(i_te + k) % m] for k in range(n_a + 1)]
                        lo_r = [pts_r[(i_le + k) % m] for k in range(n_b + 1)]
                        p_le = pts_r[i_le]
                        p_te = pts_r[i_te]
                        c_vec = p_te - p_le
                        c_len = float(np.linalg.norm(c_vec))
                        did_blunt = False
                        if te_blunt_frac > 1e-5 and c_len > 1e-6:
                            c_hat = c_vec / c_len
                            d_skin = up_r[len(up_r) // 2] - lo_r[len(lo_r) // 2]
                            n_t = d_skin - float(np.dot(d_skin, c_hat)) * c_hat
                            # Symmetry-plane guard: keep y=0 root ring strictly planar
                            if float(np.max(np.abs(pts_r[:, 1]))) <= 1e-5 * max(c_len, 1e-3):
                                n_t[1] = 0.0
                            t_mid = float(np.linalg.norm(n_t))
                            if t_mid > 1e-7 * c_len:
                                n_t_hat = n_t / t_mid
                                h_te = float(np.clip(te_blunt_frac * c_len, 0.035 * t_mid, 0.16 * t_mid))
                                up_blunt = []
                                for k_u, p_u in enumerate(up_r):
                                    if k_u == len(up_r) - 1:
                                        up_blunt.append(p_u)
                                    else:
                                        xi = float(np.clip(np.dot(p_u - p_le, c_hat) / c_len, 0.0, 1.0))
                                        up_blunt.append(p_u + 0.5 * h_te * (xi * xi) * n_t_hat)
                                lo_blunt = []
                                for k_l, p_l in enumerate(lo_r):
                                    if k_l == 0:
                                        lo_blunt.append(p_l)
                                    else:
                                        xi = float(np.clip(np.dot(p_l - p_le, c_hat) / c_len, 0.0, 1.0))
                                        lo_blunt.append(p_l - 0.5 * h_te * (xi * xi) * n_t_hat)
                                pu = [occ.addPoint(float(p[0]), float(p[1]), float(p[2])) for p in up_blunt]
                                pl = [pu[-1]] + [occ.addPoint(float(p[0]), float(p[1]), float(p[2])) for p in lo_blunt[1:]]
                                did_blunt = True
                                return occ.addWire([occ.addBSpline(pu), occ.addBSpline(pl), occ.addLine(pl[-1], pu[0])])
                        if not did_blunt:
                            pu = [occ.addPoint(float(p[0]), float(p[1]), float(p[2])) for p in up_r]
                            pl = [pu[-1]] + [occ.addPoint(float(p[0]), float(p[1]), float(p[2])) for p in lo_r[1:-1]] + [pu[0]]
                            return occ.addWire([occ.addBSpline(pu), occ.addBSpline(pl)])
                pt_tags = [occ.addPoint(float(p[0]), float(p[1]), float(p[2])) for p in pts_r]
                return occ.addWire([occ.addBSpline(pt_tags + [pt_tags[0]])])

            solids: list[tuple[int, int]] = []
            for idx, info in enumerate(raw_infos):
                secs = solid_secs[idx]
                if len(secs) > 10:
                    le_s = info["le_arr"]
                    te_s = info["te_arr"]
                    n_s = len(secs)
                    keep_idx: set[int] = {0, n_s - 1}
                    for j_s in range(1, n_s - 1):
                        v0_l = le_s[j_s] - le_s[j_s - 1]
                        v1_l = le_s[j_s + 1] - le_s[j_s]
                        v0_t = te_s[j_s] - te_s[j_s - 1]
                        v1_t = te_s[j_s + 1] - te_s[j_s]
                        n0_l, n1_l = float(np.linalg.norm(v0_l)), float(np.linalg.norm(v1_l))
                        n0_t, n1_t = float(np.linalg.norm(v0_t)), float(np.linalg.norm(v1_t))
                        ang_l = math.acos(float(np.clip(np.dot(v0_l, v1_l) / max(n0_l * n1_l, 1e-12), -1.0, 1.0)))
                        ang_t = math.acos(float(np.clip(np.dot(v0_t, v1_t) / max(n0_t * n1_t, 1e-12), -1.0, 1.0)))
                        if max(ang_l, ang_t) > math.radians(8.0):
                            keep_idx.add(j_s)
                    if len(keep_idx) > 9:
                        mid_sorted = sorted(k for k in keep_idx if k not in (0, n_s - 1))
                        pick = [mid_sorted[int(round(q * (len(mid_sorted) - 1) / 6.0))] for q in range(7)]
                        keep_idx = {0, n_s - 1, *pick}
                    else:
                        ctrs_s = np.asarray([s.mean(axis=0) for s in secs], dtype=np.float64)
                        arc_s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ctrs_s, axis=0), axis=1))]
                        tot_s = float(arc_s[-1])
                        if tot_s > 1e-12:
                            need = max(0, 9 - len(keep_idx))
                            for t_q in np.linspace(0.0, tot_s, need + 2)[1:-1]:
                                cand_i = int(np.argmin(np.abs(arc_s - t_q)))
                                if len(keep_idx) < 9:
                                    keep_idx.add(cand_i)
                    secs = [secs[k_i] for k_i in sorted(keep_idx)]
                wires = []
                if info["is_foil"]:
                    p0 = foil_end_plugs.get((idx, 0))
                    if p0 is not None:
                        wires.append(_make_occ_wire(secs[0], sharp_te=True, shift=p0[0], scale_t=p0[1], scale_c=p0[2]))
                    for ring in secs:
                        wires.append(_make_occ_wire(ring, sharp_te=True))
                    p1 = foil_end_plugs.get((idx, 1))
                    if p1 is not None:
                        wires.append(_make_occ_wire(secs[-1], sharp_te=True, shift=p1[0], scale_t=p1[1], scale_c=p1[2]))
                else:
                    for ring in secs:
                        wires.append(_make_occ_wire(ring, sharp_te=False))
                for s in occ.addThruSections(wires, makeSolid=True, makeRuled=True):
                    if s[0] == 3:
                        solids.append(s)
                        if info["y_cent"] < -1e-3 * scale_m and mirror_twin_needed[idx]:
                            cp_s = occ.copy([s])
                            occ.mirror(cp_s, 0, 1, 0, 0)
                            solids.extend([c for c in cp_s if c[0] == 3])

            if not solids:
                raise ValueError("No valid OCC solids built from Geometry3D")
            occ.synchronize()

            bbs = [occ.getBoundingBox(d_s, t_s) for d_s, t_s in solids]
            bb = (
                min(b[0] for b in bbs), min(b[1] for b in bbs), min(b[2] for b in bbs),
                max(b[3] for b in bbs), max(b[4] for b in bbs), max(b[5] for b in bbs),
            )
            pad = max(scale_m, 1.0)
            y_pos_len = max(abs(bb[4]), scale_m) + 2.0 * pad

            # Explicit positive-y half-space clipping via occ.addBox + occ.intersect
            half_solids: list[tuple[int, int]] = []
            for s_ent in solids:
                s_bb = occ.getBoundingBox(s_ent[0], s_ent[1])
                if float(s_bb[4]) <= tol:
                    occ.remove([s_ent], recursive=True)
                    continue
                if float(s_bb[1]) < -tol:
                    half_box = occ.addBox(
                        bb[0] - pad, 0.0, bb[2] - pad,
                        (bb[3] - bb[0]) + 2.0 * pad, y_pos_len, (bb[5] - bb[2]) + 2.0 * pad,
                    )
                    clipped, _ = occ.intersect([s_ent], [(3, half_box)], removeObject=True, removeTool=True)
                    half_solids.extend([c for c in clipped if c[0] == 3])
                else:
                    half_solids.append(s_ent)

            if not half_solids:
                raise ValueError("No y >= 0 solids remained after OCC half-space intersect")
            occ.synchronize()

            half_vol = half_solids[:1]
            for nxt_s in half_solids[1:]:
                half_vol, _ = occ.fuse(half_vol, [nxt_s], removeObject=True, removeTool=True)
                occ.synchronize()
            occ.removeAllDuplicates()
            occ.synchronize()

            # Verify positive finite solid volume and valid y >= 0 bounding box
            vols = [float(occ.getMass(dim, tag)) for dim, tag in half_vol if dim == 3]
            total_vol = float(sum(vols))
            if not vols or not math.isfinite(total_vol) or total_vol <= 1e-9:
                raise ValueError(f"Invalid OCC solid volume after fuse: vols={vols}, total={total_vol}")

            vbbs = [occ.getBoundingBox(dim, tag) for dim, tag in half_vol if dim == 3]
            occ_bbox_min = [min(b[0] for b in vbbs), min(b[1] for b in vbbs), min(b[2] for b in vbbs)]
            occ_bbox_max = [max(b[3] for b in vbbs), max(b[4] for b in vbbs), max(b[5] for b in vbbs)]
            if not all(math.isfinite(v) for v in (*occ_bbox_min, *occ_bbox_max)):
                raise ValueError(f"Non-finite OCC bounding box: min={occ_bbox_min}, max={occ_bbox_max}")

            surfs = gmsh.model.getBoundary(half_vol, combined=True, oriented=False)
            n_surfs = sum(1 for d, _ in surfs if d == 2)
            edges = gmsh.model.getBoundary(surfs, combined=False, oriented=False)
            n_edges = len({abs(t) for d, t in edges if d == 1})

            # Write clean B-Rep STEP before running exact trimmed-surface bounding-box verification
            gmsh.write(str(step_path))

            # Verify exact trimmed boundary-triangle coordinates (OCC Bnd_Box and untrimmed 0D seam
            # control points can lie at y < 0 even after exact y >= 0 half-space clipping).
            gmsh.option.setNumber("Mesh.Algorithm", 6)
            gmsh.option.setNumber("Mesh.MeshSizeMin", max(0.02 * scale_m, 1e-4))
            gmsh.option.setNumber("Mesh.MeshSizeMax", max(0.15 * scale_m, 1e-3))
            gmsh.model.mesh.generate(2)
            ntags, ncoords, _ = gmsh.model.mesh.getNodes()
            n_map = {int(t): i for i, t in enumerate(ntags)}
            all_pts = np.asarray(ncoords, dtype=np.float64).reshape(-1, 3)
            used_idx: list[int] = []
            for dim_b, tag_b in surfs:
                if dim_b != 2:
                    continue
                _, enodes = gmsh.model.mesh.getElementsByType(2, abs(tag_b))
                if len(enodes):
                    used_idx.extend(n_map[int(v)] for v in enodes)
            if not used_idx:
                raise ValueError("Verification tessellation of half-model STEP returned zero boundary triangles")
            chk_pts = all_pts[np.unique(np.asarray(used_idx, dtype=np.int64))]
            bbox_min = [float(v) for v in chk_pts.min(axis=0)]
            bbox_max = [float(v) for v in chk_pts.max(axis=0)]
            if bbox_min[1] < -max(2.0 * tol, 1e-4 * scale_m):
                raise ValueError(
                    f"Half-model STEP violates y >= 0 (exact boundary triangles): "
                    f"min_y={bbox_min[1]:.6g}, occ_min_y={occ_bbox_min[1]:.6g} (tol={tol:.6g})"
                )
            if bbox_max[1] <= tol:
                raise ValueError(f"Half-model STEP has degenerate +y span: max_y={bbox_max[1]}")
        finally:
            gmsh.option.setString("Geometry.OCCTargetUnit", prev_occ_unit)

    if not step_path.is_file() or step_path.stat().st_size < 1000:
        raise RuntimeError(f"Exported STEP missing or unexpectedly small: {step_path}")

    return {
        "volume_m3": total_vol,
        "n_solids": len(vols),
        "n_surfaces": int(n_surfs),
        "n_edges": int(n_edges),
        "bbox_min": [float(v) for v in bbox_min],
        "bbox_max": [float(v) for v in bbox_max],
        "occ_bbox_min": [float(v) for v in occ_bbox_min],
        "occ_bbox_max": [float(v) for v in occ_bbox_max],
        "step_bytes": int(step_path.stat().st_size),
        "te_blunt_frac": float(te_blunt_frac),
    }


def _save_dpanel_half_npz(
    npz_path: Path,
    xyz: np.ndarray,
    faces: np.ndarray,
    meta: dict[str, Any],
    *,
    geom_id: str,
    family: str,
    regime: str,
    ref_area: float,
    ref_chord: float,
    ref_point: list[float],
) -> dict[str, Any]:
    xyz_arr = np.asarray(xyz, dtype=np.float64)
    faces_arr = np.asarray(faces, dtype=np.int64)
    comp_id = np.asarray(meta.get("face_component_id", np.zeros(len(faces_arr), dtype=np.int64)), dtype=np.int64)
    min_y = float(xyz_arr[:, 1].min())
    max_y = float(xyz_arr[:, 1].max())
    if min_y < -1e-6:
        raise ValueError(f"DPanel half mesh violates y >= 0: min_y={min_y}")
    if max_y <= 1e-6:
        raise ValueError(f"DPanel half mesh has degenerate +y span: max_y={max_y}")

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        xyz=xyz_arr,
        faces=faces_arr,
        face_component_id=comp_id,
        ref_area=np.float64(ref_area),
        ref_chord=np.float64(ref_chord),
        ref_point=np.asarray(ref_point, dtype=np.float64),
        half_model=np.bool_(True),
        symmetry=np.bool_(True),
        symmetry_factor=np.float64(2.0),
        watertight=np.bool_(meta.get("watertight", False)),
        n_components=np.int64(meta.get("n_components", 1)),
        geom_id=np.str_(geom_id),
        family=np.str_(family),
        regime=np.str_(regime),
    )
    return {
        "n_verts": int(len(xyz_arr)),
        "n_faces_half": int(len(faces_arr)),
        "n_components": int(meta.get("n_components", 1)),
        "watertight": bool(meta.get("watertight", False)),
        "min_y": min_y,
        "max_y": max_y,
        "npz_bytes": int(npz_path.stat().st_size),
    }


def _sample_sobol_flow_conditions(n_geoms: int, seed: int = 20261224) -> list[tuple[float, float]]:
    """Deterministic scrambled Sobol sampling over M in [0.18, 0.58], Re_c in [1.5e6, 1.2e7]."""
    sampler = qmc.Sobol(d=2, scramble=True, seed=seed)
    m_pow = max(1, math.ceil(math.log2(max(n_geoms, 2))))
    u = sampler.random_base2(m_pow)[:n_geoms]
    machs = 0.18 + u[:, 0] * (0.58 - 0.18)
    log_re_lo, log_re_hi = math.log10(1.5e6), math.log10(1.2e7)
    res = 10.0 ** (log_re_lo + u[:, 1] * (log_re_hi - log_re_lo))
    return [(round(float(m), 4), float(round(r, -3))) for m, r in zip(machs, res)]


def _verify_split_counts(slots: tuple[dict[str, Any], ...]) -> None:
    n_geoms = len(slots)
    n_cases = sum(len(s["aoas"]) for s in slots)
    assert n_geoms == 23, f"Expected 23 geometries, got {n_geoms}"
    assert n_cases == 100, f"Expected 100 cases, got {n_cases}"
    assert {s["cv_fold"] for s in slots} == {0, 1, 2, 3, 4}, "CV folds must cover 0..4"
    for s in slots:
        assert s["split"] == f"fold_{int(s['cv_fold'])}", f"Slot {s['slot']} split/cv_fold mismatch"
        assert {s["regime"] for s in slots if s["cv_fold"] == 0} >= {"A", "B", "C", "D"}


def _write_csv(csv_path: Path, cases: list[dict[str, Any]]) -> None:
    fieldnames = [
        "case_id",
        "geom_id",
        "slot",
        "regime",
        "requested_family",
        "actual_family",
        "split",
        "cv_fold",
        "alpha_deg",
        "mach",
        "reynolds",
        "T_inf_K",
        "P_inf_Pa",
        "rho_inf",
        "U_inf_mps",
        "mu_inf_Pas",
        "q_inf_Pa",
        "target_yplus",
        "first_layer_y_m_for_yplus1",
        "first_layer_y_m_target",
        "prism_first_layer_thickness_m",
        "prism_layers",
        "prism_stretch",
        "prism_total_thickness_m",
        "airframe_extent_m",
        "ref_area",
        "ref_chord",
        "ref_x",
        "ref_y",
        "ref_z",
        "symmetry_factor",
        "step_file",
        "dpanel_npz",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for c in cases:
            rp = c["ref_point"]
            writer.writerow(
                {
                    "case_id": c["case_id"],
                    "geom_id": c["geom_id"],
                    "slot": c["slot"],
                    "regime": c["regime"],
                    "requested_family": c["requested_family"],
                    "actual_family": c["actual_family"],
                    "split": c["split"],
                    "cv_fold": c["cv_fold"],
                    "alpha_deg": c["alpha_deg"],
                    "mach": c["mach"],
                    "reynolds": c["reynolds"],
                    "T_inf_K": c["T_inf_K"],
                    "P_inf_Pa": c["P_inf_Pa"],
                    "rho_inf": c["rho_inf"],
                    "U_inf_mps": c["U_inf_mps"],
                    "mu_inf_Pas": c["mu_inf_Pas"],
                    "q_inf_Pa": c["q_inf_Pa"],
                    "target_yplus": c["target_yplus"],
                    "first_layer_y_m_for_yplus1": c["first_layer_y_m_for_yplus1"],
                    "first_layer_y_m_target": c["first_layer_y_m_target"],
                    "prism_first_layer_thickness_m": c["prism_first_layer_thickness_m"],
                    "prism_layers": c["prism_layers"],
                    "prism_stretch": c["prism_stretch"],
                    "prism_total_thickness_m": c["prism_total_thickness_m"],
                    "airframe_extent_m": c.get("airframe_extent_m", 4.0 * float(c["ref_chord"])),
                    "ref_area": c["ref_area"],
                    "ref_chord": c["ref_chord"],
                    "ref_x": rp[0],
                    "ref_y": rp[1],
                    "ref_z": rp[2],
                    "symmetry_factor": c["symmetry_factor"],
                    "step_file": c["step_file"],
                    "dpanel_npz": c["dpanel_npz"],
                }
            )


def generate_campaign(
    *,
    out_dir: Path = SA_DIR,
    target_faces: int | None = None,
    max_retries: int = 0,
    sobol_seed: int = 20261225,
    seeds_per_family: int = 8,
    screen_workers: int = 6,
    target_yplus: float = DEFAULT_TARGET_YPLUS,
    prism_stretch: float = DEFAULT_PRISM_STRETCH,
    only_slots: set[str] | None = None,
    reuse_existing_geoms: bool = False,
) -> dict[str, Any]:
    """Generate the 25-geometry / 100-snapshot gap-filling multi-wing S-A RANS campaign."""
    geom_dir = out_dir / "geometries"
    geom_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[DoE] Stage 0: Building D0 empirical anchor cloud (13,234 planned cases) ...",
        flush=True,
    )
    z0_full, w0, d0_summary = build_d0_empirical_anchors(seed=sobol_seed)
    z0_geom = z0_full[:, [0, 1, 2, 3]]  # (AR, sweep_deg, eta_multi, i_wake)

    print(
        f"[DoE] Stage 1: Screening {len(TARGET_FAMILIES) * seeds_per_family} pure-airframe candidates "
        f"across {len(TARGET_FAMILIES)} families ({screen_workers} workers) ...",
        flush=True,
    )
    good_cands, bad_cands = run_candidate_screening(
        seeds_per_family=seeds_per_family,
        base_seed=51000 + (sobol_seed % 997),
        target_faces=target_faces,
        workers=screen_workers,
    )
    print(
        f"[DoE]   Screened: ok={len(good_cands)}, rejected={len(bad_cands)}",
        flush=True,
    )
    selected_cands, stage1_diag = select_geometries_conditional_maxpro(
        good_cands, z0_geom, w0, quotas=FAMILY_QUOTA_MAP, seed=sobol_seed
    )
    print(
        f"[DoE]   Conditional MaxPro selected {len(selected_cands)} geoms: "
        f"score={stage1_diag['cmaxpro_score_selected']:.4f} "
        f"(vs naive={stage1_diag['cmaxpro_score_naive_first_seeds']:.4f}, "
        f"impr={stage1_diag['cmaxpro_improvement_pct']:+.1f}%), "
        f"AR={stage1_diag['ar_min_max_med'][0]:.2f}..{stage1_diag['ar_min_max_med'][1]:.2f} "
        f"(med={stage1_diag['ar_min_max_med'][2]:.2f}, AR>5: {stage1_diag['ar_gt_5_count']}/25)",
        flush=True,
    )

    # Export OCC STEP + DPanel half NPZ for each selected geometry; swap to backup candidate on OCC failure
    used_keys = {(c["family"], c["seed"]) for c in selected_cands}
    backups_by_fam: dict[str, list[dict[str, Any]]] = {f: [] for f in TARGET_FAMILIES}
    for c in good_cands:
        if (c["family"], c["seed"]) not in used_keys:
            backups_by_fam[c["family"]].append(c)
    for f in backups_by_fam:
        backups_by_fam[f].sort(key=lambda r: (r["i_wake"], r["ar"]), reverse=True)

    # Assign clean slot IDs per regime (A01..A06, B01..B08, C01..C06, D01..D05)
    reg_counter = {"A": 0, "B": 0, "C": 0, "D": 0}
    exported_entries: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = list(bad_cands)
    active_files: set[str] = set()

    for idx_sel, cand in enumerate(selected_cands):
        fam = cand["family"]
        reg = cand["regime"]
        reg_counter[reg] += 1
        slot_id = f"{reg}{reg_counter[reg]:02d}"
        if only_slots is not None and slot_id not in only_slots:
            continue

        trials = [cand] + backups_by_fam[fam]
        ok = False
        last_err: str | None = None
        for attempt, tr in enumerate(trials):
            used_seed = int(tr["seed"])
            geom_id = f"{slot_id}_{fam}_s{used_seed}"
            step_path = geom_dir / f"{geom_id}.step"
            npz_path = geom_dir / f"{geom_id}_dpanel_half.npz"
            try:
                raw_spec = sample_freeass_aircraft_spec(fam, seed=used_seed)
                clean_spec = strip_actuator_disks(raw_spec)
                if clean_spec["counts"]["propulsors"] != 0:
                    raise RuntimeError("Actuator disks were not completely stripped")

                geom3d = freeass_spec_to_geometry3d(clean_spec)
                ref_area = float(clean_spec["reference_area"])
                ref_chord = float(clean_spec["reference_chord"])
                ref_point = [float(v) for v in clean_spec["reference_point"]]

                step_info = export_positive_y_step(geom3d, step_path)
                xyz_h, faces_h, mesh_meta = mesh_geometry_universal(
                    geom3d,
                    target_faces=target_faces,
                    half_model=True,
                    return_meta=True,
                )
                from panel.neural import build_panel_mesh, compact_surface_mesh

                xyz_h, faces_h, _ = compact_surface_mesh(xyz_h, faces_h)
                comp_id = np.asarray(mesh_meta.get("face_component_id", np.zeros(len(faces_h), dtype=np.int64)), dtype=np.int64)
                pmesh = build_panel_mesh(
                    xyz_h,
                    faces_h,
                    ref_area=ref_area,
                    ref_chord=ref_chord,
                    ref_point=tuple(ref_point),
                    symmetry=True,
                    component_id=comp_id,
                )
                npz_info = _save_dpanel_half_npz(
                    npz_path,
                    xyz_h,
                    faces_h,
                    mesh_meta,
                    geom_id=geom_id,
                    family=fam,
                    regime=reg,
                    ref_area=ref_area,
                    ref_chord=ref_chord,
                    ref_point=ref_point,
                )
                active_files.add(step_path.name)
                active_files.add(npz_path.name)
                tr_out = dict(tr)
                tr_out.update(
                    {
                        "slot_id": slot_id,
                        "geom_id": geom_id,
                        "cv_fold": int(cand["cv_fold"]),
                        "split": str(cand["split"]),
                        "step_path": step_path,
                        "npz_path": npz_path,
                        "step_info": step_info,
                        "npz_info": npz_info,
                        "clean_spec": clean_spec,
                        "xyz_h": xyz_h,
                        "faces_h": faces_h,
                        "comp_id": comp_id,
                        "pmesh": pmesh,
                    }
                )
                exported_entries.append(tr_out)
                selected_cands[idx_sel] = {
                    k: v for k, v in tr_out.items()
                    if k not in ("step_path", "npz_path", "step_info", "npz_info", "clean_spec", "xyz_h", "faces_h", "comp_id", "pmesh")
                }
                ok = True
                print(
                    f"[EXPORT OK] {slot_id} ({fam}, seed={used_seed}, {cand['split']}): "
                    f"AR={tr['ar']:.2f}, sweep={tr['sweep_deg']:.1f}°, eta={tr['eta_multi']:.2f}, "
                    f"Iwake={tr['i_wake']:.3f}, vol={step_info['volume_m3']:.4f} m3, "
                    f"STEP={step_info['step_bytes']/1024:.0f}KB, NPZ={npz_info['n_faces_half']}f",
                    flush=True,
                )
                break
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                failures.append(
                    {"slot": slot_id, "family": fam, "seed": used_seed, "attempt": attempt, "error": last_err}
                )
                print(f"[EXPORT FAIL] {slot_id} ({fam}, seed={used_seed}): {last_err}", flush=True)
                for p in (step_path, npz_path):
                    if p.exists():
                        p.unlink()
        if not ok:
            raise RuntimeError(f"Slot {slot_id} ({fam}) failed OCC STEP export on all candidates: {last_err}")

    # Stage 2: Subcritical Conditional MaxPro (M, log10Re) + 4-point AoA sweep per geometry
    print(f"[DoE] Stage 2: Optimizing 25 (Mach, log10Re) & subcritical 4-AoA polar sweeps ...", flush=True)
    flow_assign, stage2_diag = assign_subcritical_flow_conditions(
        exported_entries, z0_full, w0, seed=sobol_seed
    )

    geometries_meta: list[dict[str, Any]] = []
    cases_meta: list[dict[str, Any]] = []
    for entry, (mach, reynolds, aoas_init, _a_max_init) in zip(exported_entries, flow_assign):
        # Verify upper AoA (and Mach if needed) against actual DPanel Fixed-Wake + 3D Göthert local Mach q0.98 <= 0.90
        aoas_fin, a_max_fin, mach_fin, q98_top, q995_top = refine_subcritical_aoa_with_dpanel(
            entry["xyz_h"],
            entry["faces_h"],
            entry["comp_id"],
            float(entry["ref_area"]),
            float(entry["ref_chord"]),
            list(entry["ref_point"]),
            mach,
            aoas_init,
            pmesh=entry["pmesh"],
        )
        mach = float(mach_fin)
        ref_area = float(entry["ref_area"])
        ref_chord = float(entry["ref_chord"])
        ref_point = [float(v) for v in entry["ref_point"]]
        airframe_extent = float(entry["airframe_extent_m"])
        fs = compute_freestream_si(
            mach, reynolds, ref_chord, target_yplus=target_yplus, prism_stretch=prism_stretch
        )
        clean_spec = entry["clean_spec"]
        geom_id = entry["geom_id"]
        slot_id = entry["slot_id"]
        fam = entry["family"]
        reg = entry["regime"]
        step_path = entry["step_path"]
        npz_path = entry["npz_path"]

        g_rec: dict[str, Any] = {
            "geom_id": geom_id,
            "slot": slot_id,
            "regime": reg,
            "requested_family": fam,
            "actual_family": fam,
            "sampler_source": clean_spec.get("sampler_source", "unknown"),
            "source_seed": int(entry["seed"]),
            "split": entry["split"],
            "cv_fold": int(entry["cv_fold"]),
            "pure_airframe": True,
            "stripped_actuator_disks": int(clean_spec["stripped_actuator_disks"]),
            "counts": clean_spec["counts"],
            "scale_m": float(clean_spec.get("scale_m", 1.0)),
            "airframe_extent_m": airframe_extent,
            "ref_area": ref_area,
            "ref_chord": ref_chord,
            "ref_point": ref_point,
            "half_model": True,
            "symmetry": True,
            "symmetry_factor": 2.0,
            "mach": mach,
            "reynolds": reynolds,
            "aoas_deg": [float(a) for a in aoas_fin],
            "subcritical_envelope": {
                "alpha_max_deg": float(a_max_fin),
                "q98_local_mach_at_alpha_max": float(q98_top),
                "q995_local_mach_at_alpha_max": float(q995_top),
            },
            "doe_descriptors": {
                "ar": float(entry["ar"]),
                "sweep_deg": float(entry["sweep_deg"]),
                "eta_multi": float(entry["eta_multi"]),
                "i_wake": float(entry["i_wake"]),
                "n_components": int(entry["n_components"]),
            },
            "freestream_si": fs,
            "step_file": f"geometries/{step_path.name}",
            "dpanel_npz": f"geometries/{npz_path.name}",
            "step_diagnostics": entry["step_info"],
            "dpanel_mesh_diagnostics": entry["npz_info"],
        }
        geometries_meta.append(g_rec)

        for aoa_idx, alpha_deg in enumerate(aoas_fin):
            case_id = f"{geom_id}_a{alpha_deg:+05.1f}".replace("+", "p").replace("-", "m").replace(".", "d")
            cases_meta.append(
                {
                    "case_id": case_id,
                    "geom_id": geom_id,
                    "slot": slot_id,
                    "regime": reg,
                    "requested_family": fam,
                    "actual_family": fam,
                    "split": entry["split"],
                    "cv_fold": int(entry["cv_fold"]),
                    "aoa_index": aoa_idx,
                    "alpha_deg": float(alpha_deg),
                    "mach": mach,
                    "reynolds": reynolds,
                    "airframe_extent_m": airframe_extent,
                    **fs,
                    "ref_area": ref_area,
                    "ref_chord": ref_chord,
                    "ref_point": ref_point,
                    "half_model": True,
                    "symmetry": True,
                    "symmetry_factor": 2.0,
                    "pure_airframe": True,
                    "step_file": f"geometries/{step_path.name}",
                    "dpanel_npz": f"geometries/{npz_path.name}",
                }
            )
        print(
            f"[FLOW] {slot_id} ({fam}): M={mach:.3f}, Re={reynolds:.2e}, aoas={list(aoas_fin)}, "
            f"q98@{a_max_fin:.1f}°={q98_top:.3f} (q995={q995_top:.3f}), y+30_h1={fs['prism_first_layer_thickness_m']:.2e}m, "
            f"layers={fs['prism_layers']}",
            flush=True,
        )

    # Clean stale old geometry files only on full campaign regeneration
    n_removed_stale = 0
    if only_slots is None:
        for p in geom_dir.iterdir():
            if p.is_file() and (p.suffix in (".step", ".npz")) and p.name not in active_files:
                p.unlink()
                n_removed_stale += 1

    doe_report = {
        "schema": "dpanel.sa_rans_doe_report.v1",
        "method": "Two-Stage Physics-Guided Conditional MaxPro (Joseph, Gul & Ba 2015, Biometrika) + DPanel Fixed-Wake Subcritical Envelope",
        "seed": int(sobol_seed),
        "d0_summary": d0_summary,
        "stage1_geometry_selection": stage1_diag,
        "stage2_flow_assignment": stage2_diag,
        "after_campaign_coverage": {
            "n_geometries": len(geometries_meta),
            "n_cases": len(cases_meta),
            "n_families": len({g["actual_family"] for g in geometries_meta}),
            "multi_component_geoms": sum(1 for g in geometries_meta if g["doe_descriptors"]["n_components"] >= 2),
            "ar_gt_5_geoms": sum(1 for g in geometries_meta if g["doe_descriptors"]["ar"] > 5.0),
            "high_subsonic_M_ge_0p50_cases": sum(1 for c in cases_meta if c["mach"] >= 0.50),
            "high_subsonic_M_ge_0p50_alpha_lt_2_cases": sum(1 for c in cases_meta if c["mach"] >= 0.50 and c["alpha_deg"] < 2.0),
            "low_re_log10_le_6p25_cases": sum(1 for c in cases_meta if math.log10(c["reynolds"]) <= 6.25),
            "max_q98_local_mach_predicted": float(max(g["subcritical_envelope"]["q98_local_mach_at_alpha_max"] for g in geometries_meta)) if geometries_meta else 0.0,
            "max_q995_local_mach_predicted": float(max(g["subcritical_envelope"]["q995_local_mach_at_alpha_max"] for g in geometries_meta)) if geometries_meta else 0.0,
        },
        "n_stale_geometry_files_removed": n_removed_stale,
    }

    manifest: dict[str, Any] = {
        "schema": "dpanel.sa_rans_campaign.v2",
        "campaign_name": "multiwing_100_sa_rans_gap_maxpro",
        "doe_method": "conditional_maxpro_subcritical_v1",
        "target_yplus": float(target_yplus),
        "prism_stretch": float(prism_stretch),
        "wake_spread_angle_deg": float(DEFAULT_WAKE_SPREAD_DEG),
        "max_volume_cells": DEFAULT_MAX_VOLUME_CELLS,
        "meshing_strategy": "polyhedral_quad_dominant_parallel_prism_yplus1_wallthickness_hemisphere",
        "pure_airframe": True,
        "half_model": True,
        "symmetry": True,
        "symmetry_factor": 2.0,
        "available_freeass_families": list(ARCHETYPE_FAMILIES),
        "notes": [
            "Two-stage Conditional MaxPro gap-filling DoE conditioned on 13,234 existing single-body RANS cases (see doe_gap_report.json).",
            "Pure airframe CFD: all actuator disks (component type == 2) stripped before CAD/mesh export.",
            "Global positive-y symmetric half-model convention (y >= 0; y = 0 is Symmetry plane, hemispherical outer boundary is Freestream).",
            "S-A turbulence with All-y+ wall treatment sized for wall-resolved y+ ~ 1.0 (WALL_THICKNESS mode locking h1 = 2 * 1.0 * y_plus1_centroid, stretch=1.30, 14-28 layers, < 5% area in buffer [3, 30]).",
            "Quad-Dominant Parallel Polyhedral volume mesh with EnhancedConformality, 10 deg wake spread angle, lean cell sizing, and hard < 3,000,000 cell cap.",
            "All loads (CL, CD, CM_y) normalized by full-aircraft (ref_area, ref_chord, ref_point) with symmetry_factor=2.0.",
        ],
        "summary": {
            "n_geometries_target": sum(FAMILY_QUOTA_MAP.values()),
            "n_geometries_generated": len(geometries_meta),
            "n_cases_target": 4 * sum(FAMILY_QUOTA_MAP.values()),
            "n_cases_generated": len(cases_meta),
            "n_folds": 5,
            "n_test_geometries": 0,
            "n_test_cases": 0,
            "n_cv5_geometries": len(geometries_meta),
            "n_cv5_cases": len(cases_meta),
            "n_attempt_failures": len(failures),
            "n_families": len({g["actual_family"] for g in geometries_meta}),
            "regime_counts": {
                r: sum(1 for c in cases_meta if c["regime"] == r) for r in ("A", "B", "C", "D")
            },
            "cv_fold_geom_counts": {
                str(k): sum(1 for g in geometries_meta if g["cv_fold"] == k) for k in range(5)
            },
            "cv_fold_case_counts": {
                str(k): sum(1 for c in cases_meta if c["cv_fold"] == k) for k in range(5)
            },
        },
        "geometries": geometries_meta,
        "cases": cases_meta,
        "attempt_failures": failures,
    }

    if only_slots is None:
        json_path = out_dir / "manifest_100_cases.json"
        csv_path = out_dir / "manifest_100_cases.csv"
        doe_path = out_dir / "doe_gap_report.json"
        json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        doe_path.write_text(json.dumps(doe_report, indent=2), encoding="utf-8")
        _write_csv(csv_path, cases_meta)
        print(
            f"\nWrote {json_path}, {csv_path}, and {doe_path}\n"
            f"Summary: {json.dumps(manifest['summary'], indent=2)}\n"
            f"Coverage: {json.dumps(doe_report['after_campaign_coverage'], indent=2)}",
            flush=True,
        )
    return manifest


def refresh_campaign_steps_blunt_te(
    out_dir: Path = SA_DIR,
    *,
    te_blunt_frac: float = 0.005,
) -> dict[str, Any]:
    """Re-export all 25 .step solids with blunt TE while keeping sharp-TE _dpanel_half.npz untouched."""
    manifest_path = out_dir / "manifest_100_cases.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    geoms = manifest["geometries"]
    failures: list[dict[str, Any]] = []
    for idx, g in enumerate(geoms, start=1):
        gid = str(g["geom_id"])
        fam = str(g["actual_family"])
        seed = int(g["source_seed"])
        step_path = out_dir / str(g["step_file"])
        try:
            raw_spec = sample_freeass_aircraft_spec(fam, seed=seed)
            clean_spec = strip_actuator_disks(raw_spec)
            geom3d = freeass_spec_to_geometry3d(clean_spec)
            step_info = export_positive_y_step(geom3d, step_path, te_blunt_frac=te_blunt_frac)
            g["step_diagnostics"] = step_info
            print(
                f"[{idx}/{len(geoms)}] BLUNT STEP OK {gid} ({fam}, te={te_blunt_frac*100:.2f}%c): "
                f"vol={step_info['volume_m3']:.4f} m3, surfs={step_info['n_surfaces']}, "
                f"STEP={step_info['step_bytes']/1024:.0f}KB",
                flush=True,
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            failures.append({"geom_id": gid, "family": fam, "seed": seed, "error": err})
            print(f"[{idx}/{len(geoms)}] BLUNT STEP FAIL {gid}: {err}", flush=True)

    if failures:
        raise RuntimeError(f"Blunt-TE STEP refresh failed on {len(failures)}/{len(geoms)} geometries: {failures}")

    # Remove stale sharp-TE _meshed.sim files so they cannot be accidentally reused
    removed_sims = 0
    meshes_dir = out_dir / "meshes"
    if meshes_dir.is_dir():
        for sim_p in meshes_dir.rglob("*_meshed.sim"):
            sim_p.unlink()
            removed_sims += 1
        # Also clear stale audit JSONs tied to deleted sharp-TE sims
        for aud_p in meshes_dir.rglob("*_mesh_audit.json"):
            aud_p.unlink()

    manifest["te_blunt_frac"] = float(te_blunt_frac)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Refreshed {len(geoms)} blunt-TE STEP files (te_blunt_frac={te_blunt_frac}); removed {removed_sims} stale _meshed.sim file(s).")
    return manifest


def refresh_campaign_prism_sizing(
    out_dir: Path = SA_DIR,
    *,
    target_yplus: float = DEFAULT_TARGET_YPLUS,
    prism_stretch: float = DEFAULT_PRISM_STRETCH,
    wake_spread_deg: float = DEFAULT_WAKE_SPREAD_DEG,
    keep_meshes: bool = False,
) -> dict[str, Any]:
    """Recompute prism layer sizing across all 100 manifest cases and remove stale cached meshes."""
    manifest_path = out_dir / "manifest_100_cases.json"
    csv_path = out_dir / "manifest_100_cases.csv"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for c in manifest["cases"]:
        fs = compute_freestream_si(
            c["mach"],
            c["reynolds"],
            c["ref_chord"],
            T_inf_K=float(c.get("T_inf_K", DEFAULT_T_INF_K)),
            target_yplus=target_yplus,
            prism_stretch=prism_stretch,
        )
        c.update(fs)

    manifest["target_yplus"] = float(target_yplus)
    manifest["prism_stretch"] = float(prism_stretch)
    manifest["wake_spread_angle_deg"] = float(wake_spread_deg)
    manifest["meshing_strategy"] = (
        "polyhedral_quad_dominant_parallel_prism_yplus1_wallthickness_hemisphere"
        if target_yplus <= 3.0
        else "polyhedral_quad_dominant_parallel_prism_wallfunction_hemisphere"
    )
    manifest["notes"] = [
        "Two-stage Conditional MaxPro gap-filling DoE conditioned on 13,234 existing single-body RANS cases (see doe_gap_report.json).",
        "Pure airframe CFD: all actuator disks (component type == 2) stripped before CAD/mesh export.",
        "Global positive-y symmetric half-model convention (y >= 0; y = 0 is Symmetry plane, hemispherical outer boundary is Freestream).",
        f"S-A turbulence with All-y+ wall treatment sized for y+ ~ {target_yplus:.1f} (WALL_THICKNESS mode locking h1 = 2 * {target_yplus:.1f} * y_plus1_centroid, stretch={prism_stretch:.2f}, < 5% area in buffer [3, 30]).",
        f"Quad-Dominant Parallel Polyhedral volume mesh with EnhancedConformality, {wake_spread_deg:.1f} deg wake spread angle, lean cell sizing, and hard < 3,000,000 cell cap.",
        "All loads (CL, CD, CM_y) normalized by full-aircraft (ref_area, ref_chord, ref_point) with symmetry_factor=2.0.",
    ]

    removed_sims = 0
    removed_audits = 0
    meshes_dir = out_dir / "meshes"
    if not keep_meshes and meshes_dir.is_dir():
        for sim_p in meshes_dir.rglob("*_meshed.sim"):
            sim_p.unlink()
            removed_sims += 1
        for aud_p in meshes_dir.rglob("*_mesh_audit.json"):
            aud_p.unlink()
            removed_audits += 1

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _write_csv(csv_path, manifest["cases"])
    print(
        f"Refreshed prism sizing for {len(manifest['cases'])} cases "
        f"(target_yplus={target_yplus}, prism_stretch={prism_stretch}, wake_spread_deg={wake_spread_deg}); "
        f"removed {removed_sims} _meshed.sim and {removed_audits} _mesh_audit.json file(s)."
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 25-geom / 100-snapshot gap-filling multi-wing S-A RANS campaign.")
    parser.add_argument("--out-dir", type=Path, default=SA_DIR)
    parser.add_argument("--target-faces", type=int, default=None)
    parser.add_argument("--max-retries", type=int, default=0)
    parser.add_argument("--sobol-seed", type=int, default=20261225)
    parser.add_argument("--seeds-per-family", type=int, default=8)
    parser.add_argument("--screen-workers", type=int, default=6)
    parser.add_argument("--target-yplus", type=float, default=DEFAULT_TARGET_YPLUS)
    parser.add_argument("--prism-stretch", type=float, default=DEFAULT_PRISM_STRETCH)
    parser.add_argument("--wake-spread-deg", type=float, default=DEFAULT_WAKE_SPREAD_DEG)
    parser.add_argument("--te-blunt-frac", type=float, default=0.005, help="Blunt trailing-edge thickness as fraction of local chord for STEP export.")
    parser.add_argument("--refresh-steps-only", action="store_true", help="Re-export all 25 .step solids with blunt TE (keeps .npz & manifest flow states).")
    parser.add_argument("--refresh-prism-only", action="store_true", help="Recompute prism sizing in manifest JSON/CSV only and clear stale cached meshes.")
    parser.add_argument("--keep-meshes", action="store_true", help="Keep cached _meshed.sim and _mesh_audit.json files when refreshing manifest sizing.")
    parser.add_argument("--only-slots", type=str, default="", help="Comma-separated slot IDs for smoke test.")
    parser.add_argument("--no-reuse-existing-geoms", action="store_true", help="Accepted for CLI compatibility.")
    args = parser.parse_args()

    if args.refresh_prism_only:
        refresh_campaign_prism_sizing(
            out_dir=args.out_dir,
            target_yplus=args.target_yplus,
            prism_stretch=args.prism_stretch,
            wake_spread_deg=args.wake_spread_deg,
            keep_meshes=args.keep_meshes,
        )
        return 0

    if args.refresh_steps_only:
        refresh_campaign_steps_blunt_te(out_dir=args.out_dir, te_blunt_frac=args.te_blunt_frac)
        return 0

    only = {s.strip() for s in args.only_slots.split(",") if s.strip()} if args.only_slots.strip() else None
    manifest = generate_campaign(
        out_dir=args.out_dir,
        target_faces=args.target_faces,
        max_retries=args.max_retries,
        sobol_seed=args.sobol_seed,
        seeds_per_family=args.seeds_per_family,
        screen_workers=args.screen_workers,
        target_yplus=args.target_yplus,
        prism_stretch=args.prism_stretch,
        only_slots=only,
        reuse_existing_geoms=not args.no_reuse_existing_geoms,
    )
    if only is None and (
        manifest["summary"]["n_geometries_generated"] != 25 or manifest["summary"]["n_cases_generated"] != 100
    ):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
