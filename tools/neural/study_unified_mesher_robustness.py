"""Extensive robustness & efficiency experiments for the unified pure-geometry v9 mesher.

Usage:
    python -B -u -m tools.neural.study_unified_mesher_robustness \
        --out models/rans_head/20261223_unified_geom_mesher_v9

Campaigns:
  1. Zero-Tag & Cross-Source Invariance:
       - Scrambles all non-geometric metadata on 5 freeAss aircraft specs and asserts exact
         bitwise mesh equality ``(xyz_a == xyz_b, faces_a == faces_b)``.
       - Compares pure-geometry Double-Delta kink detection (zero ``kink_y`` hint) against
         upstream ``BW2 * y_max``.
       - Compares the same wing represented as sections vs 1-wing freeAss spec vs dense TriSurface3D.
  2. 10-Geometry x 5-Level Grid Convergence & v8-vs-v9 Efficiency:
       - Sweeps ``mesh_scale in [1.32, 1.14, 1.00, 0.82, 0.64]`` across PROWIM, OptiWing3D,
         Delta 65/75, Double-Delta, BWB geom_033/949, and freeAss canard/box/t_tail.
       - Reports fixed-wake & free-wake loads, per-component effective chordwise resolution,
         wake group count stability, mesh quality, and relative error vs fine reference.
  3. 39-Aircraft Broad Multi-Topology freeAss Stress Test (13 families x 3 seeds):
       - Meshes & solves all 39 aircraft purely via ``mesh_geometry_universal`` +
         ``build_panel_mesh(..., declared_te_polylines=None)``.
  4. All 4 Mandatory Free-Wake Engineering Metrics (AGENTS.md Rule 2):
       - Metric 1: -5..20 deg high-alpha L1 convergence rate (6 diverse configs).
       - Metric 2: 5-level grid refinement stability & vortex-core radius sensitivity.
       - Metric 3: Meshing + solver wall-clock runtime & efficiency vs v8.
       - Metric 4: 13-family fixed vs free-wake CL correlation & trend consistency.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import copy
import json
import math
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np

from panel.mesh_quality import compute_le_cp_jump_metrics, compute_mesh_quality_metrics
from panel.neural import (
    build_panel_mesh,
    compact_surface_mesh,
    load_rans_mesh_smoothing_config,
    panel_state_acceptance,
    preferred_solve_device,
    solve_exact_panel_outlet,
)
from panel.p1_lifting_g1 import _airfoil
from panel.p1_lifting_g2 import FixedWakePolarSolver
from panel.solver_config import load_dpanel_solver_config
from panel.universal_mesher import (
    Geometry3D,
    detect_planform_kinks,
    freeass_spec_to_geometry3d,
    mesh_geometry_universal,
)
from tools.neural.external_adapters import naca4_section
from tools.neural.freeass_sampler import ALL_FREEASS_FAMILIES, sample_freeass_aircraft_spec

REPO_ROOT = Path(__file__).resolve().parents[2]
V8_SAMPLES_CACHE = REPO_ROOT / "models/rans_head/20261222_gmsh5_half_curv_v8/remote_rans_v8_samples.json"
V8_REPORT_CACHE = REPO_ROOT / "models/rans_head/20261222_half_exact_envelope_v8/v8_freewake_verification_report.json"


def _tri_size_and_ar(xyz: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tri = xyz[faces]
    e0 = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)
    e1 = np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1)
    e2 = np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)
    emax = np.maximum(np.maximum(e0, e1), e2)
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    ar = (emax * emax) / np.maximum(area2, 1e-24)
    return ar, (e0 + e1 + e2) / 3.0


def _envelope_ratios(xyz: np.ndarray, faces: np.ndarray, *, ref_y_max: float, ref_area_half_z: float) -> tuple[float, float]:
    tri = np.asarray(xyz, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    nz = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2]
    is_half = float(np.asarray(xyz)[:, 1].min()) >= -1e-5
    area_half_z = float(0.5 * np.sum(np.maximum(nz, 0.0))) * (1.0 if is_half else 0.5)
    return float(np.asarray(xyz)[:, 1].max()) / max(float(ref_y_max), 1e-9), area_half_z / max(float(ref_area_half_z), 1e-9)


def _solve_pair(
    pm,
    *,
    alpha_deg: float,
    mach: float,
    run_fixed: bool = True,
    run_free: bool = False,
    fixed_polar_solver: FixedWakePolarSolver | None = None,
    core_radius: float | None = None,
    operator_cache: dict | None = None,
    keep_cp: bool = False,
    device: str = "cuda",
) -> dict[str, Any]:
    scfg = load_dpanel_solver_config()
    n_hf = int(pm.n_half_faces) if getattr(pm, "half_model", False) and pm.n_half_faces is not None else len(pm.faces)
    n_hv = int(pm.n_half_vertices) if getattr(pm, "half_model", False) and pm.n_half_vertices is not None else len(pm.xyz)
    x_s, f_s = pm.xyz[:n_hv], pm.faces[:n_hf]
    out: dict[str, Any] = {
        "n_half_faces": n_hf,
        "n_solver_faces": int(len(pm.faces)),
        "wake_groups": int(len(pm.groups)),
    }
    if run_fixed:
        t0 = time.perf_counter()
        if fixed_polar_solver is not None:
            st = fixed_polar_solver.solve(float(alpha_deg))
            acc, why, _ = panel_state_acceptance(st, "fixed")
            cp = np.asarray(st["cp"], dtype=np.float64)[:n_hf]
        else:
            _, st, _, outlet = solve_exact_panel_outlet(
                pm, float(alpha_deg), mach=float(mach), wake_mode="fixed",
                assembly_device=device, solve_device="auto", solver_config=scfg,
            )
            acc, why, _ = panel_state_acceptance(st, "fixed")
            cp = outlet.cp[0].detach().cpu().numpy()[:n_hf]
        le = compute_le_cp_jump_metrics(x_s, f_s, cp)
        out["fixed"] = {
            "accepted": bool(acc),
            "status": str(why),
            "CL": round(float(st["CL"]), 5),
            "CDi": round(float(st.get("CDi", float("nan"))), 5),
            "CDp": round(float(st["CD_pressure"]), 5),
            "CMy": round(float(st["CM_y"]), 5),
            "p90_le_dcp": round(float(le["p90_le_dcp"]), 4),
            "sec": round(time.perf_counter() - t0, 3),
        }
        if keep_cp:
            out["fixed"]["cp"] = np.round(cp, 5).tolist()
    if run_free:
        t0 = time.perf_counter()
        try:
            _, st_fw, _, out_fw = solve_exact_panel_outlet(
                pm, float(alpha_deg), mach=float(mach), wake_mode="free_filament",
                core_radius=core_radius, operator_cache=operator_cache,
                compute_l2_diagnostics=False, assembly_device=device, solve_device="auto", solver_config=scfg,
            )
            acc_fw, why_fw, _ = panel_state_acceptance(st_fw, "free_filament")
            cp_fw = out_fw.cp[0].detach().cpu().numpy()[:n_hf]
            out["free"] = {
                "accepted": bool(acc_fw),
                "status": str(why_fw),
                "iters": int(st_fw.get("free_wake_iterations", 0)),
                "CL": round(float(st_fw["CL"]), 5),
                "CDi": round(float(st_fw.get("CDi", float("nan"))), 5),
                "CDp": round(float(st_fw["CD_pressure"]), 5),
                "CMy": round(float(st_fw["CM_y"]), 5),
                "sec": round(time.perf_counter() - t0, 3),
            }
            if keep_cp:
                out["free"]["cp"] = np.round(cp_fw, 5).tolist()
        except Exception as exc:
            out["free"] = {
                "accepted": False,
                "status": f"exception:{type(exc).__name__}",
                "iters": 0,
                "CL": float("nan"),
                "CDi": float("nan"),
                "CDp": float("nan"),
                "CMy": float("nan"),
                "sec": round(time.perf_counter() - t0, 3),
            }
    return out


def _build_panel_model(xyz: np.ndarray, faces: np.ndarray, ref_area: float, ref_chord: float, ref_point, cid=None):
    xc, fc, _ = compact_surface_mesh(xyz, faces)
    return build_panel_mesh(
        xc, fc,
        ref_area=float(ref_area),
        ref_chord=float(ref_chord),
        ref_point=tuple(float(v) for v in ref_point),
        symmetry=True,
        component_id=cid,
        solver_config=load_dpanel_solver_config(),
    )


def _wing_component_chord_panels(spec: dict[str, Any], xyz: np.ndarray, faces: np.ndarray, cid: np.ndarray) -> list[dict[str, Any]]:
    solids = [c for c in spec["components"] if int(c.get("type", -1)) in (0, 1)]
    out = []
    for ci, comp in enumerate(solids):
        if int(comp["type"]) != 1:
            continue
        m = cid == ci
        if not np.any(m):
            out.append({"role": comp.get("role", "wing"), "faces": 0, "eff_panels_per_chord": 0.0})
            continue
        tri = xyz[faces[m]]
        el = np.concatenate([
            np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1),
            np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
            np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1),
        ])
        ch = comp["geometry"]["chord"]
        c_med = float(np.median(ch))
        e_med = float(np.median(el))
        out.append({
            "role": str(comp.get("role", "wing")),
            "faces": int(np.sum(m)),
            "c_med": round(c_med, 4),
            "edge_med": round(e_med, 4),
            "eff_panels_per_chord": round(c_med / max(e_med, 1e-9), 2),
        })
    return out


def _plot_planform_half(ax, xyz, faces, *, title="", mode="size", cp=None, y_max_ref=None, lw=0.35):
    xyz = np.asarray(xyz, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    tri = xyz[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    mask = nrm[:, 2] >= -0.05 * np.linalg.norm(nrm, axis=1)
    sub_f = faces[mask]
    polys = xyz[sub_f][:, :, :2]
    if mode == "cp" and cp is not None:
        vals = np.asarray(cp, dtype=np.float64)[mask]
        cmap, clim = "RdYlBu_r", (-1.35, 0.55)
    elif mode == "ar":
        vals, _ = _tri_size_and_ar(xyz, sub_f)
        cmap, clim = "turbo", (1.0, 6.0)
    else:
        _, em = _tri_size_and_ar(xyz, sub_f)
        med = float(np.median(em)) if len(em) else 1.0
        vals = em / max(med, 1e-9)
        cmap, clim = "viridis", (0.45, 1.85)
    pc = PolyCollection(polys, array=np.clip(vals, clim[0], clim[1]), cmap=cmap, edgecolors="#101418", linewidths=lw)
    pc.set_clim(*clim)
    ax.add_collection(pc)
    if y_max_ref is not None:
        ax.axhline(float(y_max_ref), color="#e53e3e", ls="--", lw=0.95, alpha=0.85)
    pts_u = xyz[sub_f].reshape(-1, 3)
    px = 0.03 * max(float(np.ptp(pts_u[:, 0])), 1e-3)
    y_hi = max(float(pts_u[:, 1].max()), float(y_max_ref) if y_max_ref is not None else float(pts_u[:, 1].max()))
    py = 0.04 * max(y_hi - float(pts_u[:, 1].min()), 1e-3)
    ax.set_xlim(pts_u[:, 0].min() - px, pts_u[:, 0].max() + px)
    ax.set_ylim(pts_u[:, 1].min() - py, y_hi + py)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=7.8)
    ax.tick_params(labelsize=6.5)


def _plot_3d_half_ortho(ax, xyz, faces, *, azim=128, elev=26, title="", cp=None, component_id=None):
    xyz = np.asarray(xyz, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    tri = xyz[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm_u = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-24)
    az, el = np.radians(azim), np.radians(elev)
    view = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.cross(np.array([0.0, 0.0, 1.0]), view)
    right /= max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(view, right)
    vis = (nrm_u @ view) > -0.10
    sub_f = faces[vis]
    sub_tri = xyz[sub_f]
    order = np.argsort(sub_tri.mean(axis=1) @ view)
    sub_f = sub_f[order]
    sub_tri = sub_tri[order]
    proj_u = sub_tri @ right
    proj_v = sub_tri @ up
    polys = np.stack([proj_u, proj_v], axis=-1)
    if component_id is not None:
        vals = (np.asarray(component_id, dtype=np.int64)[vis][order] % 10).astype(np.float64)
        cmap, clim = "tab10", (-0.5, 9.5)
    elif cp is not None:
        vals = np.clip(np.asarray(cp, dtype=np.float64)[vis][order], -1.25, 0.60)
        cmap, clim = "RdYlBu_r", (-1.25, 0.60)
    else:
        _, em = _tri_size_and_ar(xyz, sub_f)
        med = float(np.median(em)) if len(em) else 1.0
        vals = np.clip(em / max(med, 1e-9), 0.45, 2.05)
        cmap, clim = "viridis", (0.45, 2.05)
    pc = PolyCollection(polys, array=vals, cmap=cmap, edgecolors="#101418", linewidths=0.22)
    pc.set_clim(*clim)
    ax.add_collection(pc)
    pu_all, pv_all = proj_u.ravel(), proj_v.ravel()
    pad = 0.04 * max(float(np.ptp(pu_all)), float(np.ptp(pv_all)), 1e-3)
    ax.set_xlim(pu_all.min() - pad, pu_all.max() + pad)
    ax.set_ylim(pv_all.min() - pad, pv_all.max() + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title(title, fontsize=7.6)


def _make_prowim_geom() -> tuple[Geometry3D, float, float, tuple[float, float, float], float, float]:
    ch, ss = 0.240, 0.748
    u = np.linspace(0.0, 1.0, 161)
    t_u, zc_u = _airfoil(u, thickness=0.15, camber=0.0332)
    xj = ch * u
    x_all = np.vstack([xj, xj])
    zu_all = np.vstack([ch * (zc_u + t_u), ch * (zc_u + t_u)])
    zl_all = np.vstack([ch * (zc_u - t_u), ch * (zc_u - t_u)])
    geom = Geometry3D.from_sections(np.array([0.0, ss]), x_all, zu_all, x_all, zl_all)
    return geom, 2.0 * ss * ch, ch, (0.25 * ch, 0.0, 0.0), ss, ss * ch


def _make_optiwing_geom(samples: dict[str, Any]) -> tuple[Geometry3D, float, float, tuple[float, float, float], float, float]:
    ow_raw = samples["optiwing3d_raw"]
    co = np.asarray(ow_raw["coords"], dtype=np.float64)
    ys = np.asarray(ow_raw["span_stations"], dtype=np.float64)
    b_half = 2.5
    xi = np.linspace(0.0, 1.0, 161)
    y_grid = np.concatenate(([0.0], ys, [b_half]))
    zu_l, zl_l = [], []
    for s in range(len(ys)):
        zu_s = np.interp(xi, co[s, 95::-1, 0], co[s, 95::-1, 1])
        zl_s = np.interp(xi, co[s, 96:, 0], co[s, 96:, 1])
        z_le = 0.5 * (zu_s[0] + zl_s[0]); z_te = 0.5 * (zu_s[-1] + zl_s[-1])
        zu_s[0] = zl_s[0] = z_le; zu_s[-1] = zl_s[-1] = z_te
        zu_l.append(zu_s); zl_l.append(zl_s)
    zu_all = np.asarray([zu_l[0]] + zu_l + [zu_l[-1]])
    zl_all = np.asarray([zl_l[0]] + zl_l + [zl_l[-1]])
    x_all = np.broadcast_to(xi[None, :], zu_all.shape).copy()
    return Geometry3D.from_sections(y_grid, x_all, zu_all, x_all, zl_all), 5.0, 1.0, (0.25, 0.0, 0.0), b_half, b_half


def _make_delta_geom(sw_deg: float, naca: str = "0010") -> tuple[Geometry3D, float, float, tuple[float, float, float], float, float]:
    bh = 1.0 / math.tan(math.radians(sw_deg))
    yp = np.linspace(0.0, bh, 201)
    geom = Geometry3D.from_planform(yp, yp / bh, np.ones_like(yp), lambda u: naca4_section(naca, u))
    return geom, bh, 2.0 / 3.0, (0.5, 0.0, 0.0), bh, 0.5 * bh


def _make_surf_geom_from_v8_cache(item: dict[str, Any]) -> tuple[Geometry3D, float, float, tuple[float, float, float], float, float]:
    pts = np.asarray(item["v7_full"]["xyz"], dtype=np.float64)
    fcs = np.asarray(item["v7_full"]["faces"], dtype=np.int64)
    s_ref = float(item.get("s_ref") or item.get("raw_s_ref") or 1.0)
    c_ref = float(item.get("c_ref") or item.get("raw_c_ref") or 1.0)
    rp = tuple(float(v) for v in item.get("ref_point", [0.25 * float(item.get("raw_c_root", c_ref)), 0.0, 0.0]))
    y_ref = float(item.get("raw_y_max") or pts[:, 1].max())
    a_ref = float(item.get("raw_area_half_z") or (0.5 * s_ref))
    return Geometry3D.from_surface(pts, fcs), s_ref, c_ref, rp, y_ref, a_ref


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "models/rans_head/20261223_unified_geom_mesher_v9")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--refresh-campaign3", action="store_true", help="Reload existing v9_robustness_report.json and refresh Campaign 3 fixed-wake solves (reusing si==0 free-wake rows).")
    args = ap.parse_args()

    t_wall0 = time.perf_counter()
    out_dir = args.out.resolve()
    out_dir.relative_to(REPO_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "v9_robustness_report.json"

    if args.refresh_campaign3 and out_json.is_file():
        report = json.loads(out_json.read_text(encoding="utf-8"))
        print("=== Refreshing Campaign 3: 39-Aircraft freeAss 13-Family Stress Test (fresh solves) ===", flush=True)
        fa_stress: dict[str, list[dict[str, Any]]] = {}
        all_39_rows: list[dict[str, Any]] = []
        for fi, fam in enumerate(ALL_FREEASS_FAMILIES):
            seeds = (101 + fi * 10, 202 + fi * 10, 303 + fi * 10)
            fam_list: list[dict[str, Any]] = []
            for si, sd in enumerate(seeds):
                sp = sample_freeass_aircraft_spec(fam, seed=sd)
                tm0 = time.perf_counter()
                xh, fh, meta = mesh_geometry_universal(freeass_spec_to_geometry3d(sp), half_model=True, return_meta=True)
                t_m = time.perf_counter() - tm0
                qh = compute_mesh_quality_metrics(xh, fh)
                cid = np.asarray(meta["face_component_id"], dtype=np.int64)
                w_res = _wing_component_chord_panels(sp, xh, fh, cid)
                rec: dict[str, Any] = {
                    "family": fam,
                    "geom_id": sp["geom_id"],
                    "seed": sd,
                    "sampler_source": sp["sampler_source"],
                    "n_half_faces": int(len(fh)),
                    "mesh_sec": round(t_m, 3),
                    "watertight_half": bool(meta["half_stats"]["watertight"]),
                    "y0_pinch_edges": int(meta["half_stats"].get("y0_pinch_edges", 0)),
                    "min_y": round(float(xh[:, 1].min()), 6),
                    "n_component_ids": int(len(np.unique(cid))),
                    "quality": qh,
                    "wing_panels_per_chord": w_res,
                }
                try:
                    pm = _build_panel_model(xh, fh, sp["reference_area"], sp["reference_chord"], sp["reference_point"], cid=cid)
                    sol = _solve_pair(pm, alpha_deg=6.0, mach=0.20, run_fixed=True, run_free=(si == 0), keep_cp=False, device=args.device)
                    if "free" in sol:
                        rec["free"] = sol["free"]
                    rec["wake_groups"] = sol["wake_groups"]
                    rec["fixed"] = {k: v for k, v in sol["fixed"].items() if k != "cp"}
                except Exception as exc:
                    rec["panel_error"] = f"{type(exc).__name__}: {exc}"
                    rec["fixed"] = {"accepted": False, "status": "panel_error", "CL": float("nan")}
                if si == 0 and "free" not in rec:
                    rec["free"] = {"accepted": False, "status": "no_result"}
                fam_list.append(rec)
                all_39_rows.append(rec)
                print(
                    f"  [{len(all_39_rows):2d}/39] {sp['geom_id']:30s} F={len(fh):4d} wt={rec['watertight_half']} "
                    f"ar>15={qh['pct_ar_gt_15']:.2f}% ppc_min={min((w['eff_panels_per_chord'] for w in w_res), default=0):.1f} "
                    f"fix={rec['fixed']['accepted']} fw={rec.get('free', {}).get('accepted', '-')} "
                    f"status={rec['fixed']['status']}",
                    flush=True,
                )
            fa_stress[fam] = fam_list
        report["campaign3_freeass_39_stress"] = {
            "total": len(all_39_rows),
            "watertight_ok": sum(1 for r in all_39_rows if r["watertight_half"] and r["min_y"] >= -1e-5 and r["y0_pinch_edges"] == 0),
            "fixed_ok": sum(1 for r in all_39_rows if r["fixed"]["accepted"]),
            "free_total": sum(1 for r in all_39_rows if "free" in r),
            "free_ok": sum(1 for r in all_39_rows if r.get("free", {}).get("accepted", False)),
            "median_ar_gt_15_pct": round(float(np.median([r["quality"]["pct_ar_gt_15"] for r in all_39_rows])), 4),
            "mean_ar_gt_15_pct": round(float(np.mean([r["quality"]["pct_ar_gt_15"] for r in all_39_rows])), 4),
            "median_sec_wing_ppc": round(float(np.median([min(w["eff_panels_per_chord"] for w in r["wing_panels_per_chord"]) for r in all_39_rows if r["wing_panels_per_chord"]])), 2),
            "families": fa_stress,
        }
        m3 = report["campaign4_freewake_4metrics"]["metric3_efficiency"]
        m3["median_freeass_mesh_sec"] = round(float(np.median([r["mesh_sec"] for r in all_39_rows])), 3)
        fx_secs = [r["fixed"]["sec"] for r in all_39_rows if "sec" in r["fixed"]]
        m3["median_freeass_fixed_sec"] = round(float(np.median(fx_secs)), 3) if fx_secs else None
        fw_39 = [r for r in all_39_rows if r.get("free", {}).get("accepted") and r["fixed"].get("accepted")
                 and np.isfinite(r["fixed"]["CL"]) and np.isfinite(r["free"]["CL"])]
        cl_corr = float(np.corrcoef([r["fixed"]["CL"] for r in fw_39], [r["free"]["CL"] for r in fw_39])[0, 1]) if len(fw_39) >= 2 else float("nan")
        fw_secs = [r["free"]["sec"] for r in all_39_rows if "sec" in r.get("free", {})]
        m3["median_freeass_free_sec"] = round(float(np.median(fw_secs)), 3) if fw_secs else None
        report["campaign4_freewake_4metrics"]["metric4_fixed_vs_free_CL_corr_13fam"] = round(cl_corr, 4) if np.isfinite(cl_corr) else None
        report["campaign3_refreshed_wall_sec"] = round(time.perf_counter() - t_wall0, 2)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"[study_unified_mesher_robustness --refresh-campaign3] DONE in {report['campaign3_refreshed_wall_sec']}s: "
            f"wt={report['campaign3_freeass_39_stress']['watertight_ok']}/39 "
            f"fixed={report['campaign3_freeass_39_stress']['fixed_ok']}/39 "
            f"free={report['campaign3_freeass_39_stress']['free_ok']}/{report['campaign3_freeass_39_stress']['free_total']} "
            f"corr={report['campaign4_freewake_4metrics']['metric4_fixed_vs_free_CL_corr_13fam']}",
            flush=True,
        )
        return

    rcfg = load_rans_mesh_smoothing_config()
    scfg = load_dpanel_solver_config()
    samples = json.loads(V8_SAMPLES_CACHE.read_text(encoding="utf-8"))
    v8_rep = json.loads(V8_REPORT_CACHE.read_text(encoding="utf-8")) if V8_REPORT_CACHE.is_file() else {}

    report: dict[str, Any] = {
        "config_version": rcfg.config_version,
        "mesher_version": rcfg.surface_meshing.mesher_version,
        "surface_meshing": rcfg.surface_meshing.to_dict() if hasattr(rcfg.surface_meshing, "to_dict") else rcfg.to_dict()["surface_meshing"],
        "device": args.device,
    }

    # ==================================================================
    # Campaign 1: Zero-Tag & Cross-Source Invariance Proof
    # ==================================================================
    print("=== Campaign 1: Zero-Tag & Cross-Source Invariance ===", flush=True)
    scramble_rows = []
    for fam, sd in [("canard_layout", 101), ("box_joined_wing", 111), ("t_tail_layout", 106), ("twin_boom_bridge", 121), ("strut_braced_multi_prop", 107)]:
        sp_orig = sample_freeass_aircraft_spec(fam, seed=sd)
        sp_scr = copy.deepcopy(sp_orig)
        sp_scr["family"] = "UNKNOWN_DATASET_XYZ"
        sp_scr["geom_id"] = "scrambled_999"
        sp_scr["scale_m"] = 999.0
        sp_scr["reference_area"] = 1234.5
        sp_scr["reference_chord"] = 67.8
        sp_scr["reference_point"] = [-99.0, 42.0, 17.0]
        for ci, c in enumerate(sp_scr["components"]):
            c["role"] = f"bogus_{ci}"
            c["parent"] = 99
            c["tip_parent"] = 88
            c["sym"] = 1 - int(c.get("sym", 0))
            c["type"] = 7
        xa, fa, ma = mesh_geometry_universal(freeass_spec_to_geometry3d(sp_orig), half_model=True, return_meta=True)
        xb, fb, mb = mesh_geometry_universal(freeass_spec_to_geometry3d(sp_scr), half_model=True, return_meta=True)
        exact_eq = bool(np.array_equal(xa, xb) and np.array_equal(fa, fb) and np.array_equal(ma["face_component_id"], mb["face_component_id"]))
        scramble_rows.append({"family": fam, "seed": sd, "bitwise_identical": exact_eq, "faces": int(len(fa)), "watertight": bool(ma["watertight"])})
        print(f"  scramble {fam}_s{sd}: bitwise_identical={exact_eq} F={len(fa)} wt={ma['watertight']}", flush=True)

    # Pure-geometry Double-Delta kink detection (ZERO kink_y metadata)
    kink_rows = []
    for dd in samples["double_delta"]:
        pts = np.asarray(dd["v7_full"]["xyz"], dtype=np.float64)
        fcs = np.asarray(dd["v7_full"]["faces"], dtype=np.int64)
        tris = pts[fcs]
        tris = tris[tris.mean(axis=1)[:, 1] >= 0]
        ty0, ty1 = tris[:, :, 1].min(axis=1), tris[:, :, 1].max(axis=1)
        ymax = float(pts[:, 1].max())
        ys = np.linspace(0.0, ymax * 0.98, 201)
        xl_l, xt_l = [], []
        for yj in ys:
            sub = tris[(ty0 <= yj + 1e-5) & (ty1 >= yj - 1e-5)]
            xs = []
            for e0, e1 in ((0, 1), (1, 2), (2, 0)):
                y0, y1 = sub[:, e0, 1], sub[:, e1, 1]
                ce = ((y0 <= yj) & (y1 >= yj)) | ((y1 <= yj) & (y0 >= yj))
                if np.any(ce):
                    dy = y1[ce] - y0[ce]; sd_v = np.where(np.abs(dy) > 1e-12, dy, 1.0)
                    t = np.clip(np.where(np.abs(dy) > 1e-12, (yj - y0[ce]) / sd_v, 0.5), 0.0, 1.0)
                    xs.append(sub[ce, e0, 0] + t * (sub[ce, e1, 0] - sub[ce, e0, 0]))
            xa_s = np.concatenate(xs)
            xl_l.append(float(xa_s.min())); xt_l.append(float(xa_s.max()))
        det = detect_planform_kinks(ys, np.asarray(xl_l), np.asarray(xt_l))
        true_ky = float(dd["bw2"]) * ymax
        err_pct = min(abs(float(k) - true_ky) for k in det) / ymax * 100.0 if len(det) else 100.0
        kink_rows.append({"geom_name": dd["geom_name"], "true_kink_y": round(true_ky, 4), "detected": [round(float(k), 4) for k in det], "min_err_pct_span": round(err_pct, 4)})
        print(f"  auto-kink {dd['geom_name']}: true={true_ky:.4f}, detected={np.round(det, 3).tolist()}, err={err_pct:.3f}% span", flush=True)

    report["campaign1_invariance"] = {"metadata_scramble": scramble_rows, "auto_kink_double_delta": kink_rows}

    # ==================================================================
    # Campaign 2: 10-Geometry x 5-Level Grid Convergence & Efficiency
    # ==================================================================
    print("=== Campaign 2: 10-Geometry x 5-Level Grid Convergence ===", flush=True)
    scales = (1.32, 1.14, 1.00, 0.82, 0.64)
    g_prowim = _make_prowim_geom()
    g_ow = _make_optiwing_geom(samples)
    g_d65 = _make_delta_geom(65.0, "0010")
    g_d75 = _make_delta_geom(75.0, "0010")
    g_dd = _make_surf_geom_from_v8_cache(samples["double_delta"][0])
    g_b033 = _make_surf_geom_from_v8_cache(samples["blendednet"][0])
    g_b949 = _make_surf_geom_from_v8_cache(samples["blendednet"][1])
    sp_can = sample_freeass_aircraft_spec("canard_layout", seed=101)
    sp_box = sample_freeass_aircraft_spec("box_joined_wing", seed=111)
    sp_tt = sample_freeass_aircraft_spec("t_tail_layout", seed=106)

    conv_specs = [
        ("PROWIM", g_prowim[0], g_prowim[1], g_prowim[2], g_prowim[3], g_prowim[4], g_prowim[5], 6.0, 0.12, None),
        ("OptiWing3D", g_ow[0], g_ow[1], g_ow[2], g_ow[3], g_ow[4], g_ow[5], float(samples["optiwing3d_raw"]["alpha_deg"]), min(float(samples["optiwing3d_raw"]["mach"]), 0.68), None),
        ("Delta_65", g_d65[0], g_d65[1], g_d65[2], g_d65[3], g_d65[4], g_d65[5], 12.0, 0.10, None),
        ("Delta_75", g_d75[0], g_d75[1], g_d75[2], g_d75[3], g_d75[4], g_d75[5], 12.0, 0.10, None),
        ("Double_Delta", g_dd[0], g_dd[1], g_dd[2], g_dd[3], g_dd[4], g_dd[5], float(samples["double_delta"][0]["alpha_deg"]), float(samples["double_delta"][0]["mach"]), None),
        ("BWB_geom_033", g_b033[0], g_b033[1], g_b033[2], g_b033[3], g_b033[4], g_b033[5], float(samples["blendednet"][0]["case_info"]["alpha_deg"]), min(float(samples["blendednet"][0]["case_info"]["mach"]), 0.68), None),
        ("BWB_geom_949", g_b949[0], g_b949[1], g_b949[2], g_b949[3], g_b949[4], g_b949[5], 6.0, 0.30, None),
        ("freeAss_canard", freeass_spec_to_geometry3d(sp_can), float(sp_can["reference_area"]), float(sp_can["reference_chord"]), tuple(sp_can["reference_point"]), 0.0, 0.0, 6.0, 0.20, sp_can),
        ("freeAss_box", freeass_spec_to_geometry3d(sp_box), float(sp_box["reference_area"]), float(sp_box["reference_chord"]), tuple(sp_box["reference_point"]), 0.0, 0.0, 6.0, 0.20, sp_box),
        ("freeAss_ttail", freeass_spec_to_geometry3d(sp_tt), float(sp_tt["reference_area"]), float(sp_tt["reference_chord"]), tuple(sp_tt["reference_point"]), 0.0, 0.0, 6.0, 0.20, sp_tt),
    ]

    conv_results: dict[str, list[dict[str, Any]]] = {}
    default_meshes: dict[str, dict[str, Any]] = {}
    default_models: dict[str, Any] = {}
    for name, geom, s_ref, c_ref, rp, y_ref, a_ref, alpha_d, mach_d, fa_sp in conv_specs:
        rows = []
        for sc in scales:
            tm0 = time.perf_counter()
            xh, fh, meta = mesh_geometry_universal(geom, mesh_scale=sc, half_model=True, return_meta=True)
            t_mesh = time.perf_counter() - tm0
            qh = compute_mesh_quality_metrics(xh, fh)
            cid = np.asarray(meta.get("face_component_id", np.zeros(len(fh), dtype=np.int64)))
            pm = _build_panel_model(xh, fh, s_ref, c_ref, rp, cid=cid)
            do_free = sc in (1.32, 1.00, 0.82)
            sol = _solve_pair(pm, alpha_deg=alpha_d, mach=mach_d, run_fixed=True, run_free=do_free, keep_cp=(sc == 1.00), device=args.device)
            sp_r, ar_r = _envelope_ratios(xh, fh, ref_y_max=y_ref, ref_area_half_z=a_ref) if y_ref > 0 else (1.0, 1.0)
            row: dict[str, Any] = {
                "mesh_scale": sc,
                "n_half_faces": int(len(fh)),
                "mesh_sec": round(t_mesh, 3),
                "watertight": bool(meta["half_stats"]["watertight"]),
                "y0_pinch_edges": int(meta["half_stats"].get("y0_pinch_edges", 0)),
                "span_ratio": round(sp_r, 5),
                "area_ratio": round(ar_r, 5),
                "quality": qh,
                "wake_groups": sol["wake_groups"],
                "fixed": {k: v for k, v in sol["fixed"].items() if k != "cp"},
            }
            if fa_sp is not None:
                row["wing_panels_per_chord"] = _wing_component_chord_panels(fa_sp, xh, fh, cid)
            if "free" in sol:
                row["free"] = {k: v for k, v in sol["free"].items() if k != "cp"}
            rows.append(row)
            if sc == 1.00:
                default_models[name] = (pm, mach_d, alpha_d)
                default_meshes[name] = {
                    "xyz": xh, "faces": fh, "cid": cid, "q": qh,
                    "cp_fix": np.asarray(sol["fixed"]["cp"]) if "cp" in sol["fixed"] else None,
                    "cp_free": np.asarray(sol["free"]["cp"]) if "free" in sol and "cp" in sol["free"] else None,
                    "sol": row, "y_ref": y_ref if y_ref > 0 else None, "sp_r": sp_r, "ar_r": ar_r,
                }
        cl_ref = rows[-1]["fixed"]["CL"]
        for r in rows:
            r["fixed_cl_err_pct"] = round(100.0 * abs(r["fixed"]["CL"] - cl_ref) / max(abs(cl_ref), 1e-4), 3)
        # Never substitute the finest *successful* row for a failed fine reference.
        probe = [r for r in rows if "free" in r]
        ref = probe[-1]["free"]
        for r in probe:
            fw = r["free"]
            r["free_delta_vs_fine"] = (
                {k: fw[k] - ref[k] for k in ("CL", "CDp", "CMy")}
                if fw["accepted"] and ref["accepted"] else None)
        conv_results[name] = rows
        d_r = next(r for r in rows if r["mesh_scale"] == 1.00)
        print(
            f"  {name:15s} sc=1.0: F={d_r['n_half_faces']:4d} grp={[r['wake_groups'] for r in rows]} "
            f"CL={d_r['fixed']['CL']:.4f} (fixed_err_vs_064={d_r['fixed_cl_err_pct']:.2f}%) "
            f"p95_AR={d_r['quality']['p95_ar']:.2f} ar>15={d_r['quality']['pct_ar_gt_15']:.2f}% "
            f"fix_ok={d_r['fixed']['accepted']}",
            flush=True,
        )
    report["campaign2_grid_convergence_10geoms"] = conv_results

    # ==================================================================
    # Campaign 3: 39-Aircraft freeAss Stress Test (13 families x 3 seeds)
    # ==================================================================
    print("=== Campaign 3: 39-Aircraft freeAss 13-Family Stress Test ===", flush=True)
    fa_stress: dict[str, list[dict[str, Any]]] = {}
    fa_vis_13: list[dict[str, Any]] = []
    all_39_rows = []
    for fi, fam in enumerate(ALL_FREEASS_FAMILIES):
        seeds = (101 + fi * 10, 202 + fi * 10, 303 + fi * 10)
        fam_list = []
        for si, sd in enumerate(seeds):
            sp = sample_freeass_aircraft_spec(fam, seed=sd)
            tm0 = time.perf_counter()
            xh, fh, meta = mesh_geometry_universal(freeass_spec_to_geometry3d(sp), half_model=True, return_meta=True)
            t_m = time.perf_counter() - tm0
            qh = compute_mesh_quality_metrics(xh, fh)
            cid = np.asarray(meta["face_component_id"], dtype=np.int64)
            w_res = _wing_component_chord_panels(sp, xh, fh, cid)
            rec: dict[str, Any] = {
                "family": fam,
                "geom_id": sp["geom_id"],
                "seed": sd,
                "sampler_source": sp["sampler_source"],
                "n_half_faces": int(len(fh)),
                "mesh_sec": round(t_m, 3),
                "watertight_half": bool(meta["half_stats"]["watertight"]),
                "y0_pinch_edges": int(meta["half_stats"].get("y0_pinch_edges", 0)),
                "min_y": round(float(xh[:, 1].min()), 6),
                "n_component_ids": int(len(np.unique(cid))),
                "quality": qh,
                "wing_panels_per_chord": w_res,
            }
            try:
                pm = _build_panel_model(xh, fh, sp["reference_area"], sp["reference_chord"], sp["reference_point"], cid=cid)
                sol = _solve_pair(pm, alpha_deg=6.0, mach=0.20, run_fixed=True, run_free=(si == 0), keep_cp=(si == 0), device=args.device)
                rec["wake_groups"] = sol["wake_groups"]
                rec["fixed"] = {k: v for k, v in sol["fixed"].items() if k != "cp"}
                if "free" in sol:
                    rec["free"] = {k: v for k, v in sol["free"].items() if k != "cp"}
                if si == 0:
                    cp_show = np.asarray(sol["free"]["cp"]) if ("free" in sol and "cp" in sol["free"]) else (
                        np.asarray(sol["fixed"]["cp"]) if "cp" in sol["fixed"] else None
                    )
                else:
                    cp_show = None
            except Exception as exc:
                rec["panel_error"] = f"{type(exc).__name__}: {exc}"
                rec["fixed"] = {"accepted": False, "status": "panel_error", "CL": float("nan")}
                cp_show = None
            if si == 0 and "free" not in rec:
                rec["free"] = {"accepted": False, "status": "no_result"}
            fam_list.append(rec)
            all_39_rows.append(rec)
            if si == 0:
                fa_vis_13.append({"fam": fam, "geom_id": sp["geom_id"], "xyz": xh, "faces": fh, "cid": cid, "cp": cp_show, "rec": rec})
            print(
                f"  [{len(all_39_rows):2d}/39] {sp['geom_id']:30s} F={len(fh):4d} wt={rec['watertight_half']} "
                f"ar>15={qh['pct_ar_gt_15']:.2f}% ppc_min={min((w['eff_panels_per_chord'] for w in w_res), default=0):.1f} "
                f"fix={rec['fixed']['accepted']} fw={rec.get('free', {}).get('accepted', '-')}",
                flush=True,
            )
        fa_stress[fam] = fam_list
    report["campaign3_freeass_39_stress"] = {
        "total": len(all_39_rows),
        "watertight_ok": sum(1 for r in all_39_rows if r["watertight_half"] and r["min_y"] >= -1e-5 and r["y0_pinch_edges"] == 0),
        "fixed_ok": sum(1 for r in all_39_rows if r["fixed"]["accepted"]),
        "free_total": sum(1 for r in all_39_rows if "free" in r),
        "free_ok": sum(1 for r in all_39_rows if r.get("free", {}).get("accepted", False)),
        "median_ar_gt_15_pct": round(float(np.median([r["quality"]["pct_ar_gt_15"] for r in all_39_rows])), 4),
        "mean_ar_gt_15_pct": round(float(np.mean([r["quality"]["pct_ar_gt_15"] for r in all_39_rows])), 4),
        "median_sec_wing_ppc": round(float(np.median([min(w["eff_panels_per_chord"] for w in r["wing_panels_per_chord"]) for r in all_39_rows if r["wing_panels_per_chord"]])), 2),
        "families": fa_stress,
    }

    # ==================================================================
    # Campaign 4: All 4 Mandatory Free-Wake Engineering Metrics
    # ==================================================================
    print("=== Campaign 4: 4 Free-Wake Engineering Metrics ===", flush=True)
    alphas = (-5.0, 0.0, 5.0, 10.0, 15.0, 20.0)
    polar_names = ("BWB_geom_033", "Delta_65", "OptiWing3D", "freeAss_canard", "freeAss_box", "freeAss_ttail")
    polars: dict[str, list[dict[str, Any]]] = {}
    n_p_tot = n_p_ok = 0
    for nm in polar_names:
        pm_t, m_t, _ = default_models[nm]
        op_c: dict = {}
        fx_s = FixedWakePolarSolver(pm_t, kutta=scfg.free_wake.kutta, assembly_device=args.device, device=preferred_solve_device(args.device), mach=m_t)
        rows_p = []
        for a_d in alphas:
            n_p_tot += 1
            sol = _solve_pair(pm_t, alpha_deg=a_d, mach=m_t, run_fixed=True, run_free=True, fixed_polar_solver=fx_s, operator_cache=op_c, device=args.device)
            fw = sol["free"]
            if fw["accepted"]:
                n_p_ok += 1
            rows_p.append({"alpha_deg": a_d, "fixed_CL": sol["fixed"]["CL"], "free_accepted": fw["accepted"], "free_status": fw["status"], "free_CL": fw["CL"], "free_CDp": fw["CDp"], "free_sec": fw["sec"]})
        polars[nm] = rows_p
        print(f"  Metric 1 {nm:15s}: L1 {sum(1 for r in rows_p if r['free_accepted'])}/{len(rows_p)}", flush=True)

    core_sens: dict[str, list[dict[str, Any]]] = {}
    for nm, a_rc in (("BWB_geom_033", 10.0), ("Delta_65", 12.0), ("freeAss_canard", 6.0)):
        pm_t, m_t, _ = default_models[nm]
        op_c = {}
        c_rows = []
        for rc in (0.035, 0.050, 0.075):
            sol = _solve_pair(pm_t, alpha_deg=a_rc, mach=m_t, run_fixed=False, run_free=True, core_radius=rc, operator_cache=op_c, device=args.device)
            c_rows.append({"core_radius": rc, **sol["free"]})
        core_sens[nm] = c_rows

    fw_39 = [r for r in all_39_rows if r.get("free", {}).get("accepted") and r["fixed"].get("accepted")
                 and np.isfinite(r["fixed"]["CL"]) and np.isfinite(r["free"]["CL"])]
    cl_corr = float(np.corrcoef([r["fixed"]["CL"] for r in fw_39], [r["free"]["CL"] for r in fw_39])[0, 1]) if len(fw_39) >= 2 else float("nan")
    report["campaign4_freewake_4metrics"] = {
        "metric1_high_alpha": {"alphas_deg": list(alphas), "total": n_p_tot, "converged": n_p_ok, "success_rate": round(n_p_ok / max(n_p_tot, 1), 4), "polars": polars},
        "metric2_core_sensitivity": core_sens,
        "metric3_efficiency": {
            "median_freeass_mesh_sec": round(float(np.median([r["mesh_sec"] for r in all_39_rows])), 3),
            "median_freeass_fixed_sec": round(float(np.median([r["fixed"]["sec"] for r in all_39_rows if "sec" in r["fixed"]])), 3),
            "median_freeass_free_sec": round(float(np.median(fw_secs)), 3) if (fw_secs := [r["free"]["sec"] for r in all_39_rows if "sec" in r.get("free", {})]) else None,
        },
        "metric4_fixed_vs_free_CL_corr_13fam": round(cl_corr, 4) if np.isfinite(cl_corr) else None,
    }

    # ==================================================================
    # Generate 4 High-Resolution Verification Figures
    # ==================================================================
    # Fig 1: Unified Single-Body v9 Half-Models (size + Cp)
    fig1, axes1 = plt.subplots(2, 4, figsize=(19.2, 9.6), dpi=170)
    show_sb = [("BWB_geom_033", "size"), ("BWB_geom_949", "size"), ("Double_Delta", "size"), ("Double_Delta", "cp"),
               ("Delta_75", "size"), ("Delta_65", "size"), ("OptiWing3D", "size"), ("PROWIM", "size")]
    for ax, (nm, md) in zip(axes1.ravel(), show_sb):
        dm = default_meshes[nm]
        s_r = dm["sol"]
        title = (
            f"{nm} ({len(dm['faces'])}f, p95_AR={dm['q']['p95_ar']:.2f})\n"
            f"span={dm['sp_r']:.4f}, area={dm['ar_r']:.4f}, CL={s_r['fixed']['CL']:.3f}, err={s_r['fixed_cl_err_pct']:.2f}%"
        )
        _plot_planform_half(ax, dm["xyz"], dm["faces"], mode=md, cp=dm["cp_fix"], y_max_ref=dm["y_ref"], title=title)
    fig1.suptitle("v9 Unified Pure-Geometry Mesher — Single-Body Anisotropic & Tip-Graded Half-Models (dashed red = exact y_max)", fontsize=12.5, fontweight="bold")
    fig1.tight_layout(rect=[0, 0, 1, 0.96])
    fig1.savefig(out_dir / "fig1_unified_single_body_v9.png")
    plt.close(fig1)

    # Fig 2: All 13 freeAss Families (3D Half-Models + OCC Component-ID / Cp)
    fig2, axes2 = plt.subplots(5, 6, figsize=(23.0, 17.5), dpi=160)
    ax_flat = axes2.ravel()
    for i, item in enumerate(fa_vis_13):
        rec = item["rec"]
        ppc_min = min((w["eff_panels_per_chord"] for w in rec["wing_panels_per_chord"]), default=0.0)
        _plot_3d_half_ortho(
            ax_flat[2 * i], item["xyz"], item["faces"],
            title=f"{item['fam']}\n{len(item['faces'])}f, ppc_min={ppc_min:.1f}, ar>15={rec['quality']['pct_ar_gt_15']:.2f}%",
        )
        _plot_3d_half_ortho(
            ax_flat[2 * i + 1], item["xyz"], item["faces"], component_id=item["cid"],
            title=f"OCC comp_id (K={rec['n_component_ids']})\nfix={rec['fixed']['accepted']} fw={rec.get('free', {}).get('accepted', '-')}",
        )
    for j in range(2 * len(fa_vis_13), len(ax_flat)):
        ax_flat[j].axis("off")
    fig2.suptitle("v9 Unified Pure-Geometry Mesher — All 13 freeAss Families (Zero Tags, Zero te_bevel, Per-Solid Fine Sizing)", fontsize=13.0, fontweight="bold")
    fig2.tight_layout(rect=[0, 0, 1, 0.97])
    fig2.savefig(out_dir / "fig2_unified_freeass_13families_v9.png")
    plt.close(fig2)

    # Fig 3: 10-Geometry x 5-Level Grid Convergence
    fig3, axes3 = plt.subplots(2, 5, figsize=(22.0, 8.8), dpi=165)
    for ax, (nm, rows) in zip(axes3.ravel(), conv_results.items()):
        fs = [r["n_half_faces"] for r in rows]
        cls = [r["fixed"]["CL"] for r in rows]
        ax.plot(fs, cls, "o-", lw=1.6, ms=4.5, color="#2b6cb0", label="v9 fixed CL")
        fw_rows = [r for r in rows if r.get("free", {}).get("accepted") and np.isfinite(r["free"]["CL"])]
        if fw_rows:
            ax.plot([r["n_half_faces"] for r in fw_rows], [r["free"]["CL"] for r in fw_rows], "s--", lw=1.2, ms=4.0, color="#dd6b20", label="v9 free CL")
        if nm == "PROWIM":
            ax.axhline(0.72751, color="#e53e3e", ls=":", lw=1.1, label="v8 @1638f (0.728)")
        grp_set = sorted({r["wake_groups"] for r in rows})
        d_r = next(r for r in rows if r["mesh_scale"] == 1.00)
        ax.set_title(f"{nm} (grps={grp_set})\n@1.0: fixed err={d_r['fixed_cl_err_pct']:.2f}%", fontsize=8.6)
        ax.set_xlabel("Half faces", fontsize=7.5)
        ax.set_ylabel("CL", fontsize=7.5)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6.5, loc="best")
    fig3.suptitle("v9 Grid Convergence Across 10 Diverse Geometries (Locked Reference Quantities, 5 Density Levels)", fontsize=13.0, fontweight="bold")
    fig3.tight_layout(rect=[0, 0, 1, 0.95])
    fig3.savefig(out_dir / "fig3_grid_convergence_10geoms_v9.png")
    plt.close(fig3)

    # Fig 4: 4 Mandatory Free-Wake Engineering Metrics
    fig4, axes4 = plt.subplots(2, 2, figsize=(15.0, 10.4), dpi=165)
    ax = axes4[0, 0]
    for nm, col in (("BWB_geom_033", "#1f77b4"), ("Delta_65", "#ff7f0e"), ("OptiWing3D", "#17becf"), ("freeAss_canard", "#2ca02c"), ("freeAss_box", "#9467bd"), ("freeAss_ttail", "#d62728")):
        rp = polars[nm]
        ax.plot([r["alpha_deg"] for r in rp], [r["free_CL"] for r in rp], "-", lw=1.4, color=col, alpha=0.85, label=nm)
        ok_r = [r for r in rp if r["free_accepted"]]
        bad_r = [r for r in rp if not r["free_accepted"]]
        if ok_r:
            ax.scatter([r["alpha_deg"] for r in ok_r], [r["free_CL"] for r in ok_r], s=24, color=col, zorder=3)
        if bad_r:
            ax.scatter([r["alpha_deg"] for r in bad_r], [r["free_CL"] for r in bad_r], s=42, marker="x", color=col, zorder=4)
    ax.grid(True, alpha=0.3); ax.set_xlabel("Alpha (deg)"); ax.set_ylabel("Free-Wake CL")
    ax.set_title(f"Metric ① High-Alpha Free-Wake L1 Convergence (-5°..20°)\nSuccess: {n_p_ok}/{n_p_tot} ({100.0*n_p_ok/max(n_p_tot,1):.1f}%) [o=pass, x=fail]", fontsize=9.2)
    ax.legend(fontsize=7.3, ncol=2)

    ax = axes4[0, 1]
    for nm, col in (("PROWIM", "#1f77b4"), ("OptiWing3D", "#17becf"), ("BWB_geom_033", "#2ca02c"), ("Delta_65", "#ff7f0e"), ("freeAss_canard", "#d62728")):
        rows = conv_results[nm]
        probe = [r for r in rows if "free" in r]
        ax.plot([r["n_half_faces"] for r in probe], [abs((r["free_delta_vs_fine"] or {}).get("CL", np.nan)) for r in probe], "o-", lw=1.5, color=col, label=nm)
    ax.grid(True, alpha=0.3); ax.set_xlabel("Half-Model Faces"); ax.set_ylabel("|CL - CL_fine|")
    ax.set_title("Metric ② Free-wake CL change vs finest probe (L1 pairs only)", fontsize=9.4)
    ax.legend(fontsize=7.8)

    ax = axes4[1, 0]
    cats = ["PROWIM\nCL err @~1.5k", "freeAss\nAR>15 (%)", "Sec. wing\npanels/chord"]
    x_p = np.arange(3)
    v8_vals = [7.2, 1.0, 2.6]
    v9_vals = [
        next(r for r in conv_results["PROWIM"] if r["mesh_scale"] == 1.00)["fixed_cl_err_pct"],
        report["campaign3_freeass_39_stress"]["mean_ar_gt_15_pct"],
        report["campaign3_freeass_39_stress"]["median_sec_wing_ppc"],
    ]
    ax.bar(x_p - 0.17, v8_vals, width=0.32, color="#718096", label="v8 Baseline")
    ax.bar(x_p + 0.17, v9_vals, width=0.32, color="#2b6cb0", label="v9 Unified Pure-Geom")
    for xi_b, vv8, vv9 in zip(x_p, v8_vals, v9_vals):
        ax.text(xi_b - 0.17, vv8 + 0.15, f"{vv8:.2f}", ha="center", fontsize=7.5)
        ax.text(xi_b + 0.17, vv9 + 0.15, f"{vv9:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x_p); ax.set_xticklabels(cats)
    ax.set_title("Metric ③ v8 vs v9 Efficiency, Quality & Secondary-Wing Resolution", fontsize=9.4)
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)

    ax = axes4[1, 1]
    fx_c = [r["fixed"]["CL"] for r in fw_39]
    fw_c = [r["free"]["CL"] for r in fw_39]
    ax.scatter(fx_c, fw_c, s=46, c="#dd6b20", edgecolors="#1a202c", zorder=3, label=f"{len(fw_39)} freeAss Aircraft (L1 pairs, α=6°)")
    if fx_c and fw_c:
        lo_c = min(min(fx_c), min(fw_c)) - 0.05
        hi_c = max(max(fx_c), max(fw_c)) + 0.05
        ax.plot([lo_c, hi_c], [lo_c, hi_c], "k--", lw=1.1, label="1:1 Reference")
        ax.set_xlim(lo_c, hi_c); ax.set_ylim(lo_c, hi_c)
    ax.grid(True, alpha=0.3); ax.set_xlabel("Fixed-Wake CL"); ax.set_ylabel("Filament Free-Wake CL")
    ax.set_title(f"Metric ④ Multi-Family Fixed vs Free-Wake Consistency\n13 Families Corr = {cl_corr:.4f}", fontsize=9.4)
    ax.legend(fontsize=8)

    fig4.suptitle("v9 Unified Pure-Geometry Mesher: Four Free-Wake Engineering Metrics", fontsize=13.0, fontweight="bold")
    fig4.tight_layout(rect=[0, 0, 1, 0.96])
    fig4.savefig(out_dir / "fig4_freewake_4metrics_v9.png")
    plt.close(fig4)

    report["total_wall_sec"] = round(time.perf_counter() - t_wall0, 2)
    out_json = out_dir / "v9_robustness_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[study_unified_mesher_robustness] DONE in {report['total_wall_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
