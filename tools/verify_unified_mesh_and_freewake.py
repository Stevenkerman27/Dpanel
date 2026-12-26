"""Verify unified v12 single/multi-body mesh convergence and -5..20 deg free-wake robustness.

Produces a structured JSON report under ``runs/verification/`` covering:
  1. Single-body vs multi-body dimensionless load convergence at alpha=8 deg;
  2. Saved ``twin_boom_bridge_s1377907454`` + live seed regression across -5..20 deg;
  3. Batch -5..20 deg free-wake sweep across all 13 updated freeAss v9 families
     (operator_cache reused per geometry), reporting honest L1 convergence rate,
     mesh quality (median/p95/max AR, pct>15), wake z bounds, load monotonicity,
     per-angle runtime, vortex-core sensitivity, and fixed-wake trend correlation.

Usage:
    python -B -m tools.verify_unified_mesh_and_freewake --out runs/verification/unified_mesh_freewake_v12.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Any

sys.dont_write_bytecode = True

import numpy as np
import torch

from panel.mesh_quality import compute_mesh_quality_metrics
from panel.neural import (
    build_panel_mesh,
    load_dpanel_solver_config,
    load_rans_mesh_smoothing_config,
    panel_state_acceptance,
    preferred_solve_device,
    solve_exact_panel_outlet,
)
from panel.universal_mesher import Geometry3D, freeass_spec_to_geometry3d, mesh_geometry_universal
from tools.neural.external_adapters import naca4_section
from tools.neural.freeass_sampler import ALL_FREEASS_FAMILIES, sample_freeass_aircraft_spec

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ALPHAS: tuple[float, ...] = (-5.0, 0.0, 4.0, 8.0, 12.0, 16.0, 20.0)


def _rel_pct(val: float, ref: float, floor: float = 1e-4) -> float:
    return 100.0 * abs(float(val) - float(ref)) / max(abs(float(ref)), floor)


def _solve_alpha_sweep(
    cm,
    alphas: tuple[float, ...],
    *,
    scfg,
    dev: str,
    solve_dev: str,
    core_radius: float | None = None,
) -> dict[str, Any]:
    op_cache: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    t_total = 0.0
    for alpha in alphas:
        t0 = time.perf_counter()
        try:
            fcm, st, _, out = solve_exact_panel_outlet(
                cm,
                float(alpha),
                wake_mode="free_filament",
                core_radius=core_radius,
                compute_l2_diagnostics=False,
                assembly_device=dev,
                solve_device=solve_dev,
                operator_cache=op_cache,
                solver_config=scfg,
            )
            ok, status, _ = panel_state_acceptance(st, "free_filament")
            cp_ok = bool(torch.isfinite(out.cp).all().item())
            w_z_min = min((float(g.wake_xyz[:, 2].min()) for g in fcm.groups), default=0.0)
            w_z_max = max((float(g.wake_xyz[:, 2].max()) for g in fcm.groups), default=0.0)
            wall_z_min = float(fcm.xyz[:, 2].min())
            wall_z_max = float(fcm.xyz[:, 2].max())
            h_last = (st.get("history") or [{}])[-1]
            wall_corrections = [h["wall_target_correction_max"] for h in (st.get("history") or ())
                                if "wall_target_correction_max" in h]
            recovery_corrections = [h["wall_recovery_correction_max"] for h in (st.get("history") or ())
                                    if "wall_recovery_correction_max" in h and "step_rms" in h]
            failed_checks = [k for k, v in (h_last.get("engineering_checks") or {}).items() if not v]
            dt = time.perf_counter() - t0
            t_total += dt
            rows.append(
                dict(
                    alpha=float(alpha),
                    l1_converged=bool(ok and cp_ok),
                    status=str(status),
                    failed_checks=failed_checks,
                    first_wall_contact=st.get("first_wall_contact"),
                    load_window_span=h_last.get("load_window_span"),
                    wall_target_correction_peak=max(wall_corrections, default=None),
                    wall_target_correction_final=h_last.get("wall_target_correction_max"),
                    wall_recovery_correction_peak=max(recovery_corrections, default=None),
                    iterations=int(st.get("free_wake_iterations", 0)),
                    map_rms=float(h_last.get("map_rms", float("nan"))),
                    CL=float(st["CL"]),
                    CDi=float(st.get("CDi", 0.0)),
                    CD_pressure=float(st.get("CD_pressure", 0.0)),
                    CM_y=float(st.get("CM_y", 0.0)),
                    wake_z_min=w_z_min,
                    wake_z_max=w_z_max,
                    wall_z_min=wall_z_min,
                    wall_z_max=wall_z_max,
                    seconds=round(dt, 3),
                )
            )
        except Exception as exc:
            dt = time.perf_counter() - t0
            t_total += dt
            rows.append(
                dict(
                    alpha=float(alpha),
                    l1_converged=False,
                    status=f"error:{type(exc).__name__}",
                    error=str(exc),
                    seconds=round(dt, 3),
                )
            )

    # Fixed-wake trend comparison at the same angles (reusing op_cache where valid)
    fixed_cls: list[float] = []
    free_cls: list[float] = []
    fixed_rows: list[dict[str, Any]] = []
    for row in rows:
        if "CL" not in row:
            continue
        try:
            _, st_fx, _, _ = solve_exact_panel_outlet(
                cm,
                float(row["alpha"]),
                wake_mode="fixed",
                compute_l2_diagnostics=False,
                assembly_device=dev,
                solve_device=solve_dev,
                solver_config=scfg,
            )
            cl_fx = float(st_fx["CL"])
            if row["l1_converged"]:
                free_cls.append(float(row["CL"]))
                fixed_cls.append(cl_fx)
            fixed_rows.append(dict(alpha=float(row["alpha"]), CL=cl_fx, CDi=float(st_fx.get("CDi", 0.0))))
        except Exception:
            pass

    cl_corr = None
    if len(free_cls) >= 3 and np.std(free_cls) > 1e-8 and np.std(fixed_cls) > 1e-8:
        cl_corr = float(np.corrcoef(free_cls, fixed_cls)[0, 1])

    valid_cl = [r["CL"] for r in rows if r["l1_converged"]]
    monotonic = bool(len(valid_cl) >= 2 and all(b >= a - 0.02 for a, b in zip(valid_cl[:-1], valid_cl[1:])))
    n_conv = sum(1 for r in rows if r["l1_converged"])
    return dict(
        rows=rows,
        fixed_rows=fixed_rows,
        n_total=len(rows),
        n_converged=n_conv,
        cl_corr_vs_fixed=cl_corr,
        cl_monotonic=monotonic,
        seconds_total=round(t_total, 3),
    )


def _get_spec(fam: str, seed: int, specs_map: dict[str, Any] | None = None) -> dict[str, Any]:
    if specs_map is not None:
        key = f"{fam}:{int(seed)}"
        if key in specs_map:
            return specs_map[key]
    return sample_freeass_aircraft_spec(fam, seed=seed)


def run_convergence_study(scfg, dev: str, solve_dev: str, specs_map: dict[str, Any] | None = None) -> dict[str, Any]:
    results: dict[str, Any] = {}
    scales = (1.35, 1.00, 0.72, 0.52)

    # Single-body swept tapered wing (AR=7, NACA 0012)
    yp = np.linspace(0.0, 2.0, 81)
    g_swept = Geometry3D.from_planform(
        yp, 0.45 * yp, 0.45 * yp + (0.85 - 0.25 * yp), lambda u: naca4_section("0012", u)
    )
    # Single-body BWB planform
    yb = np.linspace(0.0, 2.0, 81)
    bulge = np.exp(-((yb / 0.56) ** 2))
    xl_b = 0.56 * yb - 0.36 * bulge
    ch_b = 1.0 - 0.30 * yb + 0.92 * bulge
    g_bwb = Geometry3D.from_planform(yb, xl_b, xl_b + ch_b, lambda u: naca4_section("0014", u))
    # Single-body double delta
    yd = np.linspace(0.0, 1.0, 121)
    s_in, s_out = np.tan(np.radians(65.0)), np.tan(np.radians(45.0))
    xl_d = np.where(yd <= 0.42, yd * s_in, 0.42 * s_in + (yd - 0.42) * s_out)
    xt_d = np.full_like(yd, float(xl_d[-1]) + 0.25)
    g_dd = Geometry3D.from_planform(yd, xl_d, xt_d, lambda u: naca4_section("0008", u))

    cases: list[tuple[str, Any, float, float, tuple[float, float, float], bool]] = [
        ("single_swept_tapered", g_swept, 2.40, 0.62, (0.35, 0.0, 0.0), True),
        ("single_bwb", g_bwb, 4.00, 0.95, (0.50, 0.0, 0.0), True),
        ("single_double_delta", g_dd, 1.75, 0.90, (0.90, 0.0, 0.0), True),
    ]
    for fam, sd in (
        ("pure_flying_wing", 303),
        ("flying_wing_pod", 303),
        ("canard_layout", 101),
        ("twin_boom_bridge", 202),
        ("conventional_wing_prop", 101),
    ):
        sp = _get_spec(fam, sd, specs_map)
        cases.append(
            (
                f"freeass_{fam}_s{sd}",
                freeass_spec_to_geometry3d(sp),
                float(sp["reference_area"]),
                float(sp["reference_chord"]),
                tuple(float(v) for v in sp["reference_point"]),
                False,
            )
        )

    base_tf = int(load_rans_mesh_smoothing_config().surface_meshing.base_target_faces)
    for name, geom, sref, cref, rpt, is_single in cases:
        levels: list[dict[str, Any]] = []
        for ms in scales:
            try:
                if is_single:
                    tf = int(round(base_tf / max(ms * ms, 0.09)))
                    x, f, meta = mesh_geometry_universal(geom, target_faces=tf, half_model=True, return_meta=True)
                else:
                    x, f, meta = mesh_geometry_universal(geom, mesh_scale=ms, half_model=True, return_meta=True)
                q = compute_mesh_quality_metrics(x, f)
                cm = build_panel_mesh(
                    x, f, ref_area=sref, ref_chord=cref, ref_point=rpt,
                    symmetry=True, solver_config=scfg, component_id=meta.get("face_component_id"),
                )
                _, st, _, _ = solve_exact_panel_outlet(
                    cm, 8.0, wake_mode="fixed", compute_l2_diagnostics=False,
                    assembly_device=dev, solve_device=solve_dev, solver_config=scfg,
                )
                levels.append(
                    dict(
                        mesh_scale=ms,
                        n_faces=int(len(f)),
                        watertight=bool(meta["half_stats"]["watertight"]),
                        median_ar=round(float(q["median_ar"]), 3),
                        p95_ar=round(float(q["p95_ar"]), 3),
                        max_ar=round(float(q["max_ar"]), 3),
                        pct_ar_gt_15=round(float(q["pct_ar_gt_15"]), 3),
                        CL=float(st["CL"]),
                        CDi=float(st.get("CDi", 0.0)),
                        CD_pressure=float(st.get("CD_pressure", 0.0)),
                        CM_y=float(st.get("CM_y", 0.0)),
                    )
                )
            except Exception as exc:
                levels.append(dict(mesh_scale=ms, error=f"{type(exc).__name__}: {exc}"))
        ok_lv = [lv for lv in levels if "CL" in lv]
        design_err = None
        if len(ok_lv) >= 2:
            ref = ok_lv[-1]
            des = next((lv for lv in ok_lv if abs(lv["mesh_scale"] - 1.0) < 1e-6), ok_lv[0])
            design_err = dict(
                dCL_pct=round(_rel_pct(des["CL"], ref["CL"], 0.05), 3),
                dCDi_pct=round(_rel_pct(des["CDi"], ref["CDi"], 1e-4), 3),
                dCDp_pct=round(_rel_pct(des["CD_pressure"], ref["CD_pressure"], 1e-4), 3),
                dCMy_pct=round(_rel_pct(des["CM_y"], ref["CM_y"], 1e-3), 3),
                design_faces=int(des["n_faces"]),
                ref_faces=int(ref["n_faces"]),
            )
        results[name] = dict(is_single=is_single, levels=levels, design_vs_ref=design_err)
        print(f"[conv] {name:32s} design_vs_ref={design_err}", flush=True)
    return results


def run_saved_regressions(alphas: tuple[float, ...], scfg, dev: str, solve_dev: str, specs_map: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    saved_path = ROOT / "runs" / "web" / "20261223-171144-a1dd3d" / "summary.json"
    if saved_path.is_file():
        doc = json.loads(saved_path.read_text(encoding="utf-8"))
        fld = doc["field"]
        verts = np.asarray(fld["vertices"], dtype=np.float64)
        wfaces = np.asarray(fld["faces"], dtype=np.int64)
        wall_v = verts[: int(wfaces.max()) + 1]
        cm = build_panel_mesh(
            wall_v, wfaces,
            ref_area=float(doc["reference_area"]),
            ref_chord=float(fld["chord"]),
            symmetry=True,
            solver_config=scfg,
        )
        sw = _solve_alpha_sweep(cm, alphas, scfg=scfg, dev=dev, solve_dev=solve_dev)
        sw["groups"] = len(cm.groups)
        sw["n_faces"] = int(len(wfaces))
        out["saved_twin_boom_bridge_s1377907454"] = sw
        print(
            f"[reg] saved_twin_boom_bridge_s1377907454: L1={sw['n_converged']}/{sw['n_total']} "
            f"mono={sw['cl_monotonic']} corr={sw['cl_corr_vs_fixed']}",
            flush=True,
        )

    for fam, sd in (
        ("twin_boom_bridge", 1377907454),
        ("strut_braced_multi_prop", 1038244831),
        ("twin_fuselage", 1391887001),
    ):
        try:
            sp = _get_spec(fam, sd, specs_map)
            x, f, meta = mesh_geometry_universal(freeass_spec_to_geometry3d(sp), half_model=True, return_meta=True)
            q = compute_mesh_quality_metrics(x, f)
            cm = build_panel_mesh(
                x, f,
                ref_area=float(sp["reference_area"]),
                ref_chord=float(sp["reference_chord"]),
                ref_point=tuple(float(v) for v in sp["reference_point"]),
                symmetry=True,
                solver_config=scfg,
                component_id=meta.get("face_component_id"),
            )
            sw = _solve_alpha_sweep(cm, alphas, scfg=scfg, dev=dev, solve_dev=solve_dev)
            sw["mesh_quality"] = q
            sw["watertight"] = bool(meta["half_stats"]["watertight"])
            sw["n_faces"] = int(len(f))
            sw["groups"] = len(cm.groups)
            out[f"live_{fam}_s{sd}"] = sw
            print(
                f"[reg] live_{fam}_s{sd}: faces={len(f)} p95={q['p95_ar']:.2f} max={q['max_ar']:.2f} "
                f"grps={len(cm.groups)} L1={sw['n_converged']}/{sw['n_total']} mono={sw['cl_monotonic']}",
                flush=True,
            )
        except Exception as exc:
            out[f"live_{fam}_s{sd}"] = dict(error=f"{type(exc).__name__}: {exc}")
            print(f"[reg] live_{fam}_s{sd}: ERROR {exc}", flush=True)
    return out


def _run_single_family_sweep_task(task: tuple[str, int, tuple[float, ...], dict[str, Any] | None]) -> dict[str, Any]:
    """Top-level picklable worker for one (family, seed) aircraft sweep."""
    fam, sd, alphas, sp_override = task
    scfg = load_dpanel_solver_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    solve_dev = preferred_solve_device(dev)
    rec: dict[str, Any] = dict(family=fam, seed=int(sd))
    try:
        sp = sp_override if sp_override is not None else sample_freeass_aircraft_spec(fam, seed=sd)
        t_m0 = time.perf_counter()
        x, f, meta = mesh_geometry_universal(freeass_spec_to_geometry3d(sp), half_model=True, return_meta=True)
        t_mesh = time.perf_counter() - t_m0
        q = compute_mesh_quality_metrics(x, f)
        cm = build_panel_mesh(
            x, f,
            ref_area=float(sp["reference_area"]),
            ref_chord=float(sp["reference_chord"]),
            ref_point=tuple(float(v) for v in sp["reference_point"]),
            symmetry=True,
            solver_config=scfg,
            component_id=meta.get("face_component_id"),
        )
        sw = _solve_alpha_sweep(cm, alphas, scfg=scfg, dev=dev, solve_dev=solve_dev)
        rec.update(
            dict(
                sampler_source=str(sp.get("sampler_source", "")),
                n_faces=int(len(f)),
                watertight=bool(meta["half_stats"]["watertight"]),
                groups=len(cm.groups),
                mesh_seconds=round(t_mesh, 3),
                mesh_quality=q,
                sweep=sw,
            )
        )
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def _print_sweep_rec(rec: dict[str, Any]) -> None:
    fam = rec["family"]
    sd = rec["seed"]
    if "error" in rec:
        print(f"[sweep] {fam:25s} s={sd} BUILD_FAILED: {rec['error']}", flush=True)
        return
    q = rec["mesh_quality"]
    sw = rec["sweep"]
    print(
        f"[sweep] {fam:25s} s={sd} faces={rec['n_faces']:4d} p95={q['p95_ar']:4.2f} max={q['max_ar']:5.2f} "
        f">15={q['pct_ar_gt_15']:4.2f}% grps={rec['groups']} L1={sw['n_converged']}/{sw['n_total']} "
        f"corr={sw['cl_corr_vs_fixed'] if sw['cl_corr_vs_fixed'] is not None else float('nan'):.3f} "
        f"t={sw['seconds_total']:.1f}s",
        flush=True,
    )


def run_family_sweeps(
    alphas: tuple[float, ...],
    seeds: tuple[int, ...],
    scfg,
    dev: str,
    solve_dev: str,
    specs_map: dict[str, Any] | None = None,
    families: tuple[str, ...] = ALL_FREEASS_FAMILIES,
    workers: int = 1,
    selected_cases: tuple[tuple[str, int], ...] | None = None,
) -> dict[str, Any]:
    del scfg, dev, solve_dev
    tasks = [
        (fam, int(sd), alphas, (specs_map.get(f"{fam}:{int(sd)}") if specs_map is not None else None))
        for fam, sd in (selected_cases if selected_cases is not None
                        else [(f, s) for f in families for s in seeds])
    ]
    tot_solves = len(tasks) * len(alphas)
    if workers > 1 and len(tasks) > 1:
        results_by_key: dict[tuple[str, int], dict[str, Any]] = {}
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
            fut_map = {ex.submit(_run_single_family_sweep_task, t): (t[0], t[1]) for t in tasks}
            for fut in as_completed(fut_map):
                key = fut_map[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    rec = dict(family=key[0], seed=key[1], error=f"{type(exc).__name__}: {exc}")
                results_by_key[key] = rec
                _print_sweep_rec(rec)
        cases = [results_by_key[(t[0], t[1])] for t in tasks]
    else:
        cases = []
        for t in tasks:
            rec = _run_single_family_sweep_task(t)
            _print_sweep_rec(rec)
            cases.append(rec)

    tot_conv = sum(int(c["sweep"]["n_converged"]) for c in cases if "sweep" in c)
    tot_build_fail = sum(1 for c in cases if "error" in c)

    face_counts = [c["n_faces"] for c in cases if "n_faces" in c]
    p95_vals = [c["mesh_quality"]["p95_ar"] for c in cases if "mesh_quality" in c]
    gt15_vals = [c["mesh_quality"]["pct_ar_gt_15"] for c in cases if "mesh_quality" in c]
    sec_per_aoa = [
        r["seconds"]
        for c in cases
        if "sweep" in c
        for r in c["sweep"]["rows"]
        if "seconds" in r
    ]
    by_alpha: dict[str, dict[str, Any]] = {}
    for a in alphas:
        a_rows = [
            r
            for c in cases
            if "sweep" in c
            for r in c["sweep"]["rows"]
            if abs(float(r.get("alpha", float("nan"))) - float(a)) < 1e-6
        ]
        n_a_tot = len(a_rows)
        n_a_conv = sum(1 for r in a_rows if r.get("l1_converged"))
        key = f"{float(a):g}"
        by_alpha[key] = dict(
            n_total=n_a_tot,
            n_converged=n_a_conv,
            l1_rate=(n_a_conv / n_a_tot) if n_a_tot else 0.0,
        )
    n_cl_monotonic = sum(1 for c in cases if c.get("sweep", {}).get("cl_monotonic"))
    corr_vals = [
        float(c["sweep"]["cl_corr_vs_fixed"])
        for c in cases
        if "sweep" in c and c["sweep"].get("cl_corr_vs_fixed") is not None
    ]
    return dict(
        cases=cases,
        summary=dict(
            n_aircraft=len(cases),
            n_build_failed=tot_build_fail,
            total_solves=tot_solves,
            total_l1_converged=tot_conv,
            l1_success_rate=(tot_conv / tot_solves) if tot_solves else 0.0,
            by_alpha=by_alpha,
            n_cl_monotonic=n_cl_monotonic,
            median_cl_corr_vs_fixed=float(np.median(corr_vals)) if corr_vals else None,
            min_faces=int(min(face_counts)) if face_counts else 0,
            median_faces=float(np.median(face_counts)) if face_counts else 0.0,
            max_faces=int(max(face_counts)) if face_counts else 0,
            count_faces_lt_1000=sum(1 for n in face_counts if n < 1000),
            median_p95_ar=float(np.median(p95_vals)) if p95_vals else 0.0,
            max_p95_ar=float(max(p95_vals)) if p95_vals else 0.0,
            mean_pct_ar_gt_15=float(np.mean(gt15_vals)) if gt15_vals else 0.0,
            median_seconds_per_aoa=float(np.median(sec_per_aoa)) if sec_per_aoa else 0.0,
            mean_seconds_per_aoa=float(np.mean(sec_per_aoa)) if sec_per_aoa else 0.0,
        ),
    )


def run_core_sensitivity(scfg, dev: str, solve_dev: str, specs_map: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fam, sd in (("twin_boom_bridge", 1377907454), ("canard_layout", 101)):
        sp = _get_spec(fam, sd, specs_map)
        x, f, meta = mesh_geometry_universal(freeass_spec_to_geometry3d(sp), half_model=True, return_meta=True)
        cm = build_panel_mesh(
            x, f,
            ref_area=float(sp["reference_area"]),
            ref_chord=float(sp["reference_chord"]),
            ref_point=tuple(float(v) for v in sp["reference_point"]),
            symmetry=True,
            solver_config=scfg,
            component_id=meta.get("face_component_id"),
        )
        rows = []
        for cr in (0.025, 0.035, 0.050):
            fcm, st, _, _ = solve_exact_panel_outlet(
                cm, 8.0, wake_mode="free_filament", core_radius=cr,
                compute_l2_diagnostics=False, assembly_device=dev, solve_device=solve_dev, solver_config=scfg,
            )
            ok, status, _ = panel_state_acceptance(st, "free_filament")
            rows.append(
                dict(
                    core_radius=cr,
                    l1_converged=bool(ok),
                    status=str(status),
                    CL=float(st["CL"]),
                    CDi=float(st.get("CDi", 0.0)),
                    CD_pressure=float(st.get("CD_pressure", 0.0)),
                    CM_y=float(st.get("CM_y", 0.0)),
                )
            )
        out[f"{fam}_s{sd}"] = rows
        print(f"[core] {fam}_s{sd}: {rows}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify unified v12 meshing & -5..20 deg free-wake robustness.")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "verification" / "unified_mesh_freewake_v12.json")
    parser.add_argument("--seeds", type=str, default="101,202")
    parser.add_argument("--alphas", type=str, default="-5,0,4,8,12,16,20")
    parser.add_argument("--specs-json", type=Path, default=None, help="Optional pre-exported freeAss v9 teacher specs JSON")
    parser.add_argument("--families", type=str, default="", help="Optional comma-separated subset of freeAss families")
    parser.add_argument("--case", action="append", metavar="FAMILY:SEED",
                        help="Select a specific family and seed for the sweep; repeat per case")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes for family_sweeps")
    parser.add_argument("--skip-convergence", action="store_true")
    parser.add_argument("--skip-regressions", action="store_true")
    parser.add_argument("--skip-sweeps", action="store_true")
    parser.add_argument("--skip-core", action="store_true")
    args = parser.parse_args()

    specs_map = None
    if args.specs_json is not None:
        specs_map = json.loads(args.specs_json.read_text(encoding="utf-8"))

    selected_cases = None
    if args.case:
        selected_cases = []
        for key in args.case:
            try:
                family, seed = key.split(":")
                seed = int(seed)
            except ValueError:
                parser.error(f"Expected FAMILY:SEED, got {key!r}")
            if family not in ALL_FREEASS_FAMILIES or (specs_map is not None and f"{family}:{seed}" not in specs_map):
                parser.error(f"Unknown or missing explicit case: {key}")
            if (family, seed) in selected_cases:
                parser.error(f"Duplicate explicit case: {key}")
            selected_cases.append((family, seed))
        selected_cases = tuple(selected_cases)

    if args.families.strip():
        families = tuple(s.strip() for s in args.families.split(",") if s.strip())
        unknown = [f for f in families if f not in ALL_FREEASS_FAMILIES]
        if unknown:
            parser.error(f"Unknown --families: {unknown}; allowed: {list(ALL_FREEASS_FAMILIES)}")
    else:
        families = tuple(ALL_FREEASS_FAMILIES)

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    alphas = tuple(float(a.strip()) for a in args.alphas.split(",") if a.strip())
    scfg = load_dpanel_solver_config()
    rcfg = load_rans_mesh_smoothing_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    solve_dev = preferred_solve_device(dev)

    report: dict[str, Any] = dict(
        meshing_config=rcfg.config_version,
        mesher_version=rcfg.surface_meshing.mesher_version,
        solver_config=scfg.config_version,
        wake_panels=scfg.wake_mesh.wake_panels,
        device=dev,
        solve_device=solve_dev,
        alphas=list(alphas),
        seeds=list(seeds),
        selected_cases=selected_cases,
    )
    if not args.skip_convergence:
        report["convergence_study"] = run_convergence_study(scfg, dev, solve_dev, specs_map)
    if not args.skip_regressions:
        report["saved_regressions"] = run_saved_regressions(alphas, scfg, dev, solve_dev, specs_map)
    if not args.skip_sweeps:
        report["family_sweeps"] = run_family_sweeps(
            alphas, seeds, scfg, dev, solve_dev, specs_map, families=families, workers=max(1, int(args.workers)),
            selected_cases=selected_cases,
        )
    if not args.skip_core:
        report["core_sensitivity"] = run_core_sensitivity(scfg, dev, solve_dev, specs_map)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[verify] wrote report to {args.out}", flush=True)
    if "family_sweeps" in report:
        print(json.dumps(report["family_sweeps"]["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
