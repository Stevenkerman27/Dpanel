"""Stage 2 BWB diagnostic: free-wake L1 convergence, valid-only VJP, and projection closure.

Evaluates on a multi-geometry BlendedNet subset (default 6 geometries, ~50 cases):
  1. 3-stage projection closure (case_data.dat -> direct VTK -> raw 6D projection ->
     constrained LS load-preserving projection) across Tess_W resolutions, reporting
     pressure/friction decomposition, unhit faces, dropped normal Cf, and surface dCp/dCf.
  2. Free-wake L1 convergence rate (full denominator + regime stratification + exact
     failed-check breakdown), solve latency, baseline physics accuracy, and strict
     valid-only exact VJP coverage across candidate free-wake settings.

Usage on .58 (GPU 0):
    CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=/mnt/sda/zyx/Dpanel \
        /home/ps/miniconda3/bin/python -u -m tools.neural.audit_stage2_bwb \
        --data-root /mnt/sda/zyx/Dpanel/data/blendednet/extracted \
        --work-dir /mnt/sda/zyx/Dpanel/runs/p3_stage2 \
        --max-geoms 6 --device cuda
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch

from panel.neural import compute_exact_panel_load_gradients, extract_panel_outlet_from_state
from panel.p1_filament_free_wake import solve_filament_free_wake
from tools.neural.blendednet_io import (
    DEFAULT_VSP_LIB_REMOTE,
    DEFAULT_VSP_ROOT_REMOTE,
    build_blendednet_panel_mesh,
    compute_surface_loads_np,
    export_blendednet_vsp_meshes,
    load_blendednet_cases,
    load_blendednet_geom_params,
    project_blendednet_rans_to_panel,
    read_blendednet_vtk,
)


def _err_summary(diffs: np.ndarray) -> dict[str, object]:
    # diffs: [N, 3] in (CL, CD_raw, CMy)
    if len(diffs) == 0:
        return {"n": 0}
    abs_d = np.abs(diffs) * np.array([1.0, 1e4, 1.0])
    return {
        "n": int(len(diffs)),
        "mae": [round(float(v), 5) for v in abs_d.mean(axis=0)],
        "p95": [round(float(v), 5) for v in np.percentile(abs_d, 95, axis=0)],
        "max": [round(float(v), 5) for v in abs_d.max(axis=0)],
        "cd_gt5": int((abs_d[:, 1] > 5.0).sum()),
        "cd_gt25": int((abs_d[:, 1] > 25.0).sum()),
    }


def run_projection_audit(
    cases,
    mesh_paths: dict[str, Path],
    label: str,
) -> dict[str, object]:
    geom_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    vtk_vs_tab, raw_vs_vtk, raw_vs_tab, cons_vs_vtk, cons_vs_tab = [], [], [], [], []
    raw_cdp_err, raw_cdf_err = [], []
    dcp_rms_list, dcp_max_list, dcf_rms_list, cf_norm_list = [], [], [], []
    unhit_list, area_diff_list = [], []
    alphas = []

    for c in cases:
        if c.geom_name not in geom_arrays:
            npz = np.load(mesh_paths[c.geom_name])
            xyz = np.asarray(npz["xyz"], dtype=np.float64)
            faces = np.asarray(npz["faces"], dtype=np.int64)
            tris = xyz[faces]
            centers = tris.mean(axis=1)
            cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            norm = np.linalg.norm(cross, axis=1)
            areas = 0.5 * norm
            normals = cross / np.maximum(norm[:, None], 1e-30)
            geom_arrays[c.geom_name] = (xyz, faces, centers, normals, areas)
        xyz, faces, centers, normals, areas = geom_arrays[c.geom_name]

        vtk = read_blendednet_vtk(c.vtk_path)
        tab = np.array([c.cl, c.cd, c.cmy], dtype=np.float64)
        vl = compute_surface_loads_np(
            vtk["face_centers"], vtk["face_normals"], vtk["face_areas"],
            vtk["face_cp"], vtk["face_cf"], c.alpha_deg,
        )
        v_vec = np.array([vl["CL"], vl["CD"], vl["CMy"]], dtype=np.float64)

        cp_raw, cf_raw, d_raw = project_blendednet_rans_to_panel(
            vtk, xyz, faces, preserve_loads=False, return_diagnostics=True
        )
        rl = compute_surface_loads_np(centers, normals, areas, cp_raw, cf_raw, c.alpha_deg)
        r_vec = np.array([rl["CL"], rl["CD"], rl["CMy"]], dtype=np.float64)

        cp_cons, cf_cons, d_cons = project_blendednet_rans_to_panel(
            vtk, xyz, faces, preserve_loads=True, return_diagnostics=True
        )
        cl_l = compute_surface_loads_np(centers, normals, areas, cp_cons, cf_cons, c.alpha_deg)
        c_vec = np.array([cl_l["CL"], cl_l["CD"], cl_l["CMy"]], dtype=np.float64)

        vtk_vs_tab.append(v_vec - tab)
        raw_vs_vtk.append(r_vec - v_vec)
        raw_vs_tab.append(r_vec - tab)
        cons_vs_vtk.append(c_vec - v_vec)
        cons_vs_tab.append(c_vec - tab)
        raw_cdp_err.append(abs(rl["CD_pressure"] - vl["CD_pressure"]) * 1e4)
        raw_cdf_err.append(abs(rl["CD_friction"] - vl["CD_friction"]) * 1e4)
        dcp_rms_list.append(float(d_cons["dcp_rms"]))
        dcp_max_list.append(float(d_cons["dcp_max"]))
        dcf_rms_list.append(float(d_cons["dcf_rms"]))
        cf_norm_list.append(float(d_raw["cf_dropped_normal_rms"]))
        unhit_list.append(int(d_raw["unhit_faces"]))
        area_diff_list.append(float(d_raw["area_rel_diff"]))
        alphas.append(float(c.alpha_deg))

    aa = np.asarray(alphas)
    hi = np.abs(aa) >= 12.0
    lo = np.abs(aa) < 8.0
    raw_tab_arr = np.asarray(raw_vs_tab)
    cons_tab_arr = np.asarray(cons_vs_tab)
    n_faces_sample = int(next(iter(geom_arrays.values()))[1].shape[0])
    return {
        "label": label,
        "faces": n_faces_sample,
        "n_cases": len(cases),
        "vtk_vs_table": _err_summary(np.asarray(vtk_vs_tab)),
        "raw_proj_vs_vtk": _err_summary(np.asarray(raw_vs_vtk)),
        "raw_proj_vs_table": {
            "all": _err_summary(raw_tab_arr),
            "low_alpha": _err_summary(raw_tab_arr[lo]),
            "high_alpha": _err_summary(raw_tab_arr[hi]),
            "cd_pressure_mae_cts": round(float(np.mean(raw_cdp_err)), 3),
            "cd_friction_mae_cts": round(float(np.mean(raw_cdf_err)), 3),
        },
        "cons_proj_vs_vtk": _err_summary(np.asarray(cons_vs_vtk)),
        "cons_proj_vs_table": {
            "all": _err_summary(cons_tab_arr),
            "high_alpha": _err_summary(cons_tab_arr[hi]),
        },
        "surface_distortion": {
            "dcp_rms_mean": round(float(np.mean(dcp_rms_list)), 5),
            "dcp_rms_p95": round(float(np.percentile(dcp_rms_list, 95)), 5),
            "dcp_max_mean": round(float(np.mean(dcp_max_list)), 5),
            "dcp_max_p95": round(float(np.percentile(dcp_max_list, 95)), 5),
            "dcf_rms_mean": round(float(np.mean(dcf_rms_list)), 6),
            "cf_dropped_normal_rms_mean": round(float(np.mean(cf_norm_list)), 6),
            "unhit_faces_max": int(np.max(unhit_list)),
            "area_rel_diff_mean": round(float(np.mean(area_diff_list)), 6),
        },
    }


def run_free_wake_sweep(
    cases,
    mesh_paths: dict[str, Path],
    *,
    label: str,
    device: str,
    iterations: int,
    core_radius: float,
    max_nfev: int = 160,
    wake_panels: int = 4,
    wake_chords: float = 4.0,
    initial_alpha: float | None = None,
    check_vjp: bool = False,
) -> dict[str, object]:
    from panel.neural import build_derived_features, integrate_surface_loads

    pmesh_cache = {}
    status_counts: Counter[str] = Counter()
    failed_checks: Counter[str] = Counter()
    records = []

    for c in cases:
        if c.geom_name not in pmesh_cache:
            npz = np.load(mesh_paths[c.geom_name])
            xyz = np.asarray(npz["xyz"], dtype=np.float64)
            faces = np.asarray(npz["faces"], dtype=np.int64)
            pmesh_cache[c.geom_name] = build_blendednet_panel_mesh(
                xyz, faces, wake_panels=wake_panels, wake_chords=wake_chords
            )
        pmesh = pmesh_cache[c.geom_name]

        t0 = time.perf_counter()
        fw = solve_filament_free_wake(
            pmesh,
            c.alpha_deg,
            iterations=iterations,
            max_nfev=max_nfev,
            kutta="pressure",
            core_radius=core_radius,
            initial_alpha=initial_alpha,
            stop_at_engineering=True,
            assembly_device=device,
            solve_device=device,
            mach=c.mach,
        )
        solve_s = time.perf_counter() - t0
        status = str(fw["status"])
        conv = bool(fw["converged"])
        valid = bool(conv and status == "completed")
        status_counts[status] += 1

        eng_checks = {}
        if fw.get("history"):
            eng_checks = dict(fw["history"][-1].get("engineering_checks", {}))
            eng_checks["geometry"] = (status == "completed")
        if not valid:
            for k, v in eng_checks.items():
                if not v:
                    failed_checks[k] += 1

        # Compute baseline physics loads (panel Cp + flat-plate Cf) for comparison.
        geom, outlet = extract_panel_outlet_from_state(
            fw["mesh"], fw["state"], alpha_deg=c.alpha_deg, mach=c.mach, dtype=torch.float64, device="cpu"
        )
        derived = build_derived_features(geom, outlet, c.alpha_deg, c.mach, c.reynolds)
        base_l = integrate_surface_loads(outlet.cp, derived.cf_base, geom, c.alpha_deg)
        err_base = [
            float(base_l["CL"][0]) - c.cl,
            float(base_l["CD"][0]) - c.cd,
            float(base_l["CM_y"][0]) - c.cmy,
        ]
        cdp_panel = float(base_l["CD_pressure"][0])
        cdf_base = float(base_l["CD_friction"][0])

        vjp_ok = None
        vjp_s = 0.0
        if check_vjp and valid:
            t_v = time.perf_counter()
            try:
                _, g_xyz, _ = compute_exact_panel_load_gradients(
                    fw["mesh"],
                    c.alpha_deg,
                    mach=c.mach,
                    wake_mode="free_filament",
                    max_nfev=max(max_nfev, 320),
                    assembly_device=device,
                    solve_device=device,
                )
                vjp_ok = bool(torch.isfinite(g_xyz).all())
            except Exception:
                vjp_ok = False
            vjp_s = time.perf_counter() - t_v

        records.append(
            {
                "case_name": c.case_name,
                "geom_name": c.geom_name,
                "alpha_deg": float(c.alpha_deg),
                "mach": float(c.mach),
                "valid": valid,
                "converged": conv,
                "status": status,
                "iters": int(fw["iterations"]),
                "solve_s": round(solve_s, 3),
                "vjp_ok": vjp_ok,
                "vjp_s": round(vjp_s, 3),
                "err_base": err_base,
                "cdp_panel": cdp_panel,
                "cdf_base": cdf_base,
                "failed_checks": [k for k, v in eng_checks.items() if not v],
            }
        )

    aa = np.array([r["alpha_deg"] for r in records])
    val_arr = np.array([r["valid"] for r in records], dtype=bool)
    lo = np.abs(aa) < 8.0
    mid = (np.abs(aa) >= 8.0) & (np.abs(aa) < 12.0)
    hi = np.abs(aa) >= 12.0
    errs = np.array([r["err_base"] for r in records])
    times = np.array([r["solve_s"] for r in records])

    def _rate(m):
        n = int(m.sum())
        ok = int((m & val_arr).sum())
        return {"ok": ok, "total": n, "pct": round(100.0 * ok / max(n, 1), 1)}

    vjp_tested = [r for r in records if r["vjp_ok"] is not None]
    vjp_passed = sum(1 for r in vjp_tested if r["vjp_ok"])
    return {
        "label": label,
        "params": {
            "iterations": iterations,
            "core_radius": core_radius,
            "wake_panels": wake_panels,
            "wake_chords": wake_chords,
            "initial_alpha": initial_alpha,
        },
        "convergence": {
            "all": _rate(np.ones(len(records), dtype=bool)),
            "low_alpha": _rate(lo),
            "mid_alpha": _rate(mid),
            "high_alpha": _rate(hi),
        },
        "status_counts": dict(status_counts),
        "failed_check_counts": dict(failed_checks),
        "timing_s": {
            "median": round(float(np.median(times)), 3),
            "p95": round(float(np.percentile(times, 95)), 3),
            "mean": round(float(np.mean(times)), 3),
            "mean_iters": round(float(np.mean([r["iters"] for r in records])), 2),
        },
        "valid_vjp": {
            "passed": int(vjp_passed),
            "tested_valid_l1": int(len(vjp_tested)),
            "total_cases": int(len(records)),
            "mean_vjp_s": round(float(np.mean([r["vjp_s"] for r in vjp_tested])), 3) if vjp_tested else 0.0,
        },
        "baseline_err_low_alpha_valid": _err_summary(errs[lo & val_arr]),
        "baseline_err_all_valid": _err_summary(errs[val_arr]),
        "failed_cases": [
            {k: r[k] for k in ("case_name", "geom_name", "alpha_deg", "mach", "status", "iters", "failed_checks")}
            for r in records
            if not r["valid"]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 BWB free-wake convergence & projection audit.")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--work-dir", type=str, required=True)
    parser.add_argument("--max-geoms", type=int, default=6)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--vsp-root", type=str, default=DEFAULT_VSP_ROOT_REMOTE)
    parser.add_argument("--vsp-lib-dir", type=str, default=DEFAULT_VSP_LIB_REMOTE)
    parser.add_argument("--vsp-workers", type=int, default=6)
    args = parser.parse_args()

    torch.set_num_threads(2)
    data_root = Path(args.data_root)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    all_cases = load_blendednet_cases(data_root, "train", only_existing_vtk=True)
    geoms = sorted({c.geom_name for c in all_cases})[: args.max_geoms]
    geom_set = set(geoms)
    cases = [c for c in all_cases if c.geom_name in geom_set]
    all_params = load_blendednet_geom_params(data_root, "train")
    sub_params = {g: all_params[g] for g in geoms}
    print(f"[stage2] Selected {len(geoms)} geoms ({geoms[0]}..{geoms[-1]}), {len(cases)} cases", flush=True)

    # Export 2 mesh resolutions with OutCluster=0.25 (fingerprinted caches).
    mesh_w25 = export_blendednet_vsp_meshes(
        data_root / "model.vsp3", sub_params, work_dir / "meshes_w25_oc025",
        vsp_root=args.vsp_root, vsp_lib_dir=args.vsp_lib_dir,
        tess_w=25, out_cluster=0.25, workers=args.vsp_workers, overwrite_stale=True,
    )
    mesh_w33 = export_blendednet_vsp_meshes(
        data_root / "model.vsp3", sub_params, work_dir / "meshes_w33_oc025",
        vsp_root=args.vsp_root, vsp_lib_dir=args.vsp_lib_dir,
        tess_w=33, out_cluster=0.25, workers=args.vsp_workers, overwrite_stale=True,
    )

    print("[stage2] Running 3-stage projection closure audit (Tess_W=25 vs Tess_W=33) ...", flush=True)
    proj_w25 = run_projection_audit(cases, mesh_w25, "TessW25_OutCluster025")
    proj_w33 = run_projection_audit(cases, mesh_w33, "TessW33_OutCluster025")
    print("[stage2] PROJ W25:", json.dumps(proj_w25["raw_proj_vs_table"]), "dist:", json.dumps(proj_w25["surface_distortion"]), flush=True)
    print("[stage2] PROJ W33:", json.dumps(proj_w33["raw_proj_vs_table"]), "dist:", json.dumps(proj_w33["surface_distortion"]), flush=True)

    # Free-wake convergence sweep on Tess_W=25 OutCluster=0.25 (+ check Tess_W=33 on best config).
    sweeps = []
    configs = [
        ("W25_oc025_it12_c005", mesh_w25, dict(iterations=12, core_radius=0.05, wake_panels=4, wake_chords=4.0, initial_alpha=None, check_vjp=False)),
        ("W25_oc025_it24_c005", mesh_w25, dict(iterations=24, core_radius=0.05, wake_panels=4, wake_chords=4.0, initial_alpha=None, check_vjp=False)),
        ("W25_oc025_it24_c008", mesh_w25, dict(iterations=24, core_radius=0.08, wake_panels=4, wake_chords=4.0, initial_alpha=None, check_vjp=False)),
        ("W25_oc025_it24_c008_a0", mesh_w25, dict(iterations=24, core_radius=0.08, wake_panels=4, wake_chords=4.0, initial_alpha=0.0, check_vjp=True)),
        ("W33_oc025_it24_c008_a0", mesh_w33, dict(iterations=24, core_radius=0.08, wake_panels=4, wake_chords=4.0, initial_alpha=0.0, check_vjp=False)),
    ]
    for label, mpaths, kw in configs:
        print(f"[stage2] Running free-wake sweep: {label} ...", flush=True)
        res = run_free_wake_sweep(cases, mpaths, label=label, device=args.device, **kw)
        sweeps.append(res)
        print(
            f"[stage2] {label}: conv={res['convergence']['all']} hi={res['convergence']['high_alpha']} "
            f"status={res['status_counts']} fail_chk={res['failed_check_counts']} "
            f"med={res['timing_s']['median']}s base_lo={res['baseline_err_low_alpha_valid']['mae']} "
            f"vjp={res['valid_vjp']}",
            flush=True,
        )

    report = {
        "geoms": geoms,
        "n_cases": len(cases),
        "projection": {"w25": proj_w25, "w33": proj_w33},
        "free_wake_sweeps": sweeps,
    }
    out_path = work_dir / "stage2_bwb_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[stage2] Wrote full report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
