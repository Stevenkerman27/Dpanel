"""Same-input A/B audit of filament free-wake ``max_area_ratio=4.0`` (old) vs ``inf`` (current).

Covers AGENTS.md 4 engineering metrics + explicit listing of every newly admitted case:
  1. -5 deg .. 20 deg engineering convergence rate across the 6 concept-sweep geometries (48 cases);
  2. Mesh density & core-radius stability at 20 deg on taper10 and tandem;
  3. End-to-end solve runtime;
  4. Multi-wing interference trend (tandem & CRM) vs fixed wake;
  5. Detailed wake-panel area ratio, minimum triangle area/angle, contact/fold/self-intersection
     status, and load deltas for every case admitted under ``inf`` that failed under ``4.0``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from panel.p1_filament_free_wake import prepare_wake_material, solve_filament_free_wake
from panel.p1_galerkin_wall import assemble_galerkin_multi
from panel.p1_lifting_g2 import solve_multi
from panel.p1_steady_free_wake import _wake_mesh
from tools.concept_sweep import FREE_ANGLES, engineering_models, tail_pressure


def _wake_shape_metrics(init_mesh, final_mesh) -> dict[str, float]:
    max_ratio = 0.0
    min_ratio = float("inf")
    min_angle_deg = 180.0
    min_area = float("inf")
    for g0, g1 in zip(init_mesh.groups, final_mesh.groups):
        mat0 = prepare_wake_material(g0)
        w1 = _wake_mesh(g1)
        ref_areas = mat0.panel_area if len(mat0.panel_area) == len(w1.areas) else _wake_mesh(g0).areas
        ratios = w1.areas / np.maximum(ref_areas, 1e-30)
        max_ratio = max(max_ratio, float(np.max(ratios)))
        min_ratio = min(min_ratio, float(np.min(ratios)))
        min_area = min(min_area, float(np.min(w1.areas)))
        tris = w1.triangles
        for i0, i1, i2 in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            e1 = tris[:, i1] - tris[:, i0]
            e2 = tris[:, i2] - tris[:, i0]
            n1 = np.linalg.norm(e1, axis=1)
            n2 = np.linalg.norm(e2, axis=1)
            cos_a = np.clip((e1 * e2).sum(axis=1) / np.maximum(n1 * n2, 1e-30), -1.0, 1.0)
            min_angle_deg = min(min_angle_deg, float(np.degrees(np.arccos(cos_a)).min()))
    return {
        "max_area_ratio_vs_material": max_ratio,
        "min_area_ratio_vs_material": min_ratio,
        "min_wake_area": min_area,
        "min_wake_angle_deg": min_angle_deg,
    }


def _run_one(mesh, alpha_deg: float, *, max_area_ratio: float, core_radius: float, device: str, ops, extra_kw: dict, aft_name: str, aft_load) -> dict:
    t0 = time.perf_counter()
    res = solve_filament_free_wake(
        mesh,
        float(alpha_deg),
        iterations=20,
        relaxation=0.5,
        core_radius=core_radius,
        max_nfev=120,
        intersection_guard=True,
        stop_at_engineering=True,
        assembly_device=device,
        solve_device="cpu",
        static_operators=ops,
        max_area_ratio=max_area_ratio,
        **extra_kw,
    )
    dt = time.perf_counter() - t0
    final_mesh = res["mesh"]
    state = res["state"]
    aft_cl = (
        aft_load(state)
        if aft_load is not None
        else next(g["CL_pressure"] for g in state["group_results"] if g["name"] == aft_name)
    )
    shape = _wake_shape_metrics(mesh, final_mesh)
    last_h = (res.get("history") or [{}])[-1]
    checks = last_h.get("engineering_checks") or {}
    return {
        "converged": bool(res.get("converged", False)),
        "status": str(res.get("status", "unknown")),
        "iterations": int(res.get("iterations", 0)),
        "seconds": round(dt, 3),
        "CL": float(state["CL"]),
        "CD_pressure": float(state["CD_pressure"]),
        "CM_y": float(state["CM_y"]),
        "aft_CL": float(aft_cl) if aft_cl is not None else None,
        "geometry_checks": {k: bool(v) for k, v in checks.items()},
        "wake_shape": shape,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--bwb-data-root", type=str, default="", help="Optional BlendedNet root for 6-geom BWB A/B check")
    parser.add_argument("--bwb-mesh-dir", type=str, default="", help="Optional BlendedNet precomputed vsp_meshes/train dir")
    parser.add_argument("--bwb-max-geoms", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.bwb_data_root.strip():
        from panel.neural import build_panel_mesh
        from tools.neural.blendednet_io import load_blendednet_cases

        droot = Path(args.bwb_data_root)
        mdir = Path(args.bwb_mesh_dir)
        cases = load_blendednet_cases(droot, "train", only_existing_vtk=True)
        keep_geoms = sorted({c.geom_name for c in cases})[: args.bwb_max_geoms]
        sub = [c for c in cases if c.geom_name in set(keep_geoms)]
        newly_bwb = []
        rows_bwb = []
        tot_old = tot_new = 0
        sec_old = sec_new = 0.0
        mesh_cache = {}
        for c in sub:
            if c.geom_name not in mesh_cache:
                npz = np.load(mdir / f"{c.geom_name}.npz")
                pm = build_panel_mesh(np.asarray(npz["xyz"], np.float64), np.asarray(npz["faces"], np.int64))
                mesh_cache[c.geom_name] = pm
            pm = mesh_cache[c.geom_name]
            t0 = time.perf_counter()
            r_old = solve_filament_free_wake(
                pm, float(c.alpha_deg), mach=float(c.mach), iterations=20, max_nfev=320, core_radius=0.08,
                intersection_guard=True, stop_at_engineering=True,
                assembly_device=args.device, solve_device=args.device, max_area_ratio=4.0,
            )
            dt_old = time.perf_counter() - t0
            t1 = time.perf_counter()
            r_new = solve_filament_free_wake(
                pm, float(c.alpha_deg), mach=float(c.mach), iterations=20, max_nfev=320, core_radius=0.08,
                intersection_guard=True, stop_at_engineering=True,
                assembly_device=args.device, solve_device=args.device, max_area_ratio=float("inf"),
            )
            dt_new = time.perf_counter() - t1
            old_ok = bool(r_old["converged"] and r_old["status"] == "completed")
            new_ok = bool(r_new["converged"] and r_new["status"] == "completed")
            tot_old += int(old_ok); tot_new += int(new_ok)
            sec_old += dt_old; sec_new += dt_new
            sh_new = _wake_shape_metrics(pm, r_new["mesh"])
            last_h = (r_new.get("history") or [{}])[-1]
            row = {
                "case_name": c.case_name, "geom_name": c.geom_name,
                "alpha_deg": float(c.alpha_deg), "mach": float(c.mach),
                "rans_CL": float(c.cl), "rans_CD": float(c.cd),
                "old_4": {"converged": old_ok, "status": str(r_old["status"]), "CL": float(r_old["state"]["CL"]), "CD_pressure": float(r_old["state"]["CD_pressure"]), "seconds": round(dt_old, 3)},
                "new_inf": {"converged": new_ok, "status": str(r_new["status"]), "CL": float(r_new["state"]["CL"]), "CD_pressure": float(r_new["state"]["CD_pressure"]), "seconds": round(dt_new, 3), "wake_shape": sh_new, "geometry_checks": {k: bool(v) for k, v in (last_h.get("engineering_checks") or {}).items()}},
            }
            rows_bwb.append(row)
            if new_ok and not old_ok:
                newly_bwb.append(row)
        rep = {
            "schema": "dpanel_bwb_area_ratio_audit_v1",
            "geoms": keep_geoms,
            "n_cases": len(sub),
            "old_max_area_ratio_4": {"converged": tot_old, "total": len(sub), "rate": tot_old / max(len(sub), 1), "total_seconds": round(sec_old, 2)},
            "new_max_area_ratio_inf": {"converged": tot_new, "total": len(sub), "rate": tot_new / max(len(sub), 1), "total_seconds": round(sec_new, 2)},
            "n_newly_admitted": len(newly_bwb),
            "newly_admitted_cases": newly_bwb,
            "rows": rows_bwb,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"[area_audit:bwb] {len(sub)} cases | old(4)={tot_old}/{len(sub)} vs new(inf)={tot_new}/{len(sub)} (newly_admitted={len(newly_bwb)})", flush=True)
        return

    models = list(engineering_models())
    per_model: dict[str, list[dict]] = {}
    newly_admitted: list[dict] = []
    totals = {"old_4": {"ok": 0, "n": 0, "sec": 0.0}, "new_inf": {"ok": 0, "n": 0, "sec": 0.0}}

    for name, mesh in models:
        ops = assemble_galerkin_multi(mesh, symmetry=True, assembly_device=args.device)
        aft = max(mesh.groups, key=lambda g: g.te_xyz[:, 0].mean()).name
        crm = name.startswith("crm_")
        aft_load = tail_pressure(mesh, name[4:]) if crm else None
        extra_kw = dict(initial_alpha=0.0, bridge_width=1.5) if crm else (dict(initial_alpha=0.0) if name == "tandem" else {})
        rows = []
        for a in FREE_ANGLES:
            fixed = solve_multi(mesh, float(a), operators=ops)
            fixed_aft = aft_load(fixed) if aft_load is not None else next(g["CL_pressure"] for g in fixed["group_results"] if g["name"] == aft)
            r_old = _run_one(mesh, a, max_area_ratio=4.0, core_radius=0.08, device=args.device, ops=ops, extra_kw=extra_kw, aft_name=aft, aft_load=aft_load)
            r_new = _run_one(mesh, a, max_area_ratio=float("inf"), core_radius=0.08, device=args.device, ops=ops, extra_kw=extra_kw, aft_name=aft, aft_load=aft_load)
            totals["old_4"]["n"] += 1
            totals["old_4"]["ok"] += int(r_old["converged"] and r_old["status"] == "completed")
            totals["old_4"]["sec"] += r_old["seconds"]
            totals["new_inf"]["n"] += 1
            totals["new_inf"]["ok"] += int(r_new["converged"] and r_new["status"] == "completed")
            totals["new_inf"]["sec"] += r_new["seconds"]
            row = {
                "alpha_deg": float(a),
                "fixed": {"CL": float(fixed["CL"]), "CD_pressure": float(fixed["CD_pressure"]), "CM_y": float(fixed["CM_y"]), "aft_CL": float(fixed_aft)},
                "old_max_area_ratio_4": r_old,
                "new_max_area_ratio_inf": r_new,
                "dCL_new_vs_old": r_new["CL"] - r_old["CL"],
                "dCDp_counts_new_vs_old": (r_new["CD_pressure"] - r_old["CD_pressure"]) * 1e4,
            }
            rows.append(row)
            old_ok = r_old["converged"] and r_old["status"] == "completed"
            new_ok = r_new["converged"] and r_new["status"] == "completed"
            if new_ok and not old_ok:
                newly_admitted.append({"model": name, **row})
            print(
                f"[area_audit] {name:12s} a={a:+3d} | old(4)={int(old_ok)} ({r_old['status']}) "
                f"new(inf)={int(new_ok)} ({r_new['status']}) | max_ar={r_new['wake_shape']['max_area_ratio_vs_material']:.2f} "
                f"dCL={row['dCL_new_vs_old']:+.5f}",
                flush=True,
            )
        per_model[name] = rows

    # Core-radius robustness check at alpha=20 deg on taper10 and tandem under new_inf vs old_4
    robustness = {}
    by_name = dict(models)
    for mname in ("taper10", "tandem"):
        if mname not in by_name:
            continue
        mesh = by_name[mname]
        ops = assemble_galerkin_multi(mesh, symmetry=True, assembly_device=args.device)
        aft = max(mesh.groups, key=lambda g: g.te_xyz[:, 0].mean()).name
        extra_kw = dict(initial_alpha=0.0) if mname == "tandem" else {}
        rob_rows = {}
        for cr in (0.06, 0.08, 0.10):
            rob_rows[f"core_{cr:.2f}"] = {
                "old_4": _run_one(mesh, 20.0, max_area_ratio=4.0, core_radius=cr, device=args.device, ops=ops, extra_kw=extra_kw, aft_name=aft, aft_load=None),
                "new_inf": _run_one(mesh, 20.0, max_area_ratio=float("inf"), core_radius=cr, device=args.device, ops=ops, extra_kw=extra_kw, aft_name=aft, aft_load=None),
            }
        robustness[mname] = rob_rows

    report = {
        "schema": "dpanel_filament_area_ratio_audit_v1",
        "device": args.device,
        "summary": {
            "old_max_area_ratio_4": {
                "converged": totals["old_4"]["ok"],
                "total": totals["old_4"]["n"],
                "rate": totals["old_4"]["ok"] / max(totals["old_4"]["n"], 1),
                "total_seconds": round(totals["old_4"]["sec"], 2),
            },
            "new_max_area_ratio_inf": {
                "converged": totals["new_inf"]["ok"],
                "total": totals["new_inf"]["n"],
                "rate": totals["new_inf"]["ok"] / max(totals["new_inf"]["n"], 1),
                "total_seconds": round(totals["new_inf"]["sec"], 2),
            },
            "n_newly_admitted": len(newly_admitted),
        },
        "newly_admitted_cases": newly_admitted,
        "core_radius_robustness_20deg": robustness,
        "per_model": per_model,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[area_audit] Wrote {args.out} | old={totals['old_4']['ok']}/{totals['old_4']['n']} vs new={totals['new_inf']['ok']}/{totals['new_inf']['n']} (newly admitted={len(newly_admitted)})", flush=True)


if __name__ == "__main__":
    main()
