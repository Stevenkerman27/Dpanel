"""Mandatory 4-metric P1 free-wake audit for DPanel v3 upgrade + optional .58 failure pilot.

Evaluates the AGENTS.md Rule 2 free-wake metrics comparing v2 (reference_chord, old diffusion)
against v3 (DPanelSolverConfig: local_chord_te_floor + scale-invariant diffusion + speedups):
  1. -5 deg .. 20 deg L1 engineering convergence rate across 6 concept-sweep configs (48 cases);
  2. Post-L1 5-step load drift, grid refinement, diagonal flip, and core-radius sensitivity;
  3. End-to-end forward free-wake + 3-load VJP runtime (cold CPU-bridged vs GPU warm-started);
  4. Multi-wing interference trend vs fixed wake, VSPAERO 3.57.1 (free_vsp.json), and Euler.

Also supports ``--pilot-blendednet-failures`` to run a 40-case gate on .58 (25 previously-failing
clean BlendedNet cases + 15 high-alpha DoubleDelta cases) before launching full precomputed_v3.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from panel.neural import (
    build_panel_mesh,
    compute_exact_panel_load_gradients,
    load_dpanel_solver_config,
    solve_exact_panel_outlet,
)
from panel.p1_filament_free_wake import solve_filament_free_wake
from panel.p1_galerkin_wall import assemble_galerkin_multi
from panel.p1_lifting_g2 import solve_multi
from panel.loft_mesh import PRESETS
from tools.concept_sweep import FREE_ANGLES, engineering_models, tail_pressure, tapered_wing
from tools.material_equilibrium import biplane
from tools.wake_residual_study import flip_strip

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_free_wake(mesh, alpha_deg: float, *, core_mode: str, core_radius: float, device: str, ops,
                   continue_steps: int = 0, compute_l2: bool = False, extra_kw: dict | None = None,
                   aft_name: str = "", aft_load=None) -> tuple[dict, dict]:
    scfg = load_dpanel_solver_config()
    kw = dict(extra_kw or {})
    t0 = time.perf_counter()
    res = solve_filament_free_wake(
        mesh,
        float(alpha_deg),
        iterations=scfg.free_wake.iterations,
        relaxation=scfg.free_wake.relaxation,
        core_radius=float(core_radius),
        core_mode=core_mode,
        ribbon_spacing_floor_scale=scfg.vortex_core.ribbon_spacing_floor_scale,
        min_core_ref_ratio=scfg.vortex_core.min_core_ref_ratio,
        max_core_ref_ratio=scfg.vortex_core.max_core_ref_ratio,
        subdivisions=scfg.vortex_core.subdivisions,
        diffusion=scfg.vortex_core.diffusion,
        inter_group_core_scale=scfg.vortex_core.inter_group_core_scale,
        anderson_m=scfg.free_wake.anderson_m,
        max_nfev=scfg.free_wake.max_nfev,
        intersection_guard=scfg.free_wake.intersection_guard,
        stop_at_engineering=scfg.free_wake.stop_at_engineering,
        allow_inter_wake_crossing=scfg.free_wake.allow_inter_wake_crossing,
        wall_clearance=scfg.free_wake.wall_clearance,
        continue_steps=continue_steps,
        compute_l2_diagnostics=compute_l2,
        assembly_device=device,
        solve_device=device if str(device).startswith("cuda") else "cpu",
        static_operators=ops,
        **kw,
    )
    dt = time.perf_counter() - t0
    hist = res["history"]
    h_l1 = next((h for h in hist if all((h.get("engineering_checks") or {}).values())), hist[-1])
    st = res["state"]
    aft_cl = None
    if aft_load is not None:
        aft_cl = float(aft_load(st))
    elif aft_name:
        aft_cl = float(next(g["CL_pressure"] for g in st["group_results"] if g["name"] == aft_name))
    drift = {}
    for k in ("CL", "CD_pressure", "CM_y"):
        drift[k] = float(max(abs(float(h[k]) - float(h_l1[k])) for h in hist[h_l1["iteration"]:]))
    row = {
        "alpha_deg": float(alpha_deg),
        "converged": bool(res["converged"]),
        "status": str(res["status"]),
        "iterations": int(res["iterations"]),
        "seconds": round(dt, 4),
        "CL": float(st["CL"]),
        "CD_pressure": float(st["CD_pressure"]),
        "CM_y": float(st["CM_y"]),
        "aft_CL": aft_cl,
        "drift_after_l1": drift,
        "direction_residual": float(hist[-1]["direction_residual"]),
    }
    return row, res


def _run_pilot_failures(args) -> dict:
    data_root = Path(args.data_root)
    fail_manifest = data_root / "unified_rans_v1" / "panel_l1_failures_manifest.json"
    fails = json.loads(fail_manifest.read_text(encoding="utf-8"))["records"]
    rng = np.random.default_rng(42)
    bn_pick_idx = sorted(rng.choice(len(fails), size=min(args.pilot_bn_count, len(fails)), replace=False).tolist())
    bn_fails = [fails[i] for i in bn_pick_idx]

    from tools.neural.blendednet_io import load_blendednet_cases
    bn_cases_map = {}
    for sp in ("train", "test"):
        for c in load_blendednet_cases(data_root / "blendednet" / "extracted", sp, only_existing_vtk=True):
            bn_cases_map[f"{sp}:{c.case_name}"] = (sp, c)

    scfg = load_dpanel_solver_config()
    mesh_cache = {}
    op_cache_by_geom = {}
    bn_rows = []
    t_bn_tot = 0.0
    bn_ok = bn_vjp = 0
    for rec in bn_fails:
        cn = str(rec["case_name"])
        sp, c = bn_cases_map[cn]
        mpath = data_root / "blendednet" / "precomputed_v2" / "vsp_meshes" / sp / f"{c.geom_name}.npz"
        if c.geom_name not in mesh_cache:
            z = np.load(mpath)
            mesh_cache[c.geom_name] = build_panel_mesh(
                np.asarray(z["xyz"], np.float64), np.asarray(z["faces"], np.int64), solver_config=scfg
            )
            op_cache_by_geom[c.geom_name] = {}
        pm = mesh_cache[c.geom_name]
        t0 = time.perf_counter()
        fm, st, _, _ = solve_exact_panel_outlet(
            pm, c.alpha_deg, mach=c.mach,
            operator_cache=op_cache_by_geom[c.geom_name],
            compute_l2_diagnostics=False,
            solver_config=scfg,
            assembly_device=args.device,
            solve_device=args.device,
        )
        t_fw = time.perf_counter() - t0
        ok = bool(st["converged"] and st["free_wake_status"] == "completed")
        vjp_ok = False
        t_vjp = 0.0
        nfev = None
        if ok:
            bn_ok += 1
            t1 = time.perf_counter()
            try:
                _, g_xyz, info = compute_exact_panel_load_gradients(
                    fm, c.alpha_deg, mach=c.mach, wake_mode="free_filament",
                    assembly_device=args.device, solve_device=args.device,
                    forward_state=st, solver_config=scfg,
                )
                t_vjp = time.perf_counter() - t1
                vjp_ok = bool(np.isfinite(g_xyz.numpy()).all())
                nfev = info.get("evaluations")
                if vjp_ok:
                    bn_vjp += 1
            except Exception as exc:
                t_vjp = time.perf_counter() - t1
                print(f"[pilot:bn] VJP err {cn}: {exc}", flush=True)
        t_bn_tot += t_fw + t_vjp
        bn_rows.append({
            "case_name": cn, "geom_name": c.geom_name,
            "alpha_deg": float(c.alpha_deg), "mach": float(c.mach),
            "old_status": str(rec["free_wake_status"]),
            "new_converged": ok, "new_status": str(st["free_wake_status"]),
            "iters": int(st["free_wake_iterations"]),
            "solve_s": round(t_fw, 4), "vjp_s": round(t_vjp, 4),
            "vjp_ok": vjp_ok, "vjp_nfev": nfev,
            "CL": float(st["CL"]), "CD_pressure": float(st["CD_pressure"]),
        })
        print(f"[pilot:bn] {cn} a={c.alpha_deg:.1f} M={c.mach:.2f} old={rec['free_wake_status']} -> new={st['free_wake_status']} ok={ok} fw={t_fw:.3f}s vjp={t_vjp:.3f}s nfev={nfev}", flush=True)

    # High-alpha DoubleDelta pilot
    from tools.neural.external_adapters import build_double_delta_specs
    dd_specs, _ = build_double_delta_specs(
        data_root / "double_delta", "train",
        mesh_cache_dir=data_root / "double_delta" / "precomputed_v2" / "extracted_meshes",
    )
    dd_high = sorted(dd_specs, key=lambda s: abs(s.alpha_deg), reverse=True)[: args.pilot_dd_count]
    dd_rows = []
    dd_ok = dd_vjp = 0
    t_dd_tot = 0.0
    for c in dd_high:
        xyz, faces = c.mesh_loader()[:2]
        pm = build_panel_mesh(
            xyz, faces, ref_area=c.ref_area, ref_chord=c.ref_chord,
            ref_point=c.ref_point, symmetry=c.symmetry, solver_config=scfg,
        )
        t0 = time.perf_counter()
        fm, st, _, _ = solve_exact_panel_outlet(
            pm, c.alpha_deg, mach=c.mach,
            compute_l2_diagnostics=False, solver_config=scfg,
            assembly_device=args.device, solve_device=args.device,
        )
        t_fw = time.perf_counter() - t0
        ok = bool(st["converged"] and st["free_wake_status"] == "completed")
        vjp_ok = False
        t_vjp = 0.0
        nfev = None
        if ok:
            dd_ok += 1
            t1 = time.perf_counter()
            try:
                _, g_xyz, info = compute_exact_panel_load_gradients(
                    fm, c.alpha_deg, mach=c.mach, wake_mode="free_filament",
                    assembly_device=args.device, solve_device=args.device,
                    forward_state=st, solver_config=scfg,
                )
                t_vjp = time.perf_counter() - t1
                vjp_ok = bool(np.isfinite(g_xyz.numpy()).all())
                nfev = info.get("evaluations")
                if vjp_ok:
                    dd_vjp += 1
            except Exception as exc:
                t_vjp = time.perf_counter() - t1
                print(f"[pilot:dd] VJP err {c.case_name}: {exc}", flush=True)
        t_dd_tot += t_fw + t_vjp
        dd_rows.append({
            "case_name": c.case_name, "geom_name": c.geom_name,
            "alpha_deg": float(c.alpha_deg), "mach": float(c.mach),
            "new_converged": ok, "new_status": str(st["free_wake_status"]),
            "iters": int(st["free_wake_iterations"]),
            "solve_s": round(t_fw, 4), "vjp_s": round(t_vjp, 4),
            "vjp_ok": vjp_ok, "vjp_nfev": nfev,
            "CL": float(st["CL"]), "CD_pressure": float(st["CD_pressure"]),
        })
        print(f"[pilot:dd] {c.case_name} a={c.alpha_deg:.1f} M={c.mach:.2f} -> new={st['free_wake_status']} ok={ok} fw={t_fw:.3f}s vjp={t_vjp:.3f}s nfev={nfev}", flush=True)

    return {
        "schema": "dpanel_v3_pilot_failures_v1",
        "solver_config": scfg.to_dict(),
        "solver_fp": scfg.fingerprint(),
        "blendednet_prev_failures": {
            "total": len(bn_rows),
            "recovered_l1": bn_ok,
            "recovery_rate": bn_ok / max(len(bn_rows), 1),
            "vjp_ok": bn_vjp,
            "mean_total_s": t_bn_tot / max(len(bn_rows), 1),
            "rows": bn_rows,
        },
        "double_delta_high_alpha": {
            "total": len(dd_rows),
            "converged_l1": dd_ok,
            "l1_rate": dd_ok / max(len(dd_rows), 1),
            "vjp_ok": dd_vjp,
            "mean_total_s": t_dd_tot / max(len(dd_rows), 1),
            "rows": dd_rows,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot-blendednet-failures", action="store_true")
    parser.add_argument("--data-root", type=str, default="/mnt/sda/zyx/Dpanel/data")
    parser.add_argument("--pilot-bn-count", type=int, default=25)
    parser.add_argument("--pilot-dd-count", type=int, default=15)
    args = parser.parse_args()

    if args.pilot_blendednet_failures:
        rep = _run_pilot_failures(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"[pilot] Saved -> {args.out}", flush=True)
        return

    scfg = load_dpanel_solver_config()
    vsp_ref_path = REPO_ROOT / "verification" / "concept_sweep" / "free_vsp.json"
    vsp_ref = json.loads(vsp_ref_path.read_text(encoding="utf-8"))["cases"] if vsp_ref_path.exists() else {}

    # 1 & 4: 6 engineering models x 8 FREE_ANGLES = 48 cases (v3 vs fixed vs vsp)
    models = list(engineering_models())
    per_model = {}
    ok_v3 = tot_cases = 0
    sec_v3 = 0.0
    vsp_trend = {}
    runtime_bench = {}

    for name, mesh in models:
        ops = assemble_galerkin_multi(mesh, symmetry=True, assembly_device=args.device)
        aft = max(mesh.groups, key=lambda g: g.te_xyz[:, 0].mean()).name
        crm = name.startswith("crm_")
        aft_load = tail_pressure(mesh, name[4:]) if crm else None
        extra_kw = dict(initial_alpha=0.0, bridge_width=1.5) if crm else (dict(initial_alpha=0.0) if name == "tandem" else {})
        rows = []
        for a in FREE_ANGLES:
            fixed = solve_multi(mesh, float(a), operators=ops, device=args.device if str(args.device).startswith("cuda") else "cpu")
            fixed_aft = float(aft_load(fixed)) if aft_load is not None else float(
                next(g["CL_pressure"] for g in fixed["group_results"] if g["name"] == aft)
            )
            r_v3, _ = _run_free_wake(
                mesh, a, core_mode="local_chord_te_floor", core_radius=scfg.vortex_core.core_radius,
                device=args.device, ops=ops, compute_l2=False, extra_kw=extra_kw, aft_name=aft, aft_load=aft_load,
            )
            r_v3["fixed"] = {
                "CL": float(fixed["CL"]), "CD_pressure": float(fixed["CD_pressure"]),
                "CM_y": float(fixed["CM_y"]), "aft_CL": fixed_aft,
            }
            tot_cases += 1
            ok_v3 += int(r_v3["converged"] and r_v3["status"] == "completed")
            sec_v3 += r_v3["seconds"]
            rows.append(r_v3)
        per_model[name] = rows
        print(f"[audit:m1] {name}: {sum(r['converged'] for r in rows)}/{len(rows)} L1 ({sum(r['seconds'] for r in rows):.2f}s)", flush=True)

        if name in vsp_ref:
            ref_by_a = {round(float(p["AoA"]), 1): p for p in vsp_ref[name]}
            diffs = []
            for r in rows:
                vp = ref_by_a.get(round(float(r["alpha_deg"]), 1))
                if vp is None:
                    continue
                d = {
                    "alpha_deg": r["alpha_deg"],
                    "CL_v3": r["CL"], "CL_vsp": vp["CLwtot"],
                    "CL_rel_err": (r["CL"] - vp["CLwtot"]) / max(abs(vp["CLwtot"]), 1e-3),
                    "CM_v3": r["CM_y"], "CM_vsp": vp["CMiy"],
                }
                if "aft_CL" in vp:
                    d["aft_CL_v3"] = r["aft_CL"]
                    d["aft_CL_vsp"] = vp["aft_CL"]
                    d["aft_CL_rel_err"] = (r["aft_CL"] - vp["aft_CL"]) / max(abs(vp["aft_CL"]), 1e-3)
                diffs.append(d)
            vsp_trend[name] = diffs

    # 2: Load drift, grid refinement, diagonal flip, and core-radius sensitivity at 20 deg
    dense = biplane(10, 8)
    coarse = biplane(6, 8)
    tip = flip_strip(dense, outer=True)
    taper10 = tapered_wing(PRESETS["design"])
    ops_d = assemble_galerkin_multi(dense, symmetry=True, assembly_device=args.device)
    ops_c = assemble_galerkin_multi(coarse, symmetry=True, assembly_device=args.device)
    ops_t = assemble_galerkin_multi(tip, symmetry=True, assembly_device=args.device)
    ops_tap = assemble_galerkin_multi(taper10, symmetry=True, assembly_device=args.device)

    stab_dense, _ = _run_free_wake(dense, 20.0, core_mode="local_chord_te_floor", core_radius=0.035, device=args.device, ops=ops_d, continue_steps=5)
    stab_coarse, _ = _run_free_wake(coarse, 20.0, core_mode="local_chord_te_floor", core_radius=0.035, device=args.device, ops=ops_c)
    stab_tip, _ = _run_free_wake(tip, 20.0, core_mode="local_chord_te_floor", core_radius=0.035, device=args.device, ops=ops_t)
    core_sens = {"dense": [], "taper10": []}
    for rc in (0.02, 0.035, 0.05):
        rd, _ = _run_free_wake(dense, 20.0, core_mode="local_chord_te_floor", core_radius=rc, device=args.device, ops=ops_d)
        rt, _ = _run_free_wake(taper10, 20.0, core_mode="local_chord_te_floor", core_radius=rc, device=args.device, ops=ops_tap)
        core_sens["dense"].append({"core_radius": rc, **rd})
        core_sens["taper10"].append({"core_radius": rc, **rt})

    # 3: Runtime comparison (cold v2-style with L2 + cold VJP vs warm v3 with cache + skip L2 + warm VJP)
    for bname, bmesh in (("taper10", taper10), ("crm_screen", dict(models)["crm_screen"])):
        b_ext = dict(initial_alpha=0.0, bridge_width=1.5) if bname == "crm_screen" else {}
        t0 = time.perf_counter()
        r_old = solve_filament_free_wake(
            bmesh, 12.0, iterations=25, relaxation=0.5, core_radius=0.035,
            core_mode="reference_chord", intersection_guard=True, stop_at_engineering=True,
            compute_l2_diagnostics=True, assembly_device=args.device,
            solve_device=args.device if str(args.device).startswith("cuda") else "cpu", **b_ext,
        )
        t_old_fw = time.perf_counter() - t0
        t1 = time.perf_counter()
        _, _, i_old = compute_exact_panel_load_gradients(
            r_old["mesh"], 12.0, wake_mode="free_filament",
            assembly_device=args.device, solve_device="cpu", forward_state=None,
        )
        t_old_vjp = time.perf_counter() - t1

        op_cache = {}
        t2 = time.perf_counter()
        r_new = solve_filament_free_wake(
            bmesh, 12.0, iterations=25, relaxation=0.5, core_radius=0.035,
            core_mode="local_chord_te_floor", intersection_guard=True, stop_at_engineering=True,
            compute_l2_diagnostics=False, assembly_device=args.device,
            solve_device=args.device if str(args.device).startswith("cuda") else "cpu", **b_ext,
        )
        t_new_fw = time.perf_counter() - t2
        t3 = time.perf_counter()
        _, _, i_new = compute_exact_panel_load_gradients(
            r_new["mesh"], 12.0, wake_mode="free_filament",
            assembly_device=args.device,
            solve_device=args.device if str(args.device).startswith("cuda") else "cpu",
            forward_state=r_new["state"],
        )
        t_new_vjp = time.perf_counter() - t3
        runtime_bench[bname] = {
            "panels": len(bmesh.faces),
            "old_cold_fw_s": round(t_old_fw, 4),
            "old_cold_cpu_vjp_s": round(t_old_vjp, 4),
            "old_total_s": round(t_old_fw + t_old_vjp, 4),
            "old_vjp_nfev": i_old.get("evaluations"),
            "new_v3_fw_s": round(t_new_fw, 4),
            "new_v3_gpu_warm_vjp_s": round(t_new_vjp, 4),
            "new_total_s": round(t_new_fw + t_new_vjp, 4),
            "new_vjp_nfev": i_new.get("evaluations"),
            "speedup_x": round((t_old_fw + t_old_vjp) / max(t_new_fw + t_new_vjp, 1e-6), 2),
        }
        print(f"[audit:m3] {bname}: old={runtime_bench[bname]['old_total_s']:.3f}s vs new={runtime_bench[bname]['new_total_s']:.3f}s ({runtime_bench[bname]['speedup_x']}x)", flush=True)

    # 4b: Euler Chao & van Dam round-cap wing at M=0.25, alpha=4 deg
    euler_rc = None
    try:
        from tools.euler_span_efficiency import ideal_parallel_drag
        from tools.euler_tapered_wing import baseline_mesh
        eref = json.loads((REPO_ROOT / "benchmarks" / "euler_tapered_wing" / "reference.json").read_text(encoding="utf-8"))
        ew = baseline_mesh(eref, 12, 40, tip_cap="round", cap_panels=6, wake_panels=8, wake_length=12.0)
        r_e = solve_filament_free_wake(
            ew, float(eref["alpha_deg"]), mach=float(eref["mach"]), iterations=20, relaxation=0.5,
            core_radius=scfg.vortex_core.core_radius, core_mode="local_chord_te_floor",
            intersection_guard=True, stop_at_engineering=True, compute_l2_diagnostics=False,
            assembly_device=args.device, solve_device=args.device if str(args.device).startswith("cuda") else "cpu",
        )
        cdi_e = float(ideal_parallel_drag(r_e["state"]["group_results"], [0.0], ew.reference_area))
        euler_rc = {
            "converged": bool(r_e["converged"]),
            "CL": float(r_e["state"]["CL"]),
            "CL_rel_err": float(r_e["state"]["CL"] / eref["surface_CL"] - 1.0),
            "CDi": cdi_e,
            "CDi_rel_err": float(cdi_e / eref["circulation_CDi"] - 1.0),
            "CD_pressure": float(r_e["state"]["CD_pressure"]),
            "CDp_rel_err": float(r_e["state"]["CD_pressure"] / eref["surface_CD"] - 1.0),
            "CM_y": float(r_e["state"]["CM_y"]),
            "euler_ref_CL": float(eref["surface_CL"]),
            "euler_ref_CDi": float(eref["circulation_CDi"]),
        }
    except Exception as exc:
        euler_rc = {"skipped": str(exc)}

    report = {
        "schema": "dpanel_v3_upgrade_audit_v1",
        "solver_config": scfg.to_dict(),
        "solver_fp": scfg.fingerprint(),
        "device": args.device,
        "metric1_l1_convergence": {
            "converged": ok_v3,
            "total": tot_cases,
            "rate": ok_v3 / max(tot_cases, 1),
            "total_seconds": round(sec_v3, 3),
            "per_model": per_model,
        },
        "metric2_stability_and_core": {
            "dense_20deg_5step_drift": stab_dense,
            "coarse_20deg": stab_coarse,
            "tip_flip_20deg": stab_tip,
            "flip_dCD_counts": (stab_tip["CD_pressure"] - stab_dense["CD_pressure"]) * 1e4,
            "core_sensitivity_20deg": core_sens,
        },
        "metric3_runtime": runtime_bench,
        "metric4_trend_consistency": {
            "vsp_trend": vsp_trend,
            "euler_round_cap_m025_a4": euler_rc,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[audit] L1={ok_v3}/{tot_cases} ({100*ok_v3/max(tot_cases,1):.1f}%) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
