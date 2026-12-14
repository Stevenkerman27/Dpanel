"""Run one panel solve in a child process.

The solvers link jax/LAPACK. A faulty native runtime can take the interpreter
down with an access violation (see README for the OpenBLAS tuning defect).
Running the solve out of process keeps the HTTP server alive and turns a native
crash into a job error that names the exit code.

  python -m tools.web.solve_runner --surface mesh/surface.json --out solve \
      --wake fixed --alpha 4 --iterations 4 --reference '{"area": 4.5, ...}'
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def _plain(value):
    """numpy scalars/arrays and nested containers to JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if isinstance(value, (str, bool)) or value is None:
        return value
    if isinstance(value, int):
        return int(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return number if number == number and abs(number) != float("inf") else None


def solve_fixed_p0(surface):
    """Server-side dense reference solve: one half domain, fixed flat wake."""
    from panel.run_half_groups import run as run_half

    print("稠密参考解（半域, 固定尾迹）", flush=True)
    report = run_half(surface, gradient=False, v1_check=False, max_panels=20000,
                      progress=print)
    solve = report["solve"]
    rows = []
    for row in report["group_rows"]:
        gamma = [float(v) for v in row["gamma"]]
        n = len(gamma)
        rows.append(dict(group=row["group_id"],
                         gamma=[[i / max(n - 1, 1), g] for i, g in enumerate(gamma)],
                         gamma_sum=row["gamma_sum"],
                         kutta_residual_rms=row["kutta_residual_rms"]))
    field = None
    cp_faces = solve.get("Cp_faces") or []
    try:
        data = json.loads(Path(surface).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    faces = data.get("faces") or []
    if cp_faces and len(cp_faces) == len(faces):
        field = dict(vertices=data["coordinates"], faces=faces, cp=cp_faces,
                     wake_faces=data.get("wake_faces") or [],
                     chord=data.get("reference_chord"))
    return dict(mode="fixed", CL=solve["CL"], CD=solve["CD_pressure"], CM=solve["CM"],
                reference_area=data.get("reference_area"),
                cp=[solve["Cp_min"], solve["Cp_max"]],
                residual=solve["linear_residual_relative"],
                seconds=solve["hot_seconds"], unknowns=solve["unknowns"],
                timings=report["timings"],
                panels=solve["wall_panels"], group_rows=rows, history=None,
                field=field)


def _automatic_wall(data, reference, *, wake_panels, wake_chords=12.):
    from panel.automatic_wake import candidate_mesh

    return candidate_mesh(data["coordinates"], data["faces"],
                          reference_area=reference.get("area", data["reference_area"]),
                          reference_chord=reference.get("chord", data["reference_chord"]),
                          reference_point=reference.get("point", data.get("moment_reference", [0, 0, 0])),
                          wake_panels=wake_panels, wake_chords=wake_chords, symmetry=data.get("symmetry", True))


def _full_field(model, cp):
    vertices = model.xyz.tolist()
    wakes = []
    for group in model.groups:
        wakes.extend((group.wake_faces + len(vertices)).tolist())
        vertices.extend(group.wake_xyz.tolist())
    return dict(vertices=vertices, faces=model.faces.tolist(), cp=cp.tolist(),
                wake_faces=wakes, mirror=False, chord=model.reference_chord)


def load_p1_model(surface, data, reference):
    from panel.p1_lifting_g1 import from_dpanel_half_surface
    from panel.p1_lifting_g2 import combine_wings, from_grouped_half_surface

    if data.get("schema") == "dpanel.half_wake_groups.v1":
        return from_grouped_half_surface(data, reference), None
    if data.get("schema") == "dpanel.grass_fixed_topology.v1":
        from panel.grass_mesh import load_grass_wing
        wing = load_grass_wing(data)
    else:
        wing = from_dpanel_half_surface(surface)
    model = combine_wings([wing], reference_area=reference.get("area", wing.reference_area),
                          reference_chord=reference.get("chord", wing.chord),
                          reference_point=tuple(reference.get("point", wing.reference_point)),
                          origins=[(0., 0., 0.)])
    return model, wing


def _sensitivity(field, model, state, device):
    import numpy as np
    from panel.face_sensitivity import face_sensitivity
    print("计算面元法向敏感性：CL / CD", flush=True)
    loads, fields = face_sensitivity(model, state["alpha_deg"], kutta=state["kutta"], device=device)
    if not np.allclose(loads, [state["CL"], state["CD_pressure"]], atol=2e-6, rtol=2e-5):
        raise ValueError("伴随解与当前载荷不一致，无法显示敏感性")
    field.update({k: v[:len(field["faces"])].tolist() for k,v in fields.items()})
    return field


def solve_fixed(surface, alpha, reference, kutta=None, assembly_device="cpu", sensitivity=False):
    """Fixed wake with the same full-span P1 model as the free-wake solver."""
    from panel.p1_lifting_g2 import solve_multi

    data = json.loads(Path(surface).read_text(encoding="utf-8"))
    if data.get("schema") == "dpanel.full_wall.v1":
        from panel.automatic_wake import solve_active_wakes
        model = _automatic_wall(data, reference, wake_panels=1)
        model, state, receipt = solve_active_wakes(model, alpha, kutta=kutta, assembly_device=assembly_device)
        cp = state["cp"]
        field = _full_field(model, cp)
        if sensitivity:
            _sensitivity(field, model, state, assembly_device)
        return dict(mode="fixed", wall_formulation="galerkin", kutta=state["kutta"], wake_selection=receipt,
                    CL=state["CL"], CL_gamma=state["CL_gamma"], lift_area=state["lift_area"],
                    CD=state["CD_pressure"], CM=state["CM_y"], cp=[float(cp.min()), float(cp.max())],
                    reference_area=model.reference_area, residual=state["wall_dual_rms"],
                    seconds=state["solve_seconds"], nonlinear=state["nonlinear"],
                    unknowns=len(state["mu"])+len(state["gamma"]), panels=len(model.faces),
                    warning=("Kutta 解未通过数值判据，仅供诊断。" if any(
                        g["wake_activity"]=="unresolved" for g in state["group_results"]) else None),
                    history=None, group_rows=[dict(group=g["name"], CL_pressure=g["CL_pressure"],
                        CL_gamma=g["CL_gamma"], wake_activity=g["wake_activity"],
                        peak_gamma_over_Uc=g["peak_gamma_over_Uc"]) for g in state["group_results"]],
                    field=field)
    structured = data.get("schema") == "dpanel.grass_fixed_topology.v1"
    model, wing = load_p1_model(surface, data, reference)
    print("P1 Galerkin 固定尾迹（半翼镜像为全翼）", flush=True)
    # kutta=None follows the production closure (panel/p1_lifting_g2.PRODUCTION_KUTTA) so the
    # forward job cannot silently report a different closure than the differentiable path.
    state = solve_multi(model, alpha, kutta=kutta, assembly_device=assembly_device)
    faces = data.get("faces") or []
    cp = state["cp"][:len(faces)]
    vertices = data["coordinates"]
    wake_faces = data.get("wake_faces") or []
    if structured:
        offset = len(vertices)
        vertices = vertices + wing.wake_xyz.tolist()
        wake_faces = (wing.wake_faces + offset).tolist()
    field = dict(vertices=vertices, faces=faces, cp=cp.tolist(),
                 wake_faces=wake_faces, chord=model.reference_chord, mirror=not structured)
    if structured:
        import numpy as np

        half = (len(wing.gamma_y) - 1) // 2
        # make_wing emits upper/lower banks in chord, span, triangle order, then both tip caps.
        strips = np.concatenate((np.arange(half - 1, -1, -1), np.arange(half)))
        face_strips = np.tile(np.repeat(strips, 2), 2 * data["chord_panels"])
        face_strips = np.pad(face_strips, (0, len(faces) - len(face_strips)),
                             constant_values=half - 1)
        field.update(span_edges=wing.gamma_y[half:].tolist(), face_strips=face_strips.tolist())
    rows = []
    for group in state["group_results"]:
        gamma = group["gamma"]
        n = len(gamma)
        rows.append(dict(group=group["name"],
                         gamma=[[i / max(n - 1, 1), float(g)] for i, g in enumerate(gamma)],
                         gamma_sum=group["Gamma_integral"], CL_gamma=group["CL_gamma"],
                         CL_pressure=group["CL_pressure"]))
    if sensitivity:
        _sensitivity(field, model, state, assembly_device)
    nonlinear = state.get("nonlinear") or {}
    warning = None
    if not nonlinear.get("success"):
        warning = "%s Kutta 求解未通过数值终止条件，结果仅供诊断。" % state["kutta"]
    elif nonlinear.get("criteria", {}).get("kutta") is False:
        warning = "后缘压力差 RMS %.3g 超过容差 %.3g，结果仅供诊断。" % (
            nonlinear["pressure_rms"], nonlinear["tolerances"]["pressure_rms"])
    return dict(mode="fixed", wall_formulation=state["wall_formulation"],
                kutta=state["kutta"],
                CL=state["CL"], CL_gamma=state["CL_gamma"],
                lift_area=state["lift_area"],
                reference_area=float(model.reference_area),
                CD=state["CD_pressure"], CM=state["CM_y"],
                cp=[float(cp.min()), float(cp.max())],
                residual=state["wall_dual_rms"],
                nonlinear=nonlinear, warning=warning, seconds=state["solve_seconds"],
                unknowns=len(state["mu"])+len(state["gamma"]), panels=len(faces),
                group_rows=rows, history=None, field=field)


def solve_free(surface, alpha, iterations, reference, wake_method="sheet", kutta=None,
               assembly_device="cpu", sensitivity=False, anderson_m=4, core_radius=.035, diffusion=.04):
    """Steady free wake: the wake shape and mu/Gamma are solved together."""
    from panel.p1_steady_free_wake import solve_steady_free_wake

    data = json.loads(Path(surface).read_text(encoding="utf-8"))
    automatic = data.get("schema") == "dpanel.full_wall.v1"
    if automatic:
        design = (data.get("design") or {}).get("name")
        model = _automatic_wall(data, reference, wake_panels=4 if design == "crm" else 8,
                                wake_chords=4. if design else 12.)
        if not model.groups:
            result = solve_fixed(surface, alpha, reference, kutta, assembly_device)
            result.update(mode="free", wake_method=wake_method, wake_method_requested=wake_method,
                          status="no_sharp_ridge", iterations=0, history=[], converged=None,
                          geometry_stable=None, group_results=[])
            return result
    else:
        model, _ = load_p1_model(surface, data, reference)
    print("自由尾迹: method=%s, alpha=%g, iterations=%d, 每轮同时重解 mu/Gamma" % (wake_method, alpha, iterations),
          flush=True)

    def save(iteration, mesh, state, record):
        cl = record.get("CL")
        jump = record.get("jump_rms")
        print("iter %d: CL=%s jump_rms=%s" % (
            iteration,
            "-" if cl is None else "%+.6f" % float(cl),
            "-" if jump is None else "%.2e" % float(jump)), flush=True)

    requested_method = wake_method
    warning = None
    if wake_method == "filament":
        from panel.p1_filament_free_wake import (resample_structured_wake, structure_cad_wake,
                                                 solve_filament_free_wake)
        if automatic:
            pass
        elif data.get("schema") == "dpanel.grass_fixed_topology.v1":
            model = resample_structured_wake(model, wake_panels=8)
        else:
            try:
                model = structure_cad_wake(model, wake_panels=8)
            except ValueError as error:
                wake_method = "sheet"
                warning = "已改用面片自由尾迹：" + str(error)
                print(warning, flush=True)
    if wake_method == "filament":
        settings = {}
        if automatic and design in ("crm", "tandem"):
            settings["initial_alpha"] = 0.
            if design == "crm":
                settings["bridge_width"] = 1.5
        value = solve_filament_free_wake(model, alpha, iterations=int(iterations),
                    relaxation=0.5, intersection_guard=True,
                    stop_at_engineering=True, core_radius=core_radius, diffusion=diffusion,
                    anderson_m=anderson_m, **settings,
                    save_callback=save,
                    assembly_device=assembly_device, kutta=kutta)
    elif wake_method == "sheet":
        settings = dict(core_radius=core_radius, diffusion=diffusion, wake_device=assembly_device,
                        stop_at_engineering=True, anderson_m=anderson_m)
        if automatic and data.get("design"):
            settings.update(transport="arclength", stop_at_engineering=True)
            if assembly_device == "cuda":
                settings.update(wake_potential_backend="torch", wake_device="cuda", wake_velocity_block=1024)
        value = solve_steady_free_wake(model, alpha, kutta=kutta,
                                       iterations=int(iterations), relaxation=.5,
                                       intersection_guard=True,
                                       save_callback=save, assembly_device=assembly_device, **settings)
    else:
        raise ValueError("未知自由尾迹方法")
    history = []
    for row in value["history"]:
        history.append(dict(iteration=row.get("iteration"), CL=row.get("CL"),
                            accelerated=row.get("accelerated"), load_window_span=row.get("load_window_span"),
                            contacts=row.get("geometry_contacts"),
                            CD=row.get("CD_pressure"), jump_rms=row.get("jump_rms"),
                            map_rms=row.get("map_rms"), step_rms=row.get("step_rms"),
                            raw_map_residual=row.get("raw_map_residual"),
                            normal_slip_rms={k: v["normal_slip_rms"] for k, v in row.get("wakes", {}).items()},
                            pressure_kutta_rms=row.get("pressure_kutta_rms"),
                            engineering_checks=row.get("engineering_checks"),
                            balance_diagnostics=row.get("balance_diagnostics"),
                            balance_checks=row.get("balance_checks"),
                            equilibrium_checks=row.get("equilibrium_checks"),
                            wake_cp_jump_rms={k: v.get("wake_cp_jump_rms") for k, v in row.get("wakes", {}).items()},
                            geometry_update=row.get("orientation_backtracking"),
                            geometry_reason=row.get("geometry_reason"),
                            backtracking_factor=row.get("backtracking_factor", row.get("orientation_backtracking", {}).get("factor")),
                            pre_existing_wall_pairs=row.get("geometry_contacts", {}).get("pre_existing")))
    final = value["state"]
    rows = []
    for result in final.get("group_results", []):
        gamma = [float(v) for v in result["gamma"]]
        n = len(gamma)
        rows.append(dict(group=result["name"],
                         gamma=[[i / max(n - 1, 1), g] for i, g in enumerate(gamma)],
                         gamma_sum=result.get("Gamma_integral"),
                         CL_gamma=result.get("CL_gamma"),
                         CL_pressure=result.get("CL_pressure")))
    field = _full_field(value["mesh"], final["cp"])
    if sensitivity:
        _sensitivity(field, value["mesh"], final, assembly_device)
    last = history[-1] if history else {}
    from panel.wake_far_field import EXTENSION
    return dict(mode="free", extension_chords=EXTENSION, wake_method=wake_method, wake_method_requested=requested_method,
                wall_vertices=len(value["mesh"].xyz),
                transport="arclength" if wake_method=="filament" else settings.get("transport","nodal"),
                warning=warning, wall_formulation=final["wall_formulation"],
                kutta=final["kutta"],
                CL=last.get("CL"), CL_gamma=final["CL_gamma"], lift_area=final["lift_area"],
                reference_area=float(model.reference_area), CD=last.get("CD"),
                CM=final.get("CM_y"), cp=None, residual=None,
                seconds=value.get("seconds"),
                converged=bool(value.get("engineering_converged", value.get("converged"))),
                engineering_converged=bool(value.get("engineering_converged", value.get("converged"))),
                physical_equilibrium=bool(value.get("physical_equilibrium", False)),
                balance_diagnostics=value.get("balance_diagnostics"),
                geometry_stable=(bool(value["geometry_stable"])
                                 if "geometry_stable" in value else None),
                status=value.get("status"), iterations=len(history)-1, history=history,
                group_rows=rows, group_results=_plain(final.get("group_results")),
                field=field, **(dict(
                        wake_selection=dict(candidates=len(model.groups), removed=[])) if automatic else {}))


def _pack_field(batch, row, field, wall_count):
    vertices = field.pop("vertices")
    faces = field.pop("faces")
    if "wall" not in batch:
        batch["wall"] = dict(vertices=vertices[:wall_count], faces=faces)
    elif faces != batch["wall"]["faces"] or vertices[:wall_count] != batch["wall"]["vertices"]:
        raise ValueError("扫角壁面网格不一致")
    row["field"] = dict(field, wake_vertices=vertices[wall_count:])


def _sweep(alphas, solve_one):
    rows = []
    for alpha in alphas:
        try:
            row = solve_one(alpha)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            print(f"α={alpha}° 求解失败：{error}", flush=True)
            row = dict(alpha=alpha, resolved=False, status="failed", error=error)
        rows.append(row)
    if all("error" in row for row in rows):
        raise RuntimeError("全部迎角求解失败：" + rows[0]["error"])
    return rows


def solve_polar(surface, alphas, reference, kutta=None, assembly_device="cpu", *, fields=False):
    from panel.automatic_wake import solve_active_wakes
    from panel.p1_lifting_g2 import FixedWakePolarSolver
    from panel.trefftz_energy_exact import exact_trefftz_piecewise_linear
    data = json.loads(Path(surface).read_text(encoding="utf-8"))
    automatic = data.get("schema") == "dpanel.full_wall.v1"
    model = (_automatic_wall(data, reference, wake_panels=1) if automatic
             else load_p1_model(surface, data, reference)[0])
    start = time.perf_counter()
    cache = {}
    batch = {}
    if not automatic:
        cache[None] = FixedWakePolarSolver(model, kutta=kutta, assembly_device=assembly_device)
    def fixed_at(alpha):
        print(f"固定尾迹 · α={alpha}°", flush=True)
        active = model
        if automatic:
            active, state, receipt = solve_active_wakes(model, alpha, kutta=kutta,
                assembly_device=assembly_device, polar_cache=cache)
        else:
            state, receipt = cache[None].solve(alpha), None
        drag = sum(exact_trefftz_piecewise_linear(g["gamma_y"], [0.,*g["gamma"],0.],
            U=1., density=1., reference_area=model.reference_area)["CDi_ideal"]
            for g in state["group_results"])
        row = dict(alpha=alpha, CL=state["CL"], CDi=drag, CD_pressure=state["CD_pressure"],
                         CM_y=state["CM_y"], wake_selection=receipt,
                   resolved=all(g["wake_activity"]!="unresolved" for g in state["group_results"]))
        if fields:
            row.update(group_rows=[{k:g.get(k) for k in ("name","CL_pressure","CL_gamma")}
                                        for g in state["group_results"]])
            _pack_field(batch, row, _full_field(active, state["cp"]), len(active.xyz))
        batch["kutta"] = state["kutta"]
        return row

    rows = _sweep(alphas, fixed_at)
    setup = sum(s.setup_seconds for s in cache.values())
    return dict(batch, mode="fixed_polar", polar=rows, topologies=len(cache), setup_seconds=setup,
                reference_area=model.reference_area,
                CDi_method="sum_of_ideal_planar_sheets",
                mean_solve_seconds=(time.perf_counter()-start-setup)/len(rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description="one in-process panel solve")
    parser.add_argument("--surface", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--wake", default="fixed", choices=["fixed", "free", "free_filament"])
    parser.add_argument("--wall-formulation", default="galerkin", choices=["galerkin", "p0"],
                        help="P1 uses the Galerkin weak wall form; P0 is a separate fixed-wake solver")
    parser.add_argument("--alpha", type=float, default=4.0)
    parser.add_argument("--alphas", type=float, nargs="+")
    parser.add_argument("--fields", action="store_true")
    parser.add_argument("--anderson-m", type=int, default=4)
    parser.add_argument("--core-radius", type=float, default=.035)
    parser.add_argument("--diffusion", type=float, default=.04)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--reference", default="{}")
    parser.add_argument("--kutta", default="production",
                        choices=["production", "pressure", "potential_jump", "signed_speed"])
    parser.add_argument("--ncpu", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--sensitivity", action="store_true")
    parser.add_argument("--assembly-device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    if not 1 <= args.ncpu <= (os.cpu_count() or 1):
        parser.error("--ncpu must be between 1 and the logical CPU count")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(args.ncpu)
    if args.assembly_device == "cuda":
        if args.wall_formulation != "galerkin":
            parser.error("CUDA assembly requires the P1 Galerkin wall form")
        import torch
        if not torch.cuda.is_available():
            parser.error("--assembly-device cuda requires an available CUDA device")
    kutta = None if args.kutta == "production" else args.kutta
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if args.alphas and (args.wall_formulation != "galerkin" or args.sensitivity):
        parser.error("--alphas requires P1 without sensitivity")
    if args.alphas and args.wake == "fixed":
        result = solve_polar(args.surface, args.alphas, json.loads(args.reference),
                             kutta=kutta, assembly_device=args.assembly_device, fields=args.fields)
    elif args.wake in ("free", "free_filament"):
        if args.wall_formulation == "p0":
            parser.error("p0 is only available for a fixed wake")
        def free_at(alpha):
            return solve_free(Path(args.surface), alpha, args.iterations,
                            json.loads(args.reference),
                            core_radius=args.core_radius, diffusion=args.diffusion, anderson_m=args.anderson_m,
                            wake_method="filament" if args.wake=="free_filament" else "sheet",
                            kutta=kutta, assembly_device=args.assembly_device, sensitivity=args.sensitivity)
        if not args.alphas:
            result = free_at(args.alpha)
        else:
            result = dict(mode="free_polar")

            def free_row(alpha):
                row = free_at(alpha)
                field = row.pop("field")
                if args.fields:
                    n = row.get("wall_vertices", len(field["vertices"]))
                    _pack_field(result, row, field, n)
                row.update(alpha=alpha, CD_pressure=row["CD"], CM_y=row["CM"],
                           resolved=bool(row["converged"]))
                return row

            result["polar"] = _sweep(args.alphas, free_row)
    elif args.wall_formulation == "p0":
        result = solve_fixed_p0(Path(args.surface))
    else:
        result = solve_fixed(Path(args.surface), args.alpha, json.loads(args.reference),
                             kutta=kutta, assembly_device=args.assembly_device, sensitivity=args.sensitivity)
    result["runner_seconds"] = time.time() - started
    result["ncpu"] = args.ncpu
    result["assembly_device"] = args.assembly_device
    (out / "result.json").write_text(json.dumps(_plain(result)), encoding="utf-8")
    if args.alphas:
        print(f"求解完成: {len(args.alphas)} 个迎角", flush=True)
    else:
        print("求解完成: CL=%s" % ("-" if result.get("CL") is None else "%+.6f" % result["CL"]),
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
