"""Run one panel solve in a child process.

The solvers link PyTorch/LAPACK. A faulty native runtime can take the interpreter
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


from tools.web.params import plain as _plain


def _automatic_wall(data, reference, *, wake_panels=6, wake_chords=4., wake_collision_mode="soft_core_w1"):
    from panel.automatic_wake import candidate_mesh

    return candidate_mesh(data["coordinates"], data["faces"],
                          reference_area=reference.get("area", data["reference_area"]),
                          reference_chord=reference.get("chord", data["reference_chord"]),
                          reference_point=reference.get("point", data.get("moment_reference", [0, 0, 0])),
                          wake_panels=wake_panels, wake_chords=wake_chords, symmetry=data.get("symmetry", True),
                          wake_collision_mode=wake_collision_mode)


def _full_field(model, cp, refinement=None, *, is_fixed=True):
    from tools.web.wake_display import extract_wake_display_overlay

    vertices = model.xyz.tolist()
    overlay = extract_wake_display_overlay(
        model,
        is_fixed=is_fixed,
        preserve_topology=(refinement is not None),
    )
    w_offset = len(vertices)
    vertices.extend(overlay["wake_vertices"])
    wakes = [[int(v) + w_offset for v in tri] for tri in overlay["wake_faces"]]
    field = dict(
        vertices=vertices,
        faces=model.faces.tolist(),
        cp=cp.tolist(),
        wake_faces=wakes,
        wake_strands=overlay.get("wake_strands") or [],
        soft_wake=overlay.get("soft_wake") or [],
        trailing_edges=overlay["trailing_edges"],
        mirror=False,
        chord=model.reference_chord,
    )
    if refinement:
        ref_clean = dict(refinement)
        if "refined_wake" in ref_clean and len(ref_clean["refined_wake"]) != len(wakes):
            ref_clean.pop("refined_wake", None)
        field.update(ref_clean)
    return field


def load_p1_model(surface, data, reference):
    from panel.p1_lifting_g1 import from_dpanel_half_surface
    from panel.p1_lifting_g2 import combine_wings, from_grouped_half_surface

    if data.get("schema") == "dpanel.multi_lifting.v1":
        from tools.web.benchmarks import deserialize_multi_mesh
        return deserialize_multi_mesh(data), None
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


def _sensitivity(field, model, state, device, solve_device=None, disks=(), wake_mode=None):
    import numpy as np
    from panel.face_sensitivity import face_sensitivity
    print("计算面元法向敏感性：CL / CD", flush=True)
    disk_inflows = None
    prop = state.get("propulsion") or {}
    if prop.get("disks"):
        disk_inflows = [d["u_inflow"] for d in prop["disks"]]
    loads, fields = face_sensitivity(
        model, state["alpha_deg"], kutta=state["kutta"],
        device=device, solve_device=solve_device, disks=disks,
        disk_inflows=disk_inflows, wake_mode=wake_mode,
    )
    if not np.allclose(loads, [state["CL"], state["CD_pressure"]], atol=2e-6, rtol=2e-5):
        raise ValueError("伴随解与当前载荷不一致，无法显示敏感性")
    field.update({k: v[:len(field["faces"])].tolist() for k,v in fields.items()})
    return field


def validate_amr(amr, wake, kutta, sensitivity):
    if kutta not in (None, "pressure", "production") or sensitivity:
        raise ValueError("自适应加密需要 pressure 闭合，不能同时输出敏感性云图")
    if not isinstance(amr, dict) or set(amr) != {
            "strategy", "objective", "rounds", "wall_growth", "wake_insert_rows"}:
        raise ValueError("请检查自适应加密设置")
    rounds, growth, rows = amr["rounds"], amr["wall_growth"], amr["wake_insert_rows"]
    if (amr["strategy"] not in ("adjoint", "recovery", "uniform")
            or amr["objective"] not in ("CL", "CD_pressure")
            or type(rounds) is not int or not 1 <= rounds <= 5
            or type(growth) not in (float, int) or not 0 <= growth <= 1
            or type(rows) is not int or not 0 <= rows <= 16
            or (wake == "fixed" and rows) or not (growth or rows)):
        raise ValueError("请检查加密策略、目标和预算，至少加密壁面或尾迹之一")


def _adaptive(model, alpha, mode, device, amr, solve_device="cpu", **settings):
    from panel.adjoint_amr import adaptive_solve
    if not model.groups or not model.symmetry or any(g.wake_wall_indices is None for g in model.groups):
        raise ValueError("自适应加密需要对称自动挤出尾迹，请选择设计库中的对称机翼")
    print(f"α={alpha}° 自适应加密：{mode} · {amr['strategy']}", flush=True)
    value = adaptive_solve(model, alpha, wake_mode=mode, device=device, solve_device=solve_device, **amr, **settings)
    # Wall bisection appends midpoints. Wake insertion renumbers entire strips,
    # so propagate interval flags through every split in material order.
    refined_wake = []
    for g in model.groups:
        width = 2 * (len(g.wake_attachment_nodes) - 1)
        flags = [False] * (len(g.wake_faces) // width)
        for level in value["levels"]:
            for index in sorted(level.get("insertions", {}).get(g.name, []), reverse=True):
                flags[index:index+1] = [True, True]
        refined_wake.extend(flag for flag in flags for _ in range(width))
    value["refinement"] = dict(refined=(value["mesh"].faces >= len(model.xyz)).any(axis=1).tolist(),
                               refined_wake=refined_wake)
    for i, level in enumerate(value["levels"]):
        print(f"AMR {i}/{amr['rounds']} 壁面={level['faces']} 尾迹={level['wake_faces']} "
              f"CL={level['CL']:+.6f} 收敛={level['converged']}", flush=True)
    return value


def _attach_track1_neural_fields(out, field, model, state, alpha, mach_val):
    """Optionally attach paired surrogate + RANS head dual-mode bundles on Track 1 fixed wake."""
    try:
        from tools.neural.sample_dataset_case import predict_rans_head_on_surface
        rans_pred = predict_rans_head_on_surface(model, state, float(alpha), mach=float(mach_val), reynolds=3.0e6)
    except Exception:
        return
    if not rans_pred:
        return
    ex_b = rans_pred.get("exact_bundle")
    fa_b = rans_pred.get("fast_bundle")
    n_f = len(field["faces"])
    if ex_b and isinstance(ex_b.get("fields"), dict):
        for k, v in ex_b["fields"].items():
            if k not in ("cp", "taps_3d") and isinstance(v, list) and len(v) == n_f:
                field[k] = v
    else:
        field["cp_rans_head"] = rans_pred["cp_rans_head"][:n_f]
        field["cp_delta"] = rans_pred["cp_delta"][:n_f]
        field["cf_head"] = rans_pred["cf_head"][:n_f]
    out["rans_head"] = dict(
        ckpt_name=rans_pred.get("ckpt_name"),
        feature_version=rans_pred.get("feature_version"),
        is_oof=rans_pred.get("is_oof"),
        loads_head=rans_pred.get("loads_head"),
    )
    out["dataset_case"] = dict(
        case_info=dict(
            dataset="benchmark_track1",
            geom_name=str(out.get("benchmark_id") or "custom"),
            case_name=f"a{float(alpha):.1f}_m{float(mach_val):.2f}",
            alpha_deg=float(alpha),
            mach=float(mach_val),
            reynolds=3.0e6,
            n_faces=n_f,
            wake_groups=len(getattr(model, "groups", ()) or ()),
            half_model=bool(getattr(model, "half_model", False)),
            preview_only=False,
            live_fixed=False,
            has_surface_cp=False,
        ),
        model_info=rans_pred.get("model_info") or {},
        surrogate_info=rans_pred.get("surrogate_info") or {},
        available_head_inputs=rans_pred.get("available_head_inputs") or ["exact"],
        mode_outputs=dict(exact=ex_b, fast=fa_b),
        loads=(ex_b or {}).get("loads") or {},
        metrics=(ex_b or {}).get("metrics") or {},
        guards=(ex_b or {}).get("guards") or {},
    )


def _check_disk_feedback(state):
    prop = state.get("propulsion") or {}
    if prop.get("coupling") == "two_way" and not prop.get("coupling_converged"):
        raise RuntimeError(f"作动盘双向入流未收敛，残差 {prop.get('coupling_residual')}")


def solve_fixed(surface, alpha, reference, kutta=None, assembly_device="cpu", sensitivity=False, amr=None,
                solve_device="cpu", mach=0.0, disks=()):
    """Fixed wake with the same full-span P1 model as the free-wake solver."""
    from panel.actuator_disk import coerce_disks
    from panel.compressibility import fixed_wake_drag_guidance, validate_mach
    from panel.p1_lifting_g2 import solve_multi

    disk_tuple = coerce_disks(disks)
    if amr and disk_tuple:
        raise ValueError("作动盘暂不支持自适应加密")
    mach_val, beta_val = validate_mach(mach)
    if mach_val > 0.0 and disk_tuple:
        raise ValueError("作动盘推进器当前仅支持不可压模式（M=0）")
    data = json.loads(Path(surface).read_text(encoding="utf-8"))
    tier = (data.get("design") or {}).get("config")
    if data.get("schema") == "dpanel.full_wall.v1":
        from panel.automatic_wake import solve_active_wakes
        model = _automatic_wall(
            data, reference, wake_panels=1, wake_collision_mode=("straight" if amr else "soft_core_w1")
        )
        extra = {}
        if amr:
            value = _adaptive(model, alpha, "fixed", assembly_device, amr, solve_device=solve_device)
            model, state, receipt = value["mesh"], value["state"], None
            extra.update(levels=value["levels"], converged=value["converged"])
        else:
            model, state, receipt = solve_active_wakes(model, alpha, kutta=kutta,
                                                       assembly_device=assembly_device,
                                                       solve_device=solve_device,
                                                       mach=mach_val, disks=disk_tuple)
        _check_disk_feedback(state)
        cdi, cdi_method = _drag_with_method(state, model.reference_area)
        guidance = fixed_wake_drag_guidance(panels=len(model.faces), tier=tier)
        print(f"阻力口径提示: {guidance['summary']}", flush=True)
        cp = state["cp"]
        field = _full_field(model, cp, value["refinement"] if amr else None)
        if state.get("propulsion"):
            field["disks"] = state["propulsion"]["disks"]
        if sensitivity:
            _sensitivity(field, model, state, assembly_device, solve_device=solve_device, disks=disk_tuple)
        out = dict(mode="fixed", wall_formulation="galerkin", kutta=state["kutta"], wake_selection=receipt,
                    CL=state["CL"], CL_gamma=state["CL_gamma"], lift_area=state["lift_area"],
                    CD=state["CD_pressure"], CDi=cdi, CDi_method=cdi_method,
                    CM=state["CM_y"], cp=[float(cp.min()), float(cp.max())],
                    mach=mach_val, beta=beta_val,
                    compressibility=state.get("compressibility", "incompressible"),
                    drag_guidance=guidance,
                    reference_area=model.reference_area, residual=state["wall_dual_rms"],
                    seconds=state["solve_seconds"], nonlinear=state["nonlinear"],
                    unknowns=len(state["mu"])+len(state["gamma"]), panels=len(model.faces),
                    warning=("Kutta 解未满足收敛容差。" if any(
                        g["wake_activity"]=="unresolved" for g in state["group_results"]) else None),
                    history=None, group_rows=[dict(group=g["name"], CL_pressure=g["CL_pressure"],
                        CL_gamma=g["CL_gamma"], wake_activity=g["wake_activity"],
                        peak_gamma_over_Uc=g["peak_gamma_over_Uc"]) for g in state["group_results"]],
                    field=field, **extra)
        if state.get("propulsion"):
            out["propulsion"] = state["propulsion"]
        elif not amr and not sensitivity and not disk_tuple:
            _attach_track1_neural_fields(out, field, model, state, alpha, mach_val)
        return out
    if amr:
        raise ValueError("自适应加密需要对称自动挤出尾迹")
    structured = data.get("schema") == "dpanel.grass_fixed_topology.v1"
    multi_lifting = data.get("schema") == "dpanel.multi_lifting.v1"
    model, wing = load_p1_model(surface, data, reference)
    print("P1 Galerkin 固定尾迹（全展标模网格）" if multi_lifting else "P1 Galerkin 固定尾迹（半翼镜像为全翼）", flush=True)
    # kutta=None follows the production closure (panel/p1_lifting_g2.PRODUCTION_KUTTA) so the
    # forward job cannot silently report a different closure than the differentiable path.
    state = solve_multi(model, alpha, kutta=kutta, assembly_device=assembly_device,
                        device=solve_device, mach=mach_val, disks=disk_tuple)
    heights = data.get("trefftz_heights")
    cdi, cdi_method = _drag_with_method(state, model.reference_area, heights)
    span_m = float(data.get("span_m") or (model.xyz[:, 1].max() - model.xyz[:, 1].min()))
    span_eff = (
        float(state["CL_gamma"] ** 2 * model.reference_area / (3.141592653589793 * span_m * span_m * cdi))
        if (span_m > 0 and cdi is not None and cdi > 0) else None
    )
    guidance = fixed_wake_drag_guidance(panels=len(model.faces), tier=tier)
    print(f"阻力口径提示: {guidance['summary']}", flush=True)
    _check_disk_feedback(state)
    faces = data.get("faces") or []
    if multi_lifting:
        cp = state["cp"]
        field = _full_field(model, cp)
    else:
        cp = state["cp"][:len(faces)]
        vertices = data["coordinates"]
        wake_faces = data.get("wake_faces") or []
        if structured:
            offset = len(vertices)
            vertices = vertices + wing.wake_xyz.tolist()
            wake_faces = (wing.wake_faces + offset).tolist()
        from tools.web.wake_display import extract_wake_display_overlay

        overlay = extract_wake_display_overlay(model, is_fixed=True)
        trailing_edges = overlay["trailing_edges"]
        if not structured and not wake_faces and overlay["wake_faces"]:
            import numpy as np

            w_verts = np.asarray(overlay["wake_vertices"], dtype=np.float64)
            w_faces = np.asarray(overlay["wake_faces"], dtype=np.int64)
            keep_w = w_verts[w_faces, 1].mean(axis=1) >= -1e-6
            if np.any(keep_w):
                w_faces_k = w_faces[keep_w]
                u_wv, inv_wv = np.unique(w_faces_k, return_inverse=True)
                w_off = len(vertices)
                vertices = list(vertices) + w_verts[u_wv].tolist()
                wake_faces = (inv_wv.reshape(w_faces_k.shape) + w_off).tolist()
        if not structured:
            from tools.web.wake_display import _clip_polyline_pos_y
            import numpy as np

            clipped_tes = []
            for te in trailing_edges:
                pts_te = np.asarray(te["points"], dtype=np.float64)
                for seg in _clip_polyline_pos_y(pts_te):
                    if len(seg) >= 2:
                        clipped_tes.append({**te, "points": np.round(seg, 5).tolist()})
            trailing_edges = clipped_tes
        field = dict(
            vertices=vertices,
            faces=faces,
            cp=cp.tolist(),
            wake_faces=wake_faces,
            trailing_edges=trailing_edges,
            chord=model.reference_chord,
            mirror=not structured,
        )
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
    if state.get("propulsion"):
        field["disks"] = state["propulsion"]["disks"]
    if sensitivity:
        _sensitivity(field, model, state, assembly_device, solve_device=solve_device, disks=disk_tuple)
    nonlinear = state.get("nonlinear") or {}
    warning = None
    if not nonlinear.get("success"):
        warning = "%s Kutta 求解未达到终止容差。" % state["kutta"]
    elif nonlinear.get("criteria", {}).get("kutta") is False:
        warning = "后缘压力差 RMS %.3g 超过容差 %.3g。" % (
            nonlinear["pressure_rms"], nonlinear["tolerances"]["pressure_rms"])
    out = dict(mode="fixed", wall_formulation=state["wall_formulation"],
                kutta=state["kutta"],
                CL=state["CL"], CL_gamma=state["CL_gamma"],
                lift_area=state["lift_area"],
                reference_area=float(model.reference_area),
                CD=state["CD_pressure"], CDi=cdi, CDi_method=cdi_method,
                span_efficiency=span_eff,
                CM=state["CM_y"],
                mach=mach_val, beta=beta_val,
                compressibility=state.get("compressibility", "incompressible"),
                drag_guidance=guidance,
                cp=[float(cp.min()), float(cp.max())],
                residual=state["wall_dual_rms"],
                nonlinear=nonlinear, warning=warning, seconds=state["solve_seconds"],
                unknowns=len(state["mu"])+len(state["gamma"]), panels=len(faces),
                group_rows=rows, history=None, field=field)
    if state.get("propulsion"):
        out["propulsion"] = state["propulsion"]
    elif not amr and not sensitivity and not disk_tuple:
        _attach_track1_neural_fields(out, field, model, state, alpha, mach_val)
    return out


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_plain(payload)), encoding="utf-8")
    os.replace(tmp, path)


def _attach_runner_meta(result: dict, runner_meta: dict | None) -> dict:
    if not runner_meta:
        return result
    out = dict(result)
    out["runner_seconds"] = time.time() - float(runner_meta["started"])
    out["ncpu"] = runner_meta["ncpu"]
    out["assembly_device"] = runner_meta["assembly_device"]
    out["solve_device"] = runner_meta["solve_device"]
    if runner_meta.get("compute_gpu_name"):
        out["compute_gpu_name"] = runner_meta["compute_gpu_name"]
    return out


def _format_history_row(row: dict) -> dict:
    return dict(
        iteration=row.get("iteration"),
        CL=row.get("CL"),
        accelerated=row.get("accelerated"),
        load_window_span=row.get("load_window_span"),
        contacts=row.get("geometry_contacts"),
        CD=row.get("CD_pressure"),
        jump_rms=row.get("jump_rms"),
        map_rms=row.get("map_rms"),
        step_rms=row.get("step_rms"),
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
        pre_existing_wall_pairs=row.get("geometry_contacts", {}).get("pre_existing"),
    )


def _format_group_rows(final: dict) -> list[dict]:
    rows = []
    for result in final.get("group_results", []):
        gamma = [float(v) for v in result["gamma"]]
        n = len(gamma)
        rows.append(dict(
            group=result["name"],
            gamma=[[i / max(n - 1, 1), g] for i, g in enumerate(gamma)],
            gamma_sum=result.get("Gamma_integral"),
            CL_gamma=result.get("CL_gamma"),
            CL_pressure=result.get("CL_pressure"),
        ))
    return rows


def solve_free(surface, alpha, iterations, reference, wake_method="sheet", kutta=None,
               assembly_device="cpu", sensitivity=False, anderson_m=None, core_radius=None, diffusion=None,
               relaxation=None, amr=None, static_cache=None, solve_device="cpu", disks=(),
               near_wake_mode=None,
               partial_out: Path | None = None, runner_meta: dict | None = None):
    """Steady free wake: the wake shape and mu/Gamma are solved together."""
    if amr and disks:
        raise ValueError("作动盘暂不支持自适应加密")
    from panel.p1_steady_free_wake import solve_steady_free_wake
    from panel.solver_config import load_dpanel_solver_config

    scfg = load_dpanel_solver_config()
    if anderson_m is None:
        anderson_m = scfg.free_wake.anderson_m
    if core_radius is None:
        core_radius = scfg.vortex_core.core_radius
    if diffusion is None:
        diffusion = scfg.vortex_core.diffusion
    if relaxation is None:
        relaxation = scfg.free_wake.relaxation

    data = json.loads(Path(surface).read_text(encoding="utf-8"))
    automatic = data.get("schema") == "dpanel.full_wall.v1"
    if automatic:
        design = (data.get("design") or {}).get("name")
        model = _automatic_wall(data, reference, wake_panels=4 if design == "crm" else 8,
                                wake_chords=4. if design else 12.)
        if not model.groups:
            if amr:
                raise ValueError("未找到可加密的尾迹")
            result = solve_fixed(surface, alpha, reference, kutta, assembly_device, solve_device=solve_device,
                                 disks=disks)
            result.update(mode="free", wake_method=wake_method, wake_method_requested=wake_method,
                          status="no_sharp_ridge", iterations=0, history=[], converged=None,
                          geometry_stable=None, group_results=[])
            return result
    else:
        model, _ = load_p1_model(surface, data, reference)
    print("自由尾迹: method=%s, alpha=%g, iterations=%d, 每轮同时重解 mu/Gamma" % (wake_method, alpha, iterations),
          flush=True)

    requested_method = wake_method
    warning = None
    if wake_method == "filament":
        from panel.p1_filament_free_wake import (resample_structured_wake, structure_cad_wake,
                                                 structured_wake, solve_filament_free_wake)
        if automatic:
            pass
        elif data.get("schema") == "dpanel.multi_lifting.v1":
            try:
                for g in model.groups:
                    structured_wake(g)
                wlen = (4.5 * model.reference_chord) if disks else None
                model = resample_structured_wake(model, wake_panels=8, wake_length=wlen)
            except ValueError:
                try:
                    model = structure_cad_wake(model, wake_panels=8)
                except ValueError as error:
                    wake_method = "sheet"
                    warning = "已改用面片自由尾迹：" + str(error)
                    print(warning, flush=True)
        elif data.get("schema") == "dpanel.grass_fixed_topology.v1":
            wlen = (4.5 * model.reference_chord) if disks else None
            model = resample_structured_wake(model, wake_panels=8, wake_length=wlen)
        else:
            try:
                model = structure_cad_wake(model, wake_panels=8)
            except ValueError as error:
                wake_method = "sheet"
                warning = "已改用面片自由尾迹：" + str(error)
                print(warning, flush=True)

    live_history: list[dict] = []
    live_transport = "arclength" if (amr or wake_method == "filament" or (automatic and data.get("design"))) else "nodal"

    def save(iteration, mesh, state, record):
        cl = record.get("CL")
        jump = record.get("jump_rms")
        print("iter %d: CL=%s jump_rms=%s" % (
            iteration,
            "-" if cl is None else "%+.6f" % float(cl),
            "-" if jump is None else "%.2e" % float(jump)), flush=True)
        if partial_out is not None and not amr:
            live_history.append(_format_history_row(record))
            try:
                from panel.wake_far_field import EXTENSION
                snap_field = _full_field(mesh, state["cp"], is_fixed=False)
                if state.get("propulsion"):
                    snap_field["disks"] = state["propulsion"]["disks"]
                last_rec = live_history[-1]
                snap = dict(
                    mode="free",
                    extension_chords=EXTENSION,
                    wake_method=wake_method,
                    wake_method_requested=requested_method,
                    wall_vertices=len(mesh.xyz),
                    levels=None,
                    panels=len(mesh.faces),
                    geometry_tol=0.002,
                    transport=live_transport,
                    warning=warning,
                    wall_formulation=state["wall_formulation"],
                    kutta=state["kutta"],
                    CL=last_rec.get("CL"),
                    CL_gamma=state["CL_gamma"],
                    lift_area=state["lift_area"],
                    reference_area=float(model.reference_area),
                    CD=last_rec.get("CD"),
                    CM=state.get("CM_y"),
                    cp=None,
                    residual=None,
                    seconds=record.get("elapsed_seconds"),
                    converged=False,
                    engineering_converged=False,
                    physical_equilibrium=False,
                    balance_diagnostics=record.get("balance_diagnostics"),
                    geometry_stable=None,
                    status="cancelled",
                    partial=True,
                    cancelled=True,
                    completed_iterations=int(iteration),
                    requested_iterations=int(iterations),
                    iterations=len(live_history) - 1,
                    history=list(live_history),
                    group_rows=_format_group_rows(state),
                    group_results=_plain(state.get("group_results")),
                    field=snap_field,
                    **(dict(wake_selection=dict(candidates=len(model.groups), removed=[])) if automatic else {}),
                )
                if state.get("propulsion"):
                    snap["propulsion"] = state["propulsion"]
                _write_json_atomic(partial_out, _attach_runner_meta(snap, runner_meta))
            except Exception:
                pass
    settings = dict(iterations=int(iterations), core_radius=core_radius, diffusion=diffusion,
                    anderson_m=anderson_m, save_callback=save, kutta=kutta)
    if automatic and design in ("crm", "tandem"):
        settings["initial_alpha"] = 0.
        if design == "crm":
            settings["bridge_width"] = 1.5
    if wake_method == "filament":
        solver = solve_filament_free_wake
        eff_nw_mode = (
            "full_sheet" if amr
            else ("w1_strands" if near_wake_mode is None else str(near_wake_mode))
        )
        settings["near_wake_mode"] = eff_nw_mode
    elif wake_method == "sheet":
        solver = solve_steady_free_wake
        if amr or (automatic and data.get("design")):
            if str(assembly_device).startswith("cuda"):
                settings.update(wake_potential_backend="torch", wake_velocity_block=1024)
            if not amr:
                settings["transport"] = "arclength"
        if not amr:
            settings["wake_device"] = assembly_device
    else:
        raise ValueError("未知自由尾迹方法")
    if amr:
        value = _adaptive(model, alpha, "free_" + wake_method, assembly_device, amr,
                          solve_device=solve_device, **settings)
    else:
        if static_cache is not None and "ops" in static_cache:
            settings["static_operators"] = static_cache["ops"]
        value = solver(model, alpha, relaxation=relaxation, intersection_guard=True, stop_at_engineering=True,
                       assembly_device=assembly_device, solve_device=solve_device, disks=disks, **settings)
        if static_cache is not None and "ops" not in static_cache and "static_operators" in value:
            static_cache["ops"] = value["static_operators"]
    history = [_format_history_row(row) for row in value["history"]]
    final = value["state"]
    rows = _format_group_rows(final)
    field = _full_field(value["mesh"], final["cp"], value.get("refinement"), is_fixed=False)
    if final.get("propulsion"):
        field["disks"] = final["propulsion"]["disks"]
    if sensitivity:
        sens_mode = ("free_filament" if wake_method == "filament"
                     else ("free_sheet" if core_radius is not None else "fixed"))
        _sensitivity(field, value["mesh"], final, assembly_device, solve_device=solve_device,
                     disks=disks, wake_mode=sens_mode)
    last = history[-1] if history else {}
    from panel.wake_far_field import EXTENSION
    out = dict(mode="free", extension_chords=EXTENSION, wake_method=wake_method, wake_method_requested=requested_method,
                near_wake_mode=settings.get("near_wake_mode"),
                wall_vertices=len(value["mesh"].xyz),
                levels=value.get("levels"), panels=len(value["mesh"].faces),
                geometry_tol=value.get("engineering_tolerances", {}).get("geometry_tol"),
                transport="arclength" if amr or wake_method=="filament" else settings.get("transport","nodal"),
                warning=warning, wall_formulation=final["wall_formulation"],
                kutta=final["kutta"],
                CL=final.get("CL", last.get("CL")), CL_gamma=final["CL_gamma"], lift_area=final["lift_area"],
                reference_area=float(model.reference_area), CD=final.get("CD_pressure", last.get("CD")),
                CM=final.get("CM_y"), cp=None, residual=None,
                seconds=value.get("total_seconds", value.get("seconds")),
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
    if final.get("propulsion"):
        out["propulsion"] = final["propulsion"]
    return out


def _pack_field(batch, row, field, wall_count):
    vertices = field.pop("vertices")
    faces = field.pop("faces")
    if "wall" not in batch:
        batch["wall"] = dict(vertices=vertices[:wall_count], faces=faces)
    elif faces != batch["wall"]["faces"] or vertices[:wall_count] != batch["wall"]["vertices"]:
        raise ValueError("扫角壁面网格不一致")
    row["field"] = dict(field, wake_vertices=vertices[wall_count:])


def _sweep(alphas, solve_one, *, on_row=None):
    rows = []
    for alpha in alphas:
        try:
            row = solve_one(alpha)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            print(f"α={alpha}° 求解失败：{error}", flush=True)
            row = dict(alpha=alpha, resolved=False, status="failed", error=error)
        rows.append(row)
        if on_row is not None:
            on_row(rows)
    if all("error" in row for row in rows):
        raise RuntimeError("全部迎角求解失败：" + rows[0]["error"])
    return rows


def _drag_with_method(state, area, heights=None):
    groups = state.get("group_results") or []
    if not groups:
        return 0.0, "exact_trefftz_multi_sheet"
    if heights and len(heights) == len(groups) > 1:
        from tools.euler_span_efficiency import ideal_parallel_drag
        return ideal_parallel_drag(groups, heights, area), "parallel_mutual_sheets"
    if all("trefftz_p0" in g and "trefftz_p1" in g and "trefftz_dgamma" in g for g in groups):
        from panel.trefftz_energy_exact import exact_trefftz_multi_sheet
        res = exact_trefftz_multi_sheet(groups, U=1.0, density=1.0, reference_area=area)
        return float(res["CDi_ideal"]), str(res["method"])
    import numpy as np
    from panel.trefftz_energy_exact import exact_trefftz_piecewise_linear
    total = 0.0
    for g in groups:
        y = np.asarray(g["gamma_y"], float)
        if y.ndim != 1 or len(y) < 3 or not np.all(np.diff(y) > 1e-12):
            return None, "unavailable"
        total += float(exact_trefftz_piecewise_linear(
            y, [0., *g["gamma"], 0.], U=1., density=1., reference_area=area)["CDi_ideal"])
    method = "exact_trefftz_planar_sheet" if len(groups) == 1 else "self_only_planar_sum_no_mutual"
    return total, method


def _drag(state, area, heights=None):
    cdi, _ = _drag_with_method(state, area, heights)
    return cdi


def solve_polar(surface, alphas, reference, kutta=None, assembly_device="cpu", *, fields=False,
                solve_device="cpu", mach=0.0, disks=(),
                partial_out: Path | None = None, runner_meta: dict | None = None):
    from panel.actuator_disk import coerce_disks
    from panel.automatic_wake import solve_active_wakes
    from panel.compressibility import fixed_wake_drag_guidance, validate_mach
    from panel.p1_lifting_g2 import FixedWakePolarSolver
    disk_tuple = coerce_disks(disks)
    mach_val, beta_val = validate_mach(mach)
    if mach_val > 0.0 and disk_tuple:
        raise ValueError("作动盘推进器当前仅支持不可压模式（M=0）")
    data = json.loads(Path(surface).read_text(encoding="utf-8"))
    tier = (data.get("design") or {}).get("config")
    automatic = data.get("schema") == "dpanel.full_wall.v1"
    model = (_automatic_wall(data, reference, wake_panels=1, wake_collision_mode="soft_core_w1") if automatic
             else load_p1_model(surface, data, reference)[0])
    guidance = fixed_wake_drag_guidance(panels=len(model.faces), tier=tier)
    print(f"阻力口径提示: {guidance['summary']}", flush=True)
    start = time.perf_counter()
    cache = {}
    batch = {}
    if not automatic:
        cache[None] = FixedWakePolarSolver(model, kutta=kutta, assembly_device=assembly_device,
                                           device=solve_device, mach=mach_val, disks=disk_tuple)
    heights = data.get("trefftz_heights")
    cdi_method = (
        "parallel_mutual_sheets"
        if (heights and len(heights) == len(model.groups) > 1)
        else "exact_trefftz_multi_sheet"
    )
    def fixed_at(alpha):
        nonlocal cdi_method
        print(f"固定尾迹 · α={alpha}°" + (f" · M={mach_val:g}" if mach_val > 0 else ""), flush=True)
        active = model
        if automatic:
            active, state, receipt = solve_active_wakes(model, alpha, kutta=kutta,
                assembly_device=assembly_device, solve_device=solve_device,
                polar_cache=cache, mach=mach_val, disks=disk_tuple)
        else:
            state, receipt = cache[None].solve(alpha, disks=disk_tuple), None
        drag, row_method = _drag_with_method(state, model.reference_area, heights)
        if not heights:
            cdi_method = row_method
        row = dict(alpha=alpha, CL=state["CL"], CDi=drag, CD_pressure=state["CD_pressure"],
                         CM_y=state["CM_y"], wake_selection=receipt,
                   resolved=(all(g["wake_activity"]!="unresolved" for g in state["group_results"])
                             and (state.get("propulsion") or {}).get("coupling_converged", True)))
        if state.get("propulsion"):
            row["propulsion"] = state["propulsion"]
        if fields:
            row.update(group_rows=[{k:g.get(k) for k in ("name","CL_pressure","CL_gamma")}
                                        for g in state["group_results"]])
            field = _full_field(active, state["cp"])
            if state.get("propulsion"):
                field["disks"] = state["propulsion"]["disks"]
            _pack_field(batch, row, field, len(active.xyz))
        batch["kutta"] = state["kutta"]
        return row

    def _save_partial_polar(rows_so_far):
        if partial_out is None or not rows_so_far or all("error" in r for r in rows_so_far):
            return
        try:
            setup_now = sum(s.setup_seconds for s in cache.values())
            snap = dict(
                batch,
                mode="fixed_polar",
                polar=list(rows_so_far),
                topologies=len(cache),
                setup_seconds=setup_now,
                reference_area=model.reference_area,
                mach=mach_val,
                beta=beta_val,
                compressibility=("incompressible" if mach_val == 0.0 else "gothert_prandtl_glauert"),
                drag_guidance=guidance,
                CDi_method=cdi_method,
                mean_solve_seconds=max(0.0, time.perf_counter() - start - setup_now) / len(rows_so_far),
                partial=True,
                cancelled=True,
                completed_angles=len(rows_so_far),
                requested_angles=len(alphas),
            )
            _write_json_atomic(partial_out, _attach_runner_meta(snap, runner_meta))
        except Exception:
            pass

    rows = _sweep(alphas, fixed_at, on_row=_save_partial_polar)
    setup = sum(s.setup_seconds for s in cache.values())
    return dict(batch, mode="fixed_polar", polar=rows, topologies=len(cache), setup_seconds=setup,
                reference_area=model.reference_area,
                mach=mach_val, beta=beta_val,
                compressibility=("incompressible" if mach_val == 0.0 else "gothert_prandtl_glauert"),
                drag_guidance=guidance,
                CDi_method=cdi_method,
                mean_solve_seconds=(time.perf_counter()-start-setup)/len(rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description="one in-process panel solve")
    parser.add_argument("--surface", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--wake", default="fixed", choices=["fixed", "free", "free_filament"])
    parser.add_argument("--near-wake-mode", default=None,
                        choices=["w1_strands", "full_sheet", "obstacle_adaptive", "fixed_rows"])
    parser.add_argument("--wall-formulation", default="galerkin", choices=["galerkin"],
                        help="P1 Galerkin weak wall form (sole supported formulation)")
    parser.add_argument("--alpha", type=float, default=4.0)
    parser.add_argument("--alphas", type=float, nargs="+")
    parser.add_argument("--mach", type=float, default=0.0,
                        help="Subsonic Mach number in [0, 0.7] for Gothert/Prandtl-Glauert scaling (fixed wake)")
    parser.add_argument("--disks", default="[]",
                        help="JSON list of ActuatorDisk specifications")
    parser.add_argument("--fields", action="store_true")
    parser.add_argument("--amr", type=json.loads)
    parser.add_argument("--anderson-m", type=int, default=None)
    parser.add_argument("--core-radius", type=float, default=None)
    parser.add_argument("--diffusion", type=float, default=None)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--reference", default="{}")
    parser.add_argument("--kutta", default="production",
                        choices=["production", "pressure", "potential_jump", "signed_speed"])
    parser.add_argument("--ncpu", type=int, default=min(16, max(4, (os.cpu_count() or 1) // 2)))
    parser.add_argument("--sensitivity", action="store_true")
    parser.add_argument("--assembly-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--solve-device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    if not 1 <= args.ncpu <= (os.cpu_count() or 1):
        parser.error("--ncpu must be between 1 and the logical CPU count")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(args.ncpu)
    import torch
    torch.set_num_threads(args.ncpu)
    if args.assembly_device == "cuda" or args.solve_device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA requested but no CUDA device is available")
    from panel.actuator_disk import coerce_disks
    try:
        disk_tuple = coerce_disks(json.loads(args.disks))
    except Exception as exc:
        parser.error(f"无效作动盘配置: {exc}")
    if args.mach != 0.0:
        from panel.compressibility import validate_mach
        try:
            validate_mach(args.mach)
        except ValueError as exc:
            parser.error(str(exc))
        if args.wake != "fixed" or args.amr is not None or args.sensitivity or disk_tuple:
            parser.error("马赫数 Prandtl-Glauert/Gothert 压缩性缩放当前仅支持无作动盘的固定尾迹 P1 求解（不含 AMR/敏感性）")
    kutta = None if args.kutta == "production" else args.kutta
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    partial_path = out / "partial_result.json"
    started = time.time()
    gpu_name = None
    if "cuda" in (args.assembly_device, args.solve_device):
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    runner_meta = dict(
        started=started,
        ncpu=args.ncpu,
        assembly_device=args.assembly_device,
        solve_device=args.solve_device,
        compute_gpu_name=gpu_name,
    )
    if args.alphas and args.sensitivity:
        parser.error("--alphas requires P1 without sensitivity")
    if args.amr is not None:
        validate_amr(args.amr, args.wake, kutta, args.sensitivity)
        kutta = "pressure"
    if args.alphas and args.wake == "fixed" and not args.amr:
        result = solve_polar(args.surface, args.alphas, json.loads(args.reference),
                             kutta=kutta, assembly_device=args.assembly_device,
                             solve_device=args.solve_device, fields=args.fields,
                             mach=args.mach, disks=disk_tuple,
                             partial_out=partial_path, runner_meta=runner_meta)
    elif args.amr or args.wake in ("free", "free_filament"):
        free_static_cache = {} if (args.alphas and not args.amr and args.wake != "fixed") else None
        def solve_at(alpha, *, single_partial: Path | None = None):
            if args.wake == "fixed":
                return solve_fixed(args.surface, alpha, json.loads(args.reference),
                                   kutta, args.assembly_device, amr=args.amr,
                                   solve_device=args.solve_device, disks=disk_tuple)
            return solve_free(Path(args.surface), alpha, args.iterations,
                            json.loads(args.reference), amr=args.amr,
                            core_radius=args.core_radius, diffusion=args.diffusion, anderson_m=args.anderson_m,
                            wake_method="filament" if args.wake=="free_filament" else "sheet",
                            near_wake_mode=args.near_wake_mode,
                            kutta=kutta, assembly_device=args.assembly_device,
                            solve_device=args.solve_device, sensitivity=args.sensitivity,
                            static_cache=free_static_cache, disks=disk_tuple,
                            partial_out=single_partial, runner_meta=runner_meta)
        if not args.alphas:
            result = solve_at(args.alpha, single_partial=partial_path)
        else:
            result = dict(mode="fixed_polar" if args.wake == "fixed" else "free_polar")

            def polar_row(alpha):
                row = solve_at(alpha)
                field = row.pop("field")
                if args.fields and args.amr:
                    row["field"] = field
                elif args.fields:
                    n = row.get("wall_vertices", len(field["vertices"]))
                    _pack_field(result, row, field, n)
                row.update(alpha=alpha, CD_pressure=row["CD"], CM_y=row["CM"],
                           resolved=bool(row["converged"]))
                return row

            def _save_partial_free_polar(rows_so_far):
                if not rows_so_far or all("error" in r for r in rows_so_far):
                    return
                try:
                    snap = dict(
                        result,
                        polar=list(rows_so_far),
                        partial=True,
                        cancelled=True,
                        completed_angles=len(rows_so_far),
                        requested_angles=len(args.alphas),
                    )
                    _write_json_atomic(partial_path, _attach_runner_meta(snap, runner_meta))
                except Exception:
                    pass

            result["polar"] = _sweep(args.alphas, polar_row, on_row=_save_partial_free_polar)
    else:
        extra = dict(solve_device=args.solve_device) if args.solve_device != "cpu" else {}
        if args.mach != 0.0:
            extra["mach"] = args.mach
        if disk_tuple:
            extra["disks"] = disk_tuple
        result = solve_fixed(Path(args.surface), args.alpha, json.loads(args.reference),
                             kutta=kutta, assembly_device=args.assembly_device,
                             sensitivity=args.sensitivity, **extra)
    result = _attach_runner_meta(result, runner_meta)
    _write_json_atomic(out / "result.json", result)
    partial_path.unlink(missing_ok=True)
    if args.alphas:
        print(f"求解完成: {len(args.alphas)} 个迎角", flush=True)
    else:
        print("求解完成: CL=%s" % ("-" if result.get("CL") is None else "%+.6f" % result["CL"]),
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
