"""Subprocess worker for live Track 1 / Track 2 benchmark solving.

Keeps PyTorch, CUDA contexts, and solver allocator memory strictly out of the
long-lived HTTP server process so the OS reclaims 100% of commit memory as soon
as the solve finishes.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any
import uuid

import numpy as np


def solve_benchmark_track_in_process(
    bench_id: str,
    mesh,
    meta: dict,
    track: str,
    *,
    alpha_deg: float,
    mach: float,
    cache_path: Path,
) -> dict[str, Any]:
    """Solve Track 1 fixed wake (+RANS head) or Track 2 free wake and atomically cache JSON."""
    import torch
    from panel.neural import (
        load_dpanel_solver_config,
        panel_state_acceptance,
        preferred_solve_device,
        solve_exact_panel_outlet,
    )
    from tools.neural.sample_dataset_case import latest_neural_checkpoint_tags, predict_rans_head_on_surface
    from tools.web.benchmarks import _expanded_disk_dicts
    from tools.web.solve_runner import _format_group_rows, _format_history_row
    from tools.web.wake_display import extract_wake_display_overlay

    scfg = load_dpanel_solver_config()
    solver_fp = scfg.fingerprint()
    has_disks = bool(meta.get("default_disks"))
    ckpt_tag = latest_neural_checkpoint_tags() if (track == "track1" and not has_disks) else "none"

    wake_mode = "fixed" if track == "track1" else "free_filament"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    solve_dev = preferred_solve_device(dev)
    if has_disks:
        from panel.actuator_disk import coerce_disks

        disks = coerce_disks(meta["default_disks"])
        if track == "track1":
            from panel.p1_lifting_g2 import solve_multi

            final_mesh = mesh
            state = solve_multi(
                mesh,
                float(alpha_deg),
                kutta="pressure",
                mach=float(mach),
                disks=disks,
                assembly_device=dev,
                device=solve_dev,
            )
        else:
            from panel.p1_filament_free_wake import solve_filament_free_wake

            fw_res = solve_filament_free_wake(
                mesh,
                float(alpha_deg),
                iterations=scfg.free_wake.iterations,
                relaxation=0.4,
                stop_at_engineering=True,
                intersection_guard=True,
                near_wake_mode="w1_strands",
                assembly_device=dev,
                solve_device=solve_dev,
                disks=disks,
                mach=float(mach),
            )
            final_mesh = fw_res["mesh"]
            state = dict(fw_res["state"])
            state["converged"] = bool(fw_res["converged"])
            state["free_wake_iterations"] = int(fw_res["iterations"])
            state["free_wake_status"] = fw_res["status"]
            state["history"] = fw_res.get("history")
            state["balance_diagnostics"] = fw_res.get("balance_diagnostics")
            state["physical_equilibrium"] = fw_res.get("physical_equilibrium")
        cp_arr = np.asarray(state["cp"], dtype=np.float64)
        conv, status, _ = panel_state_acceptance(state, wake_mode)
    else:
        final_mesh, state, _, outlet = solve_exact_panel_outlet(
            mesh,
            float(alpha_deg),
            mach=float(mach),
            wake_mode=wake_mode,
            near_wake_mode=("w1_strands" if wake_mode == "free_filament" else None),
            compute_l2_diagnostics=False,
            assembly_device=dev,
            solve_device=solve_dev,
            solver_config=scfg,
        )
        conv, status, _ = panel_state_acceptance(state, wake_mode)
        cp_arr = outlet.cp[0].detach().cpu().numpy()
    state_cp = dict(state, cp=cp_arr)

    cdi_val = float(state.get("CDi", 0.0) or 0.0)
    if track == "track1" and cdi_val == 0.0 and final_mesh.groups:
        try:
            from panel.p1_lifting_g2 import wake_trefftz_drag

            cdi_val = sum(
                float(wake_trefftz_drag(final_mesh, state["gamma"], float(alpha_deg), g.name)["CDi"])
                for g in final_mesh.groups
            )
        except Exception:
            pass

    w_xyz = np.asarray(final_mesh.xyz, float).tolist()
    w_faces = np.asarray(final_mesh.faces, int).tolist()
    overlay = extract_wake_display_overlay(final_mesh, is_fixed=(track == "track1"))
    wake_verts = overlay["wake_vertices"]
    v_base = len(w_xyz)
    wake_faces = [[int(v) + v_base for v in tri] for tri in overlay["wake_faces"]]

    field_dict: dict[str, Any] = dict(
        vertices=w_xyz + wake_verts,
        faces=w_faces,
        wake_faces=wake_faces,
        wake_strands=overlay.get("wake_strands") or [],
        soft_wake=overlay.get("soft_wake") or [],
        trailing_edges=overlay["trailing_edges"],
        cp=[round(float(v), 5) for v in cp_arr],
        mirror=False,
        chord=float(final_mesh.reference_chord),
    )
    if has_disks:
        field_dict["disks"] = _expanded_disk_dicts(meta["default_disks"])
    rans_pred = None
    dataset_case = None
    if track == "track1" and not has_disks and conv:
        rans_pred = predict_rans_head_on_surface(
            final_mesh, state_cp, float(alpha_deg), mach=float(mach), reynolds=3.0e6
        )
        if rans_pred:
            ex_b = rans_pred.get("exact_bundle")
            fa_b = rans_pred.get("fast_bundle")
            n_wf = len(w_faces)
            if ex_b and isinstance(ex_b.get("fields"), dict):
                for k, v in ex_b["fields"].items():
                    if k not in ("cp", "taps_3d") and isinstance(v, list) and len(v) == n_wf:
                        field_dict[k] = v
            else:
                field_dict["cp_rans_head"] = rans_pred["cp_rans_head"][:n_wf]
                field_dict["cp_delta"] = rans_pred["cp_delta"][:n_wf]
                field_dict["cf_head"] = rans_pred["cf_head"][:n_wf]
            dataset_case = dict(
                case_info=dict(
                    dataset="benchmark_track1",
                    geom_name=str(bench_id),
                    case_name=f"{bench_id}_a{float(alpha_deg):.1f}",
                    split_label="Track 1 白盒固定尾迹 + 代理/RANS头",
                    alpha_deg=float(alpha_deg),
                    mach=float(mach),
                    reynolds=3.0e6,
                    n_faces=n_wf,
                    wake_groups=int(overlay.get("wake_groups", len(final_mesh.groups))),
                    half_model=bool(getattr(final_mesh, "half_model", False)),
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

    payload = dict(
        active_track=track,
        wake_mode=wake_mode,
        near_wake_mode=("w1_strands" if wake_mode == "free_filament" else None),
        solver_fingerprint=solver_fp,
        solver_version=scfg.solver_code_version,
        ckpt_tag=ckpt_tag,
        CL=float(state["CL"]),
        CL_gamma=(None if state.get("CL_gamma") is None else float(state["CL_gamma"])),
        CD_pressure=float(state.get("CD_pressure", 0.0)),
        CD_trefftz=cdi_val,
        CM_y=float(state.get("CM_y", 0.0)),
        converged=bool(conv),
        status=str(status),
        iterations=(int(state.get("free_wake_iterations", 0)) if wake_mode == "free_filament" else None),
        panels=int(len(w_faces)),
        wake_panels=int(len(wake_faces)),
        history=(
            [_format_history_row(r) for r in (state.get("history") or [])]
            if wake_mode == "free_filament"
            else None
        ),
        group_rows=_format_group_rows(state),
        balance_diagnostics=state.get("balance_diagnostics"),
        physical_equilibrium=state.get("physical_equilibrium"),
        propulsion=state.get("propulsion"),
        field=field_dict,
        rans_pred=(
            dict(
                ckpt_name=rans_pred.get("ckpt_name"),
                feature_version=rans_pred.get("feature_version"),
                is_oof=rans_pred.get("is_oof"),
                loads_head=rans_pred.get("loads_head"),
            )
            if rans_pred
            else None
        ),
        dataset_case=dataset_case,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp_path, cache_path)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated Track 1/2 benchmark solve worker")
    parser.add_argument("--bench-id", required=True)
    parser.add_argument("--track", choices=("track1", "track2"), required=True)
    parser.add_argument("--alpha-deg", type=float, required=True)
    parser.add_argument("--mach", type=float, required=True)
    parser.add_argument("--cache-path", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    from tools.web.benchmarks import _canonical_bench_id, build_benchmark_mesh

    canon_id = _canonical_bench_id(args.bench_id)
    mesh, meta = build_benchmark_mesh(canon_id, None)
    payload = solve_benchmark_track_in_process(
        args.bench_id,
        mesh,
        meta,
        args.track,
        alpha_deg=args.alpha_deg,
        mach=args.mach,
        cache_path=Path(args.cache_path),
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
