"""Persistent local JSON-lines RPC worker for live freeAss meshing & Track 1/2 solves.

Keeps PyTorch, Gmsh, and neural checkpoints warm across Web UI clicks while
remaining out-of-process from the HTTP server and leaving D:/3D/Projects/freeAss
100% read-only (no .pyc writes).
"""
from __future__ import annotations

import json
import sys
import time
import traceback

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
from panel.universal_mesher import freeass_spec_to_geometry3d
from panel.wake_far_field import EXTENSION
from tools.neural.contour_preview_mesh import MESHER, from_geometry
from tools.neural.freeass_sampler import sample_freeass_aircraft_spec
from tools.neural.sample_dataset_case import predict_rans_head_on_surface
from tools.web.params import plain as _plain
from tools.web.solve_runner import _format_group_rows, _format_history_row
from tools.web.wake_display import extract_wake_display_overlay

_RPC_PREFIX = "__RPC__:"


def evaluate_freeass_request(req: dict) -> dict:
    t0 = time.perf_counter()
    fam = str(req["family"])
    used_seed = int(req["used_seed"])
    track = str(req.get("track") or "track1")
    mesh_only = bool(req.get("mesh_only", False))
    wake_mode_used = "fixed" if track == "track1" else "free_filament"
    rcfg = load_rans_mesh_smoothing_config()
    scfg = load_dpanel_solver_config()
    spec = sample_freeass_aircraft_spec(fam, seed=used_seed)
    xyz, faces, meta = from_geometry(freeass_spec_to_geometry3d(spec), return_meta=True)
    if mesh_only:
        from tools.neural.sample_dataset_case import _build_preview_payload

        geom_id = str(spec.get("geom_id", f"{fam}_s{used_seed}"))
        out = _build_preview_payload(
            dataset="freeass_showcase",
            geom_name=geom_id,
            case_name=geom_id,
            split_label="freeAss",
            alpha_deg=4.0,
            mach=0.0,
            reynolds=3e6,
            xyz=xyz,
            faces=faces,
            ref_area=spec["reference_area"],
            ref_chord=spec["reference_chord"],
            ref_point=spec.get("reference_point", (0.0, 0.0, 0.0)),
            cp_proj=None,
            loads_true=(None, None, None),
            geom_cases=[],
            export_mode=MESHER,
            t0=t0,
        )
        out.pop("_native", None)
        out.update(source_seed=used_seed, family=spec.get("family", fam))
        return _plain(out)

    q = compute_mesh_quality_metrics(xyz, faces)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    solve_dev = preferred_solve_device(dev)
    active_cm = build_panel_mesh(
        xyz,
        faces,
        ref_area=float(spec["reference_area"]),
        ref_chord=float(spec["reference_chord"]),
        ref_point=tuple(float(v) for v in spec.get("reference_point", [0.0, 0.0, 0.0])),
        symmetry=True,
        solver_config=scfg,
        component_id=meta.get("face_component_id"),
    )
    final_cm, st_fw, _, out_fw = solve_exact_panel_outlet(
        active_cm,
        4.0,
        wake_mode=wake_mode_used,
        compute_l2_diagnostics=False,
        near_wake_mode=("w1_strands" if wake_mode_used == "free_filament" else None),
        compact_fixed_tail=(track == "track1"),
        assembly_device=dev,
        solve_device=solve_dev,
        solver_config=scfg,
    )
    fw_conv, fw_status, _ = panel_state_acceptance(st_fw, wake_mode_used)
    fw_iters = int(st_fw.get("free_wake_iterations", 0))
    if wake_mode_used == "free_filament" and not fw_conv and fw_status == "completed":
        failed = [
            k
            for k, ok in (st_fw.get("history") or [{}])[-1]
            .get("engineering_checks", {"not_converged": False})
            .items()
            if not ok
        ]
        fw_status = "L1 failed: " + ", ".join(failed)
    cp_fw = out_fw.cp[0].detach().cpu().numpy()
    if not np.all(np.isfinite(cp_fw)):
        raise ValueError("Nonfinite panel Cp")
    res = dict(st_fw, cp=cp_fw)
    cdi_val = float(res.get("CDi", 0.0))
    rans_pred = None
    if track == "track1" and fw_conv:
        rans_pred = predict_rans_head_on_surface(
            final_cm, res, 4.0, mach=0.0, reynolds=3.0e6, component_id=meta.get("face_component_id")
        )
    n_hv = (
        int(final_cm.n_half_vertices)
        if getattr(final_cm, "half_model", False) and final_cm.n_half_vertices
        else len(xyz)
    )
    n_hf = (
        int(final_cm.n_half_faces)
        if getattr(final_cm, "half_model", False) and final_cm.n_half_faces
        else len(faces)
    )
    xyz_h = np.asarray(final_cm.xyz[:n_hv], dtype=float)
    faces_h = np.asarray(final_cm.faces[:n_hf], dtype=int)
    cp_wall = [round(float(v), 5) for v in np.asarray(res["cp"], dtype=float)[:n_hf]]
    overlay = extract_wake_display_overlay(final_cm, is_fixed=(wake_mode_used == "fixed"))
    wake_verts = overlay["wake_vertices"]
    wake_faces = [[int(v) + int(len(xyz_h)) for v in tri] for tri in overlay["wake_faces"]]
    hist_rows = (
        [_format_history_row(r) for r in (res.get("history") or [])]
        if wake_mode_used == "free_filament"
        else None
    )
    n_unknowns = int(
        (len(res["mu"]) if res.get("mu") is not None else 0)
        + (len(res["gamma"]) if res.get("gamma") is not None else 0)
    )
    return _plain(
        dict(
            active_track=track,
            family=str(spec.get("family", fam)),
            geom_id=str(spec.get("geom_id", f"{fam}_s{used_seed}")),
            source_seed=int(used_seed),
            sampler_source=str(spec.get("sampler_source", "freeass")),
            scale_m=round(float(spec.get("scale_m", 1.0)), 3),
            counts=spec.get("counts", {}),
            half_model=True,
            mesh_version=str(rcfg.config_version),
            mesher_version=MESHER,
            coordinates=xyz_h.tolist(),
            faces=faces_h.tolist(),
            wake_vertices=wake_verts,
            wake_faces=wake_faces,
            wake_strands=overlay.get("wake_strands") or [],
            soft_wake=overlay.get("soft_wake") or [],
            trailing_edges=overlay["trailing_edges"],
            wake_panels=int(len(wake_faces)),
            reference_area=float(spec["reference_area"]),
            reference_chord=float(spec["reference_chord"]),
            reference_point=[float(v) for v in spec.get("reference_point", [0.0, 0.0, 0.0])],
            alpha_deg=4.0,
            cp=cp_wall,
            rans_pred=rans_pred,
            wake_mode=wake_mode_used,
            fw_converged=fw_conv,
            fw_iterations=fw_iters,
            fw_status=fw_status,
            transport="arclength" if wake_mode_used == "free_filament" else None,
            extension_chords=float(EXTENSION) if wake_mode_used == "free_filament" else None,
            geometry_tol=float(scfg.free_wake.geometry_tol) if wake_mode_used == "free_filament" else None,
            wall_formulation=str(res.get("wall_formulation", "galerkin")),
            kutta=str(res.get("kutta", scfg.free_wake.kutta)),
            residual=float(res["wall_dual_rms"]) if res.get("wall_dual_rms") is not None else None,
            unknowns=n_unknowns,
            group_rows=_format_group_rows(res),
            history=hist_rows,
            balance_diagnostics=res.get("balance_diagnostics"),
            physical_equilibrium=res.get("physical_equilibrium"),
            device_used=dev,
            solve_device=solve_dev,
            wake_groups=int(len(final_cm.groups)),
            watertight=bool(meta["half_stats"]["watertight"]),
            mesh_quality=q,
            seconds=round(time.perf_counter() - t0, 3),
            loads=dict(
                CL=float(res["CL"]),
                CL_gamma=float(res["CL_gamma"]) if res.get("CL_gamma") is not None else None,
                CD_pressure=float(res.get("CD_pressure", 0.0)),
                CDi=cdi_val,
                CM_y=float(res.get("CM_y", 0.0)),
            ),
        )
    )


def serve() -> None:
    print(_RPC_PREFIX + json.dumps({"ready": True}), flush=True)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            print(_RPC_PREFIX + json.dumps({"ok": False, "error": f"bad json: {exc}"}), flush=True)
            continue
        if req.get("cmd") == "shutdown":
            break
        try:
            payload = evaluate_freeass_request(req)
            print(_RPC_PREFIX + json.dumps({"ok": True, "payload": payload}), flush=True)
        except Exception as exc:
            print(
                _RPC_PREFIX + json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()[-1000:]}),
                flush=True,
            )


if __name__ == "__main__":
    if "--serve" in sys.argv:
        serve()
    else:
        raise SystemExit("Usage: python -B -u -m tools.neural.freeass_live_worker --serve")
