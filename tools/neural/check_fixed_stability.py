"""Check fixed-wake sensitivity on COCOANet exterior skins, without making training shards."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from panel.neural.exact_bridge import build_panel_mesh, panel_state_acceptance, solve_exact_panel_outlet
from panel.universal_mesher import mesh_exposed_skin
from tools.neural.cocoanet_io import _half_stl
from tools.neural.precompute_engine import mesh_content_sha16


def _run(job):
    root, case, scale, mach, angles, device, no_bridges = job
    result = dict(case=case, scale=scale, mach=mach, rows=[], no_bridges=no_bridges)
    try:
        folder = root / f"case_{case}"
        area, chord = (float((folder / name).read_text()) for name in ("reference_area_m2.txt", "mac.txt"))
        xyz, faces, meta = mesh_exposed_skin(
            *_half_stl(folder / f"design_{case}.stl"), mesh_scale=scale, half_model=True, return_meta=True)
        result["mesh_sha16"] = mesh_content_sha16(xyz, faces)
        if no_bridges:
            from panel.automatic_wake import candidate_mesh
            from panel.solver_config import load_dpanel_solver_config

            wm = load_dpanel_solver_config().wake_mesh
            mesh = candidate_mesh(
                xyz, faces, reference_area=area, reference_chord=chord, symmetry=True,
                wake_panels=wm.wake_panels, wake_chords=wm.wake_chords, max_wedge_deg=wm.max_wedge_deg,
                min_downstream=wm.min_downstream, unstructured_auto_te=True, continuous_root=False)
        else:
            mesh = build_panel_mesh(xyz, faces, ref_area=area, ref_chord=chord, component_id=meta["face_component_id"])
        if not mesh.half_model:
            raise ValueError("Expected a positive-y half model")
        result.update(faces=len(faces), ridges=[
            dict(name=g.name, y_min=float(g.gamma_y.min()), y_max=float(g.gamma_y.max()),
                 stations=len(g.gamma_y)-2) for g in mesh.groups if g.gamma_y.max() > 0])
    except Exception as exc:
        result["error"] = repr(exc)
        return result
    cache = {}
    for angle in angles:
        row = dict(alpha=angle, accepted=False)
        result["rows"].append(row)
        try:
            _, state, _, _ = solve_exact_panel_outlet(
                mesh, angle, mach=mach, wake_mode="fixed", assembly_device=device,
                solve_device=device, operator_cache=cache, component_id=meta["face_component_id"])
            ok, status, _ = panel_state_acceptance(state, "fixed")
            row.update(status=status)
            loads = {key: float(state[key]) for key in ("CL", "CL_gamma", "CDi", "CD_pressure", "CM_y")}
            if not np.isfinite(list(loads.values())).all():
                raise ValueError("Nonfinite load")
            row.update(accepted=ok, **loads)
        except Exception as exc:
            row["error"] = repr(exc)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, nargs="+", required=True)
    parser.add_argument("--data", type=Path, required=True, help="COCOANet data directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scales", nargs="+", type=float, default=[1., .9, .8])
    parser.add_argument("--angles", nargs="+", type=float, default=[0., 3., 4., 5., 8.])
    parser.add_argument("--mach", type=float, default=.2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--compare-joins", action="store_true", help="Also solve with all automatic ridge joins disabled")
    args = parser.parse_args()
    jobs = [(args.data, case, scale, args.mach, args.angles, args.device, disable)
            for case in args.case for scale in args.scales
            for disable in ([False, True] if args.compare_joins else [False])]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        results = list(pool.map(_run, jobs))
    if args.compare_joins:
        for baseline, control in zip(results[::2], results[1::2]):
            if baseline.get("mesh_sha16") != control.get("mesh_sha16"):
                raise ValueError("Different wall meshes in paired comparison")
    count = sum(row["accepted"] for r in results for row in r["rows"])
    planned = len(jobs)*len(args.angles)
    report = dict(planned=planned, accepted=count, angles=args.angles, results=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"fixed: {count}/{planned} with finite diagnostics; {sum('error' in r for r in results)} mesh failures")


if __name__ == "__main__":
    main()
