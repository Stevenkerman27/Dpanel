"""Finite-core robustness and engineering convergence sweep."""
import argparse
import json
from pathlib import Path

from panel.p1_filament_free_wake import solve_filament_free_wake
from panel.loft_mesh import PRESETS
from .concept_sweep import FREE_ANGLES, tapered_wing
from .material_equilibrium import DEVICE, biplane
from .wake_residual_study import flip_strip


def evaluate(model, alpha, radius=.035, diffusion=.04, *, follow=0, iterations=20,
             aft_load=None, **settings):
    result = solve_filament_free_wake(model, alpha, relaxation=.5, iterations=iterations,
        assembly_device=DEVICE, stop_at_engineering=True, intersection_guard=True,
        core_radius=radius, diffusion=diffusion, continue_steps=follow, **settings)
    history = result["history"]
    h = next((t for t in history if all(t["engineering_checks"].values())), history[-1])
    row = dict(alpha=alpha, radius=radius, diffusion=diffusion, steps=h["iteration"],
               seconds=result["seconds"], L1=result["converged"], status=result["status"],
               raw=h["raw_map_residual"], window=h["load_window_span"])
    aft = max(model.groups, key=lambda g: g.te_xyz[:,0].mean()).name
    for k in ("CL", "CM_y", "CD_pressure"):
        row[k] = h[k]
        row["drift_"+k] = max(abs(t[k]-h[k]) for t in history[h["iteration"]:])
    row["aft_CL"] = next(g["CL_pressure"] for g in h["groups"] if g["name"]==aft)
    if aft_load:
        row["aft_CL"] = aft_load(result["state"])
    row.update(settings, direction_error=h["direction_residual"])
    return row


def study(case, out):
    dense = biplane(10,8)
    models = dict(dense=dense, tip=flip_strip(dense, outer=True), coarse=biplane(6,8),
                  taper10=tapered_wing(PRESETS["design"]))
    rows = []
    out.parent.mkdir(parents=True, exist_ok=True)
    for r,d in [(.035,.04),(.02,.04),(.05,.04),(.035,0.),(.02,0.),(.05,0.)]:
        for name,m in models.items():
            if case not in ("all", name) or (name in ("tip","coarse") and (r,d)!=(.035,.04)):
                continue
            for a in FREE_ANGLES if name=="taper10" and (r,d)==(.035,.04) else [20]:
                row = evaluate(m,a,r,d,follow=5 if name=="dense" and (r,d)==(.035,.04) else 0)
                rows.append(dict(model=name, panels=len(m.faces), **row))
                print(name,a,r,d,row["L1"],round(row["seconds"],2),row["CD_pressure"])
                out.write_text(json.dumps(dict(device=DEVICE,rows=rows),indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case", default="all")
    p.add_argument("--out", type=Path, required=True)
    study(**vars(p.parse_args()))

