"""Open-boundary regression on the Web BWB surface and engineering wings."""
import argparse
import json
from pathlib import Path

import numpy as np

from panel.p1_filament_free_wake import solve_filament_free_wake, audit_nonadjacent_intersections
from panel.p1_steady_free_wake import solve_steady_free_wake
from panel.wake_far_field import rows
from tools.web.solve_runner import _automatic_wall


def evaluate(mesh, alpha, method):
    kwargs = dict(iterations=32, relaxation=.5, intersection_guard=True,
                  assembly_device="cuda", stop_at_engineering=True, continue_steps=5)
    if method == "sheet":
        result = solve_steady_free_wake(mesh, alpha, core_radius=.035, diffusion=.04,
                                       transport="arclength", wake_device="cuda", **kwargs)
    else:
        result = solve_filament_free_wake(mesh, alpha, **kwargs)
    h = result["history"]
    first = next((i for i,r in enumerate(h) if all(r["engineering_checks"].values())), None)
    groups = result["mesh"].groups
    g = max(groups, key=lambda g: len(g.wake_xyz))
    x = g.wake_xyz[rows(g)]
    d = np.diff(x[:,np.argmin(abs(x[0,:,1]))], axis=0)
    angles = np.degrees(np.arctan2(d[:,2], d[:,0]))
    keys = ("CL", "CD_pressure", "CM_y")
    return dict(alpha=alpha, method=method, faces=len(mesh.faces), L1=bool(result["converged"]),
                first=first, steps=len(h)-1, checks=h[-1]["engineering_checks"],
                angles=angles.tolist(), seconds=result["seconds"],
                intersections=sum(bool(audit_nonadjacent_intersections(g.wake_xyz,g.wake_faces))
                                  for g in groups),
                loads={k:h[-1][k] for k in keys},
                drift={k:max(abs(r[k]-h[first][k]) for r in h[first:first+6]) for k in keys}
                if first is not None and len(h)>first+5 else None)


def controls():
    from tools.concept_sweep import configuration_meshes, FREE_ANGLES, tapered_wing
    from tools.material_equilibrium import biplane
    from tools.wake_core_study import evaluate as measure
    from tools.wake_residual_study import flip_strip
    from panel.loft_mesh import PRESETS
    from panel.p1_lifting_g2 import solve_multi

    dense = biplane(10, 8)
    models = dict(configuration_meshes(engineering=True))
    models.update(taper10=tapered_wing(PRESETS["design"]), dense=dense,
                  tip=flip_strip(dense, outer=True), coarse=biplane(6,8))
    for name,mesh in models.items():
        for a in FREE_ANGLES if name in ("taper10","tandem","swept30","canard") else (20,):
            options = dict(initial_alpha=0.) if name=="tandem" else {}
            row = measure(mesh, a, follow=5 if name=="dense" else 0, **options)
            if name=="tandem" and a==12:
                fixed = solve_multi(mesh, a, assembly_device="cuda")
                aft = max(mesh.groups, key=lambda g:g.te_xyz[:,0].mean()).name
                row["fixed"] = dict(CM_y=fixed["CM_y"], aft_CL=next(
                    g["CL_pressure"] for g in fixed["group_results"] if g["name"]==aft))
            yield dict(model=name, **row)
    for radius in (.02,.05):
        yield dict(model="dense", **measure(dense, 20, radius))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", choices=["filament","sheet","all","controls"], default="all")
    p.add_argument("--surface", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.case == "controls":
        results = []
        for row in controls():
            results.append(row)
            args.out.write_text(json.dumps(results, indent=2)+"\n")
        return
    data = json.loads(args.surface.read_text())
    results = json.loads(args.out.read_text()) if args.resume and args.out.exists() else []
    for method in ("filament","sheet"):
        if args.case not in ("all",method):
            continue
        for length,alpha in [(4,16),(4,8),(4,12),(12,16)]:
            if any((r["method"], r["length"], r["alpha"]) == (method,length,alpha) for r in results):
                continue
            print(method, length, alpha, flush=True)
            mesh = _automatic_wall(data, {}, wake_panels=2*length, wake_chords=length)
            r = dict(length=length, **evaluate(mesh, alpha, method))
            print(r, flush=True)
            results.append(r)
            args.out.write_text(json.dumps(results, indent=2, default=float)+"\n")


if __name__ == "__main__":
    main()
