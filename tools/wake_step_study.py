"""Engineering stop, post-stop drift and fixed/free differences for wake step guards."""
import argparse
import json
from pathlib import Path

from panel.loft_mesh import PRESETS
from .concept_sweep import FREE_ANGLES, tapered_wing
from .material_equilibrium import DEVICE, biplane, equilibrium
from .wake_residual_study import flip_strip


def measure(mesh, alpha, fixed_span=False, **settings):
    options = dict(transport="nodal" if fixed_span else "edge", fixed_span=fixed_span,
                   relaxation=.5, geometry_tol=.002, stop_at_equilibrium=False)
    options.update(settings)
    result = equilibrium(mesh, alpha, iterations=53, stop_at_engineering=True, continue_steps=5, **options)
    h = result["history"]
    last = next((s for s in h if all(s["engineering_checks"].values())), h[-1])
    seconds = result["seconds"] if last is h[-1] else last["elapsed_seconds"]
    aft = max(mesh.groups, key=lambda g: g.te_xyz[:, 0].mean()).name

    def loads(step):
        values = {k: step[k] for k in ("CL", "CD_pressure", "CM_y")}
        if len(mesh.groups) > 1:
            values["aft_CL"] = next(g["CL_pressure"] for g in step["groups"] if g["name"] == aft)
        return values

    row = dict(alpha=alpha, fixed_span=fixed_span, seconds=seconds, steps=last["iteration"],
               L1=all(last["engineering_checks"].values()), status=result["status"],
               raw=max(last["raw_map_residual"].values()), checks=last["engineering_checks"],
               fixed=loads(h[0]), last=loads(last), window=last["load_window_span"],
               L2=last["balance_diagnostics"], reason=last.get("orientation_backtracking", {}).get("reason"))
    row["intersection"] = last.get("geometry_contacts", {}).get("intersection_pair")
    row["contacts"] = sum(s.get("geometry_contacts", {}).get("violations_count", 0) for s in h)
    if row["intersection"]:
        row["at_endpoint"] = last["geometry_contacts"]["at_endpoint"]
    row["min_local_factor"] = min((g["min_factor"] for s in h
                                   for g in s.get("orientation_diagnostics", {}).values()), default=1.)
    if row["L1"]:
        follow = h[last["iteration"]:]
        row["drift"] = {k: max(abs(t[k]-last[k]) for t in follow)
                        for k in ("CL", "CD_pressure", "CM_y")}
        row["continued"] = result["engineering_converged"] and len(follow) == 6
    print(alpha, fixed_span, row["status"], row["L1"], row["steps"], round(seconds, 2), flush=True)
    return row


def study(case, out):
    dense = biplane(10, 8)
    cases = dict(dense=(dense, FREE_ANGLES), taper10=(tapered_wing(PRESETS["design"]), FREE_ANGLES),
                 coarse=(biplane(6, 8), (20,)), tip=(flip_strip(dense, outer=True), (20,)))
    if case == "arc":
        cases = dict(stream=(biplane(6, 12), FREE_ANGLES), plain=(biplane(6, 12), (20,)),
                     dense=(dense, (20,)), coarse=cases["coarse"], tip=cases["tip"])
    data = dict(device=DEVICE, results={})
    out.parent.mkdir(parents=True, exist_ok=True)
    for name, (mesh, angles) in cases.items():
        if case not in ("all", "arc", name):
            continue
        rows = []
        data["results"][name] = dict(panels=len(mesh.faces), rows=rows)
        for alpha in angles:
            if case == "arc":
                rows.append(measure(mesh, alpha, transport="arclength",
                                    anderson_m=0 if name == "plain" else 4))
                out.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
                continue
            rows.append(measure(mesh, alpha))
            if not rows[-1]["L1"]:
                rows.append(measure(mesh, alpha, True))
            out.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("all", "arc", "dense", "taper10", "coarse", "tip"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    study(args.case, args.out)
