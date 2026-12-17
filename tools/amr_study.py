"""Compare face budgets on the same polyhedral wall, with a dense reference."""
import argparse
import json
from pathlib import Path

from panel.adjoint_amr import adaptive_solve
from panel.adaptive_mesh import bisect_wall
import numpy as np
from panel.loft_mesh import PRESETS
from .concept_sweep import tapered_wing, configuration_meshes
from .web.compute_devices import device_metadata


def study(case, out, alpha=8., device="cuda"):
    results = {}
    for name in ("taper10", "tandem"):
        if case not in ("all",name):
            continue
        mesh = (tapered_wing(PRESETS["screen"]) if name=="taper10" else
                dict(configuration_meshes(engineering=True))[name])
        tri = mesh.xyz[mesh.faces]
        medium = bisect_wall(mesh,np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=2).max(axis=1),1.)
        for mode in (("fixed","free_filament") if name=="taper10" else ("free_filament",)):
            curves = results[name+"_"+mode] = {}
            plans = [(mesh,"uniform",1.,3), (mesh,"recovery",.3,2), (mesh,"adjoint",.2,2)]
            plans.extend((medium,strategy,growth,1) for strategy in ("uniform","recovery","adjoint")
                         for growth in (.35,.45,.55))
            for start,strategy,growth,rounds in plans:
                opts = dict(initial_alpha=0.) if name=="tandem" else {}
                r = adaptive_solve(start,alpha,wake_mode=mode,wall_growth=growth,rounds=rounds,
                                   device=device,strategy=strategy,**opts)
                label = strategy if start is mesh else f"{strategy}_medium_{growth:.2f}"
                curves[label] = r["levels"]
                ref = curves["uniform"][-1]
                for row in r["levels"]:
                    for key in ("CL","CD_pressure"):
                        row["error_"+key] = abs(row[key]-ref[key])
                print(name,mode,strategy,[(l["faces"],round(l["CL"],6),round(l["CD_pressure"],6),
                                           l["converged"]) for l in r["levels"]],flush=True)
                out.write_text(json.dumps(dict(alpha=alpha, **device_metadata(device), results=results),indent=2)+"\n")
                if not r["converged"]:
                    raise RuntimeError("unconverged refinement level")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case",choices=["all","taper10","tandem"],default="all")
    p.add_argument("--alpha",type=float,default=8.)
    p.add_argument("--device",default="cuda")
    p.add_argument("--out",type=Path,required=True)
    study(**vars(p.parse_args()))
