"""End-to-end comparison including the first assembly on both sides."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from panel.loft_mesh import PRESETS
from panel.p1_lifting_g2 import FixedWakePolarSolver, solve_multi
from .concept_sweep import tapered_wing, DEVICE


def study(case, out):
    mesh = tapered_wing(PRESETS["design"])
    angles = np.linspace(-5,20,15)
    opts = dict(symmetry=True, assembly_device=DEVICE)
    solve_multi(mesh, 4., **opts)
    start = perf_counter()
    cold = [solve_multi(mesh,a,**opts) for a in angles]
    baseline = perf_counter()-start
    start = perf_counter()
    solver = FixedWakePolarSolver(mesh, **opts)
    warm = [solver.solve(a) for a in angles]
    total = perf_counter()-start
    err = {k:max(abs(x[k]-y[k]) for x,y in zip(cold,warm))
           for k in ("CL","CD_pressure","CM_y")}
    report = dict(case=case, panels=len(mesh.faces), assembly_device=DEVICE, angles=angles.tolist(),
                  baseline_s=baseline, reuse_s=total, speedup=baseline/total,
                  setup_s=solver.setup_seconds, mean_s=(total-solver.setup_seconds)/len(angles),
                  warm_starts=solver.warm_starts, max_error=err,
                  cold_nfev=[r["pressure_nfev"] for r in cold],
                  reuse_nfev=[r["pressure_nfev"] for r in warm])
    print(report)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["taper10"], default="taper10")
    parser.add_argument("--out", type=Path, required=True)
    study(**vars(parser.parse_args()))

