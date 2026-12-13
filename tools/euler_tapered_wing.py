"""Compare absolute loads on the nominal Chao & van Dam baseline wing."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import combine_wings, solve_multi
from tools.euler_span_efficiency import ideal_parallel_drag


def baseline_mesh(ref, nc, ns):
    span, taper = ref["span_over_root_chord"], ref["taper"]
    wing = make_wing(chord_panels=nc, span_panels=ns, span=span, wake_panels=4, wake_length=20.)
    x, y, z = wing.xyz.T
    chord = 1.-(1.-taper)*abs(2*y/span)
    xyz = np.column_stack((1.+(x-1.)*chord, y, z*chord))
    return combine_wings([replace(wing, xyz=xyz, reference_area=span*(1+taper)/2)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["baseline"], default="baseline")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1]/"benchmarks/euler_tapered_wing/reference.json"
    ref = json.loads(path.read_text())
    rows = []
    torch.set_num_threads(4)
    for nc, ns in ref["grids"]:
        mesh = baseline_mesh(ref, nc, ns)
        state = solve_multi(mesh, ref["alpha_deg"], kutta="pressure", assembly_device=args.device)
        cdi = ideal_parallel_drag(state["group_results"], [0.], mesh.reference_area)
        measured = dict(surface_CL=state["CL"], surface_CD=state["CD_pressure"],
                        circulation_CDi=cdi)
        errors = {key: value/ref[key]-1 for key, value in measured.items()}
        rows.append(dict(nc=nc, ns=ns, faces=len(mesh.faces), **measured, CL_gamma=state["CL_gamma"],
                         relative_error=errors, relative_to_wake_CDi=cdi/ref["wake_CDi"]-1,
                         closure=state["nonlinear"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(rows=rows, device=args.device, limits=ref["limits"]),
                                   indent=2, allow_nan=False), encoding="utf-8")
    print(rows[-1]["surface_CL"], rows[-1]["surface_CD"], rows[-1]["circulation_CDi"], rows[-1]["relative_error"])


if __name__ == "__main__":
    main()
