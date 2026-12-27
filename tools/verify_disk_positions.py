"""Half-wing installation sweep: clean, prescribed inflow and coupled disks."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from panel.actuator_disk import ActuatorDisk
from panel.automatic_wake import candidate_mesh
from panel.neural.exact_bridge import panel_state_acceptance
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import FixedWakePolarSolver


POSITIONS = {
    "tractor": (-.3, .8, 0.), "pusher": (1.3, .8, 0.),
    "above": (.5, .8, .48), "below": (.5, .8, -.48),
    "tip": (1.3, 2., 0.), "outboard": (.5, 2.45, 0.),
    "tilted": (1.3, .8, .1),
}


def _case(job):
    label, span = job
    names = ["tractor", "pusher"] if label == "tandem" else [label]
    disks = [ActuatorDisk(name=name, center=POSITIONS[name], diameter=.7, hub_diameter=.1,
                          axis=(1., 0., -.15 if name == "tilted" else 0.),
                          CT=.25, CP=.30, J=.85, spin=-1, dCT_dJ=-.22, dCP_dJ=-.18)
             for name in names]
    wing = make_wing(chord_panels=6, span_panels=span, span=4., chord=1.)
    positive = (wing.xyz[wing.faces, 1] >= -1e-10).all(1)
    mesh = candidate_mesh(wing.xyz, wing.faces[positive], reference_area=4.,
                          reference_chord=1., symmetry=True)
    assert mesh.half_model
    solver = FixedWakePolarSolver(mesh, warm_start=False)
    rows = {}
    for mode, layout in (("clean", []), ("one_way", [replace(d, coupling="one_way") for d in disks]),
                         ("two_way", disks)):
        state = solver.solve(5., disks=layout)
        prop = state.get("propulsion", {})
        ok, reason, _ = panel_state_acceptance(state, "fixed")
        rows[mode] = dict(accepted=ok, status=reason, CL=state["CL"], CM_y=state["CM_y"],
                          residual=prop.get("coupling_residual"),
                          disks=[r for r in prop.get("disks", []) if not r["is_mirror"]])
    return f"{label}_{span}", rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", choices=[*POSITIONS, "tandem"], default=[*POSITIONS, "tandem"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--span", nargs="+", type=int, default=[12])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        results = dict(pool.map(_case, [(name, span) for span in args.span for name in args.case]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, allow_nan=False, indent=2), encoding="utf-8")
    for name, rows in results.items():
        r = rows["two_way"]
        print(name, r["status"], "CL clean/one/two", *(round(s["CL"], 6) for s in rows.values()),
              "inflow, CT, power", [(np.round(d["u_inflow"], 5).tolist(), round(d["CT"], 5),
                                     round(d["power"], 5)) for d in r["disks"]])
    if not all(r["accepted"] for rows in results.values() for r in rows.values()):
        raise SystemExit("One or more installation solves were not accepted")
    # Independent controls on this geometry and descending CT(J) curve.
    # No assumed minimum lift increment or ranking of marginal tip placements.
    for span in args.span:
        if {"tractor", "pusher", "tandem"}.issubset(args.case):
            front, rear = results[f"tandem_{span}"]["two_way"]["disks"]
            tractor = results[f"tractor_{span}"]["two_way"]["disks"][0]
            pusher = results[f"pusher_{span}"]["two_way"]["disks"][0]
            for paired, isolated in ((front, tractor), (rear, pusher)):
                if not (paired["u_axial_in"] > isolated["u_axial_in"] and paired["CT"] < isolated["CT"]):
                    raise SystemExit(f"Missing mutual induction at {paired['name']} (span={span})")


if __name__ == "__main__":
    main()
