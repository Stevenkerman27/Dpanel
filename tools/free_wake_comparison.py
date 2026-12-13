"""Test the two shortlisted free wakes on the same initially flat biplane."""
import argparse
import json
from pathlib import Path

import torch

from panel.p1_filament_free_wake import solve_filament_free_wake
from panel.p1_steady_free_wake import mean_wake_velocity, solve_steady_free_wake
from tools.euler_span_efficiency import REFERENCE, planform


def free_states(mesh, alpha, iterations):
    for label, solve, options in (
        ("sheet", solve_steady_free_wake, {}),
        ("filament", solve_filament_free_wake, dict(core_radius=.05*mesh.reference_chord, subdivisions=2)),
    ):
        yield label, solve(mesh, alpha, iterations=iterations, relaxation=.25,
                           intersection_guard=True, kutta="pressure", **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["ellipse-double", "crescent-double"], default="ellipse-double")
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    ref = json.loads(REFERENCE.read_text())
    mesh, _, _ = planform(ref, args.case, 4, 12)
    rows = []
    for label, result in free_states(mesh, ref["alpha_deg"], args.iterations):
        state, history = result["state"], result["history"]
        final = history[-1]
        if label == "sheet":
            probes = final["wakes"]
            raw = max(final["raw_map_residual"].values())
        else:
            _, probes = mean_wake_velocity(result["mesh"], state)
            raw = final["raw_map_residual"]
        rows.append(dict(method=label, updates=len(history)-1, seconds=result["seconds"],
                         status=result["status"], kinematic_converged=result["converged"],
                         raw_map_residual=raw, CL_pressure=state["CL"], CL_gamma=state["CL_gamma"],
                         pressure_kutta_rms=state["pressure_kutta_rms"], group_probes=probes))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(case=args.case, iterations=args.iterations, rows=rows), indent=2, allow_nan=False),
                        encoding="utf-8")
    for r in rows:
        print(r["method"], r["updates"], r["status"], r["raw_map_residual"], r["seconds"])


if __name__ == "__main__":
    main()
