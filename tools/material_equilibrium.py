"""Check loaded biplanes and time only the repeated wall solve."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from panel.p1_galerkin_wall import assemble_galerkin_multi
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import solve_multi
from panel.automatic_wake import candidate_mesh
from panel.p1_symmetry import mirror_faces
from panel.p1_steady_free_wake import solve_steady_free_wake


def biplane(span, stream, chord=4):
    wing = make_wing(chord_panels=chord, span_panels=span, wake_panels=stream, wake_length=4.)
    x = np.vstack((wing.xyz, wing.xyz+[.3, 0., .8]))
    f = np.vstack((wing.faces, wing.faces+len(wing.xyz)))
    return candidate_mesh(x, mirror_faces(x, f), reference_area=wing.reference_area,
                          reference_chord=1., wake_chords=4., wake_panels=stream, symmetry=True)


def timings(mesh):
    operators = assemble_galerkin_multi(mesh)
    cached = dict(operators, _material_wall_cache={})
    times = [[], []]
    for i in range(8):
        states = []
        for ops, samples in zip((operators, cached), times):
            start = perf_counter()
            states.append(solve_multi(mesh, 2., operators=ops))
            samples.append(perf_counter()-start)
        np.testing.assert_allclose(states[0]["cp"], states[1]["cp"], atol=1e-8)
    return dict(zip(("cold_ms", "cached_ms"), [float(np.median(t[1:])*1000) for t in times]))


GRIDS = ((4, 3), (6, 8))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def equilibrium(mesh, alpha, *, iterations=10, geometry_tol=1e-8, stop_at_map=False,
                stop_at_engineering=False, stop_at_equilibrium=True,
                device=DEVICE, relaxation=1., **options):
    return solve_steady_free_wake(mesh, alpha, iterations=iterations, relaxation=relaxation,
                                  intersection_guard=True, geometry_tol=geometry_tol,
                                  stop_at_equilibrium=stop_at_equilibrium,
                                  stop_at_map=stop_at_map,
                                  stop_at_engineering=stop_at_engineering,
                                  symmetry=True, assembly_device=device, wake_device=device,
                                  wake_potential_backend="torch" if device == "cuda" else "numpy",
                                  wake_velocity_block=1024 if device == "cuda" else 24, **options)


def study():
    results = []
    for span, stream in GRIDS:
        mesh = biplane(span, stream)
        for alpha in (2., 4.):
            value = equilibrium(mesh, alpha)
            row = value["history"][-1]
            results.append(dict(span=span, stream=stream, alpha=alpha, CL=row["CL"],
                                iterations=value["iterations"], status=value["status"],
                                converged=value["converged"],
                                engineering_converged=value["engineering_converged"],
                                physical_equilibrium=value["physical_equilibrium"],
                                engineering_checks=row["engineering_checks"],
                                checks=row["equilibrium_checks"],
                                balance=row["balance_diagnostics"],
                                raw=max(row["raw_map_residual"].values()),
                                slip=max(v["normal_slip_rms"] for v in row["wakes"].values()),
                                jump=max(v["wake_cp_jump_rms"] for v in row["wakes"].values())))
    return dict(rows=results, repeated_inner=timings(mesh))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["biplane"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = study()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(result["repeated_inner"], [r["converged"] for r in result["rows"]])
