"""Compare P1 with published Euler far-field efficiencies on single and stacked wings."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from panel.p1_galerkin_wall import assemble_galerkin_multi
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import combine_wings, solve_multi
from panel.trefftz_energy_exact import exact_trefftz_piecewise_linear
from tools.web.compute_devices import device_metadata

REFERENCE = Path(__file__).resolve().parents[1] / "benchmarks/euler_span_efficiency/reference.json"


def planform(ref, case, nc, ns):
    span, root = ref["span_m"], ref["root_chord_m"]
    wing = make_wing(chord_panels=nc, span_panels=ns, thickness=.12, chord=root,
                     span=span, wake_length=20., wake_panels=4)
    tip_angle = np.arccos(ref["tip_chord_m"] / root)
    pivot = .25 if case.startswith("ellipse") else 1.

    def station(y):
        angle = (2 * y / span) * tip_angle
        return span / 2 * np.sin(angle) / np.sin(tip_angle), root * np.cos(angle)

    def morph(points, wake=False):
        x, y, z = points.T
        yy, chord = station(y)
        te = pivot * (root - chord) + chord
        xx = te + (x - root) * (1. if wake else chord / root)
        return np.column_stack((xx, yy, z * chord / root))

    y, chord = station(wing.gamma_y)
    wing = replace(wing, xyz=morph(wing.xyz), wake_xyz=morph(wing.wake_xyz, True),
                   te_pair_y=station(wing.te_pair_y)[0], gamma_y=y,
                   reference_area=ref["single_area_m2"])
    heights = [0., span * ref["gap_over_span"]] if case.endswith("-double") else [0.]
    mesh = combine_wings([wing] * len(heights), names=["bottom", "top"][:len(heights)],
                         origins=[(0., 0., h) for h in heights])
    return mesh, heights, float(np.trapezoid(chord, y))


def ideal_parallel_drag(rows, heights, area):
    """P1 self energy plus both mutual downwash terms for parallel flat wakes, U=1."""
    profiles = [(np.asarray(row["gamma_y"]), np.r_[0., row["gamma"], 0.]) for row in rows]
    cdi = sum(exact_trefftz_piecewise_linear(y, g, U=1., density=1., reference_area=area)
              ["CDi_ideal"] for y, g in profiles)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    for i, (y, g) in enumerate(profiles):
        width = np.diff(y)
        t = (nodes + 1.) / 2
        yp = y[:-1, None] + width[:, None] * t
        gp = g[:-1, None] + np.diff(g)[:, None] * t
        for j, (source_y, source_g) in enumerate(profiles):
            if i == j:
                continue
            h = heights[i] - heights[j]
            if h == 0.:
                raise ValueError("Mutual integral requires separated parallel planes")
            r2 = (yp[..., None] - source_y)**2 + h*h
            log_ratio = .5 * np.log(r2[..., :-1] / r2[..., 1:])
            induced = log_ratio @ (np.diff(source_g) / np.diff(source_y))
            cdi += np.sum(width[:, None] * weights * gp * induced) / (4 * np.pi * area)
    return float(cdi)


def run_case(ref, case, nc, ns, device, closures):
    mesh, heights, mesh_area = planform(ref, case, nc, ns)
    start = time.perf_counter()
    ops = assemble_galerkin_multi(mesh, order=3, assembly_device=device)
    assembly_seconds = time.perf_counter() - start
    for closure in closures:
        row = dict(case=case, chord_panels=nc, span_panels=ns, faces=len(mesh.faces),
                   kutta=closure, single_mesh_area_m2=mesh_area,
                   assembly_seconds=assembly_seconds, reference_e=ref["e_farfield"][case])
        try:
            state = solve_multi(mesh, ref["alpha_deg"], operators=ops, kutta=closure)
        except RuntimeError as exc:
            yield dict(row, solve_accepted=False, error=str(exc))
            continue
        groups = state["group_results"]
        cdi = ideal_parallel_drag(groups, heights, mesh.reference_area)
        efficiency = state["CL_gamma"]**2 * mesh.reference_area / (np.pi * ref["span_m"]**2 * cdi)
        nonlinear = state["nonlinear"]
        readings = ref["spanload_figure_readings"]
        sections = {}
        if case in readings:
            for group in groups:
                name = group["name"]
                sample = np.interp(np.asarray(readings["eta"]) * ref["span_m"]/2,
                                   group["gamma_y"], np.r_[0., group["gamma"], 0.])
                normalized = 2 * sample * ref["span_m"] / state["lift_area"]
                sections[name] = dict(normalized=normalized.tolist(), max_abs_error=float(
                    np.max(np.abs(normalized - readings[case][name]))))
        yield dict(row, e=efficiency, e_relative_error=efficiency / row["reference_e"] - 1.,
                   section_circulation_comparison=sections,
                   CDi_ideal=cdi, CL_pressure=state["CL"], CL_gamma=state["CL_gamma"],
                   groups=groups, solve_seconds=state["solve_seconds"],
                   pressure_kutta_rms=state["pressure_kutta_rms"],
                   wall_dual_rms=state["wall_dual_rms"],
                   solve_accepted=bool(nonlinear["success"] and
                                       nonlinear.get("criteria", {}).get("kutta", True)))


def main():
    ref = json.loads(REFERENCE.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all", *ref["e_farfield"]], default="all")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--kutta", nargs="+", choices=("pressure", "potential_jump"),
                        default=["pressure", "potential_jump"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = []
    for case in ref["e_farfield"] if args.case == "all" else [args.case]:
        for nc, ns in ref["grids_chord_span"]:
            rows.extend(run_case(ref, case, nc, ns, args.device, args.kutta))
            print(case, nc, ns, [(r["kutta"], r.get("e"), r["solve_accepted"])
                                  for r in rows[-len(args.kutta):]], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(dict(rows=rows, **device_metadata(args.device), torch=str(torch.__version__)), indent=2, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
