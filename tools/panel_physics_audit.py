"""Small CPU comparisons for the P1 solver. Collect evidence, without tuning the solver."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from panel.actuator_disk import ActuatorDisk, evaluate_disk_field
from panel.automatic_wake import candidate_mesh, fixed_candidate_loads
from panel.compressibility import apply_gothert_loads
from panel.face_sensitivity import face_sensitivity
from panel.p1_filament_free_wake import (
    ribbon_quadrature, solve_filament_free_wake, structured_wake,
)
from panel.p1_geometry_contact import GeometryGates, geometry_audit, wake_wall_attachments
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import combine_wings, solve_multi
from panel.p1_steady_free_wake import prepare_wake_material, solve_steady_free_wake
from panel.p1_symmetry import mirror_faces
from panel.run_p1_closed import icosphere
from panel.wake_far_field import wall_extension
from tools.web.solve_runner import _drag


def loads(state):
    return {k: state[k] for k in ("CL", "CD_pressure", "CM_y")}


def symmetry():
    w = make_wing(chord_panels=4, span_panels=8)
    mesh = candidate_mesh(w.xyz, mirror_faces(w.xyz, w.faces), reference_area=4.,
                          reference_chord=1., wake_chords=12., symmetry=True)
    result = {}
    for y, spin in ((.8, "counter"), (.8, "co"), (0., "counter")):
        disk = ActuatorDisk(center=(-.3, y, .02), axis=(1., 0., -.03), diameter=.7,
                            hub_diameter=.1, CT=.30, CP=.35, J=.85,
                            mirror_spin=spin, coupling="one_way")
        full = solve_multi(mesh, 5., symmetry=False, disks=[disk])
        row = result[f"y={y},mirror={spin}"] = dict(full=loads(full))
        try:
            half = solve_multi(mesh, 5., symmetry=True, disks=[disk])
        except ValueError as exc:
            row["half_rejected"] = str(exc)
        else:
            row.update(half=loads(half), max_cp_delta=float(np.max(abs(full["cp"]-half["cp"]))),
                       half_activity=half["group_results"][0]["wake_activity"])
    return result


def trefftz():
    w = make_wing(chord_panels=5, span_panels=10, wake_length=20., wake_panels=1)
    heights = [0., .6]
    mesh = combine_wings([w, w], origins=[(0., 0., h) for h in heights])
    state = solve_multi(mesh, 5.)
    # Hold both solved circulation profiles fixed. Only the postprocessing changes.
    default = _drag(state, mesh.reference_area)
    mutual = _drag(state, mesh.reference_area, heights)
    return dict(default=default, parallel_mutual=mutual, heights=heights,
                relative_delta=None if default is None else default/mutual-1)


def scale():
    w = make_wing(chord_panels=4, span_panels=8, wake_length=15., wake_panels=1)
    result = []
    for c, weight in ((1., 5.), (1000., 5.), (1000., 5.e6)):
        # Preserve the original connectivity, including all diagonals.
        wing = replace(w, xyz=w.xyz*c, wake_xyz=w.wake_xyz*c, chord=w.chord*c,
                       te_pair_y=w.te_pair_y*c, gamma_y=w.gamma_y*c,
                       reference_area=w.reference_area*c*c)
        state = solve_multi(combine_wings([wing]), 5., kut_weight=weight)
        result.append(dict(scale=c, weight=weight, **loads(state),
                           kutta_rms=state["pressure_kutta_rms"],
                           activity=state["group_results"][0]["wake_activity"],
                           nonlinear_success=state["nonlinear"]["success"]))
    return result


def mach_window():
    mesh = combine_wings([make_wing(chord_panels=3, span_panels=6,
                                    wake_panels=3, wake_length=3.)])
    physical = []

    def save(i, model, state, record):
        physical.append(loads(apply_gothert_loads(mesh, state, .7, 18.)))

    run = solve_filament_free_wake(mesh, 18., mach=.7, relaxation=.5, intersection_guard=True,
                                   stop_at_engineering=True, save_callback=save)
    last = run["history"][-1]
    span = {k: float(np.ptp([r[k] for r in physical[-4:]])) for k in physical[-1]}
    return dict(converged=run["converged"], iteration=run["iterations"],
                history_end=loads(last), state=loads(run["state"]),
                reported_span=last["load_window_span"], physical_span=span,
                physical_last_four=physical[-4:])


def contact():
    w = make_wing(chord_panels=4, span_panels=6, wake_length=4., wake_panels=3)
    mesh = combine_wings([w, w], origins=[(0., 0., 0.), (1.7, 0., .02)])
    gates = GeometryGates()
    cases = {}
    for name, solver, options in (
        ("filament", solve_filament_free_wake, dict(wall_clearance=0.)),
        ("sheet", solve_steady_free_wake, dict(core_radius=.035)),
    ):
        run = solver(mesh, 0., iterations=12, stop_at_engineering=True, **options)
        final = run["mesh"]
        audit = geometry_audit(
            final, {g.name: g.wake_xyz for g in final.groups},
            {g.name: prepare_wake_material(g) for g in final.groups}, gates,
            declared=wake_wall_attachments(final, gates.tolerance_fraction*final.reference_chord))
        contacts = audit["detail"]["contacts"]
        cases[name] = dict(converged=run["converged"], iteration=run["iterations"],
                           checks=run["history"][-1]["engineering_checks"],
                           final_pre_existing_pairs=contacts["pre_existing"],
                           final_contact_kinds=contacts["kinds"])
    return cases


def frozen():
    mesh = combine_wings([make_wing(chord_panels=4, span_panels=8,
                                    wake_panels=4, wake_length=4.)])
    run = solve_filament_free_wake(mesh, 6., relaxation=.5, stop_at_engineering=True,
                                   intersection_guard=True)
    final = run["mesh"]
    extended = wall_extension(final, 6.)
    model = ribbon_quadrature(extended, {g.name: structured_wake(g) for g in extended.groups})
    replay = solve_multi(model, 6.)
    baseline, _ = face_sensitivity(final, 6.)
    ref = [run["state"][k] for k in ("CL", "CD_pressure")]
    return dict(converged=run["converged"], forward=loads(run["state"]),
                extended_replay=loads(replay), sensitivity_CL_CD=baseline.tolist(),
                web_load_match=bool(np.allclose(baseline, ref, atol=2e-6, rtol=2e-5)))


def disk():
    d = ActuatorDisk(diameter=2., Tc=1., swirl=False, coupling="one_way")
    pts = torch.tensor([[.25, r, 0.] for r in (.2, .5, .8, 1.5, 2.)],
                       dtype=torch.float64, requires_grad=True)
    velocity, _ = evaluate_disk_field([d], pts, pts.new_tensor([1., 0., 0.]))
    div = sum(torch.autograd.grad(velocity[:, k].sum(), pts, retain_graph=True)[0][:, k]
              for k in range(3))
    xyz, faces = icosphere(level=1, radius=1.)
    body = candidate_mesh(xyz, faces, reference_area=np.pi, reference_chord=2., symmetry=False)
    prop = replace(d, center=(-1.5, 0., .4))
    forward = solve_multi(body, 0., disks=[prop])
    differentiable, _ = fixed_candidate_loads(body, torch.as_tensor(xyz), 0., disks=[prop])
    return dict(points=pts.tolist(), divergence=div.tolist(), sphere=loads(forward),
                sphere_differentiable_CL_CD=differentiable.tolist())


def main():
    cases = {fn.__name__: fn for fn in (symmetry, trefftz, scale, mach_window, contact, frozen, disk)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all", *cases], default="all")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = {k: fn() for k, fn in cases.items() if args.case in ("all", k)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"{len(result)} comparisons written to {args.out}")


if __name__ == "__main__":
    main()
