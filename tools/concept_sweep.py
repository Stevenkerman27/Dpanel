"""Compare geometric choices over the concept-design incidence range."""
import argparse
import json
from pathlib import Path

import numpy as np

from panel.p1_galerkin_wall import assemble_galerkin_multi
from panel.p1_lifting_g2 import FixedWakePolarSolver, solve_multi
from .wing_body_gradient import exterior
from .material_equilibrium import DEVICE
from .web.compute_devices import device_metadata


ANGLES = range(-5, 21)
FREE_ANGLES = (-5, 0, 2, 4, 8, 12, 16, 20)


def fixed_polar(mesh, angles=ANGLES):
    solver = FixedWakePolarSolver(mesh, symmetry=True, assembly_device=DEVICE)
    rows = []
    for alpha in angles:
        try:
            state = solver.solve(alpha)
            ok = all(g["wake_activity"] != "unresolved" for g in state["group_results"])
            values = {k: float(state[k]) for k in ("CL", "CL_gamma", "CD_pressure", "CM_y",
                                                  "pressure_kutta_rms")}
            values["side_force"] = state["force"][1]
            if len(mesh.groups) == 1 and mesh.groups[0].contact_pairs is not None:
                group = mesh.groups[0]
                jump = group.gamma_hat[group.wake_attachment_nodes] @ state["gamma"]
                k = (len(group.te_pairs)//2)
                values["bridge_variation"] = float(np.ptp(jump[k:-k]))
            if not np.isfinite(list(values.values())).all():
                raise FloatingPointError("Nonfinite load")
            if not ok:
                nonlinear = state["nonlinear"]
                values.update(termination=nonlinear["message"], criteria=nonlinear["criteria"])
            rows.append(dict(alpha=alpha, ok=ok, **values))
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            rows.append(dict(alpha=alpha, ok=False, error=str(exc)))
    return rows


def roots(angles=ANGLES, *, variants=None):
    results = []
    for variant, params in (variants or {"base": {}}).items():
        for n in (4, 6):
            for width in (.20, .32, .44):
                for mode in ("split", "continuous"):
                    model, _ = exterior(width, n, continuous_root=False if mode == "split" else None,
                                        **params)
                    rows = fixed_polar(model, angles)
                    results.append(dict(variant=variant, parameters=params, n=n, width=width,
                                        mode=mode, rows=rows))
    return results


def junctions():
    return roots(FREE_ANGLES, variants=dict(high=dict(height=.055), low=dict(height=-.055),
                 thin=dict(thickness=.05), thick=dict(thickness=.10), swept=dict(sweep=.4),
                 forward=dict(offset=-.15), aft=dict(offset=.15)))


def rankings(results):
    """Compare widths only at incidences with a complete set of accepted solutions."""
    by_angle = {}
    for case in results:
        for row in case["rows"]:
            group = by_angle.setdefault(row["alpha"], {})
            if row["ok"]:
                group.setdefault((case["n"], case["mode"]), {})[case["width"]] = row
    changes = {k: dict(mesh=[], root=[]) for k in ("CL", "CM_y", "CD_pressure")}
    missing = []
    for alpha, group in by_angle.items():
        if sum(map(len, group.values())) != len(results):
            missing.append(alpha)
            continue
        for field, comparison in changes.items():
            order = {key: tuple(sorted(data, key=lambda w: data[w][field]))
                     for key, data in group.items()}
            for i, label in enumerate(("mesh", "root")):
                if any(len({v for k, v in order.items() if k[1-i] == level}) > 1
                       for level in {k[1-i] for k in order}):
                    comparison[label].append(alpha)
    return dict(missing=missing, ranking_changes=changes)


def biplanes(angles=FREE_ANGLES, transport="edge"):
    from .material_equilibrium import biplane, equilibrium, GRIDS
    from panel.p1_steady_free_wake import _wake_mesh

    results = []
    for span, stream in GRIDS:
        mesh = biplane(span, stream)
        for alpha in angles:
            row = dict(span=span, stream=stream, alpha=alpha, transport=transport)
            results.append(row)
            try:
                value = equilibrium(mesh, alpha, iterations=10, geometry_tol=.002,
                                    stop_at_engineering=True, stop_at_equilibrium=False,
                                    transport=transport)
                final, state = value["mesh"], value["state"]
                last = value["history"][-1]
                row.update(fixed_CL=value["history"][0]["CL"], final_CL=state["CL"],
                           ok=value["engineering_converged"],
                           balance_ok=value["physical_equilibrium"],
                           status=value["status"], iterations=value["iterations"],
                           engineering_checks=last["engineering_checks"],
                           checks=last["equilibrium_checks"],
                           balance=last["balance_diagnostics"],
                           raw=max(last["raw_map_residual"].values()),
                           slip=max(v["normal_slip_rms"] for v in last["wakes"].values()),
                           jump=max(v["wake_cp_jump_rms"] for v in last["wakes"].values()),
                           area_jump=max(v["area_cp_jump_rms"] for v in last["wakes"].values()))
                velocity = value["face_velocity"]
                regions = {r: [] for r in ("tip", "inner", "near", "far")}
                for initial, group in zip(mesh.groups, final.groups):
                    ref, wake = _wake_mesh(initial), _wake_mesh(group)
                    slip = (velocity[group.name]*wake.normals).sum(1)
                    tip = abs(ref.centers[:, 1]) > 1.
                    near = ref.centers[:, 0] < ref.triangles[:, :, 0].min()+2.
                    for key, mask in zip(regions, (tip, ~tip, near, ~near)):
                        regions[key].append((np.sum(wake.areas[mask]*slip[mask]**2), wake.areas[mask].sum()))
                for key, pairs in regions.items():
                    num, den = np.sum(pairs, axis=0)
                    row[key] = float(np.sqrt(num/den))
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                row.update(ok=False, error=str(exc))
        print(span, stream, sum(r["ok"] for r in results if r["span"] == span), flush=True)
    return results


def configuration_meshes(*, engineering=False):
    from panel.automatic_wake import candidate_mesh
    from panel.p1_symmetry import mirror_faces
    from panel.p1_lifting_g1 import make_wing

    def surface(span=4., chord=1., origin=(0., 0., 0.), sweep=0., rise=0.):
        wing = make_wing(span=span, chord=chord, chord_panels=5, span_panels=8)
        x = wing.xyz.copy()
        x[:, 0] += sweep*abs(x[:, 1])
        x[:, 2] += rise*abs(x[:, 1])
        return x+origin, mirror_faces(x, wing.faces)

    main = surface()
    layouts = {
        "canard": [main, surface(2., .5, (-1., 0., .5))],
        "flying_wing": [surface(sweep=.6, rise=.12)],
        "v_tail": [main, surface(2., .5, (1.8, 0., .35), sweep=.3, rise=.8)],
        "tandem": [main, surface(origin=(1.6, 0., .6))],
    }
    if engineering:
        layouts = {k: layouts[k] for k in ("canard", "tandem")}
        layouts["swept30"] = [surface(sweep=np.tan(np.pi/6))]
    for name, parts in layouts.items():
        offsets = np.cumsum([0]+[len(x) for x, _ in parts])
        model = candidate_mesh(np.vstack([x for x, _ in parts]),
                               np.vstack([f+i for i, (_, f) in zip(offsets, parts)]),
                               reference_area=4., reference_chord=1., symmetry=True,
                               **(dict(wake_panels=8,wake_chords=4.) if engineering else {}))
        yield name, model


def configurations(angles=ANGLES):
    results = []
    for name, model in configuration_meshes():
        results.append(dict(name=name, sheets=len(model.groups), rows=fixed_polar(model, angles)))
    return results


def engineering_models():
    from .design_library import design_mesh
    from panel.loft_mesh import PRESETS
    for preset in ("screen", "design"):
        yield "crm_"+preset, design_mesh("crm", config=preset, wake_panels=4, wake_chords=4.)
    yield from configuration_meshes(engineering=True)
    yield "taper10", tapered_wing(PRESETS["design"])


def tail_pressure(mesh, preset):
    from .transport_geometry import transport
    from panel.loft_mesh import PRESETS
    parts = transport(PRESETS[preset])
    first, count = (len(f) for _,f in parts[:2])
    ids = np.arange(first,first+count)
    ids = np.r_[ids, ids+len(mesh.faces)//2]
    tri = mesh.xyz[mesh.faces[ids]]
    av = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])/2
    def load(state):
        a = np.radians(state["alpha_deg"])
        return float(-state["cp"][ids] @ av @ [-np.sin(a),0.,np.cos(a)] / mesh.reference_area)
    return load


def engineering():
    from .wake_core_study import evaluate
    results = {}
    for name, mesh in engineering_models():
        rows = results[name] = []
        print(name, len(mesh.faces), len(mesh.groups), flush=True)
        ops = assemble_galerkin_multi(mesh, symmetry=True, assembly_device=DEVICE)
        aft = max(mesh.groups, key=lambda g: g.te_xyz[:,0].mean()).name
        crm = name.startswith("crm_")
        aft_load = tail_pressure(mesh,name[4:]) if crm else None
        settings = dict(initial_alpha=0., bridge_width=1.5) if crm else {}
        if name=="tandem":
            settings.update(initial_alpha=0.)
        for a in FREE_ANGLES:
            fixed = solve_multi(mesh, a, operators=ops)
            row = evaluate(mesh, a, aft_load=aft_load, **settings)
            row["fixed"] = {k: fixed[k] for k in ("CL","CD_pressure","CM_y")}
            row["fixed"]["aft_CL"] = next(g["CL_pressure"] for g in fixed["group_results"] if g["name"]==aft)
            if aft_load:
                row["fixed"]["aft_CL"] = aft_load(fixed)
            rows.append(row)
            print(name, a, row["L1"], row["status"], round(row["seconds"],2), flush=True)
    return results


def quality(mesh):
    from panel.mesh_quality_gate import _triangle_geometry, _shared_area_growth
    f, areas, theta, _, shape = _triangle_geometry(mesh.xyz, mesh.faces, "wall")
    return dict(min_angle=float(theta.min()), angle_p05=float(np.percentile(theta.min(1), 5)),
                area_p95_p05=float(np.percentile(areas, 95)/np.percentile(areas, 5)),
                shape_median=float(np.median(shape)),
                growth_p99=float(np.percentile(_shared_area_growth(f, areas), 99)))


def designs(angles=ANGLES):
    from .design_library import DESIGNS, design_mesh
    from panel.loft_mesh import PRESETS
    results = []
    for name in DESIGNS:
        for preset in PRESETS:
            mesh = design_mesh(name, config=preset)
            rows = fixed_polar(mesh, angles if preset != "check" else (-5, 0, 5, 12, 20))
            results.append(dict(name=name, preset=preset, panels=len(mesh.faces), quality=quality(mesh),
                                sheets=len(mesh.groups), rows=rows))
            print(name, preset, len(mesh.faces), sum(r["ok"] for r in rows), flush=True)
    return results


def tapered_sections(cfg):
    s = cfg.spanwise([0., 1.], [1.8, .18])[:, None]
    return [0., 0., 0., 1.8, .12, 0., 0.] + s*[1., 2., 0., -1.62, 0., 0., 0.]


def tapered_wing(cfg):
    from panel.loft_mesh import loft, mirror_parts
    from panel.automatic_wake import candidate_mesh
    sections = tapered_sections(cfg)
    return candidate_mesh(*mirror_parts([loft(cfg, sections)]), reference_area=3.96,
                          reference_chord=1., wake_chords=4., wake_panels=8)


def sizing():
    from dataclasses import replace
    from .adaptive_study import compare
    from .design_library import DESIGNS, design_mesh
    from panel.loft_mesh import PRESETS
    results = []
    for name in (*DESIGNS, "taper10"):
        for variable in (False, True):
            cfg = replace(PRESETS["design"], variable_chord=variable, taper_bias=.5 if variable else .7)
            if name == "taper10":
                sections = tapered_sections(cfg)
                mesh = tapered_wing(cfg)
            else:
                mesh = design_mesh(name, config=cfg)
            row = dict(name=name, variable=variable, quality=quality(mesh), panels=len(mesh.faces),
                       rows=fixed_polar(mesh, (-5, 5, 12, 20)))
            if name == "taper10":
                row["counts"] = cfg.counts(sections[:, 3]).tolist()
                row["free"] = compare(name, mesh, FREE_ANGLES)
            results.append(row)
    return results


from .adaptive_study import study as adaptive_study, high_angle
from .wake_residual_study import residuals

CASES = dict(engineering=engineering, roots=roots, biplanes=biplanes, configurations=configurations, adaptive=adaptive_study,
             high_angle=high_angle, residuals=residuals,
             designs=designs, sizing=sizing, junctions=junctions, nodal=lambda: biplanes(transport="nodal"))


def study(case, out=None):
    results = CASES[case]()
    dev_meta = device_metadata(DEVICE)
    report = dict(case=case, results=results, assembly_device=DEVICE, **dev_meta, symmetry=True)
    if case == "roots":
        report.update(rankings(results))
    if case == "junctions":
        report["comparisons"] = {v: rankings([r for r in results if r["variant"] == v])
                                 for v in sorted({r["variant"] for r in results})}
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    study(args.case, args.out)


if __name__ == "__main__":
    main()
