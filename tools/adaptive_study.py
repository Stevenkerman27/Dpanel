"""Separate wall discretisation, wake spacing and iteration effects."""
from dataclasses import replace

import numpy as np

from panel.adaptive_mesh import refine_wall
from .material_equilibrium import DEVICE, biplane, equilibrium


def redistribute(mesh, power):
    groups = []
    for g in mesh.groups:
        x = g.wake_xyz.copy()
        anchor = mesh.xyz[g.wake_wall_indices]
        dx = x[:, 0]-anchor[:, 0]
        x[:, 0] = anchor[:, 0]+dx.max()*(dx/dx.max())**(power/2)
        groups.append(replace(g, wake_xyz=x))
    return replace(mesh, groups=tuple(groups))


def compare(name, mesh, angles, iterations=12, transport="edge", **settings):
    rows = []
    for alpha in angles:
        row = dict(alpha=alpha, ok=False)
        rows.append(row)
        try:
            if transport == "filament":
                from panel.p1_filament_free_wake import solve_filament_free_wake
                value = solve_filament_free_wake(mesh, alpha, iterations=iterations,
                        intersection_guard=True, stop_at_engineering=True,
                        assembly_device=DEVICE, **settings)
            else:
                value = equilibrium(mesh, alpha, iterations=iterations, geometry_tol=.002,
                                    stop_at_engineering=True, stop_at_equilibrium=False,
                                    transport=transport, **settings)
            h = value["history"][-1]
            wakes = list(h["wakes"].values())
            row["peak_slip"] = [dict(xyz=w["peak_slip_xyz"], face=w["peak_slip_face"],
                                     value=w["normal_slip_max"]) for w in wakes]
            factors = [s["orientation_backtracking"]["factor"] for s in value["history"]
                       if "orientation_backtracking" in s]
            row.update(min_factor=min(factors, default=1.), backtracked=sum(f < 1. for f in factors))
            if transport == "filament":
                factors = [s["backtracking_factor"] for s in value["history"] if "backtracking_factor" in s]
                row.update(min_factor=min(factors, default=1.), backtracked=sum(f < 1. for f in factors))
            row.update(ok=value["engineering_converged"],
                       balance_ok=value["physical_equilibrium"],
                       status=value["status"], steps=h["iteration"],
                       engineering_checks=h["engineering_checks"],
                       checks=h["equilibrium_checks"],
                       balance=h["balance_diagnostics"],
                       raw=h["raw_map_residual"] if transport=="filament"
                       else max(h["raw_map_residual"].values()),
                       slip=max(w["normal_slip_rms"] for w in wakes),
                       jump=max(w["wake_cp_jump_rms"] for w in wakes),
                       area_slip=max(w["area_normal_slip_rms"] for w in wakes),
                       area_jump=max(w["area_cp_jump_rms"] for w in wakes),
                       fixed_CL=value["history"][0]["CL"], last_CL=h["CL"], CD_pressure=h["CD_pressure"])
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            row["error"] = str(exc)
    print(name, len(mesh.faces), [r["alpha"] for r in rows if r["ok"]], flush=True)
    return dict(name=name, panels=len(mesh.faces), settings=dict(iterations=iterations, transport=transport,
                **settings), rows=rows)


def high_angle():
    from .concept_sweep import FREE_ANGLES
    base = biplane(6, 8)
    return [compare("edge", base, FREE_ANGLES, iterations=24),
            compare("trace", base, FREE_ANGLES, iterations=24, extrapolate=True),
            compare("joint", base, FREE_ANGLES, iterations=24, transport="joint", extrapolate=True),
            compare("filament", base, FREE_ANGLES, iterations=24, transport="filament", relaxation=.55),
            compare("fine_filament", base, FREE_ANGLES, iterations=24, transport="filament",
                    relaxation=.55, core_radius=.01, subdivisions=8)]


def study():
    from .concept_sweep import FREE_ANGLES
    base = biplane(6, 8)
    refined = refine_wall(base, device=DEVICE)
    return [compare("baseline", base, FREE_ANGLES),
            compare("local", refined, FREE_ANGLES),
            compare("normal", base, FREE_ANGLES, transport="normal"),
            compare("chord", biplane(6, 8, 6), FREE_ANGLES),
            compare("span", biplane(10, 8), FREE_ANGLES),
            compare("stream", biplane(6, 12), FREE_ANGLES),
            compare("spacing", redistribute(base, 1.35), FREE_ANGLES),
            compare("relaxed", base, FREE_ANGLES, relaxation=.65),
            compare("probe", base, FREE_ANGLES, probe_fraction=.10),
            compare("long", base, FREE_ANGLES, iterations=24),
            compare("span_long", biplane(10, 8), (0, 2), iterations=36)]

