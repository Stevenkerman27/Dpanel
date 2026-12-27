"""Check fixed-wake sensitivity on COCOANet exterior skins, without making training shards."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from panel.neural.exact_bridge import build_panel_mesh, panel_state_acceptance, solve_exact_panel_outlet
from panel.neural.features import trailing_edge_jump
from panel.universal_mesher import mesh_exposed_skin
from tools.neural.cocoanet_io import _half_stl
from tools.neural.precompute_engine import mesh_content_sha16


def _signals(geom, outlet, angle, mach, reynolds):
    """Measure the actual v5 inputs, not a downstream trained model's sensitivity."""
    from panel.neural.features import build_derived_features

    if outlet.phi is None:
        raise ValueError("Fixed v5 diagnostic requires the perturbation potential")
    d = build_derived_features(geom, outlet, angle, mach, reynolds, feature_version="v5")
    fields = dict(cp=d.cp_panel, velocity=d.u_e_tan, phi=d.phi_panel, cf_base=d.cf_base,
                  streamwise_dcp=d.phys_features[..., 2], pressure_recovery=d.phys_features[..., 6],
                  cross_wash=d.phys_features[..., 10], deflection=d.phys_features[..., 11])
    values = {k: v[0].detach().cpu().numpy() for k, v in fields.items()}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Nonfinite v5 diagnostic")
    return values


def _compare_signals(baseline, control, angles):
    """Compare a topology change at each incidence to the same-wall end-to-end angle response."""
    base = baseline.pop("_signals", {})
    alt = control.pop("_signals", {})
    area = baseline.pop("_area", None)
    control.pop("_area", None)
    if not base or not alt:
        return {"error": "Missing successful paired fields"}
    weights = area / area.sum()

    def distance(a, b):
        delta = (a - b).reshape(len(weights), -1)
        return float(np.sqrt(weights @ np.square(delta).sum(axis=1)))

    lo, hi = min(angles), max(angles)
    response = {}
    if lo != hi and lo in base and hi in base:
        response = {k: distance(base[lo][k], base[hi][k]) for k in base[lo]}
    pairs = []
    for angle in sorted(base.keys() & alt.keys()):
        drift = {k: distance(v, alt[angle][k]) for k, v in base[angle].items()}
        pairs.append(dict(alpha=angle, join_rms=drift, relative_to_angle_response={
            k: drift[k] / ref if ref > 0 else None for k, ref in response.items()}))
    return dict(angle_range=[lo, hi], angle_rms=response, paired=pairs)


def _compare_loads(base, control):
    base_rows = {r["alpha"]: r for r in base["rows"] if r["accepted"]}
    control_rows = {r["alpha"]: r for r in control["rows"] if r["accepted"]}
    return [
        dict(alpha=a, **{k: control_rows[a][k] - base_rows[a][k]
                        for k in ("CL", "CL_gamma", "CDi", "CD_pressure", "CM_y")})
        for a in sorted(base_rows.keys() & control_rows.keys())
    ]


def _check_jump(mesh, state, geom, outlet):
    """Compare neural face estimates to independently solved nodal jumps on automatic half meshes."""
    groups = {row["name"]: row for row in state["group_results"]}
    tol = 1e-5 * max(float(np.ptp(mesh.xyz[:mesh.n_half_vertices], axis=0).max()), 1.)
    native = []
    for group in mesh.groups:
        gamma = np.asarray(groups[group.name]["gamma"])
        if len(gamma) != len(group.te_xyz):
            return {"unavailable": "Non-nodal circulation basis"}
        native.extend(gamma[group.te_xyz[:, 1] >= -tol] / mesh.reference_chord)
    estimate = trailing_edge_jump(geom, outlet.phi)[geom.te_valid].cpu().numpy()
    if not native or len(estimate) != len(native):
        return {"unavailable": "No one-to-one match", "stations": len(estimate), "native": len(native)}
    return dict(stations=len(native), native_rms=float(np.sqrt(np.mean(np.square(native)))),
                rmse=float(np.sqrt(np.mean(np.square(estimate - native)))))


def _pressure_profiles(geom, outlet, angle, bounds):
    """Conservative 1-D decompositions on common raw-skin x and y coordinates."""
    import torch
    from panel.neural.sensors import integrate_surface_loads

    cp = outlet.cp
    zero = torch.zeros_like(geom.normals)
    nodes = cp.new_tensor(np.linspace(0., 1., 6))
    profiles = {}
    for axis, key in enumerate(("x", "y")):
        lo, hi = bounds[:, axis]
        coord = ((geom.centers[..., axis] - float(lo)) / float(hi-lo)).clamp(0., 1.)
        weights = (1. - (coord[..., None] - nodes).abs() * (len(nodes)-1)).clamp_min(0.)
        loads = [integrate_surface_loads(cp*w, zero, geom, angle)["loads"][0]
                 for w in weights.unbind(-1)]
        values = torch.stack(loads).detach().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite pressure profile")
        profiles[key] = values.tolist()
    return profiles


def _aft_wake_probe(mesh, state, skin, bounds, mach):
    """Outer ridge wake alone, evaluated on identical raw aft skin for each resolution.

    A diagnostic decomposition, not a new boundary condition or the total
    downwash (the bound wall doublets and the shorter wakes are excluded).
    """
    from panel.p1_analytic_sheet_velocity import AnalyticSheetField

    beta = np.sqrt(1. - mach**2)
    scale = np.array([1., beta, beta])
    width = max(np.max(np.abs(g.gamma_y)) for g in mesh.groups)
    parts = []
    for group, row in zip(mesh.groups, state["group_results"], strict=True):
        if not np.isclose(np.max(np.abs(group.gamma_y)), width):
            continue
        gamma = np.asarray(row["gamma"]) * beta**2
        values = (group.gamma_hat @ gamma)[group.wake_faces]
        parts.append((group.wake_xyz * scale, group.wake_faces, values))
    tri = skin[0][skin[1]]
    av = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    centers = tri.mean(axis=1)
    aft = centers[:, 0] > bounds[0, 0] + .7 * np.ptp(bounds[:, 0])
    ids = np.flatnonzero(aft & (abs(av[:, 2]) > .7 * np.linalg.norm(av, axis=1)))
    if not len(ids):
        raise ValueError("No aft skin probes")
    # Equal projected-area strata bound evaluation cost on dense original STL.
    cdf = np.cumsum(abs(av[ids, 2]))
    ix = ids[np.searchsorted(cdf, cdf[-1] * ((np.arange(256)+.5) / 256))]
    vz = AnalyticSheetField(parts, freestream=(0., 0., 0.)).evaluate_many(centers[ix]*scale)[:, 2]/beta
    return dict(mean=float(vz.mean()), median=float(np.median(vz)), rms=float(np.sqrt(vz @ vz / len(vz))),
                outer_sheets=len(parts), probes=len(np.unique(ix)))


def _cut_spans(group):
    if group.wall_contact_intervals is not None:
        return [(first+1, first+length) for first, length in group.wall_contact_intervals]
    nodes = group.wake_attachment_nodes
    # A smooth contact interpolates two neighbouring physical TE stations.
    smooth = np.count_nonzero(group.gamma_hat[nodes], axis=1) > 1
    return np.flatnonzero(np.diff(np.r_[False, smooth, False])).reshape(-1, 2)


def _ridge_summary(group):
    """Describe the actual positive-side attachments, including smooth wall cuts."""
    line = group.wake_xyz[group.wake_attachment_nodes]
    cuts = []
    sharp = []
    start = 0
    for lo, hi in _cut_spans(group):
        sharp.append(line[start:lo])
        start = hi
        path = line[lo-1:hi+1]
        if path[-1, 1] <= 0:
            continue
        half = path[path[:, 1] >= 0]
        cuts.append(dict(root=bool(path[0, 1] < 0), start=half[0].tolist(), end=half[-1].tolist(),
                         length=float(np.linalg.norm(np.diff(half, axis=0), axis=1).sum())))
    sharp.append(line[start:])
    # Keep interpolated smooth cuts separate from the physical TE support.
    # A root repair may extend a sheet without restoring any sharp stations.
    sharp_spans = []
    for run in sharp:
        positive = run[run[:, 1] >= 0]
        if len(positive):
            sharp_spans.append(dict(start=positive[0].tolist(), end=positive[-1].tolist(),
                                    nodes=len(positive)))
    return dict(name=group.name, y_min=float(group.gamma_y.min()), y_max=float(group.gamma_y.max()),
                stations=len(group.gamma_y)-2, cuts=cuts, sharp_spans=sharp_spans)


def _isolated_root(mesh, choice):
    """Select by span, never by part metadata. Require a real symmetric contact."""
    ridges = sorted((g for g in mesh.groups if g.gamma_y.max() > 0), key=lambda g: g.gamma_y.max())
    if not ridges or (choice == "inner" and len(ridges) < 2):
        raise ValueError("No requested positive-span ridge")
    group = ridges[-1] if choice == "outer" else ridges[0]
    wall = group.wake_wall_indices[group.wake_attachment_nodes]
    for lo, hi in _cut_spans(group):
        a, b = map(int, wall[[lo-1, hi]])
        if mesh.xyz[a, 1] < 0 < mesh.xyz[b, 1]:
            return group, ("gap", a, b)
    raise ValueError("Selected ridge has no smooth root bridge")


def _check_isolation(base, control, selected, gap):
    """Require the two halves and all other wake sheets to be preserved."""
    def ids(g):
        return tuple(g.wake_wall_indices[g.wake_attachment_nodes])

    before = {ids(g): g for g in base.groups if g is not selected}
    after = {ids(g): g for g in control.groups}
    wall = ids(selected)
    halves = {wall[:wall.index(gap[1])+1], wall[wall.index(gap[2]):]}
    if set(after) != set(before) | halves:
        raise ValueError("Root removal changed additional attachments")
    for key, g in before.items():
        other = after[key]
        if not (np.array_equal(other.wake_xyz, g.wake_xyz)
                and np.array_equal(other.gamma_hat, g.gamma_hat)):
            raise ValueError("Root removal also changed a neighbouring wake")


def _run(job):
    import cProfile
    import pstats

    *args, refine_fixed, use_profile = job
    profile = cProfile.Profile() if use_profile else None
    start = time.perf_counter()
    if profile is None:
        result = _evaluate(args, refine_fixed=refine_fixed)
    else:
        result = profile.runcall(_evaluate, args, refine_fixed=refine_fixed)
        result["timings"] = {
            name: dict(calls=nc, inclusive_s=ct, self_s=tt)
            for (_, _, name), (_, nc, tt, ct, _) in pstats.Stats(profile).stats.items()
            if name in ("mesh_exposed_skin", "candidate_mesh", "geometry_audit",
                        "_deflect_wake_clear_of_walls", "solve_exact_panel_outlet",
                        "_drape_wake_outside_walls", "classify_swept_wall")}
    result["elapsed_s"] = time.perf_counter() - start
    return result


def _evaluate(job, *, refine_fixed=False):
    root, case, scale, mach, angles, device, mode, reynolds, probe, incidence, frozen_wall = job
    result = dict(case=case, scale=scale, mach=mach, rows=[], no_bridges=mode == "all")
    try:
        folder = root / f"case_{case}"
        area, chord = (float((folder / name).read_text()) for name in ("reference_area_m2.txt", "mac.txt"))
        skin = _half_stl(folder / f"design_{case}.stl")
        bounds = np.stack((skin[0].min(axis=0), skin[0].max(axis=0)))
        result["aft_incidence_deg"] = incidence
        result["frozen_wall"] = frozen_wall
        wall_input = skin
        if incidence:
            # Identical deformation on the raw skin (probes) and optional fixed connectivity.
            x0 = bounds[0, 0] + .7 * np.ptp(bounds[:, 0])

            def bend(points):
                moved = points.copy()
                moved[:, 2] -= np.maximum(points[:, 0] - x0, 0.) * np.tan(np.deg2rad(incidence))
                return moved

            skin = (bend(skin[0]), skin[1])
            if not frozen_wall:
                wall_input = skin
        xyz, faces, meta = mesh_exposed_skin(
            *wall_input, mesh_scale=1. if refine_fixed else scale, half_model=True, return_meta=True)
        if frozen_wall:
            result["base_mesh_sha16"] = mesh_content_sha16(xyz, faces)
            if incidence:
                xyz = bend(xyz)
        result["mesh_sha16"] = mesh_content_sha16(xyz, faces)
        component_id = meta["face_component_id"]
        if mode != "all":
            mesh = build_panel_mesh(xyz, faces, ref_area=area, ref_chord=chord, component_id=component_id)
        if refine_fixed:
            from panel.adaptive_mesh import bisect_wall
            from panel.skin_mesh import _measures

            # Refine only the discretization of the same polyhedron; keep
            # all wake geometry and material attachments inherited from it.
            growth = scale**-2 - 1.
            result.update(base_mesh_sha16=result["mesh_sha16"], base_faces=len(faces),
                          requested_growth=growth)
            if growth:
                mesh = bisect_wall(mesh, _measures(xyz, faces)[0], growth)
                xyz = mesh.xyz[:mesh.n_half_vertices]
                faces = mesh.faces[:mesh.n_half_faces]
                component_id = mesh.face_component_id
                result["mesh_sha16"] = mesh_content_sha16(xyz, faces)
        if mode:
            from panel.automatic_wake import candidate_mesh
            from panel.solver_config import load_dpanel_solver_config

            wm = load_dpanel_solver_config().wake_mesh
            options = {"continuous_root": False}
            if mode != "all":
                result["isolated_root"] = mode
                selected, gap = _isolated_root(mesh, mode)
                options = {"_excluded_bridge_ids": {gap}, "_check_mirror_bridges": True}
            control = candidate_mesh(
                xyz, faces, reference_area=area, reference_chord=chord, symmetry=True,
                wake_panels=wm.wake_panels, wake_chords=wm.wake_chords, max_wedge_deg=wm.max_wedge_deg,
                min_downstream=wm.min_downstream, unstructured_auto_te=True, **options)
            if mode != "all":
                _check_isolation(mesh, control, selected, gap)
            mesh = control
        if not mesh.half_model:
            raise ValueError("Expected a positive-y half model")
        result.update(faces=len(faces), bounds=bounds.tolist(), ridges=[
            _ridge_summary(g) for g in mesh.groups if g.gamma_y.max() > 0])
    except Exception as exc:
        result["error"] = repr(exc)
        return result
    cache = {}
    for angle in angles:
        row = dict(alpha=angle, accepted=False)
        result["rows"].append(row)
        try:
            _, state, geom, outlet = solve_exact_panel_outlet(
                mesh, angle, mach=mach, wake_mode="fixed", assembly_device=device,
                solve_device=device, operator_cache=cache, component_id=component_id)
            ok, status, _ = panel_state_acceptance(state, "fixed")
            row.update(status=status)
            loads = {key: float(state[key]) for key in ("CL", "CL_gamma", "CDi", "CD_pressure", "CM_y")}
            if not np.isfinite(list(loads.values())).all():
                raise ValueError("Nonfinite load")
            row.update(**loads)
            if ok and (probe or (mode is None and reynolds is None)):
                row["pressure_profiles"] = _pressure_profiles(geom, outlet, angle, bounds)
                if probe:
                    try:
                        row["aft_wake"] = _aft_wake_probe(mesh, state, skin, bounds, mach)
                    except Exception as exc:
                        row["aft_wake_error"] = repr(exc)
            if ok and reynolds is not None:
                result["_area"] = geom.areas[0].cpu().numpy()
                row["te_jump"] = _check_jump(mesh, state, geom, outlet)
                result.setdefault("_signals", {})[angle] = _signals(geom, outlet, angle, mach, reynolds)
            row["accepted"] = ok
        except Exception as exc:
            row["error"] = repr(exc)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, nargs="+", required=True)
    parser.add_argument("--data", type=Path, required=True, help="COCOANet data directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scales", nargs="+", type=float, default=[1., .9, .8])
    parser.add_argument("--angles", nargs="+", type=float, default=[0., 3., 4., 5., 8.])
    parser.add_argument("--mach", type=float, default=.2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--profile", action="store_true", help="Record inclusive CPU call timings")
    parser.add_argument("--aft-probe", action="store_true")
    parser.add_argument("--frozen-wall", action="store_true",
                        help="Bend existing wall nodes instead of remeshing; rebuild automatic wakes")
    parser.add_argument("--refine-frozen-wake", action="store_true",
                        help="Bisect a default-scale wall using face areas and inherit its exact wake")
    parser.add_argument("--aft-incidence", type=float, nargs="+", default=[0.],
                        help="Slope change in degrees aft of 70%% raw x extent before remeshing")
    compare = parser.add_mutually_exclusive_group()
    compare.add_argument("--compare-joins", action="store_true", help="Also solve with all automatic ridge joins disabled")
    compare.add_argument("--isolate-root", choices=("outer", "inner"),
                         help="Disable only the root bridge on the largest or smallest positive-span ridge")
    parser.add_argument("--reynolds", type=float, default=3.e6, help="For v5 derived features only")
    args = parser.parse_args()
    if len(set(args.angles)) != len(args.angles):
        parser.error("Supply each angle once")
    mode = "all" if args.compare_joins else args.isolate_root
    if args.refine_frozen_wake and (mode or args.frozen_wall
                                  or not all(np.sqrt(.5) <= s <= 1. for s in args.scales)):
        parser.error("Frozen-wake refinement needs scales in [sqrt(.5), 1] without wall/bridge controls")
    jobs = [(args.data, case, scale, args.mach, args.angles, args.device, disable,
             args.reynolds if mode else None, args.aft_probe, incidence, args.frozen_wall,
             args.refine_frozen_wake, args.profile)
            for case in args.case for scale in args.scales
            for incidence in args.aft_incidence
            for disable in ([None, mode] if mode else [None])]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        results = list(pool.map(_run, jobs))
    comparisons = []
    if mode:
        for baseline, control in zip(results[::2], results[1::2]):
            if ("mesh_sha16" in baseline and "mesh_sha16" in control
                    and baseline["mesh_sha16"] != control["mesh_sha16"]):
                raise ValueError("Different wall meshes in paired comparison")
            comparisons.append(dict(case=baseline["case"], scale=baseline["scale"],
                                    aft_incidence_deg=baseline["aft_incidence_deg"],
                                    control_minus_base_loads=_compare_loads(baseline, control),
                                    **_compare_signals(baseline, control, args.angles)))
    count = sum(row["accepted"] for r in results for row in r["rows"])
    planned = len(jobs)*len(args.angles)
    report = dict(planned=planned, accepted=count, angles=args.angles, results=results)
    if mode:
        report["control"] = mode
        report.update(v5_reynolds=args.reynolds, signal_comparisons=comparisons)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"fixed: {count}/{planned} with finite diagnostics; {sum('error' in r for r in results)} mesh failures")


if __name__ == "__main__":
    main()
