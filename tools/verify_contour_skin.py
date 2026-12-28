"""Audit a single Gmsh contour mesh on BlendedNet and analytical controls."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
import json
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from tools.verify_blendednet_meshing import _section_bounds, _track1_summary, _wake_attachment_report
from tools.verify_metric_skin_controls import _surface


CONTROLS = {'swept-thin': 1850, 'rounded': 1850, 'two-wings': 3200}


def _nose_resolution(source, x, f, ys, bounds):
    """Measure physical edge pitch and front normals against the same source bank."""
    from scipy.spatial import cKDTree

    from panel.skin_mesh import positive_skin
    from panel.universal_mesher import _closest_points_on_triangles

    def coordinates(p):
        x_le = np.interp(p[:, 1], ys, bounds[:, 0])
        local_chord = np.interp(p[:, 1], ys, bounds[:, 1]-bounds[:, 0])
        return (p[:, 0]-x_le)/local_chord, local_chord

    def central_span(p):
        return (p[:, 1] >= ys[0]) & (p[:, 1] <= ys[-1])

    edges = np.unique(np.sort(np.column_stack((f.ravel(), np.roll(f, -1, axis=1).ravel())), axis=1), axis=0)
    ep = x[edges]
    centers = ep.mean(axis=1)
    u, chord = coordinates(centers)
    lengths = np.linalg.norm(ep[:, 1]-ep[:, 0], axis=1)/chord
    front = (u < .08) & central_span(centers)
    mid = (.25 < u) & (u < .65) & central_span(centers)
    if not (front.any() and mid.any()):
        raise ValueError('Missing front or midchord edges in audit')

    src_x, src_f = positive_skin(source['points'], source['faces'])
    src = src_x[src_f]
    centers = src.mean(axis=1)
    u, chord = coordinates(centers)
    use = (u < .08) & central_span(centers)
    if not use.any():
        raise ValueError('No source triangles in front-normal audit')
    samples = centers[use]
    cross = np.cross(src[use, 1]-src[use, 0], src[use, 2]-src[use, 0])
    weights = np.linalg.norm(cross, axis=1)
    normals = cross/weights[:, None]
    dst = x[f]
    dst_normals = np.cross(dst[:, 1]-dst[:, 0], dst[:, 2]-dst[:, 0])
    dst_normals /= np.linalg.norm(dst_normals, axis=1)[:, None]
    k = min(len(dst), 20)
    nearby = cKDTree(dst.mean(axis=1)).query(samples, k=k)[1].reshape(len(samples), k)
    closest, _ = _closest_points_on_triangles(np.repeat(samples, k, axis=0), dst[nearby.ravel()])
    distances = np.linalg.norm(closest.reshape(len(samples), k, 3)-samples[:, None, :], axis=2)
    # Resolve ambiguous nearby banks by preferring a parallel tangent plane; still
    # report the position and normal differences of the selected actual triangle.
    cosine = np.abs(np.einsum('ijk,ik->ij', dst_normals[nearby], normals))
    col = np.argmin(distances + .005*chord[use, None]*(1.-cosine), axis=1)
    idx = np.arange(len(samples))
    tilt = np.degrees(np.arccos(np.clip(cosine[idx, col], 0., 1.)))
    dist = distances[idx, col]/chord[use]

    def weighted_p95(v):
        order = np.argsort(v)
        return float(np.interp(.95, np.cumsum(weights[order])/weights.sum(), v[order]))

    return dict(front_pitch_pct=100*float(np.median(lengths[front])),
                mid_pitch_pct=100*float(np.median(lengths[mid])),
                front_normal_error_p95_deg=weighted_p95(tilt),
                front_surface_error_p95_pct=100*weighted_p95(dist))


def _intersection_sites(points, faces):
    """Report intersecting faces in fractions of the input bounding box."""
    from panel.skin_mesh import _REMESH_LOCK

    with _REMESH_LOCK:
        try:
            import pymeshlab as ml
        except UnicodeDecodeError:
            # Match the native validation fallback for localized plugin output.
            import sys
            ml = sys.modules.get('pymeshlab.pmeshlab')
            if ml is None:
                raise
        ms = ml.MeshSet()
        ms.add_mesh(ml.Mesh(points, faces))
        ms.apply_filter("compute_selection_by_self_intersections_per_face")
        selected = np.flatnonzero(ms.current_mesh().face_selection_array())
    if not len(selected):
        return dict(count=0)
    lo = points.min(axis=0)
    centers = (points[faces[selected]].mean(axis=1)-lo)/np.maximum(np.ptp(points, axis=0), 1e-30)
    return dict(count=len(selected), bbox=np.array([centers.min(axis=0), centers.max(axis=0)]).tolist(),
                sample=centers[np.linspace(0, len(centers)-1, min(len(centers), 16), dtype=int)].tolist())


def _initial_contact_locations(mesh, hits):
    """Locate static contacts in wake material coordinates, including bridge support."""
    from panel.p1_filament_free_wake import structured_wake
    from panel.p1_geometry_contact import _segment_triangle_t

    result = {}
    for group in mesh.groups:
        pairs = [p for p in hits['pre_existing_pairs'] + hits['violations'] if p['group'] == group.name]
        if not pairs:
            continue
        grid = structured_wake(group)
        # structured_wake validates two successive triangles per strip cell.
        xyz = group.wake_xyz[grid]
        s = np.vstack((np.zeros(grid.shape[1]), np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=2), axis=0)))
        station = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz[0], axis=0), axis=1))]
        material = np.empty((group.wake_xyz.shape[0], 2))
        material[grid, 0] = s
        material[grid, 1] = station
        bridge = np.zeros(grid.shape[1]-1, dtype=bool)
        for start, count in group.wall_contact_intervals or ():
            bridge[start:start+count] = True
        records = []
        for pair in pairs:
            row, strip = divmod(pair['wake_face']//2, grid.shape[1]-1)
            ids = group.wake_faces[pair['wake_face']]
            wake = group.wake_xyz[ids]
            wall = mesh.xyz[mesh.faces[pair['wall_face']]]
            points = []
            for tri, other in ((wake, wall), (wall, wake)):
                for i in range(3):
                    a, b = tri[i], tri[(i+1)%3]
                    t = _segment_triangle_t(a, b, other, 1e-9)
                    if t is not None:
                        points.append(a + t*(b-a))
            distance = float(material[ids, 0].min())
            location = None
            station_at_hit = None
            if points:
                uv = np.linalg.lstsq((wake[1:]-wake[0]).T, (np.asarray(points)-wake[0]).T, rcond=None)[0].T
                coordinates = material[ids[0]] + uv @ (material[ids[1:]]-material[ids[0]])
                i = int(np.argmin(coordinates[:, 0]))
                distance, station_at_hit = np.maximum(coordinates[i], 0.) / mesh.numerical_chord
                location = points[i].tolist()
            else:
                distance /= mesh.numerical_chord
            records.append(dict(**pair, row=row, strip=strip, on_bridge=bool(bridge[strip]),
                                distance_over_numerical_chord=float(distance),
                                station_over_numerical_chord=station_at_hit, contact_xyz=location,
                                root_xyz=xyz[0, strip:strip+2].mean(axis=0).tolist(),
                                wall_centroid=wall.mean(axis=0).tolist()))
        result[group.name] = dict(reported_pairs=len(records),
                                  on_bridge_pairs=sum(r['on_bridge'] for r in records),
                                  first=min(records, key=lambda r: r['distance_over_numerical_chord']),
                                  first_off_bridge=min((r for r in records if not r['on_bridge']),
                                                       key=lambda r: r['distance_over_numerical_chord'], default=None))
    return result


def _run(task):
    import panel.automatic_wake as wake
    import panel.p1_geometry_contact as contact
    import panel.skin_mesh as skin
    from panel.contour_skin import mesh_contour_skin
    from panel.mesh_quality import compute_mesh_quality_metrics
    from panel.metric_skin import RemeshRejected
    from panel.neural import build_panel_mesh, panel_state_acceptance, solve_exact_panel_outlet
    from tools.neural.blendednet_io import read_blendednet_vtk

    name, case, target, stage_limit, device, sampling, inspection_dir, diagnose_wall, *options = task
    angle, diagnose_wake, compare_bridge, alpha, compare_extension = options or (180., False, False, 6., False)
    original_audit = contact.geometry_audit
    original_deflect = wake._deflect_wake_clear_of_walls
    report = dict(geometry=name, target_faces=target, feature_angle_deg=angle)
    wake_report = report
    if case is not None:
        report.update(case=case.case_name, alpha=case.alpha_deg)

    original_validate = skin._validate

    def trace_validate(p, g, h, *args):
        try:
            return original_validate(p, g, h, *args)
        except ValueError as exc:
            if str(exc).startswith('Self-intersection'):
                try:
                    report['wall_intersections'] = dict(
                        source=_intersection_sites(*skin.positive_skin(src['points'], src['faces'])),
                        output=_intersection_sites(*skin._finish_half(p, g, h)),
                    )
                except Exception as diagnostic_error:
                    report['wall_intersection_report_error'] = str(diagnostic_error)
            raise

    def trace_audit(mesh, *args, **kwargs):
        audit = original_audit(mesh, *args, **kwargs)
        if 'before_repair' not in wake_report:
            hits = audit['detail']['contacts']
            wake_report['before_repair'] = dict(groups=_wake_attachment_report(mesh, src),
                                                reason=audit['reason'], pre_existing=hits['pre_existing'],
                                                violations=hits['violations_count'])
            if diagnose_wake:
                wake_report['before_repair']['locations'] = _initial_contact_locations(mesh, hits)
                wake_report['before_repair']['locations_truncated'] = (
                    len(hits['pre_existing_pairs']) + len(hits['violations'])
                    < hits['pre_existing'] + hits['violations_count'])
        return audit

    def trace_deflect(mesh, chord, **options):
        start = perf_counter()
        repaired, audit = original_deflect(mesh, chord, **options)
        wake_report['deflection'] = dict(seconds=perf_counter()-start, reason=audit['reason'],
                                         max_shift_over_chord=max((float(np.max(np.linalg.norm(
                                             a.wake_xyz-b.wake_xyz, axis=1)))/chord
                                             for a, b in zip(mesh.groups, repaired.groups, strict=True)), default=0.))
        return repaired, audit

    stage = 'source'
    try:
        spec = None
        start = perf_counter()
        if case is not None:
            src = read_blendednet_vtk(case.vtk_path)
        elif name in CONTROLS:
            src = dict(zip(('points', 'faces'), _surface(name)))
        else:
            from panel.universal_mesher import exposed_skin
            from tools.verify_unified_mesh_and_freewake import freeass_spec_to_geometry3d, sample_freeass_aircraft_spec
            family, seed = name.split(':', 1)
            spec = sample_freeass_aircraft_spec(family, seed=int(seed))
            src = dict(zip(('points', 'faces'), exposed_skin(freeass_spec_to_geometry3d(spec), sampling=sampling)))
        report.update(source_s=perf_counter()-start, source_faces=len(src['faces']))

        stage = 'surface'
        start = perf_counter()
        feature_angle = nullcontext()
        if angle != 180.:
            import gmsh
            classify = gmsh.model.mesh.classifySurfaces
            feature_angle = patch.object(gmsh.model.mesh, 'classifySurfaces',
                                         lambda _angle, *args: classify(math.radians(angle), *args))
        with feature_angle, (patch.object(skin, '_validate', trace_validate) if diagnose_wall else nullcontext()):
            x, f, meta = mesh_contour_skin(src['points'], src['faces'], target_faces=target, return_meta=True)
        report.update(mesh_s=perf_counter()-start, faces=len(f),
                      area_drift_pct=100*(meta['area_ratio']-1), volume_drift_pct=100*(meta['volume_ratio']-1),
                      **{key: value for key, value in meta.items() if key.startswith('trial_')})
        if inspection_dir is not None:
            file_tag = name.replace(':', '_')
            destination = inspection_dir / f'{file_tag}_gmsh_contour.json'
            destination.write_text(json.dumps(dict(
                schema='dpanel.mesh_inspection.v1', geometry=name, method='gmsh_contour_metric',
                half_model=True, coordinates=x.tolist(), faces=f.tolist()), allow_nan=False), encoding='utf-8')
            report['inspection_file'] = str(destination)
        q = compute_mesh_quality_metrics(x, f)
        report.update(p95_ar=q['p95_ar'], p95_area_jump=q['p95_area_jump'])
        if spec is None:
            ys = x[:, 1].max()*np.linspace(.02, .97, 100)
            bounds = _section_bounds(src['points'], src['faces'], ys)
            err = (_section_bounds(x, f, ys)-bounds)/(bounds[:, 1:]-bounds[:, :1])
            report.update(le_error_p95_pct=100*float(np.percentile(abs(err[:, 0]), 95)),
                          le_roughness_p95_pct=100*float(np.percentile(abs(np.diff(err[:, 0], n=2)), 95)),
                          aft_error_p95_pct=100*float(np.percentile(abs(err[:, 1]), 95)))
            report.update(_nose_resolution(src, x, f, ys, bounds))
        if stage_limit == 'surface':
            return report

        stage = 'wake'
        start = perf_counter()
        ref = dict(ref_area=1., ref_chord=1.) if spec is None else dict(
            ref_area=spec['reference_area'], ref_chord=spec['reference_chord'], ref_point=tuple(spec['reference_point']))

        def build():
            return build_panel_mesh(x, f, symmetry=True, **ref, component_id=meta['face_component_id'])

        with patch.object(wake, '_deflect_wake_clear_of_walls', trace_deflect), patch.object(contact, 'geometry_audit', trace_audit):
            pm = build()
        report.update(wake_s=perf_counter()-start, groups=_wake_attachment_report(pm, src))

        alt = None
        if compare_bridge:
            from panel.neural import exact_bridge
            original_candidate = exact_bridge.candidate_mesh
            wake_report = report['no_root_bridge'] = {}
            start = perf_counter()
            try:
                with (patch.object(wake, '_deflect_wake_clear_of_walls', trace_deflect),
                      patch.object(contact, 'geometry_audit', trace_audit),
                      patch.object(exact_bridge, 'candidate_mesh',
                                   lambda *a, **kw: original_candidate(*a, **kw, continuous_root=False))):
                    alt = build()
                wake_report['groups'] = _wake_attachment_report(alt, src)
            except ValueError as exc:
                wake_report['error'] = str(exc)
            wake_report['wake_s'] = perf_counter()-start
        if stage_limit == 'wake' or (case is None and not (compare_bridge or compare_extension)):
            return report

        stage = 'fixed'
        solve_alpha = case.alpha_deg if case is not None else alpha

        def solve(model, result):
            start = perf_counter()
            solved_mesh, state, geom, outlet = solve_exact_panel_outlet(
                model, alpha_deg=solve_alpha, mach=0., wake_mode='fixed', assembly_device=device,
                solve_device=device, operator_cache={})
            accepted, reason, _ = panel_state_acceptance(state, 'fixed')
            result.update(alpha=solve_alpha, fixed_s=perf_counter()-start, accepted=accepted, reason=reason,
                          loads={key: float(state[key]) for key in ('CL', 'CDi', 'CD_pressure', 'CM_y')
                                 if state.get(key) is not None})
            if compare_extension and accepted:
                from tools.verify_implicit_wake import compare_finite_extension
                sample = np.linspace(0, len(f)-1, min(len(f), 384), dtype=int)
                try:
                    result['finite_extension'] = compare_finite_extension(
                        solved_mesh, state['gamma'], x[f[sample]].mean(axis=1), solve_alpha, device)
                except ValueError as exc:
                    result['finite_extension_error'] = str(exc)
            return geom, outlet

        geom, outlet = solve(pm, report)
        if alt is not None:
            try:
                solve(alt, wake_report)
            except (RuntimeError, ValueError) as exc:
                wake_report['fixed_error'] = f'{type(exc).__name__}: {exc}'
        if case is not None and report['accepted']:
            stage = 'track1'
            report['track1'] = _track1_summary(geom, outlet, case)
    except Exception as exc:
        if isinstance(exc, RemeshRejected):
            report.update(exc.diagnostics)
        report.update(error_stage=stage, error=f'{type(exc).__name__}: {exc}')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--case', nargs='+', default=['geom_000', 'geom_500', 'geom_949'],
                        help='BlendedNet geometry, analytical control, or freeAss family:seed')
    parser.add_argument('--face-reference', type=Path, help='JSON report with measured face counts')
    parser.add_argument('--target-faces', type=int, help='Requested half-wall count for all selected cases')
    parser.add_argument('--source-sampling', type=float, default=1., help='Increase CAD tessellation resolution')
    parser.add_argument('--stage', choices=('surface', 'wake', 'fixed'), default='fixed')
    parser.add_argument('--diagnose-wall', action='store_true', help='Localize self-intersecting faces after a wall rejection')
    parser.add_argument('--feature-angle', type=float, default=180., help='Experimental Gmsh feature angle in degrees')
    parser.add_argument('--diagnose-wake', action='store_true', help='Locate initial wall contacts against the wake strip and material row')
    parser.add_argument('--compare-root-bridge', action='store_true', help='Build the wake again on the same wall with root bridging disabled')
    parser.add_argument('--compare-finite-extension', action='store_true', help='Compare analytic and explicit far strips beyond the full wall envelope')
    parser.add_argument('--alpha', type=float, default=6., help='Fixed-solve angle for analytical controls and CAD wake comparisons')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--inspection-dir', type=Path, help='Export validated half walls for Web inspection')
    args = parser.parse_args()
    if not 0 < args.feature_angle <= 180:
        parser.error('--feature-angle must be in (0, 180]')
    if args.inspection_dir is not None:
        args.inspection_dir.mkdir(parents=True, exist_ok=True)
    refs = {} if args.face_reference is None else {
        row['geometry']: row['faces'] for row in json.loads(args.face_reference.read_text(encoding='utf-8'))
        if row.get('faces') is not None}
    cases = []
    if any(name not in CONTROLS and ':' not in name for name in args.case):
        from tools.neural.blendednet_io import load_blendednet_cases
        cases = load_blendednet_cases(args.data_root/'blendednet'/'extracted', 'train', only_existing_vtk=True)
    tasks = []
    for name in args.case:
        case = None
        if name not in CONTROLS and ':' not in name:
            candidates = [c for c in cases if name in (c.case_name, c.geom_name)
                          and abs(c.beta_deg) < 1e-6 and 0 < c.mach < .78]
            if not candidates:
                parser.error(f'no supported BlendedNet train data for {name}')
            case = min(candidates, key=lambda c: (abs(c.alpha_deg-6.), c.case_name))
        default = CONTROLS.get(name, 3000 if case is not None else 2400)
        target = refs.get(name, default if args.target_faces is None else args.target_faces)
        tasks.append((name, case, target, args.stage, args.device, args.source_sampling, args.inspection_dir,
                      args.diagnose_wall, args.feature_angle, args.diagnose_wake, args.compare_root_bridge, args.alpha,
                      args.compare_finite_extension))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    collected = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run, task): i for i, task in enumerate(tasks)}
        for future in as_completed(futures):
            row = future.result()
            collected[futures[future]] = row
            report = json.dumps([collected[i] for i in sorted(collected)], allow_nan=False, indent=2)
            tmp = args.out.with_suffix('.tmp')
            tmp.write_text(report+'\n', encoding='utf-8')
            tmp.replace(args.out)
            print(json.dumps(dict(geometry=row['geometry'], faces=row.get('faces'),
                                  mesh_s=row.get('mesh_s'), error=row.get('error')), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
