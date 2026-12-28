"""Audit a single Gmsh contour mesh on BlendedNet and analytical controls."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
import json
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


def _run(task):
    import panel.automatic_wake as wake
    import panel.p1_geometry_contact as contact
    import panel.skin_mesh as skin
    from panel.contour_skin import mesh_contour_skin
    from panel.mesh_quality import compute_mesh_quality_metrics
    from panel.metric_skin import RemeshRejected
    from panel.neural import build_panel_mesh, panel_state_acceptance, solve_exact_panel_outlet
    from tools.neural.blendednet_io import read_blendednet_vtk

    name, case, target, stage_limit, device, sampling, inspection_dir, diagnose_wall = task
    original_audit = contact.geometry_audit
    original_deflect = wake._deflect_wake_clear_of_walls
    report = dict(geometry=name, target_faces=target)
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
        if 'before_repair' not in report:
            hits = audit['detail']['contacts']
            report['before_repair'] = dict(groups=_wake_attachment_report(mesh, src),
                                           reason=audit['reason'], pre_existing=hits['pre_existing'],
                                           violations=hits['violations_count'])
        return audit

    def trace_deflect(mesh, chord, **options):
        start = perf_counter()
        repaired, audit = original_deflect(mesh, chord, **options)
        report['deflection'] = dict(seconds=perf_counter()-start, reason=audit['reason'],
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
        with (patch.object(skin, '_validate', trace_validate) if diagnose_wall else nullcontext()):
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
        with patch.object(wake, '_deflect_wake_clear_of_walls', trace_deflect), patch.object(contact, 'geometry_audit', trace_audit):
            pm = build_panel_mesh(x, f, symmetry=True, **ref,
                                  component_id=meta['face_component_id'])
        report.update(wake_s=perf_counter()-start, groups=_wake_attachment_report(pm, src))
        if case is None or stage_limit == 'wake':
            return report

        stage = 'fixed'
        start = perf_counter()
        _, state, geom, outlet = solve_exact_panel_outlet(
            pm, alpha_deg=case.alpha_deg, mach=0., wake_mode='fixed', assembly_device=device,
            solve_device=device, operator_cache={})
        accepted, reason, _ = panel_state_acceptance(state, 'fixed')
        report.update(fixed_s=perf_counter()-start, accepted=accepted, reason=reason,
                      loads={key: float(state[key]) for key in ('CL', 'CDi', 'CD_pressure', 'CM_y') if state.get(key) is not None})
        if accepted:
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
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--inspection-dir', type=Path, help='Export validated half walls for Web inspection')
    args = parser.parse_args()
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
                      args.diagnose_wall))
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
