"""Time the geometry-only mesh, wake initialization and fixed solve on real BlendedNet cases."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import time
from unittest.mock import patch


def _section_bounds(x, f, stations):
    import numpy as np

    a = x[f]
    b = np.roll(a, 1, axis=1)
    bounds = []
    for y in stations:
        crosses = (a[..., 1] < y) != (b[..., 1] < y)
        aa, bb = a[crosses], b[crosses]
        frac = (y-aa[:, 1])/(bb[:, 1]-aa[:, 1])
        cut = aa[:, 0] + frac*(bb[:, 0]-aa[:, 0])
        bounds.append((cut.min(), cut.max()))
    return np.array(bounds)


def _track1_summary(geom, outlet, case):
    import torch

    from panel.neural.features import build_derived_features, trailing_edge_jump

    with torch.no_grad():
        feat = build_derived_features(geom, outlet, case.alpha_deg, case.mach, case.reynolds)
        valid = geom.valid
        phys = feat.phys_features[valid]
        finite = bool(torch.isfinite(phys).all() and torch.isfinite(feat.geom_features[valid]).all())
        weights = geom.areas[valid]
        weights = weights / weights.sum()
        jump = trailing_edge_jump(geom, feat.phi_panel)[geom.te_valid]
        return dict(physics_channels=int(phys.shape[-1]), finite=finite,
                    edge_strips=int(jump.numel()),
                    edge_jump_rms=float(jump.square().mean().sqrt()) if jump.numel() else None,
                    cross_wash_rms=float((weights * (0.10 * phys[:, 10].sinh()).square()).sum().sqrt()) if finite else None,
                    deflection_wash_rms=float((weights * (0.05 * phys[:, 11].sinh()).square()).sum().sqrt()) if finite else None)


def _wake_attachment_report(mesh, source):
    """Measure the proposed banks and bridges before allowing contact repair."""
    import numpy as np

    tri = mesh.xyz[mesh.faces]
    normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    groups = []
    for g in mesh.groups:
        attachments = g.wake_xyz[g.wake_attachment_nodes]
        pos = attachments[(attachments[:, 1] > 0) & (attachments[:, 1] < source['points'][:, 1].max())]
        sample = pos[np.linspace(0, len(pos)-1, min(8, len(pos)), dtype=int)] if len(pos) else pos
        aft = _section_bounds(source['points'], source['faces'], sample[:, 1])
        keep = g.te_xyz[:, 1] >= 0
        bank_tilt = np.array([[normal[top, 2].mean(), normal[bot, 2].mean()]
                              for (top, bot), use in zip(g.te_face_pairs, keep, strict=True)
                              if use and len(top) and len(bot)]).reshape(-1, 2)
        groups.append(dict(
            name=g.name, stations=len(attachments), positive_shedding_stations=int(keep.sum()),
            y_bounds=[float(attachments[:, 1].min()), float(attachments[:, 1].max())],
            bridges=len(g.wall_contact_intervals or ()),
            bridge_y_bounds=[attachments[[first, first+length], 1].tolist()
                             for first, length in (g.wall_contact_intervals or ())],
            positive_samples=np.round(sample, 5).tolist(),
            aft_slack=np.round(aft[:, 1]-sample[:, 0], 5).tolist() if len(sample) else [],
            bank_normal_z_median=np.median(bank_tilt, axis=0).tolist() if len(bank_tilt) else [],
            opposed_vertical_banks=int(np.count_nonzero(bank_tilt[:, 0]*bank_tilt[:, 1] < 0)),
        ))
    return groups


def _run(task):
    import numpy as np

    import panel.automatic_wake as wake
    import panel.p1_geometry_contact as contact
    from panel.neural import build_panel_mesh, panel_state_acceptance, solve_exact_panel_outlet
    from panel.mesh_quality import compute_mesh_quality_metrics
    from panel.universal_mesher import mesh_exposed_skin
    from tools.neural.blendednet_io import read_blendednet_vtk

    case, device, stage_limit, mmgs, mmgs_metric, scratch, face_target, no_bridge, track1, support_pitch = task
    result = dict(geometry=case.geom_name, case=case.case_name, alpha=case.alpha_deg, mach=case.mach)
    repairs = []
    original_deflect = wake._deflect_wake_clear_of_walls
    original_audit = contact.geometry_audit

    def trace_audit(mesh, *args, **kwargs):
        audit = original_audit(mesh, *args, **kwargs)
        if 'before_repair' not in result:
            counts = audit['detail']['contacts']
            pairs = counts['pre_existing_pairs'] + counts['violations']
            groups = {g.name: g for g in mesh.groups}
            locations = []
            for name in sorted({p['group'] for p in pairs}):
                group = groups[name]
                hits = [p for p in pairs if p['group'] == name]
                wall = mesh.xyz[mesh.faces[[p['wall_face'] for p in hits]]].mean(axis=1)
                wake_xyz = group.wake_xyz[group.wake_faces[[p['wake_face'] for p in hits]]]
                locations.append(dict(group=name, recorded_pairs=len(hits),
                                      wall_centroid_bounds=[wall.min(axis=0).tolist(), wall.max(axis=0).tolist()],
                                      wake_x_bounds=[float(wake_xyz[..., 0].min()), float(wake_xyz[..., 0].max())]))
            result['before_repair'] = dict(groups=_wake_attachment_report(mesh, surf),
                                           reason=audit['reason'],
                                           pre_existing=counts['pre_existing'],
                                           violations=counts['violations_count'],
                                           hit_locations=locations)
        return audit

    def trace_deflect(mesh, chord, **options):
        start = time.perf_counter()
        repaired, audit = original_deflect(mesh, chord, **options)
        repairs.append(dict(
            seconds=time.perf_counter()-start,
            accepted=not audit['reason'] and not audit['detail']['contacts']['pre_existing'],
            max_shift_over_chord=max((float(np.max(np.linalg.norm(a.wake_xyz-b.wake_xyz, axis=1)))
                                      / chord for a, b in zip(mesh.groups, repaired.groups, strict=True)), default=0.),
        ))
        return repaired, audit

    stage = 'read'
    try:
        start = time.perf_counter()
        surf = read_blendednet_vtk(case.vtk_path)
        result['read_s'] = time.perf_counter() - start
        stage = 'mesh'
        start = time.perf_counter()
        settings = dict(half_model=True, return_meta=True, target_faces=face_target)
        if mmgs:
            from tools._mmgs_skin_trial import remesh_skin
            trial = partial(remesh_skin, executable=mmgs, scratch=scratch, metric=mmgs_metric,
                            support_pitch=support_pitch)
            with patch('panel.skin_mesh.remesh_skin', trial):
                x, f, meta = mesh_exposed_skin(surf['points'], surf['faces'], **settings)
        else:
            x, f, meta = mesh_exposed_skin(surf['points'], surf['faces'], **settings)
        result['mesh_s'] = time.perf_counter() - start
        quality = compute_mesh_quality_metrics(x, f)
        stations = x[:, 1].max() * np.linspace(.02, .98, 100)
        ref = _section_bounds(surf['points'], surf['faces'], stations)
        meshed = _section_bounds(x, f, stations)
        le_delta = np.abs(meshed[:, 0] - ref[:, 0]) / (ref[:, 1] - ref[:, 0])
        result.update(source_faces=len(surf['faces']), faces=len(f), p95_ar=quality['p95_ar'],
                      p95_area_jump=quality['p95_area_jump'], pass_count=1+len(meta['rejected_passes']),
                      le_error_p95_pct=100*float(np.percentile(le_delta, 95)),
                      le_error_max_pct=100*float(np.max(le_delta)),
                      thin_base_contractions=meta['thin_base_contractions'], rejected=meta['rejected_passes'])
        result.update({key: value for key, value in meta.items() if key.startswith('trial_')})
        if stage_limit == 'surface':
            return result
        stage = 'wake'
        wake._deflect_wake_clear_of_walls = trace_deflect
        start = time.perf_counter()
        options = dict(ref_area=1., ref_chord=1., symmetry=True, component_id=meta['face_component_id'])
        with patch.object(contact, 'geometry_audit', trace_audit):
            if no_bridge:
                no_root_bridge = partial(wake.candidate_mesh, continuous_root=False)
                with patch('panel.neural.exact_bridge.candidate_mesh', no_root_bridge):
                    pm = build_panel_mesh(x, f, **options)
            else:
                pm = build_panel_mesh(x, f, **options)
        result['wake_s'] = time.perf_counter() - start
        result['groups'] = _wake_attachment_report(pm, surf)
        if stage_limit == 'fixed':
            stage = 'fixed'
            start = time.perf_counter()
            final, state, geom, outlet = solve_exact_panel_outlet(
                pm, alpha_deg=case.alpha_deg, mach=0., wake_mode='fixed',
                assembly_device=device, solve_device=device, operator_cache={},
            )
            accepted, reason, _ = panel_state_acceptance(state, 'fixed')
            result.update(fixed_s=time.perf_counter()-start, accepted=accepted, reason=reason)
            result['loads'] = {key: float(state[key]) for key in ('CL', 'CD_pressure', 'CM_y') if key in state}
            result['fixed_wake_groups'] = len(final.groups)
            if accepted and track1:
                stage = 'track1'
                result['track1'] = _track1_summary(geom, outlet, case)
    except Exception as exc:
        from panel.metric_skin import RemeshRejected
        if isinstance(exc, RemeshRejected):
            result.update(exc.diagnostics, mesh_s=time.perf_counter()-start)
        result.update(error_stage=stage, error=f'{type(exc).__name__}: {exc}')
    finally:
        wake._deflect_wake_clear_of_walls = original_deflect
    result['repairs'] = repairs
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--case', nargs='+', default=['geom_000', 'geom_500', 'geom_949'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--device', default='cuda')
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument('--mesh-only', action='store_true', help='Stop after wake initialization')
    stage.add_argument('--surface-only', action='store_true', help='Stop after surface mesh quality checks')
    parser.add_argument('--mmgs', help='Path to an MMGS executable for the offline trial')
    parser.add_argument('--mmgs-metric', choices=('directional', 'scalar', 'native-aniso'), default='directional')
    parser.add_argument('--directional-support-pitch', type=float,
                        help='Audit required front-wall samples spaced in units of the nominal panel length')
    parser.add_argument('--no-root-bridge', action='store_true', help='Disable root bridge inference for this audit')
    parser.add_argument('--track1-features', action='store_true', help='Audit the v5 inputs on accepted fixed solves')
    parser.add_argument('--face-reference', type=Path, help='Use the measured face counts of this comparison report as targets')
    args = parser.parse_args()
    if args.directional_support_pitch is not None and (
            not args.mmgs or args.mmgs_metric != 'directional' or args.directional_support_pitch <= 0):
        parser.error('--directional-support-pitch requires directional MMGS and positive spacing')

    from tools.neural.blendednet_io import load_blendednet_cases

    root = args.data_root / 'blendednet' / 'extracted'
    cases = load_blendednet_cases(root, 'train', only_existing_vtk=True)
    chosen = []
    for name in args.case:
        candidates = [c for c in cases if name in (c.case_name, c.geom_name)
                      and abs(c.beta_deg) < 1e-6 and 0 < c.mach < .78]
        if not candidates:
            parser.error(f'no supported BlendedNet train data for {name}')
        chosen.append(min(candidates, key=lambda c: (abs(c.alpha_deg-6.), c.case_name)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ref_faces = {} if not args.face_reference else {
        g['geometry']: g['faces'] for g in json.loads(args.face_reference.read_text(encoding='utf-8'))
    }
    limit = 'surface' if args.surface_only else ('wake' if args.mesh_only else 'fixed')
    tasks = [(case, args.device, limit, args.mmgs, args.mmgs_metric, args.out.parent.resolve(),
              ref_faces.get(case.geom_name), args.no_root_bridge, args.track1_features,
              args.directional_support_pitch) for case in chosen]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_run, tasks))
    report = json.dumps(results, indent=2, allow_nan=False)
    args.out.write_text(report + '\n', encoding='utf-8')
    print(report, flush=True)


if __name__ == '__main__':
    main()
