"""Compare RANS pressure probes with different hints on the same fixed panel solution.

This is a development audit, not a source of training shards. A small ridge
probe tests incremental pressure information with entire geometries held out.
Wall data do not measure the normal wash off the wall.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from panel.neural.exact_bridge import build_panel_mesh, panel_state_acceptance, panel_teacher_acceptance, solve_exact_panel_outlet
from panel.neural.features import build_derived_features, extract_mesh_wake_seam_meta
from panel.neural.sensors import integrate_surface_loads, project_surface_rans_to_panel
from panel.universal_mesher import mesh_exposed_skin
from tools.neural.check_fixed_stability import _pressure_profiles
from tools.neural.cocoanet_io import _flow, _half_stl, _load_wall, _stl_vertices, read_cocoanet_catalog
from tools.neural.precompute_engine import mesh_content_sha16


def _load_rans(root, case, run, alpha, audit, lower, upper):
    path = Path(audit['path'])
    result = path.parents[2].name
    if (path.parents[3].name != f'case_{case}'
            or abs(float(path.parents[1].name.removeprefix('alpha_')) - alpha) > 1e-6
            or not (result == f'results_{run}' or (run == '1' and result == 'results'))):
        raise ValueError('RANS audit does not match catalog case, run and angle')
    return _load_wall(root / f'case_{case}' / result / path.parents[1].name / 'surfaces'
                      / 'surface_farfield_body.vtp', lower, upper)


def _matrix(derived):
    geo, phys, cond = (t[0].detach().cpu().numpy() for t in
                       (derived.geom_features, derived.phys_features, derived.global_cond))
    return np.column_stack((geo, np.broadcast_to(cond, (len(geo), len(cond))), phys))


def _pressure_error(cp, target, w, centers, bounds):
    err2 = np.square(cp-target)
    weighted = w * err2
    ranked = np.argsort(-err2)
    budget = np.minimum(w[ranked], np.maximum(.01 - (np.cumsum(w[ranked])-w[ranked]), 0.))
    worst, = ranked[:1]
    pos = (centers - bounds[0]) / np.ptp(bounds, axis=0)
    return dict(panel_cp_range=[float(cp.min()), float(cp.max())],
                rans_cp_range=[float(target.min()), float(target.max())],
                worst_face=dict(xyz_fraction=pos[worst].tolist(), panel_cp=float(cp[worst]),
                                rans_cp=float(target[worst]), supported_area_fraction=float(w[worst])),
                top_1pct_area_error_share=float(budget @ err2[ranked] / max(weighted.sum(), 1e-30)),
                aft30_error_share=float(weighted[pos[:, 0] >= .7].sum() / max(weighted.sum(), 1e-30)))


def _run(job):
    root, case, scale, samples, device = job
    torch.set_num_threads(2)
    began = time.perf_counter()
    report = dict(case=case, scale=scale, conditions=[])
    data = []
    folder = root / f'case_{case}'
    stl = folder / f'design_{case}.stl'
    try:
        verts = _stl_vertices(stl)
        lower, upper = verts.min(0).astype(float)/1000, verts.max(0).astype(float)/1000
        area, chord = (float((folder / n).read_text()) for n in ('reference_area_m2.txt', 'mac.txt'))
        x, f, meta = mesh_exposed_skin(*_half_stl(stl), mesh_scale=scale, half_model=True, return_meta=True)
        cid = meta['face_component_id']
        model = build_panel_mesh(x, f, ref_area=area, ref_chord=chord, component_id=cid)
        local = extract_mesh_wake_seam_meta(model, x, f, cid, local_support=True)
        base = extract_mesh_wake_seam_meta(model, x, f, cid)
        report.update(faces=len(f), mesh_sha16=mesh_content_sha16(x, f),
                      groups=len(model.groups), cuts=sum(len(g.wall_contact_intervals or ()) for g in model.groups),
                      stations={name: int(m['te_valid'].sum()) for name, m in [('old', base), ('local', local)]},
                      strip_length={name: float((m['te_pos_b'] - m['te_pos_a']).norm(dim=-1).sum())
                                    for name, m in [('old', base), ('local', local)]},
                      setup_s=time.perf_counter()-began)
    except Exception as exc:
        return dict(report, error=repr(exc)), data

    cache = {}
    bounds = np.array([lower, upper])
    for row, audit in samples:
        a, run = float(row['alpha_deg']), row['run_id']
        entry = dict(run=run, alpha=a)
        report['conditions'].append(entry)
        try:
            if not np.allclose([area, chord], [audit['reference_area_m2'], audit['raw_mac']]):
                raise ValueError('Reference geometry changed since RANS audit')
            mach, re = _flow(float(row['velocity_magnitude_ms']), float(row['altitude_m']), chord)
            wall = _load_rans(root, case, run, a, audit, lower, upper)
            cp, cf, diag = project_surface_rans_to_panel(
                *(wall[k] for k in ('face_centers', 'face_normals', 'face_areas', 'face_cp', 'face_cf')), x, f,
                src_points=wall['points'], src_faces=wall['faces'], src_point_cp=wall['cp'], src_point_cf=wall['cf'],
                return_face_support=True, return_diagnostics=True)
            if not np.isfinite(cp).all() or not np.isfinite(cf).all() or diag['dst_symmetry_factor'] != 2.:
                raise ValueError('Expected finite pressure and friction on the positive half model')
            _, state, g, o = solve_exact_panel_outlet(
                model, a, mach=mach, wake_mode='fixed', assembly_device=device, solve_device=device,
                operator_cache=cache, component_id=cid)
            ok, status, _ = panel_state_acceptance(state, 'fixed')
            entry.update(mach=mach, reynolds=re, status=status)
            if not ok:
                continue
            teacher_ok, teacher_status, quality = panel_teacher_acceptance(state, 'fixed', g, o, mach=mach)
            entry.update(teacher_ok=teacher_ok, teacher_status=teacher_status,
                         minimum_pressure_ratio=quality.get('min_pressure_ratio'))
            if teacher_status == 'invalid_teacher_outlet':
                continue  # preserve the case in the denominator; no finite field to compare
            gl = replace(g, **{key: value.to(g.centers.device)[None] for key, value in local.items()})
            old, new = (build_derived_features(geom, o, a, mach, re, feature_version='v5')
                        for geom in (g, gl))
            common = list(range(10)) + list(range(12, old.phys_features.shape[-1]))
            torch.testing.assert_close(old.phys_features[..., common], new.phys_features[..., common], rtol=0, atol=0)
            torch.testing.assert_close(old.geom_features, new.geom_features, rtol=0, atol=0)
            w = g.areas[0].cpu().numpy().copy()
            w *= diag['surface_support']
            if np.any(~np.isfinite(w)) or w.sum() <= 0:
                raise ValueError('No reliable pressure projection support')
            w /= w.sum()
            bcp = o.cp[0].cpu().numpy()
            old_hint = old.phys_features[0, :, 10:12].cpu().numpy()
            new_hint = new.phys_features[0, :, 10:12].cpu().numpy()
            rms = lambda v: np.sqrt(w @ np.square(v)).tolist()
            cp_tensor = g.areas.new_tensor(cp)[None]
            projected = integrate_surface_loads(cp_tensor, g.areas.new_tensor(cf)[None], g, a)
            ref_loads = [float(row[key]) + float(audit[delta]) for key, delta in
                         [('CL', 'CL_error'), ('CD', 'CD_error'), ('CMy', 'CMy_stl_zero_error')]]
            entry.update(cp_panel_rmse=rms(bcp-cp), hint_rms=rms(old_hint), local_hint_rms=rms(new_hint),
                         hint_shift_rms=rms(old_hint-new_hint), panel_cl=float(state['CL']),
                         projected_loads=projected['loads'][0].tolist(), native_wall_loads=ref_loads,
                         surface_support=diag['strict_support_area_fraction'],
                         pressure_error=_pressure_error(bcp, cp, w, g.centers[0].cpu().numpy(), bounds),
                         pressure_profiles={name: _pressure_profiles(g, outlet, a, bounds)
                                            for name, outlet in [('panel', o), ('rans', replace(o, cp=cp_tensor))]})
            matrices = {name: _matrix(d) for name, d in (('old', old), ('local', new))}
            matrices['no_hint'] = matrices['old'].copy()
            matrices['no_hint'][:, [matrices['old'].shape[1] - old.phys_features.shape[-1] + i
                                   for i in (10, 11)]] = 0.
            n_geom = old.geom_features.shape[-1] + old.global_cond.shape[-1]
            matrices['geometry'] = matrices['old'][:, :n_geom]
            matrices['cp_only'] = np.column_stack((matrices['geometry'], bcp))
            if not all(np.isfinite(v).all() for v in matrices.values()):
                raise ValueError('Nonfinite pressure probe input')
            data.append(dict(case=case, scale=scale, run=run, matrices=matrices, w=w, cp=cp, base=bcp))
        except Exception as exc:
            entry['error'] = repr(exc)
    report['elapsed_s'] = time.perf_counter()-began
    return report, data


def _probe(data):
    """Equal area/condition/geometry weights, fixed regularization, no test selection."""
    cases = sorted({d['case'] for d in data})
    if len(cases) < 3:
        return []
    result = []
    for case in cases:
        train = [d for d in data if d['case'] != case]
        test = [d for d in data if d['case'] == case]
        counts = {c: sum(d['case'] == c for d in train) for c in cases if c != case}
        w = np.concatenate([d['w'] / counts[d['case']] for d in train]) / len(counts)
        probes = {f'{d["scale"]}:{d["run"]}': {} for d in test}
        for method in ('geometry', 'cp_only', 'no_hint', 'old', 'local'):
            x = np.concatenate([d['matrices'][method] for d in train])
            y = np.concatenate([d['cp'] - (0 if method == 'geometry' else d['base']) for d in train])
            mean = w @ x
            scale = np.sqrt(w @ np.square(x - mean)).clip(min=1e-4)
            z = (x - mean) / scale
            bias = w @ y
            coef = np.linalg.solve(z.T @ (w[:, None] * z) + .01 * np.eye(z.shape[1]), z.T @ (w * (y-bias)))
            for d in test:
                cp = ((d['matrices'][method] - mean) / scale) @ coef + bias
                if method != 'geometry':
                    cp += d['base']
                probes[f'{d["scale"]}:{d["run"]}'][method] = float(np.sqrt(d['w'] @ np.square(cp - d['cp'])))
        result.append(dict(held_geometry=case, cp_rmse=probes))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--case', nargs='+', required=True)
    p.add_argument('--scales', type=float, nargs='+', default=[1.])
    p.add_argument('--angles-per-case', type=int, default=3)
    p.add_argument('--device', default='cuda')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.angles_per_case < 2 or len(set(a.case)) != len(a.case) or len(set(a.scales)) != len(a.scales):
        p.error('Provide at least two angles per geometry and unique cases/scales')
    catalog = read_cocoanet_catalog(a.data)
    audit = {}
    with a.audit.open(encoding='utf8') as stream:
        for line in stream:
            r = json.loads(line)
            if 'error' not in r and 'reference_area_m2' in r:
                audit[r['case_id'], r['run_id']] = r
    jobs, selections = [], {}
    for case in a.case:
        eligible = sorted((r for r in catalog if r['case_id'] == case and float(r['beta_deg']) == 0.
                           and (case, r['run_id']) in audit), key=lambda r: (float(r['alpha_deg']), int(r['run_id'])))
        chosen = [eligible[i] for i in np.linspace(0, len(eligible)-1, min(len(eligible), a.angles_per_case), dtype=int)]
        selections[case] = [r['run_id'] for r in chosen]
        for scale in a.scales:
            jobs.append((a.data, case, scale, [(r, audit[case, r['run_id']]) for r in chosen], a.device))
    with ProcessPoolExecutor(a.workers) as pool:
        parts = list(pool.map(_run, jobs))
    observations = [d for _, rows in parts for d in rows]
    report = dict(selections=selections, accepted=len(observations),
                  selected_conditions=sum(len(job[3]) for job in jobs), requested=len(jobs)*a.angles_per_case,
                  results=[r for r, _ in parts], held_geometry_probe=_probe(observations))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    print(f"{report['accepted']}/{report['selected_conditions']} selected ({report['requested']} requested)")


if __name__ == '__main__':
    import multiprocessing as mp

    mp.set_start_method('spawn')
    main()
