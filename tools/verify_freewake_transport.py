"""Compare experimental wake maps on the same frozen half-model input.

Run with ``python -m tools.verify_freewake_transport``. The transport
substitutions are scoped to each worker and are not production solver modes.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from contextlib import ExitStack
import json
import multiprocessing
import traceback

import numpy as np


def norm(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    return v / np.maximum(norm(v)[..., None], 1e-14)


def trial(task):
    from panel import p1_filament_free_wake as fw, p1_geometry_contact as gc
    from tools.verify_unified_mesh_and_freewake import (
        build_panel_mesh, freeass_spec_to_geometry3d, load_dpanel_solver_config,
        mesh_geometry_universal, preferred_solve_device, solve_exact_panel_outlet,
    )
    import torch

    key, alpha, spec, mode, probe, contact, do_fixed = task
    if mode.startswith('mid') and not contact:
        raise ValueError('midpoint trials need a first contact from a matching direct-map run')
    cfg = load_dpanel_solver_config()
    t0 = perf_counter()
    x, f, meta = mesh_geometry_universal(freeass_spec_to_geometry3d(spec), half_model=True, return_meta=True)
    mesh = build_panel_mesh(x, f, ref_area=float(spec['reference_area']), ref_chord=float(spec['reference_chord']),
                            ref_point=tuple(spec['reference_point']), symmetry=True, solver_config=cfg,
                            component_id=meta.get('face_component_id'))
    mesh_seconds = perf_counter() - t0
    chord = float(mesh.numerical_chord)
    velocity, audit, target = fw.wake_velocity, gc.geometry_audit, fw.line_target_with_wall_avoidance
    call = None
    initial_mesh = None
    snapshot = {}
    steering = []
    removed_normal = []
    local_evaluations = 0
    t0 = perf_counter()

    def capture_velocity(m, state, points, *args, **kwargs):
        nonlocal call, initial_mesh
        v = velocity(m, state, points, *args, **kwargs)
        if initial_mesh is None:
            initial_mesh = m
        call = m, state, args, kwargs, v.copy()
        return v

    def capture_target(xyz, vel, lengths, *args, **kwargs):
        nonlocal local_evaluations
        raw = fw.line_target(xyz, vel, lengths)
        if mode == 'plain':
            return raw, 0
        if mode in ('root_seed', 'root_tangent'):
            bridge = kwargs.get('bridge_weights')
            if bridge is None:
                return raw, 0
            local = vel.copy()
            weight = (1.0-bridge)[...,None]
            if mode == 'root_seed':
                for seed_group in initial_mesh.groups:
                    seed = seed_group.wake_xyz[fw.structured_wake(seed_group)]
                    if seed.shape == xyz.shape and np.array_equal(seed[0],xyz[0]):
                        local += weight*(unit(np.diff(seed,axis=0))-[1.,0.,0.])
                        break
            else:
                wall, clear = args
                active = (weight[...,0] > 1e-6).ravel()
                p = (0.5*(xyz[:-1]+xyz[1:])).reshape(-1,3)[active]
                found, _, normals, _ = fw._query_wall_distance(p,wall,2*clear,gpu_wall=kwargs.get('gpu_wall'))
                inds = np.flatnonzero(active)[found]
                normals = normals[found]
                # Replace the axial part by its projection onto the local wet
                # wall tangent; do not move the attachment or add an outward kick.
                local.reshape(-1,3)[inds] -= weight.reshape(-1,1)[inds]*normals[:,0,None]*normals
            result = fw.line_target(xyz,local,lengths)
            edit = norm(result-raw)/chord
            steering.append(dict(max_over_chord=float(edit.max()),rms_over_chord=float(np.sqrt(np.mean(edit**2)))))
            return result, 0
        if mode.startswith('mid'):
            if not contact or call is None:
                return raw, 0
            m, st, va, vk, _ = call
            g = next(g for g in m.groups if g.name == contact['group'])
            gg = fw.structured_wake(g)
            source_root = g.wake_xyz[gg[0]]
            if gg.shape != xyz.shape[:2]:
                return raw, 0
            same_source = np.array_equal(xyz[0], source_root)
            root = source_root if same_source else source_root*[1.,-1.,1.]
            dist = norm(xyz[0,:,None,:]-root[None,:,:])
            partner_cols = dist.argmin(axis=1)
            if not same_source and dist[np.arange(len(root)),partner_cols].max() > 1e-8*chord:
                return raw, 0
            target_group = next(gg for gg in m.groups if gg.wake_xyz.shape[0] == xyz.shape[0]*xyz.shape[1]
                   and np.array_equal(gg.wake_xyz[fw.structured_wake(gg)[0]], xyz[0]))
            row = int(contact['wake_row'])
            col = int(contact['wake_column'])
            if mode == 'mid_refined':
                row += int(row > 0)
            # Advect the collision patch plus a small adjoining halo and exact mirror partner.
            ncols = gg.shape[1]
            weights = np.zeros(ncols)
            for i, src_col in enumerate(partner_cols):
                width = min(abs(src_col-col), abs(src_col-col-1))
                weights[i] = (1.0, 1.0, 0.75, 0.3)[width] if width <= 3 else 0.
            refl = xyz[0]*[1.,-1.,1.]
            d = norm(refl[:,None,:]-xyz[0][None,:,:])
            im = d.argmin(axis=1)
            same_group = d[np.arange(ncols),im] <= 1e-9*chord
            weights[same_group] = np.maximum(weights[same_group],weights[im[same_group]])
            ids = np.flatnonzero(weights)
            w = weights[ids,None]
            out = raw.copy()
            start = 0 if mode == 'mid_roots' else max(0,row-1)
            stop = min(len(lengths), row+2)
            n = 8 if mode == 'mid8' else 4
            bridge = kwargs.get('bridge_weights')
            # Probe only the unmodified field. Re-parameterize the chord between
            # integrated row endpoints; never add an outward velocity/position kick.
            pp = xyz[start,ids].copy() if mode == 'mid_anchor' else raw[start,ids].copy()
            for rk in range(start,len(lengths)):
                v0 = unit(vel[rk,ids]); vref = v0
                ds = lengths[rk,ids,None]
                if rk < stop:
                    def stage(p):
                        nonlocal local_evaluations
                        local_evaluations += 1
                        u = velocity(m, st, p, *va, **{**vk, 'point_groups': np.full(len(p), target_group.name, dtype=object)})
                        if bridge is not None:
                            b = bridge[rk,ids,None]
                            u = b*u + (1-b)*[1.,0.,0.]
                        return unit(u)
                    at = pp.copy()
                    h = ds/n
                    vnext = v0
                    for j in range(n):
                        if j:
                            vnext = stage(at)
                        at += h * stage(at + 0.5*h*vnext)
                    vref = unit(at-pp)
                # Blend directions in the spanwise halo, not wall-normal locations.
                out[rk+1,ids] = out[rk,ids] + ds * unit(w*vref + (1-w)*v0)
                pp = out[rk+1,ids]
            edit = norm(out - raw) / chord
            steering.append(dict(max_over_chord=float(edit.max()), rms_over_chord=float(np.sqrt(np.mean(edit**2)))))
            return out, 0
        if mode == 'tangent':
            wall, clearance = args
            bridge = kwargs.get('bridge_weights')
            v, hits = fw.avoid_wall_velocity((xyz[:-1]+xyz[1:])*0.5, vel, wall, clearance*0.25,
                 excluded_mask=kwargs.get('excluded_mask'), protect_mask=None if bridge is None else bridge<0.5,
                 gpu_wall=kwargs.get('gpu_wall'), mask_key=kwargs.get('mask_key'))
            removed_normal.append(float(norm(vel-v).max()))
            out = fw.line_target(xyz, v, lengths)
        else:
            out, hits = target(xyz, vel, lengths, *args, **kwargs)
        if mode in ('budget', 'turn_budget'):
            width = norm(np.diff(xyz, axis=1))
            support = 0.5 * np.minimum(np.c_[width[:,0], width], np.c_[width, width[:,-1]])
            if mode == 'budget':
                delta = out-raw
                out = raw + delta * np.minimum(1, support/np.maximum(norm(delta), 1e-14))[...,None]
            else:
                raw_dir = unit(np.diff(raw,axis=0))
                delta_dir = unit(np.diff(out,axis=0)) - raw_dir
                ratio = np.minimum(1, support[:-1]/np.maximum(lengths*norm(delta_dir),1e-14))
                out = fw.line_target(xyz,raw_dir+ratio[...,None]*delta_dir,lengths)
        edit = norm(out - raw) / chord
        if hits:
            steering.append(dict(max_over_chord=float(edit.max()), rms_over_chord=float(np.sqrt(np.mean(edit**2)))))
        return out, hits

    def capture_audit(m, candidate, *args, **kwargs):
        result = audit(m, candidate, *args, **kwargs)
        if not snapshot and call is not None and m is call[0] and result['reason'] == 'wall':
            v = result['detail']['contacts']['violations']
            if v:
                snapshot.update(call=call, hit=v[0], candidate={k: a.copy() for k, a in candidate.items()})
        return result

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    solve_kw = dict(solver_config=cfg, assembly_device=device, solve_device=preferred_solve_device(device),
                    compute_l2_diagnostics=False)
    with ExitStack() as stack:
        stack.enter_context(patch.object(fw, 'wake_velocity', capture_velocity))
        stack.enter_context(patch.object(gc, 'geometry_audit', capture_audit))
        stack.enter_context(patch.object(fw, 'line_target_with_wall_avoidance', capture_target))
        if mode != 'baseline':
            stack.enter_context(patch.object(fw, '_deflect_wall_violations', lambda *a, **kw: False))
        if mode == 'mid_refined':
            from dataclasses import replace
            from panel.adjoint_amr import insert_rows
            from panel.automatic_wake import freestream_wake
            original_solve = fw.solve_filament_free_wake
            def refine(m, a, **kw):
                m = freestream_wake(m,a)
                nrow = int(contact['wake_row'])
                hit_group = next(g for g in m.groups if g.name==contact['group'])
                root = hit_group.wake_xyz[fw.structured_wake(hit_group)[0]]*[1.,-1.,1.]
                def on_patch(g):
                    if g.name == hit_group.name:
                        return True
                    p = g.wake_xyz[fw.structured_wake(g)[0]]
                    return len(p)==len(root) and norm(p[:,None,:]-root[None,:,:]).min(axis=1).max() < 1e-8*chord
                rows = list(range(max(0,nrow-1),nrow+1))
                m = replace(m, groups=tuple(insert_rows(g,rows) if on_patch(g) else g for g in m.groups))
                return original_solve(m, a, warm_start=True, **kw)
            stack.enter_context(patch.object(fw, 'solve_filament_free_wake', refine))
        final, state, _, _ = solve_exact_panel_outlet(mesh, alpha, wake_mode='free_filament', **solve_kw)
    def group_loads(out):
        return {g['name']:{k:g[k] for k in ('CL_pressure','CL_gamma','wake_triangles')} for g in out.get('group_results',[])}
    report = dict(case=key, alpha=alpha, mode=mode, device=device, n_faces=len(f), chord=chord, mesh_seconds=mesh_seconds,
                  seconds=perf_counter()-t0, l1=bool(state['converged']), status=state['free_wake_status'],
                  first_wall_contact=state.get('first_wall_contact'),
                  loads={k:float(state[k]) for k in ('CL','CD_pressure','CM_y')},
                  groups=group_loads(state),
                  group_x={g.name:float(g.wake_xyz[fw.structured_wake(g)[0],0].mean()) for g in final.groups},
                  max_removed_normal_speed=max(removed_normal, default=0.),
                  extra_velocity_queries=local_evaluations,
                  accepted_recovery_max=max((h.get('wall_recovery_correction_max',0.) for h in state['history']
                                             if 'step_rms' in h), default=None),
                  last_map=state['history'][-1]['map_rms'], last_span=state['history'][-1]['load_window_span'],
                  steering_max=max((r['max_over_chord'] for r in steering), default=0.),
                  steering_rms_max=max((r['rms_over_chord'] for r in steering), default=0.))
    if do_fixed:
        _, fixed, _, _ = solve_exact_panel_outlet(mesh, alpha, wake_mode='fixed', **solve_kw)
        report['fixed'] = {k:float(fixed[k]) for k in ('CL','CD_pressure','CM_y')}
        report['fixed_groups'] = group_loads(fixed)
    print(key, alpha, mode, report['status'], round(report['seconds'], 2), report['first_wall_contact'],
          'steering', round(report['steering_max'], 4), 'loads', report['loads'], flush=True)
    if not snapshot or not probe:
        return report

    snap_mesh, snap_state, args, kwargs, sampled = snapshot['call']
    hit = snapshot['hit']
    group = next(g for g in snap_mesh.groups if g.name == hit['group'])
    grid = fw.structured_wake(group)
    rows, cols = np.nonzero(np.isin(grid, group.wake_faces[hit['wake_face']]))
    row = int(rows.min())
    lo, hi = max(0, int(cols.min())-1), min(grid.shape[1], int(cols.max())+2)
    ws = group.wake_xyz[grid]
    # Use the same external-fluid starting line for every local integrator.
    start, stop = max(0, row-1), min(len(grid)-1, row+2)
    window = (slice(start,stop+1), slice(lo,hi))
    ref_grid = ws[window]
    lengths = norm(np.diff(ref_grid, axis=0))
    tol = 1e-9 * chord
    wall = gc.outward_wall_normals(snap_mesh.xyz, snap_mesh.faces)
    tris, nrm, tmin, tmax = wall
    n_wall = len(tris)
    if tmin[:,1].min() >= -tol and ref_grid[...,1].min() < -tol:
        sy = np.array([1.,-1.,1.])
        tris = np.concatenate((tris, tris[:, [0,2,1]]*sy))
        wall = tris, np.concatenate((nrm, nrm*sy)), tris.min(axis=1), tris.max(axis=1)
        tris, _, tmin, tmax = wall
    offset = 0
    for g in snap_mesh.groups:
        if g.name == group.name:
            break
        gg = fw.structured_wake(g)
        offset += (gg.shape[0]-1) * gg.shape[1]
    count = (grid.shape[0]-1) * grid.shape[1]
    coarse_v = sampled[offset:offset+count].reshape(grid.shape[0]-1, grid.shape[1], 3)[start:stop,lo:hi]

    def evaluate(p):
        return velocity(snap_mesh, snap_state, p, *args, **{**kwargs, 'point_groups': np.full(len(p), group.name, dtype=object)})

    def geometry(points):
        hit_faces, hit_cols, hit_intervals = set(), set(), set()
        sections = []
        for interval, (a,b) in enumerate(zip(points[:-1], points[1:])):
            for col,(p,q) in enumerate(zip(a,b)):
                near = np.flatnonzero(np.all(tmax >= np.minimum(p,q)-tol, axis=1) & np.all(tmin <= np.maximum(p,q)+tol, axis=1))
                for face in near:
                    t = gc._segment_triangle_t(p, q, tris[face], 1e-9)
                    if t is not None and 1e-8 < t <= 1.0:
                        hit_cols.add(col+lo)
                        hit_faces.add(int(face % n_wall))
                        hit_intervals.add(interval)
            for j in range(len(a)-1):
                sections.extend((np.stack((a[j], b[j], b[j+1])), np.stack((a[j], b[j+1], a[j+1]))))
        sheet_hits = 0
        for tri in sections:
            near = np.flatnonzero(np.all(tmax >= tri.min(axis=0)-tol, axis=1) & np.all(tmin <= tri.max(axis=0)+tol, axis=1))
            if any(gc.classify_new_triangle(tri, tris[face], tol=tol).violation for face in near):
                sheet_hits += 1
        return dict(hit_cols=sorted(hit_cols), hit_faces=sorted(hit_faces), hit_intervals=len(hit_intervals),
                    sheet_triangle_hits=sheet_hits, y_range_over_chord=[float(points[...,1].min()/chord),float(points[...,1].max()/chord)])

    def integrate(n, mode):
        paths = [ref_grid[0].copy()]
        min_speed, correction = float('inf'), 0.
        t0 = perf_counter()
        def stage(p):
            nonlocal min_speed, correction
            v = evaluate(p)
            min_speed = min(min_speed, float(norm(v).min()))
            if mode == 'slip':
                w, _ = fw.avoid_wall_velocity(p, v, wall, 0.006*chord)
                correction = max(correction, float(norm(w-v).max()))
                v = w
            return v
        for length_i, v0 in zip(lengths, coarse_v):
            ds = length_i[:,None] / n
            for _ in range(n):
                p = paths[-1]
                if mode == 'coarse':
                    v = v0
                else:
                    v = stage(p)
                step = ds
                if mode == 'time':
                    step = ds / np.maximum(norm(v0)[:,None], 1e-12)
                    v = stage(p+0.5*step*v)
                elif mode in ('rk2','slip'):
                    v = unit(stage(p + 0.5*ds*unit(v)))
                else:
                    v = unit(v)
                paths.append(p + step*v)
        points = np.array(paths)
        return points, dict(seconds=perf_counter()-t0, min_speed=None if mode=='coarse' else min_speed,
                            max_slip_velocity=correction, **geometry(points))

    results, paths = {}, {}
    for mode,n in [('coarse',1),('euler',8),('rk2',8),('rk2',24),('slip',24),('time',24)]:
        label = f'{mode}_{n}'
        path, results[label] = integrate(n, mode)
        paths[label] = path[::n]
    for label, result in results.items():
        result['max_delta_from_fine_rk2_over_chord'] = float((norm(paths[label]-paths['rk2_24'])/chord).max())
    candidate = snapshot['candidate'][group.name][grid][window]
    report.update(probe=dict(row=row, columns=list(range(lo,hi)), start_row=start, stop_row=stop,
                             exact_initial_patch=geometry(ref_grid), rejected_patch=geometry(candidate),
                             candidate_delta_from_rk2_over_chord=float(norm(candidate-paths['rk2_24']).max()/chord),
                             paths=results))
    print(key, alpha, 'probe', json.dumps(report['probe']), flush=True)
    return report


def safe_trial(task):
    try:
        return trial(task)
    except Exception as exc:
        key, alpha, _, mode, *_ = task
        traceback.print_exc()
        return dict(case=key, alpha=alpha, mode=mode, l1=False, error=f'{type(exc).__name__}: {exc}')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--specs', type=Path, required=True)
    parser.add_argument('--case', action='append', required=True, metavar='FAMILY:SEED:ANGLE')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--mode', action='append', choices=('baseline', 'plain', 'tangent', 'budget', 'turn_budget', 'mid4', 'mid8', 'mid_anchor', 'mid_roots', 'mid_refined', 'root_seed', 'root_tangent'))
    parser.add_argument('--probe', action='store_true', help='Resample the first rejected patch in the frozen field.')
    parser.add_argument('--contacts', type=Path, help='Prior direct-map runs to locate the patch for midpoint trials.')
    parser.add_argument('--fixed', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    cli = parser.parse_args()
    if cli.workers < 1:
        parser.error('--workers must be positive')
    specs = json.loads(cli.specs.read_text(encoding='utf-8'))
    contacts = {(r['case'],r['alpha']):r['first_wall_contact'] for r in json.loads(cli.contacts.read_text()) if r['mode']=='plain'} if cli.contacts else {}
    tasks = []
    for sel in cli.case:
        key, alpha = sel.rsplit(':',1)
        tasks.extend((key, float(alpha), specs[key], m, cli.probe, contacts.get((key,float(alpha))), cli.fixed) for m in (cli.mode or ['baseline']))
    if len(tasks) == 1:
        results = [safe_trial(tasks[0])]
    else:
        if cli.workers == 1:
            parser.error('multi-case or multi-mode evaluation requires multiple workers')
        with ProcessPoolExecutor(max_workers=min(cli.workers,len(tasks)), mp_context=multiprocessing.get_context('spawn')) as pool:
            results = list(pool.map(safe_trial, tasks))
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    cli.out.write_text(json.dumps(results, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)), encoding='utf-8')


if __name__ == '__main__':
    main()
