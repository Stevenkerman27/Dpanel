"""Compare production and a single native adaptation on geometric controls."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from tools.verify_blendednet_meshing import _section_bounds


def _wing(offset=(0., 0., 0.)):
    from panel.loft_mesh import ring_mesh, section_to_ring

    u = .5*(1.-np.cos(np.linspace(0., np.pi, 65)))
    shape = 5*(.2969*np.sqrt(u)-.126*u-.3516*u**2+.2843*u**3-.1036*u**4)
    shape[-1] = 0.
    rings = [section_to_ring(.48*y + (.8-.36*y)*u, y, z, -z)
             for y in np.linspace(0., 1.2, 71) for z in [.085*(.8-.36*y)*shape]]
    x, f = ring_mesh(rings)
    return x+offset, f


def _rounded():
    from panel.loft_mesh import ring_mesh

    az = np.linspace(0., 2*np.pi, 128, endpoint=False)
    t = np.linspace(0., np.pi/2., 64, endpoint=False)
    rings = [np.column_stack((.8*np.cos(a)*np.cos(az), np.full_like(az, .48*np.sin(a)),
                              .21*np.cos(a)*np.sin(az))) for a in t]
    x, f = ring_mesh(rings, cap=False)
    rim = np.arange(len(x)-len(az), len(x))
    f = np.vstack((f, np.column_stack((rim, np.roll(rim, -1), np.full_like(rim, len(x))))))
    return np.vstack((x, [0., .48, 0.])), f


def _surface(case):
    if case == 'rounded':
        return _rounded()
    x, f = _wing()
    if case == 'swept-thin':
        return x, f
    other, tri = _wing((.9, 0., .38))
    return np.vstack((x, other)), np.vstack((f, tri+len(x)))


def _run(task):
    from panel.mesh_quality import compute_mesh_quality_metrics
    from panel.metric_skin import RemeshRejected, remesh_skin
    from panel.neural import build_panel_mesh
    from panel.universal_mesher import mesh_exposed_skin

    name, exe, scratch = task
    x, f = _surface(name)
    goal = 3200 if name == 'two-wings' else 1850
    ys = x[:, 1].max()*np.linspace(.02, .97, 120)
    ref = _section_bounds(x, f, ys)
    report = {'case': name}
    for method in ('production', 'directional', 'directional_support'):
        reply = {}
        report[method] = reply
        start = perf_counter()
        try:
            options = dict(target_faces=goal, half_model=True)
            if method == 'production':
                p, g = mesh_exposed_skin(x, f, **options)
            else:
                trial = partial(remesh_skin, executable=exe, scratch=scratch,
                                support_pitch=.24 if method == 'directional_support' else None)
                with patch('panel.skin_mesh.remesh_skin', trial):
                    p, g = mesh_exposed_skin(x, f, **options)
            fit = _section_bounds(p, g, ys)
            quality = compute_mesh_quality_metrics(p, g)
            err = (fit[:, 0]-ref[:, 0])/(ref[:, 1]-ref[:, 0])
            reply.update(mesh_s=perf_counter()-start, faces=len(g),
                         ar_p95=quality['p95_ar'], leading_p95_pct=100*float(np.percentile(abs(err), 95)),
                         leading_roughness_p95_pct=100*float(np.percentile(abs(np.diff(err, n=2)), 95)))
        except (ValueError, RuntimeError) as exc:
            reply['mesh_error'] = str(exc)
            if isinstance(exc, RemeshRejected):
                reply.update(exc.diagnostics)
            continue
        start = perf_counter()
        try:
            mesh = build_panel_mesh(p, g)
            reply['positive_side_groups'] = sum(bool(np.any(group.te_xyz[:, 1] > 0)) for group in mesh.groups)
        except (ValueError, RuntimeError) as exc:
            reply['wake_error'] = str(exc)
        reply['wake_s'] = perf_counter()-start
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mmgs', required=True)
    parser.add_argument('--workers', default=3, type=int)
    parser.add_argument('--case', nargs='+', choices=('swept-thin', 'rounded', 'two-wings'),
                        default=['swept-thin', 'rounded', 'two-wings'])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(name, args.mmgs, args.out.parent.resolve()) for name in args.case]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        report = json.dumps(list(pool.map(_run, jobs)), allow_nan=False, indent=2)
    args.out.write_text(report+'\n', encoding='utf-8')
    print(report, flush=True)


if __name__ == '__main__':
    main()
