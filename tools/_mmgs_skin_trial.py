"""Offline MMGS comparison on the same canonical skin as the production mesher."""
from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def limit_size_gradient(raw, edges, lengths, slope):
    """Largest field below `raw` with |h_i-h_j| <= slope*length on each edge."""
    n = len(raw)
    a, b = edges.T
    cost = slope * lengths
    graph = coo_matrix((np.r_[cost, cost, raw],
                        (np.r_[a, b, np.full(n, n)], np.r_[b, a, np.arange(n)])),
                       shape=(n+1, n+1)).tocsr()
    return dijkstra(graph, indices=n)[:n]


def _surface_size(x, f, area, goal):
    from panel.skin_mesh import _compute_3d_lfs_and_curvature

    h = float(np.sqrt(area.sum() / (goal * np.sqrt(3.0) / 4.0)))
    curvature, _, _, thickness, _ = _compute_3d_lfs_and_curvature(x, f, h)
    # Sagitta h^2*k/8 constrains curved panels. Opposing-wall thickness is
    # pooled over a neighborhood so the limit does not vanish at a sharp rim.
    hausd = 0.015 * h
    curved = np.sqrt(8 * hausd / np.maximum(curvature, np.finfo(float).tiny))
    size = np.minimum(curved, 0.85 * thickness)
    edges = np.unique(np.sort(np.column_stack((f.ravel(), np.roll(f, 1, axis=1).ravel())), axis=1), axis=0)
    lengths = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)
    # The 0.2 slope gives a 1.2 ratio over one smaller target length. Using
    # physical distance makes this limit independent of the source edge count.
    return h, hausd, limit_size_gradient(np.clip(size, 0.18*h, 1.35*h), edges, lengths, 0.2)


def _write_input(folder, x, f, size):
    from panel.skin_mesh import _adjacency

    seam = _adjacency(f)[0]
    with (folder / 'input.mesh').open('w', encoding='ascii') as mesh:
        mesh.write(f'MeshVersionFormatted 2\nDimension 3\nVertices\n{len(x)}\n')
        np.savetxt(mesh, np.column_stack((x, np.zeros(len(x)))), fmt='%.17g %.17g %.17g %d')
        mesh.write(f'Triangles\n{len(f)}\n')
        np.savetxt(mesh, np.column_stack((f+1, np.ones(len(f), dtype=int))), fmt='%d')
        if len(seam):
            mesh.write(f'Edges\n{len(seam)}\n')
            np.savetxt(mesh, np.column_stack((seam+1, np.ones(len(seam), dtype=int))), fmt='%d')
            mesh.write(f'Ridges\n{len(seam)}\n')
            np.savetxt(mesh, np.arange(1, len(seam)+1), fmt='%d')
        mesh.write('End\n')
    if size is not None:
        with (folder / 'size.sol').open('w', encoding='ascii') as sol:
            sol.write(f'MeshVersionFormatted 2\nDimension 3\nSolAtVertices\n{len(x)}\n1 1\n')
            np.savetxt(sol, size, fmt='%.17g')
            sol.write('End\n')


def _read_output(path):
    """Read the two needed blocks of MMGS's ASCII Medit output."""
    def block(lines, name, dtype):
        for i, line in enumerate(lines):
            fields = line.split()
            if fields and fields[0] == name:
                remaining = (s for s in lines[i+1:] if s.strip() and not s.lstrip().startswith('#'))
                count = int(fields[1] if len(fields) == 2 else next(remaining))
                return np.loadtxt(remaining, dtype=dtype, usecols=(0, 1, 2), max_rows=count, ndmin=2)
        raise ValueError(f'MMGS output is missing {name}')

    lines = path.read_text(encoding='ascii').splitlines()
    return block(lines, 'Vertices', float), block(lines, 'Triangles', np.int64) - 1


def remesh_skin(x, f, goal, signature, *, executable, scratch, metric='scalar', **_):
    """One native adaptation from the dense reference; no production fallback."""
    from panel.skin_mesh import _adjacency, _measures, _validate, smooth_patches

    area, volume = _measures(x, f)
    start = time.perf_counter()
    if metric == 'scalar':
        h, hausd, size = _surface_size(x, f, area, goal)
        metric_args = ['-sol', 'size.sol']
    elif metric == 'native-aniso':
        h = float(np.sqrt(area.sum() / (goal * np.sqrt(3.0) / 4.0)))
        hausd, size = 0.015 * h, None
        metric_args = ['-A']
    else:
        raise ValueError(f'Unknown MMGS metric: {metric}')
    metric_s = time.perf_counter() - start
    with tempfile.TemporaryDirectory(prefix='mmgs-', dir=scratch) as directory:
        folder = Path(directory)
        _write_input(folder, x, f, size)
        start = time.perf_counter()
        proc = subprocess.run([executable, '-in', 'input.mesh', *metric_args,
                               '-out', 'output.mesh', '-hgrad', '1.2', '-hausd', str(hausd),
                               '-hmin', str(0.18*h), '-hmax', str(1.35*h), '-ar', '45'],
                              cwd=folder, capture_output=True, text=True, timeout=45)
        native_s = time.perf_counter() - start
        if proc.returncode or not (folder / 'output.mesh').is_file():
            raise ValueError(f'MMGS exit {proc.returncode}: {proc.stdout[-1100:]} {proc.stderr[-1100:]}')
        p, g = _read_output(folder / 'output.mesh')
    boundary = np.unique(_adjacency(g)[0])
    seam_drift = float(np.max(np.abs(p[boundary, 1]), initial=0.))
    if seam_drift > hausd:
        raise ValueError(f'MMGS boundary left the symmetry plane by {seam_drift/h:.4g} target edges')
    # The input has only one type of open boundary. Restore its exact plane
    # after curved ridge interpolation, within the adaptation error budget.
    p[boundary, 1] = 0.
    p, g, stats, ratios = _validate(p, g, h, signature, area, volume)
    n, labels = smooth_patches(p, g)
    return p, g, dict(method=f'mmgs_{metric}_trial', face_component_id=labels,
                      n_components=n, half_model=True, half_stats=stats, watertight=True,
                      n_faces_half=len(g), n_faces_full=2*len(g), target_faces=goal, h_base=h,
                      area_ratio=float(ratios[0]), volume_ratio=float(ratios[1]),
                      rejected_passes=[], thin_base_contractions=0,
                      trial_metric_s=metric_s, trial_native_s=native_s,
                      trial_seam_drift_over_h=seam_drift/h,
                      trial_size_percentiles=None if size is None else
                      np.percentile(size / h, (0, 5, 50, 95, 100)).tolist())
