"""Geometry-only tangential metric and one native adaptation of an exposed half skin."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class SurfaceMetric:
    tensor: np.ndarray
    lengths: np.ndarray  # shorter, longer tangent lengths
    h_reference: float
    hausdorff: float
    complexity: float
    edge_gradient: float


def limit_size_gradient(raw, edges, lengths, slope):
    """Largest minorant with |h_i-h_j| <= slope*|x_i-x_j| along the skin."""
    n = len(raw)
    a, b = edges.T
    cost = slope * lengths
    graph = coo_matrix((np.r_[cost, cost, raw],
                        (np.r_[a, b, np.full(n, n)], np.r_[b, a, np.arange(n)])),
                       shape=(n+1, n+1)).tocsr()
    return dijkstra(graph, indices=n)[:n]


def _hinges(f):
    # Canonical undirected mesh edges, with their incident faces in CSR order.
    edges = np.column_stack((f.ravel(), np.roll(f, -1, axis=1).ravel()))
    edges.sort(axis=1)
    unique, inv, count = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind='stable') // 3
    interior = count == 2
    start = np.r_[0, np.cumsum(count[:-1])][interior]
    return unique, interior, order[start], order[start+1]


def _curvature(x, f, edges, interior, i, j):
    tri = x[f]
    cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    nf = cross / area2[:, None]
    nv = np.zeros_like(x)
    dual = np.zeros(len(x))
    for v in f.T:
        np.add.at(nv, v, cross)
        np.add.at(dual, v, area2/6)
    nv /= np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-30)

    # The integrated unsigned normal curvature of a hinge is turn times edge
    # length in the across-edge direction. True creases are native constraints,
    # so their mesh-dependent infinite curvature must not enter the smooth field.
    cosine = np.einsum('ij,ij->i', nf[i], nf[j])
    smooth = cosine > np.cos(np.deg2rad(45.))
    bank = edges[interior][smooth]
    d = x[bank[:, 1]] - x[bank[:, 0]]
    length = np.linalg.norm(d, axis=1)
    across = np.cross(nf[i[smooth]]+nf[j[smooth]], d)
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    sine = np.linalg.norm(np.cross(nf[i[smooth]], nf[j[smooth]]), axis=1)
    turn = np.arctan2(sine, cosine[smooth])
    hinge = (.5 * length * turn)[:, None, None] * (
        across[:, :, None] * across[:, None, :])
    k = np.zeros((len(x), 3, 3))
    for v in bank.T:
        np.add.at(k, v, hinge)
    k /= dual[:, None, None]

    # Area-weighted averaging avoids giving a tiny source facet the same vote
    # as a large one. Transport the smoothed tensor to the local tangent plane.
    a, b = bank.T
    for _ in range(2):
        weight = 2 * dual[a]*dual[b]/(dual[a]+dual[b])
        acc, den = dual[:, None, None]*k, dual.copy()
        np.add.at(acc, a, weight[:, None, None]*k[b])
        np.add.at(acc, b, weight[:, None, None]*k[a])
        np.add.at(den, a, weight)
        np.add.at(den, b, weight)
        k = acc / den[:, None, None]
    tangent = np.eye(3) - nv[:, :, None]*nv[:, None, :]
    eig, vec = np.linalg.eigh(tangent @ k @ tangent)
    # When both curvatures vanish the eigenvectors are arbitrary. Remove the
    # normal explicitly when forming the metric, using only the strongest axis.
    direction = vec[:, :, 2]
    direction -= nv * np.einsum('ij,ij->i', direction, nv)[:, None]
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-30)
    return area2/2, dual, nf, nv, np.maximum(eig[:, [2, 1]], 0.), direction


def _opposing_skin(x, f, nf, nv, h):
    """Bounded local estimate of wall thickness / gap, with normals facing the gap."""
    center = x[f].mean(axis=1)
    tree = cKDTree(center)
    out = np.full(len(x), np.inf)
    for start in range(0, len(x), 4096):
        stop = start+4096
        p, n = x[start:stop], nv[start:stop]
        nearest = np.full(len(p), np.inf)
        for fraction in (-.65, -.22, .22, .65):
            _, ids = tree.query(p + fraction*h*n, k=min(12, len(f)), workers=1)
            delta = center[ids]-p[:, None, :]
            dist = np.linalg.norm(delta, axis=2)
            axial = np.einsum('bkc,bc->bk', delta, n) * np.sign(fraction)
            opposite = np.einsum('bkc,bc->bk', nf[ids], n) < -.5
            plausible = opposite & (axial > .7*dist) & (dist > 1e-6*h)
            nearest = np.minimum(nearest, np.min(np.where(plausible, dist, np.inf), axis=1))
        out[start:stop] = nearest
    return out


def _thickness_weight(x, f, nf, nv, h, edges):
    distance = _opposing_skin(x, f, nf, nv, h)
    reach = np.clip(.5*h/np.maximum(distance, 1e-30)-1., 0., 2.)
    # A closing wedge should not vote for refinement on the basis of one
    # nearly coincident opposing facet.
    a, b = edges.T
    pooled = reach.copy()
    np.minimum.at(pooled, a, reach[b])
    np.minimum.at(pooled, b, reach[a])
    return 1. + 2.*pooled


def build_contour_sizes(x, f, goal, hinges, lengths):
    """Budget a scalar edge field using the strongest resolved normal curvature.

    For a small step h, normal rotation is approximately kappa*h. Allocate
    density using that rotation in the most curved direction, since a scalar
    mesher cannot keep the edge short in just that direction. The angle sets
    the relative weight; the global budget and gradation determine the final
    sizes. Bounds keep unresolved source hinges from consuming the budget.
    """
    if goal < 4:
        raise ValueError('Expected a positive surface face budget')
    unit_area = np.sqrt(3.)/4.
    edges, interior, i, j = hinges
    area, dual, nf, nv, curvature, _ = _curvature(x, f, edges, interior, i, j)
    h = np.sqrt(area.sum()/(unit_area*goal))
    weight = _thickness_weight(x, f, nf, nv, h, edges)
    raw = h / np.sqrt(weight + (curvature[:, 0]*h/.45)**2)
    smallest, largest = .19*h, 3.2*h

    # Match the area of the field that the native mesher actually receives,
    # after limiting its gradient. Reserve the same 5% size margin used for
    # Frontal-Delaunay before allowing for discrete curves and topology.
    target = goal/1.05**2
    lo, hi = np.log(smallest/raw.max()), np.log(largest/raw.min())
    for _ in range(20):
        scale = .5*(lo+hi)
        sizes = limit_size_gradient(np.clip(np.exp(scale)*raw, smallest, largest), edges, lengths, .2)
        complexity = np.sum(dual/(sizes*sizes))/unit_area
        if abs(complexity/target-1.) <= .006:
            break
        if complexity > target:
            lo = scale
        else:
            hi = scale
    return sizes, float(h), float(complexity)


def build_metric(x, f, goal, *, growth=1.2, max_direction_ratio=2.35,
                 metric_area_fraction=1., hausdorff_fraction=.055):
    """Construct a continuous P1 SPD field with a controlled metric area.

    Solve the monotonic complexity equation on the dense input. Bisection
    changes only the field, never remeshes a coarse intermediate surface.
    """
    if (goal < 4 or growth <= 1 or max_direction_ratio < 1
            or not 0 < metric_area_fraction <= 1 or hausdorff_fraction <= 0):
        raise ValueError('Invalid directional metric settings')
    edges, interior, i, j = _hinges(f)
    el = np.linalg.norm(x[edges[:, 0]]-x[edges[:, 1]], axis=1)
    area, dual, nf, nv, curvature, direction = _curvature(x, f, edges, interior, i, j)
    unit_area = np.sqrt(3.)/4
    h = float(np.sqrt(area.sum()/(unit_area*goal)))
    tolerance = hausdorff_fraction*h
    metric_goal = metric_area_fraction*goal
    # Curvature weights are squared inverse lengths from the circular sagitta.
    # The capped thickness weight is a density preference, not a constraint
    # that every edge on a thin wing must be smaller than its skin thickness.
    weight = _thickness_weight(x, f, nf, nv, h, edges)
    lam = (weight[:, None]/h**2 + curvature/(8*tolerance))
    raw = 1/np.sqrt(lam)
    raw[:, 1] = np.minimum(raw[:, 1], max_direction_ratio*raw[:, 0])

    slope = growth-1.

    def evaluate(scale):
        lengths = np.clip(scale*raw, .12*h, 2.6*h)
        for j in range(2):
            lengths[:, j] = limit_size_gradient(lengths[:, j], edges, el, slope)
        return lengths, float((dual/(lengths[:, 0]*lengths[:, 1])).sum()/unit_area)

    lo, hi = .25, 8.
    scale = np.sqrt(float((dual/(raw[:, 0]*raw[:, 1])).sum()/unit_area)/metric_goal)
    for _ in range(9):
        lengths, size = evaluate(scale)
        if abs(size/metric_goal-1.) < .01:
            break
        if size > metric_goal:
            lo = scale
        else:
            hi = scale
        scale = np.clip(scale*np.sqrt(size/metric_goal), lo+.15*(hi-lo), hi-.15*(hi-lo))

    a, b = edges.T
    edge_gradient = float(np.max(np.abs(lengths[a]-lengths[b])/el[:, None], initial=0.))
    # Give the normal the coarser length to avoid introducing an artificial
    # small length when the backend interpolates between tilted tangent frames.
    inv_minor, inv_major = (lengths**-2).T
    tensor = (inv_major[:, None, None]*np.eye(3)
              + (inv_minor-inv_major)[:, None, None]*direction[:, :, None]*direction[:, None, :])
    return SurfaceMetric(tensor, lengths, h, tolerance, size, edge_gradient)


def write_medit(folder, x, f, field, *, support=()):
    from .skin_mesh import _adjacency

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
        if len(support):
            mesh.write(f'RequiredVertices\n{len(support)}\n')
            np.savetxt(mesh, np.asarray(support)+1, fmt='%d')
        mesh.write('End\n')
    if field is not None:
        with (folder / 'size.sol').open('w', encoding='ascii') as sol:
            tensor = field.ndim == 3
            sol.write(f'MeshVersionFormatted 2\nDimension 3\nSolAtVertices\n{len(x)}\n1 {3 if tensor else 1}\n')
            # Medit stores lower-triangular rows: xx, xy, yy, xz, yz, zz.
            data = field[:, [0, 1, 1, 2, 2, 2], [0, 0, 1, 0, 1, 2]] if tensor else field
            np.savetxt(sol, data, fmt='%.17g')
            sol.write('End\n')


def read_medit(path):
    """Read only the vertex and triangle blocks of the native result."""
    def block(lines, name, dtype):
        for i, line in enumerate(lines):
            fields = line.split()
            if fields and fields[0] == name:
                remaining = (s for s in lines[i+1:] if s.strip() and not s.lstrip().startswith('#'))
                count = int(fields[1] if len(fields) == 2 else next(remaining))
                return np.loadtxt(remaining, dtype=dtype, usecols=(0, 1, 2), max_rows=count, ndmin=2)
        raise ValueError(f'MMGS output is missing {name}')

    lines = path.read_text(encoding='ascii').splitlines()
    return block(lines, 'Vertices', float), block(lines, 'Triangles', np.int64)-1


class RemeshRejected(ValueError):
    """Keep native evidence when a surface is inadmissible."""

    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


def _upstream_support(x, labels, pitch):
    """Sample the upstream support curve of each connected wall from the dense skin."""
    order = np.lexsort((x[:, 0], np.rint(x[:, 1]/pitch), labels))
    strips = np.rint(x[order, 1]/pitch)
    keep = np.r_[True, (strips[1:] != strips[:-1]) | (labels[order[1:]] != labels[order[:-1]])]
    return order[keep]


def remesh_skin(x, f, goal, signature, *, executable, scratch, metric_area_fraction=.48,
                hausdorff_fraction=.035, support_pitch=None, **_):
    """Run the directional metric engine once; reject an invalid native result."""
    from .skin_mesh import _adjacency, _measures, _validate, smooth_patches, topology

    exe = shutil.which(executable)
    if exe is None:
        raise ValueError(f'MMGS executable unavailable: {executable}')
    exe = str(Path(exe).resolve())
    start = time.perf_counter()
    field = build_metric(x, f, goal, metric_area_fraction=metric_area_fraction,
                         hausdorff_fraction=hausdorff_fraction)
    metric_s = time.perf_counter()-start
    h = field.h_reference
    support = ()
    if support_pitch is not None:
        labels = np.empty(len(x), dtype=np.int64)
        labels[f] = topology(x, f)[1][:, None]
        support = _upstream_support(x, labels, support_pitch*h)
    report = dict(trial_metric_s=metric_s, trial_metric_predicted_faces=field.complexity,
                  trial_metric_edge_gradient=field.edge_gradient, trial_support_vertices=len(support),
                  trial_target_faces=goal)
    with tempfile.TemporaryDirectory(prefix='mmgs-', dir=scratch) as directory:
        folder = Path(directory)
        write_medit(folder, x, f, field.tensor, support=support)
        start = time.perf_counter()
        proc = subprocess.run([exe, '-in', 'input.mesh', '-sol', 'size.sol', '-out', 'output.mesh',
                               # The geometry graph has already limited the lengths. Applying
                               # MMGS's own gradation propagates geometric size floors back
                               # into the prescribed metric and can double the face count.
                               '-hgrad', '-1', '-hgradreq', '-1', '-hausd', str(field.hausdorff),
                               '-hmin', str(field.lengths.min()), '-hmax', str(field.lengths.max()),
                               '-ar', '45'], cwd=folder, capture_output=True, text=True, timeout=45)
        report['trial_native_s'] = time.perf_counter()-start
        if proc.returncode or not (folder / 'output.mesh').is_file():
            raise RemeshRejected(f'MMGS exit {proc.returncode}: {proc.stdout[-800:]} {proc.stderr[-1100:]}', report)
        p, g = read_medit(folder / 'output.mesh')
    report['trial_native_faces'] = len(g)
    if len(g) > max(1.45*goal, goal+100):
        raise RemeshRejected(f'MMGS exceeded wall face budget: {len(g)} for target {goal} '
                             f'(metric prediction {field.complexity:.0f})', report)
    seam = np.unique(_adjacency(g)[0])
    drift = float(np.max(np.abs(p[seam, 1]), initial=0.))
    if drift > field.hausdorff:
        raise RemeshRejected(f'MMGS boundary left the symmetry plane by {drift/h:.4g} target edges', report)
    report['trial_seam_drift_over_h'] = drift/h
    p[seam, 1] = 0.
    area, volume = _measures(x, f)
    try:
        p, g, stats, ratios = _validate(p, g, h, signature, area, volume)
    except ValueError as exc:
        raise RemeshRejected(str(exc), report) from exc
    n, labels = smooth_patches(p, g)
    return p, g, dict(method='mmgs_directional_metric', face_component_id=labels,
                      n_components=n, half_model=True, half_stats=stats, watertight=True,
                      n_faces_half=len(g), n_faces_full=2*len(g), target_faces=goal, h_base=h,
                      area_ratio=float(ratios[0]), volume_ratio=float(ratios[1]),
                      rejected_passes=[], thin_base_contractions=0,
                      **report)
