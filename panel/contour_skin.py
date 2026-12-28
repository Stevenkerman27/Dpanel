"""Trial: geometry-cut discrete charts and one metric-driven Gmsh generation."""
from __future__ import annotations

import math
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, maximum_flow

from .metric_skin import RemeshRejected, _hinges, build_contour_sizes

MAX_WALL_FACES = 4000
# The live preview and solve share an automatic resolution floor. An explicit
# target can still request a smaller mesh for a controlled comparison.
_MIN_AUTO_TARGET = 2050
# Leave room for the curves and seams that are not counted by the area integral.
# This is a planning margin; only the native face count decides admission.
_MAX_FIELD_TARGET = 3700


def mesh_contour_skin(points, faces, *, target_faces=None, return_meta=False):
    """Generate an admitted contour mesh from unlabeled exterior triangles."""
    from .skin_mesh import positive_skin
    from .universal_mesher import _mesh_canonical_skin

    if target_faces is not None and target_faces > MAX_WALL_FACES:
        raise ValueError(f'Target half-wall face count cannot exceed {MAX_WALL_FACES}')
    return _mesh_canonical_skin(*positive_skin(points, faces), target_faces=target_faces,
                                half_model=True, return_meta=return_meta, _remesh=remesh_contour_skin)


def _contour_charts(x, f, h, hinges, lengths):
    """Partition a positive-y skin by a minimum cut on its face adjacency graph.

    The sign of the vertical normal votes for a chart. A cut puts a cost on
    curve length, highest where both faces reflect the same unambiguous bank.
    This fills sign islands on flat/noisy areas while preserving the contour
    supported by both banks. No part identity or sectional input is used.
    """
    tri = x[f]
    normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    area2 = np.linalg.norm(normal, axis=1)
    nz = normal[:, 2]/area2
    _, inside, a, b = hinges
    # The scaling below controls only integer quantization for maximum_flow.
    capacity = 1000./h
    w = np.maximum(1, np.rint(capacity*lengths[inside]*(.05+np.minimum(abs(nz[a]), abs(nz[b]))**2))).astype(np.int64)
    unary = np.rint(capacity*area2*abs(nz)/(.65*h)).astype(np.int64)
    n = len(f)
    face = np.arange(n)
    graph = coo_matrix((np.r_[w, w, np.where(nz >= 0, unary, 0), np.where(nz < 0, unary, 0)],
                        (np.r_[a, b, np.full(n, n), face], np.r_[b, a, face, np.full(n, n+1)])),
                       shape=(n+2, n+2)).tocsr()
    graph.eliminate_zeros()
    residual = graph-maximum_flow(graph, n, n+1).flow
    residual.eliminate_zeros()
    upper = np.zeros(n+2, dtype=bool)
    upper[breadth_first_order(residual, n, return_predecessors=False)] = True
    join = upper[a] == upper[b]
    ne, labels = connected_components(
        coo_matrix((np.ones(join.sum()), (a[join], b[join])), shape=(n, n)).tocsr(), directed=False)
    return ne, labels


def _cancel_opposed_faces(f):
    """Cancel coincident triangles with the same nodes and opposite winding.

    Adjacent discrete charts can emit this zero-thickness pair along a seam.
    Their oriented boundary is zero. A duplicate with the same winding, or
    an ambiguous pile of three or more triangles, still goes to validation.
    """
    tri, ids, count = np.unique(np.sort(f, axis=1), axis=0, return_inverse=True, return_counts=True)
    if not np.any(count == 2):
        return f
    parity = ((f[:, 0] > f[:, 1]).astype(np.int8) + (f[:, 0] > f[:, 2]) + (f[:, 1] > f[:, 2])) % 2
    reversed_count = np.bincount(ids, weights=parity, minlength=len(tri))
    cancel = (count == 2) & (reversed_count == 1) & np.all(np.diff(tri, axis=1) > 0, axis=1)
    return f[~cancel[ids]]


def remesh_contour_skin(x, f, goal, signature, *, explicit_target=True, **_):
    """Fit shared contours and generate once on the original piecewise planar skin.

    This candidate intentionally rejects invalid charts or output. It neither
    changes production defaults nor falls back to a different mesh algorithm.
    """
    import gmsh

    from .skin_mesh import _measures, _validate, smooth_patches
    from .universal_mesher import _gmsh_isolated_model

    if explicit_target and goal > MAX_WALL_FACES:
        raise ValueError(f'Target half-wall face count cannot exceed {MAX_WALL_FACES}')
    if not explicit_target:
        goal = max(goal, _MIN_AUTO_TARGET)
    goal = min(goal, MAX_WALL_FACES)
    field_target = min(goal, _MAX_FIELD_TARGET)
    start = perf_counter()
    hinges = _hinges(f)
    edges = hinges[0]
    lengths = np.linalg.norm(x[edges[:, 1]]-x[edges[:, 0]], axis=1)
    size, h, complexity = build_contour_sizes(x, f, field_target, hinges, lengths)
    n_charts, chart = _contour_charts(x, f, h, hinges, lengths)
    grad = np.max(np.abs(size[edges[:, 0]]-size[edges[:, 1]])/lengths)
    report = dict(trial_chart_count=n_charts, trial_target_faces=goal, trial_field_target=field_target,
                  trial_face_limit=MAX_WALL_FACES, trial_field_faces=complexity,
                  trial_metric_edge_gradient=float(grad), trial_setup_s=perf_counter()-start)
    start = perf_counter()
    try:
        with _gmsh_isolated_model(gmsh, 'contour_skin'):
            tags = [gmsh.model.addDiscreteEntity(2) for _ in range(n_charts)]
            gmsh.model.mesh.addNodes(2, tags[0], np.arange(1, len(x)+1), x.ravel())
            for i, tag in enumerate(tags):
                faces = np.flatnonzero(chart == i)
                gmsh.model.mesh.addElementsByType(tag, 2, faces+1, (f[faces]+1).ravel())
            gmsh.model.mesh.reclassifyNodes()
            gmsh.model.mesh.createTopology(True, True)
            # Keep the existing cut curves; add only the seams needed for
            # parametrization. An angular split at every sharp source hinge
            # creates tiny charts on resolved trailing edges.
            gmsh.model.mesh.classifySurfaces(math.pi, True, True, math.pi)
            surfaces = gmsh.model.getEntities(2)
            report['trial_chart_count'] = len(surfaces)
            gmsh.model.mesh.createGeometry()

            view = gmsh.view.add('contour_size')
            try:
                gmsh.view.addListData(view, 'ST', len(f), np.column_stack((
                    x[f].transpose(0, 2, 1).reshape(-1, 9), size[f])).ravel())
                bg = gmsh.model.mesh.field.add('PostView')
                gmsh.model.mesh.field.setNumber(bg, 'ViewTag', view)
                gmsh.model.mesh.field.setAsBackgroundMesh(bg)
                for opt in ('Mesh.MeshSizeFromPoints', 'Mesh.MeshSizeExtendFromBoundary'):
                    gmsh.option.setNumber(opt, 0)
                gmsh.option.setNumber('Mesh.MeshSizeMin', size.min())
                gmsh.option.setNumber('Mesh.MeshSizeMax', size.max())
                gmsh.option.setNumber('Mesh.Algorithm', 6)
                gmsh.model.mesh.generate(2)
                empty = [tag for _, tag in surfaces if not len(gmsh.model.mesh.getElementsByType(2, tag)[0])]
                if empty:
                    raise ValueError(f'Gmsh left exterior charts unmeshed: {empty}')
                node, coords, _ = gmsh.model.mesh.getNodes()
                order = np.argsort(node)
                p = coords.reshape(-1, 3)[order]
                types, _, vertices = gmsh.model.mesh.getElements(2)
                if list(types) != [2] or not len(vertices[0]):
                    raise ValueError('Expected linear triangles from all charts')
                g = np.searchsorted(node[order], vertices[0].reshape(-1, 3))
            finally:
                gmsh.view.remove(view)
        report.update(trial_native_faces=len(g), trial_native_s=perf_counter()-start)
        g = _cancel_opposed_faces(g)
        report['trial_cancelled_faces'] = report['trial_native_faces'] - len(g)
        if not .65*goal <= len(g) <= min(MAX_WALL_FACES, max(1.45*goal, goal+100)):
            raise ValueError(f'Wall face budget missed: {len(g)} for target {goal} (hard limit {MAX_WALL_FACES})')
        p, g, stats, ratios = _validate(p, g, h, signature, *_measures(x, f))
    except Exception as exc:
        raise RemeshRejected(str(exc), report) from exc

    n, labels = smooth_patches(p, g)
    return p, g, dict(method='gmsh_contour_metric', face_component_id=labels,
                      n_components=n, half_model=True, half_stats=stats, watertight=True,
                      n_faces_half=len(g), n_faces_full=2*len(g), target_faces=goal, h_base=h,
                      area_ratio=float(ratios[0]), volume_ratio=float(ratios[1]),
                      rejected_passes=[], thin_base_contractions=0, **report)
