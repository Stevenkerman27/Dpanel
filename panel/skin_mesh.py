"""Production DPanel coarsening. The sole geometric input is the exposed triangular skin."""
from __future__ import annotations

import threading

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# Both native backends have shared process state. Use processes for parallel jobs.
_REMESH_LOCK = threading.Lock()


def canonical_skin(points, faces):
    """Weld exact coordinates and remove numbering, cyclic and element order dependence."""
    x = np.asarray(points, dtype=np.float64)
    f = np.asarray(faces)
    if (x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all() or f.ndim != 2
            or f.shape[1] != 3 or not len(f) or f.dtype.kind not in 'iu'
            or f.min() < 0 or f.max() >= len(x)):
        raise ValueError("Expected finite surface vertices and valid triangle indices")
    if not np.all(np.bincount(f.ravel().astype(np.int64, copy=False), minlength=len(x))):
        used, inv = np.unique(f, return_inverse=True)
        x, f = x[used], inv.reshape(f.shape)
    order = np.lexsort(x.T[::-1])
    x = x[order]
    x[x == 0.] = 0.
    same = np.all(x[1:] == x[:-1], axis=1)
    index = np.empty(len(x), np.int64)
    index[order] = np.cumsum(np.r_[True, ~same])-1
    x = x[np.r_[True, ~same]]
    f = index[f]
    f = np.take_along_axis(f, (f.argmin(1)[:, None]+np.arange(3)) % 3, axis=1)
    return x, f[np.lexsort(f.T[::-1])]


def clip_exterior(triangles):
    """Cut a full triangular skin in metres and weld shared cut edges only."""
    from .half_surface_mesh import clip_positive

    vertices = clip_positive(triangles).reshape(-1, 3)
    if not len(vertices):
        raise ValueError("No positive side of the surface")
    # Opposite traversals of a cut edge can differ by a few ulps.
    on_cut = vertices[:, 1] == 0
    vertices[on_cut] = np.round(vertices[on_cut], decimals=11)
    return canonical_skin(vertices, np.arange(len(vertices)).reshape(-1, 3))


def positive_skin(x, f):
    """Clip imported symmetric surfaces once. Do not join nearby but distinct skins."""
    from .half_surface_mesh import snap_symmetry

    x, f = canonical_skin(x, f)
    snapped = snap_symmetry(x)
    if snapped[:, 1].min() < 0:
        x, f = clip_exterior(snapped[f])
    elif snapped is not x:
        x, f = canonical_skin(snapped, f)
    if np.any(np.diff(np.sort(f, axis=1), axis=1) == 0):
        raise ValueError("Collapsed triangle in exposed surface")
    if np.any(np.all(x[f, 1] == 0, axis=1)):
        raise ValueError("Artificial symmetry cap in input skin")
    return x, f


def _connected(i, j, n):
    graph = coo_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(n, n))
    return connected_components(graph, directed=False)


def _adjacency(f):
    """Return boundary edges and pairs of faces sharing a manifold edge."""
    u, v = f.ravel(), np.roll(f, -1, axis=1).ravel()
    keys = np.minimum(u, v) * (int(f.max()) + 1) + np.maximum(u, v)
    order = keys.argsort(kind="stable")
    same = np.diff(keys[order]) == 0
    if np.any(same[1:] & same[:-1]):
        raise ValueError("Non-manifold surface edge")
    exterior = order[~(np.r_[False, same] | np.r_[same, False])]
    a, b = order[:-1][same], order[1:][same]
    return np.column_stack((u[exterior], v[exterior])), a // 3, b // 3, np.all(u[a] == v[b])


def _measures(x, f):
    a, b, c = x[f].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    return np.linalg.norm(normal, axis=1) / 2, np.einsum("ij,ij->i", a, normal) / 6


def topology(x, f):
    """Compare shell count, symmetry loops and Euler number before/after remeshing."""
    boundary, i, j, coherent = _adjacency(f)
    vertices, local = np.unique(boundary, return_inverse=True)
    if np.any(x[vertices, 1] != 0):
        raise ValueError("Open edge away from the symmetry plane")
    if np.any(np.bincount(local.ravel()) != 2):
        raise ValueError("Boundary branches at the symmetry cut")
    loops, _ = _connected(*local.reshape(-1, 2).T, len(vertices))
    shells, labels = _connected(i, j, len(f))
    euler = len(x) - len(i) - len(boundary) + len(f)
    return (shells, loops, euler), labels, coherent


def smooth_patches(x, f):
    """Label smooth connected patches without consulting CAD surface or part IDs."""
    _, i, j, _ = _adjacency(f)
    a, b, c = x[f].transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    smooth = np.einsum("ij,ij->i", normal[i], normal[j]) > np.cos(np.deg2rad(40.))
    return _connected(i[smooth], j[smooth], len(f))


def _prepare(x, f, goal, signature):
    mode = "direct"
    if len(f) > 24 * goal:
        import fast_simplification as fs
        coarse_x, coarse_f = fs.simplify(x, f, target_count=12 * goal, agg=5)
        try:
            coarse_sig, _, coherent = topology(coarse_x, coarse_f.astype(np.int64))
        except ValueError:
            coarse_sig, coherent = None, False
        if coarse_sig == signature and coherent:
            x, f = coarse_x, coarse_f
            mode = "precoarsened"
        else:
            mode = "rejected_precoarsening"
    return x, f, mode


def _remesh(x, f, goal, h, *, conservative, base_target, retain_vertices=False):
    import pymeshlab as ml

    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(x, f))
    # At coarse budgets reserve shape fidelity over planar regularity. Scale
    # with the requested relative edge length, not a body name or chord.
    coarse = np.clip(np.sqrt(base_target / goal), 1., 1.3) if conservative else 1.
    intermediate = round((2.25 if conservative else 1.85) * goal)
    if len(f) > intermediate:
        ms.meshing_decimation_quadric_edge_collapse(
            targetfacenum=intermediate, preservetopology=True, preservenormal=True,
            planarquadric=True, planarweight=.003 / coarse**2 if conservative else .005, boundaryweight=30.,
            qualitythr=.3, preserveboundary=False, optimalplacement=not retain_vertices,
            qualityweight=False, autoclean=True, selected=False)
    # Nearest-surface reprojection can jump to the opposite side of a
    # thin wing. Keep the surface-distance check during local operations.
    ms.meshing_isotropic_explicit_remeshing(
        checksurfdist=True, reprojectflag=False, adaptive=False, selectedonly=False,
        splitflag=True, collapseflag=True, swapflag=True, smoothflag=not conservative,
        iterations=5, targetlen=ml.PureValue((.85 * coarse if conservative else .88) * h),
        featuredeg=52. if conservative else 50.,
        maxsurfdist=ml.PureValue((.03 / coarse if conservative else .05) * h))
    out = ms.current_mesh()
    return out.vertex_matrix(), out.face_matrix().astype(np.int64)


def _finish_half(p, g, h):
    from .universal_mesher import _compact_mesh, _flip_y0_interior_pinch_edges

    boundary = _adjacency(g)[0]
    ids = np.unique(boundary)
    if np.any(np.abs(p[ids, 1]) > .1 * h):
        raise ValueError("Symmetry seam displaced during surface adaptation")
    p[ids, 1] = 0.
    if np.any(p[:, 1] < 0):
        raise ValueError("Interior surface crosses symmetry plane")
    # Simplification can leave ears bounded by three points on the seam.
    p, g = _compact_mesh(p, g[~np.all(p[g, 1] == 0, axis=1)])
    g = _flip_y0_interior_pinch_edges(p, g, 1e-10 * h)
    return p, g


def _validate(p, g, h, signature, area, volume):
    import pymeshlab as ml
    from .universal_mesher import _check_manifold_stats

    p, g = _finish_half(p, g, h)
    stats = _check_manifold_stats(p, g, allow_y0_boundary=True)
    output_signature, labels, _ = topology(p, g)
    if not stats["watertight"] or output_signature != signature:
        raise ValueError(f"Invalid half-wall or topology change: {stats}")
    with _REMESH_LOCK:
        check = ml.MeshSet()
        check.add_mesh(ml.Mesh(p, g))
        check.compute_selection_by_self_intersections_per_face()
        if check.current_mesh().selected_face_number():
            raise ValueError("Self-intersection in adapted half-wall")
    new_area, new_volume = _measures(p, g)
    if np.any(np.bincount(labels, weights=new_volume) <= 0):
        raise ValueError("Inverted or collapsed shell")
    ratios = np.array([new_area.sum()/area.sum(), new_volume.sum()/volume.sum()])
    # The volume of thin appendages can shrink before a change in span
    # becomes obvious. Apply the same limits to both attempts.
    if not np.all(np.abs(ratios - 1) < [.05, .03]):
        raise ValueError(f"Excessive area or volume change: {ratios}")
    return p, g, stats, ratios


def _clean_needles(p, g, h, *, refined):
    """Remove sub-resolution cut-plane ears before splitting any residual slivers."""
    from .mesh_quality import compute_mesh_quality_metrics
    from .universal_mesher import _collapse_half_slivers_safe, _eliminate_obtuse_half_slivers

    p = p.copy()
    p[p[:, 1] < .001 * h, 1] = 0.
    p, g = _finish_half(p, g, h)
    scale = dict(h_min_collapse=.05 * h, y0_tol=1e-9 * h, h_base=h)
    p, g = _collapse_half_slivers_safe(p, g, **scale, ar_trigger=15.)
    if compute_mesh_quality_metrics(p, g)["max_ar"] > 30.:
        p, g = _eliminate_obtuse_half_slivers(p, g, **scale, smooth_iters=0, ar_thresh=18.)
    # On the final, finer pass only, resolve remaining sub-cell boundary
    # triangles. Reject any resulting change in open loops or volume below.
    if refined and compute_mesh_quality_metrics(p, g)["max_ar"] > 30.:
        p[p[:, 1] < .02 * h, 1] = 0.
        p, g = _finish_half(p, g, h)
        p, g = _eliminate_obtuse_half_slivers(
            p, g, h_min_collapse=.06*h, y0_tol=1e-9*h, h_base=h, smooth_iters=0, ar_thresh=14.)
    return p, g


def _resolve_thin_bases(p, g, h):
    """Replace sub-panel blunt trailing strips by a common edge for sharp Kutta.

    Only contract existing edges between opposing banks on a thin downstream
    face. Never weld by proximity (separate wings and slots may be closer).
    Test topology and orientation locally, then validate the whole skin.
    """
    from .universal_mesher import _compact_mesh

    p = p.copy()
    for _ in range(6):
        tri = p[g]
        a, b, c = tri.transpose(1, 0, 2)
        normal = np.cross(b-a, c-a)
        area2 = np.linalg.norm(normal, axis=1)
        normal /= area2[:, None]
        length = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2)
        # The altitude bounds the resolved width of the downstream strip.
        base = (normal[:, 0] > .65) & (area2 < .20*h*length.max(1))
        banks = np.zeros((len(p), 2), bool)
        for j, sign in enumerate((-1, 1)):
            banks[g[sign*normal[:, 2] > .65], j] = True
        side = banks[:, 1].astype(int) - banks[:, 0].astype(int)
        # Area-weighted skin normals must converge downstream. In particular,
        # a thin rim on a hollow body can have opposing but parallel banks.
        skin = np.abs(normal[:, 2]) > .65
        bank_normal = np.zeros_like(p)
        np.add.at(bank_normal, g[skin], (normal[skin]*area2[skin, None])[:, None, :])
        bank_normal /= np.maximum(np.linalg.norm(bank_normal, axis=1, keepdims=True), 1e-30)
        edges = np.stack([g[base], np.roll(g[base], -1, axis=1)], axis=-1).reshape(-1, 2)
        u, v = np.unique(np.sort(edges, axis=1), axis=0).T
        # Preserve the open cut. Bound spanwise drift on staggered strips,
        # and reject diagonals across a resolved base or a thick end cap.
        delta = p[u] - p[v]
        dist = np.linalg.norm(delta, axis=1)
        thickness = .5*np.einsum("ij,ij->i", delta, bank_normal[u]-bank_normal[v])
        opposing = ((side[u]*side[v] == -1) & (bank_normal[u, 0]+bank_normal[v, 0] > .05)
                    & (thickness > 0))
        # An isolated last triangle has a single extra bank vertex between
        # two already sharp stations. Retain the sharp edge, not a mid-point.
        sharp = banks.all(1)
        isolated = g[base & (sharp[g].sum(1) == 2)]
        extra = np.zeros(len(p), bool)
        extra[isolated[~sharp[isolated]]] = True
        finish = ((extra[u] & sharp[v]) | (extra[v] & sharp[u])) & (dist < .35*h)
        ok = ((opposing | finish) & ((p[u, 1] == 0) == (p[v, 1] == 0))
              & (dist <= .65*h) & (np.abs(delta[:, 2]) < .20*h))
        if not ok.any():
            break
        fans = [set() for _ in p]
        for idx, t in enumerate(g):
            for vertex in t:
                fans[vertex].add(idx)
        parent = np.arange(len(p))
        frozen = np.zeros(len(p), bool)
        for k in np.argsort(dist, kind="stable"):
            i, j = u[k], v[k]
            if not ok[k] or frozen[i] or frozen[j]:
                continue
            shared = fans[i] & fans[j]
            if len(shared) != (1 if p[i, 1] == 0 else 2):
                continue
            common = set(g[list(fans[i])].flat) & set(g[list(fans[j])].flat)
            if common != set(g[list(shared)].flat):
                continue
            idx = list(fans[i] ^ fans[j])
            tt = parent[g[idx]]
            z = p[tt]
            mid = (p[i]+p[j])/2
            if finish[k]:
                mid = p[i if sharp[i] else j].copy()
            z[(tt == i) | (tt == j)] = mid
            av = np.cross(z[:, 1]-z[:, 0], z[:, 2]-z[:, 0])
            if np.any((av*normal[idx]).sum(1) <= .25*np.linalg.norm(av, axis=1)):
                continue
            parent[j] = i
            frozen[[i, j]] = True
            p[i] = mid
        if not frozen.any():
            break
        g = parent[g]
        g = g[(np.diff(np.sort(g, axis=1), axis=1) != 0).all(1)]
        p, g = _compact_mesh(p, g)
    return p, g


def remesh_skin(x, f, goal, signature, *, base_target):
    """Adapt the actual wall. Limit motion first, then refine only unresolved skins."""
    from .mesh_quality import compute_mesh_quality_metrics

    area, volume = _measures(x, f)
    with _REMESH_LOCK:
        x0, f0, mode = _prepare(x, f, goal, signature)
    rejected = []
    # Edge contraction into an original endpoint can keep closely spaced
    # surfaces separate when the unconstrained quadric vertex would cross a wall.
    # Keep the same topology and fidelity checks, and try it only on failure.
    attempts = ((goal, False, False), (goal, True, False), (round(1.25 * goal), True, False),
                (goal, True, True))
    for budget, conservative, retain_vertices in attempts:
        h = np.sqrt(area.sum() / (budget * np.sqrt(3.) / 4))
        with _REMESH_LOCK:
            p, g = _remesh(x0, f0, budget, h, conservative=conservative, base_target=base_target,
                           retain_vertices=retain_vertices)
        try:
            p, g, stats, ratios = _validate(p, g, h, signature, area, volume)
            n_before = len(p)
            p, g = _resolve_thin_bases(p, g, h)
            merged = n_before - len(p)
            if merged:
                p, g, stats, ratios = _validate(p, g, h, signature, area, volume)
            if compute_mesh_quality_metrics(p, g)["max_ar"] > 30.:
                p, g = _clean_needles(p, g, h, refined=budget > goal)
                p, g, stats, ratios = _validate(p, g, h, signature, area, volume)
                if compute_mesh_quality_metrics(p, g)["max_ar"] > 30.:
                    raise ValueError("Unresolved sliver in adapted skin")
            break
        except ValueError as exc:
            rejected.append(str(exc))
    else:
        raise ValueError("Adaptation failed: " + "; ".join(rejected))
    n, labels = smooth_patches(p, g)
    return p, g, dict(method="skin_isotropic", reduction=mode, rejected_passes=rejected,
                      retained_decimation_vertices=retain_vertices,
                      thin_base_contractions=merged,
                      target_faces=goal, final_budget=budget, half_model=True, face_component_id=labels,
                      n_components=n, declared_te_polylines=None, half_stats=stats, watertight=True, n_faces_half=len(g),
                      n_faces_full=2*len(g), h_base=float(h), area_ratio=float(ratios[0]),
                      volume_ratio=float(ratios[1]))
