"""Topology-aware contact and penetration classification for the material wake.

The coupled wake loop moves a wake sheet under a velocity field and validates
the candidate geometry before accepting it.  The sheet is attached to the
wall: its root nodes are wall vertices, so wake triangles share vertices and
edges with wall triangles by construction.  A boolean convex-hull SAT test
cannot tell that declared contact apart from a transverse penetration, and it
rejected every candidate update on the CAD case (docs/archive/issue/ISSUE84_T4_G2_UPDATE.md).

This module separates the two questions:

* declared_contact_pairs builds the declared contact set ONCE from reference
  topology.  Identity is (group, wake face index, wall face index, shared
  vertex ids); vertex indices are stable through geometry updates, so the map
  is transferred without ever matching coordinates.
* classify_swept_wall returns a signed classification with a penetration
  depth: 'disjoint', 'contact' (touching within tolerance), 'penetration'
  (transverse overlap deeper than tolerance) or 'coplanar_overlap' (positive
  in-plane area).

Declared contact only excuses CONTACT AT THE SHARED SIMPLEX.  Penetration or
coplanar overlap of a declared pair is still a violation, so a deforming sheet
cannot hide inside its own attachment.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

__all__ = [
    "DECLARED_VERTEX",
    "DECLARED_EDGE",
    "ContactClass",
    "declared_contact_pairs",
    "swept_hull",
    "classify_swept_wall",
    "coplanar_overlap_area",
    "triangle_triangle_intersection",
    "classify_new_triangle",
]

DECLARED_VERTEX = "vertex"
DECLARED_EDGE = "edge"


@dataclass(frozen=True)
class ContactClass:
    """Signed classification of one swept wake triangle against one wall triangle."""

    kind: str             # disjoint | contact | penetration | coplanar_overlap
    depth: float          # minimum translation depth (0 for contact)
    area: float           # coplanar overlap area (0 when not coplanar)
    declared: str | None  # None | 'vertex' | 'edge'
    violation: bool       # True when the pair must refuse the candidate

    def as_dict(self):
        return dict(kind=self.kind, depth=float(self.depth), area=float(self.area),
                    declared=self.declared, violation=bool(self.violation))


def swept_hull(old_tri, new_tri, shrink=0.0):
    """Six points bounding the linear sweep of a triangle (old -> new)."""
    t0 = np.asarray(old_tri, float).reshape(3, 3)
    t1 = np.asarray(new_tri, float).reshape(3, 3)
    if shrink:
        t0 = (1.-shrink)*t0 + shrink*t0.mean(axis=0)
        t1 = (1.-shrink)*t1 + shrink*t1.mean(axis=0)
    return np.concatenate((t0, t1), axis=0)


def declared_contact_pairs(wake_faces, wall_faces, group_labels=None):
    """Declared wake/wall contact pairs from shared vertex ids, computed once.

    wake_faces is a sequence of (n, 3) triangle arrays (one per wake group),
    wall_faces the mesh wall connectivity.  Vertex ids are the only identity
    used, so the map survives arbitrary geometry updates while connectivity and
    face numbering stay fixed.
    """
    wall_faces = np.asarray(wall_faces, int)
    vertex_to_wall = {}
    for j, face in enumerate(wall_faces):
        for v in face:
            vertex_to_wall.setdefault(int(v), set()).add(j)
    if group_labels is None:
        labels = list(range(len(wake_faces)))
    elif np.isscalar(group_labels):
        labels = [int(group_labels)]*len(wake_faces)
    else:
        labels = list(group_labels)
    pairs = {}
    for label, faces in zip(labels, wake_faces):
        faces = np.asarray(faces, int)
        for i, face in enumerate(faces):
            shared = set()
            for v in face:
                shared |= vertex_to_wall.get(int(v), set())
            for j in sorted(shared):
                common = np.intersect1d(face, wall_faces[j])
                if len(common) == 0:
                    continue
                kind = DECLARED_EDGE if len(common) >= 2 else DECLARED_VERTEX
                key = (label, int(i), int(j))
                previous = pairs.get(key)
                if previous is None or (previous[0] == DECLARED_VERTEX and kind == DECLARED_EDGE):
                    pairs[key] = (kind, tuple(int(v) for v in common))
    return pairs


def _axes(p, q):
    """SAT axes for two point sets: face normals and edge-edge cross products."""
    def edges_normals(x):
        ep = np.asarray([x[j]-x[i] for i, j in combinations(range(len(x)), 2)])
        np_ = np.asarray([np.cross(x[j]-x[i], x[k]-x[i])
                          for i, j, k in combinations(range(len(x)), 3)]).reshape(-1, 3)
        return ep, np_
    ep, np_ = edges_normals(p)
    eq, nq = edges_normals(q)
    normals = np.concatenate((np_, nq))
    blocks = [normals, np.cross(ep[:, None], eq[None, :]).reshape(-1, 3)]
    if len(normals):
        blocks.append(np.cross(normals[:, None], np.concatenate((ep, eq))[None]).reshape(-1, 3))
    axes = np.concatenate(blocks)
    norm = np.linalg.norm(axes, axis=1)
    keep = norm > 1e-30
    return axes[keep]/norm[keep, None]


def _dominant_normal(points):
    """Unit normal of the flattest direction of a nearly flat point set.

    Triangles (what this gate sees) span their own plane, so the normal is the edge
    cross product. Larger sets (a swept triangle's six-vertex hull) use torch's SVD:
    a NumPy LAPACK call after a torch kernel in the same process kills it
    (docs/archive/issue/ISSUE92_TORCH_PORT_MAP.md section 6f), and this module runs inside the
    coupled loop, after the solve. torch is imported lazily so that importing this
    module still works in an interpreter without it.
    """
    pts = np.asarray(points, float).reshape(-1, 3)
    if len(pts) == 3:
        cross = np.cross(pts[1]-pts[0], pts[2]-pts[0])
        norm = np.linalg.norm(cross)
        if norm > 0:
            return cross/norm
    centred = pts-pts.mean(axis=0)
    import torch
    _u, _s, vt = torch.linalg.svd(torch.as_tensor(centred, dtype=torch.float64),
                                  full_matrices=False)
    n = vt[-1].detach().cpu().numpy()
    norm = np.linalg.norm(n)
    return n/norm if norm > 0 else np.array([0., 0., 1.])


def coplanar_overlap_area(p, q, tol):
    """Positive overlap area of two coplanar triangles, projected to 2D."""
    p = np.asarray(p, float).reshape(-1, 3)
    q = np.asarray(q, float).reshape(3, 3)
    np_ = _dominant_normal(p)
    nq = np.cross(q[1]-q[0], q[2]-q[0])
    nq_norm = np.linalg.norm(nq)
    if nq_norm <= 0:
        return 0.
    nq = nq/nq_norm
    if abs(float(np.dot(np_, nq))) < 1.-1e-9:
        return 0.
    if abs(float(np.dot(q[0]-p.mean(axis=0), np_))) > tol:
        return 0.
    helper = np.array([1., 0., 0.]) if abs(np_[0]) < .9 else np.array([0., 1., 0.])
    e1 = helper-np_*np.dot(helper, np_)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(np_, e1)
    origin = p.mean(axis=0)

    def to2d(x):
        d = np.asarray(x, float)-origin
        return np.stack((d@e1, d@e2), axis=1)

    hull_pts = _plane_hull_2d(to2d(p))
    if len(hull_pts) < 3:
        return 0.
    clipped = _clip_polygon(to2d(q), hull_pts)
    if len(clipped) < 3:
        return 0.
    x, y = clipped[:, 0], clipped[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1))-np.dot(y, np.roll(x, -1)))/2.)


def _plane_hull_2d(points):
    """Convex hull (counter-clockwise) of projected points."""
    pts = np.unique(np.round(np.asarray(points, float), 12), axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])

    lower = []
    for pt in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0:
            lower.pop()
        lower.append(pt)
    upper = []
    for pt in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0:
            upper.pop()
        upper.append(pt)
    return np.asarray(lower[:-1]+upper[:-1], float)


def _clip_polygon(subject, clip):
    """Sutherland-Hodgman clip of a convex polygon by a CCW convex polygon."""
    def inside(pt, a, b):
        return (b[0]-a[0])*(pt[1]-a[1])-(b[1]-a[1])*(pt[0]-a[0]) >= -1e-18

    def intersect(p1, p2, a, b):
        d = np.array([p2[0]-p1[0], p2[1]-p1[1]])
        e = np.array([b[0]-a[0], b[1]-a[1]])
        denom = d[0]*e[1]-d[1]*e[0]
        if abs(denom) < 1e-30:
            return np.asarray(p2, float)
        ap = np.array([a[0]-p1[0], a[1]-p1[1]])
        t = (ap[0]*e[1]-ap[1]*e[0])/denom
        return np.array([p1[0]+t*d[0], p1[1]+t*d[1]])

    output = [np.asarray(pt, float) for pt in subject]
    for i in range(len(clip)):
        a, b = clip[i], clip[(i+1) % len(clip)]
        if not output:
            return np.zeros((0, 2))
        current, output = output, []
        prev = current[-1]
        for pt in current:
            if inside(pt, a, b):
                if not inside(prev, a, b):
                    output.append(intersect(prev, pt, a, b))
                output.append(pt)
            elif inside(prev, a, b):
                output.append(intersect(prev, pt, a, b))
            prev = pt
    return np.asarray(output, float) if output else np.zeros((0, 2))


def triangle_triangle_intersection(p, q, tol=0.):
    """Moller triangle/triangle intersection, degeneracy aware.

    Returns (kind, points): kind in 'none', 'point', 'segment', 'coplanar'.
    """
    p = np.asarray(p, float).reshape(3, 3)
    q = np.asarray(q, float).reshape(3, 3)
    n2 = np.cross(q[1]-q[0], q[2]-q[0])
    n2n = np.linalg.norm(n2)
    if n2n <= 1e-30:
        return "none", None
    n2 = n2/n2n
    d = (p-q[0])@n2
    if np.all(d > tol) or np.all(d < -tol):
        return "none", None
    n1 = np.cross(p[1]-p[0], p[2]-p[0])
    n1n = np.linalg.norm(n1)
    if n1n <= 1e-30:
        return "none", None
    n1 = n1/n1n
    d2 = (q-p[0])@n1
    if np.all(d2 > tol) or np.all(d2 < -tol):
        return "none", None
    direction = np.cross(n1, n2)
    dn = np.linalg.norm(direction)
    if dn <= 1e-12:
        area = coplanar_overlap_area(p, q, tol)
        return ("coplanar", None) if area > tol*tol else ("none", None)
    direction = direction/dn

    def interval(tri):
        proj = (tri-p[0])@direction
        return float(proj.min()), float(proj.max())

    pmin, pmax = interval(p)
    qmin, qmax = interval(q)
    lo, hi = max(pmin, qmin), min(pmax, qmax)
    if lo-hi > tol:
        return "none", None
    if hi-lo <= tol:
        return "point", np.array([np.mean([lo, hi])])
    return "segment", np.array([lo, hi])


def _cross3(a, b):
    """Fast 3D cross product avoiding np.cross moveaxis/validation overhead."""
    return np.stack((
        a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
        a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
    ), axis=-1)


def _point_inside_triangle_plane(pt, tri, tol):
    """True when the in-plane projection of pt lies inside tri."""
    tri = np.asarray(tri, float)
    e0 = tri[1] - tri[0]
    e1 = tri[2] - tri[0]
    n = np.array([
        e0[1] * e1[2] - e0[2] * e1[1],
        e0[2] * e1[0] - e0[0] * e1[2],
        e0[0] * e1[1] - e0[1] * e1[0],
    ])
    nn = float(np.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]))
    if nn <= 1e-30:
        return False
    n = n / nn
    d = float(np.dot(pt - tri[0], n))
    proj = pt - d * n
    for a, b in ((0, 1), (1, 2), (2, 0)):
        e = tri[b] - tri[a]
        v = proj - tri[a]
        cx = e[1] * v[2] - e[2] * v[1]
        cy = e[2] * v[0] - e[0] * v[2]
        cz = e[0] * v[1] - e[1] * v[0]
        elen = float(np.sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]))
        if (cx * n[0] + cy * n[1] + cz * n[2]) < -tol * max(1., elen):
            return False
    return True


def _points_inside_triangle_plane(pts, tri, normal, tol):
    """Vectorized in-plane triangle membership for (P, 3) points with precomputed unit normal."""
    if not len(pts):
        return np.zeros(0, dtype=bool)
    d = (pts - tri[0]) @ normal
    proj = pts - d[:, None] * normal[None, :]
    inside = np.ones(len(pts), dtype=bool)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        e = tri[b] - tri[a]
        elen = float(np.sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]))
        # (e x v) . n == v . (n x e)
        inward = np.array([
            normal[1] * e[2] - normal[2] * e[1],
            normal[2] * e[0] - normal[0] * e[2],
            normal[0] * e[1] - normal[1] * e[0],
        ])
        inside &= ((proj - tri[a]) @ inward) >= -tol * max(1., elen)
        if not np.any(inside):
            break
    return inside


def _plane_distance(points, wall_tri):
    """Signed distance of points to the wall triangle plane, and its unit normal."""
    wall_tri = np.asarray(wall_tri, float)
    e0 = wall_tri[1] - wall_tri[0]
    e1 = wall_tri[2] - wall_tri[0]
    n = np.array([
        e0[1] * e1[2] - e0[2] * e1[1],
        e0[2] * e1[0] - e0[0] * e1[2],
        e0[0] * e1[1] - e0[1] * e1[0],
    ])
    norm = float(np.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]))
    if norm <= 1e-30:
        return np.zeros(len(points)), np.array([0., 0., 1.])
    n = n / norm
    return (np.asarray(points, float) - wall_tri[0]) @ n, n


def _crossing_points(points, distances, tol):
    """Points where the point-set edges cross the wall plane (strictly)."""
    points = np.asarray(points, float)
    out = []
    for i in range(len(points)):
        for j in range(i+1, len(points)):
            di, dj = distances[i], distances[j]
            if di*dj < 0 and abs(di) > tol and abs(dj) > tol:
                t = di/(di-dj)
                out.append(points[i]+t*(points[j]-points[i]))
    return out


def _distance_to_region(points, region):
    """Distance from each point to a point (k=1) or a segment (k=2)."""
    pts = np.asarray(points, float).reshape(-1, 3)
    region = np.asarray(region, float).reshape(-1, 3)
    if len(region) == 1:
        return np.linalg.norm(pts-region[0], axis=1)
    if len(region) == 2:
        a, b = region
        ab = b-a
        length2 = float(ab@ab)
        if length2 <= 0.:
            return np.linalg.norm(pts-a, axis=1)
        t = np.clip((pts-a)@ab/length2, 0., 1.)
        return np.linalg.norm(pts-(a+t[:, None]*ab), axis=1)
    return np.full(len(pts), np.inf)


def _classify_set(points, wall_tri, *, tol, declared, area_tol,
                  declared_region=None, graze_tol=0.):
    """Signed classification of a point set against a wall triangle.

    A violation requires a point of the set to be on the FAR side of the wall
    plane (signed distance below -tol) whose in-plane projection falls inside
    the wall triangle, or an edge crossing the plane inside the wall triangle.
    Declared contact merely permits touching (|distance| <= tol) without any
    protrusion, so a deforming sheet cannot pass through its own attachment.

    A sheet leaving a shared edge or vertex necessarily grazes its own wall
    triangle while the shared simplex moves.  declared_region (the current
    coordinates of the shared simplex) plus graze_tol confines that allowance to
    a corridor around the declared simplex: crossings further inside the wall
    triangle, and every crossing deeper than graze_tol, are still violations.
    """
    points = np.asarray(points, float)
    wall_tri = np.asarray(wall_tri, float)
    area_tol = (tol*tol if area_tol is None else area_tol)
    # No AABB early exit here: a set entirely behind the wall plane (deep
    # penetration) has a disjoint AABB along the normal yet still penetrates.
    # The caller already filters far-apart pairs by bounds.
    distance, normal = _plane_distance(points, wall_tri)
    behind = distance < -tol
    if not np.any(behind) and np.all(distance > tol):
        return ContactClass("disjoint", 0., 0., declared, False)
    # Coplanar overlap requires |np_ . nq| >= 1 - 1e-9 and |(q0 - p_mean) . np_| <= tol;
    # skip expensive 6-point SVD whenever p_mean is clearly off the wall plane.
    mean_offset = float(np.linalg.norm(wall_tri[0] - points.mean(axis=0)))
    if abs(float(distance.mean())) <= tol + 1e-4 * mean_offset:
        area = coplanar_overlap_area(points, wall_tri, tol)
        if area > area_tol:
            return ContactClass("coplanar_overlap", 0., area, declared, True)
    if not np.any(behind):
        return ContactClass("contact", 0., 0., declared, declared is None)
    depth = float(-distance.min())
    e0 = wall_tri[1] - wall_tri[0]
    e1 = wall_tri[2] - wall_tri[0]
    n_len2 = float(
        (e0[1] * e1[2] - e0[2] * e1[1]) ** 2
        + (e0[2] * e1[0] - e0[0] * e1[2]) ** 2
        + (e0[0] * e1[1] - e0[1] * e1[0]) ** 2
    )
    if n_len2 <= 1e-60:
        offending = np.empty((0, 3), dtype=float)
    else:
        crossings = _crossing_points(points, distance, tol)
        cand_parts = [points[behind]]
        if crossings:
            cand_parts.append(np.asarray(crossings, float).reshape(-1, 3))
        cand_pts = np.concatenate(cand_parts, axis=0)
        offending = cand_pts[_points_inside_triangle_plane(cand_pts, wall_tri, normal, tol)]
    grazing = 0
    if len(offending) and declared is not None and graze_tol > 0.:
        # Depth is judged per point: one deep vertex elsewhere on the hull must
        # not convict a point that only grazes the declared simplex.
        own_depth = -(offending-wall_tri[0])@normal
        beyond = ((_distance_to_region(offending, declared_region) > graze_tol)
                  | (own_depth > graze_tol))
        grazing = int(len(offending)-int(np.count_nonzero(beyond)))
        offending = offending[beyond]
    if len(offending) == 0:
        if grazing:
            return ContactClass("contact", depth, 0., declared, False)
        return ContactClass("disjoint", depth, 0., declared, False)
    kind = "transverse" if np.any(distance > tol) else "penetration"
    return ContactClass(kind, depth, 0., declared, True)


def classify_swept_wall(hull, wall_tri, *, tol, declared=None, area_tol=None,
                        declared_region=None, graze_tol=0.):
    """Classify a swept wake hull against one wall triangle.

    declared is 'vertex' or 'edge' when reference topology declares the pair in
    contact.  Declared pairs are excused only while they touch, and while any
    protrusion stays inside graze_tol of declared_region (the shared simplex at
    its current coordinates).
    """
    return _classify_set(hull, wall_tri, tol=tol, declared=declared, area_tol=area_tol,
                         declared_region=declared_region, graze_tol=graze_tol)


def classify_new_triangle(new_tri, wall_tri, *, tol, declared=None, area_tol=None,
                          declared_region=None, graze_tol=0.):
    """Fine classification of the CANDIDATE triangle against a wall triangle."""
    return _classify_set(new_tri, wall_tri, tol=tol, declared=declared, area_tol=area_tol,
                         declared_region=declared_region, graze_tol=graze_tol)


def _bounds_overlap(p, q, tol):
    return not (np.any(p.max(axis=0) < q.min(axis=0)-tol)
                or np.any(q.max(axis=0) < p.min(axis=0)-tol))


def _segment_triangle_t(p, q, tri, tol):
    """Moller-Trumbore segment/triangle test; returns the segment parameter."""
    e1 = tri[1] - tri[0]
    e2 = tri[2] - tri[0]
    d = q - p
    h = np.cross(d, e2)
    a = float(np.dot(e1, h))
    if abs(a) < 1e-14:
        return None
    f = 1.0 / a
    s = p - tri[0]
    u = f * float(np.dot(s, h))
    if u < -tol or u > 1.0 + tol:
        return None
    qv = np.cross(s, e1)
    v = f * float(np.dot(d, qv))
    if v < -tol or u + v > 1.0 + tol:
        return None
    t = f * float(np.dot(e2, qv))
    return t if -tol <= t <= 1.0 + tol else None


def outward_wall_normals(xyz, faces):
    """Return wall triangles, outward unit normals, and per-face AABBs.

    Closed connected components whose signed volume is negative have their
    normals flipped so the returned normals always point into the fluid.
    """
    xyz = np.asarray(xyz, float)
    faces = np.asarray(faces, int)
    tri = xyz[faces]
    cross = _cross3(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    unit = np.divide(cross, np.where(norm > 1e-30, norm, 1.0)[:, None])
    # Orient each connected component outward by signed volume.
    n_faces = len(faces)
    if n_faces:
        vert_to_faces = {}
        for fi, face in enumerate(faces):
            for v in face:
                vert_to_faces.setdefault(int(v), []).append(fi)
        visited = np.zeros(n_faces, dtype=bool)
        vol_terms = np.einsum("ij,ij->i", tri[:, 0], cross)
        for start in range(n_faces):
            if visited[start]:
                continue
            comp = []
            stack = [start]
            visited[start] = True
            while stack:
                f = stack.pop()
                comp.append(f)
                for v in faces[f]:
                    for nb in vert_to_faces[int(v)]:
                        if not visited[nb]:
                            visited[nb] = True
                            stack.append(nb)
            if float(vol_terms[comp].sum()) < 0.0:
                unit[comp] *= -1.0
    return tri, unit, tri.min(axis=1), tri.max(axis=1)


def _closest_points_on_tri_batch(point, tri):
    """Exact closest points from one 3D point to a batch of (M, 3, 3) triangles."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab = b - a
    ac = c - a
    ap = point - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = point - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = point - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    out = np.empty_like(a)
    done = np.zeros(len(tri), dtype=bool)

    # Vertex A region
    m = (d1 <= 0.0) & (d2 <= 0.0)
    out[m] = a[m]
    done |= m

    # Vertex B region
    m = (~done) & (d3 >= 0.0) & (d4 <= d3)
    out[m] = b[m]
    done |= m

    # Edge AB region
    m = (~done) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m):
        v = d1[m] / np.maximum(d1[m] - d3[m], 1e-300)
        out[m] = a[m] + v[:, None] * ab[m]
        done |= m

    # Vertex C region
    m = (~done) & (d6 >= 0.0) & (d5 <= d6)
    out[m] = c[m]
    done |= m

    # Edge AC region
    m = (~done) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m):
        w = d2[m] / np.maximum(d2[m] - d6[m], 1e-300)
        out[m] = a[m] + w[:, None] * ac[m]
        done |= m

    # Edge BC region
    m = (~done) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m):
        num = d4[m] - d3[m]
        den = np.maximum(num + (d5[m] - d6[m]), 1e-300)
        w = num / den
        out[m] = b[m] + w[:, None] * (c[m] - b[m])
        done |= m

    # Face interior region
    m = ~done
    if np.any(m):
        denom = 1.0 / np.maximum(va[m] + vb[m] + vc[m], 1e-300)
        v = vb[m] * denom
        w = vc[m] * denom
        out[m] = a[m] + v[:, None] * ab[m] + w[:, None] * ac[m]
    return out


def closest_wall_surface(points, triangles, unit_normals, tri_min, tri_max, *,
                         margin, excluded_mask=None):
    """Query signed wall distance and outward push direction for points within margin.

    Returns (active, signed_distance, outward_dir, closest_point) where active is
    a boolean mask of points with unsigned distance < margin to a non-excluded
    wall triangle. Points strictly outside the margin keep signed_distance = inf.
    """
    pts = np.asarray(points, float).reshape(-1, 3)
    n = len(pts)
    active = np.zeros(n, dtype=bool)
    signed_d = np.full(n, np.inf, dtype=float)
    out_dir = np.zeros((n, 3), dtype=float)
    closest_pt = np.zeros((n, 3), dtype=float)
    if n == 0 or len(triangles) == 0 or margin <= 0.0:
        return active, signed_d, out_dir, closest_pt

    valid_faces = np.ones(len(triangles), dtype=bool) if excluded_mask is None else ~np.asarray(excluded_mask, dtype=bool)
    if not np.any(valid_faces):
        return active, signed_d, out_dir, closest_pt

    f_idx = np.flatnonzero(valid_faces)
    tmin = tri_min[f_idx]
    tmax = tri_max[f_idx]
    for i, p in enumerate(pts):
        cand = np.flatnonzero(
            (tmin[:, 0] - margin <= p[0]) & (p[0] <= tmax[:, 0] + margin) &
            (tmin[:, 1] - margin <= p[1]) & (p[1] <= tmax[:, 1] + margin) &
            (tmin[:, 2] - margin <= p[2]) & (p[2] <= tmax[:, 2] + margin)
        )
        if not len(cand):
            continue
        faces_i = f_idx[cand]
        cp = _closest_points_on_tri_batch(p, triangles[faces_i])
        diff = p - cp
        dist = np.linalg.norm(diff, axis=1)
        min_d = float(dist.min())
        if min_d >= margin:
            continue
        near = dist <= min_d + 1e-10 * max(1.0, margin)
        n_avg = unit_normals[faces_i[near]].sum(axis=0)
        n_norm = float(np.linalg.norm(n_avg))
        if n_norm > 1e-15:
            n_avg = n_avg / n_norm
        else:
            best = int(np.argmin(dist))
            n_avg = unit_normals[faces_i[best]]
        best = int(np.argmin(dist))
        vec = diff[best]
        dot_n = float(np.dot(vec, n_avg))
        # Negative signed distance means the point penetrated inside the closed wall.
        sign = 1.0 if dot_n >= -1e-12 * max(1.0, margin) else -1.0
        sdist = sign * min_d
        if sign > 0.0 and min_d > 1e-12 * max(1.0, margin):
            push = vec / min_d
        else:
            push = n_avg
        active[i] = True
        signed_d[i] = sdist
        out_dir[i] = push
        closest_pt[i] = cp[best]
    return active, signed_d, out_dir, closest_pt


def prepare_wall_surface_torch(wall_data, device="cuda"):
    """Pre-upload static wall triangle data to a torch device for batched distance queries."""
    import torch

    triangles, unit_normals, tri_min, tri_max = wall_data
    tri = torch.as_tensor(np.asarray(triangles, float), dtype=torch.float64, device=device)
    nrm = torch.as_tensor(np.asarray(unit_normals, float), dtype=torch.float64, device=device)
    tmin = torch.as_tensor(np.asarray(tri_min, float), dtype=torch.float64, device=device)
    tmax = torch.as_tensor(np.asarray(tri_max, float), dtype=torch.float64, device=device)
    a = tri[:, 0]
    b = tri[:, 1]
    c = tri[:, 2]
    return dict(
        device=torch.device(device),
        a=a, b=b, c=c,
        ab=b - a, ac=c - a, bc=c - b,
        unit_normals=nrm,
        tri_min=tmin,
        tri_max=tmax,
        mask_cache={},
    )


def _closest_points_on_tri_pairs_torch(p, a, b, c, ab, ac, bc):
    """Exact Voronoi closest point for K paired (point, triangle) inputs on torch."""
    import torch

    ap = p - a
    d1 = (ab * ap).sum(dim=1)
    d2 = (ac * ap).sum(dim=1)

    bp = p - b
    d3 = (ab * bp).sum(dim=1)
    d4 = (ac * bp).sum(dim=1)

    cp = p - c
    d5 = (ab * cp).sum(dim=1)
    d6 = (ac * cp).sum(dim=1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Face interior fallback
    denom = 1.0 / torch.clamp(va + vb + vc, min=1e-300)
    out = a + (vb * denom)[:, None] * ab + (vc * denom)[:, None] * ac

    # Edge BC region
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    num_bc = d4 - d3
    w_bc = num_bc / torch.clamp(num_bc + (d5 - d6), min=1e-300)
    out = torch.where(m_bc[:, None], b + w_bc[:, None] * bc, out)

    # Edge AC region
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    w_ac = d2 / torch.clamp(d2 - d6, min=1e-300)
    out = torch.where(m_ac[:, None], a + w_ac[:, None] * ac, out)

    # Vertex C region
    m_c = (d6 >= 0.0) & (d5 <= d6)
    out = torch.where(m_c[:, None], c, out)

    # Edge AB region
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    v_ab = d1 / torch.clamp(d1 - d3, min=1e-300)
    out = torch.where(m_ab[:, None], a + v_ab[:, None] * ab, out)

    # Vertex B region
    m_b = (d3 >= 0.0) & (d4 <= d3)
    out = torch.where(m_b[:, None], b, out)

    # Vertex A region
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    out = torch.where(m_a[:, None], a, out)
    return out


def closest_wall_surface_torch(points, gpu_wall, *, margin, excluded_mask=None, mask_key=None):
    """Batched GPU/torch equivalent of closest_wall_surface."""
    import torch

    pts_np = np.asarray(points, float).reshape(-1, 3)
    n = len(pts_np)
    active = np.zeros(n, dtype=bool)
    signed_d = np.full(n, np.inf, dtype=float)
    out_dir = np.zeros((n, 3), dtype=float)
    closest_pt = np.zeros((n, 3), dtype=float)
    n_faces = int(gpu_wall["a"].shape[0])
    if n == 0 or n_faces == 0 or margin <= 0.0:
        return active, signed_d, out_dir, closest_pt

    dev = gpu_wall["device"]
    with torch.inference_mode():
        if excluded_mask is None:
            f_idx = None
            a, b, c = gpu_wall["a"], gpu_wall["b"], gpu_wall["c"]
            ab, ac, bc = gpu_wall["ab"], gpu_wall["ac"], gpu_wall["bc"]
            nrm = gpu_wall["unit_normals"]
            tmin, tmax = gpu_wall["tri_min"], gpu_wall["tri_max"]
        else:
            sub = gpu_wall["mask_cache"].get(mask_key) if mask_key is not None else None
            if sub is None:
                valid_np = ~np.asarray(excluded_mask, dtype=bool)
                if not np.any(valid_np):
                    return active, signed_d, out_dir, closest_pt
                f_idx = torch.as_tensor(np.flatnonzero(valid_np), dtype=torch.long, device=dev)
                sub = (
                    gpu_wall["a"][f_idx], gpu_wall["b"][f_idx], gpu_wall["c"][f_idx],
                    gpu_wall["ab"][f_idx], gpu_wall["ac"][f_idx], gpu_wall["bc"][f_idx],
                    gpu_wall["unit_normals"][f_idx],
                    gpu_wall["tri_min"][f_idx], gpu_wall["tri_max"][f_idx],
                )
                if mask_key is not None:
                    gpu_wall["mask_cache"][mask_key] = sub
            a, b, c, ab, ac, bc, nrm, tmin, tmax = sub

        m = int(a.shape[0])
        if m == 0:
            return active, signed_d, out_dir, closest_pt

        pts = torch.as_tensor(pts_np, dtype=torch.float64, device=dev)
        active_t = torch.zeros(n, dtype=torch.bool, device=dev)
        signed_t = torch.full((n,), float("inf"), dtype=torch.float64, device=dev)
        out_dir_t = torch.zeros((n, 3), dtype=torch.float64, device=dev)
        closest_t = torch.zeros((n, 3), dtype=torch.float64, device=dev)

        chunk = max(1, min(n, int(16_000_000 // max(m, 1))))
        tol_scale = max(1.0, float(margin))
        near_tol = 1e-10 * tol_scale
        sign_tol = 1e-12 * tol_scale

        for p0 in range(0, n, chunk):
            p1 = min(n, p0 + chunk)
            ps = pts[p0:p1]
            hit = (
                (tmin[None, :, 0] - margin <= ps[:, None, 0]) & (ps[:, None, 0] <= tmax[None, :, 0] + margin) &
                (tmin[None, :, 1] - margin <= ps[:, None, 1]) & (ps[:, None, 1] <= tmax[None, :, 1] + margin) &
                (tmin[None, :, 2] - margin <= ps[:, None, 2]) & (ps[:, None, 2] <= tmax[None, :, 2] + margin)
            )
            pairs = torch.nonzero(hit, as_tuple=False)
            if pairs.numel() == 0:
                continue
            li = pairs[:, 0]
            fj = pairs[:, 1]
            p_pair = ps[li]
            cp = _closest_points_on_tri_pairs_torch(
                p_pair, a[fj], b[fj], c[fj], ab[fj], ac[fj], bc[fj]
            )
            diff = p_pair - cp
            dist = torch.linalg.vector_norm(diff, dim=1)
            keep = dist < margin
            if not bool(keep.any()):
                continue
            li = li[keep]
            fj = fj[keep]
            cp = cp[keep]
            diff = diff[keep]
            dist = dist[keep]

            sub_n = p1 - p0
            min_d = torch.full((sub_n,), float("inf"), dtype=torch.float64, device=dev)
            min_d.scatter_reduce_(0, li, dist, reduce="amin", include_self=True)
            has_hit = torch.isfinite(min_d)
            near = dist <= min_d[li] + near_tol
            n_avg = torch.zeros((sub_n, 3), dtype=torch.float64, device=dev)
            n_avg.index_add_(0, li[near], nrm[fj[near]])

            # Pick deterministic best pair per active point (minimum dist; tie -> lowest pair index).
            is_best = dist == min_d[li]
            best_pair = torch.full((sub_n,), len(li), dtype=torch.long, device=dev)
            pair_ids = torch.arange(len(li), dtype=torch.long, device=dev)
            best_pair.scatter_reduce_(0, li[is_best], pair_ids[is_best], reduce="amin", include_self=True)

            act_local = torch.nonzero(has_hit, as_tuple=False).reshape(-1)
            bp = best_pair[act_local]
            best_diff = diff[bp]
            best_cp = cp[bp]
            best_md = min_d[act_local]
            best_nrm = nrm[fj[bp]]
            na = n_avg[act_local]
            na_norm = torch.linalg.vector_norm(na, dim=1)
            na_unit = torch.where((na_norm > 1e-15)[:, None], na / torch.clamp(na_norm, min=1e-300)[:, None], best_nrm)

            dot_n = (best_diff * na_unit).sum(dim=1)
            sign = torch.where(dot_n >= -sign_tol, torch.ones_like(dot_n), -torch.ones_like(dot_n))
            sdist = sign * best_md
            use_vec = (sign > 0.0) & (best_md > sign_tol)
            push = torch.where(use_vec[:, None], best_diff / torch.clamp(best_md, min=1e-300)[:, None], na_unit)

            g_idx = act_local + p0
            active_t[g_idx] = True
            signed_t[g_idx] = sdist
            out_dir_t[g_idx] = push
            closest_t[g_idx] = best_cp

        return (
            active_t.cpu().numpy(),
            signed_t.cpu().numpy(),
            out_dir_t.cpu().numpy(),
            closest_t.cpu().numpy(),
        )
