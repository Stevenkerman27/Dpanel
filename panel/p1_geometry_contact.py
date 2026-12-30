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
        if len(offending) == 0 and declared is None and len(crossings) >= 2:
            plane_pts = np.asarray(crossings, float).reshape(-1, 3)
            helper = np.array([1., 0., 0.]) if abs(float(normal[0])) < 0.9 else np.array([0., 1., 0.])
            e1 = helper - normal * float(np.dot(helper, normal))
            e1 /= max(float(np.linalg.norm(e1)), 1e-30)
            e2 = np.cross(normal, e1)
            origin = wall_tri[0]
            d_w = wall_tri - origin
            tri_2d = np.stack((d_w @ e1, d_w @ e2), axis=1)
            # Ensure tri_2d is CCW for _clip_polygon / half-plane clip
            if (tri_2d[1, 0] - tri_2d[0, 0]) * (tri_2d[2, 1] - tri_2d[0, 1]) - (
                tri_2d[1, 1] - tri_2d[0, 1]
            ) * (tri_2d[2, 0] - tri_2d[0, 0]) < 0.0:
                tri_2d = tri_2d[[0, 2, 1]]
            d_p = plane_pts - origin
            pts_2d = np.stack((d_p @ e1, d_p @ e2), axis=1)
            hull_2d = _plane_hull_2d(pts_2d)
            clipped_2d = np.zeros((0, 2), dtype=float)
            if len(hull_2d) >= 3:
                clipped_2d = _clip_polygon(tri_2d, hull_2d)
            elif len(hull_2d) == 2:
                p0, p1 = hull_2d[0], hull_2d[1]
                t0, t1 = 0.0, 1.0
                seg = p1 - p0
                ok_seg = True
                for idx_e in range(3):
                    a_e = tri_2d[idx_e]
                    b_e = tri_2d[(idx_e + 1) % 3]
                    ed = b_e - a_e
                    el = float(np.hypot(ed[0], ed[1]))
                    n_in = np.array([-ed[1], ed[0]]) / max(el, 1e-30)
                    num = float(np.dot(a_e - p0, n_in)) - tol
                    den = float(np.dot(seg, n_in))
                    if abs(den) < 1e-18:
                        if num > 0.0:
                            ok_seg = False
                            break
                    elif den > 0.0:
                        t0 = max(t0, num / den)
                    else:
                        t1 = min(t1, num / den)
                    if t0 > t1:
                        ok_seg = False
                        break
                if ok_seg:
                    clipped_2d = np.vstack((p0 + t0 * seg, p0 + t1 * seg))
            if len(clipped_2d):
                offending = origin + clipped_2d[:, 0:1] * e1[None, :] + clipped_2d[:, 1:2] * e2[None, :]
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


def triangle_data(xyz, faces):
    """Geometry and P1 shape gradients; reject degenerate/nonfinite triangles."""
    xyz, faces = np.asarray(xyz, float), np.asarray(faces, int)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or faces.ndim != 2
            or faces.shape[1] != 3 or not len(faces)
            or faces.min() < 0 or faces.max() >= len(xyz)
            or not np.isfinite(xyz).all()):
        raise ValueError("invalid triangular geometry")
    tri = xyz[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    a2 = np.linalg.norm(cross, axis=1)
    if np.any(a2 <= 0) or not np.isfinite(a2).all():
        raise ValueError("degenerate triangular geometry")
    normal = cross / a2[:, None]
    g1 = np.cross(tri[:, 2] - tri[:, 0], normal) / a2[:, None]
    g2 = np.cross(normal, tri[:, 1] - tri[:, 0]) / a2[:, None]
    edges = np.stack([np.linalg.norm(tri[:, (i+1) % 3] - tri[:, i], axis=1)
                      for i in range(3)], axis=1)
    return tri, normal, a2 / 2, np.stack((-g1-g2, g1, g2), axis=1), edges


def material_paths(material):
    """Frozen cumulative arclength and root for each original material path."""
    s = np.zeros(len(material.reference_xyz))
    roots = np.full(len(s), -1, int)
    for node in material.order:
        p = int(material.predecessor[node])
        if p < 0:
            roots[node] = node
        else:
            if roots[p] < 0:
                raise ValueError("material order is not topological")
            s[node] = s[p] + np.linalg.norm(material.reference_xyz[node]
                                            - material.reference_xyz[p])
            roots[node] = roots[p]
    return s, roots


@dataclass(frozen=True)
class GeometryGates:
    max_area_ratio: float = 4.
    max_fold_deg: float = 75.
    max_step_fraction: float = .25
    max_collision_pairs: int = 200000
    tolerance_fraction: float = 1e-10


def _bounds_candidates(first_min, first_max, second_min, second_max, tol):
    """Pair mask of bounding-box overlaps, same predicate as _bounds_overlap."""
    first_min = np.asarray(first_min, float).reshape(-1, 3)
    first_max = np.asarray(first_max, float).reshape(-1, 3)
    second_min = np.asarray(second_min, float).reshape(-1, 3)
    second_max = np.asarray(second_max, float).reshape(-1, 3)
    separated = np.zeros((len(first_min), len(second_min)), bool)
    for axis in range(3):
        separated |= first_max[:, axis, None] < second_min[None, :, axis]-tol
        separated |= second_max[None, :, axis] < first_min[:, axis, None]-tol
    return ~separated


_COMB2_CACHE = {}
_COMB3_CACHE = {}


def _fast_cross(a, b):
    return np.stack((
        a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
        a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
    ), axis=-1)


def _hull_edges_normals(x):
    n = len(x)
    c2 = _COMB2_CACHE.get(n)
    if c2 is None:
        pairs = list(combinations(range(n), 2))
        c2 = (np.array([i for i, _ in pairs], dtype=np.intp),
              np.array([j for _, j in pairs], dtype=np.intp))
        _COMB2_CACHE[n] = c2
    c3 = _COMB3_CACHE.get(n)
    if c3 is None:
        triples = list(combinations(range(n), 3))
        c3 = (np.array([i for i, _, _ in triples], dtype=np.intp),
              np.array([j for _, j, _ in triples], dtype=np.intp),
              np.array([k for _, _, k in triples], dtype=np.intp))
        _COMB3_CACHE[n] = c3
    edges = x[c2[1]] - x[c2[0]]
    normals = (_fast_cross(x[c3[1]] - x[c3[0]], x[c3[2]] - x[c3[0]])
               if len(c3[0]) else np.empty((0, 3), dtype=float))
    return edges.reshape(-1, 3), normals.reshape(-1, 3)


def _separated_on_axes(p, q, axes, tol):
    if not len(axes):
        return False
    norm = np.sqrt(np.einsum("ij,ij->i", axes, axes))
    valid = norm > 1e-30
    if not np.any(valid):
        return False
    u = axes[valid] / norm[valid, None]
    pp, qq = p @ u.T, q @ u.T
    return bool(np.any((pp.max(axis=0) < qq.min(axis=0) - tol)
                       | (qq.max(axis=0) < pp.min(axis=0) - tol)))


def convex_overlap(p, q, tol):
    """Conservative SAT overlap of small convex point hulls, including coplanar."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    if not _bounds_overlap(p, q, tol):
        return False
    quick = []
    for tri in (p[:3], p[3:], q[:3], q[3:]):
        if len(tri) == 3:
            e0, e1 = tri[1] - tri[0], tri[2] - tri[0]
            quick.append((
                e0[1] * e1[2] - e0[2] * e1[1],
                e0[2] * e1[0] - e0[0] * e1[2],
                e0[0] * e1[1] - e0[1] * e1[0],
            ))
    if quick and _separated_on_axes(p, q, np.asarray(quick, dtype=float), tol):
        return False
    ep, np_ = _hull_edges_normals(p)
    eq, nq = _hull_edges_normals(q)
    normals = np.concatenate((np_, nq))
    if _separated_on_axes(p, q, normals, tol):
        return False
    edge_axes = _fast_cross(ep[:, None, :], eq[None, :, :]).reshape(-1, 3)
    if _separated_on_axes(p, q, edge_axes, tol):
        return False
    if len(normals):
        inplane = _fast_cross(normals[:, None, :], np.concatenate((ep, eq))[None, :, :]).reshape(-1, 3)
        if _separated_on_axes(p, q, inplane, tol):
            return False
    return True


def _bernstein_sat_separated(p, q, tol):
    """Exact 32-axis quadratic-Bernstein SAT certificate that p(t) and q(t) stay > tol apart for all t in [0, 1]."""
    p0, p1 = p[:3], p[3:]
    q0, q1 = q[:3], q[3:]
    ep0 = np.vstack((p0[1] - p0[0], p0[2] - p0[1], p0[0] - p0[2]))
    ep1 = np.vstack((p1[1] - p1[0], p1[2] - p1[1], p1[0] - p1[2]))
    eq0 = np.vstack((q0[1] - q0[0], q0[2] - q0[1], q0[0] - q0[2]))
    eq1 = np.vstack((q1[1] - q1[0], q1[2] - q1[1], q1[0] - q1[2]))
    np0 = _fast_cross(ep0[0], ep0[1])[None, :]
    np1 = _fast_cross(ep1[0], ep1[1])[None, :]
    nq0 = _fast_cross(eq0[0], eq0[1])[None, :]
    nq1 = _fast_cross(eq1[0], eq1[1])[None, :]
    inp0 = _fast_cross(ep0, np0)
    inp1 = _fast_cross(ep1, np1)
    inq0 = _fast_cross(eq0, nq0)
    inq1 = _fast_cross(eq1, nq1)
    xnp0 = _fast_cross(eq0, np0)
    xnp1 = _fast_cross(eq1, np1)
    xnq0 = _fast_cross(ep0, nq0)
    xnq1 = _fast_cross(ep1, nq1)
    ee0 = _fast_cross(ep0[:, None, :], eq0[None, :, :]).reshape(9, 3)
    ee1 = _fast_cross(ep1[:, None, :], eq1[None, :, :]).reshape(9, 3)
    vv0 = (p0[:, None, :] - q0[None, :, :]).reshape(9, 3)
    vv1 = (p1[:, None, :] - q1[None, :, :]).reshape(9, 3)
    dpq0 = p0[:, None, :] - q0[None, :, :]
    dpq1 = p1[:, None, :] - q1[None, :, :]
    ve_pq0 = _fast_cross(eq0[None, :, :], _fast_cross(dpq0, eq0[None, :, :])).reshape(9, 3)
    ve_pq1 = _fast_cross(eq1[None, :, :], _fast_cross(dpq1, eq1[None, :, :])).reshape(9, 3)
    dqp0 = q0[:, None, :] - p0[None, :, :]
    dqp1 = q1[:, None, :] - p1[None, :, :]
    ve_qp0 = _fast_cross(ep0[None, :, :], _fast_cross(dqp0, ep0[None, :, :])).reshape(9, 3)
    ve_qp1 = _fast_cross(ep1[None, :, :], _fast_cross(dqp1, ep1[None, :, :])).reshape(9, 3)
    raw0 = np.concatenate((np0, nq0, inp0, inq0, xnp0, xnq0, ee0, vv0, ve_pq0, ve_qp0), axis=0)
    raw1 = np.concatenate((np1, nq1, inp1, inq1, xnp1, xnq1, ee1, vv1, ve_pq1, ve_qp1), axis=0)
    n0 = np.sqrt(np.einsum("ij,ij->i", raw0, raw0))
    n1 = np.sqrt(np.einsum("ij,ij->i", raw1, raw1))
    keep = (n0 > 1e-30) & (n1 > 1e-30)
    if not np.any(keep):
        return False
    a0 = raw0[keep] / n0[keep, None]
    a1 = raw1[keep] / n1[keep, None]
    a1 = np.where(np.einsum("ij,ij->i", a0, a1)[:, None] < 0.0, -a1, a1)
    dp0, dp1 = p0 - q0[0], p1 - q1[0]
    dq0, dq1 = q0 - q0[0], q1 - q1[0]
    p_b0 = dp0 @ a0.T
    q_b0 = dq0 @ a0.T
    p_b2 = dp1 @ a1.T
    q_b2 = dq1 @ a1.T
    pos02 = (p_b0.min(axis=0) - q_b0.max(axis=0) > tol) & (p_b2.min(axis=0) - q_b2.max(axis=0) > tol)
    neg02 = (q_b0.min(axis=0) - p_b0.max(axis=0) > tol) & (q_b2.min(axis=0) - p_b2.max(axis=0) > tol)
    cand = pos02 | neg02
    if not np.any(cand):
        return False
    a0_c, a1_c = a0[cand], a1[cand]
    p_b1 = 0.5 * (dp0 @ a1_c.T + dp1 @ a0_c.T)
    q_b1 = 0.5 * (dq0 @ a1_c.T + dq1 @ a0_c.T)
    ok_pos = pos02[cand] & (p_b1.min(axis=0) - q_b1.max(axis=0) > tol)
    ok_neg = neg02[cand] & (q_b1.min(axis=0) - p_b1.max(axis=0) > tol)
    return bool(np.any(ok_pos | ok_neg))


def _synchronous_overlap_rec(p, q, tol, depth):
    if not _bounds_overlap(p, q, tol):
        return False
    if _bernstein_sat_separated(p, q, tol):
        return False
    if not convex_overlap(p, q, tol):
        return False
    if depth == 0:
        return True
    a, b = 0.5 * (p[:3] + p[3:]), 0.5 * (q[:3] + q[3:])
    if convex_overlap(a, b, tol):
        return True
    return (
        _synchronous_overlap_rec(np.vstack((p[:3], a)), np.vstack((q[:3], b)), tol, depth - 1)
        or _synchronous_overlap_rec(np.vstack((a, p[3:])), np.vstack((b, q[3:])), tol, depth - 1)
    )


def synchronous_overlap(p, q, tol, depth=18):
    """Bisect a common time interval in the co-moving frame; unresolved grazing is conservative."""
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    if len(p) == 6 and len(q) == 6:
        # Hold the less-deforming triangle's centroid stationary (Euclidean distance is translation-invariant at every t).
        vp = p[3:] - p[:3]
        vq = q[3:] - q[:3]
        mp = vp.mean(axis=0)
        mq = vq.mean(axis=0)
        v_ref = mq if float(np.sum((vq - mq) ** 2)) <= float(np.sum((vp - mp) ** 2)) else mp
        if float(np.dot(v_ref, v_ref)) > 0.0:
            p = p.copy()
            q = q.copy()
            p[3:] -= v_ref
            q[3:] -= v_ref
    if not _bounds_overlap(p, q, tol):
        return False
    if _bernstein_sat_separated(p, q, tol):
        return False
    if not convex_overlap(p, q, tol):
        return False
    if convex_overlap(p[3:], q[3:], tol) or convex_overlap(p[:3], q[:3], tol):
        return True
    if depth == 0:
        return True
    a, b = 0.5 * (p[:3] + p[3:]), 0.5 * (q[:3] + q[3:])
    if convex_overlap(a, b, tol):
        return True
    return (
        _synchronous_overlap_rec(np.vstack((p[:3], a)), np.vstack((q[:3], b)), tol, depth - 1)
        or _synchronous_overlap_rec(np.vstack((a, p[3:])), np.vstack((b, q[3:])), tol, depth - 1)
    )


def _controlling_nodes(detail, ledgers=None):
    """Name the specific nodes and pairs that refused the last candidate."""
    detail = detail or {}
    contacts = detail.get('contacts', {})
    out = dict(groups=detail.get('groups', {}),
               contacts=dict(kinds=contacts.get('kinds', {}),
                             violations_count=contacts.get('violations_count', 0),
                             worst_depth=contacts.get('worst_depth', 0.),
                             violations=list(contacts.get('violations', []))[:10]),
               clip={})
    if ledgers:
        out['clip'] = {name: dict(clipped=ledger['clipped'], raw_max=ledger['raw_max'],
                                  accepted_max=ledger['accepted_max'],
                                  clipped_ids=ledger['clipped_ids'][:10])
                       for name, ledger in ledgers.items()}
    return out


def node_step_scale(wake_xyz, wake_faces):
    """Shortest incident wake edge per node (inf when the node has no face)."""
    _tri, _n, _a, _s, edges = triangle_data(np.asarray(wake_xyz, float),
                                            np.asarray(wake_faces, int))
    scale = np.full(len(wake_xyz), np.inf)
    for k in range(3):
        np.minimum.at(scale, np.asarray(wake_faces, int)[:, k], edges.min(axis=1))
    return scale


def wake_step_scale(wake_xyz, wake_faces, material, *, truncation_ratio=4.):
    """Per-node convection scale of the rooted arclength map."""
    xyz = np.asarray(wake_xyz, float)
    faces = np.asarray(wake_faces, int)
    geometric = node_step_scale(xyz, faces)
    predecessor = np.asarray(material.predecessor, int)
    reference = np.asarray(material.reference_xyz, float)
    link = np.zeros(len(xyz))
    known = predecessor >= 0
    link[known] = np.linalg.norm(reference[known]-reference[predecessor[known]], axis=1)
    finite = np.isfinite(geometric)
    scale = np.where(finite, geometric, np.maximum(link, 1e-12))
    positive = link[known & (link > 0)]
    median_link = float(np.median(positive)) if len(positive) else 0.
    truncation = (known & (link > truncation_ratio*median_link)
                  if median_link > 0 else np.zeros(len(xyz), bool))
    return dict(scale=scale, link=link, geometric=geometric, truncation=truncation,
                link_median=median_link)


def clip_step_update(old, target, caps, *, roots=None, reference=None,
                     unit='geometric_edge'):
    """Cap every node displacement; roots stay pinned. Returns (xyz, ledger)."""
    old = np.asarray(old, float)
    delta = np.asarray(target, float)-old
    magnitude = np.linalg.norm(delta, axis=1)
    caps = np.asarray(caps, float)
    limited = np.isfinite(caps) & (magnitude > caps)
    factor = np.ones(len(old))
    factor[limited] = (1.-1e-9)*caps[limited]/np.maximum(magnitude[limited], 1e-300)
    new = old+delta*factor[:, None]
    if roots is not None:
        roots = np.asarray(roots, int)
        new[roots] = np.asarray(reference, float)[roots]
    ids = np.nonzero(limited)[0]
    accepted = np.linalg.norm(new-old, axis=1)
    ledger = dict(mode="per_node_step_cap", unit=unit, clipped=int(len(ids)),
                  clipped_ids=[int(i) for i in ids],
                  clipped_fraction=float(len(ids)/max(len(old), 1)),
                  raw_max=float(magnitude.max()) if len(magnitude) else 0.,
                  raw_rms=float(np.sqrt(np.mean(magnitude**2))) if len(magnitude) else 0.,
                  accepted_max=float(accepted.max()) if len(old) else 0.,
                  accepted_rms=float(np.sqrt(np.mean(accepted**2))) if len(old) else 0.,
                  cap_min=(float(caps[np.isfinite(caps)].min())
                           if np.isfinite(caps).any() else None))
    return new, ledger


def _mesh_chord(mesh) -> float:
    return float(getattr(mesh, "numerical_chord", mesh.reference_chord))


def geometry_audit(mesh, candidates, materials, gates, *, declared=None, step_scale=None,
                   allow_inter_group_crossing=False):
    """Validate the ENTIRE candidate atomically; return reason plus audit detail."""
    tol = gates.tolerance_fraction*_mesh_chord(mesh)
    detail = dict(tolerance=float(tol), groups={}, declared_pairs=len(declared or {}),
                  contacts=dict(tested=0, declared=0, undeclared=0, pairs_tested=0,
                                kinds={}, violations=[], violations_count=0, worst_depth=0.,
                                pre_existing=0, pre_existing_pairs=[]))
    swept, vertex_sets, owners = [], [], []
    for gi, group in enumerate(mesh.groups):
        old, new = group.wake_xyz, np.asarray(candidates[group.name], float)
        mat = materials[group.name]
        if not np.isfinite(new).all():
            return dict(reason='nonfinite', detail=detail)
        attachments = getattr(mat, 'attachments', None)
        if attachments is None:
            attachments = mat.roots
        if not np.array_equal(new[attachments], mat.reference_xyz[attachments]):
            return dict(reason='root', detail=detail)
        _s, root_ids = material_paths(mat)
        free = np.setdiff1d(mat.used, np.union1d(mat.roots, attachments))
        ref = mat.reference_xyz[free]-mat.reference_xyz[root_ids[free]]
        attachment = np.einsum('ij,ij->i', new[free]-mat.reference_xyz[root_ids[free]], ref) <= 0
        if np.any(attachment):
            detail['groups'][group.name] = dict(
                attachment_failures=int(attachment.sum()),
                attachment_nodes=[int(v) for v in free[attachment]][:20])
            return dict(reason='attachment', detail=detail)
        tri0, n0, a0, _g0, e0 = triangle_data(old, group.wake_faces)
        try:
            tri1, n1, a1, _g1, _e1 = triangle_data(new, group.wake_faces)
        except ValueError:
            return dict(reason='area', detail=detail)
        scale = (node_step_scale(old, group.wake_faces) if step_scale is None
                 else np.asarray(step_scale[group.name], float))
        step = np.linalg.norm(new[mat.used]-old[mat.used], axis=1)/np.maximum(
            scale[mat.used], 1e-300)
        over_step = step > gates.max_step_fraction
        if np.any(over_step):
            detail['groups'][group.name] = dict(
                step_fraction_max=float(step.max()), step_limit=float(gates.max_step_fraction),
                step_nodes=[int(v) for v in mat.used[over_step]][:20])
            return dict(reason='step', detail=detail)
        ratio = np.r_[a1/a0, a1/mat.panel_area]
        if np.any((ratio < 1/gates.max_area_ratio) | (ratio > gates.max_area_ratio)):
            detail['groups'][group.name] = dict(area_ratio_min=float(ratio.min()),
                                                area_ratio_max=float(ratio.max()))
            return dict(reason='area', detail=detail)
        fold = np.einsum('fi,fi->f', n0, n1)
        if np.any(fold < np.cos(np.deg2rad(gates.max_fold_deg))):
            detail['groups'][group.name] = dict(fold_cos_min=float(fold.min()))
            return dict(reason='fold', detail=detail)
        shrink = 1e-8
        t0 = (1-shrink)*tri0 + shrink*tri0.mean(axis=1)[:, None]
        t1 = (1-shrink)*tri1 + shrink*tri1.mean(axis=1)[:, None]
        swept.extend(np.concatenate((t0, t1), axis=1))
        owners.extend([(group.name, i) for i in range(len(group.wake_faces))])
        vertex_sets.extend([{(gi, int(n)) for n in f} for f in group.wake_faces])
    wall = mesh.xyz[mesh.faces]
    old_coords = {g.name: np.asarray(g.wake_xyz, float) for g in mesh.groups}
    group_faces = {g.name: g.wake_faces for g in mesh.groups}
    static_cache = {}
    wall_edge_min = np.minimum(np.minimum(
        np.linalg.norm(wall[:, 1]-wall[:, 0], axis=1),
        np.linalg.norm(wall[:, 2]-wall[:, 1], axis=1)),
        np.linalg.norm(wall[:, 0]-wall[:, 2], axis=1))
    wall_cross = np.cross(wall[:, 1]-wall[:, 0], wall[:, 2]-wall[:, 0])
    wall_norm = np.linalg.norm(wall_cross, axis=1)
    wall_unit = np.divide(wall_cross, np.where(wall_norm > 1e-30, wall_norm, 1.)[:, None])
    wall_valid_n = wall_norm > 1e-30
    pairs = 0
    hulls = np.asarray(swept, float)
    if not len(hulls):
        return dict(reason=None, detail=detail)
    hull_min, hull_max = hulls.min(axis=1), hulls.max(axis=1)
    wall_min, wall_max = wall.min(axis=1), wall.max(axis=1)
    near_wall = _bounds_candidates(hull_min, hull_max, wall_min, wall_max, tol)

    # Exploit y=0 mirror symmetry when both old and candidate wake clouds are symmetric:
    # test only y >= -tol prisms against walls/wakes, falling back to full scan only if a
    # violation is detected so both mirror pairs appear in detail['contacts']['violations'].
    sym_half_only = bool(getattr(mesh, "symmetry", False)) and len(hulls) >= 8
    if sym_half_only:
        sym_chk_tol = max(10.0 * tol, 1e-7 * _mesh_chord(mesh))
        for g in mesh.groups:
            for arr_chk in (np.asarray(g.wake_xyz, float), np.asarray(candidates[g.name], float)):
                ys_c = arr_chk[:, 1]
                pos_y = np.sort(ys_c[ys_c > sym_chk_tol])
                neg_y = np.sort(-ys_c[ys_c < -sym_chk_tol])
                if len(pos_y) != len(neg_y) or (len(pos_y) > 0 and float(np.max(np.abs(pos_y - neg_y))) > sym_chk_tol):
                    sym_half_only = False
                    break
            if not sym_half_only:
                break

    def _scan_wall_indices(idx_iter):
        nonlocal pairs
        for i in idx_iter:
            hull = swept[i]
            label, face_id = owners[i]
            js = np.nonzero(near_wall[i])[0]
            if not len(js):
                continue
            d_mat = np.einsum("jk,pk->jp", wall_unit[js], hull) - np.einsum("jk,jk->j", wall_unit[js], wall[js, 0])[:, None]
            if declared is None:
                undecl_mask = True
            else:
                undecl_mask = np.fromiter(
                    ((label, face_id, int(jw)) not in declared for jw in js),
                    dtype=bool,
                    count=len(js),
                )
            trivially_disjoint = wall_valid_n[js] & (
                np.all(d_mat > tol, axis=1) | (undecl_mask & np.all(d_mat < -tol, axis=1))
            )
            for idx_j, j in enumerate(js):
                j = int(j)
                pairs += 1
                if pairs > gates.max_collision_pairs:
                    detail['contacts']['pairs_tested'] = pairs
                    return True
                entry = None if declared is None else declared.get((label, face_id, j))
                declared_kind = None if entry is None else entry[0]
                detail['contacts']['declared' if declared_kind is not None else 'undeclared'] += 1
                detail['contacts']['tested'] += 1
                if trivially_disjoint[idx_j]:
                    continue
                tri = wall[j]
                region = None
                if declared_kind is not None:
                    region = entry[2] if len(entry) == 3 else mesh.xyz[list(entry[1])]
                graze = max(20.*tol, 0.02*float(wall_edge_min[j]))
                cls = classify_swept_wall(hull, tri, tol=tol, declared=declared_kind,
                                          declared_region=region, graze_tol=graze if region is not None else 0.)
                if cls.violation and not convex_overlap(hull, tri, tol):
                    continue
                if cls.kind != 'disjoint':
                    kinds = detail['contacts']['kinds']
                    kinds[cls.kind] = kinds.get(cls.kind, 0)+1
                    detail['contacts']['worst_depth'] = max(detail['contacts']['worst_depth'],
                                                            float(cls.depth))
                if cls.violation:
                    key = (label, int(face_id), int(j))
                    old_cls = static_cache.get(key)
                    if old_cls is None:
                        old_cls = classify_new_triangle(
                            old_coords[label][group_faces[label][face_id]], tri, tol=tol,
                            declared=declared_kind, declared_region=region,
                            graze_tol=graze if region is not None else 0.)
                        static_cache[key] = old_cls
                    if (old_cls.violation and old_cls.kind == cls.kind
                            and (cls.kind != 'contact' or convex_overlap(
                                old_coords[label][group_faces[label][face_id]], tri, tol))
                            and cls.depth <= old_cls.depth + 10.*tol):
                        detail['contacts']['pre_existing'] += 1
                        if len(detail['contacts']['pre_existing_pairs']) < 200:
                            detail['contacts']['pre_existing_pairs'].append(dict(
                                group=label, wake_face=int(face_id), wall_face=int(j),
                                kind=cls.kind, depth=float(cls.depth)))
                        continue
                    detail['contacts']['violations_count'] += 1
                    if len(detail['contacts']['violations']) < 200:
                        detail['contacts']['violations'].append(dict(
                            group=label, wake_face=int(face_id), wall_face=int(j),
                            kind=cls.kind, depth=float(cls.depth), area=float(cls.area),
                            declared=cls.declared, old_kind=old_cls.kind,
                            old_depth=float(old_cls.depth), old_violation=bool(old_cls.violation)))
        return False

    if sym_half_only:
        pos_mask = hull_max[:, 1] >= -tol
        if _scan_wall_indices(np.flatnonzero(pos_mask)):
            return dict(reason='intersection_budget', detail=detail)
        if detail['contacts']['violations_count'] or detail['contacts']['pre_existing']:
            if _scan_wall_indices(np.flatnonzero(~pos_mask)):
                return dict(reason='intersection_budget', detail=detail)
    else:
        if _scan_wall_indices(range(len(swept))):
            return dict(reason='intersection_budget', detail=detail)

    detail['contacts']['pairs_tested'] = pairs
    if detail['contacts']['violations_count']:
        return dict(reason='wall', detail=detail)
    near_self = _bounds_candidates(hull_min, hull_max, hull_min, hull_max, tol)
    for i, hull in enumerate(swept):
        if sym_half_only and hull_max[i, 1] < -tol:
            continue
        for j in np.nonzero(near_self[i])[0]:
            j = int(j)
            if sym_half_only:
                if hull_max[j, 1] >= -tol and j >= i:
                    continue
                if j == i:
                    continue
            elif j >= i:
                break
            if vertex_sets[i] & vertex_sets[j]:
                continue
            pairs += 1
            if pairs > gates.max_collision_pairs:
                detail['contacts']['pairs_tested'] = pairs
                return dict(reason='intersection_budget', detail=detail)
            is_allowed_ig = allow_inter_group_crossing and owners[i][0] != owners[j][0]
            if synchronous_overlap(hull, swept[j], tol, depth=2 if is_allowed_ig else 8):
                if is_allowed_ig:
                    crossings = detail["contacts"].setdefault("inter_group_crossings", [])
                    detail["contacts"]["inter_group_crossings_count"] = (
                        detail["contacts"].get("inter_group_crossings_count", 0) + 1
                    )
                    if len(crossings) < 20:
                        crossings.append([owners[i], owners[j]])
                    continue
                detail["contacts"]["intersection_pair"] = [owners[i], owners[j]]
                detail["contacts"]["at_endpoint"] = convex_overlap(hull[3:], swept[j][3:], tol)
                return dict(reason='intersection', detail=detail)
    detail['contacts']['pairs_tested'] = pairs
    return dict(reason=None, detail=detail)


def wake_wall_attachments(mesh, tolerance):
    """Map physical anchors to wall triangles, including retessellated edge points."""
    wall = mesh.xyz[mesh.faces]
    lower, upper = wall.min(axis=1), wall.max(axis=1)
    w_cr = _cross3(wall[:, 1] - wall[:, 0], wall[:, 2] - wall[:, 0])
    w_nrm = w_cr / np.maximum(np.linalg.norm(w_cr, axis=1, keepdims=True), 1e-30)
    v2f_wall: dict[int, list[int]] = {}
    e2f_wall: dict[tuple[int, int], list[int]] = {}
    for j_f, wf in enumerate(mesh.faces):
        a, b, c = int(wf[0]), int(wf[1]), int(wf[2])
        for vid in (a, b, c):
            v2f_wall.setdefault(vid, []).append(int(j_f))
        for u, v in ((a, b), (b, c), (c, a)):
            e2f_wall.setdefault((u, v) if u < v else (v, u), []).append(int(j_f))
    f_nbrs: list[set[int]] = [set() for _ in range(len(mesh.faces))]
    for fl in e2f_wall.values():
        if len(fl) >= 2:
            for f_a in fl:
                for f_b in fl:
                    if f_a != f_b:
                        f_nbrs[f_a].add(f_b)
    coplanar_tol = max(3.0 * float(tolerance), 2e-3 * _mesh_chord(mesh))
    pairs = {}
    for group in mesh.groups:
        at_wall = {}
        wwi = getattr(group, "wake_wall_indices", None)
        att_nodes = group.wake_attachment_nodes
        is_unbridged_horiz = (
            len(att_nodes) >= 2
            and group.contact_pairs is None
            and float(np.ptp(group.wake_xyz[att_nodes, 2])) <= 2.0 * max(float(np.ptp(group.wake_xyz[att_nodes, 1])), 1e-12)
        )
        end_nodes = {int(att_nodes[0]), int(att_nodes[-1])} if is_unbridged_horiz else set()
        for node in att_nodes:
            point = group.wake_xyz[node]
            nearby = np.flatnonzero(np.all((lower-tolerance <= point)
                                           & (point <= upper+tolerance), axis=1))
            if len(nearby):
                d_plane = np.abs(np.einsum("jk,jk->j", w_nrm[nearby], point[None, :] - wall[nearby, 0]))
                nearby = nearby[d_plane <= tolerance]
            hits = {
                int(j) for j in nearby
                if abs(_plane_distance(point[None], wall[j])[0][0]) <= tolerance
                and _point_inside_triangle_plane(point, wall[j], tolerance)
            }
            if wwi is not None and int(node) < len(wwi):
                hits.update(v2f_wall.get(int(wwi[int(node)]), ()))
            if int(node) in end_nodes:
                ring2 = set()
                for j1 in list(hits):
                    if abs(float(w_nrm[j1, 1])) >= 0.65:
                        for j2 in f_nbrs[j1]:
                            if (
                                j2 not in hits
                                and float(np.dot(w_nrm[j1], w_nrm[j2])) >= 0.94
                                and abs(float(_plane_distance(point[None], wall[j2])[0][0])) <= coplanar_tol
                            ):
                                ring2.add(j2)
                hits.update(ring2)
            at_wall[node] = sorted(hits)
        for i, face in enumerate(group.wake_faces):
            face_contacts = {}
            for node in face:
                for j in at_wall.get(node, ()):
                    face_contacts.setdefault(j, []).append(group.wake_xyz[node])
            for j, points in face_contacts.items():
                pairs[group.name, i, j] = (
                    'vertex' if len(points) == 1 else 'edge', (), np.asarray(points))
    return pairs


def geometry_failure(mesh, candidates, materials, gates):
    """Validate the ENTIRE candidate atomically. Return a refusal reason or None."""
    return geometry_audit(mesh, candidates, materials, gates)['reason']
