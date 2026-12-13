"""Structured P1 exterior meshing, with fixed topology between design updates."""
from dataclasses import dataclass

import numpy as np

from .p1_lifting_g1 import _airfoil


@dataclass(frozen=True)
class MeshConfig:
    chord: int = 9
    span: int = 16
    half_body: int = 10
    clustering: float = .62
    taper_bias: float = .5
    reference_chord: float = 1.
    variable_chord: bool = True

    def __post_init__(self):
        if (min(self.chord, self.span, self.half_body) < 4 or not self.reference_chord > 0
                or not 0 <= self.clustering <= 1 or not 0 <= self.taper_bias <= 1):
            raise ValueError("Need at least four panels and spacing weights in [0,1]")

    def counts(self, chords):
        """h/c_ref = (c/c_ref)**bias / chord across the entire aircraft."""
        ratios = np.asarray(chords, float)/self.reference_chord
        if not np.all(np.isfinite(ratios) & (ratios > 0)):
            raise ValueError("Section chords must be finite and positive")
        if not self.variable_chord:
            return np.full(ratios.shape, self.chord)
        return np.maximum(4, np.rint(self.chord*ratios**(1-self.taper_bias)).astype(int))

    def fractions(self, count=None):
        u = np.linspace(0., 1., (count or self.chord)+1)
        return u + self.clustering*(.5*(1.-np.cos(np.pi*u))-u)

    def spanwise(self, knots, chords, count=None):
        """Equidistribute c**(-bias), preserving each planform break exactly."""
        samples = np.linspace(knots[0], knots[-1], 513)
        density = np.interp(samples, knots, chords)**(-self.taper_bias)
        cumulative = np.r_[0., np.cumsum(density[1:]+density[:-1])]
        breaks = np.interp(knots, samples, cumulative)
        count = self.span if count is None else count
        sizes = np.maximum(1, np.diff(np.rint(count*breaks/breaks[-1])).astype(int))
        target = np.concatenate([np.linspace(a, b, n, endpoint=False)
                                 for a, b, n in zip(breaks, breaks[1:], sizes)])
        return np.interp(np.r_[target, breaks[-1]], cumulative, samples)


PRESETS = {"screen": MeshConfig(6, 10, 7), "design": MeshConfig(),
           "check": MeshConfig(12, 22, 14)}


def triangulate(xyz, a, b, c, d, *, forced=None):
    """Maximise the worse triangle's scale-independent area/edge-squared score."""
    a, b, c, d = (v.ravel() for v in (a, b, c, d))
    def quality(i, j, k):
        u, v = xyz[j]-xyz[i], xyz[k]-xyz[i]
        return np.linalg.norm(np.cross(u, v), axis=1)/(
            u*u+v*v+(u-v)**2).sum(1)
    ac = np.minimum(quality(a,b,c), quality(a,c,d))
    bd = np.minimum(quality(a,b,d), quality(b,c,d))
    flip = bd > ac + 1e-12
    if forced is not None:
        fixed = forced.ravel()
        flip = np.where(fixed < 0, flip, fixed > 0)
    return np.vstack((np.column_stack((a, b, np.where(flip, d, c))),
                      np.column_stack((np.where(flip, b, a), c, d))))


def section_rings(config, sections, *, counts=None):
    """Sections: LE x, y, z, chord, t/c, roll in degrees, elliptic blend."""
    sections = np.asarray(sections, float)
    if counts is None:
        counts = config.counts(sections[:, 3])
    perimeters = []
    for n in counts:
        u = config.fractions(n)
        perimeters.append(np.r_[u[::-1], u[1:-1]])
    xi = np.concatenate(perimeters)
    x, y, z, chord, tc, roll, blend = np.repeat(sections, 2*np.asarray(counts), axis=0).T
    profile, _ = _airfoil(xi, thickness=tc)
    sign = np.repeat(np.tile([1., -1.], len(counts)), np.repeat(counts, 2))
    h = chord*((1-blend)*profile + blend*tc*np.sqrt(xi*(1-xi)))*sign
    h[(xi == 0.) | (xi == 1.)] = 0.
    roll = np.deg2rad(roll)
    points = np.column_stack((x+chord*xi, y-h*np.sin(roll), z+h*np.cos(roll)))
    points[y == 0., 1] = 0.
    return np.split(points, np.cumsum(counts[:-1])*2)


def ring_mesh(rings, *, cap=True, sharp=None):
    """Protect LE/TE panels, absorbing count changes inside each bank."""
    xyz = np.vstack(rings)
    ids = np.split(np.arange(len(xyz)), np.cumsum(list(map(len, rings[:-1]))))
    quads, extra = [], []
    for row, (left, right) in enumerate(zip(ids, ids[1:])):
        change = sharp is not None and sharp[row] != sharp[row+1]
        for side in (0, 1):
            def bank(idx):
                half = len(idx)//2
                return idx[(side*half + np.arange(half+1)) % len(idx)]
            a, b = bank(left), bank(right)
            n, m = len(a)-1, len(b)-1
            k = min(n, m)//2 if n != m else n
            for i in range(min(n, m)):
                if i == k:
                    continue
                ia = i if i < k else i+n-min(n, m)
                ib = i if i < k else i+m-min(n, m)
                forced = -1
                if change and ((side == 0 and i == 0) or (side == 1 and i == min(n,m)-1)):
                    forced = int(sharp[row+side])
                quads.append((a[ia], b[ib], b[ib+1], a[ia+1], forced))
            if n == m:
                continue
            # Reopen one central quad. For parallel rows the Delaunay
            # zipper advances the segment with the earlier projected midpoint.
            i = j = k
            end_a, end_b = n-min(n,m)+k+1, m-min(n,m)+k+1
            while i < end_a or j < end_b:
                if j == end_b or (i < end_a and
                        (xyz[a[i:i+2], 0].sum()-xyz[b[j:j+2], 0].sum())*(2*side-1) <= 0):
                    extra.append((a[i], b[j], a[i+1]))
                    i += 1
                else:
                    extra.append((a[i], b[j], b[j+1]))
                    j += 1
    a, b, c, d, fixed = np.asarray(quads).T
    faces = triangulate(xyz, a, b, c, d, forced=fixed)
    if extra:
        faces = np.vstack((faces, extra))
    if cap:
        tip = ids[-1]
        n = len(tip)//2
        i = np.arange(1, n-1)
        strips = triangulate(xyz, tip[i+1], tip[i], tip[-i], tip[-i-1])
        ends = [[tip[1], tip[0], tip[-1]], [tip[n], tip[n-1], tip[n+1]]]
        faces = np.vstack((faces, strips, ends))
    return xyz, faces


def loft(config, sections):
    rings = section_rings(config, sections)
    return ring_mesh(rings, cap=sections[-1][1] != 0., sharp=np.asarray(sections)[:, 6] == 0.)


def mirror_parts(parts):
    """Weld shared root rings, then reflect the positive-y surface once."""
    offsets = np.cumsum([0]+[len(x) for x, _ in parts])
    x = np.vstack([x for x, _ in parts])
    f = np.vstack([f+i for i, (_, f) in zip(offsets, parts)])
    _, unique, weld = np.unique(x, axis=0, return_index=True, return_inverse=True)
    x, f = x[unique], weld[f]
    half = x[:, 1] > 0.
    mirrored = np.arange(len(x))
    mirrored[half] = len(x)+np.arange(half.sum())
    return np.vstack((x, x[half]*[1., -1., 1.])), np.vstack((f, mirrored[f[:, ::-1]]))
