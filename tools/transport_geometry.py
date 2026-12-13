"""CRM-like layout, not a reproduction of the NASA outer mold line."""
import numpy as np

from panel.loft_mesh import ring_mesh, section_rings, triangulate


def _radius(x):
    # Rounded nose, near-circular barrel, progressively narrowing tail cone.
    a = np.minimum((x-1.45)/1.45, 0.)
    b = np.maximum((x-2.85)/3.65, 0.)
    return .32*np.sqrt(1.-a*a)*(1.-.81*b*b)


def _surface(cfg, x0, angle, stations, chords, sweep, rise, tc, twist, count):
    y = cfg.spanwise(stations, chords, count)
    chord = np.interp(y, stations, chords)
    dy = y-y[0]
    x = x0 + np.tan(np.deg2rad(sweep))*dy + .25*(chord[0]-chord)
    z = np.sin(angle)*_radius(x0+chord[0]) + rise*dy
    sections = np.column_stack((x, y, z, chord, np.linspace(tc, .095, len(y)),
                                np.zeros((len(y), 2))))
    rings = section_rings(cfg, sections)
    for row, le, c, t in zip(rings, x, chord, np.tan(np.deg2rad(twist)*dy/dy[-1])):
        row[:, 2] += (row[:, 0]-le-.25*c)*t
    root = rings[0]
    root[:, 1] = np.sqrt(_radius(root[:, 0])**2-root[:, 2]**2)
    return rings


def transport(cfg):
    """The three fuselage bands share exact edge nodes with both root profiles."""
    main = _surface(cfg, 2.02, -.44, [.3, 1.11, 3.], [1.16, .71, .319],
                    35., .098, .122, 5., cfg.span)
    tail = _surface(cfg, 5.28, .48, [.17, 1.06], [.56, .21],
                    33., .102, .105, 0., max(4, round(.55*cfg.span)))
    parts = [ring_mesh(main), ring_mesh(tail)]
    roots = [main[0], tail[0]]
    profiles = [root[len(root)//2::-1, 0] for root in roots]
    step = 2.2/cfg.span
    def interval(a, b):
        return np.linspace(a, b, max(3, round((b-a)/step))+1)[1:-1]
    # Axial stations coincide exactly with the two root profiles.
    xs = np.r_[.024, interval(.024, profiles[0][0]), profiles[0],
               interval(roots[0][0, 0], profiles[1][0]), profiles[1],
               interval(roots[1][0, 0], 6.5), 6.5]
    r = _radius(xs)
    lower, upper = [], []
    for root, angle in zip(roots, (-.44, .48)):
        n = len(root)//2
        start = np.searchsorted(xs, root[n, 0])
        def bank(profile):
            theta = np.full(len(xs), angle)
            theta[start:start+n+1] = np.arctan2(profile[:, 2], profile[:, 1])
            return theta
        lower.append(bank(root[np.r_[n:2*n, 0]]))
        upper.append(bank(root[n::-1]))
    count = max(2, round(cfg.half_body/3))
    for i, (lo, hi) in enumerate(zip([-np.pi/2, *upper], [*lower, np.pi/2])):
        t = np.linspace(0., 1., count+1)[None, :]
        theta = (1-t)*np.broadcast_to(lo, xs.shape)[:, None]+t*np.broadcast_to(hi, xs.shape)[:, None]
        y, z = r[:, None]*np.cos(theta), r[:, None]*np.sin(theta)
        y[abs(y) < 1e-12] = 0.
        grid = np.stack((np.broadcast_to(xs[:, None], y.shape), y, z), axis=2)
        for k, root in enumerate(roots):
            n = len(root)//2
            start = np.searchsorted(xs, root[n, 0])
            if i == k:
                grid[start:start+n+1, -1] = root[np.r_[n:2*n, 0]]
            if i == k+1:
                grid[start:start+n+1, 0] = root[n::-1]
        # Close the two ends onto meridians in the symmetry plane.
        caps = grid[[0, -1]].copy()
        caps[:, :, 0] += np.array([-.024, .07])[:, None]*np.cos(theta[[0, -1]])
        caps[:, :, 1] = 0.
        grid = np.concatenate((caps[:1], grid, caps[1:]))
        xyz = grid.reshape(-1, 3)
        ids = np.arange(len(xyz)).reshape(grid.shape[:2])
        for side in (0, -1):
            if i == 0:
                ids[side, 0] = ids[1 if side == 0 else -2, 0]
            if i == 2:
                ids[side, -1] = ids[1 if side == 0 else -2, -1]
        # theta cross x points outwards.
        f = triangulate(xyz, ids[:-1,:-1], ids[:-1,1:], ids[1:,1:], ids[1:,:-1])
        parts.append((xyz, f[np.all(f != np.roll(f, 1, axis=1), axis=1)]))
    return parts
