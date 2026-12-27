"""Compare local source and remeshed sections along fixed wake attachments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np


class Sections:
    def __init__(self, x, f):
        self.x, self.f = x, f
        y = x[f, 1]
        self.lo, self.hi = y.min(1), y.max(1)

    def sample(self, point, lengths):
        # Intersect like the loft mesher, but retain the edges that connect
        # points. Taking a whole-plane envelope would merge overlapping wings.
        x, f = self.x, self.f
        y = point[1] + 1e-9 * lengths[-1]
        t = f[(self.lo < y) & (self.hi > y)]
        e = np.stack((t, np.roll(t, -1, axis=1)), axis=-1)
        a, b = x[e[..., 0], 1], x[e[..., 1], 1]
        cross = (a < y) != (b < y)
        edges, inv = np.unique(np.sort(e[cross], axis=1), axis=0, return_inverse=True)
        if not len(edges):
            return None
        links = inv.reshape(-1, 2)
        v = x[edges]
        w = (y - v[:, 0, 1]) / (v[:, 1, 1] - v[:, 0, 1])
        p = (v[:, 0] + w[:, None] * (v[:, 1] - v[:, 0]))[:, [0, 2]]
        a, b = p[links[:, 0]], p[links[:, 1]]
        d = b - a
        delta = point[[0, 2]] - a
        frac = np.clip((delta*d).sum(1) / np.maximum((d*d).sum(1), 1e-30), 0., 1.)
        q = a + frac[:, None] * d
        gap = np.linalg.norm(q - point[[0, 2]], axis=1)
        k = gap.argmin()
        u, v = links[k]
        # Travel along the same physical contour in both directions. Do not
        # splice it to a nearby wall across a real gap or a junction.
        graph = [[] for _ in p]
        for a, b in links:
            graph[a].append(b)
            graph[b].append(a)

        def follow(a, b, distance):
            prev = q[k]
            for _ in range(len(p)):
                step = np.linalg.norm(p[a]-prev)
                if step >= distance:
                    return prev + distance/step * (p[a]-prev)
                distance -= step
                other = [j for j in graph[a] if j != b]
                if len(other) != 1:
                    break
                prev, b, a = p[a], a, other[0]
            return None

        turn = []
        for distance in lengths:
            p0, p1 = follow(u, v, distance), follow(v, u, distance)
            if p0 is None or p1 is None:
                turn.append(None)
                continue
            a, b = p0-q[k], p1-q[k]
            denom = np.linalg.norm(a)*np.linalg.norm(b)
            turn.append(float(np.rad2deg(np.arccos(np.clip(-a @ b / denom, -1, 1)))) if denom else None)
        return dict(gap=float(gap[k]), turn_deg=turn)


def _inspect(job):
    from panel.neural.exact_bridge import build_panel_mesh
    from panel.universal_mesher import mesh_exposed_skin
    from tools.neural.check_fixed_stability import _cut_spans
    from tools.neural.cocoanet_io import _half_stl

    root, case, scale, bend = job
    start = perf_counter()
    folder = root / f"case_{case}"
    area, chord = (float((folder / n).read_text()) for n in ("reference_area_m2.txt", "mac.txt"))
    x, f = _half_stl(folder / f"design_{case}.stl")
    xcut = x[:, 0].min() + .7 * np.ptp(x[:, 0])
    x[:, 2] -= np.maximum(x[:, 0] - xcut, 0.) * np.tan(np.deg2rad(bend))
    p, g, meta = mesh_exposed_skin(x, f, mesh_scale=scale, half_model=True, return_meta=True)
    m = build_panel_mesh(p, g, ref_area=area, ref_chord=chord)
    raw, wall = Sections(x, f), Sections(p, g)
    # Report scales relative to the default budget, never the current mesh.
    from panel.neural.rans_config import load_rans_mesh_smoothing_config
    from panel.skin_mesh import _measures
    goal = load_rans_mesh_smoothing_config().surface_meshing.base_target_faces
    h = np.sqrt(_measures(x, f)[0].sum() / (goal * np.sqrt(3.) / 4))
    elapsed_before_probe = perf_counter() - start
    sections = []
    for group in m.groups:
        line = group.wake_xyz[group.wake_attachment_nodes]
        sharp = np.ones(len(line)-1, dtype=bool)
        for lo, hi in _cut_spans(group):
            sharp[max(lo-1, 0):hi] = False
        for i, (a, b) in enumerate(zip(line[:-1], line[1:])):
            if min(a[1], b[1]) < 0 or abs(a[1]-b[1]) < 1e-7*h:
                continue
            q = a + .387 * (b-a)
            lengths = (.15*h, .6*h)
            sections.append(dict(group=group.name, sharp=bool(sharp[i]), xyz=q.tolist(),
                                 raw=raw.sample(q, lengths),
                                 wall=wall.sample(q, lengths)))
    return dict(case=case, scale=scale, bend=bend, h=h, setup_s=elapsed_before_probe,
                probe_s=perf_counter()-start-elapsed_before_probe, sections=sections,
                sample_distances=[.15*h, .6*h])


def _run(job):
    try:
        return _inspect(job)
    except Exception as exc:
        _, case, scale, bend = job
        return dict(case=case, scale=scale, bend=bend, error=repr(exc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--case", type=int, nargs="+", required=True)
    p.add_argument("--scales", type=float, nargs="+", default=[1.])
    p.add_argument("--aft-incidence", type=float, nargs="+", default=[0., 1.])
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    jobs = [(a.data, case, scale, angle) for case in a.case for scale in a.scales for angle in a.aft_incidence]
    with ProcessPoolExecutor(a.workers) as pool:
        out = list(pool.map(_run, jobs))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    passed = sum("error" not in r for r in out)
    print(f"Raw wake sections: {passed}/{len(jobs)} cases inspected")
