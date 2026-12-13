"""Compare the full vortex rings and their algebraic sum on one curved wake."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from panel.p1_filament_free_wake import filament_velocity, structured_wake, wake_ring_segments
from panel.p1_lifting_g1 import make_wing
from panel.p1_lifting_g2 import combine_wings


def full_rings(group, gamma, subdivisions):
    grid = structured_wake(group)
    xyz = group.wake_xyz[grid]
    nodal = (group.gamma_hat @ gamma)[grid[0]]
    rings, strengths = [], []
    for j in range(len(nodal)-1):
        for q in range(subdivisions):
            t = q / subdivisions
            dx = xyz[:, j+1]-xyz[:, j]
            a, b = xyz[:, j]+t*dx, xyz[:, j]+((q+1)/subdivisions)*dx
            rings.extend(np.stack((a[:-1], a[1:], b[1:], b[:-1]), axis=1))
            strengths.extend(np.full(len(a)-1, -nodal[j]-(t+.5/subdivisions)*(nodal[j+1]-nodal[j])))
    rings = np.array(rings)
    return rings.reshape(-1, 3), np.roll(rings, -1, axis=1).reshape(-1, 3), np.repeat(strengths, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["curved"], default="curved")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    group, = combine_wings([make_wing(chord_panels=4, span_panels=32, wake_panels=8)]).groups
    x = group.wake_xyz.copy()
    x[:, 2] += .1 * np.sin(x[:, 1]) * np.log(x[:, 0])
    group = replace(group, wake_xyz=x)
    points = x[group.wake_faces].mean(axis=1)
    gamma = np.sin(2*np.pi*np.linspace(0., 1., 33)[1:-1])
    timings, velocities, segments = {}, {}, {}
    for fn in (full_rings, wake_ring_segments):
        samples = []
        for i in range(6):
            start = perf_counter()
            a, b, strength = fn(group, gamma, 2)
            velocity = filament_velocity(points, a, b, strength, .05)
            if i:
                samples.append(perf_counter()-start)
        timings[fn.__name__] = float(np.median(samples))
        velocities[fn.__name__] = velocity
        segments[fn.__name__] = len(a)
    error = float(np.max(abs(velocities["full_rings"] - velocities["wake_ring_segments"])))
    if error > 1e-12:
        raise RuntimeError(f"Same-core ring reduction changed velocity by {error}")
    report = dict(case=args.case, targets=len(points), segments=segments, median_seconds=timings,
                  repeats=5, max_velocity_difference=error)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
