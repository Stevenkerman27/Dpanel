"""Conforming elliptic fuselage and wing, with two moving root curves."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from panel.automatic_wake import candidate_mesh, fixed_candidate_loads
from panel.implicit_wall import implicit_wall_xyz
from panel.p1_lifting_g2 import solve_multi


def exterior(width, n, *, continuous_root=False, height=0., thickness=.08,
             sweep=0., offset=0.):
    """Half-width is the only variable. No buried faces or internal sections."""
    t = np.arange(2*n)*np.pi/n
    x = .5*np.cos(t)+offset
    z = thickness*np.sin(t)*np.sqrt(1-np.cos(t))+height
    rad = np.hypot(x, z/.24)
    theta = np.unwrap(np.arctan2(z/.24, x))
    root = np.column_stack((x, width*np.sqrt(1-rad**2), z))
    tip = root.copy()
    tip[:, 1] = 2.
    tip[:, 0] += sweep * (2.-width)
    rings = [(1-s)*tip+s*root for s in np.linspace(0., 1., n+1)]
    # Blend the junction into the ellipsoid's centre plane in polar coordinates.
    for s in np.linspace(0., 1., n//2+1)[1:]:
        angle = theta*(1-s)+t*s
        phi = np.arcsin(rad)*(1-s)+np.pi/2*s
        rings.append(np.column_stack((np.cos(angle)*np.sin(phi),
                                      width*np.cos(phi), .24*np.sin(angle)*np.sin(phi))))
    rings[-1][:, 1] = 0.
    rings += [row*[1., -1., 1.] for row in rings[-2::-1]]
    xyz = np.vstack([*rings, [0., 2., 0.], [0., -2., 0.]])
    xyz[:, 0] += .5
    rows = np.arange(len(xyz)-2).reshape(len(rings), -1)
    a, d = rows[:-1].flatten(), rows[1:].flatten()
    b, c = np.roll(rows, -1, axis=1)[:-1].flatten(), np.roll(rows, -1, axis=1)[1:].flatten()
    # Reverse the diagonal below the chord so an unloaded symmetric
    # section has no spurious lift from the triangulation.
    lower = a % (2*n) >= n
    faces = [np.column_stack((a,b,c)), np.column_stack((a,c,d))]
    faces[0][lower] = np.column_stack((a,b,d))[lower]
    faces[1][lower] = np.column_stack((b,c,d))[lower]
    for i, row in enumerate((rows[0][::-1], rows[-1])):
        faces.append(np.column_stack((row, np.roll(row, -1), np.full(len(row), len(xyz)-2+i))))
    from panel.p1_symmetry import mirror_faces
    mesh = candidate_mesh(xyz, mirror_faces(xyz, np.vstack(faces)), reference_area=4., reference_chord=1.,
                          continuous_root=continuous_root, symmetry=True)
    return mesh, rows


def shape(mesh, rows, width, n):
    # Pinned profile stations: the ellipsoid determines y at fixed (x,z).
    ids = rows[n:-n].flatten()
    ids = ids[mesh.xyz[ids, 1] != 0.]
    x = width.new_tensor(mesh.xyz)
    def body(p):
        return (p[:, 0]-.5)**2+(p[:, 1]/width)**2+(p[:, 2]/.24)**2-1
    motion = implicit_wall_xyz(mesh.xyz, [(ids, body), (ids, lambda p: p[:, 0]-x[ids, 0]),
                                          (ids, lambda p: p[:, 2]-x[ids, 2])])
    delta = motion-x
    for side in (rows, rows[::-1]):
        for j in range(1, n):
            delta = delta.index_add(0, torch.tensor(side[j]), j/n*delta[side[n]])
    return x+delta


def check(n, width=.32, alpha=4., step=2e-5, *, continuous_root=False):
    mesh, rows = exterior(width, n, continuous_root=continuous_root)
    q = torch.tensor(width, dtype=torch.float64, requires_grad=True)
    loads, _ = fixed_candidate_loads(mesh, shape(mesh, rows, q, n), alpha)
    grad, = torch.autograd.grad(loads, q, torch.eye(2, dtype=q.dtype), is_grads_batched=True)
    states = [solve_multi(exterior(width+s*step, n, continuous_root=continuous_root)[0], alpha)
              for s in (-1, 1)]
    fd = np.array([(states[1][k]-states[0][k])/(2*step) for k in ("CL", "CD_pressure")])
    return dict(n=n, panels=len(mesh.faces), sheets=len(mesh.groups), loads=loads.tolist(),
                gradient=grad.tolist(), finite_difference=fd.tolist(),
                error_max=float(np.max(abs(grad.numpy()-fd))),
                kutta_rms=max(s["pressure_kutta_rms"] for s in states))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["width"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = [check(n, continuous_root=option) for n in (4, 6, 8) for option in (False, None)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for row in results:
        print(row["panels"], row["sheets"], row["error_max"], row["kutta_rms"])
