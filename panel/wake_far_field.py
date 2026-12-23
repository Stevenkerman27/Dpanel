"""Open wake boundary and common engineering step statistics."""
from dataclasses import replace
import numpy as np

EXTENSION = 24.


def rows(g):
    """Material indices for a rectangular extrusion (TE may be permuted)."""
    n = len(g.wake_attachment_nodes)
    grid = np.arange(len(g.wake_xyz)).reshape(-1, n)
    if g.material_station is not None:
        grid[0] = g.wake_attachment_nodes
    return grid


def outlet(g):
    """Oriented downstream boundary, including clipped horizontal CAD sheets."""
    n = len(g.wake_attachment_nodes)
    f = g.wake_faces
    if (len(g.wake_xyz)%n == 0 and len(f)==2*(len(g.wake_xyz)//n-1)*(n-1)
            and np.array_equal(np.sort(g.wake_attachment_nodes),np.arange(n))):
        last = rows(g)[-1]
        return np.column_stack((last[:-1],last[1:])), True
    edges = f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    _, idx, count = np.unique(np.sort(edges,axis=1), axis=0, return_index=True, return_counts=True)
    boundary = edges[idx[count==1]]
    x = g.wake_xyz[:,0]
    return boundary[np.isclose(x[boundary], x[f].max(), atol=1e-9*g.chord, rtol=0).all(axis=1)], False


def stations(g):
    edges, structured = outlet(g)
    if not structured:
        x = g.wake_xyz[:,0]
        return np.maximum(x-x[g.wake_attachment_nodes].min(),0.), np.unique(edges)
    grid = rows(g)
    s = np.zeros(len(g.wake_xyz))
    s[grid[1:]] = np.cumsum(np.linalg.norm(np.diff(g.wake_xyz[grid], axis=0), axis=2), axis=0)
    return s, grid[-1]


def wall_extension(mesh, alpha_deg):
    """W-only strip. Keep the original mesh for material transport and contact."""
    t = np.radians(alpha_deg)
    shift = EXTENSION*getattr(mesh, "numerical_chord", mesh.reference_chord)*np.array([np.cos(t), 0., np.sin(t)])
    groups = []
    for g in mesh.groups:
        edges, _ = outlet(g)
        last, inv = np.unique(edges, return_inverse=True)
        a,d = edges.T
        b,c = len(g.wake_xyz)+inv.reshape(-1,2).T
        strip = np.column_stack((a,b,c,a,c,d)).reshape(-1,3)
        groups.append(replace(g, wake_xyz=np.vstack((g.wake_xyz, g.wake_xyz[last]+shift)),
                              wake_faces=np.vstack((g.wake_faces, strip)),
                              gamma_hat=np.vstack((g.gamma_hat, g.gamma_hat[last]))))
    return replace(mesh, groups=tuple(groups))


def mobile_step(global_factor, severe_fraction, threshold):
    return global_factor >= threshold and severe_fraction <= .25


def residual(g, delta, chord):
    """Area-lumped RMS on active nodes (exclude anchors and unused nodes)."""
    f = g.wake_faces
    a,b,c = g.wake_xyz[f].transpose(1,0,2)
    area = np.linalg.norm(np.cross(b-a,c-a), axis=1)
    w = np.bincount(f.ravel(), weights=area.repeat(3), minlength=len(delta))
    w[g.wake_attachment_nodes] = 0.
    return float(np.sqrt(w @ np.sum(delta**2, axis=1)/w.sum())/chord)


