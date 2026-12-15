"""Steady free-wake relaxation for coupled continuous-P1 lifting surfaces.

This is an *aerodynamic equilibrium* iteration, not an unsteady wake model:
(1) solve all wall P1 potentials and distinct wake Gamma vectors on current
    wake triangles, including TE jumps and a genuine Kutta selection;
(2) compute the two-sided-average total velocity along each wake, using the
    same analytical P1 double-layer potential as the wall solve;
(3) integrate dy/dx=Vy/Vx, dz/dx=Vz/Vx along fixed wake material columns;
(4) relax the wake geometry while retaining the original material Gamma hats.

No time stepping, no Kelvin-history shedding, no VLM substitution.

The numerical +normal/-normal velocity probes are a *principal-value
regularization* for a discrete doublet sheet, not a physical vortex core or
viscous diffusion model. Report sensitivity to probe offset when interpreting
roll-up and far wake. The wall equation uses the Galerkin weak form.
"""
from __future__ import annotations

from .wake_far_field import mobile_step, residual, stations, wall_extension
from dataclasses import dataclass, replace
import time

import numpy as np

from .p1_closed_body import Mesh, influence_block
from .p1_lifting_g2 import (MultiLiftingMesh, LiftingGroup, _mesh,
                            solve_multi)


@dataclass(frozen=True)
class WakeMaterial:
    """Frozen triangulation, original material coordinate and convection paths."""
    group: str
    used: np.ndarray
    roots: np.ndarray
    order: np.ndarray
    predecessor: np.ndarray
    reference_xyz: np.ndarray
    panel_area: np.ndarray
    attachments: object = None
    streamwise_integral: object = None


@dataclass(frozen=True)
class MaterialLineIntegral:
    """Sparse nodal integration weights without a dense node-by-node array."""
    rows: np.ndarray
    columns: np.ndarray
    weights: np.ndarray
    nodes: int

    def __matmul__(self, values):
        values=np.asarray(values,float)
        out=np.zeros((self.nodes,)+values.shape[1:])
        weight=self.weights.reshape((-1,)+(1,)*(values.ndim-1))
        np.add.at(out,self.rows,weight*values[self.columns])
        return out


def _wake_mesh(g: LiftingGroup) -> Mesh:
    """Use exactly the same analytic P1 triangle potential as the G1/G2 wall."""
    x=np.asarray(g.wake_xyz,dtype=float)
    f=np.asarray(g.wake_faces,dtype=np.int64)
    tri=x[f]
    av=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);a2=np.linalg.norm(av,axis=1)
    if np.any(a2<=1e-14):
        raise ValueError(f'{g.name}: zero-area or folded wake triangle')
    normal=av/a2[:,None]
    g1=np.cross(tri[:,2]-tri[:,0],normal)/a2[:,None]
    g2=np.cross(normal,tri[:,1]-tri[:,0])/a2[:,None]
    grad=np.stack((-g1-g2,g1,g2),axis=1)
    return Mesh(x,f,np.arange(len(x)),tri,tri.mean(axis=1),normal,a2/2,grad,
                dict(diameter=float(np.linalg.norm(np.ptp(x,axis=0)))))


def prepare_wake_material(g: LiftingGroup, *, streamwise=False) -> WakeMaterial:
    """Find upstream wake-node predecessors by ORIGINAL connectivity/material y.

    Graph roots are integration diagnostics, distinct from declared attachments.
    B3 optionally caches line integrals on the frozen (x, material-y) mesh.
    """
    x=np.asarray(g.wake_xyz,float);f=np.asarray(g.wake_faces,int)
    if x.ndim!=2 or x.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3:
        raise ValueError(f'{g.name}: invalid wake geometry')
    if not np.isfinite(x).all() or not np.isfinite(g.gamma_hat).all():
        raise ValueError(f'{g.name}: nonfinite wake/material data')
    used=np.unique(f)
    if f.min()<0 or f.max()>=len(x):
        raise ValueError(f'{g.name}: wake face index out of bounds')
    adj={int(i):set() for i in used}
    for a,b,c in f:
        for i,j in ((a,b),(b,c),(c,a)):
            adj[int(i)].add(int(j));adj[int(j)].add(int(i))
    ref=x.copy();dx=max(float(np.ptp(x[used,0])),1.)
    station = ref[:, 1] if g.material_station is None else g.material_station
    tol=2e-11*dx
    pred=np.full(len(x),-1,int)
    for j in used:
        # Same frozen original material-y preferred. The original wake's
        # material label must NOT be recomputed from its deformed global y.
        upstream=[i for i in adj[int(j)] if ref[i,0]<ref[j,0]-tol]
        if upstream:
            pred[j]=min(upstream,key=lambda i:(abs(station[j]-station[i]),
                                              ref[j,0]-ref[i,0]))
    roots=used[pred[used]<0]
    if not len(roots):
        raise ValueError(f'{g.name}: no attached upstream wake vertices')
    # A legitimate wake must have at least one far-downstream vertex.
    if not np.any(pred[used]>=0):
        raise ValueError(f'{g.name}: no streamwise wake path')
    # Reachability: predecessor chain of every convected vertex reaches a root.
    for j in used:
        k=int(j)
        for _ in range(len(used)+1):
            if pred[k]<0:break
            k=int(pred[k])
        else:
            raise ValueError(f'{g.name}: cyclic or invalid wake predecessor path')
    declared=getattr(g,"wake_attachment_nodes",None)
    if declared is None:
        # Compatibility for hand-built legacy groups; combine_wings supplies
        # explicit declared TE-node correspondence on production paths.
        attachments=roots.copy()
    else:
        attachments=np.asarray(declared,int).reshape(-1)
        if len(np.unique(attachments)) != len(attachments) or not np.isin(attachments,used).all():
            raise ValueError(f"{g.name}: invalid declared wake attachment node map")
    integral=_material_line_integrals(g) if streamwise else None
    return WakeMaterial(g.name,used,roots,used[np.argsort(ref[used,0])],pred,
                        ref,np.linalg.norm(np.cross(ref[f[:,1]]-ref[f[:,0]],
                                                    ref[f[:,2]]-ref[f[:,0]]),axis=1)/2,
                        attachments,integral)


def _material_line_integrals(g):
    """Exact P1 integrals along constant reference-y rays, not mesh edges."""
    xyz=np.asarray(g.wake_xyz,float)
    if g.material_station is not None:
        xyz=xyz.copy()
        xyz[:,1]=g.material_station
    faces=np.asarray(g.wake_faces,int)
    tri=xyz[faces]
    area_xy=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2]
    scale=max(float(np.ptp(xyz[np.unique(faces),0])),1.)
    tol=2e-11*scale
    if np.any(np.abs(area_xy) <= 1e-14*scale**2):
        raise ValueError(f'{g.name}: B3 material coordinates require nondegenerate (x,y) triangles')
    # Use local differences so horizontal edges have exactly zero x coefficient.
    slope=(tri[:,[1,2,0],1]-tri[:,[2,0,1],1])/area_xy[:,None]
    y_gradient=(tri[:,[2,0,1],0]-tri[:,[1,2,0],0])/area_xy[:,None]
    rows=[];columns=[];values=[]
    for node in np.unique(faces):
        intercept=y_gradient*(xyz[node,1]-tri[:,0,1])[:,None]+np.array([1.,0.,0.])
        nonzero=np.abs(slope)>1e-13/scale
        cross=tri[:,0,0,None]+np.divide(-intercept,slope,out=np.zeros_like(slope),where=nonzero)
        lower=np.max(np.where(nonzero & (slope>0),cross,-np.inf),axis=1)
        upper=np.min(np.where(nonzero & (slope<0),cross,np.inf),axis=1)
        upper=np.minimum(upper,xyz[node,0])
        valid=(upper-lower>tol)&~np.any(~nonzero & (intercept < -1e-10),axis=1)
        ids=np.flatnonzero(valid)
        if not len(ids):
            continue
        knots=np.sort(np.concatenate((lower[ids],upper[ids])))
        knots=knots[np.r_[True,np.diff(knots)>tol]]
        mid=(knots[1:]+knots[:-1])/2
        length=np.diff(knots)
        cover=(mid[:,None]>=lower[ids][None]-tol)&(mid[:,None]<=upper[ids][None]+tol)
        if abs(knots[-1]-xyz[node,0])>tol:
            # The node itself is a new upstream entry; an earlier disjoint
            # interval must not supply its displacement.
            continue
        # A nonconvex TE can intersect the ray more than once. Start at the
        # upstream boundary of the connected interval containing this node.
        gaps=np.flatnonzero(~cover.any(axis=1))
        first=int(gaps[-1]+1) if len(gaps) else 0
        cover=cover[first:];mid=mid[first:];length=length[first:]
        # A ray on a shared triangle edge is integrated once, never twice.
        chosen=ids[np.argmax(cover,axis=1)]
        weights=(slope[chosen]*(mid-tri[chosen,0,0])[:,None]+intercept[chosen])*length[:,None]
        rows.extend(np.full(weights.size,int(node)))
        columns.extend(faces[chosen].ravel())
        values.extend(weights.ravel())
    return MaterialLineIntegral(np.asarray(rows,int),np.asarray(columns,int),
                                np.asarray(values,float),len(xyz))


def wake_material_graph_audit(material: WakeMaterial) -> dict:
    """Audit predecessor links and rooted paths without changing the graph.

    Reports direct topological edge lengths separately from cumulative path
    arclength. A long direct link is not silently reclassified as a boundary:
    the audit preserves its node IDs, coordinates, path tail and x-monotonicity
    evidence so the mesh/graph construction can be corrected at its source.
    """
    xyz = np.asarray(material.reference_xyz, float)
    used = np.asarray(material.used, int)
    pred = np.asarray(material.predecessor, int)
    valid = used[pred[used] >= 0]
    direct = np.linalg.norm(xyz[valid] - xyz[pred[valid]], axis=1)
    positive = direct[direct > 0.]
    median = float(np.median(positive)) if len(positive) else 0.
    order = np.argsort(direct)[::-1] if len(direct) else np.empty(0, int)
    longest = []
    for index in order[:20]:
        node = int(valid[index])
        parent = int(pred[node])
        longest.append(dict(node=node, predecessor=parent,
                            length=float(direct[index]),
                            dx=float(xyz[node, 0]-xyz[parent, 0]),
                            dy=float(xyz[node, 1]-xyz[parent, 1]),
                            dz=float(xyz[node, 2]-xyz[parent, 2]),
                            node_xyz=xyz[node].tolist(),
                            predecessor_xyz=xyz[parent].tolist(),
                            ratio_to_median=(float(direct[index]/median) if median else None)))
    path_records = []
    cycle_nodes = []
    nonmonotone_edges = {}
    max_path_length = -1.
    max_path = []
    for start in used:
        node = int(start)
        seen = {}
        chain = []
        length = 0.
        while node >= 0:
            if node in seen:
                cycle_nodes.append(dict(start=int(start), cycle=chain[seen[node]:] + [node]))
                break
            seen[node] = len(chain)
            chain.append(node)
            parent = int(pred[node])
            if parent < 0:
                break
            dx = float(xyz[node, 0]-xyz[parent, 0])
            if dx <= 0.:
                nonmonotone_edges[(node, parent)] = dict(node=node, predecessor=parent, dx=dx)
            length += float(np.linalg.norm(xyz[node]-xyz[parent]))
            node = parent
        else:
            pass
        if node >= 0 and int(pred[node]) >= 0 and node in seen:
            continue
        if length > max_path_length:
            max_path_length, max_path = length, chain
    bins = np.array([0., .5, 1., 2., 4., 8., 16., 32., 64., np.inf])
    hist, _ = np.histogram(direct, bins=bins)
    return dict(
        used_nodes=int(len(used)), predecessor_edges=int(len(valid)),
        root_nodes=int(np.count_nonzero(pred[used] < 0)),
        direct_link_median=float(median),
        direct_link_max=float(direct.max()) if len(direct) else 0.,
        direct_link_p95=float(np.percentile(direct, 95)) if len(direct) else 0.,
        direct_link_histogram=[dict(lower=float(a), upper=(None if not np.isfinite(b) else float(b)),
                                    count=int(n)) for a, b, n in zip(bins[:-1], bins[1:], hist)],
        longest_direct_links=longest,
        max_root_to_tail_path_length=float(max_path_length),
        max_root_to_tail_path_nodes=[int(v) for v in max_path],
        max_path_root_xyz=(xyz[max_path[-1]].tolist() if max_path else None),
        max_path_tail_xyz=(xyz[max_path[0]].tolist() if max_path else None),
        predecessor_cycle_count=int(len(cycle_nodes)),
        predecessor_cycles=cycle_nodes[:20],
        nonmonotone_x_edge_count=int(len(nonmonotone_edges)),
        nonmonotone_x_edges=list(nonmonotone_edges.values())[:20],
        chain_x_span=(float(xyz[max_path[0], 0]-xyz[max_path[-1], 0])
                      if max_path else 0.),
        path_to_x_span_ratio=(float(max_path_length /
            max(abs(xyz[max_path[0], 0]-xyz[max_path[-1], 0]), 1e-30))
            if max_path else None),
    )


def _shortest_edges(mesh: Mesh) -> np.ndarray:
    """Shortest triangle edge per face; the length scale that bounds a near-sheet probe."""
    p=mesh.triangles
    return np.minimum(np.minimum(np.linalg.norm(p[:,1]-p[:,0],axis=1),
                                  np.linalg.norm(p[:,2]-p[:,1],axis=1)),
                      np.linalg.norm(p[:,0]-p[:,2],axis=1))


def _aspect_ratio(mesh: Mesh) -> np.ndarray:
    p=mesh.triangles
    e=np.column_stack((np.linalg.norm(p[:,1]-p[:,0],axis=1),
                       np.linalg.norm(p[:,2]-p[:,1],axis=1),
                       np.linalg.norm(p[:,0]-p[:,2],axis=1)))
    return e.max(axis=1)/e.min(axis=1)


def _symmetric_evaluate(points, evaluate_fn, chord):
    """Evaluate a y-symmetric vector field on unique y>=0 points and mirror."""
    pts = np.asarray(points, float)
    if not len(pts):
        return np.empty_like(pts)
    tol = 1e-10 * max(float(chord), 1.0)
    sign = np.where(pts[:, 1] < -tol, -1.0, 1.0)
    folded = pts.copy()
    folded[:, 1] = np.where(sign < 0, -pts[:, 1], pts[:, 1])
    key = np.round(folded / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    if len(first) < len(pts) and np.max(np.abs(folded - folded[first[inv]])) <= 2.0 * tol:
        val = np.asarray(evaluate_fn(folded[first]), float)[inv]
        val[:, 1] *= sign
        return val
    return evaluate_fn(pts)


def _potentials_at(mesh, result, targets, *, block=20, cached_wall=None,
                   cached_source=None, backend='numpy', device='cpu', return_tensor=False):
    """Total uniform + all P1 wall + ALL P1 wake potential at off-sheet points."""
    is_tensor = hasattr(targets, "detach") and hasattr(targets, "device")
    if is_tensor:
        points = targets
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError('Off-surface targets must be (N,3)')
    else:
        points = np.asarray(targets, float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError('Off-surface targets must be (N,3)')
    wall=_mesh(mesh) if cached_wall is None else cached_wall
    theta=np.deg2rad(result['alpha_deg'])
    U=np.array([np.cos(theta),0.,np.sin(theta)])
    mu_faces=np.asarray(result['mu'])[mesh.dof_face]
    gamma=np.asarray(result['gamma'])
    slices=[];n0=0
    for g in mesh.groups:
        ng=g.gamma_hat.shape[1]
        gm=_wake_mesh(g)
        gf=g.gamma_hat[g.wake_faces]@gamma[n0:n0+ng]
        slices.append((gm,gf));n0+=ng
    if backend == 'torch':
        import torch
        from .p1_batched_influence import source_invariants, block_rows
        with torch.inference_mode():
            if cached_source is not None and not slices:
                source = cached_source
                n_src = int(source["tri"].shape[0])
                strength = mu_faces
            else:
                triangles=np.concatenate([wall.triangles]+[gm.triangles for gm,_ in slices])
                strength=np.concatenate([mu_faces]+[gf for _,gf in slices])
                source=source_invariants(triangles,device=device)
                n_src = len(triangles)
            density=torch.as_tensor(strength,dtype=torch.float64,device=device)
            pts_t = (points.to(dtype=torch.float64, device=device) if is_tensor
                     else torch.as_tensor(points, dtype=torch.float64, device=device))
            U_t = torch.as_tensor(U, dtype=torch.float64, device=device)
            out_t = pts_t @ U_t
            from .p1_triton_kernels import triton_available, triton_doublet_potential
            if triton_available(device):
                out_t = out_t + triton_doublet_potential(source, pts_t, density)
                if return_tensor:
                    return out_t
                return out_t.detach().cpu().numpy()
            bad = torch.zeros(2, dtype=torch.bool, device=device)
            src_block = 256
            tgt_block = block
            if str(device).startswith("cuda"):
                dev_idx = torch.device(device).index or 0
                vram = int(torch.cuda.get_device_properties(dev_idx).total_memory)
                if vram >= 24 * (1024 ** 3):
                    src_block = 512
                    tgt_block = max(block, 4096)
                elif vram >= 12 * (1024 ** 3):
                    src_block = 512
            src_slices = [slice(s, min(s + src_block, n_src)) for s in range(0, n_src, src_block)]
            for st in range(0, len(pts_t), tgt_block):
                ed = min(st + tgt_block, len(pts_t))
                p = pts_t[st:ed]
                total = torch.zeros(ed - st, dtype=torch.float64, device=device)
                for sl in src_slices:
                    rows = block_rows(p, source, sl, torch=torch, bad_flags=bad)
                    total += torch.einsum('bsa,sa->b', rows, density[sl])
                out_t[st:ed] += total
            flags = bad.cpu().tolist()
            if flags[0]:
                raise ValueError("Source vertex coincides with a target point")
            if flags[1]:
                raise FloatingPointError("Near-singular edge geometry")
            if return_tensor:
                return out_t
            return out_t.detach().cpu().numpy()
    if backend != 'numpy' or device != 'cpu':
        raise ValueError('Potential backend must be numpy/cpu or torch on an explicit device')
    if is_tensor:
        points = points.detach().cpu().numpy()
    values = points @ U
    for st in range(0,len(points),block):
        ed=min(st+block,len(points));p=points[st:ed]
        _,_,D=influence_block(p,wall)
        values[st:ed]+=np.einsum('bfa,fa->b',D,mu_faces,optimize=True)
        for wake,gf in slices:
            _,_,D=influence_block(p,wake)
            values[st:ed]+=np.einsum('bfa,fa->b',D,gf,optimize=True)
    return values


def _probe_segment_crosses_triangle(start, end, tri):
    edge1=tri[1]-tri[0]; edge2=tri[2]-tri[0]; direction=end-start
    cross=np.cross(direction,edge2)
    determinant=float(np.dot(edge1,cross))
    scale=np.linalg.norm(edge1)*np.linalg.norm(edge2)*np.linalg.norm(direction)
    if abs(determinant)<=32*np.finfo(float).eps*scale:
        return False
    offset=start-tri[0]
    u=float(np.dot(offset,cross)/determinant)
    other=np.cross(offset,edge1)
    v=float(np.dot(direction,other)/determinant)
    t=float(np.dot(edge2,other)/determinant)
    return bool(u>=-1e-10 and v>=-1e-10 and u+v<=1+1e-10
                and -1e-10<=t<=1+1e-10)


def _safe_probe_scales(centers, normals, heights, steps, triangles, own_faces,
                       reference_chord, max_halvings=16):
    """Shrink stencils that cross another sheet or wall triangle."""
    heights=np.asarray(heights,float).copy()
    steps=np.asarray(steps,float).copy()
    low=triangles.min(axis=1); high=triangles.max(axis=1)
    halvings=np.zeros(len(centers),dtype=int)
    tol=1e-10*reference_chord
    eye=np.eye(3)
    for face,center in enumerate(centers):
        for attempt in range(max_halvings+1):
            h=heights[face]; step=steps[face]
            extent=h*np.abs(normals[face])+step
            candidates=np.flatnonzero(np.all(low<=center+extent+tol,axis=1)
                                       & np.all(high>=center-extent-tol,axis=1))
            candidates=candidates[candidates!=own_faces[face]]
            blocked=False
            for side in (-1.,1.):
                probe=center+side*h*normals[face]
                segments=[(center,probe)]
                segments.extend((probe-step*axis,probe+step*axis) for axis in eye)
                for start,end in segments:
                    segment_candidates=candidates[
                        np.all(low[candidates]<=np.maximum(start,end)+tol,axis=1)
                        & np.all(high[candidates]>=np.minimum(start,end)-tol,axis=1)]
                    for index in segment_candidates:
                        if _probe_segment_crosses_triangle(start,end,triangles[index]):
                            blocked=True
                            break
                    if blocked:
                        break
                if blocked:
                    break
            if not blocked:
                break
            if attempt==max_halvings:
                raise ValueError(f'wake face {face}: probe intersects another surface after {max_halvings} halvings')
            heights[face]*=.5
            steps[face]*=.5
            halvings[face]+=1
    return heights,steps,halvings


def mean_wake_velocity(mesh: MultiLiftingMesh, state, *,
                       probe_fraction=0.055, step_fraction=0.009,
                       probe_floor_fraction=0.0, block=24,
                       potential_backend='numpy', device='cpu', extrapolate=False, core_radius=None, diffusion=0.,
                       disks=(), disk_inflows=None):
    """PV approximate velocity at EVERY wake-face centroid from both sheet sides.

    Evaluate the complete P1 potential on each side of each sheet then take
    centered spatial gradients separately, before averaging the two traces.
    This includes the freestream, wall-induced, all wake-induced and self
    (principal-value) contributions. No artificial omission of self-wake.
    """
    if not (0<step_fraction<probe_fraction/3<0.15):
        raise ValueError('Require positive gradient step << wake-side probe height')
    wall=_mesh(mesh)
    output={};summary={}
    wake_meshes = [_wake_mesh(g) for g in mesh.groups]
    triangles=np.concatenate([wall.triangles]+[wm.triangles for wm in wake_meshes])
    field = None
    batched_vavg = None
    if core_radius is not None:
        from .p1_regularized_sheet_velocity_torch import TorchRegularizedP1SheetField
        from .p1_regularized_sheet_velocity import _triangle_geometry
        parts = [(mesh.xyz, mesh.faces, state["mu"][mesh.dof_face])]
        start = 0
        for group in mesh.groups:
            stop = start + group.gamma_hat.shape[1]
            values = group.gamma_hat[group.wake_faces] @ state["gamma"][start:stop]
            parts.append((group.wake_xyz, group.wake_faces, values))
            start = stop
        theta = np.radians(state["alpha_deg"])
        field = TorchRegularizedP1SheetField(parts, diffusion=diffusion,
            stations=[None]+[stations(g) for g in mesh.groups], core_radius=core_radius*mesh.reference_chord,
            freestream=(np.cos(theta), 0., np.sin(theta)), quadrature_order=6, device=device)
        all_centers = np.concatenate([wm.centers for wm in wake_meshes]) if wake_meshes else np.empty((0, 3))
        if mesh.symmetry:
            all_v = _symmetric_evaluate(
                all_centers, lambda p: field.velocity(p, chunk=256), mesh.reference_chord)
        else:
            all_v = field.velocity(all_centers, chunk=256)
        splits = np.cumsum([len(wm.centers) for wm in wake_meshes])[:-1]
        batched_vavg = dict(zip((g.name for g in mesh.groups), np.split(all_v, splits)))
    from .actuator_disk import coerce_disks, disk_exterior_velocity
    disk_tuple = coerce_disks(disks)
    disk_v_by_group = None
    if disk_tuple and wake_meshes:
        import torch
        theta_d = np.radians(state["alpha_deg"])
        U_d = torch.tensor([np.cos(theta_d), 0., np.sin(theta_d)], dtype=torch.float64, device=device)
        all_c = np.concatenate([wm.centers for wm in wake_meshes])
        def _eval_disk_c(p):
            return disk_exterior_velocity(
                mesh, disk_tuple, U_d, p, symmetry=bool(mesh.symmetry),
                inflows=disk_inflows, device=device,
            ).detach().cpu().numpy()
        if mesh.symmetry:
            all_vd = _symmetric_evaluate(all_c, _eval_disk_c, mesh.reference_chord)
        else:
            all_vd = _eval_disk_c(all_c)
        splits_d = np.cumsum([len(wm.centers) for wm in wake_meshes])[:-1]
        disk_v_by_group = dict(zip((g.name for g in mesh.groups), np.split(all_vd, splits_d)))
    wake_start=len(wall.triangles)
    for g, wm in zip(mesh.groups, wake_meshes):
        length=np.sqrt(wm.areas)
        h=probe_fraction*length
        shortest=_shortest_edges(wm)
        if probe_floor_fraction>0:
            # On a strongly anisotropic wake sheet sqrt(area) is set by the long
            # edge, so a probe scaled only by it sits inside the face's own near
            # field. Floor the height by the short edge instead.
            h=np.maximum(h,probe_floor_fraction*shortest)
        step=step_fraction*length
        requested_h=h.copy()
        if field is not None:
            vavg = batched_vavg[g.name]
            if disk_v_by_group is not None:
                vavg = vavg + disk_v_by_group[g.name]
            jump = _triangle_geometry(*parts[len(output)+1])[-1]
            gradients = np.stack((vavg-jump/2, vavg+jump/2), axis=1)
            halvings = np.zeros(len(h), int)
        else:
            h,step,halvings=_safe_probe_scales(wm.centers,wm.normals,h,step,triangles,
                                               wake_start+np.arange(len(wm.faces)),
                                               mesh.reference_chord)
            wake_start+=len(wm.faces)
            e=np.eye(3)
            sides = np.array([-1.,1.,-.5,.5] if extrapolate else [-1.,1.])
            centers=wm.centers[:,None,None,:]+(sides[None,:,None,None]
                                   *h[:,None,None,None]*wm.normals[:,None,None,:])
            pts=centers[:,:,:,None,:]+np.array([-1.,1.])[None,None,None,:,None]*step[:,None,None,None,None]*e[None,None,:,None,:]
            # pts shape (face,side,axis,+/- sign,xyz), and pairwise gradient
            f=wm.centers.shape[0]
            v=_potentials_at(mesh,state,pts.reshape(-1,3),block=block,cached_wall=wall,
                             backend=potential_backend,device=device)
            v=v.reshape(f,len(sides),3,2)
            gradients=(v[:,:,:,1]-v[:,:,:,0])/(2*step[:,None,None])
            if extrapolate:
                gradients = 2*gradients[:,2:] - gradients[:,:2]
            if disk_v_by_group is not None:
                gradients = gradients + disk_v_by_group[g.name][:, None, :]
            vavg=gradients.mean(axis=1)
        slip=np.einsum('fi,fi->f',vavg,wm.normals)
        # Pressure continuity on a vortex sheet is a separate *dynamic*
        # condition; kinematic streamline relaxation does not guarantee it.
        cp_difference=np.sum(gradients[:,0]**2,axis=1)-np.sum(gradients[:,1]**2,axis=1)
        if not np.isfinite(vavg).all():
            raise FloatingPointError(f'{g.name}: nonfinite wake velocity')
        output[g.name]=vavg
        # Weight by physical area so that splitting triangles does not
        # increase the influence of a refined patch on this diagnostic.
        def rms(data):
            return float(np.sqrt(np.average(data**2, weights=wm.areas)))
        summary[g.name]=dict(n_panels=len(wm.faces), area=float(wm.areas.sum()),
                area_mean_abs_slip=float(np.average(abs(slip), weights=wm.areas)),
                area_mean_abs_jump=float(np.average(abs(cp_difference), weights=wm.areas)),
                peak_slip_face=int(np.argmax(np.abs(slip))),
                peak_slip_xyz=wm.centers[np.argmax(np.abs(slip))].tolist(),
                area_normal_slip_rms=rms(slip),
                area_cp_jump_rms=rms(cp_difference),
                velocity_max=float(np.linalg.norm(vavg,axis=1).max()),
                velocity_min_x=float(vavg[:,0].min()),
                normal_slip_rms=float(np.sqrt(np.mean((slip/np.linalg.norm(
                    [np.cos(np.deg2rad(state['alpha_deg'])),0,
                     np.sin(np.deg2rad(state['alpha_deg']))]))**2))),
                normal_slip_max=float(np.max(np.abs(slip))),
                wake_cp_jump_rms=float(np.sqrt(np.mean(cp_difference**2))),
                wake_cp_jump_max=float(np.max(np.abs(cp_difference))),
                shortest_edge_median=float(np.median(shortest)),
                aspect_p90=float(np.percentile(_aspect_ratio(wm),90)),
                probe_over_shortest_max=float(np.max(h/shortest)),
                requested_probe_over_shortest_max=float(np.max(requested_h/shortest)),
                probe_adjusted_faces=int(np.count_nonzero(halvings)),
                probe_max_halvings=int(np.max(halvings)))
    return output,summary


def _node_velocities(g, face_velocity):
    w=_wake_mesh(g);nv=len(g.wake_xyz)
    total=np.zeros((nv,3));weight=np.zeros(nv)
    for j,f in enumerate(g.wake_faces):
        total[f]+=w.areas[j]*face_velocity[j]
        weight[f]+=w.areas[j]
    used=weight>0
    total[used]/=weight[used,None]
    return total


class Anderson:
    """Type II on the relaxed map, with scale-relative ridge regularization."""
    def __init__(self, m):
        self.m = m
        self.history = []

    def mix(self, x, y):
        if not self.m:
            return None
        self.history.append((y.ravel(), (y-x).ravel()))
        self.history = self.history[-(self.m+1):]
        if len(self.history) < 2:
            return None
        dy, dr = np.diff(np.array(self.history), axis=0).transpose(1, 2, 0)
        gram = dr.T @ dr
        ridge = max(np.trace(gram)*1e-10, 1e-30)
        coef = np.linalg.solve(gram+ridge*np.eye(len(gram)), dr.T @ self.history[-1][1])
        return y-(dy @ coef).reshape(y.shape)

    def propose(self, mesh, targets, mirror=None):
        current = np.vstack([g.wake_xyz for g in mesh.groups])
        plain = np.vstack(list(targets.values()))
        if mirror is not None:
            plain = .5*(plain+plain[mirror]*[1., -1., 1.])
        mixed = self.mix(current, plain)
        def split(values):
            return dict(zip(targets, np.split(values, np.cumsum([len(t) for t in targets.values()])[:-1])))
        return split(plain), None if mixed is None else split(mixed)


def _edge_target(g, mat, face_velocity, *, min_axial, freeze, arclength=False, release=None):
    """Integrate along the material edge of each extruded triangle.

    Both adjacent faces share one constant P1 streamwise slope. Average
    only these two velocities, without smoothing across streamwise rows.
    """
    f = g.wake_faces
    station = g.material_station
    if station is None:
        raise ValueError("Edge transport requires extruded material stations")
    a, b = f, np.roll(f, -1, axis=1)
    mask = station[a] == station[b]
    if not np.all(mask.sum(1) == 1):
        raise ValueError("Expected one streamwise edge per triangle")
    x = mat.reference_xyz[:, 0]
    i, j = a[mask], b[mask]
    end = np.where(x[i] < x[j], j, i)
    w = _wake_mesh(g).areas
    vel = np.zeros_like(g.wake_xyz)
    np.add.at(vel, end, w[:, None]*face_velocity)
    nodes = np.setdiff1d(mat.used, mat.attachments)
    vel[nodes] /= np.bincount(end, weights=w, minlength=len(x))[nodes, None]
    if release is not None:
        grid, weight = release
        vel[grid[1:]] = vel[grid[1:]]*weight[..., None] + (1.-weight[..., None])*[1., 0., 0.]
    target = mat.reference_xyz.copy()
    blocked = np.zeros(len(x), bool)
    for node in mat.order[np.isin(mat.order, nodes)]:
        parent = mat.predecessor[node]
        if parent < 0 or station[parent] != station[node]:
            raise ValueError("Missing upstream material edge")
        speed = np.linalg.norm(vel[node]) if arclength else vel[node, 0]
        blocked[node] = blocked[parent] or speed < min_axial
        if blocked[node]:
            if not freeze:
                raise ValueError("Reverse flow on a material edge")
            target[node] = g.wake_xyz[node]
        elif arclength:
            length = np.linalg.norm(mat.reference_xyz[node]-mat.reference_xyz[parent])
            target[node] = target[parent]+length*vel[node]/speed
        else:
            target[node, 1:] = (target[parent, 1:] + (x[node]-x[parent])
                                * vel[node, 1:]/vel[node, 0])
    return target, np.flatnonzero(blocked).tolist()


def _normal_target(g, mat, velocity, edge_target, gamma=None):
    """Frozen-velocity linearization of n.v=0, regularized by material motion."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsmr
    w = _wake_mesh(g)
    f = g.wake_faces
    nodes = np.setdiff1d(mat.used, mat.attachments)
    # delta(n.v) = -sum_i (grad N_i . v) (n . delta x_i).
    adv = np.einsum("fij,fj->fi", w.basis_gradients, velocity)
    jac = adv[:, :, None]*w.normals[:, None, 1:]
    columns = 2*f[:, :, None]+np.arange(2)
    matrix = coo_matrix((jac.ravel(), (np.repeat(np.arange(len(f)), 6), columns.ravel())),
                        shape=(len(f), 2*len(g.wake_xyz))).tocsr()
    matrix = matrix[:, (2*nodes[:, None]+np.arange(2)).ravel()]
    slip = np.einsum("ij,ij->i", velocity, w.normals)
    if gamma is not None:
        # At zero offset, pressure continuity is v_mean . grad(Gamma) = 0.
        # Freeze v, differentiate both the surface metric and the tangent basis.
        from scipy.sparse import vstack
        grad = np.einsum("fi,fij->fj", (g.gamma_hat @ gamma)[f], w.basis_gradients)
        jac_p = 2*(adv[:,:,None]*grad[:,None,1:] -
                   np.einsum("fij,fj->fi", w.basis_gradients, grad)[:,:,None]
                   * (slip[:,None]*w.normals[:,1:])[:,None,:])
        pressure = coo_matrix((jac_p.ravel(), (np.repeat(np.arange(len(f)),6),columns.ravel())),
                              shape=(len(f),2*len(g.wake_xyz))).tocsr()
        matrix = vstack([matrix, pressure[:,(2*nodes[:,None]+np.arange(2)).ravel()]])
        slip = np.r_[slip, 2*np.einsum("ij,ij->i", velocity, grad)]
    prior = (edge_target-g.wake_xyz)[nodes, 1:].ravel()
    dx = g.wake_xyz[nodes, 0]-g.wake_xyz[mat.predecessor[nodes], 0]
    correction = lsmr(matrix, slip-matrix@prior, damp=.25/np.median(dx),
                      atol=1e-8, btol=1e-8)[0]
    edge_target[nodes, 1:] += correction.reshape(-1, 2)
    return edge_target


def _one_wake_target(g, mat, vel, *, min_axial=0.08, freeze=False, fixed_span=False):
    """Integrate nodal velocity slopes along frozen material-coordinate rays."""
    current=np.asarray(g.wake_xyz,float)
    original=mat.reference_xyz
    velocity=np.asarray(vel,float).copy()
    if velocity.shape != original.shape or not np.isfinite(velocity).all():
        raise ValueError(f'{g.name}: invalid wake-node velocity field')
    if fixed_span:
        normals=_node_velocities(g,_wake_mesh(g).normals)
        if np.any(np.abs(normals[mat.used,2])<1e-8):
            raise ValueError(f'{g.name}: fixed-span wake requires a single-valued z(x,y) surface')
        velocity[:,2]+=velocity[:,1]*normals[:,1]/np.where(np.abs(normals[:,2])<1e-8,1.,normals[:,2])
        velocity[:,1]=0.
    integral=mat.streamwise_integral
    if integral is None:
        integral=_material_line_integrals(replace(g,wake_xyz=original))
    target=original.copy()
    attachment_mask=np.zeros(len(original),bool)
    attachments=mat.roots if mat.attachments is None else mat.attachments
    attachment_mask[np.asarray(attachments,int)]=True
    stalled=velocity[:,0]<min_axial
    blocked=(integral @ stalled.astype(float)>1e-12)|stalled
    free=np.zeros(len(original),bool);free[mat.used]=True
    free&=~attachment_mask
    frozen=np.flatnonzero(free & blocked)
    if len(frozen) and not freeze:
        raise ValueError(f'{g.name}: wake streamwise marching requires Vx>0; '
                         'reverse flow needs pseudo-time propagation')
    denominator=np.where(stalled,1.,velocity[:,0])
    target[:,1:]+=integral @ (velocity[:,1:]/denominator[:,None])
    target[frozen]=current[frozen]
    target[attachment_mask]=original[attachment_mask]
    return target,frozen.tolist()

def with_wake_xyz(mesh: MultiLiftingMesh, wake_coordinates: dict[str,np.ndarray]):
    """Update wake coordinates ONLY; preserve material gamma_hat, wall, TE and faces."""
    groups=[]
    for g in mesh.groups:
        x=wake_coordinates.get(g.name,g.wake_xyz)
        if x.shape!=g.wake_xyz.shape or not np.isfinite(x).all():
            raise ValueError(f'Invalid {g.name} wake coordinates')
        groups.append(replace(g,wake_xyz=np.asarray(x,float).copy()))
    return replace(mesh,groups=tuple(groups))


def reassemble_wake_only(mesh: MultiLiftingMesh, static):
    """Cache A/J/K/grad/face geometry; replace ONLY wake influence columns W."""
    if static.get('wall_formulation') != 'galerkin':
        raise ValueError("free-wake updates require Galerkin wall operators")
    from .p1_galerkin_wall import assemble_galerkin_multi
    return assemble_galerkin_multi(mesh,order=static['order'],block=static['block'],
                                   target_face_batch=static['target_face_batch'],static=static,
                                   assembly_device=static.get('assembly_device', 'cpu'))


def _aggregate_balance_diagnostics(wakes: dict, cl: float) -> dict:
    """Area-weighted and load-normalized wake balance metrics (diagnostic only)."""
    sheets = list(wakes.values())
    if not sheets:
        return dict(area_normal_slip_rms=0., area_cp_jump_rms=0.,
                    area_mean_abs_slip=0., area_mean_abs_jump=0.,
                    max_group_normal_slip_rms=0., max_group_cp_jump_rms=0.,
                    load_scale=max(1., abs(float(cl))),
                    normalized_slip_rms=0., normalized_cp_jump_rms=0.)
    weights = np.array([max(float(w["area"]), 0.) for w in sheets], dtype=float)
    total_area = float(weights.sum())
    if total_area <= 0.:
        weights = np.ones(len(sheets), dtype=float)
    area_slip = float(np.sqrt(np.average([float(w["area_normal_slip_rms"])**2 for w in sheets], weights=weights)))
    area_jump = float(np.sqrt(np.average([float(w["area_cp_jump_rms"])**2 for w in sheets], weights=weights)))
    abs_slip = float(np.average([float(w["area_mean_abs_slip"]) for w in sheets], weights=weights))
    abs_jump = float(np.average([float(w["area_mean_abs_jump"]) for w in sheets], weights=weights))
    load_scale = max(1., abs(float(cl)))
    return dict(
        area_normal_slip_rms=area_slip,
        area_cp_jump_rms=area_jump,
        area_mean_abs_slip=abs_slip,
        area_mean_abs_jump=abs_jump,
        max_group_normal_slip_rms=max(float(w["normal_slip_rms"]) for w in sheets),
        max_group_cp_jump_rms=max(float(w["wake_cp_jump_rms"]) for w in sheets),
        load_scale=load_scale,
        normalized_slip_rms=area_slip / load_scale,
        normalized_cp_jump_rms=area_jump / load_scale,
    )


def _load_window_span(history: list[dict], window: int) -> dict:
    """Peak-to-peak load variation over the most recent `window` states."""
    count = len(history)
    if count < window:
        return dict(window=window, count=count, ready=False, CL=None, CD_pressure=None, CM_y=None)
    recent = history[-window:]
    return dict(
        window=window,
        count=count,
        ready=True,
        CL=float(np.ptp([h["CL"] for h in recent])),
        CD_pressure=float(np.ptp([h["CD_pressure"] for h in recent])),
        CM_y=float(np.ptp([h["CM_y"] for h in recent])),
    )


def _limit_wake_step(old, target, faces, reference_area, *, cap, max_step_fold_deg=45.):
    """Limit displacements, then shorten only incident moves on unsafe faces."""
    from .p1_coupled_material_wake import clip_step_update
    trial, info = clip_step_update(old, target, np.full(len(old), cap), unit="chord")
    tri = old[faces]
    cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    cosine = np.cos(np.deg2rad(max_step_fold_deg))
    # Cross products are twice the area. Keep 25% of the last and 1% of
    # the original area, without constraining the accumulated rotation.
    minimum = np.maximum(.25*norm, .02*reference_area)
    for count in range(25):
        t = trial[faces]
        new = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
        length = np.linalg.norm(new, axis=1)
        dot = np.einsum("ij,ij->i", new, cross)
        bad = (length < minimum) | (length <= 1e-14) | (dot <= cosine*length*norm)
        if not bad.any():
            requested = np.linalg.norm(target-old, axis=1)
            accepted = np.linalg.norm(trial-old, axis=1)
            factors = np.divide(accepted, requested, out=np.ones_like(accepted), where=requested>0)
            info.update(local_backtracks=count, min_factor=float(factors.min()),
                        accepted_max=float(accepted.max()), accepted_rms=float(np.sqrt(np.mean(accepted**2))),
                        min_cos=float(np.min(dot/(length*norm))),
                        min_area_ratio=float(np.min(length/norm)))
            return trial, info
        nodes = np.unique(faces[bad])
        trial[nodes] = .5*(old[nodes]+trial[nodes])
    # Adjacent faces share nodes: local clipping can move a fold downstream.
    # Reject the entire candidate so all sheets retry at the same reduced scale.
    return None, None


def solve_steady_free_wake(mesh: MultiLiftingMesh, alpha_deg=5., *,
                           kutta='pressure', iterations=6, relaxation=.25,
                           probe_fraction=.055, step_fraction=.009,
                           geometry_tol=2e-3, slip_tol=1e-2, max_nfev=80,
                           wake_velocity_block=24, save_callback=None,
                           min_axial=0.08, frozen_guard=True,
                           probe_floor_fraction=0.0, relax_min_abs_y=0.0,
                           max_step_chord=0.0, slip_gate=0.0,
                           wake_potential_backend='numpy', wake_device=None,
                           orientation_backtracking=True, max_step_fold_deg=45., galerkin_order=3,
                           fixed_span=False, assembly_device='cpu', intersection_guard=False,
                           cp_jump_tol=1e-2, stop_at_equilibrium=False, stop_at_map=False,
                           stop_at_engineering=False, continue_steps=0,
                           load_cl_tol=1e-3, load_cd_tol=1e-4, load_cm_tol=5e-4,
                           load_window=4, min_backtrack_factor=0.125,
                           symmetry=None, transport="nodal", extrapolate=False, anderson_m=4, core_radius=None, diffusion=.04, warm_start=False,
                           initial_alpha=None, bridge_width=None, static_operators=None, solve_device='cpu',
                           disks=()):
    """Return final state, relaxed wake mesh, and complete iteration history.

    Iteration 0 is ALWAYS the original fixed-wake solution; downstream wake
    vertices are then convected in x as a material sheet (y and z drift).
    Gamma is recomputed in the current wake geometry at EVERY iteration.

    Convergence is separated into two explicit layers:
    - Engineering convergence (`engineering_converged`, returned as `converged`):
      inner solve valid, current-step geometry/contacts valid, wake not frozen or
      step-collapsed, unrelaxed map & step below `geometry_tol`, and loads stable
      over the recent `load_window` states (`load_cl_tol`, `load_cd_tol`, `load_cm_tol`).
    - Physical balance (`physical_equilibrium`, `balance_diagnostics`):
      area-weighted and load-normalized normal slip and Cp jump reported purely as
      discretization/physics diagnostics so high-alpha runs are not falsely blocked
      by an irreducible coarse-mesh truncation floor.
    """
    if not (isinstance(iterations,int) and 0<=iterations<=100
            and 0<relaxation<=1 and geometry_tol>0 and slip_tol>0 and cp_jump_tol>0
            and load_cl_tol>0 and load_cd_tol>0 and load_cm_tol>0
            and isinstance(load_window,int) and load_window>=2
            and isinstance(continue_steps, int) and continue_steps >= 0
            and 0<max_step_fold_deg<=90 and 0<min_backtrack_factor<=1):
        raise ValueError('Invalid relaxation/iteration count or convergence tolerances')
    if symmetry is None:
        symmetry = mesh.symmetry
    if wake_device is None:
        wake_device = assembly_device if (core_radius is not None or wake_potential_backend == 'torch') else 'cpu'
    arc = transport == "arclength"
    aa = Anderson(anderson_m if arc else 0)
    if arc and not warm_start:
        from .automatic_wake import freestream_wake
        mesh = freestream_wake(mesh, alpha_deg if initial_alpha is None else initial_alpha)
    if transport not in ("nodal", "edge", "normal", "joint", "arclength") or (fixed_span and transport != "nodal"):
        raise ValueError("Use nodal transport for fixed span or edge/normal for extruded sheets")
    t0=time.perf_counter();mat={g.name:prepare_wake_material(g,streamwise=transport=="nodal") for g in mesh.groups}
    release = {}
    if arc and bridge_width:
        from .p1_filament_free_wake import bridge_release, structured_wake
        for g in mesh.groups:
            if g.contact_pairs is not None:
                grid = structured_wake(g)
                lengths = np.linalg.norm(np.diff(g.wake_xyz[grid], axis=0), axis=2)
                release[g.name] = (grid, bridge_release(g, grid, lengths, bridge_width*mesh.reference_chord))
    if intersection_guard:
        from .p1_coupled_material_wake import GeometryGates, geometry_audit, wake_wall_attachments
        gates = GeometryGates(max_step_fraction=float('inf'), max_fold_deg=max_step_fold_deg,
                              max_area_ratio=float('inf'))
        declared = wake_wall_attachments(mesh, gates.tolerance_fraction*mesh.reference_chord)
    from .p1_galerkin_wall import assemble_galerkin_multi
    def wall(m):
        return wall_extension(m, alpha_deg) if core_radius is not None else m
    if static_operators is not None:
        fixed = reassemble_wake_only(wall(mesh), static_operators)
        # Share static wall decomposition cache without leaking prior alpha's last_x
        fixed["_material_wall_cache"] = {
            k: (v[:6] + (None,) if len(v) == 7 else v)
            for k, v in static_operators.get("_material_wall_cache", {}).items()
        }
    else:
        fixed=assemble_galerkin_multi(wall(mesh),order=galerkin_order,assembly_device=assembly_device,
                                      symmetry=symmetry)
        fixed["_material_wall_cache"] = {}
    if symmetry:
        from .p1_symmetry import mirror_indices
        mirror = mirror_indices(np.vstack([g.wake_xyz for g in mesh.groups]),
                                mesh.reference_chord*1e-9)
    from .actuator_disk import coerce_disks, compute_two_way_inflows, evaluate_disk_field, expand_disks
    disk_tuple = coerce_disks(disks)
    use_two_way = bool(disk_tuple) and any(d.coupling == "two_way" for d in disk_tuple)
    disk_inflows = None
    coupling_res = 0.0
    if use_two_way:
        import torch
        theta_d = np.deg2rad(float(alpha_deg))
        U_disk_t = torch.tensor([np.cos(theta_d), 0.0, np.sin(theta_d)], dtype=torch.float64, device=solve_device)
        disk_inflows = [U_disk_t.clone() for _ in expand_disks(disk_tuple, symmetry=bool(symmetry))]
        wall_ms = fixed["mesh"]
        wall_centers_t = torch.as_tensor(wall_ms.centers, dtype=torch.float64, device=solve_device)
        wall_normals_t = torch.as_tensor(wall_ms.normals, dtype=torch.float64, device=solve_device)
    current=mesh
    history=[]
    state=None
    blocked_geometry=False
    engineering_stop = None
    for i in range(iterations+1):
        ops=reassemble_wake_only(wall(current),fixed) if i else fixed
        state=solve_multi(current,alpha_deg,kutta=kutta,max_nfev=max_nfev,operators=ops,device=solve_device,
                          disks=disk_tuple, disk_inflows=disk_inflows,
                          coupling_iterations=i if use_two_way else 0,
                          coupling_residual=coupling_res)
        if use_two_way:
            import torch
            with torch.no_grad():
                v_w, _ = evaluate_disk_field(
                    disk_tuple, wall_centers_t, U_disk_t,
                    symmetry=bool(symmetry), inflows=disk_inflows,
                )
                sig_w = (v_w * wall_normals_t).sum(dim=1)
            prop_in = compute_two_way_inflows(
                current, disk_tuple, state["mu"], state["gamma"], U_disk_t,
                symmetry=bool(symmetry), current_inflows=disk_inflows,
                sigma_disk=sig_w, device=solve_device,
            )
            diffs = [float(torch.linalg.vector_norm(n - o).detach()) for n, o in zip(prop_in, disk_inflows)]
            coupling_res = max(diffs) if diffs else 0.0
            disk_inflows = [0.3 * o + 0.7 * n for o, n in zip(disk_inflows, prop_in)]
        panel_velocity,slip=mean_wake_velocity(current,state,
                    probe_fraction=probe_fraction,step_fraction=step_fraction,
                    probe_floor_fraction=probe_floor_fraction,
                    block=wake_velocity_block,potential_backend=wake_potential_backend,
                    device=wake_device, extrapolate=extrapolate, core_radius=core_radius, diffusion=diffusion,
                    disks=disk_tuple, disk_inflows=disk_inflows)
        record=dict(iteration=i,CL=state['CL'],CL_gamma=state['CL_gamma'],
                CD_pressure=state['CD_pressure'],CM_y=state['CM_y'],
                elapsed_seconds=time.perf_counter()-t0,
                wall_rms=state['wall_rms'],jump_rms=state['jump_rms'],
                wall_formulation=state['wall_formulation'],wall_dual_rms=state['wall_dual_rms'],
                pressure_kutta_rms=state['pressure_kutta_rms'],
                wakes=slip,groups=state['group_results'],
                wake_geometry_change=None)
        if save_callback:
            save_callback(i,current,state,record)
        history.append(record)
        target={};displacement=[];frozen={}
        start_gamma = 0
        for g in current.groups:
            m=mat[g.name]
            stop_gamma = start_gamma + g.gamma_hat.shape[1]
            if transport in ("edge", "normal", "joint", "arclength"):
                t,frozen_nodes=_edge_target(g,m,panel_velocity[g.name],min_axial=min_axial,
                                             freeze=frozen_guard, arclength=arc,
                                             release=release.get(g.name))
                if transport in ("normal", "joint") and not frozen_nodes:
                    gamma = state["gamma"][start_gamma:stop_gamma] if transport == "joint" else None
                    t = _normal_target(g, m, panel_velocity[g.name], t, gamma)
            else:
                v=_node_velocities(g,panel_velocity[g.name])
                t,frozen_nodes=_one_wake_target(g,m,v,min_axial=min_axial,
                                                freeze=frozen_guard,fixed_span=fixed_span)
            start_gamma = stop_gamma
            frozen[g.name]=len(frozen_nodes)
            record.setdefault('frozen_node_ids',{})[g.name]=frozen_nodes
            x_new=g.wake_xyz.copy()
            movable=np.zeros(len(x_new),bool);movable[m.used]=True
            movable[m.attachments]=False
            record["map_rms"] = max(record.get("map_rms", 0.), residual(g, t-g.wake_xyz, mesh.reference_chord))
            record.setdefault('raw_map_residual',{})[g.name]=float(
                np.linalg.norm(t[m.used]-g.wake_xyz[m.used],axis=1).max()/mesh.reference_chord)
            record.setdefault('attachment_target_displacement',{})[g.name]=float(
                np.linalg.norm(t[m.attachments]-m.reference_xyz[m.attachments],axis=1).max())
            if slip_gate>0:
                # Relax only where the sheet is already close to a stream
                # surface. Elsewhere the loop would chase a near-singular
                # velocity that the panel discretisation cannot represent.
                ns=np.zeros(len(x_new))
                cnt=np.zeros(len(x_new))
                face_slip=np.abs(np.einsum('fi,fi->f',panel_velocity[g.name],
                                            _wake_mesh(g).normals))
                np.add.at(ns,g.wake_faces,face_slip[:,None].repeat(3,1))
                np.add.at(cnt,g.wake_faces,1)
                movable&=((ns/np.maximum(cnt,1))<slip_gate)
            if relax_min_abs_y>0:
                # A wake strip whose spanwise Gamma basis changes sign cannot be
                # relaxed there: the junction acts as a concentrated vortex and
                # the kinematic stream-surface condition has no meaning across it.
                movable&=np.abs(g.wake_xyz[:,1])>=relax_min_abs_y
            step=relaxation*(t[movable]-g.wake_xyz[movable])
            if max_step_chord>0:
                limit=max_step_chord*mesh.reference_chord
                length=np.linalg.norm(step,axis=1)
                scale=np.minimum(1.,limit/np.maximum(length,1e-30))
                step=step*scale[:,None]
                record.setdefault('clipped_nodes',{})[g.name]=np.flatnonzero(movable)[scale<1.].tolist()
            x_new[movable]=g.wake_xyz[movable]+step
            # The x-stations and material Gamma basis never move/reinterpolate.
            if not arc:
                x_new[m.used,0]=m.reference_xyz[m.used,0]
            x_new[m.attachments]=m.reference_xyz[m.attachments]
            d=np.linalg.norm(x_new[movable]-g.wake_xyz[movable],axis=1)
            displacement.append(float(d.max()/mesh.reference_chord) if len(d) else 0.)
            record.setdefault('relaxed_nodes',{})[g.name]=int(movable.sum())
            target[g.name]=x_new
        record['wake_geometry_change']=max(displacement)
        record['frozen_nodes']=frozen
        prev_record = history[-2] if i > 0 else {}
        prev_contacts = prev_record.get("geometry_contacts", {})
        current_contacts_ok = (not prev_contacts.get("pre_existing")
                               and not prev_contacts.get("violations_count"))
        prev_factor = prev_record.get("orientation_backtracking", {}).get("factor", 1.0)
        not_collapsed = mobile_step(prev_factor, prev_record.get("severe_fraction", 0.), min_backtrack_factor)
        inner_ok = (all(r["wake_activity"] != "unresolved" for r in state["group_results"])
                    and bool(np.isfinite([state["CL"], state["CD_pressure"], state["CM_y"]]).all()))
        map_ok = record["map_rms"] < geometry_tol
        step_ok = i > 0 and prev_record["step_rms"] < geometry_tol
        mobile_ok = not any(frozen.values())
        span = _load_window_span(history, load_window)
        loads_ok = bool(
            span["ready"]
            and span["CL"] < load_cl_tol
            and span["CD_pressure"] < load_cd_tol
            and span["CM_y"] < load_cm_tol
        )
        balance = _aggregate_balance_diagnostics(slip, state["CL"])
        slip_ok = balance["max_group_normal_slip_rms"] < slip_tol
        pressure_ok = balance["max_group_cp_jump_rms"] < cp_jump_tol
        record['load_window_span'] = span
        record['engineering_checks'] = dict(
            inner=inner_ok,
            map=map_ok,
            step=step_ok,
            loads=loads_ok,
            mobile=mobile_ok,
            contacts=current_contacts_ok,
            not_collapsed=not_collapsed,
        )
        record['balance_diagnostics'] = balance
        record['balance_checks'] = dict(
            slip=slip_ok,
            pressure=pressure_ok,
            area_slip=balance["area_normal_slip_rms"] < slip_tol,
            area_pressure=balance["area_cp_jump_rms"] < cp_jump_tol,
        )
        record['equilibrium_checks'] = dict(
            inner=inner_ok,
            map=map_ok,
            slip=slip_ok,
            pressure=pressure_ok,
            mobile=mobile_ok,
            contacts=current_contacts_ok,
            step=step_ok,
        )
        checks = record["equilibrium_checks"]
        eng_checks = record["engineering_checks"]
        settled = all(eng_checks[k] for k in ("map", "step", "inner", "mobile", "contacts", "not_collapsed"))
        if stop_at_engineering and engineering_stop is None and all(eng_checks.values()):
            engineering_stop = i + continue_steps
        if (i == iterations
                or i == engineering_stop
                or (stop_at_equilibrium and all(checks.values()))
                or (stop_at_map and settled)):
            record['proposed_geometry_change']=record['wake_geometry_change']
            record['wake_geometry_change']=history[-2]['wake_geometry_change'] if i>0 else None
            break
        plain, mixed = aa.propose(current, target, mirror if symmetry else None)
        target = mixed or plain
        record["accelerated"] = mixed is not None
        if orientation_backtracking or intersection_guard:
            scales = {g.name: np.ones(len(g.wake_xyz)) for g in current.groups}
            factor = 1.
            for attempt in range(5+int(mixed is not None)):
                candidate = {}
                record["orientation_diagnostics"] = {}
                reason = None
                for g in current.groups:
                    trial = g.wake_xyz+scales[g.name][:, None]*(target[g.name]-g.wake_xyz)
                    trial[mat[g.name].attachments] = mat[g.name].reference_xyz[mat[g.name].attachments]
                    candidate[g.name], info = _limit_wake_step(
                        g.wake_xyz, trial, g.wake_faces, mat[g.name].panel_area,
                        cap=.5*mesh.reference_chord, max_step_fold_deg=max_step_fold_deg)
                    if info is None:
                        reason = "deformation"
                        break
                    record["orientation_diagnostics"][g.name] = info
                if reason is None and intersection_guard:
                    audit = geometry_audit(current, candidate, mat, gates, declared=declared)
                    reason = audit['reason']
                    record['geometry_contacts'] = audit['detail']['contacts']
                if target is mixed and (reason or any(d["min_factor"] < .999999
                                        for d in record["orientation_diagnostics"].values())):
                    aa.history.clear()
                    record["accelerated"] = False
                    target = plain
                    continue
                if reason not in ("wall", "intersection", "deformation"):
                    break
                if reason in ("wall", "deformation"):
                    factor *= .5
                    for scale in scales.values():
                        scale *= .5
                else:
                    pair = record['geometry_contacts']['intersection_pair']
                    for g in current.groups:
                        ids = [j for name, j in pair if name == g.name]
                        scales[g.name][np.unique(g.wake_faces[ids])] *= .5
                    if symmetry:
                        flat = np.concatenate(list(scales.values()))
                        np.minimum(flat, flat[mirror], out=flat)
                        start = 0
                        for scale in scales.values():
                            scale[:] = flat[start:start+len(scale)]
                            start += len(scale)
            record['orientation_backtracking']=dict(attempts=attempt+1,factor=factor,
                                                     accepted=reason is None, reason=reason)
            if reason is not None:
                blocked_geometry=True
                record['wake_geometry_change']=0.
                break
            severe = 0
            for g in current.groups:
                requested = np.linalg.norm(target[g.name]-g.wake_xyz, axis=1)
                actual = np.linalg.norm(candidate[g.name]-g.wake_xyz, axis=1)
                severe += int(np.sum(actual < min_backtrack_factor*requested))
            record["severe_fraction"] = severe/max(1, sum(record["relaxed_nodes"].values()))
            target=candidate
            record['wake_geometry_change']=max(
                float(np.linalg.norm(target[g.name]-g.wake_xyz, axis=1).max()/mesh.reference_chord)
                for g in current.groups)
        record["step_rms"] = max(residual(g, target[g.name]-g.wake_xyz, mesh.reference_chord)
                                 for g in current.groups)
        current=with_wake_xyz(current,target)
    engineering_converged=bool(not blocked_geometry and all(history[-1]["engineering_checks"].values()))
    physical_equilibrium=bool(not blocked_geometry and all(history[-1]["equilibrium_checks"].values()))
    return dict(mesh=current,state=state,history=history,face_velocity=panel_velocity,
                iterations=len(history)-1,seconds=time.perf_counter()-t0,
                converged=engineering_converged,
                engineering_converged=engineering_converged,
                physical_equilibrium=physical_equilibrium,
                balance_diagnostics=history[-1]["balance_diagnostics"],
                engineering_tolerances=dict(geometry_tol=geometry_tol,
                                            load_cl_tol=load_cl_tol,
                                            load_cd_tol=load_cd_tol,
                                            load_cm_tol=load_cm_tol,
                                            load_window=load_window,
                                            min_backtrack_factor=min_backtrack_factor),
                status='blocked_geometry' if blocked_geometry else 'completed',
                geometry_stable=bool(not blocked_geometry and len(history)>1
                    and history[-1]['wake_geometry_change'] is not None
                    and history[-1]['wake_geometry_change']<geometry_tol),
                geometry_tol=geometry_tol,normal_slip_tol=slip_tol,cp_jump_tol=cp_jump_tol,
                method='steady-material-streamline-free-wake-P1-G2',
                static_operators=fixed)
