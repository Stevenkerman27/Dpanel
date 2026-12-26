"""Goal-oriented refinement with a frozen, attached material wake."""
from dataclasses import replace
from time import perf_counter

import numpy as np
import torch

from .adaptive_mesh import bisect_wall, recovery_indicator
from .face_sensitivity import normal_gradient
from .p1_cst_gradient import fixed_wake_geometry
from .p1_filament_free_wake import ribbon_quadrature, solve_filament_free_wake, structured_wake
from .p1_lifting_g2 import solve_multi
from .p1_steady_free_wake import solve_steady_free_wake
from .wake_far_field import wall_extension


def frozen_gradient(mesh, alpha, mode, objective, device="cpu", solve_device=None):
    weights = ({"CL":(1.,0.), "CD_pressure":(0.,1.)}[objective]
               if isinstance(objective,str) else objective)
    x = torch.tensor(mesh.xyz, requires_grad=True)
    w = torch.tensor(np.vstack([g.wake_xyz for g in mesh.groups]), requires_grad=True)
    model = mesh if mode=="fixed" else wall_extension(mesh, alpha)
    coords = []
    offset = 0
    for g,extended in zip(mesh.groups,model.groups):
        v = w[offset:offset+len(g.wake_xyz)]
        offset += len(v)
        ids = g.wake_attachment_nodes
        anchors = g.wake_wall_indices[ids]
        # Frozen free wake follows the wall only at its attached edge.
        if mode=="fixed":
            v = v+(x-torch.as_tensor(mesh.xyz))[g.wake_wall_indices]
        else:
            v = v.index_add(0,torch.as_tensor(ids),x[anchors]-torch.as_tensor(mesh.xyz[anchors]))
            last = structured_wake(g)[-1]
            shift = extended.wake_xyz[len(v):]-g.wake_xyz[last]
            v = torch.cat((v,v[last]+torch.as_tensor(shift)))
        coords.append(v)
    if mode=="free_filament":
        model = ribbon_quadrature(model,{g.name:structured_wake(g) for g in model.groups})
    loads,_ = fixed_wake_geometry(model,x,torch.cat(coords),mesh.reference_area,alpha,160,
                                  kutta="pressure",assembly_device=device,solve_device=solve_device)
    dx,dw = torch.autograd.grad(loads[0]*weights[0]+loads[1]*weights[1],(x,w))
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(wall=dx.numpy(),wake=dw.numpy(),normal=normal_gradient(mesh,dx.numpy()),
                loads=loads.detach().numpy())


def row_scores(g, gradient):
    grid = structured_wake(g)
    tangent = np.diff(g.wake_xyz[grid],axis=0)
    tangent /= np.linalg.norm(tangent,axis=2,keepdims=True)
    bend = np.linalg.norm(np.diff(tangent,axis=0),axis=2)
    turn = np.zeros(grid.shape)
    turn[1:-1] = bend
    merit = turn*np.linalg.norm(gradient[grid],axis=2)
    return (merit[:-1]+merit[1:]).sum(axis=1)


def insert_rows(g, intervals):
    """Subdivide complete material strips, keeping the original TE permutation."""
    grid = structured_wake(g)
    chosen = np.unique(np.asarray(intervals,dtype=int))
    if not len(chosen):
        return g
    if chosen.min()<0 or chosen.max()>=len(grid)-1:
        raise ValueError("wake interval outside material grid")
    pts = g.wake_xyz[grid]
    xyz = np.insert(pts, chosen+1, (pts[chosen]+pts[chosen+1])/2, axis=0)
    new = np.arange(xyz.shape[0]*xyz.shape[1]).reshape(xyz.shape[:2])
    new[0] = grid[0]
    def expand(data):
        out = np.empty((new.size,)+data.shape[1:],dtype=data.dtype)
        out[new] = data[grid[0]]
        return out
    x = np.empty((new.size,3))
    x[new] = xyz
    a,b,c,d = new[:-1,:-1], new[1:,:-1], new[1:,1:], new[:-1,1:]
    # Inherit each parent's diagonal, including its reflected counterpart. A
    # row inserted elsewhere must not change the geometry of a warped strip.
    original = g.wake_faces.reshape(len(grid) - 1, grid.shape[1] - 1, 2, 3)
    flipped = original[:, :, 0, 2] == grid[:-1, 1:]
    repeat = np.ones(len(grid) - 1, dtype=int)
    repeat[chosen] = 2
    flipped = np.repeat(flipped, repeat, axis=0)
    cells = np.stack((a,b,c,a,c,d), axis=-1)
    cells[flipped] = np.stack((a,b,d,b,c,d), axis=-1)[flipped]
    return replace(g,wake_xyz=x,wake_faces=cells.reshape(-1,3),gamma_hat=expand(g.gamma_hat),
                   material_station=None if g.material_station is None else expand(g.material_station),
                   wake_wall_indices=None if g.wake_wall_indices is None else expand(g.wake_wall_indices))


def adaptive_solve(mesh, alpha_deg, *, wake_mode="fixed", rounds=2, wall_growth=.25,
                   wake_insert_rows=2, objective="CD_pressure", device="cpu",
                   solve_device="cpu", strategy="adjoint", **options):
    if not mesh.symmetry or any(g.wake_wall_indices is None for g in mesh.groups):
        raise ValueError("AMR needs a symmetric automatic extrusion")
    if wake_mode not in ("fixed","free_filament","free_sheet") or strategy not in (
            "uniform","recovery","adjoint"):
        raise ValueError("unknown wake mode or refinement strategy")
    if rounds<0 or not 0<=wall_growth<=1 or wake_insert_rows<0:
        raise ValueError("invalid refinement budget")
    start = perf_counter()
    levels = []
    for level in range(rounds+1):
        if wake_mode=="fixed":
            state = solve_multi(mesh,alpha_deg,kutta="pressure",assembly_device=device,device=solve_device)
            result = dict(mesh=mesh,state=state,converged=all(
                r["wake_activity"]!="unresolved" for r in state["group_results"]))
        else:
            settings = dict(iterations=24,relaxation=.5,assembly_device=device,solve_device=solve_device)
            settings.update(options)
            settings.update(warm_start=level>0,intersection_guard=True,stop_at_engineering=True)
            if wake_mode=="free_sheet":
                settings.setdefault("core_radius",.035)
                result = solve_steady_free_wake(mesh,alpha_deg,transport="arclength",
                                                wake_device=device,**settings)
            else:
                result = solve_filament_free_wake(mesh,alpha_deg,**settings)
            mesh,state = result["mesh"],result["state"]
        info = dict(groups={g.name:len(g.face_ids) for g in mesh.groups}, faces=len(mesh.faces),wake_faces=sum(len(g.wake_faces) for g in mesh.groups),
                    CL=state["CL"],CD_pressure=state["CD_pressure"],iterations=result.get("iterations",0),
                    converged=result["converged"],seconds=perf_counter()-start)
        levels.append(info)
        if level==rounds or not result["converged"]:
            break
        if strategy=="uniform":
            tri = mesh.xyz[mesh.faces]
            score = np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=2).max(axis=1)
        else:
            score = recovery_indicator(mesh,state["mu"])
        if strategy=="adjoint":
            grad = frozen_gradient(mesh,alpha_deg,wake_mode,objective,device,solve_device=solve_device)
            score *= np.abs(grad["normal"])+1e-14
        if wall_growth:
            mesh = bisect_wall(mesh,score,wall_growth)
        if wake_mode!="fixed" and wake_insert_rows:
            groups = []
            offset = 0
            for g in mesh.groups:
                if strategy=="adjoint":
                    scores = row_scores(g,grad["wake"][offset:offset+len(g.wake_xyz)])
                    indices = np.argsort(-scores,kind="stable")[:wake_insert_rows]
                else:
                    pts = g.wake_xyz[structured_wake(g)]
                    lengths = np.linalg.norm(np.diff(pts,axis=0),axis=2).mean(axis=1)
                    indices = np.argsort(-lengths)[:wake_insert_rows]
                offset += len(g.wake_xyz)
                info.setdefault("insertions",{})[g.name] = indices.tolist()
                groups.append(insert_rows(g,indices))
            mesh = replace(mesh,groups=tuple(groups))
    return dict(result,levels=levels,total_seconds=perf_counter()-start)

