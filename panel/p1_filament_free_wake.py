"""Structured material-line wake coupled to the P1 weak wall."""
from dataclasses import replace
import time

import numpy as np

from .wake_far_field import wall_extension, residual
from .p1_closed_body import influence_block
from .p1_galerkin_wall import assemble_galerkin_multi
from .p1_lifting_g1 import _interpolation_basis
from .p1_lifting_g2 import _mesh, solve_multi
from .p1_steady_free_wake import prepare_wake_material, reassemble_wake_only, with_wake_xyz
from .p1_geometry_contact import coplanar_overlap_area, _segment_triangle_t


def structured_wake(group):
    """Validate the generated rectangular wing's tensor-product wake topology."""
    count=len(group.wake_attachment_nodes)
    if count < 2 or len(group.wake_xyz) % count:
        raise ValueError("filament experiment requires a structured wake")
    grid=np.arange(len(group.wake_xyz)).reshape(-1,count)
    if group.material_station is not None:
        grid[0] = group.wake_attachment_nodes
    if len(grid)<2 or not np.array_equal(np.sort(group.wake_attachment_nodes),np.arange(count)):
        raise ValueError("filament experiment requires an attached first wake row")
    expected=[]
    for k in range(len(grid)-1):
        for j in range(count-1):
            a,b,c,d=grid[k,j],grid[k+1,j],grid[k+1,j+1],grid[k,j+1]
            expected.extend(((a,b,c),(a,c,d)))
    cells = np.asarray(expected).reshape(-1, 2, 3)
    faces = group.wake_faces.reshape(-1, 2, 3)
    flipped = cells.reshape(-1,6)[:, [0,1,5,1,2,5]].reshape(-1,2,3)
    if not np.all(np.all(faces == cells, axis=(1,2)) | np.all(faces == flipped, axis=(1,2))):
        raise ValueError("filament experiment requires the generated structured triangles")
    basis=group.gamma_hat[grid]
    if not np.allclose(basis,basis[0],atol=1e-13,rtol=0):
        raise ValueError("Gamma basis must be constant along material lines")
    return grid


def ribbon_quadrature(mesh, grids):
    """Average both linear interpolants of each warped ribbon quad in W."""
    groups = []
    for g in mesh.groups:
        grid = grids[g.name]
        a,b,c,d = grid[:-1,:-1],grid[1:,:-1],grid[1:,1:],grid[:-1,1:]
        faces = np.stack((a,b,c,a,c,d,a,b,d,b,c,d), axis=-1).reshape(-1,3)
        groups.append(replace(g, wake_faces=faces, gamma_hat=.5*g.gamma_hat))
    return replace(mesh, groups=tuple(groups))


def resample_structured_wake(mesh, wake_panels=8):
    """Refine an already structured straight-extruded wake along each line."""
    if not isinstance(wake_panels, int) or wake_panels < 1:
        raise ValueError("wake_panels must be a positive integer")
    groups = []
    for group in mesh.groups:
        grid = structured_wake(group)
        points = np.asarray(group.wake_xyz)[grid]
        fraction = np.linspace(0., 1., len(grid))[:, None, None]
        if not np.allclose(points, points[0] + fraction * (points[-1] - points[0]),
                           atol=1e-10, rtol=1e-10):
            raise ValueError("structured wake is not linearly extruded")
        count = len(grid[0])
        rows = np.linspace(0., 1., wake_panels + 1)[:, None, None]
        xyz = (points[0] + rows * (points[-1] - points[0])).reshape(-1, 3)
        faces = []
        for k in range(wake_panels):
            for j in range(count - 1):
                a = k * count + j
                b = a + count
                faces.extend(((a, b, b + 1), (a, b + 1, a + 1)))
        basis = np.asarray(group.gamma_hat)[grid[0]]
        groups.append(replace(group, wake_xyz=xyz, wake_faces=np.asarray(faces, dtype=int),
                              gamma_hat=np.tile(basis, (wake_panels + 1, 1)),
                              wake_attachment_nodes=np.arange(count)))
    return replace(mesh, groups=tuple(groups))


def structure_cad_wake(mesh, wake_panels=8):
    """Retessellate a single fluid interval per span station."""
    if not isinstance(wake_panels,int) or wake_panels<1:
        raise ValueError("wake_panels must be a positive integer")
    groups=[]
    for group in mesh.groups:
        xyz=np.asarray(group.wake_xyz,float)
        faces=np.asarray(group.wake_faces,int)
        used=np.unique(faces)
        triangles=xyz[faces]
        scale=max(float(mesh.reference_chord),float(np.ptp(xyz[used],axis=0).max()),1.)
        tol=1e-9*scale
        edges=np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
        edges,counts=np.unique(edges,axis=0,return_counts=True)
        if np.any(counts>2):
            raise ValueError("涡线尾迹不支持非流形尾迹")
        boundary=edges[counts==1]
        vertices=np.unique(boundary)
        stations=np.sort(np.r_[xyz[vertices,1],xyz[group.wake_attachment_nodes,1],group.gamma_y])
        stations=stations[np.r_[True,np.diff(stations)>tol]]
        if len(stations)<2:
            raise ValueError("涡线尾迹需要展向单值的尾迹边界")
        expected=_interpolation_basis(xyz[used,1],group.gamma_y)[:,1:-1]
        if expected.shape!=group.gamma_hat[used].shape or not np.allclose(
                expected,group.gamma_hat[used],atol=1e-10,rtol=0):
            raise ValueError("涡线尾迹需要沿流向不变的环量基函数")
        start=[];end=[]
        for y in stations:
            points=[]
            for a,b in boundary:
                p=xyz[a];q=xyz[b];dy=q[1]-p[1]
                if abs(dy)<=tol:
                    if abs(y-p[1])<=tol:
                        points.extend((p,q))
                elif -tol<=y-min(p[1],q[1]) and y-max(p[1],q[1])<=tol:
                    t=np.clip((y-p[1])/dy,0.,1.)
                    points.append(p+t*(q-p))
            if len(points)<2:
                raise ValueError("涡线尾迹无法重建完整的展向边界")
            points=np.asarray(points)
            start.append(points[np.argmin(points[:,0])])
            end.append(points[np.argmax(points[:,0])])
        start=np.asarray(start);end=np.asarray(end)
        if (np.any(end[:,0]-start[:,0]<=tol)
                or np.ptp(end[:,0])>tol
                or np.max(np.abs(start[:,2]-end[:,2]))>tol
                or np.max(np.abs(xyz[used,2]-np.interp(xyz[used,1],stations,start[:,2])))>tol):
            raise ValueError("涡线尾迹仅支持平直流向拉伸且下游边界平齐的尾迹")
        for node in group.wake_attachment_nodes:
            if np.min(np.linalg.norm(start-xyz[node],axis=1))>tol:
                raise ValueError("有壁面附着点不在上游边界，涡线尾迹无法表示沿流向分段的尾迹")
        rows=[]
        for k in range(wake_panels+1):
            rows.append(start+(end-start)*(k/wake_panels))
        wake_xyz=np.concatenate(rows)
        count=len(stations);wake_faces=[]
        for k in range(wake_panels):
            for j in range(count-1):
                a=k*count+j;b=(k+1)*count+j
                c=b+1;d=a+1
                wake_faces.extend(((a,b,c),(a,c,d)))
        wake_faces=np.asarray(wake_faces,int)
        rebuilt=wake_xyz[wake_faces]
        old_area=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],
                                         triangles[:,2]-triangles[:,0]),axis=1).sum()
        new_area=np.linalg.norm(np.cross(rebuilt[:,1]-rebuilt[:,0],
                                         rebuilt[:,2]-rebuilt[:,0]),axis=1).sum()
        if not np.isclose(old_area,new_area,rtol=1e-8,atol=tol**2):
            raise ValueError("涡线尾迹重网格改变了原尾迹范围")
        basis=_interpolation_basis(stations,group.gamma_y)[:,1:-1]
        groups.append(replace(group,wake_xyz=wake_xyz,wake_faces=wake_faces,
                              wake_attachment_nodes=np.arange(count),
                              gamma_hat=np.tile(basis,(wake_panels+1,1))))
    return replace(mesh,groups=tuple(groups))


def wake_ring_segments(group, gamma, subdivisions=1, *, core=None, diffusion=0., direction=None):
    """Approximate a P1 wake by midpoint-strength vortex ribbons."""
    if not isinstance(subdivisions,int) or subdivisions<1:
        raise ValueError("subdivisions must be a positive integer")
    grid=structured_wake(group)
    xyz=group.wake_xyz[grid]
    mu=(group.gamma_hat @ np.asarray(gamma,float))[grid]
    # Oppositely oriented interior ring edges cancel for the same core.
    # Adjacent ribbons share their streamwise edge and carry a strength jump.
    t=np.arange(subdivisions)/subdivisions
    inner=xyz[:,:-1,None,:]+(xyz[:,1:]-xyz[:,:-1])[:,:,None,:]*t[None,None,:,None]
    lines=np.concatenate((inner.reshape(len(grid),-1,3),xyz[:,-1:]),axis=1)
    values=(mu[0,:-1,None]+np.diff(mu[0])[:,None]*(t+.5/subdivisions)).ravel()
    jumps=-np.diff(np.r_[0.,values,0.])
    starts=np.concatenate((lines[:-1].reshape(-1,3),lines[0,:-1],lines[-1,:-1]))
    ends=np.concatenate((lines[1:].reshape(-1,3),lines[0,1:],lines[-1,1:]))
    strength=np.r_[np.tile(jumps,len(grid)-1),values,-values]
    nrays = 0
    if direction is not None:
        nrays = len(jumps)
        starts = np.vstack((starts[:-len(values)], lines[-1]))
        ends = np.vstack((ends[:-len(values)], lines[-1]+direction))
        strength = np.r_[strength[:-len(values)], jumps]
    if core is not None:
        s = np.vstack((np.zeros(lines.shape[1]), np.cumsum(np.linalg.norm(
            np.diff(lines, axis=0), axis=2), axis=0)))
        station = np.r_[((s[1:]+s[:-1])/2).ravel(), np.zeros(len(values)), (s[-1,1:]+s[-1,:-1])/2]
        radii = np.interp(np.linspace(0, 1, lines.shape[1]), np.linspace(0, 1, grid.shape[1]),
                          np.broadcast_to(core, (grid.shape[1],)))
        edge = (radii[1:]+radii[:-1])/2
        if nrays:
            rc = segment_cores(np.r_[np.tile(radii,len(grid)-1),edge,radii],
                               diffusion, np.r_[station[:-len(values)],s[-1]])
            return starts, ends, strength, rc, nrays
        return starts, ends, strength, segment_cores(np.r_[np.tile(radii,len(grid)-1),edge,edge],
                                                      diffusion, station)
    return starts,ends,strength


def segment_cores(radius, delta, s):
    if delta < 0 or np.any(np.asarray(radius) <= 0):
        raise ValueError("positive core radius and nonnegative diffusion required")
    return np.sqrt(np.square(radius)+delta*np.asarray(s))


def filament_velocity(points, start, end, strength, core_radius, block=512, *, rays=0, device="cpu"):
    """Batched Rosenhead-Moore integral with a scalar or per-segment core."""
    import torch
    def tensor(x):
        return torch.as_tensor(np.asarray(x, float), dtype=torch.float64, device=device)
    with torch.inference_mode():
        p, a, b, gamma, core = map(tensor, (points, start, end, strength, core_radius))
        if not (torch.isfinite(core) & (core > 0)).all():
            raise ValueError("a finite positive vortex core radius is required")
        length = (b-a).norm(dim=1)
        if (length <= 1e-14).any():
            raise ValueError("zero-length filament")
        t = (b-a)/length[:, None]
        out = torch.empty_like(p)
        step = max(block, 1024) if str(device).startswith("cuda") else block
        for i in range(0, len(p), step):
            r = p[i:i+step, None]-a
            z = (r*t).sum(-1)
            rho = r-z[..., None]*t
            d = rho.square().sum(-1)+core.square()
            w = (z*torch.rsqrt(d+z.square())-(z-length)*torch.rsqrt(d+(z-length).square()))/d
            if rays:
                w[:, -rays:] = ((1+z[:, -rays:]*torch.rsqrt(d[:, -rays:]+z[:, -rays:].square()))
                                /d[:, -rays:])
            out[i:i+step] = (torch.linalg.cross(t[None], rho)*(w*gamma)[..., None]).sum(1)
        return out.cpu().numpy()/(4*np.pi)


def wake_velocity(mesh, state, points, core_radius, subdivisions, step_fraction=1e-4, device="cpu",
                  diffusion=0., local_chords=None, cached_wall=None, cached_wall_source=None):
    """Freestream + exact P1 wall finite difference + regularized ribbon wake."""
    points=np.asarray(points,float)
    def _eval(eval_points):
        wall=_mesh(mesh) if cached_wall is None else cached_wall
        mu=np.asarray(state["mu"])[mesh.dof_face]
        theta=np.deg2rad(state["alpha_deg"])
        velocity=np.broadcast_to([np.cos(theta),0.,np.sin(theta)],eval_points.shape).copy()
        step=step_fraction*mesh.reference_chord
        if str(device).startswith("cuda"):
            from dataclasses import replace
            from .p1_steady_free_wake import _potentials_at
            probes = eval_points[:, None, None, :] + step*np.array([-1., 1.])[None,None,:,None]*np.eye(3)[:,None,:]
            values = _potentials_at(replace(mesh, groups=()), state, probes.reshape(-1,3),
                                    block=2048, backend="torch", device=device,
                                    cached_wall=wall, cached_source=cached_wall_source)
            velocity = np.diff(values.reshape(-1,3,2), axis=2)[:,:,0]/(2*step)
        for axis in range(3) if not str(device).startswith("cuda") else ():
            offset=np.eye(3)[axis]*step
            for first in range(0,len(eval_points),32):
                p=eval_points[first:first+32]
                _,_,plus=influence_block(p+offset,wall)
                _,_,minus=influence_block(p-offset,wall)
                velocity[first:first+len(p),axis]+=np.einsum(
                    "bfa,fa->b",plus-minus,mu)/(2*step)
        index=0
        for group in mesh.groups:
            count=group.gamma_hat.shape[1]
            chord = mesh.reference_chord if local_chords is None else np.asarray(local_chords[group.name])
            a,b,gamma,radii,nrays=wake_ring_segments(group,state["gamma"][index:index+count],subdivisions,
                                               core=core_radius*chord, diffusion=diffusion,
                                               direction=[np.cos(theta),0.,np.sin(theta)])
            velocity+=filament_velocity(eval_points,a,b,gamma,radii,rays=nrays,device=device)
            index+=count
        return velocity
    if mesh.symmetry:
        from .p1_steady_free_wake import _symmetric_evaluate
        return _symmetric_evaluate(points, _eval, mesh.reference_chord)
    return _eval(points)


def bridge_release(group, grid, lengths, width):
    """Blend across the constant-jump wall continuation, releasing aft of its end."""
    root = group.wake_xyz[grid[0]]
    interior = np.nonzero(np.count_nonzero(group.gamma_hat[grid[0]], axis=1) > 1)[0]
    if not len(interior):
        raise ValueError("bridge release requires interpolated wall contacts")
    radius = max(abs(root[interior[0]-1,1]), abs(root[interior[-1]+1,1]))
    span = np.maximum(abs(root[:,1])-radius, 0.)
    x = root[:,0]+np.cumsum(lengths, axis=0)-lengths*.5
    aft = np.maximum(0., x-root[interior,0].max())
    return -np.expm1(-((span/width)**4+(aft/width)**2))


def line_target(xyz, velocity, lengths):
    """Integrate segment directions downstream while preserving material lengths."""
    speed=np.linalg.norm(velocity,axis=2)
    if np.any(speed<=1e-12) or not np.isfinite(speed).all():
        raise ValueError("zero or nonfinite wake velocity")
    direction=velocity/speed[:,:,None]
    target=xyz.copy()
    for k in range(len(xyz)-1):
        target[k+1]=target[k]+lengths[k,:,None]*direction[k]
    return target


def audit_nonadjacent_intersections(xyz, faces, tol=1e-9):
    """Detect nonadjacent wake-face crossings and coplanar overlaps."""
    tri=np.asarray(xyz,float)[np.asarray(faces,int)]
    low=tri.min(axis=1);high=tri.max(axis=1);pairs=[]
    for i in range(len(faces)):
        candidates=np.flatnonzero(np.all(low[:i]<=high[i]+tol,axis=1)
                                  &np.all(high[:i]>=low[i]-tol,axis=1))
        for j in candidates:
            if np.intersect1d(faces[i],faces[j]).size:
                continue
            overlap=coplanar_overlap_area(tri[i],tri[j],tol)
            if overlap>tol**2:
                pairs.append([int(i),int(j),"coplanar"])
                continue
            found=False
            for a,b in ((tri[i],tri[j]),(tri[j],tri[i])):
                for start,end in zip(a,np.roll(a,-1,axis=0)):
                    t=_segment_triangle_t(start,end,b,tol)
                    if t is not None and tol<t<1-tol:
                        found=True
                        break
                if found:
                    break
            if found:
                pairs.append([int(i),int(j),"transverse"])
    return pairs


def solve_filament_free_wake(mesh, alpha_deg=4., *, iterations=16, relaxation=.25,
                             core_radius=.035, subdivisions=6, galerkin_order=3,
                             diffusion=.04, local_chords=None, continue_steps=0,
                             bridge_width=None, initial_alpha=None, warm_start=False,
                             geometry_tol=.002, direction_tol=.01, slip_tol=.01,
                             cp_jump_tol=.01, max_nfev=80, save_callback=None,
                             intersection_guard=False, stop_at_engineering=False,
                             load_cl_tol=1e-3, load_cd_tol=1e-4, load_cm_tol=5e-4,
                             load_window=4, min_backtrack_factor=0.125,
                             assembly_device="cpu", solve_device="cpu", kutta="pressure", anderson_m=4,
                             static_operators=None):
    """Run steady filament free-wake iterations with separated engineering/balance checks."""
    if (iterations<0 or not 0<relaxation<=1 or geometry_tol<=0 or direction_tol<=0
            or slip_tol<=0 or cp_jump_tol<=0 or load_cl_tol<=0 or load_cd_tol<=0
            or load_cm_tol<=0 or not isinstance(load_window,int) or load_window<2
            or not 0<min_backtrack_factor<=1):
        raise ValueError("invalid iteration count, relaxation, or convergence tolerances")
    from .p1_steady_free_wake import _aggregate_balance_diagnostics, _load_window_span
    start=time.perf_counter()
    from .automatic_wake import freestream_wake
    from .p1_steady_free_wake import Anderson
    from .p1_symmetry import mirror_indices
    if not warm_start:
        mesh = freestream_wake(mesh, alpha_deg if initial_alpha is None else initial_alpha)
    aa = Anderson(anderson_m)
    mirror = mirror_indices(np.vstack([g.wake_xyz for g in mesh.groups]),
                            mesh.reference_chord*1e-9) if mesh.symmetry else None
    grids={g.name:structured_wake(g) for g in mesh.groups}
    lengths={g.name:np.linalg.norm(np.diff(g.wake_xyz[grids[g.name]],axis=0),axis=2)
             for g in mesh.groups}
    release = {g.name: bridge_release(g, grids[g.name], lengths[g.name], bridge_width*mesh.reference_chord)
               for g in mesh.groups if bridge_width and g.contact_pairs is not None}
    if intersection_guard:
        from .p1_coupled_material_wake import GeometryGates, geometry_audit, wake_wall_attachments
        materials = {g.name:prepare_wake_material(g) for g in mesh.groups}
        gates = GeometryGates(max_step_fraction=float('inf'))
        declared = wake_wall_attachments(mesh, gates.tolerance_fraction*mesh.reference_chord)
    def wall(m):
        extended = wall_extension(m, alpha_deg)
        return ribbon_quadrature(extended, {g.name: structured_wake(g) for g in extended.groups})
    if static_operators is not None:
        static = reassemble_wake_only(wall(mesh), static_operators)
        static["_material_wall_cache"] = {
            k: (v[:6] + (None,) if len(v) == 7 else v)
            for k, v in static_operators.get("_material_wall_cache", {}).items()
        }
    else:
        static=assemble_galerkin_multi(wall(mesh),order=galerkin_order,
                                       assembly_device=assembly_device)
        static["_material_wall_cache"] = {}
    cached_wall = static["mesh"]
    cached_wall_source = None
    if str(assembly_device).startswith("cuda"):
        from .p1_batched_influence import source_invariants
        cached_wall_source = source_invariants(cached_wall.triangles, device=assembly_device)
    current=mesh;history=[];status="completed"
    stop = None
    for iteration in range(iterations+1):
        ops=static if iteration==0 else reassemble_wake_only(wall(current),static)
        state=solve_multi(current,alpha_deg,kutta=kutta,max_nfev=max_nfev,
                          operators=ops,device=solve_device)
        midpoints=[(g.wake_xyz[grids[g.name]][:-1]
                    +g.wake_xyz[grids[g.name]][1:]).reshape(-1,3)/2
                   for g in current.groups]
        centers=[g.wake_xyz[g.wake_faces].mean(axis=1) for g in current.groups]
        points=np.concatenate(midpoints+centers)
        velocity=wake_velocity(current,state,points,core_radius,subdivisions,device=assembly_device,
                               diffusion=diffusion, local_chords=local_chords,
                               cached_wall=cached_wall, cached_wall_source=cached_wall_source)
        map_rms=0.
        targets={};offset=0;direction_error=0.;map_error=0.;updates=0.
        face_offset=sum(len(p) for p in midpoints)
        slips=[];min_area=float("inf");min_projection=float("inf")
        for group in current.groups:
            grid=grids[group.name]
            xyz=group.wake_xyz[grid]
            size=(len(grid)-1)*grid.shape[1]
            v=velocity[offset:offset+size].reshape(len(grid)-1,grid.shape[1],3)
            offset+=size
            direction=np.diff(xyz,axis=0)
            direction/=np.linalg.norm(direction,axis=2)[:,:,None]
            unit=v/np.linalg.norm(v,axis=2)[:,:,None]
            direction_error=max(direction_error,float(np.linalg.norm(direction-unit,axis=2).max()))
            if group.name in release:
                weight = release[group.name][..., None]
                v = v*weight+(1-weight)*[1.,0.,0.]
            target=line_target(xyz,v,lengths[group.name])
            map_error=max(map_error,float(np.linalg.norm(target-xyz,axis=2).max()/mesh.reference_chord))
            delta = np.zeros_like(group.wake_xyz)
            delta[grid] = target-xyz
            map_rms = max(map_rms, residual(group, delta, mesh.reference_chord))
            new=group.wake_xyz.copy()
            new[grid]=(1-relaxation)*xyz+relaxation*target
            new[grid[0]]=group.wake_xyz[grid[0]]
            updates=max(updates,float(np.linalg.norm(new-group.wake_xyz,axis=1).max()/mesh.reference_chord))
            targets[group.name]=new
            tri=group.wake_xyz[group.wake_faces]
            cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            area=np.linalg.norm(cross,axis=1)
            normal=cross/area[:,None]
            face_velocity=velocity[face_offset:face_offset+len(tri)]
            face_offset+=len(tri)
            slips.extend(np.einsum("fi,fi->f",normal,face_velocity).tolist())
            original=next(g for g in mesh.groups if g.name==group.name)
            ref=original.wake_xyz[group.wake_faces]
            ref_n=np.cross(ref[:,1]-ref[:,0],ref[:,2]-ref[:,0])
            min_area=min(min_area,float(np.min(area/np.linalg.norm(ref_n,axis=1))))
            min_projection=min(min_projection,float(np.min(
                np.einsum("fi,fi->f",cross,ref_n)/np.einsum("fi,fi->f",ref_n,ref_n))))
        slip_rms=float(np.sqrt(np.mean(np.asarray(slips)**2)))
        record=dict(iteration=iteration,CL=state["CL"],CL_gamma=state["CL_gamma"], groups=state["group_results"],
                    CD_pressure=state["CD_pressure"],CM_y=state["CM_y"],
                    elapsed_seconds=time.perf_counter()-start,
                    wall_dual_rms=state["wall_dual_rms"],jump_rms=state["jump_rms"],
                    pressure_kutta_rms=state["pressure_kutta_rms"],
                    map_rms=map_rms,raw_map_residual=map_error,direction_residual=direction_error,
                    normal_slip_rms=slip_rms,minimum_area_ratio=min_area,
                    minimum_projection_ratio=min_projection,
                    proposed_geometry_change=updates)
        history.append(record)
        prev_record = history[-2] if iteration > 0 else {}
        prev_contacts = prev_record.get("geometry_contacts", {})
        current_contacts_ok = (not prev_contacts.get("pre_existing")
                               and not prev_contacts.get("violations_count"))
        not_collapsed = (iteration == 0) or (prev_record.get("backtracking_factor", 1.0) >= min_backtrack_factor)
        inner_ok = (all(r["wake_activity"] != "unresolved" for r in state["group_results"])
                    and bool(np.isfinite([state["CL"], state["CD_pressure"], state["CM_y"]]).all()))
        map_ok = map_rms < geometry_tol
        step_ok = iteration > 0 and prev_record["step_rms"] < geometry_tol
        span = _load_window_span(history, load_window)
        loads_ok = bool(
            span["ready"]
            and span["CL"] < load_cl_tol
            and span["CD_pressure"] < load_cd_tol
            and span["CM_y"] < load_cm_tol
        )
        record["load_window_span"] = span
        record["engineering_checks"] = dict(
            inner=inner_ok,
            map=map_ok,
            step=step_ok,
            loads=loads_ok,
            contacts=current_contacts_ok,
            not_collapsed=not_collapsed,
        )
        if save_callback:
            save_callback(iteration,current,state,record)
        if stop_at_engineering and stop is None and all(record["engineering_checks"].values()):
            stop = iteration + continue_steps
        if iteration==iterations or iteration == stop:
            break
        factor=1.
        plain, mixed = aa.propose(current, targets, mirror)
        targets = mixed or plain
        record["accelerated"] = mixed is not None
        reason="geometry"
        for attempt in range(20):
            candidate={};valid=True
            for group in current.groups:
                xyz=group.wake_xyz+factor*(targets[group.name]-group.wake_xyz)
                anchors = group.wake_attachment_nodes
                xyz[anchors] = group.wake_xyz[anchors]
                old=group.wake_xyz[group.wake_faces]
                new=xyz[group.wake_faces]
                old_n=np.cross(old[:,1]-old[:,0],old[:,2]-old[:,0])
                new_n=np.cross(new[:,1]-new[:,0],new[:,2]-new[:,0])
                valid &= bool(np.all(np.linalg.norm(new_n,axis=1)>1e-12*mesh.reference_chord**2)
                              and np.all(np.einsum("fi,fi->f",old_n,new_n)>0))
                candidate[group.name]=xyz
            reason="geometry"
            if valid and intersection_guard:
                audit = geometry_audit(current, candidate, materials, gates, declared=declared)
                reason = audit['reason']
                record['geometry_contacts'] = audit['detail']['contacts']
                record['geometry_reason'] = reason
                valid = reason is None
            if valid:
                break
            if targets is mixed:
                targets = plain
                record["accelerated"] = False
                aa.history.clear()
                continue
            if attempt<19:
                factor*=.5
        record["backtracking_factor"]=factor
        if not valid:
            status="blocked_"+reason
            break
        record["proposed_geometry_change"] = max(
            float(np.linalg.norm(candidate[g.name]-g.wake_xyz, axis=1).max()/mesh.reference_chord)
            for g in current.groups)
        record["step_rms"] = max(residual(g, candidate[g.name]-g.wake_xyz, mesh.reference_chord)
                                 for g in current.groups)
        current=with_wake_xyz(current,candidate)
    if status == "completed":
        for group in current.groups:
            if audit_nonadjacent_intersections(group.wake_xyz,group.wake_faces):
                status="invalid_self_intersection"
                break
    from .p1_steady_free_wake import mean_wake_velocity
    _, wakes = mean_wake_velocity(current,state,device=assembly_device,
        core_radius=core_radius, diffusion=diffusion)
    balance = _aggregate_balance_diagnostics(wakes, state["CL"])
    balance.update(filament_direction_residual=direction_error,
                   filament_normal_slip_rms=slip_rms)
    eng_checks = dict(record["engineering_checks"], geometry=(status == "completed"))
    engineering_converged = bool(status == "completed" and all(eng_checks.values()))
    line_ok = bool(status == "completed" and len(history) > 1 and map_error < geometry_tol
                   and eng_checks["contacts"]
                   and direction_error < direction_tol and slip_rms < slip_tol)
    slip_ok = balance["max_group_normal_slip_rms"] < slip_tol
    pressure_ok = balance["max_group_cp_jump_rms"] < cp_jump_tol
    balance_checks = dict(
        line=line_ok,
        direction=direction_error < direction_tol,
        filament_slip=slip_rms < slip_tol,
        slip=slip_ok,
        pressure=pressure_ok,
        area_slip=balance["area_normal_slip_rms"] < slip_tol,
        area_pressure=balance["area_cp_jump_rms"] < cp_jump_tol,
    )
    checks = dict(line=line_ok, map=eng_checks["map"],
                  step=eng_checks["step"],
                  inner=eng_checks["inner"],
                  slip=slip_ok,
                  pressure=pressure_ok)
    physical_equilibrium = bool(status == "completed" and all(checks.values()))
    record.update(wakes=wakes, engineering_checks=eng_checks,
                  balance_diagnostics=balance, balance_checks=balance_checks,
                  equilibrium_checks=checks)
    return dict(mesh=current,state=state,history=history,status=status,
                iterations=len(history)-1,
                converged=engineering_converged,
                engineering_converged=engineering_converged,
                physical_equilibrium=physical_equilibrium,
                balance_diagnostics=balance,
                engineering_tolerances=dict(geometry_tol=geometry_tol,
                                            load_cl_tol=load_cl_tol,
                                            load_cd_tol=load_cd_tol,
                                            load_cm_tol=load_cm_tol,
                                            load_window=load_window,
                                            min_backtrack_factor=min_backtrack_factor),
                seconds=time.perf_counter()-start,
                core_radius=core_radius,subdivisions=subdivisions,
                static_operators=static)
