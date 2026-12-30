"""Structured material-line wake coupled to the P1 weak wall."""
from dataclasses import replace
import copy
import time

import numpy as np

from .wake_far_field import wall_extension, residual
from .p1_closed_body import influence_block
from .p1_galerkin_wall import assemble_galerkin_multi
from .p1_lifting_g1 import _interpolation_basis
from .p1_lifting_g2 import _mesh, solve_multi
from .p1_steady_free_wake import prepare_wake_material, reassemble_wake_only, with_wake_xyz
from .p1_geometry_contact import (
    coplanar_overlap_area,
    _segment_triangle_t,
    outward_wall_normals,
    closest_wall_surface,
    prepare_wall_surface_torch,
    closest_wall_surface_torch,
)


def structured_wake(group):
    """Validate the generated rectangular or periodic-ring tensor-product wake topology."""
    count = len(group.wake_attachment_nodes)
    if count < 2 or len(group.wake_xyz) % count:
        raise ValueError("filament experiment requires a structured wake")
    grid = np.arange(len(group.wake_xyz)).reshape(-1, count)
    if group.material_station is not None:
        grid[0] = group.wake_attachment_nodes
    if len(grid) < 2 or not np.array_equal(np.sort(group.wake_attachment_nodes), np.arange(count)):
        raise ValueError("filament experiment requires an attached first wake row")
    n_rows_m1 = len(grid) - 1
    n_faces = len(group.wake_faces)
    is_periodic = (count >= 3 and n_faces == 2 * n_rows_m1 * count)
    if not is_periodic and n_faces != 2 * n_rows_m1 * (count - 1):
        raise ValueError("filament experiment requires the generated structured triangles")
    n_strips = count if is_periodic else (count - 1)
    expected = []
    for k in range(n_rows_m1):
        for j in range(n_strips):
            jn = (j + 1) % count if is_periodic else (j + 1)
            a, b, c, d = grid[k, j], grid[k + 1, j], grid[k + 1, jn], grid[k, jn]
            expected.extend(((a, b, c), (a, c, d)))
    cells = np.asarray(expected).reshape(-1, 2, 3)
    faces = group.wake_faces.reshape(-1, 2, 3)
    flipped = cells.reshape(-1, 6)[:, [0, 1, 5, 1, 2, 5]].reshape(-1, 2, 3)
    if not np.all(np.all(faces == cells, axis=(1, 2)) | np.all(faces == flipped, axis=(1, 2))):
        raise ValueError("filament experiment requires the generated structured triangles")
    basis = group.gamma_hat[grid]
    if not np.allclose(basis, basis[0], atol=1e-13, rtol=0):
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
    return replace(mesh, groups=tuple(groups), w1_partition=None)


def resample_structured_wake(mesh, wake_panels=8, wake_length=None):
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
        span_vec = points[-1] - points[0]
        if wake_length is not None and wake_length > 0.0:
            seg_len = np.linalg.norm(span_vec, axis=1, keepdims=True)
            scale = np.minimum(1.0, float(wake_length) / np.maximum(seg_len, 1e-12))
            span_vec = span_vec * scale
        rows = np.linspace(0., 1., wake_panels + 1)[:, None, None]
        xyz = (points[0] + rows * span_vec).reshape(-1, 3)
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
        scale=max(float(mesh.numerical_chord),float(np.ptp(xyz[used],axis=0).max()),1.)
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


def wake_ring_segments(group, gamma, subdivisions=1, *, core=None, diffusion=0., squire_diffusion=0., direction=None):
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
                               diffusion, np.r_[station[:-len(values)],s[-1]],
                               strength=strength, squire_diffusion=squire_diffusion)
            return starts, ends, strength, rc, nrays
        return starts, ends, strength, segment_cores(np.r_[np.tile(radii,len(grid)-1),edge,edge],
                                                      diffusion, station,
                                                      strength=strength, squire_diffusion=squire_diffusion)
    return starts,ends,strength


def segment_cores(radius, delta, s, *, strength=None, squire_diffusion=0.):
    if delta < 0 or squire_diffusion < 0 or np.any(np.asarray(radius) <= 0):
        raise ValueError("positive core radius and nonnegative diffusion required")
    eff_delta = float(delta)
    if squire_diffusion > 0. and strength is not None:
        eff_delta = eff_delta + float(squire_diffusion) * np.abs(np.asarray(strength, float))
    return np.sqrt(np.square(radius)+eff_delta*np.asarray(s))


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
        step = max(block, 4096) if str(device).startswith("cuda") else block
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
                  diffusion=0., squire_diffusion=0., local_chords=None, cached_wall=None, cached_wall_source=None,
                  point_groups=None, inter_group_core_scale=1.0, disks=(), disk_inflows=None,
                  symmetry=None):
    """Freestream + exact P1 wall finite difference + regularized ribbon wake.

    When point_groups is supplied alongside inter_group_core_scale > 1.0 on a
    multi-group mesh, filament segments from group A acting on evaluation points
    belonging to group B != A use a widened core radius (radii * inter_group_core_scale)
    to model viscous core thickening during inter-wake interaction.
    """
    points=np.asarray(points,float)
    if inter_group_core_scale < 1.0:
        raise ValueError("inter_group_core_scale must be >= 1.0")
    theta=np.deg2rad(state["alpha_deg"])
    direction=[np.cos(theta),0.,np.sin(theta)]
    diffusion_phys = float(diffusion) * float(mesh.numerical_chord)
    segments=[]
    index=0
    for group in mesh.groups:
        count=group.gamma_hat.shape[1]
        chord = mesh.numerical_chord if local_chords is None else np.asarray(local_chords[group.name])
        a,b,gamma,radii,nrays=wake_ring_segments(group,state["gamma"][index:index+count],subdivisions,
                                           core=core_radius*chord, diffusion=diffusion_phys,
                                           squire_diffusion=squire_diffusion,
                                           direction=direction)
        segments.append((group.name, a, b, gamma, radii, nrays))
        index+=count

    def _eval_wall(eval_points):
        wall=_mesh(mesh) if cached_wall is None else cached_wall
        mu=np.asarray(state["mu"])[mesh.dof_face]
        velocity=np.broadcast_to(direction,eval_points.shape).copy()
        step=step_fraction*mesh.numerical_chord
        if str(device).startswith("cuda"):
            from dataclasses import replace
            import torch
            from .p1_steady_free_wake import _potentials_at
            with torch.inference_mode():
                ep_t = torch.as_tensor(np.asarray(eval_points, float), dtype=torch.float64, device=device)
                eye_t = torch.eye(3, dtype=torch.float64, device=device)
                signs_t = torch.tensor([-1.0, 1.0], dtype=torch.float64, device=device)
                probes_t = (ep_t[:, None, None, :] + step * signs_t[None, None, :, None] * eye_t[None, :, None, :]).reshape(-1, 3)
                values_t = _potentials_at(
                    replace(mesh, groups=()), state, probes_t,
                    block=2048, backend="torch", device=device,
                    cached_wall=wall, cached_source=cached_wall_source,
                    return_tensor=True,
                )
                v_t = values_t.reshape(-1, 3, 2)
                velocity = ((v_t[:, :, 1] - v_t[:, :, 0]) / (2.0 * step)).detach().cpu().numpy()
        for axis in range(3) if not str(device).startswith("cuda") else ():
            offset=np.eye(3)[axis]*step
            for first in range(0,len(eval_points),32):
                p=eval_points[first:first+32]
                _,_,plus=influence_block(p+offset,wall)
                _,_,minus=influence_block(p-offset,wall)
                velocity[first:first+len(p),axis]+=np.einsum(
                    "bfa,fa->b",plus-minus,mu)/(2*step)
        dir_arr = np.asarray(direction, dtype=float)
        dv = velocity - dir_arr
        mag = np.linalg.norm(dv, axis=1)
        spike = mag > 1.5
        if np.any(spike):
            m_s = mag[spike]
            scale_s = (1.5 + 1.5 * np.tanh((m_s - 1.5) / 1.5)) / m_s
            velocity = velocity.copy()
            velocity[spike] = dir_arr + dv[spike] * scale_s[:, None]
        return velocity

    def _eval_wakes(eval_points, target_group=None):
        if not segments:
            return np.zeros_like(eval_points)
        if len(segments) == 1:
            gname, a, b, gamma, radii, nrays = segments[0]
            r_eff = (radii * inter_group_core_scale
                     if (target_group is not None and gname != target_group and inter_group_core_scale > 1.0)
                     else radii)
            return filament_velocity(eval_points, a, b, gamma, r_eff, rays=nrays, device=device)
        fin_a, fin_b, fin_g, fin_r = [], [], [], []
        ray_a, ray_b, ray_g, ray_r = [], [], [], []
        for gname, a, b, gamma, radii, nrays in segments:
            r_eff = (radii * inter_group_core_scale
                     if (target_group is not None and gname != target_group and inter_group_core_scale > 1.0)
                     else radii)
            cut = len(a) - nrays
            if cut > 0:
                fin_a.append(a[:cut]); fin_b.append(b[:cut]); fin_g.append(gamma[:cut]); fin_r.append(r_eff[:cut])
            if nrays > 0:
                ray_a.append(a[cut:]); ray_b.append(b[cut:]); ray_g.append(gamma[cut:]); ray_r.append(r_eff[cut:])
        all_a = np.concatenate(fin_a + ray_a)
        all_b = np.concatenate(fin_b + ray_b)
        all_g = np.concatenate(fin_g + ray_g)
        all_r = np.concatenate(fin_r + ray_r)
        total_rays = sum(len(x) for x in ray_a)
        return filament_velocity(eval_points, all_a, all_b, all_g, all_r, rays=total_rays, device=device)

    use_sym = bool(mesh.symmetry) if symmetry is None else bool(symmetry)

    def _eval_disk(eval_points):
        if not disks:
            return 0.0
        import torch
        from .actuator_disk import disk_exterior_velocity
        U_t = torch.tensor(direction, dtype=torch.float64, device=device)
        v_d = disk_exterior_velocity(
            mesh, disks, U_t, eval_points,
            symmetry=use_sym, inflows=disk_inflows,
            step_fraction=step_fraction, device=device,
        )
        return v_d.detach().cpu().numpy()

    use_inter_scale = (point_groups is not None and inter_group_core_scale > 1.0 and len(mesh.groups) > 1)
    if use_sym:
        from .p1_steady_free_wake import _symmetric_evaluate
        if not use_inter_scale:
            return _symmetric_evaluate(points, lambda ep: _eval_wall(ep) + _eval_wakes(ep) + _eval_disk(ep), mesh.numerical_chord)
        velocity = _symmetric_evaluate(points, lambda ep: _eval_wall(ep) + _eval_disk(ep), mesh.numerical_chord)
        pg = np.asarray(point_groups)
        for gname in dict.fromkeys(pg.tolist()):
            mask = pg == gname
            velocity[mask] += _symmetric_evaluate(
                points[mask], lambda ep, gn=gname: _eval_wakes(ep, gn), mesh.numerical_chord
            )
        return velocity
    if not use_inter_scale:
        return _eval_wall(points) + _eval_wakes(points) + _eval_disk(points)
    velocity = _eval_wall(points) + _eval_disk(points)
    pg = np.asarray(point_groups)
    for gname in dict.fromkeys(pg.tolist()):
        mask = pg == gname
        velocity[mask] += _eval_wakes(points[mask], gname)
    return velocity


def _group_attached_wall_mask(mesh, group, tol):
    """Mask wall triangles within 1-ring of this wake group's trailing-edge anchors."""
    n_faces = len(mesh.faces)
    mask = np.zeros(n_faces, dtype=bool)
    if n_faces == 0 or not len(group.wake_attachment_nodes):
        return mask
    anchors = np.asarray(group.wake_xyz, float)[group.wake_attachment_nodes]
    wall_xyz = np.asarray(mesh.xyz, float)
    a_min = anchors.min(axis=0) - tol
    a_max = anchors.max(axis=0) + tol
    cand_v = np.flatnonzero(np.all((wall_xyz >= a_min) & (wall_xyz <= a_max), axis=1))
    if not len(cand_v):
        return mask
    d2 = np.sum((wall_xyz[cand_v, None, :] - anchors[None, :, :]) ** 2, axis=2).min(axis=1)
    attached_v = cand_v[d2 <= tol * tol]
    if not len(attached_v):
        return mask
    vert_mask = np.zeros(len(wall_xyz), dtype=bool)
    vert_mask[attached_v] = True
    # Direct attachment faces
    ring0 = np.any(vert_mask[mesh.faces], axis=1)
    if not np.any(ring0):
        return mask
    # Expand 2 rings ONLY within this group's own wall faces so boolean-fused adjacent
    # boom/strut/fuselage/fin obstacle faces at junctions remain active for avoidance.
    own_mask = np.zeros(n_faces, dtype=bool)
    if len(group.face_ids):
        own_mask[np.asarray(group.face_ids, dtype=int)] = True
    else:
        own_mask[:] = True
    for _ in range(2):
        ring_faces = own_mask & np.any(vert_mask[mesh.faces], axis=1)
        if not np.any(ring_faces):
            break
        vert_mask[mesh.faces[ring_faces].ravel()] = True
    return ring0 | (own_mask & np.any(vert_mask[mesh.faces], axis=1))


def _query_wall_distance(points, wall_data, margin, *, excluded_mask=None, gpu_wall=None, mask_key=None):
    if gpu_wall is not None:
        return closest_wall_surface_torch(
            points, gpu_wall, margin=margin, excluded_mask=excluded_mask, mask_key=mask_key
        )
    triangles, unit_normals, tri_min, tri_max = wall_data
    return closest_wall_surface(
        points, triangles, unit_normals, tri_min, tri_max,
        margin=margin, excluded_mask=excluded_mask,
    )


def avoid_wall_velocity(points, velocity, wall_data, clearance, *, excluded_mask=None, protect_mask=None,
                        gpu_wall=None, mask_key=None):
    """Smoothly damp inward normal velocity near solid walls (zero discontinuous kick)."""
    if wall_data is None or clearance <= 0.0:
        return velocity, 0
    pts = np.asarray(points, float)
    vel = np.asarray(velocity, float)
    flat_pts = pts.reshape(-1, 3)
    flat_vel = vel.reshape(-1, 3).copy()
    margin = 2.0 * clearance
    if protect_mask is not None:
        prot = np.asarray(protect_mask, dtype=bool).reshape(-1)
        query_idx = np.flatnonzero(~prot)
    else:
        query_idx = np.arange(len(flat_pts))
    if not len(query_idx):
        return vel, 0
    active, signed_d, out_dir, _ = _query_wall_distance(
        flat_pts[query_idx], wall_data, margin,
        excluded_mask=excluded_mask, gpu_wall=gpu_wall, mask_key=mask_key,
    )
    hits = int(np.count_nonzero(active))
    if not hits:
        return vel, 0
    idx = query_idx[active]
    sd = signed_d[active]
    n_out = out_dir[active]
    v_loc = flat_vel[idx]
    t = np.clip((margin - sd) / clearance, 0.0, 1.0)
    w = t * t * (3.0 - 2.0 * t)
    vn = np.einsum("ij,ij->i", v_loc, n_out)
    inward = vn < 0.0
    if np.any(inward):
        v_loc[inward] -= (w[inward] * vn[inward])[:, None] * n_out[inward]
    flat_vel[idx] = v_loc
    return flat_vel.reshape(vel.shape), hits


def _project_segment_outside_wall(p0, p1, seg_lengths, wall_data, clearance, *,
                                  excluded_mask=None, protect_mask=None, gpu_wall=None, mask_key=None,
                                  ref_p1=None, trigger_clearance: float | None = None):
    """Idempotently push segment endpoints outward so samples (t=0.2..1.0) clear solid walls."""
    nxt = p1.copy()
    prot = np.zeros(len(nxt), dtype=bool) if protect_mask is None else np.asarray(protect_mask, dtype=bool)
    q_idx = np.flatnonzero(~prot)
    if not len(q_idx):
        return nxt, 0
    if trigger_clearance is None:
        c_trig = float(clearance) - 1e-12
        c_target = 1.08 * float(clearance)
    else:
        c_trig = float(trigger_clearance)
        c_target = 1.02 * float(clearance)
    hits = 0
    fracs = (0.2, 0.4, 0.6, 0.8, 1.0)
    # Two projection passes ensure chordal midpoints and endpoints both stay outside the clearance envelope.
    for _ in range(2):
        pushed = np.zeros(len(nxt), dtype=bool)
        p0_q = p0[q_idx]
        dp_q = nxt[q_idx] - p0_q
        samples = np.concatenate([p0_q + f * dp_q for f in fracs], axis=0)
        active_all, sd_all, n_all, _ = _query_wall_distance(
            samples, wall_data, c_target,
            excluded_mask=excluded_mask, gpu_wall=gpu_wall, mask_key=mask_key,
        )
        m_q = len(q_idx)
        n_f = len(fracs)
        active_f = active_all.reshape(n_f, m_q)
        sd_f = sd_all.reshape(n_f, m_q)
        n_f_arr = n_all.reshape(n_f, m_q, 3)
        worst_sd = np.full(m_q, np.inf, dtype=float)
        worst_n = np.zeros((m_q, 3), dtype=float)
        worst_t = np.ones(m_q, dtype=float)
        for fi, frac in enumerate(fracs):
            improve = active_f[fi] & (sd_f[fi] < c_trig) & (sd_f[fi] < worst_sd)
            if np.any(improve):
                worst_sd[improve] = sd_f[fi, improve]
                worst_n[improve] = n_f_arr[fi, improve]
                worst_t[improve] = frac
        need = worst_sd < c_trig
        if not np.any(need):
            break
        ii = q_idx[need]
        n_push = worst_n[need].copy()
        if ref_p1 is not None:
            very_close = worst_sd[need] < 0.15 * float(clearance)
            if np.any(very_close):
                ref_vec = np.asarray(ref_p1, float)[ii[very_close]] - p0[ii[very_close]]
                opp = np.einsum("ij,ij->i", ref_vec, n_push[very_close]) < -0.2 * float(clearance)
                if np.any(opp):
                    vc_idx = np.flatnonzero(very_close)[opp]
                    n_push[vc_idx] = -n_push[vc_idx]
        # Scale push by 1/t (capped) toward c_target so arclength rescaling stays strictly >= c_trig.
        lift = (c_target - worst_sd[need]) / np.maximum(worst_t[need], 0.35)
        nxt[ii] += lift[:, None] * n_push
        pushed[ii] = True
        hits += int(np.count_nonzero(need))
        if seg_lengths is not None:
            seg = nxt[pushed] - p0[pushed]
            seg_len = np.linalg.norm(seg, axis=1)
            good = seg_len > 1e-12
            p_idx = np.flatnonzero(pushed)[good]
            nxt[p_idx] = p0[p_idx] + (seg_lengths[p_idx] / seg_len[good])[:, None] * seg[good]
    return nxt, hits


def _coherent_ribbon_obstacle_project(
    out: np.ndarray,
    lengths: np.ndarray,
    wall_data,
    clearance: float,
    *,
    excluded_mask=None,
    bridge_weights=None,
    prev_grid_xyz=None,
    symmetry: bool = False,
) -> tuple[np.ndarray, int]:
    """Detect colliding/straddling wake quads and bypass each contiguous column run coherently."""
    triangles, _, tri_min, tri_max = wall_data
    n_rows, n_cols, _ = out.shape
    if n_rows < 2 or n_cols < 2 or len(triangles) == 0:
        return out, 0
    if excluded_mask is not None:
        keep_w = ~np.asarray(excluded_mask, dtype=bool)
        if not np.any(keep_w):
            return out, 0
        w_min = tri_min[keep_w]
        w_max = tri_max[keep_w]
    else:
        w_min = tri_min
        w_max = tri_max
    tol_clear = 0.45 * float(clearance)
    ref_xyz = out if prev_grid_xyz is None else prev_grid_xyz
    att_pts = out[0]
    hits = 0

    for k in range(n_rows - 1):
        prot = (bridge_weights[k] < 0.5) if bridge_weights is not None else np.zeros(n_cols, dtype=bool)
        col_obs_bounds: dict[int, list[float]] = {}
        for j in range(n_cols - 1):
            if bool(prot[j]) or bool(prot[j + 1]):
                continue
            q_pts = np.stack((out[k, j], out[k, j + 1], out[k + 1, j + 1], out[k + 1, j]), axis=0)
            q_lo = q_pts.min(axis=0) - tol_clear
            q_hi = q_pts.max(axis=0) + tol_clear
            cand = np.all((w_max >= q_lo) & (w_min <= q_hi), axis=1)
            if not np.any(cand):
                continue
            obs_lo = w_min[cand].min(axis=0)
            obs_hi = w_max[cand].max(axis=0)
            for cc in (j, j + 1):
                if cc not in col_obs_bounds:
                    col_obs_bounds[cc] = [float(obs_lo[1]), float(obs_hi[1]), float(obs_lo[2]), float(obs_hi[2])]
                else:
                    b = col_obs_bounds[cc]
                    b[0] = min(b[0], float(obs_lo[1]))
                    b[1] = max(b[1], float(obs_hi[1]))
                    b[2] = min(b[2], float(obs_lo[2]))
                    b[3] = max(b[3], float(obs_hi[2]))
        if not col_obs_bounds:
            continue

        # Group colliding columns into contiguous runs and pick ONE coherent bypass direction per run.
        sorted_cols = sorted(col_obs_bounds.keys())
        runs: list[list[int]] = []
        for cc in sorted_cols:
            if not runs or cc > runs[-1][-1] + 1:
                runs.append([cc])
            else:
                runs[-1].append(cc)

        for run in runs:
            hits += len(run)
            y_lo = min(col_obs_bounds[c][0] for c in run)
            y_hi = max(col_obs_bounds[c][1] for c in run)
            z_lo = min(col_obs_bounds[c][2] for c in run)
            z_hi = max(col_obs_bounds[c][3] for c in run)
            ref_z_mean = float(np.mean(ref_xyz[k + 1, run, 2]))
            att_z_mean = float(np.mean(att_pts[run, 2]))
            ref_y_mean = float(np.mean(ref_xyz[k + 1, run, 1]))
            up_d = (z_hi + clearance) - ref_z_mean
            dn_d = ref_z_mean - (z_lo - clearance)
            near_left_edge = run[0] <= 2
            near_right_edge = run[-1] >= n_cols - 3
            lat_pos_d = (y_hi + clearance) - ref_y_mean
            lat_neg_d = ref_y_mean - (y_lo - clearance)

            # Prefer the side already occupied by prev_grid_xyz when it clears or is closer.
            mode = "z_pos" if up_d <= dn_d else "z_neg"
            if ref_z_mean > z_hi + 0.1 * clearance:
                mode = "z_pos"
            elif ref_z_mean < z_lo - 0.1 * clearance:
                mode = "z_neg"
            elif abs(up_d - dn_d) <= 0.15 * clearance:
                mode = "z_pos" if (z_hi - att_z_mean) <= (att_z_mean - z_lo) else "z_neg"

            # Lateral bypass around a free-tip vertical fin only when strictly shorter than vertical bypass.
            best_z_d = up_d if mode == "z_pos" else dn_d
            if (near_right_edge and not near_left_edge and lat_pos_d < 0.72 * best_z_d and (z_hi - z_lo) > 1.3 * (y_hi - y_lo)):
                mode = "y_pos"
            elif (near_left_edge and not near_right_edge and lat_neg_d < 0.72 * best_z_d and (z_hi - z_lo) > 1.3 * (y_hi - y_lo)):
                mode = "y_neg"

            # Enforce mirror consistency when the sheet spans y = 0 symmetrically.
            if symmetry and run[0] + run[-1] == n_cols - 1 and mode in ("y_pos", "y_neg"):
                mode = "z_pos" if up_d <= dn_d else "z_neg"

            if mode == "z_pos":
                z_tgt = z_hi + clearance
                for cc in run:
                    if out[k + 1, cc, 2] < z_tgt:
                        out[k + 1, cc, 2] = z_tgt
                for off, wt in enumerate((0.85, 0.60, 0.35, 0.14), start=1):
                    for cc in (run[0] - off, run[-1] + off):
                        if 0 <= cc < n_cols and not bool(prot[cc]) and out[k + 1, cc, 2] < z_tgt:
                            out[k + 1, cc, 2] = (1.0 - wt) * out[k + 1, cc, 2] + wt * z_tgt
            elif mode == "z_neg":
                z_tgt = z_lo - clearance
                for cc in run:
                    if out[k + 1, cc, 2] > z_tgt:
                        out[k + 1, cc, 2] = z_tgt
                for off, wt in enumerate((0.85, 0.60, 0.35, 0.14), start=1):
                    for cc in (run[0] - off, run[-1] + off):
                        if 0 <= cc < n_cols and not bool(prot[cc]) and out[k + 1, cc, 2] > z_tgt:
                            out[k + 1, cc, 2] = (1.0 - wt) * out[k + 1, cc, 2] + wt * z_tgt
            elif mode == "y_pos":
                y_tgt = y_hi + clearance
                for cc in run:
                    if out[k + 1, cc, 1] < y_tgt:
                        out[k + 1, cc, 1] = y_tgt
            elif mode == "y_neg":
                y_tgt = y_lo - clearance
                for cc in run:
                    if out[k + 1, cc, 1] > y_tgt:
                        out[k + 1, cc, 1] = y_tgt

        # Re-project segment arclengths for row k+1 after coherent bypass.
        seg = out[k + 1] - out[k]
        seg_len = np.linalg.norm(seg, axis=1)
        good = seg_len > 1e-12
        out[k + 1, good] = out[k, good] + (lengths[k, good] / seg_len[good])[:, None] * seg[good]

    return out, hits


def _project_wake_grid_outside_wall(grid_xyz, lengths, wall_data, clearance, *,
                                    excluded_mask=None, bridge_weights=None, gpu_wall=None, mask_key=None,
                                    prev_grid_xyz=None, symmetry: bool = False):
    """Project a structured wake grid outside solid walls (column-locked coherent bypass + local SD cleanup)."""
    triangles, unit_normals, tri_min, tri_max = wall_data
    out = grid_xyz.copy()
    n_rows, n_cols, _ = out.shape
    orig_dirs = np.diff(grid_xyz, axis=0)
    orig_norms = np.maximum(np.linalg.norm(orig_dirs, axis=2), 1e-12)
    orig_unit = orig_dirs / orig_norms[:, :, None]
    if excluded_mask is not None:
        keep_w = ~np.asarray(excluded_mask, dtype=bool)
        if np.any(keep_w):
            w_min = tri_min[keep_w]
            w_max = tri_max[keep_w]
            w_nrm = unit_normals[keep_w]
        else:
            w_min = np.zeros((0, 3))
            w_max = np.zeros((0, 3))
            w_nrm = np.zeros((0, 3))
    else:
        w_min, w_max, w_nrm = tri_min, tri_max, unit_normals
    ref_xyz = out if prev_grid_xyz is None else prev_grid_xyz
    att_pts = out[0]
    is_vert_sheet = float(np.ptp(att_pts[:, 2])) > 2.0 * max(float(np.ptp(att_pts[:, 1])), 1e-12)
    ax_sp = 2 if is_vert_sheet else 1
    s0 = att_pts[:, ax_sp]
    ds0 = np.diff(s0)
    asc = len(ds0) == 0 or float(s0[-1] - s0[0]) >= 0.0
    min_ds = 0.25 * np.maximum(np.abs(ds0), 1e-5)
    span_w = max(float(np.ptp(s0)), 1e-3)
    blend_hw = max(0.18 * span_w, 4.5 * float(clearance))
    us = np.linspace(0.20, 1.0, 7)
    vs = np.array([0.0, 0.5, 1.0])
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    uu_f, vv_f = uu.ravel(), vv.ravel()
    hits = 0
    col_mode_lock: dict[int, str] = {}
    col_last_hit_row: dict[int, int] = {}

    for k in range(n_rows - 1):
        c_row = float(clearance)
        c_trig = c_row - 1e-12
        c_clear = 1.15 * c_row
        # Expire column bypass locks after an open-air row separates distinct bodies.
        for c_exp in [c_k for c_k, r_k in col_last_hit_row.items() if r_k < k - 1]:
            col_mode_lock.pop(c_exp, None)
            col_last_hit_row.pop(c_exp, None)
        # Re-anchor row k+1 onto shifted row k preserving exact material segment length.
        out[k + 1] = out[k] + lengths[k][:, None] * orig_unit[k]
        prot = (bridge_weights[k] < 0.5) if bridge_weights is not None else np.zeros(n_cols, dtype=bool)
        bypassed_cols = np.zeros(n_cols, dtype=bool)

        # Step A: Coherent-first vertical bypass on horizontal sheets with column-locked sign & 1/u_eff scaling.
        if len(w_min) > 0 and n_cols >= 2 and not is_vert_sheet:
            col_req: dict[int, list[float]] = {}
            for j in range(n_cols - 1):
                if bool(prot[j]) or bool(prot[j + 1]):
                    continue
                p00, p01, p11, p10 = out[k, j], out[k, j + 1], out[k + 1, j + 1], out[k + 1, j]
                q_lo = np.minimum(np.minimum(p00, p01), np.minimum(p10, p11)) - c_clear
                q_hi = np.maximum(np.maximum(p00, p01), np.maximum(p10, p11)) + c_clear
                cand_idx = np.flatnonzero(np.all((w_max >= q_lo) & (w_min <= q_hi), axis=1))
                if len(cand_idx) == 0:
                    continue
                b_pts = (
                    (1.0 - uu_f)[:, None] * (1.0 - vv_f)[:, None] * p00
                    + (1.0 - uu_f)[:, None] * vv_f[:, None] * p01
                    + uu_f[:, None] * (1.0 - vv_f)[:, None] * p10
                    + uu_f[:, None] * vv_f[:, None] * p11
                )
                d_lo = w_min[cand_idx][None, :, :] - b_pts[:, None, :]
                d_hi = b_pts[:, None, :] - w_max[cand_idx][None, :, :]
                d_box = np.linalg.norm(np.maximum(np.maximum(d_lo, d_hi), 0.0), axis=2)
                hit_sub = d_box.min(axis=0) < c_trig
                if not np.any(hit_sub):
                    continue
                hg = cand_idx[hit_sub]
                hit_pt_mask = np.any(d_box[:, hit_sub] < c_trig, axis=1)
                u_eff = max(float(np.min(uu_f[hit_pt_mask])), 0.38)
                hx0 = float(w_min[hg, 0].min())
                hx_end = float(np.max(out[-1, [j, j + 1], 0]))
                hy0, hy1 = float(w_min[hg, 1].min()) - c_row, float(w_max[hg, 1].max()) + c_row
                hz0, hz1 = float(w_min[hg, 2].min()) - 3.5 * c_row, float(w_max[hg, 2].max()) + 3.5 * c_row
                non_fin_hit = float(np.min(np.abs(w_nrm[hg, 1]))) <= 0.78
                sec_loc = (
                    (w_max[:, 0] >= hx0)
                    & (w_min[:, 0] <= float(w_max[hg, 0].max()))
                    & (w_max[:, 1] >= hy0)
                    & (w_min[:, 1] <= hy1)
                    & (w_max[:, 2] >= hz0)
                    & (w_min[:, 2] <= hz1)
                )
                sec_corr = (
                    (w_max[:, 0] >= hx0)
                    & (w_min[:, 0] <= hx_end)
                    & (w_max[:, 1] >= hy0)
                    & (w_min[:, 1] <= hy1)
                    & (w_max[:, 2] >= hz0)
                    & (w_min[:, 2] <= hz1)
                )
                if non_fin_hit:
                    horz_mask = np.abs(w_nrm[:, 1]) <= 0.78
                    sec_loc &= horz_mask
                    sec_corr &= horz_mask
                if np.any(sec_loc):
                    z_lo_s, z_hi_s = float(w_min[sec_loc, 2].min()), float(w_max[sec_loc, 2].max())
                else:
                    z_lo_s, z_hi_s = float(w_min[hg, 2].min()), float(w_max[hg, 2].max())
                if np.any(sec_corr):
                    z_lo_corr, z_hi_corr = float(w_min[sec_corr, 2].min()), float(w_max[sec_corr, 2].max())
                else:
                    z_lo_corr, z_hi_corr = z_lo_s, z_hi_s
                for cc in (j, j + 1):
                    zk = float(out[k, cc, 2])
                    req_up = zk + 1.10 * ((z_hi_s + c_clear) - zk) / u_eff
                    req_dn = zk + 1.10 * ((z_lo_s - c_clear) - zk) / u_eff
                    if cc not in col_req:
                        col_req[cc] = [req_up, req_dn, z_lo_corr, z_hi_corr, z_lo_s, z_hi_s]
                    else:
                        r = col_req[cc]
                        r[0], r[1] = max(r[0], req_up), min(r[1], req_dn)
                        r[2], r[3] = min(r[2], z_lo_corr), max(r[3], z_hi_corr)
                        r[4], r[5] = min(r[4], z_lo_s), max(r[5], z_hi_s)
            if col_req:
                runs: list[list[int]] = []
                for cc in sorted(col_req.keys()):
                    if not runs or cc > runs[-1][-1] + 2:
                        runs.append([cc])
                    else:
                        runs[-1].extend(range(runs[-1][-1] + 1, cc + 1))
                for run in runs:
                    act_r = [c for c in run if c in col_req]
                    hits += len(act_r)
                    z_lo_r = min(col_req[c][2] for c in act_r)
                    z_hi_r = max(col_req[c][3] for c in act_r)
                    z_lo_loc = float(np.mean([col_req[c][4] for c in act_r]))
                    z_hi_loc = float(np.mean([col_req[c][5] for c in act_r]))
                    z_mid_loc = 0.5 * (z_lo_loc + z_hi_loc)
                    out_k_z = float(np.mean(out[k, act_r, 2]))
                    ref_k_z = float(np.mean(ref_xyz[k, act_r, 2]))
                    ref_z = float(np.mean(ref_xyz[k + 1, act_r, 2]))
                    ref_mid_z = 0.5 * (ref_k_z + ref_z)
                    locked = [col_mode_lock[c] for c in act_r if c in col_mode_lock]
                    prop_mid_z = 0.5 * (out_k_z + float(np.mean(out[k + 1, act_r, 2])))
                    # Non-crossing incoming-wake rule overrides stale locks when both the reference
                    # and proposed midpoints lie on the opposite side of a separate downstream body.
                    if locked:
                        mode = "z_pos" if locked.count("z_pos") >= locked.count("z_neg") else "z_neg"
                        if mode == "z_pos" and out_k_z <= z_lo_loc + 0.10 * c_row and max(ref_mid_z, prop_mid_z) < z_mid_loc:
                            mode = "z_neg"
                        elif mode == "z_neg" and out_k_z >= z_hi_loc - 0.10 * c_row and min(ref_mid_z, prop_mid_z) > z_mid_loc:
                            mode = "z_pos"
                    else:
                        att_z_r = float(np.mean(att_pts[act_r, 2]))
                        if ref_mid_z >= z_hi_r - 0.1 * c_row:
                            mode = "z_pos"
                        elif ref_mid_z <= z_lo_r + 0.1 * c_row:
                            mode = "z_neg"
                        else:
                            mode = "z_pos" if (z_hi_r - att_z_r) <= (att_z_r - z_lo_r) else "z_neg"
                    for c_l in run:
                        col_mode_lock[c_l] = mode
                        col_last_hit_row[c_l] = k
                    # Per-column dihedral-following target with 1-neighbor envelope so both
                    # endpoints of every quad clear that quad's local obstacle.
                    idx_r = 0 if mode == "z_pos" else 1
                    act_y = np.asarray([float(att_pts[c, 1]) for c in act_r], dtype=float)
                    act_z = np.asarray([col_req[c][idx_r] for c in act_r], dtype=float)
                    if len(act_r) >= 2 and act_y[0] > act_y[-1]:
                        act_y = act_y[::-1]
                        act_z = act_z[::-1]
                    raw_tgt = {
                        c: (col_req[c][idx_r] if c in col_req else float(np.interp(float(att_pts[c, 1]), act_y, act_z)))
                        for c in run
                    }
                    z_col_tgt: dict[int, float] = {}
                    for ri, c_r in enumerate(run):
                        nbrs = [raw_tgt[run[rj]] for rj in range(max(0, ri - 1), min(len(run), ri + 2))]
                        z_col_tgt[c_r] = max(nbrs) if mode == "z_pos" else min(nbrs)
                    y_lo_r = float(min(att_pts[run[0], 1], att_pts[run[-1], 1]))
                    y_hi_r = float(max(att_pts[run[0], 1], att_pts[run[-1], 1]))
                    c_lo_end = run[0] if float(att_pts[run[0], 1]) <= float(att_pts[run[-1], 1]) else run[-1]
                    c_hi_end = run[-1] if c_lo_end == run[0] else run[0]
                    for cc in range(n_cols):
                        if bool(prot[cc]):
                            continue
                        yc = float(att_pts[cc, 1])
                        dy_o = 0.0 if (y_lo_r <= yc <= y_hi_r) else min(abs(yc - y_lo_r), abs(yc - y_hi_r))
                        if dy_o >= blend_hw:
                            continue
                        if cc in z_col_tgt:
                            z_tgt_c = z_col_tgt[cc]
                        elif yc < y_lo_r:
                            z_tgt_c = z_col_tgt[c_lo_end]
                        else:
                            z_tgt_c = z_col_tgt[c_hi_end]
                        wt_y = 1.0 if dy_o <= 0.0 else 0.5 * (1.0 + float(np.cos(np.pi * dy_o / blend_hw)))
                        goal = (1.0 - wt_y) * float(out[k + 1, cc, 2]) + wt_y * z_tgt_c
                        if (mode == "z_pos" and goal > out[k + 1, cc, 2]) or (mode == "z_neg" and goal < out[k + 1, cc, 2]):
                            out[k + 1, cc, 2] = goal
                            if wt_y >= 0.999:
                                bypassed_cols[cc] = True

        # Step B: Local signed-distance cleanup only on non-bypassed columns.
        loc_prot = prot | bypassed_cols
        out[k + 1], seg_hits = _project_segment_outside_wall(
            out[k], out[k + 1], lengths[k], wall_data, c_row,
            excluded_mask=excluded_mask, protect_mask=loc_prot, gpu_wall=gpu_wall, mask_key=mask_key,
        )
        hits += seg_hits
        # 2-pass idempotent quad face-probe signed-distance cleanup on non-bypassed spans.
        if n_cols > 1:
            span_prot = loc_prot[:-1] | loc_prot[1:]
            sq = np.flatnonzero(~span_prot)
            if len(sq):
                n_sq = len(sq)
                for _proj_pass in range(2):
                    span_mid = 0.5 * (out[k + 1, sq] + out[k + 1, sq + 1])
                    quad_ctr = 0.25 * (out[k, sq] + out[k, sq + 1] + out[k + 1, sq] + out[k + 1, sq + 1])
                    diag1_mid = 0.5 * (out[k, sq] + out[k + 1, sq + 1])
                    diag2_mid = 0.5 * (out[k, sq + 1] + out[k + 1, sq])
                    both = np.concatenate((span_mid, quad_ctr, diag1_mid, diag2_mid), axis=0)
                    act_b, sd_b, n_b, _ = _query_wall_distance(
                        both, wall_data, c_row,
                        excluded_mask=excluded_mask, gpu_wall=gpu_wall, mask_key=mask_key,
                    )
                    need_all = act_b & (sd_b < c_row)
                    if not np.any(need_all):
                        break
                    best_mag = np.zeros(n_cols, dtype=float)
                    best_vec = np.zeros_like(out[k + 1])
                    pushed = np.zeros(n_cols, dtype=bool)
                    for sl_idx in (
                        slice(0, n_sq),
                        slice(n_sq, 2 * n_sq),
                        slice(2 * n_sq, 3 * n_sq),
                        slice(3 * n_sq, 4 * n_sq),
                    ):
                        need = need_all[sl_idx]
                        if not np.any(need):
                            continue
                        js = sq[need]
                        deficits = c_row - sd_b[sl_idx][need]
                        n_need = n_b[sl_idx][need]
                        hits += int(np.count_nonzero(need))
                        for idx_n in range(len(js)):
                            j0 = int(js[idx_n])
                            mag = float(deficits[idx_n])
                            vec = mag * n_need[idx_n]
                            if mag > best_mag[j0]:
                                best_mag[j0] = mag
                                best_vec[j0] = vec
                                pushed[j0] = True
                            if mag > best_mag[j0 + 1]:
                                best_mag[j0 + 1] = mag
                                best_vec[j0 + 1] = vec
                                pushed[j0 + 1] = True
                    if not np.any(pushed):
                        break
                    out[k + 1, pushed] += best_vec[pushed]
                    seg_p = out[k + 1, pushed] - out[k, pushed]
                    seg_p_l = np.linalg.norm(seg_p, axis=1)
                    good_p = seg_p_l > 1e-12
                    p_idx = np.flatnonzero(pushed)[good_p]
                    out[k + 1, p_idx] = out[k, p_idx] + (lengths[k, p_idx] / seg_p_l[good_p])[:, None] * seg_p[good_p]

        # Step C: Enforce symmetric spanwise coordinate monotonicity & streamwise progress floor.
        if n_cols >= 2:
            vals = out[k + 1, :, ax_sp].copy()
            if symmetry and not is_vert_sheet and abs(float(s0[0]) + float(s0[-1])) <= 1e-5 * span_w:
                mid_i = n_cols // 2
                if n_cols % 2 == 1:
                    vals[mid_i] = 0.0
                    for c_r in range(mid_i + 1, n_cols):
                        vals[c_r] = max(vals[c_r], vals[c_r - 1] + min_ds[c_r - 1])
                    for c_l in range(mid_i - 1, -1, -1):
                        vals[c_l] = min(vals[c_l], vals[c_l + 1] - min_ds[c_l])
                else:
                    half_g = 0.5 * min_ds[mid_i - 1]
                    vals[mid_i] = max(vals[mid_i], half_g)
                    vals[mid_i - 1] = min(vals[mid_i - 1], -half_g)
                    for c_r in range(mid_i + 1, n_cols):
                        vals[c_r] = max(vals[c_r], vals[c_r - 1] + min_ds[c_r - 1])
                    for c_l in range(mid_i - 2, -1, -1):
                        vals[c_l] = min(vals[c_l], vals[c_l + 1] - min_ds[c_l])
            else:
                for c_m in range(1, n_cols):
                    if asc:
                        vals[c_m] = max(vals[c_m], vals[c_m - 1] + min_ds[c_m - 1])
                    else:
                        vals[c_m] = min(vals[c_m], vals[c_m - 1] - min_ds[c_m - 1])
            out[k + 1, :, ax_sp] = vals
        if symmetry and not is_vert_sheet and abs(float(s0[0]) + float(s0[-1])) <= 1e-3 * span_w:
            out[k + 1] = 0.5 * (out[k + 1] + out[k + 1, ::-1] * np.array([1.0, -1.0, 1.0]))
            if n_cols % 2 == 1:
                out[k + 1, n_cols // 2, 1] = 0.0
        seg = out[k + 1] - out[k]
        seg[:, 0] = np.maximum(seg[:, 0], 0.35 * lengths[k])
        seg_l = np.maximum(np.linalg.norm(seg, axis=1), 1e-12)
        out[k + 1] = out[k] + (lengths[k] / seg_l)[:, None] * seg
    return out, hits


def line_target_with_wall_avoidance(xyz, velocity, lengths, wall_data=None, clearance=0.0, *,
                                    excluded_mask=None, bridge_weights=None, gpu_wall=None, mask_key=None,
                                    symmetry: bool = False):
    """Integrate segment directions downstream with arclength preservation and near-wall slip."""
    target = line_target(xyz, velocity, lengths)
    if wall_data is None or clearance <= 0.0:
        return target, 0
    return _project_wake_grid_outside_wall(
        target, lengths, wall_data, clearance,
        excluded_mask=excluded_mask, bridge_weights=bridge_weights,
        gpu_wall=gpu_wall, mask_key=mask_key,
        prev_grid_xyz=xyz, symmetry=symmetry,
    )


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


def _deflect_wall_violations(current, candidate, violations, grids, lengths, wall_unit, clearance_len, mirror=None, *, wall_tris=None):
    """Push only the vertices of wake faces that penetrated a wall along that wall's outward normal."""
    if not violations:
        return False
    group_map = {g.name: g for g in current.groups}
    wall_ctrs = None if wall_tris is None else np.asarray(wall_tris, float).mean(axis=1)
    c_ref = float(current.numerical_chord)
    pushes = {}
    counts = {}
    base_push = max(0.65 * clearance_len, 2.5e-3 * c_ref)
    by_key: dict[tuple[str, int], list[tuple[np.ndarray, float, float]]] = {}
    for v in violations:
        gname = v.get("group")
        wface = v.get("wake_face")
        wall_f = v.get("wall_face")
        if str(v.get("kind", "")).startswith("strand_"):
            continue
        if gname not in group_map or wface is None or wall_f is None:
            continue
        group = group_map[gname]
        anchors = set(int(a) for a in group.wake_attachment_nodes)
        wf_i = int(wface)
        wl_i = int(wall_f)
        if wf_i < 0 or wl_i < 0 or wf_i >= len(group.wake_faces) or wl_i >= len(wall_unit):
            continue
        n_out = wall_unit[wl_i]
        depth = max(float(v.get("depth", 0.0)), 0.0)
        # Cap single deflection to avoid jumping across an airfoil; iterate gently instead.
        mag = min(max(depth + 0.25 * clearance_len, base_push), max(2.0 * clearance_len, 0.10 * c_ref))
        up_side = 0.0
        if wall_ctrs is not None:
            wf_pts = candidate[gname][group.wake_faces[wf_i]]
            p_up = wf_pts[int(np.argmin(wf_pts[:, 0]))]
            up_side = float(np.dot(p_up - wall_ctrs[wl_i], n_out))
        for node in group.wake_faces[wf_i]:
            node = int(node)
            if node in anchors:
                continue
            by_key.setdefault((gname, node), []).append((n_out, mag, up_side))
    for key, entries in by_key.items():
        if len(entries) >= 2 and wall_ctrs is not None:
            near_entries = [e for e in entries if e[2] >= -1e-4 * c_ref]
            if near_entries:
                entries = near_entries
        vec = np.zeros(3, dtype=float)
        for n_out, mag, _ in entries:
            vec += mag * n_out
        pushes[key] = vec
        counts[key] = len(entries)
    if not pushes:
        return False
    touched = set()
    for (gname, node), vec in pushes.items():
        candidate[gname][node] = candidate[gname][node] + vec / counts[(gname, node)]
        touched.add(gname)
    if mirror is not None and current.groups:
        g_order = [g.name for g in current.groups]
        splits = np.cumsum([len(candidate[nm]) for nm in g_order])[:-1]
        stacked = np.vstack([candidate[nm] for nm in g_order])
        if len(stacked) == len(mirror):
            stacked = 0.5 * (stacked + stacked[mirror] * np.array([1.0, -1.0, 1.0]))
            for nm, chunk in zip(g_order, np.split(stacked, splits)):
                candidate[nm] = chunk
            touched = set(g_order)
    # Restore exact segment arclengths downstream of any deflected node.
    for gname in touched:
        group = group_map[gname]
        grid = grids[gname]
        gxyz = candidate[gname][grid].copy()
        seg_lens = lengths[gname]
        for k in range(len(gxyz) - 1):
            seg = gxyz[k + 1] - gxyz[k]
            nrm = np.linalg.norm(seg, axis=1)
            good = nrm > 1e-12
            gxyz[k + 1, good] = gxyz[k, good] + (seg_lens[k, good] / nrm[good])[:, None] * seg[good]
        candidate[gname][grid] = gxyz
        candidate[gname][group.wake_attachment_nodes] = group.wake_xyz[group.wake_attachment_nodes]
    return True


def _untwist_ribbon_folds(current, candidate, audit_res, grids, lengths, mirror=None):
    """Locally untwist sub-grid tip/junction filament folds on affected downstream rows while preserving arclengths."""
    reason = audit_res.get("reason")
    if reason not in ("intersection", "fold", "geometry"):
        return False
    group_map = {g.name: g for g in current.groups}
    hit_cols_by_g: dict[str, set[int]] = {}
    min_row_by_g: dict[str, int] = {}

    if reason == "intersection":
        ip = (audit_res.get("detail", {}).get("contacts", {}) or {}).get("intersection_pair")
        if not ip or len(ip) < 2:
            return False
        for gname, wface in ip:
            if gname not in group_map:
                continue
            g = group_map[gname]
            grid = grids[gname]
            n_rows, n_cols = grid.shape
            v2rc = {int(grid[r, c]): (r, c) for c in range(n_cols) for r in range(n_rows)}
            wf = int(wface)
            if 0 <= wf < len(g.wake_faces):
                for nid in g.wake_faces[wf]:
                    rc = v2rc.get(int(nid))
                    if rc is not None:
                        r0, c0 = rc
                        if r0 > 0:
                            min_row_by_g[gname] = min(min_row_by_g.get(gname, n_rows - 1), r0)
                        for cc in range(max(0, c0 - 2), min(n_cols, c0 + 3)):
                            hit_cols_by_g.setdefault(gname, set()).add(cc)
    else:
        for gname, ginfo in (audit_res.get("detail", {}).get("groups", {}) or {}).items():
            if gname not in group_map or "fold_cos_min" not in ginfo:
                continue
            g = group_map[gname]
            grid = grids[gname]
            n_rows, n_cols = grid.shape
            v2rc = {int(grid[r, c]): (r, c) for c in range(n_cols) for r in range(n_rows)}
            old_t = g.wake_xyz[g.wake_faces]
            new_t = candidate[gname][g.wake_faces]
            n0 = np.cross(old_t[:, 1] - old_t[:, 0], old_t[:, 2] - old_t[:, 0])
            n1 = np.cross(new_t[:, 1] - new_t[:, 0], new_t[:, 2] - new_t[:, 0])
            a1 = np.linalg.norm(n1, axis=1)
            n0 /= np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-30)
            n1 /= np.maximum(a1[:, None], 1e-30)
            bad_f = np.flatnonzero((np.einsum("fi,fi->f", n0, n1) < 0.30) | (a1 <= 1e-12 * current.numerical_chord**2))
            for wf in bad_f:
                for nid in g.wake_faces[int(wf)]:
                    rc = v2rc.get(int(nid))
                    if rc is not None:
                        r0, c0 = rc
                        if r0 > 0:
                            min_row_by_g[gname] = min(min_row_by_g.get(gname, n_rows - 1), r0)
                        for cc in range(max(0, c0 - 2), min(n_cols, c0 + 3)):
                            hit_cols_by_g.setdefault(gname, set()).add(cc)

    if not hit_cols_by_g:
        return False

    for gname, cols in hit_cols_by_g.items():
        group = group_map[gname]
        grid = grids[gname]
        n_rows, n_cols = grid.shape
        if n_cols < 2:
            continue
        r_start = max(1, min_row_by_g.get(gname, 1) - 1)
        c_lo = max(0, min(cols) - 4)
        c_hi = min(n_cols - 1, max(cols) + 4)
        gxyz = candidate[gname][grid].copy()
        seg_lens = lengths[gname]
        ax_sp = 2 if float(np.ptp(gxyz[0, :, 2])) > 2.0 * max(float(np.ptp(gxyz[0, :, 1])), 1e-12) else 1
        ax_orth = 3 - ax_sp
        s_te = gxyz[0, :, ax_sp]
        asc = float(s_te[-1] - s_te[0]) >= 0.0
        d_te = np.abs(np.diff(s_te))

        nxt = gxyz.copy()
        for r in range(r_start, n_rows):
            w_r = 0.35 * min(1.0, 0.5 * (r - r_start + 1))
            cur_r = nxt[r].copy()
            for _jac in range(2):
                tmp_r = cur_r.copy()
                for cc in range(max(1, c_lo), min(n_cols - 1, c_hi + 1)):
                    avg_nb = 0.5 * (cur_r[cc - 1] + cur_r[cc + 1])
                    tmp_r[cc] = (1.0 - w_r) * cur_r[cc] + w_r * avg_nb
                if c_lo == 0 and n_cols >= 2:
                    par_0 = tmp_r[1] + (gxyz[0, 0] - gxyz[0, 1])
                    tmp_r[0] = (1.0 - w_r) * cur_r[0] + w_r * par_0
                if c_hi == n_cols - 1 and n_cols >= 2:
                    par_e = tmp_r[-2] + (gxyz[0, -1] - gxyz[0, -2])
                    tmp_r[-1] = (1.0 - w_r) * cur_r[-1] + w_r * par_e
                cur_r = tmp_r
            nxt[r] = cur_r

            # Symmetrized monotone spanwise uncrossing across [c_lo..c_hi] + orthogonal transverse smoothing
            if c_hi > c_lo:
                vals_orig = nxt[r, c_lo : c_hi + 1, ax_sp].copy()
                vals = vals_orig.copy()
                gaps = 0.25 * np.maximum(d_te[c_lo:c_hi], 1e-6 * current.numerical_chord)
                if not asc:
                    vals = -vals
                fwd = vals.copy()
                for k_c in range(1, len(fwd)):
                    if fwd[k_c] < fwd[k_c - 1] + gaps[k_c - 1]:
                        fwd[k_c] = fwd[k_c - 1] + gaps[k_c - 1]
                bwd = vals.copy()
                for k_c in range(len(bwd) - 2, -1, -1):
                    if bwd[k_c] > bwd[k_c + 1] - gaps[k_c]:
                        bwd[k_c] = bwd[k_c + 1] - gaps[k_c]
                fixed_v = 0.5 * (fwd + bwd)
                if not asc:
                    fixed_v = -fixed_v
                crossed = np.abs(fixed_v - vals_orig) > 1e-12 * current.numerical_chord
                nxt[r, c_lo : c_hi + 1, ax_sp] = fixed_v
                if np.any(crossed):
                    orth_row = nxt[r, :, ax_orth].copy()
                    for off_c in np.flatnonzero(crossed):
                        cc = c_lo + int(off_c)
                        if 0 < cc < n_cols - 1:
                            orth_row[cc] = 0.5 * (nxt[r, cc - 1, ax_orth] + nxt[r, cc + 1, ax_orth])
                    nxt[r, :, ax_orth] = orth_row
        gxyz = nxt
        for k in range(max(0, r_start - 1), n_rows - 1):
            seg = gxyz[k + 1] - gxyz[k]
            nrm = np.linalg.norm(seg, axis=1)
            good = nrm > 1e-12
            gxyz[k + 1, good] = gxyz[k, good] + (seg_lens[k, good] / nrm[good])[:, None] * seg[good]
        candidate[gname][grid] = gxyz
        candidate[gname][group.wake_attachment_nodes] = group.wake_xyz[group.wake_attachment_nodes]

    if mirror is not None:
        g_names = [g.name for g in current.groups]
        splits = np.cumsum([len(candidate[nm]) for nm in g_names])[:-1]
        stacked = np.vstack([candidate[nm] for nm in g_names])
        stacked = 0.5 * (stacked + stacked[mirror] * np.array([1.0, -1.0, 1.0]))
        for nm, chunk in zip(g_names, np.split(stacked, splits)):
            g_obj = group_map[nm]
            chunk[g_obj.wake_attachment_nodes] = g_obj.wake_xyz[g_obj.wake_attachment_nodes]
            candidate[nm] = chunk
    return True


def compute_adaptive_wake_chords(
    physical_mesh,
    working_mesh=None,
    *,
    core_radius: float = 0.035,
    subdivisions: int = 6,
    ribbon_spacing_floor_scale: float = 0.55,
    min_core_ref_ratio: float = 0.012,
    max_core_ref_ratio: float = 0.12,
) -> dict[str, np.ndarray]:
    """Compute per-station effective chord scaling for adaptive vortex-core radii.

    For each lifting group TE station j:
      1. Extracts the connected airfoil cross-section ring lying on the local
         spanwise-normal plane through TE vertex j (restricted to that group's
         own wall faces so overlapping wings/tails/fuselages never pollute c_local).
      2. Linearly interpolates across fuselage smooth-wall-contact bridge stations
         between adjacent wing-root TE chords.
      3. Applies the filament ribbon-spacing floor:
         r_c0[j] = clip(max(core_radius * c_local[j], floor_scale * ds_ribbon[j]),
                        min_core_ref_ratio * c_ref, max_core_ref_ratio * c_ref).
      4. Enforces exact bilateral y <-> -y symmetry when ``physical_mesh.symmetry``.

    Returns ``{group.name: r_c0 / core_radius}`` so ``core_radius * local_chords[name]``
    equals the physical initial core radius at every TE station.
    """
    from collections import deque

    if core_radius <= 0.0:
        raise ValueError("core_radius must be strictly positive")
    if not isinstance(subdivisions, int) or subdivisions < 1:
        raise ValueError("subdivisions must be a positive integer")
    if ribbon_spacing_floor_scale < 0.0 or min_core_ref_ratio <= 0.0 or min_core_ref_ratio > max_core_ref_ratio:
        raise ValueError("invalid adaptive vortex core bounds")

    w_mesh = physical_mesh if working_mesh is None else working_mesh
    c_ref_phys = float(physical_mesh.numerical_chord)
    c_ref_work = float(w_mesh.numerical_chord)
    eps_p = 1e-6 * c_ref_phys
    wall_xyz = np.asarray(physical_mesh.xyz, dtype=np.float64)
    all_faces = np.asarray(physical_mesh.faces, dtype=np.int64)

    w_group_map = {g.name: g for g in w_mesh.groups}
    rc0_by_group: dict[str, np.ndarray] = {}
    te_by_group: dict[str, np.ndarray] = {}

    for group in physical_mesh.groups:
        grid = structured_wake(group)
        te_nodes = grid[0]
        m_st = len(te_nodes)
        te_xyz = np.asarray(group.wake_xyz, dtype=np.float64)[te_nodes]
        te_by_group[group.name] = te_xyz

        g_face_ids = np.asarray(group.face_ids, dtype=np.int64) if len(group.face_ids) else np.arange(len(all_faces))
        g_faces = all_faces[g_face_ids]
        n_gf = len(g_faces)

        # Build vertex -> local face adjacency once per group.
        v2f: dict[int, list[int]] = {}
        for lf in range(n_gf):
            a, b, c = int(g_faces[lf, 0]), int(g_faces[lf, 1]), int(g_faces[lf, 2])
            v2f.setdefault(a, []).append(lf)
            v2f.setdefault(b, []).append(lf)
            v2f.setdefault(c, []).append(lf)

        # Resolve global wall vertex index for each TE station.
        wwi = getattr(group, "wake_wall_indices", None)
        if wwi is not None:
            wall_v = np.asarray(wwi, dtype=np.int64)[te_nodes]
        else:
            cand_v = np.array(sorted(v2f.keys()), dtype=np.int64)
            cand_xyz = wall_xyz[cand_v]
            wall_v = np.empty(m_st, dtype=np.int64)
            for j in range(m_st):
                wall_v[j] = cand_v[int(np.argmin(np.sum((cand_xyz - te_xyz[j]) ** 2, axis=1)))]

        has_bridge = group.contact_pairs is not None and len(group.contact_pairs) > 0
        bridge_mask = (
            (np.count_nonzero(group.gamma_hat[te_nodes], axis=1) > 1)
            if has_bridge
            else np.zeros(m_st, dtype=bool)
        )
        c_local = np.full(m_st, float(group.chord), dtype=np.float64)
        used_v_arr = np.fromiter(v2f.keys(), dtype=np.int64, count=len(v2f))
        used_xyz = wall_xyz[used_v_arr]

        for j in range(m_st):
            if bridge_mask[j]:
                continue
            j0 = max(0, j - 1)
            j1 = min(m_st - 1, j + 1)
            t_vec = te_xyz[j1] - te_xyz[j0]
            t_norm = float(np.linalg.norm(t_vec))
            t_hat = (t_vec / t_norm) if t_norm > 1e-12 * c_ref_phys else np.array([0.0, 1.0, 0.0], dtype=np.float64)

            p0 = te_xyz[j]
            u_all = np.zeros(len(wall_xyz), dtype=np.float64)
            u_all[used_v_arr] = (used_xyz - p0) @ t_hat
            u_tri = u_all[g_faces]
            crossing = (u_tri.min(axis=1) <= eps_p) & (u_tri.max(axis=1) >= -eps_p)

            seed_v = int(wall_v[j])
            seed_faces = [lf for lf in v2f.get(seed_v, ()) if crossing[lf]]
            if not seed_faces:
                continue

            visited = set(seed_faces)
            queue = deque(seed_faces)
            while queue:
                lf = queue.popleft()
                for v in (int(g_faces[lf, 0]), int(g_faces[lf, 1]), int(g_faces[lf, 2])):
                    for nf in v2f.get(v, ()):
                        if crossing[nf] and nf not in visited:
                            visited.add(nf)
                            queue.append(nf)

            x_lim = float(p0[0]) + 1e-5 * c_ref_phys
            x_min_ring = float("inf")
            for lf in visited:
                vs = (int(g_faces[lf, 0]), int(g_faces[lf, 1]), int(g_faces[lf, 2]))
                for a, b in ((vs[0], vs[1]), (vs[1], vs[2]), (vs[2], vs[0])):
                    ua, ub = float(u_all[a]), float(u_all[b])
                    if abs(ua) <= eps_p:
                        xa = float(wall_xyz[a, 0])
                        if xa <= x_lim and xa < x_min_ring:
                            x_min_ring = xa
                    if abs(ub) <= eps_p:
                        xb = float(wall_xyz[b, 0])
                        if xb <= x_lim and xb < x_min_ring:
                            x_min_ring = xb
                    if (ua < -eps_p and ub > eps_p) or (ua > eps_p and ub < -eps_p):
                        t_frac = ua / (ua - ub)
                        xp = float(wall_xyz[a, 0] + t_frac * (wall_xyz[b, 0] - wall_xyz[a, 0]))
                        if xp <= x_lim and xp < x_min_ring:
                            x_min_ring = xp
            if np.isfinite(x_min_ring):
                c_val = float(p0[0]) - x_min_ring
                if c_val > 1e-6 * c_ref_phys:
                    c_local[j] = c_val

        # Prevent tip-cap grazing planes from shrinking tip-end cores below adjacent strip chord.
        if m_st >= 3:
            if not bridge_mask[0] and not bridge_mask[1]:
                c_local[0] = max(c_local[0], c_local[1])
            if not bridge_mask[-1] and not bridge_mask[-2]:
                c_local[-1] = max(c_local[-1], c_local[-2])

        # Interpolate across fuselage smooth-wall-contact bridge stations from wing roots.
        if np.any(bridge_mask):
            b_idx = np.flatnonzero(bridge_mask)
            s_start = 0
            while s_start < len(b_idx):
                s_end = s_start
                while s_end + 1 < len(b_idx) and b_idx[s_end + 1] == b_idx[s_end] + 1:
                    s_end += 1
                left = int(b_idx[s_start]) - 1
                right = int(b_idx[s_end]) + 1
                if left >= 0 and right < m_st:
                    c_l, c_r = float(c_local[left]), float(c_local[right])
                    for k in range(left + 1, right):
                        frac = (k - left) / float(right - left)
                        c_local[k] = (1.0 - frac) * c_l + frac * c_r
                elif left >= 0:
                    c_local[b_idx[s_start] : b_idx[s_end] + 1] = float(c_local[left])
                elif right < m_st:
                    c_local[b_idx[s_start] : b_idx[s_end] + 1] = float(c_local[right])
                s_start = s_end + 1

        # Ribbon-spacing floor evaluated on working mesh (Göthert-scaled when M > 0).
        wg = w_group_map[group.name]
        te_w = np.asarray(wg.wake_xyz, dtype=np.float64)[grid[0]]
        if m_st >= 2:
            seg_d = np.linalg.norm(np.diff(te_w, axis=0), axis=1)
            ds_te = np.empty(m_st, dtype=np.float64)
            ds_te[0] = seg_d[0]
            ds_te[-1] = seg_d[-1]
            if m_st > 2:
                ds_te[1:-1] = 0.5 * (seg_d[:-1] + seg_d[1:])
        else:
            ds_te = np.zeros(m_st, dtype=np.float64)
        ds_ribbon = ds_te / float(max(int(subdivisions), 1))

        hi_rc0 = np.maximum(float(max_core_ref_ratio) * c_ref_work, float(core_radius) * c_local)
        rc0 = np.clip(
            np.maximum(float(core_radius) * c_local, float(ribbon_spacing_floor_scale) * ds_ribbon),
            float(min_core_ref_ratio) * c_ref_work,
            hi_rc0,
        )
        rc0_by_group[group.name] = rc0

    # Enforce exact bilateral y <-> -y symmetry across single self-symmetric or mirrored twin groups.
    if physical_mesh.symmetry:
        tol_sym = 1e-5 * c_ref_phys
        gnames = list(rc0_by_group.keys())
        paired: set[str] = set()
        for gn in gnames:
            if gn in paired:
                continue
            te_a = te_by_group[gn]
            if len(te_a) >= 2 and abs(te_a[0, 1] + te_a[-1, 1]) <= tol_sym and abs(te_a[0, 1] - te_a[-1, 1]) > tol_sym:
                if np.allclose(te_a * np.array([1.0, -1.0, 1.0]), te_a[::-1], atol=tol_sym, rtol=0.0):
                    r_a = rc0_by_group[gn]
                    rc0_by_group[gn] = 0.5 * (r_a + r_a[::-1])
                    paired.add(gn)
                    continue
            te_a_mir = te_a * np.array([1.0, -1.0, 1.0])
            for gm in gnames:
                if gm == gn or gm in paired:
                    continue
                te_b = te_by_group[gm]
                if len(te_b) != len(te_a):
                    continue
                if np.allclose(te_a_mir, te_b, atol=tol_sym, rtol=0.0):
                    r_avg = 0.5 * (rc0_by_group[gn] + rc0_by_group[gm])
                    rc0_by_group[gn] = r_avg
                    rc0_by_group[gm] = r_avg.copy()
                    paired.add(gn)
                    paired.add(gm)
                    break
                if np.allclose(te_a_mir, te_b[::-1], atol=tol_sym, rtol=0.0):
                    r_avg = 0.5 * (rc0_by_group[gn] + rc0_by_group[gm][::-1])
                    rc0_by_group[gn] = r_avg
                    rc0_by_group[gm] = r_avg[::-1].copy()
                    paired.add(gn)
                    paired.add(gm)
                    break

    return {name: rc0 / float(core_radius) for name, rc0 in rc0_by_group.items()}


def _split_group_near_far(group, k_nw: int):
    """Split a structured wake group into near-wake doublet buffer (rows 0..k_nw) and far-wake filament group (rows k_nw..N)."""
    grid = structured_wake(group)
    n_rows, n_cols = grid.shape
    n_panels = n_rows - 1
    if k_nw >= n_panels:
        return group, None
    if k_nw < 1:
        raise ValueError(f"{group.name}: near_wake_rows must be >= 1, got {k_nw}")
    near_grid = grid[: k_nw + 1]
    near_ids = near_grid.ravel()
    n_map = np.full(len(group.wake_xyz), -1, dtype=int)
    n_map[near_ids] = np.arange(len(near_ids))
    face_split = 2 * k_nw * (n_cols - 1)
    near_g = replace(
        group,
        wake_xyz=group.wake_xyz[near_ids],
        wake_faces=n_map[group.wake_faces[:face_split]],
        gamma_hat=group.gamma_hat[near_ids],
        wake_attachment_nodes=n_map[group.wake_attachment_nodes],
        material_station=None if group.material_station is None else group.material_station[near_ids],
        wake_wall_indices=None if group.wake_wall_indices is None else group.wake_wall_indices[near_ids],
    )
    far_grid = grid[k_nw:]
    far_ids = far_grid.ravel()
    f_map = np.full(len(group.wake_xyz), -1, dtype=int)
    f_map[far_ids] = np.arange(len(far_ids))
    far_g = replace(
        group,
        wake_xyz=group.wake_xyz[far_ids],
        wake_faces=f_map[group.wake_faces[face_split:]],
        gamma_hat=group.gamma_hat[far_ids],
        wake_attachment_nodes=np.arange(n_cols, dtype=int),
        material_station=None if group.material_station is None else group.material_station[far_ids],
        wake_wall_indices=None if group.wake_wall_indices is None else group.wake_wall_indices[far_ids],
    )
    return near_g, far_g


def _detect_downstream_obstacle_gap(mesh, group, attached_mask, alpha_deg: float, base_clearance: float) -> tuple[bool, float | None]:
    """Detect non-attached wall triangles downstream of a group's TE wake corridor."""
    if len(mesh.faces) == 0 or base_clearance <= 0.0:
        return False, None
    keep = ~np.asarray(attached_mask, dtype=bool)
    if not np.any(keep):
        return False, None
    grid = structured_wake(group)
    te_pts = np.asarray(group.wake_xyz, float)[grid[0]]
    all_pts = np.asarray(group.wake_xyz, float)[grid]
    wake_len = float(np.max(np.linalg.norm(all_pts[-1] - all_pts[0], axis=1)))
    theta = np.deg2rad(float(alpha_deg))
    u_dir = np.array([np.cos(theta), 0.0, np.sin(theta)], dtype=float)
    tris = np.asarray(mesh.xyz, float)[np.asarray(mesh.faces, int)[keep]]
    t_lo = tris.min(axis=1)
    t_hi = tris.max(axis=1)
    is_vert = float(np.ptp(te_pts[:, 2])) > 2.0 * max(float(np.ptp(te_pts[:, 1])), 1e-12)
    pad_y = 2.0 * float(base_clearance)
    pad_z = max(0.6 * float(group.chord), 4.0 * float(base_clearance))
    if is_vert:
        z_lo, z_hi = float(te_pts[:, 2].min()) - pad_y, float(te_pts[:, 2].max()) + pad_y
        y_lo, y_hi = float(te_pts[:, 1].min()) - pad_z, float(te_pts[:, 1].max()) + pad_z
    else:
        y_lo, y_hi = float(te_pts[:, 1].min()) - pad_y, float(te_pts[:, 1].max()) + pad_y
        z_lo, z_hi = float(te_pts[:, 2].min()) - pad_z, float(te_pts[:, 2].max()) + pad_z
    cand = np.flatnonzero(
        (t_hi[:, 1] >= y_lo) & (t_lo[:, 1] <= y_hi)
        & (t_hi[:, 2] >= z_lo) & (t_lo[:, 2] <= z_hi)
    )
    if not len(cand):
        return False, None
    c_tris = tris[cand]
    c_ctr = c_tris.mean(axis=1)
    ax = 2 if is_vert else 1
    te_s = te_pts[:, ax]
    order = np.argsort(te_s)
    te_s_sorted = te_s[order]
    te_sorted = te_pts[order]
    te_ref = np.column_stack([np.interp(c_ctr[:, ax], te_s_sorted, te_sorted[:, k]) for k in range(3)])
    # Streamwise projection from local TE station to each vertex of candidate triangle
    ds_verts = np.einsum("fvk,k->fv", c_tris - te_ref[:, None, :], u_dir)
    ds_min = ds_verts.min(axis=1)
    ds_max = ds_verts.max(axis=1)
    s_lo = 0.5 * float(base_clearance)
    s_hi = max(wake_len, 4.0 * float(group.chord))
    hits = (ds_max > s_lo) & (ds_min < s_hi)
    if not np.any(hits):
        return False, None
    gap_vals = ds_min[hits]
    pos_vals = gap_vals[gap_vals > s_lo]
    gap = float(pos_vals.min()) if len(pos_vals) else s_lo
    return True, gap


def _apply_uhlman_cp_correction(mesh, static_ops: dict, state: dict, dcp_uhl: np.ndarray) -> dict:
    """Add Uhlman rotational Bernoulli total-head jump 2*H/U_inf^2 to wall Cp and re-integrate forces."""
    import torch

    dcp_arr = np.asarray(dcp_uhl, dtype=np.float64).reshape(-1)
    max_abs = float(np.max(np.abs(dcp_arr))) if len(dcp_arr) else 0.0
    out = dict(state)
    out["uhlman_dcp"] = torch.from_numpy(dcp_arr.copy())
    out["uhlman_dcp_max"] = max_abs
    if max_abs <= 1e-13:
        return out

    ms = static_ops["mesh"]
    cp_old = state["cp"].detach().cpu().numpy() if torch.is_tensor(state["cp"]) else np.asarray(state["cp"], dtype=np.float64)
    cp_new = cp_old + dcp_arr
    faceforces = -(cp_new * ms.areas)[:, None] * ms.normals
    net = faceforces.sum(axis=0)
    moment = np.cross(ms.centers - np.asarray(mesh.reference_point, dtype=np.float64), faceforces).sum(axis=0)
    a_rad = np.deg2rad(float(state["alpha_deg"]))
    u_vec = np.array([np.cos(a_rad), 0.0, np.sin(a_rad)], dtype=np.float64)
    lift_vec = np.array([-np.sin(a_rad), 0.0, np.cos(a_rad)], dtype=np.float64)
    s_ref = float(mesh.reference_area)
    c_ref = float(mesh.reference_chord)

    per_upd = []
    for grp, item in zip(mesh.groups, state.get("group_results", ())):
        it_new = dict(item)
        if not grp.shared_wall:
            g_force = faceforces[np.asarray(grp.face_ids, dtype=np.int64)].sum(axis=0)
            it_new["CL_pressure"] = float(g_force @ lift_vec / s_ref)
        per_upd.append(it_new)

    out["cp"] = torch.from_numpy(cp_new)
    out["CL"] = float(net @ lift_vec / s_ref)
    out["CD_pressure"] = float(net @ u_vec / s_ref)
    out["CM_y"] = float(moment[1] / (s_ref * c_ref))
    out["force"] = net.tolist()
    if per_upd:
        out["group_results"] = per_upd
    return out


def _push_strand_crossings(p0: np.ndarray, p1: np.ndarray, seg_lens: np.ndarray, wall_data, clearance: float, *, excluded_mask=None, ref_p1=None) -> tuple[np.ndarray, int]:
    """Idempotently resolve 1D filament segment crossings onto the consistent side of each hit wall."""
    if wall_data is None or clearance <= 0.0:
        return p1, 0
    tris, unit_normals, tri_min, tri_max = wall_data
    if len(tris) == 0:
        return p1, 0
    keep = np.ones(len(tris), dtype=bool) if excluded_mask is None else ~np.asarray(excluded_mask, dtype=bool)
    w_idx = np.flatnonzero(keep)
    if not len(w_idx):
        return p1, 0
    wt, wn, wlo, whi = tris[w_idx], unit_normals[w_idx], tri_min[w_idx], tri_max[w_idx]
    out = p1.copy()
    hits = 0
    tol = 1e-8 * max(float(clearance), 1e-4)
    c_target = 1.10 * float(clearance)
    for _pass in range(3):
        moved_any = False
        for j in range(len(out)):
            a = p0[j]
            b = out[j]
            lo = np.minimum(a, b) - 1e-6
            hi = np.maximum(a, b) + 1e-6
            cands = np.flatnonzero(np.all((whi >= lo) & (wlo <= hi), axis=1))
            if not len(cands):
                continue
            for ci in cands:
                t = _segment_triangle_t(a, b, wt[ci], tol)
                if t is not None and tol < t < 1.0 - tol:
                    n = wn[ci]
                    side_val = None
                    if ref_p1 is not None:
                        sr = float(np.dot(ref_p1[j] - wt[ci, 0], n))
                        if abs(sr) > 0.2 * float(clearance):
                            side_val = sr
                    if side_val is None:
                        side_val = float(np.dot(a - wt[ci, 0], n))
                    n_side = n if side_val >= 0.0 else -n
                    lift = c_target / max(float(t), 0.30)
                    out[j] = b + lift * n_side
                    seg = out[j] - a
                    sl = float(np.linalg.norm(seg))
                    if sl > 1e-12:
                        out[j] = a + (float(seg_lens[j]) / sl) * seg
                    hits += 1
                    moved_any = True
                    break
        if not moved_any:
            break
    return out, hits


def _project_candidate_far_chord_sag(
    current,
    candidate: dict[str, np.ndarray],
    split_map: dict[str, int],
    grids: dict[str, np.ndarray],
    lengths: dict[str, np.ndarray],
    wall_data,
    base_clearance: float,
    attached_wall_masks: dict[str, np.ndarray],
    *,
    gpu_wall=None,
    mirror=None,
) -> bool:
    """Project far-wake (k >= k_nw) non-convex chord-sag penetrations onto the exterior manifold.

    Uses trigger_clearance = 0.85 * base_clearance -> target = 1.02 * base_clearance so it reduces
    to the exact identity map once converged (sd >= base_clearance).
    """
    if wall_data is None or base_clearance <= 0.0:
        return False
    group_map = {g.name: g for g in current.groups}
    moved_groups: set[str] = set()
    trig_c = 0.85 * float(base_clearance)
    for g in current.groups:
        gr = grids[g.name]
        k_nw = split_map[g.name]
        n_rows = len(gr)
        if k_nw >= n_rows - 1:
            continue
        gxyz = candidate[g.name][gr].copy()
        prev_gxyz = g.wake_xyz[gr]
        seg_lens = lengths[g.name]
        exc = attached_wall_masks.get(g.name)
        prior_moved = False
        g_moved = False
        for k in range(k_nw, n_rows - 1):
            p0 = gxyz[k]
            nxt = gxyz[k + 1]
            if prior_moved:
                seg = nxt - p0
                sl = np.linalg.norm(seg, axis=1)
                good = sl > 1e-12
                nxt = nxt.copy()
                nxt[good] = p0[good] + (seg_lens[k, good] / sl[good])[:, None] * seg[good]
            nxt, sh = _project_segment_outside_wall(
                p0, nxt, seg_lens[k], wall_data, base_clearance,
                excluded_mask=exc, protect_mask=None, gpu_wall=gpu_wall, mask_key=g.name,
                ref_p1=prev_gxyz[k + 1], trigger_clearance=trig_c,
            )
            nxt, ch = _push_strand_crossings(
                p0, nxt, seg_lens[k], wall_data, base_clearance,
                excluded_mask=exc, ref_p1=prev_gxyz[k + 1],
            )
            if sh or ch:
                gxyz[k + 1] = nxt
                prior_moved = True
                g_moved = True
            elif prior_moved:
                gxyz[k + 1] = nxt
        if g_moved:
            candidate[g.name][gr] = gxyz
            candidate[g.name][g.wake_attachment_nodes] = g.wake_xyz[g.wake_attachment_nodes]
            moved_groups.add(g.name)
    if not moved_groups:
        return False
    if mirror is not None and current.groups:
        g_ord = [g.name for g in current.groups]
        splits = np.cumsum([len(candidate[nm]) for nm in g_ord])[:-1]
        stacked = np.vstack([candidate[nm] for nm in g_ord])
        if len(stacked) == len(mirror):
            stacked = 0.5 * (stacked + stacked[mirror] * np.array([1.0, -1.0, 1.0]))
            for nm, chunk in zip(g_ord, np.split(stacked, splits)):
                g_obj = group_map[nm]
                k_nw = split_map[nm]
                gr = grids[nm]
                if k_nw < len(gr) - 1:
                    gz = chunk[gr].copy()
                    sl_all = lengths[nm]
                    for k in range(k_nw, len(gr) - 1):
                        seg = gz[k + 1] - gz[k]
                        nrm = np.linalg.norm(seg, axis=1)
                        good = nrm > 1e-12
                        gz[k + 1, good] = gz[k, good] + (sl_all[k, good] / nrm[good])[:, None] * seg[good]
                    chunk[gr] = gz
                chunk[g_obj.wake_attachment_nodes] = g_obj.wake_xyz[g_obj.wake_attachment_nodes]
                candidate[nm] = chunk
    return True


def _advect_independent_w1_strands(
    out_full: np.ndarray,
    k_nw: int,
    velocity: np.ndarray,
    lengths: np.ndarray,
    wall_data,
    clearance: float,
    *,
    excluded_mask=None,
    gpu_wall=None,
    mask_key=None,
    symmetry: bool = False,
    active_cols: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Pure 1D meshless streamline integration from row k_nw with smooth tangent wall sliding (zero transverse coupling)."""
    out = out_full.copy()
    n_rows, n_cols, _ = out.shape
    act_mask = np.ones(n_cols, dtype=bool) if active_cols is None else np.asarray(active_cols, dtype=bool)
    hits = 0
    s0 = out[0, :, 1]
    span_w = max(float(np.ptp(s0)), 1e-6)
    is_sym_group = bool(symmetry and n_cols >= 2 and abs(float(s0[0]) + float(s0[-1])) <= 1e-3 * span_w)
    if not np.any(act_mask):
        return out, 0

    for k in range(k_nw, n_rows - 1):
        v_k = velocity[k].copy()
        if wall_data is not None and clearance > 0.0:
            # Smoothly project out inward wall-normal velocity near non-attached solid surfaces (active strands only)
            act_ids = np.flatnonzero(act_mask)
            n_act = int(len(act_ids))
            spd0 = np.maximum(np.linalg.norm(v_k[act_ids], axis=1, keepdims=True), 1e-12)
            mid0 = out[k, act_ids] + 0.5 * lengths[k, act_ids][:, None] * (v_k[act_ids] / spd0)
            act_0, sd_0, nw_0, _ = _query_wall_distance(
                np.vstack((out[k, act_ids], mid0)),
                wall_data,
                2.0 * float(clearance),
                excluded_mask=excluded_mask,
                gpu_wall=gpu_wall,
                mask_key=mask_key,
            )
            use_n = act_0[:n_act] & (~act_0[n_act:] | (sd_0[:n_act] < sd_0[n_act:]))
            act_k = act_0[:n_act] | act_0[n_act:]
            sd_k = np.where(use_n, sd_0[:n_act], sd_0[n_act:])
            nw_k = np.where(use_n[:, None], nw_0[:n_act], nw_0[n_act:])
            near = act_k & (sd_k < 2.0 * float(clearance))
            if np.any(near):
                loc_cols = act_ids[near]
                vn = np.einsum("ij,ij->i", v_k[loc_cols], nw_k[near])
                inward = vn < 0.0
                if np.any(inward):
                    idx_in = loc_cols[inward]
                    nw_in = nw_k[near][inward]
                    sd_in = sd_k[near][inward]
                    # Smooth C^1 blend from 0 at 2.0*c to 1 at <= 0.85*c (well outside wall FD step)
                    t_b = np.clip((2.0 * float(clearance) - sd_in) / max(1.15 * float(clearance), 1e-12), 0.0, 1.0)
                    w_b = t_b * t_b * (3.0 - 2.0 * t_b)
                    v_k[idx_in] = v_k[idx_in] - (w_b * np.einsum("ij,ij->i", v_k[idx_in], nw_in))[:, None] * nw_in
                    v_mag_in = np.maximum(np.linalg.norm(v_k[idx_in], axis=1), 1e-12)
                    v_k[idx_in, 0] = np.maximum(v_k[idx_in, 0], 0.35 * v_mag_in)
                    hits += int(len(idx_in))

        spd = np.maximum(np.linalg.norm(v_k, axis=1, keepdims=True), 1e-12)
        nxt = out[k] + lengths[k][:, None] * (v_k / spd)
        nxt[~act_mask] = out_full[k + 1, ~act_mask]

        if wall_data is not None and clearance > 0.0:
            # Multi-station exterior projection (active strands only; keeps midpoints > 4x outside wall FD probe step)
            act_ids = np.flatnonzero(act_mask)
            n_act = int(len(act_ids))
            c_surf = 0.85 * float(clearance)
            s_fracs = np.array([0.25, 0.50, 0.75, 1.00], dtype=float)
            s_lev = np.maximum(s_fracs, 0.50)
            for _p in range(3):
                pts_s = out[k, act_ids][None, :, :] + s_fracs[:, None, None] * (nxt[act_ids] - out[k, act_ids])[None, :, :]
                act_p, sd_p, nw_p, _ = _query_wall_distance(
                    pts_s.reshape(-1, 3), wall_data, c_surf,
                    excluded_mask=excluded_mask, gpu_wall=gpu_wall, mask_key=mask_key,
                )
                act_p = act_p.reshape(4, n_act)
                sd_p = sd_p.reshape(4, n_act)
                nw_p = nw_p.reshape(4, n_act, 3)
                pen = act_p & (sd_p < c_surf)
                if not np.any(pen):
                    break
                req = np.where(pen, np.maximum(0.0, c_surf - sd_p) / s_lev[:, None], 0.0)
                best_m = np.argmax(req, axis=0)
                loc_all = np.arange(n_act)
                best_req = req[best_m, loc_all]
                pushed_loc = best_req > 0.0
                pushed_cols = act_ids[pushed_loc]
                nxt[pushed_cols] = nxt[pushed_cols] + best_req[pushed_loc, None] * nw_p[best_m[pushed_loc], pushed_loc]
                sg = nxt[pushed_cols] - out[k, pushed_cols]
                sg[:, 0] = np.maximum(sg[:, 0], 0.35 * lengths[k, pushed_cols])
                sl = np.maximum(np.linalg.norm(sg, axis=1, keepdims=True), 1e-12)
                nxt[pushed_cols] = out[k, pushed_cols] + lengths[k, pushed_cols][:, None] * (sg / sl)
                hits += int(len(pushed_cols))

        if is_sym_group:
            nxt_mir = 0.5 * (nxt + nxt[::-1] * np.array([1.0, -1.0, 1.0]))
            if n_cols % 2 == 1:
                nxt_mir[n_cols // 2, 1] = 0.0
            nxt[act_mask] = nxt_mir[act_mask]
            sg = nxt[act_mask] - out[k, act_mask]
            sl = np.maximum(np.linalg.norm(sg, axis=1, keepdims=True), 1e-12)
            nxt[act_mask] = out[k, act_mask] + lengths[k, act_mask][:, None] * (sg / sl)
        nxt[~act_mask] = out_full[k + 1, ~act_mask]
        out[k + 1] = nxt
    return out, hits


def _advect_far_wake_strands(
    out_full: np.ndarray,
    k_nw: int,
    velocity: np.ndarray,
    lengths: np.ndarray,
    wall_data,
    clearance: float,
    *,
    excluded_mask=None,
    bridge_weights=None,
    gpu_wall=None,
    mask_key=None,
    symmetry: bool = False,
    prev_xyz=None,
) -> tuple[np.ndarray, int]:
    """Option C unified advection: reuse column-locked sheet bypass, enable far-wake wall sliding & crossing guard."""
    base = out_full if prev_xyz is None else prev_xyz
    bw_sub = None
    if bridge_weights is not None:
        bw_sub = np.ones_like(np.asarray(bridge_weights, float)[k_nw:])
    far_start = np.vstack((out_full[k_nw : k_nw + 1], base[k_nw + 1 :]))
    far_t, hits = line_target_with_wall_avoidance(
        far_start, velocity[k_nw:], lengths[k_nw:], wall_data, clearance,
        excluded_mask=excluded_mask, bridge_weights=bw_sub,
        gpu_wall=gpu_wall, mask_key=mask_key, symmetry=symmetry,
    )
    out = out_full.copy()
    out[k_nw + 1 :] = far_t[1:]
    n_rows = len(out)
    for k in range(k_nw, n_rows - 1):
        seg = out[k + 1] - out[k]
        sl = np.maximum(np.linalg.norm(seg, axis=1), 1e-12)
        out[k + 1] = out[k] + (lengths[k] / sl)[:, None] * seg
        if wall_data is not None and clearance > 0.0:
            out[k + 1], ch = _push_strand_crossings(
                out[k], out[k + 1], lengths[k], wall_data, clearance,
                excluded_mask=excluded_mask, ref_p1=base[k + 1],
            )
            hits += ch
    return out, hits


def _audit_far_wake_strands(
    mesh,
    candidates: dict[str, np.ndarray],
    split_map: dict[str, int],
    grids: dict[str, np.ndarray],
    wall_data,
    tol: float,
    *,
    gpu_wall=None,
    allow_soft_grazing: bool = False,
    active_strand_masks: dict[str, np.ndarray] | None = None,
) -> tuple[list[dict], float]:
    """Audit 1D far-wake filament strands for finiteness, wall crossings, and interior penetration."""
    violations: list[dict] = []
    worst_depth = 0.0
    if wall_data is None:
        return violations, worst_depth
    tris, _, tri_min, tri_max = wall_data
    if len(tris) == 0:
        return violations, worst_depth
    c_ref = float(mesh.numerical_chord)
    for g in mesh.groups:
        grid = grids[g.name]
        k_nw = split_map[g.name]
        n_rows = len(grid)
        if k_nw >= n_rows - 1:
            continue
        xyz = np.asarray(candidates[g.name], float)[grid]
        if active_strand_masks is not None and g.name in active_strand_masks:
            act_m = np.asarray(active_strand_masks[g.name], dtype=bool)
            if not np.any(act_m):
                continue
            xyz = xyz[:, act_m]
        if not np.isfinite(xyz[k_nw:]).all():
            violations.append(dict(group=g.name, wake_face=-1, wall_face=-1, kind="nonfinite_strand", depth=c_ref))
            return violations, c_ref
        p0_all = xyz[k_nw:-1].reshape(-1, 3)
        p1_all = xyz[k_nw + 1 :].reshape(-1, 3)
        seg_l = np.linalg.norm(p1_all - p0_all, axis=1)
        if np.any(seg_l <= 1e-12 * c_ref):
            violations.append(dict(group=g.name, wake_face=-1, wall_face=-1, kind="degenerate_strand", depth=0.0))
        if allow_soft_grazing:
            continue
        # No declared contacts past the near-sheet attachment. In particular,
        # the steering mask must not hide intersections with the shedding body.
        wt, wlo, whi = tris, tri_min, tri_max
        # Exact segment-triangle intersection scan on AABB candidates
        for si in range(len(p0_all)):
            a, b = p0_all[si], p1_all[si]
            lo = np.minimum(a, b) - tol
            hi = np.maximum(a, b) + tol
            cands = np.flatnonzero(np.all((whi >= lo) & (wlo <= hi), axis=1))
            for ci in cands:
                t = _segment_triangle_t(a, b, wt[ci], tol)
                if t is not None and tol < t < 1.0 - tol:
                    violations.append(dict(
                        group=g.name,
                        wake_face=int(si),
                        wall_face=int(ci),
                        kind="strand_wall_crossing",
                        depth=float(tol),
                    ))
                    worst_depth = max(worst_depth, float(tol))
                    if len(violations) >= 50:
                        return violations, worst_depth
                    break
        # Interior penetration check at midpoints and endpoints
        probe_pts = np.concatenate((0.5 * (p0_all + p1_all), p1_all), axis=0)
        act_p, sd_p, _, _ = _query_wall_distance(
            probe_pts, wall_data, max(tol, 1e-4 * c_ref),
            gpu_wall=gpu_wall,
        )
        pen = act_p & (sd_p < -max(tol, 1e-6 * c_ref))
        if np.any(pen):
            depth = float(np.max(-sd_p[pen]))
            worst_depth = max(worst_depth, depth)
            violations.append(dict(
                group=g.name,
                wake_face=-1,
                wall_face=-1,
                kind="strand_interior_penetration",
                depth=depth,
                count=int(np.count_nonzero(pen)),
            ))
    return violations, worst_depth


def solve_filament_free_wake(mesh, alpha_deg=4., *, iterations=16, relaxation=.25,
                             core_radius=.035, subdivisions=6, galerkin_order=3,
                             diffusion=.04, squire_diffusion=0., local_chords=None, continue_steps=0,
                             core_mode="local_chord_te_floor",
                             ribbon_spacing_floor_scale=0.55,
                             min_core_ref_ratio=0.012,
                             max_core_ref_ratio=0.12,
                             impingement_core_scale=1.5,
                             near_wake_mode="full_sheet",
                             near_wake_rows=1,
                             compute_l2_diagnostics=True,
                             bridge_width=None, initial_alpha=None, warm_start=False,
                             geometry_tol=.002, direction_tol=.01, slip_tol=.01,
                             cp_jump_tol=.01, max_nfev=80, save_callback=None,
                             intersection_guard=False, stop_at_engineering=False,
                             load_cl_tol=1e-3, load_cd_tol=1e-4, load_cm_tol=5e-4,
                             load_window=4, min_backtrack_factor=0.125,
                             assembly_device="cpu", solve_device="cpu", kutta="pressure", anderson_m=4,
                             static_operators=None,
                             allow_inter_wake_crossing=True, inter_group_core_scale=1.5,
                             wall_clearance=0.04, disks=(), mach=0.0,
                             max_area_ratio=float("inf")):
    """Run steady filament free-wake iterations with separated engineering/balance checks."""
    if (iterations<0 or not 0<relaxation<=1 or geometry_tol<=0 or direction_tol<=0
            or slip_tol<=0 or cp_jump_tol<=0 or load_cl_tol<=0 or load_cd_tol<=0
            or load_cm_tol<=0 or not isinstance(load_window,int) or load_window<2
            or not 0<min_backtrack_factor<=1 or inter_group_core_scale < 1.0
            or impingement_core_scale < 1.0 or squire_diffusion < 0.0
            or wall_clearance < 0.0):
        raise ValueError("invalid iteration count, relaxation, or convergence tolerances")
    if near_wake_mode not in ("full_sheet", "obstacle_adaptive", "fixed_rows", "w1_strands"):
        raise ValueError(f"unsupported near_wake_mode {near_wake_mode!r}")
    is_w1_strands = near_wake_mode == "w1_strands"
    if not isinstance(near_wake_rows, int) or near_wake_rows < 1:
        raise ValueError("near_wake_rows must be a positive integer")
    if core_mode not in ("reference_chord", "local_chord_te_floor"):
        raise ValueError(f"unsupported core_mode {core_mode!r}; expected 'reference_chord' or 'local_chord_te_floor'")
    from .compressibility import (
        apply_gothert_loads,
        gothert_alpha_deg,
        gothert_transform_mesh,
        validate_mach,
    )
    from .p1_steady_free_wake import _aggregate_balance_diagnostics, _load_window_span
    mach_val, beta_val = validate_mach(mach)
    if mach_val > 0.0 and disks:
        raise ValueError("Actuator disks require incompressible mode (mach=0.0)")
    start=time.perf_counter()
    from .automatic_wake import freestream_wake
    from .p1_steady_free_wake import Anderson
    from .p1_symmetry import mirror_indices
    if is_w1_strands:
        from .p1_wake_collision_w1 import extrude_w1_collar_strands
        mesh = extrude_w1_collar_strands(mesh)
    elif getattr(mesh, "w1_partition", None) is not None:
        from .p1_wake_collision_w1 import restore_multirow_wake_for_free_wake
        mesh = restore_multirow_wake_for_free_wake(mesh)
    physical_mesh = mesh
    physical_alpha = float(alpha_deg)
    if static_operators is not None and abs(float(static_operators.get("_mach", 0.0)) - mach_val) > 1e-12:
        raise ValueError("static_operators compressibility does not match requested mach")
    if mach_val > 0.0:
        # Warm starts, including prolonged AMR wakes, are physical-space meshes.
        # Transform their wake coordinates exactly once along with the wall.
        mesh = gothert_transform_mesh(physical_mesh, mach_val)
        alpha_deg = gothert_alpha_deg(physical_alpha, mach_val)
        if initial_alpha is not None:
            initial_alpha = gothert_alpha_deg(initial_alpha, mach_val)
    if not warm_start:
        a_init = float(alpha_deg if initial_alpha is None else initial_alpha)
        if is_w1_strands:
            rad_i = np.deg2rad(a_init)
            dir_i = np.array([np.cos(rad_i), 0.0, np.sin(rad_i)], dtype=float)
            tilted_map = {}
            for g_i in mesh.groups:
                gr_i = structured_wake(g_i)
                if len(gr_i) > 2:
                    wx_i = g_i.wake_xyz.copy()
                    gx_i = wx_i[gr_i]
                    ds_i = np.linalg.norm(np.diff(gx_i[1:], axis=0), axis=2)
                    cs_i = np.cumsum(ds_i, axis=0)
                    gx_i[2:] = gx_i[1:2] + cs_i[:, :, None] * dir_i[None, None, :]
                    wx_i[gr_i] = gx_i
                    tilted_map[g_i.name] = wx_i
            if tilted_map:
                mesh = with_wake_xyz(mesh, tilted_map)
        else:
            mesh = freestream_wake(mesh, a_init)
    if local_chords is None and core_mode == "local_chord_te_floor":
        local_chords = compute_adaptive_wake_chords(
            physical_mesh,
            mesh,
            core_radius=core_radius,
            subdivisions=subdivisions,
            ribbon_spacing_floor_scale=ribbon_spacing_floor_scale,
            min_core_ref_ratio=min_core_ref_ratio,
            max_core_ref_ratio=max_core_ref_ratio,
        )
    effective_symmetry = bool(mesh.symmetry)
    if effective_symmetry and disks:
        from .actuator_disk import disks_symmetry_error
        sym_err = disks_symmetry_error(disks)
        if sym_err is not None:
            if static_operators is not None and "symmetry" in static_operators:
                raise ValueError(sym_err)
            effective_symmetry = False
    aa = Anderson(anderson_m)
    mirror = mirror_indices(np.vstack([g.wake_xyz for g in mesh.groups]),
                            mesh.numerical_chord*1e-9) if effective_symmetry else None
    grids={g.name:structured_wake(g) for g in mesh.groups}
    lengths={g.name:np.linalg.norm(np.diff(g.wake_xyz[grids[g.name]],axis=0),axis=2)
             for g in mesh.groups}
    from .p1_wake_collision_w1 import active_wake_strand_mask
    active_strand_masks = (
        {g.name: active_wake_strand_mask(g, grids[g.name].shape[1]) for g in mesh.groups}
        if is_w1_strands
        else None
    )
    strand_weights: dict[str, np.ndarray] = {}
    if is_w1_strands:
        for g in mesh.groups:
            gr = grids[g.name]
            n_r, n_c = gr.shape
            w_g = np.zeros(len(g.wake_xyz), dtype=float)
            act_m = active_strand_masks[g.name]
            if n_r > 2 and np.any(act_m):
                te_p = np.asarray(g.wake_xyz, float)[gr[0]]
                ds_te = np.linalg.norm(np.diff(te_p, axis=0), axis=1)
                span_w_j = np.zeros(n_c, dtype=float)
                span_w_j[:-1] += 0.5 * ds_te
                span_w_j[1:] += 0.5 * ds_te
                span_w_j = np.maximum(span_w_j, 1e-6 * float(mesh.numerical_chord))
                arc_node = np.zeros((n_r - 2, n_c), dtype=float)
                arc_node += 0.5 * lengths[g.name][1:]
                if n_r > 3:
                    arc_node[:-1] += 0.5 * lengths[g.name][2:]
                w_sub = arc_node * span_w_j[None, :]
                w_sub[:, ~act_m] = 0.0
                if w_sub.sum() <= 0.0:
                    w_sub[:, act_m] = 1.0
                w_g[gr[2:]] = w_sub
            strand_weights[g.name] = w_g

    def _strand_rms(w_arr: np.ndarray, delta: np.ndarray, chord: float) -> float:
        w_sum = float(w_arr.sum())
        if w_sum <= 1e-30:
            return 0.0
        return float(np.sqrt((w_arr @ np.sum(delta * delta, axis=1)) / w_sum) / chord)
    eff_bridge_width = 0.35 if (bridge_width is None and float(wall_clearance) > 0.0) else bridge_width
    release = {
        g.name: bridge_release(g, grids[g.name], lengths[g.name], float(eff_bridge_width) * mesh.numerical_chord)
        for g in mesh.groups
        if eff_bridge_width
        and g.contact_pairs is not None
        and np.any(np.count_nonzero(g.gamma_hat[grids[g.name][0]], axis=1) > 1)
    }
    base_clearance = float(wall_clearance) * float(mesh.numerical_chord)
    asm_dev_key = str(assembly_device)
    wall_data = None
    gpu_wall = None
    if base_clearance > 0.0:
        if static_operators is not None and static_operators.get("_wall_data") is not None:
            wall_data = static_operators["_wall_data"]
        else:
            wall_data = outward_wall_normals(mesh.xyz, mesh.faces)
        if str(assembly_device).startswith("cuda"):
            gw_cache = static_operators.get("_gpu_wall_cache") if static_operators is not None else None
            if gw_cache is not None and asm_dev_key in gw_cache:
                gpu_wall = gw_cache[asm_dev_key]
            else:
                gpu_wall = prepare_wall_surface_torch(wall_data, device=assembly_device)
    group_clearance = {}
    attached_wall_masks = {}
    if base_clearance > 0.0:
        for g in mesh.groups:
            # Keep full downstream obstacle clearance even on fine spanwise meshes.
            group_clearance[g.name] = base_clearance
            attached_wall_masks[g.name] = _group_attached_wall_mask(
                mesh, g, 1e-7 * mesh.numerical_chord
            )
    # The split belongs to this wake and flow condition, unlike the cached wall operators.
    split_map = {}
    for g in mesh.groups:
        n_panels = len(grids[g.name]) - 1
        has_obs = False
        if n_panels > 1 and near_wake_mode == "obstacle_adaptive" and base_clearance > 0.0:
            has_obs, _ = _detect_downstream_obstacle_gap(
                mesh, g, attached_wall_masks[g.name], alpha_deg, base_clearance
            )
        use_far = n_panels > 1 and (is_w1_strands or near_wake_mode == "fixed_rows" or has_obs)
        eff_nw_rows = 1 if is_w1_strands else near_wake_rows
        split_map[g.name] = min(eff_nw_rows, n_panels - 1) if use_far else n_panels
    has_hybrid = any(split_map[g.name] < len(grids[g.name]) - 1 for g in mesh.groups)
    collision_wall = wall_data
    if has_hybrid and collision_wall is None:
        # A zero clearance disables steering, never the far-strand collision audit.
        collision_wall = outward_wall_normals(mesh.xyz, mesh.faces)

    def _near_view(mesh_state):
        if not has_hybrid:
            return mesh_state
        n_groups = []
        for g in mesh_state.groups:
            ng, _ = _split_group_near_far(g, split_map[g.name])
            n_groups.append(ng)
        return replace(mesh_state, groups=tuple(n_groups))

    def _near_candidates(cand_map):
        if not has_hybrid:
            return cand_map
        out_c = {}
        for g in mesh.groups:
            k_nw = split_map[g.name]
            gr = grids[g.name]
            if k_nw >= len(gr) - 1:
                out_c[g.name] = cand_map[g.name]
            else:
                out_c[g.name] = cand_map[g.name][gr[: k_nw + 1].ravel()]
        return out_c

    # Acute corner tangential release mask (TE stations within 2*clearance of non-attached walls)
    corner_release_masks = {}
    if base_clearance > 0.0 and wall_data is not None:
        for g in mesh.groups:
            gr = grids[g.name]
            te_p = np.asarray(g.wake_xyz, float)[gr[0]]
            act_c, _, _, _ = _query_wall_distance(
                te_p, wall_data, 2.0 * base_clearance,
                excluded_mask=attached_wall_masks[g.name], gpu_wall=gpu_wall, mask_key=g.name,
            )
            if np.any(act_c):
                s_cum = np.vstack((np.zeros((1, gr.shape[1])), np.cumsum(lengths[g.name], axis=0)))
                c_loc_g = (
                    float(g.chord)
                    if local_chords is None
                    else (core_radius * np.asarray(local_chords[g.name], float) / max(float(core_radius), 1e-12))
                )
                if np.ndim(c_loc_g) == 0:
                    c_loc_arr = np.full(gr.shape[1], float(c_loc_g), dtype=float)
                else:
                    c_loc_arr = np.maximum(np.asarray(c_loc_g, float), 0.1 * float(g.chord))
                mid_s = 0.5 * (s_cum[:-1] + s_cum[1:])
                prot_corner = ~(act_c[None, :] & (mid_s <= 0.25 * c_loc_arr[None, :]))
                if np.any(~prot_corner):
                    corner_release_masks[g.name] = prot_corner

    audit_ctx = {}

    def _ensure_audit_ctx():
        if not audit_ctx:
            from .p1_geometry_contact import GeometryGates, geometry_audit as _geom_audit, wake_wall_attachments
            gates_local = GeometryGates(max_step_fraction=float('inf'), max_area_ratio=float(max_area_ratio))
            near_ref = _near_view(mesh)
            audit_ctx["geometry_audit"] = _geom_audit
            audit_ctx["materials"] = {g.name: prepare_wake_material(g) for g in near_ref.groups}
            audit_ctx["gates"] = gates_local
            audit_ctx["declared"] = wake_wall_attachments(near_ref, gates_local.tolerance_fraction * mesh.numerical_chord)
            audit_ctx["near_ref_xyz"] = {g.name: g.wake_xyz.copy() for g in near_ref.groups}
            audit_ctx["frozen_collar_audit"] = None
        return audit_ctx

    def _hybrid_geometry_audit(mesh_state, cand_map):
        ctx = _ensure_audit_ctx()
        near_state = _near_view(mesh_state)
        near_cand = _near_candidates(cand_map)
        if is_w1_strands and all(
            np.array_equal(ng.wake_xyz, near_cand[ng.name])
            and np.array_equal(ng.wake_xyz, ctx["near_ref_xyz"][ng.name])
            for ng in near_state.groups
        ):
            if ctx["frozen_collar_audit"] is None:
                ctx["frozen_collar_audit"] = ctx["geometry_audit"](
                    near_state,
                    near_cand,
                    ctx["materials"],
                    ctx["gates"],
                    declared=ctx["declared"],
                    allow_inter_group_crossing=allow_inter_wake_crossing,
                )
            aud = copy.deepcopy(ctx["frozen_collar_audit"])
        else:
            aud = ctx["geometry_audit"](
                near_state,
                near_cand,
                ctx["materials"],
                ctx["gates"],
                declared=ctx["declared"],
                allow_inter_group_crossing=allow_inter_wake_crossing,
            )
        if has_hybrid:
            tol_s = ctx["gates"].tolerance_fraction * float(mesh.numerical_chord)
            s_viols, s_depth = _audit_far_wake_strands(
                mesh_state, cand_map, split_map, grids, collision_wall, tol_s,
                gpu_wall=gpu_wall, allow_soft_grazing=is_w1_strands,
                active_strand_masks=active_strand_masks,
            )
            if s_viols:
                c_det = aud["detail"]["contacts"]
                c_det["violations_count"] = int(c_det.get("violations_count", 0)) + len(s_viols)
                c_det["worst_depth"] = max(float(c_det.get("worst_depth", 0.0)), float(s_depth))
                c_det["violations"] = (list(c_det.get("violations", [])) + s_viols)[:200]
                if aud["reason"] is None:
                    aud["reason"] = "wall"
        return aud

    def _audit_current_state(mesh_state):
        return _hybrid_geometry_audit(mesh_state, {g.name: g.wake_xyz for g in mesh_state.groups})

    if intersection_guard:
        _ensure_audit_ctx()

    def wall(m):
        if not has_hybrid:
            extended = wall_extension(m, alpha_deg)
            return ribbon_quadrature(extended, {g.name: structured_wake(g) for g in extended.groups})
        from .p1_wake_collision_w1 import potential_diaphragm_strip_mask
        c_num_w = float(getattr(m, "numerical_chord", m.reference_chord))
        theta_w = np.deg2rad(float(alpha_deg))
        shift_w = 24.0 * c_num_w * np.array([np.cos(theta_w), 0.0, np.sin(theta_w)])
        shift_br = 24.0 * c_num_w * np.array([1.0, 0.0, 0.0], dtype=np.float64)
        w_groups = []
        for g in m.groups:
            k_nw = split_map[g.name]
            n_panels = len(grids[g.name]) - 1
            if k_nw < n_panels:
                ng, _ = _split_group_near_far(g, k_nw)
                gr_n = structured_wake(ng)
                rq_col = ribbon_quadrature(replace(m, groups=(ng,)), {ng.name: gr_n}).groups[0]
                diaph = potential_diaphragm_strip_mask(g, gr_n.shape[1])
                if is_w1_strands and np.any(diaph):
                    f0 = ng.wake_faces[0]
                    col_n = np.cross(
                        ng.wake_xyz[f0[1]] - ng.wake_xyz[f0[0]],
                        ng.wake_xyz[f0[2]] - ng.wake_xyz[f0[0]],
                    )
                    r_end = gr_n[k_nw]
                    wx_add = rq_col.wake_xyz[r_end] + shift_br[None, :]
                    base_v = len(rq_col.wake_xyz)
                    wx_new = np.vstack((rq_col.wake_xyz, wx_add))
                    f_add = []
                    for c_d in np.flatnonzero(diaph).tolist():
                        a_e, d_e = int(r_end[c_d]), int(r_end[c_d + 1])
                        b_e, c_e = base_v + c_d, base_v + c_d + 1
                        test_n = np.cross(wx_new[b_e] - wx_new[a_e], wx_new[c_e] - wx_new[a_e])
                        if float(np.dot(test_n, col_n)) >= 0.0:
                            f_add.extend(((a_e, b_e, c_e), (a_e, c_e, d_e), (a_e, b_e, d_e), (b_e, c_e, d_e)))
                        else:
                            f_add.extend(((a_e, c_e, b_e), (a_e, d_e, c_e), (a_e, d_e, b_e), (b_e, d_e, c_e)))
                    rq_col = replace(
                        rq_col,
                        wake_xyz=wx_new,
                        wake_faces=np.vstack((rq_col.wake_faces, np.asarray(f_add, dtype=np.int64))),
                        gamma_hat=np.vstack((rq_col.gamma_hat, rq_col.gamma_hat[r_end])),
                    )
                w_groups.append(rq_col)
            else:
                from .wake_far_field import outlet
                edges, _ = outlet(g)
                last, inv = np.unique(edges, return_inverse=True)
                a_e, d_e = edges.T
                b_e, c_e = len(g.wake_xyz) + inv.reshape(-1, 2).T
                strip = np.column_stack((a_e, b_e, c_e, a_e, c_e, d_e)).reshape(-1, 3)
                g_ext = replace(
                    g,
                    wake_xyz=np.vstack((g.wake_xyz, g.wake_xyz[last] + shift_w)),
                    wake_faces=np.vstack((g.wake_faces, strip)),
                    gamma_hat=np.vstack((g.gamma_hat, g.gamma_hat[last])),
                )
                w_groups.append(ribbon_quadrature(replace(m, groups=(g_ext,)), {g_ext.name: structured_wake(g_ext)}).groups[0])
        return replace(m, groups=tuple(w_groups), w1_partition=None)
    from .p1_free_wake_common import (
        aggregate_balance_diagnostics,
        contact_audit_status,
        engineering_tolerances_dict,
        evaluate_l1_checks,
        init_two_way_disks,
        prepare_static_operators,
        step_two_way_disks,
    )
    static = prepare_static_operators(
        wall(mesh), static_operators,
        galerkin_order=galerkin_order, assembly_device=assembly_device,
        symmetry=effective_symmetry,
    )
    static["_mach"] = mach_val
    if wall_data is not None:
        static["_wall_data"] = wall_data
    ws_cache = dict(static_operators.get("_wall_source_cache", {})) if static_operators is not None else {}
    gw_cache = dict(static_operators.get("_gpu_wall_cache", {})) if static_operators is not None else {}
    if gpu_wall is not None:
        gw_cache[asm_dev_key] = gpu_wall
    cached_wall = static["mesh"]
    cached_wall_source = None
    if str(assembly_device).startswith("cuda"):
        if asm_dev_key in ws_cache:
            cached_wall_source = ws_cache[asm_dev_key]
        else:
            from .p1_batched_influence import source_invariants
            cached_wall_source = source_invariants(cached_wall.triangles, device=assembly_device)
            ws_cache[asm_dev_key] = cached_wall_source
    static["_wall_source_cache"] = ws_cache
    static["_gpu_wall_cache"] = gw_cache
    inv_scale = np.array([1.0, 1.0 / beta_val, 1.0 / beta_val], dtype=float) if mach_val > 0.0 else None

    def _to_physical_mesh(mesh_state):
        if inv_scale is None:
            return mesh_state
        wake_coords = {g.name: np.asarray(g.wake_xyz, float) * inv_scale for g in mesh_state.groups}
        return with_wake_xyz(physical_mesh, wake_coords)

    disk_ctx = init_two_way_disks(disks, cached_wall, alpha_deg, effective_symmetry, solve_device)
    current=mesh;history=[];status="completed"
    first_wall_contact = None
    stop = None
    physical_state = None
    prev_plain_vec = None
    prev_gamma = None
    consecutive_collapsed_steps = 0
    theta_dir = np.deg2rad(float(alpha_deg))
    u_dir_arr = np.array([np.cos(theta_dir), 0.0, np.sin(theta_dir)], dtype=float)
    diffusion_phys_val = float(diffusion) * float(mesh.numerical_chord)
    from .p1_wake_collision_w1 import (
        couple_rotational_wake_basis_to_ops,
        eval_far_strand_velocity_basis_torch,
        solve_uhlman_wall_cp_jump_torch,
    )
    for iteration in range(iterations+1):
        near_cur = _near_view(current)
        strand_meta = {}
        if not has_hybrid:
            ops = static if iteration == 0 else reassemble_wake_only(wall(current), static)
            state = solve_multi(
                current, alpha_deg, kutta=kutta, max_nfev=max_nfev,
                operators=ops, device=solve_device,
                disks=disk_ctx["disks"], disk_inflows=disk_ctx["inflows"],
                coupling_iterations=iteration if disk_ctx["use_two_way"] else 0,
                coupling_residual=disk_ctx["coupling_res"],
            )
        else:
            ops_near = static if (iteration == 0 or is_w1_strands) else reassemble_wake_only(wall(current), static)
            v_wall_full, strand_meta = eval_far_strand_velocity_basis_torch(
                current, split_map, grids, u_dir_arr,
                core_radius=core_radius,
                diffusion_phys=diffusion_phys_val,
                local_chords=local_chords,
                wall_data=wall_data,
                base_clearance=base_clearance,
                attached_masks=attached_wall_masks,
                inter_group_core_scale=inter_group_core_scale,
                impingement_core_scale=impingement_core_scale,
                query_wall_distance_fn=_query_wall_distance,
                gpu_wall=gpu_wall,
                device=assembly_device,
                frozen_w1_collar=is_w1_strands,
            )
            ops_step = (
                couple_rotational_wake_basis_to_ops(
                    ops_near, near_cur, v_wall_full,
                    order=galerkin_order, assembly_device=assembly_device,
                )
                if v_wall_full is not None
                else ops_near
            )
            state = solve_multi(
                near_cur, alpha_deg, kutta=kutta, max_nfev=max_nfev,
                operators=ops_step, device=solve_device,
                disks=disk_ctx["disks"], disk_inflows=disk_ctx["inflows"],
                coupling_iterations=iteration if disk_ctx["use_two_way"] else 0,
                coupling_residual=disk_ctx["coupling_res"],
            )
        step_two_way_disks(current, disk_ctx, state, effective_symmetry, solve_device)
        midpoints=[(g.wake_xyz[grids[g.name]][:-1]
                    +g.wake_xyz[grids[g.name]][1:]).reshape(-1,3)/2
                   for g in current.groups]
        centers=[ng.wake_xyz[ng.wake_faces].mean(axis=1) for ng in near_cur.groups]
        point_groups = np.concatenate(
            [np.full(len(p), g.name, dtype=object) for g, p in zip(current.groups, midpoints)]
            + [np.full(len(c), ng.name, dtype=object) for ng, c in zip(near_cur.groups, centers)]
        )
        points=np.concatenate(midpoints+centers)
        eff_subdiv = 1 if has_hybrid else subdivisions
        velocity=wake_velocity(current,state,points,core_radius,eff_subdiv,device=assembly_device,
                               diffusion=diffusion, squire_diffusion=squire_diffusion,
                               local_chords=local_chords,
                               cached_wall=cached_wall, cached_wall_source=cached_wall_source,
                               point_groups=point_groups,
                               inter_group_core_scale=inter_group_core_scale,
                               disks=disk_ctx["disks"], disk_inflows=disk_ctx["inflows"],
                               symmetry=effective_symmetry)
        if has_hybrid and strand_meta:
            seg_vels = velocity[strand_meta["mid_indices"]]
            dcp_uhl = solve_uhlman_wall_cp_jump_torch(
                static, near_cur, strand_meta, state["gamma"], seg_vels,
                order=galerkin_order, device=assembly_device,
            )
            state = _apply_uhlman_cp_correction(near_cur, static, state, dcp_uhl)
        if mach_val > 0.0:
            physical_state = apply_gothert_loads(physical_mesh, state, mach_val, physical_alpha)
        else:
            physical_state = dict(state, mach=0.0, beta=1.0, compressibility="incompressible")
        map_rms=0.
        targets={};offset=0;direction_error=0.;map_error=0.;updates=0.
        wall_avoidance_hits = 0
        wall_target_correction = 0.0
        face_offset=sum(len(p) for p in midpoints)
        slips=[];min_area=float("inf");min_projection=float("inf")
        raw_targets = {}
        for g_idx, group in enumerate(current.groups):
            grid=grids[group.name]
            xyz=group.wake_xyz[grid]
            size=(len(grid)-1)*grid.shape[1]
            v=velocity[offset:offset+size].reshape(len(grid)-1,grid.shape[1],3)
            offset+=size
            direction=np.diff(xyz,axis=0)
            direction/=np.linalg.norm(direction,axis=2)[:,:,None]
            unit=v/np.linalg.norm(v,axis=2)[:,:,None]
            direction_error=max(direction_error,float(np.linalg.norm(direction-unit,axis=2).max()))
            bridge_w = release.get(group.name)
            if bridge_w is not None:
                weight = bridge_w[..., None]
                v = v*weight+(1-weight)*[1.,0.,0.]
            if wall_data is not None:
                # Compare with the same transport and bridge release without
                # active obstacle steering, before relaxation or backtracking.
                flow_target = line_target(xyz, v, lengths[group.name])
                c_g = group_clearance[group.name]
                prot = (bridge_w < 0.5) if bridge_w is not None else None
                c_prot = corner_release_masks.get(group.name)
                if c_prot is not None:
                    eff_prot = c_prot if prot is None else (prot | c_prot)
                    v, c_hits = avoid_wall_velocity(
                        midpoints[g_idx].reshape(len(grid)-1, grid.shape[1], 3), v, wall_data, c_g,
                        excluded_mask=attached_wall_masks[group.name], protect_mask=eff_prot,
                        gpu_wall=gpu_wall, mask_key=group.name,
                    )
                    wall_avoidance_hits += c_hits
                is_vert_g = float(np.ptp(xyz[0, :, 2])) > 2.0 * max(float(np.ptp(xyz[0, :, 1])), 1e-12)
                k_nw = split_map[group.name]
                n_panels_g = len(grid) - 1
                if k_nw < n_panels_g:
                    if is_w1_strands:
                        target = xyz.copy()
                        target, tf_hits = _advect_independent_w1_strands(
                            target, k_nw, v, lengths[group.name], wall_data, c_g,
                            excluded_mask=attached_wall_masks[group.name],
                            gpu_wall=gpu_wall, mask_key=group.name,
                            symmetry=effective_symmetry,
                            active_cols=active_strand_masks[group.name],
                        )
                        wall_avoidance_hits += tf_hits
                    else:
                        if is_vert_g:
                            v[:k_nw], v_hits = avoid_wall_velocity(
                                midpoints[g_idx].reshape(len(grid)-1, grid.shape[1], 3)[:k_nw], v[:k_nw], wall_data, c_g,
                                excluded_mask=attached_wall_masks[group.name],
                                protect_mask=None if prot is None else prot[:k_nw],
                                gpu_wall=gpu_wall, mask_key=group.name,
                            )
                            wall_avoidance_hits += v_hits
                        t_near, tn_hits = line_target_with_wall_avoidance(
                            xyz[: k_nw + 1], v[:k_nw], lengths[group.name][:k_nw], wall_data, c_g,
                            excluded_mask=attached_wall_masks[group.name],
                            bridge_weights=None if bridge_w is None else bridge_w[:k_nw],
                            gpu_wall=gpu_wall, mask_key=group.name, symmetry=effective_symmetry,
                        )
                        wall_avoidance_hits += tn_hits
                        target = xyz.copy()
                        target[: k_nw + 1] = t_near
                        target, tf_hits = _advect_far_wake_strands(
                            target, k_nw, v, lengths[group.name], wall_data, c_g,
                            excluded_mask=attached_wall_masks[group.name],
                            bridge_weights=bridge_w, gpu_wall=gpu_wall, mask_key=group.name,
                            symmetry=effective_symmetry, prev_xyz=xyz,
                        )
                        wall_avoidance_hits += tf_hits
                else:
                    if is_vert_g:
                        v, v_hits = avoid_wall_velocity(
                            midpoints[g_idx].reshape(len(grid)-1, grid.shape[1], 3), v, wall_data, c_g,
                            excluded_mask=attached_wall_masks[group.name], protect_mask=prot,
                            gpu_wall=gpu_wall, mask_key=group.name,
                        )
                        wall_avoidance_hits += v_hits
                    target, t_hits = line_target_with_wall_avoidance(
                        xyz, v, lengths[group.name], wall_data, c_g,
                        excluded_mask=attached_wall_masks[group.name], bridge_weights=bridge_w,
                        gpu_wall=gpu_wall, mask_key=group.name, symmetry=effective_symmetry,
                    )
                    wall_avoidance_hits += t_hits
                wall_target_correction = max(wall_target_correction, float(
                    np.linalg.norm(target - flow_target, axis=2).max() / mesh.numerical_chord))
            else:
                target=line_target(xyz,v,lengths[group.name])
                if is_w1_strands and split_map[group.name] < len(grid) - 1:
                    k_fix = split_map[group.name]
                    target[: k_fix + 1] = xyz[: k_fix + 1]
                    for rk_f in range(k_fix, len(grid) - 1):
                        sg_f = target[rk_f + 1] - target[rk_f]
                        sl_f = np.maximum(np.linalg.norm(sg_f, axis=1), 1e-12)
                        target[rk_f + 1] = target[rk_f] + (lengths[group.name][rk_f] / sl_f)[:, None] * sg_f
            full_t = group.wake_xyz.copy()
            full_t[grid] = target
            full_t[grid[0]] = group.wake_xyz[grid[0]]
            if is_w1_strands and split_map[group.name] < len(grid) - 1:
                full_t[grid[1]] = group.wake_xyz[grid[1]]
                inact_c = ~active_strand_masks[group.name]
                if np.any(inact_c):
                    full_t[grid[:, inact_c]] = group.wake_xyz[grid[:, inact_c]]
            raw_targets[group.name] = full_t
            near_grp = near_cur.groups[g_idx]
            tri=near_grp.wake_xyz[near_grp.wake_faces]
            cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            area=np.linalg.norm(cross,axis=1)
            normal=cross/area[:,None]
            face_velocity=velocity[face_offset:face_offset+len(tri)]
            face_offset+=len(tri)
            slips.extend(np.einsum("fi,fi->f",normal,face_velocity).tolist())
            orig_near = _near_view(mesh).groups[g_idx]
            ref=orig_near.wake_xyz[orig_near.wake_faces]
            ref_n=np.cross(ref[:,1]-ref[:,0],ref[:,2]-ref[:,0])
            min_area=min(min_area,float(np.min(area/np.linalg.norm(ref_n,axis=1))))
            min_projection=min(min_projection,float(np.min(
                np.einsum("fi,fi->f",cross,ref_n)/np.einsum("fi,fi->f",ref_n,ref_n))))
        if mirror is not None and current.groups:
            g_ord = [g.name for g in current.groups]
            g_spl = np.cumsum([len(raw_targets[nm]) for nm in g_ord])[:-1]
            st_raw = np.vstack([raw_targets[nm] for nm in g_ord])
            st_raw = 0.5 * (st_raw + st_raw[mirror] * np.array([1.0, -1.0, 1.0]))
            for g_obj, chunk in zip(current.groups, np.split(st_raw, g_spl)):
                chunk[g_obj.wake_attachment_nodes] = g_obj.wake_xyz[g_obj.wake_attachment_nodes]
                if is_w1_strands and split_map[g_obj.name] < len(grids[g_obj.name]) - 1:
                    chunk[grids[g_obj.name][1]] = g_obj.wake_xyz[grids[g_obj.name][1]]
                raw_targets[g_obj.name] = chunk
        for group in current.groups:
            grid = grids[group.name]
            xyz = group.wake_xyz[grid]
            target = raw_targets[group.name][grid]
            if is_w1_strands and active_strand_masks is not None:
                act_c = active_strand_masks[group.name]
                if np.any(act_c):
                    map_error=max(map_error,float(np.linalg.norm(target[:, act_c]-xyz[:, act_c],axis=2).max()/mesh.numerical_chord))
                delta = raw_targets[group.name] - group.wake_xyz
                map_rms = max(map_rms, _strand_rms(strand_weights[group.name], delta, mesh.numerical_chord))
            else:
                map_error=max(map_error,float(np.linalg.norm(target-xyz,axis=2).max()/mesh.numerical_chord))
                delta = raw_targets[group.name] - group.wake_xyz
                map_rms = max(map_rms, residual(group, delta, mesh.numerical_chord))
            new=group.wake_xyz.copy()
            new[grid]=(1-relaxation)*xyz+relaxation*target
            new[grid[0]]=group.wake_xyz[grid[0]]
            if is_w1_strands and split_map[group.name] < len(grid) - 1:
                new[grid[1]] = group.wake_xyz[grid[1]]
                inact_c = ~active_strand_masks[group.name]
                if np.any(inact_c):
                    new[grid[:, inact_c]] = group.wake_xyz[grid[:, inact_c]]
            updates=max(updates,float(np.linalg.norm(new-group.wake_xyz,axis=1).max()/mesh.numerical_chord))
            targets[group.name]=new
        slip_rms=float(np.sqrt(np.mean(np.asarray(slips)**2)))
        record=dict(iteration=iteration,CL=physical_state["CL"],CL_gamma=physical_state["CL_gamma"],
                    groups=physical_state["group_results"],
                    CD_pressure=physical_state["CD_pressure"],CM_y=physical_state["CM_y"],
                    coordinate_space="physical",
                    elapsed_seconds=time.perf_counter()-start,
                    wall_dual_rms=physical_state["wall_dual_rms"],jump_rms=physical_state["jump_rms"],
                    pressure_kutta_rms=physical_state["pressure_kutta_rms"],
                    map_rms=map_rms,raw_map_residual=map_error,direction_residual=direction_error,
                    normal_slip_rms=slip_rms,minimum_area_ratio=min_area,
                    minimum_projection_ratio=min_projection,
                    proposed_geometry_change=updates,
                    wall_avoidance_hits=wall_avoidance_hits,
                    wall_target_correction_max=wall_target_correction)
        history.append(record)
        prev_record = history[-2] if iteration > 0 else {}
        not_collapsed = (iteration == 0) or (prev_record.get("backtracking_factor", 1.0) >= min_backtrack_factor)
        eng_checks_step, span = evaluate_l1_checks(
            history, physical_state, map_rms,
            geometry_tol=geometry_tol, load_cl_tol=load_cl_tol,
            load_cd_tol=load_cd_tol, load_cm_tol=load_cm_tol,
            load_window=load_window, not_collapsed=not_collapsed,
        )
        contact_status, _ = contact_audit_status(
            prev_record.get("geometry_contacts"),
            reason=prev_record.get("geometry_reason"),
        )
        other_l1_ok = all(v for k, v in eng_checks_step.items() if k != "contacts")
        if (stop_at_engineering and stop is None and other_l1_ok
                and contact_status == "unchecked"):
            final_audit = _audit_current_state(current)
            final_contacts = final_audit["detail"]["contacts"]
            final_reason = final_audit["reason"]
            contact_status, c_ok = contact_audit_status(final_contacts, reason=final_reason)
            eng_checks_step["contacts"] = c_ok
            record["final_geometry_contacts"] = final_contacts
            record["final_geometry_reason"] = final_reason
        record["contact_check_status"] = contact_status
        record["load_window_span"] = span
        record["engineering_checks"] = eng_checks_step
        if save_callback:
            save_callback(iteration,_to_physical_mesh(current),physical_state,record)
        if stop_at_engineering and stop is None and all(record["engineering_checks"].values()):
            stop = iteration + continue_steps
        if iteration==iterations or iteration == stop:
            break
        factor=1.
        prev_hits = int(prev_record.get("wall_avoidance_hits", 0))
        if (prev_hits == 0) != (wall_avoidance_hits == 0) or abs(wall_avoidance_hits - prev_hits) > max(6, int(0.30 * max(prev_hits, 1))):
            # Major contact-regime transition: old secants may cross the contact boundary.
            aa.history.clear()
        if wall_avoidance_hits > 0 and map_rms > 0.085:
            # While the wake is still sliding past a downstream wall with large updates,
            # use damped fixed-point steps; re-enable Anderson once settled near the wall.
            aa.history.clear()
            plain, mixed = aa.propose(current, targets, mirror)
            aa.history.clear()
        else:
            plain, mixed = aa.propose(current, targets, mirror)
        cur_plain_vec = np.concatenate([(plain[g.name] - g.wake_xyz).ravel() for g in current.groups])
        if mixed is None and prev_plain_vec is not None and len(cur_plain_vec) == len(prev_plain_vec):
            n_cur = float(np.linalg.norm(cur_plain_vec))
            n_prv = float(np.linalg.norm(prev_plain_vec))
            if n_cur > 0.0 and n_prv > 0.0 and float(np.dot(cur_plain_vec, prev_plain_vec)) / (n_cur * n_prv) < -0.5:
                plain = {g.name: g.wake_xyz + 0.5 * (plain[g.name] - g.wake_xyz) for g in current.groups}
                cur_plain_vec = 0.5 * cur_plain_vec
        prev_plain_vec = cur_plain_vec
        targets = mixed or plain
        record["accelerated"] = mixed is not None
        reason="geometry"
        max_attempts = 10
        local_clip_tried = False
        audit = None
        for attempt in range(max_attempts):
            candidate={};valid=True
            for group in current.groups:
                xyz=group.wake_xyz+factor*(targets[group.name]-group.wake_xyz)
                anchors = group.wake_attachment_nodes
                xyz[anchors] = group.wake_xyz[anchors]
                if is_w1_strands and split_map[group.name] < len(grids[group.name]) - 1:
                    xyz[grids[group.name][1]] = group.wake_xyz[grids[group.name][1]]
                    inact_c = ~active_strand_masks[group.name]
                    if np.any(inact_c):
                        xyz[grids[group.name][:, inact_c]] = group.wake_xyz[grids[group.name][:, inact_c]]
                if has_hybrid and split_map[group.name] < len(grids[group.name]) - 1:
                    ng_old, _ = _split_group_near_far(group, split_map[group.name])
                    near_ids = grids[group.name][: split_map[group.name] + 1].ravel()
                    old = ng_old.wake_xyz[ng_old.wake_faces]
                    new = xyz[near_ids][ng_old.wake_faces]
                else:
                    old=group.wake_xyz[group.wake_faces]
                    new=xyz[group.wake_faces]
                old_n=np.cross(old[:,1]-old[:,0],old[:,2]-old[:,0])
                new_n=np.cross(new[:,1]-new[:,0],new[:,2]-new[:,0])
                valid &= bool(np.all(np.linalg.norm(new_n,axis=1)>1e-12*mesh.numerical_chord**2)
                              and np.all(np.einsum("fi,fi->f",old_n,new_n)>0))
                candidate[group.name]=xyz
            if has_hybrid and not is_w1_strands and wall_data is not None and base_clearance > 0.0:
                _project_candidate_far_chord_sag(
                    current, candidate, split_map, grids, lengths,
                    wall_data, base_clearance, attached_wall_masks,
                    gpu_wall=gpu_wall, mirror=mirror,
                )
            reason="geometry"
            if not valid:
                geom_stub = {"reason": "geometry", "detail": {"groups": {g.name: {"fold_cos_min": -1.0} for g in current.groups}}}
                trial_c = {k: v.copy() for k, v in candidate.items()}
                for _ in range(3):
                    if not _untwist_ribbon_folds(current, trial_c, geom_stub, grids, lengths, mirror=mirror):
                        break
                    revalid = True
                    for group in current.groups:
                        if has_hybrid and split_map[group.name] < len(grids[group.name]) - 1:
                            ng_old, _ = _split_group_near_far(group, split_map[group.name])
                            near_ids = grids[group.name][: split_map[group.name] + 1].ravel()
                            old = ng_old.wake_xyz[ng_old.wake_faces]
                            new = trial_c[group.name][near_ids][ng_old.wake_faces]
                        else:
                            old = group.wake_xyz[group.wake_faces]
                            new = trial_c[group.name][group.wake_faces]
                        old_n = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
                        new_n = np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0])
                        revalid &= bool(np.all(np.linalg.norm(new_n, axis=1) > 1e-12 * mesh.numerical_chord**2)
                                        and np.all(np.einsum("fi,fi->f", old_n, new_n) > 0))
                    if revalid:
                        candidate = trial_c
                        valid = True
                        break
            if valid and intersection_guard:
                audit = _hybrid_geometry_audit(current, candidate)
                if audit["reason"] == "wall" and first_wall_contact is None:
                    violations = audit["detail"]["contacts"]["violations"]
                    if violations:
                        hit = violations[0]
                        n_cols = grids[hit["group"]].shape[1]
                        item = hit["wake_face"]
                        row = column = None
                        if item >= 0:
                            if hit["kind"].startswith("strand_"):
                                row, column = divmod(item, n_cols)
                                row += split_map[hit["group"]]
                            else:
                                row, column = divmod(item // 2, n_cols - 1)
                        first_wall_contact = dict(iteration=iteration, wake_row=row, wake_column=column, **hit)
                # Layer 2 fallback: when a coarse triangle grazes a downstream wall, locally
                # deflect only the violating wake-face vertices along that wall's outward normal.
                if attempt < 4 and audit['reason'] == 'wall' and wall_data is not None:
                    before_recovery = candidate
                    trial_c = {k: v.copy() for k, v in candidate.items()}
                    trial_aud = audit
                    for _ in range(3):
                        viols = trial_aud['detail']['contacts'].get('violations') or []
                        prev_vc = int(trial_aud['detail']['contacts'].get('violations_count', len(viols)))
                        prev_wd = float(trial_aud['detail']['contacts'].get('worst_depth', float('inf')))
                        has_strand_v = any(str(vv.get('kind', '')).startswith('strand_') for vv in viols)
                        did_fix = _deflect_wall_violations(current, trial_c, viols, grids, lengths,
                                                           wall_data[1], base_clearance, mirror=mirror,
                                                           wall_tris=wall_data[0])
                        if has_strand_v and has_hybrid:
                            for g_s in current.groups:
                                k_s = split_map[g_s.name]
                                gr_s = grids[g_s.name]
                                if k_s < len(gr_s) - 1:
                                    gz_s = trial_c[g_s.name][gr_s].copy()
                                    for r_s in range(k_s, len(gr_s) - 1):
                                        gz_s[r_s + 1], sh_s = _push_strand_crossings(
                                            gz_s[r_s], gz_s[r_s + 1], lengths[g_s.name][r_s],
                                            wall_data, base_clearance, excluded_mask=attached_wall_masks[g_s.name],
                                            ref_p1=g_s.wake_xyz[gr_s][r_s + 1],
                                        )
                                        if sh_s:
                                            did_fix = True
                                    trial_c[g_s.name][gr_s] = gz_s
                                    trial_c[g_s.name][g_s.wake_attachment_nodes] = g_s.wake_xyz[g_s.wake_attachment_nodes]
                        if not did_fix:
                            break
                        revalid = True
                        for group in current.groups:
                            if has_hybrid and split_map[group.name] < len(grids[group.name]) - 1:
                                ng_old, _ = _split_group_near_far(group, split_map[group.name])
                                near_ids = grids[group.name][: split_map[group.name] + 1].ravel()
                                old = ng_old.wake_xyz[ng_old.wake_faces]
                                new = trial_c[group.name][near_ids][ng_old.wake_faces]
                            else:
                                old = group.wake_xyz[group.wake_faces]
                                new = trial_c[group.name][group.wake_faces]
                            old_n = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
                            new_n = np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0])
                            revalid &= bool(np.all(np.linalg.norm(new_n, axis=1) > 1e-12 * mesh.numerical_chord**2)
                                            and np.all(np.einsum("fi,fi->f", old_n, new_n) > 0))
                        if not revalid:
                            break
                        nxt_aud = _hybrid_geometry_audit(current, trial_c)
                        nxt_vc = int(nxt_aud['detail']['contacts'].get('violations_count', 0))
                        nxt_wd = float(nxt_aud['detail']['contacts'].get('worst_depth', float('inf')))
                        if nxt_aud['reason'] is None or (
                            nxt_aud['reason'] == 'wall'
                            and (nxt_vc < prev_vc or (nxt_vc == prev_vc and nxt_wd < prev_wd - 1e-9))
                        ):
                            candidate = {k: v.copy() for k, v in trial_c.items()}
                            audit = nxt_aud
                            trial_aud = nxt_aud
                        else:
                            break
                        if audit['reason'] != 'wall':
                            record["wall_recovery_correction_max"] = max(float(
                                np.linalg.norm(candidate[g.name] - before_recovery[g.name], axis=1).max()
                                / mesh.numerical_chord) for g in current.groups)
                            break
                if attempt < 4 and valid and audit['reason'] in ('intersection', 'fold'):
                    trial_c = {k: v.copy() for k, v in candidate.items()}
                    trial_aud = audit
                    for _ in range(3):
                        if not _untwist_ribbon_folds(current, trial_c, trial_aud, grids, lengths, mirror=mirror):
                            break
                        revalid = True
                        for group in current.groups:
                            if has_hybrid and split_map[group.name] < len(grids[group.name]) - 1:
                                ng_old, _ = _split_group_near_far(group, split_map[group.name])
                                near_ids = grids[group.name][: split_map[group.name] + 1].ravel()
                                old = ng_old.wake_xyz[ng_old.wake_faces]
                                new = trial_c[group.name][near_ids][ng_old.wake_faces]
                            else:
                                old = group.wake_xyz[group.wake_faces]
                                new = trial_c[group.name][group.wake_faces]
                            old_n = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
                            new_n = np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0])
                            revalid &= bool(np.all(np.linalg.norm(new_n, axis=1) > 1e-12 * mesh.numerical_chord**2)
                                            and np.all(np.einsum("fi,fi->f", old_n, new_n) > 0))
                        if not revalid:
                            break
                        nxt_aud = _hybrid_geometry_audit(current, trial_c)
                        if nxt_aud['reason'] is None:
                            candidate = trial_c
                            audit = nxt_aud
                            break
                        trial_aud = nxt_aud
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
            if factor < min_backtrack_factor and not local_clip_tried and audit is not None:
                local_clip_tried = True
                # Try one localized column-damped step around offending wake faces before giving up
                hit_cols: dict[str, set[int]] = {}
                c_det_loc = audit.get("detail", {}).get("contacts", {}) or {}
                ip_loc = c_det_loc.get("intersection_pair") or ()
                for gn_l, wf_l in ip_loc:
                    if gn_l in grids:
                        gr_l = grids[gn_l]
                        g_l = next((gg for gg in current.groups if gg.name == gn_l), None)
                        if g_l is not None and 0 <= int(wf_l) < len(g_l.wake_faces):
                            v2c = {int(gr_l[r, c]): c for c in range(gr_l.shape[1]) for r in range(gr_l.shape[0])}
                            for nid in g_l.wake_faces[int(wf_l)]:
                                if int(nid) in v2c:
                                    c0 = v2c[int(nid)]
                                    for cc in range(max(0, c0 - 3), min(gr_l.shape[1], c0 + 4)):
                                        hit_cols.setdefault(gn_l, set()).add(cc)
                for vp in (c_det_loc.get("violations") or ()):
                    gn_l, wf_l = vp.get("group"), vp.get("wake_face")
                    if gn_l in grids and wf_l is not None and int(wf_l) >= 0:
                        gr_l = grids[gn_l]
                        g_l = next((gg for gg in current.groups if gg.name == gn_l), None)
                        if g_l is not None and 0 <= int(wf_l) < len(g_l.wake_faces):
                            v2c = {int(gr_l[r, c]): c for c in range(gr_l.shape[1]) for r in range(gr_l.shape[0])}
                            for nid in g_l.wake_faces[int(wf_l)]:
                                if int(nid) in v2c:
                                    c0 = v2c[int(nid)]
                                    for cc in range(max(0, c0 - 3), min(gr_l.shape[1], c0 + 4)):
                                        hit_cols.setdefault(gn_l, set()).add(cc)
                if hit_cols:
                    loc_c = {}
                    for g_l in current.groups:
                        gr_l = grids[g_l.name]
                        gxyz_l = (g_l.wake_xyz + max(factor, 0.25) * (plain[g_l.name] - g_l.wake_xyz))[gr_l].copy()
                        if g_l.name in hit_cols:
                            orig_l = g_l.wake_xyz[gr_l]
                            cols_l = sorted(hit_cols[g_l.name])
                            gxyz_l[:, cols_l, :] = 0.5 * orig_l[:, cols_l, :] + 0.5 * gxyz_l[:, cols_l, :]
                        sl_l = lengths[g_l.name]
                        for rk in range(len(gxyz_l) - 1):
                            sg = gxyz_l[rk + 1] - gxyz_l[rk]
                            nm = np.linalg.norm(sg, axis=1)
                            gd = nm > 1e-12
                            gxyz_l[rk + 1, gd] = gxyz_l[rk, gd] + (sl_l[rk, gd] / nm[gd])[:, None] * sg[gd]
                        arr_l = g_l.wake_xyz.copy()
                        arr_l[gr_l] = gxyz_l
                        arr_l[g_l.wake_attachment_nodes] = g_l.wake_xyz[g_l.wake_attachment_nodes]
                        loc_c[g_l.name] = arr_l
                    loc_aud = _hybrid_geometry_audit(current, loc_c) if intersection_guard else {"reason": None, "detail": {"contacts": {}}}
                    if loc_aud["reason"] is None:
                        candidate = loc_c
                        valid = True
                        reason = None
                        factor = max(factor, 0.25)
                        if intersection_guard:
                            record["geometry_contacts"] = loc_aud["detail"]["contacts"]
                            record["geometry_reason"] = None
                        break
            if attempt < max_attempts - 1:
                factor *= 0.5
        record["backtracking_factor"] = factor
        if factor < 1e-3:
            consecutive_collapsed_steps += 1
        else:
            consecutive_collapsed_steps = 0
        if not valid:
            status = "blocked_" + str(reason or "step_collapse")
            break
        if consecutive_collapsed_steps >= 2:
            status = "blocked_" + str(reason or "step_collapse")
            break
        record.setdefault("wall_recovery_correction_max", 0.0)
        record["proposed_geometry_change"] = max(
            float(np.linalg.norm(candidate[g.name]-g.wake_xyz, axis=1).max()/mesh.numerical_chord)
            for g in current.groups)
        record["step_rms"] = (
            max(_strand_rms(strand_weights[g.name], candidate[g.name]-g.wake_xyz, mesh.numerical_chord)
                for g in current.groups)
            if is_w1_strands
            else max(residual(g, candidate[g.name]-g.wake_xyz, mesh.numerical_chord)
                     for g in current.groups)
        )
        current=with_wake_xyz(current,candidate)
    if status == "completed":
        for group in _near_view(current).groups:
            if audit_nonadjacent_intersections(group.wake_xyz,group.wake_faces):
                status="invalid_self_intersection"
                break
    if status == "completed" and record.get("contact_check_status") == "unchecked":
        final_audit = _audit_current_state(current)
        final_contacts = final_audit["detail"]["contacts"]
        final_reason = final_audit["reason"]
        c_status, c_ok = contact_audit_status(final_contacts, reason=final_reason)
        record["final_geometry_contacts"] = final_contacts
        record["final_geometry_reason"] = final_reason
        record["contact_check_status"] = c_status
        record["engineering_checks"] = dict(record["engineering_checks"], contacts=c_ok)
    eng_checks = dict(record["engineering_checks"], geometry=(status == "completed"))
    engineering_converged = bool(status == "completed" and all(eng_checks.values()))
    line_ok = bool(status == "completed" and len(history) > 1 and map_error < geometry_tol
                   and eng_checks["contacts"]
                   and direction_error < direction_tol and slip_rms < slip_tol)
    if compute_l2_diagnostics:
        from .p1_steady_free_wake import mean_wake_velocity
        _, wakes = mean_wake_velocity(_near_view(current),state,device=assembly_device,
            core_radius=core_radius, diffusion=diffusion,
            disks=disk_ctx["disks"], disk_inflows=disk_ctx["inflows"],
            symmetry=effective_symmetry)
        balance = aggregate_balance_diagnostics(wakes, physical_state["CL"])
        balance.update(filament_direction_residual=direction_error,
                       filament_normal_slip_rms=slip_rms)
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
    else:
        wakes = {}
        balance = dict(
            l2_skipped=True,
            filament_direction_residual=float(direction_error),
            filament_normal_slip_rms=float(slip_rms),
        )
        balance_checks = None
        checks = None
        physical_equilibrium = False
    record.update(wakes=wakes, engineering_checks=eng_checks,
                  balance_diagnostics=balance, balance_checks=balance_checks,
                  equilibrium_checks=checks)
    current = replace(
        _to_physical_mesh(current),
        wake_operator_mode="free_filament",
        near_wake_split=dict(split_map) if has_hybrid else None,
    )
    state = physical_state
    return dict(mesh=current,state=state,history=history,status=status,
                iterations=len(history)-1,
                converged=engineering_converged,
                engineering_converged=engineering_converged,
                physical_equilibrium=physical_equilibrium,
                first_wall_contact=first_wall_contact,
                near_wake_split=dict(split_map),
                balance_diagnostics=balance,
                mach=mach_val,
                beta=beta_val,
                compressibility=state["compressibility"],
                engineering_tolerances=engineering_tolerances_dict(
                    geometry_tol=geometry_tol, load_cl_tol=load_cl_tol,
                    load_cd_tol=load_cd_tol, load_cm_tol=load_cm_tol,
                    load_window=load_window, min_backtrack_factor=min_backtrack_factor),
                seconds=time.perf_counter()-start,
                core_radius=core_radius, core_mode=core_mode, subdivisions=subdivisions,
                static_operators=static)
