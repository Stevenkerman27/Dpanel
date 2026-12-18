"""Fixed and material P1 wake candidates on oriented, full-span triangular exteriors.

Supports open, downstream-facing ridges in the transverse plane. Freestream in
the solve can have incidence. Candidate topology is frozen in body axes.
"""
from collections import defaultdict
from dataclasses import replace

import numpy as np

from .p1_lifting_g2 import LiftingGroup, MultiLiftingMesh
from .p1_wake_contact import _edge_table, split_wall_trace_fans


def _aft_bridge(x, faces, chains, labels, tol, excluded=()):
    """Follow the aft silhouette between the two inner ends on one wall."""
    if len(chains) != 2:
        raise ValueError("Continuous root requires two ridges")
    left, right = sorted(chains, key=lambda c: x[c[0], 1])
    start, end = left[-1], right[0]
    if labels[start] != labels[end] or x[start, 1] >= x[end, 1]-tol:
        raise ValueError("Expected two separated ridges on one wall")
    links = defaultdict(list)
    for a, b in _edge_table(faces):
        if a in excluded or b in excluded:
            continue
        if x[b, 1] < x[a, 1]:
            a, b = b, a
        if x[a, 1] < x[start, 1]-tol or x[b, 1] > x[end, 1]+tol or x[b, 1]-x[a, 1] <= tol:
            continue
        links[a].append(b)
    # Acyclic graph: prefer the most downstream path by integrating x dy.
    score, previous = {start: 0.}, {}
    for a in sorted(links, key=lambda v: x[v, 1]):
        if a not in score:
            continue
        for b in links[a]:
            value = score[a]+(x[a, 0]+x[b, 0])*(x[b, 1]-x[a, 1])
            if value > score.get(b, -np.inf):
                score[b], previous[b] = value, a
    if end not in previous:
        raise ValueError("No span-monotone wall path between ridges")
    path = [end]
    while path[-1] != start:
        path.append(previous[path[-1]])
    return np.r_[left, np.asarray(path[-2:0:-1], int), right], len(left)-1, len(path)-1


def candidate_mesh(vertices, faces, *, reference_area, reference_chord,
                   reference_point=(0., 0., 0.), max_wedge_deg=55., wake_chords=12.,
                   wake_panels=1, continuous_root=None, symmetry=True, frozen_groups=None,
                   min_downstream=0.1):
    if not isinstance(wake_panels, (int, np.integer)) or wake_panels < 1:
        raise ValueError("wake_panels must be a positive integer")
    x = np.asarray(vertices, dtype=float)
    f = np.asarray(faces)
    point = np.asarray(reference_point, dtype=float)
    if (x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all()
            or f.ndim != 2 or f.shape[1] != 3 or not len(f)
            or not np.issubdtype(f.dtype, np.integer) or f.min() < 0 or f.max() >= len(x)
            or not np.isfinite([reference_area, reference_chord, wake_chords]).all()
            or min(reference_area, reference_chord, wake_chords) <= 0
            or not 0 < max_wedge_deg < 90 or point.shape != (3,) or not np.isfinite(point).all()):
        raise ValueError("Invalid full wall mesh, reference, or wedge angle")
    used, compact = np.unique(f, return_inverse=True)
    x, f = x[used], compact.reshape(f.shape)
    tri = x[f]
    av = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    norm = np.linalg.norm(av, axis=1)
    tol = 1e-10 * reference_chord
    if np.any(norm <= tol**2):
        raise ValueError("Degenerate wall face")
    if np.any(np.ptp(x, axis=0) == 0):
        raise ValueError("Expected a three-dimensional closed wall")
    normals = av / norm[:, None]
    centers = tri.mean(axis=1)
    bank = np.sign(normals[:, 2]).astype(int)
    adjacent = defaultdict(set)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    links = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    graph = coo_matrix((np.ones(len(links)), links.T), shape=(len(x), len(x)))
    count, labels = connected_components(graph, directed=False)
    for body in range(count):
        mask = labels[f[:, 0]] == body
        origin = tri[mask][0, 0]
        if np.sum((centers[mask] - origin) * av[mask]) <= 0:
            raise ValueError("Each wall must have outward winding")
    for (a, b), pair in _edge_table(f).items():
        if len(pair) != 2 or pair[0][1:] != pair[1][1:][::-1]:
            raise ValueError("Expected a closed, consistently wound full wall")
        i, j = pair[0][0], pair[1][0]
        if normals[i] @ normals[j] > -np.cos(np.deg2rad(max_wedge_deg)):
            continue
        tangent = x[b] - x[a]
        downstream = np.array([1., 0., 0.]) - tangent * tangent[0] / (tangent @ tangent)
        upstream = (centers[[i, j]] - x[a]) @ downstream
        if np.linalg.norm(downstream) < min_downstream or np.any(upstream >= -tol):
            continue
        adjacent[a].add(b)
        adjacent[b].add(a)
    chains = []
    remaining = set(adjacent)
    while remaining:
        ends = [v for v in remaining if len(adjacent[v]) == 1]
        if not ends:
            raise ValueError("Closed or branched candidate ridge requires an explicit cut")
        first = min(ends, key=lambda v: (x[v, 1], x[v, 2], x[v, 0]))
        chain = [first]
        remaining.remove(first)
        while children := adjacent[chain[-1]] & remaining:
            if len(children) != 1:
                raise ValueError("Branched candidate ridge requires an explicit cut")
            child = children.pop()
            chain.append(child)
            remaining.remove(child)
        if len(chain) < 3:
            raise ValueError("Candidate ridge needs at least three stations")
        chains.append(np.asarray(chain))

    bridges = {}
    if frozen_groups is not None:
        # Conforming bisection preserves the original vertices and cut edges.
        chains = [g.wake_wall_indices[g.wake_attachment_nodes] for g in frozen_groups]
        for k, group in enumerate(frozen_groups):
            if group.contact_pairs is not None:
                bridges[k] = len(group.te_pairs)//2, len(group.contact_pairs)+1
    elif continuous_root and len(chains) == 2:
        joined, first, length = _aft_bridge(x, f, chains, labels, tol)
        chains = [joined]
        bridges[0] = first, length
    elif symmetry and continuous_root is not False:
        # Join disjoint mirrored ridge pairs, keeping other cuts out of each path.
        reserved = set(adjacent)
        paired, merged = set(), []
        for i, left in enumerate(chains):
            if i in paired:
                continue
            match = None
            if x[left[-1], 1] < -tol and np.all(np.diff(x[left, 1]) > tol):
                match = next((j for j, right in enumerate(chains) if j != i
                              and labels[left[0]] == labels[right[0]] and len(left) == len(right)
                              and np.allclose(x[left]*[1., -1., 1.], x[right[::-1]],
                                              atol=tol, rtol=0.)), None)
            if match is not None:
                right = chains[match]
                left, first, length = _aft_bridge(x, f, [left, right], labels, tol,
                                                  reserved.difference([left[-1], right[0]]))
                reserved.update(left)
                bridges[len(merged)] = first, length
                paired.add(match)
            merged.append(left)
        chains = merged
    owner = np.full(len(f), -1, int)
    if not chains:
        return MultiLiftingMesh(x, f, bank, owner, f.copy(), len(x), (), reference_area,
                                reference_chord, point, symmetry)

    wakes, cuts, rows = [], [], []
    extended = [x]
    offset = len(x)
    for chain in chains:
        downstream = np.arange(offset, offset + wake_panels*len(chain)).reshape(wake_panels, -1)
        offset += downstream.size
        nodes = np.vstack((chain, downstream))
        rows.append(nodes)
        for s in np.linspace(0., 1., wake_panels+1)[1:]:
            extended.append(x[chain] + [s*s*wake_chords*reference_chord, 0., 0.])
        a, b = nodes[:-1], nodes[1:]
        faces1 = np.stack((a[:, :-1], b[:, :-1], b[:, 1:]), axis=-1).reshape(-1, 3)
        faces2 = np.stack((a[:, :-1], b[:, 1:], a[:, 1:]), axis=-1).reshape(-1, 3)
        if symmetry:
            # Chains ordered by increasing y reverse direction on reflection.
            # Parallel mirrored fins ordered by increasing z do not.
            flip = np.tile((x[chain[:-1], 1]+x[chain[1:], 1] < -tol)
                           & (np.ptp(x[chain, 1]) > tol), wake_panels)
            faces1[flip] = np.stack((a[:, :-1], b[:, :-1], a[:, 1:]), -1).reshape(-1, 3)[flip]
            faces2[flip] = np.stack((b[:, :-1], b[:, 1:], a[:, 1:]), -1).reshape(-1, 3)[flip]
        wakes.append(np.stack((faces1, faces2), axis=1).reshape(-1, 3))
        cuts.append(np.column_stack((chain[:-1], chain[1:])))
    extended = np.concatenate(extended)
    # Only the jump support on the wall enters the trace split.
    support = np.zeros((len(extended), 1))
    for chain in chains:
        support[chain[1:-1]] = 1.
    edges = np.concatenate(cuts)
    kinds = np.full(len(edges), "trailing_edge", dtype="U19")
    offsets = np.cumsum([0]+list(map(len, cuts)))
    for k, (first, length) in bridges.items():
        start = offsets[k]+first
        kinds[start:start+length] = "smooth_wall_contact"
    trace = split_wall_trace_fans(extended, f, np.concatenate(wakes), edges, kinds, support)
    # Connected wall faces belong to one body. For multiple ridges on the
    # same body no unique pressure-load partition exists in this interface.
    groups = []
    ridge_count = np.bincount([labels[c[0]] for c in chains])
    for k, (chain, wake, nodes_by_row) in enumerate(zip(chains, wakes, rows)):
        ids = np.flatnonzero(labels[f[:, 0]] == labels[chain[0]])
        shared = ridge_count[labels[chain[0]]] > 1
        if not shared:
            owner[ids] = k
        by_node = {node: i for i, node in enumerate(trace["te_geo"])}
        active = np.ones(len(chain), bool)
        if k in bridges:
            first, length = bridges[k]
            active[first+1:first+length] = False
        stations = np.array([by_node[v] for v in chain[active][1:-1]], int)
        nodes = trace["te_geo"][stations]
        wake_nodes, local = np.unique(wake, return_inverse=True)
        columns = np.searchsorted(wake_nodes, nodes_by_row)
        gamma_y = x[chain[active], 1]
        hats = np.zeros((len(chain), len(gamma_y)-2))
        hats[np.flatnonzero(active)[1:-1]] = np.eye(len(gamma_y)-2)
        contact = {}
        if k in bridges:
            y = x[chain, 1]
            fraction = (y[~active]-y[first])/(y[first+length]-y[first])
            hats[~active, first-1] = 1.-fraction
            hats[~active, first] = fraction
            by_vertex = {v: i for i, v in enumerate(chain)}
            keep = np.isin(trace["contact_geo"], chain)
            contact = dict(contact_pairs=trace["contact_pairs"][keep],
                           contact_gamma_hat=hats[[by_vertex[v] for v in trace["contact_geo"][keep]]])
        basis = np.empty((len(wake_nodes), hats.shape[1]))
        basis[columns] = hats
        anchors = np.empty_like(wake_nodes)
        anchors[columns] = chain
        station = np.empty(len(wake_nodes))
        station[columns] = np.r_[0., np.cumsum(np.linalg.norm(np.diff(x[chain], axis=0), axis=1))]
        groups.append(LiftingGroup(
            name=f"ridge_{k}", face_ids=ids, te_pairs=trace["te_pairs"][stations],
            te_xyz=x[nodes], te_pair_y=x[nodes, 1], wake_xyz=extended[wake_nodes],
            wake_faces=local.reshape(wake.shape), gamma_y=gamma_y, gamma_hat=basis, **contact,
            shared_wall=shared, wake_wall_indices=anchors,
            material_station=station,
            chord=reference_chord, reference_area=reference_area,
            te_face_pairs=tuple(trace["te_face_pairs"][s] for s in stations),
            wake_attachment_nodes=np.searchsorted(wake_nodes, chain)))
    mesh = MultiLiftingMesh(x, f, bank, owner, trace["dof_face"], trace["ndof_mu"],
                            tuple(groups), reference_area, reference_chord, point, symmetry)
    from .p1_geometry_contact import GeometryGates, geometry_audit, wake_wall_attachments
    from .p1_steady_free_wake import prepare_wake_material
    gates = GeometryGates()
    audit = geometry_audit(mesh, {g.name: g.wake_xyz for g in groups},
                           {g.name: prepare_wake_material(g) for g in groups}, gates,
                           declared=wake_wall_attachments(mesh, gates.tolerance_fraction*reference_chord))
    if audit["reason"] or audit["detail"]["contacts"]["pre_existing"]:
        raise ValueError("Automatic extrusion intersects a wall or wake; provide a conforming cut")
    return mesh


def freestream_wake(mesh, alpha_deg):
    """Uniform arc stations on uncut lines, preserving length and attachment IDs."""
    from .p1_filament_free_wake import structured_wake
    from .p1_steady_free_wake import with_wake_xyz
    a = np.radians(alpha_deg)
    direction = np.array([np.cos(a), 0., np.sin(a)])
    targets = {}
    for g in mesh.groups:
        grid = structured_wake(g)
        lines = g.wake_xyz[grid]
        length = np.linalg.norm(lines[-1]-lines[0], axis=1)
        xyz = g.wake_xyz.copy()
        xyz[grid] = lines[0] + np.linspace(0., 1., len(grid))[:, None, None]*length[:, None]*direction
        targets[g.name] = xyz
    return with_wake_xyz(mesh, targets)


def solve_active_wakes(mesh, alpha, *, kutta=None, assembly_device="cpu", solve_device="cpu",
                       polar_cache=None, mach=0.0, disks=()):
    """Inference only. Verify loss of small sheets against the all-candidate solution."""
    from .p1_lifting_g2 import solve_multi

    def solve(model):
        if polar_cache is not None:
            from .p1_lifting_g2 import FixedWakePolarSolver
            key = (id(mesh), tuple(g.name for g in model.groups), kutta, assembly_device, solve_device, float(mach))
            if key not in polar_cache:
                polar_cache[key] = FixedWakePolarSolver(model, kutta=kutta,
                                                        assembly_device=assembly_device,
                                                        device=solve_device, mach=mach)
            return polar_cache[key].solve(alpha, disks=disks)
        return solve_multi(model, alpha, kutta=kutta, assembly_device=assembly_device,
                           device=solve_device, mach=mach, disks=disks)

    pilot = solve(mesh)
    reports = pilot["group_results"]
    dropped = {r["name"] for r in reports if r["wake_activity"] == "below_tolerance"}
    receipt = dict(candidates=len(reports), removed=[], pilot_activity=[
        {k: r[k] for k in ("name", "wake_activity", "peak_gamma_over_Uc", "wake_activity_tolerance")}
        for r in reports])
    if not dropped or any(r["wake_activity"] == "unresolved" for r in reports):
        return mesh, pilot, receipt
    dofs = np.arange(mesh.ndof_mu)
    for g in mesh.groups:
        if g.name in dropped:
            dofs[g.te_pairs[:, 1]] = g.te_pairs[:, 0]
            if g.contact_pairs is not None:
                dofs[g.contact_pairs[:, 1]] = g.contact_pairs[:, 0]
    _, renumber = np.unique(dofs, return_inverse=True)
    kept = []
    owner = np.full(len(mesh.faces), -1)
    for g in mesh.groups:
        if g.name not in dropped:
            if not g.shared_wall:
                owner[g.face_ids] = len(kept)
            kept.append(replace(g, te_pairs=renumber[g.te_pairs],
                                contact_pairs=None if g.contact_pairs is None else renumber[g.contact_pairs]))
    trial = replace(mesh, dof_face=renumber[mesh.dof_face], ndof_mu=int(renumber.max()+1),
                    groups=tuple(kept), face_group=owner)
    corrected = solve(trial)
    delta_cp = float(np.max(abs(corrected["cp"] - pilot["cp"])))
    delta_cl = abs(corrected["CL"] - pilot["CL"])
    receipt.update(max_cp_change=delta_cp, abs_cl_change=delta_cl)
    if (delta_cl <= 1e-3 and delta_cp <= 1e-2 and
            all(r["wake_activity"] == "resolved" for r in corrected["group_results"])):
        receipt["removed"] = sorted(dropped)
        return trial, corrected, receipt
    return mesh, pilot, receipt


def fixed_candidate_loads(mesh, wall_xyz, alpha_deg, *, reference_area=None,
                          kutta="pressure", assembly_device=None, solve_device=None,
                          disks=(), disk_params=None, disk_inflows=None):
    """Differentiable pressure CL/CD on the unpruned automatic candidate mesh.

    Derivatives hold edge selection, incidence and extrusion length fixed.
    The material wake translates with its wall anchors. The area may be a
    differentiable scalar. Use the original candidate mesh even at zero lift.
    """
    import torch
    from .p1_cst_gradient import fixed_wake_geometry

    if mesh.symmetry:
        from .p1_symmetry import mirror_indices
        partner = mirror_indices(mesh.xyz, 1e-9*mesh.reference_chord)
        wall_xyz = .5*(wall_xyz + wall_xyz[partner]*wall_xyz.new_tensor([1., -1., 1.]))

    if not mesh.groups:
        from .actuator_disk import coerce_disks, evaluate_disk_field, weak_source_rhs
        from .p1_assembly_torch import cuda_assembly_chunks, mesh_kernel, weak_doublet_matrix
        from .p1_galerkin_wall import _duffy_rule

        work_dev = wall_xyz.device if solve_device is None else torch.device(solve_device)
        asm_dev = work_dev if assembly_device is None else torch.device(assembly_device)
        wx = wall_xyz.to(device=work_dev)
        faces = torch.as_tensor(mesh.faces, dtype=torch.long, device=work_dev)
        geometry = mesh_kernel(wx, faces)
        bary, weights = (wx.new_tensor(a) for a in _duffy_rule(3))
        points = torch.einsum("qi,fij->fqj", bary, geometry["triangles"])
        tests = 2*geometry["areas"][:, None, None]*weights[None, :, None]*bary
        disk_tuple = coerce_disks(disks)
        overrides_arg = None
        if disk_params is not None:
            param_list = [disk_params] if isinstance(disk_params, dict) else list(disk_params)
            if len(param_list) != len(disk_tuple):
                raise ValueError("disk_params length must match disks length")
            overrides_arg = [
                ({k: (v.to(device=work_dev) if torch.is_tensor(v)
                      else torch.as_tensor(v, dtype=wx.dtype, device=work_dev))
                  for k, v in mapping.items()} if mapping else None)
                for mapping in param_list
            ]
        need_grad = wx.requires_grad or any(
            torch.is_tensor(v) and v.requires_grad
            for ov in (overrides_arg or ()) if ov for v in ov.values()
        )
        face_chunk, target_chunk = cuda_assembly_chunks(asm_dev, for_grad=need_grad)
        operator = weak_doublet_matrix(geometry["triangles"].to(device=asm_dev),
                                       points.to(device=asm_dev), tests.to(device=asm_dev),
                                       faces.to(device=asm_dev), faces.to(device=asm_dev),
                                       len(wx), len(wx), self_faces=True,
                                       face_chunk=face_chunk, target_chunk=target_chunk,
                                       device=asm_dev).to(device=work_dev)
        angle = np.deg2rad(alpha_deg)
        flow = wx.new_tensor([np.cos(angle), 0., np.sin(angle)])
        lift = wx.new_tensor([-np.sin(angle), 0., np.cos(angle)])
        rhs = wx.new_zeros(len(wx)).index_add(
            0, faces.flatten(), -torch.einsum("fqk,fq->fk", tests, points @ flow).flatten())
        v_disk_tan = None
        dcp0_face = None
        if disk_tuple:
            inflows_t = (
                None if disk_inflows is None else [
                    None if v is None else torch.as_tensor(v, dtype=wx.dtype, device=work_dev)
                    for v in disk_inflows
                ]
            )
            v_disk_face, dcp0_face = evaluate_disk_field(
                disk_tuple, geometry["centers"], flow,
                symmetry=False, inflows=inflows_t, param_overrides=overrides_arg,
            )
            sigma_disk = (v_disk_face * geometry["normals"]).sum(dim=1)
            v_disk_tan = v_disk_face - sigma_disk[:, None] * geometry["normals"]
            rhs_disk = weak_source_rhs(
                geometry["triangles"].to(device=asm_dev), sigma_disk.to(device=asm_dev),
                points.to(device=asm_dev), tests.to(device=asm_dev),
                faces.to(device=asm_dev), len(wx),
                self_faces=True, target_face_offset=0,
                face_chunk=face_chunk, target_chunk=target_chunk,
                device=asm_dev, checkpoint_blocks=False,
            ).to(device=work_dev)
            rhs = rhs - rhs_disk
        mu = torch.linalg.solve(operator, rhs)
        velocity = torch.einsum("fi,fij->fj", mu[faces], geometry["basis_gradients"])
        if disk_tuple:
            velocity = velocity + v_disk_tan
            pressure = 1. - velocity.square().sum(dim=1) + dcp0_face
        else:
            pressure = 1. - velocity.square().sum(dim=1)
        force = -((pressure*geometry["areas"])[:, None]*geometry["normals"]).sum(dim=0)
        area = mesh.reference_area if reference_area is None else reference_area.to(device=work_dev) if torch.is_tensor(reference_area) else reference_area
        return (torch.stack((force @ lift, force @ flow))/area).to(device=wall_xyz.device), dict(kutta="none")
    # For symmetric motion the two endpoint jumps coincide: derivatives
    # of the interpolation weights cancel exactly on the contact strip.
    if not mesh.symmetry and any(g.contact_pairs is not None for g in mesh.groups):
        raise ValueError("Continuous root derivatives require mirror symmetry")
    coords = np.asarray(mesh.xyz)
    parts = []
    for g in mesh.groups:
        ids = g.wake_wall_indices
        if ids is None:
            raise ValueError("Expected unpruned automatic wake anchors")
        parts.append(wall_xyz[ids] + wall_xyz.new_tensor(g.wake_xyz - coords[ids]))
    area = mesh.reference_area if reference_area is None else reference_area
    return fixed_wake_geometry(mesh, wall_xyz, torch.cat(parts), area, alpha_deg, 100,
                               kutta=kutta, assembly_device=assembly_device,
                               solve_device=solve_device, disks=disks,
                               disk_params=disk_params, disk_inflows=disk_inflows)


def exterior_load_vjp(mesh, alpha_deg, *, mode="fixed", seed=(1., 0.),
                      assembly_device=None, solve_device=None):
    """Pressure [CL, CD], seeded wall coordinate gradient, diagnostics.

    Pass an unpruned candidate mesh at the nominal design point. Reference
    area, extrusion length and active topology are held fixed in both modes.
    """
    import torch

    seed = np.asarray(seed, float)
    if seed.shape != (2,) or not np.isfinite(seed).all():
        raise ValueError("Expected finite [CL, CD_pressure] weights")
    if mode not in ("fixed", "free"):
        raise ValueError("Expected mode fixed or free")
    if mode == "free" and mesh.groups:
        if any(g.contact_pairs is not None for g in mesh.groups):
            raise ValueError("Continuous root contact interpolation is forward-only")
        from .material_adjoint import material_load_vjp
        return material_load_vjp(mesh, alpha_deg, seed)
    xyz = torch.tensor(mesh.xyz, dtype=torch.float64, requires_grad=True)
    loads, info = fixed_candidate_loads(
        mesh, xyz, alpha_deg,
        assembly_device=assembly_device, solve_device=solve_device,
    )
    grad, = torch.autograd.grad(loads, xyz, xyz.new_tensor(seed))
    return loads.detach(), grad, info
