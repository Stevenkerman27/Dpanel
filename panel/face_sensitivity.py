"""Symmetric, conforming normal motion of one wall triangle at a time."""
import numpy as np
import torch
from scipy.spatial import cKDTree

from .automatic_wake import fixed_candidate_loads
from .p1_cst_gradient import fixed_wake_geometry
from .p1_symmetry import mirror_indices


def wall_coordinates(mesh, xyz):
    """Hold material offsets fixed. Non-extruded meshes move attachment nodes only."""
    dev = xyz.device
    dt = xyz.dtype
    delta = xyz - torch.as_tensor(mesh.xyz, dtype=dt, device=dev)
    tree = None
    wakes = []
    tol = mesh.reference_chord * 1e-8
    for g in mesh.groups:
        w = torch.as_tensor(g.wake_xyz, dtype=dt, device=dev)
        nodes = np.asarray(g.wake_attachment_nodes, dtype=np.int64)
        wwi = getattr(g, "wake_wall_indices", None)
        idx_np = None
        if wwi is not None:
            cand = np.asarray(wwi, dtype=np.int64)[nodes]
            if len(cand) == 0 or float(np.max(np.linalg.norm(mesh.xyz[cand] - g.wake_xyz[nodes], axis=1))) <= tol:
                idx_np = cand
        if idx_np is None:
            if tree is None:
                tree = cKDTree(mesh.xyz)
            dist, idx_np = tree.query(g.wake_xyz[nodes])
            if dist.max() > tol:
                raise ValueError("Wake anchors do not coincide with the wall")
        nodes_t = torch.as_tensor(nodes, dtype=torch.long, device=dev)
        idx_t = torch.as_tensor(idx_np, dtype=torch.long, device=dev)
        wakes.append(w.index_add(0, nodes_t, delta[idx_t]))
    return torch.cat(wakes)


def _prepare_operator_mesh(mesh, alpha, wake_mode):
    """Rebuild the exact discrete wake operator used in forward free-wake solves."""
    mode = wake_mode if wake_mode is not None else (getattr(mesh, "wake_operator_mode", None) or "fixed")
    if mode not in ("fixed", "free_filament", "free_sheet"):
        raise ValueError(f"Unknown wake_mode {mode!r}; expected 'fixed', 'free_filament', or 'free_sheet'")
    if mode == "fixed" or not mesh.groups:
        return mesh, mode
    from .wake_far_field import wall_extension
    model = wall_extension(mesh, alpha)
    if mode == "free_filament":
        from .p1_filament_free_wake import ribbon_quadrature, structured_wake
        model = ribbon_quadrature(model, {g.name: structured_wake(g) for g in model.groups})
    return model, mode


def face_sensitivity(mesh, alpha, *, kutta="pressure", device="cpu", solve_device=None,
                     disks=(), disk_inflows=None, wake_mode=None):
    """d(CL, CD_pressure)/dn per unit length, fixed area and frozen connectivity."""
    from .actuator_disk import coerce_disks
    op_mesh, resolved_mode = _prepare_operator_mesh(mesh, alpha, wake_mode)
    disk_tuple = coerce_disks(disks)
    if disk_tuple and disk_inflows is None and any(d.coupling == "two_way" for d in disk_tuple):
        from .p1_lifting_g2 import solve_multi
        st = solve_multi(op_mesh, alpha, kutta=kutta, assembly_device=device,
                         device=solve_device or "cpu", disks=disk_tuple)
        prop = st.get("propulsion") or {}
        if not prop.get("coupling_converged"):
            raise ValueError("Cannot freeze an unconverged actuator disk inflow")
        if prop.get("disks"):
            disk_inflows = [d["u_inflow"] for d in prop["disks"]]
    mirror = mirror_indices(op_mesh.xyz, op_mesh.reference_chord*1e-9)
    xyz = torch.tensor(op_mesh.xyz, dtype=torch.float64, requires_grad=True)
    if resolved_mode == "fixed" and (not op_mesh.groups or all(g.wake_wall_indices is not None for g in op_mesh.groups)):
        loads, _ = fixed_candidate_loads(
            op_mesh, xyz, alpha, kutta=kutta,
            assembly_device=device, solve_device=solve_device,
            disks=disk_tuple, disk_inflows=disk_inflows,
        )
    else:
        loads, _ = fixed_wake_geometry(
            op_mesh, xyz, wall_coordinates(op_mesh, xyz),
            op_mesh.reference_area, alpha, 160,
            kutta=kutta, assembly_device=device, solve_device=solve_device,
            disks=disk_tuple, disk_inflows=disk_inflows,
        )
    a,b,c = op_mesh.xyz[op_mesh.faces].transpose(1,0,2)
    normal = np.cross(b-a,c-a)
    normal /= np.linalg.norm(normal, axis=1)[:,None]
    fields = {}
    for i, name in enumerate(("dCL_dn", "dCD_dn")):
        grad = torch.autograd.grad(loads[i], xyz, retain_graph=i==0)[0].numpy()
        fields[name] = normal_gradient(op_mesh, grad, mirror, normal)
    return loads.detach().numpy(), fields


def normal_gradient(mesh, grad, mirror=None, normal=None):
    if mirror is None:
        mirror = mirror_indices(mesh.xyz, mesh.reference_chord*1e-9)
    if normal is None:
        a,b,c = mesh.xyz[mesh.faces].transpose(1,0,2)
        normal = np.cross(b-a,c-a)
        normal /= np.linalg.norm(normal, axis=1)[:,None]
    paired = grad + grad[mirror]*[1.,-1.,1.]
    paired[mirror==np.arange(len(grad))] *= .5
    return np.einsum("ij,ij->i", paired[mesh.faces].sum(axis=1), normal)

