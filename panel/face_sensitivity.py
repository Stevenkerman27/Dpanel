"""Symmetric, conforming normal motion of one wall triangle at a time."""
import numpy as np
import torch
from scipy.spatial import cKDTree

from .automatic_wake import fixed_candidate_loads
from .p1_cst_gradient import fixed_wake_geometry
from .p1_symmetry import mirror_indices


def wall_coordinates(mesh, xyz):
    """Hold material offsets fixed. Non-extruded meshes move attachment nodes only."""
    delta = xyz - torch.as_tensor(mesh.xyz)
    wakes = []
    for g in mesh.groups:
        w = torch.as_tensor(g.wake_xyz)
        nodes = np.asarray(g.wake_attachment_nodes)
        dist, idx = cKDTree(mesh.xyz).query(g.wake_xyz[nodes])
        if dist.max() > mesh.reference_chord*1e-8:
            raise ValueError("Wake anchors do not coincide with the wall")
        wakes.append(w.index_add(0, torch.as_tensor(nodes), delta[idx]))
    return torch.cat(wakes)


def face_sensitivity(mesh, alpha, *, kutta="pressure", device="cpu", solve_device=None,
                     disks=(), disk_inflows=None):
    """d(CL, CD_pressure)/dn per unit length, fixed area and frozen connectivity."""
    from .actuator_disk import coerce_disks
    disk_tuple = coerce_disks(disks)
    if disk_tuple and disk_inflows is None and any(d.coupling == "two_way" for d in disk_tuple):
        from .p1_lifting_g2 import solve_multi
        st = solve_multi(mesh, alpha, kutta=kutta, assembly_device=device,
                         device=solve_device or "cpu", disks=disk_tuple)
        prop = st.get("propulsion") or {}
        if prop.get("disks"):
            disk_inflows = [d["u_inflow"] for d in prop["disks"]]
    mirror = mirror_indices(mesh.xyz, mesh.reference_chord*1e-9)
    xyz = torch.tensor(mesh.xyz, dtype=torch.float64, requires_grad=True)
    if all(g.wake_wall_indices is not None for g in mesh.groups):
        loads, _ = fixed_candidate_loads(
            mesh, xyz, alpha, kutta=kutta,
            assembly_device=device, solve_device=solve_device,
            disks=disk_tuple, disk_inflows=disk_inflows,
        )
    else:
        loads, _ = fixed_wake_geometry(
            mesh, xyz, wall_coordinates(mesh, xyz),
            mesh.reference_area, alpha, 160,
            kutta=kutta, assembly_device=device, solve_device=solve_device,
            disks=disk_tuple, disk_inflows=disk_inflows,
        )
    a,b,c = mesh.xyz[mesh.faces].transpose(1,0,2)
    normal = np.cross(b-a,c-a)
    normal /= np.linalg.norm(normal, axis=1)[:,None]
    fields = {}
    for i, name in enumerate(("dCL_dn", "dCD_dn")):
        grad = torch.autograd.grad(loads[i], xyz, retain_graph=i==0)[0].numpy()
        fields[name] = normal_gradient(mesh, grad, mirror, normal)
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

