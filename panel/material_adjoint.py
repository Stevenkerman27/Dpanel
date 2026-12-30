"""Implicit adjoint for attached, extruded automatic material sheets."""
import numpy as np
import torch

from .p1_assembly_torch import _doublet_block, mesh_kernel
from .p1_cst_gradient import fixed_wake_geometry
from .p1_steady_free_wake import prepare_wake_material, solve_steady_free_wake


def _map(mesh, x, wake, state, alpha):
    """Torch linearization of the default two-sided probes on a fixed branch."""
    offset = np.cumsum([0]+[len(g.wake_xyz) for g in mesh.groups])
    faces = torch.as_tensor(np.concatenate([g.wake_faces+i for i, g in zip(offset, mesh.groups)]))
    geo = mesh_kernel(wake, faces)
    triangles = torch.cat((x[mesh.faces], geo["triangles"]))
    basis = torch.block_diag(*(torch.as_tensor(g.gamma_hat) for g in mesh.groups))
    density = torch.cat((state[mesh.dof_face], (basis @ state[mesh.ndof_mu:])[faces]))
    area = geo["areas"]
    length = area.sqrt()
    centers = geo["triangles"].mean(1)
    signs = x.new_tensor([-1., 1.])
    probe = centers[:, None]+.055*length[:, None, None]*geo["normals"][:, None]*signs[None, :, None]
    delta = torch.eye(3, dtype=x.dtype)[:, None]*signs[:, None]
    points = probe[:, :, None, None]+.009*length[:, None, None, None, None]*delta
    angle = np.deg2rad(alpha)
    flow = x.new_tensor([np.cos(angle), 0., np.sin(angle)])
    potential = []
    for block in points.reshape(-1, 3).split(64):
        potential.append(block @ flow + torch.einsum("bfi,fi->b",
                         _doublet_block(triangles, block, None), density))
    values = torch.cat(potential).reshape(-1, 2, 3, 2)
    velocity = (values[..., 1]-values[..., 0]).mean(1)/(.018*length[:, None])
    weights = area.repeat_interleave(3)
    total = x.new_zeros(len(wake)).index_add(0, faces.flatten(), weights)
    nodal = torch.zeros_like(wake).index_add(0, faces.flatten(),
             (velocity*area[:, None]).repeat_interleave(3, 0))/total[:, None]
    if (nodal[:, 0] < .08).any():
        raise ValueError("Reverse flow invalidates the material adjoint")
    slope = nodal[:, 1:]/nodal[:, :1]
    targets = []
    for start, g in zip(offset, mesh.groups):
        integ = prepare_wake_material(g, streamwise=True).streamwise_integral
        increment = x.new_zeros((len(g.wake_xyz), 2)).index_add(
            0, torch.as_tensor(integ.rows),
            x.new_tensor(integ.weights)[:, None]*slope[start+integ.columns])
        increment[g.wake_attachment_nodes] = 0.
        targets.append(increment)
    return torch.cat(targets)


def material_load_vjp(mesh, alpha, seed=(1., 0.), *, iterations=24):
    """Pressure [CL, CD] and their seeded wall VJP, fixed area and extrusion.

    Solve (I-T_y)^T lambda = J_y at equilibrium; do not trace the iterations.
    The linearization uses a material displacement from each moving anchor.
    """
    if not mesh.groups or any(g.wake_wall_indices is None for g in mesh.groups):
        raise ValueError("Requires automatic extruded sheets")
    if getattr(mesh, "w1_partition", None) is not None:
        from .p1_wake_collision_w1 import restore_multirow_wake_for_free_wake
        mesh = restore_multirow_wake_for_free_wake(mesh)
    result = solve_steady_free_wake(mesh, alpha, iterations=iterations, relaxation=1.,
                                    geometry_tol=1e-9, intersection_guard=True,
                                    stop_at_equilibrium=True)
    final = result["history"][-1]
    if not result["physical_equilibrium"] or any(w["probe_adjusted_faces"] for w in final["wakes"].values()):
        raise ValueError("Requires equilibrium and unadjusted probes")
    x = torch.tensor(mesh.xyz, dtype=torch.float64, requires_grad=True)
    anchor = np.concatenate([g.wake_wall_indices for g in mesh.groups])
    original = np.vstack([g.wake_xyz for g in mesh.groups])
    moved = np.vstack([g.wake_xyz for g in result["mesh"].groups])
    y = x.new_tensor((moved-original)[:, 1:], requires_grad=True)
    wake = x[anchor]+x.new_tensor(original-mesh.xyz[anchor])+torch.nn.functional.pad(y, (1, 0))
    out, _ = fixed_wake_geometry(mesh, x, wake, mesh.reference_area, alpha, 100,
                                 kutta="pressure", include_state=True)
    target = _map(mesh, x, wake, out[2:], alpha)
    if not torch.allclose(target, y, rtol=0, atol=2e-8*mesh.reference_chord):
        raise RuntimeError("Torch material map does not reproduce equilibrium")
    objective = out[:2] @ x.new_tensor(seed)
    lam = torch.zeros_like(y)
    for count in range(1, 41):
        rhs, = torch.autograd.grad((objective, target), y, (None, lam), retain_graph=True)
        residual = (rhs-lam).abs().max().item()
        if residual < 1e-10:
            break
        lam = rhs
    else:
        raise RuntimeError("Material adjoint did not converge")
    grad, = torch.autograd.grad((objective, target), x, (None, lam))
    return out[:2].detach(), grad, dict(iterations=result["iterations"], adjoint_steps=count,
                                       residual=residual)
