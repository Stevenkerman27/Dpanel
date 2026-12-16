"""Fixed-topology CST wing and differentiable P1 Galerkin assembly experiment."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import torch

from .p1_assembly_torch import (
    cuda_assembly_chunks, gradient_map, mesh_kernel, weak_doublet_matrix,
)
from .p1_galerkin_wall import _duffy_rule
from .p1_lifting_g1 import make_wing
from .p1_lifting_g2 import MultiLiftingMesh, assemble_te_constraints, combine_wings
from .p1_pressure_kutta_torch_driver import TorchPressureModel, solve_pressure_kutta_torch
from .p1_potential_jump_torch import affine_state, solve_potential_jump
from .p1_rank_aware_torch import null_space
from .p1_solve_torch import _fast_qr_or_lstsq


def cst_geometry(code, chord_panels=4, span_panels=4, span=4., wake_panels=2):
    """GRASS 18-value Kulfan code on the fixed rectangular make_wing topology."""
    grass = Path(__file__).resolve().parents[2] / "GRASS-plane"
    if str(grass) not in sys.path:
        sys.path.insert(0, str(grass))
    from cst_airfoil_codec import cst_surfaces_at_x

    code = torch.as_tensor(code, dtype=torch.float64)
    if code.shape != (18,) or float(code[17].detach()) != 0.:
        raise ValueError("Expected a sharp-TE GRASS Kulfan code of shape (18,)")
    code = torch.cat((code[:17], torch.zeros_like(code[17:])))
    wing = make_wing(chord_panels=chord_panels, span_panels=span_panels,
                     span=span, wake_panels=wake_panels)
    xyz = torch.as_tensor(wing.xyz, dtype=code.dtype)
    x = torch.as_tensor(.5 * (1 - np.cos(np.linspace(0, np.pi, chord_panels + 1))),
                        dtype=code.dtype)
    upper, lower = cst_surfaces_at_x(code, x)
    upper, lower = upper[0], lower[0]
    z = torch.zeros(len(wing.xyz), dtype=code.dtype)
    for i in range(1, chord_panels):
        at_x = np.isclose(wing.xyz[:, 0], float(x[i]), atol=1e-12)
        z = torch.where(torch.as_tensor(at_x & (wing.xyz[:, 2] > 0)), upper[i], z)
        z = torch.where(torch.as_tensor(at_x & (wing.xyz[:, 2] < 0)), lower[i], z)
    # make_wing's two cap centres lie on the interpolated section camber line.
    k = int(np.searchsorted(x.numpy(), .42) - 1)
    fraction = (.42 - x[k]) / (x[k + 1] - x[k])
    camber = (upper + lower) / 2
    center_z = camber[k] * (1 - fraction) + camber[k + 1] * fraction
    z = torch.where(torch.as_tensor(np.isclose(wing.xyz[:, 0], .42)), center_z, z)
    return wing, torch.stack((xyz[:, 0], xyz[:, 1], z), dim=1)


def grass_section_geometry(geometry, chord_panels=4, span_panels_per_segment=2,
                           wake_panels=2, wake_length=10.):
    """GRASS section frames to a fixed symmetric P1 solid and attached wake."""
    grass = Path(__file__).resolve().parents[2] / "GRASS-plane"
    if str(grass) not in sys.path:
        sys.path.insert(0, str(grass))
    from cst_airfoil_codec import cst_surfaces_at_x
    from wing_geometry_encoder import wing_section_points

    geometry = {name: torch.as_tensor(geometry[name], dtype=torch.float64)
                for name in ("leading_edge_xyz", "chord", "twist_radians", "cst")}
    xyz0, chord, twist, code = (geometry[name] for name in
                                ("leading_edge_xyz", "chord", "twist_radians", "cst"))
    n = len(chord)
    if (n < 2 or xyz0.shape != (n, 3) or twist.shape != (n,) or code.shape != (n, 18)
            or any(not bool(torch.isfinite(value).all()) for value in geometry.values())
            or bool((xyz0[0] != 0).any()) or bool((xyz0[1:, 1] <= xyz0[:-1, 1]).any())
            or bool((chord <= 0).any()) or bool((code[:, 17] != 0).any())
            or not isinstance(span_panels_per_segment, int) or span_panels_per_segment < 1):
        raise ValueError("Require ordered GRASS sections at root origin with positive chord and sharp TE")
    code = torch.cat((code[:, :17], torch.zeros_like(code[:, 17:])), dim=1)
    geometry = dict(geometry, cst=code)
    half_panels = (n - 1) * span_panels_per_segment
    wing = make_wing(chord_panels=chord_panels, span_panels=2 * half_panels,
                     span=2., wake_panels=wake_panels, wake_length=wake_length)
    xi = torch.as_tensor(.5 * (1 - np.cos(np.linspace(0, np.pi, chord_panels + 1))))
    upper, lower = cst_surfaces_at_x(code, xi)
    placement = torch.zeros(3, dtype=chord.dtype)
    up = wing_section_points(geometry, chord[:, None] * xi, chord[:, None] * upper, placement)
    lo = wing_section_points(geometry, chord[:, None] * xi, chord[:, None] * lower, placement)
    rows = []
    for j in range(half_panels + 1):
        segment = min(j // span_panels_per_segment, n - 2)
        fraction = (j - segment * span_panels_per_segment) / span_panels_per_segment
        rows.append(((1 - fraction) * up[segment] + fraction * up[segment + 1],
                     (1 - fraction) * lo[segment] + fraction * lo[segment + 1]))
    nodes = []
    for point in wing.xyz[:-2]:
        j = int(round((point[1] + 1) * half_panels))
        i = int(np.argmin(np.abs(xi.numpy() - point[0])))
        pos = rows[abs(j - half_panels)][0 if point[2] >= 0 else 1][i]
        nodes.append(pos * torch.tensor([1., -1. if j < half_panels else 1., 1.]))
    k = int(np.searchsorted(xi.numpy(), .42) - 1)
    fraction = (.42 - xi[k]) / (xi[k + 1] - xi[k])
    camber = (rows[-1][0] + rows[-1][1]) / 2
    cap = camber[k] * (1 - fraction) + camber[k + 1] * fraction
    nodes.extend((cap * torch.tensor([1., -1., 1.]), cap))
    xyz = torch.stack(nodes)
    te = xyz[wing.te_geo]
    wake = torch.cat([te + torch.stack((chord[0] * (wake_length * k / wake_panels),
                                       chord[0] * 0, chord[0] * 0))
                      for k in range(wake_panels + 1)])
    area = 2 * torch.trapezoid(chord, xyz0[:, 1])
    values = xyz.detach().numpy()
    te_y = values[wing.te_geo, 1]
    if np.any(np.diff(te_y) <= 0):
        raise ValueError("Trailing-edge span coordinates must be strictly increasing")
    wing = replace(wing, xyz=values, wake_xyz=wake.detach().numpy(),
                   te_pair_y=te_y[1:-1], gamma_y=te_y,
                   chord=float(chord[0].detach()), span=float(te_y[-1] - te_y[0]),
                   reference_area=float(area.detach()))
    return wing, xyz, wake, area


def galerkin_operators(wing, xyz, order=3, wake_xyz=None, recompute=None, assembly_device=None,
                       saved_weak=None, save_weak=None, build_grad=True):
    """Assemble the weak operators, optionally attaching a VJP to saved matrices."""
    model = wing if isinstance(wing, MultiLiftingMesh) else combine_wings([wing])
    base = assemble_te_constraints(model, model.xyz[model.faces].mean(axis=1))
    work_dev = xyz.device
    asm_dev = work_dev if assembly_device is None else torch.device(assembly_device)
    faces = torch.as_tensor(wing.faces, dtype=torch.long, device=work_dev)
    dofs = torch.as_tensor(wing.dof_face, dtype=torch.long, device=work_dev)
    mesh = mesh_kernel(xyz, faces)
    mesh["dofs"] = dofs
    bary, weights = _duffy_rule(order)
    bary = torch.as_tensor(bary, dtype=xyz.dtype, device=work_dev)
    weights = torch.as_tensor(weights, dtype=xyz.dtype, device=work_dev)
    points = torch.einsum("qk,fkj->fqj", bary, mesh["triangles"])
    quadrature = 2 * mesh["areas"][:, None] * weights[None, :]
    test_weights = quadrature[:, :, None] * bary[None, :, :]
    checkpoint_blocks = recompute is not False
    face_chunk, target_chunk = cuda_assembly_chunks(
        asm_dev, for_grad=(saved_weak is not None or (torch.is_grad_enabled() and xyz.requires_grad))
    )
    A = weak_doublet_matrix(mesh["triangles"], points, test_weights, dofs, dofs,
                            wing.ndof_mu, wing.ndof_mu, self_faces=True,
                            face_chunk=face_chunk, target_chunk=target_chunk,
                            checkpoint_blocks=checkpoint_blocks, device=asm_dev,
                            cached_matrix=None if saved_weak is None else saved_weak[0])
    if isinstance(wing, MultiLiftingMesh):
        if wake_xyz is None:
            raise ValueError("Multi-group VJP requires the concatenated material wake coordinates")
        offsets = np.cumsum([0] + [len(g.wake_xyz) for g in wing.groups])
        wake_faces = torch.as_tensor(np.concatenate(
            [g.wake_faces + off for g, off in zip(wing.groups, offsets)]),
            dtype=torch.long, device=work_dev)
        basis = torch.block_diag(*(torch.as_tensor(g.gamma_hat, dtype=xyz.dtype, device=work_dev)
                                   for g in wing.groups))
    else:
        wake_xyz = (torch.as_tensor(wing.wake_xyz, dtype=xyz.dtype, device=work_dev)
                    if wake_xyz is None else wake_xyz.to(device=work_dev))
        wake_faces = torch.as_tensor(wing.wake_faces, dtype=torch.long, device=work_dev)
        basis = torch.as_tensor(wing.gamma_hat, dtype=xyz.dtype, device=work_dev)
    W = weak_doublet_matrix(
        wake_xyz[wake_faces], points, test_weights, wake_faces, dofs,
        len(wake_xyz), wing.ndof_mu,
        face_chunk=face_chunk, target_chunk=target_chunk,
        checkpoint_blocks=checkpoint_blocks,
        device=asm_dev, cached_matrix=None if saved_weak is None else saved_weak[1],
        source_basis=basis)
    if save_weak is not None:
        save_weak.extend((A, W))
    b = torch.zeros((wing.ndof_mu, 3), dtype=xyz.dtype, device=work_dev)
    for k in range(3):
        w = test_weights[:, :, k]
        b = b.index_add(0, dofs[:, k], -torch.einsum("fq,fqj->fj", w, points))
    mass = torch.zeros_like(A)
    local = torch.tensor([[2., 1., 1.], [1., 2., 1.], [1., 1., 2.]],
                         dtype=xyz.dtype, device=work_dev)
    for i in range(3):
        for j in range(3):
            indices = dofs[:, i] * wing.ndof_mu + dofs[:, j]
            mass = mass.reshape(-1).index_add(
                0, indices, mesh["areas"] * local[i, j] / 12).reshape_as(mass)
    grad = (gradient_map(faces, dofs, mesh["basis_gradients"], ndof=wing.ndof_mu, device=work_dev)
            if build_grad else None)
    return model, base, mesh, A, W, b, mass, grad


def fixed_wake_cst(code, alpha_deg=4., chord_panels=4, span_panels=4,
                   span=4., wake_panels=2, max_nfev=160, kutta=None,
                   pressure_recovery="area"):
    """Small sharp-TE wing, exact stationary implicit gradient.

    kutta=None follows the production closure; the differentiable path has
    no silent fallback, so a design whose trailing edge breaks the conditioning gate
    fails loudly instead of mixing two closures inside one gradient.  Pass
    kutta="pressure" to reproduce the pre-2026-11-10 studies.
    """
    wing, xyz = cst_geometry(code, chord_panels, span_panels, span, wake_panels)
    return fixed_wake_geometry(wing, xyz, None, wing.reference_area, alpha_deg, max_nfev,
                               kutta=kutta, pressure_recovery=pressure_recovery)


def fixed_wake_sections(geometry, alpha_deg=4., chord_panels=4,
                        span_panels_per_segment=2, wake_panels=2, max_nfev=160,
                        kutta=None, pressure_recovery="area"):
    wing, xyz, wake, area = grass_section_geometry(
        geometry, chord_panels, span_panels_per_segment, wake_panels)
    return fixed_wake_geometry(wing, xyz, wake, area, alpha_deg, max_nfev, kutta=kutta,
                               pressure_recovery=pressure_recovery)


def fixed_wake_surface(path, wall_xz, wake_xz, reference_area, alpha_deg=4., max_nfev=160):
    """Differentiate imported P1 wall/wake x,z coordinates at fixed y."""
    from .p1_lifting_g1 import from_dpanel_half_surface

    wing = from_dpanel_half_surface(path)
    wall_xz = torch.as_tensor(wall_xz, dtype=torch.float64)
    wake_xz = torch.as_tensor(wake_xz, dtype=torch.float64)
    if wall_xz.shape != (len(wing.xyz), 2) or wake_xz.shape != (len(wing.wake_xyz), 2):
        raise ValueError("Coordinates must match the imported P1 wall and wake topology")
    xyz = torch.stack((wall_xz[:, 0], torch.as_tensor(wing.xyz[:, 1]), wall_xz[:, 1]), dim=1)
    wake = torch.stack((wake_xz[:, 0], torch.as_tensor(wing.wake_xyz[:, 1]), wake_xz[:, 1]), dim=1)
    if wing.contact_pairs is not None and len(wing.contact_pairs):
        raise ValueError("Wake contact constraints are not supported by this derivative path")
    return fixed_wake_geometry(wing, xyz, wake, reference_area, alpha_deg, max_nfev)


def _second_primitive_log(value):
    """F(t) = t^2 (log|t|/2 - 3/4), the second primitive of log|t|, F(0)=0."""
    zero = torch.zeros_like(value)
    safe = torch.where(value == 0, torch.ones_like(value), value.abs())
    return torch.where(value == 0, zero, value * value * (0.5 * torch.log(safe) - 0.75))


def _exact_ideal_drag(gamma, y, reference_area):
    """Analytic Trefftz induced drag of a piecewise-linear full-span circulation.

    The midpoint-on-stations quadrature below is biased: fed an exactly elliptic
    loading it returns span efficiency 1.22 at 4 stations, 1.036 at 36 and 1.012 at
    144, so an optimiser can buy drag by exploiting the bias.  This is the exact
    double integral of the logarithmic kernel (see panel/trefftz_energy_exact.py).
    """
    a, b = y[:-1], y[1:]
    slope = torch.diff(gamma) / (b - a)
    kernel = (_second_primitive_log(b[:, None] - a[None, :])
              - _second_primitive_log(a[:, None] - a[None, :])
              - _second_primitive_log(b[:, None] - b[None, :])
              + _second_primitive_log(a[:, None] - b[None, :]))
    energy = (slope[:, None] * kernel * slope[None, :]).sum()
    return -energy / (2 * torch.pi * reference_area)


def _face_velocity(state, basis_gradients, dofs, grad=None):
    if grad is not None:
        return torch.einsum("fij,j->fi", grad, state[:grad.shape[2]])
    return torch.einsum("fkj,fk->fj", basis_gradients, state[dofs])


def _linear_kutta_matrix(pairs, basis_gradients, dofs, ndof_mu, ng):
    """Build linear TE velocity-jump matrix K directly from sparse face gradients."""
    n_pairs = len(pairs)
    K = basis_gradients.new_zeros((n_pairs, ndof_mu + ng))
    if n_pairs == 0:
        return K
    bg_x = basis_gradients[:, :, 0]
    row_ids, face_ids, weights = [], [], []
    for row, (top, bottom) in enumerate(pairs):
        if len(top):
            row_ids.extend([row] * len(top))
            face_ids.extend(int(f) for f in top)
            weights.extend([1.0 / len(top)] * len(top))
        if len(bottom):
            row_ids.extend([row] * len(bottom))
            face_ids.extend(int(f) for f in bottom)
            weights.extend([-1.0 / len(bottom)] * len(bottom))
    if not row_ids:
        return K
    rows_t = torch.tensor(row_ids, dtype=torch.long, device=basis_gradients.device)
    faces_t = torch.tensor(face_ids, dtype=torch.long, device=basis_gradients.device)
    wts_t = torch.tensor(weights, dtype=basis_gradients.dtype, device=basis_gradients.device)
    vals = (wts_t[:, None] * bg_x[faces_t]).reshape(-1)
    flat_idx = (rows_t[:, None] * (ndof_mu + ng) + dofs[faces_t]).reshape(-1)
    return K.reshape(-1).index_add(0, flat_idx, vals).reshape(n_pairs, ndof_mu + ng)


def _coefficients(state, mesh, reference_area, angle, wing, xyz,
                  include_ideal_drag, circulation_lift=False, ideal_drag="quadrature",
                  grad=None, v_disk_tan=None, dcp0_face=None):
    """Lift/drag coefficients of one reduced solution (explicit in x, quadratic in state)."""
    U = torch.stack((torch.cos(angle), torch.zeros_like(angle), torch.sin(angle)))
    lift = torch.stack((-torch.sin(angle), torch.zeros_like(angle), torch.cos(angle)))
    velocity = _face_velocity(state, mesh["basis_gradients"], mesh["dofs"], grad=grad)
    if v_disk_tan is not None:
        velocity = velocity + v_disk_tan
    cp = 1 - (velocity * velocity).sum(dim=1)
    if dcp0_face is not None:
        cp = cp + dcp0_face
    force = (-(cp * mesh["areas"])[:, None] * mesh["normals"]).sum(dim=0)
    coefficients = torch.stack((force @ lift, force @ U)) / reference_area
    if include_ideal_drag:
        y = xyz[torch.as_tensor(wing.te_geo, dtype=torch.long, device=xyz.device), 1]
        gamma = torch.cat((state.new_zeros(1), state[wing.ndof_mu:], state.new_zeros(1)))
        left, right = y[:-1], y[1:]
        width = right - left
        centers = (left + right) / 2
        slope = torch.diff(gamma) / width
        if ideal_drag == "exact":
            drag = _exact_ideal_drag(gamma, y, reference_area)
        else:
            logs = torch.log(torch.abs((centers[:, None] - left[None, :]) /
                                       (centers[:, None] - right[None, :])))
            downwash = -(logs @ slope) / (4 * torch.pi)
            drag = -((gamma[:-1] + gamma[1:]) * downwash * width).sum() / reference_area
        coefficients = torch.cat((coefficients, drag.reshape(1)))
        if circulation_lift:
            coefficients = torch.cat((coefficients, 2. * torch.trapezoid(gamma, y)
                                     .reshape(1) / reference_area))
    return coefficients


def _surface_cp(state, mesh, grad=None, v_disk_tan=None, dcp0_face=None):
    velocity = _face_velocity(state, mesh["basis_gradients"], mesh["dofs"], grad=grad)
    if v_disk_tan is not None:
        velocity = velocity + v_disk_tan
    cp = 1 - (velocity * velocity).sum(dim=1)
    if dcp0_face is not None:
        cp = cp + dcp0_face
    return cp


def _stationarity(state, B, rhs, reduction, pressure):
    """d/dstate of (|B s - rhs|^2 + 25 |p(s)|^2)/2, written out so it stays first order in x."""
    residual = B @ state - rhs
    p = pressure(state)
    return reduction.t() @ (B.t() @ residual + 25. * (pressure.jacobian(state).t() @ p))


def _pressure_model(model, xyz, n_unknown, recovery, velocity_bias=None, dcp0_diff=None):
    from .p1_te_recovery import matched_te_velocity_maps

    top, bottom, _ = matched_te_velocity_maps(model, xyz, method=recovery)
    return TorchPressureModel((top, bottom), n_unknown, device=xyz.device,
                              velocity_bias=velocity_bias, dcp0_diff=dcp0_diff)


def _disk_coupling_terms(model, wing, mesh, xyz, U, meta, disk_tensors, work_dev):
    """Assemble differentiable actuator-disk RHS, surface slipstream, and TE Kutta biases."""
    disks = meta.get("disks")
    if not disks:
        return None, None, None, None, None
    from .actuator_disk import duffy_rule_torch, evaluate_disk_field, weak_source_rhs
    from .p1_te_recovery import matched_te_face_weights

    param_keys = meta.get("disk_param_keys") or ()
    overrides = [{} for _ in disks]
    for (disk_idx, key), tensor in zip(param_keys, disk_tensors):
        overrides[disk_idx][key] = tensor
    overrides_arg = [ov or None for ov in overrides]
    use_sym = bool(getattr(wing, "symmetry", False))
    disk_inflows = meta.get("disk_inflows")
    v_disk_face, dcp0_face = evaluate_disk_field(
        disks, mesh["centers"], U, symmetry=use_sym,
        inflows=disk_inflows, param_overrides=overrides_arg,
    )
    sigma_disk = (v_disk_face * mesh["normals"]).sum(dim=1)
    v_disk_tan = v_disk_face - sigma_disk[:, None] * mesh["normals"]

    asm_dev = work_dev if meta["assembly_device"] is None else torch.device(meta["assembly_device"])
    bary, weights = duffy_rule_torch(3, work_dev)
    points = torch.einsum("qk,fkj->fqj", bary, mesh["triangles"])
    test_weights = (2.0 * mesh["areas"][:, None] * weights[None, :])[:, :, None] * bary[None, :, :]
    fc, tc = cuda_assembly_chunks(asm_dev, for_grad=torch.is_grad_enabled())
    rhs_disk = weak_source_rhs(
        mesh["triangles"].to(device=asm_dev), sigma_disk.to(device=asm_dev),
        points.to(device=asm_dev), test_weights.to(device=asm_dev),
        mesh["dofs"].to(device=asm_dev), wing.ndof_mu,
        self_faces=True, target_face_offset=0,
        face_chunk=fc, target_chunk=tc, device=asm_dev,
        checkpoint_blocks=(meta["recompute"] is not False),
    ).to(device=work_dev)

    n_st, (r_top, f_top, w_top), (r_bot, f_bot, w_bot) = matched_te_face_weights(model, xyz)
    v_top_bias = xyz.new_zeros((n_st, 3)).index_add(0, r_top, w_top[:, None] * v_disk_tan[f_top])
    v_bot_bias = xyz.new_zeros((n_st, 3)).index_add(0, r_bot, w_bot[:, None] * v_disk_tan[f_bot])
    dcp0_top = xyz.new_zeros((n_st,)).index_add(0, r_top, w_top * dcp0_face[f_top])
    dcp0_bot = xyz.new_zeros((n_st,)).index_add(0, r_bot, w_bot * dcp0_face[f_bot])
    return rhs_disk, v_disk_tan, dcp0_face, (v_top_bias, v_bot_bias), (dcp0_top - dcp0_bot)


def _work_device(meta, xyz):
    solve_dev = meta.get("solve_device")
    if solve_dev is None:
        return xyz.device
    return torch.device(solve_dev)


class _FixedWakeImplicit(torch.autograd.Function):
    """Pressure-Kutta coefficients with an exact implicit gradient in one assembly pass.

    The forward solve runs under no_grad and stores only the reduced solution, the
    null-space basis and the (small) Kutta Hessian.  The backward rebuilds the
    assembly once with gradients and evaluates the adjoint identity

        dJ/dx = dJ/dx|_s - lambda^T dF/dx|_s,   lambda = H^-T (dJ/dz),

    where F is the stationarity residual written in closed form.  Both terms are
    first order in the coordinates, so no graph of a graph is ever built.  This is
    necessary for a cheap backward but not sufficient for a small one: the 15 GB
    peak at 1720 faces came from the assembly checkpoint recomputing every source
    block at once (see panel/p1_assembly_torch.py:_checkpointed), not from the
    double graph.
    """

    @staticmethod
    def forward(ctx, xyz, wake, reference_area, meta, *disk_tensors):
        wing = meta["wing"]
        alpha_deg = float(meta["alpha_deg"])
        include_ideal_drag = bool(meta["include_ideal_drag"])
        circulation_lift = bool(meta.get("include_circulation_lift", False))
        ideal_drag = str(meta.get("ideal_drag", "quadrature"))
        max_nfev = int(meta["max_nfev"])
        recompute = meta["recompute"]
        work_dev = _work_device(meta, xyz)
        xyz_w = xyz.detach().to(device=work_dev)
        wake_w = wake.detach().to(device=work_dev) if wake.numel() else wake.detach().to(device=work_dev)
        area_w = reference_area.detach().to(device=work_dev)
        disk_w = tuple(t.detach().to(device=work_dev) for t in disk_tensors)
        wake_xyz = wake_w if wake_w.numel() else None
        saved_weak = []
        with torch.no_grad():
            model, base, mesh, A, W, b, mass, _ = galerkin_operators(
                wing, xyz_w, wake_xyz=wake_xyz, recompute=recompute,
                assembly_device=meta["assembly_device"],
                save_weak=saved_weak if recompute is None else None,
                build_grad=False)
            angle = torch.tensor(alpha_deg * np.pi / 180., dtype=xyz_w.dtype, device=work_dev)
            U = torch.stack((torch.cos(angle), torch.zeros_like(angle), torch.sin(angle)))
            rhs_disk, v_disk_tan, dcp0_face, vel_bias, dcp0_diff = _disk_coupling_terms(
                model, wing, mesh, xyz_w, U, meta, disk_w, work_dev,
            )
            L = torch.linalg.cholesky(mass)
            B = torch.linalg.solve_triangular(L, torch.cat((A, W), dim=1), upper=False)
            rhs_vec = b @ U if rhs_disk is None else (b @ U - rhs_disk)
            rhs = torch.linalg.solve_triangular(L, rhs_vec[:, None], upper=False)[:, 0]
            J = torch.as_tensor(base["J"], dtype=xyz_w.dtype, device=work_dev)
            pairs = [p for group in base["te_face_pairs"] for p in group]
            K = _linear_kutta_matrix(pairs, mesh["basis_gradients"], mesh["dofs"],
                                     wing.ndof_mu, W.shape[1])
            linear_basis = null_space(torch.cat((J, K), dim=0), rcond=1e-11, device=work_dev)
            z0, _, _ = _fast_qr_or_lstsq(B @ linear_basis, rhs, work_dev)
            start = linear_basis @ z0
            pressure = _pressure_model(model, xyz_w, B.shape[1],
                                        meta["pressure_recovery"],
                                        velocity_bias=vel_bias, dcp0_diff=dcp0_diff)
            result = solve_pressure_kutta_torch(
                wall_operator=B, wall_rhs=rhs, kutta_operator=J,
                x0=start, weight=5., max_nfev=max_nfev,
                device=work_dev, pressure_model=pressure)
            reduction = result.reduction
            z = result.reduced
            state = reduction @ z
            stationarity = _stationarity(state, B, rhs, reduction, pressure)
            jac = pressure.jacobian(state) @ reduction
            # z = R^-1 y turns the full Gauss-Newton term into the identity.
            # Compute the residual curvature separately in those coordinates.
            Q, R = torch.linalg.qr(torch.cat((B @ reduction, 5. * jac)), mode="reduced")
            adjoint_basis = torch.linalg.solve_triangular(R.T, reduction.T, upper=False).T
            hessian = (torch.eye(len(z), dtype=z.dtype, device=z.device)
                       + 25. * pressure.reduced_curvature(pressure(state), adjoint_basis))
            stationarity_inf = float(torch.linalg.vector_norm(stationarity, ord=float("inf")))
            factor, hessian_status = torch.linalg.cholesky_ex(hessian)
            # Scale-free gate.  |F| alone says nothing about convergence: the reduced
            # Hessian grows like O(faces^2) (8.9e3 at 132 faces, 4.6e7 at 6640), so the
            # same residual implies wildly different Newton steps.  Compare the step.
            if int(hessian_status) == 0 and bool(torch.isfinite(stationarity).all()):
                scaled_residual = torch.linalg.solve_triangular(
                    R.T, stationarity[:, None], upper=False)
                scaled_step = torch.cholesky_solve(scaled_residual, factor)
                step = torch.linalg.solve_triangular(R, scaled_step, upper=True)[:, 0]
                relative_step = float(step.abs().max()) / max(float(z.abs().max()), 1e-30)
            else:
                relative_step = float("inf")
            if (not bool(torch.isfinite(stationarity).all())
                    or not bool(torch.isfinite(hessian).all())
                    or relative_step > 1e-8 or int(hessian_status) != 0):
                raise RuntimeError("pressure Kutta is not stationary; implicit gradient is not valid "
                                   "(status=%s, stationarity_inf=%.3g, relative_step=%.3g, "
                                   "hessian_status=%d)"
                                   % (result.result.status, stationarity_inf, relative_step,
                                      int(hessian_status)))
            coefficients = _coefficients(state, mesh, area_w, angle, wing, xyz_w,
                                         include_ideal_drag, circulation_lift, ideal_drag,
                                         v_disk_tan=v_disk_tan, dcp0_face=dcp0_face)
        ctx.n_disk_tensors = len(disk_w)
        ctx.n_saved_weak = len(saved_weak)
        ctx.save_for_backward(xyz_w, wake_w, area_w, state, adjoint_basis, factor, Q,
                              *disk_w, *saved_weak)
        ctx.meta = meta
        ctx.input_devices = (xyz.device, wake.device, reference_area.device,
                             *(t.device for t in disk_tensors))
        meta["sink"]["info"] = dict(
            status=result.result.status, success=result.result.success,
            stationarity=float(torch.linalg.vector_norm(stationarity)),
            relative_step=relative_step,
            pressure_recovery=meta["pressure_recovery"],
            stationary_verified=True, evaluations=result.result.nfev)
        if meta.get("capture_cp"):
            meta["sink"]["info"]["cp_field"] = _surface_cp(
                state, mesh, v_disk_tan=v_disk_tan, dcp0_face=dcp0_face,
            ).detach().to(device=xyz.device)
        out = torch.cat((coefficients, state)) if meta.get("include_state") else coefficients
        return out.to(device=xyz.device)

    @staticmethod
    def backward(ctx, grad_coef):
        saved = ctx.saved_tensors
        xyz_w, wake_w, area_w, state, adjoint_basis, factor, Q = saved[:7]
        nd = ctx.n_disk_tensors
        disk_w = saved[7:7 + nd]
        saved_weak = saved[7 + nd:]
        meta = ctx.meta
        dev_xyz, dev_wake, dev_area, *dev_disks = ctx.input_devices
        work_dev = xyz_w.device
        grad_coef_w = grad_coef.to(device=work_dev)
        state_seed = 0.
        if meta.get("include_state"):
            grad_coef_w, state_seed = grad_coef_w[:-len(state)], grad_coef_w[-len(state):]
        wing = meta["wing"]
        alpha_deg = float(meta["alpha_deg"])
        include_ideal_drag = bool(meta["include_ideal_drag"])
        circulation_lift = bool(meta.get("include_circulation_lift", False))
        ideal_drag = str(meta.get("ideal_drag", "quadrature"))
        recompute = meta["recompute"]
        with torch.enable_grad():
            xg = xyz_w.detach().clone().requires_grad_(True)
            wg = wake_w.detach().clone().requires_grad_(True) if wake_w.numel() else wake_w
            ag = area_w.detach().clone().requires_grad_(True)
            disk_g = tuple(t.detach().clone().requires_grad_(True) for t in disk_w)
            model, base, mesh, A, W, b, mass, _ = galerkin_operators(
                wing, xg, wake_xyz=(wg if wg.numel() else None), recompute=recompute,
                assembly_device=meta["assembly_device"], saved_weak=saved_weak or None,
                build_grad=False)
            angle = torch.tensor(alpha_deg * np.pi / 180., dtype=xyz_w.dtype, device=work_dev)
            U = torch.stack((torch.cos(angle), torch.zeros_like(angle), torch.sin(angle)))
            rhs_disk, v_disk_tan, dcp0_face, vel_bias, dcp0_diff = _disk_coupling_terms(
                model, wing, mesh, xg, U, meta, disk_g, work_dev,
            )
            L = torch.linalg.cholesky(mass)
            B = torch.linalg.solve_triangular(L, torch.cat((A, W), dim=1), upper=False)
            rhs_vec = b @ U if rhs_disk is None else (b @ U - rhs_disk)
            rhs = torch.linalg.solve_triangular(L, rhs_vec[:, None], upper=False)[:, 0]
            pressure = _pressure_model(model, xg, B.shape[1],
                                        meta["pressure_recovery"],
                                        velocity_bias=vel_bias, dcp0_diff=dcp0_diff)
            coef_x = _coefficients(state, mesh, ag, angle, wing, xg,
                                   include_ideal_drag, circulation_lift, ideal_drag,
                                   v_disk_tan=v_disk_tan, dcp0_face=dcp0_face)
            wall_r = B @ state - rhs
            pressure_r = pressure(state)
            residual = torch.cat((wall_r, 5. * pressure_r))
            # d(J.T @ r) = J.T @ dr + dJ.T @ r. In scaled coordinates
            # J = Q, so contract dr with Q directly instead of reconstructing J.
            residual_jacobian_term = B.T @ wall_r.detach() + 25. * (
                pressure.jacobian(state).T @ pressure_r.detach())
            state_grad = state.detach().requires_grad_(True)
            mesh_det = dict(
                basis_gradients=mesh["basis_gradients"].detach(),
                dofs=mesh["dofs"],
                areas=mesh["areas"].detach(),
                normals=mesh["normals"].detach(),
            )
            coef_z = _coefficients(
                state_grad, mesh_det, ag.detach(), angle, wing,
                xg.detach(), include_ideal_drag, circulation_lift, ideal_drag,
                v_disk_tan=None if v_disk_tan is None else v_disk_tan.detach(),
                dcp0_face=None if dcp0_face is None else dcp0_face.detach(),
            )
            dz = adjoint_basis.T @ (torch.autograd.grad(coef_z, state_grad, grad_outputs=grad_coef_w)[0]
                                    + state_seed)
            lam = torch.cholesky_solve(dz[:, None], factor)[:, 0]
            targets = [xg, ag] + ([wg] if wg.numel() else []) + list(disk_g)
            grads = torch.autograd.grad((coef_x, residual, residual_jacobian_term), targets,
                                        grad_outputs=(grad_coef_w, -(Q @ lam),
                                                      -(adjoint_basis @ lam)), allow_unused=True)
        grad_x = None if grads[0] is None else grads[0].to(device=dev_xyz)
        grad_a = None if grads[1] is None else grads[1].to(device=dev_area)
        idx = 2
        if wg.numel():
            grad_wake = None if grads[idx] is None else grads[idx].to(device=dev_wake)
            idx += 1
        else:
            grad_wake = None
        grad_disks = tuple(
            None if grads[idx + k] is None else grads[idx + k].to(device=dev_disks[k])
            for k in range(nd)
        )
        return (grad_x, grad_wake, grad_a, None, *grad_disks)



def _affine_state(B, rhs, J, nt, ng):
    """Affine map state(gamma) = [mu_base + mapping @ gamma; gamma]; see the shared module.

    Kept as a name here because the function objects below were written against it, but the
    arithmetic lives in panel/p1_potential_jump_torch.py so the production solver and this
    autograd path cannot drift apart.
    """
    return affine_state(B, rhs, J, nt, ng)


class _PotentialJumpImplicit(torch.autograd.Function):
    """Morino potential-jump Kutta closure with an implicit gradient in the ng unknowns.

    The wall equations are linear, so the wall solution is affine in the trailing-edge
    circulation; one least-squares pass with ng + 1 right-hand sides builds that map and a
    Newton iteration on the ng trailing-edge pressures p(gamma) = 0 replaces the full
    state-space pressure-Kutta least squares.  The adjoint system is ng x ng (81 x 81 at
    0.05 m) instead of ndof x ndof (3403 x 3403).
    """

    @staticmethod
    def forward(ctx, xyz, wake, reference_area, meta, *disk_tensors):
        wing = meta["wing"]
        alpha_deg = float(meta["alpha_deg"])
        include_ideal_drag = bool(meta["include_ideal_drag"])
        circulation_lift = bool(meta.get("include_circulation_lift", False))
        ideal_drag = str(meta.get("ideal_drag", "quadrature"))
        max_nfev = int(meta["max_nfev"])
        recompute = meta["recompute"]
        work_dev = _work_device(meta, xyz)
        xyz_w = xyz.detach().to(device=work_dev)
        wake_w = wake.detach().to(device=work_dev) if wake.numel() else wake.detach().to(device=work_dev)
        area_w = reference_area.detach().to(device=work_dev)
        disk_w = tuple(t.detach().to(device=work_dev) for t in disk_tensors)
        wake_xyz = wake_w if wake_w.numel() else None
        saved_weak = []
        with torch.no_grad():
            model, base, mesh, A, W, b, mass, _ = galerkin_operators(
                wing, xyz_w, wake_xyz=wake_xyz, recompute=recompute,
                assembly_device=meta["assembly_device"],
                save_weak=saved_weak if recompute is None else None,
                build_grad=False)
            angle = torch.tensor(alpha_deg * np.pi / 180., dtype=xyz_w.dtype, device=work_dev)
            U = torch.stack((torch.cos(angle), torch.zeros_like(angle), torch.sin(angle)))
            rhs_disk, v_disk_tan, dcp0_face, vel_bias, dcp0_diff = _disk_coupling_terms(
                model, wing, mesh, xyz_w, U, meta, disk_w, work_dev,
            )
            L = torch.linalg.cholesky(mass)
            B = torch.linalg.solve_triangular(L, torch.cat((A, W), dim=1), upper=False)
            rhs_vec = b @ U if rhs_disk is None else (b @ U - rhs_disk)
            rhs = torch.linalg.solve_triangular(L, rhs_vec[:, None], upper=False)[:, 0]
            J = torch.as_tensor(base["J"], dtype=xyz_w.dtype, device=work_dev)
            nt, ng = A.shape[0], W.shape[1]
            pairs = [p for group in base["te_face_pairs"] for p in group]
            pressure = _pressure_model(model, xyz_w, B.shape[1],
                                        meta["pressure_recovery"],
                                        velocity_bias=vel_bias, dcp0_diff=dcp0_diff)
            K = _linear_kutta_matrix(pairs, mesh["basis_gradients"], mesh["dofs"],
                                     wing.ndof_mu, ng)
            basis = null_space(torch.cat((J, K), dim=0), rcond=1e-11, device=work_dev)
            z0, _, _ = _fast_qr_or_lstsq(B @ basis, rhs, work_dev)
            linear = basis @ z0
            state, info, closure_jacobian = solve_potential_jump(
                B, rhs, J, pressure, linear[nt:], nt,
                max_nfev=max_nfev, tol=1e-12, return_jacobian=True)
            gamma = state[nt:]
            coefficients = _coefficients(state, mesh, area_w, angle, wing, xyz_w,
                                         include_ideal_drag, circulation_lift, ideal_drag,
                                         v_disk_tan=v_disk_tan, dcp0_face=dcp0_face)
            lu, pivots = torch.linalg.lu_factor(closure_jacobian.T.contiguous())
        ctx.n_disk_tensors = len(disk_w)
        ctx.save_for_backward(xyz_w, wake_w, area_w, gamma, lu, pivots, *disk_w, *saved_weak)
        ctx.meta = meta
        ctx.input_devices = (xyz.device, wake.device, reference_area.device,
                             *(t.device for t in disk_tensors))
        meta["sink"]["info"] = dict(
            info, status=0, success=True, kutta="potential_jump",
            stationarity=info["stationarity_inf"], stationarity_scale=info["scale"],
            stationary_verified=True, pressure_recovery=meta["pressure_recovery"])
        if meta.get("capture_cp"):
            meta["sink"]["info"]["cp_field"] = _surface_cp(
                state, mesh, v_disk_tan=v_disk_tan, dcp0_face=dcp0_face,
            ).detach().to(device=xyz.device)
        return coefficients.to(device=xyz.device)

    @staticmethod
    def backward(ctx, grad_coef):
        saved = ctx.saved_tensors
        xyz_w, wake_w, area_w, gamma, lu, pivots = saved[:6]
        nd = ctx.n_disk_tensors
        disk_w = saved[6:6 + nd]
        saved_weak = saved[6 + nd:]
        meta = ctx.meta
        dev_xyz, dev_wake, dev_area, *dev_disks = ctx.input_devices
        work_dev = xyz_w.device
        grad_coef_w = grad_coef.to(device=work_dev)
        wing = meta["wing"]
        alpha_deg = float(meta["alpha_deg"])
        include_ideal_drag = bool(meta["include_ideal_drag"])
        circulation_lift = bool(meta.get("include_circulation_lift", False))
        ideal_drag = str(meta.get("ideal_drag", "quadrature"))
        recompute = meta["recompute"]
        with torch.enable_grad():
            xg = xyz_w.detach().clone().requires_grad_(True)
            wg = wake_w.detach().clone().requires_grad_(True) if wake_w.numel() else wake_w
            ag = area_w.detach().clone().requires_grad_(True)
            disk_g = tuple(t.detach().clone().requires_grad_(True) for t in disk_w)
            model, base, mesh, A, W, b, mass, _ = galerkin_operators(
                wing, xg, wake_xyz=(wg if wg.numel() else None), recompute=recompute,
                assembly_device=meta["assembly_device"], saved_weak=saved_weak or None,
                build_grad=False)
            angle = torch.tensor(alpha_deg * np.pi / 180., dtype=xg.dtype, device=work_dev)
            U = torch.stack((torch.cos(angle), torch.zeros_like(angle), torch.sin(angle)))
            rhs_disk, v_disk_tan, dcp0_face, vel_bias, dcp0_diff = _disk_coupling_terms(
                model, wing, mesh, xg, U, meta, disk_g, work_dev,
            )
            L = torch.linalg.cholesky(mass)
            B = torch.linalg.solve_triangular(L, torch.cat((A, W), dim=1), upper=False)
            rhs_vec = b @ U if rhs_disk is None else (b @ U - rhs_disk)
            rhs = torch.linalg.solve_triangular(L, rhs_vec[:, None], upper=False)[:, 0]
            J = torch.as_tensor(base["J"], dtype=xg.dtype, device=work_dev)
            nt, ng = A.shape[0], W.shape[1]
            mu_base, mapping = _affine_state(B, rhs, J, nt, ng)
            state = torch.cat((mu_base + mapping @ gamma, gamma), dim=0)
            pressure = _pressure_model(model, xg, B.shape[1],
                                        meta["pressure_recovery"],
                                        velocity_bias=vel_bias, dcp0_diff=dcp0_diff)
            p = pressure(state)
            coef = _coefficients(state, mesh, ag, angle, wing, xg,
                                 include_ideal_drag, circulation_lift, ideal_drag,
                                 v_disk_tan=v_disk_tan, dcp0_face=dcp0_face)
            dz = torch.autograd.grad(coef, state, grad_outputs=grad_coef_w, retain_graph=True)[0]
            target = mapping.detach().t() @ dz[:nt] + dz[nt:]
            lam = torch.linalg.lu_solve(lu, pivots, target[:, None])[:, 0]
            targets = [xg, ag] + ([wg] if wg.numel() else []) + list(disk_g)
            grads = torch.autograd.grad((coef, p), targets,
                                        grad_outputs=(grad_coef_w, -lam), allow_unused=True)
        grad_x = None if grads[0] is None else grads[0].to(device=dev_xyz)
        grad_a = None if grads[1] is None else grads[1].to(device=dev_area)
        idx = 2
        if wg.numel():
            grad_wake = None if grads[idx] is None else grads[idx].to(device=dev_wake)
            idx += 1
        else:
            grad_wake = None
        grad_disks = tuple(
            None if grads[idx + k] is None else grads[idx + k].to(device=dev_disks[k])
            for k in range(nd)
        )
        return (grad_x, grad_wake, grad_a, None, *grad_disks)

def fixed_wake_geometry(wing, xyz, wake, reference_area, alpha_deg, max_nfev,
                        include_ideal_drag=False, include_circulation_lift=False,
                        ideal_drag="quadrature", recompute=None, kutta=None,
                        pressure_recovery="area", assembly_device=None, capture_cp=False,
                        include_state=False, solve_device=None,
                        disks=(), disk_params=None, disk_inflows=None):
    """Kutta-closed coefficients and the implicit gradient, at the cost of one assembly.

    kutta=None takes the production closure (PRODUCTION_KUTTA); pass
    kutta="pressure" for the weighted pressure-Kutta least squares that every study
    before 2026-11-10 used.  The Morino closure is solved by Newton in the ng
    trailing-edge unknowns and refuses an ill-conditioned tip (docs/archive/notes/KUTTA_CONDITION.md
    sections 8 and 11); this path never falls back, because a gradient must belong to
    one closure.
    pressure_recovery="area" reconstructs both bank velocities at the same TE node.
    All load coefficients use the supplied reference_area. Pass a constant area
    for fixed-reference shape optimization, or a tensor to differentiate its variation.
    By default assembly adjoints reuse the forward matrices and stream one source
    block at a time. Explicit recompute=True uses per-block checkpointing instead.
    """
    from .actuator_disk import coerce_disks
    if kutta is None:
        from .p1_lifting_g2 import PRODUCTION_KUTTA
        kutta = PRODUCTION_KUTTA
    if wake is None:
        wake = torch.zeros(0, dtype=xyz.dtype, device=xyz.device)
    elif not torch.is_tensor(wake):
        wake = torch.as_tensor(wake, dtype=xyz.dtype, device=xyz.device)
    if not torch.is_tensor(reference_area):
        reference_area = torch.as_tensor(float(reference_area), dtype=xyz.dtype, device=xyz.device)
    if pressure_recovery not in ("area", "quadratic"):
        raise ValueError("pressure_recovery must be area or quadratic")
    if include_state and kutta != "pressure":
        raise ValueError("Differentiable flow state requires pressure Kutta")
    disk_tuple = coerce_disks(disks)
    disk_param_keys = []
    flat_disk_tensors = []
    if disk_params is not None:
        if isinstance(disk_params, dict):
            param_list = [disk_params]
        else:
            param_list = list(disk_params)
        if len(param_list) != len(disk_tuple):
            raise ValueError("disk_params length must match disks length")
        for d_idx, mapping in enumerate(param_list):
            if not mapping:
                continue
            for key, val in mapping.items():
                disk_param_keys.append((d_idx, key))
                flat_disk_tensors.append(
                    val if torch.is_tensor(val)
                    else torch.as_tensor(val, dtype=xyz.dtype, device=xyz.device)
                )
    sink = {}
    inflows_t = None
    if disk_inflows is not None:
        inflows_t = [
            None if v is None else torch.as_tensor(v, dtype=xyz.dtype, device=xyz.device)
            for v in disk_inflows
        ]
    meta = dict(wing=wing, alpha_deg=alpha_deg, include_ideal_drag=include_ideal_drag,
                include_circulation_lift=include_circulation_lift, ideal_drag=ideal_drag,
                max_nfev=max_nfev, recompute=recompute, sink=sink,
                pressure_recovery=pressure_recovery, assembly_device=assembly_device,
                solve_device=solve_device,
                capture_cp=bool(capture_cp), include_state=include_state,
                disks=disk_tuple, disk_param_keys=tuple(disk_param_keys),
                disk_inflows=inflows_t)
    if kutta == "potential_jump":
        coefficients = _PotentialJumpImplicit.apply(
            xyz, wake, reference_area, meta, *flat_disk_tensors)
    elif kutta == "pressure":
        coefficients = _FixedWakeImplicit.apply(
            xyz, wake, reference_area, meta, *flat_disk_tensors)
    else:
        raise ValueError("unknown kutta closure %r" % (kutta,))
    return coefficients, sink["info"]
