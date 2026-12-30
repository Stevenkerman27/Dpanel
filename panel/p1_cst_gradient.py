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
    camber = .5 * (upper + lower)
    for i in range(1, chord_panels):
        at_x = np.isclose(wing.xyz[:, 0], float(x[i]), atol=1e-12)
        z = torch.where(torch.as_tensor(at_x & (wing.xyz[:, 2] > 0)), upper[i], z)
        z = torch.where(torch.as_tensor(at_x & (wing.xyz[:, 2] < 0)), lower[i], z)
        z = torch.where(torch.as_tensor(at_x & (wing.xyz[:, 2] == 0)), camber[i], z)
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
    for point in wing.xyz:
        j = int(round((point[1] + 1) * half_panels))
        i = int(np.argmin(np.abs(xi.numpy() - point[0])))
        up_row, lo_row = rows[abs(j - half_panels)]
        if point[2] > 0:
            pos = up_row[i]
        elif point[2] < 0:
            pos = lo_row[i]
        else:
            pos = .5 * (up_row[i] + lo_row[i])
        nodes.append(pos * torch.tensor([1., -1. if j < half_panels else 1., 1.]))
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
                       saved_weak=None, save_weak=None, build_grad=True, half_tests=False):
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
    points_all = torch.einsum("qk,fkj->fqj", bary, mesh["triangles"])
    areas_all = mesh["areas"]
    if half_tests:
        # Slice strictly to +y target faces so weak_doublet_matrix halves nf in both fwd and bwd.
        f_half = int(wing.n_half_faces)
        points = points_all[:f_half]
        areas_t = 2.0 * areas_all[:f_half]
        dofs_t = dofs[:f_half]
    else:
        points = points_all
        areas_t = areas_all
        dofs_t = dofs
    quadrature = 2 * areas_t[:, None] * weights[None, :]
    test_weights = quadrature[:, :, None] * bary[None, :, :]
    checkpoint_blocks = recompute is not False
    face_chunk, target_chunk = cuda_assembly_chunks(
        asm_dev, for_grad=(saved_weak is not None or (torch.is_grad_enabled() and xyz.requires_grad))
    )
    A = weak_doublet_matrix(mesh["triangles"], points, test_weights, dofs, dofs_t,
                            wing.ndof_mu, wing.ndof_mu, self_faces=True,
                            face_chunk=face_chunk, target_chunk=target_chunk,
                            checkpoint_blocks=checkpoint_blocks, device=asm_dev,
                            target_face_offset=0,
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
    from .p1_wake_collision_w1 import (
        build_w1_virtual_pot_wake_torch,
        eval_w1_far_velocity_torch,
        get_w1_partition,
        weak_source_matrix_torch,
    )
    w1_part = get_w1_partition(wing)
    if w1_part is None:
        W = weak_doublet_matrix(
            wake_xyz[wake_faces], points, test_weights, wake_faces, dofs_t,
            len(wake_xyz), wing.ndof_mu,
            face_chunk=face_chunk, target_chunk=target_chunk,
            checkpoint_blocks=checkpoint_blocks,
            device=asm_dev, cached_matrix=None if saved_weak is None else saved_weak[1],
            source_basis=basis)
    else:
        clean_m = torch.as_tensor(w1_part.clean_wake_mask, dtype=torch.bool, device=work_dev)
        wf_clean = wake_faces[clean_m]
        w_tris_all = wake_xyz[wf_clean]
        w_dofs_all = wf_clean
        w_basis_all = basis
        if w1_part.n_pot_strips > 0 and basis.shape[1] > 0:
            pot_built = build_w1_virtual_pot_wake_torch(w1_part, wake_xyz, basis)
            if pot_built is not None:
                pt_t, pd_t, pb_t = pot_built
                w_tris_all = torch.cat((w_tris_all, pt_t), dim=0)
                w_dofs_all = torch.cat((w_dofs_all, pd_t + len(wake_xyz)), dim=0)
                w_basis_all = torch.cat((w_basis_all, pb_t), dim=0)
        cached_w = None if saved_weak is None else saved_weak[1]
        W_clean = weak_doublet_matrix(
            w_tris_all, points, test_weights, w_dofs_all, dofs_t,
            len(w_basis_all), wing.ndof_mu,
            face_chunk=face_chunk, target_chunk=target_chunk,
            checkpoint_blocks=checkpoint_blocks,
            device=asm_dev, cached_matrix=cached_w,
            source_basis=w_basis_all)
        if w1_part.n_soft_faces > 0 and basis.shape[1] > 0:
            v_wall_full = eval_w1_far_velocity_torch(
                w1_part,
                _length_scale(wing),
                wake_xyz.to(device=asm_dev),
                basis.to(device=asm_dev),
                mesh["triangles"].to(device=asm_dev),
                checkpoint_blocks=checkpoint_blocks,
            ).to(device=work_dev)
            sigma_full = (v_wall_full * mesh["normals"][:, :, None]).sum(dim=1)
            w1_v_tan_full = v_wall_full - mesh["normals"][:, :, None] * sigma_full[:, None, :]
            cached_s = None if (saved_weak is None or len(saved_weak) < 3) else saved_weak[2]
            W_soft = weak_source_matrix_torch(
                mesh["triangles"].to(device=asm_dev),
                sigma_full.to(device=asm_dev),
                points.to(device=asm_dev),
                test_weights.to(device=asm_dev),
                dofs_t.to(device=asm_dev),
                wing.ndof_mu,
                self_faces=True,
                target_face_offset=0,
                face_chunk=face_chunk,
                target_chunk=target_chunk,
                device=asm_dev,
                checkpoint_blocks=checkpoint_blocks,
                cached_matrix=cached_s,
            ).to(device=work_dev)
            W = W_clean + W_soft
            mesh["w1_v_tan_full"] = w1_v_tan_full
            if save_weak is not None:
                save_weak.extend((A, W_clean, W_soft))
        else:
            W = W_clean
            if save_weak is not None:
                save_weak.extend((A, W_clean))
    if save_weak is not None and w1_part is None:
        save_weak.extend((A, W))
    b = torch.zeros((wing.ndof_mu, 3), dtype=xyz.dtype, device=work_dev)
    for k in range(3):
        w = test_weights[:, :, k]
        b = b.index_add(0, dofs_t[:, k], -torch.einsum("fq,fqj->fj", w, points))
    mass = torch.zeros_like(A)
    local = torch.tensor([[2., 1., 1.], [1., 2., 1.], [1., 1., 2.]],
                         dtype=xyz.dtype, device=work_dev)
    for i in range(3):
        for j in range(3):
            indices = dofs_t[:, i] * wing.ndof_mu + dofs_t[:, j]
            mass = mass.reshape(-1).index_add(
                0, indices, areas_t * local[i, j] / 12).reshape_as(mass)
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


def _face_velocity(state, basis_gradients, dofs, grad=None, mesh=None):
    if grad is not None:
        v_raw = torch.einsum("fij,j->fi", grad, state[:grad.shape[2]])
    else:
        v_raw = torch.einsum("fkj,fk->fj", basis_gradients, state[dofs])
    vel_rec = None if mesh is None else mesh.get("vel_recovery")
    if vel_rec is not None:
        from .p1_velocity_recovery import recover_smooth_face_velocity_torch
        fc_t, nf_val = vel_rec
        return recover_smooth_face_velocity_torch(v_raw, mesh["areas"], mesh["normals"], fc_t, nf_val)
    return v_raw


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
    velocity = _face_velocity(state, mesh["basis_gradients"], mesh["dofs"], grad=grad, mesh=mesh)
    w1_v_tan = mesh.get("w1_v_tan_full")
    if w1_v_tan is not None and state.numel() > wing.ndof_mu:
        velocity = velocity + torch.einsum("fig,g->fi", w1_v_tan, state[wing.ndof_mu:])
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
    velocity = _face_velocity(state, mesh["basis_gradients"], mesh["dofs"], grad=grad, mesh=mesh)
    w1_v_tan = mesh.get("w1_v_tan_full")
    if w1_v_tan is not None:
        ng_w1 = int(w1_v_tan.shape[2])
        if ng_w1 > 0 and state.numel() >= ng_w1:
            velocity = velocity + torch.einsum("fig,g->fi", w1_v_tan, state[-ng_w1:])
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


def _length_scale(wing) -> float:
    scale = float(getattr(wing, "numerical_chord", getattr(wing, "reference_chord", getattr(wing, "chord", 1.0))))
    if not (np.isfinite(scale) and scale > 0.0):
        raise ValueError("Positive finite reference chord is required")
    return scale


def _pressure_model(model, xyz, n_unknown, recovery, velocity_bias=None, dcp0_diff=None,
                    length_scale=1.0, w1_v_tan_full=None):
    from .p1_te_recovery import matched_te_face_weights, matched_te_velocity_maps

    top, bottom, _ = matched_te_velocity_maps(model, xyz, method=recovery)
    if length_scale != 1.0:
        top = top * length_scale
        bottom = bottom * length_scale
    if w1_v_tan_full is not None and int(w1_v_tan_full.shape[2]) > 0:
        n_st, (r_top, f_top, w_top), (r_bot, f_bot, w_bot) = matched_te_face_weights(model, xyz)
        ng_full = int(w1_v_tan_full.shape[2])
        v_top_g = xyz.new_zeros((n_st, 3, ng_full)).index_add(
            0, r_top, w_top[:, None, None] * w1_v_tan_full[f_top])
        v_bot_g = xyz.new_zeros((n_st, 3, ng_full)).index_add(
            0, r_bot, w_bot[:, None, None] * w1_v_tan_full[f_bot])
        top = torch.cat((top, v_top_g * length_scale), dim=2)
        bottom = torch.cat((bottom, v_bot_g * length_scale), dim=2)
    return TorchPressureModel((top, bottom), n_unknown, device=xyz.device,
                              velocity_bias=velocity_bias, dcp0_diff=dcp0_diff,
                              forward_branch=True)


def _disk_coupling_terms(model, wing, mesh, xyz, U, meta, disk_tensors, work_dev):
    """Assemble differentiable actuator-disk RHS, surface slipstream, and TE Kutta biases."""
    disks = meta.get("disks")
    if not disks:
        return None, None, None, None, None
    from .actuator_disk import duffy_rule_torch, disk_wall_field, weak_source_rhs
    from .p1_te_recovery import matched_te_face_weights

    param_keys = meta.get("disk_param_keys") or ()
    overrides = [{} for _ in disks]
    for (disk_idx, key), tensor in zip(param_keys, disk_tensors):
        overrides[disk_idx][key] = tensor
    overrides_arg = [ov or None for ov in overrides]
    disk_inflows = meta.get("disk_inflows")
    # fixed_wake_geometry always assembles the full-domain Galerkin wall matrix
    # (no half-domain algebraic reduction), so expand_disks only mirrors disks
    # physically without imposing half-domain swirl restrictions.
    v_disk_face, dcp0_face = disk_wall_field(
        disks, mesh["triangles"], U, symmetry=False,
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


def _assemble_whitened_system(
    meta, xg, wg, disk_g, work_dev, *,
    save_weak=None, saved_weak=None, return_whitening_factors: bool = False,
):
    """Shared Galerkin + disk coupling + Cholesky whitening for implicit adjoint forward/backward."""
    wing = meta["wing"]
    alpha_deg = float(meta["alpha_deg"])
    half_tests = bool(getattr(wing, "half_model", False) and wing.symmetry and not meta["disks"])
    model, base, mesh, A, W, b, mass, _ = galerkin_operators(
        wing, xg, wake_xyz=(wg if wg.numel() else None), recompute=meta["recompute"],
        assembly_device=meta["assembly_device"],
        save_weak=save_weak, saved_weak=saved_weak, build_grad=False, half_tests=half_tests)
    from .p1_velocity_recovery import get_mesh_velocity_fans
    fc_np, nf_val = get_mesh_velocity_fans(wing)
    mesh["vel_recovery"] = (torch.as_tensor(fc_np, dtype=torch.long, device=work_dev), nf_val)
    angle = torch.tensor(alpha_deg * np.pi / 180., dtype=xg.dtype, device=work_dev)
    U = torch.stack((torch.cos(angle), torch.zeros_like(angle), torch.sin(angle)))
    rhs_disk, v_disk_tan, dcp0_face, vel_bias, dcp0_diff = _disk_coupling_terms(
        model, wing, mesh, xg, U, meta, disk_g, work_dev)
    L_ref = _length_scale(wing)
    inv_L = 1.0 / L_ref
    inv_L2 = inv_L * inv_L
    if half_tests:
        from .p1_symmetry import symmetry_maps
        index, gamma = symmetry_maps(wing)
        ix = torch.as_tensor(index, device=work_dev, dtype=torch.long)
        P = torch.nn.functional.one_hot(ix, int(index.max()) + 1).to(xg.dtype)
        G = torch.as_tensor(gamma, device=work_dev, dtype=xg.dtype)
        lift = torch.block_diag(P, G)
        base["even_basis"] = lift / torch.linalg.vector_norm(lift, dim=0)
        A, W, b, mass = P.T @ A, P.T @ W, P.T @ b, P.T @ mass @ P
    L = torch.linalg.cholesky(mass)
    B = torch.linalg.solve_triangular(L, torch.cat((A, W), dim=1), upper=False) * inv_L
    rhs_vec = b @ U if rhs_disk is None else (b @ U - rhs_disk)
    rhs = torch.linalg.solve_triangular(L, rhs_vec[:, None], upper=False)[:, 0] * inv_L2
    pressure = _pressure_model(
        model, xg, B.shape[1], meta["pressure_recovery"],
        velocity_bias=vel_bias, dcp0_diff=dcp0_diff, length_scale=L_ref,
        w1_v_tan_full=mesh.get("w1_v_tan_full"))
    if return_whitening_factors:
        return base, mesh, A, W, angle, B, rhs, pressure, v_disk_tan, dcp0_face, L, b
    return base, mesh, A, W, angle, B, rhs, pressure, v_disk_tan, dcp0_face


def _feasible_basis(base, constraints, device):
    # The half-model forward solve excludes antisymmetric perturbations. Apply
    # exactly the same restriction before testing stationarity and curvature.
    even = base.get("even_basis")
    if even is None:
        return null_space(constraints, rcond=1e-11, device=device)
    return even @ null_space(constraints @ even, rcond=1e-11, device=device)


def _linear_kutta_start(base, mesh, wing, B, rhs, J, ng, work_dev):
    L_ref = _length_scale(wing)
    pairs = [p for group in base["te_face_pairs"] for p in group]
    K = _linear_kutta_matrix(pairs, mesh["basis_gradients"], mesh["dofs"], wing.ndof_mu, ng) * L_ref
    w1_v_tan = mesh.get("w1_v_tan_full")
    if w1_v_tan is not None and ng > 0:
        for row_i, (top_f, bot_f) in enumerate(pairs):
            if len(top_f):
                K[row_i, wing.ndof_mu:] = K[row_i, wing.ndof_mu:] + w1_v_tan[list(top_f), 0, :].mean(dim=0) * L_ref
            if len(bot_f):
                K[row_i, wing.ndof_mu:] = K[row_i, wing.ndof_mu:] - w1_v_tan[list(bot_f), 0, :].mean(dim=0) * L_ref
    basis = _feasible_basis(base, torch.cat((J, K), dim=0), work_dev)
    z0, _, _ = _fast_qr_or_lstsq(B @ basis, rhs, work_dev)
    return basis @ z0


def _unpack_implicit_grads(grads, wg, nd, input_devices):
    dev_xyz, dev_wake, dev_area, *dev_disks = input_devices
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
        include_ideal_drag = bool(meta["include_ideal_drag"])
        circulation_lift = bool(meta.get("include_circulation_lift", False))
        ideal_drag = str(meta.get("ideal_drag", "quadrature"))
        max_nfev = int(meta["max_nfev"])
        recompute = meta["recompute"]
        work_dev = _work_device(meta, xyz)
        xyz_w = xyz.detach().to(device=work_dev)
        wake_w = wake.detach().to(device=work_dev)
        area_w = reference_area.detach().to(device=work_dev)
        disk_w = tuple(t.detach().to(device=work_dev) for t in disk_tensors)
        saved_weak = []
        static_cache = meta.get("static_adjoint_cache")
        use_static_cache = (static_cache is not None) and (not disk_w) and (recompute is None)
        with torch.no_grad():
            cache_hit = False
            if use_static_cache:
                half_tests = bool(getattr(wing, "half_model", False) and wing.symmetry)
                dof_face_t = torch.as_tensor(wing.dof_face, dtype=torch.long, device=work_dev)
                from .p1_wake_collision_w1 import get_w1_partition
                w1_p = get_w1_partition(wing)
                w1_key = None if w1_p is None else (
                    w1_p.clean_wake_mask.tobytes(),
                    w1_p.soft_wake_mask.tobytes(),
                    w1_p.w_hit.tobytes(),
                    int(w1_p.n_soft_faces),
                    int(w1_p.n_pot_strips),
                )
                scalar_key = (
                    str(work_dev),
                    str(meta["assembly_device"]),
                    str(meta["pressure_recovery"]),
                    float(_length_scale(wing)),
                    int(wing.ndof_mu),
                    int(len(wing.faces)),
                    half_tests,
                    w1_key,
                )
                entry = static_cache.get("__static_adjoint__")
                if (
                    entry is not None
                    and entry["scalar_key"] == scalar_key
                    and entry["xyz_w"].shape == xyz_w.shape
                    and entry["xyz_w"].dtype == xyz_w.dtype
                    and entry["xyz_w"].device == xyz_w.device
                    and entry["wake_w"].shape == wake_w.shape
                    and entry["wake_w"].dtype == wake_w.dtype
                    and entry["wake_w"].device == wake_w.device
                    and entry["dof_face"].shape == dof_face_t.shape
                    and torch.equal(entry["xyz_w"], xyz_w)
                    and torch.equal(entry["wake_w"], wake_w)
                    and torch.equal(entry["dof_face"], dof_face_t)
                ):
                    saved_weak = list(entry["saved_weak"])
                    base = entry["base"]
                    mesh = entry["mesh"]
                    A = entry["A"]
                    W = entry["W"]
                    B = entry["B"]
                    pressure = entry["pressure"]
                    J = entry["J"]
                    reduction = entry["reduction_full"]
                    L_chol = entry["L_chol"]
                    b_mat = entry["b_mat"]
                    L_ref_c = _length_scale(wing)
                    inv_L2_c = 1.0 / (L_ref_c * L_ref_c)
                    angle = torch.tensor(float(meta["alpha_deg"]) * np.pi / 180., dtype=xyz_w.dtype, device=work_dev)
                    U = torch.stack((torch.cos(angle), torch.zeros_like(angle), torch.sin(angle)))
                    rhs = torch.linalg.solve_triangular(L_chol, (b_mat @ U)[:, None], upper=False)[:, 0] * inv_L2_c
                    v_disk_tan = None
                    dcp0_face = None
                    cache_hit = True
                    static_cache["__static_adjoint_hits__"] = int(static_cache.get("__static_adjoint_hits__", 0)) + 1
            if not cache_hit:
                if use_static_cache:
                    (base, mesh, A, W, angle, B, rhs, pressure,
                     v_disk_tan, dcp0_face, L_chol, b_mat) = _assemble_whitened_system(
                        meta, xyz_w, wake_w, disk_w, work_dev,
                        save_weak=saved_weak if recompute is None else None,
                        return_whitening_factors=True)
                    J = torch.as_tensor(base["J"], dtype=xyz_w.dtype, device=work_dev)
                    reduction = _feasible_basis(base, J, work_dev) if "even_basis" in base else None
                    static_cache["__static_adjoint__"] = {
                        "scalar_key": scalar_key,
                        "xyz_w": xyz_w.detach().clone(),
                        "wake_w": wake_w.detach().clone(),
                        "dof_face": dof_face_t.detach().clone(),
                        "saved_weak": tuple(t.detach() for t in saved_weak),
                        "base": base,
                        "mesh": mesh,
                        "A": A,
                        "W": W,
                        "B": B,
                        "pressure": pressure,
                        "J": J,
                        "reduction_full": reduction,
                        "L_chol": L_chol,
                        "b_mat": b_mat,
                    }
                else:
                    base, mesh, A, W, angle, B, rhs, pressure, v_disk_tan, dcp0_face = _assemble_whitened_system(
                        meta, xyz_w, wake_w, disk_w, work_dev,
                        save_weak=saved_weak if recompute is None else None)
                    J = torch.as_tensor(base["J"], dtype=xyz_w.dtype, device=work_dev)
                    reduction = _feasible_basis(base, J, work_dev) if "even_basis" in base else None
            start = None
            init_state_raw = meta.get("initial_state")
            if init_state_raw is not None:
                L_ref_init = _length_scale(wing)
                x0_cand = torch.as_tensor(init_state_raw, dtype=xyz_w.dtype, device=work_dev).reshape(-1) / L_ref_init
                if x0_cand.shape == (B.shape[1],) and bool(torch.isfinite(x0_cand).all()):
                    if reduction is None:
                        reduction = _feasible_basis(base, J, work_dev)
                    x0_proj = reduction @ (reduction.mT @ x0_cand)
                    p_res0 = pressure(x0_proj)
                    p_rms0 = float(torch.linalg.vector_norm(p_res0)) / (max(int(p_res0.numel()), 1) ** 0.5)
                    if np.isfinite(p_rms0) and p_rms0 <= 1e-2:
                        start = x0_proj
            used_warm_start = start is not None
            if not used_warm_start:
                start = _linear_kutta_start(base, mesh, wing, B, rhs, J, W.shape[1], work_dev)

            def _eval_full_newton(z_cur, red_cur, BN_cur):
                st_cur = red_cur @ z_cur
                wall_r = B @ st_cur - rhs
                p_r = pressure(st_cur)
                cost_cur = 0.5 * float(wall_r @ wall_r + 25. * (p_r @ p_r))
                p_jac = pressure.jacobian(st_cur)
                stat_cur = red_cur.t() @ (B.t() @ wall_r + 25. * (p_jac.t() @ p_r))
                jac_cur = p_jac @ red_cur
                # z = R^-1 y turns the full Gauss-Newton term into the identity.
                # Compute the residual curvature separately in those coordinates.
                Q_cur, R_cur = torch.linalg.qr(torch.cat((BN_cur, 5. * jac_cur)), mode="reduced")
                ab_cur = torch.linalg.solve_triangular(R_cur.T, red_cur.T, upper=False).T
                # Recover the pressure multiplier from the linearized least
                # squares residual. At stationarity this is exactly p_r; unlike
                # subtracting squared velocities it resolves tiny residuals on
                # highly stretched trailing-edge elements.
                residual = torch.cat((wall_r, 5. * p_r))
                scaled = Q_cur.T @ residual
                p_equil = p_r - (Q_cur[len(wall_r):] @ scaled) / 5.
                H_cur = (torch.eye(len(z_cur), dtype=z_cur.dtype, device=z_cur.device)
                         + 25. * pressure.reduced_curvature(p_equil, ab_cur, state=st_cur))
                stat_inf_cur = float(torch.linalg.vector_norm(stat_cur, ord=float("inf")))
                fac_cur, hstat_cur = torch.linalg.cholesky_ex(H_cur)
                hstat_i = int(hstat_cur)
                if hstat_i == 0 and bool(torch.isfinite(stat_cur).all()):
                    scaled_residual = scaled[:, None]
                    scaled_step = torch.cholesky_solve(scaled_residual, fac_cur)
                    step_cur = torch.linalg.solve_triangular(R_cur, scaled_step, upper=True)[:, 0]
                    cand_cur = (step_cur,)
                    rel_cur = float(step_cur.abs().max()) / max(float(z_cur.abs().max()), 1e-30)
                elif bool(torch.isfinite(stat_cur).all()) and bool(torch.isfinite(H_cur).all()):
                    # More-Sorensen negative-curvature saddle escape: step along the negative
                    # eigenvector u0 combined with shifted Newton gradient to enter the SPD basin;
                    # rel_cur stays inf so ok_l strictly requires unshifted hstat_l == 0 and rel_l <= 1e-8.
                    evals, evecs = torch.linalg.eigh(H_cur)
                    min_ev = float(evals[0])
                    u0 = evecs[:, 0]
                    sgn = 1.0 if float(scaled @ u0) >= 0.0 else -1.0
                    shift = max(-min_ev + 0.1, 0.1)
                    sc_grad = evecs @ ((evecs.t() @ scaled) / (evals + shift))
                    step_grad = torch.linalg.solve_triangular(R_cur, sc_grad[:, None], upper=True)[:, 0]
                    step_neg = torch.linalg.solve_triangular(R_cur, (sgn * 0.02 * u0)[:, None], upper=True)[:, 0]
                    step_cur = step_grad + step_neg
                    cand_cur = (step_cur, step_neg, -step_neg, step_grad)
                    rel_cur = float("inf")
                else:
                    step_cur = None
                    cand_cur = ()
                    rel_cur = float("inf")
                return (st_cur, stat_cur, stat_inf_cur, cost_cur, Q_cur, R_cur,
                        ab_cur, H_cur, fac_cur, hstat_i, step_cur, cand_cur, rel_cur)

            def _run_and_polish(x0_vec, nfev_cap, red_in):
                res_loc = solve_pressure_kutta_torch(
                    wall_operator=B, wall_rhs=rhs, kutta_operator=J,
                    x0=x0_vec, weight=5., max_nfev=nfev_cap,
                    device=work_dev, pressure_model=pressure, reduction=red_in)
                red_loc = res_loc.reduction
                z_loc = res_loc.reduced
                BN_loc = B @ red_loc
                packed = _eval_full_newton(z_loc, red_loc, BN_loc)
                (st_l, stat_l, stat_inf_l, cost_l, Q_l, R_l,
                 ab_l, H_l, fac_l, hstat_l, step_l, cand_l, rel_l) = packed
                # When Gauss-Newton stops linearly above 1e-8 (nonzero residual curvature,
                # curved Kutta pressure valley, or isolated saddle point), run exact full-Newton
                # polish steps with lazy 2-step Chord-Newton manifold retraction onto p == p_equil.
                nw_rows = B.shape[0]
                for _ in range(28):
                    if (not cand_l or (hstat_l == 0 and rel_l <= 1e-8)):
                        break
                    accepted = False
                    svd_jac = None
                    peq_l = None
                    is_saddle = hstat_l != 0
                    alphas = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.015625, 0.004) if is_saddle else (1.0, 0.5, 0.25, 0.125, 0.0625)
                    modes = ("retract2", "straight") if is_saddle else ("straight", "retract2")
                    for cand_step in cand_l:
                        if not bool(torch.isfinite(cand_step).all()):
                            continue
                        for alpha_ls in alphas:
                            for mode_step in modes:
                                z_try = z_loc - alpha_ls * cand_step
                                if mode_step == "retract2":
                                    if svd_jac is None:
                                        p_cur = pressure(st_l)
                                        r_cur = torch.cat((B @ st_l - rhs, 5. * p_cur))
                                        sc_cur = Q_l.T @ r_cur
                                        peq_l = p_cur - (Q_l[nw_rows:] @ sc_cur) / 5.
                                        jac_l = pressure.jacobian(st_l) @ red_loc
                                        if jac_l.numel() == 0:
                                            svd_jac = False
                                        else:
                                            Uj, sj, Vhj = torch.linalg.svd(jac_l, full_matrices=False)
                                            if not bool(torch.isfinite(sj).all()) or float(sj[0]) <= 0.0:
                                                svd_jac = False
                                            else:
                                                inv_sj = torch.where(
                                                    sj > 1e-6 * sj[0],
                                                    1.0 / sj.clamp_min(1e-30),
                                                    torch.zeros_like(sj),
                                                )
                                                svd_jac = (Uj, inv_sj, Vhj)
                                    if not svd_jac:
                                        continue
                                    Uj, inv_sj, Vhj = svd_jac
                                    for _ in range(2):
                                        dp_try = pressure(red_loc @ z_try) - peq_l
                                        z_try = z_try - (Vhj.mT @ (inv_sj * (Uj.mT @ dp_try)))
                                st_try = red_loc @ z_try
                                wall_try = B @ st_try - rhs
                                p_try = pressure(st_try)
                                cost_try = 0.5 * float(wall_try @ wall_try + 25. * (p_try @ p_try))
                                stat_try = red_loc.t() @ (B.t() @ wall_try + 25. * (pressure.jacobian(st_try).t() @ p_try))
                                stat_try_inf = float(torch.linalg.vector_norm(stat_try, ord=float("inf")))
                                step_ok = (
                                    bool(torch.isfinite(stat_try).all())
                                    and (
                                        (cost_try < cost_l - 1e-22)
                                        if is_saddle
                                        else (
                                            cost_try <= cost_l * (1.0 + 1e-12) + 1e-24
                                            and (stat_try_inf < stat_inf_l or cost_try < cost_l)
                                        )
                                    )
                                )
                                if step_ok:
                                    z_loc = z_try
                                    (st_l, stat_l, stat_inf_l, cost_l, Q_l, R_l,
                                     ab_l, H_l, fac_l, hstat_l, step_l, cand_l, rel_l) = _eval_full_newton(z_loc, red_loc, BN_loc)
                                    accepted = True
                                    break
                            if accepted:
                                break
                        if accepted:
                            break
                    if not accepted or (hstat_l == 0 and rel_l <= 1e-10):
                        break
                ok_l = (
                    bool(torch.isfinite(stat_l).all())
                    and bool(torch.isfinite(H_l).all())
                    and rel_l <= 1e-8
                    and hstat_l == 0
                )
                return ok_l, res_loc, st_l, stat_l, stat_inf_l, Q_l, ab_l, fac_l, hstat_l, rel_l

            # A converged forward state normally needs only a short polish;
            # cap Gauss-Newton at 8 evals so it immediately hands off to exact quadratic Newton polish.
            first_cap = min(max_nfev, 8) if used_warm_start else max_nfev
            (ok_stat, result, state, stationarity, stationarity_inf,
             Q, adjoint_basis, factor, hessian_status, relative_step) = _run_and_polish(
                start, first_cap, reduction
            )
            if used_warm_start and not ok_stat:
                start_cold = _linear_kutta_start(base, mesh, wing, B, rhs, J, W.shape[1], work_dev)
                (ok_stat, result, state, stationarity, stationarity_inf,
                 Q, adjoint_basis, factor, hessian_status, relative_step) = _run_and_polish(
                    start_cold, max_nfev, result.reduction
                )
            # Scale-free gate.  |F| alone says nothing about convergence: the reduced
            # Hessian grows like O(faces^2) (8.9e3 at 132 faces, 4.6e7 at 6640), so the
            # same residual implies wildly different Newton steps.  Compare the step.
            if not ok_stat:
                raise RuntimeError("pressure Kutta is not stationary; implicit gradient is not valid "
                                   "(status=%s, stationarity_inf=%.3g, relative_step=%.3g, "
                                   "hessian_status=%d)"
                                   % (result.result.status, stationarity_inf, relative_step,
                                      hessian_status))
            L_ref = _length_scale(wing)
            state_phys = state * L_ref
            coefficients = _coefficients(state_phys, mesh, area_w, angle, wing, xyz_w,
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
                state_phys, mesh, v_disk_tan=v_disk_tan, dcp0_face=dcp0_face,
            ).detach().to(device=xyz.device)
        if meta.get("capture_adjoint_ctx"):
            meta["sink"]["adjoint_ctx"] = dict(
                xyz_w=xyz_w.detach(),
                wake_w=wake_w.detach(),
                area_w=area_w.detach(),
                state=state.detach(),
                state_phys=state_phys.detach(),
                adjoint_basis=adjoint_basis.detach(),
                factor=factor.detach(),
                Q=Q.detach(),
                saved_weak=tuple(t.detach() for t in saved_weak),
                meta=meta,
            )
        out = torch.cat((coefficients, state_phys)) if meta.get("include_state") else coefficients
        return out.to(device=xyz.device)

    @staticmethod
    def backward(ctx, grad_coef):
        saved = ctx.saved_tensors
        xyz_w, wake_w, area_w, state, adjoint_basis, factor, Q = saved[:7]
        nd = ctx.n_disk_tensors
        disk_w = saved[7:7 + nd]
        saved_weak = saved[7 + nd:]
        meta = ctx.meta
        work_dev = xyz_w.device
        grad_coef_w = grad_coef.to(device=work_dev)
        state_seed = 0.
        if meta.get("include_state"):
            grad_coef_w, state_seed = grad_coef_w[:-len(state)], grad_coef_w[-len(state):]
        wing = meta["wing"]
        include_ideal_drag = bool(meta["include_ideal_drag"])
        circulation_lift = bool(meta.get("include_circulation_lift", False))
        ideal_drag = str(meta.get("ideal_drag", "quadrature"))
        with torch.enable_grad():
            xg = xyz_w.detach().clone().requires_grad_(True)
            wg = wake_w.detach().clone().requires_grad_(True) if wake_w.numel() else wake_w
            ag = area_w.detach().clone().requires_grad_(True)
            disk_g = tuple(t.detach().clone().requires_grad_(True) for t in disk_w)
            _base, mesh, _A, _W, angle, B, rhs, pressure, v_disk_tan, dcp0_face = _assemble_whitened_system(
                meta, xg, wg, disk_g, work_dev, saved_weak=saved_weak or None)
            L_ref = _length_scale(wing)
            coef_x = _coefficients(state * L_ref, mesh, ag, angle, wing, xg,
                                   include_ideal_drag, circulation_lift, ideal_drag,
                                   v_disk_tan=v_disk_tan, dcp0_face=dcp0_face)
            wall_r = B @ state - rhs
            pressure_r = pressure(state)
            residual = torch.cat((wall_r, 5. * pressure_r))
            # d(J.T @ r) = J.T @ dr + dJ.T @ r. In scaled coordinates
            # J = Q, so contract dr with Q directly instead of reconstructing J.
            # Same stationary residual projection as the forward Hessian.
            stationary_r = residual.detach() - Q @ (Q.T @ residual.detach())
            residual_jacobian_term = B.T @ stationary_r[:len(wall_r)] + 5. * (
                pressure.jacobian(state).T @ stationary_r[len(wall_r):])
            state_grad = state.detach().requires_grad_(True)
            mesh_det = dict(
                basis_gradients=mesh["basis_gradients"].detach(),
                dofs=mesh["dofs"],
                areas=mesh["areas"].detach(),
                normals=mesh["normals"].detach(),
                vel_recovery=mesh.get("vel_recovery"),
                w1_v_tan_full=(
                    None if mesh.get("w1_v_tan_full") is None else mesh["w1_v_tan_full"].detach()
                ),
            )
            coef_z = _coefficients(
                state_grad * L_ref, mesh_det, ag.detach(), angle, wing,
                xg.detach(), include_ideal_drag, circulation_lift, ideal_drag,
                v_disk_tan=None if v_disk_tan is None else v_disk_tan.detach(),
                dcp0_face=None if dcp0_face is None else dcp0_face.detach(),
            )
            dz = adjoint_basis.T @ (torch.autograd.grad(coef_z, state_grad, grad_outputs=grad_coef_w)[0]
                                    + L_ref * state_seed)
            lam = torch.cholesky_solve(dz[:, None], factor)[:, 0]
            targets = [xg, ag] + ([wg] if wg.numel() else []) + list(disk_g)
            grads = torch.autograd.grad((coef_x, residual, residual_jacobian_term), targets,
                                        grad_outputs=(grad_coef_w, -(Q @ lam),
                                                      -(adjoint_basis @ lam)), allow_unused=True)
        return _unpack_implicit_grads(grads, wg, nd, ctx.input_devices)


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
        include_ideal_drag = bool(meta["include_ideal_drag"])
        circulation_lift = bool(meta.get("include_circulation_lift", False))
        ideal_drag = str(meta.get("ideal_drag", "quadrature"))
        max_nfev = int(meta["max_nfev"])
        recompute = meta["recompute"]
        work_dev = _work_device(meta, xyz)
        xyz_w = xyz.detach().to(device=work_dev)
        wake_w = wake.detach().to(device=work_dev)
        area_w = reference_area.detach().to(device=work_dev)
        disk_w = tuple(t.detach().to(device=work_dev) for t in disk_tensors)
        saved_weak = []
        with torch.no_grad():
            base, mesh, A, W, angle, B, rhs, pressure, v_disk_tan, dcp0_face = _assemble_whitened_system(
                meta, xyz_w, wake_w, disk_w, work_dev,
                save_weak=saved_weak if recompute is None else None)
            J = torch.as_tensor(base["J"], dtype=xyz_w.dtype, device=work_dev)
            nt, ng = A.shape[0], W.shape[1]
            linear = _linear_kutta_start(base, mesh, wing, B, rhs, J, ng, work_dev)
            state, info, closure_jacobian = solve_potential_jump(
                B, rhs, J, pressure, linear[nt:], nt,
                max_nfev=max_nfev, tol=1e-12, return_jacobian=True)
            L_ref = _length_scale(wing)
            gamma = state[nt:]
            state_phys = state * L_ref
            coefficients = _coefficients(state_phys, mesh, area_w, angle, wing, xyz_w,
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
                state_phys, mesh, v_disk_tan=v_disk_tan, dcp0_face=dcp0_face,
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
        work_dev = xyz_w.device
        grad_coef_w = grad_coef.to(device=work_dev)
        wing = meta["wing"]
        include_ideal_drag = bool(meta["include_ideal_drag"])
        circulation_lift = bool(meta.get("include_circulation_lift", False))
        ideal_drag = str(meta.get("ideal_drag", "quadrature"))
        with torch.enable_grad():
            xg = xyz_w.detach().clone().requires_grad_(True)
            wg = wake_w.detach().clone().requires_grad_(True) if wake_w.numel() else wake_w
            ag = area_w.detach().clone().requires_grad_(True)
            disk_g = tuple(t.detach().clone().requires_grad_(True) for t in disk_w)
            base, mesh, A, W, angle, B, rhs, pressure, v_disk_tan, dcp0_face = _assemble_whitened_system(
                meta, xg, wg, disk_g, work_dev, saved_weak=saved_weak or None)
            J = torch.as_tensor(base["J"], dtype=xg.dtype, device=work_dev)
            nt, ng = A.shape[0], W.shape[1]
            L_ref = _length_scale(wing)
            mu_base, mapping = _affine_state(B, rhs, J, nt, ng)
            state = torch.cat((mu_base + mapping @ gamma, gamma), dim=0)
            p = pressure(state)
            coef = _coefficients(state * L_ref, mesh, ag, angle, wing, xg,
                                 include_ideal_drag, circulation_lift, ideal_drag,
                                 v_disk_tan=v_disk_tan, dcp0_face=dcp0_face)
            dz = torch.autograd.grad(coef, state, grad_outputs=grad_coef_w, retain_graph=True)[0]
            target = mapping.detach().t() @ dz[:nt] + dz[nt:]
            lam = torch.linalg.lu_solve(lu, pivots, target[:, None])[:, 0]
            targets = [xg, ag] + ([wg] if wg.numel() else []) + list(disk_g)
            grads = torch.autograd.grad((coef, p), targets,
                                        grad_outputs=(grad_coef_w, -lam), allow_unused=True)
        return _unpack_implicit_grads(grads, wg, nd, ctx.input_devices)

def batched_fixed_wake_state_vjp(adjoint_ctx, state_seeds, *, include_wake_grad=True):
    """Exact multi-RHS frozen-wake pressure-Kutta adjoint ``state_seeds [K, n_state] -> (d_xyz, d_wake)``.

    Shares one whitened assembly, one batched ``torch.cholesky_solve(DZ, factor)``,
    and one batched ``batched_weak_doublet_vjp`` (plus ``batched_weak_source_vjp`` on W1
    diffused wakes) sweep across all K RHS.
    """
    from .p1_assembly_torch import batched_weak_doublet_vjp
    from .p1_wake_collision_w1 import (
        batched_weak_source_vjp,
        build_w1_virtual_pot_wake_torch,
        eval_w1_far_velocity_torch,
        get_w1_partition,
    )

    xyz_w = adjoint_ctx["xyz_w"]
    wake_w = adjoint_ctx["wake_w"]
    state = adjoint_ctx["state"]
    adjoint_basis = adjoint_ctx["adjoint_basis"]
    factor = adjoint_ctx["factor"]
    Q = adjoint_ctx["Q"]
    saved_weak = adjoint_ctx["saved_weak"]
    meta = adjoint_ctx["meta"]
    wing = meta["wing"]
    work_dev = xyz_w.device
    asm_dev = work_dev if meta["assembly_device"] is None else torch.device(meta["assembly_device"])
    if meta.get("disks"):
        raise ValueError("batched_fixed_wake_state_vjp currently supports disk-free solves")
    if len(saved_weak) not in (2, 3):
        raise ValueError("batched_fixed_wake_state_vjp requires saved_weak=(A_raw, W_clean_raw[, W_soft_raw])")

    w1_part = get_w1_partition(wing)
    has_soft_w1 = w1_part is not None and w1_part.n_soft_faces > 0 and len(saved_weak) == 3

    seeds_w = state_seeds.detach().to(device=work_dev, dtype=xyz_w.dtype)
    k_rhs = int(seeds_w.shape[0])
    L_ref = _length_scale(wing)
    inv_L = 1.0 / L_ref
    inv_L2 = inv_L * inv_L
    half_tests = bool(getattr(wing, "half_model", False) and wing.symmetry)

    # 1. Batched Cholesky solve across all K RHS
    DZ = adjoint_basis.T @ (L_ref * seeds_w.T)  # [N_red, K]
    LAM = torch.cholesky_solve(DZ, factor)  # [N_red, K]
    q_lams = -(Q @ LAM)  # [n_res, K]
    n_lams = -(adjoint_basis @ LAM)  # [n_state, K]

    # 2. Single lightweight autograd graph with detached A_leaf, W_clean_leaf[, W_soft_leaf]
    with torch.enable_grad():
        xg = xyz_w.detach().clone().requires_grad_(True)
        wg = wake_w.detach().clone().requires_grad_(True) if (include_wake_grad and wake_w.numel()) else wake_w.detach()
        A_leaf = saved_weak[0].detach().to(device=work_dev).requires_grad_(True)
        W_clean_leaf = saved_weak[1].detach().to(device=work_dev).requires_grad_(True)
        W_soft_leaf = (
            saved_weak[2].detach().to(device=work_dev).requires_grad_(True)
            if has_soft_w1
            else None
        )
        W_total = (W_clean_leaf + W_soft_leaf) if W_soft_leaf is not None else W_clean_leaf

        faces = torch.as_tensor(wing.faces, dtype=torch.long, device=work_dev)
        dofs = torch.as_tensor(wing.dof_face, dtype=torch.long, device=work_dev)
        mesh = mesh_kernel(xg, faces)
        mesh["dofs"] = dofs
        bary_np, weights_np = _duffy_rule(3)
        bary = torch.as_tensor(bary_np, dtype=xg.dtype, device=work_dev)
        weights = torch.as_tensor(weights_np, dtype=xg.dtype, device=work_dev)
        if half_tests:
            f_half = int(wing.n_half_faces)
            points = torch.einsum("qk,fkj->fqj", bary, mesh["triangles"][:f_half])
            areas_t = 2.0 * mesh["areas"][:f_half]
            dofs_t = dofs[:f_half]
        else:
            points = torch.einsum("qk,fkj->fqj", bary, mesh["triangles"])
            areas_t = mesh["areas"]
            dofs_t = dofs
        test_weights = (2.0 * areas_t[:, None] * weights[None, :])[:, :, None] * bary[None, :, :]

        has_wake = (not isinstance(wing, MultiLiftingMesh)) or bool(wing.groups)
        if has_wake and wg.numel():
            if isinstance(wing, MultiLiftingMesh):
                offsets = np.cumsum([0] + [len(g.wake_xyz) for g in wing.groups])
                wake_faces = torch.as_tensor(
                    np.concatenate([g.wake_faces + off for g, off in zip(wing.groups, offsets)]),
                    dtype=torch.long, device=work_dev,
                )
                basis = torch.block_diag(
                    *(torch.as_tensor(g.gamma_hat, dtype=xg.dtype, device=work_dev) for g in wing.groups)
                )
            else:
                wake_faces = torch.as_tensor(wing.wake_faces, dtype=torch.long, device=work_dev)
                basis = torch.as_tensor(wing.gamma_hat, dtype=xg.dtype, device=work_dev)
        else:
            wake_faces = None
            basis = None

        sigma_full = None
        w1_v_tan_full = None
        if has_soft_w1 and basis is not None and basis.shape[1] > 0:
            v_wall_full = eval_w1_far_velocity_torch(
                w1_part,
                L_ref,
                wg.to(device=asm_dev),
                basis.to(device=asm_dev),
                mesh["triangles"].to(device=asm_dev),
                checkpoint_blocks=False,
            ).to(device=work_dev)
            sigma_full = (v_wall_full * mesh["normals"][:, :, None]).sum(dim=1)
            w1_v_tan_full = v_wall_full - mesh["normals"][:, :, None] * sigma_full[:, None, :]

        b = torch.zeros((wing.ndof_mu, 3), dtype=xg.dtype, device=work_dev)
        for c_ax in range(3):
            b = b.index_add(0, dofs_t[:, c_ax], -torch.einsum("fq,fqj->fj", test_weights[:, :, c_ax], points))
        mass = torch.zeros_like(A_leaf)
        local_m = torch.tensor([[2., 1., 1.], [1., 2., 1.], [1., 1., 2.]], dtype=xg.dtype, device=work_dev)
        for i in range(3):
            for j in range(3):
                indices = dofs_t[:, i] * wing.ndof_mu + dofs_t[:, j]
                mass = mass.reshape(-1).index_add(0, indices, areas_t * local_m[i, j] / 12.0).reshape_as(mass)

        angle = torch.tensor(float(meta["alpha_deg"]) * np.pi / 180.0, dtype=xg.dtype, device=work_dev)
        U = torch.stack((torch.cos(angle), torch.zeros_like(angle), torch.sin(angle)))
        A_sys, W_sys, b_sys, m_sys = A_leaf, W_total, b, mass
        if half_tests:
            from .p1_symmetry import symmetry_maps
            index, gamma = symmetry_maps(wing)
            ix = torch.as_tensor(index, device=work_dev, dtype=torch.long)
            P = torch.nn.functional.one_hot(ix, int(index.max()) + 1).to(xg.dtype)
            A_sys, W_sys, b_sys, m_sys = P.T @ A_leaf, P.T @ W_total, P.T @ b, P.T @ mass @ P
        L_chol = torch.linalg.cholesky(m_sys)
        B = torch.linalg.solve_triangular(L_chol, torch.cat((A_sys, W_sys), dim=1), upper=False) * inv_L
        rhs = torch.linalg.solve_triangular(L_chol, (b_sys @ U)[:, None], upper=False)[:, 0] * inv_L2
        model = wing if isinstance(wing, MultiLiftingMesh) else combine_wings([wing])
        pressure = _pressure_model(
            model, xg, B.shape[1], meta["pressure_recovery"],
            length_scale=L_ref, w1_v_tan_full=w1_v_tan_full,
        )
        wall_r = B @ state - rhs
        residual = torch.cat((wall_r, 5.0 * pressure(state)))
        stat_r = residual.detach() - Q @ (Q.T @ residual.detach())
        res_jac_term = B.T @ stat_r[:len(wall_r)] + 5.0 * (pressure.jacobian(state).T @ stat_r[len(wall_r):])

        want_wg = bool(include_wake_grad and wg.requires_grad)
        leaf_targets = [xg, A_leaf, W_clean_leaf]
        if want_wg:
            leaf_targets.append(wg)
        if W_soft_leaf is not None:
            leaf_targets.append(W_soft_leaf)

        d_xyz_list, d_wake_list, d_A_list, d_Wc_list, d_Ws_list = [], [], [], [], []
        for k in range(k_rhs):
            g_outs = torch.autograd.grad(
                (residual, res_jac_term),
                tuple(leaf_targets),
                grad_outputs=(q_lams[:, k], n_lams[:, k]),
                retain_graph=True,
                allow_unused=True,
            )
            d_xyz_list.append(torch.zeros_like(xg) if g_outs[0] is None else g_outs[0])
            d_A_list.append(torch.zeros_like(A_leaf) if g_outs[1] is None else g_outs[1])
            d_Wc_list.append(torch.zeros_like(W_clean_leaf) if g_outs[2] is None else g_outs[2])
            idx_g = 3
            if want_wg:
                gw_k = g_outs[idx_g]
                d_wake_list.append(torch.zeros_like(wg) if gw_k is None else gw_k)
                idx_g += 1
            if W_soft_leaf is not None:
                gws_k = g_outs[idx_g]
                d_Ws_list.append(torch.zeros_like(W_soft_leaf) if gws_k is None else gws_k)

        d_A_batch = torch.stack(d_A_list, dim=0)
        d_Wc_batch = torch.stack(d_Wc_list, dim=0)
        fc, tc = cuda_assembly_chunks(asm_dev, for_grad=True)
        d_tri_A, d_pts_A, d_wts_A = batched_weak_doublet_vjp(
            mesh["triangles"], points, test_weights, dofs, dofs_t, d_A_batch,
            self_faces=True, face_chunk=fc, target_chunk=tc, device=asm_dev, target_face_offset=0,
        )
        d_tri_wall_tot = d_tri_A
        d_pts_tot = d_pts_A
        d_wts_tot = d_wts_A

        w_tris_clean = None
        if has_wake and wg.numel() and wake_faces is not None and basis is not None:
            if w1_part is None:
                w_tris_clean = wg[wake_faces]
                w_dofs_clean = wake_faces
                w_basis_clean = basis
            else:
                clean_m = torch.as_tensor(w1_part.clean_wake_mask, dtype=torch.bool, device=work_dev)
                wf_clean = wake_faces[clean_m]
                w_tris_clean = wg[wf_clean]
                w_dofs_clean = wf_clean
                w_basis_clean = basis
                if w1_part.n_pot_strips > 0 and basis.shape[1] > 0:
                    pot_built = build_w1_virtual_pot_wake_torch(w1_part, wg, basis)
                    if pot_built is not None:
                        pt_t, pd_t, pb_t = pot_built
                        w_tris_clean = torch.cat((w_tris_clean, pt_t), dim=0)
                        w_dofs_clean = torch.cat((w_dofs_clean, pd_t + len(wg)), dim=0)
                        w_basis_clean = torch.cat((w_basis_clean, pb_t), dim=0)
            d_tri_W, d_pts_W, d_wts_W = batched_weak_doublet_vjp(
                w_tris_clean, points, test_weights, w_dofs_clean, dofs_t, d_Wc_batch,
                self_faces=False, face_chunk=fc, target_chunk=tc, device=asm_dev, source_basis=w_basis_clean,
            )
            d_pts_tot = d_pts_tot + d_pts_W
            d_wts_tot = d_wts_tot + d_wts_W
        else:
            d_tri_W = None

        if W_soft_leaf is not None and sigma_full is not None:
            d_Ws_batch = torch.stack(d_Ws_list, dim=0)
            d_tri_S, d_sig_S, d_pts_S, d_wts_S = batched_weak_source_vjp(
                mesh["triangles"], sigma_full, points, test_weights, dofs_t, d_Ws_batch,
                self_faces=True, target_face_offset=0, face_chunk=fc, target_chunk=tc, device=asm_dev,
            )
            d_tri_wall_tot = d_tri_wall_tot + d_tri_S
            d_pts_tot = d_pts_tot + d_pts_S
            d_wts_tot = d_wts_tot + d_wts_S
        else:
            d_sig_S = None

        out_xyz, out_wake = [], []
        inps = (xg, wg) if want_wg else (xg,)
        for k in range(k_rhs):
            outs_k = [mesh["triangles"], points, test_weights]
            gouts_k = [d_tri_wall_tot[k], d_pts_tot[k], d_wts_tot[k]]
            if d_tri_W is not None and w_tris_clean is not None:
                outs_k.append(w_tris_clean)
                gouts_k.append(d_tri_W[k])
            if d_sig_S is not None and sigma_full is not None:
                outs_k.append(sigma_full)
                gouts_k.append(d_sig_S[k])
            g_pair = torch.autograd.grad(
                tuple(outs_k), inps, grad_outputs=tuple(gouts_k), retain_graph=(k < k_rhs - 1), allow_unused=True,
            )
            out_xyz.append(d_xyz_list[k] + (torch.zeros_like(xg) if g_pair[0] is None else g_pair[0]))
            if want_wg:
                gw_pull = torch.zeros_like(wg) if g_pair[1] is None else g_pair[1]
                out_wake.append(d_wake_list[k] + gw_pull)
    return torch.stack(out_xyz, dim=0), (torch.stack(out_wake, dim=0) if out_wake else None)


def fixed_wake_geometry(wing, xyz, wake, reference_area, alpha_deg, max_nfev,
                        include_ideal_drag=False, include_circulation_lift=False,
                        ideal_drag="quadrature", recompute=None, kutta=None,
                        pressure_recovery="area", assembly_device=None, capture_cp=False,
                        include_state=False, solve_device=None,
                        disks=(), disk_params=None, disk_inflows=None,
                        initial_state=None, capture_adjoint_ctx=False,
                        static_adjoint_cache=None):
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
    eff_recompute = recompute
    meta = dict(wing=wing, alpha_deg=alpha_deg, include_ideal_drag=include_ideal_drag,
                include_circulation_lift=include_circulation_lift, ideal_drag=ideal_drag,
                max_nfev=max_nfev, recompute=eff_recompute, sink=sink,
                pressure_recovery=pressure_recovery, assembly_device=assembly_device,
                solve_device=solve_device,
                capture_cp=bool(capture_cp), include_state=include_state,
                capture_adjoint_ctx=bool(capture_adjoint_ctx),
                static_adjoint_cache=static_adjoint_cache,
                disks=disk_tuple, disk_param_keys=tuple(disk_param_keys),
                disk_inflows=inflows_t, initial_state=initial_state)
    if kutta == "potential_jump":
        coefficients = _PotentialJumpImplicit.apply(
            xyz, wake, reference_area, meta, *flat_disk_tensors)
    elif kutta == "pressure":
        coefficients = _FixedWakeImplicit.apply(
            xyz, wake, reference_area, meta, *flat_disk_tensors)
    else:
        raise ValueError("unknown kutta closure %r" % (kutta,))
    info = sink["info"]
    if capture_adjoint_ctx and "adjoint_ctx" in sink:
        info = dict(info, _adjoint_ctx=sink["adjoint_ctx"])
    return coefficients, info
