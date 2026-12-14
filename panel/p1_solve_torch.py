"""Torch implementation of the coupled G1/G2 P1 solve (Route B, slice S5).

Mirrors panel.p1_lifting_g2.solve_multi with torch.linalg operations in place of
NumPy/SciPy LAPACK: null_space, lstsq, the structured pressure-Kutta solve, the
nonlinear acceptance classification and the load integration. The module imports
neither numpy nor scipy. Results are CPU torch tensors and Python floats; the host
caller may convert the tensors with numpy.asarray without touching LAPACK.

Operator assembly is performed on the host; the default weak wall uses a
Torch-generated target quadrature and no NumPy/SciPy LAPACK.
"""

import math
import time

import torch

from .p1_pressure_kutta_torch_driver import TorchPressureModel, solve_pressure_kutta_torch
from .p1_rank_aware_torch import lstsq, null_space

DTYPE = torch.float64


def _t(value, device):
    return torch.as_tensor(value, dtype=DTYPE, device=device).contiguous()


def _i(value, device):
    return torch.as_tensor(value, dtype=torch.long, device=device)


def _acceptance_torch(*, result, fun, jac, z, wall_operator, wall_rhs,
                      pressure_residual, gradient_tolerance=1e-6,
                      pressure_tolerance=1e-4, wall_floor_ratio=1.05, floor_state=None):
    """pressure_kutta_acceptance with torch linear algebra. Same predicates.

    Pressure closure only; the potential-jump closure is a square Newton solve and must not be
    classified by these least-squares-floor predicates (docs/archive/notes/KUTTA_CONDITION.md section 7.4).
    """
    rows = int(wall_operator.shape[0])
    residual = fun(z)
    jf = jac(z)
    jf_norm = float(torch.linalg.vector_norm(jf))
    r_norm = float(torch.linalg.vector_norm(residual))
    gradient_absolute = float(torch.linalg.vector_norm(jf.mT @ residual, ord=float("inf")))
    gradient_relative = gradient_absolute/(jf_norm*r_norm+1e-300)
    if floor_state is None:
        floor_state = lstsq(wall_operator, wall_rhs).x
    wall_floor = float(torch.linalg.vector_norm(wall_operator @ floor_state - wall_rhs)
                       / math.sqrt(rows))
    wall_rms = float(torch.linalg.vector_norm(residual[:rows])/math.sqrt(rows))
    pressure_rms = float(torch.linalg.vector_norm(pressure_residual)
                         / math.sqrt(int(pressure_residual.shape[0])))
    stationary = bool(gradient_relative <= gradient_tolerance)
    at_floor = bool(wall_floor > 0 and wall_rms <= wall_floor_ratio*wall_floor)
    kutta_ok = bool(pressure_rms <= pressure_tolerance)
    accepted = bool(result.success) or bool(int(result.status) == 0 and stationary
                                            and at_floor and kutta_ok)
    return dict(success=accepted, message=str(result.message), nfev=int(result.nfev),
                status=int(result.status),
                cost=(None if getattr(result, "cost", None) is None else float(result.cost)),
                optimality=(None if getattr(result, "optimality", None) is None
                            else float(result.optimality)),
                floor_method="torch lstsq of min ||B null(J) z - bw||",
                accepted_at_residual_floor=bool(accepted and not bool(result.success)),
                gradient_absolute=gradient_absolute,
                gradient_relative=gradient_relative,
                residual_norm=r_norm, wall_rms=wall_rms, wall_floor_rms=wall_floor,
                wall_over_floor=(None if wall_floor <= 0 else float(wall_rms/wall_floor)),
                pressure_rms=pressure_rms,
                criteria=dict(stationary=stationary, wall_at_floor=at_floor,
                              kutta=kutta_ok),
                tolerances=dict(gradient_relative=gradient_tolerance,
                                pressure_rms=pressure_tolerance,
                                wall_floor_ratio=wall_floor_ratio))


def _fast_qr_or_lstsq(BM, rhs, device):
    """Solve full-rank least squares via QR on GPU/CPU, falling back to SVD lstsq."""
    Q0, R0 = torch.linalg.qr(BM, mode="reduced")
    diag0 = R0.diagonal().abs()
    if diag0.numel() and float(diag0.min()) > 1e-12 * max(float(diag0.max()), 1e-300):
        rhs_mat = rhs[:, None] if rhs.ndim == 1 else rhs
        z0 = torch.linalg.solve_triangular(R0, Q0.mT @ rhs_mat, upper=True)
        if rhs.ndim == 1:
            z0 = z0[:, 0]
        return z0, int(BM.shape[1]), diag0.sort(descending=True).values
    solved = lstsq(BM, rhs, device=device)
    return solved.x, int(solved.rank), solved.singular


def solve_multi_torch(mesh, alpha_deg=5., *, kutta="pressure", kut_weight=5.,
                      max_nfev=80, operators=None, device="cpu", pressure_recovery="area"):
    """Solve wall P1 mu and all independent wake Gamma, on torch."""
    if kutta not in ("pressure", "signed_speed", "potential_jump"):
        raise ValueError("kutta=pressure, signed_speed or potential_jump")
    if pressure_recovery not in ("area", "quadratic"):
        raise ValueError("pressure_recovery must be area or quadratic")
    if not isinstance(max_nfev, int) or max_nfev < 1:
        raise ValueError("max_nfev must be a positive integer")
    start = time.perf_counter()
    if operators is None:
        from .p1_galerkin_wall import assemble_galerkin_multi
        operators = assemble_galerkin_multi(mesh)
    dev_key = str(torch.device(device))
    cuda_ops = operators.get("_cuda_ops")
    cuda_match = cuda_ops is not None and cuda_ops.get("device") == dev_key
    dev_cache_map = operators.get("_device_static")
    if dev_cache_map is None:
        dev_cache_map = {}
        operators["_device_static"] = dev_cache_map
    ms = operators["mesh"]
    symmetry = operators.get("symmetry")
    dstatic = dev_cache_map.get(dev_key)
    if dstatic is None:
        A_t = cuda_ops["A"] if (cuda_match and "A" in cuda_ops) else _t(operators["A"], device)
        J_t = _t(operators["J"], device)
        K_t = _t(operators["K"], device)
        b_xyz_t = (cuda_ops["b_xyz"] if (cuda_match and "b_xyz" in cuda_ops)
                   else _t(operators["b_xyz"], device))
        centers_t = _t(ms.centers, device)
        areas_t = _t(ms.areas, device)
        normals_t = _t(ms.normals, device)
        ref_point_t = _t(mesh.reference_point, device)
        use_local_grad = (
            hasattr(ms, "basis_gradients")
            and hasattr(mesh, "dof_face")
            and len(ms.basis_gradients) == len(mesh.dof_face)
            and len(ms.basis_gradients) == len(ms.areas)
        )
        if use_local_grad:
            bg_t = _t(ms.basis_gradients, device)
            dof_face_t = _i(mesh.dof_face, device)
            grad_t = None
        else:
            bg_t = None
            dof_face_t = None
            grad_t = _t(operators["grad"], device)
        if symmetry is not None:
            mirror_t, gamma_map_t = _i(symmetry[0], device), _t(symmetry[1], device)
        else:
            mirror_t, gamma_map_t = None, None
        group_face_ids = {g.name: _i(g.face_ids, device) for g in mesh.groups}
        group_gamma_y = {g.name: _t(g.gamma_y, device) for g in mesh.groups}
        dstatic = dict(
            A=A_t, J=J_t, K=K_t, b_xyz=b_xyz_t,
            centers=centers_t, areas=areas_t, normals=normals_t, ref_point=ref_point_t,
            bg=bg_t, dof_face=dof_face_t, grad=grad_t,
            mirror=mirror_t, gamma_map=gamma_map_t,
            group_face_ids=group_face_ids, group_gamma_y=group_gamma_y,
        )
        dev_cache_map[dev_key] = dstatic
    A = dstatic["A"]
    W = cuda_ops["W"] if (cuda_match and "W" in cuda_ops) else _t(operators["W"], device)
    J = dstatic["J"]
    K = dstatic["K"]
    slices = operators.get("slices")
    if slices is None:
        # A hand-built operator set may omit the per-group slices; the mapping is a
        # property of the mesh, so derive it rather than require the caller to repeat it.
        slices = {}
        offset = 0
        for group in mesh.groups:
            width = group.gamma_hat.shape[1]
            slices[group.name] = slice(offset, offset + width)
            offset += width
    nm, ng = int(A.shape[1]), int(W.shape[1])
    if symmetry is not None:
        mirror_index, gamma_map = dstatic["mirror"], dstatic["gamma_map"]
    alpha = math.radians(float(alpha_deg))
    U = torch.tensor([math.cos(alpha), 0., math.sin(alpha)], dtype=DTYPE, device=device)
    centers, areas = dstatic["centers"], dstatic["areas"]
    normals = dstatic["normals"]
    if operators.get("wall_formulation") != "galerkin":
        raise ValueError("solve_multi_torch requires Galerkin wall operators")
    rhs = dstatic["b_xyz"] @ U
    cache = operators.get("_material_wall_cache")
    polar = operators.get("_polar")
    direction = U[::2]
    key = (dev_key, pressure_recovery)
    cached = None if cache is None else cache.get(key)
    if cached is None:
        M_t = cuda_ops["M"] if (cuda_match and "M" in cuda_ops) else _t(operators["M"], device)
        L = torch.linalg.cholesky(M_t)
        B = torch.linalg.solve_triangular(L, torch.hstack((A, W)), upper=False)
        cached_reduction = None
        last_x = None
    elif polar is not None:
        L, B, basis, model, recovery_receipt = cached
        cached_reduction = None
        last_x = None
    else:
        L, wall, basis, model, recovery_receipt, cached_reduction, last_x = cached
        B = torch.hstack((wall, torch.linalg.solve_triangular(L, W, upper=False)))
    if polar is not None:
        if "rhs" not in polar:
            polar["rhs"] = torch.linalg.solve_triangular(
                L, dstatic["b_xyz"][:, ::2], upper=False)
        bw = polar["rhs"] @ direction
    else:
        bw = torch.linalg.solve_triangular(L, rhs[:, None], upper=False)[:, 0]
    basis = None if not ng else (basis if cached is not None else null_space(
        torch.vstack((J, K)), rcond=1e-11, device=device))
    if polar is not None:
        if "linear" not in polar:
            BM = B @ basis if ng else B
            if kutta == "pressure":
                sol_x, sol_rank, sol_sing = _fast_qr_or_lstsq(BM, polar["rhs"], device)
            else:
                solved = lstsq(BM, polar["rhs"], device=device)
                sol_x, sol_rank, sol_sing = solved.x, int(solved.rank), solved.singular
            polar["linear"] = sol_rank, sol_sing, (basis @ sol_x if ng else sol_x)
        rank, singular, response = polar["linear"]
        x = response @ direction
    elif ng and kutta == "pressure":
        # For pressure-Kutta, x is only the initial guess for Gauss-Newton.
        # Warm-start from the previous wake state when cached, or solve the
        # linear predictor via fast QR (falling back to SVD if rank-deficient).
        if int(basis.shape[1]) == 0:
            raise ValueError("All independent mu/Gamma DOFs consumed by constraints")
        if cache is not None and last_x is not None and int(last_x.shape[0]) == nm + ng:
            x = last_x
            rank = int(basis.shape[1])
            singular = torch.empty(0, dtype=DTYPE, device=device)
        else:
            z0, rank, singular = _fast_qr_or_lstsq(B @ basis, bw, device)
            x = basis @ z0
    elif ng:
        if int(basis.shape[1]) == 0:
            raise ValueError("All independent mu/Gamma DOFs consumed by constraints")
        solved = lstsq(B @ basis, bw, device=device)
        x = basis @ solved.x
        rank = int(solved.rank)
        singular = solved.singular
    else:
        solved = lstsq(B, bw, device=device)
        x = solved.x
        rank = int(solved.rank)
        singular = solved.singular
    from .p1_te_recovery import matched_te_velocity_maps
    if not ng:
        recovery_receipt = []
        model = None
    elif cached is None:
        top, bottom, recovery_receipt = matched_te_velocity_maps(
            mesh, device=device, method=pressure_recovery)
        if symmetry is not None:
            top, bottom = (op.new_zeros((*op.shape[:2], nm)).index_add_(2, mirror_index, op)
                           for op in (top, bottom))
        model = TorchPressureModel((top, bottom), nm+ng, device=device)
        if cache is not None and polar is None:
            cache[key] = L, B[:, :nm], basis, model, recovery_receipt, None, None
    if polar is not None and cached is None:
        cache[key] = L, B, basis, model, recovery_receipt
    nonlinear, pressure_seconds = None, None
    if polar is not None and cached is None:
        polar["factor_seconds"] = time.perf_counter()-start
    rr = None
    if not ng:
        kutta = "none"
        nonlinear = dict(success=True, message="Closed wall without circulation unknowns")
    elif kutta == "pressure":

        def fun(z):
            state = reduction @ z
            return torch.cat((B @ state - bw, kut_weight*model(state)))

        def jac(z):
            state = reduction @ z
            return torch.vstack((wall_reduced, kut_weight*model.jacobian(state) @ reduction))

        t_pressure = time.perf_counter()
        if polar is not None and polar.get("previous") is not None:
            # Translate the previous converged state by the linear predictor.
            old_x, old_linear = polar["previous"]
            initial = old_x + (x-old_linear)
            polar["warm_starts"] += 1
        else:
            initial = x
        pressure = solve_pressure_kutta_torch(
            wall_operator=B, wall_rhs=bw, kutta_operator=J, x0=initial, weight=kut_weight,
            max_nfev=max_nfev, device=device, pressure_model=model, cache=polar,
            reduction=cached_reduction)
        rr = pressure.result
        reduction = pressure.reduction
        solver = pressure.solver
        wall_reduced = solver._M
        if polar is not None:
            if "floor" not in polar:
                polar["floor"] = solver.wall_response(polar["rhs"])
            floor_state = polar["floor"] @ direction
        else:
            floor_state = solver.wall_response(bw)
        pressure_seconds = time.perf_counter()-t_pressure
        x = pressure.state
        nonlinear = _acceptance_torch(result=rr, fun=fun, jac=jac, z=rr.x,
                                      wall_operator=wall_reduced, wall_rhs=bw, floor_state=floor_state,
                                      pressure_residual=model(x))
        if polar is not None:
            polar["previous"] = (x, response @ direction) if nonlinear["success"] else None
        elif cache is not None:
            cache[key] = (L, B[:, :nm], basis, model, recovery_receipt,
                          reduction, x.detach() if nonlinear["success"] else None)
    elif kutta == "potential_jump":
        # Morino closure: J holds exactly, and the trailing-edge pressure difference is driven
        # to zero by Newton on the ng circulations.  The wall solution is affine in them, so the
        # whole closure costs one least-squares pass plus a handful of ng x ng solves.  Fails
        # loudly instead of returning a state that is not a converged closure.
        from .p1_potential_jump_torch import solve_potential_jump
        t_closure = time.perf_counter()
        affine = None
        if polar is not None:
            from .p1_potential_jump_torch import affine_state
            if "affine" not in polar:
                base, mapping = affine_state(B, polar["rhs"], J, nm, ng)
                polar["affine"] = base, mapping
            base, mapping = polar["affine"]
            affine = base @ direction, mapping
        closure = model
        if symmetry is not None:
            rows = gamma_map.abs().argmax(dim=0)
            closure = TorchPressureModel(tuple(v[rows] for v in model.velocity_maps), nm+ng, device=device)
        x, nonlinear = solve_potential_jump(B, bw, J, closure, x[nm:], nm,
                                            max_nfev=max_nfev, affine=affine)
        pressure_seconds = time.perf_counter()-t_closure
    mu, gamma = x[:nm], x[nm:]
    wall_residual = A @ mu + W @ gamma - rhs
    if symmetry is not None:
        mu, gamma = mu[mirror_index], gamma_map @ gamma
    if dstatic["bg"] is not None:
        velocity = torch.einsum("fki,fk->fi", dstatic["bg"], mu[dstatic["dof_face"]])
    else:
        velocity = torch.einsum("fij,j->fi", dstatic["grad"], mu)
    cp = 1.-(velocity*velocity).sum(dim=1)
    faceforces = -(cp*areas).unsqueeze(-1)*normals
    net = faceforces.sum(dim=0)
    moment = torch.cross(centers - dstatic["ref_point"], faceforces,
                         dim=1).sum(dim=0)
    lift = torch.tensor([-math.sin(alpha), 0., math.cos(alpha)], dtype=DTYPE,
                        device=device)
    reference_area = float(mesh.reference_area)
    total_cl = float(net @ lift/reference_area)
    per = []
    for group in mesh.groups:
        force = faceforces[dstatic["group_face_ids"][group.name]].sum(dim=0)
        G = gamma[slices[group.name]]
        full = torch.cat((torch.zeros(1, dtype=DTYPE, device=device), G,
                          torch.zeros(1, dtype=DTYPE, device=device)))
        stations = dstatic["group_gamma_y"][group.name]
        gamma_integral = float(torch.trapezoid(full, stations))
        # U_inf = 1 in this solver. A signed span integral can cancel on a
        # loaded group. Use the maximum local potential jump for visibility.
        intensity = float(G.abs().max()) / group.chord
        activity_tol = 1e-3  # reporting resolution in Gamma/(U c), not a force-law switch
        per.append(dict(name=group.name, peak_gamma_over_Uc=intensity,
                        wake_activity=("unresolved" if nonlinear and (
                            not nonlinear["success"] or not nonlinear.get("criteria", {}).get("kutta", True))
                            else "resolved" if intensity > activity_tol else "below_tolerance"),
                        wake_activity_tolerance=activity_tol,
                        CL_pressure=None if group.shared_wall else float(force @ lift/reference_area),
                        CL_gamma=2.*gamma_integral/reference_area,
                        gamma=G.detach().cpu().tolist(),
                        gamma_y=list(group.gamma_y),
                        Gamma_integral=gamma_integral,
                        wall_faces=len(group.face_ids),
                        wake_triangles=len(group.wake_faces)))
    mu_cpu = mu.detach().cpu()
    gamma_cpu = gamma.detach().cpu()
    lift_area = 2. * sum(item["Gamma_integral"] for item in per)
    return dict(
        alpha_deg=float(alpha_deg), kutta=kutta, CL=total_cl,
        CL_gamma=lift_area/reference_area, lift_area=lift_area,
        CD_pressure=float(net @ U/reference_area),
        CM_y=float(moment[1]/(reference_area*float(mesh.reference_chord))),
        force=net.detach().cpu().tolist(), mu=mu_cpu, cp=cp.detach().cpu(),
        gamma=gamma_cpu, group_results=per,
        jump_rms=float(torch.linalg.vector_norm(J @ x)/math.sqrt(int(J.shape[0]))) if ng else 0.,
        signed_kutta_rms=float(torch.linalg.vector_norm(K @ x)/math.sqrt(int(K.shape[0]))) if ng else 0.,
        pressure_kutta_rms=float(torch.linalg.vector_norm(model(x))
                                 /math.sqrt(int(K.shape[0]))) if ng else 0.,
        wall_unknowns=nm, circulation_unknowns=ng, symmetry=symmetry is not None,
        wall_rms=float(torch.linalg.vector_norm(wall_residual)
                       /math.sqrt(int(rhs.shape[0]))),
        wall_dual_rms=float(torch.linalg.vector_norm(B @ x - bw)
                            /math.sqrt(int(rhs.shape[0]))),
        wall_formulation="galerkin",
        linear_constrained_rank=rank,
        linear_singular_min=float(singular[-1]) if len(singular) else float("nan"),
        nonlinear=nonlinear,
        pressure_solver="structured" if kutta == "pressure" else None,
        pressure_recovery=pressure_recovery, pressure_recovery_receipt=recovery_receipt,
        pressure_status=(rr.status if rr is not None else None),
        pressure_success=(bool(rr.success) if rr is not None else None),
        pressure_message=(rr.message if rr is not None else None),
        pressure_nfev=(getattr(rr, "nfev", None) if rr is not None else None),
        pressure_seconds=pressure_seconds,
        pressure_history=(getattr(rr, "history", None) if rr is not None else None),
        backend="torch", device=str(device), solve_seconds=time.perf_counter()-start)
