"""Exact-mode bridge connecting DPanel filament free-wake + frozen-wake implicit adjoint to P3.

Provides:
  1. ``extract_panel_outlet_from_state``: reconstructs the exact 4-channel physical
     ``PanelOutlet(cp, u_e)`` from any converged DPanel solver state (zero re-solve).
  2. ``solve_exact_panel_outlet``: runs DPanel filament free wake (with built-in 3D
     Gothert compressibility) or fixed wake and returns ``(mesh, state, geom, outlet)``.
  3. ``differentiable_exact_panel_outlet``: exact end-to-end differentiable forward +
     frozen-wake implicit adjoint mapping physical vertices ``xyz`` -> ``(geom, outlet)``
     for both incompressible (M=0) and compressible 3D Gothert (M in [0, 0.7]) flow.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from ..automatic_wake import candidate_mesh
from ..compressibility import gothert_alpha_deg, gothert_transform_mesh, validate_mach
from ..face_sensitivity import _prepare_operator_mesh, wall_coordinates
from ..p1_assembly_torch import mesh_kernel
from ..p1_cst_gradient import fixed_wake_geometry
from ..p1_lifting_g2 import MultiLiftingMesh, combine_wings
from .features import (
    PanelOutlet,
    SurfaceGeometry,
    face_connected_components,
    face_neighbors_k3,
    surface_geometry_from_xyz,
)


def compact_surface_mesh(xyz: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compact unreferenced vertices so vertex indices match ``automatic_wake.candidate_mesh``.

    Returns ``(xyz_compact, faces_compact, used_vertex_indices)``.
    """
    x_arr = np.asarray(xyz, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    if f_arr.ndim != 2 or f_arr.shape[1] != 3 or len(f_arr) == 0:
        raise ValueError(f"Expected non-empty triangular faces [N, 3], got {tuple(f_arr.shape)}")
    used, inv = np.unique(f_arr, return_inverse=True)
    if len(used) == len(x_arr) and np.array_equal(used, np.arange(len(x_arr))):
        return x_arr, f_arr, used
    return x_arr[used], inv.reshape(f_arr.shape).astype(np.int64), used


def panel_state_acceptance(state: dict, wake_mode: str) -> tuple[bool, str, dict[str, object]]:
    """Authoritative shared acceptance predicate for both fixed-wake and free-wake DPanel solves.

    - Fixed wake: checks inner nonlinear solver acceptance, applicable Kutta criteria,
      resolved wake activity across all lifting groups, and finite loads/fields.
    - Free wake: follows project L1 engineering convergence (``converged=True`` and
      ``free_wake_status == "completed"``) plus finite loads/fields; does NOT add L2 thresholds.
    """
    loads = [state.get("CL"), state.get("CD_pressure"), state.get("CM_y")]
    loads_finite = all(v is not None and bool(np.isfinite(float(v))) for v in loads)
    cp = state.get("cp")
    cp_finite = cp is None or bool(torch.isfinite(torch.as_tensor(cp)).all())
    mu = state.get("mu")
    mu_finite = mu is None or bool(torch.isfinite(torch.as_tensor(mu)).all())
    finite_ok = bool(loads_finite and cp_finite and mu_finite)

    mode = str(wake_mode)
    if mode == "fixed":
        if not finite_ok:
            return False, "fixed_nonfinite", {"finite": False}
        nonlinear = state.get("nonlinear")
        group_results = state.get("group_results") or []
        unresolved_groups = [
            str(g.get("name", "?"))
            for g in group_results
            if str(g.get("wake_activity", "")) == "unresolved"
        ]
        details: dict[str, object] = {
            "finite": True,
            "kutta": state.get("kutta"),
            "unresolved_groups": unresolved_groups,
        }
        if nonlinear is not None:
            nl_success = bool(nonlinear.get("success", False))
            criteria = nonlinear.get("criteria") or {}
            kutta_ok = bool(criteria.get("kutta", True))
            opt_ok = bool(criteria.get("stationary", True) or criteria.get("wall_at_floor", False))
            details.update(
                {
                    "nonlinear_success": nl_success,
                    "kutta_ok": kutta_ok,
                    "opt_ok": opt_ok,
                    "pressure_kutta_rms": state.get("pressure_kutta_rms"),
                }
            )
            if not nl_success:
                return False, "fixed_nonlinear_failed", details
            if not kutta_ok or not opt_ok:
                return False, "fixed_kutta_failed", details
        elif state.get("pressure_success") is False:
            details["pressure_success"] = False
            return False, "fixed_pressure_failed", details

        if unresolved_groups:
            return False, "fixed_unresolved_wake", details
        if "converged" in state and not bool(state["converged"]):
            details["converged"] = False
            return False, "fixed_unconverged", details
        return True, "fixed_completed", details

    if mode in ("free_filament", "free_sheet"):
        fw_status = str(state.get("free_wake_status", "missing"))
        conv = bool(state.get("converged", False))
        details = {"finite": finite_ok, "converged": conv, "free_wake_status": fw_status}
        if not finite_ok:
            return False, "free_nonfinite", details
        valid = bool(conv and fw_status == "completed")
        return valid, fw_status, details

    raise ValueError(f"Unsupported wake_mode {wake_mode!r}; expected 'fixed', 'free_filament', or 'free_sheet'")


def build_panel_mesh(
    xyz: np.ndarray,
    faces: np.ndarray,
    *,
    ref_area: float = 1.0,
    ref_chord: float = 1.0,
    ref_point: tuple[float, float, float] = (0.0, 0.0, 0.0),
    symmetry: bool = True,
    wake_panels: int = 4,
    wake_chords: float = 4.0,
    max_wedge_deg: float = 75.0,
    min_downstream: float = 0.02,
    allow_unreferenced_vertices: bool = False,
):
    """Build a dataset-agnostic DPanel MultiLiftingMesh from any watertight closed surface."""
    x_arr = np.asarray(xyz, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    used = np.unique(f_arr)
    if not allow_unreferenced_vertices and (
        len(used) != len(x_arr) or not np.array_equal(used, np.arange(len(x_arr)))
    ):
        raise ValueError(
            f"Input surface mesh has {len(x_arr) - len(used)} unreferenced vertices "
            f"(V={len(x_arr)}, referenced={len(used)}). Call compact_surface_mesh(xyz, faces) "
            "first so vertex indices and VJP shapes stay aligned with candidate_mesh."
        )
    mesh = candidate_mesh(
        x_arr,
        f_arr,
        reference_area=float(ref_area),
        reference_chord=float(ref_chord),
        reference_point=tuple(float(v) for v in ref_point),
        max_wedge_deg=float(max_wedge_deg),
        wake_chords=float(wake_chords),
        wake_panels=int(wake_panels),
        symmetry=bool(symmetry),
        min_downstream=float(min_downstream),
    )
    if not allow_unreferenced_vertices and len(mesh.xyz) != len(x_arr):
        raise ValueError(
            f"candidate_mesh changed vertex count ({len(x_arr)} -> {len(mesh.xyz)}); "
            "compact and weld vertices before building panel mesh."
        )
    return mesh


def _coerce_multi_mesh(mesh) -> MultiLiftingMesh:
    if isinstance(mesh, MultiLiftingMesh):
        return mesh
    return combine_wings([mesh])


def _gothert_velocity_to_physical(
    u_g: torch.Tensor,
    phys_normals: torch.Tensor,
    alpha_deg: float,
    mach: float,
) -> torch.Tensor:
    """Map Gothert-space inviscid surface velocity u_g back to physical tangential u_e.

    Under 3D Gothert scaling phi(x,y,z) = phi'(x, beta*y, beta*z) / beta^2:
      du_x = du'_x / beta^2, du_y = du'_y / beta, du_z = du'_z / beta.
    Projecting onto the physical surface normal enforces exact tangency u_e · n = 0
    and reduces identically to u_e = u_g at M = 0 (beta = 1).
    """
    m_val, beta = validate_mach(mach)
    if m_val == 0.0:
        return u_g - (u_g * phys_normals).sum(dim=-1, keepdim=True) * phys_normals

    alpha_rad = math.radians(float(alpha_deg))
    alpha_g_rad = math.radians(gothert_alpha_deg(alpha_deg, m_val))
    u_inf_phys = u_g.new_tensor([math.cos(alpha_rad), 0.0, math.sin(alpha_rad)])
    u_inf_g = u_g.new_tensor([math.cos(alpha_g_rad), 0.0, math.sin(alpha_g_rad)])

    du_g = u_g - u_inf_g
    scale = u_g.new_tensor([1.0 / (beta * beta), 1.0 / beta, 1.0 / beta])
    u_phys = u_inf_phys + du_g * scale
    return u_phys - (u_phys * phys_normals).sum(dim=-1, keepdim=True) * phys_normals


def extract_panel_outlet_from_state(
    physical_mesh,
    state: dict,
    *,
    alpha_deg: float | None = None,
    mach: float | None = None,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
) -> tuple[SurfaceGeometry, PanelOutlet]:
    """Reconstruct exact physical ``SurfaceGeometry`` and 4-channel ``PanelOutlet`` from a solved state."""
    model = _coerce_multi_mesh(physical_mesh)
    a_deg = float(state["alpha_deg"] if alpha_deg is None else alpha_deg)
    m_val, beta = validate_mach(float(state.get("mach", 0.0) if mach is None else mach))

    xyz_64 = torch.as_tensor(model.xyz, dtype=torch.float64, device=device)
    faces = torch.as_tensor(model.faces, dtype=torch.long, device=device)
    nbr, nmask = face_neighbors_k3(model.faces)
    comp_id = face_connected_components(nbr, nmask)
    geom_64 = surface_geometry_from_xyz(
        xyz_64,
        faces,
        neighbors=nbr.to(device=device, dtype=torch.long),
        neighbor_mask=nmask.to(device=device, dtype=torch.bool),
        ref_area=float(model.reference_area),
        ref_chord=float(model.reference_chord),
        ref_length=float(model.reference_chord),
        ref_point=tuple(float(v) for v in model.reference_point),
        component_id=comp_id.to(device=device, dtype=torch.long),
    )

    # Always reconstruct metric gradients and Gothert velocities in FP64 (matching mesh_kernel),
    # then cast outputs to the requested dtype so FP32 callers never hit mixed-dtype einsum errors.
    scale = torch.tensor([1.0, beta, beta], dtype=torch.float64, device=device)
    xyz_g = xyz_64 * scale
    mk_g = mesh_kernel(xyz_g, faces, device=device, dtype=torch.float64)
    dofs = torch.as_tensor(model.dof_face, dtype=torch.long, device=device)
    mu = torch.as_tensor(state["mu"], dtype=torch.float64, device=device)
    u_g = torch.einsum("fki,fk->fi", mk_g["basis_gradients"], mu[dofs])
    u_e_phys = _gothert_velocity_to_physical(u_g, geom_64.normals[0], a_deg, m_val)

    cp_phys = torch.as_tensor(state["cp"], dtype=torch.float64, device=device)
    if dtype == torch.float64:
        geom = geom_64
        outlet = PanelOutlet(cp=cp_phys.unsqueeze(0), u_e=u_e_phys.unsqueeze(0))
    else:
        geom = SurfaceGeometry(
            centers=geom_64.centers.to(dtype=dtype),
            normals=geom_64.normals.to(dtype=dtype),
            areas=geom_64.areas.to(dtype=dtype),
            neighbors=geom_64.neighbors,
            neighbor_mask=geom_64.neighbor_mask,
            valid=geom_64.valid,
            ref_area=geom_64.ref_area.to(dtype=dtype),
            ref_chord=geom_64.ref_chord.to(dtype=dtype),
            ref_length=geom_64.ref_length.to(dtype=dtype),
            ref_point=geom_64.ref_point.to(dtype=dtype),
            component_id=geom_64.component_id,
        )
        outlet = PanelOutlet(
            cp=cp_phys.to(dtype=dtype).unsqueeze(0),
            u_e=u_e_phys.to(dtype=dtype).unsqueeze(0),
        )
    return geom, outlet


def solve_exact_panel_outlet(
    mesh,
    alpha_deg: float,
    *,
    mach: float = 0.0,
    wake_mode: str = "free_filament",
    kutta: str = "pressure",
    assembly_device: str = "cpu",
    solve_device: str = "cpu",
    iterations: int = 16,
    max_nfev: int = 160,
    core_radius: float = 0.035,
    dtype: torch.dtype = torch.float64,
    out_device: str | torch.device = "cpu",
):
    """Run exact DPanel solver (filament free wake or fixed wake) and return ``(final_mesh, state, geom, outlet)``."""
    model = _coerce_multi_mesh(mesh)
    m_val, _ = validate_mach(mach)
    if wake_mode == "free_filament":
        from ..p1_filament_free_wake import solve_filament_free_wake

        fw_res = solve_filament_free_wake(
            model,
            alpha_deg,
            iterations=iterations,
            max_nfev=max_nfev,
            kutta=kutta,
            core_radius=core_radius,
            stop_at_engineering=True,
            assembly_device=assembly_device,
            solve_device=solve_device,
            mach=m_val,
        )
        final_mesh = fw_res["mesh"]
        state = dict(fw_res["state"])
        state["converged"] = bool(fw_res["converged"])
        state["free_wake_iterations"] = int(fw_res["iterations"])
        state["free_wake_status"] = fw_res["status"]
    elif wake_mode == "fixed":
        from ..p1_lifting_g2 import solve_multi

        state = solve_multi(
            model,
            alpha_deg,
            kutta=kutta,
            max_nfev=max_nfev,
            assembly_device=assembly_device,
            device=solve_device,
            mach=m_val,
        )
        final_mesh = model
    else:
        raise ValueError(f"Unsupported wake_mode {wake_mode!r}; expected 'free_filament' or 'fixed'")

    geom, outlet = extract_panel_outlet_from_state(
        final_mesh, state, alpha_deg=alpha_deg, mach=m_val, dtype=dtype, device=out_device
    )
    return final_mesh, state, geom, outlet


def differentiable_exact_panel_outlet(
    mesh,
    xyz: torch.Tensor,
    alpha_deg: float,
    *,
    mach: float = 0.0,
    wake_mode: str | None = None,
    kutta: str = "pressure",
    max_nfev: int = 160,
    assembly_device: str | None = None,
    solve_device: str | None = None,
) -> tuple[SurfaceGeometry, PanelOutlet, dict]:
    """Differentiable Exact-Mode bridge ``xyz [V, 3] -> (SurfaceGeometry, PanelOutlet, info)``.

    Uses DPanel's frozen-wake implicit adjoint (``fixed_wake_geometry(..., include_state=True)``)
    with exact 3D Gothert compressibility transform so downstream neural corrections F_a
    backpropagate exact shape gradients dJ/dX through both the neural head and the panel solver.
    """
    if kutta != "pressure":
        raise ValueError("Differentiable exact panel outlet requires kutta='pressure'")
    model = _coerce_multi_mesh(mesh)
    m_val, beta = validate_mach(mach)

    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"Expected physical vertices xyz [V, 3], got {tuple(xyz.shape)}")
    xyz_64 = xyz.to(dtype=torch.float64)
    device = xyz_64.device

    # Apply 3D Gothert scaling BEFORE _prepare_operator_mesh so the 24c far-wake
    # extension matches solve_filament_free_wake(..., mach=M) to machine precision.
    scale = torch.tensor([1.0, beta, beta], dtype=torch.float64, device=device)
    xyz_g = xyz_64 * scale
    alpha_g = gothert_alpha_deg(alpha_deg, m_val)
    model_g = gothert_transform_mesh(model, m_val)
    op_mesh_g, resolved_mode = _prepare_operator_mesh(model_g, alpha_g, wake_mode)

    faces = torch.as_tensor(op_mesh_g.faces, dtype=torch.long, device=device)
    dofs = torch.as_tensor(op_mesh_g.dof_face, dtype=torch.long, device=device)
    nbr, nmask = face_neighbors_k3(op_mesh_g.faces)
    comp_id = face_connected_components(nbr, nmask)

    geom = surface_geometry_from_xyz(
        xyz_64,
        faces,
        neighbors=nbr.to(device=device, dtype=torch.long),
        neighbor_mask=nmask.to(device=device, dtype=torch.bool),
        ref_area=float(model.reference_area),
        ref_chord=float(model.reference_chord),
        ref_length=float(model.reference_chord),
        ref_point=tuple(float(v) for v in model.reference_point),
        component_id=comp_id.to(device=device, dtype=torch.long),
    )

    wake_g = (
        wall_coordinates(op_mesh_g, xyz_g.cpu()).to(device=device)
        if op_mesh_g.groups
        else torch.zeros(0, dtype=torch.float64, device=device)
    )
    ref_area_g = torch.tensor(float(op_mesh_g.reference_area), dtype=torch.float64, device=device)

    out_vec, info = fixed_wake_geometry(
        op_mesh_g,
        xyz_g,
        wake_g,
        ref_area_g,
        alpha_g,
        max_nfev,
        kutta="pressure",
        include_state=True,
        assembly_device=assembly_device,
        solve_device=solve_device,
    )
    state_phys = out_vec[2:]  # [mu; gamma] with exact implicit adjoint

    mk_g = mesh_kernel(xyz_g, faces)
    u_g = torch.einsum("fkj,fk->fj", mk_g["basis_gradients"], state_phys[dofs])
    cp_g = 1.0 - (u_g * u_g).sum(dim=1)

    cp_phys = cp_g / (beta * beta)
    u_e_phys = _gothert_velocity_to_physical(u_g, geom.normals[0], alpha_deg, m_val)

    outlet = PanelOutlet(
        cp=cp_phys.to(dtype=xyz.dtype).unsqueeze(0),
        u_e=u_e_phys.to(dtype=xyz.dtype).unsqueeze(0),
    )
    if xyz.dtype != torch.float64:
        geom = surface_geometry_from_xyz(
            xyz,
            faces,
            neighbors=geom.neighbors[0],
            neighbor_mask=geom.neighbor_mask[0],
            ref_area=float(model.reference_area),
            ref_chord=float(model.reference_chord),
            ref_length=float(model.reference_chord),
            ref_point=tuple(float(v) for v in model.reference_point),
        )
    info = dict(info, wake_mode=resolved_mode, mach=m_val, beta=beta)
    return geom, outlet, info


def compute_exact_panel_load_gradients(
    mesh,
    alpha_deg: float,
    *,
    mach: float = 0.0,
    wake_mode: str | None = None,
    kutta: str = "pressure",
    max_nfev: int = 160,
    assembly_device: str | None = None,
    solve_device: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Compute exact frozen-wake DPanel geometry gradients ``d(CL, CDp, CMy)/dxyz``.

    Shares one forward factorization across all three adjoint backpropagations
    via ``retain_graph=True``. Returns ``(loads [3], load_grad_xyz [3, V, 3], info)``
    on CPU float64.
    """
    from .sensors import integrate_surface_loads

    model = _coerce_multi_mesh(mesh)
    xyz = torch.tensor(model.xyz, dtype=torch.float64, requires_grad=True)
    geom, outlet, info = differentiable_exact_panel_outlet(
        model,
        xyz,
        alpha_deg,
        mach=mach,
        wake_mode=wake_mode,
        kutta=kutta,
        max_nfev=max_nfev,
        assembly_device=assembly_device,
        solve_device=solve_device,
    )
    zero_cf = torch.zeros_like(outlet.u_e)
    loads = integrate_surface_loads(outlet.cp, zero_cf, geom, alpha_deg)["loads"][0]  # [3]
    grads = []
    for k in range(3):
        (g_k,) = torch.autograd.grad(loads[k], xyz, retain_graph=(k < 2))
        grads.append(g_k.detach().cpu())
    return loads.detach().cpu(), torch.stack(grads, dim=0), info
