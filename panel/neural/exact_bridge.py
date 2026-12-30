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
from ..compressibility import gothert_alpha_deg, gothert_transform_mesh, static_pressure_ratio, validate_mach
from ..face_sensitivity import _prepare_operator_mesh, wall_coordinates
from ..p1_assembly_torch import mesh_kernel
from ..p1_cst_gradient import fixed_wake_geometry
from ..p1_lifting_g2 import MultiLiftingMesh, combine_wings
from ..solver_config import DPanelSolverConfig, load_dpanel_solver_config
from .features import (
    PanelOutlet,
    SurfaceGeometry,
    attach_actuator_disk_fields,
    extract_mesh_wake_seam_meta,
    face_connected_components,
    face_neighbors_k3,
    sanitize_aero_component_id,
    surface_geometry_from_xyz,
)


def preferred_solve_device(assembly_device: str | torch.device | None) -> str:
    """Select dense FP64 linear-algebra device matching ``tools/web/compute_devices.py`` rules.

    Workstation/datacenter GPUs (RTX PRO 6000, A100, H100, V100, A6000, etc.) keep dense
    FP64 linear algebra on CUDA; consumer GeForce GPUs (1/64 FP64 throughput) keep Triton
    assembly and Biot-Savart on CUDA while running dense FP64 QR/SVD/Cholesky on CPU.
    """
    if assembly_device is None:
        return "cpu"
    dev_str = str(assembly_device)
    if not dev_str.startswith("cuda") or not torch.cuda.is_available():
        return "cpu"
    try:
        dev_obj = torch.device(dev_str)
        idx = 0 if dev_obj.index is None else int(dev_obj.index)
        name = torch.cuda.get_device_name(idx).upper()
    except Exception:
        return "cpu"
    workstation_tags = ("PRO", "A100", "H100", "H200", "B100", "B200", "V100", "A6000", "RTX 6000", "A40", "L40", "TESLA", "QUADRO")
    if any(tag in name for tag in workstation_tags) and "GEFORCE" not in name:
        return dev_str
    return "cpu"


def _resolve_solve_device(assembly_device: str | torch.device | None, solve_device: str | torch.device | None) -> str:
    if solve_device is None or str(solve_device) == "auto":
        return preferred_solve_device(assembly_device)
    return str(solve_device)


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
        prop = state.get("propulsion") or {}
        if prop.get("coupling") == "two_way" and prop.get("coupling_converged") is not True:
            return False, "fixed_disk_unconverged", {"residual": prop.get("coupling_residual")}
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


FIXED_TEACHER_FIELD_POLICY = "incompressible_prior_v2"


def panel_teacher_acceptance(
    state: dict, wake_mode: str, geom: SurfaceGeometry, outlet: PanelOutlet, *, mach: float,
) -> tuple[bool, str, dict[str, object]]:
    """Check the field used as a teacher, independently of solver convergence.

    Compressible Cp implies a static absolute pressure. Even an algebraically
    converged solution cannot provide a physical pressure field at p <= 0.
    This is not a shock-onset criterion or an incompressible pressure cutoff.
    """
    ok, status, details = panel_state_acceptance(state, wake_mode)
    cp = outlet.cp[geom.valid]
    if (not cp.numel() or not bool(torch.isfinite(cp).all())
            or not bool(torch.isfinite(outlet.u_e[geom.valid]).all()) or outlet.phi is None
            or not bool(torch.isfinite(outlet.phi[geom.valid]).all())):
        return False, "invalid_teacher_outlet", details
    if float(cp.abs().max()) > 500.0:  # keep the existing numerical blow-up check
        return False, "invalid_teacher_outlet", details
    if ok and wake_mode == "fixed":
        if mach > 0.0:
            ratio = static_pressure_ratio(cp, mach)
            outside = ratio <= 0.0
            area = geom.areas[geom.valid]
            details.update(field_policy=FIXED_TEACHER_FIELD_POLICY, min_pressure_ratio=float(ratio.min()),
                           nonpositive_pressure_area_fraction=float(area[outside].sum() / area.sum()))
            if bool(outside.any()):
                return False, "fixed_nonphysical_pressure", details
        else:
            details.update(field_policy=FIXED_TEACHER_FIELD_POLICY)
    return ok, status, details


def build_panel_mesh(
    xyz: np.ndarray,
    faces: np.ndarray,
    *,
    ref_area: float = 1.0,
    ref_chord: float = 1.0,
    ref_point: tuple[float, float, float] = (0.0, 0.0, 0.0),
    symmetry: bool = True,
    wake_panels: int | None = None,
    wake_chords: float | None = None,
    max_wedge_deg: float | None = None,
    min_downstream: float | None = None,
    allow_unreferenced_vertices: bool = False,
    component_id: np.ndarray | torch.Tensor | None = None,
    solver_config: DPanelSolverConfig | None = None,
    repair_mirror_bridges: bool = True,
    wake_collision_mode: str = "soft_core_w1",
):
    """Build a dataset-agnostic DPanel MultiLiftingMesh from any watertight closed surface."""
    wm = (solver_config if solver_config is not None else load_dpanel_solver_config()).wake_mesh
    eff_wp = wm.wake_panels if wake_panels is None else int(wake_panels)
    eff_wc = wm.wake_chords if wake_chords is None else float(wake_chords)
    eff_mw = wm.max_wedge_deg if max_wedge_deg is None else float(max_wedge_deg)
    eff_md = wm.min_downstream if min_downstream is None else float(min_downstream)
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
    options = dict(
        reference_area=float(ref_area),
        reference_chord=float(ref_chord),
        reference_point=tuple(float(v) for v in ref_point),
        max_wedge_deg=eff_mw,
        wake_chords=eff_wc,
        wake_panels=eff_wp,
        symmetry=bool(symmetry),
        min_downstream=eff_md,
        unstructured_auto_te=True,
        wake_collision_mode=wake_collision_mode,
    )
    mesh = candidate_mesh(x_arr, f_arr, **options)
    if symmetry and repair_mirror_bridges:
        from ..p1_symmetry import symmetry_maps
        try:
            symmetry_maps(mesh)
        except ValueError as exc:
            if str(exc) not in ("Incompatible mirror traces", "Missing mirror jump"):
                raise
            mesh = candidate_mesh(x_arr, f_arr, **options, _check_mirror_bridges=True)
            symmetry_maps(mesh)
            object.__setattr__(mesh, "mirror_bridges_rebuilt", True)
    if not allow_unreferenced_vertices:
        if getattr(mesh, "half_model", False) and mesh.n_half_vertices is not None:
            if int(mesh.n_half_vertices) != len(x_arr) or int(mesh.n_half_faces or 0) != len(f_arr):
                raise ValueError(
                    f"candidate_mesh changed half-model counts (V={len(x_arr)}->{mesh.n_half_vertices}, "
                    f"F={len(f_arr)}->{mesh.n_half_faces}); compact and weld vertices before building panel mesh."
                )
        elif len(mesh.xyz) != len(x_arr):
            raise ValueError(
                f"candidate_mesh changed vertex count ({len(x_arr)} -> {len(mesh.xyz)}); "
                "compact and weld vertices before building panel mesh."
            )
    if component_id is not None:
        comp_arr = np.asarray(
            component_id.detach().cpu().numpy() if torch.is_tensor(component_id) else component_id,
            dtype=np.int64,
        ).reshape(-1)
        if len(comp_arr) != len(f_arr):
            raise ValueError(f"component_id length ({len(comp_arr)}) must match input face count ({len(f_arr)})")
        object.__setattr__(mesh, "face_component_id", comp_arr)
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


def _resolve_mesh_component_id(
    model,
    f_cnt: int,
    nbr: torch.Tensor,
    nmask: torch.Tensor,
    override: np.ndarray | torch.Tensor | None,
) -> torch.Tensor:
    src = override if override is not None else getattr(model, "face_component_id", None)
    if src is not None:
        comp_np = np.asarray(src.detach().cpu().numpy() if torch.is_tensor(src) else src, dtype=np.int64).reshape(-1)
        if len(comp_np) >= f_cnt:
            raw_cid = torch.from_numpy(comp_np[:f_cnt].copy())
            v_cnt = int(getattr(model, "n_half_vertices", None) or len(model.xyz))
            return sanitize_aero_component_id(raw_cid, nbr, nmask, model.xyz[:v_cnt], model.faces[:f_cnt])
    return face_connected_components(nbr, nmask)


def extract_panel_outlet_from_state(
    physical_mesh,
    state: dict,
    *,
    alpha_deg: float | None = None,
    mach: float | None = None,
    component_id: np.ndarray | torch.Tensor | None = None,
    disks=(),
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
) -> tuple[SurfaceGeometry, PanelOutlet]:
    """Reconstruct exact physical ``SurfaceGeometry`` and 4-channel ``PanelOutlet`` from a solved state."""
    model = _coerce_multi_mesh(physical_mesh)
    a_deg = float(state["alpha_deg"] if alpha_deg is None else alpha_deg)
    m_val, beta = validate_mach(float(state.get("mach", 0.0) if mach is None else mach))

    is_half_out = bool(
        getattr(model, "half_model", False)
        and model.n_half_vertices is not None
        and model.n_half_faces is not None
    )
    v_cnt = int(model.n_half_vertices) if is_half_out else len(model.xyz)
    f_cnt = int(model.n_half_faces) if is_half_out else len(model.faces)
    sym_fac = 2.0 if is_half_out else 1.0

    xyz_np = model.xyz[:v_cnt]
    faces_np = model.faces[:f_cnt]
    xyz_64 = torch.as_tensor(xyz_np, dtype=torch.float64, device=device)
    faces = torch.as_tensor(faces_np, dtype=torch.long, device=device)
    nbr, nmask = face_neighbors_k3(faces_np, xyz_np)
    comp_id = _resolve_mesh_component_id(model, f_cnt, nbr, nmask, component_id)
    seam_meta = extract_mesh_wake_seam_meta(model, xyz_np, faces_np, comp_id.numpy())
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
        symmetry_factor=sym_fac,
        te_top_face=seam_meta["te_top_face"],
        te_bot_face=seam_meta["te_bot_face"],
        te_pos_a=seam_meta["te_pos_a"].to(dtype=torch.float64),
        te_pos_b=seam_meta["te_pos_b"].to(dtype=torch.float64),
        te_comp_id=seam_meta["te_comp_id"],
        te_valid=seam_meta["te_valid"],
    )

    # Always reconstruct metric gradients and Gothert velocities in FP64 (matching mesh_kernel),
    # then cast outputs to the requested dtype so FP32 callers never hit mixed-dtype einsum errors.
    scale = torch.tensor([1.0, beta, beta], dtype=torch.float64, device=device)
    xyz_g = xyz_64 * scale
    mk_g = mesh_kernel(xyz_g, faces, device=device, dtype=torch.float64)
    dofs = torch.as_tensor(model.dof_face[:f_cnt], dtype=torch.long, device=device)
    mu = torch.as_tensor(state["mu"], dtype=torch.float64, device=device)
    from ..p1_velocity_recovery import get_mesh_velocity_fans, recover_smooth_half_velocity_torch
    fc_np, n_fans_val = get_mesh_velocity_fans(model)
    fc_t = torch.as_tensor(fc_np, dtype=torch.long, device=device)
    u_g_raw = torch.einsum("fki,fk->fi", mk_g["basis_gradients"], mu[dofs])
    u_g = recover_smooth_half_velocity_torch(u_g_raw, mk_g["areas"], mk_g["normals"], fc_t, n_fans_val)
    w1_vel_raw = state.get("w1_v_tan_vel")
    if w1_vel_raw is not None:
        u_g = u_g + torch.as_tensor(w1_vel_raw[:f_cnt], dtype=torch.float64, device=device)
    eff_disks = state.get("disks") or disks
    if eff_disks:
        from ..actuator_disk import expand_disks
        rows = (state.get("propulsion") or {}).get("disks", ())
        if m_val or len(rows) != len(expand_disks(eff_disks, symmetry=is_half_out)):
            raise ValueError("Disk outlet requires incompressible state and all physical disk inflows")
        inflows = [u_g.new_tensor(row["u_inflow"]) for row in rows]
        geom_64 = attach_actuator_disk_fields(geom_64, eff_disks, a_deg, inflows=inflows,
                                              triangles=xyz_64[faces].unsqueeze(0))
        # The potential carries the wall response, not the direct slipstream.
        # Project their sum just as in the wall pressure recovery.
        u_g = u_g + geom_64.disk_vel[0]
    u_e_phys = _gothert_velocity_to_physical(u_g, geom_64.normals[0], a_deg, m_val)

    # Zero-mean dimensionless physical perturbation velocity potential phi_tilde = (mu_g - u_inf_g . x_g) / (beta^2 * L_ref)
    a_g_rad = math.radians(gothert_alpha_deg(a_deg, m_val))
    u_inf_g = torch.tensor([math.cos(a_g_rad), 0.0, math.sin(a_g_rad)], dtype=torch.float64, device=device)
    mu_face_g = mu[dofs].mean(dim=1)
    x_g_ctr = geom_64.centers[0] * scale
    phi_raw = (mu_face_g - (x_g_ctr * u_inf_g).sum(dim=-1)) / (beta * beta * float(model.reference_chord))
    w_a = geom_64.areas[0]
    phi_phys = phi_raw - (phi_raw * w_a).sum() / w_a.sum().clamp_min(1e-12)

    cp_phys = torch.as_tensor(state["cp"][:f_cnt], dtype=torch.float64, device=device)
    if dtype == torch.float64:
        geom = geom_64
        outlet = PanelOutlet(cp=cp_phys.unsqueeze(0), u_e=u_e_phys.unsqueeze(0), phi=phi_phys.unsqueeze(0))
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
            symmetry_factor=geom_64.symmetry_factor.to(dtype=dtype) if geom_64.symmetry_factor is not None else None,
            te_top_face=geom_64.te_top_face,
            te_bot_face=geom_64.te_bot_face,
            te_pos_a=geom_64.te_pos_a.to(dtype=dtype) if geom_64.te_pos_a is not None else None,
            te_pos_b=geom_64.te_pos_b.to(dtype=dtype) if geom_64.te_pos_b is not None else None,
            te_comp_id=geom_64.te_comp_id,
            te_valid=geom_64.te_valid,
            disk_vel=geom_64.disk_vel.to(dtype=dtype) if eff_disks else None,
            disk_dcp0=geom_64.disk_dcp0.to(dtype=dtype) if eff_disks else None,
        )
        outlet = PanelOutlet(
            cp=cp_phys.to(dtype=dtype).unsqueeze(0),
            u_e=u_e_phys.to(dtype=dtype).unsqueeze(0),
            phi=phi_phys.to(dtype=dtype).unsqueeze(0),
        )
    return geom, outlet


def solve_exact_panel_outlet(
    mesh,
    alpha_deg: float,
    *,
    mach: float = 0.0,
    wake_mode: str | None = None,
    kutta: str | None = None,
    assembly_device: str = "cpu",
    solve_device: str = "cpu",
    iterations: int | None = None,
    max_nfev: int | None = None,
    core_radius: float | None = None,
    core_mode: str | None = None,
    relaxation: float | None = None,
    intersection_guard: bool | None = None,
    diffusion: float | None = None,
    subdivisions: int | None = None,
    wall_clearance: float | None = None,
    inter_group_core_scale: float | None = None,
    near_wake_mode: str | None = None,
    near_wake_rows: int | None = None,
    squire_diffusion: float | None = None,
    impingement_core_scale: float | None = None,
    anderson_m: int | None = None,
    operator_cache: dict | None = None,
    compute_l2_diagnostics: bool = True,
    compact_fixed_tail: bool = False,
    component_id: np.ndarray | torch.Tensor | None = None,
    disks=(),
    solver_config: DPanelSolverConfig | None = None,
    dtype: torch.dtype = torch.float64,
    out_device: str | torch.device = "cpu",
):
    """Solve DPanel and return ``(final_mesh, state, geom, outlet)``.

    ``compact_fixed_tail`` is for fixed wakes that have already passed contact
    admission; it retains the original first cell and any curved sections.
    """
    scfg = solver_config if solver_config is not None else load_dpanel_solver_config()
    fw_cfg = scfg.free_wake
    vc_cfg = scfg.vortex_core

    eff_wake_mode = fw_cfg.wake_mode if wake_mode is None else str(wake_mode)
    eff_kutta = fw_cfg.kutta if kutta is None else str(kutta)
    eff_iters = fw_cfg.iterations if iterations is None else int(iterations)
    eff_max_nfev = fw_cfg.max_nfev if max_nfev is None else int(max_nfev)
    eff_core_radius = vc_cfg.core_radius if core_radius is None else float(core_radius)
    eff_core_mode = vc_cfg.core_mode if core_mode is None else str(core_mode)
    eff_relax = fw_cfg.relaxation if relaxation is None else float(relaxation)
    eff_guard = fw_cfg.intersection_guard if intersection_guard is None else bool(intersection_guard)
    eff_diff = vc_cfg.diffusion if diffusion is None else float(diffusion)
    eff_subdiv = vc_cfg.subdivisions if subdivisions is None else int(subdivisions)
    eff_clear = fw_cfg.wall_clearance if wall_clearance is None else float(wall_clearance)
    eff_ig_scale = vc_cfg.inter_group_core_scale if inter_group_core_scale is None else float(inter_group_core_scale)
    eff_nw_mode = fw_cfg.near_wake_mode if near_wake_mode is None else str(near_wake_mode)
    eff_nw_rows = fw_cfg.near_wake_rows if near_wake_rows is None else int(near_wake_rows)
    eff_squire = vc_cfg.squire_diffusion if squire_diffusion is None else float(squire_diffusion)
    eff_imp_scale = vc_cfg.impingement_core_scale if impingement_core_scale is None else float(impingement_core_scale)
    eff_anderson = fw_cfg.anderson_m if anderson_m is None else int(anderson_m)

    model = _coerce_multi_mesh(mesh)
    eff_solve_dev = _resolve_solve_device(assembly_device, solve_device)
    m_val, _ = validate_mach(mach)
    if eff_wake_mode == "free_filament":
        from ..p1_filament_free_wake import solve_filament_free_wake

        # Cache the wall operator across angles only for the same discretization.
        cache_key = None
        if operator_cache is not None:
            import hashlib
            h = hashlib.blake2b(digest_size=16)
            for arr in (model.xyz, model.faces, model.dof_face, model.face_bank,
                        *(group.te_pairs for group in model.groups)):
                a = np.ascontiguousarray(arr)
                h.update(str((a.shape, a.dtype.str)).encode())
                h.update(a.tobytes())
            cache_key = (h.digest(), m_val, str(assembly_device), str(eff_solve_dev),
                         model.symmetry, model.half_model, fw_cfg.galerkin_order, model.numerical_chord,
                         eff_nw_mode, eff_nw_rows)
        cached_ops = operator_cache.get(cache_key) if operator_cache is not None else None
        fw_res = solve_filament_free_wake(
            model,
            alpha_deg,
            disks=disks,
            iterations=eff_iters,
            relaxation=eff_relax,
            max_nfev=eff_max_nfev,
            kutta=eff_kutta,
            galerkin_order=fw_cfg.galerkin_order,
            core_radius=eff_core_radius,
            core_mode=eff_core_mode,
            ribbon_spacing_floor_scale=vc_cfg.ribbon_spacing_floor_scale,
            min_core_ref_ratio=vc_cfg.min_core_ref_ratio,
            max_core_ref_ratio=vc_cfg.max_core_ref_ratio,
            subdivisions=eff_subdiv,
            diffusion=eff_diff,
            inter_group_core_scale=eff_ig_scale,
            near_wake_mode=eff_nw_mode,
            near_wake_rows=eff_nw_rows,
            squire_diffusion=eff_squire,
            impingement_core_scale=eff_imp_scale,
            anderson_m=eff_anderson,
            intersection_guard=eff_guard,
            stop_at_engineering=fw_cfg.stop_at_engineering,
            allow_inter_wake_crossing=fw_cfg.allow_inter_wake_crossing,
            wall_clearance=eff_clear,
            geometry_tol=fw_cfg.geometry_tol,
            direction_tol=fw_cfg.direction_tol,
            slip_tol=fw_cfg.slip_tol,
            cp_jump_tol=fw_cfg.cp_jump_tol,
            load_cl_tol=fw_cfg.load_cl_tol,
            load_cd_tol=fw_cfg.load_cd_tol,
            load_cm_tol=fw_cfg.load_cm_tol,
            load_window=fw_cfg.load_window,
            min_backtrack_factor=fw_cfg.min_backtrack_factor,
            compute_l2_diagnostics=bool(compute_l2_diagnostics),
            static_operators=cached_ops,
            assembly_device=assembly_device,
            solve_device=eff_solve_dev,
            mach=m_val,
        )
        if operator_cache is not None and "static_operators" in fw_res:
            operator_cache[cache_key] = fw_res["static_operators"]
        final_mesh = fw_res["mesh"]
        state = dict(fw_res["state"])
        state["converged"] = bool(fw_res["converged"])
        state["engineering_converged"] = bool(fw_res.get("engineering_converged", fw_res["converged"]))
        state["physical_equilibrium"] = fw_res.get("physical_equilibrium")
        state["balance_diagnostics"] = fw_res.get("balance_diagnostics")
        state["history"] = fw_res.get("history")
        state["first_wall_contact"] = fw_res.get("first_wall_contact")
        state["near_wake_split"] = fw_res.get("near_wake_split")
        state["free_wake_iterations"] = int(fw_res["iterations"])
        state["free_wake_status"] = fw_res["status"]
        state["core_mode"] = fw_res.get("core_mode", eff_core_mode)
    elif eff_wake_mode == "fixed":
        from ..p1_lifting_g2 import FixedWakePolarSolver, solve_multi
        from ..p1_compact_wake import compact_fixed_wake

        options = dict(kutta=eff_kutta, max_nfev=eff_max_nfev, assembly_device=assembly_device,
                       device=eff_solve_dev, mach=m_val, galerkin_order=fw_cfg.galerkin_order)
        if operator_cache is None:
            final_mesh = compact_fixed_wake(model) if compact_fixed_tail else model
            state = solve_multi(final_mesh, alpha_deg, disks=disks, **options)
        else:
            # The solver owns the immutable mesh for the cache lifetime. Reuse the
            # factorization, never the previous incidence's nonlinear initial guess.
            key = ("fixed", id(model), m_val, eff_kutta, eff_max_nfev, str(assembly_device),
                   str(eff_solve_dev), fw_cfg.galerkin_order, bool(compact_fixed_tail))
            polar = operator_cache.get(key)
            if polar is None:
                fixed_mesh = compact_fixed_wake(model) if compact_fixed_tail else model
                polar = FixedWakePolarSolver(fixed_mesh, warm_start=False, **options)
                # Keep the input alive for the lifetime of the id-based key.
                polar.input_mesh = model
                operator_cache[key] = polar
            state = polar.solve(alpha_deg, disks=disks)
            final_mesh = polar.mesh
        if compact_fixed_tail:
            state["fixed_wake_faces_original"] = sum(len(g.wake_faces) for g in model.groups)
            state["fixed_wake_faces_assembled"] = sum(len(g.wake_faces) for g in final_mesh.groups)
    else:
        raise ValueError(f"Unsupported wake_mode {eff_wake_mode!r}; expected 'free_filament' or 'fixed'")

    eff_comp_id = component_id if component_id is not None else getattr(model, "face_component_id", None)
    if eff_comp_id is not None:
        object.__setattr__(final_mesh, "face_component_id", np.asarray(eff_comp_id, dtype=np.int64).reshape(-1))
    geom, outlet = extract_panel_outlet_from_state(
        final_mesh, state, alpha_deg=alpha_deg, mach=m_val, component_id=eff_comp_id,
        disks=disks, dtype=dtype, device=out_device,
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
    max_nfev: int | None = None,
    assembly_device: str | None = None,
    solve_device: str | None = None,
    forward_state: dict | None = None,
    component_id: np.ndarray | torch.Tensor | None = None,
    solver_config: DPanelSolverConfig | None = None,
    capture_adjoint_ctx: bool = False,
    operator_cache: dict | None = None,
) -> tuple[SurfaceGeometry, PanelOutlet, dict]:
    """Differentiable Exact-Mode bridge ``xyz [V, 3] -> (SurfaceGeometry, PanelOutlet, info)``.

    Uses DPanel's frozen-wake implicit adjoint (``fixed_wake_geometry(..., include_state=True)``)
    with exact 3D Gothert compressibility transform so downstream neural corrections F_a
    backpropagate exact shape gradients dJ/dX through both the neural head and the panel solver.
    """
    if kutta != "pressure":
        raise ValueError("Differentiable exact panel outlet requires kutta='pressure'")
    scfg = solver_config if solver_config is not None else load_dpanel_solver_config()
    eff_max_nfev = scfg.adjoint.max_nfev if max_nfev is None else int(max_nfev)
    model = _coerce_multi_mesh(mesh)
    m_val, beta = validate_mach(mach)

    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"Expected physical vertices xyz [V, 3], got {tuple(xyz.shape)}")
    xyz_64 = xyz.to(dtype=torch.float64)
    device = xyz_64.device

    is_half_in = bool(
        getattr(model, "half_model", False)
        and model.n_half_vertices is not None
        and model.n_half_faces is not None
        and len(xyz_64) == int(model.n_half_vertices)
    )
    if is_half_in:
        v_cnt = int(model.n_half_vertices)
        f_cnt = int(model.n_half_faces)
        other_np = np.flatnonzero(np.abs(model.xyz[:v_cnt, 1]) > 0.0)
        if len(other_np) != len(model.xyz) - v_cnt:
            raise RuntimeError(
                f"Half-model mirror index mismatch: expected {len(model.xyz) - v_cnt} off-symmetry vertices, got {len(other_np)}"
            )
        other_t = torch.as_tensor(other_np, dtype=torch.long, device=device)
        mir_vec = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64, device=device)
        xyz_full_64 = torch.cat((xyz_64, xyz_64[other_t] * mir_vec), dim=0)
        sym_fac = 2.0
    else:
        v_cnt = len(xyz_64)
        f_cnt = len(model.faces)
        xyz_full_64 = xyz_64
        sym_fac = 1.0

    # Apply 3D Gothert scaling BEFORE _prepare_operator_mesh so the 24c far-wake
    # extension matches solve_filament_free_wake(..., mach=M) to machine precision.
    scale = torch.tensor([1.0, beta, beta], dtype=torch.float64, device=device)
    xyz_full_g = xyz_full_64 * scale
    xyz_out_g = xyz_64 * scale
    alpha_g = gothert_alpha_deg(alpha_deg, m_val)
    model_g = gothert_transform_mesh(model, m_val)
    op_mesh_g, resolved_mode = _prepare_operator_mesh(model_g, alpha_g, wake_mode)

    faces_out_np = op_mesh_g.faces[:f_cnt]
    faces = torch.as_tensor(faces_out_np, dtype=torch.long, device=device)
    dofs = torch.as_tensor(op_mesh_g.dof_face[:f_cnt], dtype=torch.long, device=device)
    nbr, nmask = face_neighbors_k3(faces_out_np, model.xyz[:v_cnt])
    comp_id = _resolve_mesh_component_id(model, f_cnt, nbr, nmask, component_id)
    seam_meta = extract_mesh_wake_seam_meta(model, model.xyz[:v_cnt], faces_out_np, comp_id.cpu().numpy())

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
        symmetry_factor=sym_fac,
        te_top_face=seam_meta["te_top_face"],
        te_bot_face=seam_meta["te_bot_face"],
        te_pos_a=seam_meta["te_pos_a"].to(dtype=torch.float64),
        te_pos_b=seam_meta["te_pos_b"].to(dtype=torch.float64),
        te_comp_id=seam_meta["te_comp_id"],
        te_valid=seam_meta["te_valid"],
    )

    wake_g = (
        wall_coordinates(op_mesh_g, xyz_full_g)
        if op_mesh_g.groups
        else torch.zeros(0, dtype=torch.float64, device=device)
    )
    ref_area_g = torch.tensor(float(op_mesh_g.reference_area), dtype=torch.float64, device=device)

    init_state_g = None
    if (
        forward_state is not None
        and scfg.adjoint.warm_start_from_forward
        and forward_state.get("mu") is not None
        and forward_state.get("gamma") is not None
    ):
        mu_np = np.asarray(forward_state["mu"], dtype=np.float64).reshape(-1)
        gamma_np = np.asarray(forward_state["gamma"], dtype=np.float64).reshape(-1)
        if np.isfinite(mu_np).all() and np.isfinite(gamma_np).all():
            # apply_gothert_loads divides gamma by beta^2 while leaving mu in Gothert space.
            if (
                m_val > 0.0
                and forward_state.get("compressibility") == "gothert_prandtl_glauert"
            ):
                gamma_g_np = gamma_np * (beta * beta)
            else:
                gamma_g_np = gamma_np
            init_state_g = torch.cat(
                (
                    torch.as_tensor(mu_np, dtype=torch.float64, device=device),
                    torch.as_tensor(gamma_g_np, dtype=torch.float64, device=device),
                ),
                dim=0,
            )

    disks = (forward_state or {}).get("disks") or ()
    inflows = None
    if disks:
        if m_val or not panel_state_acceptance(forward_state, resolved_mode)[0]:
            raise ValueError("Powered gradients require a converged incompressible forward state")
        inflows = [xyz_64.new_tensor(r["u_inflow"]) for r in forward_state["propulsion"]["disks"]]
        geom = attach_actuator_disk_fields(geom, disks, alpha_deg, inflows=inflows,
                                           triangles=xyz_64[faces].unsqueeze(0))
    eff_solve_dev = None if solve_device is None else _resolve_solve_device(assembly_device, solve_device)
    out_vec, info = fixed_wake_geometry(
        op_mesh_g,
        xyz_full_g,
        wake_g,
        ref_area_g,
        alpha_g,
        eff_max_nfev,
        kutta="pressure",
        include_state=True,
        assembly_device=assembly_device,
        solve_device=eff_solve_dev,
        initial_state=init_state_g,
        disks=disks,
        disk_inflows=inflows,
        capture_adjoint_ctx=bool(capture_adjoint_ctx),
        static_adjoint_cache=operator_cache,
    )
    state_phys = out_vec[2:]  # [mu; gamma] with exact implicit adjoint

    from ..p1_velocity_recovery import get_mesh_velocity_fans, recover_smooth_half_velocity_torch
    mk_g = mesh_kernel(xyz_out_g, faces, device=device, dtype=torch.float64)
    fc_np, n_fans_val = get_mesh_velocity_fans(op_mesh_g)
    fc_t = torch.as_tensor(fc_np, dtype=torch.long, device=device)
    u_g_raw = torch.einsum("fkj,fk->fj", mk_g["basis_gradients"], state_phys[dofs])
    u_g = recover_smooth_half_velocity_torch(u_g_raw, mk_g["areas"], mk_g["normals"], fc_t, n_fans_val)
    from ..p1_wake_collision_w1 import eval_w1_far_velocity_torch, get_w1_partition
    w1_part_g = get_w1_partition(op_mesh_g)
    if w1_part_g is not None and w1_part_g.n_soft_faces > 0 and op_mesh_g.groups:
        basis_all = torch.block_diag(
            *(torch.as_tensor(g.gamma_hat, dtype=torch.float64, device=device) for g in op_mesh_g.groups)
        )
        v_wall_out = eval_w1_far_velocity_torch(
            w1_part_g, float(op_mesh_g.numerical_chord), wake_g, basis_all, mk_g["triangles"],
        )
        gamma_g = state_phys[op_mesh_g.ndof_mu:]
        v_w1_out = torch.einsum("fig,g->fi", v_wall_out, gamma_g)
        u_g = u_g + (v_w1_out - (v_w1_out * mk_g["normals"]).sum(-1, keepdim=True) * mk_g["normals"])
    if disks:
        u_g = u_g + geom.disk_vel[0]
        u_g = u_g - (u_g * geom.normals[0]).sum(-1, keepdim=True) * geom.normals[0]
    cp_g = 1.0 - (u_g * u_g).sum(dim=1)
    if disks:
        cp_g = cp_g + geom.disk_dcp0[0]

    cp_phys = cp_g / (beta * beta)
    u_e_phys = _gothert_velocity_to_physical(u_g, geom.normals[0], alpha_deg, m_val)
    a_g_rad = math.radians(alpha_g)
    u_inf_g = torch.tensor([math.cos(a_g_rad), 0.0, math.sin(a_g_rad)], dtype=torch.float64, device=device)
    mu_face_g = state_phys[dofs].mean(dim=1)
    x_g_ctr = geom.centers[0] * scale
    phi_raw = (mu_face_g - (x_g_ctr * u_inf_g).sum(dim=-1)) / (beta * beta * float(model.reference_chord))
    w_a = geom.areas[0]
    phi_phys = phi_raw - (phi_raw * w_a).sum() / w_a.sum().clamp_min(1e-12)

    outlet = PanelOutlet(
        cp=cp_phys.to(dtype=xyz.dtype).unsqueeze(0),
        u_e=u_e_phys.to(dtype=xyz.dtype).unsqueeze(0),
        phi=phi_phys.to(dtype=xyz.dtype).unsqueeze(0),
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
            component_id=geom.component_id[0] if geom.component_id is not None else None,
            symmetry_factor=sym_fac,
            te_top_face=seam_meta["te_top_face"],
            te_bot_face=seam_meta["te_bot_face"],
            te_pos_a=seam_meta["te_pos_a"].to(dtype=xyz.dtype),
            te_pos_b=seam_meta["te_pos_b"].to(dtype=xyz.dtype),
            disk_vel=geom.disk_vel.to(dtype=xyz.dtype) if disks else None,
            disk_dcp0=geom.disk_dcp0.to(dtype=xyz.dtype) if disks else None,
            te_comp_id=seam_meta["te_comp_id"],
            te_valid=seam_meta["te_valid"],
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
    max_nfev: int | None = None,
    assembly_device: str | None = None,
    solve_device: str | None = None,
    forward_state: dict | None = None,
    component_id: np.ndarray | torch.Tensor | None = None,
    solver_config: DPanelSolverConfig | None = None,
    operator_cache: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Compute exact frozen-wake DPanel geometry gradients ``d(CL, CDp, CMy)/dxyz``.

    Shares one forward factorization, one whitened assembly, one batched 3-RHS
    Cholesky solve, and one batched weak-doublet VJP sweep across (CL, CDp, CMy).
    Returns ``(loads [3], load_grad_xyz [3, V, 3], info)`` on CPU float64.
    """
    from ..p1_cst_gradient import batched_fixed_wake_state_vjp
    from .sensors import integrate_surface_loads

    if kutta != "pressure":
        raise ValueError("compute_exact_panel_load_gradients requires kutta='pressure'")
    scfg = solver_config if solver_config is not None else load_dpanel_solver_config()
    eff_max_nfev = scfg.adjoint.max_nfev if max_nfev is None else int(max_nfev)
    model = _coerce_multi_mesh(mesh)
    m_val, beta = validate_mach(mach)
    eff_solve_dev = _resolve_solve_device(assembly_device, solve_device) if (solve_device is not None or assembly_device is not None) else "cpu"
    work_dev = torch.device(eff_solve_dev)
    is_half_in = bool(
        getattr(model, "half_model", False)
        and model.n_half_vertices is not None
        and model.n_half_faces is not None
    )
    v_in = int(model.n_half_vertices) if is_half_in else len(model.xyz)
    f_cnt = int(model.n_half_faces) if is_half_in else len(model.faces)
    sym_fac = 2.0 if is_half_in else 1.0

    # 1. Forward solve with detached adjoint context (zero double graph)
    from ..p1_wake_collision_w1 import eval_w1_far_velocity_torch, get_w1_partition
    xyz_in = torch.tensor(model.xyz[:v_in], dtype=torch.float64, device=work_dev)
    if (forward_state or {}).get("disks"):
        # Powered disks carry actuator-disk transpiration/slipstream derivatives
        # handled by _FixedWakeImplicit inside differentiable_exact_panel_outlet.
        with torch.enable_grad():
            xyz_in.requires_grad_(True)
            geom, outlet, info = differentiable_exact_panel_outlet(
                model, xyz_in, alpha_deg, mach=m_val, wake_mode=wake_mode,
                max_nfev=eff_max_nfev, assembly_device=assembly_device,
                solve_device=eff_solve_dev, forward_state=forward_state,
                component_id=component_id, solver_config=scfg, operator_cache=operator_cache)
            loads = integrate_surface_loads(outlet.cp, torch.zeros_like(outlet.u_e), geom, alpha_deg)["loads"][0]
            reference = loads.new_tensor([forward_state[k] for k in ("CL", "CD_pressure", "CM_y")])
            if not torch.allclose(loads.detach(), reference, atol=1e-5, rtol=1e-4):
                raise ValueError("Powered gradient solve disagrees with forward airframe loads")
            gradients = torch.stack([torch.autograd.grad(loads[k], xyz_in, retain_graph=k < 2)[0]
                                     for k in range(3)])
        return loads.detach().cpu(), gradients.detach().cpu(), dict(info, disk_inflow="frozen")
    with torch.no_grad():
        _, _, info = differentiable_exact_panel_outlet(
            model,
            xyz_in,
            alpha_deg,
            mach=m_val,
            wake_mode=wake_mode,
            kutta="pressure",
            max_nfev=eff_max_nfev,
            assembly_device=assembly_device,
            solve_device=eff_solve_dev,
            forward_state=forward_state,
            component_id=component_id,
            solver_config=scfg,
            capture_adjoint_ctx=True,
            operator_cache=operator_cache,
        )
    adj_ctx = info.pop("_adjoint_ctx")
    model_g = adj_ctx["meta"]["wing"]
    state_phys_det = adj_ctx["state_phys"]

    # 2. Cheap O(F) explicit VJPs of loads(xyz_in, state_phys) w.r.t. (xyz_in, state_phys)
    scale = torch.tensor([1.0, beta, beta], dtype=torch.float64, device=work_dev)
    faces_out_np = model_g.faces[:f_cnt]
    faces = torch.as_tensor(faces_out_np, dtype=torch.long, device=work_dev)
    dofs = torch.as_tensor(model_g.dof_face[:f_cnt], dtype=torch.long, device=work_dev)
    nbr, nmask = face_neighbors_k3(faces_out_np, model.xyz[:v_in])
    comp_id = _resolve_mesh_component_id(model, f_cnt, nbr, nmask, component_id)

    with torch.enable_grad():
        xyz_leaf = xyz_in.detach().clone().requires_grad_(True)
        state_leaf = state_phys_det.detach().clone().requires_grad_(True)
        geom_l = surface_geometry_from_xyz(
            xyz_leaf,
            faces,
            neighbors=nbr.to(device=work_dev, dtype=torch.long),
            neighbor_mask=nmask.to(device=work_dev, dtype=torch.bool),
            ref_area=float(model.reference_area),
            ref_chord=float(model.reference_chord),
            ref_length=float(model.reference_chord),
            ref_point=tuple(float(v) for v in model.reference_point),
            component_id=comp_id.to(device=work_dev, dtype=torch.long),
            symmetry_factor=sym_fac,
        )
        from ..p1_velocity_recovery import get_mesh_velocity_fans, recover_smooth_half_velocity_torch
        mk_g = mesh_kernel(xyz_leaf * scale, faces, device=work_dev, dtype=torch.float64)
        fc_np, n_fans_val = get_mesh_velocity_fans(model_g)
        fc_t = torch.as_tensor(fc_np, dtype=torch.long, device=work_dev)
        u_g_raw = torch.einsum("fkj,fk->fj", mk_g["basis_gradients"], state_leaf[dofs])
        u_g = recover_smooth_half_velocity_torch(u_g_raw, mk_g["areas"], mk_g["normals"], fc_t, n_fans_val)
        w1_part_g = get_w1_partition(model_g)
        if w1_part_g is not None and w1_part_g.n_soft_faces > 0 and model_g.groups:
            if is_half_in:
                other_t_exp = torch.as_tensor(
                    np.flatnonzero(np.abs(model.xyz[:v_in, 1]) > 0.0),
                    dtype=torch.long,
                    device=work_dev,
                )
                mir_vec_exp = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64, device=work_dev)
                xyz_full_exp = torch.cat((xyz_leaf, xyz_leaf[other_t_exp] * mir_vec_exp), dim=0)
            else:
                xyz_full_exp = xyz_leaf
            wake_g_exp = wall_coordinates(model_g, xyz_full_exp * scale)
            basis_all = torch.block_diag(
                *(torch.as_tensor(g.gamma_hat, dtype=torch.float64, device=work_dev) for g in model_g.groups)
            )
            asm_dev_exp = work_dev if assembly_device is None else torch.device(assembly_device)
            v_wall_out = eval_w1_far_velocity_torch(
                w1_part_g,
                float(model_g.numerical_chord),
                wake_g_exp.to(device=asm_dev_exp),
                basis_all.to(device=asm_dev_exp),
                mk_g["triangles"].to(device=asm_dev_exp),
                checkpoint_blocks=False,
            )
            if v_wall_out is not None:
                v_wall_out = v_wall_out.to(device=work_dev)
                gamma_g = state_leaf[model_g.ndof_mu:]
                v_w1_out = torch.einsum("fig,g->fi", v_wall_out, gamma_g)
                u_g = u_g + (v_w1_out - (v_w1_out * mk_g["normals"]).sum(-1, keepdim=True) * mk_g["normals"])
        cp_phys = (1.0 - (u_g * u_g).sum(dim=1)) / (beta * beta)
        u_e_phys = _gothert_velocity_to_physical(u_g, geom_l.normals[0], alpha_deg, m_val)
        loads = integrate_surface_loads(cp_phys.unsqueeze(0), torch.zeros_like(u_e_phys).unsqueeze(0), geom_l, alpha_deg)["loads"][0]
        exp_grads, state_seeds = [], []
        for k in range(3):
            gx_k, gs_k = torch.autograd.grad(loads[k], (xyz_leaf, state_leaf), retain_graph=(k < 2), allow_unused=True)
            exp_grads.append(torch.zeros_like(xyz_leaf) if gx_k is None else gx_k.detach())
            state_seeds.append(torch.zeros_like(state_leaf) if gs_k is None else gs_k.detach())
        exp_grads_t = torch.stack(exp_grads, dim=0)
        state_seeds_t = torch.stack(state_seeds, dim=0)

    # 3. Single batched 3-RHS frozen-wake adjoint sweep
    d_full_g, d_wake_g = batched_fixed_wake_state_vjp(adj_ctx, state_seeds_t, include_wake_grad=bool(model_g.groups))

    # 4. Pull back (xyz_full_g, wake_g(xyz_full_g)) -> xyz_in (handling half-model mirror + Gothert scaling)
    other_np = (
        np.flatnonzero(np.abs(model.xyz[:v_in, 1]) > 0.0)
        if is_half_in
        else None
    )
    with torch.enable_grad():
        xyz_in_pb = xyz_in.detach().clone().requires_grad_(True)
        if is_half_in:
            other_t = torch.as_tensor(other_np, dtype=torch.long, device=work_dev)
            mir_vec = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64, device=work_dev)
            xyz_full_pb = torch.cat((xyz_in_pb, xyz_in_pb[other_t] * mir_vec), dim=0)
        else:
            xyz_full_pb = xyz_in_pb
        xyz_full_g_pb = xyz_full_pb * scale
        if d_wake_g is not None and model_g.groups:
            wake_pb = wall_coordinates(model_g, xyz_full_g_pb)
            adj_grads = []
            for k in range(3):
                (g_k,) = torch.autograd.grad(
                    (xyz_full_g_pb, wake_pb),
                    xyz_in_pb,
                    grad_outputs=(d_full_g[k], d_wake_g[k]),
                    retain_graph=(k < 2),
                )
                adj_grads.append(g_k.detach())
        else:
            adj_grads = []
            for k in range(3):
                (g_k,) = torch.autograd.grad(
                    xyz_full_g_pb, xyz_in_pb, grad_outputs=d_full_g[k], retain_graph=(k < 2)
                )
                adj_grads.append(g_k.detach())
        total_grads = exp_grads_t + torch.stack(adj_grads, dim=0)
    return loads.detach().cpu(), total_grads.detach().cpu(), info
