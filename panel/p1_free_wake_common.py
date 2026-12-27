"""Shared outer-loop utilities for P1 steady free-wake solvers (sheet and filament).

Consolidates Type-II Anderson acceleration, L1 engineering convergence & L2
balance diagnostics, static operator cache reuse, and two-way actuator-disk
inflow updates so `p1_steady_free_wake` and `p1_filament_free_wake` stay in
strict parity.
"""
from __future__ import annotations

import numpy as np


class Anderson:
    """Type II on the relaxed map, with scale-relative ridge regularization."""

    def __init__(self, m):
        self.m = m
        self.history = []

    def mix(self, x, y):
        if not self.m:
            return None
        y_flat = y.ravel()
        r_last = (y - x).ravel()
        self.history.append((y_flat, r_last))
        self.history = self.history[-(self.m + 1):]
        if len(self.history) < 2:
            return None
        dy, dr = np.diff(np.array(self.history), axis=0).transpose(1, 2, 0)
        gram = dr.T @ dr
        r_norm2 = float(r_last @ r_last)
        ridge = (
            max(float(np.trace(gram)) * 1e-12, 1e-30)
            if len(gram) == 1
            else max(float(np.trace(gram)) * 1e-8, r_norm2 * 1e-6, 1e-30)
        )
        coef = np.linalg.solve(gram + ridge * np.eye(len(gram)), dr.T @ r_last)
        x_aa = y - (dy @ coef).reshape(y.shape)
        plain_step = float(np.sqrt(r_norm2))
        if plain_step > 0.0:
            aa_step = float(np.linalg.norm((x_aa - x).ravel()))
            if not np.isfinite(aa_step) or aa_step < 0.15 * plain_step or aa_step > 25.0 * plain_step:
                self.history = [(y_flat, r_last)]
                return None
        return x_aa

    def propose(self, mesh, targets, mirror=None):
        current = np.vstack([g.wake_xyz for g in mesh.groups])
        plain = np.vstack(list(targets.values()))
        if mirror is not None:
            plain = 0.5 * (plain + plain[mirror] * [1.0, -1.0, 1.0])
        mixed = self.mix(current, plain)

        def split(values):
            return dict(zip(targets, np.split(values, np.cumsum([len(t) for t in targets.values()])[:-1])))

        return split(plain), None if mixed is None else split(mixed)


def aggregate_balance_diagnostics(wakes: dict, cl: float) -> dict:
    """Area-weighted and load-normalized wake balance metrics (L2 diagnostic only)."""
    sheets = list(wakes.values())
    if not sheets:
        return dict(
            area_normal_slip_rms=0.0,
            area_cp_jump_rms=0.0,
            area_mean_abs_slip=0.0,
            area_mean_abs_jump=0.0,
            max_group_normal_slip_rms=0.0,
            max_group_cp_jump_rms=0.0,
            load_scale=max(1.0, abs(float(cl))),
            normalized_slip_rms=0.0,
            normalized_cp_jump_rms=0.0,
        )
    weights = np.array([max(float(w["area"]), 0.0) for w in sheets], dtype=float)
    total_area = float(weights.sum())
    if total_area <= 0.0:
        weights = np.ones(len(sheets), dtype=float)
    area_slip = float(np.sqrt(np.average([float(w["area_normal_slip_rms"]) ** 2 for w in sheets], weights=weights)))
    area_jump = float(np.sqrt(np.average([float(w["area_cp_jump_rms"]) ** 2 for w in sheets], weights=weights)))
    abs_slip = float(np.average([float(w["area_mean_abs_slip"]) for w in sheets], weights=weights))
    abs_jump = float(np.average([float(w["area_mean_abs_jump"]) for w in sheets], weights=weights))
    load_scale = max(1.0, abs(float(cl)))
    return dict(
        area_normal_slip_rms=area_slip,
        area_cp_jump_rms=area_jump,
        area_mean_abs_slip=abs_slip,
        area_mean_abs_jump=abs_jump,
        max_group_normal_slip_rms=max(float(w["normal_slip_rms"]) for w in sheets),
        max_group_cp_jump_rms=max(float(w["wake_cp_jump_rms"]) for w in sheets),
        load_scale=load_scale,
        normalized_slip_rms=area_slip / load_scale,
        normalized_cp_jump_rms=area_jump / load_scale,
    )


def load_window_span(history: list[dict], window: int) -> dict:
    """Peak-to-peak load variation over the most recent `window` states."""
    count = len(history)
    if count < window:
        return dict(window=window, count=count, ready=False, CL=None, CD_pressure=None, CM_y=None)
    recent = history[-window:]
    return dict(
        window=window,
        count=count,
        ready=True,
        CL=float(np.ptp([h["CL"] for h in recent])),
        CD_pressure=float(np.ptp([h["CD_pressure"] for h in recent])),
        CM_y=float(np.ptp([h["CM_y"] for h in recent])),
    )


def prepare_static_operators(wall_mesh, static_operators, *, galerkin_order, assembly_device, symmetry=None):
    """Assemble or reuse static wall Galerkin operators without leaking prior alpha warm-start."""
    from .p1_galerkin_wall import assemble_galerkin_multi

    if static_operators is not None:
        ops = assemble_galerkin_multi(
            wall_mesh,
            order=static_operators["order"],
            target_face_batch=static_operators["target_face_batch"],
            static=static_operators,
            assembly_device=static_operators.get("assembly_device", "cpu"),
        )
        ops["_material_wall_cache"] = {
            k: (v[:6] + (None,) if len(v) == 7 else v)
            for k, v in static_operators.get("_material_wall_cache", {}).items()
        }
        return ops
    kwargs = dict(order=galerkin_order, assembly_device=assembly_device)
    if symmetry is not None:
        kwargs["symmetry"] = symmetry
    ops = assemble_galerkin_multi(wall_mesh, **kwargs)
    ops["_material_wall_cache"] = {}
    return ops


def init_two_way_disks(disks, wall_mesh_kernel, alpha_deg, symmetry, solve_device):
    """Initialize two-way actuator-disk inflow state for a free-wake loop."""
    from .actuator_disk import coerce_disks, expand_disks

    disk_tuple = coerce_disks(disks)
    use_two_way = bool(disk_tuple) and any(d.coupling == "two_way" for d in disk_tuple)
    ctx = dict(
        disks=disk_tuple,
        use_two_way=use_two_way,
        inflows=None,
        coupling_res=0.0,
        U_disk_t=None,
        wall_triangles_t=None,
        wall_normals_t=None,
    )
    if use_two_way:
        import torch

        theta_d = np.deg2rad(float(alpha_deg))
        U_disk_t = torch.tensor(
            [np.cos(theta_d), 0.0, np.sin(theta_d)],
            dtype=torch.float64,
            device=solve_device,
        )
        ctx["U_disk_t"] = U_disk_t
        ctx["inflows"] = [U_disk_t.clone() for _ in expand_disks(disk_tuple, symmetry=bool(symmetry))]
        ctx["wall_triangles_t"] = torch.as_tensor(wall_mesh_kernel.triangles, dtype=torch.float64, device=solve_device)
        ctx["wall_normals_t"] = torch.as_tensor(wall_mesh_kernel.normals, dtype=torch.float64, device=solve_device)
    return ctx


def step_two_way_disks(current, disk_ctx, state, symmetry, solve_device):
    """Under-relax two-way actuator-disk inflows after an inner wall/wake solve."""
    if not disk_ctx["use_two_way"]:
        return
    import torch
    from .actuator_disk import compute_two_way_inflows, disk_wall_field

    with torch.no_grad():
        v_w, _ = disk_wall_field(
            disk_ctx["disks"],
            disk_ctx["wall_triangles_t"],
            disk_ctx["U_disk_t"],
            symmetry=bool(symmetry),
            inflows=disk_ctx["inflows"],
        )
        sig_w = (v_w * disk_ctx["wall_normals_t"]).sum(dim=1)
    prop_in = compute_two_way_inflows(
        current,
        disk_ctx["disks"],
        state["mu"],
        state["gamma"],
        disk_ctx["U_disk_t"],
        symmetry=bool(symmetry),
        current_inflows=disk_ctx["inflows"],
        sigma_disk=sig_w,
        device=solve_device,
    )
    diffs = [float(torch.linalg.vector_norm(n - o).detach()) for n, o in zip(prop_in, disk_ctx["inflows"])]
    disk_ctx["coupling_res"] = max(diffs) if diffs else 0.0
    disk_ctx["inflows"] = [0.3 * o + 0.7 * n for o, n in zip(disk_ctx["inflows"], prop_in)]


def contact_audit_status(
    contacts: dict | None, *, reason: str | None = None
) -> tuple[str, bool]:
    """Classify a wake geometry/contact audit into ('unchecked'|'passed'|'failed', ok).

    A missing or empty contact dictionary means no contact audit was executed
    for the current state and MUST NOT be treated as passed.
    """
    if not isinstance(contacts, dict) or not contacts:
        return "unchecked", False
    if reason is not None or contacts.get("pre_existing") or contacts.get("violations_count"):
        return "failed", False
    return "passed", True


def evaluate_l1_checks(
    history: list[dict],
    state: dict,
    map_rms: float,
    *,
    geometry_tol: float,
    load_cl_tol: float,
    load_cd_tol: float,
    load_cm_tol: float,
    load_window: int,
    not_collapsed: bool,
    mobile_ok: bool | None = None,
    contacts_audit: dict | None = None,
    contacts_reason: str | None = None,
) -> tuple[dict, dict]:
    """Compute L1 engineering convergence checks and sliding load-window span."""
    iteration = len(history) - 1
    prev_record = history[-2] if iteration > 0 else {}
    if contacts_audit is not None:
        _, current_contacts_ok = contact_audit_status(contacts_audit, reason=contacts_reason)
    else:
        _, current_contacts_ok = contact_audit_status(
            prev_record.get("geometry_contacts"),
            reason=prev_record.get("geometry_reason"),
        )
    inner_ok = all(r["wake_activity"] != "unresolved" for r in state["group_results"]) and bool(
        np.isfinite([state["CL"], state["CD_pressure"], state["CM_y"]]).all()
    )
    map_ok = map_rms < geometry_tol
    step_ok = iteration > 0 and prev_record["step_rms"] < geometry_tol
    span = load_window_span(history, load_window)
    loads_ok = bool(
        span["ready"]
        and span["CL"] < load_cl_tol
        and span["CD_pressure"] < load_cd_tol
        and span["CM_y"] < load_cm_tol
    )
    checks = dict(
        inner=inner_ok,
        map=map_ok,
        step=step_ok,
        loads=loads_ok,
    )
    if mobile_ok is not None:
        checks["mobile"] = mobile_ok
    checks["contacts"] = current_contacts_ok
    checks["not_collapsed"] = not_collapsed
    return checks, span


def engineering_tolerances_dict(
    *,
    geometry_tol: float,
    load_cl_tol: float,
    load_cd_tol: float,
    load_cm_tol: float,
    load_window: int,
    min_backtrack_factor: float,
) -> dict:
    return dict(
        geometry_tol=geometry_tol,
        load_cl_tol=load_cl_tol,
        load_cd_tol=load_cd_tol,
        load_cm_tol=load_cm_tol,
        load_window=load_window,
        min_backtrack_factor=min_backtrack_factor,
    )
