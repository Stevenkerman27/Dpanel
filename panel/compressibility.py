"""Subsonic compressibility transformation (3D Gothert / Prandtl-Glauert rule).

Maps a 3D subsonic potential-flow problem at Mach number M in [0, 0.7]
(beta = sqrt(1 - M^2)) to an equivalent incompressible Laplace problem:

    (x', y', z') = (x, beta * y, beta * z)
    tan(alpha')  = beta * tan(alpha)
    S_ref'       = beta * S_ref

The incompressible P1 Galerkin solution (Cp', Gamma') on the transformed mesh
maps back to physical compressible flow via:

    Cp(x, y, z)  = Cp'(x', y', z') / beta^2
    Gamma(y)     = Gamma'(beta * y) / beta^2

Integrating physical Cp on the physical mesh preserves:
  - exact 2D Prandtl-Glauert scaling CL = 2*pi*alpha / beta as AR -> inf,
  - exact 3D Gothert / Helmbold finite-wing scaling CL = 2*pi*alpha / (beta + 2/AR),
  - exact Trefftz induced drag CDi = CDi' / beta^3 and invariant span efficiency e = e',
  - exact identity with the incompressible solver at M = 0.
"""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

MAX_SUBSONIC_MACH = 0.7
GAMMA_AIR = 1.4


def static_pressure_ratio(cp, mach, *, gamma: float = GAMMA_AIR):
    """Unmodified p/p_inf from Cp. Accepts scalars, NumPy arrays or tensors."""
    return 1.0 + (0.5 * gamma) * (mach * mach) * cp


def validate_mach(mach: float = 0.0, *, max_mach: float = MAX_SUBSONIC_MACH) -> tuple[float, float]:
    """Validate a subsonic Mach number and return (mach, beta = sqrt(1 - mach^2))."""
    m = float(mach)
    if not math.isfinite(m) or m < 0.0 or m > float(max_mach):
        raise ValueError(
            f"mach must be finite and in [0.0, {max_mach:g}] for subsonic Gothert/Prandtl-Glauert scaling; got {mach!r}"
        )
    return m, math.sqrt(1.0 - m * m)


def gothert_alpha_deg(alpha_deg: float, mach: float) -> float:
    """Equivalent incompressible incidence alpha' = atan(beta * tan(alpha)) in degrees."""
    m, beta = validate_mach(mach)
    a = float(alpha_deg)
    if m == 0.0:
        return a
    return math.degrees(math.atan(beta * math.tan(math.radians(a))))


def gothert_transform_mesh(mesh, mach: float):
    """Return the Gothert-transformed MultiLiftingMesh (x, beta*y, beta*z) for subsonic Mach."""
    m, beta = validate_mach(mach)
    if m == 0.0:
        return mesh
    scale = np.array([1.0, beta, beta], dtype=float)
    groups = []
    for g in mesh.groups:
        groups.append(
            replace(
                g,
                wake_xyz=np.asarray(g.wake_xyz, float) * scale,
                te_xyz=np.asarray(g.te_xyz, float) * scale,
                te_pair_y=np.asarray(g.te_pair_y, float) * beta,
                gamma_y=np.asarray(g.gamma_y, float) * beta,
                material_station=(
                    None if g.material_station is None
                    else np.asarray(g.material_station, float) * beta
                ),
            )
        )
    ref_pt = tuple(float(v * f) for v, f in zip(mesh.reference_point, scale))
    return replace(
        mesh,
        xyz=np.asarray(mesh.xyz, float) * scale,
        groups=tuple(groups),
        reference_area=float(mesh.reference_area) * beta,
        reference_point=ref_pt,
    )


def _attach_trefftz_cuts(physical_mesh, group_results: list[dict]) -> list[dict]:
    """Attach physical 2D Trefftz-plane (y, z) shed-vorticity segments to each group row."""
    from .trefftz_energy_exact import extract_group_trefftz_cut

    phys_groups = {g.name: g for g in getattr(physical_mesh, "groups", ())}
    out = []
    for row in group_results:
        updated = dict(row)
        pg = phys_groups.get(row.get("name"))
        if pg is not None and "gamma" in row:
            cut = extract_group_trefftz_cut(pg, row["gamma"])
            if cut is not None:
                updated.update(cut)
        out.append(updated)
    return out


def _compute_trefftz_cdi_from_groups(group_results: list[dict], reference_area: float) -> float | None:
    """Evaluate exact multi-sheet Trefftz induced drag CDi from attached group cuts."""
    from .trefftz_energy_exact import exact_trefftz_multi_sheet

    if not group_results:
        return 0.0
    cuts = [row for row in group_results if "trefftz_p0" in row and row["trefftz_p0"]]
    if not cuts:
        return 0.0
    try:
        res = exact_trefftz_multi_sheet(cuts, U=1.0, density=1.0, reference_area=float(reference_area))
        return float(res["CDi_ideal"])
    except ValueError:
        return None


def apply_gothert_loads(physical_mesh, state: dict, mach: float, alpha_deg: float) -> dict:
    """Map an incompressible Gothert-space solution back to physical compressible loads.

    Idempotent when called on a state that has already been transformed to the
    same physical ``(mach, alpha_deg)``.
    """
    m, beta = validate_mach(mach)
    sref_phys = float(physical_mesh.reference_area)
    if (m > 0.0
            and state.get("compressibility") == "gothert_prandtl_glauert"
            and abs(float(state.get("mach", -1.0)) - m) <= 1e-12
            and abs(float(state.get("alpha_deg", float("nan"))) - float(alpha_deg)) <= 1e-12):
        out_idem = dict(state)
        if out_idem.get("group_results") and not all("trefftz_p0" in g for g in out_idem["group_results"]):
            out_idem["group_results"] = _attach_trefftz_cuts(physical_mesh, out_idem["group_results"])
        if out_idem.get("CDi") is None or not np.isfinite(float(out_idem.get("CDi", float("nan")))):
            cdi_val = _compute_trefftz_cdi_from_groups(out_idem.get("group_results", []), sref_phys)
            if cdi_val is not None:
                out_idem["CDi"] = cdi_val
        return out_idem
    out = dict(state)
    out["mach"] = m
    out["beta"] = beta
    out["compressibility"] = "incompressible" if m == 0.0 else "gothert_prandtl_glauert"
    if m == 0.0:
        if out.get("group_results"):
            out["group_results"] = _attach_trefftz_cuts(physical_mesh, out["group_results"])
        cdi_val = _compute_trefftz_cdi_from_groups(out.get("group_results", []), sref_phys)
        if cdi_val is not None:
            out["CDi"] = cdi_val
        return out

    from .p1_lifting_g2 import _mesh

    inv_beta2 = 1.0 / (beta * beta)
    cp_phys = np.asarray(state["cp"], float) * inv_beta2
    gamma_phys = np.asarray(state["gamma"], float) * inv_beta2
    ms = _mesh(physical_mesh)
    alpha = math.radians(float(alpha_deg))
    U = np.array([math.cos(alpha), 0.0, math.sin(alpha)], dtype=float)
    lift = np.array([-math.sin(alpha), 0.0, math.cos(alpha)], dtype=float)
    face_forces = -(cp_phys * ms.areas)[:, None] * ms.normals
    net = face_forces.sum(axis=0)
    ref_pt = np.asarray(physical_mesh.reference_point, float)
    moment = np.cross(ms.centers - ref_pt, face_forces).sum(axis=0)
    sref = float(physical_mesh.reference_area)
    cref = float(physical_mesh.reference_chord)

    phys_groups = {g.name: g for g in physical_mesh.groups}
    new_groups = []
    for row in state.get("group_results", []):
        pg = phys_groups[row["name"]]
        g_vals = np.asarray(row["gamma"], float) * inv_beta2
        y_phys = np.asarray(pg.gamma_y, float)
        full_g = np.concatenate((g_vals, g_vals[:1])) if len(g_vals) == len(y_phys) - 1 else np.concatenate(([0.0], g_vals, [0.0]))
        g_int = float(np.trapezoid(full_g, y_phys))
        g_force = face_forces[pg.face_ids].sum(axis=0)
        intensity = float(np.max(np.abs(g_vals))) / float(pg.chord) if g_vals.size else 0.0
        updated = dict(row)
        updated.update(
            peak_gamma_over_Uc=intensity,
            CL_pressure=(None if pg.shared_wall else float(g_force @ lift / sref)),
            CL_gamma=2.0 * g_int / sref,
            gamma=g_vals.tolist(),
            gamma_y=y_phys.tolist(),
            Gamma_integral=g_int,
        )
        new_groups.append(updated)

    lift_area = 2.0 * sum(item["Gamma_integral"] for item in new_groups)
    attached_groups = _attach_trefftz_cuts(physical_mesh, new_groups)
    cdi_val = _compute_trefftz_cdi_from_groups(attached_groups, sref)
    out.update(
        alpha_deg=float(alpha_deg),
        gothert_alpha_deg=float(state["alpha_deg"]),
        CL=float(net @ lift / sref),
        CL_gamma=lift_area / sref,
        lift_area=lift_area,
        CD_pressure=float(net @ U / sref),
        CM_y=float(moment[1] / (sref * cref)),
        force=net.tolist(),
        cp=cp_phys,
        gamma=gamma_phys,
        group_results=attached_groups,
    )
    if cdi_val is not None:
        out["CDi"] = cdi_val
    return out


def fixed_wake_drag_guidance(*, panels: int | None = None, tier: str | None = None) -> dict:
    """Standard engineering guidance for fixed-wake drag interpretation."""
    coarse = (tier == "screen") or (panels is not None and int(panels) < 800)
    summary = "固定尾迹诱导阻力请以 Trefftz CDi 为准；压力阻力 CD_pressure 需在 design/check 档位参考。"
    detail = (
        "当前网格偏粗（screen / <800 面），表面压力积分阻力 CD_pressure 含明显离散误差，请以 Trefftz CDi 评估诱导阻力。"
        if coarse else
        "固定尾迹诱导阻力以 Trefftz CDi 为主口径；当前网格达到工程参考档位，CD_pressure 可作近场压力阻力校核。"
    )
    return dict(
        primary_induced_drag="CDi",
        cd_pressure_recommended_tiers=["design", "check"],
        mesh_coarse_warning=bool(coarse),
        summary=summary,
        detail=detail,
    )
