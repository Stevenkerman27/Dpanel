#!/usr/bin/env python3
"""Generate visual & quantitative audit figures for the 5-deg wake refinement and A04 Prop-On vs Prop-Off pilot.

Outputs (written into --out-dir):
  1. wake5deg_mesh_comparison.png        (2x2 comparison: D01 old vs new 5-deg wake, A04 unblown & prop-cut meshes)
  2. A04_propon_vs_propoff_aero_audit.png (2x2 physics audit: 2D slipstream, surface dCp, chordwise Cp vs DPanel, load table)
  3. A04_propon_pilot_summary.json       (structured numerical summary)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.image import imread
import numpy as np
from scipy.interpolate import LinearNDInterpolator

SA_DIR = Path(__file__).resolve().parent
REPO_ROOT = SA_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SA_DIR) not in sys.path:
    sys.path.insert(0, str(SA_DIR))

import ingest_to_dpanel  # noqa: E402

DEFAULT_PILOT_DIR = SA_DIR / "pilot_propon"


def _load_slipstream_csv(csv_path: Path) -> dict[str, np.ndarray]:
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append([
                float(row["x"]), float(row["y"]), float(row["z"]),
                float(row["Vx"]), float(row["Vy"]), float(row["Vz"]),
                float(row["Mach"]), float(row["Cp"]), float(row["CpTotal"]),
            ])
    arr = np.asarray(rows, dtype=np.float64)
    return {
        "x": arr[:, 0], "y": arr[:, 1], "z": arr[:, 2],
        "Vx": arr[:, 3], "Vy": arr[:, 4], "Vz": arr[:, 5],
        "Mach": arr[:, 6], "Cp": arr[:, 7], "CpTotal": arr[:, 8],
    }


def _make_mesh_comparison_fig(
    *,
    d01_old_png: Path,
    d01_new_png: Path,
    a04_wing_png: Path,
    a04_prop_png: Path,
    d01_old_audit: dict[str, Any],
    d01_new_audit: dict[str, Any],
    a04_audit: dict[str, Any],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.2), dpi=160, facecolor="white")
    panels = [
        (
            axes[0, 0],
            d01_old_png,
            f"(a) D01 Previous Wake (bug: 0.17 deg, coarse ~10.8% c)\n"
            f"cells = {d01_old_audit.get('volume_cell_count', 0):,}, wake_size = ~0.031 m",
        ),
        (
            axes[0, 1],
            d01_new_png,
            f"(b) D01 Fixed 5.0 deg Tightened Wake\n"
            f"cells = {d01_new_audit.get('volume_cell_count', 0):,}, "
            f"wake_size = {d01_new_audit.get('wake_size_m', 0):.4f} m ({100*d01_new_audit.get('wake_size_m', 0)/0.2839:.1f}% c)",
        ),
        (
            axes[1, 0],
            a04_wing_png,
            f"(c) A04 Unblown Spanwise Section (y = 0.18 extent, 5.0 deg wake)\n"
            f"cells = {a04_audit.get('volume_cell_count', 0):,}, "
            f"wake_size = {a04_audit.get('wake_size_m', 0):.4f} m ({100*a04_audit.get('wake_size_m', 0)/0.2179:.1f}% c)",
        ),
        (
            axes[1, 1],
            a04_prop_png,
            f"(d) A04 Inboard Tractor Prop Cut (y = 0.368 m, disk cyl + 5.0 deg cone)\n"
            f"D = 0.270 m, base = {a04_audit.get('base_size_m', 0):.4f} m, "
            f"layers = {a04_audit.get('prism_layers', 0)} (y+ ~ 1.0)",
        ),
    ]
    for ax, img_p, title in panels:
        if img_p.is_file():
            ax.imshow(imread(str(img_p)))
        else:
            ax.text(0.5, 0.5, f"Missing:\n{img_p.name}", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=10.0, fontweight="bold", pad=6)
        ax.axis("off")
    fig.suptitle(
        "STAR-CCM+ 2602 Wake Refinement Verification (spreadAngle deg-unit bug fixed + tightened wake) & A04 Counter-Rotating Prop Mesh",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.92, bottom=0.015, wspace=0.03, hspace=0.11)
    fig.savefig(out_png, dpi=160, facecolor="white")
    plt.close(fig)


def _reconcile_vdm_propulsion(
    loads_doc: dict[str, Any],
    case_meta: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Reconcile legacy VirtualDiskForce/MomentReport outputs saved in disk-local CSys.

    Without ``rep.setCoordinateSystem(labCsys)``, STAR-CCM+ reports VDM forces/moments in
    ``Virtual Disk-CSys`` where ``+Z_local`` equals ``DiskNormal`` (``+n_thrust``).
    Detect that signature explicitly and project axial thrust/torque into Lab coordinates.
    """
    prop_info = loads_doc.get("propulsion")
    if not isinstance(prop_info, dict) or not prop_info.get("prop_active"):
        return loads_doc, False
    if prop_info.get("report_csys_reconciled") == "disk_local_z_to_lab":
        return loads_doc, False

    spec_list = case_meta.get("prop_disks") or []
    spec_by_name = {str(s["name"]): s for s in spec_list}
    disks = prop_info.get("disks") or []
    if not disks or not spec_list:
        return loads_doc, False

    needs_fix = False
    for idx, dk in enumerate(disks):
        spec = spec_by_name.get(str(dk.get("name"))) or (spec_list[idx] if idx < len(spec_list) else None)
        if spec is None:
            continue
        f_raw = [float(v) for v in dk.get("action_force_xyz_n", [0.0, 0.0, 0.0])]
        n_th = np.asarray(spec["n_thrust"], dtype=np.float64)
        n_th = n_th / max(float(np.linalg.norm(n_th)), 1e-12)
        t_tgt = float(spec["target_thrust_half_n"])
        if t_tgt <= 0.0:
            continue
        dot_lab = abs(float(np.dot(f_raw, n_th)))
        if (
            dot_lab < 0.35 * t_tgt
            and abs(abs(f_raw[2]) - t_tgt) / max(t_tgt, 1e-6) < 0.08
            and math.hypot(f_raw[0], f_raw[1]) < 0.08 * max(abs(f_raw[2]), 1e-6)
        ):
            needs_fix = True
            break

    if not needs_fix:
        return loads_doc, False

    sym = float(case_meta.get("symmetry_factor", 2.0))
    q_inf = float(case_meta["q_inf_Pa"])
    s_ref = float(case_meta["ref_area"])
    c_ref = float(case_meta["ref_chord"])
    x_ref, _y_ref, z_ref = [float(v) for v in case_meta["ref_point"]]
    alpha_rad = math.radians(float(case_meta["alpha_deg"]))
    cos_a, sin_a = math.cos(alpha_rad), math.sin(alpha_rad)

    total_tx = 0.0
    total_ty = 0.0
    total_tz = 0.0
    total_my = 0.0
    total_tgt_full = 0.0
    new_disks = []
    for idx, dk in enumerate(disks):
        dk_out = dict(dk)
        spec = spec_by_name.get(str(dk.get("name"))) or spec_list[idx]
        f_raw = [float(v) for v in dk_out["action_force_xyz_n"]]
        m_raw = [float(v) for v in dk_out["action_moment_xyz_nm"]]
        n_th = np.asarray(spec["n_thrust"], dtype=np.float64)
        n_th = n_th / max(float(np.linalg.norm(n_th)), 1e-12)
        t_tgt = float(spec["target_thrust_half_n"])
        q_tgt = float(spec["target_torque_half_nm"])
        hub = [float(v) for v in spec["hub_xyz"]]

        realized_t = abs(f_raw[2])
        realized_q = abs(m_raw[2])
        t_rel_err = abs(realized_t - t_tgt) / max(t_tgt, 1e-3)
        q_rel_err = abs(realized_q - q_tgt) / max(q_tgt, 1e-3)
        lab_f = [realized_t * float(v) for v in n_th]

        dk_out["raw_disk_local_force_xyz_n"] = f_raw
        dk_out["raw_disk_local_moment_xyz_nm"] = m_raw
        dk_out["realized_thrust_half_n"] = realized_t
        dk_out["realized_torque_half_nm"] = realized_q
        dk_out["target_torque_half_nm"] = q_tgt
        dk_out["thrust_rel_err"] = t_rel_err
        dk_out["torque_rel_err"] = q_rel_err
        dk_out["lab_thrust_force_xyz_n"] = lab_f
        new_disks.append(dk_out)

        total_tx += lab_f[0]
        total_ty += lab_f[1]
        total_tz += lab_f[2]
        total_my += (hub[2] - z_ref) * lab_f[0] - (hub[0] - x_ref) * lab_f[2]
        total_tgt_full += t_tgt * sym

    q_s = max(q_inf * s_ref, 1e-12)
    ct_prop_full = sym * math.sqrt(total_tx * total_tx + total_ty * total_ty + total_tz * total_tz) / q_s
    cl_prop_full = sym * (-total_tx * sin_a + total_tz * cos_a) / q_s
    cd_prop_full = sym * (total_tx * cos_a + total_tz * sin_a) / q_s
    cmy_prop_full = sym * total_my / max(q_s * c_ref, 1e-12)

    loads = loads_doc["loads"]
    new_prop = dict(prop_info)
    new_prop["report_csys_reconciled"] = "disk_local_z_to_lab"
    new_prop["disks"] = new_disks
    new_prop["target_thrust_full_n"] = total_tgt_full
    new_prop["CT_prop_full"] = ct_prop_full
    new_prop["CL_net_total"] = float(loads["CL"]) + cl_prop_full
    new_prop["CD_net_total"] = float(loads["CD"]) + cd_prop_full
    new_prop["CMy_net_total"] = float(loads["CM_y"]) + cmy_prop_full

    new_doc = dict(loads_doc)
    new_doc["propulsion"] = new_prop
    return new_doc, True


def _eval_dpanel_conway_pair(
    npz_path: Path,
    case_meta: dict[str, Any],
    dpanel_disks: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Run white-box DPanel P1 fixed-wake (M=0, Prop-Off & Conway Prop-On) sharing one Galerkin operator."""
    import torch
    from panel.actuator_disk import ActuatorDisk
    from panel.neural import build_panel_mesh, extract_panel_outlet_from_state
    from panel.p1_galerkin_wall import assemble_galerkin_multi
    from panel.p1_lifting_g2 import solve_multi

    with np.load(npz_path, allow_pickle=False) as d:
        xyz = np.asarray(d["xyz"], dtype=np.float64)
        faces = np.asarray(d["faces"], dtype=np.int64)
        comp_id = np.asarray(d["face_component_id"], dtype=np.int64) if "face_component_id" in d else None

    alpha_deg = float(case_meta["alpha_deg"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pmesh = build_panel_mesh(
        xyz,
        faces,
        ref_area=float(case_meta["ref_area"]),
        ref_chord=float(case_meta["ref_chord"]),
        ref_point=tuple(float(v) for v in case_meta["ref_point"]),
        symmetry=True,
        component_id=comp_id,
    )
    ops = assemble_galerkin_multi(pmesh, order=3, assembly_device=dev, symmetry=True)
    r_off = solve_multi(pmesh, alpha_deg, operators=ops, symmetry=True, mach=0.0, disks=())
    disks = tuple(ActuatorDisk.from_dict(dk) for dk in dpanel_disks)
    r_on = solve_multi(pmesh, alpha_deg, operators=ops, symmetry=True, mach=0.0, disks=disks)

    g_off, out_off = extract_panel_outlet_from_state(pmesh, r_off, alpha_deg=alpha_deg, mach=0.0)
    _g_on, out_on = extract_panel_outlet_from_state(pmesh, r_on, alpha_deg=alpha_deg, mach=0.0)
    centers = g_off.centers[0].detach().cpu().numpy()
    cp_off = out_off.cp[0].detach().cpu().numpy()
    cp_on = out_on.cp[0].detach().cpu().numpy()
    return centers, cp_off, cp_on, float(r_off["CL"]), float(r_on["CL"])


def _extract_wing_strip_cp(
    centers: np.ndarray,
    cp: np.ndarray,
    y_target: float,
    half_band: float,
    x_min: float,
    x_max: float,
    z_min: float,
    z_max: float,
    *,
    x_bounds: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float] | None]:
    m = (
        (np.abs(centers[:, 1] - y_target) <= half_band)
        & (centers[:, 0] >= x_min)
        & (centers[:, 0] <= x_max)
        & (centers[:, 2] >= z_min)
        & (centers[:, 2] <= z_max)
    )
    if not np.any(m):
        return np.zeros((0,)), np.zeros((0,)), x_bounds
    xs = centers[m, 0]
    if x_bounds is None:
        x_bounds = (float(xs.min()), float(xs.max()))
    x_le, x_te = x_bounds
    xc = (xs - x_le) / max(x_te - x_le, 1e-6)
    return xc, cp[m], x_bounds


def _make_aero_audit_fig(
    *,
    pilot_dir: Path,
    m_on: dict[str, Any],
    m_off: dict[str, Any],
    out_png: Path,
    summary_out: Path,
) -> dict[str, Any]:
    res_on_dir = pilot_dir / "results_propon"
    res_off_dir = pilot_dir / "results_propoff"

    # Match AoA pairs (use highest AoA = 8.0 deg climb for flowfield & strip plots; table shows all AoAs)
    pairs = []
    for c_on, c_off in zip(m_on["cases"], m_off["cases"]):
        cid_on = str(c_on["case_id"])
        cid_off = str(c_off["case_id"])
        l_on_path = res_on_dir / cid_on / f"{cid_on}_loads.json"
        l_off_path = res_off_dir / cid_off / f"{cid_off}_loads.json"
        l_on = json.loads(l_on_path.read_text(encoding="utf-8"))
        l_on, changed = _reconcile_vdm_propulsion(l_on, c_on)
        if changed:
            l_on_path.write_text(json.dumps(l_on, indent=2) + "\n", encoding="utf-8")
            print(f"Reconciled disk-local VDM CSys in {l_on_path}")
        l_off = json.loads(l_off_path.read_text(encoding="utf-8"))
        pairs.append((c_on, c_off, l_on, l_off))

    c_on_hi, c_off_hi, l_on_hi, l_off_hi = max(pairs, key=lambda p: float(p[0]["alpha_deg"]))
    cid_on_hi = str(c_on_hi["case_id"])
    cid_off_hi = str(c_off_hi["case_id"])
    alpha_hi = float(c_on_hi["alpha_deg"])
    u_inf = float(c_on_hi["U_inf_mps"])
    c_ref = float(c_on_hi["ref_chord"])
    prop0 = c_on_hi["prop_disks"][0]
    y_prop0 = float(prop0["hub_xyz"][1])
    hx, hy, hz = [float(v) for v in prop0["hub_xyz"]]
    r_disk = float(prop0["outer_r"])

    # Load 2D slipstream sections (Prop-On vs Prop-Off on IDENTICAL mesh)
    s_on = _load_slipstream_csv(res_on_dir / cid_on_hi / f"{cid_on_hi}_slipstream_section.csv")
    s_off = _load_slipstream_csv(res_off_dir / cid_off_hi / f"{cid_off_hi}_slipstream_section.csv")
    interp_cp0_off = LinearNDInterpolator(np.column_stack((s_off["x"], s_off["z"])), s_off["CpTotal"])
    interp_vx_off = LinearNDInterpolator(np.column_stack((s_off["x"], s_off["z"])), s_off["Vx"])
    cp0_off_on_pts = interp_cp0_off(s_on["x"], s_on["z"])
    vx_off_on_pts = interp_vx_off(s_on["x"], s_on["z"])
    dcp0 = s_on["CpTotal"] - np.where(np.isfinite(cp0_off_on_pts), cp0_off_on_pts, s_off["CpTotal"].mean())
    dvx_norm = (s_on["Vx"] - np.where(np.isfinite(vx_off_on_pts), vx_off_on_pts, u_inf * math.cos(math.radians(alpha_hi)))) / u_inf

    # Load 3D wall surfaces and orient normals outward from solid (STAR-CCM+ exports fluid-outward)
    w_on = ingest_to_dpanel.load_wall_surface_csv(res_on_dir / cid_on_hi / f"{cid_on_hi}_wall_surface.csv")
    w_off = ingest_to_dpanel.load_wall_surface_csv(res_off_dir / cid_off_hi / f"{cid_off_hi}_wall_surface.csv")
    scale_m = max(float(np.ptp(w_on["centers"], axis=0).max()), 1e-3)
    w_on, _ = ingest_to_dpanel._strip_y0_sym_faces(w_on, scale_m)
    w_off, _ = ingest_to_dpanel._strip_y0_sym_faces(w_off, scale_m)
    ref_pt = tuple(float(v) for v in c_on_hi["ref_point"])
    w_on, _l_re_on, _err_on, flipped_on = ingest_to_dpanel._check_and_orient_normals(
        w_on, alpha_hi, float(c_on_hi["ref_area"]), c_ref, ref_pt, l_on_hi["loads"]
    )
    w_off, _l_re_off, _err_off, _flipped_off = ingest_to_dpanel._check_and_orient_normals(
        w_off, alpha_hi, float(c_on_hi["ref_area"]), c_ref, ref_pt, l_off_hi["loads"]
    )
    if flipped_on:
        print("Oriented STAR-CCM+ fluid-outward wall normals to outward-from-solid for Panel (b).")
    same_order = (len(w_on["cp"]) == len(w_off["cp"])) and (np.max(np.linalg.norm(w_on["centers"] - w_off["centers"], axis=1)) < 1e-5)
    dcp_wall = (w_on["cp"] - w_off["cp"]) if same_order else np.zeros_like(w_on["cp"])

    # Compute white-box DPanel Conway overlay (M=0, shared Galerkin operator)
    dp_pts, dp_cp_off, dp_cp_on, dp_cl_off, dp_cl_on = _eval_dpanel_conway_pair(
        Path(c_on_hi["dpanel_npz"]), c_on_hi, c_on_hi["dpanel_disks"]
    )
    dp_dcl = dp_cl_on - dp_cl_off
    rans_dcl_hi = float(l_on_hi["loads"]["CL"] - l_off_hi["loads"]["CL"])

    fig = plt.figure(figsize=(16.0, 10.6), dpi=160, facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.31, wspace=0.22, left=0.06, right=0.96, top=0.89, bottom=0.07)

    # Panel (a): 2D slipstream delta Cp_total at y = prop0.hub_y
    ax_a = fig.add_subplot(gs[0, 0])
    # Mask oversized triangles spanning across the wing solid
    tri_a = mtri.Triangulation(s_on["x"], s_on["z"])
    xt, zt = s_on["x"][tri_a.triangles], s_on["z"][tri_a.triangles]
    max_edge = np.maximum.reduce([
        np.hypot(xt[:, 1] - xt[:, 0], zt[:, 1] - zt[:, 0]),
        np.hypot(xt[:, 2] - xt[:, 1], zt[:, 2] - zt[:, 1]),
        np.hypot(xt[:, 0] - xt[:, 2], zt[:, 0] - zt[:, 2]),
    ])
    tri_a.set_mask(max_edge > 0.045)
    vmax_cp0 = max(float(np.nanpercentile(np.abs(dcp0), 99)), 0.3)
    tc_a = ax_a.tripcolor(tri_a, dcp0, shading="gouraud", cmap="RdBu_r", vmin=-0.5 * vmax_cp0, vmax=vmax_cp0)
    ax_a.plot([hx, hx], [hz - r_disk, hz + r_disk], color="black", lw=2.2, ls="-", label="Tractor Disk 0")
    cbar_a = fig.colorbar(tc_a, ax=ax_a, pad=0.02, shrink=0.90)
    cbar_a.set_label(r"$\Delta C_{p0} = C_{p0}^{\mathrm{on}} - C_{p0}^{\mathrm{off}}$", fontsize=8.5)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_xlim(hx - 0.14, hx + 0.84)
    ax_a.set_ylim(hz - 0.25, hz + 0.25)
    ax_a.set_xlabel("x [m]", fontsize=9)
    ax_a.set_ylabel("z [m]", fontsize=9)
    ax_a.set_title(
        f"(a) Slipstream Total-Pressure Jump (y={y_prop0:.3f} m, α={alpha_hi:+.1f}°)\n"
        f"max ΔCp0={np.nanmax(dcp0):.2f}, max ΔVx/U∞={np.nanmax(dvx_norm):.2f}",
        fontsize=9.8, fontweight="bold",
    )
    ax_a.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax_a.grid(alpha=0.25, ls=":")

    # Panel (b): Top-view airframe surface delta Cp = Cp_on - Cp_off
    ax_b = fig.add_subplot(gs[0, 1])
    upper = w_on["normals"][:, 2] > 0.15
    pts_u = w_on["centers"][upper]
    dcp_u = dcp_wall[upper]
    ord_u = np.argsort(np.abs(dcp_u))
    lim_cp = max(float(np.nanpercentile(np.abs(dcp_u), 98.5)), 0.15)
    sc_b = ax_b.scatter(pts_u[ord_u, 0], pts_u[ord_u, 1], c=dcp_u[ord_u], cmap="RdBu_r", vmin=-lim_cp, vmax=lim_cp, s=2.6, linewidths=0.0)
    for pd in c_on_hi["prop_disks"]:
        ph = pd["hub_xyz"]
        pr = float(pd["outer_r"])
        ax_b.plot([ph[0], ph[0]], [ph[1] - pr, ph[1] + pr], color="#111827", lw=2.4)
        ax_b.text(ph[0] - 0.03, ph[1], f"P{pd['slot']-5}", fontsize=7.5, fontweight="bold", ha="right", va="center")
    cbar_b = fig.colorbar(sc_b, ax=ax_b, pad=0.02, shrink=0.90)
    cbar_b.set_label(r"Upper-surface $\Delta C_p = C_p^{\mathrm{on}} - C_p^{\mathrm{off}}$", fontsize=8.5)
    ax_b.set_aspect("equal", adjustable="box")
    ax_b.set_xlabel("x [m]", fontsize=9)
    ax_b.set_ylabel("y [m] (positive half-model)", fontsize=9)
    ax_b.set_title(
        f"(b) Upper-Surface Blowing ΔCp Footprint (α={alpha_hi:+.1f}°, same mesh)\n"
        f"Inboard-Up swirl: blue (−ΔCp) inboard upwash, red (+ΔCp) outboard downwash",
        fontsize=9.5, fontweight="bold",
    )
    ax_b.grid(alpha=0.25, ls=":")

    # Panel (c): Chordwise Cp strip behind inboard prop (shared x/c bounds across RANS & DPanel)
    ax_c = fig.add_subplot(gs[1, 0])
    x_lo, x_hi = hx + 0.06, hx + 0.42
    z_lo, z_hi = hz - 0.12, hz + 0.12
    xc_off, cp_s_off, shared_xb = _extract_wing_strip_cp(
        w_off["centers"], w_off["cp"], y_prop0, 0.022, x_lo, x_hi, z_lo, z_hi
    )
    xc_on, cp_s_on, _ = _extract_wing_strip_cp(
        w_on["centers"], w_on["cp"], y_prop0, 0.022, x_lo, x_hi, z_lo, z_hi, x_bounds=shared_xb
    )
    ax_c.scatter(xc_off, cp_s_off, s=7, alpha=0.55, color="#475569", label="RANS Prop-Off")
    ax_c.scatter(xc_on, cp_s_on, s=7, alpha=0.65, color="#dc2626", label="RANS Prop-On (VDM)")
    if len(dp_pts) > 0:
        dxc0, dcp0_s, _ = _extract_wing_strip_cp(
            dp_pts, dp_cp_off, y_prop0, 0.035, x_lo, x_hi, z_lo, z_hi, x_bounds=shared_xb
        )
        dxc1, dcp1_s, _ = _extract_wing_strip_cp(
            dp_pts, dp_cp_on, y_prop0, 0.035, x_lo, x_hi, z_lo, z_hi, x_bounds=shared_xb
        )
        if len(dxc0) > 0:
            ax_c.scatter(dxc0, dcp0_s, s=11, marker="^", alpha=0.65, color="#0284c7", label="DPanel Prop-Off (M=0)")
        if len(dxc1) > 0:
            ax_c.scatter(dxc1, dcp1_s, s=11, marker="v", alpha=0.65, color="#f59e0b", label="DPanel Conway (M=0)")
    ax_c.invert_yaxis()
    ax_c.set_xlim(-0.04, 1.04)
    ax_c.set_xlabel("Local wing x/c (shared chord bounds from RANS strip)", fontsize=9)
    ax_c.set_ylabel("Surface Cp (suction up)", fontsize=9)
    ax_c.set_title(
        f"(c) Blown Wing Strip Cp Behind Prop 0 (y={y_prop0:.3f} m, α={alpha_hi:+.1f}°)\n"
        f"DPanel M=0 ΔCL={dp_dcl:+.4f} vs RANS M={c_on_hi['mach']:.2f} ΔCL={rans_dcl_hi:+.4f}",
        fontsize=9.5, fontweight="bold",
    )
    ax_c.legend(loc="best", fontsize=7.6, framealpha=0.92)
    ax_c.grid(alpha=0.3, ls=":")

    # Panel (d): Quantitative load & VDM verification summary table
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.axis("off")
    ax_d.set_title("(d) Paired Airframe Loads, Realized VDM Thrust & Gate Status", fontsize=9.8, fontweight="bold", pad=8)

    col_labels = ["AoA", "Mode", "CL_air", "CDp", "CDf", "CMy", "CT_prop", "buf[3,30]", "L1"]
    rows_tbl = []
    summary_pairs = []
    for c_on, c_off, l_on, l_off in pairs:
        a = float(c_on["alpha_deg"])
        prop_info = l_on.get("propulsion", {})
        ct_real = float(prop_info.get("CT_prop_full", 0.0))
        d_on, d_off = l_on["loads"], l_off["loads"]
        dg_on, dg_off = l_on["diagnostics"], l_off["diagnostics"]
        rows_tbl.append([
            f"{a:+.1f}°", "Off", f"{d_off['CL']:.4f}", f"{d_off['CD_pressure']:.4f}",
            f"{d_off['CD_friction']:.4f}", f"{d_off['CM_y']:.4f}", "0.0000",
            f"{100*dg_off.get('area_frac_buffer_3_to_30', 0):.2f}%", "OK" if l_off["convergence"]["converged_l1"] else "NO",
        ])
        rows_tbl.append([
            f"{a:+.1f}°", "On", f"{d_on['CL']:.4f}", f"{d_on['CD_pressure']:.4f}",
            f"{d_on['CD_friction']:.4f}", f"{d_on['CM_y']:.4f}", f"{ct_real:.4f}",
            f"{100*dg_on.get('area_frac_buffer_3_to_30', 0):.2f}%", "OK" if l_on["convergence"]["converged_l1"] else "NO",
        ])
        rows_tbl.append([
            f"{a:+.1f}°", "Δ", f"{d_on['CL']-d_off['CL']:+.4f}", f"{d_on['CD_pressure']-d_off['CD_pressure']:+.4f}",
            f"{d_on['CD_friction']-d_off['CD_friction']:+.4f}", f"{d_on['CM_y']-d_off['CM_y']:+.4f}", f"{ct_real:+.4f}", "—", "—",
        ])
        summary_pairs.append({
            "alpha_deg": a,
            "off": {"loads": d_off, "diagnostics": dg_off, "convergence": l_off["convergence"]},
            "on": {"loads": d_on, "diagnostics": dg_on, "convergence": l_on["convergence"], "propulsion": prop_info},
            "delta_airframe": {k: float(d_on[k] - d_off[k]) for k in ("CL", "CD", "CD_pressure", "CD_friction", "CM_y")},
        })

    tbl = ax_d.table(cellText=rows_tbl, colLabels=col_labels, loc="center", cellLoc="center", bbox=[0.0, 0.24, 1.0, 0.68])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.0)
    for (r_i, c_i), cell in tbl.get_celld().items():
        if r_i == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold")
        elif r_i % 3 == 0:
            cell.set_facecolor("#fef3c7")
            cell.set_text_props(fontweight="bold")
        elif r_i % 3 == 2:
            cell.set_facecolor("#f0f9ff")

    # Add disk check note beneath table
    disk_lines = []
    for dk in l_on_hi.get("propulsion", {}).get("disks", []):
        q_part = ""
        if "torque_rel_err" in dk and "target_torque_half_nm" in dk:
            q_part = f" vs tgt={dk['target_torque_half_nm']:.2f} ({100*dk['torque_rel_err']:.2f}%)"
        disk_lines.append(
            f"{dk['name']}: T={dk['realized_thrust_half_n']:.1f} N vs tgt={dk['target_thrust_half_n']:.1f} N "
            f"({100*dk['thrust_rel_err']:.2f}%), Q={dk['realized_torque_half_nm']:.2f} N·m{q_part}"
        )
    ax_d.text(
        0.5, 0.10,
        "\n".join(disk_lines) if disk_lines else "No VDM disks",
        ha="center", va="center", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
        transform=ax_d.transAxes,
    )

    fig.suptitle(
        f"A04 Counter-Rotating Wing-Mounted Tractor Props (4 props full-aircraft) — Same-Mesh Prop-On vs Prop-Off S-A RANS Audit\n"
        f"M={c_on_hi['mach']:.4f}, Re={c_on_hi['reynolds']:.3e}, S_ref={c_on_hi['ref_area']:.4f} m², c_ref={c_ref:.4f} m, wake=5.0 deg, y+≈1.0",
        fontsize=12.0, fontweight="bold", y=0.975,
    )
    fig.savefig(out_png, dpi=160, facecolor="white")
    plt.close(fig)

    summary = {
        "geom_id": m_on["geom_id"],
        "mach": float(c_on_hi["mach"]),
        "reynolds": float(c_on_hi["reynolds"]),
        "same_surface_order": bool(same_order),
        "max_dcp0": float(np.nanmax(dcp0)),
        "max_dvx_over_uinf": float(np.nanmax(dvx_norm)),
        "dpanel_conway_m0_at_alpha_hi": {
            "alpha_deg": alpha_hi,
            "CL_off": dp_cl_off,
            "CL_on": dp_cl_on,
            "delta_CL": dp_dcl,
        },
        "pairs": summary_pairs,
    }
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot 5-deg wake refinement and A04 Prop-On vs Prop-Off audit.")
    parser.add_argument("--pilot-dir", type=Path, default=DEFAULT_PILOT_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_PILOT_DIR)
    parser.add_argument("--mode", choices=("mesh-only", "full"), default="full")
    args = parser.parse_args()

    pd = args.pilot_dir
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    d01_old_dir = SA_DIR / "meshes" / "D01_twin_boom_bridge_s51996"
    d01_new_dir = pd / "meshes_d01_wake5" / "D01_twin_boom_bridge_s51996"
    a04_dir = pd / "meshes_a04" / "A04_three_surface_layout_s51292"

    d01_old_audit = json.loads((d01_old_dir / "D01_twin_boom_bridge_s51996_mesh_audit.json").read_text(encoding="utf-8")) if (d01_old_dir / "D01_twin_boom_bridge_s51996_mesh_audit.json").is_file() else {}
    d01_new_audit = json.loads((d01_new_dir / "D01_twin_boom_bridge_s51996_mesh_audit.json").read_text(encoding="utf-8")) if (d01_new_dir / "D01_twin_boom_bridge_s51996_mesh_audit.json").is_file() else {}
    a04_audit = json.loads((a04_dir / "A04_three_surface_layout_s51292_mesh_audit.json").read_text(encoding="utf-8")) if (a04_dir / "A04_three_surface_layout_s51292_mesh_audit.json").is_file() else {}

    mesh_png = out / "wake5deg_mesh_comparison.png"
    _make_mesh_comparison_fig(
        d01_old_png=d01_old_dir / "D01_twin_boom_bridge_s51996_mesh_wing_wake_section.png",
        d01_new_png=d01_new_dir / "D01_twin_boom_bridge_s51996_mesh_wing_wake_section.png",
        a04_wing_png=a04_dir / "A04_three_surface_layout_s51292_mesh_wing_wake_section.png",
        a04_prop_png=a04_dir / "A04_three_surface_layout_s51292_mesh_prop_slipstream_section.png",
        d01_old_audit=d01_old_audit,
        d01_new_audit=d01_new_audit,
        a04_audit=a04_audit,
        out_png=mesh_png,
    )
    print(f"Wrote {mesh_png}")

    if args.mode == "full":
        m_on = json.loads((pd / "manifest_A04_propon.json").read_text(encoding="utf-8"))
        m_off = json.loads((pd / "manifest_A04_propoff.json").read_text(encoding="utf-8"))
        aero_png = out / "A04_propon_vs_propoff_aero_audit.png"
        sum_json = out / "A04_propon_pilot_summary.json"
        summary = _make_aero_audit_fig(pilot_dir=pd, m_on=m_on, m_off=m_off, out_png=aero_png, summary_out=sum_json)
        print(f"Wrote {aero_png} and {sum_json}")
        print(f"max_dcp0={summary['max_dcp0']:.3f}, max_dvx/Uinf={summary['max_dvx_over_uinf']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
