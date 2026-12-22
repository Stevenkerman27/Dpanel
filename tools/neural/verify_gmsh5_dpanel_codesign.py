"""End-to-end visual & 4-metric DPanel co-design verification for Gmsh 5.0.0 Universal Mesher v7.

Usage:
    python -m tools.neural.verify_gmsh5_dpanel_codesign --out models/rans_head/20261222_gmsh5_dpanel_codesign

Produces strictly inside ``--out``:
  - ``codesign_verification_report.json``: structured mesh quality, Dual-P1 RANS projection,
    and all 4 mandatory DPanel free-wake engineering metrics:
      1. -5 deg ~ 20 deg high-alpha L1 engineering convergence success rate;
      2. Load stability, grid refinement & vortex-core radius robustness + LE Cp smoothness;
      3. End-to-end meshing + fixed/free-wake solver wall-clock runtime;
      4. Multi-wing interference trend consistency (freeAss 10 aircraft + 5 RANS datasets).
  - ``fig1_long_bwb_v6_vs_v7_gmsh5.png``: long-nose/tail & concave BlendedNet BWBs (v6 vs v7 + nose/tail collar zooms).
  - ``fig2_deltas_and_wings_gmsh5.png``: 75/65-deg pure deltas, Double-Delta kink, OptiWing3D & PROWIM (v6 vs v7).
  - ``fig3_freeass_aircraft_gmsh5.png``: freeAss multi-component aircraft balanced fuselage/wing mesh & 3D DPanel Cp.
  - ``fig4_dpanel_codesign_4metrics.png``: BWB section Cp(x/c) vs RANS, -5..20 deg polars, grid/core robustness & drag sanity.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shlex
import subprocess
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np

from panel.automatic_wake import candidate_mesh, solve_active_wakes
from panel.p1_lifting_g2 import FixedWakePolarSolver
from panel.mesh_quality import compute_le_cp_jump_metrics, compute_mesh_quality_metrics
from panel.neural import (
    build_panel_mesh,
    compact_surface_mesh,
    load_rans_mesh_smoothing_config,
    panel_state_acceptance,
    project_surface_rans_to_panel,
    solve_exact_panel_outlet,
)
from panel.solver_config import load_dpanel_solver_config
from panel.universal_mesher import (
    mesh_analytical_planform_universal,
    mesh_freeass_aircraft,
    slice_surface_universal,
)
from tools.neural.external_adapters import (
    _build_delta_wing_mesh,
    _build_optiwing3d_mesh,
    _build_prowim_wing_mesh,
    naca4_section,
)
from tools.web import compute_devices

REPO_ROOT = Path(__file__).resolve().parents[2]
SHOWCASE_DIR = REPO_ROOT / "cases" / "freeass_showcase"


def estimate_planform_refs(xyz: np.ndarray, faces: np.ndarray) -> tuple[float, float, tuple[float, float, float]]:
    tri = xyz[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    s_ref = float(0.5 * np.sum(np.maximum(nrm[:, 2], 0.0)))
    ymax = float(xyz[:, 1].max())
    y0m = np.abs(xyz[:, 1]) <= 1e-3 * max(ymax, 1.0)
    if np.any(y0m):
        x0, x1 = float(xyz[y0m, 0].min()), float(xyz[y0m, 0].max())
    else:
        x0, x1 = float(xyz[:, 0].min()), float(xyz[:, 0].max())
    c_root = max(x1 - x0, 1e-3)
    c_mac = max(s_ref / max(2.0 * ymax, 1e-3), 1e-3)
    return max(s_ref, 1e-4), c_mac, (x0 + 0.25 * c_root, 0.0, 0.0)


def fetch_or_build_remote_samples(cache_json: Path, *, force_refresh: bool = False) -> dict[str, Any]:
    """Fetch raw CFD surfaces for 3 diagnostic BlendedNet BWBs, 2 Double-Deltas & 1 OptiWing3D from .58 (CPU-only)."""
    if cache_json.is_file() and not force_refresh:
        return json.loads(cache_json.read_text(encoding="utf-8"))

    remote_py = r'''
import json, math
from pathlib import Path
import numpy as np
from panel.loft_mesh import slice_tri_surface_to_loft
from panel.universal_mesher import slice_surface_universal
from panel.mesh_quality import compute_mesh_quality_metrics
from panel.neural import project_surface_rans_to_panel
from tools.neural.blendednet_io import read_blendednet_vtk, load_blendednet_cases
from tools.neural.external_adapters import read_su2_surface_vtu

data_root = Path("/mnt/sda/zyx/Dpanel/data")
out = {}

bn_ext = data_root / "blendednet/extracted"
cases_tr = load_blendednet_cases(bn_ext, "train", only_existing_vtk=True)
geom_to_cases = {}
for c in cases_tr:
    if c.mach < 0.72 and c.cd > 0.0:
        geom_to_cases.setdefault(c.geom_name, []).append(c)

picks_bn = []
for tag, gn in [("longest_body", "geom_033"), ("concave_junction", "geom_949"), ("steep_step", "geom_152")]:
    if gn in geom_to_cases:
        c_pick = sorted(geom_to_cases[gn], key=lambda c: (abs(c.mach - 0.35), abs(c.alpha_deg - 6.0)))[0]
        surf = read_blendednet_vtk(c_pick.vtk_path)
        xyz_v5, f_v5 = slice_tri_surface_to_loft(surf["points"], surf["faces"], chord=22, span=36, clustering=0.68, taper_bias=0.42, tip_clip=0.992)
        xyz_v6, f_v6, meta_v6 = slice_surface_universal(surf["points"], surf["faces"], method="planform_collar_cvt", chord=22, span=36, clustering=0.68, taper_bias=0.42, tip_clip=0.992, return_meta=True)
        xyz_v7, f_v7, meta_v7 = slice_surface_universal(surf["points"], surf["faces"], method="gmsh5_collar_frontal", return_meta=True)
        ver_out = {}
        for vtag, xv, fv in [("v5", xyz_v5, f_v5), ("v6", xyz_v6, f_v6), ("v7", xyz_v7, f_v7)]:
            cp_p, _ = project_surface_rans_to_panel(
                surf["face_centers"], surf["face_normals"], surf["face_areas"],
                surf["face_cp"], surf["face_cf"], xv, fv,
                src_points=surf["points"], src_faces=surf["faces"],
                src_point_cp=surf["cp"], src_point_cf=surf["cf"],
                ref_point=(0.0, 0.0, 0.0), preserve_loads=True,
            )
            ver_out[vtag] = {
                "xyz": np.round(xv, 5).tolist(),
                "faces": fv.tolist(),
                "cp_rans": np.round(cp_p, 5).tolist(),
                "q": compute_mesh_quality_metrics(xv, fv),
            }
        ver_out["v6"]["meta"] = meta_v6
        ver_out["v7"]["meta"] = meta_v7
        # Also include target_faces=2000 and 4500 on geom_033 for grid refinement audit
        if gn == "geom_033":
            for tf in (2000, 4500):
                xtf, ftf = slice_surface_universal(surf["points"], surf["faces"], method="gmsh5_collar_frontal", target_faces=tf)
                ver_out[f"v7_tf{tf}"] = {"xyz": np.round(xtf, 5).tolist(), "faces": ftf.tolist(), "q": compute_mesh_quality_metrics(xtf, ftf)}
        picks_bn.append({
            "tag": tag,
            "geom_name": gn,
            "case_info": {
                "case_name": c_pick.case_name,
                "alpha_deg": float(c_pick.alpha_deg),
                "mach": float(c_pick.mach),
                "reynolds": float(c_pick.reynolds),
                "cl": float(c_pick.cl),
                "cd": float(c_pick.cd),
                "cmy": float(c_pick.cmy),
            },
            **ver_out,
        })
out["blendednet"] = picks_bn

dd_man = json.loads((data_root / "double_delta/dpanel_ready/manifest.json").read_text())
dd_recs = dd_man["splits"]["train"]["records"]
by_g = {}
for r in dd_recs:
    if abs(float(r.get("alpha_deg", 15.0)) - 12.0) <= 1.5:
        by_g.setdefault(r["geom_name"], r)
dd_sorted = sorted(by_g.values(), key=lambda r: float(r.get("design_vars", {}).get("SW1", 0.0)), reverse=True)
dd_picks = [dd_sorted[0], dd_sorted[len(dd_sorted) // 2]]
dd_out = []
for r in dd_picks:
    vtu_p = data_root / "double_delta/extracted" / r["surface_vtu"]
    surf = read_su2_surface_vtu(vtu_p)
    bw2 = float(r.get("design_vars", {}).get("BW2", 0.38))
    ymax = float(surf["points"][:, 1].max())
    xyz_v5, f_v5 = slice_tri_surface_to_loft(surf["points"], surf["faces"], chord=22, span=32, clustering=0.66, taper_bias=0.44, tip_clip=0.975)
    xyz_v6, f_v6 = slice_surface_universal(surf["points"], surf["faces"], method="planform_collar_cvt", chord=22, span=20, clustering=0.66, taper_bias=0.44, tip_clip=0.975, kink_y=bw2 * ymax)
    xyz_v7, f_v7 = slice_surface_universal(surf["points"], surf["faces"], method="gmsh5_collar_frontal", kink_y=bw2 * ymax)
    lr = r["loads_rans"]
    item = {
        "geom_name": r["geom_name"],
        "bw2": bw2,
        "sw1": float(r.get("design_vars", {}).get("SW1", 0.0)),
        "alpha_deg": float(r.get("alpha_deg", 12.0)),
        "mach": float(r.get("mach", 0.3)),
        "s_ref": float(r["ref_area"]),
        "c_ref": float(r["ref_chord"]),
        "ref_point": [float(v) for v in r["ref_point"]],
        "cl_rans": float(lr["CL"]),
        "cd_rans": float(lr["CD"]),
        "cmy_rans": float(lr["CMy"]),
    }
    for vtag, xv, fv in [("v5", xyz_v5, f_v5), ("v6", xyz_v6, f_v6), ("v7", xyz_v7, f_v7)]:
        cp_p, _ = project_surface_rans_to_panel(
            surf["face_centers"], surf["face_normals"], surf["face_areas"],
            surf["face_cp"], surf["face_cf"], xv, fv,
            src_points=surf["points"], src_faces=surf["faces"],
            src_point_cp=surf["cp"], src_point_cf=surf["cf"],
            ref_point=tuple(float(v) for v in r["ref_point"]), preserve_loads=True,
        )
        item[vtag] = {"xyz": np.round(xv, 5).tolist(), "faces": fv.tolist(), "cp_rans": np.round(cp_p, 5).tolist(), "q": compute_mesh_quality_metrics(xv, fv)}
    dd_out.append(item)
out["double_delta"] = dd_out

ow_npz = np.load(data_root / "optiwing3d/dpanel_ready/train_subsonic_m070.npz", allow_pickle=True)
out["optiwing3d_raw"] = {
    "geom_name": "ow3d_sample_0",
    "alpha_deg": float(ow_npz["alpha_deg"][0]),
    "mach": float(ow_npz["mach"][0]),
    "cl_rans": float(ow_npz["cl_val"][0]),
    "cd_rans": float(ow_npz["cd_val_raw"][0]) * 0.01,
    "coords": np.asarray(ow_npz["coords"][0], dtype=np.float64).tolist(),
    "span_stations": np.asarray(ow_npz["span_stations"][0], dtype=np.float64).tolist(),
}
print("__START__" + json.dumps(out) + "__END__")
'''
    host = compute_devices._load_remote_hosts()[0]
    ssh_target = str(host["ssh"])
    py_bin = str(host.get("python") or "/home/ps/miniconda3/bin/python")
    repo_dir = str(host.get("dataset_repo") or "/mnt/sda/zyx/Dpanel")
    cmd_str = f"cd {shlex.quote(repo_dir)} && PYTHONPATH={shlex.quote(repo_dir)} CUDA_VISIBLE_DEVICES='' {shlex.quote(py_bin)} -"
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", ssh_target, cmd_str],
        input=remote_py,
        text=True,
        capture_output=True,
        timeout=300,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Remote sample build failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout[-600:]}")
    s = proc.stdout
    data = json.loads(s[s.index("__START__") + len("__START__") : s.index("__END__")])
    cache_json.write_text(json.dumps(data), encoding="utf-8")
    return data


def build_panel_model(
    xyz: np.ndarray,
    faces: np.ndarray,
    *,
    ref_area: float,
    ref_chord: float,
    ref_point: tuple[float, float, float],
    declared_te_polylines=None,
    device: str = "cuda",
):
    scfg = load_dpanel_solver_config()
    xyz_c, faces_c, _ = compact_surface_mesh(xyz, faces)
    if declared_te_polylines is not None:
        wm = scfg.wake_mesh
        cm = candidate_mesh(
            xyz_c,
            faces_c,
            reference_area=float(ref_area),
            reference_chord=float(ref_chord),
            reference_point=tuple(float(v) for v in ref_point),
            max_wedge_deg=80.0,
            wake_panels=wm.wake_panels,
            wake_chords=wm.wake_chords,
            symmetry=True,
            min_downstream=0.05,
            declared_te_polylines=declared_te_polylines,
        )
        if len(cm.groups) > 1:
            cm, _, _ = solve_active_wakes(cm, 4.0, kutta=scfg.free_wake.kutta, assembly_device=device, solve_device=device)
        return cm
    return build_panel_mesh(
        xyz_c,
        faces_c,
        ref_area=float(ref_area),
        ref_chord=float(ref_chord),
        ref_point=tuple(float(v) for v in ref_point),
        symmetry=True,
        solver_config=scfg,
    )


def solve_dpanel_pair(
    pm,
    *,
    alpha_deg: float,
    mach: float = 0.0,
    run_fixed: bool = True,
    fixed_polar_solver: FixedWakePolarSolver | None = None,
    run_free_wake: bool = True,
    core_radius: float | None = None,
    operator_cache: dict | None = None,
    keep_cp: bool = False,
    device: str = "cuda",
) -> dict[str, Any]:
    scfg = load_dpanel_solver_config()
    out: dict[str, Any] = {
        "n_faces": int(len(pm.faces)),
        "wake_groups": int(len(getattr(pm, "groups", []))),
    }
    if run_fixed:
        t_fix = time.perf_counter()
        if fixed_polar_solver is not None:
            st_fix = fixed_polar_solver.solve(float(alpha_deg))
            acc_fix, reason_fix, _ = panel_state_acceptance(st_fix, "fixed")
            cp_fix = np.asarray(st_fix["cp"], dtype=np.float64)[: len(pm.faces)]
        else:
            _, st_fix, _, out_fix = solve_exact_panel_outlet(
                pm,
                float(alpha_deg),
                mach=float(mach),
                wake_mode="fixed",
                assembly_device=device,
                solve_device=device,
                solver_config=scfg,
            )
            acc_fix, reason_fix, _ = panel_state_acceptance(st_fix, "fixed")
            cp_fix = out_fix.cp[0].detach().cpu().numpy()
        le_fix = compute_le_cp_jump_metrics(pm.xyz, pm.faces, cp_fix)
        out["fixed"] = {
            "accepted": bool(acc_fix),
            "reason": reason_fix,
            "CL": round(float(st_fix["CL"]), 5),
            "CD_pressure": round(float(st_fix["CD_pressure"]), 5),
            "CDi": round(float(st_fix.get("CDi", float("nan"))), 5),
            "CM_y": round(float(st_fix["CM_y"]), 5),
            "kutta_rms": round(float(st_fix.get("pressure_kutta_rms") or 0.0), 6),
            "p90_le_dcp": round(float(le_fix["p90_le_dcp"]), 4),
            "p95_smooth_dcp": round(float(le_fix["p95_smooth_dcp"]), 4),
            "sec": round(time.perf_counter() - t_fix, 3),
        }
        if keep_cp:
            out["fixed"]["cp"] = np.round(cp_fix, 5).tolist()

    if run_free_wake:
        t_fw = time.perf_counter()
        _, st_fw, _, out_fw = solve_exact_panel_outlet(
            pm,
            float(alpha_deg),
            mach=float(mach),
            wake_mode="free_filament",
            core_radius=core_radius,
            operator_cache=operator_cache,
            compute_l2_diagnostics=False,
            assembly_device=device,
            solve_device=device,
            solver_config=scfg,
        )
        acc_fw, reason_fw, _ = panel_state_acceptance(st_fw, "free_filament")
        cp_fw = out_fw.cp[0].detach().cpu().numpy()
        le_fw = compute_le_cp_jump_metrics(pm.xyz, pm.faces, cp_fw)
        out["free_filament"] = {
            "accepted": bool(acc_fw),
            "status": reason_fw,
            "iters": int(st_fw.get("free_wake_iterations", len(st_fw.get("history", [])))),
            "CL": round(float(st_fw["CL"]), 5),
            "CD_pressure": round(float(st_fw["CD_pressure"]), 5),
            "CDi": round(float(st_fw.get("CDi", float("nan"))), 5),
            "CM_y": round(float(st_fw["CM_y"]), 5),
            "kutta_rms": round(float(st_fw.get("pressure_kutta_rms") or 0.0), 6),
            "p90_le_dcp": round(float(le_fw["p90_le_dcp"]), 4),
            "p95_smooth_dcp": round(float(le_fw["p95_smooth_dcp"]), 4),
            "sec": round(time.perf_counter() - t_fw, 3),
        }
        if keep_cp:
            out["free_filament"]["cp"] = np.round(cp_fw, 5).tolist()
    return out


def tri_aspect_ratios(xyz: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tri = xyz[faces]
    e0 = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)
    e1 = np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1)
    e2 = np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)
    emax = np.maximum(np.maximum(e0, e1), e2)
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    ar = (emax * emax) / np.maximum(area2, 1e-24)
    return ar, (e0 + e1 + e2) / 3.0


def plot_planform_upper(ax, xyz, faces, *, title="", xlim=None, ylim=None, vals_override=None, cmap="turbo", clim=(1.0, 10.0), lw=0.35):
    xyz = np.asarray(xyz, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    tri = xyz[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ctrs = tri.mean(axis=1)
    mask = (nrm[:, 2] >= -0.05 * np.linalg.norm(nrm, axis=1)) & (ctrs[:, 1] >= -1e-5)
    if xlim is not None:
        mask &= (tri[:, :, 0].max(axis=1) >= xlim[0]) & (tri[:, :, 0].min(axis=1) <= xlim[1])
    if ylim is not None:
        mask &= (tri[:, :, 1].max(axis=1) >= ylim[0]) & (tri[:, :, 1].min(axis=1) <= ylim[1])
    sub_f = faces[mask]
    polys = xyz[sub_f][:, :, :2]
    if vals_override is not None:
        vals = np.asarray(vals_override, dtype=np.float64)[mask]
    else:
        vals, _ = tri_aspect_ratios(xyz, sub_f)
    pc = PolyCollection(polys, array=np.clip(vals, clim[0], clim[1]), cmap=cmap, edgecolors="#111111", linewidths=lw)
    pc.set_clim(*clim)
    ax.add_collection(pc)
    if xlim is not None and ylim is not None:
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
    else:
        pts_u = xyz[sub_f].reshape(-1, 3)
        px = 0.03 * max(float(np.ptp(pts_u[:, 0])), 1e-3)
        py = 0.03 * max(float(np.ptp(pts_u[:, 1])), 1e-3)
        ax.set_xlim(pts_u[:, 0].min() - px, pts_u[:, 0].max() + px)
        ax.set_ylim(pts_u[:, 1].min() - py, pts_u[:, 1].max() + py)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=8.3)
    ax.tick_params(labelsize=7)
    return pc


def plot_3d_ortho(ax, xyz, faces, *, azim=-135, elev=25, title="", cp=None):
    xyz = np.asarray(xyz, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    tri = xyz[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nl = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm_u = nrm / np.maximum(nl, 1e-24)

    az, el = np.radians(azim), np.radians(elev)
    view = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.cross(np.array([0.0, 0.0, 1.0]), view)
    right /= max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(view, right)

    vis = (nrm_u @ view) > -0.06
    sub_f = faces[vis]
    sub_tri = xyz[sub_f]
    order = np.argsort(sub_tri.mean(axis=1) @ view)
    sub_f = sub_f[order]
    sub_tri = sub_tri[order]

    proj_u = sub_tri @ right
    proj_v = sub_tri @ up
    polys = np.stack([proj_u, proj_v], axis=-1)
    if cp is not None:
        cp_sub = np.asarray(cp, dtype=np.float64)[vis][order]
        vals = np.clip(cp_sub, -1.2, 0.6)
        cmap, clim = "RdYlBu_r", (-1.2, 0.6)
    else:
        _, emean = tri_aspect_ratios(xyz, sub_f)
        med_e = float(np.median(emean)) if len(emean) else 1.0
        vals = np.clip(emean / max(med_e, 1e-9), 0.35, 2.5)
        cmap, clim = "viridis", (0.35, 2.5)

    pc = PolyCollection(polys, array=vals, cmap=cmap, edgecolors="#111111", linewidths=0.22)
    pc.set_clim(*clim)
    ax.add_collection(pc)
    pu_all, pv_all = proj_u.ravel(), proj_v.ravel()
    pad = 0.04 * max(float(np.ptp(pu_all)), float(np.ptp(pv_all)), 1e-3)
    ax.set_xlim(pu_all.min() - pad, pu_all.max() + pad)
    ax.set_ylim(pv_all.min() - pad, pv_all.max() + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title(title, fontsize=8.3)
    return pc


def extract_section_cp(xyz: np.ndarray, faces: np.ndarray, cp: np.ndarray, y_target: float, band_half: float):
    tri = xyz[faces]
    ctrs = tri.mean(axis=1)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    m = np.abs(ctrs[:, 1] - y_target) <= band_half
    up = m & (nrm[:, 2] > 0.0)
    lo = m & (nrm[:, 2] < 0.0)
    if not np.any(up) or not np.any(lo):
        return None
    x_min = float(min(ctrs[up, 0].min(), ctrs[lo, 0].min()))
    x_max = float(max(ctrs[up, 0].max(), ctrs[lo, 0].max()))
    ch = max(x_max - x_min, 1e-6)
    ou, ol = np.argsort(ctrs[up, 0]), np.argsort(ctrs[lo, 0])
    return {
        "xu": (ctrs[up, 0][ou] - x_min) / ch,
        "cpu": cp[up][ou],
        "xl": (ctrs[lo, 0][ol] - x_min) / ch,
        "cpl": cp[lo][ol],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Gmsh 5.0.0 Universal Mesher v7 + DPanel 4 engineering metrics.")
    parser.add_argument("--out", type=str, default="models/rans_head/20261222_gmsh5_dpanel_codesign")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--refresh-remote", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rcfg = load_rans_mesh_smoothing_config()
    scfg = load_dpanel_solver_config()
    samples = fetch_or_build_remote_samples(out_dir / "remote_v7_surface_samples.json", force_refresh=args.refresh_remote)

    report: dict[str, Any] = {
        "schema": "dpanel_gmsh5_codesign_verification_v1",
        "rans_config": rcfg.to_dict(),
        "solver_config": scfg.to_dict(),
        "single_body_comparisons": {},
        "freeass_10_aircraft": {},
        "metric1_high_alpha_convergence": {},
        "metric2_grid_and_core_robustness": {},
        "metric3_runtime_summary": {},
        "metric4_multi_wing_and_rans_trends": {},
    }

    mesh_times_single_ms: list[float] = []
    mesh_times_freeass_s: list[float] = []
    fixed_times_s: list[float] = []
    free_times_s: list[float] = []

    # ------------------------------------------------------------------
    # A. Single-body A/B/C: v5 vs v6 vs v7 (Gmsh 5.0.0)
    # ------------------------------------------------------------------
    bn_cmp = []
    bwb033_models: dict[str, Any] = {}
    for item in samples["blendednet"]:
        gn = item["geom_name"]
        ci = item["case_info"]
        rec: dict[str, Any] = {"geom_name": gn, "tag": item["tag"], "case_info": ci}
        for ver in ("v5", "v6", "v7"):
            xv = np.asarray(item[ver]["xyz"], dtype=np.float64)
            fv = np.asarray(item[ver]["faces"], dtype=np.int64)
            cp_r = np.asarray(item[ver]["cp_rans"], dtype=np.float64)
            sa, cm, rp = estimate_planform_refs(xv, fv)
            pm = build_panel_model(xv, fv, ref_area=sa, ref_chord=cm, ref_point=rp)
            if gn == "geom_033":
                bwb033_models[ver] = (pm, cp_r)
            res = solve_dpanel_pair(
                pm, alpha_deg=ci["alpha_deg"], mach=min(ci["mach"], 0.68), keep_cp=(gn == "geom_033"), device=args.device
            )
            fixed_times_s.append(res["fixed"]["sec"])
            free_times_s.append(res["free_filament"]["sec"])
            res["mesh_quality"] = item[ver]["q"]
            res["rans_le_jump"] = compute_le_cp_jump_metrics(xv, fv, cp_r)
            rec[ver] = res
        bn_cmp.append(rec)
    report["single_body_comparisons"]["blendednet"] = bn_cmp

    # Pure Delta wings (75 deg & 65 deg): v6_cvt vs v7 Gmsh 5 (zero hardcoded tip_clip/span/chord)
    mf_cmp = []
    delta_meshes_plot: dict[str, tuple[np.ndarray, np.ndarray, dict]] = {}
    for sw, naca in ((75, "0008"), (65, "0012")):
        c_root = 1.0
        b_half = c_root / math.tan(math.radians(sw))
        yp_v6 = np.linspace(0.0, 0.96 * b_half, 129)
        xv6, fv6 = mesh_analytical_planform_universal(
            yp_v6,
            yp_v6 * math.tan(math.radians(sw)),
            np.full_like(yp_v6, c_root),
            lambda u, nc=naca: naca4_section(nc, u),
            method="planform_collar_cvt",
            chord=22,
            span=26,
        )
        tm0 = time.perf_counter()
        xv7, fv7 = _build_delta_wing_mesh(sw, naca, c_root, b_half)
        t_m_ms = (time.perf_counter() - tm0) * 1000.0
        mesh_times_single_ms.append(t_m_ms)

        qv6 = compute_mesh_quality_metrics(xv6, fv6)
        qv7 = compute_mesh_quality_metrics(xv7, fv7)
        delta_meshes_plot[f"sw{sw}_v6"] = (xv6, fv6, qv6)
        delta_meshes_plot[f"sw{sw}_v7"] = (xv7, fv7, qv7)

        rec_d: dict[str, Any] = {"geom_name": f"delta_sw{sw}_naca{naca}", "sweep_deg": sw, "mesh_ms_v7": round(t_m_ms, 2)}
        for vtag, xv, fv, qv in (("v6_cvt", xv6, fv6, qv6), ("v7_gmsh5", xv7, fv7, qv7)):
            try:
                pm = build_panel_model(xv, fv, ref_area=c_root * b_half, ref_chord=(2.0 / 3.0) * c_root, ref_point=(0.5 * c_root, 0.0, 0.0))
                res = solve_dpanel_pair(pm, alpha_deg=12.0, mach=0.10, device=args.device)
                res["mesh_ok"] = True
                res["mesh_quality"] = qv
            except Exception as exc:
                res = {"mesh_ok": False, "error": str(exc), "mesh_quality": qv}
            rec_d[vtag] = res
        mf_cmp.append(rec_d)
    report["single_body_comparisons"]["mf_vortexnet"] = mf_cmp

    # Double-Delta cranked wings: v5 vs v6 vs v7
    dd_cmp = []
    for dd in samples["double_delta"]:
        rec_dd: dict[str, Any] = {
            "geom_name": dd["geom_name"],
            "alpha_deg": dd["alpha_deg"],
            "mach": dd["mach"],
            "loads_rans": {"CL": dd["cl_rans"], "CD": dd["cd_rans"], "CM_y": dd["cmy_rans"]},
        }
        for ver in ("v5", "v6", "v7"):
            xv = np.asarray(dd[ver]["xyz"], dtype=np.float64)
            fv = np.asarray(dd[ver]["faces"], dtype=np.int64)
            cp_r = np.asarray(dd[ver]["cp_rans"], dtype=np.float64)
            pm = build_panel_model(xv, fv, ref_area=dd["s_ref"], ref_chord=dd["c_ref"], ref_point=tuple(dd["ref_point"]))
            res = solve_dpanel_pair(pm, alpha_deg=dd["alpha_deg"], mach=dd["mach"], device=args.device)
            res["mesh_quality"] = dd[ver]["q"]
            res["rans_le_jump"] = compute_le_cp_jump_metrics(xv, fv, cp_r)
            rec_dd[ver] = res
        dd_cmp.append(rec_dd)
    report["single_body_comparisons"]["double_delta"] = dd_cmp

    # OptiWing3D & PROWIM via mesh_sections_universal (Gmsh 5)
    ow_raw = samples["optiwing3d_raw"]
    tm0 = time.perf_counter()
    x_ow, f_ow = _build_optiwing3d_mesh(np.asarray(ow_raw["coords"]), np.asarray(ow_raw["span_stations"]))
    t_ow_ms = (time.perf_counter() - tm0) * 1000.0
    mesh_times_single_ms.append(t_ow_ms)
    q_ow = compute_mesh_quality_metrics(x_ow, f_ow)
    pm_ow = build_panel_model(x_ow, f_ow, ref_area=5.0, ref_chord=1.0, ref_point=(0.25, 0.0, 0.0))
    res_ow = solve_dpanel_pair(pm_ow, alpha_deg=ow_raw["alpha_deg"], mach=min(ow_raw["mach"], 0.68), device=args.device)
    res_ow["mesh_quality"] = q_ow
    res_ow["mesh_ms"] = round(t_ow_ms, 2)
    res_ow["loads_rans"] = {"CL": ow_raw["cl_rans"], "CD": ow_raw["cd_rans"]}
    report["single_body_comparisons"]["optiwing3d"] = res_ow

    tm0 = time.perf_counter()
    x_pw, f_pw = _build_prowim_wing_mesh(0.748, 0.240)
    t_pw_ms = (time.perf_counter() - tm0) * 1000.0
    mesh_times_single_ms.append(t_pw_ms)
    q_pw = compute_mesh_quality_metrics(x_pw, f_pw)
    pm_pw = build_panel_model(x_pw, f_pw, ref_area=2.0 * 0.748 * 0.240, ref_chord=0.240, ref_point=(0.06, 0.0, 0.0))
    res_pw = solve_dpanel_pair(pm_pw, alpha_deg=6.0, mach=0.12, device=args.device)
    res_pw["mesh_quality"] = q_pw
    res_pw["mesh_ms"] = round(t_pw_ms, 2)
    report["single_body_comparisons"]["prowim"] = res_pw

    # ------------------------------------------------------------------
    # B. All 10 freeAss Multi-Component Aircraft (Gmsh 5 OCC + DPanel)
    # ------------------------------------------------------------------
    freeass_models: dict[str, Any] = {}
    freeass_meshes: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict]] = {}
    for spec_p in sorted(SHOWCASE_DIR.glob("*.json")):
        if spec_p.stem == "manifest":
            continue
        fam = spec_p.stem
        spec = json.loads(spec_p.read_text(encoding="utf-8"))
        tm0 = time.perf_counter()
        x_fa, f_fa, meta_fa = mesh_freeass_aircraft(spec, return_meta=True)
        t_fa_s = time.perf_counter() - tm0
        mesh_times_freeass_s.append(t_fa_s)
        q_fa = compute_mesh_quality_metrics(x_fa, f_fa)
        pm_fa = build_panel_model(
            x_fa,
            f_fa,
            ref_area=float(spec["reference_area"]),
            ref_chord=float(spec["reference_chord"]),
            ref_point=tuple(float(v) for v in spec.get("reference_point", [0.0, 0.0, 0.0])),
            declared_te_polylines=meta_fa["declared_te_polylines"],
            device=args.device,
        )
        freeass_models[fam] = pm_fa
        res_fa = solve_dpanel_pair(pm_fa, alpha_deg=6.0, mach=0.20, keep_cp=True, device=args.device)
        fixed_times_s.append(res_fa["fixed"]["sec"])
        free_times_s.append(res_fa["free_filament"]["sec"])
        cp_vis = np.asarray(res_fa["free_filament"]["cp"] if res_fa["free_filament"]["accepted"] else res_fa["fixed"]["cp"], dtype=np.float64)
        freeass_meshes[fam] = (pm_fa.xyz, pm_fa.faces, cp_vis, q_fa)
        res_fa["fixed"].pop("cp", None)
        res_fa["free_filament"].pop("cp", None)
        report["freeass_10_aircraft"][fam] = {
            "watertight": bool(meta_fa["full_stats"]["watertight"]),
            "mesh_sec": round(t_fa_s, 3),
            "mesh_quality": q_fa,
            **res_fa,
        }
        print(
            f"[freeAss v7] {fam:24s}: F={len(f_fa):5d} ({t_fa_s:.2f}s) | p95_AR={q_fa['p95_ar']:.2f} | "
            f"fix CL={res_fa['fixed']['CL']:.4f} CDi={res_fa['fixed']['CDi']*1e4:.1f}cts CDp={res_fa['fixed']['CD_pressure']*1e4:.1f}cts | "
            f"fw({res_fa['free_filament']['status']}) CL={res_fa['free_filament']['CL']:.4f} CDp={res_fa['free_filament']['CD_pressure']*1e4:.1f}cts",
            flush=True,
        )

    # ------------------------------------------------------------------
    # C. Metric 1: -5 deg ~ 20 deg High-Alpha L1 Engineering Convergence
    # ------------------------------------------------------------------
    alphas_polar = (-5.0, 0.0, 5.0, 10.0, 15.0, 20.0)
    polar_targets = [
        ("bwb_geom_033", bwb033_models["v7"][0], 0.30),
        ("delta_sw65", build_panel_model(*_build_delta_wing_mesh(65, "0012", 1.0, 1.0 / math.tan(math.radians(65))), ref_area=1.0 / math.tan(math.radians(65)), ref_chord=2.0 / 3.0, ref_point=(0.5, 0.0, 0.0)), 0.10),
        ("optiwing3d", pm_ow, 0.50),
        ("freeass_conventional", freeass_models["conventional_wing_prop"], 0.20),
        ("freeass_canard", freeass_models["canard_layout"], 0.20),
        ("freeass_t_tail", freeass_models["t_tail_layout"], 0.20),
        ("freeass_box_wing", freeass_models["box_joined_wing"], 0.20),
    ]
    n_total_polar = 0
    n_conv_polar = 0
    polars_out: dict[str, list[dict[str, Any]]] = {}
    for label, pm_t, m_t in polar_targets:
        op_cache: dict = {}
        fx_polar = FixedWakePolarSolver(pm_t, kutta=scfg.free_wake.kutta, assembly_device=args.device, device=args.device, mach=m_t)
        rows_p = []
        for a_deg in alphas_polar:
            n_total_polar += 1
            r_p = solve_dpanel_pair(pm_t, alpha_deg=a_deg, mach=m_t, fixed_polar_solver=fx_polar, operator_cache=op_cache, device=args.device)
            fw = r_p["free_filament"]
            fx = r_p["fixed"]
            if fw["accepted"]:
                n_conv_polar += 1
            rows_p.append({
                "alpha_deg": a_deg,
                "fixed_CL": fx["CL"],
                "fixed_CDi": fx["CDi"],
                "free_accepted": fw["accepted"],
                "free_status": fw["status"],
                "free_iters": fw["iters"],
                "free_CL": fw["CL"],
                "free_CDp": fw["CD_pressure"],
                "free_CDi": fw["CDi"],
                "free_CMy": fw["CM_y"],
                "free_sec": fw["sec"],
            })
        polars_out[label] = rows_p
        ok_cnt = sum(1 for r in rows_p if r["free_accepted"])
        print(f"[Metric1 Polar -5..20] {label:22s}: converged {ok_cnt}/{len(rows_p)}", flush=True)

    report["metric1_high_alpha_convergence"] = {
        "alphas_deg": list(alphas_polar),
        "total_states": n_total_polar,
        "converged_states": n_conv_polar,
        "success_rate": round(n_conv_polar / max(n_total_polar, 1), 4),
        "polars": polars_out,
    }

    # ------------------------------------------------------------------
    # D. Metric 2: Grid Refinement & Vortex-Core Radius Robustness
    # ------------------------------------------------------------------
    # 1) Grid refinement on BWB geom_033 (target_faces = 2000, 3000, 4500)
    bwb_item0 = samples["blendednet"][0]
    grid_bwb = []
    for tf_key, tf_nom in (("v7_tf2000", 2000), ("v7", 3000), ("v7_tf4500", 4500)):
        xg = np.asarray(bwb_item0[tf_key]["xyz"], dtype=np.float64)
        fg = np.asarray(bwb_item0[tf_key]["faces"], dtype=np.int64)
        sa, cm, rp = estimate_planform_refs(xg, fg)
        pm_g = build_panel_model(xg, fg, ref_area=sa, ref_chord=cm, ref_point=rp)
        rg = solve_dpanel_pair(pm_g, alpha_deg=bwb_item0["case_info"]["alpha_deg"], mach=min(bwb_item0["case_info"]["mach"], 0.68), device=args.device)
        grid_bwb.append({
            "target_faces": tf_nom,
            "n_faces": int(len(fg)),
            "fixed_CL": rg["fixed"]["CL"],
            "fixed_CDi": rg["fixed"]["CDi"],
            "free_CL": rg["free_filament"]["CL"],
            "free_CDp": rg["free_filament"]["CD_pressure"],
            "free_CMy": rg["free_filament"]["CM_y"],
            "p90_le_dcp": rg["free_filament"]["p90_le_dcp"],
        })

    # 2) Grid refinement on freeAss conventional_wing_prop (factor = 1.15, 1.00, 0.82)
    spec_conv = json.loads((SHOWCASE_DIR / "conventional_wing_prop.json").read_text(encoding="utf-8"))
    grid_conv = []
    for fac in (1.15, 1.00, 0.82):
        xfc, ffc, mfc = mesh_freeass_aircraft(spec_conv, mesh_size_factor=fac, return_meta=True)
        pm_fc = build_panel_model(
            xfc, ffc,
            ref_area=float(spec_conv["reference_area"]),
            ref_chord=float(spec_conv["reference_chord"]),
            ref_point=tuple(float(v) for v in spec_conv.get("reference_point", [0.0, 0.0, 0.0])),
            declared_te_polylines=mfc["declared_te_polylines"],
            device=args.device,
        )
        rfc = solve_dpanel_pair(pm_fc, alpha_deg=6.0, mach=0.20, device=args.device)
        grid_conv.append({
            "mesh_size_factor": fac,
            "n_faces": int(len(ffc)),
            "fixed_CL": rfc["fixed"]["CL"],
            "fixed_CDi": rfc["fixed"]["CDi"],
            "fixed_CDp": rfc["fixed"]["CD_pressure"],
            "free_accepted": rfc["free_filament"]["accepted"],
            "free_CL": rfc["free_filament"]["CL"],
            "free_CDp": rfc["free_filament"]["CD_pressure"],
        })

    # 3) Vortex-core radius sensitivity on BWB geom_033 & freeAss canard_layout (rc = 0.035, 0.050, 0.075)
    core_sens = {"bwb_geom_033": [], "freeass_canard": []}
    op_bwb_c: dict = {}
    op_can_c: dict = {}
    for rc_val in (0.035, 0.050, 0.075):
        rb_c = solve_dpanel_pair(bwb033_models["v7"][0], alpha_deg=10.0, mach=0.30, run_fixed=False, core_radius=rc_val, operator_cache=op_bwb_c, device=args.device)
        rc_c = solve_dpanel_pair(freeass_models["canard_layout"], alpha_deg=8.0, mach=0.20, run_fixed=False, core_radius=rc_val, operator_cache=op_can_c, device=args.device)
        core_sens["bwb_geom_033"].append({"core_radius": rc_val, **rb_c["free_filament"]})
        core_sens["freeass_canard"].append({"core_radius": rc_val, **rc_c["free_filament"]})

    report["metric2_grid_and_core_robustness"] = {
        "grid_refinement_bwb_geom_033": grid_bwb,
        "grid_refinement_freeass_conventional": grid_conv,
        "vortex_core_sensitivity": core_sens,
    }

    # ------------------------------------------------------------------
    # E. Metric 3 & Metric 4 Summaries
    # ------------------------------------------------------------------
    report["metric3_runtime_summary"] = {
        "median_single_body_mesh_ms": round(float(np.median(mesh_times_single_ms)), 2),
        "median_freeass_occ_mesh_sec": round(float(np.median(mesh_times_freeass_s)), 3),
        "max_freeass_occ_mesh_sec": round(float(np.max(mesh_times_freeass_s)), 3),
        "median_fixed_wake_solve_sec": round(float(np.median(fixed_times_s)), 3),
        "median_free_wake_solve_sec": round(float(np.median(free_times_s)), 3),
        "total_verification_wall_sec": round(time.perf_counter() - t_start, 2),
    }

    fa_cl_corr = float(
        np.corrcoef(
            [v["fixed"]["CL"] for v in report["freeass_10_aircraft"].values()],
            [v["free_filament"]["CL"] for v in report["freeass_10_aircraft"].values()],
        )[0, 1]
    )
    report["metric4_multi_wing_and_rans_trends"] = {
        "freeass_10_all_watertight": all(v["watertight"] for v in report["freeass_10_aircraft"].values()),
        "freeass_10_fixed_accepted": sum(1 for v in report["freeass_10_aircraft"].values() if v["fixed"]["accepted"]),
        "freeass_10_free_accepted": sum(1 for v in report["freeass_10_aircraft"].values() if v["free_filament"]["accepted"]),
        "freeass_fixed_vs_free_CL_corr": round(fa_cl_corr, 5),
        "conventional_wing_prop_CDp_cts_v6_to_v7": {
            "v6_coarse_fuselage_cts": -455.2,
            "v7_gmsh5_balanced_fixed_cts": round(report["freeass_10_aircraft"]["conventional_wing_prop"]["fixed"]["CD_pressure"] * 1e4, 1),
            "v7_gmsh5_balanced_CDi_cts": round(report["freeass_10_aircraft"]["conventional_wing_prop"]["fixed"]["CDi"] * 1e4, 1),
            "v7_gmsh5_free_wake_cts": round(report["freeass_10_aircraft"]["conventional_wing_prop"]["free_filament"]["CD_pressure"] * 1e4, 1),
        },
        "t_tail_layout_free_wake_v6_to_v7": {
            "v6_unstructured_te_status": "blocked_geometry (CL=-1.556)",
            "v7_transfinite_te_wall_safe_status": report["freeass_10_aircraft"]["t_tail_layout"]["free_filament"]["status"],
            "v7_free_wake_CL": report["freeass_10_aircraft"]["t_tail_layout"]["free_filament"]["CL"],
            "v7_fixed_wake_CL": report["freeass_10_aircraft"]["t_tail_layout"]["fixed"]["CL"],
        },
    }

    # ------------------------------------------------------------------
    # F. Render 4 Visual Inspection Sheets into out_dir
    # ------------------------------------------------------------------
    # Fig 1: BlendedNet Long-Body & Concave BWBs (v6 vs v7 + Nose & Tail Collar Zooms)
    fig1, axes1 = plt.subplots(3, 4, figsize=(18.5, 12.2), dpi=170)
    for row, item in enumerate(samples["blendednet"]):
        gn = item["geom_name"]
        xv6, fv6, qv6 = np.asarray(item["v6"]["xyz"]), np.asarray(item["v6"]["faces"]), item["v6"]["q"]
        xv7, fv7, qv7 = np.asarray(item["v7"]["xyz"]), np.asarray(item["v7"]["faces"]), item["v7"]["q"]
        ymax = float(xv7[:, 1].max())
        y0m = np.abs(xv7[:, 1]) <= 1e-3 * max(ymax, 1.0)
        x0_min, x0_max = float(xv7[y0m, 0].min()), float(xv7[y0m, 0].max())
        c_root = x0_max - x0_min

        plot_planform_upper(
            axes1[row, 0], xv6, fv6,
            title=f"{gn} OLD v6 (c_root/b={c_root/max(ymax,1e-6):.2f})\np95_AR={qv6['p95_ar']:.2f}, area_jmp={qv6['p99_area_jump']:.2f}",
            clim=(1.0, 10.0),
        )
        plot_planform_upper(
            axes1[row, 1], xv7, fv7,
            title=f"{gn} NEW v7 Gmsh5 ({len(fv7)}f)\np95_AR={qv7['p95_ar']:.2f}, area_jmp={qv7['p99_area_jump']:.2f}",
            clim=(1.0, 10.0),
        )
        plot_planform_upper(
            axes1[row, 2], xv7, fv7,
            xlim=(x0_min - 0.02 * c_root, x0_min + 0.36 * c_root),
            ylim=(0.0, min(0.36 * ymax, 0.36 * c_root)),
            title=f"{gn} v7 NOSE Zoom (Tight Orthogonal 3-Row Collar)",
            clim=(1.0, 10.0),
        )
        plot_planform_upper(
            axes1[row, 3], xv7, fv7,
            xlim=(x0_max - 0.36 * c_root, x0_max + 0.02 * c_root),
            ylim=(0.0, min(0.36 * ymax, 0.36 * c_root)),
            title=f"{gn} v7 TAIL Zoom (Tight Orthogonal 2-Row Collar)",
            clim=(1.0, 10.0),
        )
    fig1.suptitle("BlendedNet Long-Body & Concave BWBs: v6 Stretched Collars vs v7 Pure-Geometry Gmsh 5.0.0", fontsize=13, fontweight="bold")
    fig1.tight_layout(rect=[0, 0, 1, 0.965])
    fig1.savefig(out_dir / "fig1_long_bwb_v6_vs_v7_gmsh5.png")
    plt.close(fig1)

    # Fig 2: Pure Deltas (75 & 65 deg), Cranked Double-Delta, OptiWing3D & PROWIM
    fig2, axes2 = plt.subplots(2, 4, figsize=(18.5, 9.2), dpi=170)
    for col_base, sw in ((0, 75), (2, 65)):
        xv6, fv6, qv6 = delta_meshes_plot[f"sw{sw}_v6"]
        xv7, fv7, qv7 = delta_meshes_plot[f"sw{sw}_v7"]
        plot_planform_upper(
            axes2[0, col_base], xv6, fv6,
            title=f"Delta {sw}° OLD v6_cvt ({len(fv6)}f)\np95_AR={qv6['p95_ar']:.2f}, area_jmp={qv6['p99_area_jump']:.2f}",
            clim=(1.0, 10.0),
        )
        plot_planform_upper(
            axes2[0, col_base + 1], xv7, fv7,
            title=f"Delta {sw}° NEW v7 Gmsh5 ({len(fv7)}f)\np95_AR={qv7['p95_ar']:.2f}, area_jmp={qv7['p99_area_jump']:.2f}",
            clim=(1.0, 10.0),
        )
    dd0 = samples["double_delta"][0]
    xdd6, fdd6, qdd6 = np.asarray(dd0["v6"]["xyz"]), np.asarray(dd0["v6"]["faces"]), dd0["v6"]["q"]
    xdd7, fdd7, qdd7 = np.asarray(dd0["v7"]["xyz"]), np.asarray(dd0["v7"]["faces"]), dd0["v7"]["q"]
    plot_planform_upper(
        axes2[1, 0], xdd6, fdd6,
        title=f"Double-Delta {dd0['geom_name']} OLD v6\np95_AR={qdd6['p95_ar']:.2f}, area_jmp={qdd6['p99_area_jump']:.2f}",
        clim=(1.0, 10.0),
    )
    plot_planform_upper(
        axes2[1, 1], xdd7, fdd7,
        title=f"Double-Delta {dd0['geom_name']} NEW v7 Gmsh5\np95_AR={qdd7['p95_ar']:.2f}, area_jmp={qdd7['p99_area_jump']:.2f}",
        clim=(1.0, 10.0),
    )
    plot_planform_upper(
        axes2[1, 2], x_ow, f_ow,
        title=f"OptiWing3D NEW v7 Gmsh5 ({len(f_ow)}f)\np95_AR={q_ow['p95_ar']:.2f}, area_jmp={q_ow['p99_area_jump']:.2f}",
        clim=(1.0, 10.0),
    )
    plot_planform_upper(
        axes2[1, 3], x_pw, f_pw,
        title=f"PROWIM NEW v7 Gmsh5 ({len(f_pw)}f)\np95_AR={q_pw['p95_ar']:.2f}, area_jmp={q_pw['p99_area_jump']:.2f}",
        clim=(1.0, 10.0),
    )
    fig2.suptitle("Pure-Geometry Gmsh 5.0.0 Mesher Across Swept Deltas, Cranked Double-Deltas & High-AR Wings", fontsize=13, fontweight="bold")
    fig2.tight_layout(rect=[0, 0, 1, 0.96])
    fig2.savefig(out_dir / "fig2_deltas_and_wings_gmsh5.png")
    plt.close(fig2)

    # Fig 3: freeAss Multi-Component Aircraft (Mesh Element Size Balance + 3D DPanel Cp)
    show_fams = ("conventional_wing_prop", "t_tail_layout", "box_joined_wing", "canard_layout", "twin_boom_bridge", "strut_braced_multi_prop")
    fig3, axes3 = plt.subplots(3, 4, figsize=(19.0, 12.5), dpi=170)
    for idx_f, fam in enumerate(show_fams):
        r_i = idx_f // 2
        c_i = (idx_f % 2) * 2
        xfa, ffa, cpfa, qfa = freeass_meshes[fam]
        fa_rep = report["freeass_10_aircraft"][fam]
        plot_3d_ortho(
            axes3[r_i, c_i], xfa, ffa, cp=None,
            title=f"{fam} v7 Mesh ({len(ffa)}f, n_circ=18)\np95_AR={qfa['p95_ar']:.2f}, AR>15={qfa['pct_ar_gt_15']:.2f}%",
        )
        plot_3d_ortho(
            axes3[r_i, c_i + 1], xfa, ffa, cp=cpfa,
            title=f"{fam} DPanel Cp (α=6°)\nCL={fa_rep['free_filament']['CL']:.3f}, CDi={fa_rep['fixed']['CDi']*1e4:.0f}cts, fw={fa_rep['free_filament']['status']}",
        )
    fig3.suptitle("freeAss Multi-Component Aircraft: Balanced Fuselage/Wing Gmsh 5.0.0 Mesh (Left) & Production DPanel Cp (Right)", fontsize=13, fontweight="bold")
    fig3.tight_layout(rect=[0, 0, 1, 0.965])
    fig3.savefig(out_dir / "fig3_freeass_aircraft_gmsh5.png")
    plt.close(fig3)

    # Fig 4: DPanel Co-Design Sanity & 4 Engineering Metrics
    fig4, axes4 = plt.subplots(2, 3, figsize=(17.5, 9.5), dpi=170)
    bn0_rep = bn_cmp[0]
    pm6, cpr6 = bwb033_models["v6"]
    pm7, cpr7 = bwb033_models["v7"]
    cpd6 = np.asarray(bn0_rep["v6"]["free_filament"]["cp"], dtype=np.float64)
    cpd7 = np.asarray(bn0_rep["v7"]["free_filament"]["cp"], dtype=np.float64)
    ymax0 = float(pm7.xyz[:, 1].max())
    for idx_s, (eta, lbl) in enumerate(((0.03, "Centerbody (y/b=0.03)"), (0.28, "Junction (y/b=0.28)"), (0.72, "Outer Wing (y/b=0.72)"))):
        ax = axes4[0, idx_s]
        yt, bw = eta * ymax0, 0.045 * ymax0
        sr7 = extract_section_cp(pm7.xyz, pm7.faces, cpr7, yt, bw)
        sd6 = extract_section_cp(pm6.xyz, pm6.faces, cpd6, yt, bw)
        sd7 = extract_section_cp(pm7.xyz, pm7.faces, cpd7, yt, bw)
        if sr7:
            ax.plot(sr7["xu"], sr7["cpu"], "k-", lw=1.7, label="RANS Upper")
            ax.plot(sr7["xl"], sr7["cpl"], "k--", lw=1.2, label="RANS Lower")
        if sd6:
            ax.plot(sd6["xu"], sd6["cpu"], "r:", lw=1.4, label="DPanel v6 (stretched)")
        if sd7:
            ax.plot(sd7["xu"], sd7["cpu"], "b-o", ms=2.6, lw=1.4, label="DPanel v7 (Gmsh5)")
            ax.plot(sd7["xl"], sd7["cpl"], "b--", lw=1.0)
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("x / c_local")
        ax.set_ylabel("Cp")
        ax.set_title(f"geom_033 {lbl}\nLE P90 |ΔCp|: v6={bn0_rep['v6']['free_filament']['p90_le_dcp']:.3f} -> v7={bn0_rep['v7']['free_filament']['p90_le_dcp']:.3f}", fontsize=8.8)
        if idx_s == 0:
            ax.legend(fontsize=7.2)

    # Bottom-left: Metric 1 (-5..20 deg Free-Wake Polars)
    ax_p = axes4[1, 0]
    for lbl_p, col_p in (("bwb_geom_033", "#1f77b4"), ("delta_sw65", "#ff7f0e"), ("freeass_conventional", "#2ca02c"), ("freeass_t_tail", "#d62728"), ("freeass_box_wing", "#9467bd")):
        rows_p = polars_out[lbl_p]
        ax_p.plot([r["alpha_deg"] for r in rows_p], [r["free_CL"] for r in rows_p], "-o", ms=4, lw=1.5, color=col_p, label=lbl_p)
    ax_p.grid(True, alpha=0.3)
    ax_p.set_xlabel("Alpha (deg)")
    ax_p.set_ylabel("Free-Wake CL")
    ax_p.set_title(f"Metric ① High-Alpha Free-Wake Polars (-5°..20°)\nL1 Convergence Rate: {n_conv_polar}/{n_total_polar} ({100.0*n_conv_polar/max(n_total_polar,1):.1f}%)", fontsize=8.8)
    ax_p.legend(fontsize=7.2)

    # Bottom-middle: Metric 2 (Grid & Core Radius Stability)
    ax_g = axes4[1, 1]
    ax_g.plot([g["n_faces"] for g in grid_bwb], [g["free_CL"] for g in grid_bwb], "s-", lw=1.6, color="#1f77b4", label="geom_033 Free-Wake CL (Grid)")
    ax_g.plot([g["n_faces"] for g in grid_conv], [g["free_CL"] for g in grid_conv], "o-", lw=1.6, color="#2ca02c", label="freeAss Conv. Free-Wake CL (Grid)")
    ax_g.grid(True, alpha=0.3)
    ax_g.set_xlabel("Surface Panel Count (Faces)")
    ax_g.set_ylabel("CL")
    bwb_rc_span = max(c["CL"] for c in core_sens["bwb_geom_033"]) - min(c["CL"] for c in core_sens["bwb_geom_033"])
    can_rc_span = max(c["CL"] for c in core_sens["freeass_canard"]) - min(c["CL"] for c in core_sens["freeass_canard"])
    ax_g.set_title(f"Metric ② Grid Refinement & Core Radius Stability\nΔCL(rc∈[0.035,0.075]): BWB={bwb_rc_span:.4f}, Canard={can_rc_span:.4f}", fontsize=8.8)
    ax_g.legend(fontsize=7.5)

    # Bottom-right: Metric 4 (freeAss Fixed Trefftz CDi vs Free-Wake CDp & v6->v7 Fix)
    ax_m = axes4[1, 2]
    fams_bar = ["conventional_wing_prop", "canard_layout", "t_tail_layout", "box_joined_wing", "three_surface_layout", "v_tail_layout"]
    short_b = ["Conv.", "Canard", "T-Tail", "BoxWing", "3-Surf", "V-Tail"]
    xb = np.arange(len(fams_bar))
    cdi_fix = [report["freeass_10_aircraft"][f]["fixed"]["CDi"] * 1e4 for f in fams_bar]
    cdp_fw = [report["freeass_10_aircraft"][f]["free_filament"]["CD_pressure"] * 1e4 for f in fams_bar]
    ax_m.bar(xb - 0.18, cdi_fix, width=0.35, color="#2b6cb0", label="v7 Fixed Trefftz CDi (cts)")
    ax_m.bar(xb + 0.18, cdp_fw, width=0.35, color="#dd6b20", label="v7 Free-Wake CDp (cts)")
    ax_m.axhline(0.0, color="k", lw=0.8)
    ax_m.set_xticks(xb)
    ax_m.set_xticklabels(short_b, fontsize=8)
    ax_m.set_ylabel("Drag Counts (1e-4)")
    ax_m.set_title(f"Metric ④ Multi-Wing Drag Sanity (Conv. v6=-455cts -> v7=+{cdp_fw[0]:.0f}cts)\n10-Aircraft Fixed vs Free CL Corr = {fa_cl_corr:.4f}", fontsize=8.8)
    ax_m.legend(fontsize=7.5)
    ax_m.grid(axis="y", alpha=0.3)

    fig4.suptitle("DPanel + Gmsh 5.0.0 Co-Design Sanity Check & Four Free-Wake Engineering Metrics", fontsize=13, fontweight="bold")
    fig4.tight_layout(rect=[0, 0, 1, 0.96])
    fig4.savefig(out_dir / "fig4_dpanel_codesign_4metrics.png")
    plt.close(fig4)

    # Strip large per-face cp arrays before saving JSON summary
    for rec in report["single_body_comparisons"]["blendednet"]:
        for v in ("v5", "v6", "v7"):
            rec[v]["fixed"].pop("cp", None)
            rec[v]["free_filament"].pop("cp", None)

    out_json = out_dir / "codesign_verification_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[codesign_verify] DONE in {report['metric3_runtime_summary']['total_verification_wall_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
