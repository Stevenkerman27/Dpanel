"""End-to-end visual & 4-metric free-wake verification for v8 Half-Model Curvature-Coarsened Mesher.

Usage:
    python -B -m tools.neural.verify_half_curv_v8_freewake --out models/rans_head/20261222_gmsh5_half_curv_v8

Verifies:
  1. 100% y >= 0 half-model contract across single-body RANS datasets (BlendedNet, Double-Delta,
     OptiWing3D, MF-VortexNet deltas, PROWIM) and multi-component freeAss aircraft.
  2. Flat-zone 3D surface curvature coarsening (flat_coarsen_factor=1.75): compares v7 full-model
     vs uniform half-model vs v8 curvature-coarsened half-model face counts, mesh quality,
     Dual-P1 RANS Cp projection accuracy, and free-wake DPanel speedup.
  3. Live random parametric freeAss sampling per topology family (3 distinct random seeds per
     family + free_random parent-grown DAGs) meshed with Gmsh 5.0.0 OCC half-model curvature coarsening.
  4. All 4 mandatory free-wake engineering metrics (AGENTS.md Rule 2):
       ① -5 deg ~ 20 deg high-alpha L1 engineering convergence success rate;
       ② Load stability, grid refinement & vortex-core radius robustness;
       ③ End-to-end meshing + free-wake wall-clock runtime speedup (v7 -> v8);
       ④ Multi-wing interference & RANS polar trend consistency.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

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
from panel.mesh_quality import compute_le_cp_jump_metrics, compute_mesh_quality_metrics
from panel.neural import (
    build_panel_mesh,
    compact_surface_mesh,
    load_rans_mesh_smoothing_config,
    panel_state_acceptance,
    preferred_solve_device,
    solve_exact_panel_outlet,
)
from panel.p1_lifting_g2 import FixedWakePolarSolver
from panel.solver_config import load_dpanel_solver_config
from panel.universal_mesher import (
    build_planform_collar_gmsh5_mesh,
    mesh_freeass_aircraft,
)
from tools.neural.external_adapters import (
    _build_delta_wing_mesh,
    _build_optiwing3d_mesh,
    _build_prowim_wing_mesh,
    naca4_section,
)
from tools.neural.freeass_sampler import sample_freeass_aircraft_spec
from tools.web import compute_devices

REPO_ROOT = Path(__file__).resolve().parents[2]


def estimate_half_planform_refs(xyz: np.ndarray, faces: np.ndarray) -> tuple[float, float, tuple[float, float, float]]:
    """Compute full-aircraft (S_ref, c_mac, x_qc) from either a y>=0 half-model or full-span mesh."""
    tri = xyz[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    is_half = float(xyz[:, 1].min()) >= -1e-5
    sym_mult = 2.0 if is_half else 1.0
    s_ref = float(sym_mult * 0.5 * np.sum(np.maximum(nrm[:, 2], 0.0)))
    ymax = float(xyz[:, 1].max())
    y0m = np.abs(xyz[:, 1]) <= 1e-3 * max(ymax, 1.0)
    if np.any(y0m):
        x0, x1 = float(xyz[y0m, 0].min()), float(xyz[y0m, 0].max())
    else:
        x0, x1 = float(xyz[:, 0].min()), float(xyz[:, 0].max())
    c_root = max(x1 - x0, 1e-3)
    c_mac = max(s_ref / max(2.0 * ymax, 1e-3), 1e-3)
    return max(s_ref, 1e-4), c_mac, (x0 + 0.25 * c_root, 0.0, 0.0)


def fetch_remote_v8_rans_samples(cache_json: Path, *, force_refresh: bool = False) -> dict[str, Any]:
    """Build v7_full vs v8_unif_half vs v8_curv_half meshes + Dual-P1 RANS Cp on .58 (CPU-only)."""
    if cache_json.is_file() and not force_refresh:
        return json.loads(cache_json.read_text(encoding="utf-8"))

    remote_py = r'''
import json
from pathlib import Path
import numpy as np
from panel.universal_mesher import slice_surface_universal, build_planform_collar_gmsh5_mesh, _make_fast_xy_skin_evaluator
from panel.mesh_quality import compute_mesh_quality_metrics
from panel.neural import project_surface_rans_to_panel
from tools.neural.blendednet_io import read_blendednet_vtk, load_blendednet_cases
from tools.neural.external_adapters import read_su2_surface_vtu

data_root = Path("/mnt/sda/zyx/Dpanel/data")
out = {}

def _build_variants(points, faces, ref_pt=(0.0, 0.0, 0.0), surf=None, kink_y=None):
    # 1) v7 full-model baseline (3000 full faces, flat_coarsen_factor=1.0)
    pts = np.asarray(points, dtype=np.float64)
    fcs = np.asarray(faces, dtype=np.int64)
    # Use slice_surface_universal for v8_curv_half (default!), plus explicit v7_full & v8_unif_half
    x_v8, f_v8, m_v8 = slice_surface_universal(pts, fcs, method="gmsh5_collar_frontal", kink_y=kink_y, half_model=True, return_meta=True)
    # Build v7_full (target_faces=3000, half_model=False) via temporary flat_coarsen override
    p_tris = pts[fcs]
    pos_m = p_tris[:, :, 1].max(axis=1) >= -1e-6
    p_tris = p_tris[pos_m]
    y_max_raw = float(pts[:, 1].max())
    # Probe to exact y_max_raw (avoiding trimming the outer envelope)
    y_probe = np.linspace(0.0, y_max_raw, 221)
    y_eps = max(1e-6 * y_max_raw, 1e-8)
    band = max(0.012 * y_max_raw, 1e-4)
    t_ymin = p_tris[:, :, 1].min(axis=1)
    t_ymax = p_tris[:, :, 1].max(axis=1)
    pf = []
    for i_y, y in enumerate(y_probe):
        yq = min(float(y), y_max_raw - y_eps) if i_y == len(y_probe) - 1 else float(y)
        hit = p_tris[(t_ymin <= yq + 1e-9) & (t_ymax >= yq - 1e-9)]
        if len(hit) == 0:
            hit = p_tris[np.abs(0.5 * (t_ymin + t_ymax) - yq) <= band]
        xs = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            ya, yb = hit[:, a, 1], hit[:, b, 1]
            cr = ((ya <= yq) & (yb >= yq)) | ((yb <= yq) & (ya >= yq))
            if np.any(cr):
                dy = yb[cr] - ya[cr]
                t = np.where(np.abs(dy) > 1e-12, (yq - ya[cr]) / np.where(np.abs(dy) > 1e-12, dy, 1.0), 0.5)
                t = np.clip(t, 0.0, 1.0)
                xs.append(hit[cr, a, 0] + t * (hit[cr, b, 0] - hit[cr, a, 0]))
        xa = np.concatenate(xs) if xs else hit[:, :, 0].ravel()
        pf.append((float(xa.min()), float(xa.max())))
    pf = np.asarray(pf, dtype=np.float64)
    cr_raw = max(float(pf[0, 1] - pf[0, 0]), 1e-4)
    cr_v = np.cross(p_tris[:, 1] - p_tris[:, 0], p_tris[:, 2] - p_tris[:, 0])
    pn = cr_v / np.maximum(np.linalg.norm(cr_v, axis=1, keepdims=True), 1e-30)
    ev = _make_fast_xy_skin_evaluator(p_tris[pn[:, 2] > 0.05], p_tris[pn[:, 2] < -0.05], cr_raw, 0.0022)
    raw_area_half_z = float(0.5 * np.sum(np.maximum(cr_v[:, 2], 0.0)))
    x_v7, f_v7, m_v7 = build_planform_collar_gmsh5_mesh(
        y_probe, pf[:, 0], pf[:, 1], ev, target_faces=3000, half_model=False,
        flat_coarsen_factor=1.0, kink_y=kink_y, cap_bulge=0.0, exact_envelope=True, return_meta=True,
    )
    x_u8, f_u8, m_u8 = build_planform_collar_gmsh5_mesh(
        y_probe, pf[:, 0], pf[:, 1], ev, target_faces=1500, half_model=True,
        flat_coarsen_factor=1.0, kink_y=kink_y, cap_bulge=0.0, exact_envelope=True, return_meta=True,
    )

    res = {
        "raw_y_max": y_max_raw,
        "raw_area_half_z": raw_area_half_z,
        "raw_s_ref": float(2.0 * raw_area_half_z),
        "raw_c_ref": float(max(2.0 * raw_area_half_z / max(2.0 * y_max_raw, 1e-6), 1e-4)),
        "raw_x0": float(pf[0, 0]),
        "raw_c_root": float(cr_raw),
    }
    for tag, xv, fv, mv in [("v7_full", x_v7, f_v7, m_v7), ("v8_unif_half", x_u8, f_u8, m_u8), ("v8_curv_half", x_v8, f_v8, m_v8)]:
        cp_p, _, diag = project_surface_rans_to_panel(
            surf["face_centers"], surf["face_normals"], surf["face_areas"],
            surf["face_cp"], surf["face_cf"], xv, fv,
            src_points=surf["points"], src_faces=surf["faces"],
            src_point_cp=surf["cp"], src_point_cf=surf["cf"],
            ref_point=ref_pt, preserve_loads=True, return_diagnostics=True,
        )
        res[tag] = {
            "xyz": np.round(xv, 5).tolist(),
            "faces": fv.tolist(),
            "cp_rans": np.round(cp_p, 5).tolist(),
            "loads_conserved": bool(diag.get("loads_conserved", False)),
            "projection_method_actual": str(diag.get("projection_method_actual", "")),
            "q": compute_mesh_quality_metrics(xv, fv),
            "meta": {k: mv[k] for k in ("y_tip_ratio", "y_collar_ratio", "tip_closure_mode", "half_stats") if k in mv},
        }
    return res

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
        ver_out = _build_variants(surf["points"], surf["faces"], (0.0, 0.0, 0.0), surf=surf)
        if gn == "geom_033":
            for tf in (800, 1100, 1650):
                xtf, ftf = slice_surface_universal(surf["points"], surf["faces"], method="gmsh5_collar_frontal", target_faces=tf, half_model=True)
                ver_out[f"v8_tf{tf}"] = {"xyz": np.round(xtf, 5).tolist(), "faces": ftf.tolist(), "q": compute_mesh_quality_metrics(xtf, ftf)}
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
    rp = tuple(float(v) for v in r["ref_point"])
    ver_out = _build_variants(surf["points"], surf["faces"], rp, surf=surf, kink_y=bw2 * ymax)
    lr = r["loads_rans"]
    dd_out.append({
        "geom_name": r["geom_name"],
        "bw2": bw2,
        "sw1": float(r.get("design_vars", {}).get("SW1", 0.0)),
        "alpha_deg": float(r.get("alpha_deg", 12.0)),
        "mach": float(r.get("mach", 0.3)),
        "s_ref": float(r["ref_area"]),
        "c_ref": float(r["ref_chord"]),
        "ref_point": list(rp),
        "cl_rans": float(lr["CL"]),
        "cd_rans": float(lr["CD"]),
        "cmy_rans": float(lr["CMy"]),
        **ver_out,
    })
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
    cmd_str = f"cd {shlex.quote(repo_dir)} && PYTHONPATH={shlex.quote(repo_dir)} CUDA_VISIBLE_DEVICES='' {shlex.quote(py_bin)} -B -"
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", ssh_target, cmd_str],
        input=remote_py,
        text=True,
        capture_output=True,
        timeout=300,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Remote v8 sample fetch failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout[-600:]}")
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
            cm, _, _ = solve_active_wakes(
                cm, 4.0, kutta=scfg.free_wake.kutta, assembly_device=device, solve_device=preferred_solve_device(device)
            )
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


def _model_surface_view(pm) -> tuple[np.ndarray, np.ndarray]:
    if getattr(pm, "half_model", False) and pm.n_half_vertices is not None and pm.n_half_faces is not None:
        return pm.xyz[: int(pm.n_half_vertices)], pm.faces[: int(pm.n_half_faces)]
    return pm.xyz, pm.faces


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
    x_surf, f_surf = _model_surface_view(pm)
    n_surf_f = len(f_surf)
    out: dict[str, Any] = {
        "half_model": bool(getattr(pm, "half_model", False)),
        "n_half_faces": int(n_surf_f),
        "n_solver_faces": int(len(pm.faces)),
        "wake_groups": int(len(getattr(pm, "groups", []))),
    }
    if run_fixed:
        t_fix = time.perf_counter()
        if fixed_polar_solver is not None:
            st_fix = fixed_polar_solver.solve(float(alpha_deg))
            acc_fix, reason_fix, _ = panel_state_acceptance(st_fix, "fixed")
            cp_fix = np.asarray(st_fix["cp"], dtype=np.float64)[:n_surf_f]
        else:
            _, st_fix, _, out_fix = solve_exact_panel_outlet(
                pm,
                float(alpha_deg),
                mach=float(mach),
                wake_mode="fixed",
                assembly_device=device,
                solve_device="auto",
                solver_config=scfg,
            )
            acc_fix, reason_fix, _ = panel_state_acceptance(st_fix, "fixed")
            cp_fix = out_fix.cp[0].detach().cpu().numpy()[:n_surf_f]
        le_fix = compute_le_cp_jump_metrics(x_surf, f_surf, cp_fix)
        out["fixed"] = {
            "accepted": bool(acc_fix),
            "reason": reason_fix,
            "CL": round(float(st_fix["CL"]), 5),
            "CD_pressure": round(float(st_fix["CD_pressure"]), 5),
            "CDi": round(float(st_fix.get("CDi", float("nan"))), 5),
            "CM_y": round(float(st_fix["CM_y"]), 5),
            "p90_le_dcp": round(float(le_fix["p90_le_dcp"]), 4),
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
            solve_device="auto",
            solver_config=scfg,
        )
        acc_fw, reason_fw, _ = panel_state_acceptance(st_fw, "free_filament")
        cp_fw = out_fw.cp[0].detach().cpu().numpy()[:n_surf_f]
        le_fw = compute_le_cp_jump_metrics(x_surf, f_surf, cp_fw)
        out["free_filament"] = {
            "accepted": bool(acc_fw),
            "status": reason_fw,
            "iters": int(st_fw.get("free_wake_iterations", len(st_fw.get("history", [])))),
            "CL": round(float(st_fw["CL"]), 5),
            "CD_pressure": round(float(st_fw["CD_pressure"]), 5),
            "CDi": round(float(st_fw.get("CDi", float("nan"))), 5),
            "CM_y": round(float(st_fw["CM_y"]), 5),
            "p90_le_dcp": round(float(le_fw["p90_le_dcp"]), 4),
            "sec": round(time.perf_counter() - t_fw, 3),
        }
        if keep_cp:
            out["free_filament"]["cp"] = np.round(cp_fw, 5).tolist()
    return out


def tri_size_and_ar(xyz: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tri = xyz[faces]
    e0 = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)
    e1 = np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1)
    e2 = np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)
    emax = np.maximum(np.maximum(e0, e1), e2)
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    ar = (emax * emax) / np.maximum(area2, 1e-24)
    return ar, (e0 + e1 + e2) / 3.0


def envelope_ratios(xyz: np.ndarray, faces: np.ndarray, *, ref_y_max: float, ref_area_half_z: float) -> tuple[float, float]:
    """Return (span_ratio, projected_area_ratio) relative to the exact outer envelope."""
    tri = np.asarray(xyz, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    nz = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2]
    is_half = float(np.asarray(xyz)[:, 1].min()) >= -1e-5
    area_half_z = float(0.5 * np.sum(np.maximum(nz, 0.0))) * (1.0 if is_half else 0.5)
    return float(np.asarray(xyz)[:, 1].max()) / max(float(ref_y_max), 1e-9), area_half_z / max(float(ref_area_half_z), 1e-9)


def plot_planform_half(ax, xyz, faces, *, title="", mode="size", cp=None, xlim=None, ylim=None, lw=0.38, y_max_ref=None):
    xyz = np.asarray(xyz, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    tri = xyz[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    mask = nrm[:, 2] >= -0.05 * np.linalg.norm(nrm, axis=1)
    if xlim is not None:
        mask &= (tri[:, :, 0].max(axis=1) >= xlim[0]) & (tri[:, :, 0].min(axis=1) <= xlim[1])
    if ylim is not None:
        mask &= (tri[:, :, 1].max(axis=1) >= ylim[0]) & (tri[:, :, 1].min(axis=1) <= ylim[1])
    sub_f = faces[mask]
    polys = xyz[sub_f][:, :, :2]
    if mode == "cp" and cp is not None:
        vals = np.asarray(cp, dtype=np.float64)[mask]
        cmap, clim = "RdYlBu_r", (-1.35, 0.55)
    elif mode == "ar":
        vals, _ = tri_size_and_ar(xyz, sub_f)
        cmap, clim = "turbo", (1.0, 6.0)
    else:
        _, em = tri_size_and_ar(xyz, sub_f)
        med = float(np.median(em)) if len(em) else 1.0
        vals = em / max(med, 1e-9)
        cmap, clim = "viridis", (0.45, 1.85)
    pc = PolyCollection(polys, array=np.clip(vals, clim[0], clim[1]), cmap=cmap, edgecolors="#101418", linewidths=lw)
    pc.set_clim(*clim)
    ax.add_collection(pc)
    if y_max_ref is not None and (ylim is None or y_max_ref <= ylim[1]):
        ax.axhline(float(y_max_ref), color="#e53e3e", ls="--", lw=1.0, alpha=0.85)
    if xlim is not None and ylim is not None:
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
    else:
        pts_u = xyz[sub_f].reshape(-1, 3)
        px = 0.03 * max(float(np.ptp(pts_u[:, 0])), 1e-3)
        y_hi = max(float(pts_u[:, 1].max()), float(y_max_ref) if y_max_ref is not None else float(pts_u[:, 1].max()))
        py = 0.04 * max(y_hi - float(pts_u[:, 1].min()), 1e-3)
        ax.set_xlim(pts_u[:, 0].min() - px, pts_u[:, 0].max() + px)
        ax.set_ylim(pts_u[:, 1].min() - py, y_hi + py)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=8.1)
    ax.tick_params(labelsize=7)
    return pc


def plot_3d_half_ortho(ax, xyz, faces, *, azim=128, elev=26, title="", cp=None, component_id=None):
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

    vis = (nrm_u @ view) > -0.10
    sub_f = faces[vis]
    sub_tri = xyz[sub_f]
    order = np.argsort(sub_tri.mean(axis=1) @ view)
    sub_f = sub_f[order]
    sub_tri = sub_tri[order]

    proj_u = sub_tri @ right
    proj_v = sub_tri @ up
    polys = np.stack([proj_u, proj_v], axis=-1)
    if component_id is not None:
        cid_sub = np.asarray(component_id, dtype=np.int64)[vis][order] % 10
        vals = cid_sub.astype(np.float64)
        cmap, clim = "tab10", (-0.5, 9.5)
    elif cp is not None:
        cp_sub = np.asarray(cp, dtype=np.float64)[vis][order]
        vals = np.clip(cp_sub, -1.25, 0.60)
        cmap, clim = "RdYlBu_r", (-1.25, 0.60)
    else:
        _, emean = tri_size_and_ar(xyz, sub_f)
        med_e = float(np.median(emean)) if len(emean) else 1.0
        vals = np.clip(emean / max(med_e, 1e-9), 0.45, 2.10)
        cmap, clim = "viridis", (0.45, 2.10)

    pc = PolyCollection(polys, array=vals, cmap=cmap, edgecolors="#101418", linewidths=0.25)
    pc.set_clim(*clim)
    ax.add_collection(pc)
    pu_all, pv_all = proj_u.ravel(), proj_v.ravel()
    pad = 0.04 * max(float(np.ptp(pu_all)), float(np.ptp(pv_all)), 1e-3)
    ax.set_xlim(pu_all.min() - pad, pu_all.max() + pad)
    ax.set_ylim(pv_all.min() - pad, pv_all.max() + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title(title, fontsize=8.0)
    return pc


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "models/rans_head/20261222_half_exact_envelope_v8")
    ap.add_argument("--samples-cache", type=Path, default=None, help="Optional fallback sample JSON path")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--refresh-remote", action="store_true")
    ap.add_argument("--compact", action="store_true", help="Compact verification: full v7/v8 on geom_033 + 4 freeAss free-wake + 4 polars")
    ap.add_argument("--meshes-only", action="store_true", help="Render mesh + RANS Cp sheets (fig1-fig3) in ~15s without running free-wake solves")
    args = ap.parse_args()

    t_start = time.perf_counter()
    out_dir = args.out.resolve()
    out_dir.relative_to(REPO_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    rcfg = load_rans_mesh_smoothing_config()
    scfg = load_dpanel_solver_config()
    cache_path = args.samples_cache.resolve() if args.samples_cache else (out_dir / "remote_rans_v8_samples.json")
    used_fallback_samples = False
    try:
        samples = fetch_remote_v8_rans_samples(cache_path, force_refresh=args.refresh_remote)
        samples_source = str(cache_path.relative_to(REPO_ROOT)) if cache_path.is_relative_to(REPO_ROOT) else str(cache_path)
    except Exception as exc:
        fallback_p = REPO_ROOT / "models/rans_head/20261222_gmsh5_half_curv_v8/remote_rans_v8_samples.json"
        if not fallback_p.is_file():
            raise
        used_fallback_samples = True
        print(f"[verify_half_curv_v8_freewake] Remote sample fetch failed ({exc}); falling back to {fallback_p}", flush=True)
        samples = json.loads(fallback_p.read_text(encoding="utf-8"))
        samples_source = str(fallback_p.relative_to(REPO_ROOT))

    # Render Fig 1 (BlendedNet BWB v8 Half-Model Curvature Coarsening + Exact Envelope + Dual-P1 RANS Cp)
    fig1, axes1 = plt.subplots(3, 4, figsize=(19.0, 12.2), dpi=175)
    bwb_tag_label = "Cached v8 Curv. Half" if used_fallback_samples else "Exact-Env Curv. Half"
    for r_idx, item in enumerate(samples["blendednet"]):
        gn = item["geom_name"]
        xu, fu, qu = np.asarray(item["v8_unif_half"]["xyz"]), np.asarray(item["v8_unif_half"]["faces"]), item["v8_unif_half"]["q"]
        xc, fc, qc = np.asarray(item["v8_curv_half"]["xyz"]), np.asarray(item["v8_curv_half"]["faces"]), item["v8_curv_half"]["q"]
        cpr = np.asarray(item["v8_curv_half"]["cp_rans"])
        fv7_cnt = len(item["v7_full"]["faces"])
        red_pct = 100.0 * (1.0 - len(fc) / max(fv7_cnt, 1))
        xv7, fv7 = np.asarray(item["v7_full"]["xyz"]), np.asarray(item["v7_full"]["faces"])
        y_ref_bn = float(item.get("raw_y_max") or xv7[:, 1].max())
        tri_v7 = xv7[fv7]
        a_half_ref_bn = float(item.get("raw_area_half_z") or (0.25 * np.sum(np.maximum(np.cross(tri_v7[:, 1] - tri_v7[:, 0], tri_v7[:, 2] - tri_v7[:, 0])[:, 2], 0.0))))
        sp_u, ar_u = envelope_ratios(xu, fu, ref_y_max=y_ref_bn, ref_area_half_z=a_half_ref_bn)
        sp_c, ar_c = envelope_ratios(xc, fc, ref_y_max=y_ref_bn, ref_area_half_z=a_half_ref_bn)
        plot_planform_half(
            axes1[r_idx, 0], xu, fu, mode="size", y_max_ref=y_ref_bn,
            title=f"{gn} Uniform Half ({len(fu)}f, v7={fv7_cnt}f)\nspan={sp_u:.4f}, area={ar_u:.4f}, p95_AR={qu['p95_ar']:.2f}",
        )
        plot_planform_half(
            axes1[r_idx, 1], xc, fc, mode="size", y_max_ref=y_ref_bn,
            title=f"{gn} {bwb_tag_label} ({len(fc)}f, -{red_pct:.0f}%)\nspan={sp_c:.4f}, area={ar_c:.4f}, p95_AR={qc['p95_ar']:.2f}",
        )
        ymax = float(xc[:, 1].max())
        y0m = np.abs(xc[:, 1]) <= 1e-3 * max(ymax, 1.0)
        x0_min, x0_max = float(xc[y0m, 0].min()), float(xc[y0m, 0].max())
        cr = x0_max - x0_min
        plot_planform_half(
            axes1[r_idx, 2], xc, fc, mode="size", y_max_ref=y_ref_bn,
            xlim=(x0_min - 0.02 * cr, x0_min + 0.58 * cr),
            ylim=(0.0, min(0.45 * ymax, 0.45 * cr)),
            title=f"{gn} Zoom: Fine LE Collar -> Sparse Flat Centerbody",
        )
        plot_planform_half(
            axes1[r_idx, 3], xc, fc, mode="cp", cp=cpr, y_max_ref=y_ref_bn,
            title=f"{gn} Dual-P1 RANS Cp on Half-Model\nα={item['case_info']['alpha_deg']:.1f}°, M={item['case_info']['mach']:.2f} (dashed red = ref y_max)",
        )
    fallback_note = " [pre-fix .58 cached samples]" if used_fallback_samples else ""
    fig1.suptitle(f"Half-Model (y >= 0) + Flat-Zone Curvature Coarsening — BlendedNet BWBs{fallback_note}\nSamples: {samples_source}", fontsize=12.5, fontweight="bold")
    fig1.tight_layout(rect=[0, 0, 1, 0.955])
    fig1.savefig(out_dir / "fig1_bwb_half_curv_v8.png")
    plt.close(fig1)

    if args.meshes_only:
        dd0 = samples["double_delta"][0]
        x_dd8 = np.asarray(dd0["v8_curv_half"]["xyz"], dtype=np.float64)
        f_dd8 = np.asarray(dd0["v8_curv_half"]["faces"], dtype=np.int64)
        x_dd7 = np.asarray(dd0["v7_full"]["xyz"], dtype=np.float64)
        f_dd7 = np.asarray(dd0["v7_full"]["faces"], dtype=np.int64)
        y_ref_dd = float(dd0.get("raw_y_max") or x_dd7[:, 1].max())
        tri_dd7 = x_dd7[f_dd7]
        a_ref_dd = float(dd0.get("raw_area_half_z") or (0.25 * np.sum(np.maximum(np.cross(tri_dd7[:, 1] - tri_dd7[:, 0], tri_dd7[:, 2] - tri_dd7[:, 0])[:, 2], 0.0))))
        sp_dd, ar_dd = envelope_ratios(x_dd8, f_dd8, ref_y_max=y_ref_dd, ref_area_half_z=a_ref_dd)
        ow_raw = samples["optiwing3d_raw"]
        x_ow, f_ow = _build_optiwing3d_mesh(np.asarray(ow_raw["coords"], dtype=np.float64), np.asarray(ow_raw["span_stations"], dtype=np.float64))
        q_ow = compute_mesh_quality_metrics(x_ow, f_ow)
        x_pw, f_pw = _build_prowim_wing_mesh(0.748, 0.240)
        q_pw = compute_mesh_quality_metrics(x_pw, f_pw)
        sp_pw, ar_pw = envelope_ratios(x_pw, f_pw, ref_y_max=0.748, ref_area_half_z=0.748 * 0.240)

        fig2, axes2 = plt.subplots(2, 4, figsize=(19.0, 9.6), dpi=175)
        for c_off, sw in ((0, 75), (2, 65)):
            bh = 1.0 / math.tan(math.radians(sw))
            xd, fd = _build_delta_wing_mesh(sw, "0010", c_root=1.0, b_half=bh)
            qd = compute_mesh_quality_metrics(xd, fd)
            sp_d, ar_d = envelope_ratios(xd, fd, ref_y_max=bh, ref_area_half_z=0.5 * bh)
            plot_planform_half(axes2[0, c_off], xd, fd, mode="size", y_max_ref=bh, title=f"Delta {sw}° Exact Apex Half ({len(fd)}f)\nspan={sp_d:.4f}, area={ar_d:.4f}, p95_AR={qd['p95_ar']:.2f}")
            plot_planform_half(axes2[0, c_off + 1], xd, fd, mode="ar", y_max_ref=bh, title=f"Delta {sw}° Aspect Ratio Map\nAR>15={qd['pct_ar_gt_15']:.1f}%, med_AR={qd['median_ar']:.2f}")
        plot_planform_half(axes2[1, 0], x_dd8, f_dd8, mode="size", y_max_ref=y_ref_dd, title=f"Double-Delta {dd0['geom_name']} ({len(f_dd8)}f)\nspan={sp_dd:.4f}, area={ar_dd:.4f}, p95_AR={dd0['v8_curv_half']['q']['p95_ar']:.2f}")
        plot_planform_half(axes2[1, 1], x_dd8, f_dd8, mode="cp", cp=np.asarray(dd0["v8_curv_half"]["cp_rans"]), y_max_ref=y_ref_dd, title=f"Double-Delta RANS Cp\nα={dd0['alpha_deg']:.1f}°, CL_rans={dd0['cl_rans']:.3f}")
        plot_planform_half(axes2[1, 2], x_ow, f_ow, mode="size", title=f"OptiWing3D Half-Model ({len(f_ow)}f)\np95_AR={q_ow['p95_ar']:.2f}, area_jmp={q_ow['p99_area_jump']:.2f}")
        plot_planform_half(axes2[1, 3], x_pw, f_pw, mode="size", y_max_ref=0.748, title=f"PROWIM Half-Model ({len(f_pw)}f)\nspan={sp_pw:.4f}, area={ar_pw:.4f}, p95_AR={q_pw['p95_ar']:.2f}")
        fig2.suptitle("Exact-Envelope Half-Models: 75°/65° Exact-Apex Deltas, Double-Delta, OptiWing3D & PROWIM (dashed red = exact y_max)", fontsize=12.5, fontweight="bold")
        fig2.tight_layout(rect=[0, 0, 1, 0.96])
        fig2.savefig(out_dir / "fig2_deltas_wings_half_curv_v8.png")
        plt.close(fig2)

        random_families_m = [("canard_layout", (101, 202, 303)), ("box_joined_wing", (111, 222, 333)), ("twin_boom_bridge", (121, 232, 343)), ("free_random", (401, 502, 603))]
        fig3, axes3 = plt.subplots(4, 4, figsize=(19.2, 15.2), dpi=175)
        for r_i, (fam, seeds) in enumerate(random_families_m):
            for c_i, sd in enumerate(seeds):
                spec = sample_freeass_aircraft_spec(fam, seed=sd)
                xh, fh, m_fa = mesh_freeass_aircraft(spec, half_model=True, return_meta=True)
                qh = compute_mesh_quality_metrics(xh, fh)
                plot_3d_half_ortho(
                    axes3[r_i, c_i], xh, fh, cp=None,
                    title=f"{spec['geom_id']} (S={spec['reference_area']:.1f}m², {len(fh)}f)\np95_AR={qh['p95_ar']:.2f} | wt={m_fa['half_stats']['watertight']}",
                )
                if c_i == 0:
                    cid = np.asarray(m_fa.get("face_component_id", np.zeros(len(fh), dtype=np.int64)))
                    n_c = len(np.unique(cid))
                    plot_3d_half_ortho(
                        axes3[r_i, 3], xh, fh, component_id=cid,
                        title=f"{spec['geom_id']} Component-ID Partition\nK={n_c} instances (feature mask only)",
                    )
        fig3.suptitle("Random Parametric freeAss Half-Models (y >= 0) + Instance-Level Component-ID Partition (Col 4)", fontsize=12.5, fontweight="bold")
        fig3.tight_layout(rect=[0, 0, 1, 0.97])
        fig3.savefig(out_dir / "fig3_freeass_random_families_v8.png")
        plt.close(fig3)
        print(f"[verify_half_curv_v8_freewake --meshes-only] DONE in {time.perf_counter()-t_start:.2f}s -> {out_dir}", flush=True)
        return

    report: dict[str, Any] = {
        "samples_source": samples_source,
        "rans_smoothing_version": rcfg.config_version,
        "mesher_version": rcfg.surface_meshing.mesher_version,
        "half_model": rcfg.surface_meshing.half_model,
        "flat_coarsen_factor": rcfg.surface_meshing.flat_coarsen_factor,
        "target_faces_single": rcfg.surface_meshing.target_faces_single,
        "target_faces_multi": rcfg.surface_meshing.target_faces_multi,
        "device": args.device,
        "single_body_v7_vs_v8": {},
        "random_freeass_families": {},
    }

    # ------------------------------------------------------------------
    # 1. Single-Body RANS Datasets: v7_full vs v8_unif_half vs v8_curv_half (locked refs!)
    # ------------------------------------------------------------------
    bn_rows = []
    bwb033_models: dict[str, Any] = {}
    bwb033_refs: tuple[float, float, tuple[float, float, float]] | None = None
    for item in samples["blendednet"]:
        ci = item["case_info"]
        # Lock dataset reference quantities ONCE from raw_s_ref or baseline v7_full (never per refinement level)
        if "raw_s_ref" in item and "raw_c_ref" in item:
            s_ref_lock = float(item["raw_s_ref"])
            c_mac_lock = float(item["raw_c_ref"])
            r_pt_lock = (float(item.get("raw_x0", 0.0)) + 0.25 * float(item.get("raw_c_root", c_mac_lock)), 0.0, 0.0)
        else:
            s_ref_lock, c_mac_lock, r_pt_lock = estimate_half_planform_refs(
                np.asarray(item["v7_full"]["xyz"], dtype=np.float64),
                np.asarray(item["v7_full"]["faces"], dtype=np.int64),
            )
        if item["geom_name"] == "geom_033":
            bwb033_refs = (s_ref_lock, c_mac_lock, r_pt_lock)
        xv7 = np.asarray(item["v7_full"]["xyz"], dtype=np.float64)
        fv7 = np.asarray(item["v7_full"]["faces"], dtype=np.int64)
        y_ref_bn = float(item.get("raw_y_max") or xv7[:, 1].max())
        tri_v7 = xv7[fv7]
        a_ref_bn = float(item.get("raw_area_half_z") or (0.25 * np.sum(np.maximum(np.cross(tri_v7[:, 1] - tri_v7[:, 0], tri_v7[:, 2] - tri_v7[:, 0])[:, 2], 0.0))))

        row_v: dict[str, Any] = {
            "geom_name": item["geom_name"],
            "tag": item["tag"],
            "case_info": ci,
            "locked_refs": {"s_ref": s_ref_lock, "c_ref": c_mac_lock, "ref_point": list(r_pt_lock), "raw_y_max": y_ref_bn},
        }
        for vtag in ("v7_full", "v8_unif_half", "v8_curv_half"):
            xv = np.asarray(item[vtag]["xyz"], dtype=np.float64)
            fv = np.asarray(item[vtag]["faces"], dtype=np.int64)
            sp_r, ar_r = envelope_ratios(xv, fv, ref_y_max=y_ref_bn, ref_area_half_z=a_ref_bn)
            pm = build_panel_model(xv, fv, ref_area=s_ref_lock, ref_chord=c_mac_lock, ref_point=r_pt_lock, device=args.device)
            run_fw_bn = (not args.compact) or (item["geom_name"] == "geom_033") or (vtag == "v8_curv_half")
            res = solve_dpanel_pair(
                pm, alpha_deg=ci["alpha_deg"], mach=min(ci["mach"], 0.68),
                run_free_wake=run_fw_bn, keep_cp=(item["geom_name"] == "geom_033"), device=args.device,
            )
            res["mesh_quality"] = item[vtag]["q"]
            res["span_ratio"] = round(sp_r, 5)
            res["area_ratio"] = round(ar_r, 5)
            res["loads_conserved"] = item[vtag]["loads_conserved"]
            row_v[vtag] = res
            if item["geom_name"] == "geom_033":
                bwb033_models[vtag] = pm
        bn_rows.append(row_v)
        v7_fw_s = f"{row_v['v7_full']['free_filament']['sec']:.3f}s" if "free_filament" in row_v["v7_full"] else "fixed-only"
        dcl_s = f"{abs(row_v['v8_curv_half']['free_filament']['CL'] - row_v['v7_full']['free_filament']['CL']):.4f}" if "free_filament" in row_v["v7_full"] else "n/a"
        print(
            f"[BWB {item['geom_name']}] v7_full={row_v['v7_full']['n_half_faces']}f ({v7_fw_s}) -> "
            f"v8_unif_half={row_v['v8_unif_half']['n_half_faces']}f -> "
            f"v8_curv_half={row_v['v8_curv_half']['n_half_faces']}f ({row_v['v8_curv_half']['free_filament']['sec']:.3f}s, "
            f"p95_AR={row_v['v8_curv_half']['mesh_quality']['p95_ar']:.2f}, L1={row_v['v8_curv_half']['free_filament']['accepted']}, "
            f"ΔCL={dcl_s})",
            flush=True,
        )
    report["single_body_v7_vs_v8"]["blendednet"] = bn_rows

    # Deltas (75 deg & 65 deg), Double-Delta, OptiWing3D, PROWIM
    delta_plot_data: dict[str, Any] = {}
    delta_rep = []
    for sw in (75, 65):
        bh = 1.0 / math.tan(math.radians(sw))
        x_d8, f_d8 = _build_delta_wing_mesh(sw, "0010", c_root=1.0, b_half=bh)
        q_d8 = compute_mesh_quality_metrics(x_d8, f_d8)
        sp_d8, ar_d8 = envelope_ratios(x_d8, f_d8, ref_y_max=bh, ref_area_half_z=0.5 * bh)
        pm_d8 = build_panel_model(x_d8, f_d8, ref_area=bh, ref_chord=2.0 / 3.0, ref_point=(0.5, 0.0, 0.0), device=args.device)
        res_d8 = solve_dpanel_pair(pm_d8, alpha_deg=12.0, mach=0.10, keep_cp=True, device=args.device)
        cp_d8 = np.asarray(res_d8["free_filament"].pop("cp"), dtype=np.float64)
        res_d8["fixed"].pop("cp", None)
        res_d8["mesh_quality"] = q_d8
        res_d8["span_ratio"] = round(sp_d8, 5)
        res_d8["area_ratio"] = round(ar_d8, 5)
        delta_rep.append({"sweep_deg": sw, **res_d8})
        delta_plot_data[f"sw{sw}"] = (x_d8, f_d8, cp_d8, q_d8, res_d8, bh)
    report["single_body_v7_vs_v8"]["pure_deltas"] = delta_rep

    dd0 = samples["double_delta"][0]
    x_dd8 = np.asarray(dd0["v8_curv_half"]["xyz"], dtype=np.float64)
    f_dd8 = np.asarray(dd0["v8_curv_half"]["faces"], dtype=np.int64)
    x_dd7 = np.asarray(dd0["v7_full"]["xyz"], dtype=np.float64)
    f_dd7 = np.asarray(dd0["v7_full"]["faces"], dtype=np.int64)
    y_ref_dd = float(dd0.get("raw_y_max") or x_dd7[:, 1].max())
    tri_dd7 = x_dd7[f_dd7]
    a_ref_dd = float(dd0.get("raw_area_half_z") or (0.25 * np.sum(np.maximum(np.cross(tri_dd7[:, 1] - tri_dd7[:, 0], tri_dd7[:, 2] - tri_dd7[:, 0])[:, 2], 0.0))))
    sp_dd, ar_dd = envelope_ratios(x_dd8, f_dd8, ref_y_max=y_ref_dd, ref_area_half_z=a_ref_dd)
    pm_dd8 = build_panel_model(x_dd8, f_dd8, ref_area=dd0["s_ref"], ref_chord=dd0["c_ref"], ref_point=tuple(dd0["ref_point"]), device=args.device)
    res_dd8 = solve_dpanel_pair(pm_dd8, alpha_deg=dd0["alpha_deg"], mach=dd0["mach"], device=args.device)
    res_dd8["mesh_quality"] = dd0["v8_curv_half"]["q"]
    res_dd8["span_ratio"] = round(sp_dd, 5)
    res_dd8["area_ratio"] = round(ar_dd, 5)
    res_dd8["v7_full_faces"] = len(dd0["v7_full"]["faces"])
    report["single_body_v7_vs_v8"]["double_delta"] = res_dd8

    ow_raw = samples["optiwing3d_raw"]
    x_ow, f_ow = _build_optiwing3d_mesh(np.asarray(ow_raw["coords"], dtype=np.float64), np.asarray(ow_raw["span_stations"], dtype=np.float64))
    q_ow = compute_mesh_quality_metrics(x_ow, f_ow)
    s_ow, c_ow, rp_ow = estimate_half_planform_refs(x_ow, f_ow)
    pm_ow = build_panel_model(x_ow, f_ow, ref_area=s_ow, ref_chord=c_ow, ref_point=rp_ow, device=args.device)
    res_ow = solve_dpanel_pair(pm_ow, alpha_deg=ow_raw["alpha_deg"], mach=min(ow_raw["mach"], 0.68), keep_cp=True, device=args.device)
    cp_ow = np.asarray(res_ow["free_filament"].pop("cp"), dtype=np.float64)
    res_ow["fixed"].pop("cp", None)
    res_ow["mesh_quality"] = q_ow
    report["single_body_v7_vs_v8"]["optiwing3d"] = res_ow

    x_pw, f_pw = _build_prowim_wing_mesh(0.748, 0.240)
    q_pw = compute_mesh_quality_metrics(x_pw, f_pw)
    sp_pw, ar_pw = envelope_ratios(x_pw, f_pw, ref_y_max=0.748, ref_area_half_z=0.748 * 0.240)
    pm_pw = build_panel_model(x_pw, f_pw, ref_area=2.0 * 0.748 * 0.240, ref_chord=0.240, ref_point=(0.06, 0.0, 0.0), device=args.device)
    res_pw = solve_dpanel_pair(pm_pw, alpha_deg=6.0, mach=0.12, device=args.device)
    res_pw["mesh_quality"] = q_pw
    res_pw["span_ratio"] = round(sp_pw, 5)
    res_pw["area_ratio"] = round(ar_pw, 5)
    report["single_body_v7_vs_v8"]["prowim"] = res_pw

    # ------------------------------------------------------------------
    # 2. Random Parametric freeAss Sampling (3 Random Seeds x 4 Families = 12 Distinct Aircraft!)
    # ------------------------------------------------------------------
    random_families = [
        ("canard_layout", (101, 202, 303)),
        ("box_joined_wing", (111, 222, 333)),
        ("twin_boom_bridge", (121, 232, 343)),
        ("free_random", (401, 502, 603)),
    ]
    freeass_vis_grid: dict[str, list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict, dict]]] = {}
    freeass_polar_models: dict[str, Any] = {}
    free_times_v8: list[float] = []
    mesh_times_fa: list[float] = []

    for fam, seeds in random_families:
        fam_rows = []
        vis_list = []
        for idx_s, sd in enumerate(seeds):
            spec = sample_freeass_aircraft_spec(fam, seed=sd)
            tm0 = time.perf_counter()
            x_fa, f_fa, meta_fa = mesh_freeass_aircraft(spec, half_model=True, return_meta=True)
            t_mesh = time.perf_counter() - tm0
            mesh_times_fa.append(t_mesh)
            q_fa = compute_mesh_quality_metrics(x_fa, f_fa)
            cid_fa = np.asarray(meta_fa.get("face_component_id", np.zeros(len(f_fa), dtype=np.int64)), dtype=np.int64)
            pm_fa = build_panel_model(
                x_fa,
                f_fa,
                ref_area=float(spec["reference_area"]),
                ref_chord=float(spec["reference_chord"]),
                ref_point=tuple(float(v) for v in spec.get("reference_point", [0.0, 0.0, 0.0])),
                declared_te_polylines=meta_fa["declared_te_polylines"],
                device=args.device,
            )
            if idx_s == 0:
                freeass_polar_models[fam] = (pm_fa, spec)
            run_fw_fa = (not args.compact) or (idx_s == 0)
            r_fa = solve_dpanel_pair(pm_fa, alpha_deg=6.0, mach=0.20, run_free_wake=run_fw_fa, keep_cp=run_fw_fa, device=args.device)
            if run_fw_fa:
                free_times_v8.append(r_fa["free_filament"]["sec"])
                cp_fa = np.asarray(r_fa["free_filament"].pop("cp"), dtype=np.float64)
            else:
                cp_fa = None
            r_fa["fixed"].pop("cp", None)
            x_h, f_h = _model_surface_view(pm_fa)
            rec_fa = {
                "geom_id": spec["geom_id"],
                "sampler_source": spec["sampler_source"],
                "scale_m": round(float(spec["scale_m"]), 3),
                "reference_area": round(float(spec["reference_area"]), 3),
                "counts": spec["counts"],
                "n_component_ids": int(len(np.unique(cid_fa))),
                "watertight_half": bool(meta_fa["half_stats"]["watertight"]),
                "y0_pinch_edges": int(meta_fa["half_stats"].get("y0_pinch_edges", 0)),
                "min_y": round(float(x_h[:, 1].min()), 6),
                "mesh_sec": round(t_mesh, 3),
                "mesh_quality": q_fa,
                **r_fa,
            }
            fam_rows.append(rec_fa)
            vis_list.append((spec["geom_id"], x_h, f_h, cp_fa, cid_fa, q_fa, rec_fa))
            fw_log = (
                f"fw({r_fa['free_filament']['status']}) CL={r_fa['free_filament']['CL']:.4f} CDp={r_fa['free_filament']['CD_pressure']*1e4:.1f}cts ({r_fa['free_filament']['sec']:.3f}s)"
                if run_fw_fa
                else f"fixed({r_fa['fixed']['reason']}) CL={r_fa['fixed']['CL']:.4f} ({r_fa['fixed']['sec']:.3f}s)"
            )
            print(
                f"[Random freeAss] {spec['geom_id']:26s} ({spec['sampler_source']}): "
                f"Sref={spec['reference_area']:5.2f}m² | F_half={len(f_h):4d} ({t_mesh:.2f}s, p95_AR={q_fa['p95_ar']:.2f}, K={rec_fa['n_component_ids']}) | {fw_log}",
                flush=True,
            )
        report["random_freeass_families"][fam] = fam_rows
        freeass_vis_grid[fam] = vis_list

    # Also measure one v7 full-model freeAss aircraft without curvature coarsening for direct runtime & face ratio benchmark
    spec_bench = freeass_polar_models["canard_layout"][1]
    x_fa_v7, f_fa_v7, meta_fa_v7 = mesh_freeass_aircraft(
        spec_bench, half_model=False, target_faces=7600, flat_coarsen_factor=1.0, return_meta=True
    )
    pm_fa_v7 = build_panel_model(
        x_fa_v7,
        f_fa_v7,
        ref_area=float(spec_bench["reference_area"]),
        ref_chord=float(spec_bench["reference_chord"]),
        ref_point=tuple(float(v) for v in spec_bench.get("reference_point", [0.0, 0.0, 0.0])),
        declared_te_polylines=meta_fa_v7["declared_te_polylines"],
        device=args.device,
    )
    r_fa_v7 = solve_dpanel_pair(pm_fa_v7, alpha_deg=6.0, mach=0.20, device=args.device)

    # ------------------------------------------------------------------
    # 3. Metric ①: -5 deg ~ 20 deg High-Alpha Free-Wake L1 Convergence
    # ------------------------------------------------------------------
    alphas_polar = (-5.0, 0.0, 5.0, 10.0, 15.0, 20.0)
    polar_targets = [
        ("bwb_geom_033_v8", bwb033_models["v8_curv_half"], 0.30),
        ("delta_sw65_v8", build_panel_model(*_build_delta_wing_mesh(65, "0012", 1.0, 1.0 / math.tan(math.radians(65))), ref_area=1.0 / math.tan(math.radians(65)), ref_chord=2.0 / 3.0, ref_point=(0.5, 0.0, 0.0), device=args.device), 0.10),
        ("freeass_canard_v8", freeass_polar_models["canard_layout"][0], 0.20),
        ("freeass_box_wing_v8", freeass_polar_models["box_joined_wing"][0], 0.20),
    ]
    if not args.compact:
        polar_targets.extend([
            ("optiwing3d_v8", pm_ow, 0.50),
            ("freeass_twin_boom_v8", freeass_polar_models["twin_boom_bridge"][0], 0.20),
            ("freeass_free_random_v8", freeass_polar_models["free_random"][0], 0.20),
        ])
    n_tot_p = 0
    n_ok_p = 0
    polars_out: dict[str, list[dict[str, Any]]] = {}
    for lbl, pm_t, m_t in polar_targets:
        op_cache: dict = {}
        fx_pol = FixedWakePolarSolver(pm_t, kutta=scfg.free_wake.kutta, assembly_device=args.device, device=preferred_solve_device(args.device), mach=m_t)
        rows_p = []
        for a_deg in alphas_polar:
            n_tot_p += 1
            rp = solve_dpanel_pair(pm_t, alpha_deg=a_deg, mach=m_t, fixed_polar_solver=fx_pol, operator_cache=op_cache, device=args.device)
            fw = rp["free_filament"]
            if fw["accepted"]:
                n_ok_p += 1
            rows_p.append({
                "alpha_deg": a_deg,
                "fixed_CL": rp["fixed"]["CL"],
                "fixed_CDi": rp["fixed"]["CDi"],
                "free_accepted": fw["accepted"],
                "free_status": fw["status"],
                "free_iters": fw["iters"],
                "free_CL": fw["CL"],
                "free_CDp": fw["CD_pressure"],
                "free_CMy": fw["CM_y"],
                "free_sec": fw["sec"],
            })
        polars_out[lbl] = rows_p
        print(f"[Metric ① -5..20°] {lbl:24s}: L1 converged {sum(1 for r in rows_p if r['free_accepted'])}/{len(rows_p)}", flush=True)

    report["metric1_high_alpha_convergence"] = {
        "alphas_deg": list(alphas_polar),
        "total_states": n_tot_p,
        "converged_states": n_ok_p,
        "success_rate": round(n_ok_p / max(n_tot_p, 1), 4),
        "polars": polars_out,
    }

    # ------------------------------------------------------------------
    # 4. Metric ②: Grid Refinement (LOCKED refs!) & Vortex-Core Radius Robustness
    # ------------------------------------------------------------------
    bwb0 = samples["blendednet"][0]
    assert bwb033_refs is not None
    sa_lock, cm_lock, rp_lock = bwb033_refs
    grid_bwb = []
    for tf_k, tf_n in (("v8_tf800", 800), ("v8_tf1100", 1100), ("v8_tf1650", 1650)):
        xg = np.asarray(bwb0[tf_k]["xyz"], dtype=np.float64)
        fg = np.asarray(bwb0[tf_k]["faces"], dtype=np.int64)
        pm_g = build_panel_model(xg, fg, ref_area=sa_lock, ref_chord=cm_lock, ref_point=rp_lock, device=args.device)
        rg = solve_dpanel_pair(pm_g, alpha_deg=bwb0["case_info"]["alpha_deg"], mach=min(bwb0["case_info"]["mach"], 0.68), device=args.device)
        grid_bwb.append({
            "target_half_faces": tf_n,
            "n_half_faces": int(len(fg)),
            "free_accepted": bool(rg["free_filament"]["accepted"]),
            "free_status": str(rg["free_filament"]["status"]),
            "free_CL": rg["free_filament"]["CL"],
            "free_CDp": rg["free_filament"]["CD_pressure"],
            "free_CMy": rg["free_filament"]["CM_y"],
            "p90_le_dcp": rg["free_filament"]["p90_le_dcp"],
        })

    grid_fa = []
    for fac in (1.18, 1.00, 0.82):
        x_fc, f_fc, m_fc = mesh_freeass_aircraft(spec_bench, half_model=True, mesh_size_factor=fac, return_meta=True)
        pm_fc = build_panel_model(
            x_fc, f_fc,
            ref_area=float(spec_bench["reference_area"]),
            ref_chord=float(spec_bench["reference_chord"]),
            ref_point=tuple(float(v) for v in spec_bench.get("reference_point", [0.0, 0.0, 0.0])),
            declared_te_polylines=m_fc["declared_te_polylines"],
            device=args.device,
        )
        rfc = solve_dpanel_pair(pm_fc, alpha_deg=6.0, mach=0.20, device=args.device)
        grid_fa.append({
            "mesh_size_factor": fac,
            "n_half_faces": int(len(f_fc)),
            "free_accepted": bool(rfc["free_filament"]["accepted"]),
            "free_status": str(rfc["free_filament"]["status"]),
            "free_CL": rfc["free_filament"]["CL"],
            "free_CDp": rfc["free_filament"]["CD_pressure"],
        })

    core_sens = {"bwb_geom_033_v8": [], "freeass_canard_v8": []}
    op_b: dict = {}
    op_c: dict = {}
    for rc_val in (0.035, 0.050, 0.075):
        rb = solve_dpanel_pair(bwb033_models["v8_curv_half"], alpha_deg=10.0, mach=0.30, run_fixed=False, core_radius=rc_val, operator_cache=op_b, device=args.device)
        rc = solve_dpanel_pair(freeass_polar_models["canard_layout"][0], alpha_deg=8.0, mach=0.20, run_fixed=False, core_radius=rc_val, operator_cache=op_c, device=args.device)
        core_sens["bwb_geom_033_v8"].append({"core_radius": rc_val, **rb["free_filament"]})
        core_sens["freeass_canard_v8"].append({"core_radius": rc_val, **rc["free_filament"]})

    report["metric2_grid_and_core_robustness"] = {
        "grid_refinement_bwb_v8_half": grid_bwb,
        "grid_refinement_freeass_canard_v8_half": grid_fa,
        "vortex_core_sensitivity": core_sens,
    }

    # ------------------------------------------------------------------
    # 5. Metric ③ & ④: Speedup / Face Reduction & Multi-Wing Trend Consistency
    # ------------------------------------------------------------------
    bwb_v7_f = bn_rows[0]["v7_full"]["n_half_faces"]
    bwb_v8_f = bn_rows[0]["v8_curv_half"]["n_half_faces"]
    bwb_v7_t = bn_rows[0]["v7_full"]["free_filament"]["sec"]
    bwb_v8_t = bn_rows[0]["v8_curv_half"]["free_filament"]["sec"]

    fa_v7_f = int(len(f_fa_v7))
    fa_v8_f = int(report["random_freeass_families"]["canard_layout"][0]["n_half_faces"])
    fa_v7_t = float(r_fa_v7["free_filament"]["sec"])
    fa_v8_t = float(report["random_freeass_families"]["canard_layout"][0]["free_filament"]["sec"])

    all_fa_recs = [r for rows in report["random_freeass_families"].values() for r in rows]
    fw_fa_recs = [r for r in all_fa_recs if "free_filament" in r]
    fa_cl_corr = (
        float(np.corrcoef([r["fixed"]["CL"] for r in fw_fa_recs], [r["free_filament"]["CL"] for r in fw_fa_recs])[0, 1])
        if len(fw_fa_recs) >= 2
        else float("nan")
    )
    bn_cmp_rows = [r for r in bn_rows if "free_filament" in r["v7_full"] and "free_filament" in r["v8_curv_half"]]

    report["metric3_runtime_and_face_reduction"] = {
        "bwb_geom_033_faces_v7_full_to_v8_half": [bwb_v7_f, bwb_v8_f],
        "bwb_geom_033_face_reduction_pct": round(100.0 * (1.0 - bwb_v8_f / max(bwb_v7_f, 1)), 1),
        "bwb_geom_033_free_wake_sec_v7_to_v8": [bwb_v7_t, bwb_v8_t],
        "bwb_geom_033_free_wake_speedup": round(bwb_v7_t / max(bwb_v8_t, 1e-4), 2),
        "freeass_canard_faces_v7_full_to_v8_half": [fa_v7_f, fa_v8_f],
        "freeass_canard_face_reduction_pct": round(100.0 * (1.0 - fa_v8_f / max(fa_v7_f, 1)), 1),
        "freeass_canard_free_wake_sec_v7_to_v8": [fa_v7_t, fa_v8_t],
        "freeass_canard_free_wake_speedup": round(fa_v7_t / max(fa_v8_t, 1e-4), 2),
        "median_freeass_half_mesh_sec": round(float(np.median(mesh_times_fa)), 3),
        "median_freeass_free_wake_sec": round(float(np.median(free_times_v8)), 3),
    }

    report["metric4_multi_wing_and_rans_trends"] = {
        "random_freeass_12_all_half_watertight": all(r["watertight_half"] and r["min_y"] >= -1e-5 for r in all_fa_recs),
        "random_freeass_free_wake_total": int(len(fw_fa_recs)),
        "random_freeass_free_wake_accepted": sum(1 for r in fw_fa_recs if r["free_filament"]["accepted"]),
        "random_freeass_fixed_vs_free_CL_corr": round(fa_cl_corr, 5) if np.isfinite(fa_cl_corr) else None,
        "bwb_v7_vs_v8_max_free_wake_CL_diff": round(
            max(abs(r["v8_curv_half"]["free_filament"]["CL"] - r["v7_full"]["free_filament"]["CL"]) for r in bn_cmp_rows), 5
        ) if bn_cmp_rows else None,
    }

    # ------------------------------------------------------------------
    # 6. Render High-Resolution Visual Inspection Sheets into out_dir
    # ------------------------------------------------------------------
    # (Fig 1 was rendered upfront before solver loops.)
    # Fig 2: Swept Deltas (75°/65° exact apex), Cranked Double-Delta, OptiWing3D & PROWIM Half-Models + Free-Wake Cp
    fig2, axes2 = plt.subplots(2, 4, figsize=(19.0, 9.6), dpi=175)
    for c_off, sw in ((0, 75), (2, 65)):
        xd, fd, cpd, qd, rd, bh_d = delta_plot_data[f"sw{sw}"]
        plot_planform_half(
            axes2[0, c_off], xd, fd, mode="size", y_max_ref=bh_d,
            title=f"Delta {sw}° Exact Apex ({len(fd)}f)\nspan={rd['span_ratio']:.4f}, area={rd['area_ratio']:.4f}, p95_AR={qd['p95_ar']:.2f}",
        )
        plot_planform_half(
            axes2[0, c_off + 1], xd, fd, mode="cp", cp=cpd, y_max_ref=bh_d,
            title=f"Delta {sw}° Free-Wake Cp (α=12°, L1={rd['free_filament']['accepted']})\nCL={rd['free_filament']['CL']:.3f}, {rd['free_filament']['sec']:.2f}s",
        )
    plot_planform_half(
        axes2[1, 0], x_dd8, f_dd8, mode="size", y_max_ref=y_ref_dd,
        title=f"Double-Delta {dd0['geom_name']} ({len(f_dd8)}f)\nspan={res_dd8['span_ratio']:.4f}, area={res_dd8['area_ratio']:.4f}, p95_AR={dd0['v8_curv_half']['q']['p95_ar']:.2f}",
    )
    plot_planform_half(
        axes2[1, 1], x_dd8, f_dd8, mode="cp", cp=np.asarray(dd0["v8_curv_half"]["cp_rans"]), y_max_ref=y_ref_dd,
        title=f"Double-Delta RANS Cp\nα={dd0['alpha_deg']:.1f}°, CL_rans={dd0['cl_rans']:.3f}, L1={res_dd8['free_filament']['accepted']}",
    )
    plot_planform_half(
        axes2[1, 2], x_ow, f_ow, mode="size",
        title=f"OptiWing3D Half ({len(f_ow)}f)\np95_AR={q_ow['p95_ar']:.2f}, L1={res_ow['free_filament']['accepted']}",
    )
    plot_planform_half(
        axes2[1, 3], x_pw, f_pw, mode="size", y_max_ref=0.748,
        title=f"PROWIM Half ({len(f_pw)}f)\nspan={res_pw['span_ratio']:.4f}, area={res_pw['area_ratio']:.4f}, p95_AR={q_pw['p95_ar']:.2f}",
    )
    fig2.suptitle("Exact-Envelope Half-Models: 75°/65° Exact-Apex Deltas, Double-Delta, OptiWing3D & PROWIM (dashed red = exact y_max)", fontsize=12.5, fontweight="bold")
    fig2.tight_layout(rect=[0, 0, 1, 0.96])
    fig2.savefig(out_dir / "fig2_deltas_wings_half_curv_v8.png")
    plt.close(fig2)

    # Fig 3: Random Parametric freeAss Sampling — 3 Seeds + Component-ID Partition + Free-Wake Cp (4x5 Grid)
    fig3, axes3 = plt.subplots(4, 5, figsize=(22.0, 15.0), dpi=175)
    for r_i, (fam, _) in enumerate(random_families):
        vis_list = freeass_vis_grid[fam]
        for c_i in range(3):
            gid, xh, fh, cph, cidh, qh, r_fa = vis_list[c_i]
            l1_txt = f"L1={r_fa['free_filament']['accepted']}" if "free_filament" in r_fa else f"fix={r_fa['fixed']['accepted']}"
            plot_3d_half_ortho(
                axes3[r_i, c_i], xh, fh, cp=None,
                title=f"{gid} (S={r_fa['reference_area']:.1f}m², {len(fh)}f)\np95_AR={qh['p95_ar']:.2f} | {l1_txt}",
            )
        gid0, xh0, fh0, cph0, cid0, _, r_fa0 = vis_list[0]
        plot_3d_half_ortho(
            axes3[r_i, 3], xh0, fh0, component_id=cid0,
            title=f"{gid0} Component-ID Mask\nK={r_fa0['n_component_ids']} instances (features_v3)",
        )
        plot_3d_half_ortho(
            axes3[r_i, 4], xh0, fh0, cp=cph0,
            title=f"{gid0} Free-Wake Cp (α=6°)\nCL={r_fa0['free_filament']['CL']:.3f}, CDp={r_fa0['free_filament']['CD_pressure']*1e4:.0f}cts ({r_fa0['free_filament']['sec']:.2f}s)",
        )
    fig3.suptitle("Random Parametric freeAss Half-Models (y >= 0): Meshes (Cols 1-3) + Component-ID Partition (Col 4) + Free-Wake Cp (Col 5)", fontsize=12.5, fontweight="bold")
    fig3.tight_layout(rect=[0, 0, 1, 0.97])
    fig3.savefig(out_dir / "fig3_freeass_random_families_v8.png")
    plt.close(fig3)

    # Fig 4: All 4 Mandatory Free-Wake Engineering Metrics (v8 Exact-Envelope Half-Model)
    fig4, axes4 = plt.subplots(2, 2, figsize=(14.8, 10.4), dpi=175)

    # Panel (0,0): Metric ① -5..20 deg Free-Wake Polars (filled=L1 accepted, open x=L1 failed)
    ax = axes4[0, 0]
    for lbl, col in (
        ("bwb_geom_033_v8", "#1f77b4"),
        ("delta_sw65_v8", "#ff7f0e"),
        ("optiwing3d_v8", "#17becf"),
        ("freeass_canard_v8", "#2ca02c"),
        ("freeass_box_wing_v8", "#9467bd"),
        ("freeass_twin_boom_v8", "#d62728"),
        ("freeass_free_random_v8", "#8c564b"),
    ):
        if lbl not in polars_out:
            continue
        rows_p = polars_out[lbl]
        ax.plot([r["alpha_deg"] for r in rows_p], [r["free_CL"] for r in rows_p], "-", lw=1.4, color=col, alpha=0.85, label=lbl)
        ok_r = [r for r in rows_p if r["free_accepted"]]
        bad_r = [r for r in rows_p if not r["free_accepted"]]
        if ok_r:
            ax.scatter([r["alpha_deg"] for r in ok_r], [r["free_CL"] for r in ok_r], s=22, color=col, zorder=3)
        if bad_r:
            ax.scatter([r["alpha_deg"] for r in bad_r], [r["free_CL"] for r in bad_r], s=42, marker="x", color=col, zorder=4)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Alpha (deg)")
    ax.set_ylabel("Free-Wake CL (Full-Aircraft Sym=2)")
    ax.set_title(f"Metric ① High-Alpha Free-Wake L1 Convergence (-5°..20°)\nSuccess Rate: {n_ok_p}/{n_tot_p} ({100.0*n_ok_p/max(n_tot_p,1):.1f}%) [o=L1 pass, x=fail]", fontsize=9.2)
    ax.legend(fontsize=7.3, ncol=2)

    # Panel (0,1): Metric ② Grid Refinement (LOCKED refs) & Core-Radius Stability
    ax = axes4[0, 1]
    ax.plot([g["n_half_faces"] for g in grid_bwb], [g["free_CL"] for g in grid_bwb], "-", lw=1.6, color="#1f77b4", label="BWB geom_033 Half-Model (locked ref)")
    for g in grid_bwb:
        ax.scatter([g["n_half_faces"]], [g["free_CL"]], marker=("s" if g["free_accepted"] else "x"), s=46, color="#1f77b4", zorder=4)
    ax.plot([g["n_half_faces"] for g in grid_fa], [g["free_CL"] for g in grid_fa], "-", lw=1.6, color="#2ca02c", label="freeAss Canard Half-Model (locked ref)")
    for g in grid_fa:
        ax.scatter([g["n_half_faces"]], [g["free_CL"]], marker=("o" if g["free_accepted"] else "x"), s=46, color="#2ca02c", zorder=4)
    bwb_rc_sp = max(c["CL"] for c in core_sens["bwb_geom_033_v8"]) - min(c["CL"] for c in core_sens["bwb_geom_033_v8"])
    can_rc_sp = max(c["CL"] for c in core_sens["freeass_canard_v8"]) - min(c["CL"] for c in core_sens["freeass_canard_v8"])
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Half-Model Surface Faces (y >= 0)")
    ax.set_ylabel("Free-Wake CL")
    ax.set_title(f"Metric ② Grid Refinement & Core-Radius Robustness\nΔCL(rc∈[0.035,0.075]): BWB={bwb_rc_sp:.4f}, Canard={can_rc_sp:.4f}", fontsize=9.5)
    ax.legend(fontsize=8)

    # Panel (1,0): Metric ③ Face Count & Free-Wake Runtime Reduction (v7 Full vs v8 Half+Curv)
    ax = axes4[1, 0]
    m3 = report["metric3_runtime_and_face_reduction"]
    cats = ["BWB geom_033\nSurface Faces", "freeAss Canard\nSurface Faces"]
    x_pos = np.arange(2)
    ax.bar(x_pos - 0.17, [bwb_v7_f, fa_v7_f], width=0.32, color="#718096", label="v7 Full-Model (Uniform)")
    ax.bar(x_pos + 0.17, [bwb_v8_f, fa_v8_f], width=0.32, color="#2b6cb0", label="v8 Half-Model + Flat Curv. Coarsening")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Surface Triangle Count")
    ax.set_title(
        f"Metric ③ Surface Face Reduction & Free-Wake Speedup\n"
        f"BWB: -{m3['bwb_geom_033_face_reduction_pct']}% faces ({m3['bwb_geom_033_free_wake_speedup']}x) | "
        f"freeAss: -{m3['freeass_canard_face_reduction_pct']}% faces ({m3['freeass_canard_free_wake_speedup']}x)",
        fontsize=9.3,
    )
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel (1,1): Metric ④ Multi-Wing Fixed vs Free-Wake Trend Consistency
    ax = axes4[1, 1]
    fx_cls = [r["fixed"]["CL"] for r in fw_fa_recs]
    fw_cls = [r["free_filament"]["CL"] for r in fw_fa_recs]
    ax.scatter(fx_cls, fw_cls, s=46, c="#dd6b20", edgecolors="#1a202c", zorder=3, label=f"{len(fw_fa_recs)} Random freeAss Aircraft (α=6°)")
    lo_c = min(min(fx_cls), min(fw_cls)) - 0.04
    hi_c = max(max(fx_cls), max(fw_cls)) + 0.04
    ax.plot([lo_c, hi_c], [lo_c, hi_c], "k--", lw=1.1, label="1:1 Reference")
    ax.set_xlim(lo_c, hi_c)
    ax.set_ylim(lo_c, hi_c)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Fixed-Wake Active-Group CL")
    ax.set_ylabel("Filament Free-Wake CL")
    bwb_max_dcl = report["metric4_multi_wing_and_rans_trends"]["bwb_v7_vs_v8_max_free_wake_CL_diff"]
    bwb_dcl_txt = f"{bwb_max_dcl:.4f}" if bwb_max_dcl is not None else "n/a"
    ax.set_title(f"Metric ④ Multi-Wing Fixed vs Free-Wake Consistency\n{len(fw_fa_recs)} Random Aircraft Corr = {fa_cl_corr:.4f} | BWB Max |ΔCL(v8-v7)| = {bwb_dcl_txt}", fontsize=9.3)
    ax.legend(fontsize=8)

    fig4.suptitle("v8 Half-Model + Curvature-Coarsened Mesher: Four Free-Wake Engineering Metrics", fontsize=13, fontweight="bold")
    fig4.tight_layout(rect=[0, 0, 1, 0.96])
    fig4.savefig(out_dir / "fig4_freewake_4metrics_v8.png")
    plt.close(fig4)

    for r in bn_rows:
        for vt in ("v7_full", "v8_unif_half", "v8_curv_half"):
            r[vt]["fixed"].pop("cp", None)
            if "free_filament" in r[vt]:
                r[vt]["free_filament"].pop("cp", None)

    report["total_wall_sec"] = round(time.perf_counter() - t_start, 2)
    out_json = out_dir / "v8_freewake_verification_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[verify_half_curv_v8_freewake] DONE in {report['total_wall_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
