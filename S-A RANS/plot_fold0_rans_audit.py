#!/usr/bin/env python3
"""Generate fold-level S-A RANS vs DPanel Fixed-Wake + 3D Gothert audit plots and JSON summary.

Outputs into --out-dir (default: S-A RANS/results):
  - fold0_rans_vs_dpanel_polars.png
  - fold0_surface_cp_cf_samples.png
  - fold0_audit_summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

SA_DIR = Path(__file__).resolve().parent
REPO_ROOT = SA_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SA_DIR) not in sys.path:
    sys.path.insert(0, str(SA_DIR))

import ingest_to_dpanel  # noqa: E402
from panel.neural import build_panel_mesh, solve_exact_panel_outlet  # noqa: E402
from panel.neural.sensors import project_surface_rans_to_panel  # noqa: E402

DEFAULT_MANIFEST = SA_DIR / "manifest_100_cases.json"
DEFAULT_MESHES_DIR = SA_DIR / "meshes"
DEFAULT_RESULTS_DIR = SA_DIR / "results"


def _pick_sample_case(geom_cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the cruise/mid-positive AoA snapshot for surface field inspection."""
    pos = [c for c in geom_cases if float(c["alpha_deg"]) >= 0.0]
    pool = pos if pos else geom_cases
    pool_sorted = sorted(pool, key=lambda c: float(c["alpha_deg"]))
    return pool_sorted[min(len(pool_sorted) - 1, len(pool_sorted) // 2)]


def _render_half_mesh_field(
    ax,
    xyz: np.ndarray,
    faces: np.ndarray,
    vals: np.ndarray,
    cmap_name: str,
    norm: Normalize,
    title: str,
) -> None:
    tris = xyz[faces]
    cmap = matplotlib.colormaps[cmap_name]
    colors = cmap(norm(vals))
    poly = Poly3DCollection(
        tris,
        facecolors=colors,
        edgecolors=(0.1, 0.1, 0.12, 0.08),
        linewidths=0.10,
        alpha=0.98,
    )
    ax.add_collection3d(poly)

    mn = xyz.min(axis=0)
    mx = xyz.max(axis=0)
    ctr = 0.5 * (mn + mx)
    span = max(float(np.max(mx - mn)), 1e-3) * 0.54
    ax.set_xlim(ctr[0] - span, ctr[0] + span)
    ax.set_ylim(max(0.0, ctr[1] - span), max(0.0, ctr[1] - span) + 2.0 * span)
    ax.set_zlim(ctr[2] - span, ctr[2] + span)
    ax.set_box_aspect((1.0, 1.0, 0.68))
    ax.view_init(elev=28, azim=-128)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_axis_off()
    ax.set_title(title, fontsize=8.4, pad=-2, color="#212529")


def _run_dpanel_fixed(npz_path: Path, alpha_deg: float, mach: float, pmesh_cache: dict[str, Any]):
    import torch

    key = str(npz_path.resolve())
    if key not in pmesh_cache:
        xyz_h, faces_h, meta = ingest_to_dpanel._load_dpanel_half_mesh(npz_path)
        pmesh = build_panel_mesh(
            xyz_h,
            faces_h,
            ref_area=float(meta["ref_area"]),
            ref_chord=float(meta["ref_chord"]),
            ref_point=tuple(float(v) for v in meta["ref_point"]),
            symmetry=True,
            component_id=meta.get("face_component_id"),
        )
        pmesh_cache[key] = (pmesh, xyz_h, faces_h, meta)
    pmesh, xyz_h, faces_h, _meta = pmesh_cache[key]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _, state, _g, outlet = solve_exact_panel_outlet(
        pmesh,
        alpha_deg,
        mach=mach,
        wake_mode="fixed",
        assembly_device=dev,
        solve_device="cpu",
        compute_l2_diagnostics=False,
        dtype=torch.float32,
        out_device="cpu",
    )
    cp_dp = outlet.cp[0].detach().cpu().numpy().astype(np.float64)
    return state, cp_dp, xyz_h, faces_h


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit and plot S-A RANS vs DPanel Fixed-Wake for a CV fold.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--meshes-dir", type=Path, default=DEFAULT_MESHES_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    sa_dir = args.manifest.resolve().parent
    fold_cases = [c for c in manifest["cases"] if int(c.get("cv_fold", -1)) == args.fold]
    geom_ids = sorted({str(c["geom_id"]) for c in fold_cases})
    if not geom_ids:
        raise SystemExit(f"No cases found for fold_{args.fold} in {args.manifest}")

    by_geom: dict[str, list[dict[str, Any]]] = {g: [] for g in geom_ids}
    for c in fold_cases:
        by_geom[str(c["geom_id"])].append(c)
    for g in geom_ids:
        by_geom[g].sort(key=lambda c: float(c["alpha_deg"]))

    pmesh_cache: dict[str, Any] = {}
    summary: dict[str, Any] = {
        "fold": args.fold,
        "n_geometries": len(geom_ids),
        "n_cases_planned": len(fold_cases),
        "geometries": {},
        "cases": [],
    }
    accepted_total = 0
    completed_total = 0

    polar_data: dict[str, dict[str, Any]] = {}
    surf_samples: list[dict[str, Any]] = []

    for gid in geom_ids:
        gcases = by_geom[gid]
        audit_p = args.meshes_dir / gid / f"{gid}_mesh_audit.json"
        mesh_audit = json.loads(audit_p.read_text(encoding="utf-8")) if audit_p.is_file() else {}
        npz_path = (sa_dir / str(gcases[0]["dpanel_npz"])).resolve()

        alphas, cl_r, cd_r, cdp_r, cmy_r, yp_r, q995_r, gate_ok_r = [], [], [], [], [], [], [], []
        cl_d, cdi_d, cdp_d, cmy_d = [], [], [], []
        sample_case = _pick_sample_case(gcases)
        sample_id = str(sample_case["case_id"])
        g_passed = 0
        g_done = 0

        for c in gcases:
            cid = str(c["case_id"])
            a_deg = float(c["alpha_deg"])
            m_val = float(c["mach"])
            alphas.append(a_deg)

            st_dp, cp_dp, xyz_h, faces_h = _run_dpanel_fixed(npz_path, a_deg, m_val, pmesh_cache)
            cl_d.append(float(st_dp["CL"]))
            cdi_d.append(float(st_dp.get("CDi", float("nan"))))
            cdp_d.append(float(st_dp.get("CD_pressure", float("nan"))))
            cmy_d.append(float(st_dp["CM_y"]))

            cdir = args.results_dir / cid
            loads_p = cdir / f"{cid}_loads.json"
            wall_p = cdir / f"{cid}_wall_surface.csv"
            if loads_p.is_file() and wall_p.is_file():
                g_done += 1
                completed_total += 1
                loads_doc = json.loads(loads_p.read_text(encoding="utf-8"))
                gate_res = ingest_to_dpanel.evaluate_case_gates(c, cdir, sa_dir=sa_dir)
                passed = bool(gate_res.get("passed", False))
                if passed:
                    g_passed += 1
                    accepted_total += 1
                ld = loads_doc.get("loads", {})
                dg = loads_doc.get("diagnostics", {})
                cv = loads_doc.get("convergence", {})
                cl_r.append(float(ld.get("CL", float("nan"))))
                cd_r.append(float(ld.get("CD", float("nan"))))
                cdp_r.append(float(ld.get("CD_pressure", float("nan"))))
                cmy_r.append(float(ld.get("CM_y", float("nan"))))
                yp_r.append(float(dg.get("mean_yplus", float("nan"))))
                q995_r.append(float(dg.get("q995_local_mach", float("nan"))))
                gate_ok_r.append(passed)

                failed_gates = [k for k, v in gate_res.get("gates", {}).items() if not v.get("passed", False)]
                summary["cases"].append({
                    "case_id": cid,
                    "geom_id": gid,
                    "alpha_deg": a_deg,
                    "mach": m_val,
                    "reynolds": float(c["reynolds"]),
                    "passed": passed,
                    "failed_gates": failed_gates,
                    "aoa_sweep_iters": cv.get("aoa_sweep_iters"),
                    "converged_cauchy": cv.get("converged_cauchy"),
                    "mean_yplus": dg.get("mean_yplus"),
                    "q995_local_mach": dg.get("q995_local_mach"),
                    "volume_cell_count": dg.get("volume_cell_count"),
                    "rans_CL": ld.get("CL"),
                    "rans_CD": ld.get("CD"),
                    "rans_CDp": ld.get("CD_pressure"),
                    "rans_CDf": ld.get("CD_friction"),
                    "rans_CMy": ld.get("CM_y"),
                    "dpanel_CL": float(st_dp["CL"]),
                    "dpanel_CDi": float(st_dp.get("CDi", float("nan"))),
                    "dpanel_CDp": float(st_dp.get("CD_pressure", float("nan"))),
                    "dpanel_CMy": float(st_dp["CM_y"]),
                    "reint_max_rel_err": gate_res.get("gates", {}).get("wet_wall_reintegration", {}).get("max_rel_err"),
                    "proj_max_rel_err": gate_res.get("gates", {}).get("projection_load_preserving", {}).get("max_rel_err"),
                    "cf_tan_rms_abs": gate_res.get("gates", {}).get("cf_tangency", {}).get("rms_abs"),
                })

                if cid == sample_id:
                    scale_m = max(float(np.ptp(xyz_h, axis=0).max()), 1e-3)
                    raw_surf = ingest_to_dpanel.load_wall_surface_csv(wall_p)
                    surf, _ = ingest_to_dpanel._strip_y0_sym_faces(raw_surf, scale_m)
                    if bool(gate_res.get("normal_flipped", False)):
                        surf = dict(surf)
                        surf["normals"] = -surf["normals"]
                    cp_proj, cf_proj = project_surface_rans_to_panel(
                        surf["centers"],
                        surf["normals"],
                        surf["areas"],
                        surf["cp"],
                        surf["cf"],
                        xyz_h,
                        faces_h,
                        ref_point=tuple(float(v) for v in c["ref_point"]),
                        preserve_loads=True,
                        return_diagnostics=False,
                    )
                    surf_samples.append({
                        "geom_id": gid,
                        "slot": str(c["slot"]),
                        "family": str(c["actual_family"]),
                        "alpha_deg": a_deg,
                        "mach": m_val,
                        "reynolds": float(c["reynolds"]),
                        "passed": passed,
                        "xyz": xyz_h,
                        "faces": faces_h,
                        "cp_dp": cp_dp,
                        "cp_rans": np.asarray(cp_proj, dtype=np.float64),
                        "cf_mag": np.linalg.norm(np.asarray(cf_proj, dtype=np.float64), axis=1),
                    })
            else:
                cl_r.append(float("nan"))
                cd_r.append(float("nan"))
                cdp_r.append(float("nan"))
                cmy_r.append(float("nan"))
                yp_r.append(float("nan"))
                q995_r.append(float("nan"))
                gate_ok_r.append(False)

        valid_yp = [v for v in yp_r if math.isfinite(v)]
        summary["geometries"][gid] = {
            "slot": str(gcases[0]["slot"]),
            "family": str(gcases[0]["actual_family"]),
            "mach": float(gcases[0]["mach"]),
            "reynolds": float(gcases[0]["reynolds"]),
            "volume_cell_count": mesh_audit.get("volume_cell_count"),
            "wet_wall_face_count": mesh_audit.get("wet_wall_face_count"),
            "symmetry_mean_abs_ny": mesh_audit.get("symmetry_mean_abs_ny"),
            "hemisphere_area_rel_err": mesh_audit.get("hemisphere_area_rel_err"),
            "meshing_seconds": mesh_audit.get("meshing_seconds"),
            "mean_yplus_avg": float(np.mean(valid_yp)) if valid_yp else None,
            "completed": g_done,
            "accepted": g_passed,
            "total": len(gcases),
        }
        polar_data[gid] = {
            "slot": str(gcases[0]["slot"]),
            "family": str(gcases[0]["actual_family"]).replace("_layout", ""),
            "mach": float(gcases[0]["mach"]),
            "reynolds": float(gcases[0]["reynolds"]),
            "cells": mesh_audit.get("volume_cell_count"),
            "yp_avg": float(np.mean(valid_yp)) if valid_yp else float("nan"),
            "done": g_done,
            "passed": g_passed,
            "total": len(gcases),
            "alphas": np.asarray(alphas),
            "cl_r": np.asarray(cl_r),
            "cd_r": np.asarray(cd_r),
            "cdp_r": np.asarray(cdp_r),
            "cmy_r": np.asarray(cmy_r),
            "gate_ok": np.asarray(gate_ok_r, dtype=bool),
            "cl_d": np.asarray(cl_d),
            "cdi_d": np.asarray(cdi_d),
            "cdp_d": np.asarray(cdp_d),
            "cmy_d": np.asarray(cmy_d),
        }

    summary["completed_total"] = completed_total
    summary["accepted_total"] = accepted_total

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sum_json = args.out_dir / f"fold{args.fold}_audit_summary.json"
    sum_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Figure 1: Polars (5 cols x 3 rows)
    n_g = len(geom_ids)
    fig, axes = plt.subplots(3, n_g, figsize=(3.6 * n_g, 9.6), dpi=160, sharex="col")
    if n_g == 1:
        axes = np.asarray(axes)[:, None]
    fig.patch.set_facecolor("white")

    for j, gid in enumerate(geom_ids):
        pd = polar_data[gid]
        a = pd["alphas"]
        ok = pd["gate_ok"]
        bad = ~ok & np.isfinite(pd["cl_r"])

        # Row 0: CL
        ax = axes[0, j]
        ax.plot(a, pd["cl_d"], "--s", color="#1971c2", lw=1.6, ms=4.5, label="DPanel Fixed+Göthert")
        ax.plot(a, pd["cl_r"], "-", color="#d94801", lw=1.8, alpha=0.85, label="S-A RANS (Segregated)")
        if np.any(ok):
            ax.scatter(a[ok], pd["cl_r"][ok], c="#2b8a3e", s=38, zorder=5, edgecolors="white", lw=0.6, label="Gate PASS")
        if np.any(bad):
            ax.scatter(a[bad], pd["cl_r"][bad], c="#e03131", marker="x", s=52, lw=1.6, zorder=6, label="Gate FAIL")
        cell_txt = f"{pd['cells']/1e6:.2f}M" if pd["cells"] else "N/A"
        yp_txt = f"{pd['yp_avg']:.1f}" if math.isfinite(pd["yp_avg"]) else "N/A"
        ax.set_title(
            f"{pd['slot']} · {pd['family']}\n"
            f"M={pd['mach']:.2f}, Re={pd['reynolds']/1e6:.2f}M | {cell_txt} cells\n"
            f"y+={yp_txt} | Gates {pd['passed']}/{pd['total']}",
            fontsize=8.6,
            fontweight="semibold",
        )
        if j == 0:
            ax.set_ylabel("CL (full-aircraft)")
        ax.grid(True, alpha=0.25)

        # Row 1: CD breakdown
        ax = axes[1, j]
        ax.plot(a, pd["cd_r"], "-o", color="#d94801", lw=1.8, ms=4.2, label="RANS CD_total")
        ax.plot(a, pd["cdp_r"], ":^", color="#f08c00", lw=1.5, ms=4.0, label="RANS CD_pressure")
        ax.plot(a, pd["cdi_d"], "--s", color="#1971c2", lw=1.5, ms=4.0, label="DPanel Trefftz CDi")
        ax.plot(a, pd["cdp_d"], "-.d", color="#495057", lw=1.2, ms=3.5, alpha=0.8, label="DPanel CD_pressure")
        if j == 0:
            ax.set_ylabel("CD (full-aircraft)")
        ax.grid(True, alpha=0.25)

        # Row 2: CMy
        ax = axes[2, j]
        ax.plot(a, pd["cmy_d"], "--s", color="#1971c2", lw=1.6, ms=4.5, label="DPanel Fixed+Göthert")
        ax.plot(a, pd["cmy_r"], "-o", color="#d94801", lw=1.8, ms=4.2, label="S-A RANS")
        ax.set_xlabel("α [deg]")
        if j == 0:
            ax.set_ylabel("CM_y (full-aircraft)")
        ax.grid(True, alpha=0.25)

    h0, l0 = axes[0, 0].get_legend_handles_labels()
    h1, l1 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="upper center", bbox_to_anchor=(0.30, 0.945), ncol=2, fontsize=8.3, frameon=True)
    fig.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.72, 0.945), ncol=2, fontsize=8.3, frameon=True)
    fig.suptitle(
        f"fold_{args.fold} Segregated S-A RANS (0.5%c Blunt TE, y+~30) vs DPanel Fixed-Wake + 3D Göthert "
        f"| Accepted {accepted_total}/{len(fold_cases)}",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.905))
    polar_png = args.out_dir / f"fold{args.fold}_rans_vs_dpanel_polars.png"
    fig.savefig(polar_png, dpi=160)
    plt.close(fig)

    # Figure 2: Surface Cp / dCp / |Cf| on y >= 0 half-models
    surf_png = args.out_dir / f"fold{args.fold}_surface_cp_cf_samples.png"
    if surf_samples:
        n_s = len(surf_samples)
        fig2 = plt.figure(figsize=(15.5, 3.25 * n_s), dpi=150)
        fig2.patch.set_facecolor("white")
        for i, s in enumerate(surf_samples):
            cp_all = np.concatenate([s["cp_dp"], s["cp_rans"]])
            cp_lo = float(np.nanpercentile(cp_all, 2))
            cp_hi = float(np.nanpercentile(cp_all, 98))
            if cp_hi <= cp_lo + 1e-4:
                cp_lo, cp_hi = -1.0, 1.0
            norm_cp = Normalize(vmin=cp_lo, vmax=cp_hi)

            dcp = s["cp_rans"] - s["cp_dp"]
            d_abs = max(float(np.nanpercentile(np.abs(dcp), 96)), 0.05)
            norm_dcp = TwoSlopeNorm(vmin=-d_abs, vcenter=0.0, vmax=d_abs)

            cf_hi = max(float(np.nanpercentile(s["cf_mag"], 98)), 0.002)
            norm_cf = Normalize(vmin=0.0, vmax=cf_hi)

            badge = "PASS" if s["passed"] else "FAIL"
            row_tag = f"{s['slot']} α={s['alpha_deg']:+.1f}° M={s['mach']:.2f} ({badge})"
            fields = [
                (s["cp_dp"], "coolwarm", norm_cp, f"{row_tag}\nDPanel Cp [{cp_lo:.2f}, {cp_hi:.2f}]"),
                (s["cp_rans"], "coolwarm", norm_cp, f"Projected S-A RANS Cp\n[{cp_lo:.2f}, {cp_hi:.2f}]"),
                (dcp, "RdBu_r", norm_dcp, f"ΔCp = RANS − DPanel\n[±{d_abs:.2f}]"),
                (s["cf_mag"], "viridis", norm_cf, f"S-A RANS |Cf|\n[0, {cf_hi:.4f}]"),
            ]
            for j, (vals, cmap_n, nrm, title) in enumerate(fields):
                ax = fig2.add_subplot(n_s, 4, i * 4 + j + 1, projection="3d")
                _render_half_mesh_field(ax, s["xyz"], s["faces"], vals, cmap_n, nrm, title)
                sm = ScalarMappable(norm=nrm, cmap=matplotlib.colormaps[cmap_n])
                sm.set_array([])
                cbar = fig2.colorbar(sm, ax=ax, shrink=0.58, pad=0.01, aspect=18)
                cbar.ax.tick_params(labelsize=6.8)

        fig2.suptitle(
            f"fold_{args.fold} Positive-y Half-Model Surface Fields: DPanel Fixed-Wake vs Projected Segregated S-A RANS",
            fontsize=13.0,
            fontweight="bold",
            y=0.992,
        )
        fig2.subplots_adjust(left=0.01, right=0.98, top=0.955, bottom=0.01, wspace=0.04, hspace=0.14)
        fig2.savefig(surf_png, dpi=150)
        plt.close(fig2)

    print(f"Wrote {sum_json}")
    print(f"Wrote {polar_png}")
    if surf_samples:
        print(f"Wrote {surf_png}")
    print(f"Summary: completed={completed_total}/{len(fold_cases)}, accepted={accepted_total}/{len(fold_cases)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
