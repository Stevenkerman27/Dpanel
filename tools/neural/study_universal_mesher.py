"""Multi-paradigm universal mesher, Dual-P1 RANS projection, and 10-aircraft freeAss study.

Outputs JSON metrics and publication-grade PNG figures to:
  ``models/rans_head/20261221_universal_mesher_study/``
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from panel.automatic_wake import candidate_mesh, solve_active_wakes
from panel.loft_mesh import (
    MeshConfig,
    le_fractions,
    loft_sections_symmetric,
    oblique_spanwise,
    section_to_ring,
    smooth_chord_counts,
)
from panel.mesh_quality import compute_le_cp_jump_metrics, compute_mesh_quality_metrics
from panel.neural import (
    RansProjectionConfig,
    compute_surface_loads_np,
    load_rans_mesh_smoothing_config,
    project_surface_rans_to_panel,
)
from panel.universal_mesher import (
    _check_manifold_stats,
    build_dual_hex_cells,
    build_planform_collar_cvt_mesh,
    mesh_freeass_aircraft,
    slice_surface_universal,
)


def _tri_ar_arr(xyz: np.ndarray, faces: np.ndarray) -> np.ndarray:
    t = xyz[faces]
    e0 = np.linalg.norm(t[:, 1] - t[:, 0], axis=1)
    e1 = np.linalg.norm(t[:, 2] - t[:, 1], axis=1)
    e2 = np.linalg.norm(t[:, 0] - t[:, 2], axis=1)
    em = np.maximum(np.maximum(e0, e1), e2)
    a2 = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    return (em * em) / np.maximum(a2, 1e-18)


def _make_extreme_bwb_geometry():
    """Analytical 8:1 chord-drop Blended Wing Body matching worst-case BlendedNet junctions."""
    ys_p = np.linspace(0.0, 1.0, 201)
    sig = 1.0 / (1.0 + np.exp((ys_p - 0.23) / 0.022))
    x_le_p = 0.42 * (1.0 - sig) + 0.18 * np.maximum(ys_p - 0.25, 0.0)
    c_p = 0.14 + 0.86 * sig - 0.04 * np.maximum(ys_p - 0.25, 0.0)
    x_te_p = x_le_p + c_p
    tc_p = 0.09 + 0.09 * sig

    def eval_zu_zl(xq: np.ndarray, yq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = np.interp(yq, ys_p, c_p)
        x0 = np.interp(yq, ys_p, x_le_p)
        tc = np.interp(yq, ys_p, tc_p)
        u = np.clip((xq - x0) / np.maximum(c, 1e-6), 0.0, 1.0)
        yt = 5.0 * tc * (0.2969 * np.sqrt(u) - 0.1260 * u - 0.3516 * u**2 + 0.2843 * u**3 - 0.1036 * u**4)
        yt[(u <= 1e-12) | (u >= 1.0 - 1e-12)] = 0.0
        yc = 0.015 * np.sin(math.pi * u) * (1.0 - 0.4 * sig[np.clip(np.searchsorted(ys_p, yq), 0, len(ys_p) - 1)])
        return c * (yc + yt), c * (yc - yt)

    def eval_cp_cf(pts: np.ndarray, nrms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y, z = pts[:, 0], np.abs(pts[:, 1]), pts[:, 2]
        c = np.interp(y, ys_p, c_p)
        x0 = np.interp(y, ys_p, x_le_p)
        u = np.clip((x - x0) / np.maximum(c, 1e-6), 0.0, 1.0)
        is_up = nrms[:, 2] >= 0.0
        # Sharp leading-edge suction peak + junction vortex trough on upper surface
        le_peak = -2.4 * np.exp(-((u - 0.035) / 0.065) ** 2) * (0.55 + 0.45 * np.clip(y / 0.35, 0.0, 1.0))
        vortex = -0.95 * np.exp(-((y - 0.28) / 0.07) ** 2 - ((u - 0.22) / 0.18) ** 2)
        base_u = -0.25 * (1.0 - u) + 0.15 * u
        cp_u = base_u + le_peak + vortex
        cp_l = 0.45 * np.exp(-5.0 * u) + 0.12 * (1.0 - u) - 0.05
        cp = np.where(is_up, cp_u, cp_l)
        cf_s = 0.0032 * (1.0 + 1.2 * np.exp(-8.0 * u)) - 0.0012 * np.exp(-((u - 0.92) / 0.12) ** 2)
        cf = np.column_stack((cf_s, np.zeros_like(cf_s), np.zeros_like(cf_s)))
        cf = cf - (cf * nrms).sum(axis=1, keepdims=True) * nrms
        return cp, cf

    return ys_p, x_le_p, x_te_p, eval_zu_zl, eval_cp_cf


def _build_v5_ring_loft_bwb(ys_p, x_le_p, x_te_p, eval_zu_zl, *, chord=22, span=36):
    y_st = oblique_spanwise(
        ys_p, x_le_p, x_te_p, span_count=span, reference_chord=float(x_te_p[0] - x_le_p[0]), taper_bias=0.42, oblique_weight=1.0
    )
    x0_s = np.interp(y_st, ys_p, x_le_p)
    x1_s = np.interp(y_st, ys_p, x_te_p)
    ch_s = np.maximum(x1_s - x0_s, 1e-4)
    cfg = MeshConfig(chord=chord, span=span, half_body=10, clustering=0.68, taper_bias=0.42, reference_chord=float(ch_s[0]), variable_chord=True)
    counts = smooth_chord_counts(cfg.counts(ch_s), max_step=2, min_count=6)
    rings = []
    for yj, x0, cj, nj in zip(y_st, x0_s, ch_s, counts):
        u = le_fractions(int(nj), 0.68)
        xj = x0 + cj * u
        zu, zl = eval_zu_zl(xj, np.full_like(xj, yj))
        rings.append(section_to_ring(xj, float(yj), zu, zl))
    return loft_sections_symmetric(rings, cap=True)


def _plot_upper_ar(ax: plt.Axes, xyz: np.ndarray, faces: np.ndarray, title: str, *, xlim=(0.0, 1.02), ylim=(0.0, 0.56)):
    t = xyz[faces]
    nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    up = nrm[:, 2] > 0.0
    fu = faces[up]
    ar = _tri_ar_arr(xyz, fu)
    tri = mtri.Triangulation(xyz[:, 0], xyz[:, 1], fu)
    ax.tripcolor(tri, facecolors=np.clip(ar, 1.0, 12.0), cmap="viridis", vmin=1.0, vmax=12.0, shading="flat")
    ax.triplot(tri, color="k", lw=0.28, alpha=0.55)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=8.4)
    ax.set_xticks([])
    ax.set_yticks([])


def _plot_upper_cp(ax: plt.Axes, xyz: np.ndarray, faces: np.ndarray, cp: np.ndarray, title: str, *, vmin=-2.8, vmax=0.6, xlim=(0.0, 1.02), ylim=(0.0, 0.58)):
    t = xyz[faces]
    nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    up = nrm[:, 2] > 0.0
    fu = faces[up]
    tri = mtri.Triangulation(xyz[:, 0], xyz[:, 1], fu)
    ax.tripcolor(tri, facecolors=np.clip(cp[up], vmin, vmax), cmap="RdYlBu_r", vmin=vmin, vmax=vmax, shading="flat")
    ax.triplot(tri, color="k", lw=0.18, alpha=0.35)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=8.8)
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    parser = argparse.ArgumentParser(description="Universal mesher + Dual-P1 projection + 10-aircraft freeAss study.")
    parser.add_argument("--out-dir", type=str, default="models/rans_head/20261221_universal_mesher_study")
    parser.add_argument("--skip-freeass", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"schema": "universal_mesher_study_v1"}

    # ------------------------------------------------------------------
    # 1. Single-body 8:1 BWB 5-paradigm ablation + dense reference surface
    # ------------------------------------------------------------------
    ys_p, x_le_p, x_te_p, eval_zu_zl, eval_cp_cf = _make_extreme_bwb_geometry()
    # Dense reference surface (~16k faces) for slicing & RANS projection ground truth
    ref_x, ref_f = _build_v5_ring_loft_bwb(ys_p, x_le_p, x_te_p, eval_zu_zl, chord=46, span=88)
    ref_tris = ref_x[ref_f]
    ref_c = ref_tris.mean(axis=1)
    ref_cr = np.cross(ref_tris[:, 1] - ref_tris[:, 0], ref_tris[:, 2] - ref_tris[:, 0])
    ref_nlen = np.linalg.norm(ref_cr, axis=1)
    ref_a = 0.5 * ref_nlen
    ref_n = ref_cr / np.maximum(ref_nlen[:, None], 1e-30)
    # Vertex normals for smooth P1 POINT_DATA
    v_nrm = np.zeros_like(ref_x)
    for k in range(3):
        np.add.at(v_nrm, ref_f[:, k], ref_cr)
    v_nrm /= np.maximum(np.linalg.norm(v_nrm, axis=1, keepdims=True), 1e-30)
    ref_pt_cp, ref_pt_cf = eval_cp_cf(ref_x, v_nrm)
    ref_face_cp, ref_face_cf = eval_cp_cf(ref_c, ref_n)
    ref_loads = compute_surface_loads_np(ref_c, ref_n, ref_a, ref_face_cp, ref_face_cf, alpha_deg=0.0, ref_area=1.0, ref_chord=1.0)

    paradigms: list[tuple[str, Any]] = [
        ("v5_ring_loft", lambda: _build_v5_ring_loft_bwb(ys_p, x_le_p, x_te_p, eval_zu_zl, chord=22, span=36)),
        ("dp_streamline_loft", lambda: slice_surface_universal(ref_x, ref_f, method="dp_streamline_loft", chord=22, span=36)),
        ("adaptive_collar_isotri", lambda: slice_surface_universal(ref_x, ref_f, method="adaptive_collar_isotri", chord=22, span=36, remesh_iters=2)),
        ("planform_collar_cvt", lambda: slice_surface_universal(ref_x, ref_f, method="planform_collar_cvt", chord=22, span=36)),
        ("planform_collar_quad", lambda: slice_surface_universal(ref_x, ref_f, method="planform_collar_quad", chord=22, span=36)),
    ]

    p_results: dict[str, dict[str, Any]] = {}
    p_meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    print("=== 1. Extreme 8:1 BWB 5-Paradigm Meshing Ablation ===", flush=True)
    for name, fn in paradigms:
        t0 = time.perf_counter()
        xm, fm = fn()
        ms_t = (time.perf_counter() - t0) * 1000.0
        ms = _check_manifold_stats(xm, fm)
        q = compute_mesh_quality_metrics(xm, fm)
        hex_diag = {}
        if name == "planform_collar_cvt":
            cells = build_dual_hex_cells(xm, fm)
            sides = np.array([len(c) for c in cells], dtype=np.int64)
            hex_diag = {
                "n_dual_cells": int(len(cells)),
                "median_sides": float(np.median(sides)) if len(sides) else 0.0,
                "pct_hex_pent_hept": float(np.mean((sides >= 5) & (sides <= 7)) * 100.0) if len(sides) else 0.0,
            }
        # Test candidate_mesh wake compatibility
        cm_ok = False
        try:
            cm = candidate_mesh(xm, fm, reference_area=1.0, reference_chord=1.0, max_wedge_deg=86.0, wake_panels=2, wake_chords=4.0, min_downstream=0.02)
            cm_ok = len(cm.groups) >= 1
        except Exception:
            cm_ok = False
        p_meshes[name] = (xm, fm)
        p_results[name] = {
            "n_vertices": int(len(xm)),
            "n_faces": int(len(fm)),
            "watertight": bool(ms["watertight"]),
            "max_valence": int(ms["max_valence"]),
            "median_ar": float(q["median_ar"]),
            "p95_ar": float(q["p95_ar"]),
            "max_ar": float(q["max_ar"]),
            "pct_ar_gt_15": float(q["pct_ar_gt_15"]),
            "p99_area_jump": float(q["p99_area_jump"]),
            "candidate_mesh_ok": cm_ok,
            "mesh_ms": round(ms_t, 1),
            **hex_diag,
        }
        print(
            f"  {name:24s}: F={len(fm):4d} wt={ms['watertight']} med_AR={q['median_ar']:.2f} "
            f"p95={q['p95_ar']:.2f} max={q['max_ar']:.2f} >15={q['pct_ar_gt_15']:.2f}% "
            f"max_val={ms['max_valence']} cm={cm_ok} t={ms_t:.1f}ms",
            flush=True,
        )
    report["bwb_paradigms"] = p_results

    # Plot fig_meshing_paradigms_ablation.png
    fig = plt.figure(figsize=(18.0, 7.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.35, 1.0], hspace=0.34, wspace=0.18)
    for col, (name, _) in enumerate(paradigms):
        xm, fm = p_meshes[name]
        r = p_results[name]
        _plot_upper_ar(
            fig.add_subplot(gs[0, col]),
            xm,
            fm,
            f"{name}\nF={r['n_faces']} | p95={r['p95_ar']:.2f} | max={r['max_ar']:.1f}\n>15: {r['pct_ar_gt_15']:.2f}% | val={r['max_valence']}",
        )
    names = [n for n, _ in paradigms]
    xi = np.arange(len(names))
    ax1 = fig.add_subplot(gs[1, 0:2])
    ax1.bar(xi - 0.25, [p_results[n]["median_ar"] for n in names], width=0.25, label="Median AR", color="#2b6cb0")
    ax1.bar(xi, [p_results[n]["p95_ar"] for n in names], width=0.25, label="P95 AR", color="#38a169")
    ax1.bar(xi + 0.25, [p_results[n]["max_ar"] for n in names], width=0.25, label="Max AR", color="#dd6b20")
    ax1.set_xticks(xi); ax1.set_xticklabels(names, rotation=16, fontsize=8)
    ax1.set_ylabel("Aspect Ratio"); ax1.set_title("8:1 BWB Junction Aspect Ratio Comparison")
    ax1.legend(fontsize=8); ax1.grid(axis="y", alpha=0.25)

    ax2 = fig.add_subplot(gs[1, 2:4])
    ax2.bar(xi - 0.18, [p_results[n]["max_valence"] for n in names], width=0.36, label="Max Vertex Valence", color="#805ad5")
    ax2.axhline(6, color="#805ad5", ls="--", lw=0.9, label="Ideal Hex-Dual Valence = 6")
    ax2.set_xticks(xi); ax2.set_xticklabels(names, rotation=16, fontsize=8)
    ax2.set_ylabel("Max Valence"); ax2.set_title("Vertex Regularity (Eliminates ring_mesh Fans)")
    ax2.legend(fontsize=8); ax2.grid(axis="y", alpha=0.25)

    ax3 = fig.add_subplot(gs[1, 4])
    ax3.bar(xi, [p_results[n]["mesh_ms"] for n in names], color="#319795")
    ax3.set_xticks(xi); ax3.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=6.6)
    ax3.set_ylabel("Meshing Time (ms)"); ax3.set_title("Runtime (Pure NumPy/SciPy)")
    ax3.grid(axis="y", alpha=0.25)

    fig.suptitle("DPanel Universal Mesher: 5-Paradigm Ablation on Extreme 8:1 Blended Wing Body", fontsize=13)
    fig_ab = out_dir / "fig_meshing_paradigms_ablation.png"
    fig.savefig(fig_ab, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 2. RANS Projection Benchmark: v5 7pt-IDW vs v6 Dual-P1 Conservative
    # ------------------------------------------------------------------
    print("\n=== 2. RANS Projection Benchmark (v5 7pt-IDW vs v6 Dual-P1) ===", flush=True)
    cfg_base = load_rans_mesh_smoothing_config().projection
    cfg_v5 = RansProjectionConfig(
        projection_version="7pt_quadrature_hemisphere_v5",
        k_nearest=16,
        normal_weight=0.15,
        idw_power=2.0,
        preserve_loads=True,
        kkt_reg=cfg_base.kkt_reg,
        area_flux_match_tol=cfg_base.area_flux_match_tol,
        te_crease_cos_thresh=cfg_base.te_crease_cos_thresh,
        smooth_patch_cos_thresh=cfg_base.smooth_patch_cos_thresh,
    )
    proj_arms = [
        ("v5_mesh_v5_idw", p_meshes["v5_ring_loft"], cfg_v5, False),
        ("v6_cvt_v5_idw", p_meshes["planform_collar_cvt"], cfg_v5, False),
        ("v6_cvt_v6_dual_p1", p_meshes["planform_collar_cvt"], cfg_base, True),
    ]
    proj_report: dict[str, Any] = {}
    proj_fields: dict[str, np.ndarray] = {}
    for arm_name, (xm, fm), pcfg, use_p1 in proj_arms:
        tris = xm[fm]
        dc = tris.mean(axis=1)
        cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        nl = np.linalg.norm(cr, axis=1)
        da = 0.5 * nl
        dn = cr / np.maximum(nl[:, None], 1e-30)
        cp_exact, _ = eval_cp_cf(dc, dn)
        t0 = time.perf_counter()
        cp_p, cf_p, diag = project_surface_rans_to_panel(
            ref_c, ref_n, ref_a, ref_face_cp, ref_face_cf, xm, fm,
            src_points=(ref_x if use_p1 else None),
            src_faces=(ref_f if use_p1 else None),
            src_point_cp=(ref_pt_cp if use_p1 else None),
            src_point_cf=(ref_pt_cf if use_p1 else None),
            ref_point=(0.0, 0.0, 0.0),
            config=pcfg,
            return_diagnostics=True,
        )
        ms_p = (time.perf_counter() - t0) * 1000.0
        w_a = da / max(float(da.sum()), 1e-18)
        rmse = float(np.sqrt(np.sum(w_a * (cp_p - cp_exact) ** 2)))
        linf = float(np.max(np.abs(cp_p - cp_exact)))
        peak_true = float(cp_exact.min())
        peak_ret = float(cp_p.min() / peak_true * 100.0) if peak_true < -1e-6 else 100.0
        le_j = compute_le_cp_jump_metrics(xm, fm, cp_p)
        dst_l = compute_surface_loads_np(dc, dn, da, cp_p, cf_p, alpha_deg=0.0, ref_area=1.0, ref_chord=1.0)
        load_err = max(abs(dst_l["CL"] - ref_loads["CL"]), abs(dst_l["CD"] - ref_loads["CD"]), abs(dst_l["CMy"] - ref_loads["CMy"]))
        proj_fields[arm_name] = cp_p
        proj_report[arm_name] = {
            "cp_rmse": rmse,
            "cp_linf": linf,
            "le_peak_retention_pct": peak_ret,
            "p90_le_dcp": float(le_j["p90_le_dcp"]),
            "p90_spanwise_le_dcp": float(le_j.get("p90_spanwise_le_dcp", 0.0)),
            "max_load_err": float(load_err),
            "loads_conserved": bool(diag.get("loads_conserved", False)),
            "proj_ms": round(ms_p, 1),
        }
        print(
            f"  {arm_name:22s}: RMSE={rmse:.4f} Linf={linf:.4f} peak_ret={peak_ret:.1f}% "
            f"LE_p90={le_j['p90_le_dcp']:.3f} load_err={load_err:.2e} t={ms_p:.1f}ms",
            flush=True,
        )
    report["rans_projection"] = proj_report

    # Plot fig_rans_projection_v5_vs_v6.png
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.6))
    _plot_upper_cp(axes[0], ref_x, ref_f, ref_face_cp, "Ground Truth Dense Field\n(16k faces, vertex POINT_DATA)")
    _plot_upper_cp(
        axes[1], p_meshes["v5_ring_loft"][0], p_meshes["v5_ring_loft"][1], proj_fields["v5_mesh_v5_idw"],
        f"v5 ring_loft + v5 7pt-IDW\nRMSE={proj_report['v5_mesh_v5_idw']['cp_rmse']:.4f} | Peak={proj_report['v5_mesh_v5_idw']['le_peak_retention_pct']:.1f}%",
    )
    _plot_upper_cp(
        axes[2], p_meshes["planform_collar_cvt"][0], p_meshes["planform_collar_cvt"][1], proj_fields["v6_cvt_v6_dual_p1"],
        f"v6 CVT + v6 Dual-P1\nRMSE={proj_report['v6_cvt_v6_dual_p1']['cp_rmse']:.4f} | Peak={proj_report['v6_cvt_v6_dual_p1']['le_peak_retention_pct']:.1f}%",
    )
    # 1D slice across chord at y=0.28 (vortex + steep LE suction peak)
    ax_sl = axes[3]
    y_sl = 0.28
    u_line = np.linspace(0.0, 1.0, 200)
    x_sl = np.interp(y_sl, ys_p, x_le_p) + (np.interp(y_sl, ys_p, x_te_p) - np.interp(y_sl, ys_p, x_le_p)) * u_line
    pts_sl = np.column_stack((x_sl, np.full_like(x_sl, y_sl), np.zeros_like(x_sl)))
    nrm_sl = np.tile(np.array([0.0, 0.0, 1.0]), (len(x_sl), 1))
    cp_line, _ = eval_cp_cf(pts_sl, nrm_sl)
    ax_sl.plot(u_line, cp_line, "k-", lw=2.0, label="Analytical Truth")
    for arm_name, (xm, fm), lbl, col, mk in (
        ("v5_mesh_v5_idw", p_meshes["v5_ring_loft"], "v5 loft + IDW", "#e53e3e", "x"),
        ("v6_cvt_v6_dual_p1", p_meshes["planform_collar_cvt"], "v6 CVT + Dual-P1", "#2b6cb0", "o"),
    ):
        dc = xm[fm].mean(axis=1)
        cr = np.cross(xm[fm][:, 1] - xm[fm][:, 0], xm[fm][:, 2] - xm[fm][:, 0])
        sel = (cr[:, 2] > 0.0) & (np.abs(dc[:, 1] - y_sl) < 0.03)
        x0s = np.interp(dc[sel, 1], ys_p, x_le_p)
        cs = np.interp(dc[sel, 1], ys_p, x_te_p) - x0s
        us = (dc[sel, 0] - x0s) / np.maximum(cs, 1e-6)
        ord_i = np.argsort(us)
        ax_sl.scatter(us[ord_i], proj_fields[arm_name][sel][ord_i], s=18, marker=mk, color=col, alpha=0.85, label=lbl)
    ax_sl.invert_yaxis()
    ax_sl.set_xlabel("x / c at y = 0.28 (junction)"); ax_sl.set_ylabel("Cp")
    ax_sl.set_title("Upper-Surface Suction Peak Retention")
    ax_sl.legend(fontsize=7.6); ax_sl.grid(alpha=0.25)
    fig.suptitle("RANS Projection Comparison: v5 7pt-IDW vs v6 Dual-P1 Exact Barycentric Conservative", fontsize=13)
    fig_pr = out_dir / "fig_rans_projection_v5_vs_v6.png"
    fig.savefig(fig_pr, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 3. 10-Aircraft freeAss Multi-Component Gallery & DPanel Solve
    # ------------------------------------------------------------------
    if not args.skip_freeass:
        print("\n=== 3. 10-Aircraft freeAss Meshing + Wake + DPanel Solve ===", flush=True)
        fa_files = sorted(p for p in Path("cases/freeass_showcase").glob("*.json") if p.name != "manifest.json")
        fa_report: dict[str, Any] = {}
        fig_fa = plt.figure(figsize=(20.0, 8.2))
        for idx, fp in enumerate(fa_files):
            spec = json.loads(fp.read_text(encoding="utf-8"))
            fam = str(spec["family"])
            t0 = time.perf_counter()
            xyz, faces, meta = mesh_freeass_aircraft(spec, return_meta=True)
            t_mesh = time.perf_counter() - t0
            q = compute_mesh_quality_metrics(xyz, faces)
            fs = meta["full_stats"]
            entry: dict[str, Any] = {
                "n_vertices": int(len(xyz)),
                "n_faces": int(len(faces)),
                "watertight": bool(fs["watertight"]),
                "median_ar": float(q["median_ar"]),
                "p95_ar": float(q["p95_ar"]),
                "max_ar": float(q["max_ar"]),
                "pct_ar_gt_15": float(q["pct_ar_gt_15"]),
                "mesh_seconds": round(t_mesh, 2),
                "wake_ok": False,
                "solve_ok": False,
            }
            cp_plot = None
            try:
                cm = candidate_mesh(
                    xyz, faces,
                    reference_area=float(spec["reference_area"]),
                    reference_chord=float(spec["reference_chord"]),
                    reference_point=tuple(float(v) for v in spec.get("reference_point", [0.0, 0.0, 0.0])),
                    max_wedge_deg=80.0,
                    wake_panels=3,
                    wake_chords=6.0,
                    symmetry=True,
                    min_downstream=0.05,
                    declared_te_polylines=meta["declared_te_polylines"],
                )
                entry["wake_ok"] = True
                entry["wake_groups"] = int(len(cm.groups))
                entry["wake_bridges"] = int(sum(1 for g in cm.groups if g.contact_pairs is not None))
                entry["te_pairs"] = int(sum(len(g.te_pairs) for g in cm.groups))
                _, res, _ = solve_active_wakes(cm, 4.0, assembly_device="cuda", solve_device="cuda")
                entry["solve_ok"] = True
                entry["CL_4deg"] = float(res["CL"])
                entry["CDi_4deg"] = float(res.get("CDi", 0.0))
                entry["CDp_4deg"] = float(res.get("CD_pressure", 0.0))
                entry["CMy_4deg"] = float(res.get("CM_y", 0.0))
                cp_plot = np.asarray(res["cp"], dtype=np.float64)
                xyz_plot, faces_plot = cm.xyz, cm.faces
                print(
                    f"  OK  {fam:24s}: F={len(faces):5d} wt={fs['watertight']} p95={q['p95_ar']:.2f} "
                    f">15={q['pct_ar_gt_15']:.2f}% grp={len(cm.groups)} CL={res['CL']:+.3f} CDi={res.get('CDi',0):.4f}",
                    flush=True,
                )
            except Exception as exc:
                xyz_plot, faces_plot = xyz, faces
                entry["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                print(f"  ERR {fam:24s}: {entry['error']}", flush=True)
            fa_report[fam] = entry

            ax = fig_fa.add_subplot(2, 5, idx + 1, projection="3d")
            tris_p = xyz_plot[faces_plot]
            if cp_plot is not None and len(cp_plot) == len(faces_plot):
                vmin, vmax = -1.2, 0.6
                cmap = plt.get_cmap("RdYlBu_r")
                fcolors = cmap(np.clip((cp_plot - vmin) / (vmax - vmin), 0.0, 1.0))
                sub_title = f"{fam}\nF={len(faces)} | p95={q['p95_ar']:.2f} | CL={entry['CL_4deg']:+.2f}"
            else:
                fcolors = "#a0aec0"
                sub_title = f"{fam}\nF={len(faces)} | p95={q['p95_ar']:.2f} | wt={fs['watertight']}"
            pc = Poly3DCollection(tris_p, facecolors=fcolors, edgecolors=(0, 0, 0, 0.16), linewidths=0.18)
            ax.add_collection3d(pc)
            lo = xyz_plot.min(axis=0); hi = xyz_plot.max(axis=0)
            mid = 0.5 * (lo + hi); rad = 0.55 * float(np.max(hi - lo))
            ax.set_xlim(mid[0] - rad, mid[0] + rad)
            ax.set_ylim(mid[1] - rad, mid[1] + rad)
            ax.set_zlim(mid[2] - 0.5 * rad, mid[2] + 0.5 * rad)
            ax.view_init(elev=24, azim=-132)
            ax.set_axis_off()
            ax.set_title(sub_title, fontsize=8.0, pad=1)

        report["freeass_10_aircraft"] = fa_report
        fig_fa.suptitle("freeAss 10 Multi-Component Aircraft: Watertight Conforming Meshes & DPanel Cp (α=4°)", fontsize=13)
        fig_fa.tight_layout()
        fig_fa_path = out_dir / "fig_freeass_10_aircraft_meshes.png"
        fig_fa.savefig(fig_fa_path, dpi=150, bbox_inches="tight")
        plt.close(fig_fa)

    rep_path = out_dir / "universal_mesher_study_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[study] Report saved -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
