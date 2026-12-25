#!/usr/bin/env python3
"""Generate detailed WallYplus distribution & spatial audit plots for a solved STAR-CCM+ geometry.

Outputs:
  - S-A RANS/results/<slot>_yplus_distribution_audit.png
  - S-A RANS/results/<slot>_yplus_audit_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np

SA_DIR = Path(__file__).resolve().parent
REPO_ROOT = SA_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SA_DIR) not in sys.path:
    sys.path.insert(0, str(SA_DIR))

import ingest_to_dpanel  # noqa: E402

DEFAULT_MANIFEST = SA_DIR / "manifest_100_cases.json"
DEFAULT_MESHES_DIR = SA_DIR / "meshes"
DEFAULT_RESULTS_DIR = SA_DIR / "results"

# Explicit diagnostic bands highlighting viscous sublayer [0, 1), transition [1, 3),
# and forbidden buffer layer [3, 30] in bright red.
YP_BOUNDS = [0.0, 0.5, 1.0, 2.0, 3.0, 10.0, 30.0, 100.0]
YP_COLORS = [
    "#1d4ed8",  # [0.0, 0.5) deep blue (well-resolved sublayer)
    "#0ea5e9",  # [0.5, 1.0) cyan-blue (target y+ <= 1.0)
    "#22c55e",  # [1.0, 2.0) green (acceptable sublayer)
    "#eab308",  # [2.0, 3.0) yellow (near upper sublayer edge)
    "#ef4444",  # [3.0, 10.0) bright red (forbidden buffer layer)
    "#b91c1c",  # [10.0, 30.0] dark red (forbidden buffer layer)
    "#7f1d1d",  # > 30.0 maroon (log-law outlier)
]


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v_s = values[order]
    cdf = np.cumsum(weights[order]) / max(float(weights.sum()), 1e-30)
    idx = int(np.searchsorted(cdf, q, side="left"))
    return float(v_s[min(max(idx, 0), len(v_s) - 1)])


def _compute_yp_stats(yp: np.ndarray, areas: np.ndarray) -> dict[str, float]:
    a_sum = max(float(areas.sum()), 1e-30)
    return {
        "mean_yplus": float((areas * yp).sum() / a_sum),
        "q50_yplus": _weighted_quantile(yp, areas, 0.50),
        "q95_yplus": _weighted_quantile(yp, areas, 0.95),
        "q99_yplus": _weighted_quantile(yp, areas, 0.99),
        "max_yplus": float(yp.max()),
        "min_yplus": float(yp.min()),
        "area_frac_lt_1": float(areas[yp < 1.0].sum() / a_sum),
        "area_frac_1_to_3": float(areas[(yp >= 1.0) & (yp < 3.0)].sum() / a_sum),
        "area_frac_lt_3": float(areas[yp < 3.0].sum() / a_sum),
        "area_frac_buffer_3_to_30": float(areas[(yp >= 3.0) & (yp <= 30.0)].sum() / a_sum),
        "area_frac_gt_30": float(areas[yp > 30.0].sum() / a_sum),
    }


def _scatter_yplus_3d(
    ax,
    centers: np.ndarray,
    yp: np.ndarray,
    cmap: ListedColormap,
    norm: BoundaryNorm,
    *,
    elev: float,
    azim: float,
    title: str,
) -> None:
    # Draw low-y+ points first and higher-y+ (esp. >= 3 buffer layer) on top so outliers stay unmistakable.
    order = np.argsort(yp)
    pts = centers[order]
    yv = yp[order]
    sizes = np.where(yv >= 3.0, 5.5, 1.4)
    ax.scatter(
        pts[:, 0],
        pts[:, 1],
        pts[:, 2],
        c=yv,
        cmap=cmap,
        norm=norm,
        s=sizes,
        alpha=0.88,
        linewidths=0.0,
        depthshade=False,
    )
    mn = centers.min(axis=0)
    mx = centers.max(axis=0)
    ctr = 0.5 * (mn + mx)
    span = max(float(np.max(mx - mn)), 1e-3) * 0.54
    ax.set_xlim(ctr[0] - span, ctr[0] + span)
    ax.set_ylim(0.0, max(float(mx[1]) * 1.05, span))
    ax.set_zlim(ctr[2] - 0.65 * span, ctr[2] + 0.65 * span)
    ax.set_box_aspect((1.0, 1.0, 0.55))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("x [m]", fontsize=8, labelpad=-2)
    ax.set_ylabel("y [m]", fontsize=8, labelpad=-2)
    ax.set_zlabel("z [m]", fontsize=8, labelpad=-2)
    ax.tick_params(labelsize=6.5, pad=-2)
    ax.set_title(title, fontsize=9.5, fontweight="bold", pad=4)


def _binned_profile(coord: np.ndarray, yp: np.ndarray, areas: np.ndarray, n_bins: int = 24):
    lo, hi = float(coord.min()), float(coord.max())
    edges = np.linspace(lo, hi, n_bins + 1)
    x_mid, y_mean, y_q95 = [], [], []
    for i in range(n_bins):
        m = (coord >= edges[i]) & (coord < edges[i + 1] if i < n_bins - 1 else coord <= edges[i + 1])
        if np.any(m) and float(areas[m].sum()) > 0.0:
            x_mid.append(0.5 * (edges[i] + edges[i + 1]))
            y_mean.append(float((areas[m] * yp[m]).sum() / areas[m].sum()))
            y_q95.append(_weighted_quantile(yp[m], areas[m], 0.95))
    return np.asarray(x_mid), np.asarray(y_mean), np.asarray(y_q95)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit and plot WallYplus distribution for a STAR-CCM+ geometry.")
    parser.add_argument("--geom", type=str, default="D01", help="Slot (e.g. D01) or full geom_id.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--meshes-dir", type=Path, default=DEFAULT_MESHES_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    target = args.geom.strip()
    gcases = [
        c for c in manifest["cases"]
        if str(c["geom_id"]) == target or str(c.get("slot", "")) == target
    ]
    if not gcases:
        raise SystemExit(f"No cases found for geom={target!r}")
    gcases.sort(key=lambda c: float(c["alpha_deg"]))
    gid = str(gcases[0]["geom_id"])
    slot = str(gcases[0].get("slot", gid))

    audit_p = args.meshes_dir / gid / f"{gid}_mesh_audit.json"
    mesh_audit = json.loads(audit_p.read_text(encoding="utf-8")) if audit_p.is_file() else {}

    records: list[dict[str, Any]] = []
    for c in gcases:
        cid = str(c["case_id"])
        cdir = args.results_dir / cid
        loads_p = cdir / f"{cid}_loads.json"
        wall_p = cdir / f"{cid}_wall_surface.csv"
        if not (loads_p.is_file() and wall_p.is_file()):
            continue
        loads_doc = json.loads(loads_p.read_text(encoding="utf-8"))
        surf = ingest_to_dpanel.load_wall_surface_csv(wall_p)
        if "yplus" not in surf:
            raise SystemExit(f"CSV {wall_p} has no 'yplus' column; re-run with updated RunSaRansCase.java.")
        scale_m = max(float(np.ptp(surf["centers"], axis=0).max()), 1e-3)
        surf, _ = ingest_to_dpanel._strip_y0_sym_faces(surf, scale_m)
        yp = surf["yplus"]
        stats = _compute_yp_stats(yp, surf["areas"])
        records.append({
            "case": c,
            "case_id": cid,
            "alpha_deg": float(c["alpha_deg"]),
            "loads_doc": loads_doc,
            "surf": surf,
            "stats": stats,
        })

    if not records:
        raise SystemExit(f"No completed cases found for {gid} in {args.results_dir}")

    # Pick cruise (~0 deg) and highest AoA for 3D maps
    rec_cruise = min(records, key=lambda r: abs(r["alpha_deg"]))
    rec_high = max(records, key=lambda r: r["alpha_deg"])

    cmap = ListedColormap(YP_COLORS)
    norm = BoundaryNorm(YP_BOUNDS, cmap.N, clip=True)

    fig = plt.figure(figsize=(15.5, 10.6), dpi=160, facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.18, left=0.05, right=0.97, top=0.85, bottom=0.07)

    # Panel (a): Cruise AoA upper iso 3D WallYplus
    ax_a = fig.add_subplot(gs[0, 0], projection="3d")
    s_cr = rec_cruise["stats"]
    _scatter_yplus_3d(
        ax_a,
        rec_cruise["surf"]["centers"],
        rec_cruise["surf"]["yplus"],
        cmap,
        norm,
        elev=28,
        azim=-130,
        title=(
            f"(a) {slot} α={rec_cruise['alpha_deg']:+.1f}° Upper/Iso Wall y+\n"
            f"mean={s_cr['mean_yplus']:.3f}, q99={s_cr['q99_yplus']:.2f}, max={s_cr['max_yplus']:.2f}, "
            f"buf[3,30]={100*s_cr['area_frac_buffer_3_to_30']:.2f}%"
        ),
    )

    # Panel (b): Highest AoA front/lower-ish view emphasizing LE & junctions
    ax_b = fig.add_subplot(gs[0, 1], projection="3d")
    s_hi = rec_high["stats"]
    _scatter_yplus_3d(
        ax_b,
        rec_high["surf"]["centers"],
        rec_high["surf"]["yplus"],
        cmap,
        norm,
        elev=-18,
        azim=-52,
        title=(
            f"(b) {slot} α={rec_high['alpha_deg']:+.1f}° Lower/Junction Wall y+\n"
            f"mean={s_hi['mean_yplus']:.3f}, q99={s_hi['q99_yplus']:.2f}, max={s_hi['max_yplus']:.2f}, "
            f"buf[3,30]={100*s_hi['area_frac_buffer_3_to_30']:.2f}%"
        ),
    )

    # Shared band legend across top panels
    legend_handles = [
        Patch(facecolor=YP_COLORS[0], label="[0, 0.5)"),
        Patch(facecolor=YP_COLORS[1], label="[0.5, 1.0) target"),
        Patch(facecolor=YP_COLORS[2], label="[1.0, 2.0)"),
        Patch(facecolor=YP_COLORS[3], label="[2.0, 3.0)"),
        Patch(facecolor=YP_COLORS[4], label="[3, 10) buffer (NO)"),
        Patch(facecolor=YP_COLORS[5], label="[10, 30] buffer (NO)"),
        Patch(facecolor=YP_COLORS[6], label="> 30"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.942),
        ncol=7,
        fontsize=8.2,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
    )

    # Panel (c): Area-weighted histogram + CDF across all 4 AoAs with shaded forbidden [3, 30]
    ax_c = fig.add_subplot(gs[1, 0])
    palette = ["#2563eb", "#059669", "#d97706", "#7c3aed"]
    ax_c.axvspan(3.0, 30.0, color="#ef4444", alpha=0.14, label="Forbidden buffer [3, 30]")
    ax_c.axvline(1.0, color="#0ea5e9", linestyle="--", linewidth=1.2, label="y+ = 1.0")
    ax_c.axvline(3.0, color="#dc2626", linestyle=":", linewidth=1.2, label="y+ = 3.0")
    bins = np.linspace(0.0, 6.0, 121)
    max_x_plot = 5.0
    for idx_r, r in enumerate(records):
        yp = r["surf"]["yplus"]
        ar = r["surf"]["areas"]
        col = palette[idx_r % len(palette)]
        weights = ar / max(float(ar.sum()), 1e-30)
        ax_c.hist(
            np.clip(yp, 0.0, 5.99),
            bins=bins,
            weights=weights * 100.0,
            histtype="step",
            linewidth=1.55,
            color=col,
            label=f"α={r['alpha_deg']:+.1f}° (mean={r['stats']['mean_yplus']:.2f}, buf={100*r['stats']['area_frac_buffer_3_to_30']:.2f}%)",
        )
        max_x_plot = max(max_x_plot, min(8.0, float(r["stats"]["q99_yplus"]) * 1.45))
    ax_c.set_xlim(0.0, max_x_plot)
    ax_c.set_xlabel("Wall y+ (area-weighted wet-wall faces)", fontsize=9.5)
    ax_c.set_ylabel("Wet-wall area fraction per bin [%]", fontsize=9.5)
    ax_c.set_title("(c) Area-Weighted Wall y+ Histogram Across All AoAs", fontsize=10, fontweight="bold")
    ax_c.grid(True, linestyle="--", alpha=0.35)
    ax_c.legend(fontsize=7.6, loc="upper right")

    # Panel (d): Spanwise & streamwise y+ profiles (cruise & high AoA) + compact summary table
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.axhspan(3.0, 30.0, color="#ef4444", alpha=0.14, label="Forbidden buffer [3, 30]")
    ax_d.axhline(1.0, color="#0ea5e9", linestyle="--", linewidth=1.1)
    ax_d.axhline(3.0, color="#dc2626", linestyle=":", linewidth=1.1)

    yc, ycm, ycq95 = _binned_profile(rec_cruise["surf"]["centers"][:, 1], rec_cruise["surf"]["yplus"], rec_cruise["surf"]["areas"])
    yh, yhm, yhq95 = _binned_profile(rec_high["surf"]["centers"][:, 1], rec_high["surf"]["yplus"], rec_high["surf"]["areas"])
    ax_d.plot(yc, ycm, "-o", markersize=3.2, linewidth=1.6, color="#059669", label=f"α={rec_cruise['alpha_deg']:+.1f}° span mean")
    ax_d.plot(yc, ycq95, "--", linewidth=1.2, color="#059669", alpha=0.75, label=f"α={rec_cruise['alpha_deg']:+.1f}° span q95")
    ax_d.plot(yh, yhm, "-s", markersize=3.0, linewidth=1.6, color="#7c3aed", label=f"α={rec_high['alpha_deg']:+.1f}° span mean")
    ax_d.plot(yh, yhq95, "--", linewidth=1.2, color="#7c3aed", alpha=0.75, label=f"α={rec_high['alpha_deg']:+.1f}° span q95")
    ax_d.set_ylim(0.0, max(4.35, float(max(ycq95.max(), yhq95.max())) * 1.15))
    ax_d.set_xlabel("Spanwise coordinate y [m]", fontsize=9.5)
    ax_d.set_ylabel("Wall y+", fontsize=9.5)
    ax_d.set_title("(d) Spanwise y+ Profile (Mean & q95) + Summary Table", fontsize=10, fontweight="bold")
    ax_d.grid(True, linestyle="--", alpha=0.35)
    ax_d.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(0.01, 0.44), ncol=2, framealpha=0.92)

    lines = [
        f"Cells: {mesh_audit.get('volume_cell_count', '?'):,}  |  Layers: {mesh_audit.get('prism_layers', '?')}  |  Stretch: {mesh_audit.get('prism_stretch', '?')}  |  Wake: {mesh_audit.get('wake_spread_deg', '?')}°",
        "AoA    CL      CD       CMy     y+mean  q95   q99   max   <1%    [3,30]%",
    ]
    for r in records:
        ld = r["loads_doc"]["loads"]
        st = r["stats"]
        lines.append(
            f"{r['alpha_deg']:+4.1f}°  {ld['CL']:+.3f}  {ld['CD']:.4f}  {ld['CM_y']:+.3f}  "
            f"{st['mean_yplus']:.3f}  {st['q95_yplus']:.2f}  {st['q99_yplus']:.2f}  {st['max_yplus']:.2f}  "
            f"{100*st['area_frac_lt_1']:5.1f}  {100*st['area_frac_buffer_3_to_30']:6.2f}"
        )
    ax_d.text(
        0.50,
        0.965,
        "\n".join(lines),
        transform=ax_d.transAxes,
        ha="center",
        va="top",
        fontsize=7.0,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#f8fafc", edgecolor="#94a3b8", alpha=0.95),
    )

    c0 = gcases[0]
    fig.suptitle(
        f"{gid} — Wall-Resolved y+≈1.0 Audit (M={c0['mach']:.3f}, Re={c0['reynolds']:.2e}, "
        f"h1={mesh_audit.get('prism_first_layer_m', 0):.2e} m, cells={mesh_audit.get('volume_cell_count', '?'):,})",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )

    out_png = args.out if args.out is not None else (args.results_dir / f"{slot}_yplus_distribution_audit.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)

    summary = {
        "geom_id": gid,
        "slot": slot,
        "mesh_audit": mesh_audit,
        "cases": [
            {
                "case_id": r["case_id"],
                "alpha_deg": r["alpha_deg"],
                "converged_l1": r["loads_doc"]["convergence"].get("converged_l1"),
                "aoa_sweep_iters": r["loads_doc"]["convergence"].get("aoa_sweep_iters"),
                "loads": r["loads_doc"]["loads"],
                "yplus_stats": r["stats"],
                "q995_local_mach": r["loads_doc"]["diagnostics"].get("q995_local_mach"),
            }
            for r in records
        ],
    }
    out_json = out_png.with_name(f"{slot}_yplus_audit_summary.json")
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_png} and {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
