#!/usr/bin/env python3
"""Generate DoE coverage audit and 25-geometry half-mesh gallery PNGs for S-A RANS campaign."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

SA_DIR = Path(__file__).resolve().parent
REPO_ROOT = SA_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SA_DIR) not in sys.path:
    sys.path.insert(0, str(SA_DIR))

from doe_gap_sampler import BOUNDS_7D, build_d0_empirical_anchors  # noqa: E402

MANIFEST_PATH = SA_DIR / "manifest_100_cases.json"
DOE_REPORT_PATH = SA_DIR / "doe_gap_report.json"
MESHES_DIR = SA_DIR / "meshes"

REGIME_COLORS = {
    "A": "#d94801",
    "B": "#1971c2",
    "C": "#2b8a3e",
    "D": "#862e9c",
}
REGIME_LABELS = {
    "A": "Regime A (Canard / 3-Surf)",
    "B": "Regime B (Conv / T-Tail / V-Tail)",
    "C": "Regime C (Strut / Box-Joined)",
    "D": "Regime D (Twin-Boom / Twin-Fus)",
}


def _denorm(val_norm: np.ndarray, key: str) -> np.ndarray:
    lo, hi = BOUNDS_7D[key]
    return lo + val_norm * (hi - lo)


def plot_doe_coverage(manifest: dict, doe_report: dict | None, out_path: Path) -> None:
    z0, w0, _ = build_d0_empirical_anchors(seed=20261225)
    d0_ar = _denorm(z0[:, 0], "ar")
    d0_sw = _denorm(z0[:, 1], "sweep_deg")
    d0_eta = _denorm(z0[:, 2], "eta_multi")
    d0_iw = _denorm(z0[:, 3], "i_wake")
    d0_m = _denorm(z0[:, 4], "mach")
    d0_lr = _denorm(z0[:, 5], "log10_re")
    d0_a = _denorm(z0[:, 6], "alpha_deg")

    geoms = manifest["geometries"]
    cases = manifest["cases"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel 1: AR vs LE Sweep (geometry level)
    ax = axes[0, 0]
    ax.scatter(d0_sw, d0_ar, s=16 * (0.4 + 0.6 * w0), c="#adb5bd", alpha=0.55, label="D0 existing (single-body)", zorder=2)
    ax.axhline(4.10, color="#868e96", ls="--", lw=1.0, alpha=0.8)
    ax.text(73.5, 4.28, "D0 dense AR max = 4.10", ha="right", va="bottom", fontsize=8, color="#495057")
    for reg in ("A", "B", "C", "D"):
        gs = [g for g in geoms if g["regime"] == reg]
        if gs:
            ax.scatter(
                [g["doe_descriptors"]["sweep_deg"] for g in gs],
                [g["doe_descriptors"]["ar"] for g in gs],
                s=68,
                c=REGIME_COLORS[reg],
                edgecolors="white",
                linewidths=0.8,
                label=REGIME_LABELS[reg],
                zorder=4,
            )
    ax.set_xlabel("Effective LE Sweep [deg]")
    ax.set_ylabel("Aspect Ratio AR = b² / S_ref")
    ax.set_title("1. Geometry Space: AR vs Sweep (25 Multi-Wing Geoms)")
    ax.grid(True, alpha=0.25)

    # Panel 2: Mach vs log10(Re) (geometry level)
    ax = axes[0, 1]
    ax.scatter(d0_m, d0_lr, s=16 * (0.4 + 0.6 * w0), c="#adb5bd", alpha=0.55, zorder=2)
    ax.axvline(0.50, color="#e03131", ls="--", lw=1.0, alpha=0.75)
    ax.axhline(6.25, color="#1971c2", ls="--", lw=1.0, alpha=0.75)
    ax.text(0.505, 7.82, "D0 dense M≥0.50 void", fontsize=7.8, color="#c92a2a", va="top")
    ax.text(0.06, 6.20, "Low-Re UAV (≤6.25)", fontsize=7.8, color="#1864ab", va="top")
    for reg in ("A", "B", "C", "D"):
        gs = [g for g in geoms if g["regime"] == reg]
        if gs:
            ax.scatter(
                [g["mach"] for g in gs],
                [math.log10(g["reynolds"]) for g in gs],
                s=68,
                c=REGIME_COLORS[reg],
                edgecolors="white",
                linewidths=0.8,
                zorder=4,
            )
    ax.set_xlabel("Freestream Mach M_∞")
    ax.set_ylabel("log10(Re_c)")
    ax.set_title("2. Flight Regime: Mach vs Reynolds (Subcritical Envelope)")
    ax.grid(True, alpha=0.25)

    # Panel 3: Mach vs Alpha (100 snapshot level)
    ax = axes[1, 0]
    ax.scatter(d0_m, d0_a, s=14 * (0.4 + 0.6 * w0), c="#adb5bd", alpha=0.50, zorder=2)
    ax.axvline(0.50, color="#e03131", ls="--", lw=1.0, alpha=0.75)
    ax.axhline(2.0, color="#868e96", ls=":", lw=1.0, alpha=0.8)
    for reg in ("A", "B", "C", "D"):
        cs = [c for c in cases if c["regime"] == reg]
        if cs:
            ax.scatter(
                [c["mach"] for c in cs],
                [c["alpha_deg"] for c in cs],
                s=34,
                c=REGIME_COLORS[reg],
                alpha=0.88,
                edgecolors="white",
                linewidths=0.5,
                zorder=4,
            )
    ax.set_xlabel("Freestream Mach M_∞")
    ax.set_ylabel("Angle of Attack α [deg]")
    ax.set_title("3. Polar Coverage: Mach vs α (100 Snapshots)")
    ax.grid(True, alpha=0.25)

    # Panel 4: Multi-component wetted fraction vs Wake crossflow interference
    ax = axes[1, 1]
    ax.scatter(d0_eta, d0_iw, s=36, c="#adb5bd", edgecolors="#495057", linewidths=0.5, alpha=0.85, label="D0 (all η=0, I_wake=0)", zorder=3)
    for reg in ("A", "B", "C", "D"):
        gs = [g for g in geoms if g["regime"] == reg]
        if gs:
            ax.scatter(
                [g["doe_descriptors"]["eta_multi"] for g in gs],
                [g["doe_descriptors"]["i_wake"] for g in gs],
                s=68,
                c=REGIME_COLORS[reg],
                edgecolors="white",
                linewidths=0.8,
                zorder=4,
            )
    ax.set_xlabel("Multi-Component Wetted Fraction η_multi = 1 - max(S_c)/S_tot")
    ax.set_ylabel("Wake Crossflow Index I_wake = RMS_A(|w_wake_cross_n|)")
    ax.set_title("4. Multi-Wing Coupling Void: η_multi vs I_wake")
    ax.grid(True, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, frameon=True, fontsize=9)
    impr = ""
    if doe_report and "stage1_geometry_selection" in doe_report:
        pct = doe_report["stage1_geometry_selection"].get("cmaxpro_improvement_pct", 0.0)
        impr = f"  |  Stage-1 Conditional MaxPro: {pct:+.1f}% vs naive"
    fig.suptitle(
        f"S-A RANS Multi-Wing Gap-Filling DoE vs Existing 13,234-Case D0{impr}",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.895))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_geometry_gallery(manifest: dict, out_path: Path) -> None:
    geoms = manifest["geometries"]
    n = len(geoms)
    ncols = 5
    nrows = math.ceil(n / ncols)
    fig = plt.figure(figsize=(18.0, 3.6 * nrows), dpi=140)
    fig.patch.set_facecolor("white")

    for idx, g in enumerate(geoms):
        ax = fig.add_subplot(nrows, ncols, idx + 1, projection="3d")
        npz_path = SA_DIR / g["dpanel_npz"]
        with np.load(npz_path, allow_pickle=False) as d:
            xyz = np.asarray(d["xyz"], dtype=np.float64)
            faces = np.asarray(d["faces"], dtype=np.int64)
        tris = xyz[faces]

        reg = g["regime"]
        face_col = REGIME_COLORS.get(reg, "#495057")
        poly = Poly3DCollection(
            tris,
            facecolors=face_col,
            edgecolors=(0.15, 0.15, 0.18, 0.16),
            linewidths=0.18,
            alpha=0.86,
        )
        ax.add_collection3d(poly)

        mn = xyz.min(axis=0)
        mx = xyz.max(axis=0)
        ctr = 0.5 * (mn + mx)
        span = max(float(np.max(mx - mn)), 1e-3) * 0.56
        ax.set_xlim(ctr[0] - span, ctr[0] + span)
        ax.set_ylim(max(0.0, ctr[1] - span), max(0.0, ctr[1] - span) + 2.0 * span)
        ax.set_zlim(ctr[2] - span, ctr[2] + span)
        ax.set_box_aspect((1.0, 1.0, 0.72))
        ax.view_init(elev=24, azim=-132)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_axis_off()

        # Append STAR-CCM+ cell count if mesh audit exists
        audit_p = MESHES_DIR / g["geom_id"] / f"{g['geom_id']}_mesh_audit.json"
        cell_tag = ""
        if audit_p.is_file():
            ad = json.loads(audit_p.read_text(encoding="utf-8"))
            cell_tag = f"\nSTAR-CCM+: {ad['volume_cell_count'] / 1e6:.2f}M cells"

        aoa_str = ",".join(f"{a:g}" for a in g["aoas_deg"])
        fam_short = g["actual_family"].replace("_layout", "").replace("conventional_", "conv_")
        ax.set_title(
            f"{g['slot']} · {fam_short} (fold_{g['cv_fold']})\n"
            f"AR={g['doe_descriptors']['ar']:.1f}  M={g['mach']:.2f}  Re={g['reynolds']/1e6:.2f}M\n"
            f"α=[{aoa_str}]°{cell_tag}",
            fontsize=8.0,
            pad=-2,
            color="#212529",
            fontweight="semibold" if audit_p.is_file() else "normal",
        )

    fig.suptitle(
        "25 Sampled Pure-Airframe Positive-y Half-Models (100 S-A RANS Snapshots, Bold = STAR-CCM+ Meshed)",
        fontsize=13.5,
        fontweight="bold",
        y=0.992,
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.01, wspace=0.04, hspace=0.14)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    doe_report = json.loads(DOE_REPORT_PATH.read_text(encoding="utf-8")) if DOE_REPORT_PATH.is_file() else None
    cov_png = MESHES_DIR / "doe_coverage_audit.png"
    gal_png = MESHES_DIR / "dpanel_25_geometries_gallery.png"
    plot_doe_coverage(manifest, doe_report, cov_png)
    plot_geometry_gallery(manifest, gal_png)
    print(f"Wrote {cov_png} ({cov_png.stat().st_size // 1024} KB)")
    print(f"Wrote {gal_png} ({gal_png.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
