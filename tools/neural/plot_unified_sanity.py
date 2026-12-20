"""Generate Stage A diagnostic figures for the raw-verified unified 5-fold RANS database."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from panel.neural import project_surface_rans_to_panel
from tools.neural.blendednet_io import load_blendednet_cases, read_blendednet_vtk
from tools.neural.external_adapters import read_su2_surface_vtu
from tools.neural.unified_db import mesh_face_geometry_np


def _plot_fig1_projection(manifest: dict, report: dict, data_root: Path, out_path: Path) -> None:
    proj_cfg = manifest["projection_config"]
    k_star = int(proj_cfg["k_nearest"])
    nw_star = float(proj_cfg["normal_weight"])
    sweep = report.get("projection_calibration", {}).get("sweep", [])

    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.28)

    # Top row: calibration sweep summary
    if sweep:
        ks = sorted({int(r["k_nearest"]) for r in sweep})
        nws = sorted({float(r["normal_weight"]) for r in sweep})
        rough_mat = np.zeros((len(ks), len(nws)))
        flip_mat = np.zeros((len(ks), len(nws)))
        peak_mat = np.zeros((len(ks), len(nws)))
        for r in sweep:
            i = ks.index(int(r["k_nearest"]))
            j = nws.index(float(r["normal_weight"]))
            rough_mat[i, j] = float(r["mean_roughness_ratio"])
            flip_mat[i, j] = float(r["mean_lap_sign_flip_rate"])
            peak_mat[i, j] = float(r["mean_peak_err_rel"])
        for col, (mat, title, cmap) in enumerate([
            (rough_mat, "Smooth Roughness Ratio (vs k=1)", "viridis_r"),
            (flip_mat, "Laplacian Sign-Flip Rate (sawtooth)", "magma_r"),
            (peak_mat, "LE Suction Peak Rel. Error", "cividis_r"),
        ]):
            ax = fig.add_subplot(gs[0, col])
            im = ax.imshow(mat, cmap=cmap, aspect="auto")
            ax.set_xticks(range(len(nws)))
            ax.set_xticklabels([f"{v:.2f}" for v in nws])
            ax.set_yticks(range(len(ks)))
            ax.set_yticklabels([f"k={v}" for v in ks])
            ax.set_xlabel("normal_weight")
            ax.set_title(title, fontsize=10)
            for i in range(len(ks)):
                for j in range(len(nws)):
                    mark = "*" if (ks[i] == k_star and abs(nws[j] - nw_star) < 1e-6) else ""
                    ax.text(j, i, f"{mat[i,j]:.3f}{mark}", ha="center", va="center", color="white" if mat[i,j] > np.median(mat) else "black", fontsize=9, fontweight="bold" if mark else "normal")
            fig.colorbar(im, ax=ax, fraction=0.046)

    # Bottom row: chordwise slice comparison (raw vs k=1 vs k=k*) on 1 BWB + 1 Double-Delta from fold_0
    f0_dir = Path(manifest["folds"]["fold_0"]["dir"])
    sample_bn = sample_dd = None
    for sp in sorted(f0_dir.glob("shard_*.pt")):
        for rec in torch.load(sp, map_location="cpu", weights_only=False):
            if sample_bn is None and rec["dataset"] == "blendednet" and float(rec["alpha_deg"]) > 6.0:
                sample_bn = rec
            if sample_dd is None and rec["dataset"] == "double_delta" and float(rec["alpha_deg"]) >= 15.0:
                sample_dd = rec
            if sample_bn is not None and sample_dd is not None:
                break
        if sample_bn is not None and sample_dd is not None:
            break

    bn_cases = {}
    for sp_name in ("train", "test"):
        for c in load_blendednet_cases(data_root / "blendednet" / "extracted", sp_name):
            bn_cases[f"{sp_name}:{c.case_name}"] = c.vtk_path
    dd_m = json.loads((data_root / "double_delta" / "dpanel_ready" / "manifest.json").read_text(encoding="utf-8"))
    dd_paths = {}
    for sp_name, sp_d in dd_m["splits"].items():
        canon = "test" if sp_name == "holdout" else sp_name
        for r in sp_d["records"]:
            dd_paths[f"{canon}:dd_{canon}_{r['case_name']}"] = data_root / "double_delta" / "extracted" / r["surface_vtu"]

    for idx_col, (label, rec, path_map, kind, eta_tgt) in enumerate([
        ("BlendedNet Upper Cp Slice", sample_bn, bn_cases, "vtk", 0.35),
        ("Double-Delta Upper Cp Slice", sample_dd, dd_paths, "vtu", 0.45),
    ]):
        ax = fig.add_subplot(gs[1, idx_col])
        if rec is None or rec["case_name"] not in path_map:
            ax.set_title(f"{label} (unavailable)")
            continue
        raw_p = path_map[rec["case_name"]]
        surf = read_blendednet_vtk(raw_p) if kind == "vtk" else read_su2_surface_vtu(raw_p)
        xyz = rec["xyz"].numpy().astype(np.float64)
        faces = rec["faces"].numpy().astype(np.int64)
        ref_pt = tuple(float(v) for v in rec.get("ref_point", (0.0, 0.0, 0.0)))
        cp_k1, _ = project_surface_rans_to_panel(
            surf["face_centers"], surf["face_normals"], surf["face_areas"],
            surf["face_cp"], surf["face_cf"], xyz, faces,
            ref_point=ref_pt, normal_weight=0.25, k_nearest=1, preserve_loads=True,
        )
        cp_ks = rec["cp_rans"].numpy()
        ctrs_p, nrms_p, _ = mesh_face_geometry_np(xyz, faces)
        y_max = float(np.max(np.abs(ctrs_p[:, 1])))
        y_t = eta_tgt * y_max
        bw = 0.06 * y_max
        m_raw = (surf["face_normals"][:, 2] > 0.3) & (np.abs(surf["face_centers"][:, 1] - y_t) < 0.35 * bw)
        m_p = (nrms_p[:, 2] > 0.3) & (np.abs(ctrs_p[:, 1] - y_t) < bw)
        ord_p = np.argsort(ctrs_p[m_p, 0])
        ax.scatter(surf["face_centers"][m_raw, 0], surf["face_cp"][m_raw], s=3, alpha=0.35, color="#718096", label="Raw CFD")
        ax.plot(ctrs_p[m_p, 0][ord_p], cp_k1[m_p][ord_p], "--", lw=1.3, color="#dd6b20", label="Proj k=1 (nw=0.25)")
        ax.plot(ctrs_p[m_p, 0][ord_p], cp_ks[m_p][ord_p], "-", lw=1.8, color="#2b6cb0", label=f"Proj k={k_star} (nw={nw_star:.2f})")
        ax.invert_yaxis()
        ax.set_xlabel("x")
        ax.set_ylabel("Cp")
        ax.set_title(f"{label}\n{rec['case_name']} (a={rec['alpha_deg']:.1f}°, eta~{eta_tgt})", fontsize=9)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)

    # Panel 6: reject reason summary counts
    ax = fig.add_subplot(gs[1, 2])
    rsn_by_ds = report.get("reject_reasons_by_dataset", {})
    all_rsn = sorted({k for d in rsn_by_ds.values() for k in d})
    if all_rsn:
        ds_list = [d for d in manifest["datasets"] if d in rsn_by_ds]
        bottom = np.zeros(len(all_rsn))
        for ds in ds_list:
            vals = np.array([rsn_by_ds[ds].get(r, 0) for r in all_rsn], dtype=float)
            ax.barh(range(len(all_rsn)), vals, left=bottom, label=ds)
            bottom += vals
        ax.set_yticks(range(len(all_rsn)))
        ax.set_yticklabels(all_rsn, fontsize=8)
        ax.set_xlabel("Quarantined / OOD Cases")
        ax.set_title("Raw-Verified Defect & OOD Counts", fontsize=10)
        ax.legend(fontsize=7)
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle(f"Stage A: Projection De-Aliasing Calibration (Selected k={k_star}, nw={nw_star:.2f})", fontsize=13)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_fig2_anomalies(manifest: dict, out_path: Path) -> None:
    q_data = json.loads(Path(manifest["quarantine_manifest_path"]).read_text(encoding="utf-8"))
    q_recs = q_data["records"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    # 1. Double-Delta AUSM vs JST max Cp
    dd_ausm = [r["audit"]["cp_raw_max"] for r in q_recs if r["dataset"] == "double_delta" and "scheme_fallback_ausm" in r["reasons"]]
    f0_dir = Path(manifest["folds"]["fold_0"]["dir"])
    dd_jst_max = []
    for sp in sorted(f0_dir.glob("shard_*.pt")):
        for rec in torch.load(sp, map_location="cpu", weights_only=False):
            if rec["dataset"] == "double_delta":
                dd_jst_max.append(float(rec["cp_rans"].max()))
    axes[0].hist(dd_jst_max, bins=25, alpha=0.7, color="#2b6cb0", label=f"JST clean (fold0 n={len(dd_jst_max)})", density=True)
    if dd_ausm:
        axes[0].hist(dd_ausm, bins=20, alpha=0.75, color="#e53e3e", label=f"AUSM quarantined (n={len(dd_ausm)})", density=True)
    axes[0].axvline(1.023, color="k", linestyle="--", lw=1.2, label="Cp_stag(M=0.3)=1.023")
    axes[0].set_title("Double-Delta: JST vs AUSM Max Cp")
    axes[0].set_xlabel("Max Surface Cp")
    axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.25)

    # 2. BlendedNet load-vs-VTK inconsistencies
    bn_inc = [r for r in q_recs if r["dataset"] == "blendednet" and "load_surface_inconsistency" in r["reasons"]]
    if bn_inc:
        dcl = [r["audit"]["delta_cl_rans_vtk"] for r in bn_inc]
        dcmy = [r["audit"]["delta_cmy_rans_vtk"] for r in bn_inc]
        dcd = [r["audit"]["delta_cd_rans_vtk"] * 1e4 for r in bn_inc]
        sc = axes[1].scatter(dcl, dcmy, c=dcd, cmap="inferno", s=55, edgecolor="k", lw=0.4)
        fig.colorbar(sc, ax=axes[1], label="|ΔCD| (counts)")
        for r in sorted(bn_inc, key=lambda x: -x["audit"]["delta_cmy_rans_vtk"])[:3]:
            axes[1].annotate(r["case_name"].split(":")[-1], (r["audit"]["delta_cl_rans_vtk"], r["audit"]["delta_cmy_rans_vtk"]), fontsize=7)
    axes[1].set_title(f"BlendedNet Table vs VTK Mismatch (n={len(bn_inc)})")
    axes[1].set_xlabel("|CL_table - CL_vtk|")
    axes[1].set_ylabel("|CMy_table - CMy_vtk|")
    axes[1].grid(alpha=0.25)

    # 3. Symmetry violations (|CY| vs |Cl_roll|)
    bn_sym = [r for r in q_recs if "broken_bilateral_symmetry" in r["reasons"]]
    if bn_sym:
        cy = [abs(r["audit"]["cy_raw"]) for r in bn_sym]
        clr = [abs(r["audit"]["cl_roll_raw"]) for r in bn_sym]
        al = [abs(r["alpha_deg"]) for r in bn_sym]
        sc = axes[2].scatter(cy, clr, c=al, cmap="viridis", s=35, alpha=0.8)
        fig.colorbar(sc, ax=axes[2], label="|alpha| (deg)")
    axes[2].axvline(0.005, color="r", linestyle="--", lw=1.0)
    axes[2].axhline(0.003, color="r", linestyle="--", lw=1.0)
    axes[2].set_title(f"Raw Bilateral Asymmetry Quarantined (n={len(bn_sym)})")
    axes[2].set_xlabel("|CY_raw|")
    axes[2].set_ylabel("|Cl_roll_raw|")
    axes[2].grid(alpha=0.25)

    fig.suptitle("Stage A: Confirmed Upstream Raw CFD Defects (Quarantined from Training)", fontsize=13)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_fig3_coverage(manifest: dict, report: dict, out_path: Path) -> None:
    ds_list = list(manifest["datasets"])
    folds = manifest["folds"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    # 1. Per-fold case counts stacked by dataset
    x = np.arange(5)
    bottom = np.zeros(5)
    for ds in ds_list:
        vals = np.array([folds[f"fold_{k}"]["by_dataset"].get(ds, 0) for k in range(5)], dtype=float)
        axes[0, 0].bar(x, vals, bottom=bottom, label=ds)
        bottom += vals
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels([f"fold_{k}" for k in range(5)])
    axes[0, 0].set_ylabel("Clean L1 Cases")
    axes[0, 0].set_title(f"Unified 5-Fold Case Balance (Total={manifest['total_clean_l1_cases']})")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(axis="y", alpha=0.25)

    # 2. RANS true shock rate vs Panel inviscid spike rate
    stats = report["stats_by_dataset"]
    w = 0.35
    xs = np.arange(len(ds_list))
    rans_sr = [100.0 * stats[d]["rans_true_shock_count"] / max(stats[d]["raw_total"], 1) for d in ds_list]
    pan_sr = [100.0 * stats[d]["panel_inviscid_spike_count"] / max(stats[d]["raw_total"], 1) for d in ds_list]
    axes[0, 1].bar(xs - w / 2, rans_sr, width=w, color="#e53e3e", label="RANS true shock (M_loc^RANS)")
    axes[0, 1].bar(xs + w / 2, pan_sr, width=w, color="#718096", label="Panel inviscid spike (q99.5>=0.95)")
    axes[0, 1].set_xticks(xs)
    axes[0, 1].set_xticklabels(ds_list, rotation=15)
    axes[0, 1].set_ylabel("Rate (%)")
    axes[0, 1].set_title("RANS True Shock vs Panel Inviscid Spike")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(axis="y", alpha=0.25)

    # 3 & 4. Alpha / Mach / Re coverage across fold_0..fold_4
    by_ds_am = {ds: ([], [], []) for ds in ds_list}
    for k in range(5):
        f_dir = Path(folds[f"fold_{k}"]["dir"])
        for sp in sorted(f_dir.glob("shard_*.pt")):
            for rec in torch.load(sp, map_location="cpu", weights_only=False):
                ds = str(rec["dataset"])
                by_ds_am[ds][0].append(float(rec["alpha_deg"]))
                by_ds_am[ds][1].append(float(rec["mach"]))
                by_ds_am[ds][2].append(np.log10(max(float(rec["reynolds"]), 1.0)))

    for ds in ds_list:
        a, m, lr = by_ds_am[ds]
        axes[1, 0].scatter(a, m, s=6, alpha=0.35, label=f"{ds} (n={len(a)})")
        axes[1, 1].hist(lr, bins=25, alpha=0.55, label=ds, density=True)
    axes[1, 0].set_xlabel("alpha (deg)")
    axes[1, 0].set_ylabel("Mach")
    axes[1, 0].set_title("Unified Flight Envelope (alpha vs Mach)")
    axes[1, 0].legend(fontsize=7, markerscale=2.5)
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].set_xlabel("log10(Re)")
    axes[1, 1].set_ylabel("Density")
    axes[1, 1].set_title("Reynolds Number Distribution Across 4 RANS Topologies")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.25)

    fig.suptitle(f"Unified 5-Fold RANS Database Coverage (split_hash={manifest['split_hash']})", fontsize=13)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Stage A unified 5-fold RANS sanity audit figures.")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--report", type=str, required=True)
    parser.add_argument("--data-root", type=str, default="/mnt/sda/zyx/Dpanel/data")
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    data_root = Path(args.data_root)

    _plot_fig1_projection(manifest, report, data_root, out_dir / "fig1_projection_dealiasing.png")
    _plot_fig2_anomalies(manifest, out_dir / "fig2_confirmed_raw_anomalies.png")
    _plot_fig3_coverage(manifest, report, out_dir / "fig3_unified_5fold_coverage.png")
    print(f"[plot_unified_sanity] Wrote 3 figures to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
