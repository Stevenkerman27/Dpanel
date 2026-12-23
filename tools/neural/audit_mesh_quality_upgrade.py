"""Build native ``loft_mesh`` v5 caches for BlendedNet/Double-Delta and audit all 5 datasets.

Produces:
  - ``mesh_quality_upgrade_report.json``: per-dataset aspect ratio, smooth-neighbor area jump,
    ``build_panel_mesh`` validity counts (`100%` target across all 1,437 geometries), and
    same-side leading-edge ``|dCp|`` jump comparison (`v2` vs `v4` vs `v5` with 7pt quadrature).
  - ``fig_mesh_quality_upgrade.png``: visual side-by-side verification of BWB `geom_000`,
    BWB `geom_00` LE `Cp`, Double-Delta `α=17°` LE `Cp`, Delta `65°` mesh, and 5-dataset AR bar chart.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

from panel.neural import (
    build_panel_mesh,
    compact_surface_mesh,
    compute_le_cp_jump_metrics,
    compute_mesh_quality_metrics,
    load_rans_mesh_smoothing_config,
    project_surface_field_conservative,
    project_surface_rans_to_panel,
)
from tools.neural.blendednet_io import (
    export_blendednet_loft_meshes,
    load_blendednet_cases,
    load_blendednet_geom_params,
    read_blendednet_vtk,
)
from tools.neural.external_adapters import (
    _build_delta_wing_mesh,
    _build_legacy_prowim_wing_mesh,
    _load_or_extract_dd_mesh,
    _mf_vortexnet_pkl_meta,
    build_double_delta_specs,
    build_mf_vortexnet_specs,
    build_optiwing3d_specs,
    build_prowim_specs,
    double_delta_mesh_fingerprint,
    loft_symmetric_wing,
    naca4_section,
    read_su2_surface_vtu,
)


def _tri_ar_per_face(xyz: np.ndarray, faces: np.ndarray) -> np.ndarray:
    t = xyz[faces]
    e0 = np.linalg.norm(t[:, 1] - t[:, 0], axis=1)
    e1 = np.linalg.norm(t[:, 2] - t[:, 1], axis=1)
    e2 = np.linalg.norm(t[:, 0] - t[:, 2], axis=1)
    em = np.maximum(np.maximum(e0, e1), e2)
    a2 = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    return (em * em) / np.maximum(a2, 1e-15)


def _check_build_ok(
    xyz: np.ndarray,
    faces: np.ndarray,
    *,
    ref_area: float,
    ref_chord: float,
    ref_point=(0.0, 0.0, 0.0),
) -> bool:
    try:
        xc, fc, _ = compact_surface_mesh(xyz, faces)
        build_panel_mesh(xc, fc, ref_area=ref_area, ref_chord=ref_chord, ref_point=ref_point, symmetry=True)
        return True
    except Exception:
        return False


def _summarize_rows(rows: list[dict[str, Any]], *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    out: dict[str, Any] = {
        "count": len(rows),
        "valid_panel_mesh": sum(1 for r in rows if r["panel_mesh_ok"]),
        "median_n_faces": float(np.median([r["n_faces"] for r in rows])),
        "median_ar": float(np.median([r["median_ar"] for r in rows])),
        "median_p95_ar": float(np.median([r["p95_ar"] for r in rows])),
        "worst_p95_ar": float(np.max([r["p95_ar"] for r in rows])),
        "median_max_ar": float(np.median([r["max_ar"] for r in rows])),
        "worst_max_ar": float(np.max([r["max_ar"] for r in rows])),
        "mean_pct_ar_gt_15": float(np.mean([r["pct_ar_gt_15"] for r in rows])),
        "median_p99_area_jump": float(np.median([r["p99_area_jump"] for r in rows])),
        "worst_p99_area_jump": float(np.max([r["p99_area_jump"] for r in rows])),
        "worst_max_area_jump": float(np.max([r["max_area_jump"] for r in rows])),
    }
    if extra:
        out.update(extra)
    return out


def _project_legacy_6d(surf: dict[str, np.ndarray], xyz: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tris = xyz[faces]
    dc = tris.mean(axis=1)
    cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm = np.linalg.norm(cr, axis=1)
    da = 0.5 * nrm
    dn = cr / np.maximum(nrm[:, None], 1e-30)
    return np.asarray(
        project_surface_field_conservative(
            surf["face_centers"],
            surf["face_areas"],
            surf["face_cp"],
            dc,
            da,
            src_normals=surf["face_normals"],
            dst_normals=dn,
            normal_weight=0.08,
            k_nearest=8,
            power=2.0,
        ),
        dtype=np.float64,
    )


def _build_legacy_delta_mesh(sweep_deg: float, naca: str, c_root: float, b_half: float) -> tuple[np.ndarray, np.ndarray]:
    nc, ns_half, cap_panels, tip_clip, te_beta = 16, 14, 2, 0.95, 0.75
    eta = np.linspace(0.0, tip_clip, ns_half + 1)
    y_st = eta * float(b_half)
    x_le = y_st * np.tan(np.deg2rad(float(sweep_deg)))
    chord_y = np.maximum(float(c_root) - x_le, 1e-4)
    u = np.linspace(0.0, 1.0, nc + 1)
    xi = (1.0 - np.cos(te_beta * np.pi * u)) / (1.0 - np.cos(te_beta * np.pi))
    x_mat = x_le[:, None] + chord_y[:, None] * xi[None, :]
    zu_u, zl_u = naca4_section(naca, xi)
    zu_mat = chord_y[:, None] * zu_u[None, :]
    zl_mat = chord_y[:, None] * zl_u[None, :]
    return loft_symmetric_wing(y_st, x_mat, zu_mat, x_mat, zl_mat, cap_panels=cap_panels)


def _plot_upper_zoom(
    ax: plt.Axes,
    xyz: np.ndarray,
    faces: np.ndarray,
    cp: np.ndarray | None,
    *,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    vmin: float = -1.2,
    vmax: float = 0.6,
    title: str,
    lw: float = 0.35,
) -> None:
    t = xyz[faces]
    nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    upper = nrm[:, 2] > 0.0
    fu = faces[upper]
    tri = mtri.Triangulation(xyz[:, 0], xyz[:, 1], fu)
    if cp is not None:
        ax.tripcolor(tri, facecolors=np.clip(cp[upper], vmin, vmax), cmap="RdYlBu_r", vmin=vmin, vmax=vmax, shading="flat")
    else:
        ar = _tri_ar_per_face(xyz, fu)
        ax.tripcolor(tri, facecolors=np.clip(ar, 1.0, 20.0), cmap="viridis", vmin=1.0, vmax=20.0, shading="flat")
    ax.triplot(tri, color="k", lw=lw, alpha=0.58)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=8.8)
    ax.set_xticks([])
    ax.set_yticks([])


def _audit_one_bn(task: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    g = str(task["geom_name"])
    sp = str(task["split"])
    p2 = Path(task["v2_path"])
    m2 = None
    if p2.exists():
        d2 = np.load(p2)
        x2, f2 = np.asarray(d2["xyz"], dtype=np.float64), np.asarray(d2["faces"], dtype=np.int64)
        m2 = compute_mesh_quality_metrics(x2, f2)
        m2["panel_mesh_ok"] = _check_build_ok(x2, f2, ref_area=1.0, ref_chord=1.0)
    p5 = Path(task["v5_path"])
    m5 = None
    if p5.exists():
        d5 = np.load(p5, allow_pickle=True)
        x5, f5 = np.asarray(d5["xyz"], dtype=np.float64), np.asarray(d5["faces"], dtype=np.int64)
        mode = str(d5["export_mode"].item()) if "export_mode" in d5 else "unknown"
        m5 = compute_mesh_quality_metrics(x5, f5)
        m5["geom_name"] = g
        m5["split"] = sp
        m5["export_mode"] = mode
        m5["panel_mesh_ok"] = _check_build_ok(x5, f5, ref_area=1.0, ref_chord=1.0)
    return m2, m5


def _extract_and_audit_one_dd(task: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any], np.ndarray | None, np.ndarray]:
    x5, f5 = _load_or_extract_dd_mesh(
        Path(task["cache_p"]),
        Path(task["ref_vtu"]),
        float(task["bw2"]),
        mesh_fp=str(task["mesh_fp"]),
        target_faces=int(task["target_faces"]),
        min_half_thickness_ratio=float(task["min_half_thickness_ratio"]),
    )
    m5 = compute_mesh_quality_metrics(x5, f5)
    m5["geom_name"] = str(task.get("geom_key", ""))
    m5["panel_mesh_ok"] = _check_build_ok(
        x5, f5, ref_area=float(task["ref_area"]), ref_chord=float(task["ref_chord"]), ref_point=tuple(task["ref_point"])
    )
    p2 = Path(task["v2_path"])
    m2 = None
    ar2 = None
    if p2.exists():
        d2 = np.load(p2)
        x2, f2 = np.asarray(d2["xyz"], dtype=np.float64), np.asarray(d2["faces"], dtype=np.int64)
        m2 = compute_mesh_quality_metrics(x2, f2)
        m2["panel_mesh_ok"] = _check_build_ok(
            x2, f2, ref_area=float(task["ref_area"]), ref_chord=float(task["ref_chord"]), ref_point=tuple(task["ref_point"])
        )
        ar2 = _tri_ar_per_face(x2, f2)
    return m2, m5, ar2, _tri_ar_per_face(x5, f5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build native loft_mesh v5 caches and run 5-dataset audit.")
    parser.add_argument("--data-root", type=str, default="/mnt/sda/zyx/Dpanel/data")
    parser.add_argument("--report-dir", type=str, default="/mnt/sda/zyx/Dpanel/models/rans_head/20261221_stage_d0_unified_v3_sanity")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--overwrite-meshes", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    data_root = Path(args.data_root)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    rcfg = load_rans_mesh_smoothing_config()

    # 1. Build all 1,099 BlendedNet train + test native loft_mesh v5 meshes.
    bn_root = data_root / "blendednet" / "extracted"
    bn_v2_root = data_root / "blendednet" / "precomputed_v2" / "vsp_meshes"
    bn_v4_root = data_root / "blendednet" / "precomputed_v3" / "vsp_meshes"
    bn_v5_bak_root = data_root / "blendednet" / "precomputed_v3" / "universal_meshes_v6"
    bn_v5_root = data_root / "blendednet" / "precomputed_v3" / "universal_meshes_v7"
    bn_rows_v2: list[dict[str, Any]] = []
    bn_rows_v5: list[dict[str, Any]] = []
    bn_export_modes: Counter[str] = Counter()
    bn_split_valid: dict[str, dict[str, int]] = {}
    bn_failed_geoms: list[str] = []

    for sp in ("train", "test"):
        cases = load_blendednet_cases(bn_root, sp, only_existing_vtk=True)
        vtk_by_geom: dict[str, Path] = {}
        for c in cases:
            vtk_by_geom.setdefault(c.geom_name, c.vtk_path)
        needed = sorted(vtk_by_geom.keys())
        all_gp = load_blendednet_geom_params(bn_root, sp)
        sub_gp = {g: all_gp[g] for g in needed if g in all_gp}
        if not args.overwrite_meshes:
            sp_dir = bn_v5_root / sp
            if sp_dir.is_dir():
                unverified = 0
                for g in needed:
                    pf = sp_dir / f"{g}.npz"
                    if pf.exists():
                        with np.load(pf, allow_pickle=True) as dz:
                            md = str(dz["export_mode"].item()) if "export_mode" in dz else "unknown"
                        if md not in ("gmsh5_universal_v7",):
                            pf.unlink()
                            unverified += 1
                if unverified:
                    print(f"[mesh_audit] Unlinked {unverified} unverified BlendedNet {sp} cached mesh(es) for re-verification", flush=True)
        print(f"[mesh_audit] Slicing BlendedNet {sp} via native loft_mesh: {len(sub_gp)} geoms (workers={args.workers}) ...", flush=True)
        export_blendednet_loft_meshes(
            sub_gp,
            bn_v5_root / sp,
            vtk_paths=vtk_by_geom,
            data_root=bn_root,
            split=sp,
            workers=args.workers,
            overwrite_stale=args.overwrite_meshes,
        )
        ok_v2 = ok_v5 = 0
        bn_tasks = [
            {
                "geom_name": g,
                "split": sp,
                "v2_path": str(bn_v2_root / sp / f"{g}.npz"),
                "v5_path": str(bn_v5_root / sp / f"{g}.npz"),
            }
            for g in needed
        ]
        with ProcessPoolExecutor(max_workers=min(args.workers, 16)) as pool:
            for m2, m5 in pool.map(_audit_one_bn, bn_tasks):
                if m2 is not None:
                    ok_v2 += int(m2["panel_mesh_ok"])
                    bn_rows_v2.append(m2)
                if m5 is not None:
                    bn_export_modes[str(m5["export_mode"])] += 1
                    if not m5["panel_mesh_ok"]:
                        bn_failed_geoms.append(f"{sp}/{m5['geom_name']}")
                    ok_v5 += int(m5["panel_mesh_ok"])
                    bn_rows_v5.append(m5)
        bn_split_valid[sp] = {"total_geoms": len(needed), "valid_v2": ok_v2, "valid_v5": ok_v5}
        print(f"[mesh_audit] BlendedNet {sp}: valid_panel_mesh v2={ok_v2}/{len(needed)} -> v5={ok_v5}/{len(needed)}", flush=True)

    # 2. Extract all 272 Double-Delta train + test native loft_mesh v5 meshes and audit vs v2.
    dd_root = data_root / "double_delta"
    dd_v2_root = dd_root / "precomputed_v2" / "extracted_meshes"
    dd_v5_root = dd_root / "precomputed_v3" / "universal_meshes_v7"
    dd_v4_bak = report_dir / "tmp_dd_v4_snapshot"
    dd_rows_v2: list[dict[str, Any]] = []
    dd_rows_v5: list[dict[str, Any]] = []
    dd_failed_geoms: list[str] = []
    mesh_cfg, mesh_fp = double_delta_mesh_fingerprint()
    dd_manifest = json.loads((dd_root / "dpanel_ready" / "manifest.json").read_text(encoding="utf-8"))
    del dd_v4_bak
    for sp in ("train", "test"):
        src_sp = "holdout" if sp == "test" else sp
        first_vtu: dict[str, tuple[Path, float, dict[str, Any]]] = {}
        for rec in dd_manifest["splits"][src_sp]["records"]:
            raw_gn = str(rec["geom_name"])
            if raw_gn not in first_vtu:
                first_vtu[raw_gn] = (
                    dd_root / "extracted" / str(rec["surface_vtu"]),
                    float(rec.get("design_vars", {}).get("BW2", 0.35)),
                    rec,
                )
        build_double_delta_specs(dd_root, sp, mesh_cache_dir=dd_v5_root)
        tasks = [
            {
                "geom_key": f"{sp}/{raw_gn}",
                "cache_p": str(dd_v5_root / sp / f"{raw_gn}.npz"),
                "ref_vtu": str(rv),
                "bw2": bw,
                "mesh_fp": mesh_fp,
                "target_faces": int(mesh_cfg["target_faces"]),
                "min_half_thickness_ratio": float(mesh_cfg["min_half_thickness_ratio"]),
                "ref_area": float(rec["ref_area"]),
                "ref_chord": float(rec["ref_chord"]),
                "ref_point": tuple(float(v) for v in rec["ref_point"]),
                "v2_path": str(dd_v2_root / sp / f"{raw_gn}.npz"),
            }
            for raw_gn, (rv, bw, rec) in sorted(first_vtu.items())
        ]
        print(f"[mesh_audit] Slicing Double-Delta {sp}: {len(tasks)} geoms (workers={min(args.workers, 16)}) ...", flush=True)
        with ProcessPoolExecutor(max_workers=min(args.workers, 16)) as pool:
            for m2, m5, _, _ in pool.map(_extract_and_audit_one_dd, tasks):
                if not m5["panel_mesh_ok"]:
                    dd_failed_geoms.append(str(m5.get("geom_name", "")))
                dd_rows_v5.append(m5)
                if m2 is not None:
                    dd_rows_v2.append(m2)

    # 3. MF-VortexNet: all 19 unique delta wings (legacy vs v5 native loft_mesh)
    mfv_root = data_root / "mf_vortexnet"
    mfv_meta = _mf_vortexnet_pkl_meta(mfv_root)
    mfv_rows_v2: list[dict[str, Any]] = []
    mfv_rows_v5: list[dict[str, Any]] = []
    for sp in ("train", "val"):
        specs, _ = build_mf_vortexnet_specs(mfv_root, sp)
        seen_g: set[str] = set()
        for s in specs:
            if s.geom_name in seen_g:
                continue
            seen_g.add(s.geom_name)
            sw = float(s.extra_meta["sweep_deg"])
            naca = str(s.extra_meta["naca"])
            gid = s.geom_name[4:] if s.geom_name.startswith("mfv_") else s.geom_name
            gm = mfv_meta[(sp, gid)]
            x2, f2 = _build_legacy_delta_mesh(sw, naca, gm["c_root"], gm["b_half"])
            m2 = compute_mesh_quality_metrics(x2, f2)
            m2["panel_mesh_ok"] = _check_build_ok(x2, f2, ref_area=s.ref_area, ref_chord=s.ref_chord, ref_point=s.ref_point)
            mfv_rows_v2.append(m2)

            x5, f5 = s.mesh_loader()[:2]
            m5 = compute_mesh_quality_metrics(x5, f5)
            m5["panel_mesh_ok"] = _check_build_ok(x5, f5, ref_area=s.ref_area, ref_chord=s.ref_chord, ref_point=s.ref_point)
            mfv_rows_v5.append(m5)

    # 4. OptiWing3D: 45 distinct geometries across train/val/test
    ow_root = data_root / "optiwing3d"
    ow_rows_v2: list[dict[str, Any]] = []
    ow_rows_v5: list[dict[str, Any]] = []
    for sp in ("train", "val", "test"):
        specs, _ = build_optiwing3d_specs(ow_root, sp, max_cases=60)
        seen_g = set()
        for s in specs:
            if s.geom_name in seen_g or len(seen_g) >= 15:
                continue
            seen_g.add(s.geom_name)
            x5, f5 = s.mesh_loader()[:2]
            m5 = compute_mesh_quality_metrics(x5, f5)
            m5["panel_mesh_ok"] = _check_build_ok(x5, f5, ref_area=s.ref_area, ref_chord=s.ref_chord, ref_point=s.ref_point)
            ow_rows_v5.append(m5)
    ow_npz = np.load(ow_root / "dpanel_ready" / "train_subsonic_m070.npz", allow_pickle=True)
    for idx in range(min(15, len(ow_npz["coords"]))):
        co, ys = ow_npz["coords"][idx], ow_npz["span_stations"][idx]
        xi_old = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 19)))
        y_grid = np.concatenate(([0.0], ys, [2.5]))
        zu_9, zl_9 = [], []
        for si in range(len(ys)):
            zu_s = np.interp(xi_old, co[si, 95::-1, 0], co[si, 95::-1, 1])
            zl_s = np.interp(xi_old, co[si, 96:, 0], co[si, 96:, 1])
            zu_s[0] = zl_s[0] = 0.5 * (zu_s[0] + zl_s[0])
            zu_s[-1] = zl_s[-1] = 0.5 * (zu_s[-1] + zl_s[-1])
            zm = 0.5 * (zu_s[1:-1] + zl_s[1:-1])
            ht = np.maximum(0.5 * (zu_s[1:-1] - zl_s[1:-1]), 1e-4)
            zu_9.append(np.r_[zu_s[0], zm + ht, zu_s[-1]])
            zl_9.append(np.r_[zl_s[0], zm - ht, zl_s[-1]])
        y_d = 2.5 * np.sin(np.linspace(0.0, 0.5 * np.pi, 17))
        zu_all = np.asarray([zu_9[0]] + zu_9 + [zu_9[-1]])
        zl_all = np.asarray([zl_9[0]] + zl_9 + [zl_9[-1]])
        zu_d = np.column_stack([np.interp(y_d, y_grid, zu_all[:, i]) for i in range(19)])
        zl_d = np.column_stack([np.interp(y_d, y_grid, zl_all[:, i]) for i in range(19)])
        x_d = np.broadcast_to(xi_old[None, :], zu_d.shape).copy()
        x2, f2 = loft_symmetric_wing(y_d, x_d, zu_d, x_d, zl_d, cap_panels=4)
        m2 = compute_mesh_quality_metrics(x2, f2)
        m2["panel_mesh_ok"] = _check_build_ok(x2, f2, ref_area=5.0, ref_chord=1.0, ref_point=(0.25, 0.0, 0.0))
        ow_rows_v2.append(m2)

    # 5. PROWIM: 2 wing geometries (legacy vs v5 native loft_mesh)
    pw_root = data_root / "wind_tunnel" / "tud_prowim_camb"
    pw_rows_v2: list[dict[str, Any]] = []
    pw_rows_v5: list[dict[str, Any]] = []
    for sp in ("train", "val"):
        specs, _ = build_prowim_specs(pw_root, sp, max_cases=1)
        for s in specs:
            semi_span = 0.5 * float(s.ref_area) / max(float(s.ref_chord), 1e-12)
            x2, f2 = _build_legacy_prowim_wing_mesh(semi_span, float(s.ref_chord))
            m2 = compute_mesh_quality_metrics(x2, f2)
            m2["panel_mesh_ok"] = _check_build_ok(x2, f2, ref_area=s.ref_area, ref_chord=s.ref_chord, ref_point=s.ref_point)
            pw_rows_v2.append(m2)

            x5, f5 = s.mesh_loader()[:2]
            m5 = compute_mesh_quality_metrics(x5, f5)
            m5["panel_mesh_ok"] = _check_build_ok(x5, f5, ref_area=s.ref_area, ref_chord=s.ref_chord, ref_point=s.ref_point)
            pw_rows_v5.append(m5)

    # 6. Leading-edge Cp jump audit (v2 vs v4 vs v5 with 7pt quadrature)
    bn_test_cases = [c for c in load_blendednet_cases(bn_root, "test", only_existing_vtk=True) if c.geom_name == "geom_00" and c.mach < 0.78]
    c_bn_hi = sorted(bn_test_cases, key=lambda c: c.alpha_deg)[-1]
    vtk_bn = read_blendednet_vtk(c_bn_hi.vtk_path)
    bn_le_audit: dict[str, Any] = {"geom_name": "geom_00", "case_name": c_bn_hi.case_name, "alpha_deg": c_bn_hi.alpha_deg}
    bn_meshes: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for tag, mdir in (("v2", bn_v2_root / "test"), ("v4", bn_v4_root / "test"), ("v5", bn_v5_root / "test")):
        mp = mdir / "geom_00.npz"
        if not mp.exists():
            continue
        d = np.load(mp)
        xm, fm = np.asarray(d["xyz"], dtype=np.float64), np.asarray(d["faces"], dtype=np.int64)
        if tag == "v5":
            cp_l6d = _project_legacy_6d(vtk_bn, xm, fm)
            bn_le_audit["v5_legacy_6d"] = {**compute_le_cp_jump_metrics(xm, fm, cp_l6d), "n_faces": int(len(fm))}
            cpm, _ = project_surface_rans_to_panel(
                vtk_bn["face_centers"], vtk_bn["face_normals"], vtk_bn["face_areas"], vtk_bn["face_cp"], vtk_bn["face_cf"],
                xm, fm,
                src_points=vtk_bn.get("points"), src_faces=vtk_bn.get("faces"),
                src_point_cp=vtk_bn.get("cp"), src_point_cf=vtk_bn.get("cf"),
                ref_point=(0.0, 0.0, 0.0),
            )
        else:
            cpm = _project_legacy_6d(vtk_bn, xm, fm)
        bn_meshes[tag] = (xm, fm, cpm)
        bn_le_audit[tag] = {**compute_le_cp_jump_metrics(xm, fm, cpm), "n_faces": int(len(fm))}

    dd_hi_recs = [r for r in dd_manifest["splits"]["holdout"]["records"] if float(r["alpha_deg"]) >= 16.5]
    r_dd = dd_hi_recs[0]
    surf_dd = read_su2_surface_vtu(dd_root / "extracted" / str(r_dd["surface_vtu"]))
    dd_le_audit: dict[str, Any] = {"geom_name": str(r_dd["geom_name"]), "case_name": str(r_dd["case_name"]), "alpha_deg": float(r_dd["alpha_deg"])}
    dd_meshes: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for tag, mdir in (("v2", dd_v2_root / "test"), ("v5", dd_v5_root / "test")):
        mp = mdir / f"{r_dd['geom_name']}.npz"
        if not mp.exists():
            continue
        d = np.load(mp)
        xm, fm = np.asarray(d["xyz"], dtype=np.float64), np.asarray(d["faces"], dtype=np.int64)
        if tag == "v5":
            cp_l6d = _project_legacy_6d(surf_dd, xm, fm)
            dd_le_audit["v5_legacy_6d"] = {**compute_le_cp_jump_metrics(xm, fm, cp_l6d), "n_faces": int(len(fm))}
            cpm, _ = project_surface_rans_to_panel(
                surf_dd["face_centers"], surf_dd["face_normals"], surf_dd["face_areas"], surf_dd["face_cp"], surf_dd["face_cf"],
                xm, fm,
                src_points=surf_dd.get("points"), src_faces=surf_dd.get("faces"),
                src_point_cp=surf_dd.get("cp"), src_point_cf=surf_dd.get("cf"),
                ref_point=tuple(float(v) for v in r_dd["ref_point"]),
            )
        else:
            cpm = _project_legacy_6d(surf_dd, xm, fm)
        dd_meshes[tag] = (xm, fm, cpm)
        dd_le_audit[tag] = {**compute_le_cp_jump_metrics(xm, fm, cpm), "n_faces": int(len(fm))}

    # 7. Check hard gates (100% build_panel_mesh validity + AR bounds)
    ds_v5_summaries = {
        "blendednet": _summarize_rows(bn_rows_v5, extra={"export_modes": dict(bn_export_modes), "split_valid": bn_split_valid, "failed_geoms": bn_failed_geoms[:20]}),
        "double_delta": _summarize_rows(dd_rows_v5, extra={"failed_geoms": dd_failed_geoms[:20]}),
        "mf_vortexnet": _summarize_rows(mfv_rows_v5),
        "optiwing3d": _summarize_rows(ow_rows_v5),
        "prowim": _summarize_rows(pw_rows_v5),
    }
    ds_v2_summaries = {
        "blendednet": _summarize_rows(bn_rows_v2),
        "double_delta": _summarize_rows(dd_rows_v2),
        "mf_vortexnet": _summarize_rows(mfv_rows_v2),
        "optiwing3d": _summarize_rows(ow_rows_v2),
        "prowim": _summarize_rows(pw_rows_v2),
    }
    gates: dict[str, Any] = {}
    all_pass = True
    for name in ("blendednet", "double_delta", "mf_vortexnet", "optiwing3d", "prowim"):
        s5 = ds_v5_summaries[name]
        s2 = ds_v2_summaries[name]
        p95_ok = float(s5["median_p95_ar"]) <= 6.5 and float(s5["worst_p95_ar"]) <= 11.0
        pct_ok = float(s5["mean_pct_ar_gt_15"]) <= 0.5
        val_ok = int(s5["valid_panel_mesh"]) == int(s5["count"])
        ok = bool(p95_ok and pct_ok and val_ok)
        all_pass = all_pass and ok
        gates[name] = {
            "pass": ok,
            "median_p95_ar_le_6p5": float(s5["median_p95_ar"]) <= 6.5,
            "worst_p95_ar_le_11p0": float(s5["worst_p95_ar"]) <= 11.0,
            "mean_pct_ar_gt_15_le_0p5": pct_ok,
            "valid_panel_mesh_100pct": val_ok,
            "valid_v2": int(s2["valid_panel_mesh"]),
            "valid_v5": int(s5["valid_panel_mesh"]),
            "total_v5": int(s5["count"]),
        }

    report = {
        "schema": "dpanel_mesh_quality_upgrade_v2",
        "rans_smoothing_version": rcfg.config_version,
        "rans_smoothing_fp": rcfg.fingerprint(),
        "projection_version": rcfg.projection.projection_version,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "all_gates_passed": bool(all_pass),
        "gates": gates,
        "v2_summary": ds_v2_summaries,
        "v5_summary": ds_v5_summaries,
        "le_cp_jump_audit": {"blendednet_geom_00": bn_le_audit, "double_delta": dd_le_audit},
    }
    report_path = report_dir / "mesh_quality_upgrade_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 8. Plot fig_mesh_quality_upgrade.png
    fig = plt.figure(figsize=(16.5, 9.6))
    gs = fig.add_gridspec(2, 3, hspace=0.30, wspace=0.22)

    # Row 0: BWB geom_000 (v2 vs v5) + BWB geom_00 high-alpha LE Cp (v5)
    g0_cases = [c for c in load_blendednet_cases(bn_root, "train", only_existing_vtk=True) if c.geom_name == "geom_000"]
    c0 = sorted(g0_cases, key=lambda c: abs(c.alpha_deg - 8.0))[0]
    vtk0 = read_blendednet_vtk(c0.vtk_path)
    d0_v2 = np.load(bn_v2_root / "train" / "geom_000.npz")
    d0_v5 = np.load(bn_v5_root / "train" / "geom_000.npz")
    x0_v2, f0_v2 = np.asarray(d0_v2["xyz"], dtype=np.float64), np.asarray(d0_v2["faces"], dtype=np.int64)
    x0_v5, f0_v5 = np.asarray(d0_v5["xyz"], dtype=np.float64), np.asarray(d0_v5["faces"], dtype=np.int64)
    cp0_v2 = _project_legacy_6d(vtk0, x0_v2, f0_v2)
    cp0_v5, _ = project_surface_rans_to_panel(vtk0["face_centers"], vtk0["face_normals"], vtk0["face_areas"], vtk0["face_cp"], vtk0["face_cf"], x0_v5, f0_v5, ref_point=(0.0, 0.0, 0.0))
    m0_v2 = compute_mesh_quality_metrics(x0_v2, f0_v2)
    m0_v5 = compute_mesh_quality_metrics(x0_v5, f0_v5)
    vmin0, vmax0 = float(np.percentile(cp0_v5, 2)), float(np.percentile(cp0_v5, 98))

    _plot_upper_zoom(
        fig.add_subplot(gs[0, 0]), x0_v2, f0_v2, cp0_v2,
        xlim=(0.0, 0.95), ylim=(-0.02, 0.55), vmin=vmin0, vmax=vmax0,
        title=f"BWB geom_000 OLD (v2 OpenVSP): {len(f0_v2)}f\nmax_AR={m0_v2['max_ar']:.1f}, p95={m0_v2['p95_ar']:.1f}",
    )
    _plot_upper_zoom(
        fig.add_subplot(gs[0, 1]), x0_v5, f0_v5, cp0_v5,
        xlim=(0.0, 0.95), ylim=(-0.02, 0.55), vmin=vmin0, vmax=vmax0,
        title=f"BWB geom_000 NEW (v7 Gmsh 5.0.0): {len(f0_v5)}f\nmax_AR={m0_v5['max_ar']:.1f}, p95={m0_v5['p95_ar']:.1f}",
    )
    xb5, fb5, cpb5 = bn_meshes["v5"]
    vmin_b, vmax_b = float(np.percentile(cpb5, 1)), float(np.percentile(cpb5, 98))
    _plot_upper_zoom(
        fig.add_subplot(gs[0, 2]), xb5, fb5, cpb5,
        xlim=(0.25, 0.85), ylim=(0.15, 0.72), vmin=vmin_b, vmax=vmax_b,
        title=f"BWB geom_00 a={c_bn_hi.alpha_deg:.1f}° v7 Gmsh5 (Dual-P1)\nLE P90 dCp: {bn_le_audit.get('v4',{}).get('p90_le_dcp',0):.2f} -> {bn_le_audit['v5']['p90_le_dcp']:.2f}",
    )

    # Row 1: Double-Delta alpha=17 LE Cp (v7) + Delta 65 deg (v7) + 5-dataset AR bar chart
    xd5, fd5, cpd5 = dd_meshes["v5"]
    vmin_dd, vmax_dd = float(np.percentile(cpd5, 2)), float(np.percentile(cpd5, 98))
    _plot_upper_zoom(
        fig.add_subplot(gs[1, 0]), xd5, fd5, cpd5,
        xlim=(15.0, 48.0), ylim=(-0.5, 20.0), vmin=vmin_dd, vmax=vmax_dd,
        title=f"Double-Delta a={float(r_dd['alpha_deg']):.1f}° v7 Gmsh5 ({len(fd5)}f)\nLE P90 dCp: {dd_le_audit.get('v2',{}).get('p90_le_dcp',0):.2f} -> {dd_le_audit['v5']['p90_le_dcp']:.2f}",
    )
    xd_new, fd_new = _build_delta_wing_mesh(65.0, "0010", 0.65, 0.303)
    md_new = compute_mesh_quality_metrics(xd_new, fd_new)
    _plot_upper_zoom(
        fig.add_subplot(gs[1, 1]), xd_new, fd_new, None,
        xlim=(0.0, 0.66), ylim=(-0.01, 0.31),
        title=f"Delta 65° NEW (v7 Gmsh 5.0.0): {len(fd_new)}f\nmax_AR={md_new['max_ar']:.1f}, pct>15={md_new['pct_ar_gt_15']:.1f}%",
    )

    ax_h = fig.add_subplot(gs[1, 2])
    labels = ["BWB\n(BN)", "Double\nDelta", "Delta\n(MFV)", "OptiWing\n3D", "PROWIM"]
    order = ("blendednet", "double_delta", "mf_vortexnet", "optiwing3d", "prowim")
    v2_p95 = [ds_v2_summaries[k]["median_p95_ar"] for k in order]
    v5_p95 = [ds_v5_summaries[k]["median_p95_ar"] for k in order]
    v2_max = [ds_v2_summaries[k]["median_max_ar"] for k in order]
    v5_max = [ds_v5_summaries[k]["median_max_ar"] for k in order]
    xi = np.arange(len(labels))
    w = 0.20
    ax_h.bar(xi - 1.5 * w, v2_p95, width=w, label="v2 p95 AR", color="#cbd5e0")
    ax_h.bar(xi - 0.5 * w, v5_p95, width=w, label="v7 p95 AR", color="#2b6cb0")
    ax_h.bar(xi + 0.5 * w, v2_max, width=w, label="v2 max AR", color="#feb2b2")
    ax_h.bar(xi + 1.5 * w, v5_max, width=w, label="v7 max AR", color="#dd6b20")
    ax_h.axhline(6.5, color="#2b6cb0", ls="--", lw=0.9, label="p95 Gate 6.5")
    ax_h.set_yscale("log")
    ax_h.set_xticks(xi)
    ax_h.set_xticklabels(labels, fontsize=8.5)
    ax_h.set_ylabel("Triangle Aspect Ratio (log)")
    ax_h.set_title("5-Dataset Aspect Ratio: v2 vs v7 (Gmsh 5.0.0)")
    ax_h.legend(fontsize=7.2, ncol=2)
    ax_h.grid(axis="y", alpha=0.25)

    # 7b. Render dedicated before/after zoom on worst-case BWB wing-body junctions (geom_033, geom_152, geom_873, geom_065)
    target_bwbs = ["geom_033", "geom_152", "geom_873", "geom_065"]
    avail_cases: dict[str, tuple[str, object]] = {}
    for sp in ("train", "test"):
        for c in load_blendednet_cases(bn_root, sp, only_existing_vtk=True):
            if c.geom_name in target_bwbs and c.mach < 0.78:
                prev = avail_cases.get(c.geom_name)
                if prev is None or abs(c.alpha_deg - 6.0) < abs(prev[1].alpha_deg - 6.0):
                    avail_cases[c.geom_name] = (sp, c)
    if avail_cases:
        sel_g = [g for g in target_bwbs if g in avail_cases]
        fig_j, axes_j = plt.subplots(len(sel_g), 2, figsize=(11.5, 4.0 * len(sel_g)))
        if len(sel_g) == 1:
            axes_j = np.asarray([axes_j])
        for row_i, gn in enumerate(sel_g):
            sp_g, c_g = avail_cases[gn]
            vtk_g = read_blendednet_vtk(c_g.vtk_path)
            p_old = bn_v5_bak_root / sp_g / f"{gn}.npz"
            p_new = bn_v5_root / sp_g / f"{gn}.npz"
            if not p_new.exists():
                continue
            d_new = np.load(p_new, allow_pickle=True)
            xn, fn = np.asarray(d_new["xyz"], dtype=np.float64), np.asarray(d_new["faces"], dtype=np.int64)
            cpn, _ = project_surface_rans_to_panel(
                vtk_g["face_centers"], vtk_g["face_normals"], vtk_g["face_areas"], vtk_g["face_cp"], vtk_g["face_cf"],
                xn, fn,
                src_points=vtk_g.get("points"), src_faces=vtk_g.get("faces"),
                src_point_cp=vtk_g.get("cp"), src_point_cf=vtk_g.get("cf"),
                ref_point=(0.0, 0.0, 0.0),
            )
            mn = compute_mesh_quality_metrics(xn, fn)
            vmin_g, vmax_g = float(np.percentile(cpn, 2)), float(np.percentile(cpn, 98))
            xmax_g = float(min(1.05, xn[:, 0].max() + 0.03))
            ymax_g = float(min(0.65, max(0.35, 0.55 * xn[:, 1].max())))
            if p_old.exists():
                d_old = np.load(p_old, allow_pickle=True)
                xo, fo = np.asarray(d_old["xyz"], dtype=np.float64), np.asarray(d_old["faces"], dtype=np.int64)
                cpo, _ = project_surface_rans_to_panel(
                    vtk_g["face_centers"], vtk_g["face_normals"], vtk_g["face_areas"], vtk_g["face_cp"], vtk_g["face_cf"],
                    xo, fo, ref_point=(0.0, 0.0, 0.0),
                )
                mo = compute_mesh_quality_metrics(xo, fo)
                _plot_upper_zoom(
                    axes_j[row_i, 0], xo, fo, cpo,
                    xlim=(-0.02, xmax_g), ylim=(-0.01, ymax_g), vmin=vmin_g, vmax=vmax_g,
                    title=f"{gn} v6 planform_collar_cvt ({len(fo)}f)\nmax_AR={mo['max_ar']:.1f}, p95={mo['p95_ar']:.2f}",
                )
            else:
                axes_j[row_i, 0].set_axis_off()
            _plot_upper_zoom(
                axes_j[row_i, 1], xn, fn, cpn,
                xlim=(-0.02, xmax_g), ylim=(-0.01, ymax_g), vmin=vmin_g, vmax=vmax_g,
                title=f"{gn} v7 Gmsh 5.0.0 + Dual-P1 ({len(fn)}f)\nmax_AR={mn['max_ar']:.1f}, p95={mn['p95_ar']:.2f}, >15={mn['pct_ar_gt_15']:.2f}%",
            )
        fig_j.suptitle("Worst-Case BlendedNet Long-Body & Concave BWBs: v6 CVT vs v7 Gmsh 5.0.0", fontsize=12.5)
        fig_j.tight_layout()
        fig_j.savefig(report_dir / "fig_bwb_junction_v6_vs_v7.png", dpi=150, bbox_inches="tight")
        plt.close(fig_j)

    fig.suptitle(
        f"DPanel Universal Mesher + Dual-P1 Projection ({rcfg.config_version}, all_gates_passed={all_pass})",
        fontsize=13,
    )
    fig.tight_layout()
    fig_path = report_dir / "fig_mesh_quality_upgrade.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"[mesh_audit] DONE in {report['elapsed_seconds']}s | all_gates_passed={all_pass}", flush=True)
    for k in order:
        s2, s5, g = ds_v2_summaries[k], ds_v5_summaries[k], gates[k]
        print(
            f"  {k:12s}: valid {g['valid_v2']}->{g['valid_v5']}/{g['total_v5']} | "
            f"faces={s5['median_n_faces']:.0f} | p95_AR {s2['median_p95_ar']:.1f}->{s5['median_p95_ar']:.1f} (worst {s5['worst_p95_ar']:.1f}) | "
            f"max_AR {s2['median_max_ar']:.1f}->{s5['median_max_ar']:.1f} (worst {s2['worst_max_ar']:.1f}->{s5['worst_max_ar']:.1f}) | "
            f"pct>15 {s2['mean_pct_ar_gt_15']:.2f}%->{s5['mean_pct_ar_gt_15']:.2f}% | pass={g['pass']}",
            flush=True,
        )
    print(
        f"  LE dCp BN geom_00: v4_p90={bn_le_audit.get('v4',{}).get('p90_le_dcp')} "
        f"| v5_6d_p90={bn_le_audit.get('v5_legacy_6d',{}).get('p90_le_dcp')} -> v5_p90={bn_le_audit['v5']['p90_le_dcp']} "
        f"(span_p90={bn_le_audit['v5'].get('p90_spanwise_le_dcp')}, max {bn_le_audit.get('v4',{}).get('max_le_dcp')} -> {bn_le_audit['v5']['max_le_dcp']})",
        flush=True,
    )
    print(
        f"  LE dCp DD high-a : v2_p90={dd_le_audit.get('v2',{}).get('p90_le_dcp')} "
        f"| v5_6d_p90={dd_le_audit.get('v5_legacy_6d',{}).get('p90_le_dcp')} -> v5_p90={dd_le_audit['v5']['p90_le_dcp']} "
        f"(span_p90={dd_le_audit['v5'].get('p90_spanwise_le_dcp')}, max {dd_le_audit.get('v2',{}).get('max_le_dcp')} -> {dd_le_audit['v5']['max_le_dcp']})",
        flush=True,
    )
    print(f"  report -> {report_path}\n  figure -> {fig_path}", flush=True)


if __name__ == "__main__":
    main()
